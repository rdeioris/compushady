//! A model compiled for one device and one set of input shapes.

use std::collections::HashMap;

use super::kernels::{self, Operand};
use super::{ElementType, Model, graph, passes, proto};
use crate::{
    Buffer, BufferDesc, CommandList, Compute, ComputeDesc, CopyRegion, Device, Error, Fence,
    HeapType, RecordedList, Result, shaders,
};

/// How to compile a model. `Options::default()` gives no shapes: enough for a model whose
/// inputs are all of fixed size.
#[derive(Default, Clone)]
pub struct Options {
    shapes: Vec<(String, Vec<usize>)>,
}

impl Options {
    /// The shape of an input with free dimensions (a batch size, an image size).
    pub fn shape(mut self, input: &str, shape: impl Into<Vec<usize>>) -> Self {
        self.shapes.retain(|(name, _)| name != input);
        self.shapes.push((input.to_string(), shape.into()));
        self
    }

    pub(super) fn shapes(&self) -> &[(String, Vec<usize>)] {
        &self.shapes
    }
}

/// An input or an output: 32-bit floats, or signed 32-bit integers where the model has int32 or
/// int64, in ONNX order in a default-heap buffer of stride 4.
///
/// Reshape, Flatten, Squeeze, Unsqueeze, Identity (which Dropout is), a Cast that keeps the type
/// (int32 and int64 are one here), a Pow by 1, a Max or Min of one input, and an If that passes a
/// value through move no data. Nor does a Transpose, Slice, Split, Expand, Gather or Resize that
/// leaves every element in place, a Pad that adds nothing, or a ReduceMean or ReduceMax over no
/// axes. An output that only these separate from an input, or from another output, has the same
/// buffer as it. An output computed from constants alone has a buffer of its own, which holds its
/// values from the start.
pub struct Tensor {
    buffer: Buffer,
    shape: Vec<usize>,
    element_type: ElementType,
}

impl Tensor {
    /// The elements in ONNX order, 4 bytes each.
    pub fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// The dimensions in ONNX order, all fixed.
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// What the buffer holds: [`ElementType::Float32`], or [`ElementType::Int32`] also where the
    /// model has int64.
    pub fn element_type(&self) -> ElementType {
        self.element_type
    }
}

struct Step {
    label: String,
    compute: Compute,
    groups: [u32; 3],
}

/// A model compiled for a device: its buffers, its pipelines and the dispatches in order.
pub struct Session {
    device: Device,
    steps: Vec<Step>,
    inputs: Vec<(String, Tensor)>,
    outputs: Vec<(String, Tensor)>,
    /// The steps recorded once, where the device can submit a list again.
    recorded: Option<RecordedList>,
}

/// The size of a buffer of floats of these dimensions, if a device that binds at most `limit`
/// bytes can take it. Computed in u64 and checked: usize is 32 bits on wasm32.
pub(super) fn buffer_bytes(
    dimensions: &[usize],
    limit: u64,
    what: impl FnOnce() -> String,
) -> Result<u64> {
    let bytes = dimensions
        .iter()
        .try_fold(4u64, |bytes, size| bytes.checked_mul(*size as u64));
    match bytes.map(|bytes| bytes.max(4)) {
        Some(bytes) if bytes <= limit => Ok(bytes),
        _ => Err(Error::Unsupported(format!(
            "{} needs {} bytes, this device binds at most {limit}",
            what(),
            bytes.map_or_else(|| "more than 2^64".to_string(), |b| b.to_string())
        ))),
    }
}

pub(super) fn float_bytes(data: &[f32]) -> Vec<u8> {
    data.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// What a buffer of `data` holds.
pub(super) fn words(data: &graph::Data) -> Vec<u8> {
    match data {
        graph::Data::F32(data) => float_bytes(data),
        // The shape pass checked that they fit.
        graph::Data::I64(data) => data
            .iter()
            .flat_map(|v| (*v as i32).to_le_bytes())
            .collect(),
        _ => unreachable!("the shape pass lets kernels read no others"),
    }
}

/// Refuses an output of booleans, for who takes a model: only an island of a `Runner` gives them.
/// A file that says so of an output is refused before here, and one that leaves the type out would
/// give floats.
pub(super) fn no_boolean_outputs(graph: &graph::Graph) -> Result<()> {
    let boolean = |id: &&graph::ValueId| graph.element(**id) == Some(graph::Element::Mask);
    match graph.outputs.iter().find(boolean) {
        Some(id) => Err(Error::Unsupported(format!(
            "ONNX output {:?} is of booleans",
            graph.values[*id].name
        ))),
        None => Ok(()),
    }
}

/// Uploads weights into a buffer of `size` bytes.
fn constant(device: &Device, bytes: &[u8], size: u64, stride: u32) -> Result<Buffer> {
    let size = size.max(u64::from(stride));
    let staging = device.create_buffer(BufferDesc {
        size,
        heap_type: HeapType::Upload,
        ..Default::default()
    })?;
    staging.upload(bytes, 0)?;
    let buffer = device.create_buffer(BufferDesc {
        size,
        stride,
        ..Default::default()
    })?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

pub(crate) fn has_compute(device: &Device) -> Result<()> {
    if device.capabilities().compute {
        return Ok(());
    }
    Err(Error::Unsupported(format!(
        "ONNX models on {}: it has no compute shaders",
        device.backend().name()
    )))
}

impl Session {
    /// Compiles `model` for `device`. Fails with the list of the operators that are not
    /// supported, or naming the input whose free dimensions `options` does not give. It also
    /// fails when a tensor or a dispatch is over the device's limits.
    pub fn new(device: &Device, model: &Model, options: Options) -> Result<Session> {
        has_compute(device)?;
        let mut graph = graph::lower(&proto::parse_model(&model.bytes)?)?;
        let storage = passes::prepare(&mut graph, &options.shapes)?;
        no_boolean_outputs(&graph)?;
        Session::compile(device, &graph, &storage)
    }

    /// The session of a graph the passes have prepared, and the storage they gave it.
    pub(crate) fn compile(
        device: &Device,
        graph: &graph::Graph,
        storage: &[graph::ValueId],
    ) -> Result<Session> {
        has_compute(device)?;
        let limits = device.limits();
        let limit = limits.max_structured_buffer_range;
        let max_groups = limits.max_compute_workgroups_per_dimension;
        let mut buffers: HashMap<graph::ValueId, Buffer> = HashMap::new();
        let mut buffer_of = |value: graph::ValueId| -> Result<Buffer> {
            let root = storage[value];
            if let Some(buffer) = buffers.get(&root) {
                return Ok(buffer.clone());
            }
            let size = buffer_bytes(graph.shape(root), limit, || {
                format!("ONNX tensor {:?}", graph.values[root].name)
            })?;
            let buffer = match &graph.values[root].data {
                Some(data) => constant(device, &words(data), size, 4)?,
                None => device.create_buffer(BufferDesc {
                    size,
                    stride: 4,
                    ..Default::default()
                })?,
            };
            buffers.insert(root, buffer.clone());
            Ok(buffer)
        };

        let mut shaders_by_source: HashMap<String, shaders::Shader> = HashMap::new();
        let mut steps = Vec::new();
        for node in &graph.nodes {
            graph.at.set(Some(node.source));
            for kernel in kernels::emit(graph, node)? {
                let mut reads = Vec::new();
                for operand in &kernel.reads {
                    reads.push(match operand {
                        Operand::Value(value) => buffer_of(*value)?,
                        Operand::Constant { data, stride } => {
                            let size = buffer_bytes(&[data.len()], limit, || {
                                format!("ONNX kernel {}: its weights", kernel.label)
                            })?;
                            constant(device, &float_bytes(data), size, *stride)?
                        }
                    });
                }
                let write = buffer_of(kernel.write)?;
                if kernel
                    .groups
                    .iter()
                    .any(|count| *count == 0 || *count > max_groups)
                {
                    return Err(Error::Unsupported(format!(
                        "ONNX kernel {}: dispatch of {:?} groups, this device takes 1 to {max_groups} a dimension",
                        kernel.label, kernel.groups
                    )));
                }
                let shader = shaders_by_source
                    .entry(kernel.source.clone())
                    .or_insert_with(|| {
                        // Every loop of a kernel counts up to a constant, so naga's loop guard
                        // (a counter and an exit test in each) would only cost time.
                        let options = shaders::WgslOptions {
                            loop_bounding: false,
                        };
                        shaders::wgsl_with(kernel.source.clone(), "main", options)
                    });
                let srv: Vec<&Buffer> = reads.iter().collect();
                let compute = device.create_compute(
                    shader,
                    ComputeDesc {
                        srv: &srv,
                        uav: &[&write],
                        ..Default::default()
                    },
                )?;
                steps.push(Step {
                    label: kernel.label,
                    compute,
                    groups: kernel.groups,
                });
            }
        }

        // What fails from here on is about no node.
        graph.at.set(None);

        let mut tensor = |value: graph::ValueId| -> Result<(String, Tensor)> {
            Ok((
                graph.values[value].name.clone(),
                Tensor {
                    buffer: buffer_of(value)?,
                    shape: graph.shape(value).to_vec(),
                    element_type: match graph.element(value) {
                        Some(graph::Element::I32) => ElementType::Int32,
                        _ => ElementType::Float32,
                    },
                },
            ))
        };
        let inputs = graph
            .inputs
            .iter()
            .map(|id| tensor(*id))
            .collect::<Result<Vec<_>>>()?;
        let outputs = graph
            .outputs
            .iter()
            .map(|id| tensor(*id))
            .collect::<Result<Vec<_>>>()?;

        let mut session = Session {
            device: device.clone(),
            steps,
            inputs,
            outputs,
            recorded: None,
        };
        if device.capabilities().reusable_lists {
            let mut list = device.create_reusable_command_list()?;
            session.record(&mut list)?;
            session.recorded = Some(list.finish()?);
        }
        Ok(session)
    }

    fn find<'a>(tensors: &'a [(String, Tensor)], name: &str, what: &str) -> Result<&'a Tensor> {
        tensors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, t)| t)
            .ok_or_else(|| Error::Value(format!("ONNX model has no {what} {name:?}")))
    }

    /// The input of this name, to fill before [`run`](Self::run).
    pub fn input(&self, name: &str) -> Result<&Tensor> {
        Self::find(&self.inputs, name, "input")
    }

    /// The output of this name.
    pub fn output(&self, name: &str) -> Result<&Tensor> {
        Self::find(&self.outputs, name, "output")
    }

    /// The inputs and their names, in the model's order.
    pub fn inputs(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.inputs
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    /// The outputs and their names, in the model's order.
    pub fn outputs(&self) -> impl Iterator<Item = (&str, &Tensor)> {
        self.outputs
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
    }

    /// Appends the model's dispatches to `list`, to run between the caller's own passes.
    pub fn record(&self, list: &mut CommandList) -> Result<()> {
        for step in &self.steps {
            let [x, y, z] = step.groups;
            list.dispatch(&step.compute, x, y, z, &[])?;
        }
        Ok(())
    }

    /// Runs the model once on what the input buffers hold and waits until the outputs are
    /// complete. In a browser, where nothing can block, it only queues the run.
    pub fn run(&self) -> Result<()> {
        Device::finish(self.run_submit()?)
    }

    /// [`run`](Self::run) without waiting: the outputs are complete when the fence is.
    pub fn run_submit(&self) -> Result<Fence> {
        if let Some(recorded) = &self.recorded {
            return self.device.submit_recorded(recorded);
        }
        let mut list = self.device.create_command_list()?;
        self.record(&mut list)?;
        self.device.submit(list)
    }

    /// One label per dispatch, in order: the operator, its sizes and the node's name.
    pub fn kernel_labels(&self) -> Vec<&str> {
        self.steps.iter().map(|step| step.label.as_str()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fake::fake;
    use crate::onnx::testing::ModelBuilder;

    #[test]
    fn a_device_without_compute_shaders_is_refused_before_the_model_is_read() {
        let (device, log) = fake(None);
        log.lock().unwrap().no_compute = true;
        let refusal = |result: Result<Session>| match result {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains("no compute shaders"), "{message}")
            }
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted"),
        };
        // A model that does not lower: the device's refusal comes first.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.node("Frobnicate", &["x"], &["y"], &[]);
        let model = Model::load(&b.build()).unwrap();
        refusal(Session::new(&device, &model, Options::default()));
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1]).output("y", &[1]);
        b.node("Relu", &["x"], &["y"], &[]);
        let mut graph = graph::lower(&proto::parse_model(&b.build()).unwrap()).unwrap();
        let storage = passes::prepare(&mut graph, &[]).unwrap();
        refusal(Session::compile(&device, &graph, &storage));
    }

    /// A GlobalAveragePool has 64 planes a group: what is too many for it is found when the
    /// session is compiled.
    #[test]
    fn a_global_average_of_too_many_planes_is_unsupported() {
        let (device, _) = fake(None);
        let pooled = |batch: i64| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[batch, 64, 1, 1]).output("y", &[-1; 4]);
            b.node("GlobalAveragePool", &["x"], &["y"], &[]);
            let model = Model::load(&b.build()).unwrap();
            Session::new(&device, &model, Options::default())
        };
        assert!(pooled(65535).is_ok());
        match pooled(65536) {
            Err(Error::Unsupported(message)) => {
                assert!(message.contains("GlobalAveragePool_y"), "{message}")
            }
            Err(other) => panic!("{other}"),
            Ok(_) => panic!("accepted"),
        }
    }

    #[test]
    fn a_buffer_the_device_cannot_bind_is_unsupported() {
        let what = || "ONNX kernel Conv".to_string();
        assert_eq!(buffer_bytes(&[2, 3], 24, what).unwrap(), 24);
        // A tensor of no elements still has a buffer.
        assert_eq!(buffer_bytes(&[0, 3], 24, what).unwrap(), 4);
        // One byte too many, and sizes that wrap in 32 and in 64 bits.
        for (dimensions, limit) in [
            (&[2, 3][..], 23),
            (&[1 << 30], u32::MAX as u64),
            (&[usize::MAX, usize::MAX], u64::MAX),
        ] {
            let Err(Error::Unsupported(message)) = buffer_bytes(dimensions, limit, what) else {
                panic!("{dimensions:?} within {limit}")
            };
            assert!(message.contains("ONNX kernel Conv"), "{message}");
        }
    }
}
