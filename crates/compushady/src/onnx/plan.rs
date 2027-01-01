//! A model compiled for one set of input shapes and no device.

use std::collections::HashMap;

use super::kernels::{self, Operand};
use super::session::{buffer_bytes, float_bytes, no_boolean_outputs, words};
use super::{
    ElementType, Model, Options, Placement, TensorToTextureDesc, TextureToTensorDesc, graph, image,
    passes, proto,
};
use crate::shaders::{WgslOptions, naga_compile};
use crate::{Error, Format, Result};

/// The most groups of a dispatch along one dimension: what every desktop API takes.
pub(super) const MOST_GROUPS: u32 = 65535;

/// What a [`Session`](super::Session) would run, as data: shaders, buffers and dispatches for the
/// GPU code of an engine that has its own (Godot's `RenderingDevice`, say). No device is needed
/// to make it.
///
/// To run it: create a storage buffer for each of [`buffers`](Self::buffers) and write its data,
/// create a compute pipeline for each of [`shaders`](Self::shaders), write the inputs, and
/// dispatch [`dispatches`](Self::dispatches) in order, each seeing what the ones before it wrote.
///
/// ```
/// # use compushady::onnx::{Model, Options, Plan};
/// # fn main() -> compushady::Result<()> {
/// # let mut b = compushady::onnx::testing::ModelBuilder::new(13);
/// # b.input("x", &[1, 2]).output("y", &[1, 2]);
/// # b.node("Relu", &["x"], &["y"], &[]);
/// # let bytes = b.build();
/// let plan = Plan::new(&Model::load(&bytes)?, Options::default())?;
/// for dispatch in &plan.dispatches {
///     let spirv = plan.shaders[dispatch.shader].spirv()?;
///     // bind dispatch.buffers at set 0, bindings 0.., and dispatch dispatch.groups
/// }
/// # Ok(())
/// # }
/// ```
#[non_exhaustive]
pub struct Plan {
    /// Each different shader once.
    pub shaders: Vec<PlanShader>,
    pub buffers: Vec<PlanBuffer>,
    pub dispatches: Vec<PlanDispatch>,
    /// In the model's order.
    pub inputs: Vec<PlanTensor>,
    /// In the model's order. One may have the buffer of an input or of another output, as a
    /// [`Tensor`](super::Tensor) may.
    pub outputs: Vec<PlanTensor>,
}

/// A compute shader of a [`Plan`]. Its resources are in set 0: at bindings `0..` the storage
/// buffers it reads, then the one it writes (a texture is one of these in a [`TexturePass`]). It
/// has no push constants.
pub struct PlanShader {
    source: String,
}

impl PlanShader {
    /// The WGSL, entry point `main`.
    pub fn wgsl(&self) -> &str {
        &self.source
    }

    /// SPIR-V 1.3 for Vulkan 1.1, entry point `main`.
    pub fn spirv(&self) -> Result<Vec<u8>> {
        // As a Session: every loop of a kernel counts up to a constant.
        let options = WgslOptions {
            loop_bounding: false,
        };
        let module = naga_compile::parse_wgsl(&self.source)?;
        Ok(naga_compile::to_spirv_with(&module, "main", options)?.0)
    }
}

/// A storage buffer of a [`Plan`].
#[non_exhaustive]
pub struct PlanBuffer {
    /// In bytes, a multiple of 4.
    pub size: u64,
    /// What it holds before the first run, of `size` bytes: weights, which no dispatch writes, or
    /// values computed from constants. Without any, its first contents do not matter.
    pub data: Option<Vec<u8>>,
}

/// One dispatch of a [`Plan`].
#[non_exhaustive]
pub struct PlanDispatch {
    /// The operator, its sizes and the node's name.
    pub label: String,
    /// Index in [`Plan::shaders`].
    pub shader: usize,
    /// Indices in [`Plan::buffers`], one for each binding. The last is the one it writes.
    pub buffers: Vec<usize>,
    /// At most 65535 along each dimension.
    pub groups: [u32; 3],
}

/// An input or an output of a [`Plan`]: 4 bytes an element, in ONNX order, from the start of its
/// buffer.
#[non_exhaustive]
pub struct PlanTensor {
    pub name: String,
    /// Index in [`Plan::buffers`].
    pub buffer: usize,
    pub shape: Vec<usize>,
    /// [`ElementType::Float32`], or [`ElementType::Int32`] also where the model has int64.
    pub element_type: ElementType,
}

/// The buffers made so far.
#[derive(Default)]
struct Buffers {
    all: Vec<PlanBuffer>,
    of: HashMap<graph::ValueId, usize>,
}

impl Buffers {
    fn add(&mut self, size: u64, data: Option<Vec<u8>>) -> usize {
        // A tensor of no elements still has a buffer, of one zero.
        let data = data.map(|mut data| {
            data.resize(size as usize, 0);
            data
        });
        self.all.push(PlanBuffer { size, data });
        self.all.len() - 1
    }

    fn value(
        &mut self,
        graph: &graph::Graph,
        storage: &[graph::ValueId],
        value: graph::ValueId,
    ) -> Result<usize> {
        let root = storage[value];
        if let Some(index) = self.of.get(&root) {
            return Ok(*index);
        }
        let size = buffer_bytes(graph.shape(root), u64::from(u32::MAX), || {
            format!("ONNX tensor {:?}", graph.values[root].name)
        })?;
        let data = graph.values[root].data.as_ref().map(words);
        let index = self.add(size, data);
        self.of.insert(root, index);
        Ok(index)
    }
}

impl Plan {
    /// Compiles `model`. Fails as [`Session::new`](super::Session::new) does, for a device that
    /// binds buffers of up to 4 GiB: the caller checks the limits of its own.
    pub fn new(model: &Model, options: Options) -> Result<Plan> {
        let mut graph = graph::lower(&proto::parse_model(&model.bytes)?)?;
        let storage = passes::prepare(&mut graph, options.shapes())?;
        no_boolean_outputs(&graph)?;
        let graph = &graph;
        let mut buffers = Buffers::default();
        let mut shaders = Vec::new();
        let mut shader_of: HashMap<String, usize> = HashMap::new();
        let mut dispatches = Vec::new();
        for node in &graph.nodes {
            graph.at.set(Some(node.source));
            for kernel in kernels::emit(graph, node)? {
                let mut bound = Vec::new();
                for operand in &kernel.reads {
                    bound.push(match operand {
                        Operand::Value(value) => buffers.value(graph, &storage, *value)?,
                        Operand::Constant { data, stride } => {
                            let size = buffer_bytes(&[data.len()], u64::from(u32::MAX), || {
                                format!("ONNX kernel {}: its weights", kernel.label)
                            })?;
                            buffers.add(size.max(u64::from(*stride)), Some(float_bytes(data)))
                        }
                    });
                }
                bound.push(buffers.value(graph, &storage, kernel.write)?);
                if kernel.groups.iter().any(|n| *n == 0 || *n > MOST_GROUPS) {
                    return Err(Error::Unsupported(format!(
                        "ONNX kernel {}: dispatch of {:?} groups, a plan has 1 to {MOST_GROUPS} a dimension",
                        kernel.label, kernel.groups
                    )));
                }
                let shader = *shader_of.entry(kernel.source).or_insert_with_key(|source| {
                    shaders.push(PlanShader {
                        source: source.clone(),
                    });
                    shaders.len() - 1
                });
                dispatches.push(PlanDispatch {
                    label: kernel.label,
                    shader,
                    buffers: bound,
                    groups: kernel.groups,
                });
            }
        }
        // What fails from here on is about no node.
        graph.at.set(None);
        let mut tensors = |values: &[graph::ValueId]| -> Result<Vec<PlanTensor>> {
            let tensor = |value: &graph::ValueId| {
                Ok(PlanTensor {
                    name: graph.values[*value].name.clone(),
                    buffer: buffers.value(graph, &storage, *value)?,
                    shape: graph.shape(*value).to_vec(),
                    element_type: match graph.element(*value) {
                        Some(graph::Element::I32) => ElementType::Int32,
                        _ => ElementType::Float32,
                    },
                })
            };
            values.iter().map(tensor).collect()
        };
        let inputs = tensors(&graph.inputs)?;
        let outputs = tensors(&graph.outputs)?;
        Ok(Plan {
            shaders,
            buffers: buffers.all,
            dispatches,
            inputs,
            outputs,
        })
    }
}

/// One dispatch between a texture and a tensor of a [`Plan`], for the engine that runs the plan:
/// what [`TextureToTensor`](super::TextureToTensor) and [`TensorToTexture`](super::TensorToTexture)
/// do on a device of this library.
#[non_exhaustive]
pub struct TexturePass {
    pub shader: PlanShader,
    pub groups: [u32; 3],
}

impl TexturePass {
    /// Writes a texture of width and height `picture` into an input: the sampled 2D texture (no
    /// sampler) is at binding 0, the input's buffer at binding 1. The values are taken as the
    /// shader reads them, red, green and blue: give a view that does not make sRGB linear. The
    /// YUV options of `desc` are not used. Also gives where the picture is in the input.
    pub fn to_tensor(
        picture: [u32; 2],
        tensor: &PlanTensor,
        desc: &TextureToTensorDesc,
    ) -> Result<(TexturePass, Placement)> {
        let (source, groups, placement) =
            image::plan_to_tensor(picture, tensor.element_type, &tensor.shape, desc)?;
        let shader = PlanShader { source };
        Ok((TexturePass { shader, groups }, placement))
    }

    /// Writes an output into a texture of its size, a storage image of `format`: the output's
    /// buffer is at binding 0, the texture at binding 1. The formats are those of
    /// [`TensorToTexture`](super::TensorToTexture). Also gives the texture's width and height.
    pub fn to_texture(
        tensor: &PlanTensor,
        format: Format,
        desc: &TensorToTextureDesc,
    ) -> Result<(TexturePass, [u32; 2])> {
        let (source, groups, size) =
            image::plan_to_texture(tensor.element_type, &tensor.shape, format, desc)?;
        let shader = PlanShader { source };
        Ok((TexturePass { shader, groups }, size))
    }
}
