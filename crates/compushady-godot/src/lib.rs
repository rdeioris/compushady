//! compushady for Godot 4: a compiled ONNX model (`compushady::onnx::Plan`) on a RenderingDevice.

use std::collections::HashSet;

use compushady::onnx::{Model, Options, Plan, PlanDispatch};
use godot::classes::rendering_device::{ShaderStage, UniformType};
use godot::classes::{RdShaderSpirv, RdUniform, RenderingDevice};
use godot::prelude::*;

struct CompushadyExtension;

#[gdextension]
unsafe impl ExtensionLibrary for CompushadyExtension {}

struct Step {
    pipeline: Rid,
    uniforms: Rid,
    groups: [u32; 3],
    /// Whether it touches what a dispatch since the last barrier wrote, or writes what one read.
    barrier: bool,
}

/// Which dispatches need a barrier before them.
fn barriers(dispatches: &[PlanDispatch]) -> Vec<bool> {
    let mut written = HashSet::new();
    let mut read = HashSet::new();
    let mut needed = Vec::new();
    for dispatch in dispatches {
        let (write, reads) = dispatch.buffers.split_last().unwrap();
        let hazard = dispatch.buffers.iter().any(|b| written.contains(b)) || read.contains(write);
        if hazard {
            written.clear();
            read.clear();
        }
        written.insert(*write);
        read.extend(reads.iter().copied());
        needed.push(hazard);
    }
    needed
}

/// A model on a RenderingDevice, all of whose calls are made on the device's thread.
#[derive(GodotClass)]
#[class(no_init, base = RefCounted)]
struct OnnxRdSession {
    rd: Gd<RenderingDevice>,
    steps: Vec<Step>,
    buffers: Vec<Rid>,
    shaders: Vec<Rid>,
    plan: Plan,
}

#[godot_api]
impl OnnxRdSession {
    /// Null, and an error in the log, when the model cannot be compiled.
    #[func]
    fn create(
        rd: Gd<RenderingDevice>,
        model: PackedByteArray,
        shape: PackedInt64Array,
    ) -> Option<Gd<Self>> {
        let shape: Vec<usize> = shape.as_slice().iter().map(|d| *d as usize).collect();
        let plan = Model::load(model.as_slice()).and_then(|model| {
            let input = model.inputs()[0].name.clone();
            Plan::new(&model, Options::default().shape(&input, shape))
        });
        let mut plan = match plan {
            Ok(plan) => plan,
            Err(error) => {
                godot_error!("{error}");
                return None;
            }
        };
        let mut rd = rd;
        let buffers: Vec<Rid> = plan
            .buffers
            .iter_mut()
            .map(|buffer| match buffer.data.take() {
                Some(data) => {
                    let data = PackedByteArray::from(data);
                    rd.storage_buffer_create_ex(buffer.size as u32)
                        .data(&data)
                        .done()
                }
                None => rd.storage_buffer_create(buffer.size as u32),
            })
            .collect();
        let mut shaders = Vec::new();
        let mut pipelines = Vec::new();
        for shader in &plan.shaders {
            let code = match shader.spirv() {
                Ok(code) => PackedByteArray::from(code),
                Err(error) => {
                    godot_error!("{error}");
                    return None;
                }
            };
            let mut spirv = RdShaderSpirv::new_gd();
            spirv.set_stage_bytecode(ShaderStage::COMPUTE, &code);
            let shader = rd.shader_create_from_spirv(&spirv);
            shaders.push(shader);
            pipelines.push(rd.compute_pipeline_create(shader));
        }
        let barriers = barriers(&plan.dispatches);
        let steps = plan
            .dispatches
            .iter()
            .zip(barriers)
            .map(|(dispatch, barrier)| {
                let mut uniforms = Array::new();
                for (binding, buffer) in dispatch.buffers.iter().enumerate() {
                    let mut uniform = RdUniform::new_gd();
                    uniform.set_uniform_type(UniformType::STORAGE_BUFFER);
                    uniform.set_binding(binding as i32);
                    uniform.add_id(buffers[*buffer]);
                    uniforms.push(&uniform);
                }
                Step {
                    pipeline: pipelines[dispatch.shader],
                    uniforms: rd.uniform_set_create(&uniforms, shaders[dispatch.shader], 0),
                    groups: dispatch.groups,
                    barrier,
                }
            })
            .collect();
        Some(Gd::from_object(OnnxRdSession {
            rd,
            steps,
            buffers,
            shaders,
            plan,
        }))
    }

    #[func]
    fn dispatch_count(&self) -> i64 {
        self.steps.len() as i64
    }

    #[func]
    fn input_buffer(&self, index: i64) -> Rid {
        self.buffers[self.plan.inputs[index as usize].buffer]
    }

    #[func]
    fn output_count(&self) -> i64 {
        self.plan.outputs.len() as i64
    }

    #[func]
    fn output_buffer(&self, index: i64) -> Rid {
        self.buffers[self.plan.outputs[index as usize].buffer]
    }

    /// Records up to `count` dispatches from `first` on.
    #[func]
    fn record(&mut self, first: i64, count: i64) {
        let first = first as usize;
        let last = self.steps.len().min(first + count as usize);
        let rd = &mut self.rd;
        let list = rd.compute_list_begin();
        for (index, step) in self.steps[first..last].iter().enumerate() {
            if index > 0 && step.barrier {
                rd.compute_list_add_barrier(list);
            }
            rd.compute_list_bind_compute_pipeline(list, step.pipeline);
            rd.compute_list_bind_uniform_set(list, step.uniforms, 0);
            let [x, y, z] = step.groups;
            rd.compute_list_dispatch(list, x, y, z);
        }
        rd.compute_list_end();
    }

    /// Frees what it made on the device, which must happen before the device goes.
    #[func]
    fn free_all(&mut self) {
        // The pipelines and the uniform sets go with the shaders and the buffers.
        for rid in self.shaders.drain(..).chain(self.buffers.drain(..)) {
            self.rd.free_rid(rid);
        }
        self.steps.clear();
    }
}
