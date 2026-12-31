//! A compiled model on Godot's RenderingDevice.
//!
//! The device's calls are for the thread that renders, which `rendering/driver/threads/thread_model`
//! may make another one than the main thread: `on_render_thread`. Compiling shaders and pipelines
//! is allowed on any thread, and that of the pipelines does not hold up the others.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use compushady::Format;
use compushady::onnx::{
    ElementType, Model, Options, Plan, PlanDispatch, PlanShader, PlanTensor, TensorToTextureDesc,
    TexturePass, TextureToTensorDesc,
};
use godot::classes::rendering_device::{DataFormat, ShaderStage, TextureUsageBits, UniformType};
use godot::classes::{
    RdShaderSpirv, RdTextureFormat, RdTextureView, RdUniform, RenderingDevice, RenderingServer,
};
use godot::prelude::*;

/// The bytes of weights uploaded in a frame, at least one buffer.
const UPLOAD: u64 = 16 << 20;

/// The device Godot draws with. None headless, and with the Compatibility renderer.
pub fn device() -> Option<Gd<RenderingDevice>> {
    RenderingServer::singleton().get_rendering_device()
}

/// Runs `f` where the device can be used: now, or later when another thread renders. In order.
/// Not at all when there is no device any more, as when the game quits.
pub fn on_render_thread(f: impl FnOnce(&mut Gd<RenderingDevice>) + Send + 'static) {
    let f = Mutex::new(Some(f));
    let call = Callable::from_sync_fn("compushady", move |_: &[&Variant]| {
        if let (Some(f), Some(mut rd)) = (f.lock().unwrap().take(), device()) {
            f(&mut rd);
        }
    });
    RenderingServer::singleton().call_on_render_thread(&call);
}

struct Pipeline {
    shader: Rid,
    pipeline: Rid,
}

fn pipeline(
    rd: &mut Gd<RenderingDevice>,
    shader: &PlanShader,
    what: &str,
) -> Result<Pipeline, String> {
    let code = shader.spirv().map_err(|error| error.to_string())?;
    let mut spirv = RdShaderSpirv::new_gd();
    spirv.set_stage_bytecode(ShaderStage::COMPUTE, &PackedByteArray::from(code));
    let shader = rd.shader_create_from_spirv_ex(&spirv).name(what).done();
    if shader.is_invalid() {
        return Err(format!("Godot does not take the shader of {what}"));
    }
    let pipeline = rd.compute_pipeline_create(shader);
    if pipeline.is_invalid() {
        rd.free_rid(shader);
        return Err(format!("Godot makes no pipeline of {what}"));
    }
    Ok(Pipeline { shader, pipeline })
}

fn uniforms(rd: &mut Gd<RenderingDevice>, bound: &[(UniformType, Rid)], shader: Rid) -> Rid {
    let mut all = Array::new();
    for (binding, (kind, rid)) in bound.iter().enumerate() {
        let mut uniform = RdUniform::new_gd();
        uniform.set_uniform_type(*kind);
        uniform.set_binding(binding as i32);
        uniform.add_id(*rid);
        all.push(&uniform);
    }
    rd.uniform_set_create(&all, shader, 0)
}

/// Which dispatches touch what one since the last barrier wrote, or write what one read.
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

struct Step {
    pipeline: Rid,
    uniforms: Rid,
    groups: [u32; 3],
    barrier: bool,
}

/// What a run writes into one input.
pub enum Input {
    Bytes(Vec<u8>),
    /// Four channels, bytes or floats.
    Pixels(crate::tensor::Pixels, TextureToTensorDesc),
    /// A texture of the RenderingServer.
    Texture(Rid, TextureToTensorDesc),
}

/// The pass from a picture of one size to an input.
struct PictureIn {
    size: [u32; 2],
    desc: TextureToTensorDesc,
    pipeline: Pipeline,
    groups: [u32; 3],
    /// Of the texture last read.
    uniforms: Option<(Rid, Rid)>,
}

/// The texture an Image is uploaded into.
struct Upload {
    size: [u32; 2],
    float: bool,
    texture: Rid,
}

struct PictureOut {
    texture: Rid,
    pipeline: Pipeline,
    uniforms: Rid,
    groups: [u32; 3],
}

/// Why a model does not run on the GPU.
pub enum Refusal {
    /// The CPU may.
    Unsupported(String),
    Error(String),
    Cancelled,
}

pub struct Gpu {
    plan: Plan,
    pipelines: Vec<Pipeline>,
    buffers: Vec<Rid>,
    steps: Vec<Step>,
    pictures: HashMap<usize, PictureIn>,
    uploads: HashMap<usize, Upload>,
    textures: Vec<PictureOut>,
}

impl Gpu {
    /// The slow part: on a thread of its own. `cancelled` stops it at the next shader.
    pub fn compile(
        model: &Model,
        shapes: &[(String, Vec<usize>)],
        cancelled: &AtomicBool,
    ) -> Result<Gpu, Refusal> {
        let mut options = Options::default();
        for (name, shape) in shapes {
            options = options.shape(name, shape.clone());
        }
        let plan = Plan::new(model, options).map_err(|error| match error {
            compushady::Error::Unsupported(what) => Refusal::Unsupported(what),
            error => Refusal::Error(error.to_string()),
        })?;
        let mut rd = device().ok_or(Refusal::Cancelled)?;
        // Dropped on an error, it frees what there is.
        let mut gpu = Gpu {
            plan,
            pipelines: Vec::new(),
            buffers: Vec::new(),
            steps: Vec::new(),
            pictures: HashMap::new(),
            uploads: HashMap::new(),
            textures: Vec::new(),
        };
        for shader in &gpu.plan.shaders {
            if cancelled.load(Ordering::Relaxed) {
                return Err(Refusal::Cancelled);
            }
            let made = pipeline(&mut rd, shader, "an ONNX kernel").map_err(Refusal::Error)?;
            gpu.pipelines.push(made);
        }
        Ok(gpu)
    }

    pub fn outputs(&self) -> &[PlanTensor] {
        &self.plan.outputs
    }

    pub fn dispatches(&self) -> usize {
        self.plan.dispatches.len()
    }

    /// Creates the buffers, of a frame's worth of weights or all. Whether that was the last.
    pub fn upload(&mut self, rd: &mut Gd<RenderingDevice>, all: bool) -> Result<bool, String> {
        // A frame may ask again before it knows that the last one was enough.
        if !self.steps.is_empty() {
            return Ok(true);
        }
        let mut bytes = 0;
        while self.buffers.len() < self.plan.buffers.len() {
            let buffer = &mut self.plan.buffers[self.buffers.len()];
            let weights = buffer.data.is_some();
            if weights && !all && bytes > 0 && bytes + buffer.size > UPLOAD {
                return Ok(false);
            }
            let rid = match buffer.data.take() {
                Some(data) => {
                    bytes += buffer.size;
                    let data = PackedByteArray::from(data);
                    rd.storage_buffer_create_ex(buffer.size as u32)
                        .data(&data)
                        .done()
                }
                None => rd.storage_buffer_create(buffer.size as u32),
            };
            if rid.is_invalid() {
                return Err(format!("no GPU memory for {} bytes", buffer.size));
            }
            self.buffers.push(rid);
        }
        let barriers = barriers(&self.plan.dispatches);
        for (dispatch, barrier) in self.plan.dispatches.iter().zip(barriers) {
            let bound: Vec<_> = dispatch
                .buffers
                .iter()
                .map(|buffer| (UniformType::STORAGE_BUFFER, self.buffers[*buffer]))
                .collect();
            let made = &self.pipelines[dispatch.shader];
            let uniforms = uniforms(rd, &bound, made.shader);
            if uniforms.is_invalid() {
                return Err(format!(
                    "Godot does not bind the buffers of {}",
                    dispatch.label
                ));
            }
            self.steps.push(Step {
                pipeline: made.pipeline,
                uniforms,
                groups: dispatch.groups,
                barrier,
            });
        }
        Ok(true)
    }

    /// Writes input `index`, before the dispatches of a run.
    pub fn write(
        &mut self,
        rd: &mut Gd<RenderingDevice>,
        index: usize,
        input: Input,
    ) -> Result<(), String> {
        let (texture, desc) = match input {
            Input::Bytes(bytes) => {
                let buffer = self.buffers[self.plan.inputs[index].buffer];
                if !bytes.is_empty() {
                    let size = bytes.len() as u32;
                    rd.buffer_update(buffer, 0, size, &PackedByteArray::from(bytes));
                }
                return Ok(());
            }
            Input::Pixels(pixels, desc) => (self.uploaded(rd, index, pixels)?, desc),
            Input::Texture(rid, desc) => (
                RenderingServer::singleton().texture_get_rd_texture(rid),
                desc,
            ),
        };
        if texture.is_invalid() || !rd.texture_is_valid(texture) {
            return Err("a picture that is no texture of the GPU".into());
        }
        let format = rd
            .texture_get_format(texture)
            .ok_or("a texture without a format")?;
        let size = [format.get_width(), format.get_height()];
        let tensor = &self.plan.inputs[index];
        let same = |picture: &PictureIn| picture.size == size && picture.desc == desc;
        if !self.pictures.get(&index).is_some_and(same) {
            let (pass, _) =
                TexturePass::to_tensor(size, tensor, &desc).map_err(|error| error.to_string())?;
            let made = PictureIn {
                size,
                desc,
                pipeline: pipeline(rd, &pass.shader, "a picture's pass")?,
                groups: pass.groups,
                uniforms: None,
            };
            if let Some(old) = self.pictures.insert(index, made) {
                rd.free_rid(old.pipeline.shader);
            }
        }
        let picture = self.pictures.get_mut(&index).unwrap();
        // A set goes with its texture, whose RID may come back.
        let kept = picture
            .uniforms
            .filter(|(of, set)| *of == texture && rd.uniform_set_is_valid(*set));
        let set = match kept {
            Some((_, set)) => set,
            None => {
                if let Some((_, old)) = picture
                    .uniforms
                    .take()
                    .filter(|(_, set)| rd.uniform_set_is_valid(*set))
                {
                    rd.free_rid(old);
                }
                let bound = [
                    (UniformType::TEXTURE, texture),
                    (UniformType::STORAGE_BUFFER, self.buffers[tensor.buffer]),
                ];
                let set = uniforms(rd, &bound, picture.pipeline.shader);
                if set.is_invalid() {
                    return Err("a picture that shaders cannot read".into());
                }
                picture.uniforms = Some((texture, set));
                set
            }
        };
        dispatch(rd, picture.pipeline.pipeline, set, picture.groups);
        Ok(())
    }

    fn uploaded(
        &mut self,
        rd: &mut Gd<RenderingDevice>,
        index: usize,
        pixels: crate::tensor::Pixels,
    ) -> Result<Rid, String> {
        let bytes = PackedByteArray::from(pixels.bytes);
        if let Some(upload) = self.uploads.get(&index)
            && upload.size == pixels.size
            && upload.float == pixels.float
        {
            rd.texture_update(upload.texture, 0, &bytes);
            return Ok(upload.texture);
        }
        let format = if pixels.float {
            DataFormat::R32G32B32A32_SFLOAT
        } else {
            DataFormat::R8G8B8A8_UNORM
        };
        let usage = TextureUsageBits::SAMPLING_BIT | TextureUsageBits::CAN_UPDATE_BIT;
        let texture = texture(rd, pixels.size, format, usage)?;
        rd.texture_update(texture, 0, &bytes);
        let made = Upload {
            size: pixels.size,
            float: pixels.float,
            texture,
        };
        if let Some(old) = self.uploads.insert(index, made) {
            rd.free_rid(old.texture);
        }
        Ok(texture)
    }

    /// Records the dispatches from `first` on, at most `count`; after the last, the passes into
    /// textures.
    pub fn record(&self, rd: &mut Gd<RenderingDevice>, first: usize, count: usize) {
        let last = self.steps.len().min(first.saturating_add(count));
        if first < last {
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
        if last == self.steps.len() {
            for out in &self.textures {
                dispatch(rd, out.pipeline.pipeline, out.uniforms, out.groups);
            }
        }
    }

    /// The buffer of output `index`, and the bytes in it that are the output.
    pub fn output(&self, index: usize) -> (Rid, u32) {
        let tensor = &self.plan.outputs[index];
        let count: usize = tensor.shape.iter().product();
        (self.buffers[tensor.buffer], 4 * count as u32)
    }

    /// A texture that every run writes output `index` into. Its RID, of the RenderingDevice, is
    /// good until this is dropped.
    pub fn add_texture(
        &mut self,
        rd: &mut Gd<RenderingDevice>,
        index: usize,
        desc: &TensorToTextureDesc,
    ) -> Result<Rid, String> {
        let tensor = &self.plan.outputs[index];
        let (pass, size) = TexturePass::to_texture(tensor, Format::R8G8B8A8_UNORM, desc)
            .map_err(|error| error.to_string())?;
        let pipeline = pipeline(rd, &pass.shader, "a pass into a texture")?;
        let usage = TextureUsageBits::SAMPLING_BIT
            | TextureUsageBits::STORAGE_BIT
            | TextureUsageBits::CAN_COPY_FROM_BIT;
        let texture = match texture(rd, size, DataFormat::R8G8B8A8_UNORM, usage) {
            Ok(texture) => texture,
            Err(error) => {
                rd.free_rid(pipeline.shader);
                return Err(error);
            }
        };
        let bound = [
            (UniformType::STORAGE_BUFFER, self.buffers[tensor.buffer]),
            (UniformType::IMAGE, texture),
        ];
        let uniforms = uniforms(rd, &bound, pipeline.shader);
        self.textures.push(PictureOut {
            texture,
            pipeline,
            uniforms,
            groups: pass.groups,
        });
        if uniforms.is_invalid() {
            return Err("Godot does not bind the texture".into());
        }
        Ok(texture)
    }
}

fn dispatch(rd: &mut Gd<RenderingDevice>, pipeline: Rid, uniforms: Rid, [x, y, z]: [u32; 3]) {
    let list = rd.compute_list_begin();
    rd.compute_list_bind_compute_pipeline(list, pipeline);
    rd.compute_list_bind_uniform_set(list, uniforms, 0);
    rd.compute_list_dispatch(list, x, y, z);
    rd.compute_list_end();
}

fn texture(
    rd: &mut Gd<RenderingDevice>,
    [w, h]: [u32; 2],
    data: DataFormat,
    usage: TextureUsageBits,
) -> Result<Rid, String> {
    let mut format = RdTextureFormat::new_gd();
    format.set_width(w);
    format.set_height(h);
    format.set_format(data);
    format.set_usage_bits(usage);
    if usage.is_set(TextureUsageBits::STORAGE_BIT) {
        // Texture2DRD makes a view of the other kind too.
        format.add_shareable_format(DataFormat::R8G8B8A8_UNORM);
        format.add_shareable_format(DataFormat::R8G8B8A8_SRGB);
    }
    let texture = rd.texture_create(&format, &RdTextureView::new_gd());
    if texture.is_invalid() {
        return Err(format!("no GPU memory for a texture of {w}x{h}"));
    }
    Ok(texture)
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // Pipelines and uniform sets go with the shaders, the buffers and the textures.
        let mut rids: Vec<Rid> = self.pipelines.drain(..).map(|made| made.shader).collect();
        rids.extend(self.pictures.drain().map(|(_, made)| made.pipeline.shader));
        for out in self.textures.drain(..) {
            rids.extend([out.pipeline.shader, out.texture]);
        }
        rids.extend(self.uploads.drain().map(|(_, made)| made.texture));
        rids.append(&mut self.buffers);
        if rids.is_empty() {
            return;
        }
        on_render_thread(move |rd| {
            for rid in rids {
                rd.free_rid(rid);
            }
        });
    }
}

/// What a buffer of the GPU gets for `array`: 32-bit floats or integers.
pub fn words(array: &compushady::onnx::Array, takes: ElementType) -> Result<Vec<u8>, String> {
    let wrong = || {
        format!(
            "a tensor of {}, the input takes {takes}",
            array.element_type()
        )
    };
    match (array.element_type(), takes) {
        (ElementType::Float32, ElementType::Float32) | (ElementType::Int32, ElementType::Int32) => {
            Ok(array.bytes().ok_or_else(wrong)?.to_vec())
        }
        (ElementType::Int64, ElementType::Int32) => {
            let mut bytes = Vec::new();
            for value in array.to_vec::<i64>().map_err(|_| wrong())? {
                let value = i32::try_from(value)
                    .map_err(|_| format!("{value}: the GPU has integers of 32 bits"))?;
                bytes.extend(value.to_le_bytes());
            }
            Ok(bytes)
        }
        _ => Err(wrong()),
    }
}

pub type Shared = Arc<Mutex<Gpu>>;
