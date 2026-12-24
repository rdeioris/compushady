//! The browser's WebGPU objects, as far as the backend calls them (`navigator.gpu` and what it
//! makes). Descriptors are plain JS objects built with [`obj`]. Calls that can throw (bad
//! descriptors, mapping) are `catch`: the error comes back as `Err`.
//!
//! Every GPU object lives on the one thread of the page or worker that made it: the backend's
//! structs holding them are `Send + Sync` only because wasm32 without atomics has one thread, or,
//! with the feature `web-threads`, because the program keeps them on it.

use js_sys::{Array, Object, Promise};
use wasm_bindgen::prelude::*;

#[cfg(all(target_feature = "atomics", not(feature = "web-threads")))]
compile_error!("wasm with `atomics` needs compushady's feature `web-threads`, a promise: a device and all it makes stay on the thread that made it, dropped there too");

/// `GPUIndexFormat`: crosses to JS as a number, where a `&str` is decoded at every call.
#[wasm_bindgen]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuIndexFormat {
    Uint16 = "uint16",
    Uint32 = "uint32",
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(extends = Object, js_name = GPU)]
    #[derive(Clone, Debug)]
    pub type Gpu;
    #[wasm_bindgen(method, js_name = requestAdapter)]
    pub fn request_adapter(this: &Gpu, options: &Object) -> Promise;
    #[wasm_bindgen(method, js_name = getPreferredCanvasFormat)]
    pub fn preferred_canvas_format(this: &Gpu) -> String;
    #[wasm_bindgen(method, getter, js_name = wgslLanguageFeatures)]
    pub fn wgsl_language_features(this: &Gpu) -> js_sys::Set;

    #[wasm_bindgen(extends = Object, js_name = GPUAdapter)]
    #[derive(Clone, Debug)]
    pub type GpuAdapter;
    #[wasm_bindgen(method, getter)]
    pub fn features(this: &GpuAdapter) -> js_sys::Set;
    #[wasm_bindgen(method, getter)]
    pub fn limits(this: &GpuAdapter) -> Object;
    #[wasm_bindgen(method, getter)]
    pub fn info(this: &GpuAdapter) -> Object;
    #[wasm_bindgen(method, js_name = requestDevice)]
    pub fn request_device(this: &GpuAdapter, desc: &Object) -> Promise;

    #[wasm_bindgen(extends = Object, js_name = GPUDevice)]
    #[derive(Clone, Debug)]
    pub type GpuDevice;
    #[wasm_bindgen(method, getter)]
    pub fn queue(this: &GpuDevice) -> GpuQueue;
    #[wasm_bindgen(method, getter)]
    pub fn features(this: &GpuDevice) -> js_sys::Set;
    #[wasm_bindgen(method, getter)]
    pub fn limits(this: &GpuDevice) -> Object;
    #[wasm_bindgen(method, getter)]
    pub fn lost(this: &GpuDevice) -> Promise;
    #[wasm_bindgen(method, setter)]
    pub fn set_onuncapturederror(this: &GpuDevice, f: Option<&js_sys::Function>);
    #[wasm_bindgen(method)]
    pub fn destroy(this: &GpuDevice);
    #[wasm_bindgen(method, catch, js_name = createBuffer)]
    pub fn create_buffer(this: &GpuDevice, desc: &Object) -> Result<GpuBuffer, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createTexture)]
    pub fn create_texture(this: &GpuDevice, desc: &Object) -> Result<GpuTexture, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createSampler)]
    pub fn create_sampler(this: &GpuDevice, desc: &Object) -> Result<GpuSampler, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createBindGroupLayout)]
    pub fn create_bind_group_layout(this: &GpuDevice, desc: &Object) -> Result<GpuBindGroupLayout, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createPipelineLayout)]
    pub fn create_pipeline_layout(this: &GpuDevice, desc: &Object) -> Result<GpuPipelineLayout, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createBindGroup)]
    pub fn create_bind_group(this: &GpuDevice, desc: &Object) -> Result<GpuBindGroup, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createShaderModule)]
    pub fn create_shader_module(this: &GpuDevice, desc: &Object) -> Result<GpuShaderModule, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createComputePipeline)]
    pub fn create_compute_pipeline(this: &GpuDevice, desc: &Object) -> Result<GpuComputePipeline, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createRenderPipeline)]
    pub fn create_render_pipeline(this: &GpuDevice, desc: &Object) -> Result<GpuRenderPipeline, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createCommandEncoder)]
    pub fn create_command_encoder(this: &GpuDevice) -> Result<GpuCommandEncoder, JsValue>;
    #[wasm_bindgen(method, catch, js_name = createQuerySet)]
    pub fn create_query_set(this: &GpuDevice, desc: &Object) -> Result<GpuQuerySet, JsValue>;

    #[wasm_bindgen(extends = Object, js_name = GPUQueue)]
    #[derive(Clone, Debug)]
    pub type GpuQueue;
    #[wasm_bindgen(method, catch)]
    pub fn submit(this: &GpuQueue, buffers: &Array) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = writeBuffer)]
    pub fn write_buffer(this: &GpuQueue, buffer: &GpuBuffer, offset: f64, data: &[u8]) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyExternalImageToTexture)]
    pub fn copy_external_image_to_texture(this: &GpuQueue, source: &Object, destination: &Object, size: &Array) -> Result<(), JsValue>;
    #[wasm_bindgen(method, js_name = onSubmittedWorkDone)]
    pub fn on_submitted_work_done(this: &GpuQueue) -> Promise;

    #[wasm_bindgen(extends = Object, js_name = GPUBuffer)]
    #[derive(Clone, Debug)]
    pub type GpuBuffer;
    #[wasm_bindgen(method, js_name = mapAsync)]
    pub fn map_async(this: &GpuBuffer, mode: u32, offset: f64, size: f64) -> Promise;
    #[wasm_bindgen(method, catch, js_name = getMappedRange)]
    pub fn get_mapped_range(this: &GpuBuffer, offset: f64, size: f64) -> Result<js_sys::ArrayBuffer, JsValue>;
    #[wasm_bindgen(method)]
    pub fn unmap(this: &GpuBuffer);
    #[wasm_bindgen(method)]
    pub fn destroy(this: &GpuBuffer);
    #[wasm_bindgen(method, setter)]
    pub fn set_label(this: &GpuBuffer, label: &str);

    #[wasm_bindgen(extends = Object, js_name = GPUTexture)]
    #[derive(Clone, Debug)]
    pub type GpuTexture;
    #[wasm_bindgen(method, catch, js_name = createView)]
    pub fn create_view(this: &GpuTexture, desc: &Object) -> Result<GpuTextureView, JsValue>;
    #[wasm_bindgen(method)]
    pub fn destroy(this: &GpuTexture);
    #[wasm_bindgen(method, getter)]
    pub fn width(this: &GpuTexture) -> u32;
    #[wasm_bindgen(method, getter)]
    pub fn height(this: &GpuTexture) -> u32;
    #[wasm_bindgen(method, getter)]
    pub fn format(this: &GpuTexture) -> String;
    #[wasm_bindgen(method, getter)]
    pub fn usage(this: &GpuTexture) -> u32;
    #[wasm_bindgen(method, setter)]
    pub fn set_label(this: &GpuTexture, label: &str);

    #[wasm_bindgen(extends = Object, js_name = GPUTextureView)]
    #[derive(Clone, Debug)]
    pub type GpuTextureView;

    #[wasm_bindgen(extends = Object, js_name = GPUSampler)]
    #[derive(Clone, Debug)]
    pub type GpuSampler;

    #[wasm_bindgen(extends = Object, js_name = GPUBindGroupLayout)]
    #[derive(Clone, Debug)]
    pub type GpuBindGroupLayout;

    #[wasm_bindgen(extends = Object, js_name = GPUBindGroup)]
    #[derive(Clone, Debug)]
    pub type GpuBindGroup;

    #[wasm_bindgen(extends = Object, js_name = GPUPipelineLayout)]
    #[derive(Clone, Debug)]
    pub type GpuPipelineLayout;

    #[wasm_bindgen(extends = Object, js_name = GPUShaderModule)]
    #[derive(Clone, Debug)]
    pub type GpuShaderModule;

    #[wasm_bindgen(extends = Object, js_name = GPUComputePipeline)]
    #[derive(Clone, Debug)]
    pub type GpuComputePipeline;

    #[wasm_bindgen(extends = Object, js_name = GPURenderPipeline)]
    #[derive(Clone, Debug)]
    pub type GpuRenderPipeline;

    #[wasm_bindgen(extends = Object, js_name = GPUQuerySet)]
    #[derive(Clone, Debug)]
    pub type GpuQuerySet;
    #[wasm_bindgen(method)]
    pub fn destroy(this: &GpuQuerySet);

    #[wasm_bindgen(extends = Object, js_name = GPUCommandBuffer)]
    #[derive(Clone, Debug)]
    pub type GpuCommandBuffer;

    #[wasm_bindgen(extends = Object, js_name = GPUCommandEncoder)]
    #[derive(Clone, Debug)]
    pub type GpuCommandEncoder;
    #[wasm_bindgen(method, catch, js_name = beginComputePass)]
    pub fn begin_compute_pass(this: &GpuCommandEncoder, desc: &Object) -> Result<GpuComputePassEncoder, JsValue>;
    #[wasm_bindgen(method, catch, js_name = beginRenderPass)]
    pub fn begin_render_pass(this: &GpuCommandEncoder, desc: &Object) -> Result<GpuRenderPassEncoder, JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyBufferToBuffer)]
    pub fn copy_buffer_to_buffer(this: &GpuCommandEncoder, src: &GpuBuffer, src_offset: f64, dst: &GpuBuffer, dst_offset: f64, size: f64) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyBufferToTexture)]
    pub fn copy_buffer_to_texture(this: &GpuCommandEncoder, src: &Object, dst: &Object, size: &Object) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyTextureToBuffer)]
    pub fn copy_texture_to_buffer(this: &GpuCommandEncoder, src: &Object, dst: &Object, size: &Object) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = copyTextureToTexture)]
    pub fn copy_texture_to_texture(this: &GpuCommandEncoder, src: &Object, dst: &Object, size: &Object) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = clearBuffer)]
    pub fn clear_buffer(this: &GpuCommandEncoder, buffer: &GpuBuffer, offset: f64, size: f64) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = resolveQuerySet)]
    pub fn resolve_query_set(this: &GpuCommandEncoder, set: &GpuQuerySet, first: u32, count: u32, dst: &GpuBuffer, offset: f64) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch)]
    pub fn finish(this: &GpuCommandEncoder) -> Result<GpuCommandBuffer, JsValue>;
    #[wasm_bindgen(method, js_name = pushDebugGroup)]
    pub fn push_debug_group(this: &GpuCommandEncoder, name: &str);
    #[wasm_bindgen(method, js_name = popDebugGroup)]
    pub fn pop_debug_group(this: &GpuCommandEncoder);
    #[wasm_bindgen(method, js_name = insertDebugMarker)]
    pub fn insert_debug_marker(this: &GpuCommandEncoder, name: &str);

    #[wasm_bindgen(extends = Object, js_name = GPUComputePassEncoder)]
    #[derive(Clone, Debug)]
    pub type GpuComputePassEncoder;
    #[wasm_bindgen(method, js_name = setPipeline)]
    pub fn set_pipeline(this: &GpuComputePassEncoder, pipeline: &GpuComputePipeline);
    #[wasm_bindgen(method, js_name = setBindGroup)]
    pub fn set_bind_group(this: &GpuComputePassEncoder, index: u32, group: &GpuBindGroup, offsets: &Array);
    #[wasm_bindgen(method, catch, js_name = setImmediates)]
    pub fn set_immediates(this: &GpuComputePassEncoder, offset: u32, data: &[u8]) -> Result<(), JsValue>;
    #[wasm_bindgen(method, js_name = dispatchWorkgroups)]
    pub fn dispatch_workgroups(this: &GpuComputePassEncoder, x: u32, y: u32, z: u32);
    #[wasm_bindgen(method, js_name = dispatchWorkgroupsIndirect)]
    pub fn dispatch_workgroups_indirect(this: &GpuComputePassEncoder, buffer: &GpuBuffer, offset: f64);
    #[wasm_bindgen(method)]
    pub fn end(this: &GpuComputePassEncoder);
    #[wasm_bindgen(method, js_name = insertDebugMarker)]
    pub fn insert_debug_marker(this: &GpuComputePassEncoder, name: &str);

    #[wasm_bindgen(extends = Object, js_name = GPURenderPassEncoder)]
    #[derive(Clone, Debug)]
    pub type GpuRenderPassEncoder;
    #[wasm_bindgen(method, js_name = setPipeline)]
    pub fn set_pipeline(this: &GpuRenderPassEncoder, pipeline: &GpuRenderPipeline);
    #[wasm_bindgen(method, js_name = setBindGroup)]
    pub fn set_bind_group(this: &GpuRenderPassEncoder, index: u32, group: &GpuBindGroup);
    #[wasm_bindgen(method, js_name = setBindGroup)]
    pub fn set_bind_group_at(this: &GpuRenderPassEncoder, index: u32, group: &GpuBindGroup, offsets: &Array);
    #[wasm_bindgen(method, catch, js_name = setImmediates)]
    pub fn set_immediates(this: &GpuRenderPassEncoder, offset: u32, data: &[u8]) -> Result<(), JsValue>;
    #[wasm_bindgen(method, js_name = setViewport)]
    pub fn set_viewport(this: &GpuRenderPassEncoder, x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32);
    #[wasm_bindgen(method, js_name = setScissorRect)]
    pub fn set_scissor_rect(this: &GpuRenderPassEncoder, x: u32, y: u32, width: u32, height: u32);
    #[wasm_bindgen(method, js_name = setBlendConstant)]
    pub fn set_blend_constant(this: &GpuRenderPassEncoder, color: &Array);
    #[wasm_bindgen(method, js_name = setIndexBuffer)]
    pub fn set_index_buffer(this: &GpuRenderPassEncoder, buffer: &GpuBuffer, format: GpuIndexFormat, offset: f64);
    #[wasm_bindgen(method, js_name = setVertexBuffer)]
    pub fn set_vertex_buffer(this: &GpuRenderPassEncoder, slot: u32, buffer: &GpuBuffer, offset: f64);
    #[wasm_bindgen(method)]
    pub fn draw(this: &GpuRenderPassEncoder, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    #[wasm_bindgen(method, js_name = drawIndexed)]
    pub fn draw_indexed(this: &GpuRenderPassEncoder, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32);
    #[wasm_bindgen(method, js_name = drawIndirect)]
    pub fn draw_indirect(this: &GpuRenderPassEncoder, buffer: &GpuBuffer, offset: f64);
    #[wasm_bindgen(method, js_name = drawIndexedIndirect)]
    pub fn draw_indexed_indirect(this: &GpuRenderPassEncoder, buffer: &GpuBuffer, offset: f64);
    #[wasm_bindgen(method)]
    pub fn end(this: &GpuRenderPassEncoder);
    #[wasm_bindgen(method, js_name = pushDebugGroup)]
    pub fn push_debug_group(this: &GpuRenderPassEncoder, name: &str);
    #[wasm_bindgen(method, js_name = popDebugGroup)]
    pub fn pop_debug_group(this: &GpuRenderPassEncoder);
    #[wasm_bindgen(method, js_name = insertDebugMarker)]
    pub fn insert_debug_marker(this: &GpuRenderPassEncoder, name: &str);

    #[wasm_bindgen(extends = Object, js_name = GPUCanvasContext)]
    #[derive(Clone, Debug)]
    pub type GpuCanvasContext;
    #[wasm_bindgen(method, catch)]
    pub fn configure(this: &GpuCanvasContext, desc: &Object) -> Result<(), JsValue>;
    #[wasm_bindgen(method, catch, js_name = getCurrentTexture)]
    pub fn get_current_texture(this: &GpuCanvasContext) -> Result<GpuTexture, JsValue>;
}

/// The names a render pass is begun with, made once: each turned into a JS string every time
/// was most of what beginning a pass cost.
pub struct PassNames {
    pub view: JsValue,
    pub resolve_target: JsValue,
    pub load_op: JsValue,
    pub store_op: JsValue,
    pub clear_value: JsValue,
    pub depth_load_op: JsValue,
    pub depth_store_op: JsValue,
    pub depth_clear_value: JsValue,
    pub color_attachments: JsValue,
    pub depth_stencil_attachment: JsValue,
    pub load: JsValue,
    pub clear: JsValue,
    pub store: JsValue,
    pub discard: JsValue,
    /// The last clear colours, by their bits.
    colors: std::cell::RefCell<Vec<([u32; 4], Array)>>,
}

thread_local!(pub static PASS: PassNames = {
    let s = JsValue::from_str;
    PassNames {
        view: s("view"), resolve_target: s("resolveTarget"), load_op: s("loadOp"), store_op: s("storeOp"), clear_value: s("clearValue"),
        depth_load_op: s("depthLoadOp"), depth_store_op: s("depthStoreOp"), depth_clear_value: s("depthClearValue"),
        color_attachments: s("colorAttachments"), depth_stencil_attachment: s("depthStencilAttachment"),
        load: s("load"), clear: s("clear"), store: s("store"), discard: s("discard"),
        colors: Default::default(),
    }
});

impl PassNames {
    pub fn color(&self, c: [f32; 4]) -> Array {
        let bits = c.map(f32::to_bits);
        let mut kept = self.colors.borrow_mut();
        if let Some((_, a)) = kept.iter().find(|(b, _)| *b == bits) {
            return a.clone();
        }
        if kept.len() >= 16 {
            kept.remove(0);
        }
        let a = array(c.map(|x| x as f64));
        kept.push((bits, a.clone()));
        a
    }
}

/// `o[key] = value`.
pub fn set(o: &Object, key: &JsValue, value: &JsValue) {
    let _ = js_sys::Reflect::set(o, key, value);
}

/// GPUBufferUsage.
pub mod buffer_usage {
    pub const MAP_READ: u32 = 0x1;
    pub const COPY_SRC: u32 = 0x4;
    pub const COPY_DST: u32 = 0x8;
    pub const INDEX: u32 = 0x10;
    pub const VERTEX: u32 = 0x20;
    pub const UNIFORM: u32 = 0x40;
    pub const STORAGE: u32 = 0x80;
    pub const INDIRECT: u32 = 0x100;
}

/// GPUTextureUsage.
pub mod texture_usage {
    pub const COPY_SRC: u32 = 0x1;
    pub const COPY_DST: u32 = 0x2;
    pub const TEXTURE_BINDING: u32 = 0x4;
    pub const STORAGE_BINDING: u32 = 0x8;
    pub const RENDER_ATTACHMENT: u32 = 0x10;
}

/// GPUShaderStage.
pub mod stage {
    pub const VERTEX: u32 = 0x1;
    pub const FRAGMENT: u32 = 0x2;
    pub const COMPUTE: u32 = 0x4;
}

/// GPUMapMode.READ
pub const MAP_READ: u32 = 0x1;

/// A JS object of `entries`; `undefined` values are left out (WebIDL defaults).
pub fn obj(entries: &[(&str, JsValue)]) -> Object {
    let o = Object::new();
    for (k, v) in entries {
        if !v.is_undefined() {
            let _ = js_sys::Reflect::set(&o, &JsValue::from_str(k), v);
        }
    }
    o
}

/// A JS array of `items`.
pub fn array<T: Into<JsValue>>(items: impl IntoIterator<Item = T>) -> Array {
    items.into_iter().map(Into::into).collect()
}

/// `o[key]`, `undefined` when missing.
pub fn get(o: &JsValue, key: &str) -> JsValue {
    js_sys::Reflect::get(o, &JsValue::from_str(key)).unwrap_or(JsValue::UNDEFINED)
}

/// `o[key]` as a number, 0 when missing.
pub fn number(o: &JsValue, key: &str) -> f64 {
    get(o, key).as_f64().unwrap_or(0.0)
}

/// `o[key]` as a string, empty when missing.
pub fn string(o: &JsValue, key: &str) -> String {
    get(o, key).as_string().unwrap_or_default()
}

/// The message of a thrown value or rejection.
pub fn message(e: &JsValue) -> String {
    match e.dyn_ref::<js_sys::Error>() {
        Some(err) => String::from(err.message()),
        None => e.as_string().or_else(|| get(e, "message").as_string()).unwrap_or_else(|| format!("{e:?}")),
    }
}

/// `navigator.gpu`, in a window or a worker.
pub fn gpu() -> Option<Gpu> {
    let navigator = get(&js_sys::global(), "navigator");
    let gpu = get(&navigator, "gpu");
    (!gpu.is_undefined() && !gpu.is_null()).then(|| gpu.unchecked_into())
}

/// Run `done` with the outcome of `promise` once it settles.
pub fn on_settled(promise: Promise, done: impl FnOnce(Result<JsValue, JsValue>) + 'static) {
    wasm_bindgen_futures::spawn_local(async move { done(wasm_bindgen_futures::JsFuture::from(promise).await) });
}
