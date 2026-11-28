//! WebAssembly bindings of compushady over WebGPU (wgpu's `webgpu` backend).
//!
//! This is the low level layer (like `_native` in Python): the npm package wraps it in the
//! Python-like API (`Buffer`, `Texture2D`, `Compute`, `wgsl.compile`, ...) in `js/compushady.js`.
//!
//! Browsers cannot block, so: devices come from `requestDevice()`, readbacks and fences return
//! promises, and `dispatch`/`copyTo` only queue work (the queue runs it in order, so a later
//! `readback` sees the results).

use std::future::Future;

use compushady as cs;
use js_sys::{Promise, Uint8Array};
use wasm_bindgen::prelude::*;

fn js_err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

fn to_value(e: JsError) -> JsValue {
    e.into()
}

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| web_sys::console::error_1(&format!("compushady panicked: {info}").into())));
}

/// Validation errors reported by WebGPU since the last check, as an `Err`.
fn check(device: &cs::Device) -> Result<(), JsError> {
    let messages = device.debug_messages();
    if messages.is_empty() { Ok(()) } else { Err(JsError::new(&messages.join("\n"))) }
}

/// Run `fut` as a promise, rejecting with pending WebGPU validation errors.
fn promise<T: Into<JsValue>>(device: &cs::Device, fut: impl Future<Output = cs::Result<T>> + 'static) -> Promise {
    let device = device.clone();
    wasm_bindgen_futures::future_to_promise(async move {
        let value = fut.await.map_err(js_err).map_err(to_value)?;
        check(&device).map_err(to_value)?;
        Ok(value.into())
    })
}

/// Open the GPU (the high performance WebGPU adapter).
#[wasm_bindgen(js_name = requestDevice)]
pub async fn request_device() -> Result<Device, JsError> {
    let inner = cs::Device::request_async(cs::BackendKind::Wgpu).await.map_err(js_err)?;
    Ok(Device { inner })
}

#[wasm_bindgen]
pub struct Device {
    inner: cs::Device,
}

#[wasm_bindgen]
impl Device {
    #[wasm_bindgen(getter)]
    pub fn name(&self) -> String {
        self.inner.info().name.clone()
    }

    #[wasm_bindgen(getter)]
    pub fn backend(&self) -> String {
        self.inner.backend().name().to_string()
    }

    /// WebGPU validation errors collected since the last call.
    #[wasm_bindgen(js_name = debugMessages)]
    pub fn debug_messages(&self) -> Vec<String> {
        self.inner.debug_messages()
    }

    /// A new, empty command list.
    #[wasm_bindgen(js_name = createCommandList)]
    pub fn create_command_list(&self) -> Result<CommandList, JsError> {
        Ok(CommandList { inner: Some(self.inner.create_command_list().map_err(js_err)?), device: self.inner.clone() })
    }

    #[wasm_bindgen(js_name = createBuffer)]
    pub fn create_buffer(&self, size: f64, heap_type: u32, stride: u32, format: u32) -> Result<Resource, JsError> {
        let heap_type = cs::HeapType::from_u32(heap_type).ok_or_else(|| JsError::new("invalid heap type"))?;
        let desc = cs::BufferDesc { size: size as u64, heap_type, stride, format: (format != 0).then_some(cs::Format(format)), sparse: false };
        Ok(Resource { inner: self.inner.create_buffer(desc).map_err(js_err)?, device: self.inner.clone() })
    }

    /// `dimension`: 1, 2 or 3.
    #[wasm_bindgen(js_name = createTexture)]
    pub fn create_texture(&self, dimension: u32, width: u32, height: u32, depth: u32, format: u32, slices: u32) -> Result<Resource, JsError> {
        let format = cs::Format(format);
        let desc = match dimension {
            1 => cs::TextureDesc::d1(width, format),
            2 => cs::TextureDesc::d2(width, height, format),
            3 => cs::TextureDesc::d3(width, height, depth, format),
            _ => return Err(JsError::new("invalid texture dimension")),
        }
        .with_slices(slices.max(1));
        Ok(Resource { inner: self.inner.create_texture(desc).map_err(js_err)?, device: self.inner.clone() })
    }

    #[wasm_bindgen(js_name = createSampler)]
    pub fn create_sampler(&self, address_u: u32, address_v: u32, address_w: u32, filter_min: u32, filter_mag: u32) -> Result<Sampler, JsError> {
        let address = |v| match v {
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            0 => Ok(cs::AddressMode::Wrap),
            _ => Err(JsError::new("invalid sampler address mode")),
        };
        let filter = |v| match v {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(JsError::new("invalid sampler filter")),
        };
        let desc = cs::SamplerDesc {
            address_mode_u: address(address_u)?,
            address_mode_v: address(address_v)?,
            address_mode_w: address(address_w)?,
            filter_min: filter(filter_min)?,
            filter_mag: filter(filter_mag)?,
        };
        Ok(Sampler { inner: self.inner.create_sampler(desc).map_err(js_err)? })
    }

    #[wasm_bindgen(js_name = createCompute)]
    pub fn create_compute(&self, shader: &Shader, bindings: &Bindings, push_size: u32, bindless: u32) -> Result<Compute, JsError> {
        let cbv: Vec<_> = bindings.cbv.iter().collect();
        let srv: Vec<_> = bindings.srv.iter().collect();
        let uav: Vec<_> = bindings.uav.iter().collect();
        let samplers: Vec<_> = bindings.samplers.iter().collect();
        let desc = cs::ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size, bindless, ..Default::default() };
        let inner = self.inner.create_compute(&shader.blob, desc).map_err(js_err)?;
        Ok(Compute { inner, device: self.inner.clone() })
    }

    /// A graphics pipeline drawing into the `rtv`/`dsv` targets of `bindings`.
    #[wasm_bindgen(js_name = createRasterizer)]
    pub fn create_rasterizer(&self, vs: &Shader, ps: &Shader, bindings: &Bindings, push_size: u32, wireframe: bool, ccw: bool) -> Result<Rasterizer, JsError> {
        let rtv: Vec<_> = bindings.rtv.iter().collect();
        let cbv: Vec<_> = bindings.cbv.iter().collect();
        let srv: Vec<_> = bindings.srv.iter().collect();
        let uav: Vec<_> = bindings.uav.iter().collect();
        let samplers: Vec<_> = bindings.samplers.iter().collect();
        let desc = cs::RasterizerDesc { rtv: &rtv, dsv: bindings.dsv.as_ref(), cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size, wireframe, ccw, ..Default::default() };
        let inner = self.inner.create_rasterizer(&vs.blob, &ps.blob, desc).map_err(js_err)?;
        Ok(Rasterizer { inner, device: self.inner.clone() })
    }

    /// A swapchain presenting to an `HTMLCanvasElement` (or `OffscreenCanvas`) of `width` x `height`.
    #[wasm_bindgen(js_name = createSwapchain)]
    pub fn create_swapchain(&self, canvas: JsValue, format: u32, num_buffers: u32, width: u32, height: u32) -> Result<Swapchain, JsError> {
        // The handle points at the JsValue: box it so it stays put for the surface's lifetime.
        let canvas = Box::new(canvas);
        let ptr = std::ptr::NonNull::from(&*canvas).cast();
        let window = if canvas.is_instance_of::<web_sys::OffscreenCanvas>() {
            raw_window_handle::RawWindowHandle::WebOffscreenCanvas(raw_window_handle::WebOffscreenCanvasWindowHandle::new(ptr))
        } else if canvas.is_instance_of::<web_sys::HtmlCanvasElement>() {
            raw_window_handle::RawWindowHandle::WebCanvas(raw_window_handle::WebCanvasWindowHandle::new(ptr))
        } else {
            return Err(JsError::new("expected an HTMLCanvasElement or OffscreenCanvas"));
        };
        let display = raw_window_handle::RawDisplayHandle::Web(raw_window_handle::WebDisplayHandle::new());
        let desc = cs::SwapchainDesc { format: cs::Format(format), num_buffers: num_buffers.max(2), width, height };
        // SAFETY: the canvas JsValue is owned by the returned Swapchain, which owns the surface.
        let inner = unsafe { self.inner.create_swapchain(display, window, desc) }.map_err(js_err)?;
        Ok(Swapchain { inner, _canvas: canvas })
    }

    #[wasm_bindgen(js_name = compileWgsl)]
    pub fn compile_wgsl(&self, source: &str, entry_point: &str) -> Result<Shader, JsError> {
        let blob = cs::shaders::compile_wgsl(source, entry_point, self.inner.shader_binary_type()).map_err(js_err)?;
        Ok(Shader { blob })
    }

    #[wasm_bindgen(js_name = compileGlsl)]
    pub fn compile_glsl(&self, source: &str, entry_point: &str) -> Result<Shader, JsError> {
        let blob = cs::shaders::compile_glsl(source, entry_point, self.inner.shader_binary_type()).map_err(js_err)?;
        Ok(Shader { blob })
    }
}

/// A compiled shader.
#[wasm_bindgen]
pub struct Shader {
    blob: cs::ShaderBlob,
}

#[wasm_bindgen]
impl Shader {
    /// Precompiled SPIR-V following compushady's binding model.
    #[wasm_bindgen(js_name = fromSpirv)]
    pub fn from_spirv(code: &[u8]) -> Shader {
        Shader { blob: cs::ShaderBlob::spirv(code.to_vec()) }
    }

    #[wasm_bindgen(getter)]
    pub fn code(&self) -> Uint8Array {
        Uint8Array::from(&self.blob.code[..])
    }

    #[wasm_bindgen(getter, js_name = entryPoint)]
    pub fn entry_point(&self) -> Option<String> {
        self.blob.entry_point.clone()
    }
}

/// Resources and samplers of a `Compute` or `Rasterizer` (and a rasterizer's targets),
/// collected by reference.
#[wasm_bindgen]
#[derive(Default)]
pub struct Bindings {
    rtv: Vec<cs::Resource>,
    dsv: Option<cs::Resource>,
    cbv: Vec<cs::Resource>,
    srv: Vec<cs::Resource>,
    uav: Vec<cs::Resource>,
    samplers: Vec<cs::Sampler>,
}

#[wasm_bindgen]
impl Bindings {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Bindings {
        Self::default()
    }
    pub fn cbv(&mut self, r: &Resource) {
        self.cbv.push(r.inner.clone());
    }
    pub fn srv(&mut self, r: &Resource) {
        self.srv.push(r.inner.clone());
    }
    pub fn uav(&mut self, r: &Resource) {
        self.uav.push(r.inner.clone());
    }
    pub fn sampler(&mut self, s: &Sampler) {
        self.samplers.push(s.inner.clone());
    }
    pub fn rtv(&mut self, r: &Resource) {
        self.rtv.push(r.inner.clone());
    }
    pub fn dsv(&mut self, r: &Resource) {
        self.dsv = Some(r.inner.clone());
    }
}

/// A buffer or a texture.
#[wasm_bindgen]
pub struct Resource {
    inner: cs::Resource,
    device: cs::Device,
}

#[wasm_bindgen]
impl Resource {
    #[wasm_bindgen(getter)]
    pub fn size(&self) -> f64 {
        self.inner.size() as f64
    }
    #[wasm_bindgen(getter, js_name = heapSize)]
    pub fn heap_size(&self) -> f64 {
        self.inner.heap_size() as f64
    }
    #[wasm_bindgen(getter, js_name = heapType)]
    pub fn heap_type(&self) -> u32 {
        self.inner.info().heap_type as u32
    }
    #[wasm_bindgen(getter, js_name = rowPitch)]
    pub fn row_pitch(&self) -> u32 {
        self.inner.row_pitch()
    }
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.inner.info().width()
    }
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.info().height()
    }
    #[wasm_bindgen(getter)]
    pub fn depth(&self) -> u32 {
        self.inner.info().depth()
    }
    #[wasm_bindgen(getter)]
    pub fn slices(&self) -> u32 {
        self.inner.info().slices()
    }

    pub fn upload(&self, data: &[u8], offset: f64) -> Result<(), JsError> {
        self.inner.upload(data, offset as u64).map_err(js_err)
    }

    pub fn upload2d(&self, data: &[u8], pitch: u32, width: u32, height: u32, bytes_per_pixel: u32) -> Result<(), JsError> {
        self.inner.upload2d(data, pitch, width, height, bytes_per_pixel).map_err(js_err)
    }

    #[wasm_bindgen(js_name = uploadChunked)]
    pub fn upload_chunked(&self, data: &[u8], stride: u32, filler: &[u8]) -> Result<(), JsError> {
        self.inner.upload_chunked(data, stride, filler).map_err(js_err)
    }

    /// Resolves to a `Uint8Array` (`size == 0` reads up to the end).
    pub fn readback(&self, size: f64, offset: f64) -> Promise {
        let fut = self.inner.readback_async(size as u64, offset as u64);
        promise(&self.device, async move { fut.await.map(|v| JsValue::from(Uint8Array::from(&v[..]))) })
    }

    /// `region`: size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z,
    /// dst_x, dst_y, dst_z, src_slice, dst_slice (missing values are 0).
    #[wasm_bindgen(js_name = copyTo)]
    pub fn copy_to(&self, dst: &Resource, region: &[f64]) -> Result<(), JsError> {
        self.inner.copy_to(&dst.inner, &copy_region(region)).map_err(js_err)
    }

    #[wasm_bindgen(js_name = copyToSubmit)]
    pub fn copy_to_submit(&self, dst: &Resource, region: &[f64]) -> Result<Fence, JsError> {
        let inner = self.inner.copy_to_submit(&dst.inner, &copy_region(region)).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }
}

fn copy_region(r: &[f64]) -> cs::CopyRegion {
    let v = |i: usize| r.get(i).copied().unwrap_or(0.0);
    cs::CopyRegion {
        size: v(0) as u64,
        src_offset: v(1) as u64,
        dst_offset: v(2) as u64,
        width: v(3) as u32,
        height: v(4) as u32,
        depth: v(5) as u32,
        src_x: v(6) as u32,
        src_y: v(7) as u32,
        src_z: v(8) as u32,
        dst_x: v(9) as u32,
        dst_y: v(10) as u32,
        dst_z: v(11) as u32,
        src_slice: v(12) as u32,
        dst_slice: v(13) as u32,
        src_mip: v(14) as u32,
        dst_mip: v(15) as u32,
    }
}

#[wasm_bindgen]
pub struct Sampler {
    inner: cs::Sampler,
}

#[wasm_bindgen]
pub struct Compute {
    inner: cs::Compute,
    device: cs::Device,
}

#[wasm_bindgen]
impl Compute {
    /// Queue a dispatch (it runs before any later readback).
    pub fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<(), JsError> {
        self.inner.dispatch(x, y, z, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchSubmit)]
    pub fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence, JsError> {
        let inner = self.inner.dispatch_submit(x, y, z, push).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }

    #[wasm_bindgen(js_name = dispatchIndirect)]
    pub fn dispatch_indirect(&self, args: &Resource, offset: f64, push: &[u8]) -> Result<(), JsError> {
        self.inner.dispatch_indirect(&args.inner, offset as u64, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchIndirectSubmit)]
    pub fn dispatch_indirect_submit(&self, args: &Resource, offset: f64, push: &[u8]) -> Result<Fence, JsError> {
        let inner = self.inner.dispatch_indirect_submit(&args.inner, offset as u64, push).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }

    #[wasm_bindgen(js_name = bindCbv)]
    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_cbv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindSrv)]
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_srv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindUav)]
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_uav(index, &r.inner).map_err(js_err)
    }
}

#[wasm_bindgen]
pub struct Rasterizer {
    inner: cs::Rasterizer,
    device: cs::Device,
}

#[wasm_bindgen]
impl Rasterizer {
    /// Queue a draw of `vertex_count` vertices (a triangle list) `instance_count` times.
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<(), JsError> {
        self.inner.draw(vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawSubmit)]
    pub fn draw_submit(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Fence, JsError> {
        let inner = self.inner.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }

    /// Queue a clear of the render targets to `color` (r, g, b, a) and of the depth target to 1.
    pub fn clear(&self, color: &[f32]) -> Result<(), JsError> {
        self.inner.clear(rgba(color)).map_err(js_err)
    }

    #[wasm_bindgen(js_name = clearSubmit)]
    pub fn clear_submit(&self, color: &[f32]) -> Result<Fence, JsError> {
        let inner = self.inner.clear_submit(rgba(color)).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }

    #[wasm_bindgen(js_name = bindCbv)]
    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_cbv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindSrv)]
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_srv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindUav)]
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<(), JsError> {
        self.inner.bind_uav(index, &r.inner).map_err(js_err)
    }
}

fn rgba(c: &[f32]) -> [f32; 4] {
    let v = |i: usize| c.get(i).copied().unwrap_or(if i == 3 { 1.0 } else { 0.0 });
    [v(0), v(1), v(2), v(3)]
}

/// Many operations recorded, then submitted as one unit. Holds `None` once submitted.
#[wasm_bindgen]
pub struct CommandList {
    inner: Option<cs::CommandList>,
    device: cs::Device,
}

impl CommandList {
    fn list(&mut self) -> Result<&mut cs::CommandList, JsError> {
        self.inner.as_mut().ok_or_else(|| JsError::new("the command list was already submitted"))
    }
}

#[wasm_bindgen]
impl CommandList {
    pub fn dispatch(&mut self, compute: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<(), JsError> {
        self.list()?.dispatch(&compute.inner, x, y, z, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchIndirect)]
    pub fn dispatch_indirect(&mut self, compute: &Compute, args: &Resource, offset: f64, push: &[u8]) -> Result<(), JsError> {
        self.list()?.dispatch_indirect(&compute.inner, &args.inner, offset as u64, push).map_err(js_err)
    }

    pub fn draw(&mut self, r: &Rasterizer, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<(), JsError> {
        self.list()?.draw(&r.inner, vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndirect)]
    pub fn draw_indirect(&mut self, r: &Rasterizer, args: &Resource, offset: f64, draw_count: u32, stride: u32, push: &[u8]) -> Result<(), JsError> {
        let indirect = cs::DrawIndirect::multi(&args.inner, offset as u64, draw_count, stride);
        self.list()?.draw_indirect(&r.inner, indirect, push).map_err(js_err)
    }

    pub fn clear(&mut self, r: &Rasterizer, color: &[f32]) -> Result<(), JsError> {
        self.list()?.clear(&r.inner, rgba(color)).map_err(js_err)
    }

    /// `region` as in `Resource.copyTo`.
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &[f64]) -> Result<(), JsError> {
        self.list()?.copy(&src.inner, &dst.inner, &copy_region(region)).map_err(js_err)
    }

    /// Mark one resource (call once per resource): its next use waits for everything before it.
    pub fn barrier(&mut self, resource: &Resource) -> Result<(), JsError> {
        self.list()?.barrier(&[&resource.inner]).map_err(js_err)
    }

    /// Submit the list (it cannot be used afterwards); the fence completes with its work.
    pub fn submit(&mut self) -> Result<Fence, JsError> {
        let list = self.inner.take().ok_or_else(|| JsError::new("the command list was already submitted"))?;
        let inner = self.device.submit(list).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }
}

/// Completion of queued GPU work.
#[wasm_bindgen]
pub struct Fence {
    inner: cs::Fence,
    device: cs::Device,
}

#[wasm_bindgen]
impl Fence {
    #[wasm_bindgen(getter)]
    pub fn done(&self) -> bool {
        self.inner.is_done()
    }

    /// Resolves when the work has completed.
    pub fn wait(&self) -> Promise {
        let fence = self.inner.clone();
        promise(&self.device, async move { fence.await.map(|_| JsValue::UNDEFINED) })
    }
}

#[wasm_bindgen]
pub struct Swapchain {
    inner: cs::Swapchain,
    _canvas: Box<JsValue>,
}

#[wasm_bindgen]
impl Swapchain {
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        self.inner.width()
    }
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        self.inner.height()
    }
    /// Copy (or convert) `texture` to the canvas at `(x, y)` and present it.
    pub fn present(&self, texture: &Resource, x: u32, y: u32) -> Result<(), JsError> {
        self.inner.present(&texture.inner, x, y).map_err(js_err)
    }
}
