//! WebAssembly bindings of compushady over the browser's WebGPU (the `webgpu` backend).
//!
//! This is the low level layer (like `_native` in Python): the npm package wraps it in the
//! Python-like API (`Buffer`, `Texture2D`, `Compute`, `wgsl.compile`, ...) in `js/compushady.js`.
//!
//! Browsers cannot block, so: devices come from `requestDevice()`, readbacks and fences return
//! promises, and `dispatch`/`copyTo` only queue work (the queue runs it in order, so a later
//! `readback` sees the results).

mod onnx;

use std::cell::{Cell, RefCell};
use std::future::{Future, IntoFuture, poll_fn};
use std::pin::Pin;
use std::rc::{Rc, Weak};
use std::task::Poll;

use compushady as cs;
use js_sys::{Promise, Uint8Array};
use wasm_bindgen::prelude::*;

fn js_error(s: &str) -> JsValue {
    js_sys::Error::new(s).into()
}

thread_local! {
    /// `DeviceLost` of js/compushady.js (registered at `init`).
    static DEVICE_LOST: RefCell<Option<js_sys::Function>> = const { RefCell::new(None) };
}

/// Register the `DeviceLost` class that lost-device errors are built from.
#[wasm_bindgen(js_name = setDeviceLostClass)]
pub fn set_device_lost_class(class: js_sys::Function) {
    DEVICE_LOST.with(|c| *c.borrow_mut() = Some(class));
}

/// An error for JS: `DeviceLost` (with `reason` and `report`) for a lost device.
fn js_err<E: std::fmt::Display + 'static>(e: E) -> JsValue {
    if let Some(cs::Error::DeviceLost { reason, report }) = (&e as &dyn std::any::Any).downcast_ref::<cs::Error>() {
        let report = match report {
            None => JsValue::NULL,
            Some(r) => {
                let o = js_sys::Object::new();
                let set = |k: &str, v: JsValue| {
                    let _ = js_sys::Reflect::set(&o, &k.into(), &v);
                };
                set("list", r.list.clone().into());
                set("openGroups", r.open_groups.iter().map(JsValue::from).collect::<js_sys::Array>().into());
                set("lastCompleted", r.last_completed.clone().map_or(JsValue::NULL, JsValue::from));
                set("faultAddress", r.fault_address.map_or(JsValue::NULL, |a| js_sys::BigInt::from(a).into()));
                set("faultResources", r.fault_resources.iter().map(JsValue::from).collect::<js_sys::Array>().into());
                set("details", r.details.clone().into());
                set(
                    "queue",
                    match r.queue {
                        cs::QueueKind::Main => "main",
                        cs::QueueKind::Compute => "compute",
                        cs::QueueKind::Copy => "copy",
                    }
                    .into(),
                );
                o.into()
            }
        };
        if let Some(class) = DEVICE_LOST.with(|c| c.borrow().clone()) {
            let args = js_sys::Array::of3(&e.to_string().into(), &reason.into(), &report);
            if let Ok(v) = js_sys::Reflect::construct(&class, &args) {
                return v;
            }
        }
    }
    js_error(&e.to_string())
}

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| web_sys::console::error_1(&format!("compushady panicked: {info}").into())));
}

/// The browser's errors of a device, counted for who has to know of them also when others take them.
struct Errors {
    device: cs::Device,
    count: Cell<u32>,
    last: RefCell<String>,
}

thread_local! {
    static WATCHED: RefCell<Vec<Weak<Errors>>> = const { RefCell::new(Vec::new()) };
}

impl Errors {
    fn watch(device: &cs::Device) -> Rc<Errors> {
        let errors = Rc::new(Errors { device: device.clone(), count: Cell::new(0), last: RefCell::default() });
        WATCHED.with_borrow_mut(|watched| {
            watched.retain(|w| w.strong_count() > 0);
            watched.push(Rc::downgrade(&errors));
        });
        errors
    }
}

/// The messages of `device` since the last call. All of this crate takes them here.
fn take_messages(device: &cs::Device) -> Vec<String> {
    let messages = device.debug_messages();
    if !messages.is_empty() {
        let watched = WATCHED.with_borrow(|watched| watched.iter().filter_map(Weak::upgrade).collect::<Vec<_>>());
        for errors in watched.iter().filter(|errors| errors.device.same(device)) {
            errors.count.set(errors.count.get() + 1);
            errors.last.replace(messages.join("\n"));
        }
    }
    messages
}

/// Validation errors reported by WebGPU since the last check, as an `Err`. A loss among them
/// is made sticky first: the error is then a `DeviceLost`, and `isLost` turns true.
fn check(device: &cs::Device) -> Result<(), JsValue> {
    let messages = take_messages(device);
    if messages.is_empty() {
        return Ok(());
    }
    if messages.iter().any(|m| m.starts_with("device lost")) {
        device.poll_lost().map_err(js_err)?;
    }
    Err(js_error(&messages.join("\n")))
}

/// Run `fut` as a promise, rejecting with pending WebGPU validation errors.
fn promise<T: Into<JsValue>>(device: &cs::Device, fut: impl Future<Output = cs::Result<T>> + 'static) -> Promise {
    let device = device.clone();
    wasm_bindgen_futures::future_to_promise(async move {
        let value = fut.await.map_err(js_err)?;
        check(&device)?;
        Ok(value.into())
    })
}

/// Open the GPU: `backend` `"webgpu"` (the high performance adapter) or `"webgl2"`; by default
/// WebGPU, and WebGL2 where the browser has no WebGPU (or no adapter). `breadcrumbs` turns on
/// the device-lost report (there is no environment in a browser to ask for it).
#[wasm_bindgen(js_name = requestDevice)]
pub async fn request_device(breadcrumbs: Option<bool>, backend: Option<String>) -> Result<Device, JsValue> {
    let options = cs::BackendOptions { breadcrumbs: breadcrumbs.unwrap_or(false), ..Default::default() };
    let inner = match backend.as_deref() {
        Some(name) => {
            let kind = cs::BackendKind::from_name(name).filter(|k| matches!(k, cs::BackendKind::WebGpu | cs::BackendKind::WebGl2));
            let kind = kind.ok_or_else(|| js_error(&format!("unknown backend {name:?} (webgpu or webgl2)")))?;
            cs::Device::request_async_with(kind, options).await.map_err(js_err)?
        }
        None => match cs::Device::request_async_with(cs::BackendKind::WebGpu, options).await {
            Ok(d) => d,
            Err(webgpu) => cs::Device::request_async_with(cs::BackendKind::WebGl2, options)
                .await
                .map_err(|webgl2| js_error(&format!("no WebGPU ({webgpu}) and no WebGL2 ({webgl2})")))?,
        },
    };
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

    /// Compute pipelines (false on WebGL2, which only rasterizes).
    #[wasm_bindgen(getter)]
    pub fn compute(&self) -> bool {
        self.inner.capabilities().compute
    }

    /// WebGPU validation errors collected since the last call.
    #[wasm_bindgen(js_name = debugMessages)]
    pub fn debug_messages(&self) -> Vec<String> {
        take_messages(&self.inner)
    }

    /// `count` timestamp slots (`Unsupported` where the device has no timestamps).
    #[wasm_bindgen(js_name = createTimestamps)]
    pub fn create_timestamps(&self, count: u32) -> Result<Timestamps, JsValue> {
        Ok(Timestamps { inner: self.inner.create_timestamps(count).map_err(js_err)? })
    }

    /// Nanoseconds per tick of resolved timestamps (0 without timestamps).
    #[wasm_bindgen(getter, js_name = timestampPeriodNs)]
    pub fn timestamp_period_ns(&self) -> f64 {
        self.inner.timestamp_period_ns()
    }

    #[wasm_bindgen(getter, js_name = hasTimestamps)]
    pub fn has_timestamps(&self) -> bool {
        self.inner.capabilities().timestamps
    }

    /// 64-bit integer atomics on storage buffers (always false in browsers).
    #[wasm_bindgen(getter, js_name = hasInt64Atomics)]
    pub fn has_int64_atomics(&self) -> bool {
        self.inner.capabilities().int64_atomics
    }

    /// 64-bit integer atomics on group-shared memory too (always false in browsers).
    #[wasm_bindgen(getter, js_name = hasInt64AtomicsShared)]
    pub fn has_int64_atomics_shared(&self) -> bool {
        self.inner.capabilities().int64_atomics_shared
    }

    /// Unsigned 64-bit atomic min and max on storage buffers, their original value unread
    /// (always false in browsers).
    #[wasm_bindgen(getter, js_name = hasInt64AtomicsMinMax)]
    pub fn has_int64_atomics_min_max(&self) -> bool {
        self.inner.capabilities().int64_atomics_min_max
    }

    #[wasm_bindgen(getter, js_name = isLost)]
    pub fn is_lost(&self) -> bool {
        self.inner.is_lost()
    }

    /// Mark the device lost, as a backend would (tests).
    #[wasm_bindgen(js_name = _debugLose)]
    pub fn debug_lose(&self, reason: &str) {
        self.inner.debug_lose(reason);
    }

    /// A new, empty command list for a queue of `kind` (0 main, the default; 1 compute; 2 copy).
    #[wasm_bindgen(js_name = createCommandList)]
    pub fn create_command_list(&self, kind: Option<u32>) -> Result<CommandList, JsValue> {
        let list = self.inner.create_command_list_for(queue_kind(kind.unwrap_or(0))?).map_err(js_err)?;
        Ok(CommandList { inner: Some(list), device: self.inner.clone() })
    }

    /// A new, empty command list for a queue of `kind` that `CommandList.finish` can close for
    /// reuse.
    #[wasm_bindgen(js_name = createReusableCommandList)]
    pub fn create_reusable_command_list(&self, kind: Option<u32>) -> Result<CommandList, JsValue> {
        let list = self.inner.create_reusable_command_list_for(queue_kind(kind.unwrap_or(0))?).map_err(js_err)?;
        Ok(CommandList { inner: Some(list), device: self.inner.clone() })
    }

    /// The device's queue of `kind` (0 main, 1 compute, 2 copy). WebGPU has one queue: the
    /// compute and copy queues alias it.
    pub fn queue(&self, kind: u32) -> Result<Queue, JsValue> {
        Ok(Queue { inner: self.inner.queue(queue_kind(kind)?), device: self.inner.clone() })
    }

    /// Resolves when the work submitted so far on every queue is done.
    #[wasm_bindgen(js_name = waitIdle)]
    pub fn wait_idle(&self) -> Result<Promise, JsValue> {
        self.inner.wait_idle().map_err(js_err)?;
        // WebGPU has one queue, which every queue aliases: an empty main list completes after
        // everything submitted before it.
        let fence = self.inner.submit(self.inner.create_command_list().map_err(js_err)?).map_err(js_err)?;
        Ok(Fence::new(fence, &self.inner).wait())
    }

    /// Compute lists run concurrently with the main queue (always false in browsers).
    #[wasm_bindgen(getter, js_name = hasAsyncCompute)]
    pub fn has_async_compute(&self) -> bool {
        self.inner.capabilities().async_compute
    }

    /// Copy lists run concurrently with the main queue (always false in browsers).
    #[wasm_bindgen(getter, js_name = hasCopyQueue)]
    pub fn has_copy_queue(&self) -> bool {
        self.inner.capabilities().copy_queue
    }

    /// Copy lists can write and resolve timestamps (as `hasTimestamps` in browsers).
    #[wasm_bindgen(getter, js_name = hasCopyTimestamps)]
    pub fn has_copy_timestamps(&self) -> bool {
        self.inner.capabilities().copy_timestamps
    }

    /// Indirect draws take a GPU draw count: never in browsers.
    #[wasm_bindgen(getter, js_name = hasDrawIndirectCount)]
    pub fn has_draw_indirect_count(&self) -> bool {
        self.inner.capabilities().draw_indirect_count
    }

    #[wasm_bindgen(getter, js_name = hasVertexBuffers)]
    pub fn has_vertex_buffers(&self) -> bool {
        self.inner.capabilities().vertex_buffers
    }

    #[wasm_bindgen(getter, js_name = hasDynamicConstantBuffers)]
    pub fn has_dynamic_constant_buffers(&self) -> bool {
        self.inner.capabilities().dynamic_constant_buffers
    }

    /// What every buffer view offset is a multiple of.
    #[wasm_bindgen(getter, js_name = minBufferViewOffsetAlignment)]
    pub fn min_buffer_view_offset_alignment(&self) -> f64 {
        self.inner.limits().min_buffer_view_offset_alignment as f64
    }

    #[wasm_bindgen(getter, js_name = hasReusableLists)]
    pub fn has_reusable_lists(&self) -> bool {
        self.inner.capabilities().reusable_lists
    }

    #[wasm_bindgen(js_name = createBuffer)]
    pub fn create_buffer(&self, size: f64, heap_type: u32, stride: u32, format: u32) -> Result<Resource, JsValue> {
        let heap_type = cs::HeapType::from_u32(heap_type).ok_or_else(|| js_error("invalid heap type"))?;
        let desc = cs::BufferDesc { size: size as u64, heap_type, stride, format: (format != 0).then_some(cs::Format(format)), sparse: false, shared: false, index_only: false };
        Ok(Resource { inner: self.inner.create_buffer(desc).map_err(js_err)?, device: self.inner.clone() })
    }

    /// `dimension`: 1, 2 or 3; `mips` 0 is the full chain, as in Rust and Python. `samples`
    /// (missing: 1): samples per pixel of a multisampled 2D target, one of `sampleCounts`.
    #[wasm_bindgen(js_name = createTexture)]
    #[allow(clippy::too_many_arguments)]
    pub fn create_texture(&self, dimension: u32, width: u32, height: u32, depth: u32, format: u32, slices: u32, mips: u32, mutable_format: bool, samples: Option<u32>) -> Result<Resource, JsValue> {
        let format = cs::Format(format);
        let desc = match dimension {
            1 => cs::TextureDesc::d1(width, format),
            2 => cs::TextureDesc::d2(width, height, format),
            3 => cs::TextureDesc::d3(width, height, depth, format),
            _ => return Err(js_error("invalid texture dimension")),
        }
        .with_slices(slices.max(1))
        .with_mutable_format(mutable_format)
        .with_mips(mips)
        .with_samples(samples.unwrap_or(1));
        Ok(Resource { inner: self.inner.create_texture(desc).map_err(js_err)?, device: self.inner.clone() })
    }

    /// `desc`: address u, v, w (0 wrap, 1 mirror, 2 clamp, 3 border), filter min, mag, mip
    /// (0 point, 1 linear), anisotropy, compare (a compare-op index, -1 none), lod min, lod max,
    /// border (0 transparent black, 1 opaque black, 2 opaque white). Missing values are defaults.
    #[wasm_bindgen(js_name = createSampler)]
    pub fn create_sampler(&self, desc: &[f64]) -> Result<Sampler, JsValue> {
        let v = |i: usize, default: f64| desc.get(i).copied().unwrap_or(default);
        let address = |x: f64| match uint(x, "sampler address mode")? {
            0 => Ok(cs::AddressMode::Wrap),
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            3 => Ok(cs::AddressMode::Border),
            _ => Err(js_error("invalid sampler address mode")),
        };
        let filter = |x: f64| match uint(x, "sampler filter")? {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(js_error("invalid sampler filter")),
        };
        let compare = match v(7, -1.0) {
            c if c < 0.0 => None,
            c => Some(pick(&COMPARE_OPS, uint(c, "compare op")?, "compare op")?),
        };
        let border = match uint(v(10, 0.0), "sampler border colour")? {
            0 => cs::BorderColor::TransparentBlack,
            1 => cs::BorderColor::OpaqueBlack,
            2 => cs::BorderColor::OpaqueWhite,
            _ => return Err(js_error("invalid sampler border colour")),
        };
        let desc = cs::SamplerDesc {
            address_mode_u: address(v(0, 0.0))?,
            address_mode_v: address(v(1, 0.0))?,
            address_mode_w: address(v(2, 0.0))?,
            filter_min: filter(v(3, 0.0))?,
            filter_mag: filter(v(4, 0.0))?,
            filter_mip: filter(v(5, 0.0))?,
            anisotropy: uint(v(6, 0.0), "anisotropy")?,
            compare,
            lod_min: v(8, 0.0) as f32,
            lod_max: v(9, f32::MAX as f64) as f32,
            border,
            subsampled: false,
        };
        Ok(Sampler { inner: self.inner.create_sampler(desc).map_err(js_err)? })
    }

    /// The format's capabilities as bits: 1 sampled, 2 filterable, 4 storage, 8 storage
    /// read-write, 16 render, 32 blend, 64 depth, 128 copy.
    #[wasm_bindgen(js_name = formatCaps)]
    pub fn format_caps(&self, format: u32) -> u32 {
        let c = self.inner.format_caps(cs::Format(format));
        [c.sampled, c.filterable, c.storage, c.storage_read_write, c.render, c.blend, c.depth, c.copy].iter().enumerate().map(|(i, &b)| (b as u32) << i).sum()
    }

    /// The sample counts a 2D texture of `format` can have: 1, then those of 2, 4 and 8 the
    /// device draws into (WebGPU: 4); empty for a format the device lacks.
    #[wasm_bindgen(js_name = sampleCounts)]
    pub fn sample_counts(&self, format: u32) -> Vec<u32> {
        self.inner.sample_counts(cs::Format(format))
    }

    /// `dynamic_cbv`: window sizes in bytes of the dynamic constant buffers, CBV slots
    /// `0..dynamic_cbv.length` (offsets from `CommandList.setDynamicOffsets`).
    #[wasm_bindgen(js_name = createCompute)]
    pub fn create_compute(&self, shader: &Shader, bindings: &Bindings, push_size: u32, bindless: u32, dynamic_cbv: Option<Vec<u32>>) -> Result<Compute, JsValue> {
        let cbv: Vec<_> = bindings.cbv.iter().collect();
        let srv: Vec<_> = bindings.srv.iter().collect();
        let uav: Vec<_> = bindings.uav.iter().collect();
        let samplers: Vec<_> = bindings.samplers.iter().collect();
        let dynamic_cbv = dynamic_cbv.unwrap_or_default();
        let desc = cs::ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size, bindless, dynamic_cbv: &dynamic_cbv, ..Default::default() };
        let inner = self.inner.create_compute(&shader.blob, desc).map_err(js_err)?;
        Ok(Compute { inner, device: self.inner.clone() })
    }

    /// A graphics pipeline drawing into the `rtv`/`dsv` targets of `bindings`. `samples`
    /// (missing or 0: those of the targets, or 1 for a pipeline of formats): samples per pixel.
    #[wasm_bindgen(js_name = createRasterizer)]
    #[allow(clippy::too_many_arguments)]
    pub fn create_rasterizer(&self, vs: &Shader, ps: &Shader, bindings: &Bindings, push_size: u32, wireframe: bool, ccw: bool, dynamic_cbv: Option<Vec<u32>>, samples: Option<u32>) -> Result<Rasterizer, JsValue> {
        let dynamic_cbv = dynamic_cbv.unwrap_or_default();
        let rtv: Vec<_> = bindings.rtv.iter().collect();
        let cbv: Vec<_> = bindings.cbv.iter().collect();
        let srv: Vec<_> = bindings.srv.iter().collect();
        let uav: Vec<_> = bindings.uav.iter().collect();
        let samplers: Vec<_> = bindings.samplers.iter().collect();
        let vertex_buffers: Vec<_> = bindings.vertex.iter().map(|(stride, per_instance, attributes)| cs::VertexBufferLayout { stride: *stride, per_instance: *per_instance, attributes }).collect();
        let desc = cs::RasterizerDesc {
            rtv: &rtv,
            dsv: bindings.dsv.as_ref(),
            cbv: &cbv,
            srv: &srv,
            uav: &uav,
            samplers: &samplers,
            push_size,
            wireframe,
            ccw,
            rtv_formats: &bindings.rtv_formats,
            dsv_format: bindings.dsv_format,
            blend: &bindings.blend,
            depth: bindings.depth.unwrap_or_default(),
            cull: bindings.cull.unwrap_or_default(),
            topology: bindings.topology.unwrap_or_default(),
            dynamic_cbv: &dynamic_cbv,
            samples: samples.unwrap_or(0),
            vertex_buffers: &vertex_buffers,
            ..Default::default()
        };
        let inner = self.inner.create_rasterizer(&vs.blob, &ps.blob, desc).map_err(js_err)?;
        Ok(Rasterizer { inner, device: self.inner.clone() })
    }

    /// A swapchain presenting to an `HTMLCanvasElement` (or `OffscreenCanvas`) of `width` x `height`.
    #[wasm_bindgen(js_name = createSwapchain)]
    pub fn create_swapchain(&self, canvas: JsValue, format: u32, num_buffers: u32, width: u32, height: u32) -> Result<Swapchain, JsValue> {
        // The handle points at the JsValue: box it so it stays put for the surface's lifetime.
        let canvas = Box::new(canvas);
        let ptr = std::ptr::NonNull::from(&*canvas).cast();
        let window = if canvas.is_instance_of::<web_sys::OffscreenCanvas>() {
            raw_window_handle::RawWindowHandle::WebOffscreenCanvas(raw_window_handle::WebOffscreenCanvasWindowHandle::new(ptr))
        } else if canvas.is_instance_of::<web_sys::HtmlCanvasElement>() {
            raw_window_handle::RawWindowHandle::WebCanvas(raw_window_handle::WebCanvasWindowHandle::new(ptr))
        } else {
            return Err(js_error("expected an HTMLCanvasElement or OffscreenCanvas"));
        };
        let display = raw_window_handle::RawDisplayHandle::Web(raw_window_handle::WebDisplayHandle::new());
        let desc = cs::SwapchainDesc { format: cs::Format(format), num_buffers: num_buffers.max(2), width, height, color_space: None, present_mode: Default::default(), frame_latency: None };
        // SAFETY: the canvas JsValue is owned by the returned Swapchain, which owns the surface.
        let inner = unsafe { self.inner.create_swapchain(display, window, desc) }.map_err(js_err)?;
        Ok(Swapchain { inner, _canvas: canvas })
    }

    #[wasm_bindgen(js_name = compileWgsl)]
    pub fn compile_wgsl(&self, source: &str, entry_point: &str) -> Result<Shader, JsValue> {
        let blob = cs::shaders::compile_wgsl(source, entry_point, self.inner.shader_binary_type()).map_err(js_err)?;
        Ok(Shader { blob })
    }

    #[wasm_bindgen(js_name = compileGlsl)]
    pub fn compile_glsl(&self, source: &str, entry_point: &str) -> Result<Shader, JsValue> {
        let blob = cs::shaders::compile_glsl(source, entry_point, self.inner.shader_binary_type()).map_err(js_err)?;
        Ok(Shader { blob })
    }
}

/// Timestamp slots written by `CommandList.writeTimestamp`.
#[wasm_bindgen]
pub struct Timestamps {
    inner: cs::TimestampQueries,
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
    rtv_formats: Vec<cs::Format>,
    dsv_format: Option<cs::Format>,
    blend: Vec<cs::BlendState>,
    depth: Option<cs::DepthState>,
    cull: Option<cs::CullMode>,
    topology: Option<cs::Topology>,
    /// Vertex buffer layouts: stride, per instance, attributes.
    vertex: Vec<(u32, bool, Vec<cs::VertexAttribute>)>,
}

const BLEND_FACTORS: [cs::BlendFactor; 17] = [
    cs::BlendFactor::Zero,
    cs::BlendFactor::One,
    cs::BlendFactor::Src,
    cs::BlendFactor::OneMinusSrc,
    cs::BlendFactor::SrcAlpha,
    cs::BlendFactor::OneMinusSrcAlpha,
    cs::BlendFactor::Dst,
    cs::BlendFactor::OneMinusDst,
    cs::BlendFactor::DstAlpha,
    cs::BlendFactor::OneMinusDstAlpha,
    cs::BlendFactor::SrcAlphaSaturated,
    cs::BlendFactor::Constant,
    cs::BlendFactor::OneMinusConstant,
    cs::BlendFactor::Src1,
    cs::BlendFactor::OneMinusSrc1,
    cs::BlendFactor::Src1Alpha,
    cs::BlendFactor::OneMinusSrc1Alpha,
];
const BLEND_OPS: [cs::BlendOp; 5] = [cs::BlendOp::Add, cs::BlendOp::Subtract, cs::BlendOp::ReverseSubtract, cs::BlendOp::Min, cs::BlendOp::Max];
const COMPARE_OPS: [cs::CompareOp; 8] = [
    cs::CompareOp::Never,
    cs::CompareOp::Less,
    cs::CompareOp::Equal,
    cs::CompareOp::LessEqual,
    cs::CompareOp::Greater,
    cs::CompareOp::NotEqual,
    cs::CompareOp::GreaterEqual,
    cs::CompareOp::Always,
];
const CULL_MODES: [cs::CullMode; 3] = [cs::CullMode::None, cs::CullMode::Front, cs::CullMode::Back];
const TOPOLOGIES: [cs::Topology; 5] =
    [cs::Topology::TriangleList, cs::Topology::TriangleStrip, cs::Topology::LineList, cs::Topology::LineStrip, cs::Topology::PointList];

/// The `index`th of `table` (the numbers are the order of the arrays in `js/compushady.js`).
fn pick<T: Copy>(table: &[T], index: u32, what: &str) -> Result<T, JsValue> {
    table.get(index as usize).copied().ok_or_else(|| js_error(&format!("invalid {what}")))
}

fn blend_component(src: u32, dst: u32, op: u32) -> Result<cs::BlendComponent, JsValue> {
    Ok(cs::BlendComponent { src: pick(&BLEND_FACTORS, src, "blend factor")?, dst: pick(&BLEND_FACTORS, dst, "blend factor")?, op: pick(&BLEND_OPS, op, "blend op")? })
}

fn index_format(format: u32) -> Result<cs::IndexFormat, JsValue> {
    match format {
        0 => Ok(cs::IndexFormat::U16),
        1 => Ok(cs::IndexFormat::U32),
        _ => Err(js_error("invalid index format")),
    }
}

/// 0 = load, 1 = clear to the given value, 2 = don't care.
fn load<T>(mode: u32, value: T) -> Result<cs::Load<T>, JsValue> {
    match mode {
        0 => Ok(cs::Load::Load),
        1 => Ok(cs::Load::Clear(value)),
        2 => Ok(cs::Load::DontCare),
        _ => Err(js_error("invalid load operation")),
    }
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
    /// Format of the next colour target (a pipeline with formats and no `rtv` draws in render passes only).
    #[wasm_bindgen(js_name = rtvFormat)]
    pub fn rtv_format(&mut self, format: u32) {
        self.rtv_formats.push(cs::Format(format));
    }
    #[wasm_bindgen(js_name = dsvFormat)]
    pub fn dsv_format(&mut self, format: u32) {
        self.dsv_format = Some(cs::Format(format));
    }
    /// Blend state of the next colour target (factors, ops and the write mask as numbers).
    #[allow(clippy::too_many_arguments)]
    pub fn blend(&mut self, color_src: u32, color_dst: u32, color_op: u32, alpha_src: u32, alpha_dst: u32, alpha_op: u32, write_mask: u32) -> Result<(), JsValue> {
        if write_mask > 15 {
            return Err(js_error("blend writeMask must be 0 to 15"));
        }
        self.blend.push(cs::BlendState {
            color: blend_component(color_src, color_dst, color_op)?,
            alpha: blend_component(alpha_src, alpha_dst, alpha_op)?,
            write_mask: cs::ColorWrites(write_mask as u8),
        });
        Ok(())
    }
    pub fn depth(&mut self, compare: u32, write: bool, bias_constant: i32, bias_slope: f32, bias_clamp: f32) -> Result<(), JsValue> {
        self.depth = Some(cs::DepthState {
            compare: pick(&COMPARE_OPS, compare, "compare op")?,
            write,
            bias: cs::DepthBias { constant: bias_constant, slope: bias_slope, clamp: bias_clamp },
        });
        Ok(())
    }
    pub fn cull(&mut self, mode: u32) -> Result<(), JsValue> {
        self.cull = Some(pick(&CULL_MODES, mode, "cull mode")?);
        Ok(())
    }
    pub fn topology(&mut self, topology: u32) -> Result<(), JsValue> {
        self.topology = Some(pick(&TOPOLOGIES, topology, "topology")?);
        Ok(())
    }
    /// The layout of the next vertex buffer slot: `attributes` is (location, format, offset)
    /// triples, formats indexing `ATTRIBUTE_FORMATS`.
    #[wasm_bindgen(js_name = vertexBuffer)]
    pub fn vertex_buffer(&mut self, stride: u32, per_instance: bool, attributes: &[u32]) -> Result<(), JsValue> {
        if attributes.len() % 3 != 0 {
            return Err(js_error("vertex attributes are (location, format, offset) triples"));
        }
        let attributes = attributes
            .chunks(3)
            .map(|a| Ok(cs::VertexAttribute { location: a[0], format: pick(&ATTRIBUTE_FORMATS, a[1], "attribute format")?, offset: a[2] }))
            .collect::<Result<_, JsValue>>()?;
        self.vertex.push((stride, per_instance, attributes));
        Ok(())
    }
}

const ATTRIBUTE_FORMATS: [cs::AttributeFormat; 21] = {
    use cs::AttributeFormat as F;
    [
        F::Float32,
        F::Float32x2,
        F::Float32x3,
        F::Float32x4,
        F::Float16x2,
        F::Float16x4,
        F::Snorm16x2,
        F::Snorm16x4,
        F::Unorm16x2,
        F::Unorm16x4,
        F::Snorm8x4,
        F::Unorm8x4,
        F::Uint8x4,
        F::Uint32,
        F::Uint32x2,
        F::Uint32x3,
        F::Uint32x4,
        F::Sint32,
        F::Sint32x2,
        F::Sint32x3,
        F::Sint32x4,
    ]
};

/// The targets of a render pass, collected by reference (see `CommandList.beginRender`).
#[wasm_bindgen]
#[derive(Default)]
pub struct RenderTargets {
    colors: Vec<(cs::Resource, cs::Load<[f32; 4]>, bool)>,
    depth_target: Option<(cs::Resource, cs::Load<f32>, bool, cs::Load<u8>)>,
}

#[wasm_bindgen]
impl RenderTargets {
    #[wasm_bindgen(constructor)]
    pub fn new() -> RenderTargets {
        Self::default()
    }
    /// Add a colour target; `load_op`: 0 = load, 1 = clear to `color`, 2 = don't care.
    pub fn color(&mut self, view: &Resource, load_op: u32, color: &[f32], store: bool) -> Result<(), JsValue> {
        self.colors.push((view.inner.clone(), load(load_op, rgba(color))?, store));
        Ok(())
    }
    /// Set the depth target; `load_op`: 0 = load, 1 = clear to `value`, 2 = don't care; the
    /// stencil the same with `stencil_value` (depth-stencil formats; others take 2).
    pub fn depth(&mut self, view: &Resource, load_op: u32, value: f32, store: bool, stencil_op: u32, stencil_value: f64) -> Result<(), JsValue> {
        if stencil_op == 1 && !(stencil_value.fract() == 0.0 && (0.0..=255.0).contains(&stencil_value)) {
            return Err(js_error("stencil clear value must be an integer from 0 to 255"));
        }
        self.depth_target = Some((view.inner.clone(), load(load_op, value)?, store, load(stencil_op, stencil_value as u8)?));
        Ok(())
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

    /// Name the resource (capture tools, validation messages, device-lost reports).
    #[wasm_bindgen(js_name = setLabel)]
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label);
    }

    #[wasm_bindgen(getter)]
    pub fn label(&self) -> Option<String> {
        self.inner.label()
    }

    pub fn upload(&self, data: &[u8], offset: f64) -> Result<(), JsValue> {
        self.inner.upload(data, offset_u64(offset)?).map_err(js_err)
    }

    pub fn upload2d(&self, data: &[u8], pitch: u32, width: u32, height: u32, bytes_per_pixel: u32) -> Result<(), JsValue> {
        self.inner.upload2d(data, pitch, width, height, bytes_per_pixel).map_err(js_err)
    }

    #[wasm_bindgen(js_name = uploadChunked)]
    pub fn upload_chunked(&self, data: &[u8], stride: u32, filler: &[u8]) -> Result<(), JsValue> {
        self.inner.upload_chunked(data, stride, filler).map_err(js_err)
    }

    /// Resolves to a `Uint8Array` (`size == 0` reads up to the end).
    pub fn readback(&self, size: f64, offset: f64) -> Promise {
        let offset = match offset_u64(offset) {
            Ok(o) => o,
            Err(e) => return Promise::reject(&e.into()),
        };
        let fut = self.inner.readback_async(size as u64, offset);
        promise(&self.device, async move { fut.await.map(|v| JsValue::from(Uint8Array::from(&v[..]))) })
    }

    /// `desc`: mip start, mip count (0: to the end), slice start, slice count (0: to the end),
    /// format (0: the texture's), plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv), array (0 auto,
    /// 1 array, 2 not an array), cube (0 or 1: a cube view).
    pub fn view(&self, desc: &[f64]) -> Result<Resource, JsValue> {
        let v = |i: usize, what: &str| uint(desc.get(i).copied().unwrap_or(0.0), what);
        let (mip_start, mip_count) = (v(0, "view mip start")?, v(1, "view mip count")?);
        let (slice_start, slice_count) = (v(2, "view slice start")?, v(3, "view slice count")?);
        let (format, plane_id, array) = (v(4, "view format")?, v(5, "view plane")?, v(6, "view array")?);
        let end = |start: u32, count: u32, what: &str| if count == 0 { Ok(u32::MAX) } else { start.checked_add(count).ok_or_else(|| js_error(&format!("view {what} range overflows ({start} + {count})"))) };
        let mut d = cs::ViewDesc::new().with_mips(mip_start..end(mip_start, mip_count, "mip")?).with_slices(slice_start..end(slice_start, slice_count, "slice")?).with_plane(plane(plane_id)?);
        if format != 0 {
            d = d.with_format(cs::Format(format));
        }
        match array {
            0 => {}
            1 => d = d.with_array(true),
            2 => d = d.with_array(false),
            _ => return Err(js_error("invalid view array (0 auto, 1 array, 2 not an array)")),
        }
        d = d.with_cube(v(7, "view cube")? != 0);
        Ok(Resource { inner: self.inner.view(&d).map_err(js_err)?, device: self.device.clone() })
    }

    /// A range view of a buffer. `desc`: offset, size (0: to the end), stride (0: the
    /// buffer's), format (0: the buffer's); missing values are 0.
    #[wasm_bindgen(js_name = bufferView)]
    pub fn buffer_view(&self, desc: &[f64]) -> Result<Resource, JsValue> {
        let v = |i: usize| desc.get(i).copied().unwrap_or(0.0);
        let (offset, size) = (uint64(v(0), "view offset")?, uint64(v(1), "view size")?);
        let (stride, format) = (uint(v(2), "view stride")?, uint(v(3), "view format")?);
        let d = cs::BufferViewDesc { offset, size, stride, format: if format == 0 { None } else { Some(cs::Format(format)) } };
        Ok(Resource { inner: self.inner.buffer_view(&d).map_err(js_err)?, device: self.device.clone() })
    }

    /// width, height, blocks wide, blocks high, block size, row pitch, size.
    #[wasm_bindgen(js_name = planeLayout)]
    pub fn plane_layout(&self, mip: f64, plane_id: f64) -> Result<Vec<f64>, JsValue> {
        let l = self.inner.plane_layout(uint(mip, "plane layout mip")?, plane(uint(plane_id, "plane layout plane")?)?).map_err(js_err)?;
        Ok(vec![l.width as f64, l.height as f64, l.blocks_wide as f64, l.blocks_high as f64, l.block_size as f64, l.row_pitch as f64, l.size as f64])
    }

    /// `region`: size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z,
    /// dst_x, dst_y, dst_z, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane
    /// (missing values are 0).
    #[wasm_bindgen(js_name = copyTo)]
    pub fn copy_to(&self, dst: &Resource, region: &[f64]) -> Result<(), JsValue> {
        self.inner.copy_to(&dst.inner, &copy_region(region)?).map_err(js_err)
    }

    #[wasm_bindgen(js_name = copyToSubmit)]
    pub fn copy_to_submit(&self, dst: &Resource, region: &[f64]) -> Result<Fence, JsValue> {
        let inner = self.inner.copy_to_submit(&dst.inner, &copy_region(region)?).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Samples per pixel (1 unless the texture was created multisampled).
    #[wasm_bindgen(getter)]
    pub fn samples(&self) -> u32 {
        self.inner.samples()
    }

    /// Resolve this multisampled colour texture into `dst`, an ordinary texture of the same
    /// format and size.
    #[wasm_bindgen(js_name = resolveTo)]
    pub fn resolve_to(&self, dst: &Resource) -> Result<(), JsValue> {
        self.inner.resolve_to(&dst.inner).map_err(js_err)
    }

    #[wasm_bindgen(js_name = resolveToSubmit)]
    pub fn resolve_to_submit(&self, dst: &Resource) -> Result<Fence, JsValue> {
        let inner = self.inner.resolve_to_submit(&dst.inner).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }
}

/// A whole number from a JS number: NaN, infinities, fractions and negatives are errors.
fn uint(x: f64, what: &str) -> Result<u32, JsValue> {
    if x.is_finite() && x.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(&x) {
        Ok(x as u32)
    } else {
        Err(js_error(&format!("{what} must be a non-negative integer (got {x})")))
    }
}

fn uint64(x: f64, what: &str) -> Result<u64, JsValue> {
    if x.is_finite() && x.fract() == 0.0 && (0.0..=9007199254740991.0).contains(&x) {
        Ok(x as u64)
    } else {
        Err(js_error(&format!("{what} must be a non-negative integer (got {x})")))
    }
}

fn plane(v: u32) -> Result<cs::Plane, JsValue> {
    cs::Plane::from_u32(v).ok_or_else(|| js_error("invalid plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv)"))
}

fn copy_region(r: &[f64]) -> Result<cs::CopyRegion, JsValue> {
    const NAMES: [&str; 18] = ["size", "src_offset", "dst_offset", "width", "height", "depth", "src_x", "src_y", "src_z", "dst_x", "dst_y", "dst_z", "src_slice", "dst_slice", "src_mip", "dst_mip", "src_plane", "dst_plane"];
    let v = |i: usize| uint(r.get(i).copied().unwrap_or(0.0), NAMES[i]);
    let w = |i: usize| uint64(r.get(i).copied().unwrap_or(0.0), NAMES[i]);
    Ok(cs::CopyRegion {
        size: w(0)?,
        src_offset: w(1)?,
        dst_offset: w(2)?,
        width: v(3)?,
        height: v(4)?,
        depth: v(5)?,
        src_x: v(6)?,
        src_y: v(7)?,
        src_z: v(8)?,
        dst_x: v(9)?,
        dst_y: v(10)?,
        dst_z: v(11)?,
        src_slice: v(12)?,
        dst_slice: v(13)?,
        src_mip: v(14)?,
        dst_mip: v(15)?,
        src_plane: plane(v(16)?)?,
        dst_plane: plane(v(17)?)?,
    })
}

#[wasm_bindgen]
pub struct Sampler {
    inner: cs::Sampler,
}

#[wasm_bindgen]
impl Sampler {
    #[wasm_bindgen(js_name = setLabel)]
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label);
    }
}

#[wasm_bindgen]
pub struct Compute {
    inner: cs::Compute,
    device: cs::Device,
}

#[wasm_bindgen]
impl Compute {
    #[wasm_bindgen(js_name = setLabel)]
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label);
    }

    /// Queue a dispatch (it runs before any later readback).
    pub fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<(), JsValue> {
        self.inner.dispatch(x, y, z, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchSubmit)]
    pub fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence, JsValue> {
        let inner = self.inner.dispatch_submit(x, y, z, push).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    #[wasm_bindgen(js_name = dispatchIndirect)]
    pub fn dispatch_indirect(&self, args: &Resource, offset: f64, push: &[u8]) -> Result<(), JsValue> {
        self.inner.dispatch_indirect(&args.inner, offset_u64(offset)?, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchIndirectSubmit)]
    pub fn dispatch_indirect_submit(&self, args: &Resource, offset: f64, push: &[u8]) -> Result<Fence, JsValue> {
        let inner = self.inner.dispatch_indirect_submit(&args.inner, offset_u64(offset)?, push).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    #[wasm_bindgen(js_name = bindCbv)]
    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
        self.inner.bind_cbv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindSrv)]
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
        self.inner.bind_srv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindUav)]
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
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
    #[wasm_bindgen(js_name = setLabel)]
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label);
    }

    /// Queue a draw of `vertex_count` vertices (a triangle list) `instance_count` times.
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<(), JsValue> {
        self.inner.draw(vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawSubmit)]
    pub fn draw_submit(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Fence, JsValue> {
        let inner = self.inner.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Queue an indexed draw (`format`: 0 = u16, 1 = u32; `offset` in bytes).
    #[wasm_bindgen(js_name = drawIndexed)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(&self, index_buffer: &Resource, offset: f64, format: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<(), JsValue> {
        self.inner.draw_indexed(&index_buffer.inner, offset_u64(offset)?, index_format(format)?, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexedSubmit)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_submit(&self, index_buffer: &Resource, offset: f64, format: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<Fence, JsValue> {
        let inner = self.inner.draw_indexed_submit(&index_buffer.inner, offset_u64(offset)?, index_format(format)?, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Queue a clear of the render targets to `color` (r, g, b, a) and of the depth target to 1.
    pub fn clear(&self, color: &[f32]) -> Result<(), JsValue> {
        self.inner.clear(rgba(color)).map_err(js_err)
    }

    #[wasm_bindgen(js_name = clearSubmit)]
    pub fn clear_submit(&self, color: &[f32]) -> Result<Fence, JsValue> {
        let inner = self.inner.clear_submit(rgba(color)).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    #[wasm_bindgen(js_name = bindCbv)]
    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
        self.inner.bind_cbv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindSrv)]
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
        self.inner.bind_srv(index, &r.inner).map_err(js_err)
    }
    #[wasm_bindgen(js_name = bindUav)]
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<(), JsValue> {
        self.inner.bind_uav(index, &r.inner).map_err(js_err)
    }
}

/// A byte offset: a non-negative integer (not saturated through `as`).
fn offset_u64(v: f64) -> Result<u64, JsValue> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 9007199254740991.0 {
        Ok(v as u64)
    } else {
        Err(js_error("offset must be a non-negative integer"))
    }
}

fn rgba(c: &[f32]) -> [f32; 4] {
    let v = |i: usize| c.get(i).copied().unwrap_or(if i == 3 { 1.0 } else { 0.0 });
    [v(0), v(1), v(2), v(3)]
}

/// Many operations recorded, then submitted as one unit. Holds `None` once submitted or finished.
#[wasm_bindgen]
pub struct CommandList {
    inner: Option<cs::CommandList>,
    device: cs::Device,
}

impl CommandList {
    fn list(&mut self) -> Result<&mut cs::CommandList, JsValue> {
        self.inner.as_mut().ok_or_else(|| js_error("the command list was already submitted or finished"))
    }
}

#[wasm_bindgen]
impl CommandList {
    pub fn dispatch(&mut self, compute: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<(), JsValue> {
        self.list()?.dispatch(&compute.inner, x, y, z, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchIndirect)]
    pub fn dispatch_indirect(&mut self, compute: &Compute, args: &Resource, offset: f64, push: &[u8]) -> Result<(), JsValue> {
        self.list()?.dispatch_indirect(&compute.inner, &args.inner, offset_u64(offset)?, push).map_err(js_err)
    }

    pub fn draw(&mut self, r: &Rasterizer, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<(), JsValue> {
        self.list()?.draw(&r.inner, vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndirect)]
    pub fn draw_indirect(&mut self, r: &Rasterizer, args: &Resource, offset: f64, draw_count: u32, stride: u32, push: &[u8]) -> Result<(), JsValue> {
        let indirect = cs::DrawIndirect::multi(&args.inner, offset_u64(offset)?, draw_count, stride);
        self.list()?.draw_indirect(&r.inner, indirect, push).map_err(js_err)
    }

    pub fn clear(&mut self, r: &Rasterizer, color: &[f32]) -> Result<(), JsValue> {
        self.list()?.clear(&r.inner, rgba(color)).map_err(js_err)
    }

    /// Open a render pass on `targets`.
    #[wasm_bindgen(js_name = beginRender)]
    pub fn begin_render(&mut self, targets: &RenderTargets) -> Result<(), JsValue> {
        let color: Vec<cs::ColorTarget<'_>> = targets.colors.iter().map(|(view, load, store)| cs::ColorTarget { view, load: *load, store: *store, resolve: None }).collect();
        let depth = targets.depth_target.as_ref().map(|(view, load, store, stencil)| cs::DepthTarget { view, load: *load, store: *store, stencil: *stencil, resolve: None });
        self.list()?.begin_render(&cs::RenderPassDesc { color: &color, depth }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = endRender)]
    pub fn end_render(&mut self) -> Result<(), JsValue> {
        self.list()?.end_render().map_err(js_err)
    }

    /// The byte offsets (multiples of 256) of the dynamic constant buffers of the following
    /// operations, until the next call.
    #[wasm_bindgen(js_name = setDynamicOffsets)]
    pub fn set_dynamic_offsets(&mut self, offsets: &[u32]) -> Result<(), JsValue> {
        self.list()?.set_dynamic_offsets(offsets).map_err(js_err)
    }

    #[wasm_bindgen(js_name = setViewport)]
    pub fn set_viewport(&mut self, x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32) -> Result<(), JsValue> {
        self.list()?.set_viewport(cs::Viewport { x, y, width, height, min_depth, max_depth }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = setScissor)]
    pub fn set_scissor(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<(), JsValue> {
        self.list()?.set_scissor(cs::Rect { x, y, width, height }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = setBlendConstant)]
    pub fn set_blend_constant(&mut self, color: &[f32]) -> Result<(), JsValue> {
        let color: [f32; 4] = color.try_into().map_err(|_| js_error("a blend constant is 4 numbers"))?;
        self.list()?.set_blend_constant(color).map_err(js_err)
    }

    /// `format`: 0 = u16, 1 = u32.
    #[wasm_bindgen(js_name = setIndexBuffer)]
    pub fn set_index_buffer(&mut self, buffer: &Resource, offset: f64, format: u32) -> Result<(), JsValue> {
        self.list()?.set_index_buffer(&buffer.inner, offset_u64(offset)?, index_format(format)?).map_err(js_err)
    }

    /// The vertex buffer of slot `slot` for the following draws of the pass (`offset` in bytes).
    #[wasm_bindgen(js_name = setVertexBuffer)]
    pub fn set_vertex_buffer(&mut self, slot: u32, buffer: &Resource, offset: f64) -> Result<(), JsValue> {
        self.list()?.set_vertex_buffer(slot, &buffer.inner, offset_u64(offset)?).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexed)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(&mut self, r: &Rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<(), JsValue> {
        self.list()?.draw_indexed(&r.inner, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexedIndirect)]
    pub fn draw_indexed_indirect(&mut self, r: &Rasterizer, args: &Resource, offset: f64, draw_count: u32, stride: u32, push: &[u8]) -> Result<(), JsValue> {
        let indirect = cs::DrawIndirect::multi(&args.inner, offset_u64(offset)?, draw_count, stride);
        self.list()?.draw_indexed_indirect(&r.inner, indirect, push).map_err(js_err)
    }

    /// `Resource.resolveTo`, recorded: outside render passes.
    pub fn resolve(&mut self, src: &Resource, dst: &Resource) -> Result<(), JsValue> {
        self.list()?.resolve(&src.inner, &dst.inner).map_err(js_err)
    }

    /// `region` as in `Resource.copyTo`.
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &[f64]) -> Result<(), JsValue> {
        self.list()?.copy(&src.inner, &dst.inner, &copy_region(region)?).map_err(js_err)
    }

    /// Mark one resource (call once per resource): its next use waits for everything before it.
    pub fn barrier(&mut self, resource: &Resource) -> Result<(), JsValue> {
        self.list()?.barrier(&[&resource.inner]).map_err(js_err)
    }

    /// Record a timestamp in slot `index`.
    #[wasm_bindgen(js_name = writeTimestamp)]
    pub fn write_timestamp(&mut self, queries: &Timestamps, index: f64) -> Result<(), JsValue> {
        let index = uint(index, "index")?;
        self.list()?.write_timestamp(&queries.inner, index).map_err(js_err)
    }

    /// Write slots `start..end` as little-endian u64 ticks into `buffer` at `offset`.
    #[wasm_bindgen(js_name = resolveTimestamps)]
    pub fn resolve_timestamps(&mut self, queries: &Timestamps, start: f64, end: f64, buffer: &Resource, offset: f64) -> Result<(), JsValue> {
        let (start, end) = (uint(start, "start")?, uint(end, "stop")?);
        self.list()?.resolve_timestamps(&queries.inner, start..end, &buffer.inner, offset_u64(offset)?).map_err(js_err)
    }

    #[wasm_bindgen(js_name = pushGroup)]
    pub fn push_group(&mut self, name: &str) -> Result<(), JsValue> {
        self.list()?.push_group(name);
        Ok(())
    }

    #[wasm_bindgen(js_name = popGroup)]
    pub fn pop_group(&mut self) -> Result<(), JsValue> {
        self.list()?.pop_group().map_err(js_err)
    }

    pub fn marker(&mut self, name: &str) -> Result<(), JsValue> {
        self.list()?.marker(name);
        Ok(())
    }

    #[wasm_bindgen(js_name = setLabel)]
    pub fn set_label(&mut self, label: &str) -> Result<(), JsValue> {
        self.list()?.set_label(label);
        Ok(())
    }

    /// Submit the list to the queue of its kind (it cannot be used afterwards); the fence
    /// completes with its work.
    pub fn submit(&mut self) -> Result<Fence, JsValue> {
        let list = self.inner.take().ok_or_else(|| js_error("the command list was already submitted or finished"))?;
        let inner = self.device.submit(list).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Close a list from `Device.createReusableCommandList` for reuse (it cannot be used
    /// afterwards, whether this succeeds or not).
    pub fn finish(&mut self) -> Result<RecordedList, JsValue> {
        let list = self.inner.take().ok_or_else(|| js_error("the command list was already submitted or finished"))?;
        let inner = list.finish().map_err(js_err)?;
        Ok(RecordedList { inner, device: self.device.clone() })
    }
}

fn queue_kind(kind: u32) -> Result<cs::QueueKind, JsValue> {
    cs::QueueKind::ALL.get(kind as usize).copied().ok_or_else(|| js_error(&format!("invalid queue kind {kind}")))
}

/// One of the device's queues (`Device.queue`). `CommandList.submit` already submits a list to
/// the queue of its kind; this is the explicit form.
#[wasm_bindgen]
pub struct Queue {
    inner: cs::Queue,
    device: cs::Device,
}

#[wasm_bindgen]
impl Queue {
    /// 0 main, 1 compute, 2 copy.
    #[wasm_bindgen(getter)]
    pub fn kind(&self) -> u32 {
        self.inner.kind() as u32
    }

    /// Submit a list created for this queue's kind (an error otherwise; the list cannot be used
    /// afterwards either way).
    pub fn submit(&self, list: &mut CommandList) -> Result<Fence, JsValue> {
        let taken = list.inner.take().ok_or_else(|| js_error("the command list was already submitted or finished"))?;
        let inner = self.inner.submit(taken).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Submit a recorded list recorded for this queue's kind (an error otherwise, and it stays
    /// usable).
    #[wasm_bindgen(js_name = submitRecorded)]
    pub fn submit_recorded(&self, list: &RecordedList) -> Result<Fence, JsValue> {
        let inner = self.inner.submit_recorded(&list.inner).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }

    /// Make later submissions on this queue wait for `fence` (a no-op in browsers, where every
    /// queue is the same one).
    pub fn wait(&self, fence: &Fence) -> Result<(), JsValue> {
        match &*fence.work.borrow() {
            Some(work) => self.inner.wait(work).map_err(js_err),
            // The answers of the core for work already done.
            None => {
                self.device.poll_lost().map_err(js_err)?;
                if !self.device.same(&fence.device) {
                    return Err(js_err(cs::Error::Unsupported(format!("waiting for another device's fence on the {} backend", self.device.backend().name()))));
                }
                Ok(())
            }
        }
    }

    /// Nanoseconds per tick of timestamps written on this queue (0 where it can't write them).
    #[wasm_bindgen(getter, js_name = timestampPeriodNs)]
    pub fn timestamp_period_ns(&self) -> f64 {
        self.inner.timestamp_period_ns()
    }
}

/// A command list closed for reuse: each `submit` records it again from its log (browsers run
/// on WebGPU, whose command buffers run once).
#[wasm_bindgen]
pub struct RecordedList {
    inner: cs::RecordedList,
    device: cs::Device,
}

#[wasm_bindgen]
impl RecordedList {
    /// Submit the list once more; the fence completes with this submission's work.
    pub fn submit(&self) -> Result<Fence, JsValue> {
        let inner = self.device.submit_recorded(&self.inner).map_err(js_err)?;
        Ok(Fence::new(inner, &self.device))
    }
}

/// Completion of queued GPU work.
///
/// A core fence keeps what its work uses for as long as it lives, and this object lives until the
/// garbage collector runs: so it lets go of the core fence as soon as the work has completed,
/// whether anyone waits for it or not.
#[wasm_bindgen]
pub struct Fence {
    /// `None` once the work has completed. A fence that failed stays, with its error.
    work: Rc<RefCell<Option<cs::Fence>>>,
    device: cs::Device,
}

impl Fence {
    /// Every `Fence` is made here.
    fn new(fence: cs::Fence, device: &cs::Device) -> Fence {
        let fence = Fence { work: Rc::new(RefCell::new(Some(fence))), device: device.clone() };
        let completed = fence.completed();
        wasm_bindgen_futures::spawn_local(async move {
            // An error stays in the fence, for who waits.
            let _ = completed.await;
        });
        fence
    }

    /// Resolves when the work has completed, after letting go of what it used, and of what earlier
    /// work without a fence (`copyTo`, `dispatch`) used. No copy of the core fence is held between
    /// polls: the first task to see the end frees everything.
    fn completed(&self) -> impl Future<Output = cs::Result<()>> + 'static {
        let (work, device) = (self.work.clone(), self.device.clone());
        poll_fn(move |cx| {
            let Some(fence) = work.borrow().clone() else { return Poll::Ready(Ok(())) };
            let result = Pin::new(&mut fence.into_future()).poll(cx);
            if let Poll::Ready(Ok(())) = result {
                work.take();
                device.free_finished();
            }
            result
        })
    }
}

#[wasm_bindgen]
impl Fence {
    #[wasm_bindgen(getter)]
    pub fn done(&self) -> bool {
        self.work.borrow().as_ref().is_none_or(|fence| fence.is_done())
    }

    /// Resolves when the work has completed: what only it kept is freed by then.
    pub fn wait(&self) -> Promise {
        let (completed, device) = (self.completed(), self.device.clone());
        promise(&self.device, async move {
            completed.await?;
            // Work that completed before the device was lost: the wait still says so.
            device.poll_lost()?;
            Ok(JsValue::UNDEFINED)
        })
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
    pub fn present(&self, texture: &Resource, x: u32, y: u32) -> Result<(), JsValue> {
        self.inner.present(&texture.inner, x, y).map_err(js_err)
    }
}
