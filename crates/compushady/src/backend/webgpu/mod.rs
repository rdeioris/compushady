//! webgpu backend: the browser's WebGPU (`navigator.gpu`), called directly.
//!
//! Shaders: compushady's SPIR-V (or WGSL) goes through naga (`web_shaders`), which remaps its
//! bindings to one bind group per class (0: CBV, 1: SRV, 2: UAV, 3: samplers), and comes out as
//! WGSL for `createShaderModule`. WebGPU limits apply: no heaps, no sparse resources, no push
//! constants, 256-byte aligned texture row pitch.
//!
//! Nothing may block: devices come from [`request`], readbacks go through `read_async`, fences
//! complete from `onSubmittedWorkDone`, and the core's "synchronous" dispatch/copy calls only
//! queue work (the queue runs it in order before any later readback). Validation errors arrive
//! later, through `onuncapturederror`, into `debug_messages`.
//!
//! wasm32 has one thread here (`js.rs` refuses `atomics`): the JS objects in the structs below
//! are only ever touched from it, which is what their `Send`/`Sync` impls rely on.

use std::any::Any;
use std::future::Future;
use std::mem::MaybeUninit;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use wasm_bindgen::{JsCast, JsValue};

use self::js::{array, buffer_usage, obj, texture_usage};
use super::group_of;
#[cfg(feature = "webgpu")]
use super::web_shaders::{narrow_storage_access, pair_blend_src, split_binding};
use super::{
    AcquiredImage, BackendKind, BackendOptions, BoxFuture, ComputeDescImpl, ComputeImpl, DeviceImpl, FenceImpl, HeapImpl, RasterizerDescImpl, RasterizerImpl,
    ResourceImpl, ResourceInfo, SamplerImpl, SwapchainImpl,
};
use crate::copy::ResolvedCopy;
use crate::raster_state::{BlendComponent, BlendFactor, BlendOp, BlendState, CompareOp, CullMode, Topology};
use crate::shaders::{LaidOutWgsl, WgslBindingType as BindingType};
use crate::types::*;
use crate::{Error, Format, Result};

/// Declares `$t` usable from "any" thread: wasm32 without atomics has one.
macro_rules! single_threaded {
    ($($t:ty),*) => {$(
        // SAFETY: wasm32 without `atomics` runs one thread; with them js.rs asks for
        // `web-threads`, whose user keeps a device's objects on its own.
        unsafe impl Send for $t {}
        unsafe impl Sync for $t {}
    )*};
}

mod command_list;
mod js;

const ROW_ALIGN: u32 = 256;

fn v<T: Into<JsValue>>(x: T) -> JsValue {
    x.into()
}

fn js_err(e: JsValue) -> Error {
    Error::Value(js::message(&e))
}

pub fn discover(_options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    Err(Error::Unsupported("enumerating devices in a browser: use Device::request_async".into()))
}

/// The limits a device is created with: the adapter's own, by name (GPUSupportedLimits has no
/// enumerable keys).
const LIMITS: &[&str] = &[
    "maxTextureDimension1D",
    "maxTextureDimension2D",
    "maxTextureDimension3D",
    "maxTextureArrayLayers",
    "maxBindGroups",
    "maxBindGroupsPlusVertexBuffers",
    "maxBindingsPerBindGroup",
    "maxDynamicUniformBuffersPerPipelineLayout",
    "maxDynamicStorageBuffersPerPipelineLayout",
    "maxSampledTexturesPerShaderStage",
    "maxSamplersPerShaderStage",
    "maxStorageBuffersPerShaderStage",
    "maxStorageTexturesPerShaderStage",
    "maxUniformBuffersPerShaderStage",
    "maxUniformBufferBindingSize",
    "maxStorageBufferBindingSize",
    "minUniformBufferOffsetAlignment",
    "minStorageBufferOffsetAlignment",
    "maxVertexBuffers",
    "maxBufferSize",
    "maxVertexAttributes",
    "maxVertexBufferArrayStride",
    "maxInterStageShaderVariables",
    "maxColorAttachments",
    "maxColorAttachmentBytesPerSample",
    "maxComputeWorkgroupStorageSize",
    "maxComputeInvocationsPerWorkgroup",
    "maxComputeWorkgroupSizeX",
    "maxComputeWorkgroupSizeY",
    "maxComputeWorkgroupSizeZ",
    "maxComputeWorkgroupsPerDimension",
];

/// Open the high performance adapter (the only way to get a device in a browser).
pub async fn request(_options: BackendOptions) -> Result<Arc<dyn DeviceImpl>> {
    use wasm_bindgen_futures::JsFuture;
    let gpu = js::gpu().ok_or_else(|| Error::Backend("no WebGPU in this browser (navigator.gpu is missing)".into()))?;
    let adapter = JsFuture::from(gpu.request_adapter(&obj(&[("powerPreference", v("high-performance"))]))).await.map_err(|e| Error::Backend(js::message(&e)))?;
    if adapter.is_null() || adapter.is_undefined() {
        return Err(Error::Backend("no WebGPU adapter available".into()));
    }
    let adapter: js::GpuAdapter = adapter.unchecked_into();
    // Every feature and the best limits of the adapter.
    let features = js_sys::Array::from(&adapter.features());
    let limits = js_sys::Object::new();
    let adapter_limits = adapter.limits();
    for name in LIMITS {
        let value = js::get(&adapter_limits, name);
        if !value.is_undefined() {
            let _ = js_sys::Reflect::set(&limits, &JsValue::from_str(name), &value);
        }
    }
    let desc = obj(&[("label", v("compushady")), ("requiredFeatures", features.into()), ("requiredLimits", limits.into())]);
    let device: js::GpuDevice =
        JsFuture::from(adapter.request_device(&desc)).await.map_err(|e| Error::Backend(format!("unable to create the WebGPU device: {}", js::message(&e))))?.unchecked_into();
    let info = adapter.info();
    let features: std::collections::HashSet<String> = js_sys::Array::from(&device.features()).iter().filter_map(|f| f.as_string()).collect();
    let name = ["description", "device", "architecture", "vendor"]
        .iter()
        .map(|k| js::string(&info, k))
        .find(|s| !s.is_empty())
        .map(|s| {
            let vendor = js::string(&info, "vendor");
            if vendor.is_empty() || s == vendor { s } else { format!("{vendor} {s}") }
        })
        .unwrap_or_else(|| "WebGPU adapter".into());
    let fallback = js::get(&info, "isFallbackAdapter").as_bool().unwrap_or(false);
    let device_limits = device.limits();
    let binding_limits = ["maxUniformBufferBindingSize", "maxStorageBufferBindingSize"].map(|n| js::number(&device_limits, n) as u64 & !3);
    let gpu = Arc::new(Gpu { thread: super::WebThread::current(), queue: device.queue(), device, features, modules: Mutex::default(), texts: Mutex::default(), layouts: Mutex::default(), pipeline_layouts: Mutex::default(), groups: Mutex::default(), timeline: Arc::default(), binding_limits, errors: Mutex::new(Vec::new()), lost: Mutex::new(None) });

    let weak = Arc::downgrade(&gpu);
    let on_error = wasm_bindgen::closure::Closure::<dyn FnMut(JsValue)>::new(move |event: JsValue| {
        if let Some(g) = weak.upgrade() {
            g.errors.lock().unwrap().push(js::message(&js::get(&event, "error")));
        }
    });
    gpu.device.set_onuncapturederror(Some(on_error.as_ref().unchecked_ref()));
    // The device keeps the handler: freed with the page.
    on_error.forget();
    let weak = Arc::downgrade(&gpu);
    js::on_settled(gpu.device.lost(), move |info| {
        let (Some(g), Ok(info)) = (weak.upgrade(), info) else { return };
        let reason = js::string(&info, "reason");
        let message = js::string(&info, "message");
        g.errors.lock().unwrap().push(format!("device lost ({reason}): {message}"));
        // "destroyed" is the device being dropped, not a loss.
        if reason != "destroyed" {
            g.lost.lock().unwrap().get_or_insert_with(|| format!("{reason}: {message}"));
        }
    });
    let info = DeviceInfo { name: format!("{name} (WebGPU)"), is_hardware: !fallback, is_discrete: false, ..Default::default() };
    // Worked out once: recording a draw checks them, and each feature is looked up by name.
    let capabilities = Capabilities {
        compute: true,
        texture1d: true,
        rasterizer: true,
        dual_source_blending: gpu.has("dual-source-blending"),
        shader_16bit: gpu.has("shader-f16"),
        reusable_lists: true,
        dynamic_constant_buffers: true,
        depth_clamp: gpu.has("depth-clip-control"),
        timestamps: gpu.has("timestamp-query"),
        vertex_buffers: true,
        ..Default::default()
    };
    Ok(Arc::new(WebGpuDevice { gpu, info, capabilities }))
}

pub(crate) struct Gpu {
    thread: super::WebThread,
    device: js::GpuDevice,
    queue: js::GpuQueue,
    features: std::collections::HashSet<String>,
    /// Shader modules made, by the stage's WGSL as given: its remapped module is the same each time.
    #[cfg_attr(not(feature = "webgpu"), allow(dead_code))]
    modules: Mutex<std::collections::HashMap<Vec<u8>, js::GpuShaderModule>>,
    /// The shader modules of laid out WGSL, by its text.
    texts: Mutex<Vec<(Arc<str>, js::GpuShaderModule)>>,
    /// Bind group layouts by their entries, so pipelines of equal layouts share bind groups.
    layouts: Mutex<std::collections::HashMap<Vec<LayoutEntry>, Arc<GroupLayout>>>,
    pipeline_layouts: Mutex<std::collections::HashMap<Vec<u64>, js::GpuPipelineLayout>>,
    /// Bind groups by layout and what they hold.
    groups: Mutex<Groups>,
    timeline: Arc<Mutex<Timeline>>,
    /// The largest constant buffer and storage buffer bindings.
    binding_limits: [u64; 2],
    errors: Mutex<Vec<String>>,
    lost: Mutex<Option<String>>,
}

single_threaded!(Gpu);

impl Drop for Gpu {
    fn drop(&mut self) {
        self.device.set_onuncapturederror(None);
        self.device.destroy();
    }
}

impl Gpu {
    fn has(&self, feature: &str) -> bool {
        self.features.contains(feature)
    }

    fn limit(&self, name: &str) -> u64 {
        js::number(&self.device.limits(), name) as u64
    }

    fn check_lost(&self) -> Result<()> {
        self.thread.check()?;
        match self.lost.lock().unwrap().clone() {
            Some(reason) => Err(Error::DeviceLost { reason, report: None }),
            None => Ok(()),
        }
    }

    /// Submit `encoder`'s work, with a fence completing when the queue has run it.
    fn submit(gpu: &Arc<Gpu>, encoder: &js::GpuCommandEncoder) -> Result<Arc<dyn FenceImpl>> {
        gpu.check_lost()?;
        let commands = encoder.finish().map_err(js_err)?;
        gpu.queue.submit(&array([commands])).map_err(js_err)?;
        let value = {
            let mut t = gpu.timeline.lock().unwrap();
            t.submitted += 1;
            t.submitted
        };
        Timeline::ask(&gpu.timeline, &gpu.queue);
        Ok(Arc::new(WebGpuFence { timeline: gpu.timeline.clone(), value }))
    }

    fn encoder(&self) -> Result<js::GpuCommandEncoder> {
        self.device.create_command_encoder().map_err(js_err)
    }

    /// What `name` allows on this device.
    fn format_features(&self, name: &str) -> FormatFeatures {
        format_features(name, self)
    }
}

/// A completion flag with the tasks waiting for it.
struct Signal<T> {
    result: Option<T>,
    wakers: Vec<Waker>,
}

impl<T> Default for Signal<T> {
    fn default() -> Self {
        Self { result: None, wakers: Vec::new() }
    }
}

impl<T> Signal<T> {
    fn complete(&mut self, result: T) {
        self.result = Some(result);
        for w in self.wakers.drain(..) {
            w.wake();
        }
    }
    fn register(&mut self, waker: &Waker) {
        if self.result.is_some() {
            waker.wake_by_ref();
        } else if !self.wakers.iter().any(|w| w.will_wake(waker)) {
            self.wakers.push(waker.clone());
        }
    }
}

/// The submissions of the queue and how many are done. One `onSubmittedWorkDone` is waited for
/// at a time, for every submission made before it was asked: a frame submits several lists, and
/// a promise for each cost more than the lists.
#[derive(Default)]
struct Timeline {
    submitted: u64,
    completed: u64,
    waiting: bool,
    /// Submissions (first, last) whose wait was refused, and why.
    failed: Vec<(u64, u64, Error)>,
    wakers: Vec<(u64, Waker)>,
}

single_threaded!(Timeline);

impl Timeline {
    fn ask(this: &Arc<Mutex<Timeline>>, queue: &js::GpuQueue) {
        let asked = {
            let mut t = this.lock().unwrap();
            if t.waiting || t.completed >= t.submitted {
                return;
            }
            t.waiting = true;
            t.submitted
        };
        let (timeline, again) = (this.clone(), queue.clone());
        js::on_settled(queue.on_submitted_work_done(), move |r| {
            let woken: Vec<Waker> = {
                let mut t = timeline.lock().unwrap();
                if let Err(e) = r {
                    let first = t.completed + 1;
                    t.failed.push((first, asked, Error::Backend(js::message(&e))));
                }
                t.completed = asked;
                t.waiting = false;
                let (done, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut t.wakers).into_iter().partition(|(v, _)| *v <= asked);
                t.wakers = rest;
                done.into_iter().map(|(_, w)| w).collect()
            };
            // Those made since.
            Timeline::ask(&timeline, &again);
            woken.into_iter().for_each(Waker::wake);
        });
    }
}

/// Completion of a submission.
struct WebGpuFence {
    timeline: Arc<Mutex<Timeline>>,
    value: u64,
}

impl FenceImpl for WebGpuFence {
    fn is_done(&self) -> bool {
        self.timeline.lock().unwrap().completed >= self.value
    }
    fn register_waker(&self, waker: &Waker) -> bool {
        let mut t = self.timeline.lock().unwrap();
        if t.completed >= self.value {
            waker.wake_by_ref();
        } else if !t.wakers.iter().any(|(v, w)| *v == self.value && w.will_wake(waker)) {
            t.wakers.push((self.value, waker.clone()));
        }
        true
    }
    fn wait(&self) -> Result<()> {
        let t = self.timeline.lock().unwrap();
        if t.completed < self.value {
            return Err(Error::Unsupported("blocking on GPU work in a browser: await the fence instead".into()));
        }
        t.failed.iter().find(|(a, b, _)| (*a..=*b).contains(&self.value)).map_or(Ok(()), |(_, _, e)| Err(e.clone()))
    }
}

// ---------------------------------------------------------------------------------------------
// Formats

/// The WebGPU name of a compushady format.
pub fn web_format(f: Format) -> Option<&'static str> {
    Some(match f {
        Format::R32G32B32A32_FLOAT => "rgba32float",
        Format::R32G32B32A32_UINT => "rgba32uint",
        Format::R32G32B32A32_SINT => "rgba32sint",
        Format::R16G16B16A16_FLOAT => "rgba16float",
        Format::R16G16B16A16_UNORM => "rgba16unorm",
        Format::R16G16B16A16_UINT => "rgba16uint",
        Format::R16G16B16A16_SNORM => "rgba16snorm",
        Format::R16G16B16A16_SINT => "rgba16sint",
        Format::R32G32_FLOAT => "rg32float",
        Format::R32G32_UINT => "rg32uint",
        Format::R32G32_SINT => "rg32sint",
        Format::R10G10B10A2_UNORM => "rgb10a2unorm",
        Format::R10G10B10A2_UINT => "rgb10a2uint",
        Format::R8G8B8A8_UNORM => "rgba8unorm",
        Format::R8G8B8A8_UNORM_SRGB => "rgba8unorm-srgb",
        Format::R8G8B8A8_UINT => "rgba8uint",
        Format::R8G8B8A8_SNORM => "rgba8snorm",
        Format::R8G8B8A8_SINT => "rgba8sint",
        Format::R16G16_FLOAT => "rg16float",
        Format::R16G16_UNORM => "rg16unorm",
        Format::R16G16_UINT => "rg16uint",
        Format::R16G16_SNORM => "rg16snorm",
        Format::R16G16_SINT => "rg16sint",
        Format::D32_FLOAT => "depth32float",
        Format::D16_UNORM => "depth16unorm",
        Format::R32_FLOAT => "r32float",
        Format::R32_UINT => "r32uint",
        Format::R32_SINT => "r32sint",
        Format::R8G8_UNORM => "rg8unorm",
        Format::R8G8_UINT => "rg8uint",
        Format::R8G8_SNORM => "rg8snorm",
        Format::R8G8_SINT => "rg8sint",
        Format::R16_FLOAT => "r16float",
        Format::R16_UNORM => "r16unorm",
        Format::R16_UINT => "r16uint",
        Format::R16_SNORM => "r16snorm",
        Format::R16_SINT => "r16sint",
        Format::R8_UNORM => "r8unorm",
        Format::R8_UINT => "r8uint",
        Format::R8_SNORM => "r8snorm",
        Format::R8_SINT => "r8sint",
        Format::B8G8R8A8_UNORM => "bgra8unorm",
        Format::B8G8R8A8_UNORM_SRGB => "bgra8unorm-srgb",
        Format::BC1_UNORM => "bc1-rgba-unorm",
        Format::BC1_UNORM_SRGB => "bc1-rgba-unorm-srgb",
        Format::BC2_UNORM => "bc2-rgba-unorm",
        Format::BC2_UNORM_SRGB => "bc2-rgba-unorm-srgb",
        Format::BC3_UNORM => "bc3-rgba-unorm",
        Format::BC3_UNORM_SRGB => "bc3-rgba-unorm-srgb",
        Format::BC4_UNORM => "bc4-r-unorm",
        Format::BC4_SNORM => "bc4-r-snorm",
        Format::BC5_UNORM => "bc5-rg-unorm",
        Format::BC5_SNORM => "bc5-rg-snorm",
        Format::BC6H_UF16 => "bc6h-rgb-ufloat",
        Format::BC6H_SF16 => "bc6h-rgb-float",
        Format::BC7_UNORM => "bc7-rgba-unorm",
        Format::BC7_UNORM_SRGB => "bc7-rgba-unorm-srgb",
        Format::ETC2_R8G8B8_UNORM => "etc2-rgb8unorm",
        Format::ETC2_R8G8B8_UNORM_SRGB => "etc2-rgb8unorm-srgb",
        Format::ETC2_R8G8B8A1_UNORM => "etc2-rgb8a1unorm",
        Format::ETC2_R8G8B8A1_UNORM_SRGB => "etc2-rgb8a1unorm-srgb",
        Format::ETC2_R8G8B8A8_UNORM => "etc2-rgba8unorm",
        Format::ETC2_R8G8B8A8_UNORM_SRGB => "etc2-rgba8unorm-srgb",
        Format::EAC_R11_UNORM => "eac-r11unorm",
        Format::EAC_R11_SNORM => "eac-r11snorm",
        Format::EAC_R11G11_UNORM => "eac-rg11unorm",
        Format::EAC_R11G11_SNORM => "eac-rg11snorm",
        // ASTC_{W}X{H}_UNORM = 0x1100 + 4·i, _UNORM_SRGB at +1 (WebGPU has no HDR ASTC).
        f if (0x1100..=0x1135).contains(&f.0) && f.0 % 4 < 2 => {
            const BLOCKS: [&str; 14] = ["4x4", "5x4", "5x5", "6x5", "6x6", "8x5", "8x6", "8x8", "10x5", "10x6", "10x8", "10x10", "12x10", "12x12"];
            const UNORM: [&str; 14] = [
                "astc-4x4-unorm", "astc-5x4-unorm", "astc-5x5-unorm", "astc-6x5-unorm", "astc-6x6-unorm", "astc-8x5-unorm", "astc-8x6-unorm", "astc-8x8-unorm",
                "astc-10x5-unorm", "astc-10x6-unorm", "astc-10x8-unorm", "astc-10x10-unorm", "astc-12x10-unorm", "astc-12x12-unorm",
            ];
            const SRGB: [&str; 14] = [
                "astc-4x4-unorm-srgb", "astc-5x4-unorm-srgb", "astc-5x5-unorm-srgb", "astc-6x5-unorm-srgb", "astc-6x6-unorm-srgb", "astc-8x5-unorm-srgb",
                "astc-8x6-unorm-srgb", "astc-8x8-unorm-srgb", "astc-10x5-unorm-srgb", "astc-10x6-unorm-srgb", "astc-10x8-unorm-srgb", "astc-10x10-unorm-srgb",
                "astc-12x10-unorm-srgb", "astc-12x12-unorm-srgb",
            ];
            let _ = BLOCKS;
            let i = (f.0 as usize - 0x1100) / 4;
            if f.0 % 4 == 0 { UNORM[i] } else { SRGB[i] }
        }
        Format::R9G9B9E5_SHAREDEXP => "rgb9e5ufloat",
        Format::R11G11B10_FLOAT => "rg11b10ufloat",
        Format::D32_FLOAT_S8X24_UINT => "depth32float-stencil8",
        // D24_UNORM_S8_UINT (Depth24Plus is not byte-addressable for copies), NV12 and P010: none.
        _ => return None,
    })
}

/// The `&'static` name of a WebGPU format compushady knows.
fn static_name(name: &str) -> Option<&'static str> {
    Format::ALL.iter().filter_map(|f| web_format(*f)).find(|n| *n == name)
}

/// The compushady formats of a WebGPU format.
fn formats_of(name: &str) -> impl Iterator<Item = Format> + '_ {
    Format::ALL.iter().copied().filter(move |f| web_format(*f) == Some(name))
}

/// The sRGB twin of a format (its view format under `mutable_format`), if it has one.
fn srgb_twin(name: &str) -> Option<&'static str> {
    match name.strip_suffix("-srgb") {
        Some(base) => static_name(base),
        None => static_name(&format!("{name}-srgb")),
    }
}

fn is_depth_stencil(name: &str) -> bool {
    name.starts_with("depth") || name == "stencil8"
}

fn has_stencil(name: &str) -> bool {
    name.ends_with("stencil8")
}

/// The format of one aspect of a format (copies and plane views).
fn aspect_format(name: &'static str, plane: crate::Plane) -> Option<&'static str> {
    match (plane, name) {
        (crate::Plane::All, n) => Some(n),
        (crate::Plane::Depth, "depth32float-stencil8") => Some("depth32float"),
        (crate::Plane::Depth, n) if n.starts_with("depth") && !has_stencil(n) => Some(n),
        (crate::Plane::Stencil, n) if has_stencil(n) => Some("stencil8"),
        _ => None,
    }
}

fn aspect(plane: crate::Plane) -> &'static str {
    match plane {
        crate::Plane::Depth => "depth-only",
        crate::Plane::Stencil => "stencil-only",
        _ => "all",
    }
}

/// What a format allows on a device (WebGPU's format tables, with the device's features).
#[derive(Clone, Copy, Default)]
struct FormatFeatures {
    /// GPUTextureUsage bits.
    usages: u32,
    storage_read_write: bool,
    msaa: bool,
    resolve: bool,
    filterable: bool,
    blendable: bool,
}

fn format_features(name: &str, gpu: &Gpu) -> FormatFeatures {
    use texture_usage::*;
    let basic = COPY_SRC | COPY_DST | TEXTURE_BINDING;
    let attachment = basic | RENDER_ATTACHMENT;
    let storage = basic | STORAGE_BINDING;
    let all = attachment | STORAGE_BINDING;
    // (multisample, resolve, read-write storage, usages)
    let (msaa, resolve, rw, usages) = match name {
        "r8unorm" | "r16float" | "rg8unorm" | "rg16float" | "rgba8unorm-srgb" | "bgra8unorm-srgb" | "rgb10a2unorm" => (true, true, false, attachment),
        "rgba8unorm" | "rgba16float" => (true, true, false, all),
        "bgra8unorm" => (true, true, false, if gpu.has("bgra8unorm-storage") { all } else { attachment }),
        "r8snorm" | "rg8snorm" | "rgb9e5ufloat" => (false, false, false, basic),
        "r8uint" | "r8sint" | "r16uint" | "r16sint" | "rg8uint" | "rg8sint" | "rg16uint" | "rg16sint" | "rgb10a2uint" => (true, false, false, attachment),
        "r32uint" | "r32sint" => (true, false, true, all),
        "r32float" => (true, false, true, all),
        "rgba8snorm" => (false, false, false, storage),
        "rgba8uint" | "rgba8sint" | "rgba16uint" | "rgba16sint" => (true, false, false, all),
        "rg32uint" | "rg32sint" | "rg32float" | "rgba32uint" | "rgba32sint" | "rgba32float" => (false, false, false, all),
        "rg11b10ufloat" if gpu.has("rg11b10ufloat-renderable") => (true, true, false, attachment),
        "rg11b10ufloat" => (false, false, false, basic),
        "r16unorm" | "r16snorm" | "rg16unorm" | "rg16snorm" | "rgba16unorm" | "rgba16snorm" if gpu.has("texture-formats-tier1") => (true, true, false, all),
        "r16unorm" | "r16snorm" | "rg16unorm" | "rg16snorm" | "rgba16unorm" | "rgba16snorm" => return FormatFeatures::default(),
        "depth16unorm" | "depth24plus" | "depth24plus-stencil8" | "depth32float" | "stencil8" => (true, false, false, attachment),
        "depth32float-stencil8" if gpu.has("depth32float-stencil8") => (true, false, false, attachment),
        n if n.starts_with("bc") && gpu.has("texture-compression-bc") => (false, false, false, basic),
        n if (n.starts_with("etc2") || n.starts_with("eac")) && gpu.has("texture-compression-etc2") => (false, false, false, basic),
        n if n.starts_with("astc") && gpu.has("texture-compression-astc") => (false, false, false, basic),
        _ => return FormatFeatures::default(),
    };
    let int = name.contains("uint") || name.contains("sint") || name == "stencil8";
    let float32 = matches!(name, "r32float" | "rg32float" | "rgba32float");
    let float = !int && !is_depth_stencil(name);
    let filterable = float && (!float32 || gpu.has("float32-filterable"));
    let blendable = float && (!float32 || gpu.has("float32-blendable")) && usages & RENDER_ATTACHMENT != 0;
    FormatFeatures { usages, storage_read_write: rw, msaa, resolve, filterable, blendable }
}

#[cfg(feature = "webgpu")]
/// The storage texture formats naga and WebGPU share, both ways.
const STORAGE_FORMATS: &[(naga::StorageFormat, &str)] = {
    use naga::StorageFormat as S;
    &[
        (S::R8Unorm, "r8unorm"),
        (S::R8Snorm, "r8snorm"),
        (S::R8Uint, "r8uint"),
        (S::R8Sint, "r8sint"),
        (S::R16Uint, "r16uint"),
        (S::R16Sint, "r16sint"),
        (S::R16Float, "r16float"),
        (S::R16Unorm, "r16unorm"),
        (S::R16Snorm, "r16snorm"),
        (S::Rg8Unorm, "rg8unorm"),
        (S::Rg8Snorm, "rg8snorm"),
        (S::Rg8Uint, "rg8uint"),
        (S::Rg8Sint, "rg8sint"),
        (S::R32Uint, "r32uint"),
        (S::R32Sint, "r32sint"),
        (S::R32Float, "r32float"),
        (S::Rg16Uint, "rg16uint"),
        (S::Rg16Sint, "rg16sint"),
        (S::Rg16Float, "rg16float"),
        (S::Rg16Unorm, "rg16unorm"),
        (S::Rg16Snorm, "rg16snorm"),
        (S::Rgba8Unorm, "rgba8unorm"),
        (S::Rgba8Snorm, "rgba8snorm"),
        (S::Rgba8Uint, "rgba8uint"),
        (S::Rgba8Sint, "rgba8sint"),
        (S::Bgra8Unorm, "bgra8unorm"),
        (S::Rgb10a2Uint, "rgb10a2uint"),
        (S::Rgb10a2Unorm, "rgb10a2unorm"),
        (S::Rg11b10Ufloat, "rg11b10ufloat"),
        (S::Rg32Uint, "rg32uint"),
        (S::Rg32Sint, "rg32sint"),
        (S::Rg32Float, "rg32float"),
        (S::Rgba16Uint, "rgba16uint"),
        (S::Rgba16Sint, "rgba16sint"),
        (S::Rgba16Float, "rgba16float"),
        (S::Rgba16Unorm, "rgba16unorm"),
        (S::Rgba16Snorm, "rgba16snorm"),
        (S::Rgba32Uint, "rgba32uint"),
        (S::Rgba32Sint, "rgba32sint"),
        (S::Rgba32Float, "rgba32float"),
    ]
};

#[cfg(feature = "webgpu")]
fn storage_format(f: naga::StorageFormat) -> Option<&'static str> {
    STORAGE_FORMATS.iter().find(|(s, _)| *s == f).map(|(_, n)| *n)
}

#[cfg(feature = "webgpu")]
fn naga_storage_format(name: &str) -> Option<naga::StorageFormat> {
    STORAGE_FORMATS.iter().find(|(_, n)| *n == name).map(|(s, _)| *s)
}

fn format_name(f: Format) -> String {
    f.name().map_or_else(|| format!("{f:?}"), str::to_string)
}

// ---------------------------------------------------------------------------------------------
// Resources

enum Kind {
    /// `upload`: the CPU copy of an Upload buffer, written with `queue.writeBuffer` (in 4-byte
    /// aligned spans, its bytes around an unaligned write) and read by synchronous reads.
    Buffer { buffer: js::GpuBuffer, alloc: u64, upload: Option<Mutex<Vec<u8>>> },
    /// `view` sees every mip level (SRVs); `single` only the first one (storage bindings and
    /// render targets need single-level views).
    Texture { texture: js::GpuTexture, view: js::GpuTextureView, single: js::GpuTextureView, format: &'static str, usage: u32 },
}

pub struct WebGpuResource {
    gpu: Arc<Gpu>,
    kind: Kind,
    info: ResourceInfo,
    /// Set on mip views: the level they show and the texture they view (kept alive).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show and the buffer they view (kept alive).
    buffer_view: Option<(crate::view::ResolvedBufferView, Arc<dyn ResourceImpl>)>,
    /// Destroyed on drop: not views (which share what they view) nor canvas textures.
    owned: bool,
}

single_threaded!(WebGpuResource);

impl Drop for WebGpuResource {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        match &self.kind {
            Kind::Buffer { buffer, .. } => buffer.destroy(),
            Kind::Texture { texture, .. } => texture.destroy(),
        }
    }
}

fn texture_view(texture: &js::GpuTexture, entries: &[(&str, JsValue)]) -> Result<js::GpuTextureView> {
    texture.create_view(&obj(entries)).map_err(js_err)
}

impl WebGpuResource {
    fn new_buffer(gpu: Arc<Gpu>, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on WebGPU".into()));
        }
        let alloc = desc.size.next_multiple_of(4).max(4);
        if alloc > gpu.limit("maxBufferSize") {
            return Err(Error::Buffer(format!("{} bytes is above this WebGPU device's maxBufferSize ({})", desc.size, gpu.limit("maxBufferSize"))));
        }
        use buffer_usage::*;
        let usage = match desc.heap_type {
            HeapType::Readback => MAP_READ | COPY_DST,
            _ => STORAGE | UNIFORM | COPY_SRC | COPY_DST | INDIRECT | INDEX | VERTEX,
        };
        let buffer = gpu.device.create_buffer(&obj(&[("size", v(alloc as f64)), ("usage", v(usage))])).map_err(|e| Error::Buffer(js::message(&e)))?;
        let upload = (desc.heap_type == HeapType::Upload).then(|| Mutex::new(vec![0u8; alloc as usize]));
        Ok(Self {
            gpu,
            kind: Kind::Buffer { buffer, alloc, upload },
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc, row_pitch: 0, heap_type: desc.heap_type },
            view_of: None,
            buffer_view: None,
            owned: true,
        })
    }

    fn new_texture(gpu: Arc<Gpu>, desc: &TextureDesc) -> Result<Self> {
        let err = |m: String| match desc.dimension {
            TextureDimension::D1 => Error::Texture1D(m),
            TextureDimension::D2 => Error::Texture2D(m),
            TextureDimension::D3 => Error::Texture3D(m),
        };
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on WebGPU".into()));
        }
        if desc.dimension == TextureDimension::D1 && desc.slices > 1 {
            return Err(Error::Unsupported("Texture1D arrays on WebGPU".into()));
        }
        let format = web_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let (bw, bh) = desc.format.block_extent();
        if desc.format.is_compressed() && (desc.width % bw != 0 || desc.height % bh != 0) {
            return Err(Error::Unsupported(format!("{} textures of {}x{} on WebGPU: the size must be a multiple of the {bw}x{bh} block", format_name(desc.format), desc.width, desc.height)));
        }
        let allowed = gpu.format_features(format).usages;
        if allowed == 0 {
            return Err(err(format!("{} textures on this WebGPU device", format_name(desc.format))));
        }
        use texture_usage::*;
        let mut usage = COPY_SRC | COPY_DST | TEXTURE_BINDING;
        if allowed & STORAGE_BINDING != 0 && !is_depth_stencil(format) {
            usage |= STORAGE_BINDING;
        }
        if desc.dimension == TextureDimension::D2 && allowed & RENDER_ATTACHMENT != 0 {
            usage |= RENDER_ATTACHMENT;
        }
        if desc.samples > 1 {
            // WebGPU has no copies or storage for multisampled textures.
            usage = RENDER_ATTACHMENT | TEXTURE_BINDING;
        }
        let (dimension, view_dimension, layers) = match desc.dimension {
            TextureDimension::D1 => ("1d", "1d", 1),
            TextureDimension::D2 => ("2d", if desc.slices > 1 { "2d-array" } else { "2d" }, desc.slices.max(1)),
            TextureDimension::D3 => ("3d", "3d", desc.depth.max(1)),
        };
        // A mutable_format texture's views may use its sRGB twin (spec §4.2).
        let view_formats = match srgb_twin(format) {
            Some(twin) if desc.mutable_format => array([twin]),
            _ => js_sys::Array::new(),
        };
        let texture = gpu
            .device
            .create_texture(&obj(&[
                ("size", array([desc.width, desc.height.max(1), layers]).into()),
                ("mipLevelCount", v(desc.mips.max(1))),
                ("sampleCount", v(desc.samples.max(1))),
                ("dimension", v(dimension)),
                ("format", v(format)),
                ("usage", v(usage)),
                ("viewFormats", view_formats.into()),
            ]))
            .map_err(|e| err(js::message(&e)))?;
        let view = texture_view(&texture, &[("dimension", v(view_dimension))])?;
        let single = if desc.mips > 1 { texture_view(&texture, &[("dimension", v(view_dimension)), ("mipLevelCount", v(1))])? } else { view.clone() };
        let (row_pitch, size) = match desc.format.pixel_size() {
            Some(pixel) if crate::layout::is_legacy(desc.format) => {
                let row_pitch = (desc.width * pixel).next_multiple_of(ROW_ALIGN);
                let size = match desc.dimension {
                    TextureDimension::D1 => row_pitch as u64,
                    TextureDimension::D2 => row_pitch as u64 * desc.height as u64,
                    TextureDimension::D3 => row_pitch as u64 * desc.height as u64 * desc.depth as u64,
                };
                (row_pitch, size)
            }
            _ => crate::layout::mip0_layout(desc, ROW_ALIGN),
        };
        Ok(Self {
            gpu,
            kind: Kind::Texture { texture, view, single, format, usage },
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
            owned: true,
        })
    }

    fn buffer(&self) -> Option<&js::GpuBuffer> {
        match &self.kind {
            Kind::Buffer { buffer, .. } => Some(buffer),
            Kind::Texture { .. } => None,
        }
    }

    /// The range of its GPUBuffer a buffer binds: a buffer view's (its size rounded up to whole
    /// words), the whole allocation otherwise.
    fn binding_range(&self) -> (u64, u64) {
        let alloc = match &self.kind {
            Kind::Buffer { alloc, .. } => *alloc,
            Kind::Texture { .. } => 0,
        };
        match &self.buffer_view {
            Some((v, _)) => (v.offset, v.size.next_multiple_of(4).min(alloc - v.offset)),
            None => (0, alloc),
        }
    }

    /// A GPUTexelCopyTextureInfo of slice `slice`, mip `mip`, `plane` at `origin`.
    fn texel_copy(&self, slice: u32, mip: u32, plane: crate::Plane, origin: [u32; 3]) -> js_sys::Object {
        let Kind::Texture { texture, .. } = &self.kind else { unreachable!() };
        let z = if self.info.texture.is_some_and(|t| t.dimension == TextureDimension::D2) { slice } else { origin[2] };
        obj(&[("texture", texture.into()), ("mipLevel", v(mip)), ("origin", array([origin[0], origin[1], z]).into()), ("aspect", v(aspect(plane)))])
    }

    fn extent(&self, mip: u32) -> [u32; 3] {
        let t = self.info.texture.unwrap();
        let [width, height, depth] = t.mip_extent(mip);
        [width, height, if t.dimension == TextureDimension::D3 { depth } else { 1 }]
    }

    /// The buffer layout and copy size of a buffer copy of mip `mip` and `plane` (one slice):
    /// rows of blocks, and the size rounded up to whole blocks.
    fn block_copy(&self, buffer: &js::GpuBuffer, mip: u32, plane: crate::Plane, offset: u64) -> Result<(js_sys::Object, js_sys::Array)> {
        let t = self.info.texture.unwrap();
        let l = crate::layout::plane_layout(&t, mip, plane, ROW_ALIGN)?;
        let (bw, bh) = t.format.resolve_plane(plane)?.1.format.block_extent();
        let size = array([l.width.next_multiple_of(bw), l.height.next_multiple_of(bh), self.extent(mip)[2]]);
        let layout = obj(&[("buffer", buffer.into()), ("offset", v(offset as f64)), ("bytesPerRow", v(l.row_pitch)), ("rowsPerImage", v(l.blocks_high))]);
        Ok((layout, size))
    }

    /// Record a validated copy to `dst` on `enc`.
    fn record_copy(&self, enc: &js::GpuCommandEncoder, dst: &WebGpuResource, copy: &ResolvedCopy) -> Result<()> {
        match (*copy, &self.kind, &dst.kind) {
            (ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset }, Kind::Buffer { buffer: s, alloc: sa, .. }, Kind::Buffer { buffer: t, alloc: ta, .. }) => {
                // WebGPU copies 4-byte multiples; round up when both allocations allow it.
                let mut size = size;
                if size % 4 != 0 && src_offset + size.next_multiple_of(4) <= *sa && dst_offset + size.next_multiple_of(4) <= *ta {
                    size = size.next_multiple_of(4);
                }
                enc.copy_buffer_to_buffer(s, src_offset as f64, t, dst_offset as f64, size as f64).map_err(js_err)?;
            }
            (ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane }, Kind::Buffer { buffer, .. }, Kind::Texture { .. }) => {
                let (layout, size) = dst.block_copy(buffer, dst_mip, dst_plane, src_offset)?;
                enc.copy_buffer_to_texture(&layout, &dst.texel_copy(dst_slice, dst_mip, dst_plane, [0; 3]), &size).map_err(js_err)?;
            }
            (ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane }, Kind::Texture { .. }, Kind::Buffer { buffer, .. }) => {
                let (layout, size) = self.block_copy(buffer, src_mip, src_plane, dst_offset)?;
                enc.copy_texture_to_buffer(&self.texel_copy(src_slice, src_mip, src_plane, [0; 3]), &layout, &size).map_err(js_err)?;
            }
            (
                ResolvedCopy::TextureToTexture { src, dst: to, extent, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane },
                Kind::Texture { format: sf, .. },
                Kind::Texture { format: df, .. },
            ) => {
                let from = self.texel_copy(src_slice, src_mip, src_plane, src);
                let into = dst.texel_copy(dst_slice, dst_mip, dst_plane, to);
                // The region ends at the physical (block-rounded) edge of both mips.
                let format = self.info.texture.unwrap().format;
                let (bw, bh) = format.block_extent();
                let physical = |r: &WebGpuResource, mip: u32, at: [u32; 3]| {
                    let e = r.extent(mip);
                    (e[0].next_multiple_of(bw) - at[0], e[1].next_multiple_of(bh) - at[1])
                };
                let ((sw, sh), (dw, dh)) = (physical(self, src_mip, src), physical(dst, dst_mip, to));
                let (width, height) = (extent[0].next_multiple_of(bw).min(sw).min(dw), extent[1].next_multiple_of(bh).min(sh).min(dh));
                let size = array([width, height, extent[2]]);
                let (sp, dp) = (aspect_format(sf, src_plane).unwrap_or(sf), aspect_format(df, dst_plane).unwrap_or(df));
                let base = |n: &str| n.strip_suffix("-srgb").unwrap_or(n).to_string();
                if base(sp) == base(dp) {
                    enc.copy_texture_to_texture(&from, &into, &size).map_err(js_err)?;
                } else {
                    // D3D12/Vulkan copy between formats of the same texel size, WebGPU only
                    // between equal formats: through a buffer (same bytes), in rows of blocks.
                    let block = format.resolve_plane(src_plane)?.1.format.block_size().unwrap_or(4);
                    let (row, rows) = ((width / bw * block).next_multiple_of(ROW_ALIGN), height / bh);
                    let staging = self
                        .gpu
                        .device
                        .create_buffer(&obj(&[("size", v((row * rows * extent[2]).max(4) as f64)), ("usage", v(buffer_usage::COPY_SRC | buffer_usage::COPY_DST))]))
                        .map_err(js_err)?;
                    let layout = obj(&[("buffer", staging.clone().into()), ("offset", v(0)), ("bytesPerRow", v(row)), ("rowsPerImage", v(rows))]);
                    enc.copy_texture_to_buffer(&from, &layout, &size).map_err(js_err)?;
                    enc.copy_buffer_to_texture(&layout, &into, &size).map_err(js_err)?;
                }
            }
            _ => unreachable!("resolve_copy guarantees matching kinds"),
        }
        Ok(())
    }
}

impl ResourceImpl for WebGpuResource {
    fn copy_image_bitmap(&self, bitmap: &JsValue, width: u32, height: u32) -> Result<()> {
        let Kind::Texture { texture, .. } = &self.kind else { return Err(Error::Value("copy_image_bitmap writes a texture".into())) };
        let source = obj(&[("source", bitmap.clone())]);
        let destination = obj(&[("texture", texture.clone().into())]);
        self.gpu.device.queue().copy_external_image_to_texture(&source, &destination, &array([width, height])).map_err(js_err)
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn map(&self) -> Result<*mut u8> {
        Err(Error::Unsupported("mapped buffers on WebGPU".into()))
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn row_alignment(&self) -> u32 {
        ROW_ALIGN
    }
    fn is_view(&self) -> bool {
        self.view_of.is_some() || self.buffer_view.is_some()
    }
    fn can_be_target(&self) -> bool {
        matches!(&self.kind, Kind::Texture { usage, .. } if usage & texture_usage::RENDER_ATTACHMENT != 0)
    }
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }

    fn view(&self, this: &Arc<dyn ResourceImpl>, view: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let (Some(t), Kind::Texture { texture, format: base, usage, .. }) = (self.info.texture, &self.kind) else {
            return Err(Error::Value("views are views of textures".into()));
        };
        let format = if view.plane != crate::Plane::All {
            aspect_format(base, view.plane).ok_or_else(|| Error::Unsupported(format!("{:?} views of {} on WebGPU", view.plane, format_name(t.format))))?
        } else if view.format == t.format {
            *base
        } else {
            match (web_format(view.format), srgb_twin(base)) {
                (Some(f), Some(twin)) if f == twin => twin,
                _ => return Err(Error::Unsupported(format!("WebGPU views can only switch to the sRGB twin ({:?} asked)", view.format))),
            }
        };
        let dimension = match (t.dimension, view.array) {
            _ if view.cube && view.array => "cube-array",
            _ if view.cube => "cube",
            (TextureDimension::D1, _) => "1d",
            (TextureDimension::D2, true) => "2d-array",
            (TextureDimension::D2, false) => "2d",
            (TextureDimension::D3, _) => "3d",
        };
        // What the view's format allows of the texture's usage (an sRGB twin is never storage).
        let usage = usage & self.gpu.format_features(format).usages;
        let desc = |mips: u32| {
            vec![
                ("format", v(format)),
                ("dimension", v(dimension)),
                ("usage", v(usage)),
                ("aspect", v(aspect(view.plane))),
                ("baseMipLevel", v(view.mips.start)),
                ("mipLevelCount", v(mips)),
                ("baseArrayLayer", v(view.slices.start)),
                ("arrayLayerCount", v(view.slices.len() as u32)),
            ]
        };
        let full = texture_view(texture, &desc(view.mips.len() as u32))?;
        let single = if view.mips.len() > 1 { texture_view(texture, &desc(1))? } else { full.clone() };
        Ok(Arc::new(WebGpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Texture { texture: texture.clone(), view: full, single, format, usage },
            info: crate::view::view_info(&self.info, view, ROW_ALIGN),
            view_of: Some((view.clone(), this.clone())),
            buffer_view: None,
            owned: false,
        }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, view: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        let (Kind::Buffer { buffer, alloc, .. }, None) = (&self.kind, &self.buffer_view) else {
            return Err(Error::Value("buffer views are views of buffers".into()));
        };
        Ok(Arc::new(WebGpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Buffer { buffer: buffer.clone(), alloc: *alloc, upload: None },
            info: crate::view::buffer_view_info(&self.info, view),
            view_of: None,
            buffer_view: Some((*view, this.clone())),
            owned: false,
        }))
    }

    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        // A default-heap buffer: straight through the queue, which orders it with the submits.
        if let (Kind::Buffer { buffer, upload: None, .. }, HeapType::Default) = (&self.kind, self.info.heap_type) {
            return if offset % 4 == 0 && data.len() % 4 == 0 {
                self.gpu.queue.write_buffer(buffer, offset as f64, data).map_err(js_err)
            } else {
                Err(Error::Value("queue writes are whole words on WebGPU".into()))
            };
        }
        let Kind::Buffer { buffer, alloc, upload: Some(shadow) } = &self.kind else {
            return Err(Error::Unsupported("writing to buffers other than HEAP_UPLOAD ones on WebGPU".into()));
        };
        if data.is_empty() {
            return Ok(());
        }
        let start = offset as usize;
        let end = start + data.len();
        // writeBuffer needs 4-byte aligned ranges: the enclosing aligned span.
        let a = start & !3;
        let b = end.next_multiple_of(4).min(*alloc as usize);
        let mut shadow = shadow.lock().unwrap();
        shadow[start..end].copy_from_slice(data);
        self.gpu.queue.write_buffer(buffer, a as f64, &shadow[a..b]).map_err(js_err)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        self.read_uninit(offset, crate::backend::as_uninit(out))
    }

    fn read_uninit(&self, offset: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        match &self.kind {
            Kind::Buffer { upload: Some(shadow), .. } => {
                let shadow = shadow.lock().unwrap();
                fill(out, &shadow[offset as usize..offset as usize + out.len()]);
                Ok(())
            }
            Kind::Buffer { .. } if self.info.heap_type == HeapType::Readback => Err(Error::Unsupported("synchronous readback in a browser: use readback_async".into())),
            Kind::Buffer { .. } => Err(Error::Unsupported("reading HEAP_DEFAULT buffers on WebGPU: copy them to a HEAP_READBACK buffer".into())),
            Kind::Texture { .. } => Err(Error::Value("textures are not CPU visible".into())),
        }
    }

    fn read_async(&self, offset: u64, len: usize) -> BoxFuture<Result<Vec<u8>>> {
        match &self.kind {
            Kind::Buffer { buffer, alloc, upload: None } if self.info.heap_type == HeapType::Readback && len > 0 => {
                // mapAsync wants an offset of a multiple of 8, a size of a multiple of 4.
                let a = offset & !7;
                let b = (offset + len as u64).next_multiple_of(4).min(*alloc).max(a + 4);
                let state = Arc::new(Mutex::new(Signal::default()));
                let signal = state.clone();
                js::on_settled(buffer.map_async(js::MAP_READ, a as f64, (b - a) as f64), move |r| {
                    signal.lock().unwrap().complete(r.map(|_| ()).map_err(|e| js::message(&e)));
                });
                Box::pin(MapRead { state, buffer: buffer.clone(), range: (a, b), start: (offset - a) as usize, len })
            }
            _ => super::read_now(self, offset, len),
        }
    }
}

/// A pending `mapAsync` read.
struct MapRead {
    state: Arc<Mutex<Signal<std::result::Result<(), String>>>>,
    buffer: js::GpuBuffer,
    range: (u64, u64),
    start: usize,
    len: usize,
}

single_threaded!(MapRead);

impl Future for MapRead {
    type Output = Result<Vec<u8>>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Result<Vec<u8>>> {
        let mut state = self.state.lock().unwrap();
        match state.result.take() {
            None => {
                state.register(cx.waker());
                Poll::Pending
            }
            Some(Err(e)) => Poll::Ready(Err(Error::Backend(format!("unable to map buffer: {e}")))),
            Some(Ok(())) => {
                drop(state);
                let range = match self.buffer.get_mapped_range(self.range.0 as f64, (self.range.1 - self.range.0) as f64) {
                    Ok(r) => r,
                    Err(e) => return Poll::Ready(Err(Error::Backend(js::message(&e)))),
                };
                let out = js_sys::Uint8Array::new_with_byte_offset_and_length(&range, self.start as u32, self.len as u32).to_vec();
                self.buffer.unmap();
                Poll::Ready(Ok(out))
            }
        }
    }
}

pub struct WebGpuSampler {
    sampler: js::GpuSampler,
    filtering: bool,
}

single_threaded!(WebGpuSampler);

impl SamplerImpl for WebGpuSampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn as_web(r: &dyn ResourceImpl) -> Result<&WebGpuResource> {
    r.as_any().downcast_ref::<WebGpuResource>().ok_or_else(|| Error::Value("Expected a WebGPU Resource object".into()))
}

/// `r` as a UAV: a buffer, or a texture that shaders can write.
fn as_uav(r: &dyn ResourceImpl) -> Result<&WebGpuResource> {
    let r = as_web(r)?;
    match &r.kind {
        Kind::Texture { usage, .. } if usage & texture_usage::STORAGE_BINDING == 0 => {
            let format = r.info.texture.map_or_else(String::new, |t| format_name(t.format).to_string());
            Err(Error::Unsupported(format!("this {format} texture cannot be bound as storage on WebGPU (nor can any view of an sRGB texture)")))
        }
        _ => Ok(r),
    }
}

// ---------------------------------------------------------------------------------------------
// Bindings and pipelines

/// The GPUBindGroupLayoutEntry of a binding.
fn layout_entry(ty: &BindingType, binding: u32, visibility: u32) -> js_sys::Object {
    let (key, layout) = match ty {
        BindingType::Uniform { dynamic } => (
            "buffer",
            obj(&[("type", v("uniform")), ("hasDynamicOffset", v(dynamic.is_some())), ("minBindingSize", dynamic.map_or(JsValue::UNDEFINED, |w| v(w as f64)))]),
        ),
        BindingType::Storage { read_only } => ("buffer", obj(&[("type", v(if *read_only { "read-only-storage" } else { "storage" }))])),
        BindingType::Sampler(ty) => ("sampler", obj(&[("type", v(*ty))])),
        BindingType::Texture { sample_type, dimension, multisampled } => {
            ("texture", obj(&[("sampleType", v(*sample_type)), ("viewDimension", v(*dimension)), ("multisampled", v(*multisampled))]))
        }
        BindingType::StorageTexture { access, format, dimension } => ("storageTexture", obj(&[("access", v(*access)), ("format", v(*format)), ("viewDimension", v(*dimension))])),
    };
    obj(&[("binding", v(binding)), ("visibility", v(visibility)), (key, layout.into())])
}

/// A binding number, its type and the stages that see it.
type LayoutEntry = (u32, BindingType, u32);

/// A bind group layout and a number of its own.
struct GroupLayout {
    layout: js::GpuBindGroupLayout,
    id: u64,
}

single_threaded!(GroupLayout);

/// A bind group: what a pass compares, so one already set is not set again.
pub(crate) struct Group(js::GpuBindGroup);

single_threaded!(Group);

/// What a bind group holds, held weakly: a dead entry's address is not given to another object
/// while its `Weak` is here, so equal addresses are the same live object.
enum Held {
    Resource(std::sync::Weak<dyn ResourceImpl>),
    Sampler(std::sync::Weak<dyn SamplerImpl>),
}

impl Held {
    fn alive(&self) -> bool {
        match self {
            Held::Resource(r) => r.strong_count() > 0,
            Held::Sampler(s) => s.strong_count() > 0,
        }
    }
}

/// The bind groups made, by layout and the addresses of what they hold.
#[derive(Default)]
struct Groups {
    map: std::collections::HashMap<(u64, Vec<usize>), (Arc<Group>, Vec<Held>)>,
    /// The size at which those of let go resources are dropped.
    sweep: usize,
}

single_threaded!(Groups);

impl Gpu {
    fn group_layout(&self, entries: Vec<LayoutEntry>) -> Result<Arc<GroupLayout>> {
        let mut layouts = self.layouts.lock().unwrap();
        if let Some(l) = layouts.get(&entries) {
            return Ok(l.clone());
        }
        let desc = obj(&[("entries", array(entries.iter().map(|(b, ty, vis)| layout_entry(ty, *b, *vis))).into())]);
        let made = Arc::new(GroupLayout { layout: self.device.create_bind_group_layout(&desc).map_err(js_err)?, id: layouts.len() as u64 });
        layouts.insert(entries, made.clone());
        Ok(made)
    }

    fn pipeline_layout(&self, groups: &[Arc<GroupLayout>]) -> Result<js::GpuPipelineLayout> {
        let key: Vec<u64> = groups.iter().map(|g| g.id).collect();
        let mut made = self.pipeline_layouts.lock().unwrap();
        if let Some(l) = made.get(&key) {
            return Ok(l.clone());
        }
        let layout = self.device.create_pipeline_layout(&obj(&[("bindGroupLayouts", array(groups.iter().map(|g| g.layout.clone())).into())])).map_err(js_err)?;
        made.insert(key, layout.clone());
        Ok(layout)
    }

    /// The module of laid out WGSL: made once for a text.
    fn text_module(&self, source: &Arc<str>) -> Result<js::GpuShaderModule> {
        let mut texts = self.texts.lock().unwrap();
        if let Some((_, m)) = texts.iter().find(|(s, _)| Arc::ptr_eq(s, source) || **s == **source) {
            return Ok(m.clone());
        }
        let m = self.device.create_shader_module(&obj(&[("code", v(&**source))])).map_err(js_err)?;
        texts.push((source.clone(), m.clone()));
        Ok(m)
    }
}

struct Slot {
    class: BindingClass,
    index: u32,
    /// Its number in its bind group.
    binding: u32,
    ty: BindingType,
    visibility: u32,
}

#[cfg(feature = "webgpu")]
fn reflect(module: &naga::Module, var: &naga::GlobalVariable, class: BindingClass, resource: Option<&WebGpuResource>, sampler_filtering: bool) -> Result<BindingType> {
    use naga::{AddressSpace, ImageClass, ImageDimension, ScalarKind, StorageAccess, TypeInner};
    let view_dim = |dim: ImageDimension, arrayed: bool| match (dim, arrayed) {
        (ImageDimension::D1, _) => "1d",
        (ImageDimension::D2, false) => "2d",
        (ImageDimension::D2, true) => "2d-array",
        (ImageDimension::D3, _) => "3d",
        (ImageDimension::Cube, false) => "cube",
        (ImageDimension::Cube, true) => "cube-array",
    };
    Ok(match (var.space, &module.types[var.ty].inner) {
        (AddressSpace::Uniform, _) => BindingType::Uniform { dynamic: None },
        (AddressSpace::Storage { access }, _) => BindingType::Storage { read_only: !access.contains(StorageAccess::STORE) },
        (_, TypeInner::Sampler { comparison: true }) => BindingType::Sampler("comparison"),
        (_, TypeInner::Sampler { .. }) => BindingType::Sampler(if sampler_filtering { "filtering" } else { "non-filtering" }),
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Storage { format, access } }) => {
            let format = storage_format(*format).ok_or_else(|| Error::Unsupported(format!("storage format {format:?} on WebGPU")))?;
            let access = match (access.contains(StorageAccess::LOAD), access.contains(StorageAccess::STORE)) {
                (true, true) => "read-write",
                (true, false) => "read-only",
                _ => "write-only",
            };
            BindingType::StorageTexture { access, format, dimension: view_dim(*dim, *arrayed) }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Sampled { kind, multi } }) => {
            // Depth views bind as unfilterable floats; multisampled textures are never filtered.
            let filterable = resource
                .and_then(|r| match &r.kind {
                    Kind::Texture { format, .. } => Some(!is_depth_stencil(format) && r.gpu.format_features(format).filterable),
                    _ => None,
                })
                .unwrap_or(true)
                && !*multi;
            let sample_type = match kind {
                ScalarKind::Sint => "sint",
                ScalarKind::Uint => "uint",
                _ if filterable => "float",
                _ => "unfilterable-float",
            };
            BindingType::Texture { sample_type, dimension: view_dim(*dim, *arrayed), multisampled: *multi }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Depth { multi } }) => BindingType::Texture { sample_type: "depth", dimension: view_dim(*dim, *arrayed), multisampled: *multi },
        _ => return Err(Error::Unsupported(format!("resource type of {:?} ({class:?}) on WebGPU", var.name))),
    })
}

#[cfg(feature = "webgpu")]
/// The WGSL of a naga module, for `createShaderModule`.
fn to_wgsl(module: &naga::Module) -> Result<String> {
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(module)
        .map_err(|e| Error::Value(format!("invalid shader: {}", e.emit_to_string(""))))?;
    let code = naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|e| Error::Unsupported(format!("shader not expressible in WGSL: {e}")))?;
    // naga writes f32::MAX with the fewest digits that read back as it, which are above it:
    // browsers refuse the literal. The same value in full.
    Ok(code.replace("340282350000000000000000000000000000000f", "340282346638528859811704183484516925440f"))
}

#[cfg(feature = "webgpu")]
fn shader_module(gpu: &Gpu, module: &naga::Module) -> Result<js::GpuShaderModule> {
    let code = to_wgsl(module)?;
    gpu.device.create_shader_module(&obj(&[("code", v(code))])).map_err(js_err)
}

/// A frozen set of bindings of a pipeline: its bind groups, or the error building them gave.
pub(crate) struct WebGpuBindingVersion(Result<Vec<Arc<Group>>>);

single_threaded!(WebGpuBindingVersion);

/// The bind groups of a pipeline (one per class, or as its layout says) and the resources bound to them.
struct Bindings {
    gpu: Arc<Gpu>,
    layouts: Vec<Arc<GroupLayout>>,
    slots: Vec<Vec<Slot>>,
    resources: Mutex<[Vec<Option<Arc<dyn ResourceImpl>>>; 3]>,
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
    current: Mutex<Option<Arc<WebGpuBindingVersion>>>,
    dynamic_cbv: Vec<u32>,
    /// The dynamic CBV slots the layout has (group 0), by binding number: the order
    /// `setBindGroup` takes dynamic offsets in.
    dynamic_slots: Vec<u32>,
}

single_threaded!(Bindings);

impl Bindings {
    /// The dynamic offsets of group 0 for an operation's `offsets`.
    fn dynamic_offsets(&self, offsets: &[u32]) -> js_sys::Array {
        array(self.dynamic_slots.iter().map(|slot| offsets.get(*slot as usize).copied().unwrap_or(0)))
    }

    /// The resources of `desc`, all this backend's.
    fn resources(desc: &ComputeDescImpl<'_>) -> Result<[Vec<Option<Arc<dyn ResourceImpl>>>; 3]> {
        let checked = |r: &Option<Arc<dyn ResourceImpl>>| -> Result<Option<Arc<dyn ResourceImpl>>> {
            if let Some(r) = r {
                as_web(r.as_ref())?;
            }
            Ok(r.clone())
        };
        for r in desc.uav.iter().flatten() {
            as_uav(r.as_ref())?;
        }
        Ok([
            desc.cbv.iter().map(checked).collect::<Result<_>>()?,
            desc.srv.iter().map(checked).collect::<Result<_>>()?,
            desc.uav.iter().map(checked).collect::<Result<_>>()?,
        ])
    }

    /// The bindings as `layout` declares them.
    fn laid_out(gpu: Arc<Gpu>, layout: &crate::shaders::WgslLayout, desc: &ComputeDescImpl<'_>) -> Result<(Self, js::GpuPipelineLayout)> {
        if desc.bindless > 0 || desc.push_size > 0 || !desc.dynamic_cbv.is_empty() {
            return Err(Error::Unsupported("bindless, push constants or dynamic constant buffers with laid out WGSL".into()));
        }
        let mut slots: Vec<Vec<Slot>> = Vec::new();
        for (b, index) in layout.slots() {
            slots.resize_with(slots.len().max(b.group as usize + 1), Vec::new);
            slots[b.group as usize].push(Slot { class: b.ty.class(), index, binding: b.binding, ty: b.ty, visibility: b.visibility });
        }
        Self::finish(gpu, slots, Self::resources(desc)?, desc, Vec::new())
    }

    /// Remap the bindings of `modules` (one per stage) to compushady's bind groups and create
    /// the pipeline layout.
    #[cfg(feature = "webgpu")]
    fn new(gpu: Arc<Gpu>, modules: &mut [(&mut naga::Module, u32)], desc: &ComputeDescImpl<'_>) -> Result<(Self, js::GpuPipelineLayout)> {
        if desc.bindless > 0 {
            return Err(Error::Unsupported("bindless pipelines on WebGPU".into()));
        }
        if desc.push_size > 0 {
            return Err(Error::Unsupported("push constants on WebGPU (use a constant buffer)".into()));
        }
        let resources = Self::resources(desc)?;
        let sampler_filtering = desc.samplers.iter().flatten().any(|s| s.as_any().downcast_ref::<WebGpuSampler>().is_some_and(|s| s.filtering));

        let mut slots: Vec<Vec<Slot>> = (0..4).map(|_| Vec::new()).collect();
        for (module, stage) in modules.iter_mut() {
            let used = super::web_shaders::used_globals(module);
            let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
            for h in handles {
                let Some(binding) = module.global_variables[h].binding.clone() else { continue };
                let (class, index) = split_binding(binding.binding);
                if used.as_ref().is_some_and(|u| !u.contains(&h)) {
                    module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
                    continue;
                }
                let resource = match class {
                    BindingClass::Sampler => None,
                    c => resources[group_of(c)].get(index as usize).and_then(|r| r.as_ref()).and_then(|r| r.as_any().downcast_ref::<WebGpuResource>()),
                };
                if let Some(Kind::Texture { format, .. }) = resource.map(|r| &r.kind) {
                    if let Some(wanted) = naga_storage_format(format) {
                        super::web_shaders::adopt_storage_format(module, h, wanted);
                    }
                }
                narrow_storage_access(module, h);
                let mut ty = reflect(module, &module.global_variables[h], class, resource, sampler_filtering)?;
                if let (BindingClass::Cbv, Some(&window)) = (class, desc.dynamic_cbv.get(index as usize)) {
                    let BindingType::Uniform { .. } = ty else {
                        return Err(Error::Value(format!("dynamic constant buffer {index} is not a constant buffer in the shader")));
                    };
                    ty = BindingType::Uniform { dynamic: Some(window) };
                }
                module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
                let group = &mut slots[group_of(class)];
                match group.iter_mut().find(|s| s.index == index) {
                    Some(slot) => {
                        slot.visibility |= *stage;
                        // A buffer written by any stage is read-write for all of them.
                        if let (BindingType::Storage { read_only: a }, BindingType::Storage { read_only: b }) = (&mut slot.ty, ty) {
                            *a &= b;
                        }
                    }
                    None => group.push(Slot { class, index, binding: index, ty, visibility: *stage }),
                }
            }
        }

        let mut dynamic_slots: Vec<u32> = slots[group_of(BindingClass::Cbv)].iter().map(|s| s.index).filter(|i| (*i as usize) < desc.dynamic_cbv.len()).collect();
        dynamic_slots.sort_unstable();
        let max_dynamic = gpu.limit("maxDynamicUniformBuffersPerPipelineLayout");
        if dynamic_slots.len() as u64 > max_dynamic {
            return Err(Error::Unsupported(format!("{} dynamic constant buffers on this WebGPU device (at most {max_dynamic})", dynamic_slots.len())));
        }
        Self::finish(gpu, slots, resources, desc, dynamic_slots)
    }

    fn finish(gpu: Arc<Gpu>, slots: Vec<Vec<Slot>>, resources: [Vec<Option<Arc<dyn ResourceImpl>>>; 3], desc: &ComputeDescImpl<'_>, dynamic_slots: Vec<u32>) -> Result<(Self, js::GpuPipelineLayout)> {
        let layouts = slots.iter().map(|s| gpu.group_layout(s.iter().map(|s| (s.binding, s.ty, s.visibility)).collect())).collect::<Result<Vec<_>>>()?;
        let layout = gpu.pipeline_layout(&layouts)?;
        let bindings = Self { gpu, layouts, slots, resources: Mutex::new(resources), samplers: desc.samplers.to_vec(), current: Mutex::new(None), dynamic_cbv: desc.dynamic_cbv.to_vec(), dynamic_slots };
        Ok((bindings, layout))
    }

    fn snapshot(&self) -> Arc<WebGpuBindingVersion> {
        let mut current = self.current.lock().unwrap();
        if let Some(v) = current.as_ref() {
            return v.clone();
        }
        let version = Arc::new(WebGpuBindingVersion(self.bind_groups()));
        if version.0.is_ok() {
            *current = Some(version.clone());
        }
        version
    }

    fn bind_groups(&self) -> Result<Vec<Arc<Group>>> {
        let resources = self.resources.lock().unwrap();
        let mut made = self.gpu.groups.lock().unwrap();
        let mut groups = Vec::new();
        for (g, slots) in self.slots.iter().enumerate() {
            let missing = |slot: &Slot| Error::Value(format!("shader expects {:?} {} but it was not supplied", slot.class, slot.index));
            let mut held = Vec::with_capacity(slots.len());
            let mut key = Vec::with_capacity(slots.len());
            for slot in slots {
                let i = slot.index as usize;
                if slot.class == BindingClass::Sampler {
                    let s = self.samplers.get(i).and_then(|s| s.as_ref()).ok_or_else(|| missing(slot))?;
                    key.push(Arc::as_ptr(s) as *const () as usize);
                    held.push(Held::Sampler(Arc::downgrade(s)));
                } else {
                    let r = resources[group_of(slot.class)].get(i).and_then(|r| r.as_ref()).ok_or_else(|| missing(slot))?;
                    key.push(Arc::as_ptr(r) as *const () as usize);
                    held.push(Held::Resource(Arc::downgrade(r)));
                }
            }
            // The windows of dynamic constant buffers are in the layout.
            let key = (self.layouts[g].id, key);
            if let Some((group, _)) = made.map.get(&key) {
                groups.push(group.clone());
                continue;
            }
            let entries = js_sys::Array::new();
            for slot in slots {
                let resource: JsValue = match slot.class {
                    BindingClass::Sampler => {
                        let s = self
                            .samplers
                            .get(slot.index as usize)
                            .and_then(|s| s.as_ref())
                            .ok_or_else(|| Error::Value(format!("shader expects sampler {} but it was not supplied", slot.index)))?;
                        s.as_any().downcast_ref::<WebGpuSampler>().ok_or_else(|| Error::Value("Expected a WebGPU Sampler".into()))?.sampler.clone().into()
                    }
                    class => {
                        let r = resources[group_of(class)]
                            .get(slot.index as usize)
                            .and_then(|r| r.as_ref())
                            .ok_or_else(|| Error::Value(format!("shader expects {class:?} {} but it was not supplied", slot.index)))?;
                        let r = as_web(r.as_ref())?;
                        match &r.kind {
                            Kind::Buffer { buffer, .. } => {
                                let (offset, size) = r.binding_range();
                                let size = match self.dynamic_cbv.get(slot.index as usize) {
                                    Some(&window) if class == BindingClass::Cbv => window as u64,
                                    _ => size.min(self.gpu.binding_limits[usize::from(class != BindingClass::Cbv)]),
                                };
                                obj(&[("buffer", buffer.into()), ("offset", v(offset as f64)), ("size", v(size as f64))]).into()
                            }
                            Kind::Texture { single, .. } if class == BindingClass::Uav => single.clone().into(),
                            Kind::Texture { view, .. } => view.clone().into(),
                        }
                    }
                };
                entries.push(&obj(&[("binding", v(slot.binding)), ("resource", resource)]));
            }
            let group = self.gpu.device.create_bind_group(&obj(&[("layout", self.layouts[g].layout.clone().into()), ("entries", entries.into())])).map_err(js_err)?;
            let group = Arc::new(Group(group));
            if made.map.len() >= made.sweep.max(256) {
                made.map.retain(|_, (_, held)| held.iter().all(Held::alive));
                made.sweep = made.map.len() * 2;
            }
            made.map.insert(key, (group.clone(), held));
            groups.push(group);
        }
        Ok(groups)
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if class == BindingClass::Sampler {
            return Err(Error::Value("samplers cannot be rebound".into()));
        }
        if class == BindingClass::Uav { as_uav(resource.as_ref())? } else { as_web(resource.as_ref())? };
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[group_of(class)];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        drop(resources);
        *self.current.lock().unwrap() = None;
        Ok(())
    }
}

pub struct WebGpuCompute {
    bindings: Bindings,
    pipeline: js::GpuComputePipeline,
}

single_threaded!(WebGpuCompute);

impl WebGpuCompute {
    #[cfg(feature = "webgpu")]
    fn new(gpu: Arc<Gpu>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        let mut module = super::web_shaders::parse_module(shader, desc, "webgpu")?;
        let (bindings, layout) = Bindings::new(gpu.clone(), &mut [(&mut module, js::stage::COMPUTE)], desc)?;
        let sm = shader_module(&gpu, &module)?;
        let entry = shader.entry_point.as_deref().map_or(JsValue::UNDEFINED, v);
        let pipeline = gpu.device.create_compute_pipeline(&obj(&[("layout", layout.into()), ("compute", obj(&[("module", sm.into()), ("entryPoint", entry)]).into())])).map_err(js_err)?;
        Ok(Self { bindings, pipeline })
    }

    /// Set the pipeline and the recorded bind groups (with the operation's dynamic `offsets`).
    fn prepare(&self, pass: &js::GpuComputePassEncoder, groups: &[Arc<Group>], offsets: &[u32]) {
        pass.set_pipeline(&self.pipeline);
        let dynamic = self.bindings.dynamic_offsets(offsets);
        let none = js_sys::Array::new();
        for (i, g) in groups.iter().enumerate() {
            pass.set_bind_group(i as u32, &g.0, if i == group_of(BindingClass::Cbv) { &dynamic } else { &none });
        }
    }
}

impl ComputeImpl for WebGpuCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.bindings.snapshot()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bindings.bind(class, index, resource)
    }
}

/// A render pipeline (clockwise front unless `ccw`), with baked targets
/// for draws outside a render pass. WebGPU clip space is y-up like D3D12: no flip.
pub struct WebGpuRasterizer {
    bindings: Bindings,
    /// For strip topologies, the variant whose strip index format is uint32.
    pipeline: js::GpuRenderPipeline,
    /// Strip topologies only: the same pipeline for uint16 indices.
    strip16: Option<js::GpuRenderPipeline>,
    /// One attachment view per array layer of each target, with its format.
    rtv: Vec<Vec<js::GpuTextureView>>,
    dsv: Option<(Vec<js::GpuTextureView>, &'static str)>,
}

single_threaded!(WebGpuRasterizer);

/// What a pipeline is made of: its bindings, layout, modules and entry points.
type Stages = (Bindings, js::GpuPipelineLayout, [js::GpuShaderModule; 2], [JsValue; 2]);

/// The GPUVertexFormat of an attribute.
fn vertex_format(f: crate::AttributeFormat) -> &'static str {
    use crate::AttributeFormat as F;
    match f {
        F::Float32 => "float32",
        F::Float32x2 => "float32x2",
        F::Float32x3 => "float32x3",
        F::Float32x4 => "float32x4",
        F::Float16x2 => "float16x2",
        F::Float16x4 => "float16x4",
        F::Snorm16x2 => "snorm16x2",
        F::Snorm16x4 => "snorm16x4",
        F::Unorm16x2 => "unorm16x2",
        F::Unorm16x4 => "unorm16x4",
        F::Snorm8x4 => "snorm8x4",
        F::Unorm8x4 => "unorm8x4",
        F::Uint8x4 => "uint8x4",
        F::Uint32 => "uint32",
        F::Uint32x2 => "uint32x2",
        F::Uint32x3 => "uint32x3",
        F::Uint32x4 => "uint32x4",
        F::Sint32 => "sint32",
        F::Sint32x2 => "sint32x2",
        F::Sint32x3 => "sint32x3",
        F::Sint32x4 => "sint32x4",
    }
}

/// A WebGPU color as a JS array.
fn color(c: [f32; 4]) -> js_sys::Array {
    array(c.map(|x| x as f64))
}

impl WebGpuRasterizer {
    /// Both stages as the application wrote them.
    fn laid_out(gpu: &Arc<Gpu>, vs: &LaidOutWgsl, ps: &LaidOutWgsl, desc: &ComputeDescImpl<'_>) -> Result<Stages> {
        if !Arc::ptr_eq(&vs.layout, &ps.layout) {
            return Err(Error::Value("the stages of a pipeline of laid out WGSL need one layout".into()));
        }
        let (bindings, layout) = Bindings::laid_out(gpu.clone(), &vs.layout, desc)?;
        Ok((bindings, layout, [gpu.text_module(&vs.source)?, gpu.text_module(&ps.source)?], [v(&*vs.entry_point), v(&*ps.entry_point)]))
    }

    /// Without naga there is nothing to read other shaders with.
    #[cfg(not(feature = "webgpu"))]
    fn parsed(_: &Arc<Gpu>, _: &ShaderBlob, _: &ShaderBlob, _: &ComputeDescImpl<'_>) -> Result<Stages> {
        Err(Error::Unsupported("shaders other than laid out WGSL on WebGPU (not available in this build)".into()))
    }

    #[cfg(feature = "webgpu")]
    fn parsed(gpu: &Arc<Gpu>, vs: &ShaderBlob, ps: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Stages> {
        let mut vm = super::web_shaders::parse_module(vs, desc, "webgpu")?;
        let mut pm = super::web_shaders::parse_module(ps, desc, "webgpu")?;
        pair_blend_src(&mut pm);
        let (bindings, layout) = Bindings::new(gpu.clone(), &mut [(&mut vm, js::stage::VERTEX), (&mut pm, js::stage::FRAGMENT)], desc)?;
        let made = |s: &ShaderBlob, m: &naga::Module, stage: u8| -> Result<js::GpuShaderModule> {
            // A vertex and a fragment stage of one source are remapped together, so the pair is the key.
            let key = [&vs.code[..], &[0, stage], vs.entry_point.as_deref().unwrap_or("").as_bytes(), &[0], &ps.code[..], ps.entry_point.as_deref().unwrap_or("").as_bytes()].concat();
            let _ = s;
            if let Some(m) = gpu.modules.lock().unwrap().get(&key) {
                return Ok(m.clone());
            }
            let made = shader_module(gpu, m)?;
            gpu.modules.lock().unwrap().insert(key, made.clone());
            Ok(made)
        };
        let (vsm, psm) = (made(vs, &vm, 0)?, made(ps, &pm, 1)?);
        let entry = |s: &ShaderBlob| s.entry_point.as_deref().map_or(JsValue::UNDEFINED, v);
        Ok((bindings, layout, [vsm, psm], [entry(vs), entry(ps)]))
    }

    fn new(gpu: Arc<Gpu>, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let state = desc.state;
        if desc.wireframe {
            return Err(Error::Unsupported("wireframe rasterization on WebGPU".into()));
        }
        if state.conservative {
            return Err(Error::Unsupported("conservative rasterization on WebGPU".into()));
        }
        if state.views > 1 {
            return Err(Error::Unsupported("multiview on WebGPU".into()));
        }
        if state.depth_clamp && !gpu.has("depth-clip-control") {
            return Err(Error::Unsupported("depth clamping on this WebGPU device (no depth-clip-control)".into()));
        }
        // Every slice of a 2D texture (or array) at the mip it shows, as attachment views.
        let target = |r: &Arc<dyn ResourceImpl>, depth: bool| -> Result<(Vec<js::GpuTextureView>, &'static str)> {
            let r = as_web(r.as_ref())?;
            let Kind::Texture { texture, format, usage, .. } = &r.kind else { return Err(Error::Value("render and depth targets must be textures".into())) };
            if r.info.texture.map(|t| t.dimension) != Some(TextureDimension::D2) {
                return Err(Error::Value("render and depth targets must be 2D textures".into()));
            }
            if is_depth_stencil(format) != depth || usage & texture_usage::RENDER_ATTACHMENT == 0 {
                return Err(Error::Value(format!("{format} cannot be a {} target", if depth { "depth" } else { "render" })));
            }
            let layers = r.info.texture.map_or(1, |t| t.slices.max(1));
            let views = (0..layers)
                .map(|layer| {
                    texture_view(
                        texture,
                        &[
                            ("format", v(*format)),
                            ("dimension", v("2d")),
                            ("baseMipLevel", v(r.view_of.as_ref().map_or(0, |(v, _)| v.mips.start))),
                            ("mipLevelCount", v(1)),
                            ("baseArrayLayer", v(r.view_of.as_ref().map_or(0, |(v, _)| v.slices.start) + layer)),
                            ("arrayLayerCount", v(1)),
                        ],
                    )
                })
                .collect::<Result<_>>()?;
            Ok((views, *format))
        };
        let rtv: Vec<_> = desc.rtv.iter().map(|r| target(r, false)).collect::<Result<_>>()?;
        let dsv = desc.dsv.map(|r| target(r, true)).transpose()?;

        let colors = array(state.rtv_formats.iter().zip(&state.blend).map(|(f, b)| color_target(&gpu, *f, b)).collect::<Result<Vec<_>>>()?);
        let depth_stencil = match state.dsv_format {
            Some(f) => {
                let format = web_format(f).filter(|w| is_depth_stencil(w)).ok_or_else(|| Error::Value(format!("{} cannot be a depth target", format_name(f))))?;
                let d = &state.depth;
                let biased = d.bias.constant != 0 || d.bias.slope != 0.0;
                if biased && !matches!(state.topology, Topology::TriangleList | Topology::TriangleStrip) {
                    return Err(Error::Value(format!("depth bias on {:?}: WebGPU allows it on triangle topologies only", state.topology)));
                }
                let mut entries = vec![("format", v(format)), ("depthWriteEnabled", v(d.write)), ("depthCompare", v(compare_function(d.compare)))];
                if biased {
                    entries.extend([("depthBias", v(d.bias.constant)), ("depthBiasSlopeScale", v(d.bias.slope)), ("depthBiasClamp", v(d.bias.clamp))]);
                }
                obj(&entries).into()
            }
            None => JsValue::UNDEFINED,
        };
        let (topology, strip) = match state.topology {
            Topology::TriangleList => ("triangle-list", false),
            Topology::TriangleStrip => ("triangle-strip", true),
            Topology::LineList => ("line-list", false),
            Topology::LineStrip => ("line-strip", true),
            Topology::PointList => ("point-list", false),
        };
        let primitive = |strip_index_format: Option<&str>| {
            obj(&[
                ("topology", v(topology)),
                ("stripIndexFormat", strip_index_format.map_or(JsValue::UNDEFINED, v)),
                ("frontFace", v(if desc.ccw { "ccw" } else { "cw" })),
                (
                    "cullMode",
                    v(match state.cull {
                        CullMode::None => "none",
                        CullMode::Front => "front",
                        CullMode::Back => "back",
                    }),
                ),
                ("unclippedDepth", if state.depth_clamp { v(true) } else { JsValue::UNDEFINED }),
            ])
        };

        let (bindings, layout, [vsm, psm], [vs_entry, ps_entry]) = match desc.laid_out {
            Some((vs, ps)) => Self::laid_out(&gpu, vs, ps, &desc.bindings)?,
            None => Self::parsed(&gpu, vs, ps, &desc.bindings)?,
        };
        let buffers = array(state.vertex.iter().map(|slot| {
            let attributes = array(slot.attributes.iter().map(|a| obj(&[("format", v(vertex_format(a.format))), ("offset", v(a.offset)), ("shaderLocation", v(a.location))])));
            obj(&[("arrayStride", v(slot.stride)), ("stepMode", v(if slot.per_instance { "instance" } else { "vertex" })), ("attributes", attributes.into())])
        }));
        let create = |strip_index_format| {
            gpu.device
                .create_render_pipeline(&obj(&[
                    ("layout", layout.clone().into()),
                    ("vertex", obj(&[("module", vsm.clone().into()), ("entryPoint", vs_entry.clone()), ("buffers", buffers.clone().into())]).into()),
                    ("primitive", primitive(strip_index_format).into()),
                    ("depthStencil", depth_stencil.clone()),
                    ("multisample", obj(&[("count", v(state.samples.max(1))), ("alphaToCoverageEnabled", v(state.alpha_to_coverage))]).into()),
                    ("fragment", obj(&[("module", psm.clone().into()), ("entryPoint", ps_entry.clone()), ("targets", colors.clone().into())]).into()),
                ]))
                .map_err(js_err)
        };
        let (pipeline, strip16) = if strip { (create(Some("uint32"))?, Some(create(Some("uint16"))?)) } else { (create(None)?, None) };
        Ok(Self { bindings, pipeline, strip16, rtv: rtv.into_iter().map(|t| t.0).collect(), dsv })
    }

    /// Bind the pipeline (with strip topologies, the variant for `index`) and the recorded bind
    /// groups (with the draw's dynamic `offsets`) on `pass`, but for those `set` says it has.
    fn prepare(&self, pass: &js::GpuRenderPassEncoder, groups: &[Arc<Group>], offsets: &[u32], index: Option<js::GpuIndexFormat>, pipeline_set: bool, set: &mut [Option<Arc<Group>>; 8]) {
        if !pipeline_set {
            pass.set_pipeline(match (&self.strip16, index) {
                (Some(p), Some(js::GpuIndexFormat::Uint16)) => p,
                _ => &self.pipeline,
            });
        }
        for (i, g) in groups.iter().enumerate() {
            if i == group_of(BindingClass::Cbv) && !self.bindings.dynamic_slots.is_empty() {
                pass.set_bind_group_at(i as u32, &g.0, &self.bindings.dynamic_offsets(offsets));
                // Its offsets are not remembered: the next draw sets it again.
                set[i] = None;
                continue;
            }
            if set.get(i).is_some_and(|s| s.as_ref().is_some_and(|s| Arc::ptr_eq(s, g))) {
                continue;
            }
            pass.set_bind_group(i as u32, &g.0);
            if let Some(s) = set.get_mut(i) {
                *s = Some(g.clone());
            }
        }
    }

    /// A render pass over layer `layer` of the baked targets, loading or clearing them.
    fn baked_pass(&self, enc: &js::GpuCommandEncoder, layer: usize, clear: Option<([f32; 4], f32)>) -> Result<Option<js::GpuRenderPassEncoder>> {
        let load = |c: bool| v(if c { "clear" } else { "load" });
        let colors = array(self.rtv.iter().map(|views| match views.get(layer) {
            Some(view) => obj(&[
                ("view", view.into()),
                ("loadOp", load(clear.is_some())),
                ("clearValue", clear.map_or(JsValue::UNDEFINED, |(c, _)| color(c).into())),
                ("storeOp", v("store")),
            ])
            .into(),
            None => JsValue::NULL,
        }));
        let depth = match self.dsv.as_ref().and_then(|(views, format)| views.get(layer).map(|view| (view, *format))) {
            Some((view, format)) => {
                let mut entries = vec![
                    ("view", view.into()),
                    ("depthLoadOp", load(clear.is_some())),
                    ("depthClearValue", clear.map_or(JsValue::UNDEFINED, |(_, d)| v(d))),
                    ("depthStoreOp", v("store")),
                ];
                if has_stencil(format) {
                    // A baked clear sets the stencil to 0, as on the other backends.
                    entries.extend([("stencilLoadOp", load(clear.is_some())), ("stencilClearValue", v(0)), ("stencilStoreOp", v("store"))]);
                }
                obj(&entries).into()
            }
            None => JsValue::UNDEFINED,
        };
        if colors.length() == 0 && depth.is_undefined() {
            return Ok(None);
        }
        enc.begin_render_pass(&obj(&[("colorAttachments", colors.into()), ("depthStencilAttachment", depth)])).map(Some).map_err(js_err)
    }

    /// Clear the targets to `color` and the depth target to `depth` over every array layer.
    fn record_clear(&self, enc: &js::GpuCommandEncoder, color: [f32; 4], depth: f32) -> Result<()> {
        let layers = self.rtv.iter().map(Vec::len).chain(self.dsv.as_ref().map(|(views, _)| views.len())).max().unwrap_or(0);
        for layer in 0..layers {
            if let Some(pass) = self.baked_pass(enc, layer, Some((color, depth)))? {
                pass.end();
            }
        }
        Ok(())
    }
}

/// The state of one colour target, refused where the device cannot render to or blend it.
fn color_target(gpu: &Gpu, f: Format, state: &BlendState) -> Result<JsValue> {
    let refuse = |what: &str| Error::Value(format!("{} {what}", format_name(f)));
    let format = web_format(f).filter(|w| !is_depth_stencil(w)).ok_or_else(|| refuse("cannot be a render target"))?;
    let features = gpu.format_features(format);
    if features.usages & texture_usage::RENDER_ATTACHMENT == 0 {
        return Err(refuse("cannot be a render target"));
    }
    let blend = if state.is_disabled() {
        JsValue::UNDEFINED
    } else if !features.blendable {
        return Err(refuse("render targets cannot blend"));
    } else {
        obj(&[("color", blend_component(&state.color)?.into()), ("alpha", blend_component(&state.alpha)?.into())]).into()
    };
    // compushady's channel bits are WebGPU's (R = 1, G = 2, B = 4, A = 8).
    Ok(obj(&[("format", v(format)), ("blend", blend), ("writeMask", v(state.write_mask.0 as u32))]).into())
}

fn blend_component(c: &BlendComponent) -> Result<js_sys::Object> {
    let factor = |f| match f {
        BlendFactor::Zero => "zero",
        BlendFactor::One => "one",
        BlendFactor::Src => "src",
        BlendFactor::OneMinusSrc => "one-minus-src",
        BlendFactor::SrcAlpha => "src-alpha",
        BlendFactor::OneMinusSrcAlpha => "one-minus-src-alpha",
        BlendFactor::Dst => "dst",
        BlendFactor::OneMinusDst => "one-minus-dst",
        BlendFactor::DstAlpha => "dst-alpha",
        BlendFactor::OneMinusDstAlpha => "one-minus-dst-alpha",
        BlendFactor::SrcAlphaSaturated => "src-alpha-saturated",
        BlendFactor::Constant => "constant",
        BlendFactor::OneMinusConstant => "one-minus-constant",
        BlendFactor::Src1 => "src1",
        BlendFactor::OneMinusSrc1 => "one-minus-src1",
        BlendFactor::Src1Alpha => "src1-alpha",
        BlendFactor::OneMinusSrc1Alpha => "one-minus-src1-alpha",
    };
    let operation = match c.op {
        BlendOp::Add => "add",
        BlendOp::Subtract => "subtract",
        BlendOp::ReverseSubtract => "reverse-subtract",
        BlendOp::Min => "min",
        BlendOp::Max => "max",
    };
    if matches!(c.op, BlendOp::Min | BlendOp::Max) && (c.src != BlendFactor::One || c.dst != BlendFactor::One) {
        return Err(Error::Unsupported("Min/Max blending with factors other than One on WebGPU".into()));
    }
    Ok(obj(&[("srcFactor", v(factor(c.src))), ("dstFactor", v(factor(c.dst))), ("operation", v(operation))]))
}

fn compare_function(c: CompareOp) -> &'static str {
    match c {
        CompareOp::Never => "never",
        CompareOp::Less => "less",
        CompareOp::Equal => "equal",
        CompareOp::LessEqual => "less-equal",
        CompareOp::Greater => "greater",
        CompareOp::NotEqual => "not-equal",
        CompareOp::GreaterEqual => "greater-equal",
        CompareOp::Always => "always",
    }
}

impl RasterizerImpl for WebGpuRasterizer {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.bindings.snapshot()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bindings.bind(class, index, resource)
    }
}

// ---------------------------------------------------------------------------------------------
// Device

pub struct WebGpuDevice {
    gpu: Arc<Gpu>,
    info: DeviceInfo,
    capabilities: Capabilities,
}

/// Timestamp slots: a query set, and the buffer it resolves into (`resolveQuerySet` wants a usage
/// and an alignment the caller's buffer may not have), copied from there.
pub(crate) struct WebGpuTimestamps {
    set: js::GpuQuerySet,
    resolved: js::GpuBuffer,
}

single_threaded!(WebGpuTimestamps);

impl crate::backend::TimestampsImpl for WebGpuTimestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for WebGpuTimestamps {
    fn drop(&mut self) {
        self.set.destroy();
        self.resolved.destroy();
    }
}

impl DeviceImpl for WebGpuDevice {
    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn crate::backend::TimestampsImpl>> {
        self.gpu.check_lost()?;
        // GPUBufferUsage QUERY_RESOLVE | COPY_SRC.
        let resolved = self.gpu.device.create_buffer(&obj(&[("size", v(count * 8)), ("usage", v(0x0200 | 0x0004))])).map_err(js_err)?;
        let set = self.gpu.device.create_query_set(&obj(&[("type", v("timestamp")), ("count", v(count))])).map_err(js_err)?;
        Ok(Arc::new(WebGpuTimestamps { set, resolved }))
    }
    /// The browser's timestamps are nanoseconds.
    fn timestamp_period_ns(&self) -> f64 {
        1.0
    }
    fn js_device(&self) -> Option<JsValue> {
        Some(self.gpu.device.clone().into())
    }
    fn adopt_js_texture(&self, texture: &JsValue) -> Result<Arc<dyn ResourceImpl>> {
        if !js::get(texture, "createView").is_function() {
            return Err(Error::Value("not a GPUTexture".into()));
        }
        let number = |name: &str, none: u32| match js::number(texture, name) {
            n if n >= 1.0 => n as u32,
            _ => none,
        };
        let name = js::get(texture, "format").as_string().unwrap_or_default();
        let (Some(format), Some(web)) = (formats_of(&name).next(), static_name(&name)) else {
            return Err(Error::Unsupported(format!("adopting a {name:?} texture")));
        };
        if js::get(texture, "dimension").as_string().is_some_and(|d| d != "2d") || number("sampleCount", 1) > 1 {
            return Err(Error::Unsupported("adopting a GPUTexture that is multisampled or not 2D".into()));
        }
        let desc = TextureDesc { slices: number("depthOrArrayLayers", 1), mips: number("mipLevelCount", 1), ..TextureDesc::d2(number("width", 1), number("height", 1), format) };
        let texture: js::GpuTexture = texture.clone().unchecked_into();
        let dimension = if desc.slices > 1 { "2d-array" } else { "2d" };
        let view = texture_view(&texture, &[("dimension", v(dimension))])?;
        let single = if desc.mips > 1 { texture_view(&texture, &[("dimension", v(dimension)), ("mipLevelCount", v(1))])? } else { view.clone() };
        let (row_pitch, bytes) = crate::layout::mip0_layout(&desc, ROW_ALIGN);
        let usage = texture.usage();
        Ok(Arc::new(WebGpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Texture { texture, view, single, format: web, usage },
            info: ResourceInfo { texture: Some(desc), buffer: None, size: bytes, heap_size: bytes, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
            owned: false,
        }))
    }
    /// WebGPU's copy rules for depth and stencil.
    fn check_plane_copy(&self, format: crate::Format, plane: crate::Plane, into_texture: bool, texture_to_texture: bool) -> Result<()> {
        use crate::{Format as F, Plane as P};
        let name = format_name(format);
        match plane {
            P::Depth | P::Stencil if texture_to_texture => Err(Error::Unsupported(format!("texture-to-texture copies of the {plane:?} plane of {name} on WebGPU: copy through a buffer"))),
            P::Depth if format == F::D24_UNORM_S8_UINT => Err(Error::Unsupported(format!("copies of the depth plane of {name} on WebGPU (Depth24Plus is not copyable)"))),
            P::Depth if into_texture && format == F::D32_FLOAT_S8X24_UINT => Err(Error::Unsupported(format!("buffer copies into the depth plane of {name} on WebGPU (WebGPU only reads Depth32Float into buffers)"))),
            P::All if into_texture && !texture_to_texture && format == F::D32_FLOAT => Err(Error::Unsupported(format!("buffer copies into {name} on WebGPU (WebGPU only reads Depth32Float into buffers)"))),
            _ => Ok(()),
        }
    }
    fn backend(&self) -> BackendKind {
        BackendKind::WebGpu
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        self.capabilities
    }
    fn limits(&self) -> crate::Limits {
        let l = |name| self.gpu.limit(name);
        crate::Limits {
            max_texture_2d: l("maxTextureDimension2D") as u32,
            max_texture_array_layers: l("maxTextureArrayLayers") as u32,
            max_buffer_size: l("maxBufferSize"),
            max_structured_buffer_range: l("maxStorageBufferBindingSize").min(u32::MAX as u64),
            max_texel_buffer_elements: l("maxStorageBufferBindingSize").min(u32::MAX as u64) as u32,
            max_constant_buffer_range: l("maxUniformBufferBindingSize").min(u32::MAX as u64) as u32,
            max_color_targets: l("maxColorAttachments") as u32,
            max_color_target_bytes_per_sample: l("maxColorAttachmentBytesPerSample") as u32,
            max_compute_workgroup_size_x: l("maxComputeWorkgroupSizeX") as u32,
            max_compute_workgroups_per_dimension: l("maxComputeWorkgroupsPerDimension") as u32,
            max_srv_per_stage: l("maxSampledTexturesPerShaderStage").min(l("maxStorageBuffersPerShaderStage")) as u32,
            max_uav_per_stage: l("maxStorageTexturesPerShaderStage").min(l("maxStorageBuffersPerShaderStage")) as u32,
            max_samplers_per_stage: l("maxSamplersPerShaderStage") as u32,
            min_buffer_view_offset_alignment: 256,
        }
    }
    fn tracks_hazards(&self) -> bool {
        true
    }
    fn resolves_in_pass(&self) -> bool {
        true
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
        Err(Error::Unsupported("heaps on WebGPU".into()))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on WebGPU".into()));
        }
        Ok(Arc::new(WebGpuResource::new_buffer(self.gpu.clone(), desc)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on WebGPU".into()));
        }
        Ok(Arc::new(WebGpuResource::new_texture(self.gpu.clone(), desc)?))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        let Some(f) = web_format(format) else { return FormatCaps::default() };
        let ff = self.gpu.format_features(f);
        let u = ff.usages;
        let depth = format.is_depth();
        use texture_usage::*;
        FormatCaps {
            sampled: u & TEXTURE_BINDING != 0,
            filterable: ff.filterable && !depth,
            storage: u & STORAGE_BINDING != 0 && !depth,
            storage_read_write: ff.storage_read_write && !depth,
            render: u & RENDER_ATTACHMENT != 0 && !depth,
            blend: ff.blendable,
            depth: u & RENDER_ATTACHMENT != 0 && depth,
            copy: u & (COPY_SRC | COPY_DST) == COPY_SRC | COPY_DST,
        }
    }
    /// WebGPU multisamples with 4 samples only.
    fn sample_counts(&self, format: Format) -> u32 {
        web_format(format).map_or(0, |f| if self.gpu.format_features(f).msaa { 4 } else { 0 })
    }
    fn can_resolve(&self, format: Format) -> bool {
        web_format(format).is_some_and(|f| self.gpu.format_features(f).resolve)
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        let address = |m| match m {
            AddressMode::Wrap => Ok("repeat"),
            AddressMode::Mirror => Ok("mirror-repeat"),
            AddressMode::Clamp => Ok("clamp-to-edge"),
            AddressMode::Border => Err(Error::Unsupported("border colours on WebGPU".into())),
        };
        let filter = |f| match f {
            Filter::Point => "nearest",
            Filter::Linear => "linear",
        };
        let sampler = self
            .gpu
            .device
            .create_sampler(&obj(&[
                ("addressModeU", v(address(desc.address_mode_u)?)),
                ("addressModeV", v(address(desc.address_mode_v)?)),
                ("addressModeW", v(address(desc.address_mode_w)?)),
                ("magFilter", v(filter(desc.filter_mag))),
                ("minFilter", v(filter(desc.filter_min))),
                ("mipmapFilter", v(filter(desc.filter_mip))),
                // WebIDL refuses non-finite clamps: 32 is above any real mip count.
                ("lodMinClamp", v(desc.lod_min.min(32.0))),
                ("lodMaxClamp", v(desc.lod_max.min(32.0))),
                ("compare", desc.compare.map_or(JsValue::UNDEFINED, |c| v(compare_function(c)))),
                ("maxAnisotropy", v(desc.anisotropy.clamp(1, 16))),
            ]))
            .map_err(js_err)?;
        let linear = [desc.filter_min, desc.filter_mag, desc.filter_mip].contains(&Filter::Linear);
        Ok(Arc::new(WebGpuSampler { sampler, filtering: desc.compare.is_none() && linear }))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        #[cfg(feature = "webgpu")]
        return Ok(Arc::new(WebGpuCompute::new(self.gpu.clone(), shader, desc)?));
        #[cfg(not(feature = "webgpu"))]
        {
            let _ = (shader, desc);
            Err(Error::Unsupported("compute pipelines on WebGPU (not available in this build)".into()))
        }
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        Ok(Arc::new(WebGpuRasterizer::new(self.gpu.clone(), vs, ps, desc)?))
    }
    fn debug_messages(&self) -> Vec<String> {
        std::mem::take(&mut *self.gpu.errors.lock().unwrap())
    }
    fn lost_reason(&self) -> Option<String> {
        self.gpu.lost.lock().unwrap().clone()
    }
    fn create_command_list(&self, _desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::WebGpuCommandList::new(self.gpu.clone())?))
    }

    unsafe fn create_swapchain(&self, _display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle, desc: &SwapchainDesc) -> Result<Arc<dyn SwapchainImpl>> {
        Ok(Arc::new(WebGpuSwapchain::new(self.gpu.clone(), canvas_of(window)?, desc)?))
    }

    unsafe fn surface_formats(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
        Ok(CANVAS_FORMATS.iter().flat_map(|n| formats_of(n)).map(|f| (f, ColorSpace::Srgb)).collect())
    }

    unsafe fn surface_present_modes(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        Ok(vec![crate::PresentMode::Vsync])
    }
}

single_threaded!(WebGpuDevice);

// ---------------------------------------------------------------------------------------------
// Swapchain

/// The formats a WebGPU canvas takes.
const CANVAS_FORMATS: [&str; 3] = ["bgra8unorm", "rgba8unorm", "rgba16float"];

/// The canvas (an HTMLCanvasElement or OffscreenCanvas) of a web window handle: `obj` points
/// to its `JsValue`.
fn canvas_of(window: raw_window_handle::RawWindowHandle) -> Result<JsValue> {
    let ptr = match window {
        raw_window_handle::RawWindowHandle::WebCanvas(h) => h.obj,
        raw_window_handle::RawWindowHandle::WebOffscreenCanvas(h) => h.obj,
        _ => return Err(Error::Unsupported("swapchains on WebGPU take a canvas (WebCanvas or WebOffscreenCanvas window handles)".into())),
    };
    // SAFETY: raw-window-handle's web handles point to the JsValue of the canvas, which the
    // caller of `create_swapchain` keeps alive for the call.
    Ok(unsafe { &*(ptr.as_ptr() as *const JsValue) }.clone())
}

const BLIT_WGSL: &str = r"
@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var<uniform> offset: vec4<i32>;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs(@builtin(position) position: vec4<f32>) -> @location(0) vec4<f32> {
    let p = vec2<i32>(position.xy) - offset.xy;
    let size = vec2<i32>(textureDimensions(src));
    if (any(p < vec2<i32>(0)) || any(p >= size)) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return textureLoad(src, p, 0);
}
";

struct Blit {
    pipeline: js::GpuRenderPipeline,
    params: js::GpuBuffer,
}

/// A canvas's WebGPU context. `present` copies the texture when the formats match and blits
/// (converting) otherwise; the browser shows the canvas once the page's task returns.
pub struct WebGpuSwapchain {
    gpu: Arc<Gpu>,
    canvas: JsValue,
    context: js::GpuCanvasContext,
    format: Format,
    web_format: &'static str,
    blit: Mutex<Option<Blit>>,
    generation: Mutex<((u32, u32), u64)>,
}

single_threaded!(WebGpuSwapchain);

impl WebGpuSwapchain {
    fn new(gpu: Arc<Gpu>, canvas: JsValue, desc: &SwapchainDesc) -> Result<Self> {
        if desc.color_space.is_some_and(|s| s != ColorSpace::Srgb) {
            return Err(super::unlisted_pair(desc.format, desc.color_space.unwrap()));
        }
        if desc.present_mode != crate::PresentMode::Vsync {
            return Err(super::unlisted_mode(desc.present_mode));
        }
        if desc.width > 0 && desc.height > 0 {
            let _ = js_sys::Reflect::set(&canvas, &"width".into(), &v(desc.width));
            let _ = js_sys::Reflect::set(&canvas, &"height".into(), &v(desc.height));
        }
        let get_context = js::get(&canvas, "getContext").dyn_into::<js_sys::Function>().map_err(|_| Error::Value("the window handle is not a canvas".into()))?;
        let context = get_context.call1(&canvas, &"webgpu".into()).map_err(js_err)?;
        if context.is_null() || context.is_undefined() {
            return Err(Error::Backend("the canvas has no WebGPU context (is another context already in use?)".into()));
        }
        let context: js::GpuCanvasContext = context.unchecked_into();
        let preferred = js::gpu().map(|g| g.preferred_canvas_format()).and_then(|n| static_name(&n)).unwrap_or("bgra8unorm");
        let web_format = web_format(desc.format).filter(|f| CANVAS_FORMATS.contains(f)).unwrap_or(preferred);
        use texture_usage::*;
        context
            .configure(&obj(&[
                ("device", gpu.device.clone().into()),
                ("format", v(web_format)),
                ("usage", v(RENDER_ATTACHMENT | COPY_DST | COPY_SRC | TEXTURE_BINDING)),
                ("alphaMode", v("opaque")),
            ]))
            .map_err(js_err)?;
        let format = if web_format == web_format_of(desc.format) { desc.format } else { formats_of(web_format).next().unwrap_or(desc.format) };
        Ok(Self { gpu, canvas, context, format, web_format, blit: Mutex::new(None), generation: Mutex::new(((0, 0), 0)) })
    }

    fn blit(&self) -> Result<Blit> {
        let device = &self.gpu.device;
        let module = device.create_shader_module(&obj(&[("code", v(BLIT_WGSL))])).map_err(js_err)?;
        let pipeline = device
            .create_render_pipeline(&obj(&[
                ("layout", v("auto")),
                ("vertex", obj(&[("module", module.clone().into()), ("entryPoint", v("vs"))]).into()),
                ("fragment", obj(&[("module", module.into()), ("entryPoint", v("fs")), ("targets", array([obj(&[("format", v(self.web_format))])]).into())]).into()),
            ]))
            .map_err(js_err)?;
        let params = device.create_buffer(&obj(&[("size", v(16)), ("usage", v(buffer_usage::UNIFORM | buffer_usage::COPY_DST))])).map_err(js_err)?;
        Ok(Blit { pipeline, params })
    }

    fn canvas_size(&self) -> (u32, u32) {
        (js::number(&self.canvas, "width") as u32, js::number(&self.canvas, "height") as u32)
    }
}

fn web_format_of(f: Format) -> &'static str {
    web_format(f).unwrap_or("")
}

impl SwapchainImpl for WebGpuSwapchain {
    fn format(&self) -> Format {
        self.format
    }
    fn color_space(&self) -> ColorSpace {
        ColorSpace::Srgb
    }
    fn display_info(&self) -> DisplayInfo {
        DisplayInfo::default()
    }
    fn set_hdr_metadata(&self, _metadata: &HdrMetadata) -> Result<()> {
        Err(Error::Unsupported("HDR metadata on WebGPU".into()))
    }
    fn present_mode(&self) -> crate::PresentMode {
        crate::PresentMode::Vsync
    }
    fn size(&self) -> (u32, u32) {
        self.canvas_size()
    }
    fn out_of_date(&self) -> bool {
        false
    }
    fn set_size(&self, width: u32, height: u32) {
        if width > 0 && height > 0 && (width, height) != self.canvas_size() {
            let _ = js_sys::Reflect::set(&self.canvas, &"width".into(), &v(width));
            let _ = js_sys::Reflect::set(&self.canvas, &"height".into(), &v(height));
        }
    }

    /// The canvas's texture of this frame (shown once the page's task returns).
    fn acquire(&self) -> Result<AcquiredImage> {
        let texture = self.context.get_current_texture().map_err(js_err)?;
        let size = (texture.width(), texture.height());
        let generation = {
            let mut g = self.generation.lock().unwrap();
            if g.0 != size {
                *g = (size, g.1 + 1);
            }
            g.1
        };
        let desc = crate::TextureDesc::d2(size.0, size.1, self.format);
        let view = texture_view(&texture, &[("dimension", v("2d"))])?;
        let row_pitch = (size.0 * desc.format.pixel_size().unwrap_or(4)).next_multiple_of(ROW_ALIGN);
        let bytes = row_pitch as u64 * size.1 as u64;
        let usage = texture.usage();
        let image = Arc::new(WebGpuResource {
            gpu: self.gpu.clone(),
            kind: Kind::Texture { texture, view: view.clone(), single: view, format: self.web_format, usage },
            info: ResourceInfo { texture: Some(desc), buffer: None, size: bytes, heap_size: bytes, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
            // The canvas owns it.
            owned: false,
        });
        Ok(AcquiredImage { index: 0, generation, image, desc })
    }

    fn present_acquired(&self) -> Result<()> {
        Ok(())
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = as_web(texture)?;
        let Kind::Texture { texture: src_texture, format: src_format, .. } = &src.kind else {
            return Err(Error::Value("Expected a Texture2D object".into()));
        };
        let frame = self.context.get_current_texture().map_err(js_err)?;
        let (fw, fh) = (frame.width(), frame.height());
        let t = src.info.texture.unwrap();
        let encoder = self.gpu.encoder()?;
        if *src_format == self.web_format {
            let width = t.width.min(fw.saturating_sub(x));
            let height = t.height.min(fh.saturating_sub(y));
            if width > 0 && height > 0 {
                encoder
                    .copy_texture_to_texture(
                        &obj(&[("texture", src_texture.into())]),
                        &obj(&[("texture", frame.clone().into()), ("origin", array([x, y, 0]).into())]),
                        &array([width, height, 1]),
                    )
                    .map_err(js_err)?;
            }
        } else {
            let mut blit = self.blit.lock().unwrap();
            if blit.is_none() {
                *blit = Some(self.blit()?);
            }
            let blit = blit.as_ref().unwrap();
            let offset: Vec<u8> = [x as i32, y as i32, 0, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
            self.gpu.queue.write_buffer(&blit.params, 0.0, &offset).map_err(js_err)?;
            // Slice 0 of arrays, as a plain 2D view.
            let view = texture_view(src_texture, &[("dimension", v("2d")), ("baseArrayLayer", v(0)), ("arrayLayerCount", v(1)), ("mipLevelCount", v(1))])?;
            let layout = js::get(&blit.pipeline, "getBindGroupLayout").dyn_into::<js_sys::Function>().map_err(|_| Error::Backend("getBindGroupLayout".into()))?.call1(&blit.pipeline, &v(0)).map_err(js_err)?;
            let group = self
                .gpu
                .device
                .create_bind_group(&obj(&[
                    ("layout", layout),
                    ("entries", array([obj(&[("binding", v(0)), ("resource", view.into())]), obj(&[("binding", v(1)), ("resource", obj(&[("buffer", blit.params.clone().into())]).into())])]).into()),
                ]))
                .map_err(js_err)?;
            let target = texture_view(&frame, &[])?;
            let pass = encoder
                .begin_render_pass(&obj(&[("colorAttachments", array([obj(&[("view", target.into()), ("loadOp", v("clear")), ("clearValue", color([0.0, 0.0, 0.0, 1.0]).into()), ("storeOp", v("store"))])]).into())]))
                .map_err(js_err)?;
            pass.set_pipeline(&blit.pipeline);
            pass.set_bind_group(0, &group);
            pass.draw(3, 1, 0, 0);
            pass.end();
        }
        Gpu::submit(&self.gpu, &encoder).map(|_| ())
    }
}

/// Copy `src` into `out` (same length), which may be uninitialised.
fn fill(out: &mut [MaybeUninit<u8>], src: &[u8]) {
    assert_eq!(out.len(), src.len());
    // SAFETY: both are `out.len()` bytes and cannot overlap (`out` is exclusively borrowed).
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr().cast(), src.len()) };
}
