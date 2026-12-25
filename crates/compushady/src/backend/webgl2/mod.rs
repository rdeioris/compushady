//! webgl2 backend: the browser's WebGL2, for browsers without WebGPU. A rasterizer only: WebGL2
//! has no compute shaders, storage buffers or storage textures, so there are no UAVs either.
//!
//! Shaders: compushady's SPIR-V (or WGSL) goes through naga (`web_shaders`) and comes out as GLSL
//! ES 3.00. naga flips Y and remaps Z in the vertex shader (D3D's clip space to GL's), so a
//! texture's row 0 is the top row as on the other backends: viewports and scissors need no
//! conversion, the front face is the other winding, and only presenting flips (the canvas has
//! its origin at the bottom).
//!
//! GL runs commands in order and its reads block: a command list is a list of closures run at
//! submit, fences are complete once submitted, and readbacks are synchronous
//! (`getBufferSubData`), or wait for a fence between tasks (`read_async`). WebGL2 never lets a
//! buffer be both an index buffer and anything else: a buffer declared `index_only` is an
//! `ELEMENT_ARRAY_BUFFER`, any other is drawn from a twin that is one, filled from the CPU.
//!
//! The device's context lives on an OffscreenCanvas; a swapchain blits into its drawing buffer
//! and hands the frame to the target canvas's `bitmaprenderer` context.
//!
//! wasm32 has one thread here: the JS objects in the structs below are only ever touched from
//! it, which is what their `Send`/`Sync` impls rely on.

use std::any::Any;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use wasm_bindgen::{JsCast, JsValue};
use web_sys::{WebGl2RenderingContext as Gl, WebGlBuffer, WebGlFramebuffer, WebGlRenderbuffer, WebGlSampler, WebGlTexture};

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, HeapImpl, RasterizerDescImpl, RasterizerImpl, ResourceImpl, ResourceInfo, SamplerImpl, SwapchainImpl};
use crate::types::*;
use crate::{Error, Format, Result};

/// Declares `$t` usable from "any" thread: wasm32 without atomics has one, and with them the
/// feature `web-threads` promises that a device's objects stay on its own.
macro_rules! single_threaded {
    ($($t:ty),*) => {$(
        // SAFETY: see above; without either the crate does not compile.
        unsafe impl Send for $t {}
        unsafe impl Sync for $t {}
    )*};
}

mod command_list;
mod pipeline;

/// Texture rows in buffers, as on WebGPU: GL takes any row length, but copying the rows out of a
/// tighter buffer that `readPixels` filled costs the browser tens of milliseconds a copy.
const ROW_ALIGN: u32 = 256;

#[cfg(all(target_feature = "atomics", not(feature = "web-threads")))]
compile_error!("wasm with `atomics` needs compushady's feature `web-threads`, a promise: a device and all it makes stay on the thread that made it, dropped there too");

/// `EXT_texture_filter_anisotropic`'s enums.
const MAX_ANISOTROPY: u32 = 0x84FE;
const MAX_TEXTURE_MAX_ANISOTROPY: u32 = 0x84FF;
/// `WEBGL_debug_renderer_info`'s.
const UNMASKED_VENDOR: u32 = 0x9245;
const UNMASKED_RENDERER: u32 = 0x9246;

fn js_message(e: &JsValue) -> String {
    if let Some(s) = e.as_string() {
        return s;
    }
    js_sys::Reflect::get(e, &"message".into()).ok().and_then(|m| m.as_string()).unwrap_or_else(|| format!("{e:?}"))
}

fn js_err(e: JsValue) -> Error {
    Error::Value(js_message(&e))
}

pub fn discover(_options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    Err(Error::Unsupported("enumerating devices in a browser: use Device::request_async".into()))
}

/// The WebGL2 context of a new OffscreenCanvas (WebGL2 has one device: the browser's).
pub async fn request(options: BackendOptions) -> Result<Arc<dyn DeviceImpl>> {
    let canvas = web_sys::OffscreenCanvas::new(1, 1).map_err(|e| Error::Backend(format!("unable to create an OffscreenCanvas: {}", js_message(&e))))?;
    let attributes = web_sys::WebGlContextAttributes::new();
    attributes.set_antialias(false);
    attributes.set_depth(false);
    attributes.set_stencil(false);
    attributes.set_alpha(false);
    attributes.set_premultiplied_alpha(false);
    attributes.set_power_preference(web_sys::WebGlPowerPreference::HighPerformance);
    let context = canvas.get_context_with_context_options("webgl2", &attributes).map_err(|e| Error::Backend(js_message(&e)))?;
    let gl: Gl = context.ok_or_else(|| Error::Backend("no WebGL2 in this browser".into()))?.dyn_into().map_err(|_| Error::Backend("getContext(\"webgl2\") did not give a WebGL2 context".into()))?;
    let has = |name: &str| gl.get_extension(name).ok().flatten().is_some();
    let ext = Ext {
        color_buffer_float: has("EXT_color_buffer_float"),
        float_linear: has("OES_texture_float_linear"),
        float_blend: has("EXT_float_blend"),
        anisotropy: has("EXT_texture_filter_anisotropic"),
    };
    let int = |p: u32| gl.get_parameter(p).ok().and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
    let max = Max {
        texture_2d: int(Gl::MAX_TEXTURE_SIZE),
        layers: int(Gl::MAX_ARRAY_TEXTURE_LAYERS),
        draw_buffers: int(Gl::MAX_DRAW_BUFFERS).min(int(Gl::MAX_COLOR_ATTACHMENTS)),
        uniform_bindings: int(Gl::MAX_UNIFORM_BUFFER_BINDINGS),
        uniform_block_size: int(Gl::MAX_UNIFORM_BLOCK_SIZE),
        uniform_offset_alignment: int(Gl::UNIFORM_BUFFER_OFFSET_ALIGNMENT).max(1),
        texture_units: int(Gl::MAX_TEXTURE_IMAGE_UNITS),
        combined_texture_units: int(Gl::MAX_COMBINED_TEXTURE_IMAGE_UNITS),
        vertex_attribs: int(Gl::MAX_VERTEX_ATTRIBS).min(32),
        anisotropy: if ext.anisotropy { gl.get_parameter(MAX_TEXTURE_MAX_ANISOTROPY).ok().and_then(|v| v.as_f64()).unwrap_or(1.0) as f32 } else { 1.0 },
    };
    let name = {
        let debug = has("WEBGL_debug_renderer_info");
        let string = |p: u32| gl.get_parameter(p).ok().and_then(|v| v.as_string()).unwrap_or_default();
        let (vendor, renderer) = if debug { (string(UNMASKED_VENDOR), string(UNMASKED_RENDERER)) } else { (string(Gl::VENDOR), string(Gl::RENDERER)) };
        match (vendor.is_empty(), renderer.is_empty()) {
            (_, true) => "WebGL2 device".to_string(),
            (true, false) => renderer,
            (false, false) if renderer.contains(&vendor) => renderer,
            (false, false) => format!("{vendor} {renderer}"),
        }
    };
    let software = ["SwiftShader", "llvmpipe", "Software", "Basic Render"].iter().any(|s| name.contains(s));
    let vao = gl.create_vertex_array().ok_or_else(|| Error::Backend("unable to create a vertex array object".into()))?;
    gl.bind_vertex_array(Some(&vao));
    // The defaults every command assumes (and restores).
    gl.pixel_storei(Gl::UNPACK_ALIGNMENT, 1);
    gl.pixel_storei(Gl::PACK_ALIGNMENT, 1);
    let gpu = Arc::new(Gpu { thread: super::WebThread::current(), gl, canvas, ext, max, vao, errors: Mutex::new(Vec::new()), debug: options.debug, fbos: RefCell::default(), modules: RefCell::default(), programs: RefCell::default() });
    let info = DeviceInfo { name: format!("{name} (WebGL2)"), is_hardware: !software, is_discrete: false, ..Default::default() };
    Ok(Arc::new(WebGl2Device { gpu, info }))
}

/// The WebGL2 extensions compushady uses.
#[derive(Clone, Copy, Debug)]
struct Ext {
    /// Float formats are colour-renderable (`EXT_color_buffer_float`).
    color_buffer_float: bool,
    /// 32-bit float formats are filterable.
    float_linear: bool,
    /// 32-bit float targets blend.
    float_blend: bool,
    anisotropy: bool,
}

#[derive(Clone, Copy, Debug)]
struct Max {
    texture_2d: u32,
    layers: u32,
    draw_buffers: u32,
    uniform_bindings: u32,
    uniform_block_size: u32,
    uniform_offset_alignment: u32,
    texture_units: u32,
    combined_texture_units: u32,
    vertex_attribs: u32,
    anisotropy: f32,
}

pub(crate) struct Gpu {
    thread: super::WebThread,
    gl: Gl,
    canvas: web_sys::OffscreenCanvas,
    ext: Ext,
    max: Max,
    /// The one vertex array object: its attributes and element buffer are set at every draw.
    vao: web_sys::WebGlVertexArrayObject,
    errors: Mutex<Vec<String>>,
    /// `BackendOptions::debug`: ask GL for its errors after every submission.
    debug: bool,
    /// The framebuffers made, by what is attached: making one and asking whether it is complete
    /// waits for the browser's GPU process. One goes with any texture attached to it.
    fbos: RefCell<HashMap<FboKey, WebGlFramebuffer>>,
    /// The laid out WGSL read so far, by its text: one module holds many pipelines' stages.
    modules: RefCell<HashMap<Arc<str>, Arc<(naga::Module, naga::valid::ModuleInfo)>>>,
    /// The programs of the live pipelines, by their GLSL and slots: linking takes the browser
    /// tens of milliseconds, and pipelines that differ in fixed state alone share one.
    programs: RefCell<HashMap<String, Weak<pipeline::Program>>>,
}

/// A colour or depth attachment: the texture's serial, mip and layer (serial 0: none).
type AttachmentKey = (u64, u32, u32);

#[derive(Clone, PartialEq, Eq, Hash)]
struct FboKey {
    target: u32,
    colors: Vec<AttachmentKey>,
    depth: AttachmentKey,
}

/// A number for each buffer and texture made: what the state tracking compares.
fn serial() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

single_threaded!(Gpu);

impl Drop for Gpu {
    fn drop(&mut self) {
        self.gl.bind_vertex_array(None);
        self.gl.delete_vertex_array(Some(&self.vao));
        // Free the context now rather than when the canvas is collected.
        if let Ok(Some(lose)) = self.gl.get_extension("WEBGL_lose_context") {
            let _ = js_sys::Reflect::get(&lose, &"loseContext".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()).map(|f| f.call0(&lose));
        }
    }
}

impl Gpu {
    fn check_lost(&self) -> Result<()> {
        self.thread.check()?;
        if self.gl.is_context_lost() {
            return Err(Error::DeviceLost { reason: "the WebGL2 context was lost".into(), report: None });
        }
        Ok(())
    }

    /// Record GL errors as debug messages (`getError` waits for the GL thread: on a device with
    /// `BackendOptions::debug` only, and only at submit).
    fn collect_errors(&self, after: &str) {
        if !self.debug {
            return;
        }
        let mut errors = Vec::new();
        loop {
            let e = self.gl.get_error();
            if e == Gl::NO_ERROR || e == Gl::CONTEXT_LOST_WEBGL || errors.len() > 8 {
                break;
            }
            errors.push(format!("WebGL error {:#x} ({}) after {after}", e, gl_error_name(e)));
        }
        if !errors.is_empty() {
            self.errors.lock().unwrap().extend(errors);
        }
    }

    fn framebuffer(&self) -> Result<WebGlFramebuffer> {
        self.gl.create_framebuffer().ok_or_else(|| Error::Backend("unable to create a framebuffer".into()))
    }
}

fn gl_error_name(e: u32) -> &'static str {
    match e {
        Gl::INVALID_ENUM => "INVALID_ENUM",
        Gl::INVALID_VALUE => "INVALID_VALUE",
        Gl::INVALID_OPERATION => "INVALID_OPERATION",
        Gl::INVALID_FRAMEBUFFER_OPERATION => "INVALID_FRAMEBUFFER_OPERATION",
        Gl::OUT_OF_MEMORY => "OUT_OF_MEMORY",
        _ => "unknown",
    }
}

// ---------------------------------------------------------------------------------------------
// Formats

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Unorm,
    Snorm,
    Float,
    Uint,
    Sint,
    Depth,
    DepthStencil,
}

/// A compushady format as GL sees it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GlFormat {
    format: Format,
    internal: u32,
    /// The `format` and `type` of pixel transfers.
    transfer: u32,
    ty: u32,
    class: Class,
    channels: u32,
    /// Bytes of one channel (0: packed formats).
    channel_bytes: u32,
    /// Bytes of one texel.
    bytes: u32,
}

fn gl_format(f: Format) -> Option<GlFormat> {
    use Class::*;
    use Format as F;
    let (internal, transfer, ty, class, channels, channel_bytes) = match f {
        F::R32G32B32A32_FLOAT => (Gl::RGBA32F, Gl::RGBA, Gl::FLOAT, Float, 4, 4),
        F::R32G32B32A32_UINT => (Gl::RGBA32UI, Gl::RGBA_INTEGER, Gl::UNSIGNED_INT, Uint, 4, 4),
        F::R32G32B32A32_SINT => (Gl::RGBA32I, Gl::RGBA_INTEGER, Gl::INT, Sint, 4, 4),
        F::R16G16B16A16_FLOAT => (Gl::RGBA16F, Gl::RGBA, Gl::HALF_FLOAT, Float, 4, 2),
        F::R16G16B16A16_UINT => (Gl::RGBA16UI, Gl::RGBA_INTEGER, Gl::UNSIGNED_SHORT, Uint, 4, 2),
        F::R16G16B16A16_SINT => (Gl::RGBA16I, Gl::RGBA_INTEGER, Gl::SHORT, Sint, 4, 2),
        F::R32G32_FLOAT => (Gl::RG32F, Gl::RG, Gl::FLOAT, Float, 2, 4),
        F::R32G32_UINT => (Gl::RG32UI, Gl::RG_INTEGER, Gl::UNSIGNED_INT, Uint, 2, 4),
        F::R32G32_SINT => (Gl::RG32I, Gl::RG_INTEGER, Gl::INT, Sint, 2, 4),
        F::R10G10B10A2_UNORM => (Gl::RGB10_A2, Gl::RGBA, Gl::UNSIGNED_INT_2_10_10_10_REV, Unorm, 4, 0),
        F::R10G10B10A2_UINT => (Gl::RGB10_A2UI, Gl::RGBA_INTEGER, Gl::UNSIGNED_INT_2_10_10_10_REV, Uint, 4, 0),
        F::R8G8B8A8_UNORM => (Gl::RGBA8, Gl::RGBA, Gl::UNSIGNED_BYTE, Unorm, 4, 1),
        F::R8G8B8A8_UNORM_SRGB => (Gl::SRGB8_ALPHA8, Gl::RGBA, Gl::UNSIGNED_BYTE, Unorm, 4, 1),
        F::R8G8B8A8_UINT => (Gl::RGBA8UI, Gl::RGBA_INTEGER, Gl::UNSIGNED_BYTE, Uint, 4, 1),
        F::R8G8B8A8_SNORM => (Gl::RGBA8_SNORM, Gl::RGBA, Gl::BYTE, Snorm, 4, 1),
        F::R8G8B8A8_SINT => (Gl::RGBA8I, Gl::RGBA_INTEGER, Gl::BYTE, Sint, 4, 1),
        F::R16G16_FLOAT => (Gl::RG16F, Gl::RG, Gl::HALF_FLOAT, Float, 2, 2),
        F::R16G16_UINT => (Gl::RG16UI, Gl::RG_INTEGER, Gl::UNSIGNED_SHORT, Uint, 2, 2),
        F::R16G16_SINT => (Gl::RG16I, Gl::RG_INTEGER, Gl::SHORT, Sint, 2, 2),
        F::D32_FLOAT => (Gl::DEPTH_COMPONENT32F, Gl::DEPTH_COMPONENT, Gl::FLOAT, Depth, 1, 4),
        F::D16_UNORM => (Gl::DEPTH_COMPONENT16, Gl::DEPTH_COMPONENT, Gl::UNSIGNED_SHORT, Depth, 1, 2),
        F::D24_UNORM_S8_UINT => (Gl::DEPTH24_STENCIL8, Gl::DEPTH_STENCIL, Gl::UNSIGNED_INT_24_8, DepthStencil, 2, 0),
        F::D32_FLOAT_S8X24_UINT => (Gl::DEPTH32F_STENCIL8, Gl::DEPTH_STENCIL, Gl::FLOAT_32_UNSIGNED_INT_24_8_REV, DepthStencil, 2, 0),
        F::R32_FLOAT => (Gl::R32F, Gl::RED, Gl::FLOAT, Float, 1, 4),
        F::R32_UINT => (Gl::R32UI, Gl::RED_INTEGER, Gl::UNSIGNED_INT, Uint, 1, 4),
        F::R32_SINT => (Gl::R32I, Gl::RED_INTEGER, Gl::INT, Sint, 1, 4),
        F::R8G8_UNORM => (Gl::RG8, Gl::RG, Gl::UNSIGNED_BYTE, Unorm, 2, 1),
        F::R8G8_UINT => (Gl::RG8UI, Gl::RG_INTEGER, Gl::UNSIGNED_BYTE, Uint, 2, 1),
        F::R8G8_SNORM => (Gl::RG8_SNORM, Gl::RG, Gl::BYTE, Snorm, 2, 1),
        F::R8G8_SINT => (Gl::RG8I, Gl::RG_INTEGER, Gl::BYTE, Sint, 2, 1),
        F::R16_FLOAT => (Gl::R16F, Gl::RED, Gl::HALF_FLOAT, Float, 1, 2),
        F::R16_UINT => (Gl::R16UI, Gl::RED_INTEGER, Gl::UNSIGNED_SHORT, Uint, 1, 2),
        F::R16_SINT => (Gl::R16I, Gl::RED_INTEGER, Gl::SHORT, Sint, 1, 2),
        F::R8_UNORM => (Gl::R8, Gl::RED, Gl::UNSIGNED_BYTE, Unorm, 1, 1),
        F::R8_UINT => (Gl::R8UI, Gl::RED_INTEGER, Gl::UNSIGNED_BYTE, Uint, 1, 1),
        F::R8_SNORM => (Gl::R8_SNORM, Gl::RED, Gl::BYTE, Snorm, 1, 1),
        F::R8_SINT => (Gl::R8I, Gl::RED_INTEGER, Gl::BYTE, Sint, 1, 1),
        F::R9G9B9E5_SHAREDEXP => (Gl::RGB9_E5, Gl::RGB, Gl::UNSIGNED_INT_5_9_9_9_REV, Float, 3, 0),
        F::R11G11B10_FLOAT => (Gl::R11F_G11F_B10F, Gl::RGB, Gl::UNSIGNED_INT_10F_11F_11F_REV, Float, 3, 0),
        // No BGRA, 16-bit normalized or compressed formats in WebGL2 core.
        _ => return None,
    };
    let bytes = f.pixel_size()?;
    Some(GlFormat { format: f, internal, transfer, ty, class, channels, channel_bytes, bytes })
}

impl GlFormat {
    fn is_depth(&self) -> bool {
        matches!(self.class, Class::Depth | Class::DepthStencil)
    }

    fn is_integer(&self) -> bool {
        matches!(self.class, Class::Uint | Class::Sint)
    }

    fn is_float32(&self) -> bool {
        self.class == Class::Float && self.channel_bytes == 4
    }

    /// Colour-renderable (or a depth target).
    fn renderable(&self, ext: &Ext) -> bool {
        match self.class {
            Class::Snorm => false,
            Class::Float if self.format == Format::R9G9B9E5_SHAREDEXP => false,
            Class::Float => ext.color_buffer_float,
            _ => true,
        }
    }

    fn filterable(&self, ext: &Ext) -> bool {
        match self.class {
            Class::Unorm | Class::Snorm => true,
            Class::Float => !self.is_float32() || ext.float_linear,
            _ => false,
        }
    }

    fn blendable(&self, ext: &Ext) -> bool {
        self.renderable(ext)
            && match self.class {
                Class::Unorm => true,
                Class::Float => !self.is_float32() || ext.float_blend,
                _ => false,
            }
    }

    /// The `format`/`type` `readPixels` always takes for this format's framebuffers, and its
    /// bytes per pixel.
    fn read_transfer(&self) -> Option<(u32, u32, u32)> {
        Some(match self.class {
            Class::Unorm if self.format == Format::R10G10B10A2_UNORM => (Gl::RGBA, Gl::UNSIGNED_INT_2_10_10_10_REV, 4),
            Class::Unorm => (Gl::RGBA, Gl::UNSIGNED_BYTE, 4),
            Class::Float => (Gl::RGBA, Gl::FLOAT, 16),
            Class::Uint => (Gl::RGBA_INTEGER, Gl::UNSIGNED_INT, 16),
            Class::Sint => (Gl::RGBA_INTEGER, Gl::INT, 16),
            _ => return None,
        })
    }

    /// One texel of this format from a pixel `readPixels` gave in `read_transfer`'s layout.
    fn pack(&self, pixel: &[u8], out: &mut [u8]) {
        let word = |i: usize| u32::from_le_bytes(pixel[i * 4..i * 4 + 4].try_into().unwrap());
        let float = |i: usize| f32::from_bits(word(i));
        match (self.class, self.channel_bytes) {
            (_, _) if self.read_transfer().is_some_and(|(_, _, size)| size == self.bytes && self.channels == 4) => out.copy_from_slice(&pixel[..self.bytes as usize]),
            (Class::Unorm, 1) => out.copy_from_slice(&pixel[..self.channels as usize]),
            (Class::Float, 4) => out.copy_from_slice(&pixel[..self.bytes as usize]),
            (Class::Float, 2) => {
                for c in 0..self.channels as usize {
                    out[c * 2..c * 2 + 2].copy_from_slice(&f32_to_f16(float(c)).to_le_bytes());
                }
            }
            (Class::Float, 0) => {
                // R11G11B10_FLOAT: 11-, 11- and 10-bit unsigned floats from the half floats.
                let unsigned = |c: usize, bits: u32| {
                    let h = f32_to_f16(float(c).max(0.0)) as u32;
                    (h >> (15 - bits)) & ((1 << bits) - 1)
                };
                let packed = unsigned(0, 11) | unsigned(1, 11) << 11 | unsigned(2, 10) << 22;
                out.copy_from_slice(&packed.to_le_bytes());
            }
            (Class::Uint | Class::Sint, 0) => {
                let packed = (word(0) & 0x3ff) | (word(1) & 0x3ff) << 10 | (word(2) & 0x3ff) << 20 | (word(3) & 3) << 30;
                out.copy_from_slice(&packed.to_le_bytes());
            }
            (Class::Uint | Class::Sint, w) => {
                for c in 0..self.channels as usize {
                    out[c * w as usize..(c + 1) * w as usize].copy_from_slice(&word(c).to_le_bytes()[..w as usize]);
                }
            }
            _ => out.fill(0),
        }
    }
}

/// An f32 as the bits of the nearest half float (round to nearest even).
fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let round = (rest > mid || (rest == mid && half & 1 == 1)) as u32;
        return sign | (half + round) as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1fff;
    let round = (rest > 0x1000 || (rest == 0x1000 && half & 1 == 1)) as u32;
    sign | (half + round) as u16
}

fn format_name(f: Format) -> String {
    f.name().map_or_else(|| format!("{f:?}"), str::to_string)
}

// ---------------------------------------------------------------------------------------------
// Resources

pub(crate) struct GlBuffer {
    buffer: WebGlBuffer,
    serial: u64,
    size: u64,
    /// `BufferDesc::index_only`: an `ELEMENT_ARRAY_BUFFER`, which binds nowhere else.
    index: bool,
    /// The CPU copy of an Upload buffer: reads and index twins come from it.
    upload: Option<Mutex<Vec<u8>>>,
    /// Bumped by every write: the index twin is refreshed when it changes.
    generation: AtomicU64,
    /// The `ELEMENT_ARRAY_BUFFER` copy of the buffer, with the generation it holds.
    element: Mutex<Option<(WebGlBuffer, u64)>>,
}

pub(crate) struct GlTexture {
    /// `None` for multisampled textures, which are renderbuffers.
    texture: Option<WebGlTexture>,
    renderbuffer: Option<WebGlRenderbuffer>,
    /// TEXTURE_2D, TEXTURE_2D_ARRAY or TEXTURE_3D.
    target: u32,
    serial: u64,
    /// The `TEXTURE_BASE_LEVEL` and `TEXTURE_MAX_LEVEL` set on it.
    levels: Cell<(u32, u32)>,
    fmt: GlFormat,
    desc: TextureDesc,
}

pub(crate) enum Object {
    Buffer(GlBuffer),
    Texture(GlTexture),
}

/// A GL object with the device that deletes it.
pub(crate) struct Inner {
    gpu: Arc<Gpu>,
    object: Object,
    /// Canvas frames are not deleted (there are none on WebGL2: kept for symmetry).
    owned: bool,
}

single_threaded!(Inner);

impl Drop for Inner {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        let gl = &self.gpu.gl;
        match &self.object {
            Object::Buffer(b) => {
                gl.delete_buffer(Some(&b.buffer));
                if let Some((e, _)) = b.element.lock().unwrap().take() {
                    gl.delete_buffer(Some(&e));
                }
            }
            Object::Texture(t) => {
                // The framebuffers it is attached to would keep its memory.
                self.gpu.fbos.borrow_mut().retain(|key, fbo| {
                    let keep = key.depth.0 != t.serial && key.colors.iter().all(|c| c.0 != t.serial);
                    if !keep {
                        gl.delete_framebuffer(Some(fbo));
                    }
                    keep
                });
                gl.delete_texture(t.texture.as_ref());
                gl.delete_renderbuffer(t.renderbuffer.as_ref());
            }
        }
    }
}

/// What commands need of a resource: its object and the part of it a view shows.
#[derive(Clone)]
pub(crate) struct ResRef {
    inner: Arc<Inner>,
    /// Textures: the mips and slices (array layers; depth slices of 3D textures are all).
    mips: std::ops::Range<u32>,
    slices: std::ops::Range<u32>,
    /// Buffers: the range.
    offset: u64,
    size: u64,
}

single_threaded!(ResRef);

impl ResRef {
    fn buffer(&self) -> Result<&GlBuffer> {
        match &self.inner.object {
            Object::Buffer(b) => Ok(b),
            Object::Texture(_) => Err(Error::Value("expected a Buffer".into())),
        }
    }

    fn texture(&self) -> Result<&GlTexture> {
        match &self.inner.object {
            Object::Texture(t) => Ok(t),
            Object::Buffer(_) => Err(Error::Value("expected a Texture".into())),
        }
    }

    /// The first mip and slice (render targets and copies).
    fn attachment(&self) -> Result<Attachment<'_>> {
        Ok(Attachment { texture: self.texture()?, mip: self.mips.start, layer: self.slices.start })
    }
}

/// One mip and layer of a texture, as a framebuffer attachment.
#[derive(Clone, Copy)]
pub(crate) struct Attachment<'a> {
    texture: &'a GlTexture,
    mip: u32,
    layer: u32,
}

impl Attachment<'_> {
    fn extent(&self) -> (u32, u32) {
        let [w, h, _] = self.texture.desc.mip_extent(self.mip);
        (w, h)
    }

    fn point(&self, color: u32) -> u32 {
        match self.texture.fmt.class {
            Class::Depth => Gl::DEPTH_ATTACHMENT,
            Class::DepthStencil => Gl::DEPTH_STENCIL_ATTACHMENT,
            _ => Gl::COLOR_ATTACHMENT0 + color,
        }
    }

    /// Attach to the framebuffer bound to `target` at `point`.
    fn attach(&self, gl: &Gl, target: u32, point: u32) {
        let t = self.texture;
        match (&t.texture, &t.renderbuffer) {
            (_, Some(rb)) => gl.framebuffer_renderbuffer(target, point, Gl::RENDERBUFFER, Some(rb)),
            (Some(tex), _) if t.target == Gl::TEXTURE_2D => gl.framebuffer_texture_2d(target, point, Gl::TEXTURE_2D, Some(tex), self.mip as i32),
            (tex, _) => gl.framebuffer_texture_layer(target, point, tex.as_ref(), self.mip as i32, self.layer as i32),
        }
    }
}

/// A framebuffer with `colors` and `depth` attached, bound to `target` until dropped. The
/// device keeps it for the next use of the same attachments (`Gpu::fbos`).
pub(crate) struct Fbo<'g> {
    gpu: &'g Gpu,
    target: u32,
}

impl<'g> Fbo<'g> {
    fn new(gpu: &'g Gpu, target: u32, colors: &[Option<Attachment<'_>>], depth: Option<Attachment<'_>>) -> Result<Self> {
        let gl = &gpu.gl;
        let part = |a: &Attachment<'_>| (a.texture.serial, a.mip, a.layer);
        let key = FboKey { target, colors: colors.iter().map(|c| c.as_ref().map_or((0, 0, 0), part)).collect(), depth: depth.as_ref().map_or((0, 0, 0), part) };
        if let Some(fbo) = gpu.fbos.borrow().get(&key) {
            gl.bind_framebuffer(target, Some(fbo));
            return Ok(Self { gpu, target });
        }
        let fbo = gpu.framebuffer()?;
        gl.bind_framebuffer(target, Some(&fbo));
        let this = Self { gpu, target };
        for (i, c) in colors.iter().enumerate() {
            if let Some(c) = c {
                c.attach(gl, target, Gl::COLOR_ATTACHMENT0 + i as u32);
            }
        }
        if let Some(d) = depth {
            d.attach(gl, target, d.point(0));
        }
        if target != Gl::READ_FRAMEBUFFER {
            let buffers = js_sys::Array::new();
            for (i, c) in colors.iter().enumerate() {
                buffers.push(&JsValue::from(if c.is_some() { Gl::COLOR_ATTACHMENT0 + i as u32 } else { Gl::NONE }));
            }
            gl.draw_buffers(&buffers);
        } else {
            gl.read_buffer(if colors.first().is_some_and(Option::is_some) { Gl::COLOR_ATTACHMENT0 } else { Gl::NONE });
        }
        let status = gl.check_framebuffer_status(target);
        if status != Gl::FRAMEBUFFER_COMPLETE {
            gl.delete_framebuffer(Some(&fbo));
            return Err(Error::Value(format!("incomplete framebuffer (status {status:#x}): the attachments cannot be rendered to together")));
        }
        gpu.fbos.borrow_mut().insert(key, fbo);
        Ok(this)
    }
}

impl Drop for Fbo<'_> {
    fn drop(&mut self) {
        self.gpu.gl.bind_framebuffer(self.target, None);
    }
}

pub struct WebGl2Resource {
    r: ResRef,
    info: ResourceInfo,
    /// Set on texture views: the view and the texture they view (kept alive).
    view_of: Option<(crate::view::ResolvedView, Arc<dyn ResourceImpl>)>,
    /// Set on buffer views: the range they show and the buffer they view (kept alive).
    buffer_view: Option<(crate::view::ResolvedBufferView, Arc<dyn ResourceImpl>)>,
}

single_threaded!(WebGl2Resource);

fn as_gl(r: &dyn ResourceImpl) -> Result<&WebGl2Resource> {
    r.as_any().downcast_ref::<WebGl2Resource>().ok_or_else(|| Error::Value("Expected a WebGL2 Resource object".into()))
}

impl WebGl2Resource {
    fn new_buffer(gpu: Arc<Gpu>, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on WebGL2".into()));
        }
        let size = desc.size.max(4);
        if size > MAX_BUFFER_SIZE {
            return Err(Error::Buffer(format!("{} bytes is above WebGL2's buffer size limit ({MAX_BUFFER_SIZE})", desc.size)));
        }
        let gl = &gpu.gl;
        let buffer = gl.create_buffer().ok_or_else(|| Error::Buffer("unable to create a WebGL2 buffer".into()))?;
        let usage = match desc.heap_type {
            HeapType::Upload => Gl::DYNAMIC_DRAW,
            HeapType::Readback => Gl::STREAM_READ,
            _ => Gl::STATIC_DRAW,
        };
        let index = desc.index_only && desc.heap_type == HeapType::Default;
        // COPY_WRITE_BUFFER leaves its type "other data": it never becomes an index buffer.
        let target = if index { Gl::ELEMENT_ARRAY_BUFFER } else { Gl::COPY_WRITE_BUFFER };
        gl.bind_buffer(target, Some(&buffer));
        gl.buffer_data_with_f64(target, size as f64, usage);
        gl.bind_buffer(target, None);
        let upload = (desc.heap_type == HeapType::Upload).then(|| Mutex::new(vec![0u8; size as usize]));
        let object = Object::Buffer(GlBuffer { buffer, serial: serial(), size, index, upload, generation: AtomicU64::new(0), element: Mutex::new(None) });
        Ok(Self {
            r: ResRef { inner: Arc::new(Inner { gpu, object, owned: true }), mips: 0..1, slices: 0..1, offset: 0, size: desc.size },
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: size, row_pitch: 0, heap_type: desc.heap_type },
            view_of: None,
            buffer_view: None,
        })
    }

    fn new_texture(gpu: Arc<Gpu>, desc: &TextureDesc) -> Result<Self> {
        let err = |m: String| match desc.dimension {
            TextureDimension::D1 => Error::Texture1D(m),
            TextureDimension::D2 => Error::Texture2D(m),
            TextureDimension::D3 => Error::Texture3D(m),
        };
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on WebGL2".into()));
        }
        let fmt = gl_format(desc.format).ok_or_else(|| Error::Unsupported(format!("{} textures on WebGL2", format_name(desc.format))))?;
        let gl = &gpu.gl;
        let (w, h) = (desc.width.max(1) as i32, desc.height.max(1) as i32);
        let mips = desc.mips.max(1) as i32;
        let (texture, renderbuffer, target) = if desc.samples > 1 {
            // Multisampled textures are renderbuffers: render targets, resolve sources, nothing else.
            if desc.dimension != TextureDimension::D2 || desc.slices > 1 || desc.mips > 1 {
                return Err(Error::Unsupported("multisampled arrays, mips and non-2D textures on WebGL2".into()));
            }
            if !fmt.renderable(&gpu.ext) {
                return Err(err(format!("{} cannot be multisampled on WebGL2", format_name(desc.format))));
            }
            let rb = gl.create_renderbuffer().ok_or_else(|| err("unable to create a renderbuffer".into()))?;
            gl.bind_renderbuffer(Gl::RENDERBUFFER, Some(&rb));
            gl.renderbuffer_storage_multisample(Gl::RENDERBUFFER, desc.samples as i32, fmt.internal, w, h);
            gl.bind_renderbuffer(Gl::RENDERBUFFER, None);
            (None, Some(rb), Gl::RENDERBUFFER)
        } else {
            let target = match desc.dimension {
                TextureDimension::D3 => Gl::TEXTURE_3D,
                _ if desc.slices > 1 => Gl::TEXTURE_2D_ARRAY,
                _ => Gl::TEXTURE_2D,
            };
            if target == Gl::TEXTURE_3D && fmt.is_depth() {
                return Err(err(format!("3D {} textures on WebGL2", format_name(desc.format))));
            }
            let tex = gl.create_texture().ok_or_else(|| err("unable to create a WebGL2 texture".into()))?;
            gl.bind_texture(target, Some(&tex));
            match target {
                Gl::TEXTURE_2D => gl.tex_storage_2d(target, mips, fmt.internal, w, h),
                Gl::TEXTURE_2D_ARRAY => gl.tex_storage_3d(target, mips, fmt.internal, w, h, desc.slices as i32),
                _ => gl.tex_storage_3d(target, mips, fmt.internal, w, h, desc.depth.max(1) as i32),
            }
            // texelFetch needs a complete texture: no filtering past level 0 by default (samplers
            // override this).
            gl.tex_parameteri(target, Gl::TEXTURE_MIN_FILTER, Gl::NEAREST as i32);
            gl.tex_parameteri(target, Gl::TEXTURE_MAG_FILTER, Gl::NEAREST as i32);
            gl.bind_texture(target, None);
            (Some(tex), None, target)
        };
        let (row_pitch, size) = crate::layout::web_texture_size(desc, ROW_ALIGN);
        let object = Object::Texture(GlTexture { texture, renderbuffer, target, serial: serial(), levels: Cell::new((0, 1000)), fmt, desc: *desc });
        let slices = if desc.dimension == TextureDimension::D3 { 1 } else { desc.slices.max(1) };
        Ok(Self {
            r: ResRef { inner: Arc::new(Inner { gpu, object, owned: true }), mips: 0..desc.mips.max(1), slices: 0..slices, offset: 0, size: 0 },
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
            view_of: None,
            buffer_view: None,
        })
    }

    fn gpu(&self) -> &Gpu {
        &self.r.inner.gpu
    }
}

/// WebGL2 implementations take at least 1 GiB buffers (browsers cap ArrayBuffers near 2 GiB).
const MAX_BUFFER_SIZE: u64 = 1 << 30;

/// Read `out.len()` bytes of `b` at `offset`: from its CPU copy, or blocking on the GPU.
fn read_buffer(gpu: &Gpu, b: &GlBuffer, offset: u64, out: &mut [u8]) {
    if out.is_empty() {
        return;
    }
    if let Some(shadow) = &b.upload {
        out.copy_from_slice(&shadow.lock().unwrap()[offset as usize..offset as usize + out.len()]);
        return;
    }
    let gl = &gpu.gl;
    gl.bind_buffer(Gl::COPY_READ_BUFFER, Some(&b.buffer));
    gl.get_buffer_sub_data_with_f64_and_u8_array(Gl::COPY_READ_BUFFER, offset as f64, out);
    gl.bind_buffer(Gl::COPY_READ_BUFFER, None);
}

/// After the GPU wrote into `b`: its CPU copy (if any) and index twin are stale.
fn gpu_wrote(gpu: &Gpu, b: &GlBuffer, offset: u64, size: u64) {
    b.generation.fetch_add(1, Ordering::Relaxed);
    if let Some(shadow) = &b.upload {
        let gl = &gpu.gl;
        let mut shadow = shadow.lock().unwrap();
        gl.bind_buffer(Gl::COPY_READ_BUFFER, Some(&b.buffer));
        gl.get_buffer_sub_data_with_f64_and_u8_array(Gl::COPY_READ_BUFFER, offset as f64, &mut shadow[offset as usize..(offset + size) as usize]);
        gl.bind_buffer(Gl::COPY_READ_BUFFER, None);
    }
}

/// `data` into `b` at `offset`, by the browser's queue.
fn sub_data(gpu: &Gpu, b: &GlBuffer, offset: u64, data: &[u8]) {
    let target = if b.index { Gl::ELEMENT_ARRAY_BUFFER } else { Gl::COPY_WRITE_BUFFER };
    gpu.gl.bind_buffer(target, Some(&b.buffer));
    gpu.gl.buffer_sub_data_with_f64_and_u8_array(target, offset as f64, data);
    gpu.gl.bind_buffer(target, None);
    b.generation.fetch_add(1, Ordering::Relaxed);
}

/// The buffer the indices of `b` are drawn from: itself (`index_only`), or its index buffer
/// copy, refreshed if `b` changed since it was made.
fn element_twin(gpu: &Gpu, b: &GlBuffer) -> Result<WebGlBuffer> {
    if b.index {
        return Ok(b.buffer.clone());
    }
    let generation = b.generation.load(Ordering::Relaxed);
    let mut element = b.element.lock().unwrap();
    if let Some((e, _)) = element.as_ref().filter(|(_, g)| *g == generation) {
        return Ok(e.clone());
    }
    let gl = &gpu.gl;
    let e = match element.take() {
        Some((e, _)) => e,
        None => gl.create_buffer().ok_or_else(|| Error::Buffer("unable to create an index buffer".into()))?,
    };
    let mut data = vec![0u8; b.size as usize];
    read_buffer(gpu, b, 0, &mut data);
    gl.bind_buffer(Gl::ELEMENT_ARRAY_BUFFER, Some(&e));
    gl.buffer_data_with_u8_array(Gl::ELEMENT_ARRAY_BUFFER, &data, Gl::DYNAMIC_DRAW);
    *element = Some((e.clone(), generation));
    Ok(e)
}

impl ResourceImpl for WebGl2Resource {
    fn copy_image_bitmap(&self, bitmap: &JsValue, width: u32, height: u32) -> Result<()> {
        let t = self.r.texture()?;
        let gl = &self.gpu().gl;
        let bitmap: &web_sys::ImageBitmap = bitmap.dyn_ref().ok_or_else(|| Error::Value("not an ImageBitmap".into()))?;
        let texture = t.texture.as_ref().ok_or_else(|| Error::Unsupported("copies into multisampled textures on WebGL2".into()))?;
        let (w, h, format, ty) = (width as i32, height as i32, t.fmt.transfer, t.fmt.ty);
        gl.bind_texture(t.target, Some(texture));
        let result = match t.target {
            Gl::TEXTURE_2D => gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_image_bitmap(t.target, 0, 0, 0, w, h, format, ty, bitmap),
            _ => gl.tex_sub_image_3d_with_image_bitmap(t.target, 0, 0, 0, 0, w, h, 1, format, ty, bitmap),
        };
        gl.bind_texture(t.target, None);
        result.map_err(js_err)
    }
    fn as_any(&self) -> &dyn Any {
        self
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
        match &self.r.inner.object {
            Object::Texture(t) => t.desc.dimension != TextureDimension::D1 && t.fmt.renderable(&self.gpu().ext),
            Object::Buffer(_) => false,
        }
    }
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedView)> {
        self.view_of.as_ref().map(|(v, texture)| (texture, v))
    }
    fn buffer_view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, &crate::view::ResolvedBufferView)> {
        self.buffer_view.as_ref().map(|(v, buffer)| (buffer, v))
    }

    /// WebGL2 has no texture views: a view is the texture with the mips and slices it shows,
    /// which render targets, copies and sampling (`TEXTURE_BASE_LEVEL`/`MAX_LEVEL`) honour.
    fn view(&self, this: &Arc<dyn ResourceImpl>, view: &crate::view::ResolvedView) -> Result<Arc<dyn ResourceImpl>> {
        let (Some(t), Object::Texture(tex)) = (self.info.texture, &self.r.inner.object) else {
            return Err(Error::Value("views are views of textures".into()));
        };
        match view.plane {
            crate::Plane::All => {}
            crate::Plane::Depth if tex.fmt.is_depth() => {}
            p => return Err(Error::Unsupported(format!("{p:?} views of {} on WebGL2", format_name(t.format)))),
        }
        if view.plane == crate::Plane::All && view.format != t.format {
            return Err(Error::Unsupported(format!("views of {} as {} on WebGL2 (no texture views)", format_name(t.format), format_name(view.format))));
        }
        if view.cube {
            return Err(Error::Unsupported("cube views on WebGL2".into()));
        }
        let mut r = self.r.clone();
        r.mips = view.mips.clone();
        if t.dimension != TextureDimension::D3 {
            r.slices = view.slices.clone();
        }
        Ok(Arc::new(WebGl2Resource { r, info: crate::view::view_info(&self.info, view, ROW_ALIGN), view_of: Some((view.clone(), this.clone())), buffer_view: None }))
    }

    fn buffer_view(&self, this: &Arc<dyn ResourceImpl>, view: &crate::view::ResolvedBufferView) -> Result<Arc<dyn ResourceImpl>> {
        let (Object::Buffer(_), None) = (&self.r.inner.object, &self.buffer_view) else {
            return Err(Error::Value("buffer views are views of buffers".into()));
        };
        let mut r = self.r.clone();
        r.offset = view.offset;
        r.size = view.size;
        Ok(Arc::new(WebGl2Resource { r, info: crate::view::buffer_view_info(&self.info, view), view_of: None, buffer_view: Some((*view, this.clone())) }))
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        // An upload buffer's `upload`, or `queue_write` into a default one (the core refuses an
        // `upload` into it).
        let b = self.r.buffer()?;
        if self.info.heap_type == HeapType::Readback {
            return Err(Error::Unsupported("writing to HEAP_READBACK buffers on WebGL2".into()));
        }
        if data.is_empty() {
            return Ok(());
        }
        if let Some(shadow) = &b.upload {
            let start = offset as usize;
            shadow.lock().unwrap()[start..start + data.len()].copy_from_slice(data);
        }
        sub_data(self.gpu(), b, offset, data);
        Ok(())
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        match &self.r.inner.object {
            Object::Buffer(b) if b.upload.is_some() || self.info.heap_type == HeapType::Readback => {
                self.gpu().check_lost()?;
                read_buffer(self.gpu(), b, self.r.offset + offset, out);
                Ok(())
            }
            Object::Buffer(_) => Err(Error::Unsupported("reading HEAP_DEFAULT buffers on WebGL2: copy them to a HEAP_READBACK buffer".into())),
            Object::Texture(_) => Err(Error::Value("textures are not CPU visible".into())),
        }
    }

    /// The bytes once the GPU has done the work before this call: asked for between the
    /// browser's tasks, for `getBufferSubData` waits with the page stopped until it has.
    fn read_async(&self, offset: u64, len: usize) -> crate::backend::BoxFuture<Result<Vec<u8>>> {
        let gl = &self.gpu().gl;
        let sync = match &self.r.inner.object {
            Object::Buffer(b) if b.upload.is_none() => gl.fence_sync(Gl::SYNC_GPU_COMMANDS_COMPLETE, 0),
            _ => None,
        };
        gl.flush();
        let (r, info) = (self.r.clone(), self.info.clone());
        Box::pin(Local(async move {
            let gpu = r.inner.gpu.clone();
            if let Some(sync) = sync {
                let start = js_sys::Date::now();
                loop {
                    if gpu.gl.is_context_lost() {
                        break;
                    }
                    let status = gpu.gl.client_wait_sync_with_u32(&sync, 0, 0);
                    if status != Gl::TIMEOUT_EXPIRED {
                        break;
                    }
                    next_task(js_sys::Date::now() - start < SOON_MS).await?;
                }
                gpu.gl.delete_sync(Some(&sync));
            }
            let mut out = vec![0u8; len];
            WebGl2Resource { r, info, view_of: None, buffer_view: None }.read(offset, &mut out)?;
            Ok(out)
        }))
    }

    fn read_uninit(&self, offset: u64, out: &mut [MaybeUninit<u8>]) -> Result<()> {
        out.fill(MaybeUninit::new(0));
        // SAFETY: every byte of `out` is initialised now.
        self.read(offset, unsafe { &mut *(out as *mut [MaybeUninit<u8>] as *mut [u8]) })
    }
}

/// A future of JS objects, sent nowhere: wasm32 without atomics has one thread.
struct Local<F>(F);

// SAFETY: as `single_threaded!`.
unsafe impl<F> Send for Local<F> {}

impl<F: std::future::Future> std::future::Future for Local<F> {
    type Output = F::Output;
    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> std::task::Poll<F::Output> {
        // SAFETY: the field is pinned with the struct, and never moved out of it.
        unsafe { self.map_unchecked_mut(|s| &mut s.0) }.poll(cx)
    }
}

/// How long a readback looks at its fence in every task before it leaves gaps between them.
const SOON_MS: f64 = 8.0;

/// The browser's next task (a fence is signalled between tasks, never within one). `soon`: by a
/// message to ourselves, which comes at once; else by a timer, which browsers hold for 4 ms once
/// a few follow one another, and which leaves the page idle meanwhile.
async fn next_task(soon: bool) -> Result<()> {
    let global = js_sys::global();
    let get = |of: &JsValue, name: &str| js_sys::Reflect::get(of, &name.into()).ok().filter(|v| !v.is_undefined());
    let post = |resolve: &js_sys::Function| -> Option<()> {
        let make: js_sys::Function = get(&global, "MessageChannel")?.dyn_into().ok()?;
        let channel = js_sys::Reflect::construct(&make, &js_sys::Array::new()).ok()?;
        let (from, to) = (get(&channel, "port1")?, get(&channel, "port2")?);
        let send: js_sys::Function = get(&from, "postMessage")?.dyn_into().ok()?;
        let (port, resolve) = (to.clone(), resolve.clone());
        let answered = wasm_bindgen::closure::Closure::once_into_js(move || {
            // An open port is kept alive.
            if let Some(close) = js_sys::Reflect::get(&port, &"close".into()).ok().and_then(|f| f.dyn_into::<js_sys::Function>().ok()) {
                drop(close.call0(&port));
            }
            drop(resolve.call0(&JsValue::NULL));
        });
        js_sys::Reflect::set(&to, &"onmessage".into(), &answered).ok()?;
        send.call1(&from, &JsValue::NULL).ok().map(drop)
    };
    let promise = js_sys::Promise::new(&mut |resolve, _| {
        if soon && post(&resolve).is_some() {
            return;
        }
        match get(&global, "setTimeout").and_then(|f| f.dyn_into::<js_sys::Function>().ok()) {
            Some(f) => drop(f.call2(&global, &resolve, &JsValue::from(1))),
            None => drop(resolve.call0(&JsValue::NULL)),
        }
    });
    wasm_bindgen_futures::JsFuture::from(promise).await.map(drop).map_err(js_err)
}

pub struct WebGl2Sampler {
    serial: u64,
    gpu: Arc<Gpu>,
    sampler: WebGlSampler,
}

single_threaded!(WebGl2Sampler);

impl Drop for WebGl2Sampler {
    fn drop(&mut self) {
        self.gpu.gl.delete_sampler(Some(&self.sampler));
    }
}

impl SamplerImpl for WebGl2Sampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

fn compare_function(c: crate::raster_state::CompareOp) -> u32 {
    use crate::raster_state::CompareOp as C;
    match c {
        C::Never => Gl::NEVER,
        C::Less => Gl::LESS,
        C::Equal => Gl::EQUAL,
        C::LessEqual => Gl::LEQUAL,
        C::Greater => Gl::GREATER,
        C::NotEqual => Gl::NOTEQUAL,
        C::GreaterEqual => Gl::GEQUAL,
        C::Always => Gl::ALWAYS,
    }
}

// ---------------------------------------------------------------------------------------------
// Device

pub struct WebGl2Device {
    gpu: Arc<Gpu>,
    info: DeviceInfo,
}

single_threaded!(WebGl2Device);

impl DeviceImpl for WebGl2Device {
    /// WebGL2 reads no depth or stencil back, and its packed depth-stencil layouts are not
    /// D3D's.
    fn check_plane_copy(&self, format: Format, plane: crate::Plane, into_texture: bool, texture_to_texture: bool) -> Result<()> {
        let Some(f) = gl_format(format) else { return Ok(()) };
        let name = format_name(format);
        match f.class {
            Class::Depth | Class::DepthStencil if texture_to_texture && plane == crate::Plane::All => Ok(()),
            Class::Depth | Class::DepthStencil if texture_to_texture => Err(Error::Unsupported(format!("copies of one plane of {name} on WebGL2"))),
            Class::Depth if into_texture => Ok(()),
            Class::Depth | Class::DepthStencil => Err(Error::Unsupported(format!("buffer copies {} {name} on WebGL2", if into_texture { "into" } else { "from" }))),
            Class::Snorm | Class::Float if !into_texture && !texture_to_texture && !f.renderable(&self.gpu.ext) => Err(Error::Unsupported(format!("reading {name} textures back on WebGL2 (not renderable)"))),
            _ if texture_to_texture && !f.renderable(&self.gpu.ext) => Err(Error::Unsupported(format!("texture copies of {name} on WebGL2 (not renderable)"))),
            _ => Ok(()),
        }
    }
    fn backend(&self) -> BackendKind {
        BackendKind::WebGl2
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            compute: false,
            rasterizer: true,
            vertex_buffers: true,
            push_constants: true,
            reusable_lists: true,
            dynamic_constant_buffers: true,
            swapchain: true,
            ..Default::default()
        }
    }
    fn limits(&self) -> crate::Limits {
        let m = &self.gpu.max;
        crate::Limits {
            max_texture_2d: m.texture_2d,
            max_texture_array_layers: m.layers,
            max_buffer_size: MAX_BUFFER_SIZE,
            max_structured_buffer_range: 0,
            max_texel_buffer_elements: 0,
            max_constant_buffer_range: m.uniform_block_size,
            max_color_targets: m.draw_buffers,
            max_color_target_bytes_per_sample: 16 * m.draw_buffers,
            max_compute_workgroup_size_x: 0,
            max_compute_workgroups_per_dimension: 0,
            max_srv_per_stage: m.texture_units,
            max_uav_per_stage: 0,
            max_samplers_per_stage: m.texture_units,
            min_buffer_view_offset_alignment: m.uniform_offset_alignment as u64,
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
        Err(Error::Unsupported("heaps on WebGL2".into()))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on WebGL2".into()));
        }
        self.gpu.check_lost()?;
        Ok(Arc::new(WebGl2Resource::new_buffer(self.gpu.clone(), desc)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on WebGL2".into()));
        }
        self.gpu.check_lost()?;
        Ok(Arc::new(WebGl2Resource::new_texture(self.gpu.clone(), desc)?))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        let Some(f) = gl_format(format) else { return FormatCaps::default() };
        let ext = &self.gpu.ext;
        let depth = f.is_depth();
        FormatCaps {
            sampled: true,
            filterable: f.filterable(ext) && !depth,
            storage: false,
            storage_read_write: false,
            render: f.renderable(ext) && !depth,
            blend: f.blendable(ext) && !depth,
            depth,
            copy: f.renderable(ext) && !depth,
        }
    }
    fn sample_counts(&self, format: Format) -> u32 {
        let Some(f) = gl_format(format) else { return 0 };
        if !f.renderable(&self.gpu.ext) {
            return 0;
        }
        let counts = self.gpu.gl.get_internalformat_parameter(Gl::RENDERBUFFER, f.internal, Gl::SAMPLES).ok();
        let counts = counts.map(|c| js_sys::Int32Array::from(c).to_vec()).unwrap_or_default();
        counts.into_iter().filter(|c| matches!(c, 2 | 4 | 8)).fold(0, |mask, c| mask | c as u32)
    }
    fn can_resolve(&self, format: Format) -> bool {
        gl_format(format).is_some_and(|f| f.renderable(&self.gpu.ext) && !f.is_integer() && !f.is_depth())
    }
    fn resolves_in_pass(&self) -> bool {
        true
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        let gl = &self.gpu.gl;
        let address = |m| match m {
            AddressMode::Wrap => Ok(Gl::REPEAT),
            AddressMode::Mirror => Ok(Gl::MIRRORED_REPEAT),
            AddressMode::Clamp => Ok(Gl::CLAMP_TO_EDGE),
            AddressMode::Border => Err(Error::Unsupported("border colours on WebGL2".into())),
        };
        let min = match (desc.filter_min, desc.filter_mip) {
            (Filter::Point, Filter::Point) => Gl::NEAREST_MIPMAP_NEAREST,
            (Filter::Point, Filter::Linear) => Gl::NEAREST_MIPMAP_LINEAR,
            (Filter::Linear, Filter::Point) => Gl::LINEAR_MIPMAP_NEAREST,
            (Filter::Linear, Filter::Linear) => Gl::LINEAR_MIPMAP_LINEAR,
        };
        let mag = match desc.filter_mag {
            Filter::Point => Gl::NEAREST,
            Filter::Linear => Gl::LINEAR,
        };
        let (u, v, w) = (address(desc.address_mode_u)?, address(desc.address_mode_v)?, address(desc.address_mode_w)?);
        let sampler = gl.create_sampler().ok_or_else(|| Error::Backend("unable to create a WebGL2 sampler".into()))?;
        gl.sampler_parameteri(&sampler, Gl::TEXTURE_WRAP_S, u as i32);
        gl.sampler_parameteri(&sampler, Gl::TEXTURE_WRAP_T, v as i32);
        gl.sampler_parameteri(&sampler, Gl::TEXTURE_WRAP_R, w as i32);
        gl.sampler_parameteri(&sampler, Gl::TEXTURE_MIN_FILTER, min as i32);
        gl.sampler_parameteri(&sampler, Gl::TEXTURE_MAG_FILTER, mag as i32);
        gl.sampler_parameterf(&sampler, Gl::TEXTURE_MIN_LOD, desc.lod_min.clamp(-1000.0, 1000.0));
        gl.sampler_parameterf(&sampler, Gl::TEXTURE_MAX_LOD, desc.lod_max.clamp(-1000.0, 1000.0));
        if let Some(c) = desc.compare {
            gl.sampler_parameteri(&sampler, Gl::TEXTURE_COMPARE_MODE, Gl::COMPARE_REF_TO_TEXTURE as i32);
            gl.sampler_parameteri(&sampler, Gl::TEXTURE_COMPARE_FUNC, compare_function(c) as i32);
        }
        if desc.anisotropy > 1 && self.gpu.ext.anisotropy {
            gl.sampler_parameterf(&sampler, MAX_ANISOTROPY, (desc.anisotropy as f32).min(self.gpu.max.anisotropy));
        }
        Ok(Arc::new(WebGl2Sampler { serial: serial(), gpu: self.gpu.clone(), sampler }))
    }
    fn create_compute(&self, _shader: &ShaderBlob, _desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Err(Error::Unsupported("compute pipelines on WebGL2 (Capabilities::compute)".into()))
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>> {
        self.gpu.check_lost()?;
        Ok(Arc::new(pipeline::WebGl2Rasterizer::new(self.gpu.clone(), vs, ps, desc)?))
    }
    fn debug_messages(&self) -> Vec<String> {
        std::mem::take(&mut *self.gpu.errors.lock().unwrap())
    }
    fn lost_reason(&self) -> Option<String> {
        self.gpu.gl.is_context_lost().then(|| "the WebGL2 context was lost".to_string())
    }
    fn create_command_list(&self, _desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::WebGl2CommandList::new(self.gpu.clone())))
    }

    unsafe fn create_swapchain(&self, _display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle, desc: &SwapchainDesc) -> Result<Arc<dyn SwapchainImpl>> {
        Ok(Arc::new(WebGl2Swapchain::new(self.gpu.clone(), canvas_of(window)?, desc)?))
    }

    unsafe fn surface_formats(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
        Ok(vec![(Format::R8G8B8A8_UNORM, ColorSpace::Srgb)])
    }

    unsafe fn surface_present_modes(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        Ok(vec![crate::PresentMode::Vsync])
    }
}

// ---------------------------------------------------------------------------------------------
// Swapchain

/// The canvas (an HTMLCanvasElement or OffscreenCanvas) of a web window handle: `obj` points
/// to its `JsValue`.
fn canvas_of(window: raw_window_handle::RawWindowHandle) -> Result<JsValue> {
    let ptr = match window {
        raw_window_handle::RawWindowHandle::WebCanvas(h) => h.obj,
        raw_window_handle::RawWindowHandle::WebOffscreenCanvas(h) => h.obj,
        _ => return Err(Error::Unsupported("swapchains on WebGL2 take a canvas (WebCanvas or WebOffscreenCanvas window handles)".into())),
    };
    // SAFETY: raw-window-handle's web handles point to the JsValue of the canvas, which the
    // caller of `create_swapchain` keeps alive for the call.
    Ok(unsafe { &*(ptr.as_ptr() as *const JsValue) }.clone())
}

/// A canvas shown through its `bitmaprenderer` context: `present` blits into the device's
/// drawing buffer (sized like the canvas) and transfers the frame.
pub struct WebGl2Swapchain {
    gpu: Arc<Gpu>,
    canvas: JsValue,
    context: web_sys::ImageBitmapRenderingContext,
    format: Format,
}

single_threaded!(WebGl2Swapchain);

impl WebGl2Swapchain {
    fn new(gpu: Arc<Gpu>, canvas: JsValue, desc: &SwapchainDesc) -> Result<Self> {
        if desc.color_space.is_some_and(|s| s != ColorSpace::Srgb) {
            return Err(super::unlisted_pair(desc.format, desc.color_space.unwrap()));
        }
        if desc.present_mode != crate::PresentMode::Vsync {
            return Err(super::unlisted_mode(desc.present_mode));
        }
        if desc.width > 0 && desc.height > 0 {
            let _ = js_sys::Reflect::set(&canvas, &"width".into(), &JsValue::from(desc.width));
            let _ = js_sys::Reflect::set(&canvas, &"height".into(), &JsValue::from(desc.height));
        }
        let get_context = js_sys::Reflect::get(&canvas, &"getContext".into())
            .ok()
            .and_then(|f| f.dyn_into::<js_sys::Function>().ok())
            .ok_or_else(|| Error::Value("the window handle is not a canvas".into()))?;
        let context = get_context.call1(&canvas, &"bitmaprenderer".into()).map_err(js_err)?;
        if context.is_null() || context.is_undefined() {
            return Err(Error::Backend("the canvas has no bitmaprenderer context (is another context already in use?)".into()));
        }
        // Any colour format blits into the RGBA8 drawing buffer; integer ones do not.
        let format = match gl_format(desc.format) {
            Some(f) if f.renderable(&gpu.ext) && !f.is_integer() && !f.is_depth() => desc.format,
            _ => Format::R8G8B8A8_UNORM,
        };
        Ok(Self { gpu, canvas, context: context.unchecked_into(), format })
    }

    fn canvas_size(&self) -> (u32, u32) {
        let n = |k: &str| js_sys::Reflect::get(&self.canvas, &k.into()).ok().and_then(|v| v.as_f64()).unwrap_or(0.0) as u32;
        (n("width"), n("height"))
    }
}

impl SwapchainImpl for WebGl2Swapchain {
    fn format(&self) -> Format {
        self.format
    }
    fn color_space(&self) -> ColorSpace {
        ColorSpace::Srgb
    }
    fn size(&self) -> (u32, u32) {
        self.canvas_size()
    }
    fn set_size(&self, width: u32, height: u32) {
        if width > 0 && height > 0 && (width, height) != self.canvas_size() {
            let _ = js_sys::Reflect::set(&self.canvas, &"width".into(), &JsValue::from(width));
            let _ = js_sys::Reflect::set(&self.canvas, &"height".into(), &JsValue::from(height));
        }
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let gpu = &*self.gpu;
        gpu.check_lost()?;
        let src = as_gl(texture)?;
        let a = src.r.attachment()?;
        if a.texture.fmt.is_integer() || a.texture.fmt.is_depth() {
            return Err(Error::Unsupported(format!("presenting {} textures on WebGL2", format_name(a.texture.fmt.format))));
        }
        let (cw, ch) = self.canvas_size();
        if cw == 0 || ch == 0 {
            return Ok(());
        }
        if (gpu.canvas.width(), gpu.canvas.height()) != (cw, ch) {
            gpu.canvas.set_width(cw);
            gpu.canvas.set_height(ch);
        }
        let gl = &gpu.gl;
        let (w, h) = a.extent();
        {
            let _read = Fbo::new(gpu, Gl::READ_FRAMEBUFFER, &[Some(a)], None)?;
            gl.bind_framebuffer(Gl::DRAW_FRAMEBUFFER, None);
            gl.disable(Gl::SCISSOR_TEST);
            gl.color_mask(true, true, true, true);
            gl.clear_color(0.0, 0.0, 0.0, 1.0);
            gl.clear(Gl::COLOR_BUFFER_BIT);
            // The drawing buffer's row 0 is the canvas's bottom row: flip.
            let (x, y, w, h, ch) = (x as i32, y as i32, w as i32, h as i32, ch as i32);
            gl.blit_framebuffer(0, 0, w, h, x, ch - y, x + w, ch - y - h, Gl::COLOR_BUFFER_BIT, Gl::NEAREST);
        }
        let bitmap = gpu.canvas.transfer_to_image_bitmap().map_err(js_err)?;
        self.context.transfer_from_image_bitmap(&bitmap);
        gpu.collect_errors("present");
        Ok(())
    }
}
