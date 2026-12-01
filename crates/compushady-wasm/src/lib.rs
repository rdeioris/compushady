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

    /// `dimension`: 1, 2 or 3; `mips` 0 is the full chain, as in Rust and Python.
    #[wasm_bindgen(js_name = createTexture)]
    pub fn create_texture(&self, dimension: u32, width: u32, height: u32, depth: u32, format: u32, slices: u32, mips: u32, mutable_format: bool) -> Result<Resource, JsError> {
        let format = cs::Format(format);
        let desc = match dimension {
            1 => cs::TextureDesc::d1(width, format),
            2 => cs::TextureDesc::d2(width, height, format),
            3 => cs::TextureDesc::d3(width, height, depth, format),
            _ => return Err(JsError::new("invalid texture dimension")),
        }
        .with_slices(slices.max(1))
        .with_mutable_format(mutable_format)
        .with_mips(mips);
        Ok(Resource { inner: self.inner.create_texture(desc).map_err(js_err)?, device: self.inner.clone() })
    }

    /// `desc`: address u, v, w (0 wrap, 1 mirror, 2 clamp, 3 border), filter min, mag, mip
    /// (0 point, 1 linear), anisotropy, compare (a compare-op index, -1 none), lod min, lod max,
    /// border (0 transparent black, 1 opaque black, 2 opaque white). Missing values are defaults.
    #[wasm_bindgen(js_name = createSampler)]
    pub fn create_sampler(&self, desc: &[f64]) -> Result<Sampler, JsError> {
        let v = |i: usize, default: f64| desc.get(i).copied().unwrap_or(default);
        let address = |x: f64| match uint(x, "sampler address mode")? {
            0 => Ok(cs::AddressMode::Wrap),
            1 => Ok(cs::AddressMode::Mirror),
            2 => Ok(cs::AddressMode::Clamp),
            3 => Ok(cs::AddressMode::Border),
            _ => Err(JsError::new("invalid sampler address mode")),
        };
        let filter = |x: f64| match uint(x, "sampler filter")? {
            0 => Ok(cs::Filter::Point),
            1 => Ok(cs::Filter::Linear),
            _ => Err(JsError::new("invalid sampler filter")),
        };
        let compare = match v(7, -1.0) {
            c if c < 0.0 => None,
            c => Some(pick(&COMPARE_OPS, uint(c, "compare op")?, "compare op")?),
        };
        let border = match uint(v(10, 0.0), "sampler border colour")? {
            0 => cs::BorderColor::TransparentBlack,
            1 => cs::BorderColor::OpaqueBlack,
            2 => cs::BorderColor::OpaqueWhite,
            _ => return Err(JsError::new("invalid sampler border colour")),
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
            ..Default::default()
        };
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
    rtv_formats: Vec<cs::Format>,
    dsv_format: Option<cs::Format>,
    blend: Vec<cs::BlendState>,
    depth: Option<cs::DepthState>,
    cull: Option<cs::CullMode>,
    topology: Option<cs::Topology>,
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
fn pick<T: Copy>(table: &[T], index: u32, what: &str) -> Result<T, JsError> {
    table.get(index as usize).copied().ok_or_else(|| JsError::new(&format!("invalid {what}")))
}

fn blend_component(src: u32, dst: u32, op: u32) -> Result<cs::BlendComponent, JsError> {
    Ok(cs::BlendComponent { src: pick(&BLEND_FACTORS, src, "blend factor")?, dst: pick(&BLEND_FACTORS, dst, "blend factor")?, op: pick(&BLEND_OPS, op, "blend op")? })
}

fn index_format(format: u32) -> Result<cs::IndexFormat, JsError> {
    match format {
        0 => Ok(cs::IndexFormat::U16),
        1 => Ok(cs::IndexFormat::U32),
        _ => Err(JsError::new("invalid index format")),
    }
}

/// 0 = load, 1 = clear to the given value, 2 = don't care.
fn load<T>(mode: u32, value: T) -> Result<cs::Load<T>, JsError> {
    match mode {
        0 => Ok(cs::Load::Load),
        1 => Ok(cs::Load::Clear(value)),
        2 => Ok(cs::Load::DontCare),
        _ => Err(JsError::new("invalid load operation")),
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
    pub fn blend(&mut self, color_src: u32, color_dst: u32, color_op: u32, alpha_src: u32, alpha_dst: u32, alpha_op: u32, write_mask: u32) -> Result<(), JsError> {
        if write_mask > 15 {
            return Err(JsError::new("blend writeMask must be 0 to 15"));
        }
        self.blend.push(cs::BlendState {
            color: blend_component(color_src, color_dst, color_op)?,
            alpha: blend_component(alpha_src, alpha_dst, alpha_op)?,
            write_mask: cs::ColorWrites(write_mask as u8),
        });
        Ok(())
    }
    pub fn depth(&mut self, compare: u32, write: bool, bias_constant: i32, bias_slope: f32, bias_clamp: f32) -> Result<(), JsError> {
        self.depth = Some(cs::DepthState {
            compare: pick(&COMPARE_OPS, compare, "compare op")?,
            write,
            bias: cs::DepthBias { constant: bias_constant, slope: bias_slope, clamp: bias_clamp },
        });
        Ok(())
    }
    pub fn cull(&mut self, mode: u32) -> Result<(), JsError> {
        self.cull = Some(pick(&CULL_MODES, mode, "cull mode")?);
        Ok(())
    }
    pub fn topology(&mut self, topology: u32) -> Result<(), JsError> {
        self.topology = Some(pick(&TOPOLOGIES, topology, "topology")?);
        Ok(())
    }
}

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
    pub fn color(&mut self, view: &Resource, load_op: u32, color: &[f32], store: bool) -> Result<(), JsError> {
        self.colors.push((view.inner.clone(), load(load_op, rgba(color))?, store));
        Ok(())
    }
    /// Set the depth target; `load_op`: 0 = load, 1 = clear to `value`, 2 = don't care; the
    /// stencil the same with `stencil_value` (depth-stencil formats; others take 2).
    pub fn depth(&mut self, view: &Resource, load_op: u32, value: f32, store: bool, stencil_op: u32, stencil_value: f64) -> Result<(), JsError> {
        if stencil_op == 1 && !(stencil_value.fract() == 0.0 && (0.0..=255.0).contains(&stencil_value)) {
            return Err(JsError::new("stencil clear value must be an integer from 0 to 255"));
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

    pub fn upload(&self, data: &[u8], offset: f64) -> Result<(), JsError> {
        self.inner.upload(data, offset_u64(offset)?).map_err(js_err)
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
        let offset = match offset_u64(offset) {
            Ok(o) => o,
            Err(e) => return Promise::reject(&e.into()),
        };
        let fut = self.inner.readback_async(size as u64, offset);
        promise(&self.device, async move { fut.await.map(|v| JsValue::from(Uint8Array::from(&v[..]))) })
    }

    /// `desc`: mip start, mip count (0: to the end), slice start, slice count (0: to the end),
    /// format (0: the texture's), plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv), array (0 auto,
    /// 1 array, 2 not an array).
    pub fn view(&self, desc: &[f64]) -> Result<Resource, JsError> {
        let v = |i: usize, what: &str| uint(desc.get(i).copied().unwrap_or(0.0), what);
        let (mip_start, mip_count) = (v(0, "view mip start")?, v(1, "view mip count")?);
        let (slice_start, slice_count) = (v(2, "view slice start")?, v(3, "view slice count")?);
        let (format, plane_id, array) = (v(4, "view format")?, v(5, "view plane")?, v(6, "view array")?);
        let end = |start: u32, count: u32, what: &str| if count == 0 { Ok(u32::MAX) } else { start.checked_add(count).ok_or_else(|| JsError::new(&format!("view {what} range overflows ({start} + {count})"))) };
        let mut d = cs::ViewDesc::new().with_mips(mip_start..end(mip_start, mip_count, "mip")?).with_slices(slice_start..end(slice_start, slice_count, "slice")?).with_plane(plane(plane_id)?);
        if format != 0 {
            d = d.with_format(cs::Format(format));
        }
        match array {
            0 => {}
            1 => d = d.with_array(true),
            2 => d = d.with_array(false),
            _ => return Err(JsError::new("invalid view array (0 auto, 1 array, 2 not an array)")),
        }
        Ok(Resource { inner: self.inner.view(&d).map_err(js_err)?, device: self.device.clone() })
    }

    /// width, height, blocks wide, blocks high, block size, row pitch, size.
    #[wasm_bindgen(js_name = planeLayout)]
    pub fn plane_layout(&self, mip: f64, plane_id: f64) -> Result<Vec<f64>, JsError> {
        let l = self.inner.plane_layout(uint(mip, "plane layout mip")?, plane(uint(plane_id, "plane layout plane")?)?).map_err(js_err)?;
        Ok(vec![l.width as f64, l.height as f64, l.blocks_wide as f64, l.blocks_high as f64, l.block_size as f64, l.row_pitch as f64, l.size as f64])
    }

    /// `region`: size, src_offset, dst_offset, width, height, depth, src_x, src_y, src_z,
    /// dst_x, dst_y, dst_z, src_slice, dst_slice, src_mip, dst_mip, src_plane, dst_plane
    /// (missing values are 0).
    #[wasm_bindgen(js_name = copyTo)]
    pub fn copy_to(&self, dst: &Resource, region: &[f64]) -> Result<(), JsError> {
        self.inner.copy_to(&dst.inner, &copy_region(region)?).map_err(js_err)
    }

    #[wasm_bindgen(js_name = copyToSubmit)]
    pub fn copy_to_submit(&self, dst: &Resource, region: &[f64]) -> Result<Fence, JsError> {
        let inner = self.inner.copy_to_submit(&dst.inner, &copy_region(region)?).map_err(js_err)?;
        Ok(Fence { inner, device: self.device.clone() })
    }
}

/// A whole number from a JS number: NaN, infinities, fractions and negatives are errors.
fn uint(x: f64, what: &str) -> Result<u32, JsError> {
    if x.is_finite() && x.fract() == 0.0 && (0.0..=u32::MAX as f64).contains(&x) {
        Ok(x as u32)
    } else {
        Err(JsError::new(&format!("{what} must be a non-negative integer (got {x})")))
    }
}

fn uint64(x: f64, what: &str) -> Result<u64, JsError> {
    if x.is_finite() && x.fract() == 0.0 && (0.0..=9007199254740991.0).contains(&x) {
        Ok(x as u64)
    } else {
        Err(JsError::new(&format!("{what} must be a non-negative integer (got {x})")))
    }
}

fn plane(v: u32) -> Result<cs::Plane, JsError> {
    cs::Plane::from_u32(v).ok_or_else(|| JsError::new("invalid plane (0 all, 1 depth, 2 stencil, 3 y, 4 uv)"))
}

fn copy_region(r: &[f64]) -> Result<cs::CopyRegion, JsError> {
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
        self.inner.dispatch_indirect(&args.inner, offset_u64(offset)?, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = dispatchIndirectSubmit)]
    pub fn dispatch_indirect_submit(&self, args: &Resource, offset: f64, push: &[u8]) -> Result<Fence, JsError> {
        let inner = self.inner.dispatch_indirect_submit(&args.inner, offset_u64(offset)?, push).map_err(js_err)?;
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

    /// Queue an indexed draw (`format`: 0 = u16, 1 = u32; `offset` in bytes).
    #[wasm_bindgen(js_name = drawIndexed)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(&self, index_buffer: &Resource, offset: f64, format: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<(), JsError> {
        self.inner.draw_indexed(&index_buffer.inner, offset_u64(offset)?, index_format(format)?, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexedSubmit)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed_submit(&self, index_buffer: &Resource, offset: f64, format: u32, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<Fence, JsError> {
        let inner = self.inner.draw_indexed_submit(&index_buffer.inner, offset_u64(offset)?, index_format(format)?, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)?;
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

/// A byte offset: a non-negative integer (not saturated through `as`).
fn offset_u64(v: f64) -> Result<u64, JsError> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 9007199254740991.0 {
        Ok(v as u64)
    } else {
        Err(JsError::new("offset must be a non-negative integer"))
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
        self.list()?.dispatch_indirect(&compute.inner, &args.inner, offset_u64(offset)?, push).map_err(js_err)
    }

    pub fn draw(&mut self, r: &Rasterizer, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<(), JsError> {
        self.list()?.draw(&r.inner, vertex_count, instance_count, first_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndirect)]
    pub fn draw_indirect(&mut self, r: &Rasterizer, args: &Resource, offset: f64, draw_count: u32, stride: u32, push: &[u8]) -> Result<(), JsError> {
        let indirect = cs::DrawIndirect::multi(&args.inner, offset_u64(offset)?, draw_count, stride);
        self.list()?.draw_indirect(&r.inner, indirect, push).map_err(js_err)
    }

    pub fn clear(&mut self, r: &Rasterizer, color: &[f32]) -> Result<(), JsError> {
        self.list()?.clear(&r.inner, rgba(color)).map_err(js_err)
    }

    /// Open a render pass on `targets`.
    #[wasm_bindgen(js_name = beginRender)]
    pub fn begin_render(&mut self, targets: &RenderTargets) -> Result<(), JsError> {
        let color: Vec<cs::ColorTarget<'_>> = targets.colors.iter().map(|(view, load, store)| cs::ColorTarget { view, load: *load, store: *store }).collect();
        let depth = targets.depth_target.as_ref().map(|(view, load, store, stencil)| cs::DepthTarget { view, load: *load, store: *store, stencil: *stencil });
        self.list()?.begin_render(&cs::RenderPassDesc { color: &color, depth }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = endRender)]
    pub fn end_render(&mut self) -> Result<(), JsError> {
        self.list()?.end_render().map_err(js_err)
    }

    #[wasm_bindgen(js_name = setViewport)]
    pub fn set_viewport(&mut self, x: f32, y: f32, width: f32, height: f32, min_depth: f32, max_depth: f32) -> Result<(), JsError> {
        self.list()?.set_viewport(cs::Viewport { x, y, width, height, min_depth, max_depth }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = setScissor)]
    pub fn set_scissor(&mut self, x: u32, y: u32, width: u32, height: u32) -> Result<(), JsError> {
        self.list()?.set_scissor(cs::Rect { x, y, width, height }).map_err(js_err)
    }

    #[wasm_bindgen(js_name = setBlendConstant)]
    pub fn set_blend_constant(&mut self, color: &[f32]) -> Result<(), JsError> {
        let color: [f32; 4] = color.try_into().map_err(|_| JsError::new("a blend constant is 4 numbers"))?;
        self.list()?.set_blend_constant(color).map_err(js_err)
    }

    /// `format`: 0 = u16, 1 = u32.
    #[wasm_bindgen(js_name = setIndexBuffer)]
    pub fn set_index_buffer(&mut self, buffer: &Resource, offset: f64, format: u32) -> Result<(), JsError> {
        self.list()?.set_index_buffer(&buffer.inner, offset_u64(offset)?, index_format(format)?).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexed)]
    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(&mut self, r: &Rasterizer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Result<(), JsError> {
        self.list()?.draw_indexed(&r.inner, indices, instances, first_index, base_vertex, first_instance, push).map_err(js_err)
    }

    #[wasm_bindgen(js_name = drawIndexedIndirect)]
    pub fn draw_indexed_indirect(&mut self, r: &Rasterizer, args: &Resource, offset: f64, draw_count: u32, stride: u32, push: &[u8]) -> Result<(), JsError> {
        let indirect = cs::DrawIndirect::multi(&args.inner, offset_u64(offset)?, draw_count, stride);
        self.list()?.draw_indexed_indirect(&r.inner, indirect, push).map_err(js_err)
    }

    /// `region` as in `Resource.copyTo`.
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &[f64]) -> Result<(), JsError> {
        self.list()?.copy(&src.inner, &dst.inner, &copy_region(region)?).map_err(js_err)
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
