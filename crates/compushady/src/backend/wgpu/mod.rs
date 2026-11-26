//! wgpu backend: runs everywhere wgpu does (Vulkan/D3D12/Metal/GL natively, WebGPU in browsers).
//!
//! It consumes SPIR-V that follows compushady's binding model and remaps it with naga to one
//! bind group per class (0: CBV, 1: SRV, 2: UAV, 3: samplers). WebGPU limits apply: no heaps,
//! no sparse resources, no typed (texel) buffers, 256-byte aligned texture row pitch.

use std::any::Any;
use std::borrow::Cow;
use std::sync::{Arc, Mutex, OnceLock};

use wgpu::naga;

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, FenceImpl, HeapImpl, ResourceImpl, ResourceInfo, SamplerImpl};
use crate::copy::ResolvedCopy;
use crate::types::*;
use crate::{Error, Format, Result};

fn block_on<F: std::future::Future>(f: F) -> F::Output {
    pollster::block_on(f)
}

static INSTANCE: OnceLock<wgpu::Instance> = OnceLock::new();

fn instance(options: BackendOptions) -> &'static wgpu::Instance {
    INSTANCE.get_or_init(|| {
        let mut flags = wgpu::InstanceFlags::from_build_config();
        if options.debug {
            flags |= wgpu::InstanceFlags::VALIDATION | wgpu::InstanceFlags::DEBUG;
        }
        let backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY);
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = backends;
        desc.flags |= flags;
        if std::env::var_os("WGPU_DX12_COMPILER").is_none() {
            // wgpu's `Auto` fails device creation when no DXC is on the search path: use the
            // DXC compushady itself uses when it can be located, FXC otherwise.
            desc.backend_options.dx12.shader_compiler = match dxc_path() {
                Some(dxc_path) => wgpu::Dx12Compiler::DynamicDxc { dxc_path },
                None => wgpu::Dx12Compiler::Fxc,
            };
        }
        wgpu::Instance::new(desc)
    })
}

/// The same D3D12 adapter seen through an instance that compiles with FXC.
fn fxc_twin(adapter: &wgpu::Adapter) -> Option<wgpu::Adapter> {
    static FXC: OnceLock<wgpu::Instance> = OnceLock::new();
    let info = adapter.get_info();
    if info.backend != wgpu::Backend::Dx12 {
        return None;
    }
    let instance = FXC.get_or_init(|| {
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
        desc.backends = wgpu::Backends::DX12;
        desc.backend_options.dx12.shader_compiler = wgpu::Dx12Compiler::Fxc;
        wgpu::Instance::new(desc)
    });
    block_on(instance.enumerate_adapters(wgpu::Backends::DX12)).into_iter().find(|a| a.get_info() == info)
}

fn dxc_path() -> Option<String> {
    let name = "dxcompiler.dll";
    let mut candidates = Vec::new();
    for var in ["COMPUSHADY_DXC_PATH", "COMPUSHADY_LIB_DIR"] {
        if let Some(p) = std::env::var_os(var).map(std::path::PathBuf::from) {
            candidates.push(if p.is_dir() { p.join(name) } else { p });
        }
    }
    candidates.into_iter().find(|p| p.is_file()).map(|p| p.to_string_lossy().into_owned())
}

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    let adapters = block_on(instance(options).enumerate_adapters(wgpu::Backends::all()));
    Ok(adapters.into_iter().map(|a| Arc::new(WgpuDevice::new(a)) as Arc<dyn DeviceImpl>).collect())
}

pub(crate) struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::Adapter,
    pub errors: Mutex<Vec<String>>,
}

impl Gpu {
    fn wait(&self) -> Result<()> {
        self.device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })
            .map(|_| ())
            .map_err(|e| Error::Backend(format!("wgpu poll failed: {e}")))
    }

    /// Run `f` inside an error scope; validation errors become `Err`.
    fn checked<R>(&self, f: impl FnOnce() -> R) -> Result<R> {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f();
        match block_on(scope.pop()) {
            Some(e) => Err(Error::Value(e.to_string())),
            None => Ok(r),
        }
    }

    /// Record with `f` and submit without waiting.
    fn submit_async(gpu: &Arc<Gpu>, f: impl FnOnce(&mut wgpu::CommandEncoder)) -> Result<Arc<dyn FenceImpl>> {
        let index = gpu.checked(|| {
            let mut encoder = gpu.device.create_command_encoder(&Default::default());
            f(&mut encoder);
            gpu.queue.submit([encoder.finish()])
        })?;
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = done.clone();
        gpu.queue.on_submitted_work_done(move || flag.store(true, std::sync::atomic::Ordering::Release));
        Ok(Arc::new(WgpuFence { gpu: gpu.clone(), index, done }))
    }
}

/// Completion of a wgpu submission.
struct WgpuFence {
    gpu: Arc<Gpu>,
    index: wgpu::SubmissionIndex,
    done: Arc<std::sync::atomic::AtomicBool>,
}

impl FenceImpl for WgpuFence {
    fn is_done(&self) -> bool {
        if !self.done.load(std::sync::atomic::Ordering::Acquire) {
            // Callbacks run from poll: give them a chance without blocking.
            let _ = self.gpu.device.poll(wgpu::PollType::Poll);
        }
        self.done.load(std::sync::atomic::Ordering::Acquire)
    }
    fn wait(&self) -> Result<()> {
        self.gpu
            .device
            .poll(wgpu::PollType::Wait { submission_index: Some(self.index.clone()), timeout: None })
            .map(|_| ())
            .map_err(|e| Error::Backend(format!("wgpu poll failed: {e}")))
    }
}

pub struct WgpuDevice {
    adapter: wgpu::Adapter,
    info: DeviceInfo,
    gpu: OnceLock<std::result::Result<Arc<Gpu>, String>>,
}

impl WgpuDevice {
    fn new(adapter: wgpu::Adapter) -> Self {
        let a = adapter.get_info();
        let is_discrete = a.device_type == wgpu::DeviceType::DiscreteGpu;
        let info = DeviceInfo {
            name: format!("{} ({:?})", a.name, a.backend),
            vendor_id: a.vendor,
            device_id: a.device,
            is_hardware: a.device_type != wgpu::DeviceType::Cpu,
            is_discrete,
            ..Default::default()
        };
        Self { adapter, info, gpu: OnceLock::new() }
    }

    fn gpu(&self) -> Result<Arc<Gpu>> {
        self.gpu
            .get_or_init(|| {
                let features = self.adapter.features()
                    & (wgpu::Features::IMMEDIATES
                        | wgpu::Features::BGRA8UNORM_STORAGE
                        | wgpu::Features::FLOAT32_FILTERABLE
                        | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
                        | wgpu::Features::SHADER_F16
                        | wgpu::Features::SHADER_INT64
                        | wgpu::Features::INDIRECT_FIRST_INSTANCE);
                let request = |adapter: &wgpu::Adapter| {
                    let desc = wgpu::DeviceDescriptor {
                        label: Some("compushady"),
                        required_features: adapter.features() & features,
                        required_limits: adapter.limits(),
                        ..Default::default()
                    };
                    block_on(adapter.request_device(&desc)).map(|(d, q)| (adapter.clone(), d, q))
                };
                let (adapter, device, queue) = request(&self.adapter)
                    .or_else(|e| match fxc_twin(&self.adapter) {
                        // D3D12 device creation fails with an unusable DXC: retry with FXC.
                        Some(twin) => request(&twin),
                        None => Err(e),
                    })
                    .map_err(|e| format!("unable to create wgpu device: {e}"))?;
                let gpu = Arc::new(Gpu { device, queue, adapter, errors: Mutex::new(Vec::new()) });
                let weak = Arc::downgrade(&gpu);
                gpu.device.on_uncaptured_error(Arc::new(move |e| {
                    if let Some(g) = weak.upgrade() {
                        g.errors.lock().unwrap().push(e.to_string());
                    }
                }));
                Ok(gpu)
            })
            .clone()
            .map_err(Error::Backend)
    }
}

pub fn wgpu_format(f: Format) -> Option<wgpu::TextureFormat> {
    use wgpu::TextureFormat as T;
    Some(match f {
        Format::R32G32B32A32_FLOAT => T::Rgba32Float,
        Format::R32G32B32A32_UINT => T::Rgba32Uint,
        Format::R32G32B32A32_SINT => T::Rgba32Sint,
        Format::R16G16B16A16_FLOAT => T::Rgba16Float,
        Format::R16G16B16A16_UNORM => T::Rgba16Unorm,
        Format::R16G16B16A16_UINT => T::Rgba16Uint,
        Format::R16G16B16A16_SNORM => T::Rgba16Snorm,
        Format::R16G16B16A16_SINT => T::Rgba16Sint,
        Format::R32G32_FLOAT => T::Rg32Float,
        Format::R32G32_UINT => T::Rg32Uint,
        Format::R32G32_SINT => T::Rg32Sint,
        Format::R10G10B10A2_UNORM => T::Rgb10a2Unorm,
        Format::R10G10B10A2_UINT => T::Rgb10a2Uint,
        Format::R8G8B8A8_UNORM => T::Rgba8Unorm,
        Format::R8G8B8A8_UNORM_SRGB => T::Rgba8UnormSrgb,
        Format::R8G8B8A8_UINT => T::Rgba8Uint,
        Format::R8G8B8A8_SNORM => T::Rgba8Snorm,
        Format::R8G8B8A8_SINT => T::Rgba8Sint,
        Format::R16G16_FLOAT => T::Rg16Float,
        Format::R16G16_UNORM => T::Rg16Unorm,
        Format::R16G16_UINT => T::Rg16Uint,
        Format::R16G16_SNORM => T::Rg16Snorm,
        Format::R16G16_SINT => T::Rg16Sint,
        Format::D32_FLOAT => T::Depth32Float,
        Format::R32_FLOAT => T::R32Float,
        Format::R32_UINT => T::R32Uint,
        Format::R32_SINT => T::R32Sint,
        Format::R8G8_UNORM => T::Rg8Unorm,
        Format::R8G8_UINT => T::Rg8Uint,
        Format::R8G8_SNORM => T::Rg8Snorm,
        Format::R8G8_SINT => T::Rg8Sint,
        Format::R16_FLOAT => T::R16Float,
        Format::R16_UNORM => T::R16Unorm,
        Format::R16_UINT => T::R16Uint,
        Format::R16_SNORM => T::R16Snorm,
        Format::R16_SINT => T::R16Sint,
        Format::R8_UNORM => T::R8Unorm,
        Format::R8_UINT => T::R8Uint,
        Format::R8_SNORM => T::R8Snorm,
        Format::R8_SINT => T::R8Sint,
        Format::B8G8R8A8_UNORM => T::Bgra8Unorm,
        Format::B8G8R8A8_UNORM_SRGB => T::Bgra8UnormSrgb,
        _ => return None,
    })
}

fn storage_format(f: naga::StorageFormat) -> Option<wgpu::TextureFormat> {
    use naga::StorageFormat as S;
    use wgpu::TextureFormat as T;
    Some(match f {
        S::R8Unorm => T::R8Unorm,
        S::R8Snorm => T::R8Snorm,
        S::R8Uint => T::R8Uint,
        S::R8Sint => T::R8Sint,
        S::R16Uint => T::R16Uint,
        S::R16Sint => T::R16Sint,
        S::R16Float => T::R16Float,
        S::Rg8Unorm => T::Rg8Unorm,
        S::Rg8Snorm => T::Rg8Snorm,
        S::Rg8Uint => T::Rg8Uint,
        S::Rg8Sint => T::Rg8Sint,
        S::R32Uint => T::R32Uint,
        S::R32Sint => T::R32Sint,
        S::R32Float => T::R32Float,
        S::Rg16Uint => T::Rg16Uint,
        S::Rg16Sint => T::Rg16Sint,
        S::Rg16Float => T::Rg16Float,
        S::Rgba8Unorm => T::Rgba8Unorm,
        S::Rgba8Snorm => T::Rgba8Snorm,
        S::Rgba8Uint => T::Rgba8Uint,
        S::Rgba8Sint => T::Rgba8Sint,
        S::Bgra8Unorm => T::Bgra8Unorm,
        S::Rgb10a2Uint => T::Rgb10a2Uint,
        S::Rgb10a2Unorm => T::Rgb10a2Unorm,
        S::Rg11b10Ufloat => T::Rg11b10Ufloat,
        S::Rg32Uint => T::Rg32Uint,
        S::Rg32Sint => T::Rg32Sint,
        S::Rg32Float => T::Rg32Float,
        S::Rgba16Uint => T::Rgba16Uint,
        S::Rgba16Sint => T::Rgba16Sint,
        S::Rgba16Float => T::Rgba16Float,
        S::Rgba32Uint => T::Rgba32Uint,
        S::Rgba32Sint => T::Rgba32Sint,
        S::Rgba32Float => T::Rgba32Float,
        S::R16Unorm => T::R16Unorm,
        S::R16Snorm => T::R16Snorm,
        S::Rg16Unorm => T::Rg16Unorm,
        S::Rg16Snorm => T::Rg16Snorm,
        S::Rgba16Unorm => T::Rgba16Unorm,
        S::Rgba16Snorm => T::Rgba16Snorm,
        _ => return None,
    })
}

const ROW_ALIGN: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

enum Kind {
    Buffer { buffer: wgpu::Buffer, alloc: u64, shadow: Option<Mutex<Vec<u8>>> },
    Texture { texture: wgpu::Texture, view: wgpu::TextureView, format: wgpu::TextureFormat },
}

pub struct WgpuResource {
    gpu: Arc<Gpu>,
    kind: Kind,
    info: ResourceInfo,
}

impl WgpuResource {
    fn new_buffer(gpu: Arc<Gpu>, desc: &BufferDesc) -> Result<Self> {
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on wgpu".into()));
        }
        let alloc = desc.size.next_multiple_of(wgpu::COPY_BUFFER_ALIGNMENT);
        let usage = match desc.heap_type {
            HeapType::Readback => wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            _ => {
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::UNIFORM
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::INDIRECT
            }
        };
        let buffer = gpu
            .checked(|| gpu.device.create_buffer(&wgpu::BufferDescriptor { label: None, size: alloc, usage, mapped_at_creation: false }))
            .map_err(|e| Error::Buffer(e.to_string()))?;
        let shadow = (desc.heap_type == HeapType::Upload).then(|| Mutex::new(vec![0u8; alloc as usize]));
        Ok(Self {
            gpu,
            kind: Kind::Buffer { buffer, alloc, shadow },
            info: ResourceInfo { texture: None, buffer: Some(*desc), size: desc.size, heap_size: alloc, row_pitch: 0, heap_type: desc.heap_type },
        })
    }

    fn new_texture(gpu: Arc<Gpu>, desc: &TextureDesc) -> Result<Self> {
        let err = |m: String| match desc.dimension {
            TextureDimension::D1 => Error::Texture1D(m),
            TextureDimension::D2 => Error::Texture2D(m),
            TextureDimension::D3 => Error::Texture3D(m),
        };
        if desc.sparse {
            return Err(Error::Unsupported("sparse resources on wgpu".into()));
        }
        if desc.dimension == TextureDimension::D1 && desc.slices > 1 {
            return Err(Error::Unsupported("Texture1D arrays on wgpu/WebGPU".into()));
        }
        let format = wgpu_format(desc.format).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let allowed = gpu.adapter.get_texture_format_features(format).allowed_usages;
        let mut usage = wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING;
        if allowed.contains(wgpu::TextureUsages::STORAGE_BINDING) {
            usage |= wgpu::TextureUsages::STORAGE_BINDING;
        }
        let (dimension, view_dimension, layers) = match desc.dimension {
            TextureDimension::D1 => (wgpu::TextureDimension::D1, wgpu::TextureViewDimension::D1, 1),
            TextureDimension::D2 => (
                wgpu::TextureDimension::D2,
                if desc.slices > 1 { wgpu::TextureViewDimension::D2Array } else { wgpu::TextureViewDimension::D2 },
                desc.slices,
            ),
            TextureDimension::D3 => (wgpu::TextureDimension::D3, wgpu::TextureViewDimension::D3, desc.depth),
        };
        let texture = gpu
            .checked(|| {
                gpu.device.create_texture(&wgpu::TextureDescriptor {
                    label: None,
                    size: wgpu::Extent3d { width: desc.width, height: desc.height, depth_or_array_layers: layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension,
                    format,
                    usage,
                    view_formats: &[],
                })
            })
            .map_err(|e| err(e.to_string()))?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor { dimension: Some(view_dimension), ..Default::default() });
        let row_pitch = (desc.width * desc.format.pixel_size().unwrap()).next_multiple_of(ROW_ALIGN);
        let size = match desc.dimension {
            TextureDimension::D1 => row_pitch as u64,
            TextureDimension::D2 => row_pitch as u64 * desc.height as u64,
            TextureDimension::D3 => row_pitch as u64 * desc.height as u64 * desc.depth as u64,
        };
        Ok(Self {
            gpu,
            kind: Kind::Texture { texture, view, format },
            info: ResourceInfo { texture: Some(*desc), buffer: None, size, heap_size: size, row_pitch, heap_type: HeapType::Default },
        })
    }

    fn texel_copy(&self, slice: u32) -> wgpu::TexelCopyTextureInfo<'_> {
        let Kind::Texture { texture, .. } = &self.kind else { unreachable!() };
        let z = if self.info.texture.is_some_and(|t| t.dimension == TextureDimension::D2) { slice } else { 0 };
        wgpu::TexelCopyTextureInfo { texture, mip_level: 0, origin: wgpu::Origin3d { x: 0, y: 0, z }, aspect: wgpu::TextureAspect::All }
    }

    fn extent(&self) -> wgpu::Extent3d {
        let t = self.info.texture.unwrap();
        wgpu::Extent3d { width: t.width, height: t.height, depth_or_array_layers: if t.dimension == TextureDimension::D3 { t.depth } else { 1 } }
    }
}

impl ResourceImpl for WgpuResource {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        let Kind::Buffer { buffer, shadow: Some(shadow), .. } = &self.kind else {
            return Err(Error::Unsupported("writing to HEAP_READBACK buffers on wgpu".into()));
        };
        let mut shadow = shadow.lock().unwrap();
        let start = offset as usize;
        shadow[start..start + data.len()].copy_from_slice(data);
        // queue.write_buffer needs 4-byte aligned ranges: flush the enclosing aligned span.
        let a = start & !3;
        let b = (start + data.len()).next_multiple_of(4).min(shadow.len());
        self.gpu.checked(|| self.gpu.queue.write_buffer(buffer, a as u64, &shadow[a..b]))?;
        self.gpu.queue.submit([]);
        self.gpu.wait()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        match &self.kind {
            Kind::Buffer { buffer, alloc, shadow: None } => {
                let a = offset & !(wgpu::MAP_ALIGNMENT - 1);
                let b = (offset + out.len() as u64).next_multiple_of(4).min(*alloc).max(a + 4);
                let (tx, rx) = std::sync::mpsc::channel();
                buffer.map_async(wgpu::MapMode::Read, a..b, move |r| {
                    let _ = tx.send(r);
                });
                self.gpu.wait()?;
                rx.recv()
                    .map_err(|_| Error::Backend("map callback dropped".into()))?
                    .map_err(|e| Error::Backend(format!("unable to map buffer: {e}")))?;
                {
                    let view = buffer.get_mapped_range(a..b).map_err(|e| Error::Backend(format!("{e:?}")))?;
                    let s = (offset - a) as usize;
                    out.copy_from_slice(&view[s..s + out.len()]);
                }
                buffer.unmap();
                Ok(())
            }
            Kind::Buffer { shadow: Some(shadow), .. } => {
                let shadow = shadow.lock().unwrap();
                out.copy_from_slice(&shadow[offset as usize..offset as usize + out.len()]);
                Ok(())
            }
            Kind::Texture { .. } => Err(Error::Value("textures are not CPU visible".into())),
        }
    }

    fn copy_to(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<()> {
        self.copy_to_submit(dst, copy)?.wait()
    }

    fn copy_to_submit(&self, dst: &dyn ResourceImpl, copy: &ResolvedCopy) -> Result<Arc<dyn FenceImpl>> {
        let dst = dst.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Resource object".into()))?;
        let copy = *copy;
        Gpu::submit_async(&self.gpu, |enc| match (copy, &self.kind, &dst.kind) {
            (ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset }, Kind::Buffer { buffer: s, alloc: sa, .. }, Kind::Buffer { buffer: t, alloc: ta, .. }) => {
                // WebGPU copies 4-byte multiples; round up when both allocations allow it.
                let mut size = size;
                if size % 4 != 0 && src_offset + size.next_multiple_of(4) <= *sa && dst_offset + size.next_multiple_of(4) <= *ta {
                    size = size.next_multiple_of(4);
                }
                enc.copy_buffer_to_buffer(s, src_offset, t, dst_offset, size);
            }
            (ResolvedCopy::BufferToTexture { src_offset, dst_slice }, Kind::Buffer { buffer, .. }, Kind::Texture { .. }) => {
                let t = dst.info.texture.unwrap();
                enc.copy_buffer_to_texture(
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout { offset: src_offset, bytes_per_row: Some(dst.info.row_pitch), rows_per_image: Some(t.height) },
                    },
                    dst.texel_copy(dst_slice),
                    dst.extent(),
                );
            }
            (ResolvedCopy::TextureToBuffer { dst_offset, src_slice }, Kind::Texture { .. }, Kind::Buffer { buffer, .. }) => {
                let t = self.info.texture.unwrap();
                enc.copy_texture_to_buffer(
                    self.texel_copy(src_slice),
                    wgpu::TexelCopyBufferInfo {
                        buffer,
                        layout: wgpu::TexelCopyBufferLayout { offset: dst_offset, bytes_per_row: Some(self.info.row_pitch), rows_per_image: Some(t.height) },
                    },
                    self.extent(),
                );
            }
            (ResolvedCopy::TextureToTexture { src, dst: to, extent, src_slice, dst_slice }, Kind::Texture { texture: s, .. }, Kind::Texture { texture: t, .. }) => {
                let is2d = |r: &WgpuResource| r.info.texture.is_some_and(|t| t.dimension == TextureDimension::D2);
                enc.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: s,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: src[0], y: src[1], z: if is2d(self) { src_slice } else { src[2] } },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: t,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x: to[0], y: to[1], z: if is2d(dst) { dst_slice } else { to[2] } },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d { width: extent[0], height: extent[1], depth_or_array_layers: extent[2] },
                );
            }
            _ => unreachable!("resolve_copy guarantees matching kinds"),
        })
    }
}

pub struct WgpuSampler {
    sampler: wgpu::Sampler,
    filtering: bool,
}

impl SamplerImpl for WgpuSampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Map compushady's SPIR-V binding (set 0, base + index) to (group, binding).
fn split_binding(binding: u32) -> (BindingClass, u32) {
    match binding {
        b if b >= 3072 => (BindingClass::Sampler, b - 3072),
        b if b >= 2048 => (BindingClass::Uav, b - 2048),
        b if b >= 1024 => (BindingClass::Srv, b - 1024),
        b => (BindingClass::Cbv, b),
    }
}

fn group_of(class: BindingClass) -> usize {
    match class {
        BindingClass::Cbv => 0,
        BindingClass::Srv => 1,
        BindingClass::Uav => 2,
        BindingClass::Sampler => 3,
    }
}

struct Slot {
    class: BindingClass,
    index: u32,
    ty: wgpu::BindingType,
}

pub struct WgpuCompute {
    gpu: Arc<Gpu>,
    pipeline: wgpu::ComputePipeline,
    layouts: Vec<wgpu::BindGroupLayout>,
    slots: Vec<Vec<Slot>>,
    resources: Mutex<[Vec<Option<Arc<dyn ResourceImpl>>>; 3]>,
    samplers: Vec<Arc<dyn SamplerImpl>>,
    groups: Mutex<Option<Vec<wgpu::BindGroup>>>,
}

fn reflect(module: &naga::Module, var: &naga::GlobalVariable, class: BindingClass, resource: Option<&WgpuResource>, sampler_filtering: bool) -> Result<wgpu::BindingType> {
    use naga::{AddressSpace, ImageClass, ImageDimension, ScalarKind, StorageAccess, TypeInner};
    let view_dim = |dim: ImageDimension, arrayed: bool| match (dim, arrayed) {
        (ImageDimension::D1, _) => wgpu::TextureViewDimension::D1,
        (ImageDimension::D2, false) => wgpu::TextureViewDimension::D2,
        (ImageDimension::D2, true) => wgpu::TextureViewDimension::D2Array,
        (ImageDimension::D3, _) => wgpu::TextureViewDimension::D3,
        (ImageDimension::Cube, false) => wgpu::TextureViewDimension::Cube,
        (ImageDimension::Cube, true) => wgpu::TextureViewDimension::CubeArray,
    };
    Ok(match (var.space, &module.types[var.ty].inner) {
        (AddressSpace::Uniform, _) => wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        (AddressSpace::Storage { access }, _) => wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: !access.contains(StorageAccess::STORE) },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        (_, TypeInner::Sampler { comparison: true }) => wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
        (_, TypeInner::Sampler { .. }) => {
            wgpu::BindingType::Sampler(if sampler_filtering { wgpu::SamplerBindingType::Filtering } else { wgpu::SamplerBindingType::NonFiltering })
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Storage { format, access } }) => {
            let format = storage_format(*format).ok_or_else(|| Error::Unsupported(format!("storage format {format:?} on wgpu")))?;
            let access = match (access.contains(StorageAccess::LOAD), access.contains(StorageAccess::STORE)) {
                (true, true) => wgpu::StorageTextureAccess::ReadWrite,
                (true, false) => wgpu::StorageTextureAccess::ReadOnly,
                _ => wgpu::StorageTextureAccess::WriteOnly,
            };
            wgpu::BindingType::StorageTexture { access, format, view_dimension: view_dim(*dim, *arrayed) }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Sampled { kind, multi } }) => {
            let filterable = resource
                .and_then(|r| match &r.kind {
                    Kind::Texture { format, .. } => Some(r.gpu.adapter.get_texture_format_features(*format).flags.contains(wgpu::TextureFormatFeatureFlags::FILTERABLE)),
                    _ => None,
                })
                .unwrap_or(true);
            let sample_type = match kind {
                ScalarKind::Sint => wgpu::TextureSampleType::Sint,
                ScalarKind::Uint => wgpu::TextureSampleType::Uint,
                _ => wgpu::TextureSampleType::Float { filterable },
            };
            wgpu::BindingType::Texture { sample_type, view_dimension: view_dim(*dim, *arrayed), multisampled: *multi }
        }
        (_, TypeInner::Image { dim, arrayed, class: ImageClass::Depth { multi } }) => {
            wgpu::BindingType::Texture { sample_type: wgpu::TextureSampleType::Depth, view_dimension: view_dim(*dim, *arrayed), multisampled: *multi }
        }
        _ => return Err(Error::Unsupported(format!("resource type of {:?} ({class:?}) on wgpu", var.name))),
    })
}

/// naga cannot read storage images declared with an Unknown format (what DXC emits with
/// `-fspv-use-unknown-image-format`): give them a placeholder of the right scalar kind
/// (Rgba32f/ui/i); `adopt_storage_format` then retypes them after the bound texture.
fn known_image_formats(code: &[u8]) -> Vec<u8> {
    let mut words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return code.to_vec();
    }
    // OpTypeInt (21): id -> signed; OpTypeFloat (22): id
    let mut ints = std::collections::HashMap::new();
    let mut floats = std::collections::HashSet::new();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if len == 0 || offset + len > words.len() {
            return code.to_vec();
        }
        match op {
            21 if len >= 4 => {
                ints.insert(words[offset + 1], words[offset + 3] != 0);
            }
            22 if len >= 3 => {
                floats.insert(words[offset + 1]);
            }
            // OpTypeImage: result, sampled type, dim, depth, arrayed, ms, sampled, format
            25 if len >= 9 && words[offset + 7] == 2 && words[offset + 8] == 0 => {
                let sampled_type = words[offset + 2];
                words[offset + 8] = match ints.get(&sampled_type) {
                    Some(true) => 21,  // Rgba32i
                    Some(false) => 30, // Rgba32ui
                    None if floats.contains(&sampled_type) => 1, // Rgba32f
                    None => 0,
                };
            }
            _ => {}
        }
        offset += len;
    }
    // Drop OpCapability StorageImageReadWithoutFormat (55) / WriteWithoutFormat (56): no longer used.
    let mut out = Vec::with_capacity(words.len() * 4);
    out.extend(words[..5].iter().flat_map(|w| w.to_le_bytes()));
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if !(op == 17 && len == 2 && matches!(words[offset + 1], 55 | 56)) {
            out.extend(words[offset..offset + len].iter().flat_map(|w| w.to_le_bytes()));
        }
        offset += len;
    }
    out
}

fn naga_storage_format(f: wgpu::TextureFormat) -> Option<naga::StorageFormat> {
    use naga::StorageFormat as S;
    use wgpu::TextureFormat as T;
    Some(match f {
        T::R8Unorm => S::R8Unorm,
        T::R8Snorm => S::R8Snorm,
        T::R8Uint => S::R8Uint,
        T::R8Sint => S::R8Sint,
        T::R16Uint => S::R16Uint,
        T::R16Sint => S::R16Sint,
        T::R16Float => S::R16Float,
        T::R16Unorm => S::R16Unorm,
        T::R16Snorm => S::R16Snorm,
        T::Rg8Unorm => S::Rg8Unorm,
        T::Rg8Snorm => S::Rg8Snorm,
        T::Rg8Uint => S::Rg8Uint,
        T::Rg8Sint => S::Rg8Sint,
        T::R32Uint => S::R32Uint,
        T::R32Sint => S::R32Sint,
        T::R32Float => S::R32Float,
        T::Rg16Uint => S::Rg16Uint,
        T::Rg16Sint => S::Rg16Sint,
        T::Rg16Float => S::Rg16Float,
        T::Rg16Unorm => S::Rg16Unorm,
        T::Rg16Snorm => S::Rg16Snorm,
        T::Rgba8Unorm => S::Rgba8Unorm,
        T::Rgba8Snorm => S::Rgba8Snorm,
        T::Rgba8Uint => S::Rgba8Uint,
        T::Rgba8Sint => S::Rgba8Sint,
        T::Bgra8Unorm => S::Bgra8Unorm,
        T::Rgb10a2Uint => S::Rgb10a2Uint,
        T::Rgb10a2Unorm => S::Rgb10a2Unorm,
        T::Rg32Uint => S::Rg32Uint,
        T::Rg32Sint => S::Rg32Sint,
        T::Rg32Float => S::Rg32Float,
        T::Rgba16Uint => S::Rgba16Uint,
        T::Rgba16Sint => S::Rgba16Sint,
        T::Rgba16Float => S::Rgba16Float,
        T::Rgba16Unorm => S::Rgba16Unorm,
        T::Rgba16Snorm => S::Rgba16Snorm,
        T::Rgba32Uint => S::Rgba32Uint,
        T::Rgba32Sint => S::Rgba32Sint,
        T::Rgba32Float => S::Rgba32Float,
        _ => return None,
    })
}

/// HLSL `RWTexture2D<float4>` compiles to SPIR-V with an unknown image format, which naga turns
/// into a guess. D3D12/Vulkan accept any compatible format, WebGPU wants an exact match: retype
/// the storage image after the texture actually bound (same scalar kind only).
fn adopt_storage_format(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>, resource: &WgpuResource) {
    let Kind::Texture { format, .. } = &resource.kind else { return };
    let Some(wanted) = naga_storage_format(*format) else { return };
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format: current, access } } = module.types[ty].inner else { return };
    let kind = |f: naga::StorageFormat| {
        let name = format!("{f:?}");
        if name.ends_with("Uint") { 1 } else if name.ends_with("Sint") { 2 } else { 0 }
    };
    if current == wanted || kind(current) != kind(wanted) {
        return;
    }
    let mut new_ty = module.types[ty].clone();
    new_ty.inner = naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format: wanted, access } };
    let span = module.types.get_span(ty);
    let new_handle = module.types.insert(new_ty, span);
    module.global_variables.get_mut(handle).ty = new_handle;
}

impl WgpuCompute {
    fn new(gpu: Arc<Gpu>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        if desc.bindless > 0 {
            return Err(Error::Unsupported("bindless pipelines on wgpu".into()));
        }
        let mut module = match shader.binary_type {
            ShaderBinaryType::Spirv => std::panic::catch_unwind(|| naga::front::spv::parse_u8_slice(&known_image_formats(&shader.code), &naga::front::spv::Options::default()))
                .map_err(|_| Error::Unsupported("SPIR-V construct not understood by naga (wgpu backend)".into()))?
                .map_err(|e| Error::Value(format!("unable to parse SPIR-V for wgpu: {e}")))?,
            ShaderBinaryType::Wgsl => {
                let text = std::str::from_utf8(&shader.code).map_err(|_| Error::Value("WGSL must be UTF-8".into()))?;
                naga::front::wgsl::parse_str(text).map_err(|e| Error::Value(e.emit_to_string(text)))?
            }
            other => return Err(Error::Value(format!("the wgpu backend expects SPIR-V or WGSL shaders, got {other:?}"))),
        };
        let as_wgpu = |r: &Arc<dyn ResourceImpl>| -> Result<Arc<dyn ResourceImpl>> {
            r.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Resource object".into()))?;
            Ok(r.clone())
        };
        let resources: [Vec<Option<Arc<dyn ResourceImpl>>>; 3] = [
            desc.cbv.iter().map(|r| as_wgpu(r).map(Some)).collect::<Result<_>>()?,
            desc.srv.iter().map(|r| as_wgpu(r).map(Some)).collect::<Result<_>>()?,
            desc.uav.iter().map(|r| as_wgpu(r).map(Some)).collect::<Result<_>>()?,
        ];
        let sampler_filtering = desc.samplers.iter().any(|s| s.as_any().downcast_ref::<WgpuSampler>().is_some_and(|s| s.filtering));

        let mut slots: Vec<Vec<Slot>> = (0..4).map(|_| Vec::new()).collect();
        let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
        for h in handles {
            let var = &module.global_variables[h];
            let Some(binding) = var.binding.clone() else { continue };
            let (class, index) = split_binding(binding.binding);
            let resource = match class {
                BindingClass::Sampler => None,
                c => resources[group_of(c)].get(index as usize).and_then(|r| r.as_ref()).and_then(|r| r.as_any().downcast_ref::<WgpuResource>()),
            };
            if let Some(r) = resource {
                adopt_storage_format(&mut module, h, r);
            }
            let var = &module.global_variables[h];
            let ty = reflect(&module, var, class, resource, sampler_filtering)?;
            module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
            slots[group_of(class)].push(Slot { class, index, ty });
        }

        let entry = shader.entry_point.clone();
        let gpu2 = gpu.clone();
        let (pipeline, layouts) = gpu.checked(move || {
            let layouts: Vec<wgpu::BindGroupLayout> = slots
                .iter()
                .map(|s| {
                    let entries: Vec<_> = s
                        .iter()
                        .map(|slot| wgpu::BindGroupLayoutEntry { binding: slot.index, visibility: wgpu::ShaderStages::COMPUTE, ty: slot.ty, count: None })
                        .collect();
                    gpu2.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries })
                })
                .collect();
            let refs: Vec<Option<&wgpu::BindGroupLayout>> = layouts.iter().map(Some).collect();
            let layout = gpu2.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &refs,
                immediate_size: desc.push_size,
            });
            let sm = gpu2.device.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Naga(Cow::Owned(module)) });
            let pipeline = gpu2.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: Some(&layout),
                module: &sm,
                entry_point: entry.as_deref(),
                compilation_options: Default::default(),
                cache: None,
            });
            (pipeline, (layouts, slots))
        })?;
        let (layouts, slots) = layouts;
        Ok(Self {
            gpu,
            pipeline,
            layouts,
            slots,
            resources: Mutex::new(resources),
            samplers: desc.samplers.to_vec(),
            groups: Mutex::new(None),
        })
    }

    fn bind_groups(&self) -> Result<Vec<wgpu::BindGroup>> {
        let mut cached = self.groups.lock().unwrap();
        if let Some(g) = cached.as_ref() {
            return Ok(g.clone());
        }
        let resources = self.resources.lock().unwrap();
        let mut groups = Vec::new();
        for (g, slots) in self.slots.iter().enumerate() {
            let mut entries = Vec::new();
            for slot in slots {
                let resource = match slot.class {
                    BindingClass::Sampler => {
                        let s = self
                            .samplers
                            .get(slot.index as usize)
                            .ok_or_else(|| Error::Value(format!("shader expects sampler {} but it was not supplied", slot.index)))?;
                        let s = s.as_any().downcast_ref::<WgpuSampler>().unwrap();
                        wgpu::BindingResource::Sampler(&s.sampler)
                    }
                    class => {
                        let r = resources[group_of(class)]
                            .get(slot.index as usize)
                            .and_then(|r| r.as_ref())
                            .ok_or_else(|| Error::Value(format!("shader expects {class:?} {} but it was not supplied", slot.index)))?;
                        let r = r.as_any().downcast_ref::<WgpuResource>().unwrap();
                        match &r.kind {
                            Kind::Buffer { buffer, .. } => buffer.as_entire_binding(),
                            Kind::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
                        }
                    }
                };
                entries.push(wgpu::BindGroupEntry { binding: slot.index, resource });
            }
            let group = self.gpu.checked(|| self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.layouts[g], entries: &entries }))?;
            groups.push(group);
        }
        *cached = Some(groups.clone());
        Ok(groups)
    }

    fn run(&self, push: &[u8], f: impl FnOnce(&mut wgpu::ComputePass<'_>)) -> Result<Arc<dyn FenceImpl>> {
        let groups = self.bind_groups()?;
        Gpu::submit_async(&self.gpu, |enc| {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            for (i, g) in groups.iter().enumerate() {
                pass.set_bind_group(i as u32, g, &[]);
            }
            if !push.is_empty() {
                pass.set_immediates(0, push);
            }
            f(&mut pass);
        })
    }
}

impl ComputeImpl for WgpuCompute {
    fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.dispatch_submit(x, y, z, push)?.wait()
    }

    fn dispatch_indirect(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        self.dispatch_indirect_submit(args, offset, push)?.wait()
    }

    fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        self.run(push, |p| p.dispatch_workgroups(x, y, z))
    }

    fn dispatch_indirect_submit(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        let r = args.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Resource object".into()))?;
        let Kind::Buffer { buffer, .. } = &r.kind else { return Err(Error::Value("indirect arguments must be a Buffer".into())) };
        self.run(push, |p| p.dispatch_workgroups_indirect(buffer, offset))
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if class == BindingClass::Sampler {
            return Err(Error::Value("samplers cannot be rebound".into()));
        }
        resource.as_any().downcast_ref::<WgpuResource>().ok_or_else(|| Error::Value("Expected a wgpu Resource object".into()))?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[group_of(class)];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        *self.groups.lock().unwrap() = None;
        Ok(())
    }
}

impl DeviceImpl for WgpuDevice {
    fn backend(&self) -> BackendKind {
        BackendKind::Wgpu
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            push_constants: self.adapter.features().contains(wgpu::Features::IMMEDIATES),
            texture1d: true,
            ..Default::default()
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, _heap_type: HeapType, _size: u64) -> Result<Arc<dyn HeapImpl>> {
        Err(Error::Unsupported("heaps on wgpu".into()))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on wgpu".into()));
        }
        Ok(Arc::new(WgpuResource::new_buffer(self.gpu()?, desc)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        if heap.is_some() {
            return Err(Error::Unsupported("heaps on wgpu".into()));
        }
        Ok(Arc::new(WgpuResource::new_texture(self.gpu()?, desc)?))
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        let gpu = self.gpu()?;
        let address = |m| match m {
            AddressMode::Wrap => wgpu::AddressMode::Repeat,
            AddressMode::Mirror => wgpu::AddressMode::MirrorRepeat,
            AddressMode::Clamp => wgpu::AddressMode::ClampToEdge,
        };
        let filter = |f| match f {
            Filter::Point => wgpu::FilterMode::Nearest,
            Filter::Linear => wgpu::FilterMode::Linear,
        };
        let sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            address_mode_u: address(desc.address_mode_u),
            address_mode_v: address(desc.address_mode_v),
            address_mode_w: address(desc.address_mode_w),
            mag_filter: filter(desc.filter_mag),
            min_filter: filter(desc.filter_min),
            ..Default::default()
        });
        Ok(Arc::new(WgpuSampler { sampler, filtering: desc.filter_min == Filter::Linear || desc.filter_mag == Filter::Linear }))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(WgpuCompute::new(self.gpu()?, shader, desc)?))
    }
    fn debug_messages(&self) -> Vec<String> {
        self.gpu().map(|g| std::mem::take(&mut *g.errors.lock().unwrap())).unwrap_or_default()
    }
}
