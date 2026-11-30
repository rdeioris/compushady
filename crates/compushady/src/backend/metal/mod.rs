//! Metal backend (objc2-metal). Port of the legacy `metal.m`.
//!
//! Binding model (as the legacy backend, and as `compushady::shaders` lays out the MSL it
//! generates): CBVs, then SRVs, then UAVs take sequential Metal *buffer* indices when they are
//! buffers and sequential *texture* indices when they are textures (typed buffers are texture
//! buffers); samplers take sequential sampler indices; push constants are `setBytes` at the
//! buffer index after the last buffer. In bindless mode slot `i` of every class is bound at
//! Metal index `i` (when it fits the argument table), and shaders using `ResourceDescriptorHeap`
//! read every slot through a tier 2 argument buffer (see `bindless`). GPU work is recorded in
//! command lists (see `command_list`): one command buffer per list, committed at submit.

mod bindless;
mod command_list;
mod compute;
mod rasterizer;
mod raytracing;
mod resource;
mod swapchain;

pub use swapchain::create_metal_layer;

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, HeapImpl, ResourceImpl, SamplerImpl, SwapchainImpl};
use crate::types::*;
use crate::{CompareOp, Error, Format, Result};

pub(crate) type MtlDevice = ProtocolObject<dyn MTLDevice>;

pub(crate) fn mtl_format(f: Format) -> Option<MTLPixelFormat> {
    use MTLPixelFormat as P;
    Some(match f {
        Format::R32G32B32A32_FLOAT => P::RGBA32Float,
        Format::R32G32B32A32_UINT => P::RGBA32Uint,
        Format::R32G32B32A32_SINT => P::RGBA32Sint,
        Format::R16G16B16A16_FLOAT => P::RGBA16Float,
        Format::R16G16B16A16_UNORM => P::RGBA16Unorm,
        Format::R16G16B16A16_UINT => P::RGBA16Uint,
        Format::R16G16B16A16_SNORM => P::RGBA16Snorm,
        Format::R16G16B16A16_SINT => P::RGBA16Sint,
        Format::R32G32_FLOAT => P::RG32Float,
        Format::R32G32_UINT => P::RG32Uint,
        Format::R32G32_SINT => P::RG32Sint,
        Format::R10G10B10A2_UNORM => P::RGB10A2Unorm,
        Format::R10G10B10A2_UINT => P::RGB10A2Uint,
        Format::R8G8B8A8_UNORM => P::RGBA8Unorm,
        Format::R8G8B8A8_UNORM_SRGB => P::RGBA8Unorm_sRGB,
        Format::R8G8B8A8_UINT => P::RGBA8Uint,
        Format::R8G8B8A8_SNORM => P::RGBA8Snorm,
        Format::R8G8B8A8_SINT => P::RGBA8Sint,
        Format::R16G16_FLOAT => P::RG16Float,
        Format::R16G16_UNORM => P::RG16Unorm,
        Format::R16G16_UINT => P::RG16Uint,
        Format::R16G16_SNORM => P::RG16Snorm,
        Format::R16G16_SINT => P::RG16Sint,
        Format::D32_FLOAT => P::Depth32Float,
        Format::R32_FLOAT => P::R32Float,
        Format::R32_UINT => P::R32Uint,
        Format::R32_SINT => P::R32Sint,
        Format::R8G8_UNORM => P::RG8Unorm,
        Format::R8G8_UINT => P::RG8Uint,
        Format::R8G8_SNORM => P::RG8Snorm,
        Format::R8G8_SINT => P::RG8Sint,
        Format::R16_FLOAT => P::R16Float,
        Format::R16_UNORM => P::R16Unorm,
        Format::R16_UINT => P::R16Uint,
        Format::R16_SNORM => P::R16Snorm,
        Format::R16_SINT => P::R16Sint,
        Format::R8_UNORM => P::R8Unorm,
        Format::R8_UINT => P::R8Uint,
        Format::R8_SNORM => P::R8Snorm,
        Format::R8_SINT => P::R8Sint,
        Format::B8G8R8A8_UNORM => P::BGRA8Unorm,
        Format::B8G8R8A8_UNORM_SRGB => P::BGRA8Unorm_sRGB,
        _ => return None,
    })
}

pub(crate) fn storage_options(heap_type: HeapType) -> MTLResourceOptions {
    match heap_type {
        HeapType::Default => MTLResourceOptions::StorageModePrivate,
        HeapType::Upload | HeapType::Readback => MTLResourceOptions::StorageModeShared,
    }
}

pub fn discover(_options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    let mut devices: Vec<Arc<dyn DeviceImpl>> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        let all = MTLCopyAllDevices();
        for d in all.iter() {
            devices.push(Arc::new(MetalDevice::new(d)));
        }
    }
    if devices.is_empty() {
        if let Some(d) = MTLCreateSystemDefaultDevice() {
            devices.push(Arc::new(MetalDevice::new(d)));
        }
    }
    Ok(devices)
}

pub(crate) struct Gpu {
    pub device: Retained<MtlDevice>,
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Serializes commits (command buffers run in commit order).
    pub lock: Mutex<()>,
    /// Orders the encoders that touch resources placed in heaps (untracked by Metal), across
    /// every command list of the device (see `command_list`).
    pub fence: Retained<ProtocolObject<dyn MTLFence>>,
    /// Depth-stencil states shared by the pipelines, by depth compare and write (`Always`,
    /// no write without a depth target).
    depth_states: Mutex<HashMap<(CompareOp, bool), Retained<ProtocolObject<dyn MTLDepthStencilState>>>>,
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

impl Gpu {
    /// The depth-stencil state of a depth compare and write (created once per device).
    pub fn depth_state(&self, compare: CompareOp, write: bool) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
        let mut states = self.depth_states.lock().unwrap();
        if let Some(s) = states.get(&(compare, write)) {
            return Ok(s.clone());
        }
        let dd = MTLDepthStencilDescriptor::new();
        dd.setDepthCompareFunction(match compare {
            CompareOp::Never => MTLCompareFunction::Never,
            CompareOp::Less => MTLCompareFunction::Less,
            CompareOp::Equal => MTLCompareFunction::Equal,
            CompareOp::LessEqual => MTLCompareFunction::LessEqual,
            CompareOp::Greater => MTLCompareFunction::Greater,
            CompareOp::NotEqual => MTLCompareFunction::NotEqual,
            CompareOp::GreaterEqual => MTLCompareFunction::GreaterEqual,
            CompareOp::Always => MTLCompareFunction::Always,
        });
        dd.setDepthWriteEnabled(write);
        let state = self.device.newDepthStencilStateWithDescriptor(&dd).ok_or_else(|| Error::Backend("unable to create the Metal depth state".into()))?;
        states.insert((compare, write), state.clone());
        Ok(state)
    }

    /// A command buffer, recorded by `f`, committed and waited for: work outside command lists
    /// (presenting, the empty build of a new TLAS).
    pub fn submit(&self, f: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>) -> Result<()> {
        use super::FenceImpl;
        let cb = self.queue.commandBuffer().ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))?;
        f(&cb)?;
        {
            let _guard = self.lock.lock().unwrap();
            cb.commit();
        }
        MetalFence { cb }.wait()
    }
}

/// Completion of a committed Metal command buffer.
pub(crate) struct MetalFence {
    pub(crate) cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
}

unsafe impl Send for MetalFence {}
unsafe impl Sync for MetalFence {}

impl super::FenceImpl for MetalFence {
    fn is_done(&self) -> bool {
        matches!(self.cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }
    fn wait(&self) -> Result<()> {
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() {
            return Err(Error::Backend(format!("Metal command buffer failed: {}", e.localizedDescription())));
        }
        Ok(())
    }
}

pub struct MetalDevice {
    gpu: Arc<Gpu>,
    info: DeviceInfo,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    fn new(device: Retained<MtlDevice>) -> Self {
        let unified = device.hasUnifiedMemory();
        let working_set = device.recommendedMaxWorkingSetSize();
        #[cfg(target_os = "macos")]
        let (low_power, removable) = (device.isLowPower(), device.isRemovable());
        #[cfg(not(target_os = "macos"))]
        let (low_power, removable) = (false, false);
        let info = DeviceInfo {
            name: device.name().to_string(),
            dedicated_video_memory: if unified { 0 } else { working_set },
            dedicated_system_memory: 0,
            shared_system_memory: if unified { working_set } else { 0 },
            vendor_id: 0x106b,
            device_id: device.registryID() as u32,
            is_hardware: true,
            // Apple silicon is integrated but compushady always preferred it: report what Metal says.
            is_discrete: !unified && !low_power || removable,
        };
        let queue = device.newCommandQueue().expect("Metal command queue");
        let fence = device.newFence().expect("Metal fence");
        Self { gpu: Arc::new(Gpu { device, queue, lock: Mutex::new(()), fence, depth_states: Mutex::new(HashMap::new()) }), info }
    }
}

impl DeviceImpl for MetalDevice {
    /// Plane copies (depth-stencil, NV12) come with this backend's format task: refuse them until then.
    fn check_plane_copy(&self, _format: crate::Format, plane: crate::Plane, _into_texture: bool) -> Result<()> {
        if plane != crate::Plane::All {
            return Err(Error::Unsupported("plane copies on this backend".into()));
        }
        Ok(())
    }
    fn backend(&self) -> BackendKind {
        BackendKind::Metal
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities { heaps: true, sparse: false, bindless: true, push_constants: true, typed_buffers: true, texture1d: true, swapchain: true, raytracing: self.gpu.device.supportsRaytracing(),
            // Emulated with inline ray queries (the HLSL library is rewritten).
            raytracing_pipeline: self.gpu.device.supportsRaytracing() && cfg!(all(feature = "dxc", feature = "spirv-cross")), rasterizer: true, mesh_shader: self.mesh_shader_limits().is_some(), dual_source_blending: true }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Msl
    }
    fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Arc<dyn HeapImpl>> {
        Ok(Arc::new(resource::MetalHeap::new(self.gpu.clone(), heap_type, size)?))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::MetalResource::new_buffer(self.gpu.clone(), desc, heap)?))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::MetalResource::new_texture(self.gpu.clone(), desc, heap)?))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        crate::backend::legacy_caps(format)
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        super::require_legacy_sampler(desc)?;
        Ok(Arc::new(compute::MetalSampler::new(&self.gpu, desc)?))
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(compute::MetalCompute::new(self.gpu.clone(), shader, desc)?))
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &super::RasterizerDescImpl<'_>) -> Result<Arc<dyn super::RasterizerImpl>> {
        Ok(Arc::new(rasterizer::MetalRasterizer::new(self.gpu.clone(), rasterizer::GraphicsStages::Vertex(vs), ps, desc)?))
    }
    fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        // Metal 3 (Apple7+, Mac2): the Metal feature set tables.
        let d = &self.gpu.device;
        if !d.supportsFamily(MTLGPUFamily::Metal3) {
            return None;
        }
        // Threadgroups of a mesh grid (directly dispatched, or launched by one object threadgroup).
        let total = if d.supportsFamily(MTLGPUFamily::Apple10) {
            1 << 22
        } else if d.supportsFamily(MTLGPUFamily::Apple9) {
            1 << 20
        } else {
            1024
        };
        Some(crate::MeshShaderLimits {
            max_threads_per_group: 1024,
            max_output_vertices: 256,
            max_output_primitives: 512,
            max_payload_size: 16384,
            max_groups_per_dimension: [total.min(65535); 3],
            max_groups_total: total,
            indirect_count: false,
        })
    }
    fn create_mesh_rasterizer(
        &self,
        amplification: Option<&ShaderBlob>,
        ms: &ShaderBlob,
        ps: &ShaderBlob,
        desc: &super::RasterizerDescImpl<'_>,
    ) -> Result<Arc<dyn super::RasterizerImpl>> {
        if self.mesh_shader_limits().is_none() {
            return Err(Error::Unsupported(format!("mesh shaders on {} (Metal 3 needed)", self.info.name)));
        }
        Ok(Arc::new(rasterizer::MetalRasterizer::new(self.gpu.clone(), rasterizer::GraphicsStages::Mesh(amplification, ms), ps, desc)?))
    }
    fn create_raytracer(&self, library: &ShaderBlob, desc: &super::RayTracerDescImpl<'_>) -> Result<Arc<dyn super::RayTracerImpl>> {
        Ok(Arc::new(compute::MetalRayTracer::new(self.gpu.clone(), library, &desc.bindings)?))
    }
    fn create_blas(&self, geometry: &[super::BlasGeometryImpl<'_>]) -> Result<Arc<dyn ResourceImpl>> {
        if !self.gpu.device.supportsRaytracing() {
            return Err(Error::Unsupported(format!("ray tracing on {}", self.info.name)));
        }
        Ok(Arc::new(raytracing::MetalAccel::new_blas(self.gpu.clone(), geometry)?))
    }
    fn create_tlas(&self, max_instances: u32) -> Result<Arc<dyn ResourceImpl>> {
        if !self.gpu.device.supportsRaytracing() {
            return Err(Error::Unsupported(format!("ray tracing on {}", self.info.name)));
        }
        Ok(Arc::new(raytracing::MetalAccel::new_tlas(self.gpu.clone(), max_instances)?))
    }
    unsafe fn create_swapchain(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn SwapchainImpl>> {
        Ok(Arc::new(unsafe { swapchain::MetalSwapchain::new(self.gpu.clone(), window, desc)? }))
    }
    fn create_command_list(&self) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::MetalCommandList::new(self.gpu.clone())?))
    }
}
