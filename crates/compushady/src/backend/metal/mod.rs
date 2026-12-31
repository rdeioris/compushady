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
mod timeline;
mod timestamps;
mod video;
mod video_decode;

pub use swapchain::create_metal_layer;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, HeapImpl, QueueIndex, ResourceImpl, SamplerImpl, SwapchainImpl};
use crate::types::*;
use crate::{CompareOp, Error, Format, QueueLock, Result};

pub(crate) type MtlDevice = ProtocolObject<dyn MTLDevice>;

/// Command buffers a device's queue holds before `commandBuffer` blocks.
const MAX_COMMAND_BUFFERS: usize = 512;

/// The most of them that lists not submitted yet may take (`Queue::take_place`). The one left is
/// for committed work, which completes and gives it back: `commandBuffer` never blocks forever.
const MAX_UNSUBMITTED: usize = MAX_COMMAND_BUFFERS - 1;

/// A list's command buffer that is not committed yet, in its queue's count.
pub(crate) struct Place(Arc<AtomicUsize>);

impl Drop for Place {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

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
        Format::D16_UNORM => P::Depth16Unorm,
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
        Format::BC1_UNORM => P::BC1_RGBA,
        Format::BC1_UNORM_SRGB => P::BC1_RGBA_sRGB,
        Format::BC2_UNORM => P::BC2_RGBA,
        Format::BC2_UNORM_SRGB => P::BC2_RGBA_sRGB,
        Format::BC3_UNORM => P::BC3_RGBA,
        Format::BC3_UNORM_SRGB => P::BC3_RGBA_sRGB,
        Format::BC4_UNORM => P::BC4_RUnorm,
        Format::BC4_SNORM => P::BC4_RSnorm,
        Format::BC5_UNORM => P::BC5_RGUnorm,
        Format::BC5_SNORM => P::BC5_RGSnorm,
        Format::BC6H_UF16 => P::BC6H_RGBUfloat,
        Format::BC6H_SF16 => P::BC6H_RGBFloat,
        Format::BC7_UNORM => P::BC7_RGBAUnorm,
        Format::BC7_UNORM_SRGB => P::BC7_RGBAUnorm_sRGB,
        Format::ETC2_R8G8B8_UNORM => P::ETC2_RGB8,
        Format::ETC2_R8G8B8_UNORM_SRGB => P::ETC2_RGB8_sRGB,
        Format::ETC2_R8G8B8A1_UNORM => P::ETC2_RGB8A1,
        Format::ETC2_R8G8B8A1_UNORM_SRGB => P::ETC2_RGB8A1_sRGB,
        Format::ETC2_R8G8B8A8_UNORM => P::EAC_RGBA8,
        Format::ETC2_R8G8B8A8_UNORM_SRGB => P::EAC_RGBA8_sRGB,
        Format::EAC_R11_UNORM => P::EAC_R11Unorm,
        Format::EAC_R11_SNORM => P::EAC_R11Snorm,
        Format::EAC_R11G11_UNORM => P::EAC_RG11Unorm,
        Format::EAC_R11G11_SNORM => P::EAC_RG11Snorm,
        // ASTC_{W}X{H}_UNORM = 0x1100 + 4·i, _UNORM_SRGB at +1, _HDR at +2
        f if (0x1100..=0x1136).contains(&f.0) && f.0 % 4 != 3 => ASTC[(f.0 as usize - 0x1100) / 4][f.0 as usize % 4],
        Format::R9G9B9E5_SHAREDEXP => P::RGB9E5Float,
        Format::R11G11B10_FLOAT => P::RG11B10Float,
        Format::D24_UNORM_S8_UINT => P::Depth24Unorm_Stencil8,
        Format::D32_FLOAT_S8X24_UINT => P::Depth32Float_Stencil8,
        // NV12 and P010 have no Metal format: two textures (mtl_plane_format)
        _ => return None,
    })
}

/// The 14 ASTC block sizes in compushady's order: LDR, sRGB, HDR.
const ASTC: [[MTLPixelFormat; 3]; 14] = {
    use MTLPixelFormat as P;
    [
        [P::ASTC_4x4_LDR, P::ASTC_4x4_sRGB, P::ASTC_4x4_HDR],
        [P::ASTC_5x4_LDR, P::ASTC_5x4_sRGB, P::ASTC_5x4_HDR],
        [P::ASTC_5x5_LDR, P::ASTC_5x5_sRGB, P::ASTC_5x5_HDR],
        [P::ASTC_6x5_LDR, P::ASTC_6x5_sRGB, P::ASTC_6x5_HDR],
        [P::ASTC_6x6_LDR, P::ASTC_6x6_sRGB, P::ASTC_6x6_HDR],
        [P::ASTC_8x5_LDR, P::ASTC_8x5_sRGB, P::ASTC_8x5_HDR],
        [P::ASTC_8x6_LDR, P::ASTC_8x6_sRGB, P::ASTC_8x6_HDR],
        [P::ASTC_8x8_LDR, P::ASTC_8x8_sRGB, P::ASTC_8x8_HDR],
        [P::ASTC_10x5_LDR, P::ASTC_10x5_sRGB, P::ASTC_10x5_HDR],
        [P::ASTC_10x6_LDR, P::ASTC_10x6_sRGB, P::ASTC_10x6_HDR],
        [P::ASTC_10x8_LDR, P::ASTC_10x8_sRGB, P::ASTC_10x8_HDR],
        [P::ASTC_10x10_LDR, P::ASTC_10x10_sRGB, P::ASTC_10x10_HDR],
        [P::ASTC_12x10_LDR, P::ASTC_12x10_sRGB, P::ASTC_12x10_HDR],
        [P::ASTC_12x12_LDR, P::ASTC_12x12_sRGB, P::ASTC_12x12_HDR],
    ]
};

/// The view format of a plane (`None` for single-plane formats and `Plane::All`). A depth
/// view keeps the texture's own pixel format (Metal does not view `Depth32Float_Stencil8` as
/// `Depth32Float`, and sampling a depth-stencil format reads its depth); a stencil view takes
/// the `X*_Stencil8` format (allowed under `PixelFormatView`). An NV12 or P010 plane is its own texture.
pub(crate) fn mtl_plane_format(format: Format, plane: crate::Plane) -> Option<MTLPixelFormat> {
    use crate::Plane;
    use MTLPixelFormat as P;
    Some(match (format, plane) {
        (Format::D24_UNORM_S8_UINT, Plane::Depth) => P::Depth24Unorm_Stencil8,
        (Format::D24_UNORM_S8_UINT, Plane::Stencil) => P::X24_Stencil8,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Depth) => P::Depth32Float_Stencil8,
        (Format::D32_FLOAT_S8X24_UINT, Plane::Stencil) => P::X32_Stencil8,
        (Format::NV12, Plane::Y) => P::R8Unorm,
        (Format::NV12, Plane::Uv) => P::RG8Unorm,
        (Format::P010, Plane::Y) => P::R16Unorm,
        (Format::P010, Plane::Uv) => P::RG16Unorm,
        _ => return None,
    })
}

/// The compare function of depth states and comparison samplers.
pub(crate) fn compare_function(op: CompareOp) -> MTLCompareFunction {
    match op {
        CompareOp::Never => MTLCompareFunction::Never,
        CompareOp::Less => MTLCompareFunction::Less,
        CompareOp::Equal => MTLCompareFunction::Equal,
        CompareOp::LessEqual => MTLCompareFunction::LessEqual,
        CompareOp::Greater => MTLCompareFunction::Greater,
        CompareOp::NotEqual => MTLCompareFunction::NotEqual,
        CompareOp::GreaterEqual => MTLCompareFunction::GreaterEqual,
        CompareOp::Always => MTLCompareFunction::Always,
    }
}

/// A depth texture (or view) with a stencil plane: its passes need a stencil attachment.
pub(crate) fn has_stencil(format: MTLPixelFormat) -> bool {
    matches!(format, MTLPixelFormat::Depth24Unorm_Stencil8 | MTLPixelFormat::Depth32Float_Stencil8)
}

/// Spec §5.2: Metal has no query; this follows Apple's pixel-format capability tables,
/// conservatively (a capability Metal grants only on some families is reported only there).
pub(crate) fn format_caps(device: &MtlDevice, format: Format) -> FormatCaps {
    let apple7 = device.supportsFamily(MTLGPUFamily::Apple7);
    let mac2 = device.supportsFamily(MTLGPUFamily::Mac2);
    let sampled = |filterable| FormatCaps { sampled: true, filterable, copy: true, ..Default::default() };
    match format {
        f if f.is_bc() => {
            if device.supportsBCTextureCompression() { sampled(true) } else { FormatCaps::default() }
        }
        f if f.is_compressed() => {
            // ETC2/EAC, ASTC LDR and HDR
            if apple7 { sampled(true) } else { FormatCaps::default() }
        }
        Format::R9G9B9E5_SHAREDEXP => FormatCaps { render: apple7, blend: apple7, ..sampled(true) },
        Format::R11G11B10_FLOAT => FormatCaps { render: true, blend: true, ..sampled(true) },
        Format::D32_FLOAT_S8X24_UINT => FormatCaps { depth: true, ..sampled(false) },
        // as D32_FLOAT (legacy_caps)
        Format::D16_UNORM => FormatCaps { depth: true, ..sampled(true) },
        Format::D24_UNORM_S8_UINT => {
            if mac2 && device.isDepth24Stencil8PixelFormatSupported() { FormatCaps { depth: true, ..sampled(false) } } else { FormatCaps::default() }
        }
        // the plane textures, of 8 or 16 bits UNORM: sampled, filtered, written everywhere
        Format::NV12 | Format::P010 => FormatCaps { storage: true, ..sampled(true) },
        f => crate::backend::legacy_caps(f),
    }
}

/// `MTLStorageModeMemoryless` textures (`TextureDesc::transient`): Apple's GPUs (iOS, iPadOS,
/// Apple-silicon Macs; Apple's feature set tables list memoryless render targets from the
/// Apple2 family on). Intel and AMD Macs have none: there a transient texture is Private.
pub(crate) fn supports_memoryless(device: &MtlDevice) -> bool {
    device.supportsFamily(MTLGPUFamily::Apple2)
}

pub(crate) fn storage_options(heap_type: HeapType) -> MTLResourceOptions {
    match heap_type {
        HeapType::Default => MTLResourceOptions::StorageModePrivate,
        HeapType::Upload | HeapType::Readback => MTLResourceOptions::StorageModeShared,
    }
}

/// A device of another copy of the crate (spec 2026-12-08-native-adopt §3.1).
///
/// # Safety
/// `native` comes from `Device::export_native` of a live Metal device.
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    let lock = QueueLock::foreign(native.queue_lock)?;
    if native.handles[..4].contains(&0) {
        return Err(Error::Value("the native Metal device has null handles".into()));
    }
    // Retained: the adopter holds references of its own (D13), released with its last object.
    let device = unsafe { Retained::retain(native.handles[0] as usize as *mut MtlDevice) }.ok_or_else(|| Error::Value("null MTLDevice".into()))?;
    let queue = |i: usize| unsafe { Retained::retain(native.handles[i] as usize as *mut ProtocolObject<dyn MTLCommandQueue>) }.ok_or_else(|| Error::Value("null MTLCommandQueue".into()));
    let queues = [queue(1)?, queue(2)?, queue(3)?];
    // No breadcrumbs of its own (D8).
    Ok(Arc::new(MetalDevice::with_queues(device, false, Some(queues), lock)))
}

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    let mut devices: Vec<Arc<dyn DeviceImpl>> = Vec::new();
    // One adapter only (`registryID` for a LUID), the others not opened.
    let wanted = |index: usize, d: &ProtocolObject<dyn MTLDevice>| match options.adapter {
        None => true,
        Some(super::AdapterSelector::Index(i)) => index == i as usize,
        Some(super::AdapterSelector::Luid(l)) => d.registryID() == u64::from_le_bytes(l),
    };
    #[cfg(target_os = "macos")]
    {
        let all = MTLCopyAllDevices();
        for (index, d) in all.iter().enumerate() {
            if wanted(index, &d) {
                devices.push(Arc::new(MetalDevice::new(d, options.breadcrumbs)));
            }
        }
        if !all.is_empty() {
            return Ok(devices);
        }
    }
    if let Some(d) = MTLCreateSystemDefaultDevice() {
        if wanted(0, &d) {
            devices.push(Arc::new(MetalDevice::new(d, options.breadcrumbs)));
        }
    }
    Ok(devices)
}

/// One of the device's command queues (spec 2026-12-02-async-queues §6.3): main, compute, copy.
pub(crate) struct Queue {
    pub queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Serializes commits (command buffers run in commit order, and list numbers follow it).
    pub lock: Mutex<()>,
    /// The queue's lists, numbered from 1 in commit order (taken under `lock`): a list's fence
    /// value (spec 2026-12-02-async-queues §4.1).
    pub submitted: AtomicU64,
    /// Signalled with each list's number by its last command buffer (`MetalCommandList::submit`),
    /// in commit order: its value is the queue's completed value, and other queues' lists wait
    /// for it.
    pub event: Retained<ProtocolObject<dyn MTLSharedEvent>>,
    /// Orders the encoders that touch resources placed in heaps (untracked by Metal), across
    /// every command list of this queue (see `command_list`). Fences do not order queues: the
    /// events do.
    pub fence: Retained<ProtocolObject<dyn MTLFence>>,
    /// The lists' command buffers committed lately (with breadcrumbs, `note_committed`): a
    /// failure sweeps them (`sweep_failures`), so every failed one is kept before the loss
    /// reaches the core, also when its completed handler has not run yet (final review, I-2).
    pub recent: Mutex<std::collections::VecDeque<Committed>>,
    /// Shared-fence waits (`Queue::wait_shared`) every command buffer starts with until the
    /// event reaches the value (`Gpu::external_waits`).
    pub external: Mutex<Vec<(timeline::SharedEvent, u64)>>,
    /// The command buffers of the lists not submitted yet (`take_place`).
    unsubmitted: Arc<AtomicUsize>,
}

impl Queue {
    fn new(device: &MtlDevice) -> Self {
        // Room for many live lists: a list takes one command buffer when it is created, and a
        // list with timestamps a second one at its first timestamp or resolve (Metal's default
        // is 64, and `commandBuffer` blocks past it). An adopted device's lists take theirs from
        // the exporter's queues, out of the same room.
        let queue = device.newCommandQueueWithMaxCommandBufferCount(MAX_COMMAND_BUFFERS).expect("Metal command queue");
        Self::with_queue(device, queue)
    }

    /// `queue` (this copy's or the exporter's) with this copy's event, fence and lock.
    fn with_queue(device: &MtlDevice, queue: Retained<ProtocolObject<dyn MTLCommandQueue>>) -> Self {
        let event = device.newSharedEvent().expect("Metal shared event");
        let fence = device.newFence().expect("Metal fence");
        Self { queue, lock: Mutex::new(()), submitted: AtomicU64::new(0), event, fence, recent: Mutex::default(), external: Mutex::default(), unsubmitted: Arc::default() }
    }

    /// The place of a new list's command buffer, held until the list is submitted or dropped. An
    /// error when unsubmitted lists have them all: only the caller can give one back, so
    /// `commandBuffer` would block forever. (Lists of another copy of the crate on an adopted
    /// queue are not counted.)
    pub fn take_place(&self) -> Result<Place> {
        let taken = self.unsubmitted.fetch_add(1, Ordering::AcqRel);
        // Gives it back on the error too.
        let place = Place(self.unsubmitted.clone());
        if taken >= MAX_UNSUBMITTED {
            return Err(Error::Backend(format!(
                "too many Metal command lists that are not submitted: a queue has room for {MAX_UNSUBMITTED} (a list with timestamps counts twice); submit or drop some first"
            )));
        }
        Ok(place)
    }

    /// The highest list number whose last command buffer completed, and every list before it.
    pub fn completed(&self) -> u64 {
        self.event.signaledValue()
    }
}

/// The physical queues: `QueueKind as usize` (main 0, compute 1, copy 2).
pub(crate) const QUEUES: usize = 3;

/// A list's gate (`Gpu::take_gate`): its first command buffer waits for `value` before any
/// encoder, and its submit signals it, from the CPU when the list waits for no other queue, else
/// from a command buffer of `Gpu::sync` that waits for the other queues first.
pub(crate) type Gate = (Retained<ProtocolObject<dyn MTLSharedEvent>>, u64);

/// The most views asked of a device (`supportsVertexAmplificationCount:`); an M2 Pro
/// amplifies to 8.
const MAX_VIEWS: u32 = 8;

/// Whether `device` has 64-bit atomic min and max on device memory: Apple8 GPUs (M2) and later
/// with MSL 3.1 (macOS 14), checked by compiling a kernel that uses them.
fn int64_min_max(device: &MtlDevice) -> bool {
    if !device.supportsFamily(MTLGPUFamily::Apple8) {
        return false;
    }
    let source = objc2_foundation::NSString::from_str(
        "#include <metal_stdlib>
using namespace metal;
kernel void probe(device atomic_ulong* k [[buffer(0)]]) { atomic_min_explicit(k, 1ul, memory_order_relaxed); atomic_max_explicit(k, 1ul, memory_order_relaxed); }
",
    );
    let options = MTLCompileOptions::new();
    options.setLanguageVersion(MTLLanguageVersion::Version3_1);
    device.newLibraryWithSource_options_error(&source, Some(&options)).is_ok()
}

/// MSL with the 64-bit atomic min and max helpers (`shaders::msl_int64`) needs the capability.
pub(crate) fn check_int64_min_max(gpu: &Gpu, msl: &str) -> Result<()> {
    if msl.contains("cs_atomic64_") && !gpu.int64_min_max {
        return Err(Error::Unsupported("64-bit atomic min and max need Capabilities::int64_atomics_min_max (Apple8 GPUs, macOS 14)".into()));
    }
    Ok(())
}

pub(crate) struct Gpu {
    pub device: Retained<MtlDevice>,
    /// Main, compute and copy (`QUEUES`).
    pub queues: [Queue; QUEUES],
    /// Runs the command buffers that wait for other queues and then open a list's gate: a list's
    /// waits are known at submit, after its encoders, and a wait in a command buffer only holds
    /// the commands after it (spec 2026-12-02-async-queues §6.3).
    pub sync: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// Gates of lists that were submitted or dropped, with the value they last used.
    gates: Mutex<Vec<Gate>>,
    /// Depth-stencil states shared by the pipelines, by depth compare and write (`Always`,
    /// no write without a depth target).
    depth_states: Mutex<HashMap<(CompareOp, bool), Retained<ProtocolObject<dyn MTLDepthStencilState>>>>,
    /// Free acceleration structure scratch chunks, with the command buffer of their last list
    /// (`None`: never committed).
    pub scratch_pool: Mutex<crate::scratch::Pool<raytracing::Buffer, Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>>,
    /// Free dispatch_rays_indirect patch chunks, with the command buffer of their last list.
    pub patch_pool: Mutex<crate::scratch::Pool<raytracing::Buffer, Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>>,
    /// The patch kernel, by threadgroup size (Q10: one entry in practice).
    rays_patch: Mutex<HashMap<[usize; 3], Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    /// `write_tlas_transforms`' kernel (compiled on first use).
    tlas_transforms: Mutex<Option<Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
    /// The tile pipelines that resolve an integer target to sample zero, by the target's index
    /// and format, the pass's colour formats and its sample count.
    sample_zero: Mutex<HashMap<(usize, Format, Vec<usize>, usize), Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    /// The first command buffer failure, also of command buffers nobody waits on (review M-6).
    pub lost: Mutex<Option<String>>,
    /// The timestamp counter set, when the device samples at stage boundaries.
    pub timestamp_set: Option<Retained<ProtocolObject<dyn MTLCounterSet>>>,
    /// CPU/GPU timestamp pairs for the tick period (Q18).
    pub correlation: Mutex<timestamps::Correlation>,
    /// 16 private bytes the encoders that only carry timestamps fill: Apple GPUs take no
    /// samples on an empty blit encoder. Untracked: nothing reads it, so the carriers of
    /// different lists need no order.
    pub scratch: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The counter sample buffers lists take their timestamp samples from.
    pub sample_pool: Mutex<timestamps::SamplePool>,
    /// Held around every commit to a queue, shared with the copies that adopted this device or
    /// that it was adopted from (spec 2026-12-08-native-adopt §4.1). Taken before a `Queue`'s
    /// `lock`.
    pub queue_lock: QueueLock,
    /// `BackendOptions::breadcrumbs`: lists' command buffers report their encoders' execution
    /// status, and a failure keeps what it tells (spec §6.2).
    pub breadcrumbs: bool,
    /// 64-bit atomic min and max on device memory (`Capabilities::int64_atomics_min_max`).
    pub int64_min_max: bool,
    /// What the most telling failed command buffer told (with breadcrumbs), for `lost_info`
    /// (`keep_failure`).
    pub failure: Mutex<Option<Failure>>,
}

/// A list's command buffer, as its completed handler reports it (`keep_failure`).
pub(crate) struct Committed {
    pub cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    pub seqs: Arc<Vec<(u32, u32)>>,
    pub list_id: u64,
    pub trailing: bool,
}

/// Command buffers `Gpu::recent` keeps at most.
const MAX_RECENT: usize = 64;

/// Add `item` to `ring`, oldest first: the oldest entries go once they succeeded (command
/// buffers complete in commit order), and past `MAX_RECENT`.
pub(crate) fn push_recent<T>(ring: &mut std::collections::VecDeque<T>, item: T, succeeded: impl Fn(&T) -> bool) {
    while ring.front().is_some_and(&succeeded) {
        ring.pop_front();
    }
    while ring.len() >= MAX_RECENT {
        ring.pop_front();
    }
    ring.push_back(item);
}

/// The no-encoder numbers of command buffers without breadcrumbs (no allocation per list).
pub(crate) fn no_seqs() -> Arc<Vec<(u32, u32)>> {
    static EMPTY: std::sync::OnceLock<Arc<Vec<(u32, u32)>>> = std::sync::OnceLock::new();
    EMPTY.get_or_init(Arc::default).clone()
}

unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

/// The command buffer of a list is done with its scratch (or never ran).
fn cb_done(t: &Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) -> bool {
    t.as_ref().is_none_or(|cb| matches!(cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error))
}

impl Gpu {
    /// A scratch chunk of `size` bytes: a free one whose list is done, else a new buffer.
    pub(crate) fn take_scratch(&self, size: u64) -> Result<raytracing::Buffer> {
        let pooled = self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, cb_done);
        match pooled {
            Some(c) => Ok(c),
            None => raytracing::new_scratch(self, size as usize),
        }
    }

    /// The chunks of a list, free once its command buffer `cb` completes (`None`: never committed).
    pub(crate) fn give_back_scratch(&self, chunks: Vec<(u64, raytracing::Buffer)>, cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) {
        drop(self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, cb, cb_done));
    }

    /// Release the free scratch chunks whose lists are done: their bytes.
    pub(crate) fn trim_scratch(&self) -> u64 {
        self.scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).trim(cb_done).1
    }

    /// A patch chunk of `size` bytes: a free one whose list is done, else a new tracked,
    /// shared-storage buffer, labelled for captures.
    pub(crate) fn take_patch(&self, size: u64) -> Result<raytracing::Buffer> {
        if let Some(c) = self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, cb_done) {
            return Ok(c);
        }
        // The slot must stay tracked: Metal then orders the patch kernel's write before both the
        // constant read and the indirect fetch in the same encoder. An untracked slot would need a
        // new encoder for the fetch (a memory barrier orders shader accesses only).
        let b = self.device.newBufferWithLength_options(size as usize, MTLResourceOptions::StorageModeShared).ok_or_else(|| Error::Backend("unable to create a dispatch_rays_indirect patch buffer".into()))?;
        debug_assert_eq!(b.hazardTrackingMode(), MTLHazardTrackingMode::Tracked);
        b.setLabel(Some(&objc2_foundation::NSString::from_str(crate::scratch::PATCH_LABEL)));
        Ok(b)
    }

    /// A list's patch chunks, free once its command buffer `cb` completes (`None`: never committed).
    pub(crate) fn give_back_patches(&self, chunks: Vec<(u64, raytracing::Buffer)>, cb: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>) {
        drop(self.patch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, cb, cb_done));
    }

    /// The tile pipeline that writes colour target `index` (of `format`, an integer format)
    /// sample zero into tile texture 0, in a pass of `formats` at `samples` samples (compiled on
    /// first use).
    pub(crate) fn sample_zero_pipeline(&self, index: usize, format: Format, formats: &[MTLPixelFormat], samples: usize) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let key = (index, format, formats.iter().map(|f| f.0 as usize).collect::<Vec<_>>(), samples);
        let mut cache = self.sample_zero.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = cache.get(&key) {
            return Ok(p.clone());
        }
        let source = objc2_foundation::NSString::from_str(&sample_zero_source(index, format)?);
        let fail = |e: Retained<objc2_foundation::NSError>| Error::Backend(format!("integer resolve tile function: {}", e.localizedDescription()));
        let library = self.device.newLibraryWithSource_options_error(&source, None).map_err(fail)?;
        let function = library.newFunctionWithName(&objc2_foundation::NSString::from_str("cs_sample_zero")).ok_or_else(|| Error::Backend("integer resolve tile function: no cs_sample_zero".into()))?;
        let desc = MTLTileRenderPipelineDescriptor::new();
        unsafe {
            desc.setTileFunction(&function);
            desc.setRasterSampleCount(samples);
        }
        desc.setThreadgroupSizeMatchesTileSize(true);
        for (i, f) in formats.iter().enumerate() {
            unsafe { desc.colorAttachments().objectAtIndexedSubscript(i) }.setPixelFormat(*f);
        }
        let pipeline = self.device.newRenderPipelineStateWithTileDescriptor_options_reflection_error(&desc, MTLPipelineOption::None, None).map_err(fail)?;
        cache.insert(key, pipeline.clone());
        Ok(pipeline)
    }

    /// The patch kernel for `threads` per threadgroup (compiled on first use).
    pub(crate) fn rays_patch(&self, threads: [usize; 3]) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let mut cache = self.rays_patch.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = cache.get(&threads) {
            return Ok(p.clone());
        }
        let source = objc2_foundation::NSString::from_str(&rays_patch_source(threads));
        let library = self.device.newLibraryWithSource_options_error(&source, None).map_err(|e| Error::Backend(format!("dispatch_rays_indirect patch kernel: {}", e.localizedDescription())))?;
        let function = library.newFunctionWithName(&objc2_foundation::NSString::from_str("cs_rays_patch")).ok_or_else(|| Error::Backend("dispatch_rays_indirect patch kernel: no cs_rays_patch".into()))?;
        let pipeline = self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| Error::Backend(format!("dispatch_rays_indirect patch kernel: {}", e.localizedDescription())))?;
        cache.insert(threads, pipeline.clone());
        Ok(pipeline)
    }

    /// `write_tlas_transforms`' kernel, `cs_tlas_transforms` (compiled on first use).
    pub(crate) fn tlas_transforms(&self) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let mut cache = self.tlas_transforms.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = &*cache {
            return Ok(p.clone());
        }
        let source = objc2_foundation::NSString::from_str(TLAS_TRANSFORMS_MSL);
        let library = self.device.newLibraryWithSource_options_error(&source, None).map_err(|e| Error::Backend(format!("write_tlas_transforms kernel: {}", e.localizedDescription())))?;
        let function = library.newFunctionWithName(&objc2_foundation::NSString::from_str("cs_tlas_transforms")).ok_or_else(|| Error::Backend("write_tlas_transforms kernel: no cs_tlas_transforms".into()))?;
        let pipeline = self.device.newComputePipelineStateWithFunction_error(&function).map_err(|e| Error::Backend(format!("write_tlas_transforms kernel: {}", e.localizedDescription())))?;
        *cache = Some(pipeline.clone());
        Ok(pipeline)
    }

    /// The depth-stencil state of a depth compare and write (created once per device).
    pub fn depth_state(&self, compare: CompareOp, write: bool) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
        let mut states = self.depth_states.lock().unwrap();
        if let Some(s) = states.get(&(compare, write)) {
            return Ok(s.clone());
        }
        let dd = MTLDepthStencilDescriptor::new();
        dd.setDepthCompareFunction(compare_function(compare));
        dd.setDepthWriteEnabled(write);
        let state = self.device.newDepthStencilStateWithDescriptor(&dd).ok_or_else(|| Error::Backend("unable to create the Metal depth state".into()))?;
        states.insert((compare, write), state.clone());
        Ok(state)
    }

    /// A command buffer, recorded by `f`, committed and waited for: work outside command lists
    /// (presenting, the empty build of a new TLAS).
    ///
    /// A plain command buffer (no encoder status): this work carries no groups.
    /// It runs on the main queue after the lists submitted there so far: a main list may wait for
    /// another queue (its gate), and only the queue's event says it ran (the present after the
    /// core's present list, spec 2026-12-02-async-queues §4.7).
    pub fn submit(self: &Arc<Self>, f: impl FnOnce(&ProtocolObject<dyn MTLCommandBuffer>) -> Result<()>) -> Result<()> {
        use super::FenceImpl;
        let main = &self.queues[crate::stamps::MAIN];
        let cb = main.queue.commandBuffer().ok_or_else(|| Error::Backend("unable to create a Metal command buffer".into()))?;
        let last = main.submitted.load(Ordering::Acquire);
        if last != 0 {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*main.event), last);
        }
        for (e, v) in self.external_waits(crate::stamps::MAIN) {
            cb.encodeWaitForEvent_value(ProtocolObject::from_ref(&*e), v);
        }
        f(&cb)?;
        {
            let _q = self.queue_lock.hold();
            let _guard = main.lock.lock().unwrap();
            cb.commit();
        }
        MetalFence { cb, first: None, seqs: no_seqs(), list_id: 0, queue: crate::stamps::MAIN, value: 0, gpu: self.clone() }.wait()
    }

    /// A gate for a new list (see `Gate`): a free one with its next value, else a new event.
    pub(crate) fn take_gate(&self) -> Result<Gate> {
        if let Some((event, last)) = self.gates.lock().unwrap_or_else(|e| e.into_inner()).pop() {
            return Ok((event, last + 1));
        }
        let event = self.device.newSharedEvent().ok_or_else(|| Error::Backend("unable to create a Metal shared event".into()))?;
        Ok((event, 1))
    }

    /// A gate nothing waits for any more below its value (signalled, or its command buffer never
    /// committed): the next list takes the value after it, which nothing has signalled yet.
    pub(crate) fn give_back_gate(&self, gate: Gate) {
        self.gates.lock().unwrap_or_else(|e| e.into_inner()).push(gate);
    }

    /// A list's command buffers on `queue`, about to be committed (with breadcrumbs: `recent`).
    pub(crate) fn note_committed(&self, queue: QueueIndex, committed: impl IntoIterator<Item = Committed>) {
        if !self.breadcrumbs {
            return;
        }
        let mut recent = self.queues[queue].recent.lock().unwrap_or_else(|e| e.into_inner());
        for c in committed {
            push_recent(&mut recent, c, |c| c.cb.status() == MTLCommandBufferStatus::Completed);
        }
    }

    /// Keep the report of every failed command buffer in each queue's `recent`, oldest first
    /// (with breadcrumbs): a completed command buffer's status is final before its completed
    /// handler runs. A failed one not completed yet, or older than `MAX_RECENT` lists of its
    /// queue, is not seen.
    pub(crate) fn sweep_failures(&self) {
        if !self.breadcrumbs {
            return;
        }
        let mut failed = Vec::new();
        for q in &self.queues {
            let recent = q.recent.lock().unwrap_or_else(|e| e.into_inner());
            failed.extend(recent.iter().filter(|c| c.cb.status() == MTLCommandBufferStatus::Error).filter_map(|c| Some((c.cb.error()?, c.seqs.clone(), c.list_id, c.trailing))));
        }
        for (e, seqs, list_id, trailing) in failed {
            keep_failure(self, &e, &seqs, list_id, trailing);
        }
    }
}

/// Completion of a committed Metal command buffer: a list's last one, and its first when the
/// list has a trailing command buffer (timestamps, see `timestamps`).
pub(crate) struct MetalFence {
    pub(crate) cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// The list's own command buffer when `cb` is its trailing one: its failure is the list's
    /// loss, reported first (the trailing one only runs blits and usually succeeds, review I-1).
    pub(crate) first: Option<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// The last group event number at each encoder's open and close, in encoder order (the
    /// list's own command buffer's encoders).
    pub(crate) seqs: Arc<Vec<(u32, u32)>>,
    /// The core's id of the list (0: not a list).
    pub(crate) list_id: u64,
    /// The physical queue it ran on.
    pub(crate) queue: QueueIndex,
    /// The list's number on the queue (`Queue::submitted`; 0: not a list).
    pub(crate) value: u64,
    pub(crate) gpu: Arc<Gpu>,
}

unsafe impl Send for MetalFence {}
unsafe impl Sync for MetalFence {}

impl super::FenceImpl for MetalFence {
    fn is_done(&self) -> bool {
        matches!(self.cb.status(), MTLCommandBufferStatus::Completed | MTLCommandBufferStatus::Error)
    }
    fn point(&self) -> Option<(QueueIndex, u64)> {
        (self.value != 0).then_some((self.queue, self.value))
    }
    fn wait(&self) -> Result<()> {
        // The trailing command buffer runs after the first one completed (also on failure).
        self.cb.waitUntilCompleted();
        for (i, cb) in self.first.iter().chain(std::iter::once(&self.cb)).enumerate() {
            if let Some(e) = cb.error() {
                // The completed handlers may not have run yet: the reports must be there when
                // the core reads them, right after this returns. Every failed command buffer
                // first (an earlier list's may have faulted), then this one (the second one is
                // the trailing one).
                self.gpu.sweep_failures();
                let trailing = i == 1;
                keep_failure(&self.gpu, &e, &self.seqs, self.list_id, trailing);
                return Err(Error::DeviceLost { reason: command_buffer_error(&e), report: None });
            }
        }
        Ok(())
    }
}

/// Encoder states of a failed command buffer (MTLCommandEncoderErrorState).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EncoderState {
    Unknown,
    Completed,
    Affected,
    Pending,
    Faulted,
}

/// The group event numbers a failed command buffer reached: the faulted (or first affected)
/// encoder's open number, the last completed encoder's close number.
pub(crate) fn reached(states: &[EncoderState], seqs: &[(u32, u32)]) -> (Option<u32>, Option<u32>) {
    let faulted = states.iter().position(|s| *s == EncoderState::Faulted).or_else(|| states.iter().position(|s| *s == EncoderState::Affected));
    let completed = states.iter().rposition(|s| *s == EncoderState::Completed);
    (faulted.and_then(|i| seqs.get(i)).map(|s| s.0), completed.and_then(|i| seqs.get(i)).map(|s| s.1))
}

/// What a failed command buffer tells (spec §6.2): its encoders' execution status (with
/// breadcrumbs its error carries them), mapped to the group event numbers of `seqs` (one entry
/// per encoder compushady opened), and the list it belongs to; and whether an encoder faulted.
/// A fault inside an encoder is attributed to the groups open at that encoder's start.
pub(crate) fn failure_info(e: &objc2_foundation::NSError, seqs: &[(u32, u32)], list_id: u64) -> (super::LostInfo, bool) {
    use objc2_foundation::{NSArray, NSString};
    let mut states = Vec::new();
    let mut details = String::new();
    if let Some(list) = e.userInfo().objectForKey(unsafe { MTLCommandBufferEncoderInfoErrorKey }) {
        // An NSArray of id<MTLCommandBufferEncoderInfo>, in recorded order.
        let list: Retained<NSArray<ProtocolObject<dyn MTLCommandBufferEncoderInfo>>> = unsafe { Retained::cast_unchecked(list) };
        for (i, info) in list.iter().enumerate() {
            let state = match info.errorState() {
                MTLCommandEncoderErrorState::Completed => EncoderState::Completed,
                MTLCommandEncoderErrorState::Affected => EncoderState::Affected,
                MTLCommandEncoderErrorState::Pending => EncoderState::Pending,
                MTLCommandEncoderErrorState::Faulted => EncoderState::Faulted,
                _ => EncoderState::Unknown,
            };
            // Either may be NULL, whatever Metal's headers say (objc2's own methods panic then,
            // inside the completion handler: an abort).
            let (signposts, label): (Option<Retained<NSArray<NSString>>>, Option<Retained<NSString>>) = unsafe { (objc2::msg_send![&*info, debugSignposts], objc2::msg_send![&*info, label]) };
            let signposts: Vec<String> = signposts.map(|l| l.iter().map(|s| s.to_string()).collect()).unwrap_or_default();
            let label = label.map(|l| l.to_string()).unwrap_or_default();
            details.push_str(&format!("encoder {i} '{label}': {state:?} {signposts:?}\n"));
            states.push(state);
        }
    }
    // A missed `note_encoder` shows in any report.
    if states.len() != seqs.len() {
        details.push_str(&format!("{} encoders reported, {} noted\n", states.len(), seqs.len()));
    }
    let (open, completed) = reached(&states, seqs);
    let faulted = states.contains(&EncoderState::Faulted);
    // The failed command buffer's list: the report picks it, not fence state (review I-3).
    (super::LostInfo { list: (list_id != 0).then_some(list_id), open_at: open.into_iter().collect(), completed_at: completed.into_iter().collect(), details, ..Default::default() }, faulted)
}

/// A failed command buffer's report, and what ranks it against another one (`replaces`).
#[derive(Clone, Debug)]
pub(crate) struct Failure {
    pub info: super::LostInfo,
    /// One of its encoders faulted: its list caused the loss (other command buffers in flight
    /// fail too, with affected or pending encoders only).
    pub faulted: bool,
    /// It is a list's trailing command buffer (timestamp resolves): it names the list only.
    pub trailing: bool,
}

/// Whether a new failure report (`faulted`, `trailing`) replaces the kept one. A list's own
/// command buffer beats a trailing one, then a faulted encoder beats none; otherwise the first
/// report stays. Completed handlers of different command buffers run in no defined order.
pub(crate) fn replaces(kept: Option<&Failure>, faulted: bool, trailing: bool) -> bool {
    match kept {
        None => true,
        Some(k) if k.trailing != trailing => k.trailing,
        Some(k) => faulted && !k.faulted,
    }
}

/// Keep a failure's report (with breadcrumbs) when it tells more than the kept one (`replaces`):
/// `MetalFence::wait` and the completed handlers call it, in any order. A `trailing` command
/// buffer runs no encoder compushady numbered: the list is named, with no event reached.
pub(crate) fn keep_failure(gpu: &Gpu, e: &objc2_foundation::NSError, seqs: &[(u32, u32)], list_id: u64, trailing: bool) {
    if !gpu.breadcrumbs {
        return;
    }
    let (mut info, faulted) = failure_info(e, if trailing { &[] } else { seqs }, list_id);
    if trailing {
        info.details.push_str("the list's trailing command buffer (timestamp resolves) failed: its encoders carry no groups\n");
    }
    // Compared and stored under one lock.
    let mut kept = gpu.failure.lock().unwrap_or_else(|p| p.into_inner());
    if replaces(kept.as_ref(), faulted, trailing) {
        *kept = Some(Failure { info, faulted, trailing });
    }
}

/// "MTLCommandBufferError <name> (<code>): <description>" (Q8).
pub(crate) fn command_buffer_error(e: &objc2_foundation::NSError) -> String {
    let code = e.code();
    let name = match code {
        1 => "Internal",
        2 => "Timeout",
        3 => "PageFault",
        4 => "AccessRevoked",
        7 => "NotPermitted",
        8 => "OutOfMemory",
        9 => "InvalidResource",
        10 => "Memoryless",
        11 => "DeviceRemoved",
        12 => "StackOverflow",
        _ => "Unknown",
    };
    format!("MTLCommandBufferError {name} ({code}): {}", e.localizedDescription())
}

pub struct MetalDevice {
    gpu: Arc<Gpu>,
    info: DeviceInfo,
}

unsafe impl Send for MetalDevice {}
unsafe impl Sync for MetalDevice {}

impl MetalDevice {
    fn new(device: Retained<MtlDevice>, breadcrumbs: bool) -> Self {
        Self::with_queues(device, breadcrumbs, None, QueueLock::new())
    }

    /// A device over `device` and its main, compute and copy `queues` (`None`: new ones),
    /// committing under `lock`.
    fn with_queues(device: Retained<MtlDevice>, breadcrumbs: bool, queues: Option<[Retained<ProtocolObject<dyn MTLCommandQueue>>; QUEUES]>, lock: QueueLock) -> Self {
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
            // MoltenVK reports the registry ID as the Vulkan device's LUID.
            luid: Some(device.registryID().to_le_bytes()),
        };
        let queues = match queues {
            Some(q) => q.map(|q| Queue::with_queue(&device, q)),
            None => [Queue::new(&device), Queue::new(&device), Queue::new(&device)],
        };
        // Its command buffers only wait and signal, and finish as the other queues progress.
        let sync = device.newCommandQueueWithMaxCommandBufferCount(MAX_COMMAND_BUFFERS).expect("Metal command queue");
        let timestamp_set = timestamps::timestamp_set(&device);
        let correlation = Mutex::new(timestamps::Correlation::new(&device));
        let scratch = device.newBufferWithLength_options(16, MTLResourceOptions::StorageModePrivate | MTLResourceOptions::HazardTrackingModeUntracked).expect("Metal timestamp scratch buffer");
        let int64_min_max = int64_min_max(&device);
        let gpu = Gpu {
            device,
            queues,
            sync,
            gates: Mutex::default(),
            depth_states: Mutex::new(HashMap::new()),
            scratch_pool: Mutex::new(crate::scratch::Pool::new()),
            patch_pool: Mutex::new(crate::scratch::Pool::new()),
            rays_patch: Mutex::new(HashMap::new()),
            tlas_transforms: Mutex::new(None),
            sample_zero: Mutex::default(),
            lost: Mutex::new(None),
            timestamp_set,
            correlation,
            scratch,
            sample_pool: Mutex::new(timestamps::SamplePool::default()),
            queue_lock: lock,
            breadcrumbs,
            int64_min_max,
            failure: Mutex::new(None),
        };
        Self { gpu: Arc::new(gpu), info }
    }
}

impl DeviceImpl for MetalDevice {
    fn lost_reason(&self) -> Option<String> {
        self.gpu.lost.lock().unwrap().clone()
    }
    /// The queue's event: signalled by each list's last command buffer once the list and every
    /// earlier one on the queue ran.
    fn completed(&self, queue: QueueIndex) -> u64 {
        self.gpu.queues.get(queue).map_or(0, Queue::completed)
    }
    /// Compute and copy are queues of their own (spec 2026-12-02-async-queues §6.3).
    fn queue(&self, kind: crate::QueueKind) -> Option<Arc<dyn super::QueueImpl>> {
        (kind != crate::QueueKind::Main).then(|| Arc::new(MetalQueue(kind as usize)) as Arc<dyn super::QueueImpl>)
    }
    fn set_queue_label(&self, queue: QueueIndex, label: &str) {
        if let Some(q) = self.gpu.queues.get(queue) {
            q.queue.setLabel(Some(&objc2_foundation::NSString::from_str(label)));
        }
    }
    fn debug_queue_label(&self, queue: QueueIndex) -> Option<String> {
        self.gpu.queues.get(queue)?.queue.label().map(|l| l.to_string())
    }
    /// The kept failure report (`keep_failure`: `MetalFence::wait` or a completed handler kept it
    /// before the loss reached the core); nothing after the test hook.
    fn lost_info(&self) -> super::LostInfo {
        self.gpu.failure.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|f| f.info.clone()).unwrap_or_default()
    }
    fn breadcrumb_kind(&self) -> &'static str {
        if self.gpu.breadcrumbs { "metal-encoder-status" } else { "none" }
    }
    /// A texture-to-texture blit has no plane options: it would copy both planes of a
    /// depth-stencil texture. Buffer copies take one plane (`DepthFromDepthStencil`,
    /// `StencilFromDepthStencil`).
    fn check_plane_copy(&self, _format: Format, plane: crate::Plane, _into_texture: bool, texture_to_texture: bool) -> Result<()> {
        if texture_to_texture && matches!(plane, crate::Plane::Depth | crate::Plane::Stencil) {
            return Err(Error::Unsupported("texture-to-texture copies of a depth or stencil plane on Metal: copy through a buffer".into()));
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
        Capabilities { compute: true, heaps: true, sparse: false, bindless: true, push_constants: true, typed_buffers: true, texture1d: true, swapchain: true, raytracing: self.gpu.device.supportsRaytracing(),
            // Emulated with inline ray queries (the HLSL library is rewritten).
            raytracing_pipeline: self.gpu.device.supportsRaytracing() && cfg!(all(feature = "dxc", feature = "spirv-cross")), opacity_micromap: false, cluster_acceleration: false, shader_execution_reordering: false, hit_objects: false, rasterizer: true, mesh_shader: self.mesh_shader_limits().is_some(), dual_source_blending: true, shader_16bit: true, timestamps: self.gpu.timestamp_set.is_some(), reusable_lists: true, int64_atomics: false, int64_atomics_shared: false, async_compute: true, copy_queue: true,
            // Copy lists sample at their blit encoders' boundaries, as the others.
            copy_timestamps: self.gpu.timestamp_set.is_some(),
            // Bound with setBuffer:offset: at the view offset plus the operation's offset.
            dynamic_constant_buffers: true,
            // No descriptor heaps; a bindless table (tier 2 argument buffer) takes a TLAS by its
            // gpuResourceID (`bindless`).
            heap_acceleration_structures: self.gpu.device.supportsRaytracing() && self.gpu.device.argumentBuffersSupport() == MTLArgumentBuffersTier::Tier2, shared_memory: false,
            shared_fences: true,
            // Translated from SPIR-V by `shaders::msl_int64`; no other 64-bit atomic.
            int64_atomics_min_max: self.gpu.int64_min_max && cfg!(feature = "spirv-cross"),
            // A GPU draw count would need an indirect command buffer: no native call takes one.
            draw_indirect_count: false, vertex_buffers: true,
            // Rasterization rate maps scale regions of the target and need a resolve pass: not
            // the same thing as a shading rate, so neither is mapped.
            shading_rate: false, shading_rate_image: false,
            // Multiview is vertex amplification: as many views as the device amplifies to.
            max_views: (2..=MAX_VIEWS).take_while(|n| self.gpu.device.supportsVertexAmplificationCount(*n as usize)).last().unwrap_or(0),
            // Every GPU of the Metal 3 baseline has both.
            depth_clamp: true, conservative_rasterization: false, depth_bounds: false, occlusion_queries: true, pipeline_statistics: false, tessellation: false, density_map: false, frame_pacing: swapchain::frame_pacing(), cross_device_buffers: false }
    }
    fn timestamp_period_ns(&self) -> f64 {
        if self.gpu.timestamp_set.is_none() {
            return 0.0;
        }
        self.gpu.correlation.lock().unwrap().period(&self.gpu.device)
    }
    fn resolves_at_submit(&self) -> bool {
        true
    }
    #[allow(private_interfaces)]
    fn rays_indirect_args_access(&self) -> (crate::tracker::Access, crate::tracker::Stages) {
        // The patch kernel reads the arguments as a shader (spec 2026-12-02 §4.3, §5).
        (crate::tracker::Access::ShaderRead, crate::tracker::Stages::COMPUTE)
    }
    fn create_video_encoder(&self, desc: &crate::VideoEncoderDesc) -> Result<Arc<dyn super::VideoEncoderImpl>> {
        Ok(Arc::new(video::MetalVideoEncoder::new(self.gpu.clone(), desc)?))
    }
    fn create_video_decoder(&self, desc: &crate::VideoDecoderDesc) -> Result<Arc<dyn super::VideoDecoderImpl>> {
        Ok(Arc::new(video_decode::MetalVideoDecoder::new(self.gpu.clone(), desc)?))
    }

    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
        let store = self.gpu.device.newBufferWithLength_options(8 * count as usize, MTLResourceOptions::StorageModePrivate).ok_or_else(|| Error::Backend("unable to create the Metal timestamp store".into()))?;
        Ok(Arc::new(timestamps::MetalTimestamps { store }))
    }
    fn create_queries(&self, kind: crate::QueryKind, count: u32) -> Result<Arc<dyn super::QueriesImpl>> {
        if kind != crate::QueryKind::Occlusion {
            return Err(Error::Unsupported(format!("{kind:?} queries on the Metal backend")));
        }
        let results = self.gpu.device.newBufferWithLength_options(8 * count as usize, MTLResourceOptions::StorageModePrivate).ok_or_else(|| Error::Backend("unable to create the Metal query results".into()))?;
        Ok(Arc::new(command_list::MetalQueries { results }))
    }
    fn limits(&self) -> crate::Limits {
        // Apple7+ and Mac2 feature set tables, and the device's buffer and thread group sizes.
        // The slot counts are the argument tables of compushady's graphics pipelines
        // (`msl_graphics`), the smaller of the two layouts: any resource of a class binds below
        // the buffer count (textures go up to 64; compute pipelines take 29 buffers and 128
        // textures).
        use crate::backend::msl_graphics as slots;
        let d = &self.gpu.device;
        crate::Limits {
            max_texture_2d: 16384,
            max_texture_array_layers: 2048,
            max_buffer_size: d.maxBufferLength() as u64,
            // Buffers bind whole and MSL addresses them with 64-bit pointers, but HLSL's views
            // take 32-bit byte offsets and sizes (as on every backend).
            max_structured_buffer_range: (d.maxBufferLength() as u64).min(u32::MAX as u64),
            max_texel_buffer_elements: resource::MAX_TEXTURE_BUFFER_WIDTH as u32,
            max_constant_buffer_range: (d.maxBufferLength() as u64).min(u32::MAX as u64) as u32,
            max_color_targets: 8,
            max_color_target_bytes_per_sample: 64,
            max_compute_workgroup_size_x: d.maxThreadsPerThreadgroup().width as u32,
            // The Metal feature set tables state no limit: dispatches use 16 bits per dimension.
            max_compute_workgroups_per_dimension: 65535,
            max_srv_per_stage: slots::BUFFER_COUNT[1],
            max_uav_per_stage: slots::BUFFER_COUNT[2],
            max_samplers_per_stage: slots::SAMPLER_COUNT,
            // Covers constant buffers and the linear texture alignment of typed views.
            min_buffer_view_offset_alignment: 256,
        }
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
    fn export_native(&self) -> Result<crate::NativeDevice> {
        let g = &self.gpu;
        let mut handles = [0u64; 8];
        handles[0] = Retained::as_ptr(&g.device) as usize as u64;
        for (i, q) in g.queues.iter().enumerate() {
            handles[1 + i] = Retained::as_ptr(&q.queue) as usize as u64;
        }
        Ok(crate::NativeDevice { version: crate::NATIVE_VERSION, backend: crate::NATIVE_BACKEND_METAL, handles, features: 0, queue_lock: g.queue_lock.native() })
    }
    unsafe fn adopt_buffer(&self, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { resource::MetalResource::adopt_buffer(self.gpu.clone(), native, desc)? }))
    }
    unsafe fn import_texture(&self, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { resource::MetalResource::import_iosurface(self.gpu.clone(), shared, desc)? }))
    }
    fn create_shared_fence(&self, initial: u64) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(timeline::MetalTimeline::create(self.gpu.clone(), initial)?))
    }
    unsafe fn import_fence(&self, shared: &crate::SharedFence) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(unsafe { timeline::MetalTimeline::import(self.gpu.clone(), shared)? }))
    }
    fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.gpu.queue_wait_fence(q, fence, value)
    }
    fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.gpu.queue_signal_fence(q, fence, value)
    }
    unsafe fn adopt_texture(&self, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { resource::MetalResource::adopt_texture(self.gpu.clone(), native, desc)? }))
    }
    unsafe fn adopt_accel(&self, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { raytracing::MetalAccel::adopt(self.gpu.clone(), native, tlas)? }))
    }
    /// The queue lock, until the result drops: a recorded body and its settle tail are committed
    /// back to back (ruling R3). Each commit inside takes the queue's own `lock` after it, the
    /// order of every commit.
    fn hold_queue(&self, q: QueueIndex) -> Option<Box<dyn super::QueueHold + '_>> {
        self.gpu.queues.get(q)?;
        Some(Box::new(self.gpu.queue_lock.hold()))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(resource::MetalResource::new_texture(self.gpu.clone(), desc, heap)?))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        self::format_caps(&self.gpu.device, format)
    }
    /// Metal has one answer per device, not per format: every format that can be a target takes
    /// the counts the device supports.
    fn sample_counts(&self, format: Format) -> u32 {
        let caps = self::format_caps(&self.gpu.device, format);
        if !(caps.render || caps.depth) || format.is_planar() {
            return 0;
        }
        [2u32, 4, 8].into_iter().filter(|&n| self.gpu.device.supportsTextureSampleCount(n as usize)).fold(0, |m, n| m | n)
    }
    /// Apple's tables: the colour formats the core lets through (no integers, no depth) resolve
    /// on every family this backend runs on.
    fn can_resolve(&self, format: Format) -> bool {
        self::format_caps(&self.gpu.device, format).render
    }
    /// A colour attachment's resolve texture (`MTLStoreActionMultisampleResolve`): on Apple's
    /// GPUs the samples are averaged in tile memory.
    fn resolves_in_pass(&self) -> bool {
        true
    }
    fn memoryless_targets(&self) -> bool {
        supports_memoryless(&self.gpu.device)
    }
    /// Metal averages no integer format: a tile function copies sample zero out of tile memory
    /// as the pass ends, which needs tile shading (Apple GPUs from the A11 and M1).
    fn resolves_integer_in_pass(&self) -> bool {
        self.gpu.device.supportsFamily(MTLGPUFamily::Apple4)
    }
    /// `MTLMultisampleDepthResolveFilterSample0` (Apple GPUs from the A9, and Macs' Mac2 family).
    fn resolves_depth_in_pass(&self) -> bool {
        let d = &self.gpu.device;
        d.supportsFamily(MTLGPUFamily::Apple3) || d.supportsFamily(MTLGPUFamily::Mac2)
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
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
    fn create_blas(&self, desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        if !self.gpu.device.supportsRaytracing() {
            return Err(Error::Unsupported(format!("ray tracing on {}", self.info.name)));
        }
        Ok(Arc::new(raytracing::MetalAccel::new_blas(self.gpu.clone(), desc)?))
    }
    fn compact_blases(&self, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        raytracing::MetalAccel::compact(&self.gpu, blases)
    }
    fn trim_scratch(&self) -> Result<u64> {
        Ok(self.gpu.trim_scratch())
    }
    fn create_tlas(&self, desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        if !self.gpu.device.supportsRaytracing() {
            return Err(Error::Unsupported(format!("ray tracing on {}", self.info.name)));
        }
        Ok(Arc::new(raytracing::MetalAccel::new_tlas(self.gpu.clone(), desc)?))
    }
    fn create_tlas_instances(&self, max: u32) -> Result<Arc<dyn super::TlasInstancesImpl>> {
        if !self.gpu.device.supportsRaytracing() {
            return Err(Error::Unsupported(format!("ray tracing on {}", self.info.name)));
        }
        Ok(Arc::new(raytracing::MetalTlasInstances::new(&self.gpu, max)?))
    }
    unsafe fn create_swapchain(
        &self,
        _display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn SwapchainImpl>> {
        Ok(Arc::new(unsafe { swapchain::MetalSwapchain::new(self.gpu.clone(), window, desc)? }))
    }
    unsafe fn surface_formats(&self, _display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, crate::ColorSpace)>> {
        unsafe { swapchain::surface_formats(window) }
    }
    unsafe fn surface_present_modes(&self, _display: raw_window_handle::RawDisplayHandle, _window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        Ok(swapchain::surface_present_modes())
    }
    fn create_command_list(&self, desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::MetalCommandList::new(self.gpu.clone(), desc.kind as usize)?))
    }
}

/// The compute or copy queue (`QueueKind as usize`).
struct MetalQueue(QueueIndex);

impl super::QueueImpl for MetalQueue {
    fn index(&self) -> QueueIndex {
        self.0
    }
}

/// `write_tlas_transforms` on Metal (spec 2026-12-03-gpu-tlas-transforms §5.4): thread `i` reads
/// the row-major 3x4 transform `i` of `src` (bound at the user's offset) and writes it, as four
/// packed columns, over the transform of descriptor `first + i` (`Desc` is
/// `MTLAccelerationStructureUserIDInstanceDescriptor`: 68 bytes). The rest of the descriptor is
/// left as it is.
const TLAS_TRANSFORMS_MSL: &str = "#include <metal_stdlib>
using namespace metal;
struct Desc { packed_float3 columns[4]; uint options, mask, intersectionFunctionTableOffset, accelerationStructureIndex, userID; };
struct Params { uint first; uint count; };
kernel void cs_tlas_transforms(device const float* src [[buffer(0)]], device Desc* descs [[buffer(1)]],
                               constant Params& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= p.count) return;
    device const float* m = src + 12 * i;
    device Desc& d = descs[p.first + i];
    d.columns[0] = packed_float3(m[0], m[4], m[8]);
    d.columns[1] = packed_float3(m[1], m[5], m[9]);
    d.columns[2] = packed_float3(m[2], m[6], m[10]);
    d.columns[3] = packed_float3(m[3], m[7], m[11]);
}
";

/// dispatch_rays_indirect's patch kernel (spec 2026-12-02 §4.3) for an emulated RayTracer of
/// `threads` per threadgroup: from the user's 3 x u32, the `b1023` constants (bytes 0..16 of the
/// slot) and the threadgroup counts, rounded up without overflow (bytes 16..28).
fn rays_patch_source([tx, ty, tz]: [usize; 3]) -> String {
    format!(
        "#include <metal_stdlib>\nusing namespace metal;\n\
         kernel void cs_rays_patch(device const uint* args [[buffer(0)]], device uint* slot [[buffer(1)]]) {{\n\
         uint w = args[0], h = args[1], d = args[2];\n\
         slot[0] = w; slot[1] = h; slot[2] = d; slot[3] = 0;\n\
         slot[4] = w / {tx}u + (w % {tx}u != 0u ? 1u : 0u);\n\
         slot[5] = h / {ty}u + (h % {ty}u != 0u ? 1u : 0u);\n\
         slot[6] = d / {tz}u + (d % {tz}u != 0u ? 1u : 0u);\n\
         }}\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn instance_descriptors_are_68_bytes() {
        // The stride of the descriptor buffers and of `TLAS_TRANSFORMS_MSL`'s `Desc`.
        assert_eq!(raytracing::DESCRIPTOR_BYTES, 68);
        assert!(TLAS_TRANSFORMS_MSL.contains("struct Desc { packed_float3 columns[4]; uint options, mask, intersectionFunctionTableOffset, accelerationStructureIndex, userID; };"));
    }

    #[test]
    fn rays_patch_divides_by_the_threadgroup_size() {
        let s = rays_patch_source([8, 8, 1]);
        assert!(s.contains("kernel void cs_rays_patch("), "{s}");
        assert!(s.contains("slot[4] = w / 8u + (w % 8u != 0u ? 1u : 0u);"), "{s}");
        assert!(s.contains("slot[5] = h / 8u + (h % 8u != 0u ? 1u : 0u);"), "{s}");
        assert!(s.contains("slot[6] = d / 1u + (d % 1u != 0u ? 1u : 0u);"), "{s}");
    }

    #[test]
    fn the_faulted_encoder_gives_the_stack_and_the_last_completed_its_end() {
        use EncoderState::*;
        let seqs = [(2, 2), (3, 5), (6, 6)];
        assert_eq!(reached(&[Completed, Faulted, Affected], &seqs), (Some(3), Some(2)));
        assert_eq!(reached(&[Completed, Completed, Affected], &seqs), (Some(6), Some(5)));
        assert_eq!(reached(&[Pending, Pending, Pending], &seqs), (None, None));
        // A flush blit in the middle (review I-4): it has its own entry, so the encoder after it
        // still lines up with its state.
        let seqs = [(2, 2), (3, 3), (3, 5)];
        assert_eq!(reached(&[Completed, Completed, Faulted], &seqs), (Some(3), Some(3)));
        // More states than entries (an encoder compushady failed to note) maps nothing past the end.
        assert_eq!(reached(&[Completed, Completed, Completed, Faulted], &seqs), (None, Some(5)));
    }

    /// Apply `replaces` to `(list, faulted, trailing)` reports in arrival order: the kept list.
    fn keep(reports: &[(u64, bool, bool)]) -> u64 {
        let mut kept: Option<Failure> = None;
        for &(list, faulted, trailing) in reports {
            if replaces(kept.as_ref(), faulted, trailing) {
                kept = Some(Failure { info: crate::backend::LostInfo { list: Some(list), ..Default::default() }, faulted, trailing });
            }
        }
        kept.and_then(|k| k.info.list).unwrap()
    }

    #[test]
    fn the_faulting_list_main_buffer_wins_whatever_the_order() {
        // (list, faulted, trailing). A victim (affected or pending encoders only), then the
        // faulter, and the other way round.
        assert_eq!(keep(&[(1, false, false), (2, true, false)]), 2);
        assert_eq!(keep(&[(2, true, false), (1, false, false)]), 2);
        // A list's trailing command buffer, then its own (or another list's), and the reverse.
        assert_eq!(keep(&[(1, false, true), (2, false, false)]), 2);
        assert_eq!(keep(&[(2, false, false), (1, false, true)]), 2);
        // A trailing buffer never displaces a main one, even a victim's.
        assert_eq!(keep(&[(1, false, false), (2, false, true), (3, false, true)]), 1);
        // Two victims (or two faulters): the first stays.
        assert_eq!(keep(&[(1, false, false), (2, false, false)]), 1);
        assert_eq!(keep(&[(1, true, false), (2, true, false)]), 1);
    }

    #[test]
    fn a_sweep_keeps_the_faulter_before_the_victim_report_freezes() {
        // Frame 1 faulted, frame 2 failed as a victim. The wait on frame 2 sweeps the recent
        // command buffers (frame 1 then frame 2) before its own report: frame 1 is kept although
        // its completed handler has not run, and also when frame 2's handler came first.
        assert_eq!(keep(&[(1, true, false), (2, false, false), (2, false, false)]), 1);
        assert_eq!(keep(&[(2, false, false), (1, true, false), (2, false, false)]), 1);
        // Two victims (a timeout): the earliest committed one.
        assert_eq!(keep(&[(1, false, false), (2, false, false), (2, false, false)]), 1);
    }

    #[test]
    fn the_recent_ring_drops_succeeded_and_old_entries() {
        // (id, succeeded)
        let mut ring = std::collections::VecDeque::new();
        let ok = |e: &(u32, bool)| e.1;
        push_recent(&mut ring, (1, true), ok);
        push_recent(&mut ring, (2, false), ok);
        // 1 succeeded: it goes; 2 (failed, or still running) stays, and so does what follows it.
        push_recent(&mut ring, (3, true), ok);
        assert_eq!(ring.iter().map(|e| e.0).collect::<Vec<_>>(), [2, 3]);
        for id in 4..4 + MAX_RECENT as u32 {
            push_recent(&mut ring, (id, false), ok);
        }
        assert_eq!(ring.len(), MAX_RECENT);
        assert_eq!(ring.front().unwrap().0, 4);
    }
}

#[cfg(test)]
mod queue_lock_tests {
    /// Every commit holds the queue lock (spec 2026-12-08-native-adopt §4.1): the function that
    /// commits takes it.
    #[test]
    fn every_commit_holds_the_lock() {
        for (name, src) in [
            ("mod.rs", include_str!("mod.rs")),
            ("command_list.rs", include_str!("command_list.rs")),
            ("swapchain.rs", include_str!("swapchain.rs")),
            ("resource.rs", include_str!("resource.rs")),
            ("video.rs", include_str!("video.rs")),
            ("video_decode.rs", include_str!("video_decode.rs")),
            ("timestamps.rs", include_str!("timestamps.rs")),
        ] {
            let lines: Vec<&str> = src.lines().collect();
            for (i, l) in lines.iter().enumerate() {
                if l.trim_start().starts_with("//") || l.contains('"') || !l.contains(".commit()") {
                    continue;
                }
                let start = lines[..i].iter().rposition(|p| p.contains("fn ")).unwrap_or(0);
                assert!(lines[start..i].iter().any(|p| p.contains("queue_lock.hold()")), "{name}:{} commits without the queue lock", i + 1);
            }
        }
    }
}

/// `Gpu::sample_zero_pipeline`'s tile function: colour target `index` (an integer `format`),
/// sample zero of each pixel into tile texture 0. A tile's threads are its pixels, at the
/// pass's own coordinates; those past the texture's edge write nothing.
fn sample_zero_source(index: usize, format: Format) -> Result<String> {
    let name = format.name().unwrap_or("?");
    let scalar = if name.ends_with("_UINT") { "uint" } else if name.ends_with("_SINT") { "int" } else {
        return Err(Error::Value(format!("an integer resolve of {name}")));
    };
    let channels = name.split('_').next().unwrap_or("").chars().filter(|c| matches!(c, 'R' | 'G' | 'B' | 'A')).count().clamp(1, 4);
    let (member, widen) = match channels {
        1 => (scalar.to_string(), format!("{scalar}4(b.v, 0, 0, 0)")),
        2 => (format!("{scalar}2"), format!("{scalar}4(b.v, 0, 0)")),
        3 => (format!("{scalar}3"), format!("{scalar}4(b.v, 0)")),
        _ => (format!("{scalar}4"), "b.v".to_string()),
    };
    Ok(format!(
        r#"#include <metal_stdlib>
using namespace metal;
struct Block {{ {member} v [[color({index})]]; }};
kernel void cs_sample_zero(imageblock<Block, imageblock_layout_implicit> block,
                           texture2d<{scalar}, access::write> dst [[texture(0)]],
                           ushort2 local [[thread_position_in_threadgroup]],
                           uint2 pixel [[thread_position_in_grid]]) {{
    if (pixel.x >= dst.get_width() || pixel.y >= dst.get_height()) return;
    Block b = block.read(local, 0, imageblock_data_rate::sample);
    dst.write({widen}, pixel);
}}
"#
    ))
}
