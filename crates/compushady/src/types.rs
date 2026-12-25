use crate::format::Format;

/// Where a resource's memory lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum HeapType {
    /// GPU memory (fastest for shaders, not CPU visible).
    #[default]
    Default = 0,
    /// CPU memory optimized for writing and copying to the GPU (staging).
    Upload = 1,
    /// CPU memory optimized for reading back GPU results.
    Readback = 2,
}

impl HeapType {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Default),
            1 => Some(Self::Upload),
            2 => Some(Self::Readback),
            _ => None,
        }
    }
}

/// The kind of shader blob a backend consumes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ShaderBinaryType {
    Dxil = 0,
    Spirv = 1,
    Dxbc = 2,
    Msl = 3,
    Glsl = 4,
    Wgsl = 5,
}

impl ShaderBinaryType {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::Dxil,
            1 => Self::Spirv,
            2 => Self::Dxbc,
            3 => Self::Msl,
            4 => Self::Glsl,
            5 => Self::Wgsl,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum Filter {
    #[default]
    Point = 0,
    Linear = 1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum AddressMode {
    #[default]
    Wrap = 0,
    Mirror = 1,
    Clamp = 2,
    Border = 3,
}

/// Information about a GPU (fields match the historical Python `Device` object).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceInfo {
    pub name: String,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub vendor_id: u32,
    pub device_id: u32,
    pub is_hardware: bool,
    pub is_discrete: bool,
    /// The adapter's LUID (locally unique identifier) as D3D12, DXGI, D3D11 and Vulkan
    /// (`VkPhysicalDeviceIDProperties::deviceLUID`) report it: the same GPU has the same LUID
    /// in every API, so it picks the device on the GPU of another API's device (an OpenXR
    /// runtime's, a D3D11 swapchain's). The bytes of the Windows `LUID` struct (`LowPart` then
    /// `HighPart`, little endian). D3D12: `DXGI_ADAPTER_DESC1::AdapterLuid`; Vulkan: `deviceLUID`
    /// where `deviceLUIDValid` (Windows drivers; Linux drivers rarely have one); Metal: the
    /// device's `registryID`, little endian (what MoltenVK reports as the LUID). `None` where there is none (WebGPU).
    pub luid: Option<[u8; 8]>,
}

/// Optional features a device may expose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capabilities {
    /// Compute pipelines (`Compute`): every backend but WebGL2, which only rasterizes.
    pub compute: bool,
    pub heaps: bool,
    pub sparse: bool,
    pub bindless: bool,
    pub push_constants: bool,
    pub typed_buffers: bool,
    pub texture1d: bool,
    pub swapchain: bool,
    /// Hardware ray tracing: acceleration structures and inline ray queries (`RayQuery`).
    pub raytracing: bool,
    /// Ray tracing pipelines ([`RayTracer`](crate::RayTracer): raygen/miss/hit shaders, `TraceRay`).
    pub raytracing_pipeline: bool,
    /// Opacity micromaps ([`Micromap`](crate::Micromap): `VK_EXT_opacity_micromap`, or DXR 1.2
    /// on D3D12).
    pub opacity_micromap: bool,
    /// Cluster acceleration structures ([`Clusters`](crate::Clusters):
    /// `VK_NV_cluster_acceleration_structure`).
    pub cluster_acceleration: bool,
    /// Shader Execution Reordering: `dx::MaybeReorderThread(hint, bits)` in a ray generation
    /// shader regroups threads by `hint` (VK_EXT_ray_tracing_invocation_reorder or its NV
    /// twin; on D3D12 Shader Model 6.9, through the Agility SDK: `COMPUSHADY_D3D12_SDK`). Every
    /// backend compiles the call; without this it does nothing.
    pub shader_execution_reordering: bool,
    /// Ray tracing libraries' `dx::HitObject` uses the device's own hit objects: Vulkan with
    /// VK_EXT_ray_tracing_invocation_reorder or its NV twin, D3D12 with Shader Model 6.9 (the
    /// Agility SDK). `dx::MaybeReorderThread(hit)` regroups threads where
    /// `shader_execution_reordering` is true too. Without this the library still runs, and
    /// `dx::HitObject::Invoke` traces the ray; on Vulkan and D3D12 a library that queries its hit
    /// objects then takes no any hit or intersection shaders (`Error::Unsupported`).
    pub hit_objects: bool,
    /// Graphics pipelines ([`Rasterizer`](crate::Rasterizer)).
    pub rasterizer: bool,
    /// Mesh pipelines ([`Device::create_mesh_rasterizer`](crate::Device::create_mesh_rasterizer)):
    /// mesh shaders with optional amplification (task) shaders. Limits in
    /// [`Device::mesh_shader_limits`](crate::Device::mesh_shader_limits).
    pub mesh_shader: bool,
    /// Dual-source blending (`BlendFactor::Src1*`).
    pub dual_source_blending: bool,
    /// Shaders compiled with `CompileOptions::enable_16bit_types` run (D3D12:
    /// `Native16BitShaderOpsSupported`; Vulkan: `shaderFloat16`, `shaderInt16`,
    /// `storageBuffer16BitAccess` and `uniformAndStorageBuffer16BitAccess`, enabled at device
    /// creation; Metal: always; WebGPU: `shader-f16`).
    pub shader_16bit: bool,
    /// GPU timestamps ([`Device::create_timestamps`](crate::Device::create_timestamps)).
    pub timestamps: bool,
    /// Reusable command lists: [`Device::create_reusable_command_list`](crate::Device::create_reusable_command_list),
    /// [`CommandList::finish`](crate::CommandList::finish) and
    /// [`Device::submit_recorded`](crate::Device::submit_recorded). Every backend has them;
    /// [`RecordedList`](crate::RecordedList) says how each one submits a recorded list.
    pub reusable_lists: bool,
    /// Atomic operations on 64-bit integers in storage buffers. Byte-address buffers only on
    /// D3D12 (DXC can't compile them correctly to SPIR-V). D3D12: shader model 6.6,
    /// Int64ShaderOps and 64-bit atomics on descriptor-heap resources. Vulkan: shaderInt64 and
    /// shaderBufferInt64Atomics. Never on Metal, MoltenVK or WebGPU.
    /// A shader that needs it is refused with `Error::Unsupported` where it is missing.
    pub int64_atomics: bool,
    /// `int64_atomics`, and on group-shared memory too.
    pub int64_atomics_shared: bool,
    /// Unsigned 64-bit integer atomic min and max on storage buffers whose original value is not
    /// read (HLSL `InterlockedMin`/`InterlockedMax` on `RWStructuredBuffer<uint64_t>` without the
    /// third argument, WGSL `atomicMin`/`atomicMax` on `u64` unused). True wherever
    /// `int64_atomics` is, and on Metal from Apple8 GPUs (M2) with MSL 3.1, where they are the
    /// only 64-bit atomics (Metal has no signed 64-bit atomics).
    pub int64_atomics_min_max: bool,
    /// [`QueueKind::Compute`] runs concurrently with the main queue (where it doesn't, the
    /// compute queue aliases the main one: same API and results, no overlap).
    pub async_compute: bool,
    /// [`QueueKind::Copy`] runs concurrently with the main queue (where it doesn't, it aliases
    /// another queue).
    pub copy_queue: bool,
    /// Copy lists can write and resolve timestamps. Where the copy queue aliases the main one,
    /// it equals `timestamps`.
    pub copy_timestamps: bool,
    /// Dynamic constant buffers: `dynamic_cbv` on pipeline descriptions and
    /// [`CommandList::set_dynamic_offsets`](crate::CommandList::set_dynamic_offsets) (spec
    /// docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §4).
    pub dynamic_constant_buffers: bool,
    /// Acceleration structures (TLAS) in a [`DescriptorHeap`](crate::DescriptorHeap)
    /// (`add_srv`, read as `ResourceDescriptorHeap[i]`) and in bindless slots (spec
    /// docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §6). D3D12 with ray tracing;
    /// Vulkan where the device takes them in its mutable descriptors (NVIDIA does, RADV in Mesa
    /// 26 does not); Metal with ray tracing and tier 2 argument buffers (bindless slots only: it
    /// has no descriptor heaps); never on WebGPU. Where it is false, `add_srv` of an acceleration
    /// structure is `Error::Unsupported`, and so is one in a bindless pipeline.
    pub heap_acceleration_structures: bool,
    /// Buffers and textures created `shared` export their memory as an OS handle
    /// ([`Resource::export_shared`](crate::Resource::export_shared)) and such handles are
    /// imported ([`Device::import_buffer`](crate::Device::import_buffer)). D3D12; Vulkan with
    /// `VK_KHR_external_memory_win32` (Windows) or `VK_KHR_external_memory_fd`; never on Metal
    /// or WebGPU.
    pub shared_memory: bool,
    /// Timeline fences are shared with other devices and APIs: created exportable
    /// ([`Device::create_shared_fence`](crate::Device::create_shared_fence)) or imported
    /// ([`Device::import_fence`](crate::Device::import_fence)), and queues wait for and signal
    /// their values on the GPU. D3D12 (D3D12 and D3D11 fences); Vulkan with timeline semaphores
    /// and `VK_KHR_external_semaphore_win32` (Windows) or `VK_KHR_external_semaphore_fd`; never
    /// on Metal or WebGPU.
    pub shared_fences: bool,
    /// Indirect draws take their draw count from a GPU buffer ([`DrawIndirect::count`](crate::DrawIndirect::count)):
    /// always on D3D12 (`ExecuteIndirect`), Vulkan with `VK_KHR_draw_indirect_count` (core in
    /// 1.2), never on Metal or in browsers. Where it is false a draw with a count is
    /// `Error::Unsupported`. Indirect dispatches, draws and multi-draws without a count work on
    /// every backend.
    pub draw_indirect_count: bool,
    /// Pipelines read vertex buffers through the GPU's vertex fetch
    /// ([`RasterizerDesc::vertex_buffers`](crate::RasterizerDesc::vertex_buffers),
    /// [`CommandList::set_vertex_buffer`](crate::CommandList::set_vertex_buffer)). Every backend
    /// has them. On D3D12 an input of HLSL has the location DXC's SPIR-V gives it: its place
    /// among the inputs that are not system values, or `n` when all of them are `TEXCOORDn`.
    pub vertex_buffers: bool,
    /// Draws take a shading rate ([`CommandList::set_shading_rate`](crate::CommandList::set_shading_rate),
    /// [`Rasterizer::draw_shaded`](crate::Rasterizer::draw_shaded)): one pixel shader invocation
    /// for a block of pixels. D3D12 with variable rate shading tier 1, Vulkan with
    /// `VK_KHR_fragment_shading_rate` (`pipelineFragmentShadingRate`); never on Metal (its
    /// rasterization rate maps are another mechanism) or WebGPU. The rates are in
    /// [`Device::shading_rate_limits`](crate::Device::shading_rate_limits).
    pub shading_rate: bool,
    /// A render pass takes a shading rate image
    /// ([`RenderPassDesc::shading_rate`](crate::RenderPassDesc::shading_rate)): a rate per tile
    /// of the targets. D3D12 with variable rate shading tier 2, Vulkan with
    /// `attachmentFragmentShadingRate` and dynamic rendering. Never without `shading_rate`.
    pub shading_rate_image: bool,
    /// The most views one draw renders to (multiview: a render pass on the slices of 2D array
    /// targets, a pipeline with [`RasterizerDesc::views`](crate::RasterizerDesc::views), the
    /// shader reading `SV_ViewID`). 0: none. D3D12 with view instancing (4), Vulkan with
    /// `multiview` (the device's `maxMultiviewViewCount`), Metal with vertex amplification
    /// (what `supportsVertexAmplificationCount:` takes, up to 8).
    pub max_views: u32,
    /// Pipelines can clamp depth instead of clipping at the near and far planes
    /// ([`RasterizerDesc::depth_clamp`](crate::RasterizerDesc::depth_clamp)): D3D12, Metal, Vulkan
    /// with `depthClamp`, WebGPU with `depth-clip-control`.
    pub depth_clamp: bool,
    /// Pipelines can draw every pixel a triangle touches
    /// ([`RasterizerDesc::conservative`](crate::RasterizerDesc::conservative)): D3D12 with a
    /// conservative rasterization tier (tier 1 can draw pixels up to half a pixel away from the
    /// triangle and can drop triangles that are degenerate once snapped to the subpixel grid),
    /// Vulkan with `VK_EXT_conservative_rasterization`. Never on Metal or WebGPU.
    pub conservative_rasterization: bool,
    /// The depth bounds test ([`RasterizerDesc::depth_bounds`](crate::RasterizerDesc::depth_bounds)
    /// and [`CommandList::set_depth_bounds`](crate::CommandList::set_depth_bounds)): D3D12 with
    /// `DepthBoundsTestSupported`, Vulkan with `depthBounds`.
    pub depth_bounds: bool,
    /// Occlusion queries ([`Device::create_queries`](crate::Device::create_queries) with
    /// [`QueryKind::Occlusion`](crate::QueryKind::Occlusion)): D3D12, Vulkan and Metal.
    pub occlusion_queries: bool,
    /// Pipeline statistics queries
    /// ([`QueryKind::PipelineStatistics`](crate::QueryKind::PipelineStatistics)): D3D12, and
    /// Vulkan with `pipelineStatisticsQuery`.
    pub pipeline_statistics: bool,
    /// Tessellation pipelines
    /// ([`Device::create_tessellation_rasterizer`](crate::Device::create_tessellation_rasterizer)):
    /// D3D12, and Vulkan with `tessellationShader`.
    pub tessellation: bool,
    /// Fragment density maps: foveated rendering on tile-based mobile GPUs
    /// ([`Device::create_density_map`](crate::Device::create_density_map)). Vulkan with
    /// `VK_EXT_fragment_density_map` (Quest headsets, most Adreno and Mali devices); desktop
    /// GPUs have variable rate shading instead (`shading_rate_image`).
    pub density_map: bool,
    /// Swapchains can pace frames ([`SwapchainDesc::frame_latency`](crate::SwapchainDesc::frame_latency)):
    /// D3D12 (waitable swapchains), Vulkan with `VK_KHR_present_wait`, and Metal.
    pub frame_pacing: bool,
    /// The device takes part in buffers several GPUs share
    /// ([`Device::create_cross_device_buffer`](crate::Device::create_cross_device_buffer)): Vulkan
    /// with `VK_EXT_external_memory_host` and timeline semaphores.
    pub cross_device_buffers: bool,
}

impl Capabilities {
    /// Every yes-or-no feature by its field name. A new field does not compile until it is here.
    pub fn features(&self) -> impl Iterator<Item = (&'static str, bool)> + use<> {
        let Capabilities {
            compute,
            heaps,
            sparse,
            bindless,
            push_constants,
            typed_buffers,
            texture1d,
            swapchain,
            raytracing,
            raytracing_pipeline,
            opacity_micromap,
            cluster_acceleration,
            shader_execution_reordering,
            hit_objects,
            rasterizer,
            mesh_shader,
            dual_source_blending,
            shader_16bit,
            timestamps,
            reusable_lists,
            int64_atomics,
            int64_atomics_shared,
            int64_atomics_min_max,
            async_compute,
            copy_queue,
            copy_timestamps,
            dynamic_constant_buffers,
            heap_acceleration_structures,
            shared_memory,
            shared_fences,
            draw_indirect_count,
            vertex_buffers,
            shading_rate,
            shading_rate_image,
            depth_clamp,
            conservative_rasterization,
            depth_bounds,
            occlusion_queries,
            pipeline_statistics,
            tessellation,
            density_map,
            frame_pacing,
            cross_device_buffers,
            max_views: _,
        } = *self;
        [
            ("compute", compute),
            ("heaps", heaps),
            ("sparse", sparse),
            ("bindless", bindless),
            ("push_constants", push_constants),
            ("typed_buffers", typed_buffers),
            ("texture1d", texture1d),
            ("swapchain", swapchain),
            ("raytracing", raytracing),
            ("raytracing_pipeline", raytracing_pipeline),
            ("opacity_micromap", opacity_micromap),
            ("cluster_acceleration", cluster_acceleration),
            ("shader_execution_reordering", shader_execution_reordering),
            ("hit_objects", hit_objects),
            ("rasterizer", rasterizer),
            ("mesh_shader", mesh_shader),
            ("dual_source_blending", dual_source_blending),
            ("shader_16bit", shader_16bit),
            ("timestamps", timestamps),
            ("reusable_lists", reusable_lists),
            ("int64_atomics", int64_atomics),
            ("int64_atomics_shared", int64_atomics_shared),
            ("int64_atomics_min_max", int64_atomics_min_max),
            ("async_compute", async_compute),
            ("copy_queue", copy_queue),
            ("copy_timestamps", copy_timestamps),
            ("dynamic_constant_buffers", dynamic_constant_buffers),
            ("heap_acceleration_structures", heap_acceleration_structures),
            ("shared_memory", shared_memory),
            ("shared_fences", shared_fences),
            ("draw_indirect_count", draw_indirect_count),
            ("vertex_buffers", vertex_buffers),
            ("shading_rate", shading_rate),
            ("shading_rate_image", shading_rate_image),
            ("depth_clamp", depth_clamp),
            ("conservative_rasterization", conservative_rasterization),
            ("depth_bounds", depth_bounds),
            ("occlusion_queries", occlusion_queries),
            ("pipeline_statistics", pipeline_statistics),
            ("tessellation", tessellation),
            ("density_map", density_map),
            ("frame_pacing", frame_pacing),
            ("cross_device_buffers", cross_device_buffers),
        ]
        .into_iter()
    }

    /// The feature of a name (a field's, as `"raytracing"`); `None` for an unknown name.
    pub fn feature(&self, name: &str) -> Option<bool> {
        self.features().find(|(n, _)| *n == name).map(|(_, has)| has)
    }

    /// What `required` asks for and these lack: field names, `"max_views"` when fewer.
    pub fn missing(&self, required: &Capabilities) -> Vec<&'static str> {
        let mut missing: Vec<_> = self.features().zip(required.features()).filter(|((_, has), (_, wanted))| *wanted && !has).map(|((n, _), _)| n).collect();
        if self.max_views < required.max_views {
            missing.push("max_views");
        }
        missing
    }
}

/// Most dynamic constant buffers a pipeline can have (`dynamic_cbv` of the pipeline
/// descriptions): what fits D3D12's root signature and Vulkan's guaranteed
/// `maxDescriptorSetUniformBuffersDynamic`.
pub const MAX_DYNAMIC_CBV: usize = 8;

/// Dynamic constant-buffer offsets ([`CommandList::set_dynamic_offsets`](crate::CommandList::set_dynamic_offsets))
/// are multiples of this many bytes (D3D12's CBV placement; it covers every Vulkan device's
/// `minUniformBufferOffsetAlignment`, Metal and WebGPU).
pub const DYNAMIC_OFFSET_ALIGNMENT: u32 = 256;

/// The kind of a device queue and of the command lists submitted to it (spec
/// docs/superpowers/specs/2026-12-02-async-queues-design.md §3).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum QueueKind {
    /// Everything: render passes, draws, dispatches, ray tracing, copies. Presents run here.
    #[default]
    Main = 0,
    /// Dispatches, ray tracing, acceleration-structure builds and copies.
    Compute = 1,
    /// Copies only.
    Copy = 2,
}

impl QueueKind {
    /// Every kind, in index order.
    pub const ALL: [QueueKind; 3] = [QueueKind::Main, QueueKind::Compute, QueueKind::Copy];

    /// The kind's lower-case name.
    pub fn name(self) -> &'static str {
        match self {
            QueueKind::Main => "main",
            QueueKind::Compute => "compute",
            QueueKind::Copy => "copy",
        }
    }
}

/// How an operation on a heap or bindless pipeline accesses a resource it reaches through the
/// heap or its bindless arrays ([`CommandList::heap_accesses`](crate::CommandList::heap_accesses),
/// spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §3.1). The tracker records
/// `Read` as a shader read (an acceleration-structure read for a TLAS, with its BLASes), and
/// `Write` and `ReadWrite` as a storage (UAV) access.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum HeapAccess {
    /// The operation only reads the resource (SRV, CBV, or a TLAS it traces).
    Read = 0,
    /// The operation writes the resource (UAV). Tracked like `ReadWrite`, as a storage access.
    Write = 1,
    /// The operation reads and writes the resource (UAV).
    ReadWrite = 2,
}

/// Sizes and counts a renderer needs to plan around ([`Device::limits`](crate::Device::limits)).
/// Never zero. The per-stage slot counts are what compushady's own pipeline layouts give (D3D12
/// root signature ranges, Vulkan descriptor set layouts, Metal argument tables), not the
/// device's maximums; see the limits addendum of the formats, views and samplers spec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Largest width or height of a 2D texture.
    pub max_texture_2d: u32,
    /// Largest array layer count of a texture.
    pub max_texture_array_layers: u32,
    /// Largest buffer, in bytes. A buffer this big can be created, copied, used for vertices,
    /// indices or indirect arguments, but its SRV and UAV views are limited by
    /// `max_structured_buffer_range` and `max_texel_buffer_elements`.
    pub max_buffer_size: u64,
    /// Largest SRV or UAV of a buffer, in bytes: `StructuredBuffer` (the whole elements, `size`
    /// rounded down to the stride), `ByteAddressBuffer` (`size` rounded down to 4 bytes) and
    /// typed `Buffer<T>` views (the whole texels). At most 2^32 - 1 on every backend: HLSL
    /// addresses these views with 32-bit byte offsets and element counts. Binding a bigger
    /// view is refused with `Error::Value`; the buffer itself can be bigger.
    pub max_structured_buffer_range: u64,
    /// Largest typed buffer (`Buffer<T>`, `RWBuffer<T>`) SRV or UAV, in texels (`size` divided
    /// by the format's pixel size). Typed views are also limited to
    /// `max_structured_buffer_range` bytes. Binding a bigger view is refused with
    /// `Error::Value`.
    pub max_texel_buffer_elements: u32,
    /// Bytes of a buffer a CBV shows. A bigger buffer is bound as a CBV of its first
    /// `max_constant_buffer_range` bytes: a shader cannot address more (an HLSL `cbuffer` holds
    /// at most 4096 vectors, 64 KiB).
    pub max_constant_buffer_range: u32,
    /// Colour targets of a render pass or graphics pipeline.
    pub max_color_targets: u32,
    /// Bytes per pixel the colour targets of a pass add up to.
    pub max_color_target_bytes_per_sample: u32,
    /// Largest `numthreads` x.
    pub max_compute_workgroup_size_x: u32,
    /// Largest dispatch, in thread groups, along one dimension.
    pub max_compute_workgroups_per_dimension: u32,
    /// SRV slots (`t#`) a pipeline binds, per shader stage.
    pub max_srv_per_stage: u32,
    /// UAV slots (`u#`) a pipeline binds, per shader stage.
    pub max_uav_per_stage: u32,
    /// Sampler slots (`s#`) a pipeline binds, per shader stage.
    pub max_samplers_per_stage: u32,
    /// The `offset` of a buffer view ([`Resource::buffer_view`](crate::Resource::buffer_view))
    /// is a multiple of this many bytes, on top of what its kind needs (16 for raw views, the
    /// stride, the texel size, 256 where it is bound as a CBV). A power of two, at least 16:
    /// D3D12 16; Vulkan the largest of 16 and `minStorageBufferOffsetAlignment`,
    /// `minUniformBufferOffsetAlignment` and `minTexelBufferOffsetAlignment`; Metal and WebGPU 256.
    pub min_buffer_view_offset_alignment: u64,
}

/// What a device can do with a format (spec §5). An unknown format has every field false.
/// For planar formats the fields describe the plane views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FormatCaps {
    /// SRV binding and `Load`.
    pub sampled: bool,
    /// Linear filtering.
    pub filterable: bool,
    /// UAV writes.
    pub storage: bool,
    /// UAV typed loads.
    pub storage_read_write: bool,
    /// Colour target.
    pub render: bool,
    pub blend: bool,
    /// Depth target.
    pub depth: bool,
    pub copy: bool,
}

/// Limits of mesh pipelines (D3D12: the fixed values of the spec; Vulkan:
/// `VkPhysicalDeviceMeshShaderPropertiesEXT`; Metal: the feature set tables).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshShaderLimits {
    /// Threads in an amplification or mesh thread group (the smaller of the two).
    pub max_threads_per_group: u32,
    pub max_output_vertices: u32,
    pub max_output_primitives: u32,
    /// Bytes an amplification shader can pass to its mesh shaders.
    pub max_payload_size: u32,
    /// Thread groups per dimension of a `dispatch_mesh`.
    pub max_groups_per_dimension: [u32; 3],
    /// Thread groups of a `dispatch_mesh` (x * y * z) and of an amplification group's `DispatchMesh`.
    pub max_groups_total: u32,
    /// [`DispatchMeshIndirect::count`](crate::DispatchMeshIndirect::count) is supported.
    pub indirect_count: bool,
}

/// How many pixels one pixel shader invocation shades: `R2x1` is two pixels wide and one high.
/// Coarse pixels get one colour; depth and coverage stay per pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ShadingRate {
    #[default]
    R1x1,
    R1x2,
    R2x1,
    R2x2,
    R2x4,
    R4x2,
    R4x4,
}

impl ShadingRate {
    pub const ALL: [ShadingRate; 7] = [Self::R1x1, Self::R1x2, Self::R2x1, Self::R2x2, Self::R2x4, Self::R4x2, Self::R4x4];

    /// Width and height in pixels of what one invocation shades.
    pub fn size(self) -> (u32, u32) {
        match self {
            Self::R1x1 => (1, 1),
            Self::R1x2 => (1, 2),
            Self::R2x1 => (2, 1),
            Self::R2x2 => (2, 2),
            Self::R2x4 => (2, 4),
            Self::R4x2 => (4, 2),
            Self::R4x4 => (4, 4),
        }
    }

    /// The rate of a `width` x `height` block, if it is one.
    pub fn from_size(width: u32, height: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.size() == (width, height))
    }

    /// The byte that stands for this rate in a shading rate image
    /// ([`Device::create_shading_rate_image`](crate::Device::create_shading_rate_image)):
    /// `log2(width) << 2 | log2(height)`, which is both `D3D12_SHADING_RATE` and the texel
    /// layout of a `VK_KHR_fragment_shading_rate` attachment.
    pub fn image_value(self) -> u8 {
        let (w, h) = self.size();
        (w.trailing_zeros() << 2 | h.trailing_zeros()) as u8
    }

    /// The rate a shading rate image byte stands for.
    pub fn from_image_value(value: u8) -> Option<Self> {
        Self::ALL.into_iter().find(|r| r.image_value() == value)
    }

    /// Its position in [`ShadingRate::ALL`] (the number the C API and Python use).
    pub fn index(self) -> u32 {
        Self::ALL.iter().position(|r| *r == self).unwrap() as u32
    }
}

/// The format of a density map ([`Device::create_density_map`](crate::Device::create_density_map)):
/// red is the horizontal density of a region, green the vertical one, 1.0 (255) full resolution.
pub const DENSITY_MAP_FORMAT: crate::Format = crate::Format::R8G8_UNORM;

/// What fragment density maps can do on a device
/// ([`Device::density_map_limits`](crate::Device::density_map_limits)).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DensityMapLimits {
    /// The smallest region of the targets a texel of a map may cover, in pixels (width, height).
    pub min_texel_size: (u32, u32),
    /// The largest region of the targets a texel of a map may cover.
    pub max_texel_size: (u32, u32),
    /// Any texture can be a target of a pass with a density map. Without it (most mobile
    /// GPUs) the targets are subsampled textures
    /// ([`TextureDesc::subsampled`](crate::TextureDesc::subsampled)): the device keeps them
    /// at the densities they were drawn with.
    pub plain_targets: bool,
}

impl DensityMapLimits {
    /// The smallest map (width, height in texels) for targets of `width` x `height` pixels.
    pub fn min_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(self.max_texel_size.0.max(1)).max(1), height.div_ceil(self.max_texel_size.1.max(1)).max(1))
    }
    /// The largest map for targets of `width` x `height` pixels.
    pub fn max_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(self.min_texel_size.0.max(1)).max(1), height.div_ceil(self.min_texel_size.1.max(1)).max(1))
    }
}

/// The format of shading rate images: one byte per tile ([`ShadingRate::image_value`]).
pub const SHADING_RATE_IMAGE_FORMAT: crate::Format = crate::Format::R8_UINT;

/// What a device's variable rate shading can do
/// ([`Device::shading_rate_limits`](crate::Device::shading_rate_limits)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShadingRateLimits {
    /// The supported rates: bit [`ShadingRate::index`] of each (see [`supports`](Self::supports)).
    /// `R1x1`, `R2x1` and `R2x2` are always there, and `R1x2` on D3D12 (Vulkan lists it on most
    /// devices); `R2x4`, `R4x2` and `R4x4` where the device has them (D3D12
    /// `AdditionalShadingRatesSupported`, Vulkan `vkGetPhysicalDeviceFragmentShadingRatesKHR`).
    pub rates: u32,
    /// Shading rate images are supported ([`Capabilities::shading_rate_image`]).
    pub image: bool,
    /// The side in pixels of the square tile of the targets one byte of a shading rate image
    /// covers (8, 16 or 32); 0 without images.
    pub image_tile_size: u32,
    /// The rates of multisampled passes, as [`rates`](Self::rates): of 2, 4 and 8 samples a pixel
    /// (see [`rates_at`](Self::rates_at)). On D3D12 those whose coarse pixel holds 16 samples
    /// at most; on Vulkan those `vkGetPhysicalDeviceFragmentShadingRatesKHR` lists for the count.
    /// `R1x1` always. A shading rate image's tile asking for more is shaded at a smaller rate
    /// the device has.
    pub multisampled_rates: [u32; 3],
}

impl ShadingRateLimits {
    pub fn supports(&self, rate: ShadingRate) -> bool {
        self.rates & (1 << rate.index()) != 0
    }

    /// The rates of a pass of `samples` samples a pixel: [`rates`](Self::rates) at one,
    /// [`multisampled_rates`](Self::multisampled_rates) at 2, 4 and 8, and only `R1x1` at
    /// another count.
    pub fn rates_at(&self, samples: u32) -> u32 {
        match samples {
            0 | 1 => self.rates,
            2 => self.multisampled_rates[0],
            4 => self.multisampled_rates[1],
            8 => self.multisampled_rates[2],
            _ => 1 << ShadingRate::R1x1.index(),
        }
    }

    /// Whether a pass of `samples` samples a pixel takes `rate`.
    pub fn supports_at(&self, rate: ShadingRate, samples: u32) -> bool {
        self.rates_at(samples) & (1 << rate.index()) != 0
    }

    /// The size of the shading rate image of `width` x `height` targets (`None` without images).
    pub fn image_size(&self, width: u32, height: u32) -> Option<(u32, u32)> {
        let t = self.image_tile_size;
        (self.image && t > 0).then(|| (width.div_ceil(t).max(1), height.div_ceil(t).max(1)))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureDimension {
    D1,
    D2,
    D3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferDesc {
    pub size: u64,
    pub heap_type: HeapType,
    /// Structured buffer element size (0 = raw/byte address buffer).
    pub stride: u32,
    /// Typed buffer format (`None` = untyped).
    pub format: Option<Format>,
    pub sparse: bool,
    /// The buffer's memory can be exported to another API or device
    /// ([`Resource::export_shared`](crate::Resource::export_shared)): an allocation of its
    /// own, `HeapType::Default` only, not sparse, with `Capabilities::shared_memory`.
    pub shared: bool,
    /// An index buffer and nothing else, written by `queue_write` or copies from upload
    /// buffers. A hint WebGL2 alone reads, where a buffer holds indices or anything else, never
    /// both: without it an index buffer there is drawn from a second copy, read back from the
    /// first at the draw after each write.
    pub index_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureDesc {
    pub dimension: TextureDimension,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub slices: u32,
    pub format: Format,
    pub sparse: bool,
    /// Mip levels (1: no mipmaps). Level `m` is `max(1, size >> m)` in each dimension.
    pub mips: u32,
    /// Views may use another format of the texture's view family (spec §4.2): D3D12 creates
    /// it typeless, Vulkan with MUTABLE_FORMAT, Metal with PixelFormatView. Not with depth or
    /// planar formats.
    pub mutable_format: bool,
    /// As [`BufferDesc::shared`]. Not with depth or planar formats.
    pub shared: bool,
    /// Samples per pixel: 1 (no multisampling), 2, 4 or 8, among
    /// [`Device::sample_counts`](crate::Device::sample_counts) of the format. A multisampled
    /// texture is a 2D render or depth target with one mip and one slice -- several on D3D12 and
    /// Vulkan, for a multisampled multiview pass -- (not sparse, shared,
    /// `mutable_format` or placed in a heap). It is drawn into by pipelines of the same sample
    /// count, read sample by sample as a `Texture2DMS` SRV, and resolved into an ordinary
    /// texture with [`Resource::resolve_to`](crate::Resource::resolve_to); it cannot be copied,
    /// viewed, presented or bound as a UAV.
    pub samples: u32,
    /// Never bound as a UAV (binding it as one is refused). A render target a tiler can then
    /// keep compressed: Mali turns AFBC off for an image that may be a storage image, and a
    /// frame drawn into one costs its full size in memory traffic at every pass. Vulkan makes
    /// the image without STORAGE usage; the other backends make it as they would otherwise.
    pub no_storage: bool,
    /// A target of render passes with a density map
    /// ([`Device::create_density_map`](crate::Device::create_density_map)) that the device
    /// keeps at the densities it was drawn with: what such passes draw into on devices without
    /// [`DensityMapLimits::plain_targets`](crate::DensityMapLimits::plain_targets). A 2D
    /// texture (or array) of one mip and one sample that is drawn into and read as an SRV
    /// through a sampler made with [`SamplerDesc::subsampled`], which puts the regions back
    /// where they belong; it cannot be copied, read back, presented or bound as a UAV, and
    /// reading it any other way gives the device's packed pixels. Needs
    /// [`Capabilities::density_map`](crate::Capabilities::density_map).
    pub subsampled: bool,
    /// A render or depth target whose contents never outlive a render pass: every pass loads
    /// it `Clear` or `DontCare` and stores nothing (or resolves it in the pass). It can only be
    /// a target of a [`begin_render`](crate::CommandList::begin_render) pass, of a format
    /// without stencil (which passes always store): an SRV or UAV
    /// binding, a copy, a resolve outside a pass, a baked pipeline target, a `Load::Load` and a
    /// `store` are refused on every backend, and it cannot be placed in a heap. A tiler then
    /// never backs it with memory:
    /// - Vulkan makes the image `TRANSIENT_ATTACHMENT` in `LAZILY_ALLOCATED` memory where the
    ///   device has such a type (Default memory elsewhere);
    /// - Metal makes it `MTLStorageModeMemoryless` on Apple GPUs (Private elsewhere);
    /// - D3D12 and WebGPU make it as they would otherwise.
    ///
    /// [`Resource::memoryless`](crate::Resource::memoryless) says whether it got no memory.
    pub transient: bool,
}

/// The sample counts a texture can have ([`TextureDesc::samples`]).
pub const SAMPLE_COUNTS: [u32; 4] = [1, 2, 4, 8];

impl TextureDesc {
    pub fn d1(width: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D1, width, height: 1, depth: 1, slices: 1, format, sparse: false, mips: 1, mutable_format: false, shared: false, samples: 1, no_storage: false, subsampled: false, transient: false }
    }
    pub fn d2(width: u32, height: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D2, width, height, depth: 1, slices: 1, format, sparse: false, mips: 1, mutable_format: false, shared: false, samples: 1, no_storage: false, subsampled: false, transient: false }
    }
    pub fn d3(width: u32, height: u32, depth: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D3, width, height, depth, slices: 1, format, sparse: false, mips: 1, mutable_format: false, shared: false, samples: 1, no_storage: false, subsampled: false, transient: false }
    }
    /// `samples` samples per pixel (see [`samples`](Self::samples)).
    pub fn with_samples(mut self, samples: u32) -> Self {
        self.samples = samples;
        self
    }
    /// A target of passes with a density map (see [`subsampled`](Self::subsampled)).
    pub fn with_subsampled(mut self, subsampled: bool) -> Self {
        self.subsampled = subsampled;
        self
    }
    /// Only ever a target within a pass (see [`transient`](Self::transient)).
    pub fn with_transient(mut self, transient: bool) -> Self {
        self.transient = transient;
        self
    }
    /// Never a UAV (see [`no_storage`](Self::no_storage)).
    pub fn with_no_storage(mut self, no_storage: bool) -> Self {
        self.no_storage = no_storage;
        self
    }
    pub fn with_mutable_format(mut self, mutable_format: bool) -> Self {
        self.mutable_format = mutable_format;
        self
    }
    pub fn with_shared(mut self, shared: bool) -> Self {
        self.shared = shared;
        self
    }
    pub fn with_slices(mut self, slices: u32) -> Self {
        self.slices = slices;
        self
    }
    /// `mips` mip levels; 0 means the full chain down to 1x1(x1).
    pub fn with_mips(mut self, mips: u32) -> Self {
        self.mips = if mips == 0 { self.max_mips() } else { mips };
        self
    }
    /// Levels of the full mip chain of this size.
    pub fn max_mips(&self) -> u32 {
        let largest = match self.dimension {
            TextureDimension::D1 => self.width,
            TextureDimension::D2 => self.width.max(self.height),
            TextureDimension::D3 => self.width.max(self.height).max(self.depth),
        };
        32 - largest.max(1).leading_zeros()
    }
    /// Size of mip level `mip`: `[width, height, depth]`.
    pub fn mip_extent(&self, mip: u32) -> [u32; 3] {
        let level = |v: u32| (v >> mip).max(1);
        match self.dimension {
            TextureDimension::D1 => [level(self.width), 1, 1],
            TextureDimension::D2 => [level(self.width), level(self.height), 1],
            TextureDimension::D3 => [level(self.width), level(self.height), level(self.depth)],
        }
    }
}

/// The colour `AddressMode::Border` reads outside [0, 1].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u32)]
pub enum BorderColor {
    #[default]
    TransparentBlack = 0,
    OpaqueBlack = 1,
    OpaqueWhite = 2,
}

/// A sampler (spec §6). `SamplerDesc::default()` is the sampler of earlier releases: point
/// filters, wrap, nearest mip, no LOD clamp, no anisotropy, no comparison.
#[derive(Debug, Clone, Copy)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub filter_min: Filter,
    pub filter_mag: Filter,
    /// Filter between mips.
    pub filter_mip: Filter,
    /// 0 or 1: off. 2..=16, clamped to the device maximum; needs all three filters `Linear`.
    pub anisotropy: u32,
    /// A comparison sampler (`SamplerComparisonState`, `SampleCmp*`).
    pub compare: Option<crate::CompareOp>,
    pub lod_min: f32,
    pub lod_max: f32,
    /// Read by `AddressMode::Border`.
    pub border: BorderColor,
    /// The sampler reads subsampled textures ([`TextureDesc::subsampled`]) and only those:
    /// both filters alike, `filter_mip` `Point`, `Clamp` or `Border` addressing, no
    /// anisotropy, no comparison (the LOD range is ignored: such textures have one mip).
    /// Needs [`Capabilities::density_map`](crate::Capabilities::density_map).
    pub subsampled: bool,
}

impl Default for SamplerDesc {
    fn default() -> Self {
        Self {
            address_mode_u: AddressMode::Wrap,
            address_mode_v: AddressMode::Wrap,
            address_mode_w: AddressMode::Wrap,
            filter_min: Filter::Point,
            filter_mag: Filter::Point,
            filter_mip: Filter::Point,
            anisotropy: 0,
            compare: None,
            lod_min: 0.0,
            lod_max: f32::MAX,
            border: BorderColor::TransparentBlack,
            subsampled: false,
        }
    }
}

impl SamplerDesc {
    /// Everything but the floats, plus the floats' bits: the identity of `Eq` and `Hash`.
    fn key(&self) -> (bool, AddressMode, AddressMode, AddressMode, Filter, Filter, Filter, u32, Option<crate::CompareOp>, u32, u32, BorderColor) {
        (
            self.subsampled,
            self.address_mode_u,
            self.address_mode_v,
            self.address_mode_w,
            self.filter_min,
            self.filter_mag,
            self.filter_mip,
            self.anisotropy,
            self.compare,
            self.lod_min.to_bits(),
            self.lod_max.to_bits(),
            self.border,
        )
    }

    /// True when only the fields of earlier releases (address modes other than `Border`, min
    /// and mag filters) differ from the defaults.
    pub fn is_legacy(&self) -> bool {
        let d = SamplerDesc::default();
        [self.address_mode_u, self.address_mode_v, self.address_mode_w].iter().all(|m| *m != AddressMode::Border)
            && SamplerDesc { address_mode_u: d.address_mode_u, address_mode_v: d.address_mode_v, address_mode_w: d.address_mode_w, filter_min: d.filter_min, filter_mag: d.filter_mag, ..*self } == d
    }

    /// The rules of spec §6.
    pub(crate) fn validate(&self) -> crate::Result<()> {
        if self.anisotropy > 16 {
            return Err(crate::Error::Sampler(format!("anisotropy is 0 or 1 (off) or 2 to 16 ({} given)", self.anisotropy)));
        }
        if self.anisotropy > 1 && !(self.filter_min == Filter::Linear && self.filter_mag == Filter::Linear && self.filter_mip == Filter::Linear) {
            return Err(crate::Error::Sampler("anisotropy needs filter_min, filter_mag and filter_mip all Linear".into()));
        }
        if self.subsampled {
            let clamped = [self.address_mode_u, self.address_mode_v].iter().all(|m| matches!(m, AddressMode::Clamp | AddressMode::Border));
            if !clamped || self.filter_min != self.filter_mag || self.filter_mip != Filter::Point || self.anisotropy > 1 || self.compare.is_some() {
                return Err(crate::Error::Sampler("a subsampled sampler has filter_min and filter_mag alike, filter_mip Point, Clamp or Border addressing, no anisotropy and no comparison".into()));
            }
        }
        if !(self.lod_min >= 0.0 && self.lod_max >= 0.0 && self.lod_min <= self.lod_max) {
            return Err(crate::Error::Sampler(format!("the LOD range must be non-negative with lod_min <= lod_max ({}..{} given)", self.lod_min, self.lod_max)));
        }
        Ok(())
    }
}

impl PartialEq for SamplerDesc {
    fn eq(&self, other: &Self) -> bool {
        self.key() == other.key()
    }
}

impl Eq for SamplerDesc {}

impl std::hash::Hash for SamplerDesc {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key().hash(state);
    }
}

/// Arguments of `copy_to`. All-zero means "the whole resource" (as in the Python API).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CopyRegion {
    pub size: u64,
    pub src_offset: u64,
    pub dst_offset: u64,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub src_x: u32,
    pub src_y: u32,
    pub src_z: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub dst_z: u32,
    pub src_slice: u32,
    pub dst_slice: u32,
    /// Mip level of a source texture.
    pub src_mip: u32,
    /// Mip level of a destination texture.
    pub dst_mip: u32,
    /// The plane copied from a multi-plane texture (spec §3.4); `Plane::All` for single-plane
    /// formats and buffers.
    pub src_plane: crate::Plane,
    pub dst_plane: crate::Plane,
}

/// A compiled shader ready for a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderBlob {
    pub binary_type: ShaderBinaryType,
    pub code: Vec<u8>,
    /// Entry point name (`None` = take it from the blob when possible).
    pub entry_point: Option<String>,
    /// `numthreads`, needed by backends that do not embed it (MSL).
    pub workgroup_size: [u32; 3],
}

impl ShaderBlob {
    pub fn spirv(code: Vec<u8>) -> Self {
        Self { binary_type: ShaderBinaryType::Spirv, code, entry_point: None, workgroup_size: [0; 3] }
    }
}

/// Descriptor class (HLSL register space naming: b, t, u, s).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BindingClass {
    Cbv,
    Srv,
    Uav,
    Sampler,
}

/// SPIR-V binding (set 0) of the SM 6.6 `ResourceDescriptorHeap` array in bindless pipelines.
/// Element `i` is CBV `i`, `bindless + i` SRV `i`, `2 * bindless + i` UAV `i`.
pub const SPIRV_RESOURCE_HEAP_BINDING: u32 = 4096;

/// SPIR-V binding (set 0) of the SM 6.6 `SamplerDescriptorHeap` array (application descriptor
/// heaps, see `DescriptorHeap`).
pub const SPIRV_SAMPLER_HEAP_BINDING: u32 = 4097;

impl BindingClass {
    /// Base binding index used in SPIR-V (`-fvk-*-shift`), shared by every compushady compiler.
    pub const fn spirv_base(self) -> u32 {
        match self {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1024,
            BindingClass::Uav => 2048,
            BindingClass::Sampler => 3072,
        }
    }
}

/// Options of a swapchain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SwapchainDesc {
    /// Wanted format; when the surface does not support it a compatible one is chosen and
    /// `present` converts (blits) instead of copying.
    pub format: Format,
    pub num_buffers: u32,
    /// Used only when the window system does not dictate the size.
    pub width: u32,
    pub height: u32,
    /// `Some`: exactly this colour space, with exactly `format`; a pair the surface does not
    /// list (`Device::surface_formats`) is `Error::Unsupported`, never replaced by another.
    /// `None`: SDR, with the format fallback described above. Two exceptions on D3D12, kept
    /// from the original compushady: `R10G10B10A2_UNORM` is HDR10 where the display takes it,
    /// and `R16G16B16A16_FLOAT` is scRGB. `Swapchain::color_space` says what was chosen.
    pub color_space: Option<ColorSpace>,
    /// When `present` shows a frame. Fixed for the life of the swapchain; a mode the window
    /// does not list (`Device::surface_present_modes`) is `Error::Unsupported`, never replaced
    /// by another.
    pub present_mode: PresentMode,
    /// `Some(n)`: frame pacing. [`Swapchain::wait_frame`](crate::Swapchain::wait_frame) waits
    /// until fewer than `n` presented frames are still on their way to the display (1 to 16).
    /// Wait at the top of the loop, then read the input: the frame shows it at most `n`
    /// refreshes later, where a plain vsync loop queues a frame in every buffer. 1 has the
    /// least latency and leaves the GPU idle while the CPU works; 2 lets them overlap. Needs
    /// [`Capabilities::frame_pacing`](crate::Capabilities::frame_pacing).
    pub frame_latency: Option<u32>,
}

impl Default for SwapchainDesc {
    fn default() -> Self {
        Self { format: Format::B8G8R8A8_UNORM, num_buffers: 3, width: 0, height: 0, color_space: None, present_mode: PresentMode::Vsync, frame_latency: None }
    }
}

/// When a presented frame reaches the display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum PresentMode {
    /// Frames are shown in order, one per refresh: `present` waits when the display is behind,
    /// so a loop runs at the refresh rate. No tearing. Every swapchain has it.
    #[default]
    Vsync,
    /// Frames are shown at once, without waiting for the refresh: `present` does not wait and
    /// the picture may tear.
    Immediate,
    /// `present` does not wait and nothing tears: at each refresh the display shows the newest
    /// frame, older ones that were never shown are dropped.
    Mailbox,
}

impl PresentMode {
    pub const ALL: [PresentMode; 3] = [PresentMode::Vsync, PresentMode::Immediate, PresentMode::Mailbox];

    /// "vsync", "immediate" or "mailbox".
    pub fn name(self) -> &'static str {
        match self {
            PresentMode::Vsync => "vsync",
            PresentMode::Immediate => "immediate",
            PresentMode::Mailbox => "mailbox",
        }
    }

    pub fn from_name(name: &str) -> Option<PresentMode> {
        PresentMode::ALL.into_iter().find(|m| m.name() == name)
    }
}

/// How the display reads the values of a swapchain. compushady does no tone mapping: the
/// shaders write values that are already in the colour space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum ColorSpace {
    /// SDR: sRGB-encoded values, BT.709 primaries.
    #[default]
    Srgb,
    /// Linear values with BT.709 primaries in `R16G16B16A16_FLOAT`: 1.0 is SDR white (80
    /// nits), values above it are brighter.
    ScRgbLinear,
    /// HDR10: BT.2020 primaries, values encoded with SMPTE ST 2084 (PQ) by the shader, in
    /// `R10G10B10A2_UNORM` (Metal also takes `R16G16B16A16_FLOAT`).
    Hdr10Pq,
}

impl ColorSpace {
    /// Anything but `Srgb`.
    pub fn is_hdr(self) -> bool {
        self != ColorSpace::Srgb
    }

    /// "srgb", "scrgb" or "hdr10".
    pub fn name(self) -> &'static str {
        match self {
            ColorSpace::Srgb => "srgb",
            ColorSpace::ScRgbLinear => "scrgb",
            ColorSpace::Hdr10Pq => "hdr10",
        }
    }

    pub fn from_name(name: &str) -> Option<ColorSpace> {
        [ColorSpace::Srgb, ColorSpace::ScRgbLinear, ColorSpace::Hdr10Pq].into_iter().find(|c| c.name() == name)
    }
}

/// What is known of the display a swapchain's window is on. `None`: the system does not say.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DisplayInfo {
    /// The display is in an HDR mode now.
    pub hdr: bool,
    /// Peak luminance, in nits.
    pub max_luminance: Option<f32>,
    /// Peak luminance of a full white frame, in nits.
    pub max_full_frame_luminance: Option<f32>,
    /// In nits.
    pub min_luminance: Option<f32>,
    /// Nits of SDR white (the "SDR content brightness" of Windows).
    pub sdr_white: Option<f32>,
    /// macOS: how many times brighter than SDR white the display shows now (1.0: no headroom).
    pub edr_headroom: Option<f32>,
}

/// The mastering display and the content of an HDR swapchain (SMPTE ST 2086 and CTA-861.3),
/// for the display's own tone mapping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrMetadata {
    /// CIE 1931 xy of the primaries and of the white point.
    pub red: [f32; 2],
    pub green: [f32; 2],
    pub blue: [f32; 2],
    pub white: [f32; 2],
    /// In nits.
    pub max_mastering_luminance: f32,
    pub min_mastering_luminance: f32,
    /// The brightest pixel of the content, in nits.
    pub max_content_light_level: f32,
    /// The brightest frame average of the content, in nits.
    pub max_frame_average_light_level: f32,
}

impl Default for HdrMetadata {
    /// BT.2020 primaries, D65 white, mastered between 0.001 and 1000 nits.
    fn default() -> Self {
        Self {
            red: [0.708, 0.292],
            green: [0.170, 0.797],
            blue: [0.131, 0.046],
            white: [0.3127, 0.3290],
            max_mastering_luminance: 1000.0,
            min_mastering_luminance: 0.001,
            max_content_light_level: 1000.0,
            max_frame_average_light_level: 400.0,
        }
    }
}

/// A video codec ([`VideoEncoderDesc::codec`], [`VideoDecoderDesc::codec`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// H.264 (AVC), High profile, 8-bit 4:2:0. Encoded with I and P frames; decoded with any
    /// (B frames and long-term references included), but not interlaced.
    H264,
    /// H.265 (HEVC), Main and Main 10 profiles: 8-bit and 10-bit 4:2:0. Decoded only.
    H265,
    /// AV1, profile 0: 8-bit and 10-bit 4:2:0. Decoded only, without the film grain a stream may ask to
    /// add to what is shown. Not on the Metal backend.
    Av1,
}

/// What a video stream's headers say ([`VideoCodec::info`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoInfo {
    /// Size of the pictures shown (the part of the coded ones the stream does not crop).
    pub width: u32,
    pub height: u32,
    /// Pictures a picture can refer to.
    pub max_references: u32,
    /// Pictures that can be decoded before one that is shown before them: 0 when the pictures
    /// are shown in the order they are decoded. See [`VideoPicture::order`].
    pub max_reorder: u32,
    /// Luma from 0 to 255 (the usual range is 16 to 235; four times these with 10 bits).
    pub full_range: bool,
    /// Bits of a sample: 8 or 10.
    pub bits: u32,
}

/// Options of a video decoder ([`crate::Device::create_video_decoder`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoDecoderDesc {
    pub codec: VideoCodec,
    /// Size of the pictures shown; pictures decode into textures of this size.
    pub width: u32,
    pub height: u32,
    /// The most references a stream's picture may have (1 to 16): the decoder keeps as many
    /// pictures, plus one.
    pub max_references: u32,
    /// Bits of the stream's samples: 8, whose pictures are NV12 textures, or 10 (H.265 and
    /// AV1), whose are P010 ones.
    pub bits: u32,
}

impl VideoDecoderDesc {
    /// The format of the textures pictures decode into.
    pub fn format(&self) -> crate::Format {
        if self.bits == 10 { crate::Format::P010 } else { crate::Format::NV12 }
    }
}

impl Default for VideoDecoderDesc {
    fn default() -> Self {
        Self { codec: VideoCodec::H264, width: 0, height: 0, max_references: 16, bits: 8 }
    }
}

/// A decoded picture ([`crate::VideoDecoder::decode`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoPicture {
    /// The picture's place among those shown: it grows over the whole stream, not by one. A
    /// stream with B frames gives its pictures out of order; once
    /// [`VideoInfo::max_reorder`] + 1 of them wait, the one of the lowest order is next.
    pub order: i64,
    /// Decoding can start at this picture.
    pub key: bool,
}

/// Options of a video encoder ([`crate::Device::create_video_encoder`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoEncoderDesc {
    pub codec: VideoCodec,
    /// Picture size; the encoded pictures are NV12 textures of this size.
    pub width: u32,
    pub height: u32,
    /// Frames per second (rate control).
    pub fps: u32,
    /// Average bitrate, bits per second (variable bitrate where the device has it).
    pub bitrate: u64,
    /// Frames from one IDR (key) frame to the next; the frames between are P frames.
    pub gop: u32,
}

impl Default for VideoEncoderDesc {
    fn default() -> Self {
        Self { codec: VideoCodec::H264, width: 0, height: 0, fps: 30, bitrate: 8_000_000, gop: 60 }
    }
}

#[cfg(test)]
mod sampler_tests {
    use super::*;
    use crate::{CompareOp, Error};
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    fn hash(d: &SamplerDesc) -> u64 {
        let mut h = DefaultHasher::new();
        d.hash(&mut h);
        h.finish()
    }

    #[test]
    fn default_is_todays_sampler() {
        let d = SamplerDesc::default();
        assert_eq!((d.filter_min, d.filter_mag, d.filter_mip), (Filter::Point, Filter::Point, Filter::Point));
        assert_eq!((d.anisotropy, d.compare, d.lod_min, d.lod_max, d.border), (0, None, 0.0, f32::MAX, BorderColor::TransparentBlack));
        assert!(d.is_legacy());
        assert!(d.validate().is_ok());
        assert!(SamplerDesc { filter_min: Filter::Linear, address_mode_u: AddressMode::Clamp, ..Default::default() }.is_legacy());
        assert!(!SamplerDesc { filter_mip: Filter::Linear, ..Default::default() }.is_legacy());
        assert!(!SamplerDesc { address_mode_v: AddressMode::Border, ..Default::default() }.is_legacy());
    }

    #[test]
    fn eq_and_hash_compare_floats_by_bits() {
        let a = SamplerDesc { lod_max: 4.0, ..Default::default() };
        let b = SamplerDesc { lod_max: 4.0, ..Default::default() };
        assert_eq!(a, b);
        assert_eq!(hash(&a), hash(&b));
        assert_ne!(a, SamplerDesc::default());
        assert_ne!(SamplerDesc { lod_min: 0.0, ..Default::default() }, SamplerDesc { lod_min: -0.0, ..Default::default() });
        assert_ne!(SamplerDesc { compare: Some(CompareOp::LessEqual), ..Default::default() }, SamplerDesc::default());
    }

    #[test]
    fn validation() {
        let linear = SamplerDesc { filter_min: Filter::Linear, filter_mag: Filter::Linear, filter_mip: Filter::Linear, ..Default::default() };
        assert!(SamplerDesc { anisotropy: 16, ..linear }.validate().is_ok());
        assert!(SamplerDesc { anisotropy: 1, ..Default::default() }.validate().is_ok());
        assert!(matches!(SamplerDesc { anisotropy: 8, filter_mip: Filter::Point, ..linear }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { anisotropy: 17, ..linear }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_min: 2.0, lod_max: 1.0, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_min: -1.0, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(matches!(SamplerDesc { lod_max: f32::NAN, ..Default::default() }.validate(), Err(Error::Sampler(_))));
        assert!(SamplerDesc { lod_min: 0.0, lod_max: 0.0, ..Default::default() }.validate().is_ok());
    }
}
