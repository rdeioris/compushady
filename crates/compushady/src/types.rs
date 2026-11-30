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
}

/// Optional features a device may expose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Capabilities {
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
    /// Graphics pipelines ([`Rasterizer`](crate::Rasterizer)).
    pub rasterizer: bool,
    /// Mesh pipelines ([`Device::create_mesh_rasterizer`](crate::Device::create_mesh_rasterizer)):
    /// mesh shaders with optional amplification (task) shaders. Limits in
    /// [`Device::mesh_shader_limits`](crate::Device::mesh_shader_limits).
    pub mesh_shader: bool,
    /// Dual-source blending (`BlendFactor::Src1*`).
    pub dual_source_blending: bool,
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
}

impl TextureDesc {
    pub fn d1(width: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D1, width, height: 1, depth: 1, slices: 1, format, sparse: false, mips: 1, mutable_format: false }
    }
    pub fn d2(width: u32, height: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D2, width, height, depth: 1, slices: 1, format, sparse: false, mips: 1, mutable_format: false }
    }
    pub fn d3(width: u32, height: u32, depth: u32, format: Format) -> Self {
        Self { dimension: TextureDimension::D3, width, height, depth, slices: 1, format, sparse: false, mips: 1, mutable_format: false }
    }
    pub fn with_mutable_format(mut self, mutable_format: bool) -> Self {
        self.mutable_format = mutable_format;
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub filter_min: Filter,
    pub filter_mag: Filter,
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
}

impl Default for SwapchainDesc {
    fn default() -> Self {
        Self { format: Format::B8G8R8A8_UNORM, num_buffers: 3, width: 0, height: 0 }
    }
}
