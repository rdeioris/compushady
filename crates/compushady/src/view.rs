//! Texture views: any mip range, slice range, family format and plane
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4), and buffer range
//! views (spec docs/superpowers/specs/2026-11-28-bindless-gaps-design.md §5).

use std::ops::Range;

use crate::backend::ResourceInfo;
use crate::{BindingClass, Error, Format, Plane, PlaneInfo, Resource, Result, TextureDesc, TextureDimension};

/// An end of `ALL` in `ViewDesc::mips` or `slices` means "to the last one".
pub const ALL: u32 = u32::MAX;

/// What a view shows. `ViewDesc::new()` is the whole texture in its own format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewDesc {
    /// Default `0..ALL`: every mip.
    pub mips: Range<u32>,
    /// Default `0..ALL`: every slice.
    pub slices: Range<u32>,
    /// `None`: the texture's format, or the plane's format for a plane view. Another format of
    /// the texture's view family needs `TextureDesc::mutable_format`.
    pub format: Option<Format>,
    /// One plane of a multi-plane format (depth-stencil, NV12).
    pub plane: Plane,
    /// `None`: an array view when it shows more than one slice (more than one cube for cube
    /// views). `Some(true)` forces a 2D array view of one slice (to bind a `Texture2DArray`),
    /// or a cube array view of one cube (`TextureCubeArray`).
    pub array: Option<bool>,
    /// A cube view (`TextureCube`, or `TextureCubeArray` when it shows several cubes): six
    /// slices per cube, in the order +X, -X, +Y, -Y, +Z, -Z, of a square 2D texture. Bound as
    /// an SRV only (not as a UAV or a render target).
    pub cube: bool,
}

impl Default for ViewDesc {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewDesc {
    pub fn new() -> Self {
        Self { mips: 0..ALL, slices: 0..ALL, format: None, plane: Plane::All, array: None, cube: false }
    }
    pub fn with_mips(mut self, mips: Range<u32>) -> Self {
        self.mips = mips;
        self
    }
    pub fn with_slices(mut self, slices: Range<u32>) -> Self {
        self.slices = slices;
        self
    }
    pub fn with_format(mut self, format: Format) -> Self {
        self.format = Some(format);
        self
    }
    pub fn with_plane(mut self, plane: Plane) -> Self {
        self.plane = plane;
        self
    }
    pub fn with_array(mut self, array: bool) -> Self {
        self.array = Some(array);
        self
    }
    pub fn with_cube(mut self, cube: bool) -> Self {
        self.cube = cube;
        self
    }
}

/// A validated view: what backends build their view objects from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedView {
    pub mips: Range<u32>,
    pub slices: Range<u32>,
    /// `Plane::All` for single-plane formats (and `Plane::Depth` of `D32_FLOAT`).
    pub plane: Plane,
    /// D3D12's `PlaneSlice`; 0 for single-plane formats.
    pub plane_index: u32,
    /// The view's format: the plane's format for plane views.
    pub format: Format,
    /// For cube views: a cube array view.
    pub array: bool,
    /// A cube view: `slices` is a multiple of 6.
    pub cube: bool,
    /// The view covers every subresource of its texture (the tracker uses `Sub::Whole`).
    pub whole: bool,
}

impl ResolvedView {
    /// What `mip_view(mip)` shows: one mip, every slice, the texture's format.
    pub fn mip(desc: &TextureDesc, mip: u32) -> ResolvedView {
        ResolvedView {
            mips: mip..mip + 1,
            slices: 0..desc.slices.max(1),
            plane: Plane::All,
            plane_index: 0,
            format: desc.format,
            array: desc.slices > 1,
            cube: false,
            whole: desc.mips.max(1) == 1,
        }
    }
}

fn range(r: &Range<u32>, count: u32, what: &str) -> Result<Range<u32>> {
    let end = if r.end == ALL { count } else { r.end };
    if r.start >= end || end > count {
        return Err(Error::Value(format!("invalid {what} range {}..{} (the texture has {count})", r.start, end)));
    }
    Ok(r.start..end)
}

pub(crate) fn resolve_view(desc: &TextureDesc, v: &ViewDesc) -> Result<ResolvedView> {
    let mips = range(&v.mips, desc.mips.max(1), "mip")?;
    let slices = range(&v.slices, desc.slices.max(1), "slice")?;
    // `Plane::All` of a depth-stencil texture is the depth target view (both planes); it
    // cannot be sampled (`check_bindable`).
    let (plane_index, info) = if v.plane == Plane::All && desc.format.has_stencil() {
        (0, PlaneInfo { plane: Plane::All, format: desc.format, subsampling: (1, 1) })
    } else {
        desc.format.resolve_plane(v.plane)?
    };
    let name = desc.format.name().unwrap_or("?");
    let format = match v.format {
        None => info.format,
        Some(f) if f == info.format => f,
        Some(f) => {
            if !desc.format.planes().is_empty() {
                return Err(Error::Value(format!("views of {name} read as their plane's format ({:?}); they cannot change it", info.format)));
            }
            if f.view_family() != desc.format.view_family() {
                return Err(Error::Value(format!("{f:?} is not in the view family of {name}")));
            }
            if !desc.mutable_format {
                return Err(Error::Value(format!("viewing {name} as {f:?} needs a texture created with mutable_format")));
            }
            f
        }
    };
    if v.cube {
        if desc.dimension != TextureDimension::D2 || desc.width != desc.height {
            return Err(Error::Value(format!("cube views are views of square 2D textures ({}x{} given)", desc.width, desc.height)));
        }
        if slices.len() % 6 != 0 {
            return Err(Error::Value(format!("a cube view shows 6 slices per cube ({} given)", slices.len())));
        }
        if !desc.format.planes().is_empty() && !desc.format.is_depth() {
            return Err(Error::Value(format!("{name} textures have no cube views")));
        }
        let array = match v.array {
            None => slices.len() > 6,
            Some(false) if slices.len() > 6 => return Err(Error::Value("a cube view of several cubes is a cube array view".into())),
            Some(a) => a,
        };
        let whole = mips.len() as u32 == desc.mips.max(1) && slices.len() as u32 == desc.slices.max(1) && info.plane == Plane::All;
        return Ok(ResolvedView { mips, slices, plane: info.plane, plane_index, format, array, cube: true, whole });
    }
    let array = match v.array {
        None => slices.len() > 1,
        Some(true) if desc.dimension == TextureDimension::D3 => return Err(Error::Value("3D textures have no array views".into())),
        Some(false) if slices.len() > 1 => return Err(Error::Value("a view of several slices is an array view".into())),
        Some(a) => a,
    };
    let whole = mips.len() as u32 == desc.mips.max(1) && slices.len() as u32 == desc.slices.max(1) && info.plane == Plane::All;
    Ok(ResolvedView { mips, slices, plane: info.plane, plane_index, format, array, cube: false, whole })
}

/// The `ResourceInfo` of a view: the size of its first mip (and plane), its mip and slice
/// counts and its format. `size` and `row_pitch` describe that mip.
#[allow(dead_code)] // used by the backends' own views (later tasks)
pub(crate) fn view_info(parent: &ResourceInfo, v: &ResolvedView, align: u32) -> ResourceInfo {
    let t = parent.texture.expect("views are views of textures");
    let [w, h, d] = t.mip_extent(v.mips.start);
    let (sx, sy) = t.format.resolve_plane(v.plane).map_or((1, 1), |(_, p)| p.subsampling);
    let l = crate::layout::plane_layout(&t, v.mips.start, v.plane, align).ok();
    ResourceInfo {
        texture: Some(TextureDesc {
            width: w.div_ceil(sx),
            height: h.div_ceil(sy),
            depth: d,
            slices: v.slices.len() as u32,
            mips: v.mips.len() as u32,
            format: v.format,
            mutable_format: false,
            ..t
        }),
        buffer: None,
        size: l.map_or(0, |l| l.size),
        heap_size: 0,
        row_pitch: l.map_or(0, |l| l.row_pitch),
        heap_type: parent.heap_type,
    }
}

/// A range of a buffer, bound like a buffer ([`Resource::buffer_view`](crate::Resource::buffer_view)):
/// in slots, by name and in a [`DescriptorHeap`](crate::DescriptorHeap). `Default` is the whole
/// buffer as it is.
///
/// The view is checked against the device's view limits with its own size, so a buffer too big
/// to bind whole (past `Limits::max_structured_buffer_range` or `max_texel_buffer_elements`) can
/// be bound through smaller views. Views are tracked as their whole buffer: two views of
/// disjoint ranges of one buffer written in one list are ordered by a barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferViewDesc {
    /// Byte offset of the view in the buffer: a multiple of 16 for raw views, of the stride for
    /// structured views, of the texel size for typed views, of 256 to be bound as a CBV, and of
    /// `Limits::min_buffer_view_offset_alignment`.
    pub offset: u64,
    /// Bytes the view shows; 0: to the end of the buffer. A multiple of 4 for raw views, of the
    /// stride or of the texel size; at most `Limits::max_constant_buffer_range` to be bound as a
    /// CBV.
    pub size: u64,
    /// Element size of a structured view (`StructuredBuffer<T>`); 0: the buffer's.
    pub stride: u32,
    /// Texel format of a typed view (`Buffer<float4>`); `None`: the buffer's.
    pub format: Option<Format>,
}

/// A validated buffer view: the byte range it shows in its buffer, and its stride and format
/// (the buffer's where the description left them). What backends build their view objects
/// from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedBufferView {
    pub offset: u64,
    pub size: u64,
    pub stride: u32,
    pub format: Option<Format>,
}

/// Validate a view `v` of the buffer `parent` (not a view, not an acceleration structure).
pub(crate) fn resolve_buffer_view(limits: &crate::Limits, parent: &ResourceInfo, v: &BufferViewDesc) -> Result<ResolvedBufferView> {
    let b = parent.buffer.ok_or_else(|| Error::Value("buffer views are views of buffers".into()))?;
    let total = parent.size;
    if v.offset >= total {
        return Err(Error::Value(format!("a buffer view at offset {} of a {total}-byte buffer", v.offset)));
    }
    let size = if v.size == 0 { total - v.offset } else { v.size };
    if v.offset.checked_add(size).is_none_or(|end| end > total) {
        return Err(Error::Value(format!("a buffer view of {size} bytes at offset {} ends past the {total} bytes of the buffer", v.offset)));
    }
    let stride = if v.stride == 0 { b.stride } else { v.stride };
    let format = v.format.or(b.format);
    if let Some(f) = format {
        if f.pixel_size().is_none() {
            return Err(Error::Value(format!("{f:?} is not a texel format of typed buffer views")));
        }
    }
    let desc = crate::BufferDesc { size, stride, format, ..b };
    for kind in buffer_view_kinds(&desc) {
        let (offset_unit, size_unit, what) = match kind {
            BufferViewKind::Raw => (16, 4, "a raw view".to_string()),
            BufferViewKind::Structured(s) => (s as u64, s as u64, format!("a structured view (stride {s})")),
            BufferViewKind::Typed(f) => {
                let texel = f.pixel_size().unwrap_or(1) as u64;
                (texel, texel, format!("a typed view of {}", f.name().unwrap_or("?")))
            }
        };
        if v.offset % offset_unit != 0 {
            return Err(Error::Value(format!("{what} starts at a multiple of {offset_unit} bytes (offset {} given)", v.offset)));
        }
        if size % size_unit != 0 {
            return Err(Error::Value(format!("{what} shows a multiple of {size_unit} bytes ({size} given)")));
        }
        check_buffer_view(limits, size, kind)?;
    }
    let device = limits.min_buffer_view_offset_alignment;
    if v.offset % device != 0 {
        return Err(Error::Value(format!("buffer views start at a multiple of this device's min_buffer_view_offset_alignment ({device} bytes; offset {} given)", v.offset)));
    }
    Ok(ResolvedBufferView { offset: v.offset, size, stride, format })
}

/// The `ResourceInfo` of a buffer view: a buffer of its size, stride and format.
#[allow(dead_code)] // used by the backends' own buffer views (later tasks)
pub(crate) fn buffer_view_info(parent: &ResourceInfo, v: &ResolvedBufferView) -> ResourceInfo {
    let b = parent.buffer.expect("buffer views are views of buffers");
    ResourceInfo {
        texture: None,
        buffer: Some(crate::BufferDesc { size: v.size, stride: v.stride, format: v.format, ..b }),
        size: v.size,
        heap_size: 0,
        row_pitch: 0,
        heap_type: parent.heap_type,
    }
}

/// How a shader reads a buffer SRV or UAV.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufferViewKind {
    /// `ByteAddressBuffer`: 4-byte words.
    Raw,
    /// `StructuredBuffer`: elements of this stride.
    Structured(u32),
    /// `Buffer<T>`: texels of this format.
    Typed(Format),
}

/// The view kinds a buffer can be bound as without knowing the shader: typed when it has a
/// format (Vulkan and Metal always bind it so), structured when it has a stride (D3D12 binds a
/// buffer with both as structured), raw otherwise. D3D12 checks the kind the shader declares
/// again when it creates the view.
pub(crate) fn buffer_view_kinds(b: &crate::BufferDesc) -> Vec<BufferViewKind> {
    let mut kinds = Vec::new();
    if let Some(f) = b.format {
        kinds.push(BufferViewKind::Typed(f));
    }
    if b.stride > 0 {
        kinds.push(BufferViewKind::Structured(b.stride));
    }
    if kinds.is_empty() {
        kinds.push(BufferViewKind::Raw);
    }
    kinds
}

/// Refuse an SRV or UAV of the first `size` bytes of a buffer that the device cannot address
/// whole (`Limits::max_structured_buffer_range`, `Limits::max_texel_buffer_elements`): past
/// them, drivers drop or wrap reads and writes without any error. The view shows whole
/// elements: `size` rounded down to the stride, the texel or 4 bytes.
pub(crate) fn check_buffer_view(limits: &crate::Limits, size: u64, kind: BufferViewKind) -> Result<()> {
    check_buffer_view_with(limits.max_structured_buffer_range, limits.max_texel_buffer_elements, size, kind)
}

/// `check_buffer_view` with the two limits given (backends that check the kind the shader
/// declares).
pub(crate) fn check_buffer_view_with(max_structured_buffer_range: u64, max_texel_buffer_elements: u32, size: u64, kind: BufferViewKind) -> Result<()> {
    let (element, what) = match kind {
        BufferViewKind::Raw => (4, "a ByteAddressBuffer".to_string()),
        BufferViewKind::Structured(stride) => (stride as u64, format!("a StructuredBuffer (stride {stride})")),
        BufferViewKind::Typed(f) => (f.pixel_size().unwrap_or(1) as u64, format!("a typed Buffer of {}", f.name().unwrap_or("?"))),
    };
    let elements = size / element;
    let bytes = elements * element;
    if let BufferViewKind::Typed(_) = kind {
        if elements > max_texel_buffer_elements as u64 {
            return Err(Error::Value(format!(
                "{what} view of {size} bytes holds {elements} texels, more than this device's max_texel_buffer_elements ({max_texel_buffer_elements}): bind a smaller buffer"
            )));
        }
    }
    if bytes > max_structured_buffer_range {
        return Err(Error::Value(format!(
            "{what} view of {size} bytes shows {bytes} bytes, more than this device's max_structured_buffer_range ({max_structured_buffer_range} bytes): bind a smaller buffer"
        )));
    }
    Ok(())
}

/// The use rules of spec §4.1 that do not depend on a pipeline: sampling a multi-plane texture
/// needs a plane view; storage needs one mip and a format with `storage`. Render-target rules
/// are in `CommandList::check_target`. Buffer SRVs and UAVs must fit the device's view limits
/// (`check_buffer_view`); CBVs show at most `max_constant_buffer_range` bytes. A buffer view
/// bound as a CBV starts at a multiple of 256 bytes and shows at most `max_constant_buffer_range`
/// bytes (a whole buffer is bound as a CBV of its first `max_constant_buffer_range` bytes).
pub(crate) fn check_bindable(class: BindingClass, r: &Resource) -> Result<()> {
    if let (Some((_, v)), BindingClass::Cbv) = (r.backend_impl().buffer_view_of(), class) {
        let max = r.device.limits().max_constant_buffer_range;
        if v.offset % crate::DYNAMIC_OFFSET_ALIGNMENT as u64 != 0 {
            return Err(Error::Value(format!("a buffer view bound as a CBV starts at a multiple of 256 bytes (offset {} given)", v.offset)));
        }
        if v.size > max as u64 {
            return Err(Error::Value(format!("a buffer view of {} bytes bound as a CBV: at most max_constant_buffer_range ({max} bytes)", v.size)));
        }
        return Ok(());
    }
    if let (Some(b), BindingClass::Srv | BindingClass::Uav) = (r.info().buffer, class) {
        let limits = r.device.limits();
        for kind in buffer_view_kinds(&b) {
            check_buffer_view(&limits, r.info().size, kind)?;
        }
        return Ok(());
    }
    let Some(t) = r.info().texture else { return Ok(()) };
    let (parent, view) = match r.backend_impl().view_of() {
        Some((p, v)) => (p.info().texture.expect("views are views of textures"), Some(v)),
        None => (t, None),
    };
    let name = parent.format.name().unwrap_or("?");
    match class {
        BindingClass::Srv | BindingClass::Uav if parent.format.planes().len() > 1 && view.is_none_or(|v| v.plane == Plane::All) => {
            Err(Error::Value(format!("a {name} texture binds one plane at a time: bind view(ViewDesc::new().with_plane(..))")))
        }
        BindingClass::Uav if parent.samples > 1 => Err(Error::Value(format!(
            "a multisampled texture ({} samples) cannot be bound as a UAV: draw into it, read it as an SRV (Texture2DMS) or resolve it first (resolve_to)",
            parent.samples
        ))),
        BindingClass::Srv | BindingClass::Uav if parent.transient => {
            Err(Error::Value(format!("a transient {name} texture cannot be bound: it is only ever a render pass target (TextureDesc::transient)")))
        }
        BindingClass::Uav if parent.subsampled => Err(Error::Value(format!("a subsampled {name} texture cannot be bound as a UAV"))),
        BindingClass::Uav if parent.no_storage => Err(Error::Value(format!("a {name} texture made with no_storage cannot be bound as a UAV"))),
        BindingClass::Uav | BindingClass::Cbv if view.is_some_and(|v| v.cube) => Err(Error::Value("a cube view binds as an SRV only (TextureCube)".into())),
        BindingClass::Uav => {
            if let Some(v) = view {
                if v.mips.len() != 1 {
                    return Err(Error::Value(format!("a storage view shows exactly one mip ({} given)", v.mips.len())));
                }
            }
            // A plane view of a depth-stencil or multi-plane texture shows the plane's format,
            // but storage is decided by the texture's format (never for depth, NV12's own caps).
            let format = match view {
                Some(_) if parent.format.is_depth() || parent.format.planes().len() > 1 => parent.format,
                Some(v) => v.format,
                None => parent.format,
            };
            if format.is_depth() || !r.device.format_caps(format).storage {
                return Err(Error::Unsupported(format!("{format:?} cannot be bound as storage on this device (format_caps)")));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(range: u64, texels: u32) -> crate::Limits {
        crate::Limits {
            max_texture_2d: 16384,
            max_texture_array_layers: 2048,
            max_buffer_size: 1 << 40,
            max_structured_buffer_range: range,
            max_texel_buffer_elements: texels,
            max_constant_buffer_range: 65536,
            max_color_targets: 8,
            max_color_target_bytes_per_sample: 64,
            max_compute_workgroup_size_x: 1024,
            max_compute_workgroups_per_dimension: 65535,
            max_srv_per_stage: 128,
            max_uav_per_stage: 64,
            max_samplers_per_stage: 16,
            min_buffer_view_offset_alignment: 16,
        }
    }

    #[test]
    fn buffer_view_limits() {
        let mib = 1u64 << 20;
        // The D3D12 limits of an RTX 3070: 2^32 - 1 bytes, 2^27 texels.
        let l = limits(u32::MAX as u64, 1 << 27);
        // the reported renderer: 4,140 MiB of 12-byte elements is past 4 GiB
        let e = check_buffer_view(&l, 4140 * mib, BufferViewKind::Structured(12)).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("max_structured_buffer_range (4294967295 bytes)") && m.contains(&(4140 * mib).to_string())), "{e}");
        // 4,096 MiB of 12-byte elements shows 2^32 - 4 bytes: whole elements only
        assert!(check_buffer_view(&l, 4096 * mib, BufferViewKind::Structured(12)).is_ok());
        assert!(check_buffer_view(&l, 4096 * mib + 7, BufferViewKind::Structured(12)).is_ok());
        assert!(check_buffer_view(&l, 4096 * mib + 8, BufferViewKind::Structured(12)).is_err());
        // raw: 2^30 - 1 words at most, the byte address is 32 bits
        assert!(check_buffer_view(&l, 4096 * mib - 1, BufferViewKind::Raw).is_ok());
        assert!(check_buffer_view(&l, 4096 * mib, BufferViewKind::Raw).is_err());
        // typed: texels first, then bytes
        assert!(check_buffer_view(&l, (1 << 27) * 4, BufferViewKind::Typed(Format::R32_UINT)).is_ok());
        let e = check_buffer_view(&l, (1 << 27) * 4 + 4, BufferViewKind::Typed(Format::R32_UINT)).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("max_texel_buffer_elements (134217728)") && m.contains("134217729 texels")), "{e}");
        assert!(check_buffer_view(&l, (1 << 27) * 4 + 3, BufferViewKind::Typed(Format::R32_UINT)).is_ok(), "a partial texel is not shown");
        let wide = limits(u32::MAX as u64, 1 << 28);
        assert!(check_buffer_view(&wide, ((1 << 28) - 1) * 16, BufferViewKind::Typed(Format::R32G32B32A32_UINT)).is_ok());
        let e = check_buffer_view(&wide, (1 << 28) * 16, BufferViewKind::Typed(Format::R32G32B32A32_UINT)).unwrap_err();
        assert!(matches!(&e, Error::Value(m) if m.contains("max_structured_buffer_range")), "{e}");
        // a small limit (WebGPU's default 128 MiB)
        let web = limits(128 * mib, 128 * mib as u32);
        assert!(check_buffer_view(&web, 128 * mib, BufferViewKind::Structured(4)).is_ok());
        assert!(check_buffer_view(&web, 128 * mib + 4, BufferViewKind::Structured(4)).is_err());
        assert!(check_buffer_view(&web, 128 * mib + 3, BufferViewKind::Raw).is_ok());
    }

    #[test]
    fn buffer_view_kinds_of_buffers() {
        let b = |stride, format| crate::BufferDesc { size: 16, stride, format, ..Default::default() };
        assert_eq!(buffer_view_kinds(&b(0, None)), vec![BufferViewKind::Raw]);
        assert_eq!(buffer_view_kinds(&b(12, None)), vec![BufferViewKind::Structured(12)]);
        assert_eq!(buffer_view_kinds(&b(0, Some(Format::R32_FLOAT))), vec![BufferViewKind::Typed(Format::R32_FLOAT)]);
        assert_eq!(buffer_view_kinds(&b(4, Some(Format::R32_FLOAT))), vec![BufferViewKind::Typed(Format::R32_FLOAT), BufferViewKind::Structured(4)]);
    }

    fn buffer_info(size: u64, stride: u32, format: Option<Format>) -> ResourceInfo {
        let b = crate::BufferDesc { size, stride, format, ..Default::default() };
        ResourceInfo { texture: None, buffer: Some(b), size, heap_size: size, row_pitch: 0, heap_type: crate::HeapType::Default }
    }

    #[test]
    fn buffer_views_resolve() {
        let l = limits(u32::MAX as u64, 1 << 27);
        let d = |offset, size, stride, format| BufferViewDesc { offset, size, stride, format };
        // The buffer's stride and format unless the view gives its own; size 0 to the end.
        let v = resolve_buffer_view(&l, &buffer_info(4800, 12, None), &d(48, 0, 0, None)).unwrap();
        assert_eq!(v, ResolvedBufferView { offset: 48, size: 4752, stride: 12, format: None });
        let v = resolve_buffer_view(&l, &buffer_info(4096, 0, Some(Format::R32_FLOAT)), &d(64, 64, 16, None)).unwrap();
        assert_eq!((v.stride, v.format), (16, Some(Format::R32_FLOAT)));
        let info = buffer_view_info(&buffer_info(4096, 0, Some(Format::R32_FLOAT)), &v);
        assert_eq!((info.size, info.buffer.unwrap().stride, info.buffer.unwrap().format), (64, 16, Some(Format::R32_FLOAT)));
        // Each kind it binds as: here typed (4-byte texels) and structured (16-byte elements).
        assert!(resolve_buffer_view(&l, &buffer_info(4096, 0, Some(Format::R32_FLOAT)), &d(4, 64, 0, None)).is_err(), "raw/device: 16");
        assert!(resolve_buffer_view(&l, &buffer_info(4096, 0, Some(Format::R32_FLOAT)), &d(16, 24, 16, None)).is_err(), "whole elements");
        // Each view against the limits with its own size.
        let small = limits(1 << 20, 1 << 18);
        assert!(resolve_buffer_view(&small, &buffer_info(4 << 20, 0, None), &d(1 << 20, 1 << 20, 0, None)).is_ok());
        assert!(resolve_buffer_view(&small, &buffer_info(4 << 20, 0, None), &d(1 << 20, (1 << 20) + 4, 0, None)).is_err());
        assert!(resolve_buffer_view(&small, &buffer_info(4 << 20, 0, Some(Format::R8_UNORM)), &d(0, (1 << 18) + 1, 0, None)).is_err(), "texels");
    }

    fn rgba() -> TextureDesc {
        TextureDesc::d2(16, 16, Format::R8G8B8A8_UNORM).with_mips(4).with_slices(4)
    }

    #[test]
    fn defaults_cover_everything() {
        let v = resolve_view(&rgba(), &ViewDesc::new()).unwrap();
        assert_eq!((v.mips, v.slices, v.plane, v.format, v.array, v.whole), (0..4, 0..4, Plane::All, Format::R8G8B8A8_UNORM, true, true));
        let one = resolve_view(&TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM), &ViewDesc::new()).unwrap();
        assert!(!one.array && one.whole);
    }

    #[test]
    fn cubes() {
        let cube = TextureDesc::d2(8, 8, Format::R16G16B16A16_FLOAT).with_slices(12);
        let v = resolve_view(&cube, &ViewDesc::new().with_cube(true)).unwrap();
        assert!(v.cube && v.array && v.whole, "two cubes: a cube array");
        let v = resolve_view(&cube, &ViewDesc::new().with_slices(6..12).with_cube(true)).unwrap();
        assert!(v.cube && !v.array && !v.whole);
        assert!(resolve_view(&cube, &ViewDesc::new().with_slices(0..6).with_cube(true).with_array(true)).unwrap().array);
        assert!(resolve_view(&cube, &ViewDesc::new().with_cube(true).with_array(false)).is_err(), "several cubes");
        assert!(resolve_view(&cube, &ViewDesc::new().with_slices(0..4).with_cube(true)).is_err(), "6 per cube");
        assert!(resolve_view(&TextureDesc::d2(8, 4, Format::R8G8B8A8_UNORM).with_slices(6), &ViewDesc::new().with_cube(true)).is_err(), "square");
        assert!(resolve_view(&TextureDesc::d3(8, 8, 6, Format::R8G8B8A8_UNORM), &ViewDesc::new().with_cube(true)).is_err(), "2D");
    }

    #[test]
    fn ranges() {
        let v = resolve_view(&rgba(), &ViewDesc::new().with_mips(1..3).with_slices(2..3)).unwrap();
        assert_eq!((v.mips, v.slices, v.array, v.whole), (1..3, 2..3, false, false));
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_slices(2..3).with_array(true)).unwrap().array);
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_mips(3..5)).is_err());
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_mips(2..2)).is_err());
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_slices(0..2).with_array(false)).is_err());
        assert!(resolve_view(&TextureDesc::d3(4, 4, 4, Format::R8G8B8A8_UNORM), &ViewDesc::new().with_array(true)).is_err());
        assert_eq!(ResolvedView::mip(&rgba(), 2), resolve_view(&rgba(), &ViewDesc::new().with_mips(2..3)).unwrap());
    }

    #[test]
    fn formats() {
        let srgb = ViewDesc::new().with_format(Format::R8G8B8A8_UNORM_SRGB);
        assert!(resolve_view(&rgba(), &srgb).is_err(), "needs mutable_format");
        assert_eq!(resolve_view(&rgba().with_mutable_format(true), &srgb).unwrap().format, Format::R8G8B8A8_UNORM_SRGB);
        assert!(resolve_view(&rgba().with_mutable_format(true), &ViewDesc::new().with_format(Format::R32_FLOAT)).is_err(), "outside the family");
        assert!(resolve_view(&rgba(), &ViewDesc::new().with_format(Format::R8G8B8A8_UNORM)).is_ok(), "its own format needs nothing");
        let bc = TextureDesc::d2(8, 8, Format::BC7_UNORM).with_mutable_format(true);
        assert!(resolve_view(&bc, &ViewDesc::new().with_format(Format::BC7_UNORM_SRGB)).is_ok());
    }

    #[test]
    fn planes() {
        let ds = TextureDesc::d2(8, 8, Format::D24_UNORM_S8_UINT).with_slices(2);
        let s = resolve_view(&ds, &ViewDesc::new().with_plane(Plane::Stencil)).unwrap();
        assert_eq!((s.plane, s.plane_index, s.format, s.whole), (Plane::Stencil, 1, Format::R8_UINT, false));
        assert!(resolve_view(&ds, &ViewDesc::new().with_plane(Plane::Depth).with_format(Format::R32_UINT)).is_err());
        // the depth target view of a depth-stencil texture: both planes
        let all = resolve_view(&ds, &ViewDesc::new().with_slices(1..2)).unwrap();
        assert_eq!((all.plane, all.format, all.whole), (Plane::All, Format::D24_UNORM_S8_UINT, false));
        assert!(resolve_view(&ds, &ViewDesc::new()).unwrap().whole);
        assert!(resolve_view(&TextureDesc::d2(8, 8, Format::NV12), &ViewDesc::new()).is_err());
        let nv = TextureDesc::d2(8, 8, Format::NV12);
        assert_eq!(resolve_view(&nv, &ViewDesc::new().with_plane(Plane::Uv)).unwrap().format, Format::R8G8_UNORM);
        let d32 = resolve_view(&TextureDesc::d2(8, 8, Format::D32_FLOAT), &ViewDesc::new().with_plane(Plane::Depth)).unwrap();
        assert_eq!((d32.plane, d32.whole), (Plane::All, true));
        let info = ResourceInfo { texture: Some(nv), buffer: None, size: 0, heap_size: 0, row_pitch: 0, heap_type: crate::HeapType::Default };
        let uv = view_info(&info, &resolve_view(&nv, &ViewDesc::new().with_plane(Plane::Uv)).unwrap(), 1);
        assert_eq!((uv.width(), uv.height(), uv.row_pitch, uv.texture.unwrap().format), (4, 4, 8, Format::R8G8_UNORM));
    }
}
