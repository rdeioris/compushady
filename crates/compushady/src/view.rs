//! Texture views: any mip range, slice range, family format and plane
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §4).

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
    /// `None`: an array view when it shows more than one slice. `Some(true)` forces a 2D array
    /// view of one slice (to bind a `Texture2DArray`).
    pub array: Option<bool>,
}

impl Default for ViewDesc {
    fn default() -> Self {
        Self::new()
    }
}

impl ViewDesc {
    pub fn new() -> Self {
        Self { mips: 0..ALL, slices: 0..ALL, format: None, plane: Plane::All, array: None }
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
    pub array: bool,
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
    let array = match v.array {
        None => slices.len() > 1,
        Some(true) if desc.dimension == TextureDimension::D3 => return Err(Error::Value("3D textures have no array views".into())),
        Some(false) if slices.len() > 1 => return Err(Error::Value("a view of several slices is an array view".into())),
        Some(a) => a,
    };
    let whole = mips.len() as u32 == desc.mips.max(1) && slices.len() as u32 == desc.slices.max(1) && info.plane == Plane::All;
    Ok(ResolvedView { mips, slices, plane: info.plane, plane_index, format, array, whole })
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

/// The use rules of spec §4.1 that do not depend on a pipeline: sampling a multi-plane texture
/// needs a plane view; storage needs one mip and a format with `storage`. Render-target rules
/// are in `CommandList::check_target`.
pub(crate) fn check_bindable(class: BindingClass, r: &Resource) -> Result<()> {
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
