//! Raster state of graphics pipelines: blending, depth, culling and topology
//! (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §3.1).

use crate::{Error, Format, RasterizerDesc, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlendFactor {
    Zero, One, Src, OneMinusSrc, SrcAlpha, OneMinusSrcAlpha, Dst, OneMinusDst, DstAlpha, OneMinusDstAlpha,
    SrcAlphaSaturated, Constant, OneMinusConstant,
    /// Dual-source blending: the pixel shader's second output for target 0
    /// (`SV_Target1` with `[[vk::location(0)]] [[vk::index(1)]]`).
    Src1, OneMinusSrc1, Src1Alpha, OneMinusSrc1Alpha,
}

impl BlendFactor {
    pub fn is_dual_source(self) -> bool {
        matches!(self, Self::Src1 | Self::OneMinusSrc1 | Self::Src1Alpha | Self::OneMinusSrc1Alpha)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendOp { #[default] Add, Subtract, ReverseSubtract, Min, Max }

/// Channels written to a colour target: R = 1, G = 2, B = 4, A = 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ColorWrites(pub u8);

impl ColorWrites {
    pub const R: Self = Self(1);
    pub const G: Self = Self(2);
    pub const B: Self = Self(4);
    pub const A: Self = Self(8);
    pub const ALL: Self = Self(15);
    pub const NONE: Self = Self(0);
}

impl Default for ColorWrites {
    fn default() -> Self { Self::ALL }
}

/// `src * src_factor (op) dst * dst_factor`. The default is `src * One + dst * Zero` (no blending).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BlendComponent { pub src: BlendFactor, pub dst: BlendFactor, pub op: BlendOp }

impl Default for BlendComponent {
    fn default() -> Self { Self { src: BlendFactor::One, dst: BlendFactor::Zero, op: BlendOp::Add } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct BlendState { pub color: BlendComponent, pub alpha: BlendComponent, pub write_mask: ColorWrites }

impl BlendState {
    /// No blending (both components are `One`/`Zero`/`Add`); the write mask may still differ.
    pub fn is_disabled(&self) -> bool {
        self.color == BlendComponent::default() && self.alpha == BlendComponent::default()
    }
    fn uses_dual_source(&self) -> bool {
        [self.color.src, self.color.dst, self.alpha.src, self.alpha.dst].iter().any(|f| f.is_dual_source())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompareOp { Never, Less, Equal, LessEqual, Greater, NotEqual, GreaterEqual, Always }

#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct DepthBias { pub constant: i32, pub slope: f32, pub clamp: f32 }

impl DepthBias {
    pub fn is_zero(&self) -> bool { *self == Self::default() }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthState {
    pub compare: CompareOp,
    /// Write depth (ignored without a depth target).
    pub write: bool,
    pub bias: DepthBias,
}

impl Default for DepthState {
    fn default() -> Self { Self { compare: CompareOp::Less, write: true, bias: DepthBias::default() } }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum CullMode { None, Front, #[default] Back }

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Topology { #[default] TriangleList, TriangleStrip, LineList, LineStrip, PointList }

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RasterState {
    pub rtv_formats: Vec<Format>,
    pub dsv_format: Option<Format>,
    pub blend: Vec<BlendState>,
    pub depth: DepthState,
    pub cull: CullMode,
    pub topology: Topology,
    /// Samples per pixel of the targets the pipeline draws into (1: no multisampling).
    pub samples: u32,
    /// The views a draw renders to (1: no multiview).
    pub views: u32,
    pub alpha_to_coverage: bool,
    pub depth_clamp: bool,
    pub conservative: bool,
    pub depth_bounds: bool,
    /// Draws in passes with a density map (and only in those).
    pub density_map: bool,
    /// Control points a patch of a tessellation pipeline (0: no tessellation).
    pub patch_control_points: u32,
    /// The vertex buffer slots (`RasterizerDesc::vertex_buffers`); empty: none.
    pub vertex: Vec<crate::render_pass::VertexSlot>,
}

impl RasterState {
    /// Today's state (the tests check that defaults reproduce it).
    #[cfg(test)]
    pub fn is_default(&self) -> bool {
        self.blend.iter().all(|b| *b == BlendState::default())
            && (self.dsv_format.is_none() || self.depth == DepthState::default())
            && self.cull == CullMode::Back
            && self.topology == Topology::TriangleList
    }

    pub fn uses_dual_source(&self) -> bool {
        self.blend.iter().any(|b| b.uses_dual_source())
    }
}

/// Merge a descriptor's formats and state with the formats of its targets and validate them.
///
/// Beyond what the spec lists, it refuses mesh pipelines whose topology is not `TriangleList`
/// (D3D12 mesh PSOs take no topology; the mesh shader decides what it emits).
pub(crate) fn resolve(desc: &RasterizerDesc<'_>, targets: (&[Format], Option<Format>), dual_source: bool, mesh: bool) -> Result<RasterState> {
    let (target_colors, target_depth) = targets;
    if !desc.rtv_formats.is_empty() && !target_colors.is_empty() && desc.rtv_formats != target_colors {
        return Err(Error::Value(format!("rtv_formats {:?} do not match the formats of rtv {:?}", desc.rtv_formats, target_colors)));
    }
    if let (Some(a), Some(b)) = (desc.dsv_format, target_depth) {
        if a != b {
            return Err(Error::Value(format!("dsv_format {a:?} does not match the format of dsv {b:?}")));
        }
    }
    let rtv_formats: Vec<Format> = if desc.rtv_formats.is_empty() { target_colors.to_vec() } else { desc.rtv_formats.to_vec() };
    let dsv_format = desc.dsv_format.or(target_depth);
    if rtv_formats.is_empty() && dsv_format.is_none() {
        return Err(Error::Value("a Rasterizer needs at least one render target or a depth target (or their formats)".into()));
    }
    if rtv_formats.len() > 8 {
        return Err(Error::Value(format!("at most 8 render targets ({} given)", rtv_formats.len())));
    }
    if let Some(f) = rtv_formats.iter().find(|f| f.is_depth()) {
        return Err(Error::Value(format!("{f:?} is a depth format: it cannot be a colour target")));
    }
    if let Some(f) = dsv_format {
        if !f.is_depth() {
            return Err(Error::Value(format!("the depth target needs a depth format ({f:?} given)")));
        }
    }
    let blend = if desc.blend.is_empty() {
        vec![BlendState::default(); rtv_formats.len()]
    } else if desc.blend.len() != rtv_formats.len() {
        return Err(Error::Value(format!("{} blend states for {} colour targets", desc.blend.len(), rtv_formats.len())));
    } else {
        desc.blend.to_vec()
    };
    if let Some(b) = blend.iter().find(|b| b.write_mask.0 > ColorWrites::ALL.0) {
        return Err(Error::Value(format!("write mask {:#x}: only R, G, B and A (0x1, 0x2, 0x4, 0x8) exist", b.write_mask.0)));
    }
    let vertex = vertex_slots(desc.vertex_buffers)?;
    if mesh && !vertex.is_empty() {
        return Err(Error::Value("mesh pipelines have no vertex buffers".into()));
    }
    let state = RasterState { rtv_formats, dsv_format, blend, depth: desc.depth, cull: desc.cull, topology: desc.topology, samples: 1, views: 1, alpha_to_coverage: desc.alpha_to_coverage, depth_clamp: desc.depth_clamp, conservative: desc.conservative, depth_bounds: desc.depth_bounds, density_map: desc.density_map, patch_control_points: 0, vertex };
    if state.uses_dual_source() {
        if state.rtv_formats.len() != 1 {
            return Err(Error::Value("dual-source blending (Src1 factors) needs exactly one colour target".into()));
        }
        if !dual_source {
            return Err(Error::Unsupported("dual-source blending on this device".into()));
        }
    }
    if mesh && state.topology != Topology::TriangleList {
        return Err(Error::Value("mesh pipelines draw what the mesh shader outputs: topology must be TriangleList".into()));
    }
    Ok(state)
}

/// The most vertex buffers, and attributes over all of them, a pipeline has: the least every
/// Vulkan device takes (`maxVertexInputBindings`, `maxVertexInputAttributes`), D3D12's are larger.
pub const MAX_VERTEX_BUFFERS: usize = 16;
/// The longest vertex stride (`maxVertexInputBindingStride`'s least).
pub const MAX_VERTEX_STRIDE: u32 = 2048;
/// The largest attribute offset (`maxVertexInputAttributeOffset`'s least).
pub const MAX_ATTRIBUTE_OFFSET: u32 = 2047;

/// Checked vertex buffer layouts.
fn vertex_slots(layouts: &[crate::VertexBufferLayout<'_>]) -> Result<Vec<crate::render_pass::VertexSlot>> {
    if layouts.len() > MAX_VERTEX_BUFFERS {
        return Err(Error::Value(format!("{} vertex buffers (at most {MAX_VERTEX_BUFFERS})", layouts.len())));
    }
    let attributes: usize = layouts.iter().map(|l| l.attributes.len()).sum();
    if attributes > MAX_VERTEX_BUFFERS {
        return Err(Error::Value(format!("{attributes} vertex attributes (at most {MAX_VERTEX_BUFFERS})")));
    }
    let mut seen = 0u32;
    for (slot, l) in layouts.iter().enumerate() {
        if l.stride % 4 != 0 || l.stride > MAX_VERTEX_STRIDE {
            return Err(Error::Value(format!("vertex buffer {slot}: stride {} (a multiple of 4, at most {MAX_VERTEX_STRIDE})", l.stride)));
        }
        for a in l.attributes {
            if a.location >= 32 || seen & (1 << a.location) != 0 {
                return Err(Error::Value(format!("vertex buffer {slot}: location {} (below 32, once per pipeline)", a.location)));
            }
            seen |= 1 << a.location;
            if a.offset % 4 != 0 || a.offset > MAX_ATTRIBUTE_OFFSET || (l.stride > 0 && a.offset + a.format.size() > l.stride) {
                return Err(Error::Value(format!(
                    "vertex buffer {slot}: location {} at offset {} (a multiple of 4, at most {MAX_ATTRIBUTE_OFFSET}, its {} bytes inside the stride of {})",
                    a.location,
                    a.offset,
                    a.format.size(),
                    l.stride
                )));
            }
        }
    }
    Ok(layouts.iter().map(|l| crate::render_pass::VertexSlot { stride: l.stride, per_instance: l.per_instance, attributes: l.attributes.to_vec() }).collect())
}

/// The sample count of a pipeline: `desc.samples` (0: unset) and the counts of its baked
/// targets must agree; a pipeline with neither draws one sample per pixel.
pub(crate) fn resolve_samples(desc_samples: u32, targets: &[u32]) -> Result<u32> {
    if desc_samples != 0 && !crate::SAMPLE_COUNTS.contains(&desc_samples) {
        return Err(Error::Value(format!("invalid number of samples {desc_samples} (1, 2, 4 or 8; 0 takes it from the targets)")));
    }
    let Some(first) = targets.first().copied() else { return Ok(desc_samples.max(1)) };
    if targets.iter().any(|s| *s != first) {
        return Err(Error::Value(format!("render and depth targets must have the same sample count ({targets:?} given)")));
    }
    if desc_samples != 0 && desc_samples != first {
        return Err(Error::Value(format!("samples ({desc_samples}) does not match the sample count of the targets ({first})")));
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RGBA: Format = Format::R8G8B8A8_UNORM;
    const D32: Format = Format::D32_FLOAT;

    fn ok(desc: RasterizerDesc<'_>, targets: (&[Format], Option<Format>)) -> RasterState {
        resolve(&desc, targets, true, false).unwrap()
    }

    fn value_err(r: Result<RasterState>) -> bool {
        matches!(r, Err(Error::Value(_)))
    }

    #[test]
    fn defaults_reproduce_today() {
        let s = ok(RasterizerDesc::default(), (&[RGBA], Some(D32)));
        assert_eq!(s.rtv_formats, [RGBA]);
        assert_eq!(s.dsv_format, Some(D32));
        assert_eq!(s.blend, [BlendState::default()]);
        assert!(s.is_default());
    }

    #[test]
    fn formats_only() {
        let s = ok(RasterizerDesc { rtv_formats: &[RGBA, RGBA], dsv_format: Some(D32), ..Default::default() }, (&[], None));
        assert_eq!(s.rtv_formats, [RGBA, RGBA]);
        assert_eq!(s.blend.len(), 2);
    }

    #[test]
    fn formats_must_agree_with_targets() {
        let d = RasterizerDesc { rtv_formats: &[Format::R32_FLOAT], ..Default::default() };
        assert!(value_err(resolve(&d, (&[RGBA], None), true, false)));
        let d = RasterizerDesc { dsv_format: Some(D32), ..Default::default() };
        assert!(resolve(&d, (&[RGBA], Some(D32)), true, false).is_ok());
    }

    #[test]
    fn samples_come_from_the_targets_or_the_description() {
        assert_eq!(resolve_samples(0, &[]).unwrap(), 1);
        assert_eq!(resolve_samples(4, &[]).unwrap(), 4);
        assert_eq!(resolve_samples(0, &[4, 4]).unwrap(), 4);
        assert_eq!(resolve_samples(4, &[4]).unwrap(), 4);
        assert_eq!(resolve_samples(1, &[1]).unwrap(), 1);
        for (desc, targets) in [(4, &[1][..]), (1, &[4]), (0, &[4, 1]), (3, &[]), (16, &[])] {
            assert!(matches!(resolve_samples(desc, targets), Err(Error::Value(_))), "{desc} {targets:?}");
        }
    }

    #[test]
    fn nothing_to_draw_into() {
        assert!(value_err(resolve(&RasterizerDesc::default(), (&[], None), true, false)));
    }

    #[test]
    fn depth_format_must_be_depth_and_colour_must_not() {
        let d = RasterizerDesc { dsv_format: Some(RGBA), ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
        let d = RasterizerDesc { rtv_formats: &[D32], ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn at_most_eight_targets() {
        let d = RasterizerDesc { rtv_formats: &[RGBA; 9], ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn blend_count_must_match() {
        let b = [BlendState::default(); 2];
        let d = RasterizerDesc { rtv_formats: &[RGBA], blend: &b, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn dual_source_rules() {
        let dual = BlendState { color: BlendComponent { src: BlendFactor::One, dst: BlendFactor::Src1, op: BlendOp::Add }, ..Default::default() };
        let one = [dual];
        let d = RasterizerDesc { rtv_formats: &[RGBA], blend: &one, ..Default::default() };
        assert!(resolve(&d, (&[], None), true, false).unwrap().uses_dual_source());
        assert!(matches!(resolve(&d, (&[], None), false, false), Err(Error::Unsupported(_))));
        let two = [dual, BlendState::default()];
        let d = RasterizerDesc { rtv_formats: &[RGBA, RGBA], blend: &two, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, false)));
    }

    #[test]
    fn mesh_pipelines_take_triangle_lists_only() {
        let d = RasterizerDesc { rtv_formats: &[RGBA], topology: Topology::LineList, ..Default::default() };
        assert!(value_err(resolve(&d, (&[], None), true, true)));
        assert!(resolve(&d, (&[], None), true, false).is_ok());
    }

    #[test]
    fn write_mask_has_four_bits() {
        let b = [BlendState { write_mask: ColorWrites(0x1F), ..Default::default() }];
        assert!(value_err(resolve(&RasterizerDesc { rtv_formats: &[RGBA], blend: &b, ..Default::default() }, (&[], None), true, false)));
        let b = [BlendState { write_mask: ColorWrites(0xF), ..Default::default() }];
        assert!(resolve(&RasterizerDesc { rtv_formats: &[RGBA], blend: &b, ..Default::default() }, (&[], None), true, false).is_ok());
    }

    #[test]
    fn dsv_format_must_match_dsv() {
        let d = RasterizerDesc { dsv_format: Some(Format::R32_FLOAT), ..Default::default() };
        match resolve(&d, (&[RGBA], Some(D32)), true, false) {
            Err(Error::Value(m)) => assert!(m.contains("dsv_format"), "{m}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn every_non_default_field_is_not_default() {
        let blended = [BlendState { color: BlendComponent { src: BlendFactor::SrcAlpha, dst: BlendFactor::OneMinusSrcAlpha, op: BlendOp::Add }, ..Default::default() }];
        let red_only = [BlendState { write_mask: ColorWrites::R, ..Default::default() }];
        let reverse_z = DepthState { compare: CompareOp::GreaterEqual, ..Default::default() };
        let cases = [
            ("blend", RasterizerDesc { blend: &blended, ..Default::default() }),
            ("write mask", RasterizerDesc { blend: &red_only, ..Default::default() }),
            ("cull", RasterizerDesc { cull: CullMode::None, ..Default::default() }),
            ("topology", RasterizerDesc { topology: Topology::LineList, ..Default::default() }),
            ("depth", RasterizerDesc { depth: reverse_z, ..Default::default() }),
        ];
        for (what, d) in cases {
            assert!(!ok(d, (&[RGBA], Some(D32))).is_default(), "{what}");
        }
    }

    #[test]
    fn depth_state_is_irrelevant_without_depth() {
        let d = RasterizerDesc { rtv_formats: &[RGBA], depth: DepthState { compare: CompareOp::Always, ..Default::default() }, ..Default::default() };
        assert!(ok(d, (&[], None)).is_default());
    }
}
