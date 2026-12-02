//! Acceleration structures: descriptions, the core checks of builds and updates, and the
//! record of each structure's last build (spec 2026-11-28-ray-tracing-design §3).
use std::sync::{Arc, Mutex, Weak};

use crate::backend::{self, ResourceImpl};
use crate::tracker::KeyMap;
use crate::{Buffer, Device, Error, IndexFormat, Resource, Result, TrackGuard};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildPreference {
    #[default]
    FastTrace,
    FastBuild,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccelFlags {
    pub prefer: BuildPreference,
    /// Allow `BuildMode::Update` (refits) of the structure.
    pub allow_update: bool,
}

/// Vertex positions of BLAS triangles. `F16x4` and `Snorm16x4`: the fourth component is ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VertexFormat {
    #[default]
    F32x3,
    F16x4,
    Snorm16x4,
}

impl VertexFormat {
    /// Bytes of one component: vertex offsets and strides are multiples of it.
    pub fn component_size(self) -> u32 {
        match self {
            VertexFormat::F32x3 => 4,
            VertexFormat::F16x4 | VertexFormat::Snorm16x4 => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GeometryFlags {
    /// No any-hit: opaque geometry never produces `CANDIDATE_NON_OPAQUE_TRIANGLE`.
    pub opaque: bool,
    pub no_duplicate_any_hit: bool,
}

impl Default for GeometryFlags {
    fn default() -> Self {
        Self { opaque: true, no_duplicate_any_hit: false }
    }
}

/// The shape of one BLAS geometry, enough to size the BLAS; no buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeometryDesc {
    /// `index_format: None`: no index buffer, every three vertices are a triangle.
    Triangles { vertex_format: VertexFormat, max_vertices: u32, index_format: Option<IndexFormat>, max_indices: u32, flags: GeometryFlags },
    Aabbs { max_count: u32, flags: GeometryFlags },
}

pub struct BlasDesc<'a> {
    pub geometry: &'a [GeometryDesc],
    pub flags: AccelFlags,
}

pub struct TlasDesc {
    pub max_instances: u32,
    pub flags: AccelFlags,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BuildMode {
    #[default]
    Build,
    /// Refit a structure built with `allow_update`: same counts, same instance flags and BLASes.
    Update,
}

/// Instance flags override geometry flags. The default keeps the geometry's flags, culls back
/// faces only by ray flags, and uses the API's front face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InstanceFlags {
    pub force_opaque: bool,
    pub force_non_opaque: bool,
    /// Triangle facing culling disabled.
    pub no_cull: bool,
    /// Counter-clockwise triangles face front.
    pub front_ccw: bool,
}

/// Geometry of a [`Blas`] build; buffers live in GPU memory (`HeapType::Default`). Formats come
/// from the BLAS's [`GeometryDesc`].
pub enum BlasGeometry<'a> {
    /// `vertex_count` positions every `vertex_stride` bytes from `vertex_offset`; `indices` start
    /// at `index_offset` bytes (a multiple of the index size).
    Triangles { vertices: &'a Buffer, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<&'a Buffer>, index_offset: u64, index_count: u32 },
    /// Procedural primitives: `count` boxes of 6 x f32 (min xyz, max xyz) every `stride` bytes.
    Aabbs { aabbs: &'a Buffer, offset: u64, stride: u32, count: u32 },
}

/// What the checks read of a `BlasGeometry` (no buffers, so the checks are unit-testable).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputShape {
    Triangles { vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<(u64, u32)> },
    Aabbs { offset: u64, stride: u32, count: u32 },
}

impl BlasGeometry<'_> {
    pub(crate) fn input_shape(&self) -> InputShape {
        match *self {
            BlasGeometry::Triangles { vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count, .. } => {
                InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices: indices.map(|_| (index_offset, index_count)) }
            }
            BlasGeometry::Aabbs { offset, stride, count, .. } => InputShape::Aabbs { offset, stride, count },
        }
    }
}

/// The counts of one geometry of a build: an update must repeat them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Shape {
    Triangles { vertices: u32, indices: u32 },
    Aabbs { count: u32 },
}

/// A recorded build: what an update of the structure must match.
#[derive(Debug, Clone)]
pub(crate) enum Built {
    Blas(Vec<Shape>),
    /// Per instance: the BLAS and the instance flags. The `Weak` keeps the `AccelState`
    /// allocation alive, so a BLAS created after this one is dropped never compares equal to it
    /// (a bare address could be reused).
    Tlas(Vec<(Weak<AccelState>, InstanceFlags)>),
}

impl PartialEq for Built {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Built::Blas(a), Built::Blas(b)) => a == b,
            (Built::Tlas(a), Built::Tlas(b)) => a.len() == b.len() && a.iter().zip(b).all(|((x, f), (y, g))| Weak::ptr_eq(x, y) && f == g),
            _ => false,
        }
    }
}

pub(crate) enum AccelKind {
    Blas(Vec<GeometryDesc>),
    Tlas { max_instances: u32 },
}

/// The core side of a BLAS or TLAS: its description and its last submitted build.
pub(crate) struct AccelState {
    pub(crate) kind: AccelKind,
    /// Read by the update checks.
    pub(crate) flags: AccelFlags,
    /// Set at submit, under the device state lock (which orders submissions).
    pub(crate) submitted: Mutex<Option<Built>>,
}

impl AccelState {
    pub(crate) fn new(kind: AccelKind, flags: AccelFlags) -> Self {
        Self { kind, flags, submitted: Mutex::new(None) }
    }

    pub(crate) fn key(self: &Arc<Self>) -> usize {
        Arc::as_ptr(self) as usize
    }

    pub(crate) fn submitted(&self) -> Option<Built> {
        self.submitted.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// A check that needs the submitted state, run at submit.
pub(crate) enum SubmitCheck {
    /// A TLAS build referenced this BLAS before anything in the list built it.
    Built(Arc<AccelState>),
    /// An update was checked against this submitted build: it must still be the last one.
    Same(Arc<AccelState>, Built),
}

/// One step of a list's builds, in record order.
enum Step {
    /// A build or update of the structure (its record is the last one in `built`).
    Build,
    /// A check against the submitted builds.
    Check(SubmitCheck),
}

/// The builds a command list recorded, and its submit-time checks.
#[derive(Default)]
pub(crate) struct AccelList {
    built: KeyMap<usize, (Arc<AccelState>, Built)>,
    /// The builds and the checks in record order: the checks are walked in it at submit, so a
    /// check sees exactly the builds recorded before it (reusable lists, spec
    /// 2026-12-02-reusable-command-lists §3.2).
    steps: Vec<Step>,
}

impl AccelList {
    /// `state`'s last build: recorded earlier in this list, else submitted.
    pub(crate) fn last_build(&self, state: &Arc<AccelState>) -> Option<Built> {
        match self.built.get(&state.key()) {
            Some((_, b)) => Some(b.clone()),
            None => state.submitted(),
        }
    }

    pub(crate) fn record(&mut self, state: &Arc<AccelState>, built: Built) {
        self.built.insert(state.key(), (state.clone(), built));
        self.steps.push(Step::Build);
    }

    /// The list builds or updates at least one structure.
    pub(crate) fn has_builds(&self) -> bool {
        !self.built.is_empty()
    }

    /// An update of `state` to `built` (spec §3.2): the structure allows updates, and its last
    /// build (earlier in this list, else submitted: Q6) has the same counts, or the same
    /// instances' BLASes and flags. An update that relies on a submitted build is checked
    /// again at submit.
    pub(crate) fn check_update(&mut self, state: &Arc<AccelState>, built: &Built) -> Result<()> {
        if !state.flags.allow_update {
            return Err(Error::Value("update of an acceleration structure created without allow_update".into()));
        }
        let (last, submitted) = match self.built.get(&state.key()) {
            Some((_, b)) => (b.clone(), false),
            None => match state.submitted() {
                Some(b) => (b, true),
                None => return Err(Error::Value("update of an acceleration structure that no earlier build (in this list or a submitted one) has built".into())),
            },
        };
        if &last != built {
            return Err(Error::Value(match built {
                Built::Blas(_) => "a BLAS update must keep the vertex, index and box counts of the build it refits".into(),
                Built::Tlas(_) => "a TLAS update must keep the instance count, BLASes and instance flags of the build it refits".into(),
            }));
        }
        if submitted {
            self.steps.push(Step::Check(SubmitCheck::Same(state.clone(), last)));
        }
        Ok(())
    }

    /// A TLAS build references `blas`: it must be built before (earlier in this list, or by a
    /// list submitted before this one).
    pub(crate) fn require_built(&mut self, blas: &Arc<AccelState>) {
        if self.last_build(blas).is_none() {
            self.steps.push(Step::Check(SubmitCheck::Built(blas.clone())));
        }
    }

    /// Run at submit under the device state lock, before the backend submit, walking the builds
    /// and checks in record order. A pending `Built` check is met only by a submitted build: a
    /// build later in this list comes too late.
    pub(crate) fn check_submit(&self) -> Result<()> {
        for step in &self.steps {
            let c = match step {
                Step::Build => continue,
                Step::Check(c) => c,
            };
            match c {
                SubmitCheck::Built(s) => {
                    if s.submitted().is_none() {
                        return Err(Error::Value("a TLAS build references a BLAS that no earlier build has built".into()));
                    }
                }
                SubmitCheck::Same(s, b) => {
                    if s.submitted().as_ref() != Some(b) {
                        return Err(Error::Value("an update no longer matches the structure's last build: another list rebuilt it".into()));
                    }
                }
            }
        }
        Ok(())
    }

    /// Run at submit, once the backend accepted the list (at every submission of a reusable
    /// list).
    pub(crate) fn commit(&self) {
        for (state, built) in self.built.values() {
            *state.submitted.lock().unwrap_or_else(|e| e.into_inner()) = Some(built.clone());
        }
    }
}

pub(crate) fn check_blas_desc(geometry: &[GeometryDesc]) -> Result<()> {
    if geometry.is_empty() {
        return Err(Error::Value("a BLAS needs at least one geometry".into()));
    }
    for (i, g) in geometry.iter().enumerate() {
        let room = match *g {
            // A triangle needs three indices (whole triangles only), or three vertices without.
            GeometryDesc::Triangles { max_vertices, index_format: Some(_), max_indices, .. } => max_vertices > 0 && max_indices >= 3 && max_indices % 3 == 0,
            GeometryDesc::Triangles { max_vertices, index_format: None, .. } => max_vertices >= 3,
            GeometryDesc::Aabbs { max_count, .. } => max_count > 0,
        };
        if !room {
            return Err(Error::Value(format!(
                "geometry {i}: a BLAS geometry needs room for at least one primitive (triangles: at least 3 vertices, or a non-zero multiple of 3 indices)"
            )));
        }
    }
    Ok(())
}

pub(crate) fn check_instance_flags(flags: InstanceFlags) -> Result<()> {
    if flags.force_opaque && flags.force_non_opaque {
        return Err(Error::Value("an instance cannot force both opaque and non-opaque".into()));
    }
    Ok(())
}

/// Check a build's inputs against the BLAS description (spec §3.2, Q11); returns its counts.
pub(crate) fn check_inputs(descs: &[GeometryDesc], inputs: &[InputShape]) -> Result<Vec<Shape>> {
    if descs.len() != inputs.len() {
        return Err(Error::Value(format!("{} geometries, the BLAS was created with {}", inputs.len(), descs.len())));
    }
    let bad = |what: String| Err(Error::Value(what));
    let mut shapes = Vec::with_capacity(inputs.len());
    for (i, (d, g)) in descs.iter().zip(inputs).enumerate() {
        match (*d, *g) {
            (GeometryDesc::Triangles { vertex_format, max_vertices, index_format, max_indices, .. }, InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices }) => {
                let c = vertex_format.component_size();
                if vertex_offset % c as u64 != 0 || vertex_stride % c != 0 || vertex_stride == 0 {
                    return bad(format!("geometry {i}: vertex offset and stride must be multiples of {c} (stride non-zero)"));
                }
                if vertex_count > max_vertices {
                    return bad(format!("geometry {i}: {vertex_count} vertices, the BLAS holds at most {max_vertices}"));
                }
                let index_count = match (index_format, indices) {
                    (Some(f), Some((offset, count))) => {
                        if offset % f.size() != 0 {
                            return bad(format!("geometry {i}: the index offset must be a multiple of {}", f.size()));
                        }
                        if count > max_indices {
                            return bad(format!("geometry {i}: {count} indices, the BLAS holds at most {max_indices}"));
                        }
                        if count % 3 != 0 {
                            return bad(format!("geometry {i}: {count} indices are not whole triangles"));
                        }
                        count
                    }
                    (None, None) => {
                        if vertex_count % 3 != 0 {
                            return bad(format!("geometry {i}: {vertex_count} vertices without indices are not whole triangles"));
                        }
                        0
                    }
                    (Some(_), None) => return bad(format!("geometry {i}: the BLAS has an index format but the build has no indices")),
                    (None, Some(_)) => return bad(format!("geometry {i}: the BLAS has no index format but the build has indices")),
                };
                shapes.push(Shape::Triangles { vertices: vertex_count, indices: index_count });
            }
            (GeometryDesc::Aabbs { max_count, .. }, InputShape::Aabbs { offset, stride, count }) => {
                if offset % 8 != 0 {
                    return bad(format!("geometry {i}: the AABB offset must be a multiple of 8"));
                }
                if stride % 8 != 0 || stride < 24 {
                    return bad(format!("geometry {i}: the AABB stride must be a multiple of 8, at least 24"));
                }
                if count > max_count {
                    return bad(format!("geometry {i}: {count} boxes, the BLAS holds at most {max_count}"));
                }
                shapes.push(Shape::Aabbs { count });
            }
            _ => return bad(format!("geometry {i}: not the kind the BLAS was created with")),
        }
    }
    Ok(shapes)
}

/// Metal's own offset rules, on top of the core ones (MTLAccelerationStructure.h): the vertex
/// buffer offset "must be a multiple of the vertex stride", the bounding box buffer offset "must
/// be a multiple of the bounding box stride". Checked before recording, so a refused build leaves
/// the list usable.
pub(crate) fn check_metal_offsets(inputs: &[InputShape]) -> Result<()> {
    for (i, g) in inputs.iter().enumerate() {
        let (what, offset, stride) = match *g {
            InputShape::Triangles { vertex_offset, vertex_stride, .. } => ("vertex", vertex_offset, vertex_stride),
            InputShape::Aabbs { offset, stride, .. } => ("AABB", offset, stride),
        };
        if stride != 0 && offset % stride as u64 != 0 {
            return Err(Error::Value(format!("geometry {i}: Metal needs the {what} offset ({offset}) to be a multiple of the {what} stride ({stride})")));
        }
    }
    Ok(())
}

/// The backend view of a build's geometry.
pub(crate) fn blas_geometry_impl<'a>(geometry: &[BlasGeometry<'a>]) -> Vec<backend::BlasGeometryImpl<'a>> {
    geometry
        .iter()
        .map(|g| match *g {
            BlasGeometry::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count } => backend::BlasGeometryImpl::Triangles {
                vertices: vertices.inner.as_ref(),
                vertex_offset,
                vertex_stride,
                vertex_count,
                indices: indices.map(|i| i.inner.as_ref()),
                index_offset,
                index_count,
            },
            BlasGeometry::Aabbs { aabbs, offset, stride, count } => backend::BlasGeometryImpl::Aabbs { aabbs: aabbs.inner.as_ref(), offset, stride, count },
        })
        .collect()
}

/// Bottom level acceleration structure. [`Device::create_blas_with`] creates it unbuilt;
/// command lists build and update it.
#[derive(Clone)]
pub struct Blas {
    pub(crate) inner: Arc<dyn ResourceImpl>,
    pub(crate) device: Device,
    pub(crate) state: Arc<AccelState>,
    _tracked: Arc<TrackGuard>,
}

impl Blas {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    /// Build (or update) in a one-operation list, and wait.
    pub fn build(&self, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.build_blas(self, geometry, mode))?)
    }

    /// Scratch bytes of one build or update (tests).
    #[doc(hidden)]
    pub fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.inner.scratch_size(mode)
    }

    pub(crate) fn descs(&self) -> &[GeometryDesc] {
        match &self.state.kind {
            AccelKind::Blas(d) => d,
            AccelKind::Tlas { .. } => unreachable!("a Blas has a BLAS state"),
        }
    }
}

/// An instance of a [`Blas`] in a [`Tlas`].
#[derive(Clone)]
pub struct TlasInstance<'a> {
    pub blas: &'a Blas,
    /// Row-major 3x4 object-to-world transform.
    pub transform: [[f32; 4]; 3],
    /// `InstanceID()` in shaders (24 bits).
    pub id: u32,
    /// Matched against the ray's instance mask.
    pub mask: u8,
    /// Offset of this instance's hit groups in a [`RayTracer`](crate::RayTracer)'s `hit_groups`
    /// (24 bits; ignored by inline ray queries).
    pub hit_group: u32,
    pub flags: InstanceFlags,
}

impl<'a> TlasInstance<'a> {
    pub const IDENTITY: [[f32; 4]; 3] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

    pub fn new(blas: &'a Blas, transform: [[f32; 4]; 3], id: u32) -> Self {
        Self { blas, transform, id, mask: 0xff, hit_group: 0, flags: InstanceFlags::default() }
    }
}

/// Top level acceleration structure: instances of BLASes. Bind it as an SRV
/// ([`Tlas::resource`]) and trace with `RayQuery` or a `RayTracer`.
#[derive(Clone)]
pub struct Tlas {
    pub(crate) resource: Resource,
    pub(crate) state: Arc<AccelState>,
}

impl Tlas {
    pub fn max_instances(&self) -> u32 {
        match self.state.kind {
            AccelKind::Tlas { max_instances } => max_instances,
            AccelKind::Blas(_) => unreachable!("a Tlas has a TLAS state"),
        }
    }

    /// The TLAS as a resource, to put in a pipeline's SRVs.
    pub fn resource(&self) -> &Resource {
        &self.resource
    }

    /// Scratch bytes of one build or update (tests).
    #[doc(hidden)]
    pub fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.resource.inner.scratch_size(mode)
    }

    /// Build in a one-operation list, and wait.
    pub fn build(&self, instances: &[TlasInstance<'_>]) -> Result<()> {
        Device::finish(self.resource.device.one_shot(|l| l.build_tlas(self, instances, BuildMode::Build))?)
    }

    /// Update (refit) in a one-operation list, and wait: only transforms, ids, masks and hit
    /// groups may change.
    pub fn update(&self, instances: &[TlasInstance<'_>]) -> Result<()> {
        Device::finish(self.resource.device.one_shot(|l| l.build_tlas(self, instances, BuildMode::Update))?)
    }

    /// Check `instances` and convert them for the backend.
    pub(crate) fn instances_impl<'a>(&self, instances: &[TlasInstance<'a>]) -> Result<Vec<backend::TlasInstanceImpl<'a>>> {
        let max = self.max_instances();
        if instances.len() > max as usize {
            return Err(Error::Value(format!("{} instances, the TLAS holds at most {max}", instances.len())));
        }
        for i in instances {
            check_instance_flags(i.flags)?;
        }
        Ok(instances
            .iter()
            .map(|i| backend::TlasInstanceImpl { blas: &i.blas.inner, transform: i.transform, id: i.id & 0xff_ffff, mask: i.mask, hit_group: i.hit_group & 0xff_ffff, flags: i.flags })
            .collect())
    }

    /// The record of a build from `instances` (an update must repeat it).
    pub(crate) fn built(instances: &[TlasInstance<'_>]) -> Built {
        Built::Tlas(instances.iter().map(|i| (Arc::downgrade(&i.blas.state), i.flags)).collect())
    }
}

impl Device {
    /// An unbuilt BLAS sized for `desc`; [`CommandList::build_blas`](crate::CommandList::build_blas)
    /// builds it.
    pub fn create_blas_with(&self, desc: &BlasDesc<'_>) -> Result<Blas> {
        self.alive()?;
        check_blas_desc(desc.geometry)?;
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.observe(self.inner.create_blas(desc))?;
        let tracked = self.track(&inner);
        Ok(Blas { inner, device: self.clone(), state: Arc::new(AccelState::new(AccelKind::Blas(desc.geometry.to_vec()), desc.flags)), _tracked: tracked })
    }

    /// An unbuilt TLAS for up to `desc.max_instances` instances.
    pub fn create_tlas_with(&self, desc: &TlasDesc) -> Result<Tlas> {
        self.alive()?;
        if desc.max_instances == 0 {
            return Err(Error::Value("a TLAS needs room for at least one instance".into()));
        }
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        Ok(Tlas {
            resource: self.new_resource(self.observe(self.inner.create_tlas(desc))?, None),
            state: Arc::new(AccelState::new(AccelKind::Tlas { max_instances: desc.max_instances }, desc.flags)),
        })
    }

    /// A BLAS built now from `geometry` (spec §8): fast trace, no updates; triangles are F32x3,
    /// u32 indices, opaque; boxes are not opaque (Q12).
    pub fn create_blas(&self, geometry: &[BlasGeometry<'_>]) -> Result<Blas> {
        let descs: Vec<GeometryDesc> = geometry
            .iter()
            .map(|g| match *g {
                BlasGeometry::Triangles { vertex_count, indices, index_count, .. } => GeometryDesc::Triangles {
                    vertex_format: VertexFormat::F32x3,
                    max_vertices: vertex_count,
                    index_format: indices.map(|_| IndexFormat::U32),
                    max_indices: index_count,
                    flags: GeometryFlags::default(),
                },
                BlasGeometry::Aabbs { count, .. } => GeometryDesc::Aabbs { max_count: count, flags: GeometryFlags { opaque: false, no_duplicate_any_hit: false } },
            })
            .collect();
        let blas = self.create_blas_with(&BlasDesc { geometry: &descs, flags: AccelFlags::default() })?;
        blas.build(geometry, BuildMode::Build)?;
        Ok(blas)
    }

    pub fn create_tlas(&self, max_instances: u32) -> Result<Tlas> {
        self.create_tlas_with(&TlasDesc { max_instances, flags: AccelFlags::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tri(vf: VertexFormat, index_format: Option<IndexFormat>) -> GeometryDesc {
        GeometryDesc::Triangles { vertex_format: vf, max_vertices: 6, index_format, max_indices: 6, flags: GeometryFlags::default() }
    }

    fn tri_input(vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<(u64, u32)>) -> InputShape {
        InputShape::Triangles { vertex_offset, vertex_stride, vertex_count, indices }
    }

    #[test]
    fn geometry_flags_default_to_opaque() {
        assert_eq!(GeometryFlags::default(), GeometryFlags { opaque: true, no_duplicate_any_hit: false });
    }

    #[test]
    fn descriptions_need_geometry() {
        assert!(check_blas_desc(&[]).is_err());
        assert!(check_blas_desc(&[tri(VertexFormat::F32x3, None)]).is_ok());
        assert!(check_blas_desc(&[GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices: 0, index_format: None, max_indices: 0, flags: GeometryFlags::default() }]).is_err());
        assert!(check_blas_desc(&[GeometryDesc::Aabbs { max_count: 0, flags: GeometryFlags::default() }]).is_err());
        // room for one triangle at least, in whole triangles
        let indexed = |max_vertices, max_indices| GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices, index_format: Some(IndexFormat::U16), max_indices, flags: GeometryFlags::default() };
        let plain = |max_vertices| GeometryDesc::Triangles { vertex_format: VertexFormat::F32x3, max_vertices, index_format: None, max_indices: 0, flags: GeometryFlags::default() };
        assert!(check_blas_desc(&[indexed(3, 3)]).is_ok());
        assert!(check_blas_desc(&[indexed(1, 6)]).is_ok(), "indices may repeat a vertex");
        assert!(check_blas_desc(&[indexed(3, 0)]).is_err(), "no indices");
        assert!(check_blas_desc(&[indexed(3, 4)]).is_err(), "indices not whole triangles");
        assert!(check_blas_desc(&[indexed(0, 3)]).is_err(), "no vertices");
        assert!(check_blas_desc(&[plain(3)]).is_ok());
        assert!(check_blas_desc(&[plain(2)]).is_err(), "fewer than 3 vertices");
        assert!(check_blas_desc(&[plain(1)]).is_err(), "fewer than 3 vertices");
    }

    #[test]
    fn geometry_matches_description() {
        let descs = [tri(VertexFormat::F32x3, Some(IndexFormat::U32))];
        assert_eq!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 6)))]).unwrap(), vec![Shape::Triangles { vertices: 6, indices: 6 }]);
        // counts within the maximums
        assert!(check_inputs(&descs, &[tri_input(0, 12, 7, Some((0, 6)))]).is_err());
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 9)))]).is_err());
        // indices present exactly when the format says so
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, None)]).is_err());
        assert!(check_inputs(&[tri(VertexFormat::F32x3, None)], &[tri_input(0, 12, 6, Some((0, 6)))]).is_err());
        // as many geometries, of the same kinds
        assert!(check_inputs(&descs, &[]).is_err());
        assert!(check_inputs(&descs, &[InputShape::Aabbs { offset: 0, stride: 24, count: 1 }]).is_err());
        // whole triangles only
        assert!(check_inputs(&descs, &[tri_input(0, 12, 6, Some((0, 4)))]).is_err());
        assert!(check_inputs(&[tri(VertexFormat::F32x3, None)], &[tri_input(0, 12, 5, None)]).is_err());
    }

    #[test]
    fn offsets_and_strides_are_aligned() {
        // The core rules, which D3D12 and Vulkan follow. Metal also wants vertex and AABB offsets
        // that are multiples of their strides (its backend refuses others): the accepted inputs
        // here satisfy both.
        let f32s = [tri(VertexFormat::F32x3, Some(IndexFormat::U16))];
        assert!(check_inputs(&f32s, &[tri_input(12, 12, 3, Some((2, 3)))]).is_ok());
        assert!(check_inputs(&f32s, &[tri_input(2, 12, 3, Some((2, 3)))]).is_err(), "vertex offset to 4");
        assert!(check_inputs(&f32s, &[tri_input(0, 12, 3, Some((1, 3)))]).is_err(), "index offset to 2");
        assert!(check_inputs(&f32s, &[tri_input(0, 14, 3, Some((0, 3)))]).is_err(), "stride a multiple of 4");
        let halfs = [tri(VertexFormat::F16x4, Some(IndexFormat::U32))];
        assert!(check_inputs(&halfs, &[tri_input(8, 8, 3, Some((4, 3)))]).is_ok());
        assert!(check_inputs(&halfs, &[tri_input(1, 8, 3, Some((4, 3)))]).is_err(), "vertex offset to 2");
        assert!(check_inputs(&halfs, &[tri_input(0, 8, 3, Some((2, 3)))]).is_err(), "index offset to 4");
        let boxes = [GeometryDesc::Aabbs { max_count: 2, flags: GeometryFlags::default() }];
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 24, stride: 24, count: 2 }]).is_ok());
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 4, stride: 24, count: 2 }]).is_err(), "AABB offset to 8");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 28, count: 2 }]).is_err(), "AABB stride a multiple of 8");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 16, count: 2 }]).is_err(), "AABB stride at least 24");
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 0, stride: 24, count: 3 }]).is_err());
    }

    #[test]
    fn metal_offsets_are_multiples_of_the_stride() {
        assert!(check_metal_offsets(&[tri_input(12, 12, 3, None), InputShape::Aabbs { offset: 48, stride: 24, count: 1 }]).is_ok());
        // valid on D3D12 and Vulkan (core rules), refused on Metal
        let f32s = [tri(VertexFormat::F32x3, None)];
        assert!(check_inputs(&f32s, &[tri_input(4, 12, 3, None)]).is_ok());
        assert!(check_metal_offsets(&[tri_input(4, 12, 3, None)]).is_err());
        let halfs = [tri(VertexFormat::F16x4, None)];
        assert!(check_inputs(&halfs, &[tri_input(2, 8, 3, None)]).is_ok());
        assert!(check_metal_offsets(&[tri_input(2, 8, 3, None)]).is_err());
        let boxes = [GeometryDesc::Aabbs { max_count: 1, flags: GeometryFlags::default() }];
        assert!(check_inputs(&boxes, &[InputShape::Aabbs { offset: 8, stride: 24, count: 1 }]).is_ok());
        assert!(check_metal_offsets(&[InputShape::Aabbs { offset: 8, stride: 24, count: 1 }]).is_err());
    }

    #[test]
    fn opposite_instance_flags_are_an_error() {
        assert!(check_instance_flags(InstanceFlags { force_opaque: true, ..Default::default() }).is_ok());
        assert!(check_instance_flags(InstanceFlags { force_opaque: true, force_non_opaque: true, ..Default::default() }).is_err());
    }

    #[test]
    fn builds_are_required_before_use() {
        let state = Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags::default()));
        let built = || Built::Blas(vec![Shape::Triangles { vertices: 3, indices: 0 }]);
        // never built: a TLAS referencing it fails at submit
        let mut list = AccelList::default();
        list.require_built(&state);
        assert!(list.check_submit().is_err());
        // built after the reference, in the same list: still too late
        let mut list = AccelList::default();
        list.require_built(&state);
        list.record(&state, built());
        assert!(list.check_submit().is_err());
        // built before the reference, in the same list
        let mut list = AccelList::default();
        list.record(&state, built());
        list.require_built(&state);
        assert!(list.check_submit().is_ok());
        list.commit();
        assert_eq!(*state.submitted.lock().unwrap(), Some(built()));
        // built by a submitted list
        let mut later = AccelList::default();
        later.require_built(&state);
        assert!(later.check_submit().is_ok());
    }

    fn updatable() -> Arc<AccelState> {
        Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags { allow_update: true, ..Default::default() }))
    }

    fn three() -> Built {
        Built::Blas(vec![Shape::Triangles { vertices: 3, indices: 0 }])
    }

    #[test]
    fn updates_need_allow_update_and_a_build() {
        let fixed = Arc::new(AccelState::new(AccelKind::Blas(vec![tri(VertexFormat::F32x3, None)]), AccelFlags::default()));
        let mut list = AccelList::default();
        list.record(&fixed, three());
        assert!(list.check_update(&fixed, &three()).is_err(), "no allow_update");
        let state = updatable();
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three()).is_err(), "no build before");
        list.record(&state, three());
        assert!(list.check_update(&state, &three()).is_ok(), "built earlier in the list");
        assert!(list.check_update(&state, &Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }])).is_err(), "other counts");
    }

    #[test]
    fn updates_of_submitted_builds_are_checked_again_at_submit() {
        let state = updatable();
        let mut first = AccelList::default();
        first.record(&state, three());
        first.commit();
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three()).is_ok());
        assert!(list.check_submit().is_ok());
        // another list rebuilt it with other counts meanwhile
        let mut other = AccelList::default();
        other.record(&state, Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }]));
        other.commit();
        assert!(list.check_submit().is_err());
    }

    #[test]
    fn tlas_updates_keep_blases_and_flags() {
        let tlas = Arc::new(AccelState::new(AccelKind::Tlas { max_instances: 4 }, AccelFlags { allow_update: true, ..Default::default() }));
        let (a, b, c) = (updatable(), updatable(), updatable());
        let d = InstanceFlags::default();
        let at = |s: &Arc<AccelState>, f: InstanceFlags| (Arc::downgrade(s), f);
        let mut list = AccelList::default();
        let built = Built::Tlas(vec![at(&a, d), at(&b, d)]);
        list.record(&tlas, built.clone());
        assert!(list.check_update(&tlas, &built).is_ok());
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d)])).is_err(), "instance count");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&c, d)])).is_err(), "BLAS reference");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&b, InstanceFlags { no_cull: true, ..Default::default() })])).is_err(), "instance flags");
    }

    #[test]
    fn a_blas_created_after_a_dropped_one_is_another_blas() {
        let tlas = Arc::new(AccelState::new(AccelKind::Tlas { max_instances: 1 }, AccelFlags { allow_update: true, ..Default::default() }));
        let old = updatable();
        let mut list = AccelList::default();
        list.record(&tlas, Built::Tlas(vec![(Arc::downgrade(&old), InstanceFlags::default())]));
        drop(old);
        // Whatever address the allocator gives the new state, the update names another BLAS.
        let new = updatable();
        assert!(list.check_update(&tlas, &Built::Tlas(vec![(Arc::downgrade(&new), InstanceFlags::default())])).is_err());
    }
}
