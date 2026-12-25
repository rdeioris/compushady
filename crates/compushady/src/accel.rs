//! Acceleration structures: descriptions, the core checks of builds and updates, and the
//! record of each structure's last build (spec 2026-11-28-ray-tracing-design §3).
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use crate::backend::{self, FenceImpl, ResourceImpl, TlasInstancesImpl};
use crate::command_list::Keep;
use crate::tracker::{Access, DeviceState, ExtraUse, KeyMap, KeySet, ResourceKey, Stages, State, Sub, TlasBlases};
use crate::types::{BufferDesc, HeapType};
use crate::{Buffer, Device, Error, IndexFormat, NativeResource, Resource, Result, TrackGuard};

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
    /// A BLAS built once and never again (no `allow_update`; a second build is `Error::Value`),
    /// for scenes whose geometry is fixed after loading. Once its build has completed on the
    /// GPU, the lists recorded later do not track it per use: a TLAS that references it reads it
    /// without a barrier or a wait of its own, and keeps it alive (each TLAS keeps the BLASes of
    /// its last build, and those it referenced before until the submission that rebuilt it is
    /// done). Thousands of such BLASes then cost a submit nothing. Ignored on a TLAS.
    pub frozen: bool,
    /// A BLAS that [`Device::compact_blases`] can copy into the memory its triangles really take
    /// (creation reserves the worst case). It allows no updates (no `allow_update`). Ignored on a
    /// TLAS.
    pub compact: bool,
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
    /// A TLAS built from a [`TlasInstances`] of room for `.1` instances: D3D12 and Vulkan build
    /// that many natively (the unused ones inactive), so an update from a slice, or from
    /// instances of another room, cannot refit it (review I-2). Shared with the
    /// [`TlasInstances`]' record while writes keep its BLASes and flags.
    TlasFrom(Arc<Vec<(Weak<AccelState>, InstanceFlags)>>, u32),
}

fn same_instances(a: &[(Weak<AccelState>, InstanceFlags)], b: &[(Weak<AccelState>, InstanceFlags)]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|((x, f), (y, g))| Weak::ptr_eq(x, y) && f == g)
}

impl PartialEq for Built {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Built::Blas(a), Built::Blas(b)) => a == b,
            (Built::Tlas(a), Built::Tlas(b)) => same_instances(a, b),
            (Built::TlasFrom(a, m), Built::TlasFrom(b, n)) => m == n && (Arc::ptr_eq(a, b) || same_instances(a, b)),
            _ => false,
        }
    }
}

impl Built {
    /// Why an update to `self` cannot refit `last`.
    fn mismatch(&self, last: &Built) -> String {
        match (self, last) {
            (Built::Blas(_), _) => "a BLAS update must keep the vertex, index and box counts of the build it refits".into(),
            (Built::Tlas(_), Built::TlasFrom(..)) | (Built::TlasFrom(..), Built::Tlas(_)) => {
                "a TLAS update must come from the same kind of source as the build it refits (a slice of instances, or a TlasInstances)".into()
            }
            (Built::TlasFrom(_, m), Built::TlasFrom(_, n)) if m != n => format!("a TLAS update from instances of room for {m} cannot refit a build from room for {n}"),
            _ => "a TLAS update must keep the instance count, BLASes and instance flags of the build it refits".into(),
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
    /// Adopted from another copy of the crate ([`Device::adopt_blas`], [`Device::adopt_tlas`]):
    /// that copy builds it, so builds and updates here are refused.
    pub(crate) adopted: bool,
    /// A compacted copy ([`Device::compact_blases`]): it has no room for another build.
    pub(crate) compacted: bool,
}

impl AccelState {
    pub(crate) fn new(kind: AccelKind, flags: AccelFlags) -> Self {
        Self { kind, flags, submitted: Mutex::new(None), adopted: false, compacted: false }
    }

    /// The state of a structure adopted already built (by its exporter).
    fn adopted(kind: AccelKind, built: Built) -> Self {
        Self { kind, flags: AccelFlags::default(), submitted: Mutex::new(Some(built)), adopted: true, compacted: false }
    }

    /// Refuse a build or update of an adopted structure (`what`: "BLAS" or "TLAS").
    pub(crate) fn check_not_adopted(&self, what: &str) -> Result<()> {
        if self.adopted {
            return Err(Error::Value(format!("an adopted {what} is built by the copy of compushady that exported it, not here")));
        }
        Ok(())
    }

    /// Refuse a build of a compacted copy.
    pub(crate) fn check_not_compacted(&self) -> Result<()> {
        if self.compacted {
            return Err(Error::Value("a compacted BLAS has no room for another build: create another".into()));
        }
        Ok(())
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
    /// An update to this build of a TLAS whose previous build in the list is from instances,
    /// known only at submit.
    AfterFrom(Tlas, Built),
}

/// A build of a TLAS from a [`TlasInstances`] (spec 2026-12-02-reusable-command-lists §3.2):
/// what it builds is known at submit, from what the instances hold then.
pub(crate) struct FromBuild {
    tlas: Tlas,
    source: TlasInstances,
    mode: BuildMode,
    /// The backend encoded the build when it was recorded (Metal): the instances' generation
    /// then, and what it built. A submit after another `write` is refused (review I-6).
    pinned: Option<(u64, Built)>,
    /// Read at execution (D3D12, Vulkan): the instances' generation when it was recorded, and
    /// the BLASes the list tracked as read by it (spec 2026-12-03-gpu-tlas-transforms, Errata
    /// "Tracked, not fenced").
    seen: Option<(u64, KeySet<ResourceKey>)>,
}

/// The stages a BLAS the instances reference only at submit is read in: by the build, and by
/// the list's traces through the TLAS after it.
pub(crate) const UNSEEN_BLAS_STAGES: Stages = Stages(Stages::ACCEL_BUILD.0 | Stages::COMPUTE.0 | Stages::GRAPHICS.0 | Stages::RAY_TRACING.0);

/// One step of a list's builds, in record order.
enum Step {
    /// A build or update of the structure, with its record.
    Build(Arc<AccelState>, Built),
    /// A build or update from instances.
    From(FromBuild),
    /// A check against the submitted builds.
    Check(SubmitCheck),
    /// A write of transforms into instances (spec 2026-12-03-gpu-tlas-transforms §4.2): the
    /// submission locks them and becomes their last user.
    Write(TlasInstances),
}

/// The builds a command list recorded, and its submit-time checks.
#[derive(Default)]
pub(crate) struct AccelList {
    /// Each structure's last build in this list: its index in `steps`.
    built: KeyMap<usize, usize>,
    /// The builds and the checks in record order: the checks are walked in it at submit, so a
    /// check sees exactly the builds recorded before it (reusable lists, spec
    /// 2026-12-02-reusable-command-lists §3.2).
    steps: Vec<Step>,
    /// `steps` holds a build from instances: the submit walks every step (review I-5).
    from: bool,
    /// The BLASes each build from instances read at execution (D3D12, Vulkan) was recorded as
    /// reading, in record order: the instances may reference others at submit.
    from_seen: Vec<KeySet<ResourceKey>>,
    /// Per BLAS, how many of `from_seen` a later use of it in this list is already ordered
    /// after (`order_after_from`).
    ordered: KeyMap<ResourceKey, usize>,
    /// The BLASes of each TLAS (by resource key) this list built, from its last build here
    /// (spec 2026-12-02-async-queues §4.5), and whether that build reads instances at execution
    /// (then the BLASes are those recorded as read, and the commit takes those it read at
    /// submit).
    tlas_local: KeyMap<ResourceKey, (Option<TlasBlases>, bool)>,
    /// Uses of a TLAS whose BLASes came from the submitted builds when recorded: the TLAS, the
    /// BLASes seen then (`None`: no build), the stages and the operation (`ListTracker::ops`).
    tlas_reads: Vec<(ResourceKey, Option<TlasBlases>, Stages, u64)>,
    /// BLAS builds and refits of the list: the BLAS and the operation.
    blas_writes: Vec<(ResourceKey, u64)>,
    /// The frozen BLASes (`AccelFlags::frozen`) the list builds.
    frozen_writes: Vec<ResourceKey>,
}

/// Resources by tracker key.
pub(crate) type Resources = KeyMap<ResourceKey, Arc<dyn ResourceImpl>>;

/// The unique BLASes of `instances`' BLAS resources, with the clusters of those made of them:
/// rays read both.
pub(crate) fn blas_set<'a>(blases: impl Iterator<Item = &'a Arc<dyn ResourceImpl>>) -> TlasBlases {
    let mut seen = KeySet::default();
    blases.flat_map(|b| std::iter::once(b).chain(b.traced_with())).filter(|b| seen.insert(crate::resource_key(b))).map(|b| (crate::resource_key(b), b.clone())).collect::<Vec<_>>().into()
}

/// What a list's submit-time checks resolved, held from the checks to the end of the backend
/// submit: the instances read or written stay locked (a `write` waits), and each one's builds.
#[derive(Default)]
pub(crate) struct Resolved<'a> {
    /// Each structure's last build in the list, when the list builds from instances (the
    /// builds from instances resolved), and for a TLAS whose last build is from instances read
    /// at execution, the BLASes it references then.
    last: Option<KeyMap<usize, (Arc<AccelState>, Built, Option<(&'a Tlas, TlasBlases)>)>>,
    /// The instances read or written, locked: by the address of their shared part, whether the
    /// backend encodes builds from them when recorded, and the lock.
    locked: Vec<(usize, bool, MutexGuard<'a, Written>)>,
    /// BLASes the list's builds from instances read at execution reference now but were not
    /// recorded as reading (the instances were written since), with their resources.
    pub(crate) unseen: Vec<(ResourceKey, Arc<dyn ResourceImpl>)>,
}

impl<'a> Resolved<'a> {
    /// Lock `source` for the rest of the submit, once; its lock.
    fn lock(&mut self, source: &'a TlasInstances) -> &mut MutexGuard<'a, Written> {
        let key = Arc::as_ptr(&source.shared) as usize;
        let i = match self.locked.iter().position(|(k, _, _)| *k == key) {
            Some(i) => i,
            None => {
                self.locked.push((key, source.inner.encodes_at_record(), source.shared.lock()));
                self.locked.len() - 1
            }
        };
        &mut self.locked[i].2
    }
}

impl AccelList {
    /// The record of step `i`, `None` for a build from instances (known at submit).
    fn record_of(&self, i: usize) -> Option<&Built> {
        match &self.steps[i] {
            Step::Build(_, b) => Some(b),
            Step::From(_) => None,
            Step::Check(_) | Step::Write(_) => unreachable!("built indexes builds"),
        }
    }

    /// `state`'s last build: recorded earlier in this list (`Some(None)` from instances, known
    /// at submit), else submitted.
    fn last_build(&self, state: &Arc<AccelState>) -> Option<Option<Built>> {
        match self.built.get(&state.key()) {
            Some(&i) => Some(self.record_of(i).cloned()),
            None => state.submitted().map(Some),
        }
    }

    /// `state` was built before (earlier in this list, or a submitted build).
    pub(crate) fn built_before(&self, state: &Arc<AccelState>) -> bool {
        self.last_build(state).is_some()
    }

    pub(crate) fn record(&mut self, state: &Arc<AccelState>, built: Built) {
        self.built.insert(state.key(), self.steps.len());
        self.steps.push(Step::Build(state.clone(), built));
    }

    /// A build of `tlas` from `source`, resolved at submit. `pinned`: the backend encoded it
    /// now, from the instances' generation `.0` (see `FromBuild`). `seen`: read at execution,
    /// with the instances' generation and the BLASes tracked as read.
    pub(crate) fn record_from(&mut self, tlas: &Tlas, source: &TlasInstances, mode: BuildMode, pinned: Option<(u64, Built)>, seen: Option<(u64, KeySet<ResourceKey>)>) {
        self.built.insert(tlas.state.key(), self.steps.len());
        self.from = true;
        if let Some((_, keys)) = &seen {
            self.from_seen.push(keys.clone());
        }
        self.steps.push(Step::From(FromBuild { tlas: tlas.clone(), source: source.clone(), mode, pinned, seen }));
    }

    /// A write of transforms into `instances`.
    pub(crate) fn record_write(&mut self, instances: &TlasInstances) {
        self.steps.push(Step::Write(instances.clone()));
    }

    /// The list built the TLAS `tlas` (by resource key) from `blases` (`native`: from instances
    /// read at execution, `blases` those tracked as read).
    pub(crate) fn built_tlas(&mut self, tlas: ResourceKey, blases: Option<TlasBlases>, native: bool) {
        self.tlas_local.insert(tlas, (blases, native));
    }

    /// The list builds or refits the BLAS `blas` as operation `op`.
    pub(crate) fn wrote_blas(&mut self, blas: ResourceKey, op: u64) {
        self.blas_writes.push((blas, op));
    }

    /// The list builds the frozen BLAS `blas` (`AccelFlags::frozen`).
    pub(crate) fn wrote_frozen(&mut self, blas: ResourceKey) {
        self.frozen_writes.push(blas);
    }

    /// The frozen BLASes this list builds.
    pub(crate) fn frozen_written(&self) -> &[ResourceKey] {
        &self.frozen_writes
    }

    /// The BLASes this list built or refit so far.
    pub(crate) fn blases_written(&self) -> impl Iterator<Item = ResourceKey> + '_ {
        self.blas_writes.iter().map(|(k, _)| *k)
    }

    /// A build or refit of `blas` comes next: whether a build from instances earlier in the
    /// list may read it although it was not recorded as reading it (the instances can be
    /// written to reference it before the submit). Then the list records a read of it first,
    /// so the write is ordered after that build. Asked once per such build.
    pub(crate) fn order_after_from(&mut self, blas: ResourceKey) -> bool {
        if self.from_seen.is_empty() {
            return false;
        }
        let done = self.ordered.get(&blas).copied().unwrap_or(0);
        let unseen = self.from_seen[done.min(self.from_seen.len())..].iter().any(|seen| !seen.contains(&blas));
        self.ordered.insert(blas, self.from_seen.len());
        unseen
    }

    /// The BLASes a use of `tlas` reads (spec 2026-12-02-async-queues §4.5): those of its last
    /// build in this list (`.0` true), else of its submitted build (`state`, the device's),
    /// which the submit checks again (`note_read`). `None` for a structure that is not a TLAS
    /// built so far, or one built here from instances read at submit (the list then treats
    /// everything after the build as unknown).
    pub(crate) fn tlas_blases(&self, tlas: ResourceKey, state: impl FnOnce() -> Option<TlasBlases>) -> (bool, Option<TlasBlases>) {
        match self.tlas_local.get(&tlas) {
            Some((local, _)) => (true, local.clone()),
            None => (false, state()),
        }
    }

    /// A use of `tlas` in `stages` at operation `op` read the submitted build's BLASes `seen`.
    pub(crate) fn note_read(&mut self, tlas: ResourceKey, seen: Option<TlasBlases>, stages: Stages, op: u64) {
        let same = |s: &Option<TlasBlases>| match (s, &seen) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        };
        // One entry per TLAS and build seen: the earliest operation decides the refusal.
        match self.tlas_reads.iter_mut().find(|r| r.0 == tlas && same(&r.1)) {
            Some(r) => r.2 = r.2.union(stages),
            None => self.tlas_reads.push((tlas, seen, stages, op)),
        }
    }

    /// At submit, under the device state lock: the BLASes of TLASes another submission rebuilt
    /// since this list read them (spec 2026-12-02-async-queues §4.5), as extra first uses, with
    /// their resources. `Error::Value` when the list refits one of those BLASes after reading it
    /// through the TLAS: its in-list barrier was recorded against the old build.
    pub(crate) fn stale_reads(&self, state: &DeviceState) -> Result<(Vec<ExtraUse>, Resources)> {
        let mut extra = Vec::new();
        let mut resources = Resources::default();
        for (tlas, seen, stages, op) in &self.tlas_reads {
            let now = state.tlas_blases.get(tlas);
            let same = match (seen, now) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
            };
            if same {
                continue;
            }
            let Some(now) = now else { continue };
            for (key, blas) in now.iter() {
                // (A frozen BLAS built and done is not tracked per use.)
                if state.is_settled(*key) {
                    continue;
                }
                if self.blas_writes.iter().any(|(k, at)| k == key && at > op) {
                    return Err(Error::Value("a TLAS this list traces through was rebuilt by another submission since the list was recorded, and the list then builds or refits one of its BLASes: record the list again".into()));
                }
                if resources.insert(*key, blas.clone()).is_none() {
                    extra.push((*key, Sub::Whole, 1, State::new(Access::AccelRead, *stages)));
                } else if let Some(e) = extra.iter_mut().find(|e| e.0 == *key) {
                    e.3.stages = e.3.stages.union(*stages);
                }
            }
        }
        Ok((extra, resources))
    }

    /// At commit: the device records the BLASes of each TLAS this list built (`held`: those
    /// read from instances at submit, by TLAS key). Returns the sets it replaced: the
    /// submission keeps them until it is done (frozen BLASes, read untracked through the TLAS by
    /// earlier submissions, live that long).
    pub(crate) fn commit_blases(&self, state: &mut DeviceState, held: &KeyMap<ResourceKey, TlasBlases>) -> Vec<TlasBlases> {
        let mut replaced = Vec::new();
        for (tlas, (blases, native)) in &self.tlas_local {
            let blases = if *native { held.get(tlas) } else { blases.as_ref() };
            let old = match blases {
                Some(b) => state.tlas_blases.insert(*tlas, b.clone()).filter(|o| !Arc::ptr_eq(o, b)),
                None => state.tlas_blases.remove(tlas),
            };
            replaced.extend(old);
        }
        replaced
    }

    /// The list builds or updates at least one structure.
    pub(crate) fn has_builds(&self) -> bool {
        !self.built.is_empty()
    }

    /// An update of `state` to `built` (spec §3.2): the structure allows updates, and its last
    /// build (earlier in this list, else submitted: Q6) has the same counts, or the same
    /// instances' BLASes and flags. An update that relies on a submitted build, or on a build
    /// from instances earlier in this list, is checked again at submit.
    pub(crate) fn check_update(&mut self, state: &Arc<AccelState>, built: &Built, tlas: Option<&Tlas>) -> Result<()> {
        if !state.flags.allow_update {
            return Err(Error::Value("update of an acceleration structure created without allow_update".into()));
        }
        let (last, submitted) = match self.last_build(state) {
            Some(Some(b)) => (b, !self.built.contains_key(&state.key())),
            Some(None) => {
                // From instances earlier in this list: compared at submit.
                let tlas = tlas.expect("only a TLAS builds from instances").clone();
                self.steps.push(Step::Check(SubmitCheck::AfterFrom(tlas, built.clone())));
                return Ok(());
            }
            None => return Err(Error::Value("update of an acceleration structure that no earlier build (in this list or a submitted one) has built".into())),
        };
        if &last != built {
            return Err(Error::Value(built.mismatch(&last)));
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
    /// build later in this list comes too late. Builds from instances are resolved at their
    /// position from what the instances hold now (review I-5); the instances read or written
    /// stay locked until `Resolved::submitted`.
    pub(crate) fn check_submit(&self) -> Result<Resolved<'_>> {
        let mut out = Resolved::default();
        let mut last: Option<KeyMap<usize, _>> = self.from.then(KeyMap::default);
        for step in &self.steps {
            match step {
                Step::Build(s, b) => {
                    if let Some(last) = &mut last {
                        last.insert(s.key(), (s.clone(), b.clone(), None));
                    }
                }
                Step::Check(SubmitCheck::Built(s)) => {
                    if s.submitted().is_none() {
                        return Err(Error::Value("a TLAS build references a BLAS that no earlier build has built".into()));
                    }
                }
                Step::Check(SubmitCheck::Same(s, b)) => {
                    if s.submitted().as_ref() != Some(b) {
                        return Err(Error::Value("an update no longer matches the structure's last build: another list rebuilt it".into()));
                    }
                }
                Step::Check(SubmitCheck::AfterFrom(t, b)) => {
                    let last = last.as_ref().expect("a build from instances came before");
                    let (_, l, _) = last.get(&t.state.key()).expect("the build from instances is recorded");
                    if l != b {
                        return Err(Error::Value(format!("{}: {}", t.name(), b.mismatch(l))));
                    }
                }
                Step::Write(source) => {
                    out.lock(source);
                }
                Step::From(f) => {
                    let last = last.as_mut().expect("the list builds from instances");
                    let w = out.lock(&f.source);
                    let mut built = match &f.pinned {
                        Some((generation, built)) => {
                            if *generation != w.generation {
                                return Err(Error::Value(format!(
                                    "{}: this backend encoded the build from instances when it was recorded, and the instances were written since: write them before recording the list",
                                    f.tlas.name()
                                )));
                            }
                            built.clone()
                        }
                        None => w.built(f.source.max),
                    };
                    if !w.all_built {
                        let mut all = true;
                        for b in w.blases.iter() {
                            if b.state.submitted().is_none() {
                                if !last.contains_key(&b.state.key()) {
                                    return Err(Error::Value(format!("{}: a TLAS build from instances references a BLAS that no earlier build has built", f.tlas.name())));
                                }
                                all = false;
                            }
                        }
                        w.all_built = all;
                    }
                    if f.mode == BuildMode::Update {
                        let prev = match last.get(&f.tlas.state.key()) {
                            Some((_, b, _)) => Some(b.clone()),
                            None => f.tlas.state.submitted(),
                        };
                        match prev {
                            None => return Err(Error::Value(format!("{}: update of a TLAS that no earlier build (in this list or a submitted one) has built", f.tlas.name()))),
                            Some(p) if p != built => return Err(Error::Value(format!("{}: {}", f.tlas.name(), built.mismatch(&p)))),
                            // The same instances: both keep the last build's record, so that
                            // alternating between the `TlasInstances` of the frames in flight
                            // compares by address from here on, not instance by instance.
                            Some(p) => {
                                if let Built::TlasFrom(record, _) = &p {
                                    w.record = record.clone();
                                }
                                built = p;
                            }
                        }
                    }
                    // BLASes the build reads that the list did not track: read at submit.
                    let mut unseen = Vec::new();
                    if let Some((generation, seen)) = &f.seen
                        && *generation != w.generation
                    {
                        for b in w.blases.iter() {
                            let key = crate::resource_key(&b.inner);
                            if !seen.contains(&key) {
                                unseen.push((key, b.inner.clone()));
                            }
                        }
                    }
                    // Read at execution: the TLAS references these BLASes from this submission on.
                    let held = f.pinned.is_none().then(|| (&f.tlas, w.set.clone()));
                    last.insert(f.tlas.state.key(), (f.tlas.state.clone(), built, held));
                    for (key, blas) in unseen {
                        if !out.unseen.iter().any(|(k, _)| *k == key) {
                            out.unseen.push((key, blas));
                        }
                    }
                }
            }
        }
        out.last = last;
        Ok(out)
    }

    /// Run at submit, once the backend accepted the list (at every submission of a reusable
    /// list).
    pub(crate) fn commit(&self, resolved: &Resolved<'_>) {
        let set = |state: &AccelState, built: &Built| *state.submitted.lock().unwrap_or_else(|e| e.into_inner()) = Some(built.clone());
        match &resolved.last {
            Some(last) => {
                for (state, built, _) in last.values() {
                    set(state, built);
                }
            }
            None => {
                for &i in self.built.values() {
                    if let Step::Build(state, built) = &self.steps[i] {
                        set(state, built);
                    }
                }
            }
        }
    }
}

impl Resolved<'_> {
    /// The GPU waits for the TLAS instances the list reads or writes, on queue `queue` (spec
    /// 2026-12-02-async-queues §12, Task 11), where the backend encodes builds from them when
    /// recorded (Metal): their buffer is not a resource the tracker knows there, so each one's
    /// last user (`Written::last_user`, every submission that read or wrote them, in order) on
    /// another queue is waited for while it runs. Where the backend reads them at execution
    /// (D3D12, Vulkan) their buffer is tracked (`InstancesShared::buffer`), and the ordinary
    /// waits cover it.
    pub(crate) fn instance_waits(&self, queue: crate::backend::QueueIndex) -> Vec<crate::backend::Wait> {
        self.locked
            .iter()
            .filter(|(_, at_record, _)| *at_record)
            .filter_map(|(_, _, w)| w.last_user.as_ref())
            .filter(|f| !f.is_done())
            .filter_map(|f| f.point())
            .filter(|(q, _)| *q != queue)
            .collect()
    }

    /// The BLASes of each TLAS built from instances read at execution, by TLAS resource key.
    pub(crate) fn held_blases(&self) -> KeyMap<ResourceKey, TlasBlases> {
        let mut out = KeyMap::default();
        if let Some(last) = &self.last {
            for (_, _, held) in last.values() {
                if let Some((tlas, blases)) = held {
                    out.insert(crate::resource_key(&tlas.resource.inner), blases.clone());
                }
            }
        }
        out
    }

    /// The backend submitted the list with `fence`: each instances read or written records it as
    /// its last user (a `write` waits for it, review I-3), the TLASes built from instances read at
    /// execution reference their BLASes (in submission order: the device state lock is held),
    /// and the returned keep holds the BLASes read until the work completes (review I-4).
    pub(crate) fn submitted(self, fence: &Arc<dyn FenceImpl>) -> Option<Keep> {
        if self.locked.is_empty() {
            return None;
        }
        if let Some(last) = &self.last {
            for (_, _, held) in last.values() {
                if let Some((tlas, blases)) = held {
                    tlas.resource.inner.hold_blases(blases.clone());
                }
            }
        }
        let mut blases: Vec<Arc<Vec<Blas>>> = Vec::with_capacity(self.locked.len());
        for (_, _, mut w) in self.locked {
            w.last_user = Some(fence.clone());
            blases.push(w.blases.clone());
        }
        Some(Arc::new(blases) as Keep)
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
    /// The opacity micromap of each geometry (empty: none), read by every build.
    pub(crate) micromaps: Arc<[Option<crate::micromap::MicromapLink>]>,
    /// A BLAS of clusters: their set, and how many it has room for.
    pub(crate) clusters: Option<(crate::Clusters, u32)>,
    _tracked: Arc<TrackGuard>,
}

impl Blas {
    pub(crate) fn new(device: &Device, inner: Arc<dyn ResourceImpl>, desc: &BlasDesc<'_>, micromaps: Arc<[Option<crate::micromap::MicromapLink>]>) -> Self {
        let tracked = device.track(&inner);
        Blas { inner, device: device.clone(), state: Arc::new(AccelState::new(AccelKind::Blas(desc.geometry.to_vec()), desc.flags)), micromaps, clusters: None, _tracked: tracked }
    }

    pub(crate) fn of_clusters(device: &Device, inner: Arc<dyn ResourceImpl>, clusters: &crate::Clusters, max: u32) -> Self {
        let blas = Self::new(device, inner, &BlasDesc { geometry: &[], flags: AccelFlags::default() }, Arc::new([]));
        Blas { clusters: Some((clusters.clone(), max)), ..blas }
    }

    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    /// Build (or update) in a one-operation list, and wait.
    pub fn build(&self, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Result<()> {
        Device::finish(self.device.one_shot(|l| l.build_blas(self, geometry, mode))?)
    }

    /// Bytes of GPU memory the BLAS takes: the room reserved at creation for any build of its
    /// geometry descriptions, the same before and after builds; for a copy
    /// [`Device::compact_blases`] made, what its geometry takes.
    pub fn size(&self) -> u64 {
        self.inner.info().size
    }

    /// Scratch bytes of one build or update (tests).
    #[doc(hidden)]
    pub fn scratch_size(&self, mode: BuildMode) -> u64 {
        self.inner.scratch_size(mode)
    }

    /// This BLAS for another copy of compushady sharing its device ([`Device::adopt_blas`]),
    /// which can put it in its own TLASes. Vulkan, D3D12 and Metal; `Unsupported` elsewhere. The
    /// adopter must not use it once this BLAS is dropped or rebuilt with other geometry.
    pub fn export_native(&self) -> Result<NativeResource> {
        self.device.alive()?;
        self.inner.export_native()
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

    /// This TLAS for another copy of compushady sharing its device ([`Device::adopt_tlas`]),
    /// which can trace it. Vulkan, D3D12 and Metal; `Unsupported` elsewhere. The adopter sees
    /// every later build and update of it in submission order (on Metal, work it records after a
    /// build with other BLASes is submitted: recording makes the BLASes resident); it must not
    /// use it once this TLAS is dropped.
    pub fn export_native(&self) -> Result<NativeResource> {
        self.resource.device.alive()?;
        self.resource.inner.export_native()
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
        instances_impl(instances, self.max_instances(), "the TLAS")
    }

    /// The record of a build from `instances` (an update must repeat it).
    pub(crate) fn built(instances: &[TlasInstance<'_>]) -> Built {
        Built::Tlas(instance_records(instances.iter().map(|i| (i.blas, i.flags))))
    }

    /// The TLAS in error messages: its label, if it has one.
    pub(crate) fn name(&self) -> String {
        match self.resource.label() {
            Some(l) => format!("TLAS \"{l}\""),
            None => "a TLAS".into(),
        }
    }
}

/// Check `instances` against `max` (the room of `what`) and convert them for the backend.
fn instances_impl<'a>(instances: &[TlasInstance<'a>], max: u32, what: &str) -> Result<Vec<backend::TlasInstanceImpl<'a>>> {
    if instances.len() > max as usize {
        return Err(Error::Value(format!("{} instances, {what} holds at most {max}", instances.len())));
    }
    for i in instances {
        check_instance_flags(i.flags)?;
    }
    Ok(instances
        .iter()
        .map(|i| backend::TlasInstanceImpl { blas: &i.blas.inner, transform: i.transform, id: i.id & 0xff_ffff, mask: i.mask, hit_group: i.hit_group & 0xff_ffff, flags: i.flags })
        .collect())
}

/// What an update must repeat of each instance: its BLAS and its flags.
fn instance_records<'a>(instances: impl Iterator<Item = (&'a Blas, InstanceFlags)>) -> Vec<(Weak<AccelState>, InstanceFlags)> {
    instances.map(|(b, f)| (Arc::downgrade(&b.state), f)).collect()
}

/// What the core keeps of an instance [`TlasInstances::write`] stored: its BLAS (held alive),
/// and with its flags what an update must repeat. The backends hold the rest.
pub(crate) struct StoredInstance {
    pub(crate) blas: Blas,
    pub(crate) flags: InstanceFlags,
    /// Read by the unit tests.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) id: u32,
}

/// What the last [`TlasInstances::write`] stored.
pub(crate) struct Written {
    pub(crate) instances: Vec<StoredInstance>,
    /// The instances' BLASes and flags, as a build from them records them: rebuilt only when a
    /// write changes them, so a build that moves instances compares with its last by address.
    /// An update shares the record of the build it refits, equal to its own
    /// (`AccelList::check_submit`).
    record: Arc<Vec<(Weak<AccelState>, InstanceFlags)>>,
    /// The instances' BLASes, each once (thousands of instances share a few): what the submit
    /// checks, references from the TLAS and keeps alive. Shared, as `set`: a submission keeps
    /// them with a reference count, not a clone of each (a scene of tens of thousands of BLASes
    /// would pay that at every submit).
    pub(crate) blases: Arc<Vec<Blas>>,
    /// The same BLASes as the tracker keys them: the BLASes a build from these instances
    /// references. One allocation per change of the set, so that the device's record of a
    /// TLAS's BLASes stays the same `Arc` (compared by address) while they do not change.
    pub(crate) set: TlasBlases,
    /// Every BLAS of `blases` had a submitted build at a submit since the set last changed: a
    /// BLAS once built stays built, so later submits skip the check.
    all_built: bool,
    /// Counts the writes: a Metal one-shot list compares it at submit (review I-6).
    pub(crate) generation: u64,
    /// The last submission that reads or writes the instances: `write` waits for it to be done
    /// (I-3; spec 2026-12-03-gpu-tlas-transforms §4.2).
    last_user: Option<Arc<dyn FenceImpl>>,
}

impl Default for Written {
    fn default() -> Self {
        Written {
            instances: Vec::new(),
            record: Arc::default(),
            blases: Arc::default(),
            set: Arc::new([]),
            all_built: true,
            generation: 0,
            last_user: None,
        }
    }
}

impl Written {
    /// The record of a build from these instances, in a `TlasInstances` of room for `max`.
    pub(crate) fn built(&self, max: u32) -> Built {
        Built::TlasFrom(self.record.clone(), max)
    }

    /// The address of the record (unit tests).
    #[cfg(test)]
    pub(crate) fn record_address(&self) -> usize {
        Arc::as_ptr(&self.record) as usize
    }

    /// Whether the CPU may write the instances: no submission in flight reads or writes them.
    fn check_unused(&self) -> Result<()> {
        if self.last_user.as_ref().is_some_and(|f| !f.is_done()) {
            return Err(Error::Value("the TLAS instances are in use by the GPU: wait for the fence of the last submission that reads or writes them, or write another TlasInstances".into()));
        }
        Ok(())
    }

    /// The record and the BLAS set, after a write that changed the instances' BLASes or flags.
    fn index(&mut self) {
        self.record = Arc::new(instance_records(self.instances.iter().map(|i| (&i.blas, i.flags))));
        let mut seen = std::collections::HashSet::new();
        self.blases = Arc::new(self.instances.iter().filter(|i| seen.insert(i.blas.state.key())).map(|i| i.blas.clone()).collect());
        self.set = blas_set(self.blases.iter().map(|b| &b.inner));
        self.all_built = false;
    }
}

/// The part of a [`TlasInstances`] its clones and the lists that read it share.
pub(crate) struct InstancesShared {
    written: Mutex<Written>,
    /// The instances' buffer as the tracker sees it, where the backend reads it at execution
    /// (D3D12, Vulkan): builds from the instances read it, transform writes write it (spec
    /// 2026-12-03-gpu-tlas-transforms, Errata "Tracked, not fenced").
    pub(crate) buffer: Arc<dyn ResourceImpl>,
    /// Forgets the buffer's tracker key once the last user is gone.
    _tracked: Arc<TrackGuard>,
}

/// A TLAS instances' buffer as a tracker resource: the backends find no native resource in it
/// and order it themselves (D3D12: no barrier, the list tracks the buffer's states per segment;
/// Vulkan: memory barriers, which need no buffer handle).
pub(crate) struct InstancesBuffer {
    info: crate::backend::ResourceInfo,
}

impl ResourceImpl for InstancesBuffer {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn info(&self) -> &crate::backend::ResourceInfo {
        &self.info
    }
    fn write(&self, _offset: u64, _data: &[u8]) -> Result<()> {
        Err(Error::Value("TLAS instances are written with TlasInstances::write".into()))
    }
    fn read(&self, _offset: u64, _out: &mut [u8]) -> Result<()> {
        Err(Error::Value("TLAS instances cannot be read back".into()))
    }
}

impl InstancesShared {
    pub(crate) fn lock(&self) -> MutexGuard<'_, Written> {
        self.written.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// The instances of a TLAS, held by an object the application rewrites between submissions
/// (spec docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md §3.2):
/// [`CommandList::build_tlas_from`](crate::CommandList::build_tlas_from) builds from what it
/// holds when the list is submitted, so a [`RecordedList`](crate::RecordedList) can move
/// instances without being recorded again.
///
/// - `write` stores the instances in the backend's native layout (D3D12
///   `D3D12_RAYTRACING_INSTANCE_DESC`, Vulkan `VkAccelerationStructureInstanceKHR`, Metal
///   `MTLAccelerationStructureUserIDInstanceDescriptor`), and keeps their BLASes alive until the
///   next `write`. On Metal a hit group offset over 255 is `Error::Unsupported` there.
/// - D3D12 and Vulkan fix a build's instance count when it is recorded, so a build from instances
///   always builds `max_instances` of them; `write` makes the unused ones inactive (no BLAS,
///   mask 0). Size `max_instances` close to the real count: inactive instances still cost
///   build time.
/// - A `BuildMode::Update` must keep the BLASes, the instance flags and the count of the build it
///   refits (checked at submit), and refits only a build from instances.
/// - What the instances hold is the last write in time: by the CPU (`write`, `write_range`,
///   `write_transforms`, when called) or by the GPU
///   ([`CommandList::write_tlas_transforms`](crate::CommandList::write_tlas_transforms), when
///   its command runs). GPU writes change transforms only, and stay until a later write.
/// - `write`, `write_range` and `write_transforms` are refused while a submission that reads or writes the
///   instances runs: wait for its fence, or use one `TlasInstances` (and one recorded list) per
///   frame in flight.
/// - Neither the CPU nor the GPU writes are checked for NaN, infinities or degenerate
///   transforms: they reach the native build as written, and its result is then undefined.
/// - Metal encodes a one-shot list's builds when they are recorded: there a one-shot list that
///   recorded a `build_tlas_from` and is submitted after another `write` is refused. Recorded
///   lists always see the current instances. Portable code writes the instances before
///   recording a one-shot list that reads them.
#[derive(Clone)]
pub struct TlasInstances {
    pub(crate) inner: Arc<dyn TlasInstancesImpl>,
    pub(crate) device: Device,
    pub(crate) max: u32,
    pub(crate) shared: Arc<InstancesShared>,
}

impl TlasInstances {
    pub fn max_instances(&self) -> u32 {
        self.max
    }

    /// Replace the instances. `Error::Value` with more than `max_instances`, or while a
    /// submission that reads or writes them (a build from them, or
    /// [`write_tlas_transforms`](crate::CommandList::write_tlas_transforms)) has not completed.
    /// Transforms are not checked (see [`TlasInstances`]).
    pub fn write(&self, instances: &[TlasInstance<'_>]) -> Result<()> {
        self.store(None, instances)
    }

    /// Replace instances `first..first + instances.len()` and keep the others (spec
    /// 2026-12-03-gpu-tlas-transforms §3.2): moving a few instances costs a few. `first` is at most
    /// the count written so far (no holes) and the range fits `max_instances`; the count becomes
    /// `max(count, first + instances.len())`. Refused as [`write`](Self::write) is, with
    /// `Error::Value`. An empty slice changes nothing.
    pub fn write_range(&self, first: u32, instances: &[TlasInstance<'_>]) -> Result<()> {
        self.store(Some(first), instances)
    }

    /// Set the transforms (row-major 3x4, as [`TlasInstance::transform`]) of instances already
    /// written, given by index in any order, and keep the rest of each (BLAS, id, mask, hit
    /// group, flags): for an instance that only moves, a copy of 48 bytes. An index given more
    /// than once takes its last transform. `Error::Value`, with nothing written, for an index at
    /// or past the count written so far, or while a submission that reads or writes the instances
    /// runs, as [`write`](Self::write). An empty slice changes nothing.
    pub fn write_transforms(&self, items: &[(u32, [[f32; 4]; 3])]) -> Result<()> {
        self.device.alive()?;
        let mut w = self.shared.lock();
        let count = w.instances.len();
        if let Some(&(i, _)) = items.iter().find(|&&(i, _)| i as usize >= count) {
            return Err(Error::Value(format!("a transform for instance {i}, past the {count} written")));
        }
        if items.is_empty() {
            return Ok(());
        }
        w.check_unused()?;
        self.device.observe(self.inner.write_transforms(items))?;
        w.last_user = None;
        w.generation += 1;
        Ok(())
    }

    /// `write` (`first` `None`) or `write_range`.
    fn store(&self, first: Option<u32>, instances: &[TlasInstance<'_>]) -> Result<()> {
        self.device.alive()?;
        for i in instances {
            if !i.blas.device.same(&self.device) {
                return Err(Error::Value("a TLAS instance references a BLAS of another device".into()));
            }
        }
        if let Some(first) = first
            && first as u64 + instances.len() as u64 > self.max as u64
        {
            return Err(Error::Value(format!("instances {first}..{}, the TlasInstances holds at most {}", first as u64 + instances.len() as u64, self.max)));
        }
        let list = instances_impl(instances, self.max, "the TlasInstances")?;
        let mut w = self.shared.lock();
        if let Some(first) = first {
            if first as usize > w.instances.len() {
                return Err(Error::Value(format!("write_range from instance {first}, past the {} written: ranges leave no holes", w.instances.len())));
            }
            if instances.is_empty() {
                return Ok(());
            }
        }
        w.check_unused()?;
        self.device.observe(match first {
            None => self.inner.write(&list),
            Some(first) => self.inner.write_range(first, &list),
        })?;
        w.last_user = None;
        let stored = instances
            .iter()
            .map(|i| StoredInstance { blas: i.blas.clone(), flags: i.flags, id: i.id });
        let same = match first {
            None => {
                w.instances = stored.collect();
                false
            }
            Some(first) => {
                let first = first as usize;
                let end = (first + instances.len()).min(w.instances.len());
                // Only transforms or ids changed: the record and the BLAS set stand.
                let same = end - first == instances.len()
                    && w.instances[first..end].iter().zip(instances).all(|(o, n)| Arc::ptr_eq(&o.blas.state, &n.blas.state) && o.flags == n.flags);
                w.instances.splice(first..end, stored);
                same
            }
        };
        if !same {
            w.index();
        }
        w.generation += 1;
        Ok(())
    }
}

impl Device {
    /// An unbuilt BLAS sized for `desc`; [`CommandList::build_blas`](crate::CommandList::build_blas)
    /// builds it.
    pub fn create_blas_with(&self, desc: &BlasDesc<'_>) -> Result<Blas> {
        self.alive()?;
        check_blas_desc(desc.geometry)?;
        if desc.flags.frozen && desc.flags.allow_update {
            return Err(Error::Value("a frozen BLAS allows no updates".into()));
        }
        if desc.flags.compact && desc.flags.allow_update {
            return Err(Error::Value("a BLAS to compact allows no updates".into()));
        }
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.observe(self.inner.create_blas(desc))?;
        Ok(Blas::new(self, inner, desc, Arc::new([])))
    }

    /// Copies of `blases` (built, created with `AccelFlags::compact`) in the memory their geometry
    /// takes, often half or less of what creation reserved: use them in place of the originals and
    /// drop those. A copy traces the same, keeps its original's description and micromaps, and is
    /// never built again. Waits for the GPU (the builds, then the copies), twice whatever their
    /// number: compact many in one call. While it runs, both the originals and the copies take
    /// memory: with little to spare, build and compact a scene in parts.
    pub fn compact_blases(&self, blases: &[&Blas]) -> Result<Vec<Blas>> {
        self.alive()?;
        let mut builds = Vec::with_capacity(blases.len());
        for (k, b) in blases.iter().enumerate() {
            if !self.same(&b.device) {
                return Err(Error::Value(format!("BLAS {k} must come from this device")));
            }
            b.state.check_not_adopted("BLAS")?;
            if b.state.compacted {
                return Err(Error::Value(format!("BLAS {k} is compacted already")));
            }
            if !b.state.flags.compact {
                return Err(Error::Value(format!("BLAS {k} was not created with AccelFlags::compact")));
            }
            builds.push(b.state.submitted().ok_or_else(|| Error::Value(format!("BLAS {k} is not built")))?);
        }
        if blases.is_empty() {
            return Ok(Vec::new());
        }
        self.wait_idle()?;
        let inners: Vec<&Arc<dyn ResourceImpl>> = blases.iter().map(|b| &b.inner).collect();
        let copies = self.observe(self.inner.compact_blases(&inners))?;
        // (Done: the copies start with no use to wait for, the frozen ones settled.)
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        for (b, copy) in blases.iter().zip(&copies) {
            if b.state.flags.frozen {
                state.settle(crate::resource_key(copy));
            }
        }
        drop(state);
        Ok(blases
            .iter()
            .zip(copies)
            .zip(builds)
            .map(|((b, inner), built)| {
                let accel = AccelState { compacted: true, submitted: Mutex::new(Some(built)), ..AccelState::new(AccelKind::Blas(b.descs().to_vec()), b.state.flags) };
                Blas { _tracked: self.track(&inner), inner, device: self.clone(), state: Arc::new(accel), micromaps: b.micromaps.clone(), clusters: None }
            })
            .collect())
    }

    /// Release the scratch memory of acceleration structure builds that no running list uses, and
    /// return its bytes. A device keeps up to 256 MiB of it for later builds and, on Vulkan, as much
    /// of the memory of dropped [`AccelFlags::compact`] BLASes: worth releasing once a scene is
    /// built, after [`Device::wait_idle`] (this waits for nothing), and before creating what the
    /// frames use. Later builds take what they need again.
    pub fn trim_scratch(&self) -> Result<u64> {
        self.alive()?;
        self.observe(self.inner.trim_scratch())
    }

    /// A BLAS exported by the other copy sharing this device ([`Blas::export_native`]), built
    /// there: put it in TLASes of this copy. Building or updating it here is refused.
    ///
    /// # Safety
    /// `native` comes from [`Blas::export_native`] of a BLAS of this device, built, and alive
    /// (with that geometry) as long as the result and every TLAS built from it.
    pub unsafe fn adopt_blas(&self, native: &NativeResource) -> Result<Blas> {
        self.alive()?;
        crate::check_native_resource(native, false)?;
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.observe(unsafe { self.inner.adopt_accel(native, None) })?;
        let tracked = self.track(&inner);
        let state = Arc::new(AccelState::adopted(AccelKind::Blas(Vec::new()), Built::Blas(Vec::new())));
        Ok(Blas { inner, device: self.clone(), state, micromaps: Arc::new([]), clusters: None, _tracked: tracked })
    }

    /// A TLAS of room for `max_instances` exported by the other copy sharing this device
    /// ([`Tlas::export_native`]), built there: trace it (bind [`Tlas::resource`]). Building or
    /// updating it here is refused. Work submitted on the shared queue after the exporter's
    /// builds sees them.
    ///
    /// # Safety
    /// `native` comes from [`Tlas::export_native`] of a TLAS of this device, alive (with the
    /// BLASes it references) as long as the result.
    pub unsafe fn adopt_tlas(&self, native: &NativeResource, max_instances: u32) -> Result<Tlas> {
        self.alive()?;
        crate::check_native_resource(native, false)?;
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.observe(unsafe { self.inner.adopt_accel(native, Some(max_instances)) })?;
        Ok(Tlas {
            resource: self.new_resource(inner, None),
            state: Arc::new(AccelState::adopted(AccelKind::Tlas { max_instances }, Built::Tlas(Vec::new()))),
        })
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

    /// Room for `max_instances` TLAS instances, in the backend's native layout (spec
    /// 2026-12-02-reusable-command-lists §3.2), none written yet.
    pub fn create_tlas_instances(&self, max_instances: u32) -> Result<TlasInstances> {
        self.alive()?;
        if max_instances == 0 {
            return Err(Error::Value("TLAS instances need room for at least one".into()));
        }
        if !self.capabilities().raytracing {
            return Err(Error::Unsupported("ray tracing on this device".into()));
        }
        let inner = self.observe(self.inner.create_tlas_instances(max_instances))?;
        // 64 bytes per instance on D3D12 and Vulkan; only the tracker sees this description.
        let size = 64 * max_instances as u64;
        let info = crate::backend::ResourceInfo {
            texture: None,
            buffer: Some(BufferDesc { size, heap_type: HeapType::Default, stride: 0, format: None, sparse: false, shared: false, index_only: false }),
            size,
            heap_size: size,
            row_pitch: 0,
            heap_type: HeapType::Default,
        };
        let buffer: Arc<dyn ResourceImpl> = Arc::new(InstancesBuffer { info });
        let tracked = self.track(&buffer);
        let shared = InstancesShared { written: Mutex::new(Written::default()), buffer, _tracked: tracked };
        Ok(TlasInstances { inner, device: self.clone(), max: max_instances, shared: Arc::new(shared) })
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
        list.commit(&list.check_submit().unwrap());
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
        assert!(list.check_update(&fixed, &three(), None).is_err(), "no allow_update");
        let state = updatable();
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three(), None).is_err(), "no build before");
        list.record(&state, three());
        assert!(list.check_update(&state, &three(), None).is_ok(), "built earlier in the list");
        assert!(list.check_update(&state, &Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }]), None).is_err(), "other counts");
    }

    #[test]
    fn updates_of_submitted_builds_are_checked_again_at_submit() {
        let state = updatable();
        let mut first = AccelList::default();
        first.record(&state, three());
        first.commit(&first.check_submit().unwrap());
        let mut list = AccelList::default();
        assert!(list.check_update(&state, &three(), None).is_ok());
        assert!(list.check_submit().is_ok());
        // another list rebuilt it with other counts meanwhile
        let mut other = AccelList::default();
        other.record(&state, Built::Blas(vec![Shape::Triangles { vertices: 6, indices: 0 }]));
        other.commit(&other.check_submit().unwrap());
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
        assert!(list.check_update(&tlas, &built, None).is_ok());
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d)]), None).is_err(), "instance count");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&c, d)]), None).is_err(), "BLAS reference");
        assert!(list.check_update(&tlas, &Built::Tlas(vec![at(&a, d), at(&b, InstanceFlags { no_cull: true, ..Default::default() })]), None).is_err(), "instance flags");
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
        assert!(list.check_update(&tlas, &Built::Tlas(vec![(Arc::downgrade(&new), InstanceFlags::default())]), None).is_err());
    }
}
