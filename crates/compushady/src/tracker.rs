//! Automatic barriers for command lists (spec §6): what each recorded operation touches, the
//! barriers between conflicting operations, and the device-wide state lists start from.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

pub(crate) type ResourceKey = usize;

/// A cheap hash for resource keys (addresses) and the small values next to them: the maps
/// keyed by them are hit for every resource of every recorded operation.
#[derive(Default, Clone, Copy)]
pub(crate) struct KeyHasher(u64);

impl KeyHasher {
    fn add(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        // The multiply leaves the address alignment's zero bits at the bottom, where the
        // table picks its bucket: rotate the well-mixed high bits down.
        self.0.rotate_left(26)
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.add(*b as u64);
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.add(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.add(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.add(v);
    }
    fn write_usize(&mut self, v: usize) {
        self.add(v as u64);
    }
    fn write_isize(&mut self, v: isize) {
        self.add(v as u64);
    }
}

/// Maps and sets keyed by resource keys.
pub(crate) type KeyMap<K, V> = HashMap<K, V, BuildHasherDefault<KeyHasher>>;
pub(crate) type KeySet<K> = HashSet<K, BuildHasherDefault<KeyHasher>>;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Sub {
    Whole,
    /// One subresource: index = mip + slice·mips + plane·mips·slices (see `subresource`).
    Sub(u32),
}

/// D3D12's subresource index (`D3D12CalcSubresource`): what `Sub::Sub` holds.
pub(crate) fn subresource(mip: u32, slice: u32, plane: u32, mips: u32, slices: u32) -> u32 {
    mip + slice * mips + plane * mips * slices
}

/// `(mip, slice, plane)` of a subresource index.
#[cfg_attr(not(any(all(feature = "vulkan", not(target_arch = "wasm32")), test)), allow(dead_code))] // Vulkan barriers.
pub(crate) fn split(index: u32, mips: u32, slices: u32) -> (u32, u32, u32) {
    let (mips, slices) = (mips.max(1), slices.max(1));
    (index % mips, (index / mips) % slices, index / (mips * slices))
}

/// The subresources a view shows, in its texture (`texture`: the texture's info): `[Whole]`
/// when it shows them all. `Plane::All` of a depth-stencil texture shows both planes.
pub(crate) fn view_subs(v: &crate::view::ResolvedView, texture: &crate::backend::ResourceInfo) -> Vec<Sub> {
    if v.whole {
        return vec![Sub::Whole];
    }
    let (mips, slices) = (texture.mips(), texture.slices());
    let planes = if v.plane == crate::Plane::All { 0..texture.planes() } else { v.plane_index..v.plane_index + 1 };
    planes
        .flat_map(|p| v.slices.clone().flat_map(move |s| v.mips.clone().map(move |m| Sub::Sub(subresource(m, s, p, mips, slices)))))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct Stages(pub u8);

impl Stages {
    pub const COMPUTE: Stages = Stages(1);
    pub const GRAPHICS: Stages = Stages(2);
    pub const RAY_TRACING: Stages = Stages(4);
    pub const TRANSFER: Stages = Stages(8);
    pub const ACCEL_BUILD: Stages = Stages(16);
    pub const INDIRECT: Stages = Stages(32);
    #[cfg_attr(not(all(feature = "vulkan", not(target_arch = "wasm32"))), allow(dead_code))] // Vulkan barriers only.
    pub const HOST: Stages = Stages(64);
    /// Index buffer reads (Vulkan VERTEX_INPUT).
    pub const INDEX: Stages = Stages(128);
    pub const ALL: Stages = Stages(255);
    pub fn union(self, o: Stages) -> Stages {
        Stages(self.0 | o.0)
    }
    #[cfg_attr(not(all(feature = "vulkan", not(target_arch = "wasm32"))), allow(dead_code))] // Vulkan barriers only.
    pub fn minus(self, o: Stages) -> Stages {
        Stages(self.0 & !o.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Access {
    ShaderRead,
    Storage,
    Constant,
    AccelRead,
    Indirect,
    CopySrc,
    CopyDst,
    /// A copy from one part of a resource to another (read and written).
    CopyWithin,
    ColorTarget,
    DepthTarget,
    AccelWrite,
    /// A new resource (D3D12 COMMON, Vulkan GENERAL), or one the present path settled.
    Common,
    /// An index buffer of a render pass (a read).
    Index,
    /// Reads of more than one kind by one operation (an indirect arguments buffer the pipeline
    /// also binds, a buffer bound as CBV and SRV): the `read_bit`s of each kind. Every one of
    /// those reads must see the resource (`kinds`).
    Reads(u8),
}

/// The accesses that only read, in `Access::read_bit` order.
const READ_KINDS: [Access; 6] = [Access::ShaderRead, Access::Constant, Access::AccelRead, Access::Indirect, Access::CopySrc, Access::Index];

impl Access {
    pub fn writes(self) -> bool {
        matches!(self, Access::Storage | Access::CopyDst | Access::CopyWithin | Access::ColorTarget | Access::DepthTarget | Access::AccelWrite)
    }

    /// The bit of a single read kind in `Reads` (0 for anything else).
    fn read_bit(self) -> u8 {
        match self {
            Access::Reads(bits) => bits,
            a => READ_KINDS.iter().position(|k| *k == a).map_or(0, |i| 1 << i),
        }
    }

    /// Two reads of one resource in one operation: both kinds (one access if they agree).
    pub fn merge_reads(self, other: Access) -> Access {
        let bits = self.read_bit() | other.read_bit();
        match READ_KINDS.iter().position(|k| k.read_bit() == bits) {
            Some(i) => READ_KINDS[i],
            None => Access::Reads(bits),
        }
    }

    /// The single accesses this one stands for: the kinds of `Reads`, or itself.
    #[cfg_attr(not(any(all(feature = "vulkan", not(target_arch = "wasm32")), all(feature = "d3d12", windows), test)), allow(dead_code))] // Vulkan and D3D12 barriers.
    pub fn kinds(self) -> impl Iterator<Item = Access> {
        let bits = match self {
            Access::Reads(bits) => bits,
            _ => 0,
        };
        let single = (bits == 0).then_some(self);
        single.into_iter().chain(READ_KINDS.into_iter().filter(move |k| bits & k.read_bit() != 0))
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct State {
    pub access: Access,
    pub stages: Stages,
    /// Something the tracker cannot see may have touched the resource since.
    pub dirty: bool,
    /// A read after a write (or after unknown accesses) in this list: the write is visible
    /// only to `access` in `stages` so far, and a read anywhere else must widen that
    /// visibility. States committed to the device are flushed (every list ends with a host
    /// barrier).
    pub unflushed: bool,
}

impl State {
    pub const COMMON: State = State { access: Access::Common, stages: Stages(0), dirty: false, unflushed: false };
    /// A use as an operation declares it.
    pub fn new(access: Access, stages: Stages) -> State {
        State { access, stages, dirty: false, unflushed: false }
    }
    fn dirtied(self) -> State {
        State { stages: Stages::ALL, dirty: true, ..self }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Barrier {
    pub key: ResourceKey,
    pub sub: Sub,
    pub before: State,
    pub after: State,
}

/// `after` must wait for `before` (memory and execution dependency).
pub(crate) fn hazard(before: State, after: State) -> bool {
    before.dirty || (before.access != Access::Common && (before.access.writes() || after.access.writes()))
}

/// A read in new stages, or with another access, while a write of this list is visible only to
/// the earlier reads: no hazard of its own, but that write must be made visible to the new
/// read as well. `after` is the merged state. Without such a write, a read in new stages is a
/// state change only (see `step`).
pub(crate) fn widens(before: State, after: State) -> bool {
    !before.dirty && before.unflushed && !before.access.writes() && !after.access.writes() && before != after
}

impl Barrier {
    /// The second use must wait for the first (memory and execution dependency).
    #[cfg(test)]
    pub fn hazard(&self) -> bool {
        hazard(self.before, self.after)
    }
    /// Two unordered-access writes in a row (D3D12 UAV barrier).
    #[cfg(test)]
    pub fn is_uav(&self) -> bool {
        self.before.access == Access::Storage && self.after.access == Access::Storage
    }
    /// The resource changes state (layout on Vulkan, resource state on D3D12).
    #[cfg(test)]
    pub fn is_transition(&self) -> bool {
        self.before.access != self.after.access
    }
}

#[derive(Clone)]
pub(crate) struct Use {
    pub key: ResourceKey,
    pub sub: Sub,
    /// Subresource count of the resource (1 for buffers).
    pub subs: u32,
    pub state: State,
}

pub(crate) struct Recorded {
    pub barriers: Vec<Barrier>,
    /// Emit a full memory barrier before the operation as well.
    pub full: bool,
}

#[derive(Clone)]
enum Entry {
    Whole(State),
    Subs(Vec<State>),
}

impl Entry {
    fn dirty(&mut self) {
        match self {
            Entry::Whole(s) => *s = s.dirtied(),
            Entry::Subs(v) => v.iter_mut().for_each(|s| *s = s.dirtied()),
        }
    }
    fn clean(&mut self) {
        match self {
            Entry::Whole(s) => s.dirty = false,
            Entry::Subs(v) => v.iter_mut().for_each(|s| s.dirty = false),
        }
    }
}

/// `next` after `prev`: the new state and the barrier between them, if one is needed.
fn step(key: ResourceKey, sub: Sub, prev: State, next: State) -> (State, Option<Barrier>) {
    if !prev.dirty && prev.access != Access::Common && !prev.access.writes() && !next.access.writes() {
        // Reads since the last write accumulate their stages, so the next write waits for all
        // of them, and a write still pending in this list stays pending. A barrier only when
        // something changed: a widening while a write is pending, a state change otherwise.
        // The access is the new read's (only one operation's reads merge their kinds, see
        // `Access::Reads`): a merge across operations would leave a list's first use, compared
        // with the device at submit, short of the state the fix-ups move the resource to.
        let merged = State { access: next.access, stages: prev.stages.union(next.stages), dirty: false, unflushed: prev.unflushed };
        let barrier = (merged != prev).then_some(Barrier { key, sub, before: prev, after: merged });
        return (merged, barrier);
    }
    // A read after a write (or after unknown accesses) sees it only where this barrier makes
    // it visible.
    let after = State { unflushed: !next.access.writes() && (prev.dirty || prev.access.writes()), ..next };
    (after, Some(Barrier { key, sub, before: prev, after }))
}

/// Per-subresource states collapse to one whole state only when every subresource agrees: a union would
/// overstate what each subresource has seen (visibility on Vulkan, the mapped state on D3D12).
fn collapse(v: &[State]) -> Option<State> {
    let first = *v.first()?;
    v.iter().all(|s| *s == first).then_some(first)
}

fn apply(entry: &mut Entry, u: &Use, out: &mut Vec<Barrier>) {
    match (u.sub, &mut *entry) {
        (Sub::Whole, Entry::Whole(s)) => {
            let (n, b) = step(u.key, Sub::Whole, *s, u.state);
            *s = n;
            out.extend(b);
        }
        (Sub::Whole, Entry::Subs(v)) => {
            // Each subresource steps from its own state.
            for (m, s) in v.iter_mut().enumerate() {
                let (n, b) = step(u.key, Sub::Sub(m as u32), *s, u.state);
                *s = n;
                out.extend(b);
            }
            if let Some(s) = collapse(v) {
                *entry = Entry::Whole(s);
            }
        }
        (Sub::Sub(m), Entry::Whole(s)) => {
            let mut v = vec![*s; u.subs.max(1) as usize];
            debug_assert!((m as usize) < v.len());
            let (n, b) = step(u.key, Sub::Sub(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
            *entry = Entry::Subs(v);
        }
        (Sub::Sub(m), Entry::Subs(v)) => {
            debug_assert!((m as usize) < v.len());
            let (n, b) = step(u.key, Sub::Sub(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
        }
    }
}

/// One key as this list has used it. A subresource the list has not touched yet is `None`: its
/// state is the device's, and its first use is compared with the device at submit.
enum LEntry {
    Whole(State),
    Subs(Vec<Option<State>>),
}

/// A first use inside a list: (key, sub, subs, state) as `fixups` compares it with the device.
type FirstUse = (ResourceKey, Sub, u32, State);

fn list_apply(u: &Use, entry: &mut LEntry, first: &mut Vec<FirstUse>, unknown: bool, barriers: &mut Vec<Barrier>, full: &mut bool) {
    let subs = u.subs.max(1) as usize;
    if let LEntry::Whole(s) = *entry {
        match u.sub {
            Sub::Whole => {
                let (n, b) = step(u.key, Sub::Whole, s, u.state);
                *entry = LEntry::Whole(n);
                barriers.extend(b);
                return;
            }
            Sub::Sub(_) => *entry = LEntry::Subs(vec![Some(s); subs]),
        }
    }
    let v = match &mut *entry {
        LEntry::Subs(v) => v,
        LEntry::Whole(_) => unreachable!("split above"),
    };
    match u.sub {
        Sub::Whole => {
            // Each subresource steps from its own state; untouched subresources are compared with the device
            // at submit.
            for (i, slot) in v.iter_mut().enumerate() {
                match *slot {
                    None => {
                        first.push((u.key, Sub::Sub(i as u32), u.subs, u.state));
                        *full |= unknown;
                        *slot = Some(u.state);
                    }
                    Some(s) => {
                        let (n, b) = step(u.key, Sub::Sub(i as u32), s, u.state);
                        *slot = Some(n);
                        barriers.extend(b);
                    }
                }
            }
            let states: Vec<State> = v.iter().flatten().copied().collect();
            if let Some(s) = collapse(&states) {
                *entry = LEntry::Whole(s);
            }
        }
        Sub::Sub(m) => {
            let i = m as usize;
            debug_assert!(i < v.len());
            match v[i] {
                None => {
                    first.push((u.key, u.sub, u.subs, u.state));
                    *full |= unknown;
                    v[i] = Some(u.state);
                }
                Some(s) => {
                    let (n, b) = step(u.key, u.sub, s, u.state);
                    v[i] = Some(n);
                    barriers.extend(b);
                }
            }
        }
    }
}

/// The accesses of one command list, in recording order.
pub(crate) struct ListTracker {
    /// First use of each key or subresource (compared with the device state at submit).
    first: Vec<FirstUse>,
    last: KeyMap<ResourceKey, LEntry>,
    /// Keys passed to `barrier_on` before the list used them: dirty at submit.
    forced: KeySet<ResourceKey>,
    /// (key, sub) the list wrote, or made unknown: their final state does not continue the
    /// device's (see `DeviceState::commit`).
    written: KeySet<(ResourceKey, Sub)>,
    /// Subresources passed to `barrier_on` while the list had not used them yet: dirty at submit.
    pending: KeySet<(ResourceKey, u32)>,
    /// `mark_unknown_after` was called: first uses from now on need a full barrier.
    unknown: bool,
    /// A full barrier before the first operation.
    pub leading_full: bool,
    ops: u64,
}

impl ListTracker {
    pub fn new() -> Self {
        Self {
            first: Vec::new(),
            last: KeyMap::default(),
            forced: KeySet::default(),
            written: KeySet::default(),
            pending: KeySet::default(),
            unknown: false,
            leading_full: false,
            ops: 0,
        }
    }

    #[cfg(test)]
    pub fn record(&mut self, uses: &[Use]) -> Recorded {
        let mut barriers = Vec::new();
        let full = self.record_into(uses, &mut barriers);
        Recorded { barriers, full }
    }

    /// Record `uses` as one operation: its barriers are appended to `barriers` (a vector the
    /// caller reuses from operation to operation), and the result says whether it needs a full
    /// memory barrier before it as well.
    pub fn record_into(&mut self, uses: &[Use], barriers: &mut Vec<Barrier>) -> bool {
        self.ops += 1;
        let mut full = false;
        for u in uses {
            if u.state.access.writes() || self.forced.contains(&u.key) {
                self.written.insert((u.key, u.sub));
            }
            match self.last.get_mut(&u.key) {
                Some(entry) => list_apply(u, entry, &mut self.first, self.unknown, barriers, &mut full),
                None => {
                    self.first.push((u.key, u.sub, u.subs, u.state));
                    full |= self.unknown;
                    let entry = match u.sub {
                        Sub::Whole => LEntry::Whole(u.state),
                        Sub::Sub(m) => {
                            let mut v = vec![None; u.subs.max(1) as usize];
                            debug_assert!((m as usize) < v.len());
                            v[m as usize] = Some(u.state);
                            LEntry::Subs(v)
                        }
                    };
                    self.last.insert(u.key, entry);
                }
            }
        }
        full
    }

    /// Operations recorded so far.
    pub fn ops(&self) -> u64 {
        self.ops
    }

    pub fn full_barrier(&mut self) {
        if self.ops == 0 {
            self.leading_full = true;
        }
    }

    pub fn mark_unknown_after(&mut self) {
        self.unknown = true;
        self.written.extend(self.last.keys().map(|k| (*k, Sub::Whole)));
        for e in self.last.values_mut() {
            match e {
                LEntry::Whole(s) => *s = s.dirtied(),
                LEntry::Subs(v) => v.iter_mut().flatten().for_each(|s| *s = s.dirtied()),
            }
        }
    }

    pub fn barrier_on(&mut self, keys: &[ResourceKey]) {
        for k in keys {
            self.written.insert((*k, Sub::Whole));
            match self.last.get_mut(k) {
                None => {
                    self.forced.insert(*k);
                }
                Some(LEntry::Whole(s)) => *s = s.dirtied(),
                Some(LEntry::Subs(v)) => {
                    for (i, slot) in v.iter_mut().enumerate() {
                        match slot {
                            Some(s) => *s = s.dirtied(),
                            None => {
                                self.pending.insert((*k, i as u32));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// The state every resource was left in by the submitted lists (one per device).
pub(crate) struct DeviceState {
    states: KeyMap<ResourceKey, Entry>,
    /// Resources this map has never seen count as dirty (a list ended after a heap operation).
    fresh_dirty: bool,
}

impl DeviceState {
    pub fn new() -> Self {
        Self { states: KeyMap::default(), fresh_dirty: false }
    }

    pub fn fixups(&self, list: &ListTracker) -> Recorded {
        let mut out = Recorded { barriers: Vec::new(), full: list.leading_full };
        for (key, sub, subs, state) in &list.first {
            let mut entry = match self.states.get(key) {
                Some(e) => e.clone(),
                None => {
                    out.full |= self.fresh_dirty;
                    Entry::Whole(State::COMMON)
                }
            };
            let pending = matches!(sub, Sub::Sub(m) if list.pending.contains(&(*key, *m)));
            if list.forced.contains(key) || pending {
                entry.dirty();
            }
            apply(&mut entry, &Use { key: *key, sub: *sub, subs: *subs, state: *state }, &mut out.barriers);
        }
        out
    }

    /// The device entry for `key`, split into `subs` per-subresource states if it was whole.
    fn subs_of(&mut self, key: ResourceKey, subs: usize) -> &mut Vec<State> {
        let entry = self.states.entry(key).or_insert(Entry::Whole(State::COMMON));
        if let Entry::Whole(s) = *entry {
            *entry = Entry::Subs(vec![s; subs]);
        }
        match entry {
            Entry::Subs(v) => v,
            Entry::Whole(_) => unreachable!("split above"),
        }
    }

    pub fn commit(&mut self, list: &ListTracker, submitted_with_full: bool) {
        if submitted_with_full {
            self.states.values_mut().for_each(Entry::clean);
            self.fresh_dirty = false;
        }
        // The list ended with a host barrier: its writes are visible everywhere. A subresource the list
        // only read continues the device's state (its first read merged with it at submit);
        // after a write or an unknown access, the list's state is the whole story.
        let settle = |dev: Option<State>, s: State, wrote: bool| -> State {
            let s = match dev {
                Some(d) if !wrote && !s.dirty && !s.access.writes() => step(0, Sub::Whole, d, s).0,
                _ => s,
            };
            State { unflushed: false, ..s }
        };
        let written_keys: HashSet<ResourceKey> = list.written.iter().map(|(k, _)| *k).collect();
        for (key, entry) in &list.last {
            let wrote_any = written_keys.contains(key);
            let wrote_sub = |m: usize| list.written.contains(&(*key, Sub::Whole)) || list.written.contains(&(*key, Sub::Sub(m as u32)));
            let new = match (entry, self.states.get(key)) {
                (LEntry::Whole(s), None) => Entry::Whole(settle(None, *s, true)),
                (LEntry::Whole(s), Some(Entry::Whole(d))) => Entry::Whole(settle(Some(*d), *s, wrote_any)),
                (LEntry::Whole(s), Some(Entry::Subs(dv))) => {
                    Entry::Subs(dv.iter().enumerate().map(|(m, d)| settle(Some(*d), *s, wrote_sub(m))).collect())
                }
                (LEntry::Subs(v), dev) => {
                    // Subresources the list never touched keep the device's state.
                    let dev_sub = |m: usize| match dev {
                        None => None,
                        Some(Entry::Whole(d)) => Some(*d),
                        Some(Entry::Subs(dv)) => dv.get(m).copied(),
                    };
                    Entry::Subs(
                        v.iter()
                            .enumerate()
                            .map(|(m, slot)| match slot {
                                Some(s) => settle(dev_sub(m), *s, wrote_sub(m)),
                                None => dev_sub(m).unwrap_or(State::COMMON),
                            })
                            .collect(),
                    )
                }
            };
            let new = match new {
                Entry::Subs(v) => collapse(&v).map(Entry::Whole).unwrap_or(Entry::Subs(v)),
                whole => whole,
            };
            self.states.insert(*key, new);
        }
        // barrier_on named a subresource the list never used: the device's copy stays dirty.
        for (key, i) in &list.pending {
            if let Some(LEntry::Subs(v)) = list.last.get(key)
                && v[*i as usize].is_none()
            {
                let dev = self.subs_of(*key, v.len());
                dev[*i as usize] = dev[*i as usize].dirtied();
            }
        }
        // barrier_on named a key before the list used it: whatever of it the list never used
        // (every subresource, or those it did not reach) stays dirty too.
        for key in &list.forced {
            match list.last.get(key) {
                None => self.mark_dirty(*key),
                Some(LEntry::Subs(v)) => {
                    let unused: Vec<usize> = v.iter().enumerate().filter(|(_, s)| s.is_none()).map(|(m, _)| m).collect();
                    let dev = self.subs_of(*key, v.len());
                    for m in unused {
                        dev[m] = dev[m].dirtied();
                    }
                }
                Some(LEntry::Whole(_)) => {}
            }
        }
        if list.unknown {
            self.states.values_mut().for_each(Entry::dirty);
            self.fresh_dirty = true;
        }
    }

    pub fn mark_dirty(&mut self, key: ResourceKey) {
        self.states.entry(key).or_insert(Entry::Whole(State::COMMON)).dirty();
    }

    /// The state submitted lists left `key` in, whole or per subresource (empty for a resource no list
    /// has used: a new one).
    pub fn states_of(&self, key: ResourceKey) -> Vec<(Sub, State)> {
        match self.states.get(&key) {
            None => Vec::new(),
            Some(Entry::Whole(s)) => vec![(Sub::Whole, *s)],
            Some(Entry::Subs(v)) => v.iter().enumerate().map(|(m, s)| (Sub::Sub(m as u32), *s)).collect(),
        }
    }

    pub fn set_common(&mut self, key: ResourceKey) {
        self.states.insert(key, Entry::Whole(State::COMMON));
    }

    pub fn forget(&mut self, key: ResourceKey) {
        self.states.remove(&key);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(access: Access, stages: Stages) -> State {
        State::new(access, stages)
    }

    fn u(key: ResourceKey, access: Access, stages: Stages) -> Use {
        Use { key, sub: Sub::Whole, subs: 1, state: st(access, stages) }
    }

    #[test]
    fn index_reads_after_a_compute_write_need_a_barrier() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::Index, Stages::INDEX)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(b[0].hazard() && b[0].is_transition());
        assert!(t.record(&[u(1, Access::Index, Stages::INDEX)]).barriers.is_empty());
    }

    #[test]
    fn index_reads_merge_with_other_reads() {
        let both = Access::ShaderRead.merge_reads(Access::Index);
        assert!(matches!(both, Access::Reads(_)) && !both.writes());
        assert_eq!(both.kinds().collect::<Vec<_>>(), [Access::ShaderRead, Access::Index]);
        assert_eq!(Access::Index.merge_reads(Access::Index), Access::Index);
    }

    #[test]
    fn first_use_has_no_barrier() {
        let mut t = ListTracker::new();
        let r = t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        assert!(r.barriers.is_empty() && !r.full);
    }

    #[test]
    fn read_after_write_is_a_hazard() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(b[0].hazard() && b[0].is_transition() && !b[0].is_uav());
    }

    #[test]
    fn storage_after_storage_is_a_uav_barrier() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::Storage, Stages::COMPUTE)]).barriers;
        assert!(b[0].is_uav() && b[0].hazard() && !b[0].is_transition());
    }

    #[test]
    fn reads_of_the_same_kind_merge_stages() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        // No write in this list: a state change to the merged stages, neither a hazard nor a
        // widening (stage based backends emit nothing).
        let s = t.record(&[u(1, Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        assert_eq!(s.len(), 1);
        assert!(!s[0].hazard() && !s[0].is_transition() && !widens(s[0].before, s[0].after));
        assert_eq!(s[0].after.stages, Stages::COMPUTE.union(Stages::GRAPHICS));
        // Stages already covered: nothing.
        assert!(t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]).barriers.is_empty());
        let b = t.record(&[u(1, Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(b[0].before.stages, Stages::COMPUTE.union(Stages::GRAPHICS));
    }

    #[test]
    fn reads_of_different_kinds_are_a_transition_only() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::CopySrc, Stages::TRANSFER)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(!b[0].hazard() && b[0].is_transition() && !widens(b[0].before, b[0].after));
    }

    #[test]
    fn reads_of_one_operation_keep_every_kind() {
        assert_eq!(Access::ShaderRead.merge_reads(Access::ShaderRead), Access::ShaderRead);
        let two = Access::ShaderRead.merge_reads(Access::Indirect);
        assert!(matches!(two, Access::Reads(_)) && !two.writes());
        assert_eq!(two.kinds().collect::<Vec<_>>(), vec![Access::ShaderRead, Access::Indirect]);
        let three = two.merge_reads(Access::Constant);
        assert_eq!(three.kinds().collect::<Vec<_>>(), vec![Access::ShaderRead, Access::Constant, Access::Indirect]);
        assert_eq!(three.merge_reads(Access::Indirect), three);
        assert_eq!(Access::Storage.kinds().collect::<Vec<_>>(), vec![Access::Storage]);
        // A write before them makes the merged read one hazard.
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let b = t.record(&[u(1, three, Stages::COMPUTE.union(Stages::INDIRECT))]).barriers;
        assert!(b.len() == 1 && b[0].hazard() && b[0].after.access == three);
    }

    #[test]
    fn a_read_in_new_stages_after_a_write_widens() {
        // Build, ray query, then trace rays on the same TLAS.
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::AccelWrite, Stages::ACCEL_BUILD)]);
        let h = t.record(&[u(1, Access::AccelRead, Stages::COMPUTE)]).barriers;
        assert!(h.len() == 1 && h[0].hazard());
        let w = t.record(&[u(1, Access::AccelRead, Stages::RAY_TRACING)]).barriers;
        assert_eq!(w.len(), 1);
        assert!(!w[0].hazard() && widens(w[0].before, w[0].after));
        assert_eq!(w[0].before.stages, Stages::COMPUTE);
        assert_eq!(w[0].after.stages, Stages::COMPUTE.union(Stages::RAY_TRACING), "after is the merged state");
        // Both stages see the write now.
        assert!(t.record(&[u(1, Access::AccelRead, Stages::COMPUTE)]).barriers.is_empty());
        assert!(t.record(&[u(1, Access::AccelRead, Stages::RAY_TRACING)]).barriers.is_empty());
    }

    #[test]
    fn a_widening_in_graphics_then_compute_order_merges() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        t.record(&[u(1, Access::ShaderRead, Stages::GRAPHICS)]);
        let w = t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(w.len(), 1);
        assert!(widens(w[0].before, w[0].after));
        assert_eq!(w[0].before.stages, Stages::GRAPHICS);
        assert_eq!(w[0].after.stages, Stages::GRAPHICS.union(Stages::COMPUTE), "after is the merged state, not the compute use");
        // A later graphics read is still covered.
        assert!(t.record(&[u(1, Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
    }

    #[test]
    fn a_new_read_kind_after_a_write_widens_and_the_next_write_waits_for_every_read() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let w = t.record(&[u(1, Access::CopySrc, Stages::TRANSFER)]).barriers;
        assert!(w.len() == 1 && widens(w[0].before, w[0].after) && w[0].is_transition());
        let b = t.record(&[u(1, Access::CopyDst, Stages::TRANSFER)]).barriers;
        assert!(b[0].hazard());
        assert_eq!(b[0].before.stages, Stages::COMPUTE.union(Stages::TRANSFER), "the compute read is ordered before the write");
    }

    #[test]
    fn a_written_mip_then_whole_reads_in_new_stages_keep_per_mip_visibility() {
        // mip 0: written by compute, read by compute; mip 1: copied to, read by graphics.
        let mut t = ListTracker::new();
        t.record(&[mip(0, Access::Storage, Stages::COMPUTE), mip(1, Access::CopyDst, Stages::TRANSFER)]);
        t.record(&[mip(0, Access::ShaderRead, Stages::COMPUTE), mip(1, Access::ShaderRead, Stages::GRAPHICS)]);
        // Whole compute read: only mip 1 needs its write made visible to compute.
        let c = t.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]).barriers;
        let widened: Vec<Sub> = c.iter().filter(|b| widens(b.before, b.after)).map(|b| b.sub).collect();
        assert_eq!(widened, vec![Sub::Sub(1)]);
        // Whole graphics read: mip 0's compute write must reach graphics too.
        let g = t.record(&[whole3(Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        let widened: Vec<Sub> = g.iter().filter(|b| widens(b.before, b.after)).map(|b| b.sub).collect();
        assert_eq!(widened, vec![Sub::Sub(0)]);
        assert_eq!(g.iter().find(|b| b.sub == Sub::Sub(0)).unwrap().before.stages, Stages::COMPUTE);
        // Every mip has seen both stages now.
        assert!(t.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]).barriers.is_empty());
        assert!(t.record(&[whole3(Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
    }

    #[test]
    fn differing_mip_states_feed_a_whole_use_from_their_own_state() {
        // Device: mip 0 read by compute, mip 1 read by graphics, mip 2 written.
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[mip(0, Access::ShaderRead, Stages::COMPUTE), mip(1, Access::ShaderRead, Stages::GRAPHICS), mip(2, Access::Storage, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&b);
        let by_mip = |m: u32| r.barriers.iter().find(|x| x.sub == Sub::Sub(m)).copied();
        assert!(by_mip(0).is_none(), "mip 0 already read by compute");
        let m1 = by_mip(1).unwrap();
        assert!(!m1.hazard() && m1.before.stages == Stages::GRAPHICS && m1.after.stages == Stages::GRAPHICS.union(Stages::COMPUTE));
        let m2 = by_mip(2).unwrap();
        assert!(m2.hazard() && m2.before.access == Access::Storage);
        // The device keeps the mips apart: a later whole graphics read sees mip 0 change state.
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole3(Access::ShaderRead, Stages::GRAPHICS)]);
        let r = dev.fixups(&c);
        assert!(r.barriers.iter().any(|x| x.sub == Sub::Sub(0) && x.after.stages == Stages::COMPUTE.union(Stages::GRAPHICS)));
    }

    #[test]
    fn committed_writes_need_no_widening_in_the_next_list() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        a.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[u(1, Access::ShaderRead, Stages::GRAPHICS)]);
        let r = dev.fixups(&b);
        assert!(r.barriers.iter().all(|x| !x.hazard() && !widens(x.before, x.after)));
        let in_list = b.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert!(in_list.iter().all(|x| !x.hazard() && !widens(x.before, x.after)));
    }

    #[test]
    fn independent_resources_need_nothing() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        assert!(t.record(&[u(2, Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
    }

    #[test]
    fn a_mip_use_splits_and_a_whole_use_merges() {
        let whole = |a, s| Use { key: 1, sub: Sub::Whole, subs: 3, state: st(a, s) };
        let mut t = ListTracker::new();
        t.record(&[whole(Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[Use { key: 1, sub: Sub::Sub(1), subs: 3, state: st(Access::Storage, Stages::COMPUTE) }]).barriers;
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].sub, Sub::Sub(1));
        let b = t.record(&[whole(Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1, "only mip 1 changed");
        assert_eq!(b[0].sub, Sub::Sub(1));
        // New stages for the whole texture, per mip: only mip 1 (written in this list) widens,
        // the others change state only.
        let w = t.record(&[whole(Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        assert_eq!(w.len(), 3);
        for b in &w {
            assert!(!b.hazard());
            assert_eq!(widens(b.before, b.after), b.sub == Sub::Sub(1), "{:?}", b.sub);
        }
        assert!(t.record(&[whole(Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
    }

    #[test]
    fn a_fresh_resource_needs_only_a_transition() {
        let dev = DeviceState::new();
        let mut l = ListTracker::new();
        l.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        let r = dev.fixups(&l);
        assert!(!r.full);
        assert_eq!(r.barriers.len(), 1);
        assert!(!r.barriers[0].hazard() && r.barriers[0].is_transition());
    }

    #[test]
    fn a_committed_list_needs_no_transition_to_itself() {
        // Reusable lists (spec 2026-12-02-reusable-command-lists §4.2): a list whose first and
        // last uses of each resource agree, submitted again, gets hazard barriers only.
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        t.record(&[u(1, Access::Storage, Stages::COMPUTE), u(2, Access::ShaderRead, Stages::COMPUTE)]);
        t.record(&[u(3, Access::CopySrc, Stages::TRANSFER), u(4, Access::CopyDst, Stages::TRANSFER)]);
        let mut dev = DeviceState::new();
        assert!(dev.fixups(&t).barriers.iter().any(|b| b.is_transition()), "new resources transition");
        dev.commit(&t, false);
        let r = dev.fixups(&t);
        assert!(r.barriers.iter().all(|b| !b.is_transition()), "{:?}", r.barriers);
        // The writes still wait for the previous submission's.
        assert!(r.barriers.iter().any(|b| b.key == 1 && b.hazard()), "{:?}", r.barriers);
        assert!(r.barriers.iter().any(|b| b.key == 4 && b.hazard()), "{:?}", r.barriers);
    }

    #[test]
    fn fixups_compare_first_use_with_the_last_list() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&b);
        assert!(!r.full);
        assert_eq!(r.barriers.len(), 1);
        assert!(r.barriers[0].hazard());
        assert_eq!(r.barriers[0].before.access, Access::Storage);
    }

    #[test]
    fn a_dirty_resource_is_a_hazard_that_keeps_its_access() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
        dev.mark_dirty(1);
        let mut b = ListTracker::new();
        b.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&b);
        assert_eq!(r.barriers.len(), 1);
        assert!(r.barriers[0].hazard());
        assert_eq!(r.barriers[0].before.access, Access::ShaderRead, "D3D12 needs the real state");
    }

    #[test]
    fn heap_operations_fence_both_sides() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        t.full_barrier();
        t.mark_unknown_after();
        let r = t.record(&[u(2, Access::ShaderRead, Stages::COMPUTE)]);
        assert!(r.full, "a key first seen after a heap operation needs a full barrier");
        let r = t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(r.barriers.len(), 1);
        assert!(r.barriers[0].hazard());
        assert_eq!(r.barriers[0].before.access, Access::Storage);
    }

    #[test]
    fn a_list_ending_dirty_makes_the_next_one_start_with_a_full_barrier() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        a.mark_unknown_after();
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[u(2, Access::ShaderRead, Stages::COMPUTE)]);
        assert!(dev.fixups(&b).full);
        dev.commit(&b, true);
        let mut c = ListTracker::new();
        c.record(&[u(3, Access::ShaderRead, Stages::COMPUTE)]);
        assert!(!dev.fixups(&c).full, "the full barrier of list b covered everything");
    }

    #[test]
    fn barrier_on_makes_the_next_use_a_hazard() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        t.barrier_on(&[1]);
        let b = t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(b[0].hazard());
    }

    fn mip(m: u32, access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Sub(m), subs: 3, state: st(access, stages) }
    }

    fn whole3(access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Whole, subs: 3, state: st(access, stages) }
    }

    #[test]
    fn mip_first_use_keeps_device_state_of_other_mips() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[mip(0, Access::Storage, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[mip(1, Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&c);
        assert!(
            r.barriers
                .iter()
                .any(|b| b.sub == Sub::Sub(0) && b.hazard() && b.before.access == Access::Storage),
            "mip 0 still holds list A's write"
        );
    }

    #[test]
    fn whole_after_first_mip_use_defers_untouched_mips_to_fixups() {
        let mut t = ListTracker::new();
        let r = t.record(&[mip(1, Access::Storage, Stages::COMPUTE)]);
        assert!(r.barriers.is_empty());
        let r = t.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(r.barriers.len(), 1);
        assert_eq!(r.barriers[0].sub, Sub::Sub(1));
        let subs: Vec<Sub> = DeviceState::new().fixups(&t).barriers.iter().map(|b| b.sub).collect();
        assert!(subs.contains(&Sub::Sub(0)) && subs.contains(&Sub::Sub(2)));
    }

    #[test]
    fn barrier_on_after_last_use_carries_to_next_list() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        a.barrier_on(&[1]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&b);
        assert_eq!(r.barriers.len(), 1);
        assert!(r.barriers[0].hazard());
    }

    #[test]
    fn forced_key_before_first_use() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.barrier_on(&[1]);
        b.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&b);
        assert_eq!(r.barriers.len(), 1);
        assert!(r.barriers[0].hazard());
    }

    /// The submit-time barriers (sub, hazard) of a list recording `next` on `dev`, in mip order.
    fn hazard_by_sub(dev: &DeviceState, next: &[Use]) -> Vec<(Sub, bool)> {
        let mut l = ListTracker::new();
        l.record(next);
        let mut v: Vec<(Sub, bool)> = dev.fixups(&l).barriers.iter().map(|b| (b.sub, b.hazard())).collect();
        v.sort_by_key(|(s, _)| match s {
            Sub::Whole => 0,
            Sub::Sub(i) => i + 1,
        });
        v
    }

    fn read_everything(dev: &mut DeviceState) {
        let mut a = ListTracker::new();
        a.record(&[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
    }

    #[test]
    fn barrier_on_a_split_key_dirties_its_unused_mips_on_the_device() {
        // pending: the list used mip 0 only when barrier_on named the key.
        let mut dev = DeviceState::new();
        read_everything(&mut dev);
        let mut b = ListTracker::new();
        b.record(&[mip(0, Access::ShaderRead, Stages::COMPUTE)]);
        b.barrier_on(&[1]);
        assert!(b.pending.contains(&(1, 1)) && b.pending.contains(&(1, 2)));
        dev.commit(&b, false);
        let h = hazard_by_sub(&dev, &[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(h, vec![(Sub::Sub(0), true), (Sub::Sub(1), true), (Sub::Sub(2), true)]);
    }

    #[test]
    fn a_forced_key_used_through_one_mip_dirties_the_other_mips_on_the_device() {
        let mut dev = DeviceState::new();
        read_everything(&mut dev);
        let mut b = ListTracker::new();
        b.barrier_on(&[1]);
        b.record(&[mip(0, Access::ShaderRead, Stages::COMPUTE)]);
        // The forced first use is a hazard at submit.
        assert!(dev.fixups(&b).barriers.iter().all(|x| x.sub == Sub::Sub(0) && x.hazard()));
        dev.commit(&b, false);
        // Mip 0 was waited for in list b; mips 1 and 2 were not, and stay dirty.
        let h = hazard_by_sub(&dev, &[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(h, vec![(Sub::Sub(1), true), (Sub::Sub(2), true)]);
    }

    #[test]
    fn a_forced_key_the_list_never_uses_stays_dirty_on_the_device() {
        let mut dev = DeviceState::new();
        read_everything(&mut dev);
        let mut b = ListTracker::new();
        b.barrier_on(&[1]);
        b.record(&[u(2, Access::Storage, Stages::COMPUTE)]);
        dev.commit(&b, false);
        let h = hazard_by_sub(&dev, &[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(h, vec![(Sub::Whole, true)]);
    }

    #[test]
    fn barrier_on_and_unknown_accesses_count_as_writes_of_every_mip() {
        // A split key named by barrier_on: its later read does not continue the device's state.
        let mut b = ListTracker::new();
        b.record(&[mip(0, Access::ShaderRead, Stages::COMPUTE), mip(1, Access::ShaderRead, Stages::COMPUTE)]);
        b.barrier_on(&[1]);
        assert!(b.written.contains(&(1, Sub::Whole)));
        // Unknown accesses after a split key: written too, and the device is dirty after.
        let mut dev = DeviceState::new();
        let mut c = ListTracker::new();
        c.record(&[mip(2, Access::Storage, Stages::COMPUTE)]);
        c.mark_unknown_after();
        assert!(c.written.contains(&(1, Sub::Whole)));
        dev.commit(&c, false);
        let h = hazard_by_sub(&dev, &[whole3(Access::ShaderRead, Stages::COMPUTE)]);
        assert!(h.iter().all(|(_, hazard)| *hazard) && h.len() == 3, "{h:?}");
    }

    /// 2 mips × 3 slices × 2 planes.
    const SUBS: u32 = 12;

    fn at(mip: u32, slice: u32, plane: u32) -> u32 {
        subresource(mip, slice, plane, 2, 3)
    }

    fn sub(i: u32, access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Sub(i), subs: SUBS, state: st(access, stages) }
    }

    fn whole12(access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Whole, subs: SUBS, state: st(access, stages) }
    }

    #[test]
    fn subresource_index_is_d3d12s() {
        assert_eq!(subresource(1, 2, 1, 2, 3), 11);
        assert_eq!(split(11, 2, 3), (1, 2, 1));
        for i in 0..SUBS {
            let (m, s, p) = split(i, 2, 3);
            assert_eq!(subresource(m, s, p, 2, 3), i);
        }
    }

    #[test]
    fn writes_to_different_slices_need_no_barrier() {
        let mut t = ListTracker::new();
        assert!(t.record(&[sub(at(0, 1, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        assert!(t.record(&[sub(at(0, 2, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        let again = t.record(&[sub(at(0, 1, 0), Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(again.len(), 1);
        assert!(again[0].hazard() && again[0].sub == Sub::Sub(at(0, 1, 0)));
    }

    #[test]
    fn a_plane_first_use_keeps_the_device_state_of_the_other_plane() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[sub(at(0, 0, 1), Access::Storage, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[sub(at(0, 0, 0), Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&c);
        assert!(
            r.barriers.iter().any(|b| b.sub == Sub::Sub(at(0, 0, 1)) && b.hazard() && b.before.access == Access::Storage),
            "plane 1 still holds list A's write"
        );
    }

    #[test]
    fn whole_after_a_slice_use_defers_the_untouched_subresources_to_fixups() {
        let mut t = ListTracker::new();
        assert!(t.record(&[sub(at(1, 2, 0), Access::Storage, Stages::COMPUTE)]).barriers.is_empty());
        let r = t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        assert_eq!(r.barriers.len(), 1);
        assert_eq!(r.barriers[0].sub, Sub::Sub(at(1, 2, 0)));
        let subs: Vec<Sub> = DeviceState::new().fixups(&t).barriers.iter().map(|b| b.sub).collect();
        assert!(subs.contains(&Sub::Sub(at(0, 0, 0))) && subs.contains(&Sub::Sub(at(1, 2, 1))));
    }

    #[test]
    fn a_slice_use_splits_and_a_whole_use_merges() {
        let mut t = ListTracker::new();
        t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[sub(at(0, 2, 1), Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].sub, Sub::Sub(at(0, 2, 1)));
        let b = t.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1, "only that subresource changed");
        assert_eq!(b[0].sub, Sub::Sub(at(0, 2, 1)));
        let w = t.record(&[whole12(Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        assert_eq!(w.len(), SUBS as usize);
        assert!(t.record(&[whole12(Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
    }

    #[test]
    fn barrier_on_a_split_key_dirties_its_unused_slices_on_the_device() {
        let mut dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        dev.commit(&a, false);
        let mut b = ListTracker::new();
        b.record(&[sub(at(0, 1, 0), Access::ShaderRead, Stages::COMPUTE)]);
        b.barrier_on(&[1]);
        assert!(b.pending.contains(&(1, at(0, 0, 0))) && b.pending.contains(&(1, at(1, 2, 1))));
        assert!(!b.pending.contains(&(1, at(0, 1, 0))));
        dev.commit(&b, false);
        let mut c = ListTracker::new();
        c.record(&[whole12(Access::ShaderRead, Stages::COMPUTE)]);
        let r = dev.fixups(&c);
        assert_eq!(r.barriers.len(), SUBS as usize);
        assert!(r.barriers.iter().all(|x| x.hazard()));
    }

    #[test]
    fn copies_touch_one_subresource() {
        let mut t = ListTracker::new();
        let copy_into = |m| Use { key: 7, sub: Sub::Sub(subresource(m, 0, 0, 2, 1)), subs: 2, state: st(Access::CopyDst, Stages::TRANSFER) };
        assert!(t.record(&[Use { key: 7, sub: Sub::Sub(0), subs: 2, state: st(Access::Storage, Stages::COMPUTE) }]).barriers.is_empty());
        assert!(t.record(&[copy_into(1)]).barriers.is_empty(), "mip 1 is untouched by the write of mip 0");
        assert_eq!(t.record(&[copy_into(1)]).barriers.len(), 1, "a copy after a copy of mip 1");
    }

    #[test]
    fn leading_full_only_before_the_first_operation() {
        let dev = DeviceState::new();
        let mut a = ListTracker::new();
        a.full_barrier();
        assert!(dev.fixups(&a).full);
        let mut b = ListTracker::new();
        b.record(&[u(1, Access::Storage, Stages::COMPUTE)]);
        b.full_barrier();
        assert!(!b.leading_full);
        assert!(!dev.fixups(&b).full);
    }
}
