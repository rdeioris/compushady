#![allow(dead_code)] // Command lists (a later task) use this module; it is unused until then.

//! Automatic barriers for command lists (spec §6): what each recorded operation touches, the
//! barriers between conflicting operations, and the device-wide state lists start from.

use std::collections::{HashMap, HashSet};

pub(crate) type ResourceKey = usize;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Sub {
    Whole,
    Mip(u32),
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
    pub const HOST: Stages = Stages(64);
    pub const ALL: Stages = Stages(127);
    pub fn union(self, o: Stages) -> Stages {
        Stages(self.0 | o.0)
    }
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
    ColorTarget,
    DepthTarget,
    AccelWrite,
    /// A new resource (D3D12 COMMON, Vulkan GENERAL), or one the present path settled.
    Common,
}

impl Access {
    pub fn writes(self) -> bool {
        matches!(self, Access::Storage | Access::CopyDst | Access::ColorTarget | Access::DepthTarget | Access::AccelWrite)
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
    pub fn hazard(&self) -> bool {
        hazard(self.before, self.after)
    }
    /// Two unordered-access writes in a row (D3D12 UAV barrier).
    pub fn is_uav(&self) -> bool {
        self.before.access == Access::Storage && self.after.access == Access::Storage
    }
    /// The resource changes state (layout on Vulkan, resource state on D3D12).
    pub fn is_transition(&self) -> bool {
        self.before.access != self.after.access
    }
}

pub(crate) struct Use {
    pub key: ResourceKey,
    pub sub: Sub,
    /// Mip count of the resource (1 for buffers).
    pub mips: u32,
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
    Mips(Vec<State>),
}

impl Entry {
    fn dirty(&mut self) {
        match self {
            Entry::Whole(s) => *s = s.dirtied(),
            Entry::Mips(v) => v.iter_mut().for_each(|s| *s = s.dirtied()),
        }
    }
    fn clean(&mut self) {
        match self {
            Entry::Whole(s) => s.dirty = false,
            Entry::Mips(v) => v.iter_mut().for_each(|s| s.dirty = false),
        }
    }
}

/// `next` after `prev`: the new state and the barrier between them, if one is needed.
fn step(key: ResourceKey, sub: Sub, prev: State, next: State) -> (State, Option<Barrier>) {
    if !prev.dirty && prev.access != Access::Common && !prev.access.writes() && !next.access.writes() {
        // Reads since the last write accumulate their stages, so the next write waits for all
        // of them, and a write still pending in this list stays pending. A barrier only when
        // something changed: a widening while a write is pending, a state change otherwise.
        let merged = State { access: next.access, stages: prev.stages.union(next.stages), dirty: false, unflushed: prev.unflushed };
        let barrier = (merged != prev).then_some(Barrier { key, sub, before: prev, after: merged });
        return (merged, barrier);
    }
    // A read after a write (or after unknown accesses) sees it only where this barrier makes
    // it visible.
    let after = State { unflushed: !next.access.writes() && (prev.dirty || prev.access.writes()), ..next };
    (after, Some(Barrier { key, sub, before: prev, after }))
}

/// The whole-resource state after per-mip steps: the stages and pending writes of every mip.
fn whole_of(next: State, stages: Stages, unflushed: bool) -> State {
    State { stages, unflushed: unflushed && !next.access.writes(), ..next }
}

fn apply(entry: &mut Entry, u: &Use, out: &mut Vec<Barrier>) {
    match (u.sub, &mut *entry) {
        (Sub::Whole, Entry::Whole(s)) => {
            let (n, b) = step(u.key, Sub::Whole, *s, u.state);
            *s = n;
            out.extend(b);
        }
        (Sub::Whole, Entry::Mips(v)) => {
            let mut stages = u.state.stages;
            let mut unflushed = false;
            for (m, s) in v.iter().enumerate() {
                let (n, b) = step(u.key, Sub::Mip(m as u32), *s, u.state);
                stages = stages.union(n.stages);
                unflushed |= n.unflushed;
                out.extend(b);
            }
            *entry = Entry::Whole(whole_of(u.state, stages, unflushed));
        }
        (Sub::Mip(m), Entry::Whole(s)) => {
            let mut v = vec![*s; u.mips.max(1) as usize];
            debug_assert!((m as usize) < v.len());
            let (n, b) = step(u.key, Sub::Mip(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
            *entry = Entry::Mips(v);
        }
        (Sub::Mip(m), Entry::Mips(v)) => {
            debug_assert!((m as usize) < v.len());
            let (n, b) = step(u.key, Sub::Mip(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
        }
    }
}

/// One key as this list has used it. A mip the list has not touched yet is `None`: its
/// state is the device's, and its first use is compared with the device at submit.
enum LEntry {
    Whole(State),
    Mips(Vec<Option<State>>),
}

/// A first use inside a list: (key, sub, mips, state) as `fixups` compares it with the device.
type FirstUse = (ResourceKey, Sub, u32, State);

fn list_apply(u: &Use, entry: &mut LEntry, first: &mut Vec<FirstUse>, unknown: bool, out: &mut Recorded) {
    let mips = u.mips.max(1) as usize;
    if let LEntry::Whole(s) = *entry {
        match u.sub {
            Sub::Whole => {
                let (n, b) = step(u.key, Sub::Whole, s, u.state);
                *entry = LEntry::Whole(n);
                out.barriers.extend(b);
                return;
            }
            Sub::Mip(_) => *entry = LEntry::Mips(vec![Some(s); mips]),
        }
    }
    let v = match &mut *entry {
        LEntry::Mips(v) => v,
        LEntry::Whole(_) => unreachable!("split above"),
    };
    match u.sub {
        Sub::Whole => {
            let mut stages = u.state.stages;
            let mut unflushed = false;
            for (i, slot) in v.iter_mut().enumerate() {
                match *slot {
                    None => {
                        first.push((u.key, Sub::Mip(i as u32), u.mips, u.state));
                        out.full |= unknown;
                    }
                    Some(s) => {
                        let (n, b) = step(u.key, Sub::Mip(i as u32), s, u.state);
                        stages = stages.union(n.stages);
                        unflushed |= n.unflushed;
                        out.barriers.extend(b);
                    }
                }
            }
            *entry = LEntry::Whole(whole_of(u.state, stages, unflushed));
        }
        Sub::Mip(m) => {
            let i = m as usize;
            debug_assert!(i < v.len());
            match v[i] {
                None => {
                    first.push((u.key, u.sub, u.mips, u.state));
                    out.full |= unknown;
                    v[i] = Some(u.state);
                }
                Some(s) => {
                    let (n, b) = step(u.key, u.sub, s, u.state);
                    v[i] = Some(n);
                    out.barriers.extend(b);
                }
            }
        }
    }
}

/// The accesses of one command list, in recording order.
pub(crate) struct ListTracker {
    /// First use of each key or mip (compared with the device state at submit).
    first: Vec<FirstUse>,
    last: HashMap<ResourceKey, LEntry>,
    /// Keys passed to `barrier_on` before the list used them: dirty at submit.
    forced: HashSet<ResourceKey>,
    /// Mips passed to `barrier_on` while the list had not used them yet: dirty at submit.
    pending: HashSet<(ResourceKey, u32)>,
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
            last: HashMap::new(),
            forced: HashSet::new(),
            pending: HashSet::new(),
            unknown: false,
            leading_full: false,
            ops: 0,
        }
    }

    pub fn record(&mut self, uses: &[Use]) -> Recorded {
        self.ops += 1;
        let mut out = Recorded { barriers: Vec::new(), full: false };
        for u in uses {
            match self.last.get_mut(&u.key) {
                Some(entry) => list_apply(u, entry, &mut self.first, self.unknown, &mut out),
                None => {
                    self.first.push((u.key, u.sub, u.mips, u.state));
                    out.full |= self.unknown;
                    let entry = match u.sub {
                        Sub::Whole => LEntry::Whole(u.state),
                        Sub::Mip(m) => {
                            let mut v = vec![None; u.mips.max(1) as usize];
                            debug_assert!((m as usize) < v.len());
                            v[m as usize] = Some(u.state);
                            LEntry::Mips(v)
                        }
                    };
                    self.last.insert(u.key, entry);
                }
            }
        }
        out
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
        for e in self.last.values_mut() {
            match e {
                LEntry::Whole(s) => *s = s.dirtied(),
                LEntry::Mips(v) => v.iter_mut().flatten().for_each(|s| *s = s.dirtied()),
            }
        }
    }

    pub fn barrier_on(&mut self, keys: &[ResourceKey]) {
        for k in keys {
            match self.last.get_mut(k) {
                None => {
                    self.forced.insert(*k);
                }
                Some(LEntry::Whole(s)) => *s = s.dirtied(),
                Some(LEntry::Mips(v)) => {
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
    states: HashMap<ResourceKey, Entry>,
    /// Resources this map has never seen count as dirty (a list ended after a heap operation).
    fresh_dirty: bool,
}

impl DeviceState {
    pub fn new() -> Self {
        Self { states: HashMap::new(), fresh_dirty: false }
    }

    pub fn fixups(&self, list: &ListTracker) -> Recorded {
        let mut out = Recorded { barriers: Vec::new(), full: list.leading_full };
        for (key, sub, mips, state) in &list.first {
            let mut entry = match self.states.get(key) {
                Some(e) => e.clone(),
                None => {
                    out.full |= self.fresh_dirty;
                    Entry::Whole(State::COMMON)
                }
            };
            let pending = matches!(sub, Sub::Mip(m) if list.pending.contains(&(*key, *m)));
            if list.forced.contains(key) || pending {
                entry.dirty();
            }
            apply(&mut entry, &Use { key: *key, sub: *sub, mips: *mips, state: *state }, &mut out.barriers);
        }
        out
    }

    /// The device entry for `key`, split into `mips` per-mip states if it was whole.
    fn mips_of(&mut self, key: ResourceKey, mips: usize) -> &mut Vec<State> {
        let entry = self.states.entry(key).or_insert(Entry::Whole(State::COMMON));
        if let Entry::Whole(s) = *entry {
            *entry = Entry::Mips(vec![s; mips]);
        }
        match entry {
            Entry::Mips(v) => v,
            Entry::Whole(_) => unreachable!("split above"),
        }
    }

    pub fn commit(&mut self, list: &ListTracker, submitted_with_full: bool) {
        if submitted_with_full {
            self.states.values_mut().for_each(Entry::clean);
            self.fresh_dirty = false;
        }
        // The list ended with a host barrier: its writes are visible everywhere.
        let flushed = |s: &State| State { unflushed: false, ..*s };
        for (key, entry) in &list.last {
            match entry {
                LEntry::Whole(s) => {
                    self.states.insert(*key, Entry::Whole(flushed(s)));
                }
                LEntry::Mips(v) if v.iter().all(Option::is_some) => {
                    self.states.insert(*key, Entry::Mips(v.iter().flatten().map(flushed).collect()));
                }
                LEntry::Mips(v) => {
                    // Mips the list never touched keep the device's state.
                    let dev = self.mips_of(*key, v.len());
                    for (i, slot) in v.iter().enumerate() {
                        if let Some(s) = slot {
                            dev[i] = flushed(s);
                        }
                    }
                }
            }
        }
        // barrier_on named a mip the list never used: the device's copy stays dirty.
        for (key, i) in &list.pending {
            if let Some(LEntry::Mips(v)) = list.last.get(key) {
                if v[*i as usize].is_none() {
                    let dev = self.mips_of(*key, v.len());
                    dev[*i as usize] = dev[*i as usize].dirtied();
                }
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
        Use { key, sub: Sub::Whole, mips: 1, state: st(access, stages) }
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
        let whole = |a, s| Use { key: 1, sub: Sub::Whole, mips: 3, state: st(a, s) };
        let mut t = ListTracker::new();
        t.record(&[whole(Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[Use { key: 1, sub: Sub::Mip(1), mips: 3, state: st(Access::Storage, Stages::COMPUTE) }]).barriers;
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].sub, Sub::Mip(1));
        let b = t.record(&[whole(Access::ShaderRead, Stages::COMPUTE)]).barriers;
        assert_eq!(b.len(), 1, "only mip 1 changed");
        assert_eq!(b[0].sub, Sub::Mip(1));
        // New stages for the whole texture: mip 1 was written in this list, so a widening.
        let w = t.record(&[whole(Access::ShaderRead, Stages::GRAPHICS)]).barriers;
        assert!(w.len() == 1 && !w[0].hazard() && w[0].sub == Sub::Whole && widens(w[0].before, w[0].after));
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
        Use { key: 1, sub: Sub::Mip(m), mips: 3, state: st(access, stages) }
    }

    fn whole3(access: Access, stages: Stages) -> Use {
        Use { key: 1, sub: Sub::Whole, mips: 3, state: st(access, stages) }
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
                .any(|b| b.sub == Sub::Mip(0) && b.hazard() && b.before.access == Access::Storage),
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
        assert_eq!(r.barriers[0].sub, Sub::Mip(1));
        let subs: Vec<Sub> = DeviceState::new().fixups(&t).barriers.iter().map(|b| b.sub).collect();
        assert!(subs.contains(&Sub::Mip(0)) && subs.contains(&Sub::Mip(2)));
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
