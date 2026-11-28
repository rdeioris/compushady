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
}

impl State {
    pub const COMMON: State = State { access: Access::Common, stages: Stages(0), dirty: false };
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

impl Barrier {
    /// The second use must wait for the first (memory and execution dependency).
    pub fn hazard(&self) -> bool {
        self.before.dirty || (self.before.access != Access::Common && (self.before.access.writes() || self.after.access.writes()))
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
    if !prev.dirty && prev.access == next.access && !next.access.writes() {
        return (State { stages: prev.stages.union(next.stages), ..prev }, None);
    }
    (next, Some(Barrier { key, sub, before: prev, after: next }))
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
            for (m, s) in v.iter().enumerate() {
                let (n, b) = step(u.key, Sub::Mip(m as u32), *s, u.state);
                stages = stages.union(n.stages);
                out.extend(b);
            }
            *entry = Entry::Whole(State { stages, ..u.state });
        }
        (Sub::Mip(m), Entry::Whole(s)) => {
            let mut v = vec![*s; u.mips.max(1) as usize];
            let (n, b) = step(u.key, Sub::Mip(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
            *entry = Entry::Mips(v);
        }
        (Sub::Mip(m), Entry::Mips(v)) => {
            let (n, b) = step(u.key, Sub::Mip(m), v[m as usize], u.state);
            v[m as usize] = n;
            out.extend(b);
        }
    }
}

fn fresh(u: &Use) -> Entry {
    match u.sub {
        Sub::Whole => Entry::Whole(u.state),
        Sub::Mip(m) => {
            let mut v = vec![State::COMMON; u.mips.max(1) as usize];
            v[m as usize] = u.state;
            Entry::Mips(v)
        }
    }
}

/// The accesses of one command list, in recording order.
pub(crate) struct ListTracker {
    /// First use of each key (compared with the device state at submit).
    first: Vec<(ResourceKey, Sub, u32, State)>,
    last: HashMap<ResourceKey, Entry>,
    /// Keys passed to `barrier_on` before their first use: dirty at submit.
    forced: HashSet<ResourceKey>,
    /// `mark_unknown_after` was called: keys first seen from now on need a full barrier.
    unknown: bool,
    /// A full barrier before the first operation.
    pub leading_full: bool,
    ops: u64,
}

impl ListTracker {
    pub fn new() -> Self {
        Self { first: Vec::new(), last: HashMap::new(), forced: HashSet::new(), unknown: false, leading_full: false, ops: 0 }
    }

    pub fn record(&mut self, uses: &[Use]) -> Recorded {
        self.ops += 1;
        let mut out = Recorded { barriers: Vec::new(), full: false };
        for u in uses {
            match self.last.get_mut(&u.key) {
                Some(entry) => apply(entry, u, &mut out.barriers),
                None => {
                    out.full |= self.unknown;
                    self.first.push((u.key, u.sub, u.mips, u.state));
                    self.last.insert(u.key, fresh(u));
                }
            }
        }
        out
    }

    pub fn full_barrier(&mut self) {
        if self.ops == 0 {
            self.leading_full = true;
        }
    }

    pub fn mark_unknown_after(&mut self) {
        self.unknown = true;
        self.last.values_mut().for_each(Entry::dirty);
    }

    pub fn barrier_on(&mut self, keys: &[ResourceKey]) {
        for k in keys {
            match self.last.get_mut(k) {
                Some(e) => e.dirty(),
                None => {
                    self.forced.insert(*k);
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
            if list.forced.contains(key) {
                entry.dirty();
            }
            apply(&mut entry, &Use { key: *key, sub: *sub, mips: *mips, state: *state }, &mut out.barriers);
        }
        out
    }

    pub fn commit(&mut self, list: &ListTracker, submitted_with_full: bool) {
        if submitted_with_full {
            self.states.values_mut().for_each(Entry::clean);
            self.fresh_dirty = false;
        }
        for (k, e) in &list.last {
            let mut e = e.clone();
            if !list.unknown {
                e.clean();
            }
            self.states.insert(*k, e);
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
        State { access, stages, dirty: false }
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
        assert!(t.record(&[u(1, Access::ShaderRead, Stages::GRAPHICS)]).barriers.is_empty());
        let b = t.record(&[u(1, Access::Storage, Stages::COMPUTE)]).barriers;
        assert_eq!(b[0].before.stages, Stages::COMPUTE.union(Stages::GRAPHICS));
    }

    #[test]
    fn reads_of_different_kinds_are_a_transition_only() {
        let mut t = ListTracker::new();
        t.record(&[u(1, Access::ShaderRead, Stages::COMPUTE)]);
        let b = t.record(&[u(1, Access::CopySrc, Stages::TRANSFER)]).barriers;
        assert_eq!(b.len(), 1);
        assert!(!b[0].hazard() && b[0].is_transition());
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
}
