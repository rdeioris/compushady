# Command Lists Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `CommandList` with automatic barriers to compushady, rebuild every one-shot GPU call on it, rename the C API prefix to `compushady_`, and expose command lists in C, Python and JS.

**Architecture:** A backend-independent tracker in the core crate (`src/tracker.rs`) turns each recorded operation's accesses into barrier batches. Each backend implements one `CommandListImpl` that records into a single native command buffer and emits those batches. Pipelines keep a core-side binding table, and backends keep copy-on-write binding versions, so a recorded command keeps the bindings it was recorded with. One-shot calls create a one-operation list and submit it.

**Tech Stack:** Rust 2024 (workspace `rust-version`), ash (Vulkan), windows-rs (D3D12), objc2-metal (Metal), wgpu, ctypes (Python), wasm-bindgen (JS).

**Spec:** `docs/superpowers/specs/2026-11-28-command-lists-design.md`. Read it first; this plan argues from it.

## Global Constraints

- Work in the worktree `C:\Users\rober\compushady-cmdlist`, branch `command-lists`. Never touch `C:\Users\rober\compushady` (`main`), which has the user's untracked files.
- Commit by path: `git commit -m "<short message>" -- <paths>`. Never a bare `git commit`, `git add -A` or `git stash`. Short, human commit messages with no trailers. Never run `cargo fmt` (it reformats whole files); keep the surrounding style by hand. Ask before pushing.
- Windows builds: one cargo job at a time, `-j 8`, `CARGO_TARGET_DIR=R:/cs-cmdlist-target`.
- Before any local GPU run, take the GPU slot lock atomically: `set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock` (fails if held; wait and retry). Remove it when the run ends: `rm -f R:/gpu-slot.lock`.
- Test on Windows (D3D12, Vulkan, wgpu), Linux (`ssh 192.168.173.111`, Vulkan and wgpu; sources under `/var/tmp/roberto-br/compushady-cmdlist`) and Mac (`ssh roberta@192.168.173.5`, Metal, Vulkan through MoltenVK, wgpu). Copy sources with `git archive` (`git -c core.autocrlf=false archive HEAD | ssh … tar -x -C …`), then `find . -exec touch {} +` on the far side so cargo doesn't reuse stale objects.
- RADV: no ray query inside a loop that `continue`s (relevant to new test shaders).
- No new dependencies.
- Rust tests run per backend with `COMPUSHADY_TEST_BACKEND=vulkan|d3d12|metal|wgpu`. Python tests run from `test/` with `COMPUSHADY_BACKEND=…` (see `run_tests.bat`, `run_tests_mac.sh`).
- The existing Rust (`crates/compushady/tests`) and Python (`test/`) suites must keep passing unchanged on every backend (spec §9).

---

## File structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/tracker.rs` (new) | Access kinds, per-resource state, hazard rules, barrier batches, first and last accesses, the device-wide state used at submit. Pure Rust, unit-tested without a GPU. |
| `crates/compushady/src/bindings.rs` (new) | `BindingTable`: the core-side record of what each pipeline slot holds, and its snapshot at record time. |
| `crates/compushady/src/command_list.rs` (new) | Public `CommandList`, `Device::create_command_list`, `Device::submit`, `Device::submit_async`; argument validation; drives the tracker and the backend. |
| `crates/compushady/src/backend/mod.rs` | New `CommandListImpl` trait and `RecordedBindings`. The `*_submit` and one-shot methods leave `ComputeImpl`, `RasterizerImpl`, `RayTracerImpl` and `ResourceImpl`; `snapshot()` is added. |
| `crates/compushady/src/lib.rs`, `rasterizer.rs`, `raytracer.rs` | One-shot calls rebuilt on `CommandList`; pipelines and resources hold the `Device`; `keep_alive` becomes a `BindingTable`. |
| `crates/compushady/src/backend/vulkan/command_list.rs` (new) + `compute.rs`, `resource.rs`, `raytracing.rs`, `mod.rs` | Vulkan recording; versioned descriptor sets. |
| `crates/compushady/src/backend/d3d12/command_list.rs` (new) + `compute.rs`, `resource.rs`, `raytracing.rs`, `mod.rs` | D3D12 recording; tracked resource states; versioned descriptor heaps. |
| `crates/compushady/src/backend/metal/command_list.rs` (new) + `compute.rs`, `rasterizer.rs`, `resource.rs`, `raytracing.rs`, `mod.rs` | Metal recording; encoder runs; fences for heap-placed resources. |
| `crates/compushady/src/backend/wgpu/command_list.rs` (new) + `mod.rs` | wgpu recording on one `CommandEncoder`; bind groups as versions. |
| `crates/compushady/tests/command_list.rs` (new) | Rust tests (spec §8). |
| `crates/compushady-capi/src/lib.rs` | `cs_` → `compushady_` rename; command-list functions. |
| `python/compushady/_native.py`, `python/compushady/__init__.py` | Rename; `CommandList` class. |
| `test/test_command_list.py` (new) | Python tests. |
| `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`, `js/test/` | JS `createCommandList`. |

---

### Task 1: Baseline on every platform

Establish the numbers every later task is compared with. No code changes.

**Files:** none (results go in the commit message of Task 2 and in the hand-over notes).

- [ ] **Step 1: Build and run the Rust suite on Windows, one backend at a time**

```bash
cd /c/Users/rober/compushady-cmdlist
set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock
for b in d3d12 vulkan wgpu; do COMPUSHADY_TEST_BACKEND=$b CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|panicked" ; done
rm -f R:/gpu-slot.lock
```
Expected: every `test result: ok`. Record the pass counts per backend.

- [ ] **Step 2: Build the native library and run the Python suite on Windows**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo build -j 8 --release -p compushady-capi
cp R:/cs-cmdlist-target/release/compushady_native.dll python/compushady/
set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock
cd test && for b in d3d12 vulkan wgpu; do COMPUSHADY_BACKEND=$b PYTHONPATH=../python python -m unittest 2>&1 | tail -3; done; cd ..
rm -f R:/gpu-slot.lock
```
Expected: `OK` (with skips) per backend. Record the counts. If the library loader looks elsewhere, read `python/compushady/_native.py:35-60` and put the DLL where `_load()` searches.

- [ ] **Step 3: Same on Linux and Mac**

```bash
git -c core.autocrlf=false archive HEAD | ssh 192.168.173.111 "mkdir -p /var/tmp/roberto-br/compushady-cmdlist && tar -x -C /var/tmp/roberto-br/compushady-cmdlist && cd /var/tmp/roberto-br/compushady-cmdlist && find . -exec touch {} +"
ssh 192.168.173.111 "cd /var/tmp/roberto-br/compushady-cmdlist && for b in vulkan wgpu; do COMPUSHADY_TEST_BACKEND=\$b cargo test -j 8 -p compushady 2>&1 | grep -E '^test result|FAILED'; done"
git -c core.autocrlf=false archive HEAD | ssh roberta@192.168.173.5 "mkdir -p ~/compushady-cmdlist && tar -x -C ~/compushady-cmdlist && cd ~/compushady-cmdlist && find . -exec touch {} +"
ssh roberta@192.168.173.5 "cd ~/compushady-cmdlist && for b in metal vulkan wgpu; do COMPUSHADY_TEST_BACKEND=\$b cargo test -p compushady 2>&1 | grep -E '^test result|FAILED'; done"
```
Expected: all ok. Record counts. Known pre-existing failures, if any, are written down now so later tasks are not blamed for them.

- [ ] **Step 4: Write the baseline to the notes**

Append the per-platform, per-backend counts to `C:\Users\rober\AppData\Local\Claude-Data\claude_pzs8sxrjxfjjc\side-session-notes\local_f226658e-9ad2-4529-8c1f-b8885204c943\command-lists-baseline.md`.

---

### Task 2: Rename the C API prefix to `compushady_`

Independent of everything else. Mechanical.

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs` (90 `cs_*` functions, 18 `Cs*` types)
- Modify: `python/compushady/_native.py`, `python/compushady/__init__.py` (every `_lib.cs_*` and `_sig("cs_…")`)
- Modify: any README or doc in `crates/compushady-capi/` or the root `README.md` that names `cs_` functions

**Interfaces:**
- Produces: every C symbol `cs_<name>` becomes `compushady_<name>`; every type `Cs<Name>` becomes `Compushady<Name>`. Later tasks add new functions with the `compushady_` prefix only.

- [ ] **Step 1: List every symbol and check for collisions**

```bash
cd /c/Users/rober/compushady-cmdlist
grep -o '\bcs_[a-z0-9_]*' crates/compushady-capi/src/lib.rs | sort -u > /tmp/cs_syms.txt; wc -l /tmp/cs_syms.txt
grep -o '\bCs[A-Z][A-Za-z0-9]*' crates/compushady-capi/src/lib.rs | sort -u
grep -rn '\bcompushady_[a-z]' crates/compushady-capi/src/lib.rs | head
```
Expected: about 90 function names and 18 types. The last grep must show no existing `compushady_` identifier that a renamed one would collide with. If one does (for example a helper fn), stop and rename that helper first.

- [ ] **Step 2: Rename in the C API crate**

```bash
sed -i -E 's/\bcs_([a-z0-9_]+)/compushady_\1/g; s/\bCs([A-Z][A-Za-z0-9]*)/Compushady\1/g' crates/compushady-capi/src/lib.rs
grep -n '\bcs_\|\bCs[A-Z]' crates/compushady-capi/src/lib.rs
```
Expected: the final grep prints nothing. Check that no Rust path was hit by accident (for example `use compushady as cs;` makes `cs::` paths; the regex needs a word boundary before `cs_`, so `cs::` is safe). Read the diff for anything that is not a symbol.

- [ ] **Step 3: Rename in Python**

```bash
sed -i -E 's/\bcs_([a-z0-9_]+)/compushady_\1/g' python/compushady/_native.py python/compushady/__init__.py
grep -rn '\bcs_' python/compushady/
```
Expected: no output.

- [ ] **Step 4: Rename in docs**

```bash
grep -rln '\bcs_[a-z]' --include=*.md . | grep -v target
```
Apply the same `sed` to each file listed (except this plan and the spec, which describe the rename).

- [ ] **Step 5: Build and run the Python suite (Windows, D3D12 and Vulkan)**

Run Task 1 Step 2 again.
Expected: the same counts as the baseline.

- [ ] **Step 6: Commit**

```bash
git commit -m "Rename the C API from cs_ to compushady_" -- crates/compushady-capi/src/lib.rs python/compushady/_native.py python/compushady/__init__.py <docs from step 4>
```

---

### Task 3: The tracker (pure Rust, no GPU)

**Files:**
- Create: `crates/compushady/src/tracker.rs`
- Modify: `crates/compushady/src/lib.rs` (add `mod tracker;`)

**Interfaces:**
- Produces (crate-private, used by Tasks 4–9):

```rust
pub(crate) type ResourceKey = usize;          // Arc::as_ptr of the underlying resource, as usize
pub(crate) enum Sub { Whole, Mip(u32) }
pub(crate) struct Stages(pub u8);             // COMPUTE, GRAPHICS, RAY_TRACING, TRANSFER, ACCEL_BUILD, INDIRECT, HOST, ALL; union()
pub(crate) enum Access { ShaderRead, Storage, Constant, AccelRead, Indirect, CopySrc, CopyDst, ColorTarget, DepthTarget, AccelWrite, Common }
pub(crate) struct State { pub access: Access, pub stages: Stages, pub dirty: bool }
pub(crate) struct Barrier { pub key: ResourceKey, pub sub: Sub, pub before: State, pub after: State }
impl Barrier { pub fn hazard(&self) -> bool; pub fn is_uav(&self) -> bool; pub fn is_transition(&self) -> bool }
pub(crate) struct Use { pub key: ResourceKey, pub sub: Sub, pub mips: u32, pub state: State }
pub(crate) struct Recorded { pub barriers: Vec<Barrier>, pub full: bool }
pub(crate) struct ListTracker { pub leading_full: bool, .. }
impl ListTracker {
    pub fn new() -> Self;
    pub fn record(&mut self, uses: &[Use]) -> Recorded;   // what to emit before the operation
    pub fn full_barrier(&mut self);                         // before a heap/bindless operation
    pub fn mark_unknown_after(&mut self);                   // after a heap/bindless operation
    pub fn barrier_on(&mut self, keys: &[ResourceKey]);     // CommandList::barrier: the next use of each is a hazard
}
pub(crate) struct DeviceState { .. }                        // one per Device, behind a Mutex
impl DeviceState {
    pub fn new() -> Self;
    pub fn fixups(&self, list: &ListTracker) -> Recorded;   // barriers to prepend; full = also a leading full barrier
    pub fn commit(&mut self, list: &ListTracker, submitted_with_full: bool);
    pub fn mark_dirty(&mut self, key: ResourceKey);         // bind_tiles: the resource was changed behind the tracker's back
    pub fn set_common(&mut self, key: ResourceKey);         // after the present path settles a texture to COMMON
    pub fn forget(&mut self, key: ResourceKey);             // resource dropped
}
```

The rules (spec §6):
- A `State` keeps the resource's real access even when the tracker lost sight of it. `dirty` means "something the tracker cannot see may have touched it". D3D12 needs the real access for the `before` of a transition. Vulkan needs only the memory dependency.
- `hazard()` is true when `before.dirty`, or when `before.access != Common` and either side writes. Writes are `Storage`, `CopyDst`, `ColorTarget`, `DepthTarget` and `AccelWrite`. A fresh resource (`Common`, not dirty) has no earlier work to wait for, so its first use is at most a transition.
- `is_transition()` is true when the access changes. D3D12 emits a transition for it; Vulkan emits nothing unless `hazard()`.
- `is_uav()` is true for `Storage` followed by `Storage`.
- Read after read of the same access, not dirty: no barrier; the stages merge.
- Inside a list, the first use of a key emits nothing. It is remembered and compared with the device state at submit (`fixups`), which becomes a short barrier batch submitted before the list.
- `mark_unknown_after()`: every entry recorded before it becomes dirty, keeping its access. A key first seen after it cannot be resolved inside the list (its real state is only known at submit), so `record` returns `full: true` for that operation: a full memory barrier at that point. The key is still registered as a first use, so `fixups` transitions it at the list start.
- `barrier_on(keys)`: an entry already in the list becomes dirty. A key not yet in the list is remembered as forced, and `fixups` treats its device state as dirty.
- A `Sub::Mip(m)` use on a key tracked `Whole` splits it into `mips` entries. A `Sub::Whole` use on a split key gives one barrier per mip that needs one, then merges back to `Whole`.
- `DeviceState`:
  - a key it has never seen is `Common`, not dirty;
  - `commit` with `submitted_with_full` clears every dirty flag first, since the leading full barrier covered all earlier work;
  - it then stores the list's final states;
  - if the list called `mark_unknown_after`, it marks every entry dirty and sets `fresh_dirty`, after which unseen keys count as dirty and `fixups` asks for `full`.

- [ ] **Step 1: Write the failing tests at the bottom of `tracker.rs`**

```rust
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
```

- [ ] **Step 2: Run them to see them fail**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib tracker
```
Expected: compile errors (types not defined).

- [ ] **Step 3: Implement `tracker.rs`**

```rust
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
```

- [ ] **Step 4: Run the tests until they pass**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --lib tracker
```
Expected: all 14 tracker tests pass. Fix the implementation, not the rules.

- [ ] **Step 5: Commit**

```bash
git commit -m "Add the command list barrier tracker" -- crates/compushady/src/tracker.rs crates/compushady/src/lib.rs
```

---

### Task 4: Binding tables and the backend command-list trait

Core plumbing with no behaviour change yet: pipelines record what each slot holds, and the backend trait gains the command-list surface. Backends get stub implementations that return `Error::Unsupported` so everything still builds and every existing test still passes.

**Files:**
- Create: `crates/compushady/src/bindings.rs`
- Modify: `crates/compushady/src/backend/mod.rs`
- Modify: `crates/compushady/src/lib.rs` (`Compute`), `rasterizer.rs` (`Rasterizer`), `raytracer.rs` (`RayTracer`): replace `keep_alive: Mutex<Vec<Arc<dyn ResourceImpl>>>` with `bindings: Mutex<BindingTable>`
- Modify: `crates/compushady/src/backend/{vulkan,d3d12,metal,wgpu}/mod.rs`: `create_command_list` stub

**Interfaces:**
- Produces:

```rust
// bindings.rs
pub(crate) struct BindingTable { slots: HashMap<(BindingClass, u32), Arc<dyn ResourceImpl>> }
impl BindingTable {
    pub fn new(cbv: &[Arc<dyn ResourceImpl>], srv: &[Arc<dyn ResourceImpl>], uav: &[Arc<dyn ResourceImpl>]) -> Self; // slot = list index
    pub fn set(&mut self, class: BindingClass, slot: u32, r: Arc<dyn ResourceImpl>);
    pub fn iter(&self) -> impl Iterator<Item = (BindingClass, u32, &Arc<dyn ResourceImpl>)>;
}

// backend/mod.rs
/// A frozen set of bindings of one pipeline (a descriptor set / table / argument list version).
pub type RecordedBindings = Arc<dyn Any + Send + Sync>;

pub trait ComputeImpl {   // RasterizerImpl and RayTracerImpl get the same method
    /// Freeze the current bindings: later `bind` calls copy them first (copy on write).
    fn snapshot(&self) -> RecordedBindings;
}

/// Where a texture view lives in its parent (for tracking).
pub trait ResourceImpl {
    /// `(parent, mip)` for a mip view; `None` for a whole resource.
    fn view_of(&self) -> Option<(&Arc<dyn ResourceImpl>, u32)> { None }
}

pub enum Op<'a> {
    Dispatch { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, groups: [u32; 3], push: &'a [u8] },
    DispatchIndirect { pipeline: &'a Arc<dyn ComputeImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, push: &'a [u8] },
    DispatchRays { pipeline: &'a Arc<dyn RayTracerImpl>, bindings: &'a RecordedBindings, size: [u32; 3], push: &'a [u8] },
    Draw { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &'a [u8] },
    DrawIndirect { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: Option<(&'a dyn ResourceImpl, u64)>, push: &'a [u8] },
    DispatchMesh { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, groups: [u32; 3], push: &'a [u8] },
    DispatchMeshIndirect { pipeline: &'a Arc<dyn RasterizerImpl>, bindings: &'a RecordedBindings, args: &'a dyn ResourceImpl, offset: u64, draw_count: u32, stride: u32, count: Option<(&'a dyn ResourceImpl, u64)>, push: &'a [u8] },
    Clear { pipeline: &'a Arc<dyn RasterizerImpl>, color: [f32; 4], depth: f32 },
    Copy { src: &'a dyn ResourceImpl, dst: &'a dyn ResourceImpl, copy: &'a ResolvedCopy },
    BuildTlas { tlas: &'a dyn ResourceImpl, instances: &'a [TlasInstanceImpl<'a>] },
    BuildBlas { blas: &'a dyn ResourceImpl, geometry: &'a [BlasGeometryImpl<'a>] },
    InitTexture { texture: &'a dyn ResourceImpl },
}

/// Barriers resolved to backend objects.
pub struct BarrierImpl<'a> { pub resource: &'a dyn ResourceImpl, pub sub: crate::tracker::Sub, pub before: crate::tracker::State, pub after: crate::tracker::State }

pub trait CommandListImpl: Send {
    fn barriers(&mut self, barriers: &[BarrierImpl<'_>]) -> Result<()>;
    fn full_barrier(&mut self) -> Result<()>;
    fn record(&mut self, op: Op<'_>) -> Result<()>;
    /// Prepend `fixups` (and a full barrier if `full`), end the list with the host-visibility barrier, submit.
    fn submit(self: Box<Self>, fixups: &[BarrierImpl<'_>], full: bool) -> Result<Arc<dyn FenceImpl>>;
    /// Barriers emitted so far (tests only; backends that emit none return 0).
    fn debug_barrier_count(&self) -> usize { 0 }
}

pub trait DeviceImpl {
    fn create_command_list(&self) -> Result<Box<dyn CommandListImpl>> { Err(Unsupported) }
}
```

`BuildBlas` and `InitTexture` exist so creation-time GPU work also runs through lists (spec §3.1). They are internal: `CommandList` has no public method for them.

- [ ] **Step 1: Write `bindings.rs` with a unit test**

```rust
//! What each slot of a pipeline holds (core side), so recorded commands know their accesses.

use std::collections::HashMap;
use std::sync::Arc;

use crate::backend::ResourceImpl;
use crate::types::BindingClass;

#[derive(Clone, Default)]
pub(crate) struct BindingTable {
    slots: HashMap<(BindingClass, u32), Arc<dyn ResourceImpl>>,
}

impl BindingTable {
    pub fn new(cbv: &[Arc<dyn ResourceImpl>], srv: &[Arc<dyn ResourceImpl>], uav: &[Arc<dyn ResourceImpl>]) -> Self {
        let mut t = Self::default();
        for (class, list) in [(BindingClass::Cbv, cbv), (BindingClass::Srv, srv), (BindingClass::Uav, uav)] {
            for (i, r) in list.iter().enumerate() {
                t.slots.insert((class, i as u32), r.clone());
            }
        }
        t
    }

    pub fn set(&mut self, class: BindingClass, slot: u32, r: Arc<dyn ResourceImpl>) {
        self.slots.insert((class, slot), r);
    }

    pub fn iter(&self) -> impl Iterator<Item = (BindingClass, u32, &Arc<dyn ResourceImpl>)> {
        self.slots.iter().map(|((c, s), r)| (*c, *s, r))
    }
}
```

`BindingClass` must derive `Hash` for the map key; add it in `types.rs` if it is missing. The test: create a table from one CBV and one UAV (any `Arc<dyn ResourceImpl>`; use a tiny private `struct Dummy(ResourceInfo)` implementing `ResourceImpl` with `unimplemented!()` bodies inside `#[cfg(test)]`), `set` the UAV slot to another resource, and assert `iter()` yields exactly two entries with the replaced one.

- [ ] **Step 2: Add the trait surface to `backend/mod.rs`**

Add `RecordedBindings`, `Op`, `BarrierImpl`, `CommandListImpl`, `ResourceImpl::view_of`, `snapshot()` on the three pipeline traits, and `DeviceImpl::create_command_list` with the `Unsupported` default, exactly as in Interfaces above. In each backend, add a `snapshot` that returns `Arc::new(())` for now (Tasks 6–9 replace it) so the build stays green.

- [ ] **Step 3: Replace `keep_alive` with `BindingTable` in `Compute`, `Rasterizer`, `RayTracer`**

In `lib.rs` `create_compute` (today `let mut keep = cbv; keep.extend(srv); …`):

```rust
let bindings = BindingTable::new(&cbv, &srv, &uav);
Ok(Compute { inner, push_size: desc.push_size, bindings: Mutex::new(bindings), _samplers: samplers, reflection: lists.reflection, heap: desc.heap.cloned(), device: self.clone() })
```

and in `Compute::bind`:

```rust
fn bind(&self, class: BindingClass, index: u32, r: &Resource) -> Result<()> {
    self.inner.bind(class, index, &r.inner)?;
    self.bindings.lock().unwrap().set(class, index, r.inner.clone());
    Ok(())
}
```

`keep()` now walks `self.bindings.lock().unwrap().iter()`. Do the same in `rasterizer.rs` and `raytracer.rs`. Add a `device: Device` field to `Compute`, `Rasterizer`, `RayTracer`, `Resource`, `Blas` and `Tlas`, set where they are created; one-shot calls need it in Task 5.

Note that the old `keep_alive` grew forever (every `bind` pushed). The table replaces a slot, which also fixes that leak.

- [ ] **Step 4: Build and run the whole Rust suite on Windows (all three backends)**

Run Task 1 Step 1.
Expected: the baseline counts, unchanged.

- [ ] **Step 5: Commit**

```bash
git commit -m "Track pipeline bindings per slot and add the backend command list trait" -- crates/compushady/src/bindings.rs crates/compushady/src/backend/mod.rs crates/compushady/src/lib.rs crates/compushady/src/rasterizer.rs crates/compushady/src/raytracer.rs crates/compushady/src/types.rs crates/compushady/src/backend/vulkan crates/compushady/src/backend/d3d12 crates/compushady/src/backend/metal crates/compushady/src/backend/wgpu
```

---

### Task 5: The public `CommandList` (core)

**Files:**
- Create: `crates/compushady/src/command_list.rs`
- Modify: `crates/compushady/src/lib.rs` (`mod command_list; pub use command_list::CommandList;`, `Device` gains `state: Arc<Mutex<DeviceState>>`)
- Test: `crates/compushady/tests/command_list.rs` (created here; tests are skipped on backends without `create_command_list`)

**Interfaces:**
- Consumes: Task 3 (`ListTracker`, `DeviceState`, `Use`, `Sub`, `State`, `Access`, `Stages`), Task 4 (`BindingTable`, `Op`, `CommandListImpl`, `snapshot`, `view_of`).
- Produces: the public API of spec §3, verbatim:

```rust
pub struct CommandList { .. }
impl Device {
    pub fn create_command_list(&self) -> Result<CommandList>;
    pub fn submit(&self, list: CommandList) -> Result<Fence>;
    pub fn submit_async(&self, list: CommandList) -> GpuFuture;
}
impl CommandList {
    pub fn dispatch(&mut self, c: &Compute, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn dispatch_indirect(&mut self, c: &Compute, args: &Resource, offset: u64, push: &[u8]) -> Result<()>;
    pub fn dispatch_rays(&mut self, rt: &RayTracer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn draw(&mut self, r: &Rasterizer, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()>;
    pub fn draw_indirect(&mut self, r: &Rasterizer, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()>;
    pub fn dispatch_mesh(&mut self, r: &Rasterizer, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()>;
    pub fn dispatch_mesh_indirect(&mut self, r: &Rasterizer, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()>;
    pub fn clear(&mut self, r: &Rasterizer, color: [f32; 4]) -> Result<()>;
    pub fn copy(&mut self, src: &Resource, dst: &Resource, region: &CopyRegion) -> Result<()>;
    pub fn build_tlas(&mut self, tlas: &Tlas, instances: &[TlasInstance<'_>]) -> Result<()>;
    pub fn barrier(&mut self, resources: &[&Resource]) -> Result<()>;
}
// crate-private, for one-shot calls and creation-time work:
impl CommandList {
    pub(crate) fn build_blas(&mut self, blas: &Arc<dyn ResourceImpl>, geometry: &[BlasGeometryImpl<'_>]) -> Result<()>;
    pub(crate) fn init_texture(&mut self, texture: &Arc<dyn ResourceImpl>) -> Result<()>;
}
impl CommandList {
    #[doc(hidden)] pub fn barrier_count(&self) -> usize;          // test 8 of the spec: backend debug_barrier_count()
}
```

How each method works (write it this way for every operation):
1. Validate exactly as the matching one-shot method does today (move those checks into shared helpers, `check_push`, the indirect-buffer bounds check, `crate::copy::resolve`, and so on, and call them from both places).
2. Snapshot the pipeline's bindings: `let rec = pipeline.inner.snapshot();` and clone the core `BindingTable`.
3. Build the `Use` list from the table, with the access mapping of spec §5:
   - `Cbv` → `Access::Constant`, `Srv` buffer or texture → `ShaderRead`, `Srv` that `is_acceleration_structure()` → `AccelRead`, `Uav` → `Storage`;
   - stages: compute pipeline `COMPUTE`, rasterizer `GRAPHICS`, ray tracer `RAY_TRACING`;
   - rasterizer targets → `ColorTarget` and `DepthTarget` (`GRAPHICS`): read them from a new `RasterizerImpl::targets(&self) -> (&[Arc<dyn ResourceImpl>], Option<&Arc<dyn ResourceImpl>>)` that each backend implements from the `rtv`/`dsv` it already stores;
   - indirect buffers → `Indirect` (`INDIRECT`); `copy` src → `CopySrc`, dst → `CopyDst` (`TRANSFER`); `build_tlas` → `AccelWrite` on the TLAS and `AccelRead` (`ACCEL_BUILD`) on each BLAS.
   - The key of a resource is `view_of()`'s parent pointer (`Arc::as_ptr(parent) as *const () as usize`) with `Sub::Mip(mip)`; otherwise its own pointer with `Sub::Whole`. `mips` comes from the parent's `info().mips()`.
4. If the pipeline has a heap or `bindless > 0`: call `tracker.full_barrier()` and `inner.full_barrier()` before the operation, and `tracker.mark_unknown_after()` after it.
5. `let rec = tracker.record(&uses);`. If `rec.full`, call `inner.full_barrier()?`. Resolve each `Barrier` in `rec.barriers` back to the `&dyn ResourceImpl` (keep a `HashMap<ResourceKey, Arc<dyn ResourceImpl>>` of everything the list touched), then `inner.barriers(&resolved)?` and `inner.record(op)?`.
`CommandList::barrier(resources)` is the exception: it only calls `tracker.barrier_on(&keys)`. The next use of each resource then gets a hazard barrier, from the list or from the submit fix-ups.

6. Push the pipeline `Arc`, the `RecordedBindings`, every touched resource and the samplers into `keep: Vec<Arc<dyn Any + Send + Sync>>`.

`Device::submit`: lock `self.state`, `let fix = state.fixups(&list.tracker);`, resolve `fix.barriers`, `let fence = list.inner.submit(&resolved, fix.full)?;`, then `state.commit(&list.tracker, fix.full);`, unlock, and return `Fence::new(fence, list.keep)`. Holding the lock across the backend submit is what serialises submission order against state updates. Also call `DescriptorHeap::track(&fence)` for each heap any recorded pipeline used (today `Compute::track`).

`Drop` for `Resource`: when the last core handle goes, call `device.state.lock().unwrap().forget(key)` so a later allocation at the same address does not inherit stale state. Put that in a small `Drop` on an inner guard struct, not on `Resource` itself, since `Resource` is `Clone`.

- [ ] **Step 1: Write the first failing Rust test**

Create `crates/compushady/tests/command_list.rs`:

```rust
//! Command lists with automatic barriers (spec docs/superpowers/specs/2026-11-28-command-lists-design.md §8).
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| Device::best(b).ok())
        .filter(|d| d.create_command_list().is_ok())
        .collect()
}

fn gpu_u32(device: &Device, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let staging = device.create_buffer(BufferDesc { size: bytes.len() as u64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    staging.upload(&bytes, 0).unwrap();
    let buffer = device.create_buffer(BufferDesc { size: bytes.len() as u64, stride: 4, ..Default::default() }).unwrap();
    staging.copy_to(&buffer, &CopyRegion::default()).unwrap();
    buffer
}

fn read_u32(device: &Device, buffer: &Buffer) -> Vec<u32> {
    let rb = device.create_buffer(BufferDesc { size: buffer.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    buffer.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// u0[i] = t0[i] * 2 + 1 for 64 elements.
const DOUBLE: &str = r#"
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"#;

/// u0[i] += 1 for 64 elements.
const INCREMENT: &str = r#"
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"#;

#[test]
fn read_after_write_between_dispatches() {
    for device in devices() {
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let shader = Shader::hlsl(DOUBLE, "main").unwrap();
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[&b], uav: &[&c], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&first, 1, 1, 1, &[]).unwrap();
        list.dispatch(&second, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| (i * 2 + 1) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &c), expected, "{:?}", device.backend());
    }
}
```

`Shader::hlsl` is the name used here; check `crates/compushady/src/shaders/mod.rs` for the exact constructor used by the existing tests (`grep -n "pub fn" crates/compushady/src/shaders/mod.rs`) and use that.

- [ ] **Step 2: Run it**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test command_list
```
Expected: compile error (`create_command_list` not found). After this task it compiles and passes vacuously (no backend implements lists yet, so `devices()` is empty). Task 6 makes it run for real on Vulkan.

- [ ] **Step 3: Implement `command_list.rs` and the `Device` additions as described above**

- [ ] **Step 4: Build; run the full Rust suite (baseline unchanged) and the new test (passes vacuously)**

- [ ] **Step 5: Commit**

```bash
git commit -m "Add CommandList to the core" -- crates/compushady/src/command_list.rs crates/compushady/src/lib.rs crates/compushady/src/rasterizer.rs crates/compushady/src/raytracer.rs crates/compushady/src/backend crates/compushady/tests/command_list.rs
```

---

### Task 6: Vulkan command lists, then the Vulkan one-shot calls on top

**Files:**
- Create: `crates/compushady/src/backend/vulkan/command_list.rs`
- Modify: `vulkan/mod.rs` (`Logical`: `begin_list()`, `submit_list()`; `create_command_list`), `vulkan/compute.rs` (`record_into`, versioned descriptor sets, `snapshot`, `targets`, no `wait_idle` in `bind`), `vulkan/resource.rs` (copy recording, texture init), `vulkan/raytracing.rs` (BLAS/TLAS recording)
- Modify: `crates/compushady/src/lib.rs`, `rasterizer.rs`, `raytracer.rs` (one-shot calls through lists for every backend that has them; a fallback to the old path for backends that do not yet, removed in Task 9)
- Test: `crates/compushady/tests/command_list.rs`

**Interfaces:**
- Consumes: Task 4's `CommandListImpl`, `Op`, `BarrierImpl`, `RecordedBindings`; Task 5's `CommandList`.
- Produces: `VulkanCommandList: CommandListImpl`. On `VulkanCompute`: `fn record_into(&self, d: &ash::Device, cmd: vk::CommandBuffer, set: vk::DescriptorSet, push: &[u8], f: impl FnOnce(&ash::Device, vk::CommandBuffer))`, which has the body of today's `record` (`compute.rs:948`) with `self.set` replaced by `set`.

Design:
- **Recording.** `VulkanCommandList { logical: Arc<Logical>, cmd: vk::CommandBuffer, barriers_emitted: usize }`. `Logical::begin_list()` takes a command buffer from the same free list `submit_async` uses (`mod.rs:593-618`) and begins it. `Logical::submit_list(cmd, prefix)` has the submit half of `submit_async`. It needs the prefix barriers recorded before the list's own commands, so allocate a second small command buffer for the prefix and submit both in one `vkQueueSubmit` (`command_buffers(&[prefix, cmd])`). Then append the host barrier (the one at `mod.rs:567-578`) to `cmd` before ending it.
- **Barriers.** For each `BarrierImpl` with `hazard()`, a `vk::MemoryBarrier` for buffers, or a `vk::ImageMemoryBarrier` with `old_layout == new_layout == GENERAL` (step 1 keeps `GENERAL`; spec §6) for images with a `subresource_range` of the mip from `sub`. Group them by stage pair into one `cmd_pipeline_barrier` each. The stage and access masks come from a `fn vk_stage_access(s: State) -> (vk::PipelineStageFlags, vk::AccessFlags)` table:
  - `COMPUTE` → `COMPUTE_SHADER`; `GRAPHICS` → `VERTEX_SHADER | FRAGMENT_SHADER`, plus `TASK_SHADER_EXT | MESH_SHADER_EXT` when `logical.mesh` is set; `RAY_TRACING` → `RAY_TRACING_SHADER_KHR`; `TRANSFER` → `TRANSFER`; `ACCEL_BUILD` → `ACCELERATION_STRUCTURE_BUILD_KHR`; `INDIRECT` → `DRAW_INDIRECT`;
  - `ColorTarget` → `COLOR_ATTACHMENT_OUTPUT` with `COLOR_ATTACHMENT_WRITE | READ`; `DepthTarget` → `EARLY_FRAGMENT_TESTS | LATE_FRAGMENT_TESTS` with `DEPTH_STENCIL_ATTACHMENT_*`; `Common` → `TOP_OF_PIPE` with no access. A `before` that is `dirty` → `ALL_COMMANDS` with `MEMORY_READ | MEMORY_WRITE`, whatever its access.
  - Transition-only barriers (`!hazard()`) emit nothing on Vulkan. Count every emitted barrier into `barriers_emitted` (exposed through a `#[cfg(test)]`-free `debug_barrier_count()` on `CommandListImpl` with a default of 0, which `CommandList::barrier_count` reads).
- **`full_barrier`.** Call the existing `full_barrier(d, cmd)` helper in `vulkan/mod.rs`.
- **Ops.**
  - `Dispatch`, `DispatchIndirect`: downcast the pipeline to `VulkanCompute` (add `fn as_any(&self) -> &dyn Any` to the three pipeline traits if downcasting `Arc<dyn ComputeImpl>` is not already possible), downcast `bindings` to `VulkanBindingVersion`, then call `record_into`.
  - `Draw*`, `DispatchMesh*`, `Clear`: wrap them in today's `render_pass` helper (`compute.rs:1043`) inside `record_into`.
  - `Copy`: move the recording body out of `VulkanResource::copy_to_submit` (`resource.rs:480`) into `fn record_copy(&self, d, cmd, dst, copy)`.
  - `BuildTlas`, `BuildBlas`: same, out of `raytracing.rs:310` and `:198`. The TLAS instance upload buffer is created by `record` and kept alive by pushing it into the list's own keep vector, which `submit` returns inside the fence (`VulkanFence` gains `keep: Vec<…>`).
  - `InitTexture`: the body of `resource.rs:329`.
- **Versioned descriptor sets.**
  - `VulkanCompute.set` becomes `current: Mutex<Arc<VulkanBindingVersion>>`. `VulkanBindingVersion { set: vk::DescriptorSet, pool: Arc<SetPool> }` returns its set to the pool on `Drop`.
  - `snapshot()` returns `current.clone()` as `RecordedBindings`.
  - `bind()`: if `Arc::strong_count(&current) > 1` (a list or an in-flight fence holds it), allocate a new set from the pool, `vkUpdateDescriptorSets` with `copy_descriptor_set` entries for every binding of the layout (the bindings come from `self.types`, plus the heap binding when `bindless > 0`), swap it in, then write the new descriptor. Delete the `self.logical.wait_idle()` calls in `bind` (`compute.rs:1008` and `:1012`).
  - `SetPool` grows by creating another `vk::DescriptorPool` of 16 sets with the same pool sizes as the pipeline's current pool (`compute.rs` `build`), and keeps a free list.
- **One-shot calls in the core.** For example `Compute::dispatch_submit` becomes:

```rust
pub fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
    match self.device.create_command_list() {
        Ok(mut list) => {
            list.dispatch(self, x, y, z, push)?;
            self.device.submit(list)
        }
        Err(Error::Unsupported(_)) => self.dispatch_submit_legacy(x, y, z, push), // removed in Task 9
        Err(e) => Err(e),
    }
}
pub fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
    self.dispatch_submit(x, y, z, push)?.wait()
}
```

Do the same for `dispatch_indirect*`, `RayTracer::dispatch_rays*`, every `Rasterizer` call, `Resource::copy_to*`, `Tlas::build`, `Device::create_blas` (create the BLAS object without building it, then run `build_blas` in a list and wait) and texture creation (`init_texture` in a list and wait, only on backends whose `create_texture` needs GPU work: Vulkan today). The backend `create_blas` and `create_texture` therefore stop recording GPU work themselves on Vulkan.

- [ ] **Step 1: Add the remaining failing tests to `command_list.rs`** (they run on Vulkan once the device returns a list)

```rust
#[test]
fn storage_after_storage_on_the_same_buffer() {
    for device in devices() {
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&Shader::hlsl(INCREMENT, "main").unwrap(), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        for _ in 0..10 {
            list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &buf), vec![10; 64], "{:?}", device.backend());
    }
}

#[test]
fn copy_feeds_dispatch_and_dispatch_feeds_copy() {
    for device in devices() {
        let up = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&(0u32..64).flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>(), 0).unwrap();
        let a = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let b = device.create_buffer(BufferDesc { size: 256, stride: 4, ..Default::default() }).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let double = device.create_compute(&Shader::hlsl(DOUBLE, "main").unwrap(), ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.copy(&up, &a, &CopyRegion::default()).unwrap();
        list.dispatch(&double, 1, 1, 1, &[]).unwrap();
        list.copy(&b, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = rb.readback(0, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, (0..64).map(|i| i * 2 + 1).collect::<Vec<_>>(), "{:?}", device.backend());
    }
}

#[test]
fn binding_snapshot_at_record_time() {
    for device in devices() {
        let a = gpu_u32(&device, &[0; 64]);
        let b = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&Shader::hlsl(INCREMENT, "main").unwrap(), ComputeDesc { uav: &[&a], ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        inc.bind_uav(0, &b).unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(read_u32(&device, &a), vec![1; 64], "{:?}", device.backend());
        assert_eq!(read_u32(&device, &b), vec![2; 64], "{:?}", device.backend());
    }
}

#[test]
fn two_lists_from_two_threads() {
    for device in devices() {
        let a = gpu_u32(&device, &(0..64).collect::<Vec<_>>());
        let b = gpu_u32(&device, &[0; 64]);
        let c = gpu_u32(&device, &[0; 64]);
        let shader = Shader::hlsl(DOUBLE, "main").unwrap();
        let first = device.create_compute(&shader, ComputeDesc { srv: &[&a], uav: &[&b], ..Default::default() }).unwrap();
        let second = device.create_compute(&shader, ComputeDesc { srv: &[&b], uav: &[&c], ..Default::default() }).unwrap();
        let (l1, l2) = std::thread::scope(|s| {
            let h1 = s.spawn(|| { let mut l = device.create_command_list().unwrap(); l.dispatch(&first, 1, 1, 1, &[]).unwrap(); l });
            let h2 = s.spawn(|| { let mut l = device.create_command_list().unwrap(); l.dispatch(&second, 1, 1, 1, &[]).unwrap(); l });
            (h1.join().unwrap(), h2.join().unwrap())
        });
        device.submit(l1).unwrap();
        device.submit(l2).unwrap().wait().unwrap();
        let expected: Vec<u32> = (0..64).map(|i| (i * 2 + 1) * 2 + 1).collect();
        assert_eq!(read_u32(&device, &c), expected, "{:?}", device.backend());
    }
}

#[test]
fn independent_dispatches_need_no_barrier() {
    for device in devices() {
        let bufs: Vec<Buffer> = (0..4).map(|_| gpu_u32(&device, &[0; 64])).collect();
        let shader = Shader::hlsl(INCREMENT, "main").unwrap();
        let pipes: Vec<Compute> = bufs.iter().map(|b| device.create_compute(&shader, ComputeDesc { uav: &[b], ..Default::default() }).unwrap()).collect();
        let mut list = device.create_command_list().unwrap();
        for p in &pipes {
            list.dispatch(p, 1, 1, 1, &[]).unwrap();
        }
        if matches!(device.backend(), BackendKind::Vulkan | BackendKind::D3D12) {
            assert_eq!(list.barrier_count(), 0, "{:?}", device.backend());
        }
        device.submit(list).unwrap().wait().unwrap();
        for b in &bufs {
            assert_eq!(read_u32(&device, b), vec![1; 64]);
        }
    }
}
```

`barrier_count` must be public for an integration test: make it `#[doc(hidden)] pub fn barrier_count(&self) -> usize`.

Also add the draw→dispatch test and the TLAS tests. Adapt the shaders and setup from `crates/compushady/tests/rasterizer.rs` and `crates/compushady/tests/raytracing.rs`, recording the draw (or the `build_tlas`) and the reading dispatch (or `dispatch_rays`) in one list:

```rust
#[test]
fn draw_feeds_dispatch() { /* rasterizer test's triangle into a 64x32 R8G8B8A8 target; a compute shader copies texel (16,16) of t0 into u0[0]; assert red */ }

#[test]
fn tlas_build_feeds_ray_query_and_dispatch_rays() { /* raytracing.rs's single-triangle BLAS; list.build_tlas then a ray-query dispatch writing hit/miss to u0; on backends with capabilities().ray_tracing_pipeline also a dispatch_rays in the same list */ }
```

Write those two in full by copying the matching helper code from those files. Do not leave the comments above in the file.

- [ ] **Step 2: Run on Vulkan and watch them fail** (`devices()` is still empty on Vulkan until `create_command_list` returns `Ok`; first make it return `Ok` with `record` returning `Unsupported`, and see every test fail with that error)

```bash
set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock
COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady --test command_list
rm -f R:/gpu-slot.lock
```

- [ ] **Step 3: Implement the Vulkan list (Design above) and get `command_list.rs` passing on Vulkan**

- [ ] **Step 4: Move the core one-shot calls onto lists (with the legacy fallback for other backends), and remove Vulkan's per-operation record and submit**
  - Delete `VulkanCompute::record` and the `*_submit` methods.
  - Make `Logical::record`, `submit` and `submit_async` private helpers of `submit_list` and of the swapchain and KMS paths, which keep their own submissions (spec §3.1).
  - Swapchain and KMS present read a texture that may be in any state. Before calling `SwapchainImpl::present`, the core's `Swapchain::present` submits a list with `full_barrier()` only, and calls `DeviceState::set_common(key)` for that texture afterwards. Do the same for KMS.
  - `bind_tiles*` in the core calls `DeviceState::mark_dirty(key)` for that resource after the backend call.

- [ ] **Step 5: Full Rust suite on Vulkan with synchronization validation**

```bash
set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock
VK_LAYER_ENABLES=VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|SYNC-HAZARD"
rm -f R:/gpu-slot.lock
```
Expected: the baseline count plus the new tests, all passing, and no `SYNC-HAZARD` line. The tests only see validation messages if the device is created with `BackendOptions { debug: true }`. Make `devices()` in `command_list.rs` use `Device::discover_with(b, BackendOptions { debug: true })` when `COMPUSHADY_TEST_DEBUG=1`, and after each test assert that `device.debug_messages()` contains no `SYNC-HAZARD`. Run with `COMPUSHADY_TEST_DEBUG=1`.

- [ ] **Step 6: D3D12 and wgpu still pass through the legacy fallback**

Run Task 1 Step 1.
Expected: baseline counts.

- [ ] **Step 7: Commit**

```bash
git commit -m "Record Vulkan work in command lists and run the one-shot calls through them" -- crates/compushady/src crates/compushady/tests/command_list.rs
```

---

### Task 7: D3D12 command lists

**Files:**
- Create: `crates/compushady/src/backend/d3d12/command_list.rs`
- Modify: `d3d12/mod.rs` (`Logical::begin_list`, `submit_list`; `create_command_list`), `d3d12/compute.rs` (`record_into`, versioned descriptor heaps, `snapshot`, `targets`), `d3d12/resource.rs` (`record_copy` is already split out at `resource.rs:575`; reuse it), `d3d12/raytracing.rs`, `d3d12/swapchain.rs`

**Interfaces:**
- Consumes: as Task 6.
- Produces: `D3d12CommandList: CommandListImpl`. On `D3d12Compute`: `fn record_into(&self, list: &ID3D12GraphicsCommandList, version: &D3d12BindingVersion, push: &[u8], f: impl FnOnce(&ID3D12GraphicsCommandList)) -> Result<()>`, which is today's `record` body (`compute.rs:745`) without the `before`/`after` transitions and with the descriptor heaps taken from `version`.

Design:
- **Recording.** `D3d12CommandList { logical, allocator: ID3D12CommandAllocator, list: ID3D12GraphicsCommandList, barriers_emitted }`. Take both from the pool `Logical::submit_async` uses (`mod.rs:142`).
- **Barriers.**
  - `fn state(s: State, graphics: bool) -> D3D12_RESOURCE_STATES` mapping:
    - `ShaderRead` / `Constant` / `AccelRead`: `NON_PIXEL_SHADER_RESOURCE`, or `ALL_SHADER_RESOURCE` when the stages include `GRAPHICS`. A `Constant` on a buffer is `VERTEX_AND_CONSTANT_BUFFER`. `AccelRead` on an acceleration structure emits nothing, since those stay in `RAYTRACING_ACCELERATION_STRUCTURE`;
    - `Storage` → `UNORDERED_ACCESS`, `Indirect` → `INDIRECT_ARGUMENT`, `CopySrc` → `COPY_SOURCE`, `CopyDst` → `COPY_DEST`;
    - `ColorTarget` → `RENDER_TARGET`, `DepthTarget` → `DEPTH_WRITE`;
    - `Common` → `COMMON`. `dirty` does not change the state: the access is still the real one, so the transition's `before` is right. A dirty `before` also gets a UAV barrier on that resource, to cover the unseen writes.
  - Emit a `transition` (`resource.rs:94`) when `is_transition()` and the two states differ, with the subresource index from `sub` (`D3D12CalcSubresource(mip, 0, 0, mips, slices)` per slice for `Sub::Mip`, or `D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES` for `Whole`). Emit a `uav_barrier` when `is_uav()`.
  - Resources on Upload heaps stay in `GENERIC_READ` and those on Readback heaps in `COPY_DEST`: skip them. Acceleration-structure buffers: UAV barrier only.
- **`full_barrier`.** One `D3D12_RESOURCE_BARRIER` of type UAV with a null resource (a global UAV barrier).
- **Versioned descriptor tables.** Today each pipeline owns `resources_heap` and `samplers_heap` (`compute.rs:632-660`). A `D3d12BindingVersion { resources_heap, samplers_heap }` is a copy of them. `bind()` makes a new version when the current one is shared: create a new shader-visible heap of the same size, `CopyDescriptorsSimple` from a CPU-only staging heap the pipeline keeps in sync on every `bind` (shader-visible heaps cannot be a copy source), then write the new descriptor into both. The global-heap path (`global_heaps`) needs no versioning: pipelines with a `DescriptorHeap` return the shared heap as their snapshot.
- **Explicit transitions removed.** The `before`/`after` lists in `record` and in `resource.rs:464-468` go; the tracker owns states now. The swapchain path (`swapchain.rs:167-180`) still expects `COMMON`: the core's present full-barrier list from Task 6 must also transition the texture to `COMMON`. Give `CommandListImpl` a crate-private `fn settle(&mut self, r: &dyn ResourceImpl, from: State)`, default a no-op; D3D12 transitions to `COMMON`. `Swapchain::present` calls it with the texture's device state.

- [ ] **Step 1: Run `command_list.rs` on D3D12 after making `create_command_list` return a list whose `record` is `Unsupported`; see it fail**
- [ ] **Step 2: Implement; pass `command_list.rs` on D3D12**
- [ ] **Step 3: Remove the D3D12 per-operation submits; the legacy fallback no longer applies to D3D12**
- [ ] **Step 4: Full Rust suite on D3D12 with the debug layer and GPU-based validation**

```bash
set -o noclobber; echo "compushady command lists" > R:/gpu-slot.lock
COMPUSHADY_TEST_DEBUG=1 COMPUSHADY_TEST_BACKEND=d3d12 CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo test -j 8 -p compushady 2>&1 | grep -E "^test result|FAILED|D3D12 ERROR"
rm -f R:/gpu-slot.lock
```
Expected: baseline plus new tests passing; no `D3D12 ERROR`. GPU-based validation needs `ID3D12Debug1::SetEnableGPUBasedValidation(true)` when `debug` is set: check `d3d12/mod.rs` discovery, and add it there if it's missing. The `command_list.rs` debug-message assertion from Task 6 should also reject `D3D12 ERROR` and `RESOURCE_BARRIER` messages.

- [ ] **Step 5: Vulkan and wgpu suites still at their counts**
- [ ] **Step 6: Commit**

```bash
git commit -m "Record D3D12 work in command lists with tracked resource states" -- crates/compushady/src
```

---

### Task 8: Metal command lists (on the Mac)

**Files:**
- Create: `crates/compushady/src/backend/metal/command_list.rs`
- Modify: `metal/mod.rs` (`Gpu::begin_list`, `submit_list`; `create_command_list`), `metal/compute.rs` (`encode_into`), `metal/rasterizer.rs`, `metal/resource.rs` (blit copies), `metal/raytracing.rs`

**Interfaces:**
- Produces: `MetalCommandList: CommandListImpl`. On `MetalCompute`: `fn encode_into(&self, enc: &ProtocolObject<dyn MTLComputeCommandEncoder>, resources: &MetalBindingVersion, constants: Option<[u32; 4]>, push: &[u8], f: …) -> Result<()>`, which is today's `encode_with` body (`compute.rs:144-210`) between encoder creation and `endEncoding`, with `resources` passed in.

Design:
- **Recording.** `MetalCommandList { gpu, cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>, open: Option<Encoder>, fence: Retained<MTLFence>, needs_fence_wait: bool, … }`, where `enum Encoder { Compute(..), Render(..), Blit(..), Accel(..) }`.
- **Encoders.** Each op reuses the open encoder if it is the same kind, or ends it and opens a new one. A render op always opens a new render encoder, because its targets are baked into the pipeline's render pass descriptor (`rasterizer.rs`).
- **Versions.** `MetalBindingVersion` is today's cloned `resources` (`compute.rs:148`) frozen in an `Arc`. `snapshot()` returns `Arc::new(self.resources.lock().unwrap().clone())`; nothing else is needed.
- **Barriers.**
  - Resources created directly on the device are tracked by Metal, so `barriers` does nothing for them.
  - For resources whose `MetalResource` was placed in a heap (`resource.rs:96`, `:183`), hazards need explicit handling:
    - inside a compute encoder, `memoryBarrierWithScope(MTLBarrierScope::Buffers | Textures)`;
    - across encoders, `updateFence` at the end of the earlier encoder and `waitForFence` at the start of the next one.
  - Add `fn is_untracked(&self) -> bool` on `MetalResource` (true when placed in a heap).
- **`full_barrier`.** End the current encoder, so the next encoder starts after it (`waitForFence` covers heap resources).
- **Submit.** Prefix barriers: Metal needs none for tracked resources. For untracked ones, start the list with a `waitForFence` on the device's last list fence; the `Gpu` keeps the last `MTLFence`. Then `commit()`, and the fence is today's `MetalFence`.
- **Emulated ray tracing.** The `RayTracer` on Metal is a compute pipeline (`rt_emulation.rs`), so `DispatchRays` downcasts to `MetalRayTracer` and records like `Dispatch`, with its dispatch-size constants (the existing `constants` argument).

- [ ] **Step 1: Copy the branch to the Mac, run `command_list.rs` on Metal with `record` returning `Unsupported`; see it fail**

```bash
git -c core.autocrlf=false archive HEAD | ssh roberta@192.168.173.5 "rm -rf ~/compushady-cmdlist && mkdir -p ~/compushady-cmdlist && tar -x -C ~/compushady-cmdlist && cd ~/compushady-cmdlist && find . -exec touch {} +"
ssh roberta@192.168.173.5 "cd ~/compushady-cmdlist && COMPUSHADY_TEST_BACKEND=metal cargo test -p compushady --test command_list 2>&1 | tail -20"
```

- [ ] **Step 2: Implement; pass on Metal; add a heap-placed variant of `storage_after_storage_on_the_same_buffer` (create the buffer with `create_buffer_placed` in a `Heap`) and pass it**
- [ ] **Step 3: Remove Metal's per-operation submits**
- [ ] **Step 4: Full Rust suite on the Mac for `metal` and `vulkan` (MoltenVK)**

```bash
ssh roberta@192.168.173.5 "cd ~/compushady-cmdlist && for b in metal vulkan; do COMPUSHADY_TEST_BACKEND=\$b cargo test -p compushady 2>&1 | grep -E '^test result|FAILED'; done"
```
Expected: the Mac baseline plus the new tests.

- [ ] **Step 5: Commit (on Windows, after copying the edited files back from the Mac with `scp`, or by editing on Windows and re-archiving: keep Windows as the only place that commits)**

```bash
git commit -m "Record Metal work in command lists" -- crates/compushady/src crates/compushady/tests/command_list.rs
```

---

### Task 9: wgpu command lists; remove the legacy one-shot fallback

**Files:**
- Create: `crates/compushady/src/backend/wgpu/command_list.rs`
- Modify: `wgpu/mod.rs`
- Modify: `crates/compushady/src/lib.rs`, `rasterizer.rs`, `raytracer.rs` (delete every `*_legacy` path and the `Unsupported` fallback)
- Modify: `crates/compushady/src/backend/mod.rs` (delete the remaining one-shot methods from the backend traits: `ComputeImpl::dispatch*`, `RasterizerImpl::*_submit`, `RayTracerImpl::dispatch_rays_submit`, `ResourceImpl::copy_to*`, `ResourceImpl::build_tlas`; `DeviceImpl::create_command_list` loses its default)

Design:
- **Recording.** `WgpuCommandList { device, queue, encoder: wgpu::CommandEncoder }`. Every op is a compute pass, a render pass or `copy_*` on the encoder. The pass bodies come from today's `wgpu/mod.rs` dispatch, draw and copy code, which already builds passes on a fresh encoder: change those functions to take `&mut wgpu::CommandEncoder`.
- **No barriers.** `barriers` and `full_barrier` are no-ops, because wgpu tracks hazards itself.
- **Versions.** A `wgpu::BindGroup`. `snapshot()` returns the current bind group `Arc`. `bind()` already rebuilds the bind group or must: wgpu bind groups are immutable, so check `wgpu/mod.rs` `bind` and make it create a new `BindGroup` each time instead of mutating any shared state.
- **Submit.** `queue.submit([encoder.finish()])`, and the fence is today's wgpu fence (`on_submitted_work_done`).
- **Ray tracing.** No ray tracing on wgpu: `DispatchRays` and `BuildTlas`/`BuildBlas` return `Error::Unsupported`, as the pipelines already can't be created there.

- [ ] **Step 1: Run `command_list.rs` on wgpu (list with `record` → `Unsupported`); see it fail**
- [ ] **Step 2: Implement; pass on wgpu**
- [ ] **Step 3: Delete the fallback and the old backend-trait methods; build everything**

```bash
CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo build -j 8 --workspace --all-targets
```
Expected: no errors, no warnings about dead code from the removed paths.

- [ ] **Step 4: Full Rust suite on Windows (d3d12, vulkan, wgpu), Linux (vulkan, wgpu), Mac (metal, vulkan, wgpu)**

Use Task 1's commands. Expected: baseline counts plus the new tests everywhere. On Linux also run the sync-validation variant from Task 6 Step 5 if the validation layer is installed there (`ls /usr/share/vulkan/explicit_layer.d`); if it isn't, write that down in the notes.

- [ ] **Step 5: Commit**

```bash
git commit -m "Record wgpu work in command lists and drop the per-operation backend paths" -- crates/compushady/src
```

---

### Task 10: C API command-list functions

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`

**Interfaces:**
- Consumes: Task 2's naming; Task 5's API.
- Produces (all return `i32` error codes like the existing functions and set the last error):

```c
int32_t compushady_device_create_command_list(const CompushadyDevice*, CompushadyCommandList** out);
int32_t compushady_command_list_dispatch(CompushadyCommandList*, const CompushadyCompute*, uint32_t x, uint32_t y, uint32_t z, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_dispatch_indirect(CompushadyCommandList*, const CompushadyCompute*, const CompushadyResource* args, uint64_t offset, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_dispatch_rays(CompushadyCommandList*, const CompushadyRayTracer*, uint32_t x, uint32_t y, uint32_t z, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_draw(CompushadyCommandList*, const CompushadyRasterizer*, uint32_t vertices, uint32_t instances, uint32_t first_vertex, uint32_t first_instance, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_draw_indirect(CompushadyCommandList*, const CompushadyRasterizer*, const CompushadyResource* args, uint64_t offset, uint32_t draw_count, uint32_t stride, const CompushadyResource* count /* nullable */, uint64_t count_offset, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_dispatch_mesh(CompushadyCommandList*, const CompushadyRasterizer*, uint32_t x, uint32_t y, uint32_t z, const uint8_t* push, size_t push_len);
int32_t compushady_command_list_dispatch_mesh_indirect(/* same arguments as draw_indirect */);
int32_t compushady_command_list_clear(CompushadyCommandList*, const CompushadyRasterizer*, const float color[4]);
int32_t compushady_command_list_copy(CompushadyCommandList*, const CompushadyResource* src, const CompushadyResource* dst, const CompushadyCopyRegion* region /* nullable */);
int32_t compushady_command_list_build_tlas(CompushadyCommandList*, const CompushadyTlas*, const CompushadyBlas* const* blases, const float* transforms, const uint32_t* ids, const uint8_t* masks, const uint32_t* hit_groups, size_t count);
int32_t compushady_command_list_barrier(CompushadyCommandList*, const CompushadyResource* const* resources, size_t count);
void    compushady_command_list_free(CompushadyCommandList*);
int32_t compushady_device_submit(const CompushadyDevice*, CompushadyCommandList* list /* consumed, even on error */, CompushadyFence** fence_out);
```

Follow the existing patterns exactly. `guard(|| …)` wraps each body, `obj()` turns pointers into references, and objects are created with the existing helper used by `compushady_device_create_buffer`. `compushady_command_list_build_tlas` takes the same array layout as `compushady_tlas_build` (`lib.rs`, formerly `cs_tlas_build`), so copy its argument handling. `CompushadyCommandList` wraps a `Mutex<Option<compushady::CommandList>>`, and `submit` takes it out of the `Option`.

- [ ] **Step 1: Write the functions**
- [ ] **Step 2: Build**: `CARGO_TARGET_DIR=R:/cs-cmdlist-target cargo build -j 8 --release -p compushady-capi`
- [ ] **Step 3: Commit** (tested through Python in Task 11)

```bash
git commit -m "Add command lists to the C API" -- crates/compushady-capi/src/lib.rs
```

---

### Task 11: Python `CommandList` and its tests

**Files:**
- Modify: `python/compushady/_native.py` (`_sig` declarations for the Task 10 functions)
- Modify: `python/compushady/__init__.py` (class `CommandList`)
- Create: `test/test_command_list.py`

**Interfaces:**
- Produces:

```python
class CommandList:
    def __init__(self, device=None): ...
    def dispatch(self, compute, x, y, z, push=b""): ...
    def dispatch_indirect(self, compute, args, offset=0, push=b""): ...
    def dispatch_rays(self, raytracer, x, y, z, push=b""): ...
    def draw(self, rasterizer, vertices, instances=1, first_vertex=0, first_instance=0, push=b""): ...
    def draw_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=16, count=None, count_offset=0, push=b""): ...
    def dispatch_mesh(self, rasterizer, x, y, z, push=b""): ...
    def dispatch_mesh_indirect(self, rasterizer, args, offset=0, draw_count=1, stride=12, count=None, count_offset=0, push=b""): ...
    def clear(self, rasterizer, color=(0, 0, 0, 0)): ...
    def copy(self, src, dst, size=0, src_offset=0, dst_offset=0, ...): ...   # same keyword arguments as Resource.copy_to
    def build_tlas(self, tlas, instances): ...                             # TlasInstance objects, as Tlas.build
    def barrier(self, *resources): ...
    def submit(self): ...        # -> Fence; the list cannot be used afterwards (raises)
    def submit_async(self): ...  # same shape as the existing *_async helpers
```

Defaults and keyword names must match the matching existing methods (`Compute.dispatch`, `Rasterizer.draw`, `Resource.copy_to`, `Tlas.build`). Read them in `__init__.py` and mirror them. `device=None` means the default device, as in every other class there.

- [ ] **Step 1: Write `test/test_command_list.py`**

```python
import struct
import unittest

import compushady
from compushady import Buffer, Compute, CommandList, HEAP_UPLOAD, HEAP_READBACK
from compushady.shaders import hlsl

DOUBLE = """
StructuredBuffer<uint> src : register(t0);
RWStructuredBuffer<uint> dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst[id.x] = src[id.x] * 2 + 1; }
"""

INCREMENT = """
RWStructuredBuffer<uint> buf : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { buf[id.x] += 1; }
"""


def gpu_u32(values):
    data = struct.pack("<%dI" % len(values), *values)
    staging = Buffer(len(data), HEAP_UPLOAD)
    staging.upload(data)
    buf = Buffer(len(data), stride=4)
    staging.copy_to(buf)
    return buf


def read_u32(buf):
    rb = Buffer(buf.size, HEAP_READBACK)
    buf.copy_to(rb)
    return list(struct.unpack("<%dI" % (buf.size // 4), rb.readback()))


class CommandListTests(unittest.TestCase):
    def test_read_after_write(self):
        a = gpu_u32(list(range(64)))
        b = gpu_u32([0] * 64)
        c = gpu_u32([0] * 64)
        shader = hlsl.compile(DOUBLE)
        first = Compute(shader, srv=[a], uav=[b])
        second = Compute(shader, srv=[b], uav=[c])
        cl = CommandList()
        cl.dispatch(first, 1, 1, 1)
        cl.dispatch(second, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(c), [(i * 2 + 1) * 2 + 1 for i in range(64)])

    def test_uav_after_uav(self):
        buf = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[buf])
        cl = CommandList()
        for _ in range(10):
            cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(buf), [10] * 64)

    def test_snapshot(self):
        a = gpu_u32([0] * 64)
        b = gpu_u32([0] * 64)
        inc = Compute(hlsl.compile(INCREMENT), uav=[a])
        cl = CommandList()
        cl.dispatch(inc, 1, 1, 1)
        inc.bind_uav(0, b)
        cl.dispatch(inc, 1, 1, 1)
        cl.submit().wait()
        self.assertEqual(read_u32(a), [1] * 64)
        self.assertEqual(read_u32(b), [1] * 64)

    def test_copy_in_list(self):
        up = Buffer(256, HEAP_UPLOAD)
        up.upload(struct.pack("<64I", *range(64)))
        gpu = Buffer(256, stride=4)
        rb = Buffer(256, HEAP_READBACK)
        cl = CommandList()
        cl.copy(up, gpu)
        cl.copy(gpu, rb)
        cl.submit().wait()
        self.assertEqual(list(struct.unpack("<64I", rb.readback())), list(range(64)))

    def test_submit_twice_raises(self):
        cl = CommandList()
        cl.submit().wait()
        with self.assertRaises(Exception):
            cl.submit()


if __name__ == "__main__":
    unittest.main()
```

Check the import names (`HEAP_UPLOAD`, `hlsl.compile`, `Buffer(size, heap, stride=…)`) against `test/test_compute.py` and fix them to match before running.

- [ ] **Step 2: Run it; see it fail with ImportError on `CommandList`**
- [ ] **Step 3: Implement `CommandList` in `__init__.py` and the `_sig` declarations**
- [ ] **Step 4: Run the whole Python suite on Windows (d3d12, vulkan, wgpu) and on the Mac (`run_tests_mac.sh` plus `COMPUSHADY_BACKEND=wgpu`)**

Expected: baseline plus 5 new tests, everywhere.

- [ ] **Step 5: Commit**

```bash
git commit -m "Add CommandList to the Python package" -- python/compushady/_native.py python/compushady/__init__.py test/test_command_list.py
```

---

### Task 12: JS/wasm `createCommandList`

**Files:**
- Modify: `crates/compushady-wasm/src/lib.rs`, `js/compushady.js`, `js/compushady.d.ts`
- Create: a test in `js/test/` following the existing ones (see `js/test/index.html` and the test files it loads)

**Interfaces:**
- Produces: `device.createCommandList()` returning an object with `dispatch(compute, x, y, z, push?)`, `dispatchIndirect(compute, args, offset?, push?)`, `draw(rasterizer, vertices, instances?, firstVertex?, firstInstance?, push?)`, `drawIndirect(...)`, `clear(rasterizer, color?)`, `copy(src, dst, region?)`, `barrier(...resources)` and `submit(): Promise<void>`. There is no ray tracing on wgpu, so there is no `buildTlas` or `dispatchRays` in JS. Names follow the existing camelCase JS wrappers.

- [ ] **Step 1: Add a browser test mirroring `test_read_after_write` and `test_uav_after_uav` from Task 11, in the style of the existing `js/test` files**
- [ ] **Step 2: Build (`node js/build.mjs`) and run the browser tests as the existing ones are run (python http.server on `js/` through `.claude/launch.json` in the main checkout; copy that launch entry, pointing at this worktree). Expected: the new test fails (no `createCommandList`).**
- [ ] **Step 3: Implement in `compushady-wasm` (wrap `compushady::CommandList` in a `#[wasm_bindgen]` struct holding `Option<CommandList>`) and in `js/compushady.js` and `.d.ts`**
- [ ] **Step 4: Rebuild; all browser tests pass (previously 15/15, now 16/16 or more)**
- [ ] **Step 5: Commit**

```bash
git commit -m "Add command lists to the JS package" -- crates/compushady-wasm/src/lib.rs js/compushady.js js/compushady.d.ts js/test
```

---

### Task 13: Benchmark, docs, final cross-platform gate

**Files:**
- Modify: `crates/compushady/tests/command_list.rs` (ignored bench test)
- Modify: `crates/compushady/README.md`, root `README.md` (a "Command lists" section with the example from spec §3)

- [ ] **Step 1: Add the ignored bench**

```rust
#[test]
#[ignore]
fn bench_list_versus_one_shot() {
    for device in devices() {
        let buf = gpu_u32(&device, &[0; 64]);
        let inc = device.create_compute(&Shader::hlsl(INCREMENT, "main").unwrap(), ComputeDesc { uav: &[&buf], ..Default::default() }).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..1000 {
            inc.dispatch(1, 1, 1, &[]).unwrap();
        }
        let one_shot = t.elapsed();
        let t = std::time::Instant::now();
        let mut list = device.create_command_list().unwrap();
        for _ in 0..1000 {
            list.dispatch(&inc, 1, 1, 1, &[]).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        let listed = t.elapsed();
        assert_eq!(read_u32(&device, &buf), vec![2000; 64]);
        println!("{:?}: 1000 one-shot dispatches {:?}, one list {:?}", device.backend(), one_shot, listed);
    }
}
```

Run with `--ignored --nocapture` on each platform and write the numbers in the notes and in the final report.

- [ ] **Step 2: Write the README sections**
- [ ] **Step 3: Final gate**
  - All Rust and Python suites on Windows (d3d12, vulkan, wgpu), Linux (vulkan, wgpu) and Mac (metal, vulkan, wgpu), plus the JS browser tests.
  - Vulkan sync validation on Windows; D3D12 GPU-based validation.
  - `cargo build --workspace --all-targets` with no new warnings.
  - Write the counts next to the Task 1 baseline in `command-lists-baseline.md`.
- [ ] **Step 4: Commit**

```bash
git commit -m "Document command lists and add a list versus one-shot bench" -- crates/compushady/tests/command_list.rs crates/compushady/README.md README.md
```

Then stop and report to the user. Do not push, and do not merge into `main`.
