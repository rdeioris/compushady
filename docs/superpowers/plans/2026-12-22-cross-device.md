# Buffers and waits across GPUs (Vulkan) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** one block of system RAM that is an ordinary buffer on several GPUs, and `Queue::wait` on a fence of another device, on Vulkan, in Rust, C and Python.

**Architecture:** `cross_device.rs` in the core owns the RAM (`HostBlock`) and the argument checks; the Vulkan backend imports it through `VK_EXT_external_memory_host`. `Queue::wait` hands a foreign fence to a new backend hook; `backend/vulkan/cross.rs` implements it with a `SYNC_FD` semaphore, or with a relay thread per source queue.

**Tech Stack:** Rust, ash 0.38, ctypes. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-22-cross-device-design.md`

The spec's shader gate has passed (2026-12-22, machine 111): 1,000 round trips each way, compute shaders on both GPUs using the RAM as structured, typed and uniform buffers with atomics; 0 wrong values, and no validation messages in a 50-round run. The code below has not been compiled: signatures were read from the sources, so fix small mismatches in place and keep the behaviour.

## Global Constraints

- Vulkan only. Elsewhere the capability is false and calls give `Error::Unsupported`.
- `desc.heap_type` is Default; `sparse` and `shared` are `Error::Value`. No new `HeapType` or `BufferDesc` field.
- New `chosen!` entries are appended after `conservative_raster`: earlier positions are a public contract.
- Python code runs on 3.6.
- The two queues' locks are never held together.
- GPU tests never run on the Windows PC. They run on `roberto@192.168.173.111` in `/var/tmp/roberto-compushady-crossdev`, under `flock ~/refcheck/.measure.lock`, with name, time and pid written in it and emptied after. Never reboot 111.
- Commits: short human subjects, no attribution lines. No push.
- Slow test runs are split into independent parts run at the same time, except GPU runs, which the lock serialises.

## Files

| File | Role |
|---|---|
| `crates/compushady/src/cross_device.rs` (new) | `HostBlock`, `Device::create_cross_device_buffer`, no-GPU tests |
| `crates/compushady/src/backend/vulkan/cross.rs` (new) | the foreign wait: direct and relay |
| `crates/compushady/src/backend/mod.rs` | hooks with refusing defaults |
| `crates/compushady/src/backend/vulkan/{mod,resource}.rs` | extension, capability, import, retired semaphores |
| `crates/compushady/src/{lib,queue,fence,types,fake,command_list,micromap}.rs` | routing, capability, refusals, fake |
| `crates/compushady/tests/cross_device.rs` (new) | GPU tests |
| `crates/compushady-capi/src/lib.rs`, `python/compushady/{_native,__init__}.py`, `test/test_cross_device.py` (new) | C and Python |
| `README.md`, `crates/compushady/README.md`, `examples/multi_gpu.py` (new) | documentation, example |

## Running tests

No GPU, on Windows, from the repository root:

```bash
cargo test -p compushady --lib cross_device
cargo test -p compushady --lib queue
```

On 111: copy the working tree's tracked and new files with `git ls-files -co --exclude-standard crates python test examples Cargo.toml Cargo.lock README.md | tar czf - -T - | ssh roberto@192.168.173.111 'mkdir -p /var/tmp/roberto-compushady-crossdev && tar xzf - -C /var/tmp/roberto-compushady-crossdev'`, then run this script there (`gpu.sh`):

```bash
#!/bin/bash
# Direct route, forced relay, then both under validation.
cd /var/tmp/roberto-compushady-crossdev
export COMPUSHADY_TEST_BACKEND=vulkan
~/.cargo/bin/cargo test -p compushady --test cross_device --no-run || exit 1
exec 9>>~/refcheck/.measure.lock; flock -w 100 9 || { cat ~/refcheck/.measure.lock; exit 1; }
echo "compushady-crossdev since $(date +%T) pid $$" > ~/refcheck/.measure.lock
trap ': > ~/refcheck/.measure.lock' EXIT
r=0
for relay in 0 1; do for debug in 0 1; do
  echo "== relay $relay, validation $debug"
  COMPUSHADY_CROSS_DEVICE_RELAY=$relay COMPUSHADY_TEST_DEBUG=$debug timeout 120 ~/.cargo/bin/cargo test -p compushady --test cross_device -- --nocapture || r=1
done; done
exit $r
```

---

### Task 1: The shared buffer

**Files:**
- Create: `crates/compushady/src/cross_device.rs`, `crates/compushady/tests/cross_device.rs`
- Modify: `crates/compushady/src/lib.rs` (module list, `not_a_buffer_view` at 192, `check_host_visible` at 1742), `types.rs` (`Capabilities`), `backend/mod.rs` (traits), `backend/{d3d12,metal,webgpu,webgl2}/mod.rs` (capability literal), `backend/vulkan/mod.rs`, `backend/vulkan/resource.rs`, `command_list.rs` (2687, 2807, 2846), `micromap.rs` (202), `fake.rs`

**Interfaces:**
- Produces: `Device::create_cross_device_buffer(devices: &[&Device], desc: &BufferDesc) -> Result<Vec<Buffer>>`; `Capabilities::cross_device_buffers: bool`; `HostBlock::{new, ptr, size}`; `DeviceImpl::host_buffer_layout`, `DeviceImpl::create_host_buffer`; `ResourceImpl::host_memory() -> bool`; `Logical::host_import_alignment: u64`; fake `Log::{host_layout, fail_host}`.

- [ ] **Step 1: Write the failing no-GPU tests.** Create `cross_device.rs` with only the test module, and add `mod cross_device;` to `lib.rs`:

```rust
#[cfg(test)]
mod tests {
    use crate::fake::fake;
    use crate::{BufferDesc, CopyRegion, Device, Error, HeapType};

    fn desc(size: u64) -> BufferDesc {
        BufferDesc { size, stride: 4, ..Default::default() }
    }

    #[test]
    fn one_memory_in_the_order_given() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        la.lock().unwrap().host_layout = Some((100, 16));
        lb.lock().unwrap().host_layout = Some((300, 4096)); // a driver that wants more bytes
        let buffers = Device::create_cross_device_buffer(&[&a, &b], &desc(100)).unwrap();
        assert_eq!(buffers.len(), 2);
        buffers[0].upload(&[1, 2, 3, 4], 8).unwrap();
        assert_eq!(buffers[1].readback(4, 8).unwrap(), [1, 2, 3, 4]);
        let (x, y) = (buffers[0].map().unwrap(), buffers[1].map().unwrap());
        assert_eq!(x.as_ptr(), y.as_ptr());
        assert_eq!(x.as_ptr() as usize % 4096, 0);
        assert_eq!(buffers[1].readback(4, 0).unwrap(), [0; 4], "the block is zeroed");
        assert_eq!(buffers[0].info().heap_type, HeapType::Default);
        // Each buffer is its own device's.
        let up = b.create_buffer(desc(100)).unwrap();
        assert!(buffers[1].copy_to(&up, &CopyRegion::default()).is_ok());
        assert!(buffers[0].copy_to(&up, &CopyRegion::default()).is_err());
        drop((x, buffers));
        assert_eq!(unsafe { *y.as_ptr().add(8) }, 1, "the last buffer keeps the block");
    }

    #[test]
    fn refusals() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        for log in [&la, &lb] {
            log.lock().unwrap().host_layout = Some((256, 4096));
        }
        let make = |devices: &[&Device], desc: BufferDesc| Device::create_cross_device_buffer(devices, &desc);
        assert!(matches!(make(&[&a], desc(256)), Err(Error::Value(_))));
        assert!(matches!(make(&[&a, &a.clone()], desc(256)), Err(Error::Value(_))));
        for bad in [BufferDesc { heap_type: HeapType::Upload, ..desc(256) }, BufferDesc { sparse: true, ..desc(256) }, BufferDesc { shared: true, ..desc(256) }] {
            assert!(matches!(make(&[&a, &b], bad), Err(Error::Value(_))), "{bad:?}");
        }
        assert!(matches!(make(&[&a, &b], desc(0)), Err(Error::Buffer(_))));
        lb.lock().unwrap().fail_host = true;
        assert!(matches!(make(&[&a, &b], desc(256)), Err(Error::Buffer(_))));
        assert_eq!(la.lock().unwrap().host_buffers, 0, "the first device's buffer is released");
        lb.lock().unwrap().host_layout = None;
        assert!(matches!(make(&[&a, &b], desc(256)), Err(Error::Unsupported(_))));
    }

    #[test]
    fn not_a_build_input() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        for log in [&la, &lb] {
            log.lock().unwrap().host_layout = Some((256, 4096));
        }
        let buffers = Device::create_cross_device_buffer(&[&a, &b], &desc(256)).unwrap();
        assert!(matches!(crate::not_a_build_input(&buffers[0], "build_blas"), Err(Error::Unsupported(_))));
        assert!(crate::not_a_build_input(&a.create_buffer(desc(256)).unwrap(), "build_blas").is_ok());
    }
}
```

- [ ] **Step 2: Run** `cargo test -p compushady --lib cross_device`. Expected: compile errors for the missing items.

- [ ] **Step 3: The core.** At the top of `cross_device.rs`:

```rust
//! Buffers several devices share (spec docs/superpowers/specs/2026-12-22-cross-device-design.md):
//! one block of system RAM that every device imports.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Arc;

use crate::{Buffer, BufferDesc, Device, Error, HeapType, Result};

/// Zeroed, page-aligned RAM. Every buffer over it holds it: the last one frees it.
pub struct HostBlock {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: plain memory; what is in it is synchronised by the program, as mapped buffers are.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl HostBlock {
    /// `size` bytes, a multiple of `alignment` (a power of two).
    pub(crate) fn new(size: u64, alignment: u64) -> Result<Arc<Self>> {
        let too_big = || Error::Buffer(format!("{size} bytes of shared system memory (alignment {alignment})"));
        let layout = usize::try_from(size).ok().zip(usize::try_from(alignment).ok()).and_then(|(s, a)| Layout::from_size_align(s, a).ok()).ok_or_else(too_big)?;
        if layout.size() == 0 {
            return Err(too_big());
        }
        // SAFETY: the size is not zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| Error::Buffer(format!("out of system memory ({size} bytes)")))?;
        Ok(Arc::new(Self { ptr, layout }))
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn size(&self) -> u64 {
        self.layout.size() as u64
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// `e`, naming the device it is about.
fn on(device: &Device, e: Error) -> Error {
    let name = &device.info().name;
    match e {
        Error::Buffer(m) => Error::Buffer(format!("{name}: {m}")),
        Error::Backend(m) => Error::Backend(format!("{name}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{name}: {m}")),
        e => e,
    }
}

impl Device {
    /// One block of system RAM as a buffer of each of `devices`, in their order: what one GPU
    /// writes, the others and the CPU read, with no copy. The devices may be of different
    /// vendors, each with [`Capabilities::cross_device_buffers`](crate::Capabilities::cross_device_buffers).
    ///
    /// Each is an ordinary buffer (SRV, UAV, CBV, copies, views, indirect arguments), except that
    /// acceleration structures are not built from it, and that `map`, `upload` and `readback`
    /// work on it as on a Readback buffer: wait for the GPU's work first.
    ///
    /// compushady tracks each device alone and cannot see that the buffers are the same memory.
    /// Before a device uses what another wrote, its queue must wait for that work's fence
    /// ([`Queue::wait`](crate::Queue::wait)); without it, it may read old data.
    ///
    /// Every GPU access crosses the PCIe bus. Copy the data to a buffer of the device's own for
    /// shaders that read it many times.
    pub fn create_cross_device_buffer(devices: &[&Device], desc: &BufferDesc) -> Result<Vec<Buffer>> {
        if devices.len() < 2 {
            return Err(Error::Value("a cross-device buffer needs at least two devices".into()));
        }
        if devices.iter().enumerate().any(|(i, d)| devices[..i].iter().any(|o| Arc::ptr_eq(&o.lost, &d.lost))) {
            return Err(Error::Value("a cross-device buffer lists a device twice".into()));
        }
        if desc.heap_type != HeapType::Default || desc.sparse || desc.shared {
            return Err(Error::Value("a cross-device buffer is HeapType::Default, not sparse and not shared".into()));
        }
        let (mut size, mut alignment) = (0, 1);
        for d in devices {
            d.alive()?;
            d.check_buffer_desc(desc)?;
            if !d.capabilities().cross_device_buffers {
                return Err(on(d, Error::Unsupported(format!("cross-device buffers on this {} device (Capabilities::cross_device_buffers)", d.backend().name()))));
            }
            let (s, a) = d.observe(d.inner.host_buffer_layout(desc)).map_err(|e| on(d, e))?;
            (size, alignment) = (size.max(s), alignment.max(a));
        }
        let size = size.checked_next_multiple_of(alignment).ok_or_else(|| Error::Buffer("a cross-device buffer too big for memory".into()))?;
        let block = HostBlock::new(size, alignment)?;
        devices.iter().map(|d| Ok(d.new_resource(d.observe(d.inner.create_host_buffer(&block, desc)).map_err(|e| on(d, e))?, None))).collect()
    }
}
```

In `lib.rs`, next to `not_a_buffer_view`, and in `check_host_visible`:

```rust
/// Refuse what acceleration structures and micromaps are not built from: buffer views, and
/// cross-device buffers (their Vulkan buffers lack the usage, which drivers may refuse for
/// system memory).
pub(crate) fn not_a_build_input(r: &Resource, what: &str) -> Result<()> {
    not_a_buffer_view(r, what)?;
    if r.inner.host_memory() {
        return Err(Error::Unsupported(format!("{what}: a cross-device buffer cannot be a build input: copy it to a buffer of this device")));
    }
    Ok(())
}
```

```rust
        if self.info().heap_type == HeapType::Default && !self.inner.host_memory() {
```

Use `not_a_build_input` instead of `not_a_buffer_view` at `command_list.rs` 2687, 2807, 2846 and `micromap.rs` 202 (not in `set_index_buffer`, `set_vertex_buffer` or `write_tlas_transforms`).

In `types.rs`, after `frame_pacing` in the struct, the destructuring and the array:

```rust
    /// The device takes part in buffers several GPUs share
    /// ([`Device::create_cross_device_buffer`](crate::Device::create_cross_device_buffer)): Vulkan
    /// with `VK_EXT_external_memory_host` and timeline semaphores.
    pub cross_device_buffers: bool,
```

Add `cross_device_buffers: false` to every backend's `Capabilities` literal that does not end in `..Default::default()` (`grep -n "frame_pacing" -r crates/compushady/src/backend`).

In `backend/mod.rs`, in `DeviceImpl` after `import_texture`, and in `ResourceImpl` after `map`:

```rust
    /// The bytes and alignment of the system memory a cross-device buffer of `desc` needs here
    /// (the core checked `Capabilities::cross_device_buffers`).
    fn host_buffer_layout(&self, desc: &BufferDesc) -> Result<(u64, u64)> {
        let _ = desc;
        Err(crate::Error::Unsupported(format!("cross-device buffers on the {} backend", self.backend().name())))
    }
    /// A buffer of `desc` over `block`, which satisfies `host_buffer_layout` and which the
    /// resource keeps alive.
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let _ = (block, desc);
        Err(crate::Error::Unsupported(format!("cross-device buffers on the {} backend", self.backend().name())))
    }
```

```rust
    /// A cross-device buffer: Default heap, but in system memory the CPU reaches too.
    fn host_memory(&self) -> bool {
        false
    }
```

- [ ] **Step 4: The fake.** In `fake.rs`, `Log` gains `host_layout: Option<(u64, u64)>`, `fail_host: bool` and `host_buffers: usize` (all `pub(crate)`); `capabilities` gains `cross_device_buffers: log.host_layout.is_some()`; `FakeDevice` gets:

```rust
    fn host_buffer_layout(&self, _desc: &BufferDesc) -> Result<(u64, u64)> {
        Ok(self.log.lock().unwrap().host_layout.unwrap())
    }
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        let mut log = self.log.lock().unwrap();
        let (size, alignment) = log.host_layout.unwrap();
        assert!(block.size() >= size && block.size() % alignment == 0 && block.ptr() as u64 % alignment == 0);
        if log.fail_host {
            return Err(Error::Buffer("no".into()));
        }
        log.host_buffers += 1;
        Ok(Arc::new(FakeHostBuffer { info: Self::buffer_info(desc), block: block.clone(), log: self.log.clone() }))
    }
```

```rust
/// A cross-device buffer of the fake backend.
struct FakeHostBuffer {
    info: ResourceInfo,
    block: Arc<crate::cross_device::HostBlock>,
    log: Arc<Mutex<Log>>,
}

impl Drop for FakeHostBuffer {
    fn drop(&mut self) {
        self.log.lock().unwrap_or_else(|e| e.into_inner()).host_buffers -= 1;
    }
}

impl ResourceImpl for FakeHostBuffer {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn info(&self) -> &ResourceInfo {
        &self.info
    }
    fn host_memory(&self) -> bool {
        true
    }
    fn map(&self) -> Result<*mut u8> {
        Ok(self.block.ptr())
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.block.ptr().add(offset as usize), data.len()) };
        Ok(())
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        unsafe { std::ptr::copy_nonoverlapping(self.block.ptr().add(offset as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}
```

- [ ] **Step 5: Run** `cargo test -p compushady --lib`. Expected: all pass, the three new ones included.

- [ ] **Step 6: Write the GPU tests** (`crates/compushady/tests/cross_device.rs`):

```rust
//! Buffers and waits across devices (spec 2026-12-22-cross-device-design). Two GPUs where the
//! machine has them, else two devices of one GPU. COMPUSHADY_CROSS_DEVICE_RELAY=1 runs the same
//! tests through the relay, COMPUSHADY_TEST_DEBUG=1 under the validation layer.
#[path = "debug_common/mod.rs"]
mod debug_common;

use compushady::*;
use debug_common::*;

const WORDS: u32 = 1 << 16;
const A: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { o[d.x] = o[d.x] * 3 + d.x; }";
const B: &str = "RWStructuredBuffer<uint> o : register(u0); [numthreads(64, 1, 1)] void main(uint3 d : SV_DispatchThreadID) { uint v = o[d.x]; o[d.x] = (v ^ (v << 7)) + 12345; }";

fn after(v: u32, i: u32) -> u32 {
    let v = v.wrapping_mul(3).wrapping_add(i);
    (v ^ (v << 7)).wrapping_add(12345)
}

fn discover() -> Vec<Device> {
    if std::env::var("COMPUSHADY_TEST_BACKEND").is_ok_and(|b| b != "vulkan") {
        return Vec::new();
    }
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    let all = Device::discover_with(BackendKind::Vulkan, BackendOptions { debug, ..Default::default() }).unwrap_or_default();
    all.into_iter().filter(|d| d.capabilities().cross_device_buffers).collect()
}

/// (source, consumer): both orders of two hardware GPUs, else two devices of the first.
fn pairs() -> Vec<(Device, Device)> {
    let devices = discover();
    let gpus: Vec<_> = devices.iter().filter(|d| d.info().is_hardware).cloned().collect();
    let pairs = match (&gpus[..], &devices[..]) {
        ([a, b, ..], _) => vec![(a.clone(), b.clone()), (b.clone(), a.clone())],
        (_, [a, ..]) => {
            vec![(a.clone(), discover().swap_remove(0))]
        }
        _ => Vec::new(),
    };
    if pairs.is_empty() {
        println!("skipped: no device with cross-device buffers");
    }
    for (a, b) in &pairs {
        println!("{} -> {}", a.info().name, b.info().name);
    }
    pairs
}

fn shared(a: &Device, b: &Device, words: u32) -> (Buffer, Buffer) {
    let mut v = Device::create_cross_device_buffer(&[a, b], &BufferDesc { size: words as u64 * 4, stride: 4, ..Default::default() }).unwrap();
    let second = v.pop().unwrap();
    (v.pop().unwrap(), second)
}

fn compute(device: &Device, src: &str, uav: &Resource) -> Compute {
    device.create_compute(&shaders::hlsl(src, "main", "cs_6_0"), ComputeDesc { uav: &[uav], ..Default::default() }).unwrap()
}

fn words(b: &Buffer) -> Vec<u32> {
    b.readback(0, 0).unwrap().chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

fn own(device: &Device, heap_type: HeapType, size: u64) -> Buffer {
    device.create_buffer(BufferDesc { size, heap_type, stride: 4, ..Default::default() }).unwrap()
}

#[test]
fn shaders_copies_views_and_the_cpu() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        let init: Vec<u32> = (0..WORDS).map(|i| i * 7).collect();
        x.upload(&bytes(&init), 0).unwrap();
        // Blocking calls: no fence to wait for.
        compute(&a, A, &x).dispatch(WORDS / 64, 1, 1, &[]).unwrap();
        compute(&b, B, &y).dispatch(WORDS / 64, 1, 1, &[]).unwrap();
        let want: Vec<u32> = init.iter().zip(0..).map(|(v, i)| after(*v, i)).collect();
        assert!(words(&x) == want);
        // To VRAM and back into the shared memory at an offset, read by the other device.
        let vram = own(&b, HeapType::Default, WORDS as u64 * 4);
        y.copy_to(&vram, &CopyRegion::default()).unwrap();
        vram.copy_to(&y, &CopyRegion { size: 256, src_offset: 1024, dst_offset: 0, ..Default::default() }).unwrap();
        let rb = own(&a, HeapType::Readback, 256);
        x.copy_to(&rb, &CopyRegion { size: 256, ..Default::default() }).unwrap();
        assert_eq!(words(&rb), want[256..320]);
        // Uniform and typed reads.
        let mut typed = Device::create_cross_device_buffer(&[&a, &b], &BufferDesc { size: 256, format: Some(Format::R32_UINT), ..Default::default() }).unwrap();
        typed[0].upload(&bytes(&(1..65).collect::<Vec<u32>>()), 0).unwrap();
        let out = own(&b, HeapType::Default, 8);
        let src = "cbuffer C : register(b0) { uint4 c; }; Buffer<uint> t : register(t0); RWStructuredBuffer<uint> o : register(u0); [numthreads(1, 1, 1)] void main() { o[0] = c.z; o[1] = t[63]; }";
        let t = typed.pop().unwrap();
        b.create_compute(&shaders::hlsl(src, "main", "cs_6_0"), ComputeDesc { cbv: &[&t], srv: &[&t], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
        let rb = own(&b, HeapType::Readback, 8);
        out.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(words(&rb), [3, 64]);
        // The memory outlives the first device's buffer.
        drop(x);
        assert_eq!(y.map().unwrap().len(), WORDS as usize * 4);
        clean(&a);
        clean(&b);
    }
}

#[test]
fn not_a_ray_tracing_input() {
    for (a, b) in pairs() {
        if a.capabilities().raytracing {
            let (x, _y) = shared(&a, &b, 64);
            let geometry = [BlasGeometry::Aabbs { aabbs: &x, offset: 0, stride: 24, count: 1 }];
            assert!(matches!(a.create_blas(&geometry), Err(Error::Unsupported(_))));
        }
    }
}
```

- [ ] **Step 7: Run on 111** `gpu.sh`. Expected: fails (`pairs()` is empty while the capability is false, so make this visible: the output says "skipped"; the test proves nothing until step 8).

- [ ] **Step 8: Vulkan.** In `backend/vulkan/mod.rs`:
  - `chosen!`: append `external_memory_host,` after `conservative_raster,`.
  - In `choose`, after `timeline` is known:

```rust
            // System memory several devices import (spec 2026-12-22-cross-device).
            let external_memory_host = timeline && has(ash::ext::external_memory_host::NAME);
            if external_memory_host {
                for name in [ash::khr::external_memory::NAME, ash::ext::external_memory_host::NAME] {
                    if has(name) && !extensions.contains(&name) {
                        extensions.push(name);
                    }
                }
            }
```

    and `external_memory_host,` in the `Chosen` literal.
  - `Logical` gains `/// minImportedHostPointerAlignment; 0 without VK_EXT_external_memory_host.` `pub host_import_alignment: u64`, filled in `create_logical` with:

```rust
                host_import_alignment: if chosen.external_memory_host {
                    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
                    i.get_physical_device_properties2(self.physical, &mut props);
                    host.min_imported_host_pointer_alignment.max(1)
                } else {
                    0
                },
```

  - `capabilities`: `cross_device_buffers: l.as_ref().is_some_and(|l| l.host_import_alignment != 0),`
  - `DeviceImpl`:

```rust
    fn host_buffer_layout(&self, desc: &BufferDesc) -> Result<(u64, u64)> {
        VulkanResource::host_layout(&*self.logical()?, desc)
    }
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::build_buffer(self.logical()?, desc, None, None, Some(block))?))
    }
```

In `backend/vulkan/resource.rs`:
  - `Mapping` gains `host: Option<Arc<HostBlock>>` (`None` in `new`) and

```rust
    /// Memory imported from `block`: its address is the CPU's (imported host memory is not
    /// mapped), and it outlives the memory object, which its owner frees before dropping this.
    fn imported(memory: vk::DeviceMemory, block: &Arc<HostBlock>) -> Arc<Self> {
        Arc::new(Self { memory, ptr: Mutex::new(block.ptr() as usize), host: Some(block.clone()) })
    }
```

  - Move the usage expression of `build_buffer` into `fn buffer_usage(logical: &Logical, desc: &BufferDesc, host: bool) -> vk::BufferUsageFlags`, where `host` leaves out `ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_KHR` and `MICROMAP_BUILD_INPUT_READ_ONLY_EXT` but keeps `SHADER_DEVICE_ADDRESS` (indirect ray dispatches read arguments by address).
  - `build_buffer` takes a last parameter `host: Option<&Arc<HostBlock>>` (`None` from `new_buffer` and `import_buffer`); `external` becomes:

```rust
        let external = match (import, host) {
            (Some(s), _) => Some(import_type(s)?),
            (None, Some(_)) => Some(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT),
            (None, None) => desc.shared.then_some(EXPORT_TYPE),
        };
```

    `needed` is IMPORTABLE when `import.is_some() || host.is_some()`, and the attachment starts with:

```rust
            match (external, host) {
                (_, Some(block)) => res.attach_host(req, block)?,
```

    followed by today's two arms, matched on `(Some(handle_type), None)` and `(None, None)`.
  - New functions:

```rust
    /// What `DeviceImpl::host_buffer_layout` returns: a driver may need more than the buffer's size.
    pub(crate) fn host_layout(logical: &Logical, desc: &BufferDesc) -> Result<(u64, u64)> {
        let mut external = vk::ExternalMemoryBufferCreateInfo::default().handle_types(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let info = super::sharing(vk::BufferCreateInfo::default(), logical.concurrent()).size(desc.size).usage(buffer_usage(logical, desc, true)).push_next(&mut external);
        let buffer = unsafe { logical.device.create_buffer(&info, None) }.map_err(|e| Error::Buffer(format!("unable to create vulkan Buffer: {e}")))?;
        let size = unsafe { logical.device.get_buffer_memory_requirements(buffer) }.size;
        unsafe { logical.device.destroy_buffer(buffer, None) };
        Ok((size, logical.host_import_alignment))
    }

    /// Import `block` as this buffer's memory.
    fn attach_host(&mut self, req: vk::MemoryRequirements, block: &Arc<HostBlock>) -> Result<()> {
        use vk::ExternalMemoryHandleTypeFlags as T;
        let l = self.logical.clone();
        let mut props = vk::MemoryHostPointerPropertiesEXT::default();
        // ash 0.38 has no wrapper for this one: the raw function.
        let host = ash::ext::external_memory_host::Device::new(&l.instance.instance, &l.device);
        unsafe { (host.fp().get_memory_host_pointer_properties_ext)(host.device(), T::HOST_ALLOCATION_EXT, block.ptr().cast(), &mut props) }
            .result()
            .map_err(|e| Error::Buffer(format!("the driver imports no system memory: {e}")))?;
        // Coherent, cached where there is such a type: Readback's choice.
        let bits = req.memory_type_bits & props.memory_type_bits;
        let index = *l.memory_types(bits, HeapType::Readback).first().ok_or_else(|| Error::Buffer("no coherent vulkan memory type for imported system memory".into()))?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default().handle_type(T::HOST_ALLOCATION_EXT).host_pointer(block.ptr().cast());
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let info = address_flags(&l, vk::MemoryAllocateInfo::default().allocation_size(block.size()).memory_type_index(index), &mut flags).push_next(&mut import);
        let memory = l.allocate_memory(&info).map_err(|e| Error::Buffer(format!("unable to import system memory: {e}")))?;
        self.owned_memory = memory;
        self.memory = memory;
        self.mapping = Some(Mapping::imported(memory, block));
        Ok(())
    }
```

  - `ResourceImpl for VulkanResource`: `fn host_memory(&self) -> bool { self.mapping.as_ref().is_some_and(|m| m.host.is_some()) }`.

- [ ] **Step 9: Run** locally `cargo test -p compushady --lib`, `cargo clippy -p compushady --all-targets` and `cargo check -p compushady --no-default-features --features d3d12` (adjust to the crate's feature names) at the same time; then `gpu.sh` on 111. Expected: both pairs print both GPU names, no "skipped", everything passes, no validation reports.

- [ ] **Step 10: Commit** `git commit -m "Cross-device buffers: one block of RAM as a buffer of several GPUs (Vulkan)"` with exactly the files above.

---

### Task 2: Waiting for another device's fence

**Files:**
- Create: `crates/compushady/src/backend/vulkan/cross.rs`
- Modify: `queue.rs` (`Queue::wait`, 178-195), `queue/tests.rs` (last lines of the wait test, ~713), `fence.rs`, `backend/mod.rs` (`FenceImpl`, `SignaledFence`, `DeviceImpl`), `backend/vulkan/mod.rs`, `backend/vulkan/timeline.rs`, `fake.rs`, `tests/cross_device.rs`

**Interfaces:**
- Consumes: Task 1's `pairs`, `shared`, `compute`, `words`, `after`, `own` test helpers.
- Produces: `Queue::wait(&Fence)` for any device's fence; `FenceImpl::as_any(&self) -> Option<&dyn Any>`; `DeviceImpl::queue_wait_foreign(&self, q: QueueIndex, fence: &dyn FenceImpl) -> Result<()>`.

- [ ] **Step 1: Change the unit test.** Replace the "A fence of another device" lines of `queue/tests.rs` with:

```rust
    // A fence of another device goes to the backend, which decides (also when it is done).
    let (other, _) = fake_queues(2);
    let (x, y) = (buffer(&other), buffer(&other));
    let foreign = submit_copy(&other, QueueKind::Main, &x, &y);
    device.queue(QueueKind::Compute).wait(&foreign).unwrap();
    assert_eq!(log.lock().unwrap().foreign_waits, [(1, 0, 1)]);
    submit_copy(&device, QueueKind::Compute, &h, &k);
    assert_eq!(last_waits(&log), [], "not a wait of this device's own queues");
    log.lock().unwrap().no_foreign = true;
    assert!(matches!(device.queue(QueueKind::Compute).wait(&foreign), Err(Error::Unsupported(_))));
```

- [ ] **Step 2: Run** `cargo test -p compushady --lib queue`. Expected: compile error, no `foreign_waits`.

- [ ] **Step 3: The core.** `FenceImpl` gains:

```rust
    /// The backend's own type, for its `DeviceImpl::queue_wait_foreign`.
    fn as_any(&self) -> Option<&dyn Any> {
        None
    }
```

`SignaledFence`, `VulkanFence` and `FakeFence` return `Some(self)`. `DeviceImpl`, after `queue_signal_fence`:

```rust
    /// Make the later work of queue `q` wait on the GPU for `fence`, of another device and maybe
    /// another backend. Never blocks; a lost source device releases the queue.
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn FenceImpl) -> Result<()> {
        let _ = (q, fence);
        Err(crate::Error::Unsupported(format!("waiting for another device's fence on the {} backend", self.backend().name())))
    }
```

`Fence`: `/// The backend's fence.` `pub(crate) fn work(&self) -> &dyn FenceImpl { self.inner.as_ref() }`. `Queue::wait` becomes:

```rust
    /// Make later work on this queue wait on the GPU for `fence`; the CPU does not wait.
    ///
    /// A fence of another queue of the same device: later list submissions wait. Never needed
    /// for what the core tracks (resources used by command lists); it orders work it cannot
    /// see, such as data written through a mapped buffer that another queue's lists read. A
    /// fence of this queue, or of work already done, needs nothing.
    ///
    /// A fence of another device (Vulkan, both sides; `Error::Unsupported` elsewhere): later
    /// lists and blocking calls wait. Always needed before using what the other device wrote to
    /// a [`Device::create_cross_device_buffer`]. If that device is lost the queue goes on, with
    /// whatever is in the memory, and the loss is reported by the fence and its device.
    pub fn wait(&self, fence: &Fence) -> Result<()> {
        self.device.alive()?;
        let queue = self.device.queue_index(self.kind);
        if !fence.of(&self.device) {
            return self.device.observe(self.device.inner.queue_wait_foreign(queue, fence.work()));
        }
        let Some((on, value)) = fence.point() else { return Ok(()) };
        if on != queue {
            self.device.state.lock().unwrap_or_else(|e| e.into_inner()).store_wait(queue, on, value);
        }
        Ok(())
    }
```

Fake: `Log` gains `foreign_waits: Vec<(QueueIndex, QueueIndex, u64)>` and `no_foreign: bool`;

```rust
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn FenceImpl) -> Result<()> {
        let mut log = self.log.lock().unwrap();
        if log.no_foreign {
            return Err(Error::Unsupported("foreign fences".into()));
        }
        let f = fence.as_any().and_then(|f| f.downcast_ref::<FakeFence>()).unwrap();
        log.foreign_waits.push((q, f.queue, f.value));
        Ok(())
    }
```

- [ ] **Step 4: Run** `cargo test -p compushady --lib`. Expected: pass.

- [ ] **Step 5: Write the GPU tests**, appended to `tests/cross_device.rs`:

```rust
/// `rounds` of A on `a` then B on `b`, each queue waiting for the other's last fence.
fn ping_pong(a: &Device, b: &Device, x: &Buffer, y: &Buffer, rounds: u32) -> Fence {
    let (ca, cb) = (compute(a, A, x), compute(b, B, y));
    let (qa, qb) = (a.queue(QueueKind::Main), b.queue(QueueKind::Main));
    let mut last: Option<Fence> = None;
    for _ in 0..rounds {
        if let Some(f) = &last {
            qa.wait(f).unwrap();
        }
        qb.wait(&ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap()).unwrap();
        last = Some(cb.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap());
    }
    last.unwrap()
}

fn expected(rounds: u32) -> Vec<u32> {
    (0..WORDS).map(|i| (0..rounds).fold(0, |v, _| after(v, i))).collect()
}

#[test]
fn a_thousand_round_trips() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        // Under validation the sheer count only costs time.
        let rounds = if std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1") { 100 } else { 1000 };
        ping_pong(&a, &b, &x, &y, rounds).wait().unwrap();
        assert!(words(&x) == expected(rounds));
        clean(&a);
        clean(&b);
    }
}

#[test]
fn blocking_calls_lists_and_recorded_lists_wait() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        let (ca, cb) = (compute(&a, A, &x), compute(&b, B, &y));
        let q = b.queue(QueueKind::Main);
        let mut list = b.create_reusable_command_list().unwrap();
        list.dispatch(&cb, WORDS / 64, 1, 1, &[]).unwrap();
        let recorded = list.finish().unwrap();
        for round in 0..3 {
            let f = ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            q.wait(&f).unwrap();
            match round {
                0 => cb.dispatch(WORDS / 64, 1, 1, &[]).unwrap(),
                1 => {
                    let mut list = b.create_command_list().unwrap();
                    list.dispatch(&cb, WORDS / 64, 1, 1, &[]).unwrap();
                    b.submit(list).unwrap().wait().unwrap();
                }
                _ => b.submit_recorded(&recorded).unwrap().wait().unwrap(),
            }
            assert!(words(&y) == expected(round + 1), "round {round}");
            // A finished fence of another device adds nothing and is accepted.
            q.wait(&f).unwrap();
        }
        clean(&a);
        clean(&b);
    }
}

/// The source queue itself waits for a CPU signal: a SYNC_FD cannot be exported, so this takes
/// the relay; the caller and the destructors must not block meanwhile.
#[test]
fn a_source_that_waits_for_the_cpu() {
    for (a, b) in pairs().into_iter().filter(|(a, _)| a.capabilities().shared_fences) {
        for kind in [QueueKind::Main, QueueKind::Compute] {
            let (x, y) = shared(&a, &b, WORDS);
            let (ca, cb) = (compute(&a, A, &x), compute(&b, B, &y));
            let gate = a.create_shared_fence(0).unwrap();
            a.queue(kind).wait_shared(&gate, 1).unwrap();
            // With `Compute`, the main queue's work waits through the compute queue's.
            let mut list = a.create_command_list_for(kind).unwrap();
            list.dispatch(&ca, WORDS / 64, 1, 1, &[]).unwrap();
            let first = a.queue(kind).submit(list).unwrap();
            a.queue(QueueKind::Main).wait(&first).unwrap();
            let f = ca.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            b.queue(QueueKind::Main).wait(&f).unwrap();
            let done = cb.dispatch_submit(WORDS / 64, 1, 1, &[]).unwrap();
            drop(own(&b, HeapType::Default, 64)); // a destructor waits only for earlier work
            std::thread::sleep(std::time::Duration::from_millis(20));
            assert!(!f.is_done() && !done.is_done());
            gate.signal(1).unwrap();
            done.wait().unwrap();
            let want: Vec<u32> = (0..WORDS).map(|i| after(i, i)).collect(); // A gives i, then A and B
            assert!(words(&y) == want, "{kind:?}");
            clean(&a);
            clean(&b);
        }
    }
}

#[test]
fn dropped_while_in_use() {
    for (a, b) in pairs() {
        let (x, y) = shared(&a, &b, WORDS);
        // The buffers' last handles, the fences and the pipelines go while the GPUs work.
        ping_pong(&a, &b, &x, &y, 50);
        drop((x, y));
        clean(&a);
        clean(&b);
        for first in [0, 1] {
            let (x, y) = shared(&a, &b, WORDS);
            let _ = ping_pong(&a, &b, &x, &y, 50);
            let map = if first == 0 { y.map().unwrap() } else { x.map().unwrap() };
            drop((x, y));
            drop(map);
        }
        // Whole devices: opened here, so that these are the last handles.
        let mut fresh = discover();
        let find = |list: &mut Vec<Device>, name: &str| list.iter().position(|d| d.info().name == name).map(|i| list.swap_remove(i));
        for source_first in [true, false] {
            if fresh.len() < 2 {
                fresh = discover();
                fresh.extend(discover());
            }
            let (Some(a), Some(b)) = (find(&mut fresh, &a.info().name), find(&mut fresh, &b.info().name)) else { panic!("the devices are gone") };
            let (x, y) = shared(&a, &b, WORDS);
            let last = ping_pong(&a, &b, &x, &y, 50);
            if source_first {
                drop((x, a));
                last.wait().unwrap();
                assert!(words(&y) == expected(50));
            } else {
                drop((last, y, b));
                a.wait_idle().unwrap();
            }
            fresh.clear();
        }
    }
}

/// Threads that wait in opposite directions: no deadlock (10 s), right results.
#[test]
fn opposite_directions_at_once() {
    for (a, b) in pairs().into_iter().take(1) {
        let (done, finished) = std::sync::mpsc::channel();
        for (a, b) in [(a.clone(), b.clone()), (b, a)] {
            let done = done.clone();
            std::thread::spawn(move || {
                let (x, y) = shared(&a, &b, WORDS);
                ping_pong(&a, &b, &x, &y, 200).wait().unwrap();
                done.send(words(&y) == expected(200)).unwrap();
            });
        }
        for _ in 0..2 {
            assert!(finished.recv_timeout(std::time::Duration::from_secs(10)).expect("deadlock or a panic"));
        }
    }
}
```

- [ ] **Step 6: Run on 111** `gpu.sh`. Expected: the new tests fail with `Unsupported`.

- [ ] **Step 7: Vulkan state.** In `backend/vulkan/mod.rs`: `mod cross;`; `Inflight` gains `/// Semaphores of waits across devices, destroyed once their batch is done.` `retired: Vec<cross::Retired>`; `Queue` gains

```rust
    /// The relay thread of waits for this queue's fences by other devices (`cross.rs`).
    relay: Mutex<Option<std::sync::mpsc::Sender<cross::Job>>>,
    /// A command buffer holding one full barrier, from `pool`, submitted any number of times
    /// (`cross.rs`).
    barrier: std::sync::OnceLock<vk::CommandBuffer>,
```

initialised with `Mutex::default()` and `OnceLock::new()`. In `Logical::drop`, in the loop that takes each `inflight`: `for r in inflight.retired { self.device.destroy_semaphore(r.semaphore, None); }` (no relay job is left: each holds this `Logical`). `DeviceImpl`:

```rust
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn super::FenceImpl) -> Result<()> {
        match fence.as_any() {
            Some(f) if f.is::<super::SignaledFence>() => Ok(()),
            Some(f) if f.is::<VulkanFence>() => self.logical()?.wait_foreign(q, f.downcast_ref().unwrap()),
            _ => Err(Error::Unsupported("waiting on Vulkan for a fence of another backend".into())),
        }
    }
```

- [ ] **Step 8: Write `backend/vulkan/cross.rs`:**

```rust
//! A queue waits for the fence of another Vulkan device, of any vendor (spec
//! docs/superpowers/specs/2026-12-22-cross-device-design.md, "The wait").
//!
//! Direct: the source queue signals a binary semaphore, handed over as a SYNC_FD. Relay: a
//! thread waits for the source and signals a timeline semaphore of the waiting device. Either
//! way a batch on the waiting queue waits for the semaphore and signals the queue's own timeline,
//! which the next submission waits for (as `queue_wait_fence`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{SendError, Sender, channel};
use std::sync::{Arc, OnceLock};

use ash::vk;

use super::{Inflight, Logical, Queue, VulkanFence, submit_err, vkerr};
use crate::backend::QueueIndex;
use crate::{Error, Result};

/// A semaphore to destroy once `value` of its queue's timeline is reached and, for a relay's,
/// once the thread's signal call has returned.
pub(crate) struct Retired {
    value: u64,
    pub(crate) semaphore: vk::Semaphore,
    signaled: Option<Arc<AtomicBool>>,
}

/// A relay's work: once `source`'s queue reaches `value` (or the device is lost), signal
/// `semaphore` of `target`.
pub(crate) struct Job {
    source: Arc<Logical>,
    queue: QueueIndex,
    value: u64,
    target: Arc<Logical>,
    semaphore: vk::Semaphore,
    signaled: Arc<AtomicBool>,
}

impl Job {
    fn run(self) {
        // An error is a lost source: its own fences report it, and the target must not hang.
        let _ = self.source.wait_value(self.queue, self.value);
        let info = vk::SemaphoreSignalInfo::default().semaphore(self.semaphore).value(1);
        if let Err(e) = unsafe { self.target.device.signal_semaphore(&info) } {
            log::warn!("compushady: a wait for another device could not be released: {e}");
        }
        self.signaled.store(true, Ordering::Release);
    }
}

/// COMPUSHADY_CROSS_DEVICE_RELAY=1: never the direct route (tests).
fn relay_forced() -> bool {
    static FORCED: OnceLock<bool> = OnceLock::new();
    *FORCED.get_or_init(|| std::env::var("COMPUSHADY_CROSS_DEVICE_RELAY").is_ok_and(|v| v == "1"))
}

impl Queue {
    /// The queue's relay thread, started on first use. One per source queue: its fences complete
    /// in order, so a job never waits behind one that needs it to run first. It ends with the
    /// queue's device.
    fn relay(&self) -> Result<Sender<Job>> {
        let mut relay = self.relay.lock().unwrap_or_else(|e| e.into_inner());
        if relay.is_none() {
            let (sender, jobs) = channel::<Job>();
            std::thread::Builder::new()
                .name("compushady-relay".into())
                .spawn(move || jobs.into_iter().for_each(Job::run))
                .map_err(|e| Error::Backend(format!("unable to start the thread that relays waits between devices: {e}")))?;
            *relay = Some(sender);
        }
        Ok(relay.as_ref().unwrap().clone())
    }
}

impl Logical {
    /// Queue `q`'s later submissions wait for `fence`, of another device.
    pub(crate) fn wait_foreign(self: &Arc<Self>, q: QueueIndex, fence: &VulkanFence) -> Result<()> {
        if self.queue(q).timeline.is_none() {
            return Err(Error::Unsupported("waiting for another device without timeline semaphores".into()));
        }
        if fence.logical.value_done(fence.queue, fence.value) {
            return Ok(());
        }
        #[cfg(unix)]
        if !relay_forced() && self.sync_fd(vk::ExternalSemaphoreFeatureFlags::IMPORTABLE) {
            match fence.logical.export_sync_fd(fence.queue) {
                Some(None) => return Ok(()),
                Some(Some(fd)) => {
                    if let Some(semaphore) = self.import_sync_fd(fd) {
                        return self.wait_batch(q, semaphore, None);
                    }
                }
                None => {}
            }
        }
        let relay = fence.logical.queue(fence.queue).relay()?;
        let mut timeline = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
        let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline), None) }.map_err(vkerr)?;
        let signaled = Arc::new(AtomicBool::new(false));
        self.wait_batch(q, semaphore, Some(signaled.clone()))?;
        let job = Job { source: fence.logical.clone(), queue: fence.queue, value: fence.value, target: self.clone(), semaphore, signaled };
        // The thread outlives every sender; were it gone, the wait must still end.
        if let Err(SendError(job)) = relay.send(job) {
            job.run();
        }
        Ok(())
    }

    /// Submit to queue `q` a barrier that waits for `semaphore` (a relay's timeline to reach 1
    /// with `signaled`, else a binary one) and signals the queue's timeline. Takes the semaphore
    /// over, also when it fails.
    ///
    /// The barrier makes what the other device wrote visible here: to this one it is a write of
    /// the host, made after the submissions' own implicit host barrier.
    fn wait_batch(&self, q: QueueIndex, semaphore: vk::Semaphore, signaled: Option<Arc<AtomicBool>>) -> Result<()> {
        let queue = self.queue(q);
        let own = queue.timeline.expect("checked by wait_foreign");
        let _queue = queue.lock_cmd();
        let mut inflight = queue.inflight.lock().unwrap();
        self.reap(queue, &mut inflight);
        let next = inflight.value + 1;
        let submitted = (|| -> Result<()> {
            if self.validation && self.driver_lost() {
                return Err(submit_err(vk::Result::ERROR_DEVICE_LOST));
            }
            let cmds = [self.barrier(queue)?];
            let mut waits = vec![semaphore];
            let mut wait_values = vec![signaled.is_some() as u64];
            if let Some(v) = inflight.sparse_wait {
                waits.push(own);
                wait_values.push(v);
            }
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let (signals, signal_values) = ([own], [next]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds).wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
            let _q = self.queue_lock_for(queue.queue);
            unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }.map_err(submit_err)
        })();
        if let Err(e) = submitted {
            unsafe { self.device.destroy_semaphore(semaphore, None) };
            return Err(e);
        }
        inflight.value = next;
        inflight.sparse_wait = Some(next);
        if signaled.is_some() {
            // Destructors do not wait for it (`wait_idle_all`), and no SYNC_FD is exported behind it.
            inflight.external.push((next, semaphore, 1));
        }
        inflight.retired.push(Retired { value: next, semaphore, signaled });
        Ok(())
    }

    /// `queue`'s barrier command buffer. The caller holds the queue's mutex, which guards its pool.
    fn barrier(&self, queue: &Queue) -> Result<vk::CommandBuffer> {
        if let Some(&cmd) = queue.barrier.get() {
            return Ok(cmd);
        }
        let d = &self.device;
        unsafe {
            let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(queue.pool).command_buffer_count(1)).map_err(vkerr)?[0];
            let recorded = d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)).and_then(|_| {
                super::full_barrier(d, cmd);
                d.end_command_buffer(cmd)
            });
            if let Err(e) = recorded {
                d.free_command_buffers(queue.pool, &[cmd]);
                return Err(vkerr(e));
            }
            Ok(*queue.barrier.get_or_init(|| cmd))
        }
    }

    /// Destroy the retired semaphores of `queue` whose batches are done.
    fn reap(&self, queue: &Queue, inflight: &mut Inflight) {
        let completed = queue.completed(&self.device);
        let done = |r: &Retired| r.value <= completed && r.signaled.as_ref().is_none_or(|s| s.load(Ordering::Acquire));
        let (dead, alive): (Vec<_>, Vec<_>) = std::mem::take(&mut inflight.retired).into_iter().partition(done);
        inflight.retired = alive;
        for r in dead {
            inflight.external.retain(|&(_, s, _)| s != r.semaphore);
            unsafe { self.device.destroy_semaphore(r.semaphore, None) };
        }
    }
}

#[cfg(unix)]
mod sync_fd {
    use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};

    use super::*;

    const SYNC_FD: vk::ExternalSemaphoreHandleTypeFlags = vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD;

    impl Logical {
        /// Binary semaphores do `feature` (exportable, importable) as SYNC_FD.
        pub(super) fn sync_fd(&self, feature: vk::ExternalSemaphoreFeatureFlags) -> bool {
            if !self.external_semaphore {
                return false;
            }
            let info = vk::PhysicalDeviceExternalSemaphoreInfo::default().handle_type(SYNC_FD);
            let mut props = vk::ExternalSemaphoreProperties::default();
            unsafe { self.instance.instance.get_physical_device_external_semaphore_properties(self.physical, &info, &mut props) };
            props.external_semaphore_features.contains(feature)
        }

        /// A SYNC_FD of the completion of everything submitted to queue `q` so far (which may be
        /// a little more than the fence waited for). `Some(None)`: done already. `None`: not
        /// possible now, use the relay: SYNC_FD export needs every signal the work depends on to
        /// be submitted, which a pending wait for a shared fence or a relay is not.
        pub(super) fn export_sync_fd(&self, q: QueueIndex) -> Option<Option<OwnedFd>> {
            if !self.sync_fd(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE) {
                return None;
            }
            let queue = self.queue(q);
            let own = queue.timeline?;
            // Held throughout: no work that waits for something newer joins the queue meanwhile.
            let _queue = queue.lock_cmd();
            // Every queue's, as this one's work may wait for another's.
            let pending = self.queues.iter().any(|other| {
                let mut inflight = other.inflight.lock().unwrap();
                inflight.external.retain(|&(_, s, v)| unsafe { self.device.get_semaphore_counter_value(s) }.is_ok_and(|now| now < v));
                !inflight.external.is_empty()
            });
            if pending || (self.validation && self.driver_lost()) {
                return None;
            }
            let mut inflight = queue.inflight.lock().unwrap();
            self.reap(queue, &mut inflight);
            let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(SYNC_FD);
            let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut export), None) }.ok()?;
            let next = inflight.value + 1;
            // Sparse bindings are not in submission order: wait, or the timeline could go back.
            let (waits, wait_values): (Vec<_>, Vec<_>) = inflight.sparse_wait.iter().map(|&v| (own, v)).unzip();
            let stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; waits.len()];
            let (signals, signal_values) = ([semaphore, own], [0, next]);
            let mut values = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
            let submit = [vk::SubmitInfo::default().wait_semaphores(&waits).wait_dst_stage_mask(&stages).signal_semaphores(&signals).push_next(&mut values)];
            let submitted = {
                let _q = self.queue_lock_for(queue.queue);
                unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }
            };
            if submitted.is_err() {
                unsafe { self.device.destroy_semaphore(semaphore, None) };
                return None;
            }
            inflight.value = next;
            let info = vk::SemaphoreGetFdInfoKHR::default().semaphore(semaphore).handle_type(SYNC_FD);
            let fd = unsafe { ash::khr::external_semaphore_fd::Device::new(&self.instance.instance, &self.device).get_semaphore_fd(&info) };
            inflight.retired.push(Retired { value: next, semaphore, signaled: None });
            // SAFETY: a new descriptor, ours; -1 is an already signaled one.
            fd.ok().map(|fd| (fd >= 0).then(|| unsafe { OwnedFd::from_raw_fd(fd) }))
        }

        /// A binary semaphore that waits for `fd`, which is closed or taken over.
        pub(super) fn import_sync_fd(&self, fd: OwnedFd) -> Option<vk::Semaphore> {
            let semaphore = unsafe { self.device.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.ok()?;
            let info = vk::ImportSemaphoreFdInfoKHR::default().semaphore(semaphore).flags(vk::SemaphoreImportFlags::TEMPORARY).handle_type(SYNC_FD).fd(fd.as_raw_fd());
            match unsafe { ash::khr::external_semaphore_fd::Device::new(&self.instance.instance, &self.device).import_semaphore_fd(&info) } {
                Ok(()) => {
                    let _ = fd.into_raw_fd(); // Vulkan's now
                    Some(semaphore)
                }
                Err(_) => {
                    unsafe { self.device.destroy_semaphore(semaphore, None) };
                    None
                }
            }
        }
    }
}
```

The relay route also covers a target whose driver has no `SYNC_FD` and every Windows driver. Lock order here is the crate's: a queue's mutex, then `inflight`; other queues' `inflight` are taken and released one at a time, before this queue's.

- [ ] **Step 9: Run** `cargo test -p compushady --lib` and `cargo clippy -p compushady --all-targets` locally at the same time, then `gpu.sh` on 111. Expected: all four combinations pass, both GPU pairs, no validation reports. For a failure use superpowers:systematic-debugging; do not raise time limits or lower rounds to make it pass.

- [ ] **Step 10: Check for regressions on 111**: `cargo test -p compushady --test shared_fence --test shared --test queues --test sync_validation --test native --test map --test buffer` with `COMPUSHADY_TEST_BACKEND=vulkan`, under the lock. Expected: as on main before this work (run it there too if anything fails).

- [ ] **Step 11: Commit** `git commit -m "Queue::wait takes another GPU's fence (Vulkan)"`.

---

### Task 3: C and Python

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs` (after `compushady_device_import_buffer`; doc of `compushady_queue_wait`), `python/compushady/_native.py`, `python/compushady/__init__.py`
- Create: `test/test_cross_device.py`

**Interfaces:**
- Consumes: `Device::create_cross_device_buffer`, `Capabilities::cross_device_buffers`.
- Produces: C `compushady_create_cross_device_buffer(devices, count, size, stride, format, buffers) -> i32`, `compushady_device_has_cross_device_buffers(device) -> u32`; Python `compushady.create_cross_device_buffer(size, devices, stride=0, format=0)`, `Device.has_cross_device_buffers`.

- [ ] **Step 1: Write the failing Python test:**

```python
import struct
import unittest

import compushady
from compushady import HEAP_UPLOAD, Buffer, Compute, QueueKind
from compushady.shaders import hlsl

ADD = """
RWStructuredBuffer<uint> data : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { data[id.x] = data[id.x] * 3 + id.x; }
"""


def pair():
    """Two GPUs, else two devices of one."""
    capable = [d for d in compushady.get_discovered_devices() if d.has_feature("cross_device_buffers")]
    gpus = [d for d in capable if d.is_hardware]
    if len(gpus) >= 2:
        return gpus[:2]
    for index, device in enumerate(compushady.get_discovered_devices()):
        if device in capable:
            return [device, compushady.open_device(index=index)]
    return None


class CrossDeviceTests(unittest.TestCase):
    def setUp(self):
        self.devices = pair()
        if self.devices is None:
            self.skipTest("no device with cross-device buffers")

    def test_round_trips(self):
        buffers = compushady.create_cross_device_buffer(4096, self.devices, stride=4)
        self.assertEqual([b.device for b in buffers], self.devices)
        shader = hlsl.compile(ADD)
        pipelines = [Compute(shader, uav=[b], device=b.device) for b in buffers]
        fence = None
        for turn in range(20):
            device = self.devices[turn % 2]
            if fence is not None:
                device.queue(QueueKind.MAIN).wait(fence)
            fence = pipelines[turn % 2].dispatch_submit(16, 1, 1)
        fence.wait()
        expected = []
        for i in range(1024):
            value = 0
            for _ in range(20):
                value = (value * 3 + i) & 0xFFFFFFFF
            expected.append(value)
        self.assertEqual(list(struct.unpack("<1024I", buffers[0].readback())), expected)

    def test_cpu(self):
        a, b = compushady.create_cross_device_buffer(256, self.devices)
        a.upload(b"hello", 8)
        self.assertEqual(bytes(b.map()[8:13]), b"hello")
        b.map()[8:13] = b"world"
        self.assertEqual(a.readback(5, 8), b"world")

    def test_errors(self):
        with self.assertRaises(ValueError):
            compushady.create_cross_device_buffer(256, self.devices[:1])
        with self.assertRaises(ValueError):
            compushady.create_cross_device_buffer(256, [self.devices[0], self.devices[0]])
        with self.assertRaises(compushady.BufferException):
            compushady.create_cross_device_buffer(0, self.devices)

    def test_feature(self):
        for device in compushady.get_discovered_devices():
            self.assertEqual(device.has_cross_device_buffers, device.has_feature("cross_device_buffers"))


if __name__ == "__main__":
    unittest.main()
```

- [ ] **Step 2: C.**

```rust
/// 1 when the device takes part in buffers several GPUs share
/// (`Capabilities::cross_device_buffers`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_device_has_cross_device_buffers(device: *const CompushadyDevice) -> u32 {
    unsafe { device.as_ref() }.is_some_and(|d| d.0.capabilities().cross_device_buffers) as u32
}

/// One block of system RAM of `size` bytes as a buffer of each of the `count` devices: `buffers`
/// receives `count` resources in their order, or nothing on failure. Before a device uses what
/// another wrote, its queue must wait for that work's fence (`compushady_queue_wait`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_create_cross_device_buffer(
    devices: *const *const CompushadyDevice,
    count: usize,
    size: u64,
    stride: u32,
    format: u32,
    buffers: *mut *mut CompushadyResource,
) -> i32 {
    guard(|| {
        if devices.is_null() || buffers.is_null() {
            return Err(value_error("NULL devices or buffers".into()));
        }
        let list = unsafe { slice::from_raw_parts(devices, count) }.iter().map(|d| unsafe { obj(*d) }.map(|d| &d.0)).collect::<Result<Vec<_>, _>>()?;
        let desc = cs::BufferDesc { size, stride, format: (format > 0).then_some(cs::Format(format)), ..Default::default() };
        for (i, r) in cs::Device::create_cross_device_buffer(&list, &desc).check()?.into_iter().enumerate() {
            unsafe { out(buffers.add(i), CompushadyResource(r))? };
        }
        Ok(())
    })
}
```

Rewrite the doc of `compushady_queue_wait`: a fence of another device makes later lists and blocking calls wait (Vulkan on both sides, else `COMPUSHADY_ERROR_UNSUPPORTED`). Add a Rust test beside `shared_fences_round_trip`: NULL arrays and a NULL device inside the array give `COMPUSHADY_ERROR_VALUE`, one device gives `COMPUSHADY_ERROR_VALUE`, and `buffers` stays NULL.

- [ ] **Step 3: Python.** In `_native.py`, beside the shared memory signatures:

```python
_sig("compushady_device_has_cross_device_buffers", [_vp], _u32)
_sig("compushady_create_cross_device_buffer", [ctypes.POINTER(_vp), _usize, _u64, _u32, _u32, ctypes.POINTER(_vp)])
```

after `_create`:

```python
def create_cross_device_buffer(devices, size, stride=0, format=0):
    """One ``Resource`` per device over the same system memory."""
    count = len(devices)
    handles = (_vp * max(count, 1))(*[d._as_parameter_ for d in devices])
    out = (_vp * max(count, 1))()
    _check(_lib.compushady_create_cross_device_buffer(handles, count, size, stride, format, out))
    return [Resource(out[i], None) for i in range(count)]
```

in `Device`:

```python
    @property
    def has_cross_device_buffers(self):
        """The device takes part in ``create_cross_device_buffer``
        (``Capabilities::cross_device_buffers``): Vulkan with VK_EXT_external_memory_host."""
        return bool(_lib.compushady_device_has_cross_device_buffers(self))
```

and in `Queue.wait` the docstring:

```python
        """Make later work on this queue wait on the GPU for ``fence``; the CPU does not wait.
        From another queue of the device: never needed for what command lists use; it orders
        work compushady cannot see, such as data written through a mapped buffer. From another
        device (Vulkan on both sides, else NotImplementedError): always needed before using what
        that device wrote to a ``create_cross_device_buffer``."""
```

In `__init__.py`, after `import_shared_texture`:

```python
def create_cross_device_buffer(size, devices, stride=0, format=0):
    """One block of system RAM as a ``Buffer`` of each of ``devices`` (two or more, of any
    vendor, each with ``has_cross_device_buffers``), in their order: what one GPU writes, the
    others and the CPU (``map``, ``upload``, ``readback``) read with no copy.

    compushady cannot see that the buffers are the same memory. Before a device uses what
    another wrote, make its queue wait for that work, or it may read old data::

        fence = on_first.dispatch_submit(64, 64, 1)
        second.queue(QueueKind.MAIN).wait(fence)
        on_second.dispatch_submit(64, 64, 1)

    Every GPU access crosses the PCIe bus: copy the data to a ``Buffer`` of the device's own for
    shaders that read it many times. Acceleration structures are not built from these buffers."""
    from compushady._native import create_cross_device_buffer as create

    devices = list(devices)
    buffers = []
    for device, handle in zip(devices, create(devices, size, stride, format)):
        buffer = Buffer.__new__(Buffer)
        buffer.device = device
        buffer.heap = None
        buffer.shared = False
        buffer.handle = handle
        buffers.append(buffer)
    return buffers
```

- [ ] **Step 4: Run.** Locally `cargo test -p compushady-capi` (the new NULL test must not open a GPU: filter to it) and `python -m compileall python/compushady`. On 111 build the native library as the other Python tests there do, then under the lock run `python -m unittest test.test_cross_device test.test_shared test.test_queues test.test_map test.test_capi test.test_best_device` with `COMPUSHADY_BACKEND=vulkan`, and `test.test_cross_device` again with `COMPUSHADY_CROSS_DEVICE_RELAY=1`. Expected: pass, with `test_cross_device` not skipped.

- [ ] **Step 5: Commit** `git commit -m "Cross-device buffers in C and Python"`.

---

### Task 4: Documentation, example, measurements

**Files:**
- Modify: `README.md` (property list at ~297; new section after "Sharing GPU memory"), `crates/compushady/README.md` (new section after "Shared fences", before "Native handles"; the C API list), `docs/superpowers/specs/2026-12-22-cross-device-design.md` (results)
- Create: `examples/multi_gpu.py`

**Interfaces:**
- Consumes: `compushady.create_cross_device_buffer`, `Device.has_feature`, `Queue.wait`.

- [ ] **Step 1: Write `examples/multi_gpu.py`:**

```python
"""A Mandelbrot image rendered by two GPUs into one block of system RAM, against the faster GPU
alone. Usage: multi_gpu.py [iterations] [output.png]

Tiles go to whichever GPU is free. GPUs of different vendors round floating point differently, so
pixels near the set's edge can differ from one tile to the next."""
import struct
import sys
import time

import compushady
from compushady import HEAP_UPLOAD, Buffer, Compute
from compushady.shaders import hlsl

SIZE, ROWS = 2048, 64
TILES = SIZE // ROWS
SHADER = """
cbuffer Tile : register(b0) { uint size, first_row, iterations; };
RWStructuredBuffer<uint> image : register(u0);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 p = uint2(id.x, id.y + first_row);
    float2 c = float2(p) / size * float2(3.0, 2.4) - float2(2.2, 1.2), z = 0;
    uint n = 0;
    while (n < iterations && dot(z, z) < 4) { z = float2(z.x * z.x - z.y * z.y, 2 * z.x * z.y) + c; n++; }
    float t = n == iterations ? 0 : frac(log2(n + 1.0) / 6);
    uint3 rgb = uint3(255 * float3(t, t * t, sqrt(t)));
    image[p.y * size + p.x] = rgb.r | rgb.g << 8 | rgb.b << 16 | 0xff000000;
}
"""


class Renderer:
    def __init__(self, image, shader, iterations):
        self.device = image.device
        self.tiles = []
        for tile in range(TILES):
            params = Buffer(256, HEAP_UPLOAD, device=self.device)
            params.upload(struct.pack("<3I", SIZE, tile * ROWS, iterations))
            self.tiles.append(Compute(shader, cbv=[params], uav=[image], device=self.device))
        self.running = []
        self.seconds = None  # per tile, a moving average

    def start(self, tile):
        self.running.append((self.tiles[tile].dispatch_submit(SIZE // 8, ROWS // 8, 1), time.perf_counter()))

    def collect(self):
        while self.running and self.running[0][0].done:
            took = (time.perf_counter() - self.running.pop(0)[1]) / (len(self.running) + 1)
            self.seconds = took if self.seconds is None else (self.seconds + took) / 2


def render(renderers):
    """Seconds to render every tile, and how many each renderer took."""
    todo, taken = list(range(TILES)), [0] * len(renderers)
    begin = time.perf_counter()
    while todo or any(r.running for r in renderers):
        for i, r in enumerate(renderers):
            r.collect()
            # A slow GPU stops when the others would finish what is left before its next tile.
            rest = [o.seconds for o in renderers if o is not r and o.seconds]
            too_slow = r.seconds and rest and r.seconds > min(rest) * (len(todo) + 1)
            if todo and len(r.running) < 2 and not too_slow:
                r.start(todo.pop())
                taken[i] += 1
        time.sleep(0)
    return time.perf_counter() - begin, taken


def main():
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    devices = [d for d in compushady.get_discovered_devices() if d.is_hardware and d.has_feature("cross_device_buffers")][:2]
    if len(devices) < 2:
        sys.exit("this example needs two GPUs with cross-device buffers (Vulkan)")
    images = compushady.create_cross_device_buffer(SIZE * SIZE * 4, devices, stride=4)
    shader = hlsl.compile(SHADER)
    renderers = [Renderer(image, shader, iterations) for image in images]
    render(renderers)  # warm up
    alone = [min(render([r])[0] for _ in range(3)) for r in renderers]
    for r, seconds in zip(renderers, alone):
        print("{0}: {1:.0f} ms".format(r.device.name, seconds * 1000))
    both, taken = min(render(renderers) for _ in range(3))
    print("both: {0:.0f} ms, {1:.2f} times the faster one, tiles {2}".format(both * 1000, min(alone) / both, taken))
    if len(sys.argv) > 2:
        from PIL import Image

        # The CPU reads the same memory: every fence is done.
        Image.frombuffer("RGBA", (SIZE, SIZE), images[0].map(), "raw", "RGBA", 0, 1).save(sys.argv[2])


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run it on 111** under the lock: `python examples/multi_gpu.py 20000 /var/tmp/roberto-compushady-crossdev/two.png`. Expected: both GPUs take tiles and "both" beats the faster one (the probe's CPU-side split gave 1.47 to 1.49). Look at the image. If it does not, find out why before documenting any number.

- [ ] **Step 3: Measure the hand-over** with a throwaway script (not committed), three runs of about 10 s for each of 8 MiB AMD to NVIDIA and back: (a) `copy_to` into the shared buffer, `Queue.wait`, `copy_to` out of it into VRAM; (b) today's way: `copy_to` a Readback buffer, `fence.wait()`, `upload` into an Upload buffer of the other device, `copy_to`. Report GB/s and the CPU time per round. Add the numbers to the spec under "What was measured", labelled as compushady results with driver versions, whichever way they come out.

- [ ] **Step 4: Documentation.** `README.md`: `* \`has_cross_device_buffers\`: True if the device can take part in [buffers several GPUs share](#several-gpus-one-buffer)` in the property list; a section `### Several GPUs, one buffer` with: what it does and needs (Vulkan, `VK_EXT_external_memory_host`), the four-line Python example of `create_cross_device_buffer`'s docstring, the rule that the program must call `wait`, the CPU side (`map`, `upload`, `readback` after waiting), the PCIe cost with the measured numbers and the advice to copy to VRAM, the refusals (textures, sparse, heaps, ray tracing inputs), lost devices, and a link to the example. `crates/compushady/README.md`: the same in Rust plus the C names.

- [ ] **Step 5: Final checks.** At the same time: `cargo test -p compushady --lib`, `cargo clippy --workspace --all-targets`, `cargo doc -p compushady --no-deps` (no new warnings). On 111, `gpu.sh` once more. On the Mac, `cargo check -p compushady` (the capability literal of the Metal backend).

- [ ] **Step 6: Commit** `git commit -m "Cross-device buffers: documentation and a two-GPU example"`.

---

## Not covered

Windows drivers (they would use the relay; no Windows machine here has two GPUs), other GPU pairs, a source GPU that is really lost (the relay's release on failure is by reading only), D3D12 and Metal.
