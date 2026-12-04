# compushady

Run GPU compute shaders (and graphics, mesh and ray tracing pipelines) on D3D12, Vulkan, Metal
and WebGPU, with a tiny API.

![compushadyMandlebrot](https://raw.githubusercontent.com/rdeioris/compushady/main/compushady_mandlebrot.gif "compushady Mandlebrot")

This is the Rust crate. The same core powers the [Python module](https://github.com/rdeioris/compushady#readme)
(`pip install compushady`) and the [JavaScript/WebAssembly package](https://github.com/rdeioris/compushady/blob/main/js/README.md).
API documentation: [docs.rs/compushady](https://docs.rs/compushady).

Join the Discord server for support: https://discord.gg/2WvdpkYXHW

## Installing

```toml
[dependencies]
compushady = "1.0.0-alpha.3"
```

The version must be written in full: Cargo never picks a pre-release on its own. On Windows,
Linux and macOS the build also downloads DXC, the HLSL compiler (see [Shaders](#shaders)).

## Features

* **Four backends:** `d3d12` (Windows), `vulkan` (Windows, Linux, Android, and macOS through
  MoltenVK), `metal` (macOS, iOS) and `wgpu` (everywhere wgpu runs, including WebGPU in browsers).
* **Shaders in HLSL, WGSL or GLSL**, compiled for the device you run on: DXIL, SPIR-V, MSL or WGSL.
  You can also pass precompiled SPIR-V or MSL.
* **Resources:** buffers (raw, structured and typed), 1D/2D/3D textures with array slices and
  mip chains, samplers, explicit memory heaps, and sparse (tiled) resources on D3D12 and Vulkan.
* **Compute pipelines** (`Compute`): direct and indirect dispatches, and push constants.
* **Graphics pipelines** (`Rasterizer`): vertex/pixel shaders, render targets, depth, wireframe,
  indirect draws, and mesh/amplification shaders.
* **Ray tracing** (`RayTracer`, `Blas`, `Tlas`): native on D3D12 (DXR) and Vulkan, emulated
  on Metal.
* **Bindless resources:** bindless slots per pipeline, or an application-owned `DescriptorHeap`
  (Shader Model 6.6 `ResourceDescriptorHeap[i]`).
* **Binding by name** through shader reflection (`named: &[("target", &texture)]`).
* **Async work:** every operation has a `*_submit()` variant that returns a `Fence`, and an
  `*_async()` variant that returns a future you can `.await` with any executor.
* **Compute and copy queues** that run next to the main queue where the hardware allows, with
  the waits between them inserted automatically.
* **Presentation:** swapchains for any [`raw-window-handle`](https://crates.io/crates/raw-window-handle)
  window (winit, glfw, SDL3, ...): Win32, X11, Wayland, AppKit/UIKit, Android and HTML canvases.
  On Linux there is also DRM/KMS, which presents to a display from the console.

### Backend support

| Feature | d3d12 | vulkan | metal | wgpu |
|---|---|---|---|---|
| Compute, textures, samplers, swapchain | ✅ | ✅ | ✅ | ✅ |
| Typed buffers (`Buffer<float4>`) | ✅ | ✅ | ✅ | ✅ (emulated) |
| Heaps | ✅ | ✅ | ✅ | ❌ |
| Sparse (tiled) resources | ✅ | ✅ | ❌ | ❌ |
| Push constants | ✅ | ✅ | ✅ | ✅ (if the adapter has them; not in browsers) |
| Rasterizer, indirect draws and dispatches | ✅ | ✅ | ✅ | ✅ |
| GPU draw counts | ✅ | ✅ (`VK_KHR_draw_indirect_count`) | ❌ | ❌ |
| Mesh and amplification shaders | ✅ (tier 1) | ✅ (`VK_EXT_mesh_shader`) | ✅ (Metal 3) | ❌ |
| Ray tracing pipelines | ✅ (DXR 1.1) | ✅ | ✅ (emulated) | ❌ |
| Bindless, `DescriptorHeap` | ✅ | ✅ | ✅ | ❌ |
| 16-bit shader types (`enable_16bit_types`) | ✅ (SM 6.2) | ✅ (`shaderInt16`, `shaderFloat16`, `storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`) | ✅ | ✅ (`SHADER_F16`) |
| Reusable command lists | ✅ (native) | ✅ (native) | ✅ (recorded again) | ✅ (recorded again) |
| [Compute and copy queues](#compute-and-copy-queues) | ✅ | ✅ (timeline semaphores and a second queue) | ✅ | ❌ (aliased to the main queue) |
| [64-bit atomics](#64-bit-atomics) | ✅ (SM 6.6) | ✅ (`shaderBufferInt64Atomics`; not MoltenVK) | ❌ | ✅ (over D3D12 with DXC, or Vulkan; not in browsers) |
| KMS presentation | ❌ | ✅ (Linux) | ❌ | ❌ |

When a device lacks a feature, you get an `Error` that names the missing feature.
`Device::capabilities()` lets you check before you start.

## Your first compute shader

```rust,no_run
use compushady::*;

fn main() -> Result<()> {
    // The best GPU of the platform's default backend: D3D12 on Windows, Metal on Apple, else Vulkan.
    let device = Device::best(BackendKind::platform_default())?;
    println!("running on {}", device.info().name);

    let shader = shaders::hlsl(
        "RWStructuredBuffer<uint> data : register(u0);
         [numthreads(8, 1, 1)]
         void main(uint3 id : SV_DispatchThreadID) { data[id.x] = id.x * 2; }",
        "main",
        "cs_6_0",
    );

    // GPU memory for 16 uints, and a buffer the CPU can read it back from.
    let data = device.create_buffer(BufferDesc { size: 64, stride: 4, ..Default::default() })?;
    let readback = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() })?;

    // The shader is compiled for the device here, with `data` bound to u0.
    let compute = device.create_compute(&shader, ComputeDesc { uav: &[&data], ..Default::default() })?;
    compute.dispatch(2, 1, 1, &[])?; // 2 groups of 8 threads

    data.copy_to(&readback, &CopyRegion::default())?;
    let bytes = readback.readback(0, 0)?; // size 0: the whole buffer
    let values: Vec<u32> = bytes.chunks(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    assert_eq!(values[..4], [0, 2, 4, 6]);
    Ok(())
}
```

## Uploading and reading back data

Memory is either GPU-only (`HeapType::Default`, the default), CPU-writable (`HeapType::Upload`)
or CPU-readable (`HeapType::Readback`). You move data between them with `copy_to`:

```rust,no_run
use compushady::*;

fn main() -> Result<()> {
    let device = Device::best(BackendKind::platform_default())?;

    // An 8x8 RGBA texture, and a staging buffer big enough for it.
    let texture = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM))?;
    let staging = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Upload, ..Default::default() })?;

    // Texture rows can be padded (256 bytes on D3D12 and wgpu): upload2d lays the tightly packed
    // pixels out with the texture's row pitch.
    let pixels = [255u8, 0, 0, 255].repeat(8 * 8);
    staging.upload2d(&pixels, texture.row_pitch(), 8, 8, 4)?;
    staging.copy_to(&texture, &CopyRegion::default())?;

    // ...and back.
    let readback = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Readback, ..Default::default() })?;
    texture.copy_to(&readback, &CopyRegion::default())?;
    assert_eq!(readback.readback2d(texture.row_pitch(), 8, 8, 4)?, pixels);
    Ok(())
}
```

`TextureDesc::d1`, `d2` and `d3` make the other shapes, and `.with_slices(n)` and `.with_mips(n)`
add array slices and mip chains.

## Drawing a triangle

The `Rasterizer` draws into render targets (textures) with a vertex and a pixel shader:

```rust,no_run
use compushady::*;

const SHADER: &str = r#"
float4 vs(uint id : SV_VertexID) : SV_Position
{
    float2 p[3] = { float2(0, 0.6), float2(0.6, -0.6), float2(-0.6, -0.6) };
    return float4(p[id], 0, 1);
}

float4 ps() : SV_Target
{
    return float4(1, 0, 0, 1);
}
"#;

fn main() -> Result<()> {
    let device = Device::best(BackendKind::platform_default())?;
    let target = device.create_texture(TextureDesc::d2(256, 256, Format::R8G8B8A8_UNORM))?;
    let vs = shaders::hlsl(SHADER, "vs", "vs_6_0");
    let ps = shaders::hlsl(SHADER, "ps", "ps_6_0");
    let rasterizer = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() })?;
    rasterizer.clear([0.0, 0.0, 0.0, 1.0])?;
    rasterizer.draw(3, 1, 0, 0, &[])?;
    Ok(())
}
```

## Presenting to a window

`Device::create_swapchain` takes the raw display and window handles of any `raw-window-handle`
window. Each frame, `present` copies a texture into the window:

```rust,ignore
let desc = SwapchainDesc { format: Format::R8G8B8A8_UNORM, num_buffers: 3, width, height };
// SAFETY: the swapchain must be dropped before the window.
let swapchain = unsafe {
    device.create_swapchain(window.display_handle()?.as_raw(), window.window_handle()?.as_raw(), desc)?
};
swapchain.present(&texture, 0, 0)?;
```

Complete programs that fill a window with red, on Windows, Linux (X11 and Wayland) and macOS:

* winit: [red_screen.rs](https://github.com/rdeioris/compushady/blob/main/crates/compushady/examples/red_screen.rs),
  and [red_screen_hlsl.rs](https://github.com/rdeioris/compushady/blob/main/crates/compushady/examples/red_screen_hlsl.rs)
  with a compute shader;
* [glfw](https://github.com/rdeioris/compushady/blob/main/examples/red-screen/src/bin/glfw.rs)
  and [SDL3](https://github.com/rdeioris/compushady/blob/main/examples/red-screen/src/bin/sdl.rs).

Window sizes are in physical pixels. Recreate the swapchain when the window is resized: Wayland
surfaces and CAMetalLayers don't follow the window by themselves.

## Async work

Every operation blocks until the GPU is done, unless you use one of its variants:

```rust,ignore
let fence = compute.dispatch_submit(64, 1, 1, &[])?; // queued, returns at once
// ... do something else on the CPU ...
fence.wait()?;

compute.dispatch_async(64, 1, 1, &[]).await?; // the same, as a future (any executor)
let bytes = readback.readback_async(0, 0).await?;
```

## Command lists

One-shot calls submit one operation each. To run many operations as one unit, record them in a
`CommandList` and submit it. compushady inserts the barriers between the operations from what
each one binds. A command uses the resources its pipeline is bound to when it is recorded, and a
list is used once (`submit` consumes it).

```rust,ignore
let mut list = device.create_command_list()?;
list.dispatch(&compute, 64, 1, 1, &[])?;
list.copy(&data, &readback, &CopyRegion::default())?;
device.submit(list)?.wait()?; // or `device.submit_async(list).await?`
```

Lists also record `dispatch_indirect`, `draw*`, `dispatch_mesh*`, `dispatch_rays`,
`dispatch_rays_indirect`, `clear`, `build_blas`,
`build_tlas` and `barrier`.
Since 2026-12, `dispatch_indirect` (in a list and as `Compute::dispatch_indirect`) returns
`Error::Value` for an offset that is not a multiple of 4, a Readback buffer, or an
`offset + 12` that overflows or runs past the buffer.
The Python (`CommandList`), C (`compushady_device_create_command_list`, `compushady_command_list_*`
and `compushady_device_submit`) and JavaScript (`CommandList`) APIs have the same feature.

## Reusable command lists

A renderer that runs the same passes every frame can record them once and submit them again.
`create_reusable_command_list` makes a list that records like any other; `finish` closes it into
a `RecordedList`, and `submit_recorded` submits that as often as needed, each time with its own
`Fence`, also before earlier submissions have completed. Per-frame data goes into buffers (and
TLAS instances into a `TlasInstances`, below) that the application rewrites between submissions.

```rust,no_run
# use compushady::*;
# fn run<'a>(device: Device, upload: Buffer, constants: Buffer, tlas: Tlas, instances: TlasInstances, cameras: Compute,
#     frame_constants: impl Fn() -> Vec<u8>, moved_instances: impl Fn() -> Vec<TlasInstance<'a>>) -> Result<()> {
let mut list = device.create_reusable_command_list()?;
list.copy(&upload, &constants, &CopyRegion::default())?; // the frame constants
list.build_tlas_from(&tlas, &instances, BuildMode::Update)?;
list.dispatch(&cameras, 64, 64, 1, &[])?;
let tick = list.finish()?;
loop {
    upload.upload(&frame_constants(), 0)?;
    instances.write(&moved_instances())?;
    device.submit_recorded(&tick)?.wait()?; // or `submit_recorded_async(&tick).await?`
}
# }
```

`Capabilities::reusable_lists` is true on every backend. `submit(list)` still submits a reusable
list once, like any list.

**Fixed when the command is recorded** (a submission repeats it exactly):
* push constants;
* the arguments of `build_tlas` and `build_blas`: the instance slice, transforms and geometry
  (`build_tlas_from` is the way to change instances);
* copy regions, clear colours, viewports, scissors, blend constants and index buffer bindings;
* the offset of indirect arguments;
* the resources a pipeline is bound to: a rebind after `finish` does not reach the recorded list;
* which timestamp slots a `resolve_timestamps` treats as written. On Metal and wgpu, which record
  the list again at each submission (below), this is decided again at each submission.

**Read when the GPU runs the command**, so this is where per-submission data lives: the contents
of buffers and textures (indirect arguments included), of `DescriptorHeap`s and bindless slots,
and of `TlasInstances`.

**Resource states.** At every submission compushady puts the barriers from the device's current
state to the list's first uses before the list, as for any list. Two back-to-back submissions
need no transitions for a resource whose first and last uses in the list are of the same kind; a
resource the list writes and then reads (or the other way round) transitions back to its first
use at every submission, which costs one barrier. Writes still get their hazard barriers.

**Frames in flight.** A submission reads the buffers when the GPU runs it, so a renderer that
keeps two frames in flight needs one recorded list per frame in flight, each with its own
per-frame buffers and its own `TlasInstances`:

```rust,no_run
# use compushady::*;
# struct PerFrame { upload: Buffer, instances: TlasInstances }
# fn run<'a>(device: Device, frames: [PerFrame; 2], record: impl Fn(&Device, &PerFrame) -> Result<RecordedList>,
#     frame_constants: impl Fn(u64) -> Vec<u8>, moved_instances: impl Fn(u64) -> Vec<TlasInstance<'a>>) -> Result<()> {
let ticks = [record(&device, &frames[0])?, record(&device, &frames[1])?];
let mut fences: [Option<Fence>; 2] = [None, None];
for n in 0u64.. {
    let i = (n % 2) as usize;
    if let Some(fence) = fences[i].take() {
        fence.wait()?; // frame n - 2 is done with frames[i]
    }
    frames[i].upload.upload(&frame_constants(n), 0)?;
    frames[i].instances.write(&moved_instances(n))?;
    fences[i] = Some(device.submit_recorded(&ticks[i])?);
}
# Ok(())
# }
```

**TLAS instances.** `device.create_tlas_instances(max_instances)` makes a `TlasInstances`;
`write(&[TlasInstance])` replaces what it holds, and `CommandList::build_tlas_from(&tlas,
&instances, mode)` builds or updates `tlas` from what it holds when the list is submitted.
* The instance count of a build is fixed when it is recorded (D3D12 and Vulkan), so a build from
  instances always builds `max_instances` entries, and the unused ones are inactive (no BLAS,
  mask 0). They still cost build time: size `max_instances` close to the real count.
* The rules of `BuildMode::Update` (the same BLASes, instance flags and count as the build it
  refits) are checked at each submission, against what the instances hold then. A failure is
  `Error::Value` naming the TLAS; nothing is submitted, and the list stays usable. A TLAS built
  from instances and then updated from a slice, or the other way round, is refused. Every BLAS
  the instances reference must have been built by this list (earlier in it) or by a list
  submitted before.
* `write` is `Error::Value` while a submission that reads the instances (a build) or writes them
  (`write_tlas_transforms`, below) has not completed. `write` keeps the BLASes it references
  alive until the next `write`.
* `write_range(first, &[TlasInstance])` replaces instances `first..first + len` and keeps the
  others, with `write`'s checks; `first` must be at most the count written so far, and the count
  grows to `first + len` if that is more. It writes only the range's native descriptors: moving 2
  of 80 instances takes 0.001–0.0015 ms against `write`'s 0.003–0.010 ms on the machines below.
* On D3D12 and Vulkan the GPU reads the instances when it runs the build. The build is tracked
  like any other operation: it reads the instances' buffer and the BLASes the instances reference
  when it is recorded (and those the list built before it), and writes the TLAS. A BLAS the
  instances reference only at submit (a `write` in between) is read from the start of the
  submission: a fix-up and a wait for its last build, or a full barrier first when the list uses
  that BLAS otherwise. So the build gets barriers and cross-queue waits for what it uses only.
* Metal encodes a one-shot list's builds when they are recorded: a one-shot list that recorded a
  `build_tlas_from` and is submitted after another `write` to the same instances is refused
  (`Error::Value`). Recorded lists see the current instances everywhere. Portable code writes the
  instances before recording a one-shot list that reads them.
* `build_tlas_from` works in one-shot lists too. wgpu has no ray tracing (`Unsupported`).

**How each backend resubmits.**
* **D3D12** executes the recorded native lists again, behind a small prefix of barriers. A list
  that is still executing cannot be executed again (debug-layer error 553), so a recorded list
  keeps two native copies and alternates between them: `finish` records the list a second time,
  and the list takes twice the command memory. A submission that finds both copies still running
  (three or more submissions deep) records the list again into a one-shot list instead: the
  same results, at the CPU cost of recording.
* **Vulkan** executes the recorded command buffer again (begun with `SIMULTANEOUS_USE`, which
  measured no GPU cost), behind a prefix of barriers when one is needed.
* **Metal and wgpu** command buffers can be committed only once, so every submission records the
  list again from a log of its operations. The saving there is the application's own recording,
  not the backend's.
* A list with BLAS or TLAS builds uses the same scratch memory at every execution, so every
  native submission after the first begins with a full barrier.
* On D3D12 some drivers run an acceleration structure build slower (about 60 µs more on an RTX
  3070) when the command allocator it was recorded into had never recorded one, at every
  execution of the recording. On a device with ray tracing compushady records an empty TLAS build
  into each new command allocator (never executed), so both native copies of a recorded list
  build at full speed. It adds about 10 µs to the ~300 µs of creating an allocator, which happens
  only while the pool of allocators grows.

`finish` is `Error::Value` for a list from `create_command_list`, or with a render pass or a debug
group open. Group and marker numbers repeat at every submission, so `DeviceLostReport::submission`
names which submission of the list was running: the earliest one that had not completed.

`examples/resubmit.rs` measures the difference on a frame of 5 compute dispatches (2 indirect), a
TLAS update of 80 instances (`TlasInstances::write` of all 80 every frame), a ray query
dispatch, a `dispatch_rays`, debug groups and 3 timestamps, one frame in flight, against
recording the same frame (with `build_tlas` from a slice) every time. CPU time per frame before
the wait, median of 1,000 frames, over two or three runs:

| Device, backend | re-record | resubmit | of which `write` | resubmit / re-record |
|---|---|---|---|---|
| RTX 3070, D3D12 (Windows) | 0.34 ms | 0.062 ms | 0.009 ms | 18% |
| RTX 3070, Vulkan (Windows) | 0.21 ms | 0.042 ms | 0.009 ms | 20% |
| RX 6650 XT, Vulkan (RADV, Linux) | 0.08–0.11 ms | 0.037 ms | 0.010 ms | 35–47% |
| M2 Pro, Vulkan (MoltenVK; no ray tracing, no timestamps) | 0.021–0.023 ms | 0.017 ms | | 76–81% |
| M2 Pro, Metal | 0.059–0.068 ms | 0.062–0.064 ms | 0.003 ms | 91–109% (recorded again) |
| wgpu (D3D12, Vulkan, Metal; no ray tracing) | 0.044–0.19 ms | the same | | 97–100% (recorded again) |

These were measured with `--spin`, which waits for each frame by polling its fence. With a
blocking wait the Windows numbers are the same, but on the Linux and Mac machines the CPU slows
down while it waits, and short frames vary by up to 3× from run to run, in both modes. Without
the ray tracing parts (`--skip rays`), the RTX 3070 takes 0.078 ms to re-record and 0.026 ms to
resubmit on D3D12, and 0.052 ms and 0.018 ms on Vulkan: most of re-recording's time is in the
ray tracing parts, where `build_tlas` writes the instances into a new upload buffer at every
recording.

The C (`compushady_device_create_reusable_command_list`, `compushady_command_list_finish`,
`compushady_device_submit_recorded`, `compushady_device_create_tlas_instances`,
`compushady_tlas_instances_write`, `compushady_tlas_instances_write_range`,
`compushady_command_list_build_tlas_from`), Python (`CommandList(reusable=True)`, `finish()`,
`RecordedList.submit()`, `TlasInstances`, `write_range`) and JavaScript (`new CommandList({
reusable: true })`, `finish()`, `RecordedList.submit()`) APIs have the same feature.

### Transforms from the GPU

`CommandList::write_tlas_transforms(&instances, &src, offset, first, count)` copies `count`
transforms from the buffer `src` at `offset` into instances `first..first + count` of a
`TlasInstances` when the GPU runs it. A compute pass can then move instances, and a later
`build_tlas_from` builds from what it wrote, with no CPU work per tick.

* **Source layout:** 12 `f32` per transform (48 bytes, tightly packed), the row-major 3×4
  object-to-world matrix of `TlasInstance::transform`, on every backend (Metal converts to its
  column-major layout on the GPU). `offset` is a multiple of 4. The BLAS, id, mask, hit group and
  flags of each instance stay as the CPU wrote them, so the update checks keep working.
* **Order:** commands recorded before it, and earlier submissions, see the old transforms;
  commands recorded after it, and later submissions, see the new ones. A list may hold any number
  of transform writes and builds of the same instances, and every build sees the writes recorded
  before it, in native execution and in log replays alike.
* **Persistence:** the transforms stay until a later GPU write or a CPU `write`/`write_range`
  (the last write in time wins). Writes to entries at or past the written count are allowed and
  do nothing (those entries are inactive).
* **The CPU waits:** `write` and `write_range` are `Error::Value` while a submission holding a
  transform write to the instances is in flight, as for builds.
* **Hazards:** `src` is tracked as read by a copy, so the dispatch that writes it gets the usual
  barrier. On D3D12 and Vulkan the instances' buffer is tracked too: the command writes it and
  builds from the instances read it, so barriers and cross-queue waits order them like any other
  write and read. On Metal it is a compute dispatch, which Metal orders against the builds.
* **No checks on the data:** compushady does not look at the transforms. NaN, infinities or
  degenerate matrices reach the native build as written, with undefined results (the CPU `write`
  does not check them either).
* `Error::Value` (the list stays usable) inside a render pass, for objects of another device, a
  source that is a texture, an acceleration structure or a Readback buffer, an unaligned
  `offset`, or a range past `src` or past `max_instances`. `count == 0` records nothing.
  `Error::Unsupported` without ray tracing (wgpu).

**Several ticks per submission.** A recorded list can hold K copies of the tick. `k` is a push
constant (fixed when recorded), the tick number `base` lives in a buffer on the GPU, and the list
ends with a dispatch that adds K to it, so back-to-back submissions continue where the last one
stopped (each submission runs after the previous one, behind its leading full barrier):

```rust,no_run
# use compushady::*;
# fn run(device: Device, tlas: Tlas, instances: TlasInstances, mover: Compute, cameras: Compute, add: Compute,
#     moved: Buffer, queries: TimestampQueries, times: Buffer) -> Result<()> {
const K: u32 = 4;
// `mover` writes the transforms of the 2 moving instances at tick `base[0] + k` into `moved`;
// `cameras` writes its outputs at a per-k offset; `add` adds its push constant to `base[0]`.
let mut list = device.create_reusable_command_list()?;
for k in 0..K {
    list.write_timestamp(&queries, 2 * k)?;
    list.dispatch(&mover, 1, 1, 1, &k.to_le_bytes())?;
    list.write_tlas_transforms(&instances, &moved, 0, 0, 2)?; // instances 0 and 1
    list.build_tlas_from(&tlas, &instances, BuildMode::Update)?;
    list.dispatch(&cameras, 64, 64, 1, &k.to_le_bytes())?;
    list.write_timestamp(&queries, 2 * k + 1)?;
}
list.dispatch(&add, 1, 1, 1, &K.to_le_bytes())?;
list.resolve_timestamps(&queries, 0..2 * K, &times, 0)?; // last: Metal can't reuse it in the list
let ticks = list.finish()?;
loop {
    device.submit_recorded(&ticks)?.wait()?; // K ticks; nothing to write on the CPU
}
# }
```

* Every submission checks the update rules of each of the K builds (linear in K × instances),
  and the results of tick `k` are readable only when the whole submission completes, so latency
  grows with K. The CPU must not rewrite `base`, or any other buffer the list reads, while a
  submission runs: keeping `base` on the GPU avoids that.
* On D3D12 the list is recorded twice at `finish` (two native copies) and is K times larger.
* **Metal** records the list again from its log at every submission, so the CPU cost of a
  submission grows with K there: K ticks per submission save the application's own recording
  only.

`examples/resubmit.rs --gpu-transforms` measures it on the tick above with 80 instances, 2 of
them moving, a ray query dispatch of 80 rays and a `dispatch_rays`, one submission in flight,
waits by polling (`--spin`), against two ways of moving the instances on the CPU: `write` of all
80 instances and `submit_recorded` of a one-tick list ("CPU write"; with `write_range` of the 2
moving ones it is 0.002–0.009 ms less), and recording a one-shot list of K ticks with `build_tlas` from
slices ("re-record"). Medians of 1,600 ticks per mode, over three rounds on Windows and six in two runs on Linux and
the Mac (ranges are the spread between rounds), in ms per tick:

| Device, backend | CPU write | GPU, K = 1 | GPU, K = 4 | GPU, K = 16 | re-record, K = 1 / 16 |
|---|---|---|---|---|---|
| **CPU before the wait** | | | | | |
| RTX 3070, D3D12 | 0.057–0.058 | 0.051–0.053 | 0.018 | 0.0096–0.0098 | 0.31–0.34 / 0.23–0.24 |
| RTX 3070, Vulkan | 0.039 | 0.031–0.032 | 0.013–0.014 | 0.0091–0.0096 | 0.19–0.20 / 0.28–0.31 |
| RX 6650 XT, Vulkan (RADV) | 0.034–0.039 | 0.025 | 0.010–0.011 | 0.0060–0.0064 | 0.068–0.18 / 0.045–0.17 |
| M2 Pro, Metal | 0.050 | 0.054–0.055 | 0.035–0.036 | 0.028 | 0.049 / 0.027 |
| **GPU time of a tick** | | | | | |
| RTX 3070, D3D12 | 0.032–0.038 | 0.036–0.048 | 0.028–0.035 | 0.028–0.034 | 0.031–0.037 / 0.026–0.032 |
| RTX 3070, Vulkan | 0.029–0.035 | 0.044–0.055 | 0.036–0.063 | 0.061–0.082 | 0.024–0.029 / 0.028–0.052 |
| RX 6650 XT, Vulkan (RADV) | 0.092–0.110 | 0.090–0.093 | 0.091–0.092 | 0.090–0.091 | 0.12–0.28 / 0.092–0.24 |
| M2 Pro, Metal | 0.144–0.146 | 0.157 | 0.144 | 0.143 | 0.145 / 0.132 |
| **Whole submission with its wait, / K** | | | | | |
| RTX 3070, D3D12 | 0.13–0.14 | 0.13–0.15 | 0.058–0.067 | 0.041–0.047 | 0.38–0.42 / 0.26–0.27 |
| RTX 3070, Vulkan | 0.11–0.13 | 0.13–0.15 | 0.065–0.098 | 0.079–0.10 | 0.50–0.53 / 0.34–0.38 |
| RX 6650 XT, Vulkan (RADV) | 0.15–0.18 | 0.14 | 0.11–0.12 | 0.10 | 0.23–0.51 / 0.14–0.43 |
| M2 Pro, Metal | 0.50 | 0.52 | 0.26 | 0.19 | 0.51 / 0.18 |

* **CPU per tick** falls with K on D3D12 and Vulkan, but not as 1/K: a submission costs 0.051,
  0.072 and 0.155 ms on D3D12 for K = 1, 4 and 16 (0.031, 0.053, 0.15 on Vulkan; 0.025, 0.040,
  0.10 on RADV), about 5–8 µs more per tick, mostly the update checks of each build at submit. At
  K = 16 the CPU spends 0.006–0.010 ms per tick, 4–6× less than writing the instances on the CPU.
* **Metal** falls from 0.054 to 0.028 ms per tick, because the fixed cost of a submission is
  shared, while a submission grows by about 0.026 ms per tick (the log replay). It stays slightly
  above re-recording the same ticks at every K.
* **GPU per tick:** the transform write and its fencing show no consistent cost on D3D12 (0.028–0.048
  ms against 0.032–0.038 for the CPU write) and on RADV, and about 0.012 ms at K = 1 on Metal
  (nothing at larger K). Windows Vulkan shows 0.01–0.05 ms more than the CPU
  write, varying from run to run with the GPU clock (1,455–1,965 MHz in these runs; the clocks
  were not pinned).
  A rerun at a steady 1,815 MHz (the GPU 2–15% busy) put the transform write at about 0.005 ms
  per tick: the rest is run-to-run noise, as large in the re-record rows, and doesn't grow with K.
* **The RX 6650 XT's clock** follows the load: sampled every 0.5 s (`pp_dpm_sclk`), it moved
  between 700 and 2,765 MHz, and stayed near 700 MHz for most of one run, which is where its
  re-record ranges (and the 0.28 ms GPU ticks) come from. The GPU-transform rows were the same
  in both runs. The clock can be pinned only as root (`power_dpm_force_performance_level`), which
  these runs did not do.
* **End to end**, one submission in flight: at K = 16 a tick takes 0.04–0.10 ms on the desktop
  GPUs, against 0.11–0.18 ms for the CPU write, and 0.19 ms on Metal against 0.50 (where the
  latency of each submission, about 0.35 ms, dominates).

The C (`compushady_command_list_write_tlas_transforms`) and Python
(`CommandList.write_tlas_transforms(instances, buffer, offset=0, first=0, count=None)`) APIs
have the same feature; JavaScript has no ray tracing.

## Compute and copy queues

Besides its main queue, every device has a compute queue and a copy queue. Where the hardware
allows it they run at the same time as the main one: a TLAS rebuild or a simulation step on the
compute queue next to a frame's tracing on the main queue, or an upload on the copy queue while
the main queue renders. compushady orders the queues by itself, from the resources the lists use,
as it inserts barriers within one queue.

```rust,no_run
# use compushady::*;
# fn run(device: Device, simulate: Compute, staging: Buffer, vertices: Buffer, trace: Compute) -> Result<()> {
let mut step = device.create_command_list_for(QueueKind::Compute)?;
step.dispatch(&simulate, 64, 1, 1, &[])?;
device.queue(QueueKind::Compute).submit(step)?;

let mut upload = device.create_command_list_for(QueueKind::Copy)?;
upload.copy(&staging, &vertices, &CopyRegion::default())?;
device.submit(upload)?; // `Device::submit` picks the queue from the list's kind

let mut frame = device.create_command_list()?; // a main list
frame.dispatch(&trace, 64, 64, 1, &[])?; // waits on the GPU for whatever it reads from the others
device.submit(frame)?.wait()?;
device.wait_idle()?; // every queue
# Ok(())
# }
```

**Kinds.** `QueueKind::{Main, Compute, Copy}`. `Device::queue(kind)` returns the `Queue` of a
kind, and `create_command_list_for(kind)` a list for it (`create_command_list()` makes a main
list; `CommandList::kind()` says which). `Queue::submit` takes only lists of its kind
(`Error::Value` otherwise), and `Device::submit` sends a list to the queue of its kind, so code
that only uses `Device::submit` keeps working for every kind. What each kind can record:

| | main | compute | copy |
|---|---|---|---|
| render passes, draws, mesh dispatches, `clear` | ✅ | | |
| dispatches (direct and indirect), `dispatch_rays*`, BLAS and TLAS builds, `write_tlas_transforms` | ✅ | ✅ | |
| copies, `barrier` | ✅ | ✅ | ✅ |
| timestamps | ✅ | ✅ | with `Capabilities::copy_timestamps` |

Copies of depth and stencil textures are main only, on every backend (Vulkan refuses depth
buffer-to-image copies outside graphics queues). On copy lists a buffer-texture copy needs a
buffer offset that is a multiple of 4. A command the kind can't record is an `Error::Value`
before anything is recorded, and the list stays usable.

**Automatic waits.** At submit compushady compares what a list uses with what the other queues
did last, and makes the list wait on the GPU (a D3D12 fence wait, a Vulkan timeline semaphore, a
Metal shared event) when they conflict:
* a read waits for the last write on another queue; a write (anywhere in the list) waits for the
  last write and for every reader on other queues; two queues reading the same resource don't wait
  for each other;
* a list that reaches resources compushady can't see (a heap or bindless pipeline), a list that
  starts with a full barrier, a present, and the first use of a resource such work may have
  touched, wait for everything submitted on the other queues. Builds from TLAS instances and
  transform writes are tracked (the instances' buffer, the BLASes, the source) and wait only for
  what they use;
* waits for work already done are dropped on D3D12 and Metal, and several waits on one queue
  become one.

On Vulkan every cross-queue wait is kept, also for a value the other queue's timeline semaphore
has already reached: Vulkan's memory model makes another queue's writes visible only through a
GPU-side semaphore wait, and synchronization validation reports a dropped wait as a race.

`Queue::wait(&fence)` adds a wait for what compushady can't see, such as data written through a
mapped buffer that another queue's list reads; it applies to the next list submitted on that
queue. A fence of the same queue, or of finished work, needs nothing.

**Acceleration structures.** A trace through a TLAS counts as a read of every BLAS in its last
build, so a refit or rebuild of one of those BLASes on another queue waits for the trace. A refit
of the structure being traced is therefore serialized with the trace. To overlap them, keep two
BLAS and TLAS pairs and alternate: in frame N the main queue traces pair A while the compute queue
refits pair B and rebuilds its TLAS, and frame N + 1 swaps them.

`TlasInstances` are not tracked as a resource: a list that writes transforms into them
(`write_tlas_transforms`) or builds from them (`build_tlas_from`) waits on the GPU for the last
submission on another queue that read or wrote the same instances. Copy lists record neither
(on D3D12 the write leaves the instances in a state copy lists can't use; on Metal it is a
compute dispatch).

**Fences, `wait_idle` and destruction.** A `Fence` covers its own submission and every earlier one
**on its queue** (it used to say "on the device"; with only the main queue that is the same).
`Device::wait_idle()` waits for the work submitted so far on every queue. The destructors that
waited for the main queue (resources, pipelines, acceleration structures and descriptor heaps on
D3D12 and Vulkan) wait for every queue, so an object can be dropped while another queue still
uses it (at the cost of that wait).

**Aliased queues and capabilities.** Where a kind can't run concurrently with the main queue, its
queue aliases the main one: the same API, kind checks and results, run in submission order on the
main queue. `Capabilities::async_compute` and `copy_queue` say whether the queues are real:

| Backend | Compute queue | Copy queue | `copy_timestamps` |
|---|---|---|---|
| D3D12 | a COMPUTE queue | a COPY queue | from `CopyQueueTimestampQueriesSupported` |
| Vulkan | a compute-only family; else a second queue of the main family; else another family with compute | a transfer-only family (not video or optical flow) whose image transfer granularity is 1×1×1; else another queue of the compute or main family; else another family with graphics or compute; else the compute queue | when the copy queue's family isn't transfer-only and has timestamp bits |
| Metal | another `MTLCommandQueue` | another `MTLCommandQueue` | as `timestamps` |
| wgpu, WebGPU | aliased | aliased | as `timestamps` |

Vulkan needs timeline semaphores (Vulkan 1.2) for the extra queues; without them both alias. On
the machines compushady is tested on, the RTX 3070 gets compute on family 2 and copy on its
transfer family 1 (no copy timestamps), RADV on an RX 6650 XT gets both on its compute family
(queues 0 and 1), and MoltenVK gets families 1 and 2. With more than one family in use, buffers
and images are created `CONCURRENT` across them; measured, that costs under 5% on both
desktop GPUs.

**Reusable lists.** `create_reusable_command_list_for(kind)` records a reusable list for a kind
(`RecordedList::kind()`), `Queue::submit_recorded` (and `submit_recorded_async`) submits it on its
queue (`Error::Value` for another kind, and the list stays usable), and
`Device::submit_recorded` routes it by kind.

**Timestamps.** One `TimestampQueries` can be written from every queue.
`Queue::timestamp_period_ns()` converts that queue's ticks (0.0 where its lists can't write
timestamps; `Device::timestamp_period_ns()` stays the main queue's). A resolve may include only
slots last written by its own kind of list, copy against main and compute (D3D12 can't resolve
copy-queue timestamps on other lists, and the reverse), plus unwritten ones; anything else is an
`Error::Value` and the list stays usable. compushady makes a resolve wait for the lists that wrote
its slots. Ticks of different queues compare only approximately: within a couple of µs on D3D12,
on one clock on Vulkan and Metal.

**Device-lost reports.** `DeviceLostReport::queue` names the queue of the reported list, and
`candidates` holds one `LostCandidate { queue, list, submission }` per queue that had lists in
flight: the list that didn't finish there. The device is lost as a whole: after a loss on any
queue every submission fails.

**What to expect.** `examples/queue_overlap.rs` runs three workloads, each with a job A on the
main queue and a job B on another queue, alone, back to back on the main queue ("one queue") and
on two queues; the speedup is one queue's wall time over two queues'. Medians of 7 reps, three
rounds; the clocks were not pinned (the RX 6650 XT's shader clock moves between about 700 and
2765 MHz under load, and the RTX 3070 also drives a desktop), so take ±5% as noise. Task 1's numbers are the same workloads written
against each native API.

Each cell: one queue ÷ two queues / (A alone + B alone) ÷ two queues, and Task 1's native
number (the second ratio), as ranges over two full runs where they differed.

| Workload | D3D12, RTX 3070 | Vulkan, RTX 3070 | Vulkan, RX 6650 XT (RADV) | Metal, M2 Pro |
|---|---|---|---|---|
| 1. a 10 ms ray query dispatch (main) and a TLAS rebuild of 10,000 instances (compute) | 0.96–1.02x / 1.03–1.04x (0.94x) | 0.98–0.99x / 1.05–1.06x (1.06x) | 1.05–1.11x / 0.72–1.00x (1.06x) | 1.07x / 1.08x (1.08x) |
| 2. the same dispatch and a 256 MB upload (copy) | 1.86x / 1.83–1.86x (1.95x) | 1.85–1.88x / 1.78–1.87x (2.15x) | 1.27x / 1.28x (1.28x) | 1.04–1.05x / 1.05–1.06x (1.02x) |
| 3. two independent 5 ms dispatches (main, compute) | 0.99–1.01x / 0.99–1.02x (1.05x) | 1.00x / 1.01x (1.08x) | 0.99–1.00x / 1.05x (1.06x) | 1.05–1.07x / 1.01x (1.07x) |

On MoltenVK (no ray tracing, so a 10 ms spin dispatch stands in for A, and no timestamps) the
upload gives 0.95–1.00x / 1.02–1.07x (Task 1: 1.20x) and the two dispatches 0.96–0.99x /
0.98–0.99x (1.06x). In every two-queue run with timestamps, B's GPU interval lay inside A's
(overlap 1.00), except where noted below the table: the queues do run together, and the GPU
shares itself between them.

* On Vulkan on the RTX 3070 (Windows, driver 610.88), B ran after A in workloads 1 and 3
  (overlap 0.00), with or without waits. In workload 1 a TLAS build on the compute queue runs
  after the main queue's work whenever the main queue built a TLAS just before (any TLAS: a
  build with every cross-queue wait dropped still gave 0.00; with `--no-one-queue`, where main
  builds none, overlap is 1.00). In workload 3 the driver ran the two dispatches one after the
  other with no wait. So on that driver async compute gains nothing for acceleration-structure
  builds; D3D12 on the same GPU, RADV and Metal overlap.
* On the RX 6650 XT (no resizable BAR: 256 MiB of host-visible VRAM) the upload first gave
  1.03–1.09x: the 256 MB upload buffer went to host-visible VRAM, which it filled, and the
  dispatch beside it took 45 ms instead of 10. Uploads larger than 3/4 of that heap now go to
  system memory, as Task 1's did, and the row above is from after that change.
* Clocks during the runs: the RTX 3070 at 1815–1965 MHz (P0); the RX 6650 XT's aren't readable
  without root, and one run's clock dropped midway (workload 1's low second ratio); the M2 Pro's
  aren't readable either.

In short:
* Uploads on the copy queue are the big win on a discrete GPU with a DMA engine: on the RTX 3070
  a 256 MB upload hides a dispatch as long as itself. On Apple silicon (unified memory) a copy is
  GPU work like any other and gains nothing.
* A small compute-queue job against a long main-queue dispatch is time-sliced with it: it
  finishes about when the dispatch does, never noticeably earlier, and the pair gains a few
  percent at most. Two dispatches that each fill the GPU gain little too. The gain from the
  compute queue is in removing serialization (a rebuild that no longer waits for this frame's
  tracing), not extra throughput.
* A whole renderer with its TLAS rebuild and refits moved to the compute queue, on two
  alternating BLAS/TLAS pairs, has not been measured yet: that comes after the branches now in
  flight are merged.

**Backend notes.**
* **D3D12** maps resource states per list type. Buffers and simultaneous-access textures are
  promoted implicitly at their first use in compute and copy lists, so two queues can read them
  at once (two lists holding explicit transitions of one buffer would be debug-layer error 1047;
  a list that has to transition one waits for the other queues' readers). A depth, planar or
  sparse texture in a state another list type can't name is moved to COMMON by a small list that
  compushady submits on the main queue first. Copy lists keep such textures in COMMON and start a
  new `ExecuteCommandLists` where two copies of one of them must be ordered.
* **Vulkan** masks each barrier's stages to what the queue's family supports, and drops the
  stages of work that ran on another queue (the semaphore wait covers them).
* **Metal** waits for other queues through an `MTLSharedEvent` per queue; each list starts behind
  a gate event that a small command buffer opens once the list's waits are met.

**Validation.** Vulkan validation layers 1.3.280 (the Mac's SDK; Windows now has 1.4.363) report false
synchronization hazards between queues that are ordered by timeline semaphore waits (layers
1.4.341 don't); the tests' validation check skips exactly those (`*-RACING-*` hazards against
another queue, with a layer of 1.3.280 or older). D3D12 GPU-based validation (`COMPUSHADY_SYNC_VALIDATION=1`) runs the queues one
after the other, so it checks states but can't show races between queues; the CPU-side debug
layer reports the cross-queue errors with or without it. The Metal validation layer says nothing
about ordering between queues.

**Source breaks.** `Capabilities` has three new fields (`async_compute`, `copy_queue`,
`copy_timestamps`) and `DeviceLostReport` two (`queue`, `candidates`): full struct literals need
`..Default::default()`. The C `CompushadyDeviceLostReport` gained a `uint32_t queue` at its end,
which changes its size.

The other front ends:
* **Python:** `QueueKind` (`MAIN`, `COMPUTE`, `COPY`), `CommandList(kind=...)` (its `submit()`
  goes to the queue of its kind), `CommandList(reusable=True, kind=...)`, `Device.queue(kind)`
  returning a `Queue` (`submit`, `submit_async`, `submit_recorded`, `wait`, `kind`,
  `timestamp_period_ns`), `Device.wait_idle()`, `Device.has_async_compute`, `has_copy_queue`,
  `has_copy_timestamps`, and `"queue"` in the device-lost report.
* **C:** `COMPUSHADY_QUEUE_MAIN`/`COMPUTE`/`COPY` (0, 1, 2), `compushady_device_get_queue`,
  `compushady_queue_free`, `compushady_queue_kind`, `compushady_queue_submit`,
  `compushady_queue_submit_recorded`, `compushady_queue_wait`,
  `compushady_queue_timestamp_period_ns`, `compushady_device_create_command_list_for`,
  `compushady_device_create_reusable_command_list_for`, `compushady_device_wait_idle` and
  `compushady_device_has_async_compute`, `_has_copy_queue`, `_has_copy_timestamps`.
  `compushady_device_submit` and `compushady_device_submit_recorded` route by kind; the one-shot
  `*_submit` helpers stay on the main queue.
* **JavaScript:** `device.createCommandList(kind)`, `new CommandList({ kind, reusable })`,
  `device.queue(kind)` (`submit`, `submitRecorded`, `wait`, `timestampPeriodNs`),
  `device.waitIdle()` and `hasAsyncCompute`, `hasCopyQueue`, `hasCopyTimestamps`. WebGPU has one
  queue, so every kind aliases it there. The JavaScript device-lost report has no `queue`.

## Ray tracing

`create_blas` and `create_tlas` build a structure at once. To build, rebuild or refit one inside
a command list, create it from a description and record the build. Builds of different
structures need no barrier between them: compushady batches the independent BLAS builds, and
takes scratch memory from a per-device pool, about `COMPUSHADY_SCRATCH_CAP` bytes per list
(256 MiB by default; past it the scratch is reused, and a single build larger than the cap gets
its own).

```rust,ignore
let blas = device.create_blas_with(&BlasDesc {
    geometry: &[GeometryDesc::Triangles {
        vertex_format: VertexFormat::F16x4,
        max_vertices: 1024,
        index_format: Some(IndexFormat::U16),
        max_indices: 3072,
        flags: GeometryFlags::default(),
    }],
    flags: AccelFlags { allow_update: true, ..Default::default() },
})?;
let tlas = device.create_tlas_with(&TlasDesc { max_instances: 64, flags: AccelFlags::default() })?;
let mut list = device.create_command_list()?;
list.build_blas(&blas, &[BlasGeometry::Triangles {
    vertices: &vb, vertex_offset: 0, vertex_stride: 8, vertex_count: 1024,
    indices: Some(&ib), index_offset: 0, index_count: 3072,
}], BuildMode::Build)?;
list.build_tlas(&tlas, &[TlasInstance {
    flags: InstanceFlags { no_cull: true, ..Default::default() },
    ..TlasInstance::new(&blas, TlasInstance::IDENTITY, 0)
}], BuildMode::Build)?;
device.submit(list)?.wait()?;
```

* `BuildMode::Update` refits a structure created with `allow_update`. It must keep the counts of
  the build it refits, and for a TLAS the same BLASes and instance flags (transforms, ids,
  masks and hit groups may change). For a BLAS it must also keep the geometry's topology and
  the index contents: only vertex positions and AABB bounds change. Breaking that gives
  undefined results on D3D12 and Vulkan, not an error.
* Geometry is opaque unless `GeometryFlags::opaque` is false; instance flags override it. The
  `create_blas` shorthand makes boxes non-opaque instead.
* On Metal, the BLASes a TLAS references are made resident from the TLAS's BLAS set as known when
  the using draw or dispatch is recorded. If a build in another list changes which BLASes the TLAS
  references, record the using list after that build has been submitted (updates and rebuilds
  with the same BLASes are unaffected). Apple silicon tolerates the difference; other Metal GPUs
  may not.
* Offsets: Metal refuses vertex and AABB offsets that are not multiples of their stride, and
  Vulkan refuses an `index_offset` above `u32::MAX`.
* Ray tracing needs the D3D12, Vulkan or Metal backend. Rasterizers can trace rays (`RayQuery`)
  in vertex and pixel shaders on all three; on Metal, mesh pipelines cannot.

### Indirect ray dispatches

`dispatch_rays_indirect` takes the width, height and depth from a GPU buffer, so a GPU pass
decides how many rays to launch (no readback, no worst-case launch). It is available wherever
ray tracing pipelines are.

```rust,no_run
use compushady::*;
# fn record(device: &Device, rt: &RayTracer, count_pixels: &Shader) -> Result<()> {
let args = device.create_buffer(BufferDesc { size: DISPATCH_RAYS_ARGS_SIZE as u64, stride: 4, ..Default::default() })?;
let counter = device.create_compute(count_pixels, ComputeDesc { uav: &[&args], ..Default::default() })?;
let mut list = device.create_command_list()?;
list.dispatch(&counter, 64, 64, 1, &[])?; // writes uint3(count, 1, 1) into `args`
list.dispatch_rays_indirect(rt, &args, 0, &[])?; // ordered after the write: no barrier needed
device.submit(list)?.wait()?;
# Ok(())
# }
```

* The buffer holds 3 `u32` (width, height, depth) at `offset`, a multiple of 4. It is a Default
  or Upload buffer, not Readback and not sparse. A size of 0 launches nothing. Any other offset or
  buffer is `Error::Value`.
* `RayTracer::dispatch_rays_indirect`, `_submit` and `_async` are the one-shot forms.
* Sizes are not checked against the device's limits (2^30 rays on D3D12): the GPU writes them.
  Metal's emulation has no such limit; stay within 2^30 rays for portable code.
* `dispatch_indirect` checks its arguments the same way: the offset is a multiple of 4, the
  buffer is not a Readback one, and the range does not overflow (refused since 2026-12; sparse
  buffers are still accepted there).
* The C API has `compushady_command_list_dispatch_rays_indirect`,
  `compushady_raytracer_dispatch_rays_indirect` and `compushady_raytracer_dispatch_rays_indirect_submit`;
  Python has `CommandList.dispatch_rays_indirect` and `RayTracer.dispatch_rays_indirect*`. There is
  no JavaScript equivalent: WebGPU has no ray tracing.

## Profiling and debugging

GPU timestamps, labels, debug groups and device-lost reports, recorded in command lists:

```rust,no_run
use compushady::*;
let device = Device::best(BackendKind::platform_default())?;
let queries = device.create_timestamps(2)?;
let ticks = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() })?;
let mut list = device.create_command_list()?;
list.set_label("frame 1");
list.push_group("shadows");
list.write_timestamp(&queries, 0)?;
// ... the pass ...
list.write_timestamp(&queries, 1)?;
list.pop_group()?;
list.resolve_timestamps(&queries, 0..2, &ticks, 0)?;
device.submit(list)?.wait()?;
let t: Vec<u64> = ticks.readback(0, 0)?.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
println!("shadows: {} ms", (t[1] - t[0]) as f64 * device.timestamp_period_ns() / 1e6);
# Ok::<(), compushady::Error>(())
```

**Timestamps.**
* `Device::create_timestamps(count)` makes a `TimestampQueries` of `count` slots. Without
  `Capabilities::timestamps` it returns `Error::Unsupported`. D3D12 always has them; Vulkan when
  the queue has valid timestamp bits (not on MoltenVK, whose values are wrong on Apple GPUs: use
  the metal backend there); Metal on GPUs that sample at stage boundaries (Apple silicon); wgpu
  when the adapter has timestamps inside encoders (not over Metal, not in browsers).
* `write_timestamp` records the time when the work recorded before it has finished.
  `resolve_timestamps` writes slots as little-endian `u64` ticks into a Default or Readback
  buffer, at an offset that is a multiple of 8; `timestamp_period_ns()` converts ticks to
  nanoseconds. A slot never written by this list or by a list submitted before the resolve was
  recorded resolves to 0.
* Both go between passes: inside `begin_render`/`end_render` they are an `Error::Value`.
  compushady adds no barrier for a timestamp, so use them in start/end pairs around passes: the
  difference measures the pass.
* Apple silicon samples only at encoder boundaries, so on Metal a `write_timestamp` ends the
  current encoder. A list's first timestamp follows only the encoder open when it is written:
  write it before the work you measure. Resolved ticks arrive when the list completes, so on
  Metal the destination can't be used again later in the same list (`Error::Value`). A Metal
  device has 16384 samples, handed to lists 64 at a time; when they run out, `write_timestamp`
  returns `Error::Value` and the list stays usable. The ticks are resolved by a second command
  buffer that starts once the list's own has completed: on Metal a profiled list idles the GPU
  for one CPU round trip after it.
* wgpu caps a `TimestampQueries` at 4096 slots.

**Labels.** `set_label` names resources, `Compute`, `Rasterizer`, `RayTracer`, `Blas`, `Sampler`,
`Heap`, `DescriptorHeap` and `CommandList` for capture tools (PIX, RenderDoc, Xcode), validation
messages and device-lost reports. `Resource::label()` returns what was set, on every backend.
wgpu takes labels only at creation, and Metal pipeline states, samplers and descriptor heaps
have no settable label, so there the label is only stored.

**Debug groups.** `push_group(name)`, `pop_group()` and `marker(name)` show up in capture tools
and in Vulkan validation messages (`[groups: frame > shadows]`). Groups nest and must close in the
list that opens them: `submit` returns `Error::Value` naming the groups left open, and
`pop_group` with none open is an `Error::Value`. Capture tools get the whole name; reports keep
its first 64 bytes. Groups may open inside a render pass, and must
then close inside it. One-shot calls (`dispatch`, `draw`, ...) record no groups. On Metal, a
group boundary outside a render pass ends the current encoder.

**Device loss.** A lost device (a GPU hang, a reset, a removed adapter) returns
`Error::DeviceLost { reason, report }` from `submit`, waits, futures, readbacks, presents and
creations. It is sticky: once found, every later fallible call on the device or its objects
returns the same error, and `Device::is_lost()` is true. Dropping objects stays safe; recovery
means a new `Device`. `Fence::wait` on a lost device returns at once, before the GPU is idle.

**Breadcrumbs.** With `BackendOptions { breadcrumbs: true, ..Default::default() }`, or
`COMPUSHADY_BREADCRUMBS=1` in the environment, `report` is a `DeviceLostReport`: the label of the
list the GPU was running, the groups it had entered and not left, the last group or marker it
completed, and where the backend can tell, the faulting address and the resources at it. They are
off by default and cost a few percent of GPU time on group-heavy frames.

| Backend | What the report has |
|---|---|
| D3D12 | DRED: the list, groups and operation history, the faulting address and the labels of resources at it. DRED is turned on for the whole process, for devices opened afterwards; a device on an adapter that already has a live device in the process has no DRED |
| Vulkan | groups from `VK_AMD_buffer_marker` or `VK_NV_device_diagnostic_checkpoints`, and the address and vendor text of `VK_EXT_device_fault`, where the driver has them |
| Metal | groups from each encoder's execution status (a fault is attributed to the groups open at its encoder's start); no address |
| wgpu | the list's label only |

D3D12 (DRED), Metal (the failed command buffer) and Vulkan with `VK_AMD_buffer_marker` (the
earliest submitted list short of its end marker) name the list itself. Elsewhere it is picked
from the group numbers the GPU reached, which compushady takes as lists are recorded: it is exact
when lists are recorded in the order they are submitted. On Linux RADV
without breadcrumbs, a GPU hang may show up only at the next submit, and host-visible results
read in between are invalid; with breadcrumbs the hung list's own wait reports it.

**Source breaks.** `Error` has the new `DeviceLost` variant: exhaustive matches need an arm for
it, and code that caught device losses as `Error::Backend` must match it. `BackendOptions` has the
new `breadcrumbs` field, so full literals such as `BackendOptions { debug: true }` need
`..Default::default()`.

The other front ends have the same features:
* **Python:** `Device.create_timestamps(count)`, `Device.timestamp_period_ns`,
  `Device.has_timestamps`, `CommandList.write_timestamp`, `resolve_timestamps`, `push_group`,
  `pop_group`, `marker`, `set_label` on resources, pipelines, `BLAS`, samplers, heaps,
  descriptor heaps and command lists, `Resource.label`, `compushady.DeviceLost` (`.reason`,
  `.report` as a dict) and `compushady.config.set_breadcrumbs(True)`.
* **C:** `compushady_device_create_timestamps`, `compushady_device_has_timestamps`,
  `compushady_device_timestamp_period_ns`, `compushady_command_list_write_timestamp`,
  `compushady_command_list_resolve_timestamps`, `compushady_command_list_push_group`, `_pop_group`
  and `_marker`, `compushady_{resource,compute,rasterizer,raytracer,blas,sampler,heap,descriptor_heap,command_list}_set_label`,
  `compushady_resource_label`, `compushady_device_is_lost`, the error code
  `COMPUSHADY_ERROR_DEVICE_LOST` (13), `compushady_last_device_lost_report` and
  `compushady_set_breadcrumbs`.
* **JavaScript:** `device.createTimestamps(count)`, `timestampPeriodNs`, `hasTimestamps`,
  `isLost`, `writeTimestamp`, `resolveTimestamps`, `pushGroup`, `popGroup`, `marker`, `setLabel`
  (resources, pipelines, samplers, command lists), `DeviceLost`, `init({ breadcrumbs: true })` and
  `requestDevice({ breadcrumbs: true })`.

## Shaders

`shaders::hlsl`, `shaders::wgsl` and `shaders::glsl` only describe a shader. Creating a pipeline
compiles it for the device:

* **HLSL** goes through Microsoft's DXC (DXIL for D3D12, SPIR-V for Vulkan and wgpu, then MSL for
  Metal). DXC is a native library loaded at run time, and it is too big to ship inside a crate.
  * The `dxc-download` feature (on by default) fetches it at build time from the compushady
    GitHub releases, with a SHA-256 check, for Windows (x64, arm64), Linux (x86_64, aarch64) and macOS.
    The libraries are copied next to your binaries in `target/<profile>/`, ready to ship with
    them. It needs `curl` and `tar`, which Windows 10+, macOS and Linux have.
  * The download is skipped offline, on docs.rs, with `COMPUSHADY_DXC_DOWNLOAD=0`, or on other
    targets. Then point `COMPUSHADY_DXC_PATH` at a DXC release. On Windows, D3D12 also needs
    `dxil.dll` next to `dxcompiler.dll` to sign the DXIL. The DXC in the Vulkan SDK doesn't
    have it.
* **WGSL and GLSL** go through naga, in pure Rust: no setup.
* **Precompiled code:** `shaders::spirv` and `shaders::msl`. `Device::shader_binary_type()` tells you which
  format the device wants.

`shaders::compile_hlsl`, `compile_wgsl` and `compile_glsl` compile ahead of time, and the
`reflect_*` functions list a shader's bindings.

### Compile options and diagnostics

`shaders::hlsl_with` (and `compile_hlsl_with`, `reflect_hlsl_with`) take a `CompileOptions`: defines,
an `#include` resolver, the main file's name, and DXC flags. `CompileOptions::default()` compiles
exactly like `hlsl`.

```rust,no_run
use compushady::shaders::{self, CompileOptions, IncludeMap};

// In a real program the include texts come from `include_str!("common.hlsl")`.
let options = CompileOptions::default()
    .define("SCALE", "2")
    .includes(IncludeMap::new([("common.hlsl", "static const float k = 0.5;")]))
    .name("main.hlsl");
let shader = shaders::hlsl_with(
    "#include \"common.hlsl\"
     RWStructuredBuffer<float> o : register(u0);
     [numthreads(1, 1, 1)] void main() { o[0] = k * SCALE; }",
    "main", "cs_6_0", options);
```

`IncludeDir` resolves includes from a directory instead. `name` is the main file's name in error
messages (includes resolve relative to it), and it makes DXC's `#line` and `__FILE__` use it.

`spirv_env` picks the SPIR-V target, for SPIR-V and for what is made from it (MSL, the Metal ray
tracing emulation); DXIL ignores it. Without it, compushady picks Vulkan 1.2 for ray queries,
also scanning the includes DXC loaded: a ray query only in an include (a shared header
declaring the scene's TLAS, say) makes it compile the shader twice. Set
`spirv_env(SpirvEnv::Vulkan1_2)` on such shaders to skip the scan and the second compile.

A shader that fails to compile gives `Error::Shader { .. }`: match it to read `diagnostics`, a list of
`Diagnostic` with file, line, column, severity and message. `Error::Compiler` now only means DXC
itself is missing or broken. Code that matched `Error::Compiler(_)` for bad shaders must match
`Error::Shader { .. }`.

`CompileOptions::enable_16bit_types` needs `Capabilities::shader_16bit`; without it, creating the
pipeline gives `Error::Unsupported`.

### 64-bit atomics

Shaders can run every atomic operation on 64-bit integers (add, and, or, xor, exchange,
compare-exchange, min and max, signed and unsigned) where the device allows it. Two capabilities
say where:

* `Capabilities::int64_atomics`: in storage buffers (`RWStructuredBuffer<uint64_t>`, WGSL
  `array<atomic<u64>>`), and in byte-address buffers on D3D12 only (see below).
* `Capabilities::int64_atomics_shared`: in group-shared memory too. It implies `int64_atomics`.

Creating a pipeline whose shader needs more than the device has gives `Error::Unsupported` naming
the missing capability, for example "64-bit atomic OpAtomicUMin on group-shared memory needs
Capabilities::int64_atomics_shared, which ... lacks". Shaders without 64-bit atomics are not
affected, except for 64-bit integer shaders on D3D12 devices without `Int64ShaderOps` and wide
64-bit literals on wgpu over D3D12 (both below).

The typical use is one atomic over a value wider than 32 bits. To find the nearest of many
samples per pixel, pack the depth above the sample's index and take the minimum: the winner's
index is in the low word, in one pass instead of a depth pass and a resolve pass.

```rust,no_run
use compushady::*;

fn main() -> Result<()> {
    let device = Device::best(BackendKind::platform_default())?;
    if !device.capabilities().int64_atomics {
        return Ok(()); // resolve in two passes instead
    }
    let samples: u64 = 4096;
    // Each sample's depth (never negative, so its bits order like the float) and its pixel,
    // written by an earlier pass. `nearest` has one u64 per pixel, cleared to u64::MAX.
    let depths = device.create_buffer(BufferDesc { size: samples * 4, stride: 4, ..Default::default() })?;
    let pixels = device.create_buffer(BufferDesc { size: samples * 4, stride: 4, ..Default::default() })?;
    let nearest = device.create_buffer(BufferDesc { size: 256 * 256 * 8, stride: 8, ..Default::default() })?;

    let shader = shaders::hlsl(
        "StructuredBuffer<float> depths : register(t0);
         StructuredBuffer<uint> pixels : register(t1);
         RWStructuredBuffer<uint64_t> nearest : register(u0);
         [numthreads(64, 1, 1)]
         void main(uint3 id : SV_DispatchThreadID) {
             uint64_t key = ((uint64_t)asuint(depths[id.x]) << 32) | id.x;
             InterlockedMin(nearest[pixels[id.x]], key);
         }",
        "main",
        "cs_6_6", // D3D12 needs a 6.6 profile for 64-bit atomics
    );
    let resolve = device.create_compute(&shader, ComputeDesc { srv: &[&depths, &pixels], uav: &[&nearest], ..Default::default() })?;
    resolve.dispatch((samples / 64) as u32, 1, 1, &[])?;
    Ok(())
}
```

The same in WGSL. compushady compiles WGSL modules that use 64-bit atomics with 6.6 profiles for
D3D12 by itself:

```wgsl
@group(0) @binding(0) var<storage, read> depths: array<f32>;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> nearest: array<atomic<u64>>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let key = (u64(bitcast<u32>(depths[id.x])) << 32u) | u64(id.x);
    atomicMin(&nearest[pixels[id.x]], key);
}
```

Where they are available:

| Backend | `int64_atomics` | `int64_atomics_shared` |
|---|---|---|
| d3d12 | shader model 6.6, `Int64ShaderOps` and `AtomicInt64OnDescriptorHeapResourceSupported` | also `AtomicInt64OnGroupSharedSupported` |
| vulkan | `shaderInt64` and `shaderBufferInt64Atomics` (Vulkan 1.2, or `VK_KHR_shader_atomic_int64`) | also `shaderSharedInt64Atomics` |
| vulkan on MoltenVK | ❌ (MoltenVK translates to Metal with SPIRV-Cross, as below) | ❌ |
| metal | ❌: compushady translates shaders to MSL with SPIRV-Cross, which can't express any 64-bit atomic | ❌ |
| wgpu over D3D12 or Vulkan | `SHADER_INT64_ATOMIC_ALL_OPS` | the same (wgpu has it only with group-shared support) |
| wgpu over Metal, browsers | ❌ (wgpu has only 64-bit min and max there, which compushady's shaders can't use) | ❌ |

The RTX 3070 (D3D12 and Vulkan), WARP, the Radeon RX 6650 XT (RADV) and llvmpipe have both.
Notes:

* **wgpu over D3D12** compiles with FXC unless DXC is configured (`COMPUSHADY_DXC_PATH`,
  `COMPUSHADY_LIB_DIR` or `WGPU_DX12_COMPILER`). With FXC both capabilities are false.
* **wgpu over D3D12 refuses 64-bit literals beyond 32 bits**, in any shader, with atomics or
  not. naga writes such literals with suffixes (`uL`, `L`) that DXC reads as 32-bit, which would
  silently drop the high word (`0xFFFFFFFFFFFFFFFF` becomes `0xFFFFFFFF`). The d3d12 backend
  fixes naga's HLSL itself; wgpu writes its own, so there compushady refuses the module with
  `Error::Unsupported`. Compute such values at run time, read them from a buffer, or use the
  d3d12 backend. The refusal goes once naga writes 64-bit suffixes.
* **wgpu reports the adapter's features.** If DXC fails at device creation and compushady falls
  back to FXC, the capabilities still say true, and a 64-bit atomic shader then fails with wgpu's
  validation error.
* **Byte-address buffers only on D3D12.** DXC compiles `RWByteAddressBuffer::InterlockedMin64`
  and `InterlockedMax64` to SPIR-V as *32-bit* atomics, silently. So when HLSL is compiled to
  SPIR-V (Vulkan, wgpu, and Metal, which translates from it), a source that calls either one,
  after includes and macros, is refused with `Error::Unsupported`; use `RWStructuredBuffer<uint64_t>`
  with `InterlockedMin`/`InterlockedMax` instead. DXC doesn't compile the other `*64` byte-address
  methods to SPIR-V at all. DXIL is right for all of them. Reflection is not affected.
* **Refused everywhere:** 64-bit atomics on textures and typed buffers, and 64-bit float atomics.
  GLSL with `uint64_t` fails earlier: naga's GLSL front end doesn't know the type
  (`Error::Shader`).
* **A gap on D3D12.** DXIL marks 64-bit atomics on group-shared memory and on descriptor-heap
  resources, but not on plain buffers: those carry only the 64-bit integer flag, as any
  `uint64_t` code does. compushady refuses 64-bit integer shaders on a device without
  `Int64ShaderOps`. But a device with `Int64ShaderOps` and without 64-bit atomics on
  descriptor-heap resources reports no `int64_atomics`, yet its buffer-atomic shaders can't be
  told apart: creating the pipeline fails with the driver's error instead. No device we tested
  is in that case.
* **HLSL profiles:** DXC refuses 64-bit atomics in DXIL below shader model 6.6, so use `cs_6_6`
  (or `lib_6_6`, `ms_6_6`, ...). SPIR-V output ignores the profile's shader model.

The front ends have the same two capabilities: `compushady_device_has_int64_atomics` and
`compushady_device_has_int64_atomics_shared` in C (1 or 0), `Device.has_int64_atomics` and
`has_int64_atomics_shared` in Python, and `device.hasInt64Atomics` and `hasInt64AtomicsShared`
in JavaScript (always false in browsers).

**Source break.** `Capabilities` has the two new fields, so full struct literals need them (or
`..Default::default()`).

### Bindings across backends

HLSL registers map to the other backends like this:

* **SPIR-V:** an offset is added per class. `b0` is binding 0, `t0` is 1024, `u0` is 2048 and
  `s0` is 3072. Remember this when you write SPIR-V yourself.
* **Metal:** resources are renumbered per kind (buffers, textures) in binding order.
* **wgpu:** one bind group per class (0 CBV, 1 SRV, 2 UAV, 3 samplers).

Binding by name (`ComputeDesc::named`) avoids all of this.

### Big buffers and view limits

A buffer can be bigger than what one shader view of it can address. Past the view limits
drivers drop or wrap reads and writes without any error, so SRVs and UAVs past
[`Limits::max_structured_buffer_range`] bytes or [`Limits::max_texel_buffer_elements`] texels
are refused with `Error::Value` where they are bound (pipeline creation, `bind_*`, descriptor
heap writes), before the backend sees them. The message names the limit and the sizes.

* A view shows whole elements: `size` rounded down to the stride, the texel or 4 bytes. A
  4,096 MiB buffer of 12-byte elements shows 2^32 - 4 bytes and binds; one of 4,140 MiB doesn't.
* `max_structured_buffer_range` is at most 2^32 - 1 on every backend (HLSL's 32-bit byte
  offsets): D3D12 2^32 - 1, Vulkan `maxStorageBufferRange`, Metal 2^32 - 1, wgpu
  `max_storage_buffer_binding_size`. `max_texel_buffer_elements`: D3D12 2^27, Vulkan
  `maxTexelBufferElements`, Metal 2^28, wgpu as the bytes.
* CBVs are not refused: a buffer bigger than [`Limits::max_constant_buffer_range`] binds as a
  CBV of its first bytes (64 KiB on D3D12; an HLSL `cbuffer` holds no more).
* The buffer itself can be bigger ([`Limits::max_buffer_size`]): it can still be created, copied,
  and used for vertices, indices or indirect arguments.

## Cargo features

| Feature | Default | What it does |
|---|---|---|
| `vulkan`, `d3d12`, `metal`, `wgpu` | ✅ | backends (`d3d12` only builds on Windows, `metal` only on Apple platforms) |
| `kms` | ✅ | DRM/KMS presentation on Linux |
| `dxc` | ✅ | HLSL through DXC, loaded at run time |
| `naga` | ✅ | WGSL and GLSL |
| `spirv-cross` | ✅ | SPIR-V to MSL for Metal (built from source, needs a C++ compiler) |
| `dxc-download` | ✅ | downloads DXC at build time (skipped offline, on docs.rs, or with `COMPUSHADY_DXC_DOWNLOAD=0`) |

To keep only what you need, turn off the defaults:

```toml
compushady = { version = "1.0.0-alpha.3", default-features = false, features = ["vulkan", "naga"] }
```

## Environment variables

| Variable | Meaning |
|---|---|
| `COMPUSHADY_DXC_PATH` | DXC library (or folder) to load |
| `COMPUSHADY_LIB_DIR` | folder searched first for DXC |
| `COMPUSHADY_DXC_DOWNLOAD` | `0` skips the `dxc-download` feature's download |
| `COMPUSHADY_BREADCRUMBS` | `1` records breadcrumbs for device-lost reports on every device |

## Examples

The [examples](https://github.com/rdeioris/compushady/tree/main/crates/compushady/examples) run
from a clone of the repository with `cargo run -p compushady --example <name>`. They include
`devices`, `mandelbrot`, `triangle`, `red_screen`, `raytracer` and `rtx_cube`. There is also an
[Android example](https://github.com/rdeioris/compushady/tree/main/examples/android-mandelbrot).

## License

MIT
