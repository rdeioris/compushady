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
compushady = "1.0.0-alpha.6"
```

The version must be written in full: Cargo never picks a pre-release on its own. On Windows,
Linux and macOS the build also downloads DXC, the HLSL compiler (see [Shaders](#shaders)).

## Features

* **Five backends:** `d3d12` (Windows), `vulkan` (Windows, Linux, Android, and macOS through
  MoltenVK), `metal` (macOS, iOS), `webgpu` (wasm32: the browser's WebGPU through
  `navigator.gpu`, feature `webgpu`) and `webgl2` (wasm32: the browser's WebGL2, feature
  `webgl2`; a rasterizer without compute, see the main README's "WebGL2 limits").
* **Shaders in HLSL, WGSL or GLSL**, compiled for the device you run on: DXIL, SPIR-V, MSL or WGSL.
  You can also pass precompiled SPIR-V or MSL.
* **Resources:** buffers (raw, structured and typed), 1D/2D/3D textures with array slices and
  mip chains, samplers, explicit memory heaps, and sparse (tiled) resources on D3D12 and Vulkan.
* **Compute pipelines** (`Compute`): direct and indirect dispatches, and push constants.
* **Graphics pipelines** (`Rasterizer`): vertex/pixel shaders, render targets, depth, wireframe,
  multisampling (MSAA), indirect draws, and mesh/amplification shaders.
* **Ray tracing** (`RayTracer`, `Blas`, `Tlas`): native on D3D12 (DXR) and Vulkan, emulated
  on Metal.
* **Bindless resources:** bindless slots per pipeline, or an application-owned `DescriptorHeap`
  (Shader Model 6.6 `ResourceDescriptorHeap[i]`), with declared accesses that keep them out of
  full barriers, and acceleration structures in heaps where the device allows.
* **Buffer views** of any range, and **dynamic constant buffers** (an offset per operation).
* **Binding by name** through shader reflection (`named: &[("target", &texture)]`).
* **Async work:** every operation has a `*_submit()` variant that returns a `Fence`, and an
  `*_async()` variant that returns a future you can `.await` with any executor.
* **Compute and copy queues** that run next to the main queue where the hardware allows, with
  the waits between them inserted automatically.
* **Presentation:** swapchains for any [`raw-window-handle`](https://crates.io/crates/raw-window-handle)
  window (winit, glfw, SDL3, ...): Win32, X11, Wayland, AppKit/UIKit, Android and HTML canvases.
  On Linux there is also DRM/KMS, which presents to a display from the console.

### Backend support

| Feature | d3d12 | vulkan | metal |
|---|---|---|---|
| Compute, textures, samplers, swapchain | ✅ | ✅ | ✅ |
| Typed buffers (`Buffer<float4>`) | ✅ | ✅ | ✅ |
| Heaps | ✅ | ✅ | ✅ |
| Sparse (tiled) resources | ✅ | ✅ | ❌ |
| Push constants | ✅ | ✅ | ✅ |
| Rasterizer, indirect draws and dispatches | ✅ | ✅ | ✅ |
| Multisampling (MSAA) with resolve | ✅ (up to 8 samples) | ✅ (up to 8 samples) | ✅ (up to 8 samples) |
| GPU draw counts | ✅ | ✅ (`VK_KHR_draw_indirect_count`) | ❌ |
| Mesh and amplification shaders | ✅ (tier 1) | ✅ (`VK_EXT_mesh_shader`) | ✅ (Metal 3) |
| [Variable rate shading](#variable-rate-shading) | ✅ (tier 1; images on tier 2) | ✅ (`VK_KHR_fragment_shading_rate`) | ❌ |
| Ray tracing pipelines | ✅ (DXR 1.1) | ✅ | ✅ (emulated) |
| [Shader Execution Reordering](#shader-execution-reordering-on-d3d12) (`shader_execution_reordering`) | ✅ (SM 6.9: the Agility SDK) | ✅ (`VK_EXT_ray_tracing_invocation_reorder`, or the NV one) | ❌ (the call does nothing) |
| [Hit objects](#hit-objects) (`hit_objects`) | ✅ (SM 6.9: the Agility SDK) | ✅ (`VK_EXT_ray_tracing_invocation_reorder`, or the NV one) | ❌ (emulated, same image) |
| Bindless slots | ✅ | ✅ (not MoltenVK) | ✅ |
| `DescriptorHeap` | ✅ | ✅ (not MoltenVK) | ❌ |
| [Declared heap accesses](#declaring-heap-accesses) | ✅ | ✅ | ✅ (bindless slots) |
| [Dynamic constant buffers](#dynamic-constant-buffers), [buffer views](#buffer-views) | ✅ | ✅ | ✅ |
| [TLAS in heaps and bindless slots](#acceleration-structures-in-heaps) | ✅ (with ray tracing) | per device (NVIDIA yes, RADV no) | ❌ |
| 16-bit shader types (`enable_16bit_types`) | ✅ (SM 6.2) | ✅ (`shaderInt16`, `shaderFloat16`, `storageBuffer16BitAccess`, `uniformAndStorageBuffer16BitAccess`) | ✅ |
| Reusable command lists | ✅ (native) | ✅ (native) | ✅ (recorded again) |
| [Compute and copy queues](#compute-and-copy-queues) | ✅ | ✅ (timeline semaphores and a second queue) | ✅ |
| [64-bit atomics](#64-bit-atomics) | ✅ (SM 6.6) | ✅ (`shaderBufferInt64Atomics`; not MoltenVK) | ❌ |
| KMS presentation | ❌ | ✅ (Linux) | ❌ |
| [Drawing into swapchain images](#drawing-straight-into-the-swapchain-images) (`acquire`) | ✅ | ✅ (timeline semaphores; not KMS) | ✅ |
| Adapter LUID (`luid`) | ✅ | ✅ (where the driver reports one: Windows; Linux drivers rarely) | ✅ (`registryID`, as MoltenVK) |

When a device lacks a feature, you get an `Error` that names the missing feature.
`Device::capabilities()` lets you check before you start.

## Your first compute shader

[`Device::discover`] opens every adapter of a backend (on D3D12 a probe each); [`Device::open`]
opens one, by LUID ([`DeviceInfo::luid`], as another API names the GPU), and
[`Device::open_with`] by [`AdapterSelector`] (a LUID or an index) with [`BackendOptions`]; so
does `BackendOptions::adapter` for `discover_with`. C API: `compushady_device_open`.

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
or CPU-readable (`HeapType::Readback`). You move data between them with `copy_to`.

`Resource::map` gives the address of an Upload, Readback or
[cross-device](#several-gpus-one-buffer) buffer's own memory (a `Mapped`, which keeps the buffer
alive): no copy in either direction, on every native backend. `upload` and `readback` copy:

```rust,no_run
use compushady::*;

fn main() -> Result<()> {
    let device = Device::best(BackendKind::platform_default())?;

    // An 8x8 RGBA texture, and a staging buffer big enough for it.
    let texture = device.create_texture(TextureDesc::d2(8, 8, Format::R8G8B8A8_UNORM))?;
    let staging = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Upload, ..Default::default() })?;

    // Texture rows can be padded (256 bytes on D3D12 and WebGPU): upload2d lays the tightly packed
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

### Multisampling (MSAA)

A 2D texture with `samples` 2, 4 or 8 is a multisampled render or depth target. The rasterizer
keeps that many samples per pixel; `resolve_to` averages them into an ordinary texture, which is
what gets copied, read back or presented (a multisampled texture refuses all three).

```rust,no_run
# use compushady::*;
# fn main() -> Result<()> {
# let device = Device::best(BackendKind::platform_default())?;
# let (vs, ps) = (shaders::hlsl("", "vs", "vs_6_0"), shaders::hlsl("", "ps", "ps_6_0"));
let format = Format::R8G8B8A8_UNORM;
assert!(device.sample_counts(format).contains(&4)); // [1, 2, 4, 8] on most desktop GPUs
let target = device.create_texture(TextureDesc::d2(256, 256, format).with_samples(4))?;
// The pipeline takes the sample count of its targets; one made of formats sets `samples`.
let rasterizer = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv: &[&target], ..Default::default() })?;
rasterizer.clear([0.0, 0.0, 0.0, 1.0])?;
rasterizer.draw(3, 1, 0, 0, &[])?;

let resolved = device.create_texture(TextureDesc::d2(256, 256, format))?;
target.resolve_to(&resolved)?; // or CommandList::resolve, resolve_to_submit, resolve_to_async
# Ok(())
# }
```

Render passes check the counts: the targets of a pass share one, and a draw whose pipeline has
another is refused. Colour formats resolve; depth and integer formats do not (`Unsupported`),
but any multisampled texture binds as an SRV and is read sample by sample (`Texture2DMS<T>`,
`Load(pixel, sample)`). A pixel shader that takes `SV_SampleIndex` runs once per sample. A
multisampled texture has one mip, no views and no UAV, and is never sparse, shared or placed
in a heap. It has one slice, except on D3D12 and Vulkan, where it can have several: the targets
of a multisampled multiview pass, resolved slice by slice into a texture of as many. WebGPU
multisamples at 4 only.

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

### Drawing straight into the swapchain images

`present` copies the texture into the image with a submission of its own. To skip both, draw into
the image itself: `acquire` gives it as a `Texture`, the app's own lists render to it (or copy to
it, or read it in shaders where the backend allows that), and `present_acquired` only presents.

```rust,ignore
loop {
    if swapchain.out_of_date() {
        targets.clear(); // drop the textures of the old images and what was made for them
    }
    let image = swapchain.acquire()?;
    let target = targets.entry_for(&image); // e.g. a Vec of (Texture, Framebuffer) found with Texture::same
    let mut list = device.create_command_list()?;
    list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &image, load: Load::Clear([0.0, 0.0, 0.0, 1.0]), store: true, resolve: None }], depth: None })?;
    // draw...
    list.end_render()?;
    device.submit(list)?;
    swapchain.present_acquired()?;
}
```

- The lists that use the image return it, at their end, to the state the display reads:
  D3D12 PRESENT, Vulkan PRESENT_SRC_KHR. Nothing else is submitted for it. Vulkan: `acquire`
  submits an empty batch that waits for the acquire semaphore (the queue's next lists wait for
  it through the queue's timeline semaphore), and `present_acquired` an empty batch that signals
  the semaphore the present waits for. Metal: `present_acquired` commits a command buffer that
  only presents the drawable.
- Main queue lists only. The image's contents are undefined when it is acquired: clear it or
  write all of it.
- Each image is one `Texture` while the images last: `Texture::same` is true between the
  textures of two acquires of the same image, so bindings and pipelines made for it can be kept.
- Resizing: `out_of_date` turns true when the window's size changed. Drop the textures of the
  old images (and what was made for them) and acquire again: the images are rebuilt at the new
  size once nothing holds the old ones (on D3D12 `ResizeBuffers` needs every reference gone;
  until then the old buffers stay, stretched). A texture of an image from before a resize must
  not be used once a later acquire gave textures of the new size.
- Usage: render target and copy destination everywhere; copy source and shader reads on D3D12,
  and on Vulkan and Metal where the surface and format allow them; UAV where the backend
  allows storage on the format (Vulkan surfaces that list `STORAGE`; never D3D12 swapchains).
- Not on KMS swapchains (`Unsupported`: use `present`), nor on Vulkan devices without
  timeline semaphores.
- `present` keeps working as before, on the same swapchain.

In C: `compushady_swapchain_acquire`, `compushady_swapchain_present_acquired`,
`compushady_swapchain_out_of_date`, `compushady_resource_same` (and
`compushady_utils_window_acquire`, `_present_acquired`, `_out_of_date`, `_set_size` for the
windows of `compushady_utils_app`). Python: `Swapchain.acquire()` (the same `Texture2D` object for
the same image), `present_acquired()`, `out_of_date`, and the same on `compushady.utils.Window`.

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

## Indirect execution

An indirect call reads its arguments from a GPU buffer when the GPU runs it, so an earlier pass
(a compute shader, typically) decides how much work follows, with no readback. Every form is a
one-shot call (with `_submit` and `_async`) and a `CommandList` operation:

| Call | Reads | Backends |
|---|---|---|
| `Compute::dispatch_indirect(args, offset, push)` | one record | all |
| `Rasterizer::draw_indirect(DrawIndirect::new(args, offset), push)` | one record | all |
| `Rasterizer::draw_indexed_indirect(index_buffer, index_offset, format, DrawIndirect::indexed(args, offset), push)` | one record | all |
| `DrawIndirect::multi(args, offset, draw_count, stride)` | `draw_count` records, `stride` bytes apart | all |
| `.with_count(count, count_offset)` | the smaller of `draw_count` and the u32 in `count` | `Capabilities::draw_indirect_count` |
| `Rasterizer::dispatch_mesh_indirect`, `RayTracer::dispatch_rays_indirect` | see their sections | mesh shaders, ray tracing pipelines |

In a list, `draw_indexed_indirect(rasterizer, indirect, push)` runs inside a render pass after
`set_index_buffer`; the other forms are recorded as their one-shot calls are made.

**Argument layouts.** compushady defines its own, the same on every backend: little-endian
32-bit words, at an offset that is a multiple of 4.

| Record | Size | Words |
|---|---|---|
| dispatch (`DISPATCH_MESH_ARGS_SIZE`, also for compute) | 12 | groups x, y, z |
| draw (`DRAW_INDIRECT_ARGS_SIZE`) | 16 | vertex count, instance count, first vertex, first instance |
| indexed draw (`DRAW_INDEXED_INDIRECT_ARGS_SIZE`) | 20 | index count, instance count, first index, base vertex (signed), first instance |
| rays (`DISPATCH_RAYS_ARGS_SIZE`) | 12 | width, height, depth |
| count | 4 | number of draws |

A stride is a multiple of 4 and at least the record's size, so records can sit inside larger
structures. The native calls differ (D3D12 runs every form through `ExecuteIndirect` and a
command signature, Vulkan and Metal have a call per form, Metal and WebGPU have no stride, a ray
dispatch has a different structure in each API) and the backends convert. What a shader sees is
not converted: `SV_VertexID` and `SV_InstanceID` include the first vertex, base vertex and first
instance on Vulkan, Metal and WebGPU, and not on D3D12. Keep them 0 in portable code and pass
per-draw data another way.

```rust,no_run
use compushady::*;
# fn record(device: &Device, cull: &Shader, rasterizer: &Rasterizer) -> Result<()> {
// up to 1024 draws, and how many of them the cull pass kept
let draws = device.create_buffer(BufferDesc { size: 1024 * DRAW_INDIRECT_ARGS_SIZE as u64, stride: 4, ..Default::default() })?;
let count = device.create_buffer(BufferDesc { size: 4, stride: 4, ..Default::default() })?;
let culler = device.create_compute(cull, ComputeDesc { uav: &[&draws, &count], ..Default::default() })?;
let mut list = device.create_command_list()?;
list.dispatch(&culler, 16, 1, 1, &[])?; // writes the records and the count
let all = DrawIndirect::multi(&draws, 0, 1024, DRAW_INDIRECT_ARGS_SIZE);
if device.capabilities().draw_indirect_count {
    list.draw_indirect(rasterizer, all.with_count(&count, 0), &[])?; // ordered after the writes
} else {
    list.draw_indirect(rasterizer, all, &[])?; // the cull pass zeroes the records it drops
}
device.submit(list)?.wait()?;
# Ok(())
# }
```

* **Counts.** `Capabilities::draw_indirect_count` is true on D3D12 and on Vulkan with
  `VK_KHR_draw_indirect_count` (core in 1.2). Metal has no call that takes a count, and
  browsers have none either. Without it a draw with a count is `Error::Unsupported`. A count
  above `draw_count` draws `draw_count`.
* **Multi-draws** without a count work everywhere: where the API has no multi-draw (Metal,
  WebGPU, Vulkan without `multiDrawIndirect`) the backend issues one indirect
  draw per record. A record with a vertex or instance count of 0 draws nothing.
* **Buffers.** Arguments and counts live in buffers, not in buffer views or textures (and
  dispatch arguments not in Readback buffers), and the whole range
  (`offset + stride * (draw_count - 1) + size`) must fit: anything else is `Error::Value` when
  the call is made. What the GPU writes there is not checked.
* **Ordering.** In a list, a dispatch that writes the buffer and the indirect call that reads it
  are ordered by the list (the barrier is inserted for you). One-shot calls each wait, so they
  are ordered too.
* The C API has `compushady_compute_dispatch_indirect`, `compushady_rasterizer_draw_indirect`,
  `compushady_rasterizer_draw_indexed_indirect`, their `compushady_command_list_*` forms (each
  takes a `count` resource that may be NULL) and `compushady_device_has_draw_indirect_count`.
  Python has `Compute.dispatch_indirect`, `Rasterizer.draw_indirect` and
  `Rasterizer.draw_indexed_indirect` (with `_submit` and `_async`), the same names on
  `CommandList`, and `device.has_draw_indirect_count`. JavaScript has `dispatchIndirect`, and on
  `CommandList` `drawIndirect` and `drawIndexedIndirect`, without counts
  (`hasDrawIndirectCount` is false in browsers).

`examples/indirect.rs` culls a grid of quads on the GPU and draws the survivors with one
indirect draw.

## Variable rate shading

A draw can run its pixel shader once per block of pixels instead of once per pixel
(`Capabilities::shading_rate`: D3D12 and Vulkan with `VK_KHR_fragment_shading_rate`; false on
Metal). `Device::shading_rate_limits` says which `ShadingRate`s the device has (1x1,
2x1 and 2x2 always; 1x2, 2x4, 4x2 and 4x4 where available), whether shading rate images are
supported (`Capabilities::shading_rate_image`) and their tile size.

```rust,ignore
// the whole draw in 2 x 2 blocks
rasterizer.draw_shaded(Shading::Rate(ShadingRate::R2x2), 3, 1, 0, 0, &[])?;

// a rate per tile: the left half coarse, the right half fine
let image = device.create_shading_rate_image(target.info().width(), target.info().height())?;
let rates: Vec<_> = (0..image.info().height())
    .flat_map(|_| (0..image.info().width()).map(|x| if x < image.info().width() / 2 { ShadingRate::R2x2 } else { ShadingRate::R1x1 }))
    .collect();
device.upload_shading_rates(&image, &rates)?;
rasterizer.draw_shaded(Shading::Image(&image), 3, 1, 0, 0, &[])?;

// in a render pass, for draws of any kind
list.begin_render(&pass)?;
list.set_shading_rate(ShadingRate::R2x2)?;   // or, once and before the draws: list.set_shading_rate_image(&image)?
list.draw(&rasterizer, 3, 1, 0, 0, &[])?;
list.end_render()?;
```

A shading rate image is an `R8_UINT` texture (`SHADING_RATE_IMAGE_FORMAT`) with one texel per
tile of `image_tile_size` pixels, undefined until written. `upload_shading_rates` writes it
from the CPU; a compute shader can write it as a UAV (`RWTexture2D<uint>`), and a copy from a buffer works too: the byte of a
rate is `ShadingRate::image_value`, `log2(width) << 2 | log2(height)`, the same on both
backends.

There is no combiner to choose. A pass has either rates set per draw or an image, and with an
image the image alone decides: it replaces the per-draw rate (`OVERRIDE` on D3D12, `REPLACE`
on Vulkan), the one combination every device with images has (min, max and sum are optional
on Vulkan). Rates written per primitive (`SV_ShadingRate`) are ignored. A rate or an image the
device lacks is `Error::Unsupported`; on Vulkan images also need dynamic rendering.
A multisampled pass takes the rates its sample count has
(`ShadingRateLimits::rates_at`: on D3D12 those whose coarse pixel holds 16 samples at most, on
Vulkan those the device lists for the count), and an image, whose tiles asking for more are
shaded at a smaller rate. A multiview pass takes an image too, the same for every view. C has `compushady_device_shading_rate_limits`,
`compushady_rasterizer_draw_shaded`, `compushady_command_list_set_shading_rate` and
`..._set_shading_rate_image`; Python `Rasterizer.draw(shading_rate=..., shading_rate_image=...)`
and `ShadingRateImage`.

`examples/shading_rate.rs` draws with an image that is fine in the middle and coarse at the
edges.

## Multiview

One draw can render to several views at once (`Capabilities::max_views`: 4 on D3D12 with view
instancing, the device's `maxMultiviewViewCount` on Vulkan, up to 8 on Metal through vertex
amplification): the two eyes of a headset, the cascades of a shadow map. The targets of the render
pass are 2D arrays (or views of several slices of one) with one slice per view, the pipeline
has that many `RasterizerDesc::views`, and the shaders read the view as `SV_ViewID` (HLSL
profiles 6.1 and up; `@builtin(view_index)` in WGSL). View `i` goes to slice `i`.

```rust,no_run
# use compushady::*;
# fn run(device: Device, vs: Shader, ps: Shader, cameras: Buffer) -> Result<()> {
let eyes = device.create_texture(TextureDesc::d2(1024, 1024, Format::R8G8B8A8_UNORM).with_slices(2))?;
let depth = device.create_texture(TextureDesc::d2(1024, 1024, Format::D32_FLOAT).with_slices(2))?;
let rasterizer = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[Format::R8G8B8A8_UNORM], dsv_format: Some(Format::D32_FLOAT), cbv: &[&cameras], views: 2, ..Default::default() })?;
let mut list = device.create_command_list()?;
list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &eyes, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: Some(DepthTarget::new(&depth, Load::Clear(1.0), true)) })?;
list.draw(&rasterizer, 36, 1, 0, 0, &[])?; // both eyes
list.end_render()?;
device.submit(list)?.wait()?;
# Ok(())
# }
```

Every target of the pass has the same number of slices, and a pipeline draws only in passes
of its number of views. A view of one slice is still an ordinary target. Multisampled targets
are multisampled arrays of as many slices, resolved into an array of as many. A shading rate
image applies to every view. Not with mesh shaders or baked targets (`rtv`/`dsv`).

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
* dynamic constant-buffer offsets and heap access declarations;
* the resources a pipeline is bound to: a rebind after `finish` does not reach the recorded list;
* which timestamp slots a `resolve_timestamps` treats as written. On Metal, which records the
  list again at each submission (below), this is decided again at each submission.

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
* `write_transforms(&[(index, transform)])` moves instances already written, in any order, and
  keeps the rest of each: a copy of the transform per instance, where `write_range` stores whole
  instances (and their BLAS references). An index past the count written is `Error::Value`, with
  nothing written. Rust only.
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
* `build_tlas_from` works in one-shot lists too.

**How each backend resubmits.**
* **D3D12** executes the recorded native lists again, behind a small prefix of barriers. A list
  that is still executing cannot be executed again (debug-layer error 553), so a recorded list
  keeps two native copies and alternates between them: `finish` records the list a second time,
  and the list takes twice the command memory. A submission that finds both copies still running
  (three or more submissions deep) records the list again into a one-shot list instead: the
  same results, at the CPU cost of recording.
* **Vulkan** executes the recorded command buffer again (begun with `SIMULTANEOUS_USE`, which
  measured no GPU cost), behind a prefix of barriers when one is needed.
* **Metal** command buffers can be committed only once, so every submission records the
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
* **Persistence:** the transforms stay until a later GPU write or a CPU `write`/`write_range`/`write_transforms`
  (the last write in time wins). Writes to entries at or past the written count are allowed and
  do nothing (those entries are inactive).
* **The CPU waits:** `write`, `write_range` and `write_transforms` are `Error::Value` while a submission holding a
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
  `Error::Unsupported` without ray tracing.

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
* a list that reaches resources compushady can't see (a heap or bindless operation without a
  [declaration](#declaring-heap-accesses)), a list that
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
| WebGPU | aliased | aliased | as `timestamps` |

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
* A BLAS created with `AccelFlags::frozen` is built once (a second build, or `allow_update`, is
  `Error::Value`). Once its build is done on the GPU, the lists recorded after that read it through
  TLASes without tracking it: no per-BLAS barrier, wait or bookkeeping at submit, which matters for
  scenes of thousands of BLASes. Each TLAS keeps the BLASes it references alive (and the ones it
  referenced before a rebuild until that rebuild is done), so dropping a frozen `Blas` is safe.
* Creating a BLAS reserves the worst case for its geometry. `Device::compact_blases` copies built
  BLASes created with `AccelFlags::compact` into the memory they really take, often half or less:
  build, compact many in one call (it waits for the GPU twice, whatever their number), then use the
  copies and drop the originals. A copy traces the same and is never built again, so `compact`
  excludes `allow_update`. Both take memory during the call: compact a large scene in parts.
* A device keeps up to 256 MiB of build scratch memory for later builds and, on Vulkan, as much of
  the memory of dropped `compact` originals for the next part. Once a scene is built,
  `Device::trim_scratch` (after `wait_idle`) releases both; later builds take what they need again.
  Do it before creating what the frames use, which can then have that memory.
* Moving instances (`TlasInstances::write_range` with the same BLASes and flags) keeps the TLAS's
  BLAS set: a submit that refits the TLAS does no work per BLAS.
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

### Shader Execution Reordering on D3D12

`dx::MaybeReorderThread(hint, bits)` in a ray generation shader lets the GPU regroup threads by
`hint` before they shade, so threads with the same material run together. Every backend compiles
the call, and where the device cannot reorder it does nothing (reordering never changes a
result). On D3D12 it needs Shader Model 6.9, which Windows' own D3D12 runtime does not have yet:
it comes with Microsoft's [Agility SDK](https://www.nuget.org/packages/Microsoft.Direct3D.D3D12)
(1.619 or later). Unpack the package and point `COMPUSHADY_D3D12_SDK` at its
`build/native/bin/x64` folder (the one holding `D3D12Core.dll`): compushady then creates every
D3D12 device on that runtime. On a device that reorders (NVIDIA today), a ray tracing library
whose own source calls `MaybeReorderThread` is compiled as `lib_6_9` whatever its target, with
payload access qualifiers off as below Shader Model 6.7, so the same library still runs
everywhere. A `d3d10warp.dll` in the same folder (the
[WARP package](https://www.nuget.org/packages/Microsoft.Direct3D.WARP)'s) replaces Windows' WARP,
the software adapter: WARP 1.0.23 has Shader Model 6.9 and reorders, which is how the tests run
it without a GPU (`COMPUSHADY_D3D12_WARP=1` opens WARP alone).

### Hit objects

A hint must be known before the ray is traced. A hit object lets the GPU regroup threads by what
their rays hit, after the traversal and before the closest hit or miss shader. Write Shader Model
6.9's `dx::HitObject` in any ray tracing library, whatever its target:

```hlsl
Payload payload = (Payload)0;
dx::HitObject hit = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
dx::MaybeReorderThread(hit); // or (hit, hint, bits)
dx::HitObject::Invoke(hit, payload);
```

`Capabilities::hit_objects` says whether the device has hit objects of its own: Vulkan with
`VK_EXT_ray_tracing_invocation_reorder` or NVIDIA's older `VK_NV_ray_tracing_invocation_reorder`,
D3D12 with Shader Model 6.9 (the Agility SDK, as above). They regroup threads only where
`Capabilities::shader_execution_reordering` is true too. Elsewhere the same library draws the same
image without reordering: on Vulkan and D3D12 `Invoke` does the whole `TraceRay`, and on Metal the
emulation keeps the hit until `Invoke`. There is nothing to gain there, so a renderer may prefer
its plain `TraceRay` library.

Reordering has a cost, so it pays only where threads want different shaders and those take long.
`examples/hit_objects_bench.rs`, a path tracer over 8000 cubes of 16 materials with a closest hit
shader each, 1920x1080 on an RTX PRO 4000 Blackwell SFF (Vulkan, driver 595.112.07), median GPU ms:

| Rays per path | Shader loop | `TraceRay` | hit objects | reordered by hit | gain |
|---|---|---|---|---|---|
| 1 (camera rays) | 0 | 0.24 | 0.25 | 0.39 | 0.62x |
| 1 | 32 | 0.28 | 0.29 | 0.51 | 0.56x |
| 1 | 256 | 1.14 | 1.15 | 1.24 | 0.92x |
| up to 8 | 0 | 1.90 | 1.94 | 2.39 | 0.79x |
| up to 8 | 32 | 6.54 | 6.61 | 2.89 | 2.3x |
| up to 8 | 256 | 46.3 | 45.7 | 5.6 | 8.3x |

Runs differ by up to a tenth. Hit objects alone cost next to nothing. Camera rays, whose neighbours hit the same things, and
cheap shaders are better off without the reordering: measure it in your own renderer.

On D3D12 the library is raised to `lib_6_9` as for the hint, when its own source has the type. DXIL
given as bytes (the C API) has the hit objects only if it was compiled as `lib_6_9`.

Outside D3D12's Shader Model 6.9:

* The queries are `IsHit`, `IsMiss`, `GetInstanceIndex`, `GetInstanceID`, `GetGeometryIndex`,
  `GetPrimitiveIndex`, `GetHitKind`, `GetRayTCurrent`, `GetRayTMin`, `GetRayFlags`,
  `GetWorldRayOrigin` and `GetWorldRayDirection`. The rest of `dx::HitObject` (`MakeMiss`,
  `MakeNop`, `FromRayQuery`, `GetAttributes`, the shader table...) does not compile.
* The library needs HLSL 2021 (DXC's default).
* On Vulkan one hit object at a time is the device's own. Invoking one that a later
  `dx::HitObject::TraceRay` replaced traces its ray again (the payload is not touched twice), and
  reordering by it uses only the hint: trace, reorder and invoke one ray before tracing the next.
* On Vulkan a `dx::HitObject` comes from one `TraceRay` call: choose the ray in the branches of an
  `if`, not the call.

Without hit objects, on Vulkan and D3D12:

* A library that queries what was hit finds it with a ray query first, so the ray is traced twice,
  and pipelines with any hit or intersection shaders are refused (`Error::Unsupported`): a ray
  query runs neither.
* Any hit shaders run in `Invoke`: what they write to the payload is not there before it.

NVIDIA's Vulkan driver (595.112.07 on an RTX PRO 4000 Blackwell) can lose what an any hit shader
wrote to the payload, when the thread is reordered between the trace and `Invoke`. It happens when
the shader, where it lets a hit through, stores a member's own value back in it, as DXC's code
always does. compushady removes those stores on NVIDIA devices, from SPIR-V given as bytes too.

`COMPUSHADY_NO_HIT_OBJECTS=1` turns the device's hit objects off, to test a library without them.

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

## Bindless resources

A pipeline can read resources without a slot each, in two ways:

* **Bindless slots** (`bindless: n` in `ComputeDesc` and `RasterizerDesc`): the slot lists become
  descriptor arrays that the shader indexes (`ResourceDescriptorHeap[i]`).
* **A `DescriptorHeap`** (`create_descriptor_heap`, then `add_srv`, `add_uav`, `add_cbv` and
  `add_sampler`, which return stable indices): a pipeline created with `heap: Some(&heap)` reads
  every resource from it with Shader Model 6.6 `ResourceDescriptorHeap[i]` and
  `SamplerDescriptorHeap[i]`, and takes the indices in push constants or buffers.

Both need D3D12, Vulkan (not MoltenVK) or Metal (bindless slots only: Metal has no
`DescriptorHeap`); WebGPU has neither.

### Declaring heap accesses

compushady can't see which resources a shader reaches through a heap or bindless slots. Without
more information, every operation on such a pipeline gets a full barrier before it and leaves
every resource's state unknown after it. That has costs beyond the barriers: on D3D12 the list is
split into several `ExecuteCommandLists` around the operation, and with
[compute and copy queues](#compute-and-copy-queues) the list waits for everything submitted on
the other queues.

A declaration removes all of that. It lists what the operation reaches through the heap, and
the operation is then tracked like one that binds those resources in slots: it gets only the
barriers they need.

```rust,no_run
# use compushady::*;
# fn run(device: Device, heap: DescriptorHeap, shade: Compute, blur: Compute, albedo: Texture, gbuffer: Texture, output: Texture) -> Result<()> {
let mut list = device.create_command_list()?;
// Every following heap or bindless operation reads `albedo` and writes `gbuffer`.
list.set_heap_accesses(&[(&albedo, HeapAccess::Read), (&gbuffer, HeapAccess::Write)])?;
list.dispatch(&shade, 64, 64, 1, &[])?;
// Only the next one: added to the sticky declaration.
list.heap_accesses(&[(&output, HeapAccess::Write)])?;
list.dispatch(&blur, 64, 64, 1, &[])?; // only the barriers its declared resources need
list.clear_heap_accesses();
device.submit(list)?.wait()?;
# Ok(())
# }
```

* `heap_accesses` applies to the next operation on a heap or bindless pipeline (operations on
  other pipelines, copies and builds leave it in place); `set_heap_accesses` to all of them until
  it is replaced or `clear_heap_accesses`. With both, the operation uses the union.
* An empty list is a declaration too: the operation reaches nothing beyond its slots.
* `Read` is tracked as a shader read; `Write` and `ReadWrite` as a storage (UAV) access. A TLAS
  declared `Read` also reads the BLASes of its last build, as a TLAS in a slot does. An
  acceleration structure declared `Write` or `ReadWrite` is `Error::Value`. A texture view declares
  only its mips and slices; a buffer view declares its whole buffer.
* Inside a render pass a declaration applies to the next draw, but all of a pass's barriers come
  before it, so the declarations of its draws take effect at the pass start. The pass is fenced as
  a whole only if one of its heap or bindless draws has no declaration.
* A recorded list repeats its declarations at every submission.
* On Metal a declared bindless operation continues the current encoder instead of starting an
  untracked one. Residency is unchanged: every bindless slot's resource is still made resident.

**The declaration is a promise.** A resource the operation reaches through the heap without
declaring it, or declares as read while writing it, is not ordered against the other operations
of the list: a data race. Debug validation does not catch it. Vulkan synchronization validation
does not track accesses through partially bound or update-after-bind descriptors (every heap
entry and bindless slot), and D3D12 GPU-based validation reported nothing when a declaration
was dropped in the tests. Wrong results are the only symptom, so test with and without
declarations when you add them.

### Dynamic constant buffers

Per-draw or per-dispatch constants larger than push constants can live in one buffer, with each
operation reading its own window of it. `dynamic_cbv` (on `ComputeDesc`, `RasterizerDesc`, for
vertex and mesh pipelines, and `RayTracerDesc`) gives the window size in bytes of CBV slots
`0..dynamic_cbv.len()`, and `CommandList::set_dynamic_offsets` sets where each window starts:

```rust,no_run
# use compushady::*;
# fn run(device: Device, shader: Shader, records: Buffer, out: Buffer) -> Result<()> {
// `records` holds 16 records of 256 bytes; the shader's `cbuffer` at b0 is 16 bytes.
let compute = device.create_compute(&shader, ComputeDesc { cbv: &[&records], uav: &[&out], dynamic_cbv: &[16], ..Default::default() })?;
let mut list = device.create_command_list()?;
for i in 0..16u32 {
    list.set_dynamic_offsets(&[i * 256])?;
    list.dispatch(&compute, 1, 1, 1, &[])?;
}
device.submit(list)?.wait()?;
# Ok(())
# }
```

* At most [`MAX_DYNAMIC_CBV`] (8) dynamic slots, each window a non-zero multiple of 16 bytes and
  at most `Limits::max_constant_buffer_range`. The slots must be bound when the pipeline is
  created, to buffers (or buffer views) of at least the window, and the shader must declare a
  constant buffer there (checked where compushady has the shader's reflection).
* Offsets are multiples of [`DYNAMIC_OFFSET_ALIGNMENT`] (256). They stay set until the next
  `set_dynamic_offsets`, whatever the pipeline. An operation on a pipeline with `n` dynamic slots
  needs exactly `n` offsets set, each keeping the window inside what is bound at the slot (a
  view's offset and size included); otherwise it is an `Error::Value` and nothing is recorded.
  Pipelines without dynamic slots ignore the offsets.
* Inside a render pass each draw keeps the offsets set when it is recorded. A recorded list
  repeats them at every submission.
* One-shot calls (`Compute::dispatch`, `Rasterizer::draw`, ...) read every dynamic slot at
  offset 0.
* The buffer is tracked as a whole, like any CBV: changing offsets needs no barrier.
* Not on `DescriptorHeap` pipelines (`Error::Unsupported`). Bindless-slot pipelines can have them.
* `Capabilities::dynamic_constant_buffers` is true on all four backends.

How the backends do it:

| Backend | Pipeline | Per operation |
|---|---|---|
| D3D12 | a root CBV per stage that reads the slot | the buffer's GPU address plus view offset plus offset |
| Vulkan | `UNIFORM_BUFFER_DYNAMIC` descriptors in a set of their own, set 1 (compushady moves the shader's bindings there; an update-after-bind bindless set can't hold them) | `pDynamicOffsets` |
| Metal | the CBV's own buffer index | `setBuffer:offset:atIndex:` |
| WebGPU | `hasDynamicOffset` in group 0 | `setBindGroup` offsets |

* D3D12 checks the 64-DWORD root signature budget for every pipeline now, and a pipeline over it
  is `Error::Unsupported("root signature too large ...")` (it used to fail in serialization with
  `Error::Backend`).
* Vulkan refuses more dynamic slots than `maxDescriptorSetUniformBuffersDynamic` (15 on an RTX
  3070, 16 on RADV), and WebGPU more than `maxDynamicUniformBuffersPerPipelineLayout`, with
  `Error::Unsupported`.
* In a bindless pipeline, a dynamic slot read through `ResourceDescriptorHeap[i]` instead of its
  `cbuffer` shows the buffer at its view offset, without the dynamic offset.

### Buffer views

[`Resource::buffer_view`] makes a view of a range of a buffer, with its own stride or format. It
binds anywhere a buffer does: slots, `named` and a `DescriptorHeap` (`add_srv`, `add_uav`,
`add_cbv`). Sub-allocated data (a shared mesh buffer, a per-frame ring) binds without copies, and
`GetDimensions` reports the view's size.

```rust,no_run
# use compushady::*;
# fn run(device: Device, meshes: Buffer) -> Result<()> {
// 1,024 elements of 16 bytes at byte 65,536 of a shared buffer, as a StructuredBuffer.
let view = meshes.buffer_view(&BufferViewDesc { offset: 65536, size: 16384, stride: 16, ..Default::default() })?;
# Ok(())
# }
```

* [`BufferViewDesc`]: `offset`, `size` (0: to the end), `stride` (0: the buffer's) and `format`
  (`None`: the buffer's). `Default` is the whole buffer.
* `offset` is a multiple of what each kind the view binds as needs (16 for raw views, the stride
  for structured views, the texel size for typed views) and of
  `Limits::min_buffer_view_offset_alignment`: 16 on D3D12; on Vulkan the largest of 16 and
  `min{Storage,Uniform,Texel}BufferOffsetAlignment` (64 on an RTX 3070, 16 on RADV); 256 on
  Metal and WebGPU. `size` is whole elements (4 bytes for raw views). An empty view, or a range
  past the end of the buffer, is an `Error::Value`.
* Bound as a CBV, a view must start at a multiple of 256 and show at most
  `Limits::max_constant_buffer_range` bytes. That is checked where it is bound as one (a whole
  buffer still binds as a CBV of its first bytes).
* Each view is checked against the view limits with its own size, so a buffer too big to bind
  whole binds through smaller views (see [Big buffers and view limits](#big-buffers-and-view-limits)).
* A view keeps its buffer alive and is tracked as the whole buffer: two views of disjoint ranges
  written in one list are still ordered by a barrier.
* Views are refused (`Error::Value`) where an operation takes a buffer and an offset of its own:
  copies, `upload`, `readback` and mapping, indirect arguments and counts, index buffers, BLAS
  inputs, the `write_tlas_transforms` source and the `resolve_timestamps` destination. Pass the
  buffer and add the view's offset. A view of a view, of a texture or of an acceleration
  structure is an `Error::Value`; `Resource::view` stays for textures.

Backends: D3D12 views with `FirstElement` and `NumElements`; Vulkan descriptor ranges (and a
`VkBufferView` of the range for typed views); Metal the buffer at an offset (typed views are
texture buffers of the range).

### Acceleration structures in heaps

Where `Capabilities::heap_acceleration_structures` is true, a TLAS goes into a `DescriptorHeap`
with `add_srv(tlas.resource())` (and into a bindless pipeline's SRV slots), and a heap-mode
ray-query shader reads it with `RaytracingAccelerationStructure tlas = ResourceDescriptorHeap[i]`.
Declare it `HeapAccess::Read` in the operations that trace it. Where the capability is false,
`add_srv` (and `set_srv`) of an acceleration structure is `Error::Unsupported`.

The capability is per device:

| Backend | `heap_acceleration_structures` |
|---|---|
| D3D12 | true with ray tracing |
| Vulkan | true where the device accepts acceleration structures among its mutable descriptor types, update-after-bind (checked with `vkGetDescriptorSetLayoutSupport` at device creation): true on NVIDIA (RTX 3070), false on RADV (Mesa 26) and MoltenVK |
| Metal | true with ray tracing and tier 2 argument buffers: in bindless pipelines (Metal has no `DescriptorHeap`), the TLAS's table entry is its `gpuResourceID`, and its BLASes are made resident with it |

### Metal notes

* `GetDimensions` of raw and structured buffers in slots works now: it returned 0 before (and the
  Metal validation layer aborted on the missing size buffer). The sizes are in a table at buffer
  index 28, so a classic compute shader that calls `GetDimensions` on buffers can use at most 28
  buffers, push constants included; more is a shader error.
* `GetDimensions` of a buffer read through `ResourceDescriptorHeap` is `Error::Unsupported` on
  Metal when the shader is translated (SPIRV-Cross's C API doesn't expose the option it needs).
* Compute shaders that read `ResourceDescriptorHeap` (bindless pipelines) now take the same
  fixed buffer and texture indices per class as graphics shaders. Before, a CBV and a UAV of the
  same slot number collided. MSL of such shaders translated by an earlier version must be
  translated again.
* Acceleration structures in bindless slots: a TLAS in an SRV slot of a bindless pipeline is
  read through `ResourceDescriptorHeap[i]` too (`heap_acceleration_structures` is true with ray
  tracing). Bindless ray tracers reading `ResourceDescriptorHeap` hold their dispatch size at
  the last CBV index, so they take CBVs `b0` to `b6`.

### Other front ends

* **C:** `compushady_command_list_heap_accesses`, `compushady_command_list_set_heap_accesses`
  (both take `const CompushadyHeapAccess* items, size_t count`, where an item is
  `{ resource, uint32_t access }` with 0 read, 1 write, 2 read-write; NULL with 0 is the empty
  declaration) and `compushady_command_list_clear_heap_accesses`;
  `compushady_command_list_set_dynamic_offsets(list, const uint32_t*, size_t)`;
  `compushady_buffer_view(resource, const CompushadyBufferViewDesc*, CompushadyResource** view)`
  (desc `{ size_t struct_size; uint64_t offset, size; uint32_t stride, format; }`, NULL: the
  whole buffer; free the view with `compushady_resource_free`). Dynamic constant buffers need the
  new create functions, which take size-prefixed descriptions with
  `const uint32_t* dynamic_cbv` and `uint32_t dynamic_cbv_count`:
  `compushady_device_create_compute2` (`CompushadyComputeDesc`),
  `compushady_device_create_raytracer2` (`CompushadyRayTracerDesc`),
  `compushady_device_create_rasterizer3` and `compushady_device_create_mesh_rasterizer2`
  (`CompushadyRasterizerDesc2`, which wraps a `CompushadyRasterizerDesc`). Set `struct_size` to
  the struct's `sizeof`: a smaller one is `COMPUSHADY_ERROR_VALUE` before anything else is read.
  The old create functions are unchanged. The one-shot calls read offset 0. Getters:
  `compushady_device_has_dynamic_constant_buffers`, `compushady_device_has_heap_acceleration_structures`
  (1 or 0) and `compushady_device_min_buffer_view_offset_alignment`.
* **Python:** `HeapAccess` (`READ`, `WRITE`, `READ_WRITE`), `CommandList.heap_accesses`,
  `set_heap_accesses` (lists of `(resource, HeapAccess)`) and `clear_heap_accesses`;
  `dynamic_cbv=[...]` on `Compute`, `Rasterizer` and `RayTracer`,
  `CommandList.set_dynamic_offsets([...])`, and `Compute.dispatch(..., dynamic_offsets=[...])`;
  `Buffer.view(offset, size, stride, format)`; `Device.has_dynamic_constant_buffers`,
  `has_heap_acceleration_structures` and `min_buffer_view_offset_alignment`; the constants
  `MAX_DYNAMIC_CBV` and `DYNAMIC_OFFSET_ALIGNMENT`.
* **JavaScript:** `dynamicCbv` on `Compute` and `Rasterizer`, `CommandList.setDynamicOffsets`,
  `Buffer.view({ offset, size, stride, format })`, `device.hasDynamicConstantBuffers` and
  `minBufferViewOffsetAlignment`. No heap declarations: WebGPU has no heaps or bindless.

**Source breaks.** `Capabilities` has two new fields (`dynamic_constant_buffers`,
`heap_acceleration_structures`), `Limits` one (`min_buffer_view_offset_alignment`), and
`ComputeDesc`, `RasterizerDesc` and `RayTracerDesc` one (`dynamic_cbv`): full struct literals
need `..Default::default()`.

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
  the metal backend there); Metal on GPUs that sample at stage boundaries (Apple silicon); not
  in browsers.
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

**Labels.** `set_label` names resources, `Compute`, `Rasterizer`, `RayTracer`, `Blas`, `Sampler`,
`Heap`, `DescriptorHeap`, `CommandList`, `Queue` and `TimestampQueries` for capture tools (PIX,
RenderDoc, Xcode), validation messages and device-lost reports. `Resource::label()` and
`Queue::label()` return what was set, on every backend. A queue that aliases the main queue
shares its label.
Metal pipeline states, samplers and descriptor heaps have no settable label, so there the label
is only stored.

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
On D3D12 `reason` is the device's removed reason (`GetDeviceRemovedReason`:
`DXGI_ERROR_DEVICE_HUNG`, `DXGI_ERROR_DEVICE_RESET`, ...), also when the call that found the
loss failed with the generic `DXGI_ERROR_DEVICE_REMOVED`.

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
  descriptor heaps, command lists, queues and timestamp queries, `Resource.label`, `Queue.label`, `compushady.DeviceLost` (`.reason`,
  `.report` as a dict) and `compushady.config.set_breadcrumbs(True)`.
* **C:** `compushady_device_create_timestamps`, `compushady_device_has_timestamps`,
  `compushady_device_timestamp_period_ns`, `compushady_command_list_write_timestamp`,
  `compushady_command_list_resolve_timestamps`, `compushady_command_list_push_group`, `_pop_group`
  and `_marker`, `compushady_{resource,compute,rasterizer,raytracer,blas,sampler,heap,descriptor_heap,command_list,queue,timestamps}_set_label`,
  `compushady_resource_label`, `compushady_queue_label`, `compushady_device_is_lost`, the error code
  `COMPUSHADY_ERROR_DEVICE_LOST` (13), `compushady_last_device_lost_report` and
  `compushady_set_breadcrumbs`.
* **JavaScript:** `device.createTimestamps(count)`, `timestampPeriodNs`, `hasTimestamps`,
  `isLost`, `writeTimestamp`, `resolveTimestamps`, `pushGroup`, `popGroup`, `marker`, `setLabel`
  (resources, pipelines, samplers, command lists), `DeviceLost`, `init({ breadcrumbs: true })` and
  `requestDevice({ breadcrumbs: true })`.

## Shaders

`shaders::hlsl`, `shaders::wgsl` and `shaders::glsl` only describe a shader. Creating a pipeline
compiles it for the device:

* **HLSL** goes through Microsoft's DXC (DXIL for D3D12, SPIR-V for Vulkan, then MSL for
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

### Reflection

`Shader::shader_reflection()` returns a `ShaderReflection`: the stage, the entry point, the
thread-group size, the resources the entry point reads (class, slot, name and array count) and
the push constants with their members (name, offset, size, type and layout).

```rust,no_run
use compushady::*;

# let device = Device::best(BackendKind::platform_default())?;
# let (source, target): (Texture, Texture) = todo!();
let shader = shaders::wgsl(
    "struct Push { tint: vec4<f32>, frame: u32 }
     var<immediate> push: Push;
     @group(0) @binding(0) var source: texture_2d<f32>;
     @group(0) @binding(1) var output: texture_storage_2d<rgba8unorm, write>;
     @compute @workgroup_size(8, 8) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
         textureStore(output, id.xy, textureLoad(source, id.xy, 0) * push.tint + f32(push.frame));
     }",
    "main",
);
let reflection = shader.shader_reflection()?;
assert_eq!(reflection.stage, shaders::ShaderStage::Compute);
assert_eq!(reflection.thread_group_size, Some([8, 8, 1]));
for r in &reflection.resources {
    println!("{:?} {} '{}' x{}", r.class, r.slot, r.name, r.count);
}
let push = reflection.push_constants.as_ref().unwrap();
let tint: Vec<u8> = [1.0f32, 0.5, 0.5, 1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
let bytes = push.pack(&[("tint", &tint), ("frame", &7u32.to_le_bytes())])?;
let compute = device.create_compute(&shader, ComputeDesc { srv: &[&source], uav: &[&target], push_size: push.size, ..Default::default() })?;
compute.dispatch(32, 32, 1, &bytes)?;
# Ok::<(), compushady::Error>(())
```

* A `Shader` made from HLSL, WGSL or GLSL source reflects the same on every backend, at
  compushady's slots. HLSL is reflected from its SPIR-V compile.
* `ShaderBlob::shader_reflection()` reads SPIR-V and DXIL blobs. SPIR-V gives everything, and
  resources without debug names are called by their slot (`u0`). DXIL (through DXC) gives the
  stage, the thread-group size and the resources at their registers, but no push constants:
  DXIL keeps them as one more constant buffer, and nothing says which. DXIL libraries, and
  MSL, GLSL, WGSL and DXBC blobs, are `Error::Unsupported`.
* Types are named as in HLSL (`float4x4`, `uint3`, `float4[2]`) whatever the source language.
  `MemberLayout` tells how a member lies in memory.
* The push constants are packed the same way on every backend, whatever the shading
  language: a scalar at the next multiple of its size, vectors, matrix columns, array
  elements and nested structs one right after the other (`uint a; float3 b; uint c[2];` is 24
  bytes). On D3D12, where HLSL alone would start every array element, matrix column and nested
  struct on a 16-byte row, compushady moves the bytes to where the compiled shader reads
  them. Two cases keep the HLSL layout there: ray tracing libraries, and DXIL blobs used
  where no DXC is around to reflect them.
* A pipeline given fewer resources than its shaders read is refused with an `Error::Value`
  that names them, also for SPIR-V blobs without names and for DXIL blobs.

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

`shaders::wgsl_with` takes a `WgslOptions`. Its one field, `loop_bounding`, is naga's loop guard:
naga gives every loop a counter and an exit test, so a loop that never ends stops instead of
hanging the GPU. The guard is on by default, as in naga, and `wgsl` keeps it. Turn it off
only for shaders whose every loop ends on its own: on a Mali-G57 it cost a large wireframe's line
pass about 40% of its vertex and fragment time. It applies to the SPIR-V, DXIL, MSL and GLSL
compushady compiles.

```rust,no_run
use compushady::shaders::{self, WgslOptions};

let shader = shaders::wgsl_with(
    "@group(0) @binding(0) var<storage, read_write> o: array<u32>;
     @compute @workgroup_size(1) fn main() { for (var i = 0u; i < 4u; i++) { o[i] = i; } }",
    "main", WgslOptions { loop_bounding: false });
```

### Shader cache

Compiling is the slow part of starting up: DXC takes milliseconds for a small shader and
hundreds for a large one, every run. compushady keeps what the compilers produce on disk and
looks each compile up before running it, so a shader is compiled once per machine:

```rust,no_run
use compushady::shaders::{self, cache};

let shader = shaders::compile_hlsl("[numthreads(1, 1, 1)] void main() {}", "main", "cs_6_0", compushady::ShaderBinaryType::Spirv)?;
let stats = cache::stats(); // hits and misses of this process, entries and bytes on disk
println!("{} hits, {} misses, {} entries ({} bytes) in {:?}", stats.hits, stats.misses, stats.entries, stats.bytes, cache::dir());
cache::clear()?;            // delete every entry
# Ok::<(), compushady::Error>(())
```

**What is cached.** Every compile through DXC (HLSL to DXIL or SPIR-V, the SPIR-V that MSL and
GLSL are made from, the HLSL naga writes for WGSL and GLSL on D3D12, and the compiles reflection
runs), WGSL and GLSL through naga, and SPIR-V to MSL or GLSL through SPIRV-Cross. A `Shader`,
`compile_*` and `reflect_*` all go through it. Compiles that fail are not stored: the error and
its diagnostics come from the compiler every time.

**The key.** An entry is named by a SHA-256 over everything its output depends on: the source,
the entry point, the profile, every field of `CompileOptions` (defines, name, HLSL version,
16-bit types, optimisation, debug info, warnings as errors, row-major, SPIR-V target), a WGSL
shader's `loop_bounding` when it is off, the output
kind, and the compilers: compushady's version, a fingerprint of its shader sources (taken at
build time, so a patched compushady never reads another build's entries), the naga and SPIRV-Cross
versions its `Cargo.lock` resolved, and the DXC that is loaded (version, commit, library size).
`#include`d files cannot be known before DXC asks for them, so an HLSL entry also lists every
path DXC asked the `IncludeResolver` for, with a hash of the text it got (or that there was no
such file). The entry is a hit only if the resolver still answers each of them the same way:
editing an included file, deleting it, or adding one that would now be found first compiles
again. The resolver is therefore called on hits too.

**Where.** One file per entry under `shaders/` in the cache directory:
`%LOCALAPPDATA%\compushady\cache` on Windows, `~/Library/Caches/compushady` on macOS,
`$XDG_CACHE_HOME/compushady` (or `~/.cache/compushady`) elsewhere, or `COMPUSHADY_CACHE_DIR`.
Entries are written under a temporary name and renamed, so processes sharing the directory
never read half a file. An entry that is truncated, corrupt (each one carries a checksum) or
unreadable is a miss, and the compile that follows replaces it; a directory that cannot be
written to costs nothing but the caching. On `wasm32` there is no file system and the cache is
always off.

**Switches.** The cache is on by default. `COMPUSHADY_CACHE=0` turns it off, and
`COMPUSHADY_CACHE_MAX_MB` sets its size cap (256 by default): when the entries outgrow it, the
least recently used are deleted until an eighth of the cap is free. `cache::set_enabled`,
`cache::set_dir` and `cache::set_max_size` do the same from code and win over the environment.

**In this repository** the cache is off for everything cargo runs (`.cargo/config.toml` sets
`COMPUSHADY_CACHE=0`), and for Python running from the checkout, so the test suites always run
the compilers and a warm cache cannot hide a compiler regression. The cache's own tests point it
at fresh directories. Run an example with the cache on with `COMPUSHADY_CACHE=1 cargo run
--example raytracer`.

**What a hit still costs.** About 0.2 ms to read and check the entry. Resource names are
reflected from the cached blob again (tens of microseconds for SPIR-V), a WGSL or GLSL
`Shader` is parsed by naga again when it is reflected, and DXC is still loaded once per
process (to know which DXC the entries must come from, and for the DXIL reflection D3D12
pipelines need).

**What it saves.** Measured on Windows 11 with an RTX 3070 (release build, medians): a hit
takes 0.15 to 0.2 ms whatever the shader, against 6 to 8 ms for a small HLSL compute shader,
110 ms (DXIL) or 160 ms (SPIR-V) for `examples/raytracer.hlsl`, and 480 ms for a 36 KB WGSL
shader on D3D12 (naga to HLSL, then DXC). `raytracer --headless` for one 64x64 frame, start to
exit, takes 1283 ms on D3D12 and 964 ms on Vulkan without the cache, the same on its first run
with it, and 978 ms and 767 ms afterwards; most of what is left is opening the device (about
750 ms on D3D12, 520 ms on Vulkan). A program with many small shaders gains little: the Python
test suite (332 tests, about 150 distinct compiles) runs in 25 s on D3D12 and 20 s on Vulkan
with the cache off, cold or warm, within a second of each other.

**Driver pipeline caches.** Turning shader bytecode into GPU code is the driver's work, done
when a pipeline is created. With `BackendOptions { pipeline_cache: true, ..Default::default() }`
(or `COMPUSHADY_PIPELINE_CACHE=1`) compushady also keeps the driver's result: a
`VkPipelineCache` on Vulkan, an `ID3D12PipelineLibrary` on D3D12 (compute and graphics
pipelines; ray tracing pipelines are state objects, which it cannot hold). The file is read
when the device opens and written when it is dropped (or by `Device::save_pipeline_cache`, for a
program that never drops its device or is killed, as Android apps are), in `pipelines/` of the cache directory
(so this, too, is off while the shader cache is off), one per adapter, device and driver
version. A file the driver does not take (another driver build, a damaged file) is ignored and
replaced. It is off by default: the drivers keep caches of their own, so what it saves depends
on the driver. On the machine above it saved nothing measurable: with NVIDIA's own disk cache
warm, the raytracer pipeline is created in about 10 ms on either backend, with or without the
file. It is there for drivers and systems where that cache is absent, off or wiped. Metal
devices ignore the option.

### 64-bit atomics

Shaders can run every atomic operation on 64-bit integers (add, and, or, xor, exchange,
compare-exchange, min and max, signed and unsigned) where the device allows it. Three
capabilities say where:

* `Capabilities::int64_atomics`: in storage buffers (`RWStructuredBuffer<uint64_t>`, WGSL
  `array<atomic<u64>>`), and in byte-address buffers on D3D12 only (see below).
* `Capabilities::int64_atomics_shared`: in group-shared memory too. It implies `int64_atomics`.
* `Capabilities::int64_atomics_min_max`: unsigned min and max only, on storage buffers, whose
  original value is not read (`InterlockedMin`/`InterlockedMax` on `RWStructuredBuffer<uint64_t>`
  without the third argument). `int64_atomics` implies it; Metal has it alone, from Apple8 GPUs
  (M2) with macOS 14: compushady turns each such atomic into a helper call before SPIRV-Cross,
  and the helper into MSL 3.1's `atomic_min_explicit`/`atomic_max_explicit` on `atomic_ulong`
  after. Metal has no signed 64-bit atomics.

Creating a pipeline whose shader needs more than the device has gives `Error::Unsupported` naming
the missing capability, for example "64-bit atomic OpAtomicUMin on group-shared memory needs
Capabilities::int64_atomics_shared, which ... lacks". Shaders without 64-bit atomics are not
affected, except for 64-bit integer shaders on D3D12 devices without `Int64ShaderOps` (below).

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
| metal | ❌: compushady translates shaders to MSL with SPIRV-Cross, which can't express any 64-bit atomic; unsigned min and max are rewritten around it (`int64_atomics_min_max`, Apple8 and later) | ❌ |
| webgpu (browsers) | ❌ | ❌ |

The RTX 3070 (D3D12 and Vulkan), WARP, the Radeon RX 6650 XT (RADV) and llvmpipe have both.
Notes:

* **Byte-address buffers only on D3D12.** DXC compiles `RWByteAddressBuffer::InterlockedMin64`
  and `InterlockedMax64` to SPIR-V as *32-bit* atomics, silently. So when HLSL is compiled to
  SPIR-V (Vulkan, and Metal, which translates from it), a source that calls either one,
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

The front ends have the same three capabilities: `compushady_device_has_int64_atomics`,
`compushady_device_has_int64_atomics_shared` and `compushady_device_has_int64_atomics_min_max` in
C (1 or 0), `Device.has_int64_atomics`, `has_int64_atomics_shared` and `has_int64_atomics_min_max`
in Python, and `device.hasInt64Atomics`, `hasInt64AtomicsShared` and `hasInt64AtomicsMinMax` in
JavaScript (always false in browsers).

**Source break.** `Capabilities` has the two new fields, so full struct literals need them (or
`..Default::default()`).

### Bindings across backends

HLSL registers map to the other backends like this:

* **SPIR-V:** an offset is added per class. `b0` is binding 0, `t0` is 1024, `u0` is 2048 and
  `s0` is 3072. Remember this when you write SPIR-V yourself.
* **Metal:** resources are renumbered per kind (buffers, textures) in binding order. Graphics
  shaders, and compute shaders that read `ResourceDescriptorHeap`, take fixed indices per class
  instead. Buffer index 28 holds the buffer sizes for `GetDimensions` (see
  [Metal notes](#metal-notes)).
* **WebGPU:** one bind group per class (0 CBV, 1 SRV, 2 UAV, 3 samplers).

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
  offsets): D3D12 2^32 - 1, Vulkan `maxStorageBufferRange`, Metal 2^32 - 1.
  `max_texel_buffer_elements`: D3D12 2^27, Vulkan `maxTexelBufferElements`, Metal 2^28.
* CBVs are not refused: a buffer bigger than [`Limits::max_constant_buffer_range`] binds as a
  CBV of its first bytes (64 KiB on D3D12; an HLSL `cbuffer` holds no more). A
  [buffer view](#buffer-views) bound as a CBV past that size is refused.
* A [buffer view](#buffer-views) is checked with its own size: a buffer past the limits binds
  through views of the ranges a shader needs.
* The buffer itself can be bigger ([`Limits::max_buffer_size`]): it can still be created, copied,
  and used for vertices, indices or indirect arguments.

## Shared memory

A buffer or texture created `shared` ([`BufferDesc::shared`], [`TextureDesc::shared`],
`TextureDesc::with_shared`) owns an allocation that can be given to another device or API:
[`Resource::export_shared`] returns a [`SharedMemory`], an OS handle with the handle type, the
allocation's size and offset, whether it is dedicated, the Vulkan memory type and, for a
texture, its format and dimensions. [`Capabilities::shared_memory`] says whether the device
can; elsewhere a `shared` description is `Error::Unsupported`.

| Backend | Export | Handle | Import ([`Device::import_buffer`], [`Device::import_texture`]) |
|---|---|---|---|
| D3D12 | committed resource in a `D3D12_HEAP_FLAG_SHARED` heap, `CreateSharedHandle` | `SHARED_HANDLE_D3D12_RESOURCE` | D3D12 handles and D3D11 textures, `SHARED_HANDLE_D3D11_TEXTURE` (`OpenSharedHandle`) |
| Vulkan | dedicated allocation with `VkExportMemoryAllocateInfo` | `SHARED_HANDLE_OPAQUE_WIN32` (Windows), `SHARED_HANDLE_OPAQUE_FD` | Vulkan, D3D12 and D3D11 handles |
| Metal | no | | `SHARED_HANDLE_IOSURFACE`: an `IOSurfaceRef` of this process, as a 2D texture of one mip and slice (`newTextureWithDescriptor:iosurface:plane:`) |

```rust,no_run
# use compushady::*;
# fn run(device: Device, other: Device) -> Result<()> {
let desc = BufferDesc { size: 1024, shared: true, ..Default::default() };
let buffer = device.create_buffer(desc)?;
let shared = buffer.export_shared()?;
// CUDA: cudaImportExternalMemory(type of shared.handle_type, shared.handle, shared.size,
// CUDA_EXTERNAL_MEMORY_DEDICATED), then cudaExternalMemoryGetMappedBuffer(shared.offset, 1024).
// Another compushady device (the same GPU):
let twin = unsafe { other.import_buffer(&shared, desc)? };
unsafe { shared.close()? }; // the import keeps the memory
# Ok(())
# }
```

* Shared resources are `HeapType::Default`, not sparse, not placed in a heap; textures are not
  planar. Depth textures (`D16_UNORM`, `D32_FLOAT`, `D24_UNORM_S8_UINT`, `D32_FLOAT_S8X24_UINT`)
  live in their typeless family on D3D12 and are read through plane views on both sides. Views
  of them work as usual and export nothing.
* Every export is a new handle, the caller's to close ([`SharedMemory::close`]), except a file
  descriptor an importer took over (a successful Vulkan or CUDA import does). The memory lives
  as long as the resource or any import of it.
* An imported Vulkan image acquires the exporter's contents (a transfer from
  `VK_QUEUE_FAMILY_EXTERNAL` in GENERAL), and exported and imported textures rest in COMMON
  (Vulkan: GENERAL) between submissions.
* Each side tracks only its own work. Before one side reads what the other wrote, the writer's
  submissions must be done: the blocking calls are when they return, otherwise wait for the
  [`Fence`] or call [`Device::wait_idle`] -- or share a fence (below) and wait on the GPU.
* C API: `compushady_device_has_shared_memory`, the `COMPUSHADY_RESOURCE_SHARED` bit of the
  create functions' `sparse` argument and field, `compushady_resource_export_shared`,
  `compushady_shared_memory_close`, `compushady_device_import_buffer`,
  `compushady_device_import_texture`, and `compushady_resource_dlpack_device` (a DLPack tensor
  over a shared buffer that another API mapped). Python: `shared=True`, `export_shared()`,
  `Buffer.import_shared`, `compushady.import_shared_texture`, and `Buffer.device_memory()`
  with `compushady.cuda`, which maps shared buffers into CUDA (NVIDIA) or HIP (AMD, ROCm on
  Linux) for CuPy, PyTorch and Numba.

## Shared fences

[`Device::create_shared_fence`] makes a 64-bit timeline fence ([`SharedTimeline`]) whose
[`SharedTimeline::export_shared`] gives a [`SharedFence`] (version, handle type, handle: 16
bytes, the C ABI); [`Device::import_fence`] opens one another device or API exported.
[`Queue::wait_shared`] makes the work submitted to a queue from then on wait on the GPU for a
value, [`Queue::signal_shared`] sets one once the work submitted so far is done, and the CPU has
`value`, `signal` and `wait`. [`Capabilities::shared_fences`] says whether the device can.

| Backend | Export | Import |
|---|---|---|
| D3D12 | `ID3D12Fence` created `D3D12_FENCE_FLAG_SHARED`: `SHARED_FENCE_D3D12_FENCE` | `SHARED_FENCE_D3D12_FENCE`: D3D12 fences, D3D11 fences created `D3D11_FENCE_FLAG_SHARED` |
| Vulkan | timeline semaphore: `SHARED_FENCE_D3D12_FENCE` where the driver exports it, else `SHARED_FENCE_OPAQUE_WIN32` (Windows); `SHARED_FENCE_OPAQUE_FD` | the same types, where the driver imports them (NVIDIA: D3D12/D3D11 fences and its own) |
| Metal | `MTLSharedEvent`: `SHARED_FENCE_METAL_EVENT`, the object (one reference) | `SHARED_FENCE_METAL_EVENT` of the same GPU |

On Metal both handles are objects of the process: another process gets an IOSurface as a Mach
port or through XPC (`IOSurfaceLookupFromMachPort`) and an event as an `MTLSharedEventHandle`
through XPC (`newSharedEventWithHandle:`), then passes the object here. What Metal cannot do:
export a buffer's or a private texture's memory (no OS handle exists for it, and IOSurfaces back
only 2D textures without mips, of linear layout); import buffers; share depth textures. MoltenVK
has no external semaphores or memory (it imports Metal objects with `VK_EXT_metal_objects`
instead, which compushady does not use). A Metal queue's wait stays on the queue until the event
reaches the value: every list submitted meanwhile waits for it.

* On Vulkan a wait is an empty batch that waits for the value and signals the queue's own
  timeline, which the next submission waits for (a semaphore wait orders only its batch); a
  signal is an empty batch after the queue's work. Swapchain presents and video encodes do not
  wait. A CPU `signal` must follow the queue's pending signals of the same semaphore (wait for
  them first).
* Imported Vulkan semaphores are not exported again (export the original). A file descriptor is
  the import's once it succeeds.
* C API: `compushady_device_has_shared_fences`, `compushady_device_create_shared_fence`,
  `compushady_device_import_fence`, `compushady_shared_timeline_value` / `_signal` / `_wait` /
  `_export` / `_free`, `compushady_shared_fence_close`, `compushady_queue_wait_shared`,
  `compushady_queue_signal_shared`. Python: `Device.has_shared_fences`,
  `create_shared_fence`, `import_fence`, `SharedFence`, `SharedTimeline`,
  `Queue.wait_shared`, `Queue.signal_shared`. No JS: browsers share nothing.

## Several GPUs, one buffer

[`Device::create_cross_device_buffer`] makes one block of system RAM and returns it as a buffer of
each of two or more GPUs, of any vendors: what one writes, the others and the CPU read, with no
copy. It needs Vulkan with timeline semaphores and `VK_EXT_external_memory_host` on every device
([`Capabilities::cross_device_buffers`]). It is tested on Linux, with an AMD and an NVIDIA GPU.

```rust
# use compushady::*;
# fn run(first: Device, second: Device, pipeline: impl Fn(&Device, &Buffer) -> Result<Compute>) -> Result<()> {
let desc = BufferDesc { size: 1 << 20, stride: 4, ..Default::default() };
let buffers = Device::create_cross_device_buffer(&[&first, &second], &desc)?;
let on_first = pipeline(&first, &buffers[0])?;
let on_second = pipeline(&second, &buffers[1])?;

let fence = on_first.dispatch_submit(64, 1, 1, &[])?;
second.queue(QueueKind::Main).wait(&fence)?; // on the GPU: the CPU does not wait
on_second.dispatch_submit(64, 1, 1, &[])?.wait()?;

let result = buffers[0].readback(16, 0)?; // the CPU reads the same memory, after waiting
# Ok(())
# }
```

**You must call [`Queue::wait`].** compushady tracks each device alone and cannot see that the
buffers are the same memory. Before a device reads what another wrote, or writes what another
still reads or writes, make its queue wait for the fence of that work. Without it the data may be
old or wrong, and nothing reports the mistake.

* The buffers are ordinary ones (SRV, UAV, CBV, copies, views, indirect arguments), one per
  device in the order given. `map`, `upload` and `readback` work on any of them: wait for the
  GPU's work first, as with Readback buffers.
* Every GPU access crosses the PCIe bus. On an RX 6650 XT (PCIe 4.0 x16, Mesa 26.0.8) and a GTX
  1070 Ti (PCIe 3.0 x4, 580.196.07), copies between VRAM and the buffer run at 7 and 3 GB/s with
  several in flight (4 and 2.7 for a single 8 MiB copy that is waited for). Passing 8 MiB from one
  GPU's VRAM to the other's, measured one hand-over at a time, runs at 1.7 to 1.8 GB/s: about as
  through the CPU (1.3 to 1.8 GB/s), with less CPU time.
  Copy data that shaders read many times into a buffer of the device's own.
* Buffers only, not textures. `desc.heap_type` is `Default`, and `sparse` and `shared` are
  `Error::Value`; there is no heap placement. Acceleration structures are not built from them.
* If the device that was waited for is lost, the waiting queue goes on with whatever is in the
  memory, and the loss is reported by the fence and its device.
* Dropping an adopted device ([`Device::adopt_native`]) and everything made from it blocks until
  the waits between it and other devices are over.
* C API: `compushady_device_has_cross_device_buffers`,
  `compushady_create_cross_device_buffer`, `compushady_queue_wait`. Python:
  `Device.has_cross_device_buffers`, `create_cross_device_buffer`, `Queue.wait`.
* [examples/multi_gpu.py](https://github.com/rdeioris/compushady/blob/main/examples/multi_gpu.py)
  splits a Mandelbrot image over two GPUs.

## Native handles and foreign textures

`Device::export_native` gives the device's own handles, for code that talks to the API directly
or hands the device to someone else (an OpenXR graphics binding). `NativeDevice::handles` is a
public contract:

| Backend | `handles[0..]` |
|---|---|
| D3D12 | `ID3D12Device`, then the DIRECT, COMPUTE and COPY `ID3D12CommandQueue` |
| Vulkan | `VkInstance`, `VkPhysicalDevice`, `VkDevice`, `vkGetInstanceProcAddr`, then the main, compute, copy and video queue as `family \| index << 32` (`u64::MAX`: none of its own; video is the last encode queue of the device, the ones before it are used too) |
| Metal | `MTLDevice`, then the main, compute and copy `MTLCommandQueue` |

Whoever calls a queue directly holds `NativeDevice::queue_lock` for the call.

`Device::adopt_texture` wraps a texture someone else made. `NativeResource::state` says where it
is now, and every submission that uses it leaves it there: `NATIVE_STATE_COMMON` for a texture
of another copy of compushady, `NATIVE_STATE_RENDER_TARGET` or `NATIVE_STATE_DEPTH_WRITE` for
one its owner expects back as a render target. That is an OpenXR swapchain image between
acquire and release: a render pass draws straight into it, with no copy and no transition.

```rust,no_run
# use compushady::*;
# fn run(device: Device, image: u64, width: u32, height: u32) -> Result<()> {
// `image`: the ID3D12Resource of an XrSwapchainImageD3D12KHR.
let native = NativeResource { version: NATIVE_VERSION, handles: [image, 0], offset: 0, state: NATIVE_STATE_RENDER_TARGET };
let eye = unsafe { device.adopt_texture(&native, TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM_SRGB))? };
let mut list = device.create_command_list()?;
list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &eye, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None })?;
list.end_render()?;
device.submit(list)?.wait()?;
# Ok(())
# }
```

Adopt each image of the swapchain once and keep the textures. The render target states are for
main queue lists; a depth image may be typed (`D32_FLOAT`), and is then a depth target only.
Presenting such a texture on a swapchain of compushady's own (a desktop mirror) leaves it out of
its resting state until the next submission that uses it: copy it to a texture of your own and
present that.

### Vulkan

The two states are layouts: `NATIVE_STATE_RENDER_TARGET` is `COLOR_ATTACHMENT_OPTIMAL` and
`NATIVE_STATE_DEPTH_WRITE` is `DEPTH_STENCIL_ATTACHMENT_OPTIMAL`, what a runtime expects of an
image at `xrReleaseSwapchainImage` under XR_KHR_vulkan_enable2. Every other image of compushady
lives in `GENERAL`; these stay in their attachment layout as long as lists only render to them,
and a list that copies from one or samples it moves it to `GENERAL` and back before it ends.

```rust,no_run
# use compushady::*;
# fn run(device: Device, image: u64, width: u32, height: u32) -> Result<()> {
// `image`: the VkImage of an XrSwapchainImageVulkan2KHR, of arraySize 2. No VkDeviceMemory:
// the runtime owns it, and compushady never binds or frees anything of the image.
let native = NativeResource { version: NATIVE_VERSION, handles: [image, 0], offset: 0, state: NATIVE_STATE_RENDER_TARGET };
let eyes = unsafe { device.adopt_texture(&native, TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM_SRGB).with_slices(2))? };
// Both layers in one pass: a Rasterizer with `views: 2` draws each eye from `SV_ViewID`.
let mut list = device.create_command_list()?;
list.begin_render(&RenderPassDesc { color: &[ColorTarget { view: &eyes, load: Load::Clear([0.0; 4]), store: true, resolve: None }], depth: None })?;
list.end_render()?;
device.submit(list)?.wait()?;
# Ok(())
# }
```

- The image has the usage of what is done with it, which nothing checks: a target that is also
  copied from was created with `XR_SWAPCHAIN_USAGE_TRANSFER_SRC_BIT`, one that is sampled with
  `XR_SWAPCHAIN_USAGE_SAMPLED_BIT`. `TextureDesc::mutable_format` is not for these images.
- A depth image is `D32_FLOAT`: a format with stencil is `Unsupported` in
  `NATIVE_STATE_DEPTH_WRITE` (one layout for both aspects, two tracked planes).
- A runtime that foveates the swapchain (`XR_FB_foveation_vulkan`) gives each image a density
  map (`XrSwapchainImageFoveationVulkanFB`: `image`, `width`, `height`).
  `Device::adopt_density_map` wraps it (`handles[0]` the image, `state`
  `NATIVE_STATE_DENSITY_MAP`: FRAGMENT_DENSITY_MAP_OPTIMAL_EXT, where it stays), and the eye's
  pass takes it with `CommandList::set_density_map` and pipelines of
  `RasterizerDesc::density_map`. The eye image is then adopted with `TextureDesc::subsampled`
  if the swapchain was created with `XR_SWAPCHAIN_CREATE_SUBSAMPLED_BIT_FB`. Only the owner
  writes the map.
- The submission that renders an eye must be made (not necessarily finished) before
  `xrReleaseSwapchainImage`, and both under `NativeDevice::queue_lock` as far as they touch the
  queue.

### A Vulkan device someone else created

Under XR_KHR_vulkan_enable2 the runtime creates the `VkInstance` and the `VkDevice`
(`xrCreateVulkanInstanceKHR`, `xrCreateVulkanDeviceKHR`), and under XR_KHR_vulkan_enable the
application does, with the extensions the runtime lists. Either way compushady did not, and
`Device::adopt_native` takes the device in a `NativeDevice` filled by hand:

```rust,no_run
# use compushady::*;
# fn run(instance: u64, physical: u64, vk_device: u64, get_instance_proc_addr: u64, family: u32) -> Result<()> {
let native = NativeDevice {
    version: NATIVE_VERSION,
    backend: NATIVE_BACKEND_VULKAN,
    // One queue, index 0 of `family`; no compute, copy or video queue of their own.
    handles: [instance, physical, vk_device, get_instance_proc_addr, family as u64, u64::MAX, u64::MAX, u64::MAX],
    // What the device was created with, of what compushady can use.
    features: NATIVE_VULKAN_TIMELINE_SEMAPHORE | NATIVE_VULKAN_DYNAMIC_RENDERING | NATIVE_VULKAN_MULTIVIEW,
    // No lock of the owner's: compushady makes one.
    queue_lock: NativeLock { ctx: std::ptr::null(), lock: None, unlock: None },
};
let device = unsafe { Device::adopt_native(&native)? };
// The lock to hold around the owner's own queue calls, xrEndFrame included.
let lock = device.export_native()?.queue_lock;
# let _ = lock;
# Ok(())
# }
```

What the struct promises:

- A Vulkan 1.1 or later instance and device, and a queue of a family with graphics and compute.
- The device was created with every core feature (`VkPhysicalDeviceFeatures`) its physical
  device has: compushady reads them from the physical device and takes them as enabled.
- `features` says what else it has. 0 is valid: render passes then use render pass and
  framebuffer objects, every submission is waited for when it is made, and there is no
  multiview, bindless, ray tracing or swapchain of compushady's. The public bits:

| Bit | The device has |
|---|---|
| `NATIVE_VULKAN_TIMELINE_SEMAPHORE` | the `timelineSemaphore` feature (Vulkan 1.2) |
| `NATIVE_VULKAN_DYNAMIC_RENDERING` | Vulkan 1.2, `VK_KHR_dynamic_rendering` and its `dynamicRendering` feature |
| `NATIVE_VULKAN_MULTIVIEW` | the `multiview` feature (Vulkan 1.1) |

  The other bits are private to the copy of compushady that exports them.
- `queue_lock` is the owner's lock, or all zero when it has none. Whoever calls the queue holds
  the lock for the call: compushady for its submissions, the owner for its own and for the
  OpenXR calls that use the queue (`xrBeginFrame`, `xrEndFrame`, `xrAcquireSwapchainImage`,
  `xrReleaseSwapchainImage`).
- The device and the instance outlive the adopted `Device` and everything made from it;
  compushady destroys neither. Its validation messages go to the owner's messenger.

## Utilities (compushady::utils)

Optional helpers for the things almost every program needs around the GPU: a window with input,
image files, and MP4 files. They are off by default and not built on `wasm32`; turn them on with
the `utils` feature, or one by one with `utils-window`, `utils-image` and `utils-video`. Gamepads
and raw HID have their own features, `utils-gamepad` and `utils-hid`.

### Windows and input

`App` owns the event loop and any number of windows, each presenting to its own swapchain.
`poll` (or `wait`) handles the pending events and returns `false` once `exit()` was called, or
every window was closed. Each window keeps an `Input`: key, mouse button and touch state, with
"one crossing per frame" semantics: `key_pressed` and `key_released` are true for the
frame in which the key went down or up (after a `create_window` call an edge can last one extra
frame), `key_down` while it is held. `events()` lists the raw
events of the last `poll`; it is valid until the next `poll`, `wait` or `create_window`.

```rust,no_run
# #[cfg(feature = "utils-window")]
# fn run() -> compushady::Result<()> {
use compushady::utils::window::{App, Key, WindowDesc};
use compushady::*;

let device = Device::best(BackendKind::platform_default())?;
let mut app = App::new()?;
let left = app.create_window(&device, &WindowDesc { title: "left".into(), width: 480, height: 320, ..Default::default() })?;
let right = app.create_window(&device, &WindowDesc { title: "right".into(), width: 480, height: 320, ..Default::default() })?;
let texture = device.create_texture(TextureDesc::d2(480, 320, Format::B8G8R8A8_UNORM))?;
while app.poll()? {
    for id in [left, right] {
        if let Some(w) = app.window(id).filter(|w| w.is_open()) {
            w.present(&texture, 0, 0)?;
        }
    }
    if app.window(left).is_some_and(|w| w.input().key_pressed(Key::ESCAPE)) {
        app.exit();
    }
}
# Ok(())
# }
# fn main() {}
```

`App::run` takes a closure called once per frame instead of a loop: it is what an Android app
needs (see `App::new_android`), because the platform owns the loop. While the app is suspended
`run` blocks between events, and `Window::swapchain()` is `None`. `run` also keeps the frames
coming while a window is dragged or resized: on Windows (and in a macOS live resize) the system
holds the loop until the mouse is released, which blocks `poll` and `wait`, while `run` draws
from the redraws the system still delivers. The full two-window version,
with mouselook and cursor locking, is `examples/utils_windows.rs`
(`cargo run -p compushady --features utils-window --example utils_windows`; `--run` uses `App::run`).
`examples/utils_fractals.rs` animates four windows (`--run` to drag them without a pause); its
Python twin `examples/utils_fractals.py` uses `App.run`, which Python and the C API
(`compushady_utils_app_run`) have too.

`App::waker()` gives a `Waker` (cloneable, `Send + Sync`) that another thread wakes the loop
with: `wake()` makes a blocked `wait(None)` return, and `run` run a frame, with an
`EventKind::WAKE` event (window 0; one per frame however many wakes came). A loop that only
reacts to events and to other threads can then block instead of polling on a timeout.
`wake()` returns false once the App is gone. Python: `app.waker().wake()`; C:
`compushady_utils_app_waker`, `compushady_utils_waker_wake` (any thread), `compushady_utils_waker_free`.

Windows also have `set_cursor(CursorIcon)` (winit's cursor shapes: `Default`, `Pointer`, `Text`,
`Move`, `Crosshair`, `Wait`, `NotAllowed`, the resize directions...; their CSS names parse into
them, and are what Python's `set_cursor("pointer")` and C's `compushady_utils_window_set_cursor`
take), `set_icon(Some((rgba, width, height)))` (Windows and X11; Wayland and macOS take the icon
from the application) and `set_theme(Some(Theme::Dark))` (also `WindowDesc::theme`): on Windows a
dark title bar through `DwmSetWindowAttribute(DWMWA_USE_IMMERSIVE_DARK_MODE)`, elsewhere what
winit does (the `_GTK_THEME_VARIANT` hint on X11, its own decorations on Wayland, the window's
appearance on macOS). `App::clipboard_text()` and `App::set_clipboard_text()` read and write the
system clipboard's text on Windows, macOS and Linux, through the
[arboard](https://crates.io/crates/arboard) crate: X11, and Wayland where the compositor has the
data-control protocol (wlroots compositors, KDE), otherwise through Xwayland. Python:
`window.set_cursor`, `set_icon`, `set_theme`, `theme`, `app.clipboard_text` (a property).

### Image files

PNG, JPEG, TIFF, OpenEXR and Radiance HDR are read and written (the codecs are pure Rust). When
saving, the format comes from the extension (png, jpg/jpeg, tif/tiff, exr, hdr) unless an
`Encoding` is given; when loading, from the file's contents. A combination a format cannot hold is an
`Error::Value` and no file is left behind.

```rust,no_run
# #[cfg(feature = "utils-image")]
# fn run() -> compushady::Result<()> {
use compushady::utils::image::{load_texture, save_buffer_image, save_texture, ImageDesc, Sample};
use compushady::*;

let device = Device::best(BackendKind::platform_default())?;
let texture = load_texture(&device, "in.png", None)?;
save_texture("shot.tiff", &texture, None)?;

// A buffer of 5 float channels per pixel: only TIFF takes that many.
let desc = ImageDesc::new(64, 64, 5, Sample::F32);
let buffer = device.create_buffer(BufferDesc { size: 64 * 64 * 5 * 4, ..Default::default() })?;
save_buffer_image("channels.tiff", &buffer, 0, &desc, None)?;
# Ok(())
# }
# fn main() {}
```

`save_texture` writes mip 0, slice 0 of a 2D texture (BGRA textures are saved as RGBA);
`load_texture` picks the texture format from the file (3 channels load as 4). `save_binary`
writes the raw bytes of a buffer, or of mip 0 / slice 0 of a texture.

| Format | Channels | Samples | Notes |
|---|---|---|---|
| PNG | 1 to 4 | U8, U16 | |
| JPEG | 1 or 3 | U8 | quality 1 to 100 (90 by default) |
| TIFF | any number | U8, U16, U32, F16, F32 | write: none, Deflate (default) or LZW; read: baseline strips (not tiles, planar or BigTIFF) |
| OpenEXR | 1 to 4 (read: any number) | F16, F32, U32 | scanline files, uncompressed or RLE, ZIPS, ZIP (default). 1 and 2 channels are `Y` and `Y, A`. Read: `R, G, B` (or `Y`) and `A` come first, other channels after them in the file's order; all channels of one type. Not read: tiled, multi-part and deep files, PIZ, PXR24, B44 and DWA compression |
| Radiance HDR | 3 | F32, F16 (read: F32) | RGBE: 8-bit mantissas and a shared exponent, so values are approximate and negative ones become 0. `save_texture` drops the alpha of four-channel float textures. Read: run-length coded and flat files, any orientation; not XYZE |

### Texture files

DDS and KTX2 files hold a whole texture in its own format: every mip, array layer and cube
face, block-compressed formats (BC, ETC2, EAC, ASTC) included. Nothing is transcoded: the bytes
in the file are the bytes of the texture.

```rust,no_run
# #[cfg(feature = "utils-image")]
# fn run() -> compushady::Result<()> {
use compushady::utils::image::{load_texture, load_texture_file, load_texture_from, save_texture, save_texture_as, TextureEncoding};
use compushady::*;

let device = Device::best(BackendKind::platform_default())?;
// The whole texture: a 1D, 2D or 3D texture with the file's mips and slices.
let texture = load_texture(&device, "albedo.dds", None)?;
// And back: the extension picks the container.
save_texture("albedo.ktx2", &texture, None)?;

// Without a device: the description and the bytes of each mip of each layer.
let file = load_texture_file("sky.ktx2")?;
let desc = *file.desc();
let face = file.subresource(0, 3); // mip 0 of -Y when desc.cube
// A cubemap is a 2D texture with 6 slices per cube; saving one says so.
let sky = load_texture_from(&device, &file, None)?;
save_texture_as("sky.dds", &sky, TextureEncoding::Dds, desc.cube)?;
# let _ = face;
# Ok(())
# }
# fn main() {}
```

`TextureFile::new` makes an empty one to fill with `subresource_mut` and write with
`save_texture_file`. `load_texture` takes a format only to pick the sRGB or UNORM twin of the
file's (old DDS files do not say which they are). A format the device lacks (BC on a phone, ASTC
on a desktop) is `create_texture`'s error. `load_image` and `decode_image` read the first image
(mip 0 of layer 0) of a file whose format is an image's.

| Container | Written | Read |
|---|---|---|
| DDS | with the DX10 header; not ETC2, EAC or ASTC (no DXGI numbers for them) | DX10 headers (typeless formats as their UNORM or float member), and the legacy `DXT1`-`DXT5`, `ATI1`/`ATI2`, `BC4U`/`BC4S`/`BC5U`/`BC5S` and D3DFORMAT float codes, 8/16/32-bit masked formats (BGRA, BGRX, RGBA, luminance); not 24-bit RGB, palettes, YUV or partial cubemaps |
| KTX2 | every storable format, no supercompression, with its data format descriptor | no supercompression, Zstandard or zlib; not BasisLZ / UASTC (Basis Universal), nor an orientation other than the default |

Depth-stencil and planar (NV12, P010) formats are not stored in either.

### MP4

`Mp4Writer` muxes the H.264 access units of a `VideoEncoder` (a device with video encode
support) into a playable MP4: frame n is shown at n / fps.

```rust,no_run
# #[cfg(feature = "utils-video")]
# fn run() -> compushady::Result<()> {
use compushady::utils::video::Mp4Writer;
use compushady::*;

let device = Device::best(BackendKind::platform_default())?;
let desc = VideoEncoderDesc { width: 256, height: 128, fps: 30, ..Default::default() };
let encoder = device.create_video_encoder(desc)?;
let picture = device.create_texture(TextureDesc::d2(256, 128, Format::NV12))?;
let mut mp4 = Mp4Writer::create("out.mp4", &desc)?;
for _ in 0..30 {
    // ... render into `picture` ...
    mp4.write_frame(&encoder.encode(&picture)?)?;
}
mp4.finish()?;
# Ok(())
# }
# fn main() {}
```

### Gamepads

Any pad the system knows, with buttons named by position (`SOUTH` is A on an Xbox pad, the cross
on a PlayStation one). Call `update` once per frame:

```rust,no_run
# #[cfg(feature = "utils-gamepad")]
# fn run() -> compushady::Result<()> {
use compushady::utils::gamepad::{GamepadAxis, GamepadButton, Gamepads, Stick};
use std::time::Duration;

let mut pads = Gamepads::new()?;
loop {
    pads.update();
    let mut jumped = None;
    for pad in pads.iter() {
        let (x, y) = pad.stick(Stick::LEFT); // deadzone applied
        let gas = pad.axis(GamepadAxis::RIGHT_TRIGGER); // 0 to 1
        if pad.pressed(GamepadButton::SOUTH) {
            jumped = Some(pad.id());
        }
        # let _ = (x, y, gas);
    }
    if let Some(id) = jumped {
        let _ = pads.rumble(id, 0.5, 0.2, Duration::from_millis(200)); // Unsupported on some pads
        # break;
    }
}
# Ok(())
# }
# fn main() {}
```

`events()` lists what happened in the last update, connections included; a pad that comes back
keeps its id on Windows and Linux, not on macOS. Rumble works on Windows and Linux, and is fine
to call every frame. On Windows input arrives only while a window of the process has focus. On Linux gilrs needs libudev (its headers to build), so the published
Python wheels for Linux have no gamepads: build the library with
`cargo build --release -p compushady-capi --features gamepad` to have them.
`examples/utils_joypad_fractal.py` is a full example in Python.

### Raw HID

Any HID device, as bytes: `devices()` lists them, `HidDevice::open` opens one, `read` (which
never blocks), `write`, `get_feature` and `send_feature` move its reports.

```rust,no_run
# #[cfg(all(feature = "utils-hid", any(windows, target_os = "macos", target_os = "linux")))]
# fn run() -> compushady::Result<()> {
use compushady::utils::hid::{HidDevice, devices};

for info in devices()? {
    println!("{:04x}:{:04x} {}", info.vendor_id, info.product_id, info.name);
}
if let Some(info) = devices()?.iter().find(|d| d.vendor_id == 0x054c) {
    let device = HidDevice::open(info)?;
    let mut report = [0u8; 64];
    let size = device.read(&mut report)?; // 0: nothing waiting
    println!("{:02x?}", &report[..size]);
}
# Ok(())
# }
# fn main() {}
```

On Linux opening a device usually needs a udev rule. On Windows keyboards and mice open, but
reading them fails.

The same features are in the C API (`compushady_utils_*`; utils is always on there, except the
window part on Android) and in Python as `compushady.utils`. File and device errors are
`COMPUSHADY_ERROR_IO` (14) in C and `OSError` in Python, with the path and the OS message.

## ONNX models (compushady::onnx)

The `onnx` feature runs ONNX vision models (classification, detection, segmentation) on compute
shaders. A model is compiled for fixed shapes into generated WGSL kernels, recorded once. Inputs and
outputs are ordinary buffers of 32-bit floats or integers in ONNX order, so a model runs between
your own passes with no copy through the CPU.

```rust,no_run
# #[cfg(feature = "onnx")]
# fn run() -> compushady::Result<()> {
use compushady::onnx::{Model, Options, Session};
use compushady::*;

let device = Device::best(BackendKind::platform_default())?;
let model = Model::load(&std::fs::read("resnet50.onnx").unwrap())?;
let session = Session::new(&device, &model, Options::default().shape("data", [1, 3, 224, 224]))?;
// fill session.input("data")?.buffer(), then:
session.run()?; // or run_submit(), which returns a Fence
// read session.outputs().next().unwrap().1.buffer()
# Ok(())
# }
# fn main() {}
```

A YOLO-class detector runs the same way: export it without NonMaxSuppression, give the input's
shape if the file leaves it free, and do the suppression on the CPU from the outputs.

Supported: opsets 7 to 29, static shapes, 32-bit floats and integers, and these operators: Conv,
ConvTranspose, MaxPool, AveragePool, GlobalAveragePool, Gemm, MatMul, Einsum (of one or two inputs,
summing at most 8 dimensions that cannot be joined), Softmax, LogSoftmax, ReduceSum, ReduceProd,
ReduceMin, ReduceMax, ReduceMean, ReduceL1, ReduceL2, ReduceLogSum, ReduceLogSumExp, ReduceSumSquare,
ArgMax, ArgMin, Add, Sub, Mul, Div, Mod, Pow, Max, Min, Sum, Mean, Where, Cast, Abs, Neg, Sign, Ceil,
Floor, Round, Sqrt, Reciprocal, Exp, Expm1, Log, Log1p, Erf, Sin, Cos, Tan, Asin, Acos, Atan, Sinh,
Cosh, Tanh, Asinh, Acosh, Atanh, Relu, PRelu, LeakyRelu, ThresholdedRelu, Clip, Shrink, Sigmoid,
HardSigmoid, HardSwish, Swish, Softplus, Softsign, Mish, Gelu, Elu, Selu, Celu, Resize (nearest,
linear), Pad (constant, edge, reflect), Concat, Split, Slice, Gather, Transpose, Expand, Reshape,
Flatten, Squeeze, Unsqueeze, BatchNormalization after a Conv or ConvTranspose, Dropout and Identity.
Comparisons and booleans: Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor, Not. A
model has no booleans as inputs or outputs, only between its nodes. Constant, ConstantOfShape,
EyeLike, Shape, Range and the condition of an If are computed when the session is built: a condition
of an If that the model computes is unsupported. Weights must be initializers or Constant nodes. The
main limits:

- int32 and int64 are both signed 32-bit integers on the GPU (`Tensor::element_type` tells them from
  floats): a constant that does not fit is an error where the GPU would read it, what the GPU
  computes wraps around, and an index of a Gather that the GPU finds out of range takes the first
  slice or the last. They go through the arithmetic (but Pow), the comparisons, Where, Cast, Concat,
  Gather and what only moves data (but Pad), and ArgMax and ArgMin make them;

- Conv and ConvTranspose are 1D or 2D and the pools 2D, with explicit pads;
- what depends on constants and shapes alone is computed on the CPU when the session is built (a Pad
  of a constant is refused instead), at most 4194304 values for one model (copies of initializers
  through a Reshape or a Transpose count, and so do the position tables of a Resize and the indices
  of a Gather);
- one thread of the GPU walks at most 1048576 values (a Softmax line, the taps of a convolution and
  the like), but nothing bounds the total work of one dispatch: a large enough model or batch can
  make the driver reset the device (a batch can be split over several runs);
- the weights that all nodes take together are at most 4 times the floats in the file's constants
  and 4194304 more: only a model that shares one constant among very many nodes needs more;
- a tensor has at most 32 dimensions, and a model at most 4096 dispatches;
- where a Resize keeps a size with a scale other than 1, we resample as the ONNX definition says,
  and onnxruntime returns the input.

The documentation of the module lists the limits. `Session::new` lists every operator of a model
that is not supported, except for a model with NonMaxSuppression (that error only says to export the
model without it) or an operator set out of range. `Model::operators`, `inputs` and `outputs`
describe any model, supported or not.

`Runner` is for shapes that change from run to run and for what a `Session` refuses, such as 3D
convolutions, the big operators (Attention, LayerNormalization, InstanceNormalization and others) and
models that call functions of their own. It runs on the CPU, slowly; given a device (`RunnerOptions::device`), it sends there
what a `Session` could run, and `Runner::report` says where each node ran. Its values start and end
in the memory of the CPU. It also runs loops (Loop, Scan and SequenceMap) and graphs in one another,
with a limit on the passes of a run (`RunnerOptions::passes`) and, if you set one, on its time
(`RunnerOptions::time`).

The feature turns on `naga`, which reads the kernels' WGSL. On D3D12 they then go through DXC and on
Metal through SPIRV-Cross: with `default-features = false`, enable `dxc` (and `dxc-download`, unless
you provide the DXC library) or `spirv-cross` beside the backend. Vulkan needs neither.

### Textures in and out

`TextureToTensor` writes a texture into a model's input and `TensorToTexture` writes an output into a
texture. Each is one compute pass, recorded before or after the model, so a render target or a decoded
video picture goes through a model without leaving the GPU:

```rust,no_run
# #[cfg(feature = "onnx")]
# fn frame(device: &compushady::Device, session: &compushady::onnx::Session, camera: &compushady::Texture, screen: &compushady::Texture) -> compushady::Result<()> {
use compushady::onnx::{Fit, TensorToTexture, TensorToTextureDesc, TextureToTensor, TextureToTensorDesc};

// Made once.
let fit = Fit::Letterbox { pad: 114.0 / 255.0, centered: true };
let before = TextureToTensor::new(camera, session.input("images")?, TextureToTensorDesc { fit, ..Default::default() })?;
// "masks" is an output of 1, 3 or 4 channels, `screen` a texture of its size.
let after = TensorToTexture::new(session.output("masks")?, screen, TensorToTextureDesc::default())?;

// Every frame.
let mut list = device.create_command_list()?;
before.record(&mut list)?;
session.record(&mut list)?;
after.record(&mut list)?;
device.submit(list)?.wait()?;
# Ok(())
# }
# fn main() {}
```

- The input is `[1, 3, H, W]` or `[3, H, W]`. The texture is a 2D one of one slice and one sample, of a
  format read as floats, or NV12 or P010. A one-channel picture is grey; a two-channel one has no blue.
- The picture is resized with four texels a pixel, as OpenCV's `INTER_LINEAR`: stretched, or
  letterboxed with the filling around it (Ultralytics' YOLO models) or after it (YOLOX).
  `texture_point` takes a point of the input, a box's corner say, back to the picture.
- `mean`, `std` and `order` (RGB or BGR) are the model's. The values of a UNORM texture are 0 to 1: a
  model that wants 0 to 255 has a `std` of 1/255. An sRGB texture gives the values stored in it, not
  linear ones.
- NV12 and P010 textures, what the video decoder gives, are converted to RGB: `yuv_full_range` is
  `VideoInfo::full_range`, `yuv_matrix` is BT.709 unless set to BT.601 or BT.2020.
- `set_texture` makes a pass read or write another texture of the same size and format from the next
  `record` on.
- `TensorToTexture` takes a texture of the tensor's size. `R8_UNORM`, `R16_FLOAT` and `R32_FLOAT` take
  1 channel; `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, `R10G10B10A2_UNORM`, `R16G16B16A16_FLOAT` and
  `R32G32B32A32_FLOAT` take 1, 3 or 4. The device must be able to write the format
  (`FormatCaps::storage`). `scale` and `offset` apply to each channel.
- An sRGB texture cannot be written: make the texture UNORM with `mutable_format`, write it, and show
  it through an sRGB view. Writing a UNORM view of an sRGB texture made with `mutable_format` works
  too, but not on WebGPU.

### Timings

`examples/onnx_bench.rs` times a model:
`cargo run --release -p compushady --features onnx --example onnx_bench -- model.onnx 1 3 224 224`.

Milliseconds for one run, Vulkan, 2026-12-24 (median of 50 runs, then of three launches, or of nine
where they varied). The GPU times are of `run`, which waits: upload and readback are not
included, and the input buffer is not filled. onnxruntime 1.32.0, timed on 2026-12-22, ran on the
CPU, an Intel Core i7-8700.

| Model | Input | Radeon RX 6650 XT | GeForce GTX 1070 Ti | onnxruntime, i7-8700 |
|---|---|---|---|---|
| SqueezeNet 1.1 | 1x3x224x224 | 0.88 | 1.62 | not timed |
| MobileNetV2 | 1x3x224x224 | 1.24 | 1.67 | not timed |
| ResNet-50 | 1x3x224x224 | 4.72 | 13.00 | not timed |
| YOLO11n | 1x3x640x640 | 4.98 | 10.88 | 24.95 |
| YOLO11n-seg | 1x3x640x640 | 6.32 | 16.93 | 33.19 |
| YOLOX-Nano | 1x3x416x416 | 1.45 | 2.47 | 4.63 |

The tensors between the nodes take turns in a few buffers: 18.5 MB for YOLO11n, whose tensors add up
to 140.5 MB, and 9.2 MB for ResNet-50 (62.2 MB). The weights, the inputs and the outputs come on top.

### Tests

`scripts/onnx_models.py <directory>` downloads these models and writes the outputs onnxruntime
computes for them (it needs numpy and onnxruntime); `COMPUSHADY_ONNX_MODELS=<directory>`, an
absolute path, makes `--test onnx_models` compare with them. The YOLO11 files are AGPL-3.0 and YOLOX
is Apache-2.0: they are downloaded for the tests, and none of the models is shipped with compushady.

`scripts/onnx_conformance.py <directory>` writes the ONNX project's conformance cases for these
operators from the `onnx` package (1.24.0 was used). Then, with an absolute path:

```sh
COMPUSHADY_ONNX_CASES=<directory> cargo test -p compushady --features onnx --test onnx_conformance -- --test-threads=1 --nocapture
```

It runs them on the best device of each backend (`COMPUSHADY_TEST_BACKEND` picks one). Cases outside
the supported forms are listed in the test with the reason for their refusal.

For models of your own, with inputs of fixed shapes,
`python scripts/onnx_models.py --own DIR` writes beside each `.onnx` file in `DIR` the outputs
onnxruntime computes from its `<model>.input<i>.f32` files (`.i32` for inputs of integers), and
writes those that are missing: noise, or ones for integers. `COMPUSHADY_ONNX_OWN=<directory>`, an
absolute path, makes `--test onnx_models` compare with them.

## Cargo features

| Feature | Default | What it does |
|---|---|---|
| `vulkan`, `d3d12`, `metal` | ✅ | backends (`d3d12` only builds on Windows, `metal` only on Apple platforms) |
| `kms` | ✅ | DRM/KMS presentation on Linux |
| `dxc` | ✅ | HLSL through DXC, loaded at run time |
| `naga` | ✅ | WGSL and GLSL |
| `spirv-cross` | ✅ | SPIR-V to MSL for Metal (built from source, needs a C++ compiler) |
| `dxc-download` | ✅ | downloads DXC at build time (skipped offline, on docs.rs, or with `COMPUSHADY_DXC_DOWNLOAD=0`) |
| `utils-window` | | `compushady::utils::window`: windows and input (winit; objc2 on macOS) |
| `utils-image` | | `compushady::utils::image`: PNG, JPEG, TIFF, OpenEXR and Radiance HDR images, DDS and KTX2 textures (png, jpeg-encoder, zune-jpeg, flate2, weezl, ruzstd) |
| `utils-video` | | `compushady::utils::video`: MP4 muxing (no dependencies) |
| `utils` | | the three above |
| `utils-gamepad` | | `compushady::utils::gamepad`: gamepads (gilrs; libudev on Linux) |
| `utils-hid` | | `compushady::utils::hid`: raw HID on Windows, macOS and Linux (hidapi) |
| `html` | | `compushady::html`: HTML and CSS pages drawn into textures (Blitz; needs Rust 1.96; turns on `naga`, `dxc` and `spirv-cross`) |
| `html-reference` | | `html` plus the CPU reference renderer its tests compare against (vello_cpu); not for run time |
| `onnx` | | `compushady::onnx`: ONNX vision models on compute shaders (turns on `naga`; D3D12 also needs `dxc`, Metal `spirv-cross`) |

To keep only what you need, turn off the defaults:

```toml
compushady = { version = "1.0.0-alpha.6", default-features = false, features = ["vulkan", "naga"] }
```

## Environment variables

| Variable | Meaning |
|---|---|
| `COMPUSHADY_DXC_PATH` | DXC library (or folder) to load |
| `COMPUSHADY_LIB_DIR` | folder searched first for DXC |
| `COMPUSHADY_DXC_DOWNLOAD` | `0` skips the `dxc-download` feature's download |
| `COMPUSHADY_BREADCRUMBS` | `1` records breadcrumbs for device-lost reports on every device |
| `COMPUSHADY_CACHE` | `0` turns the [shader cache](#shader-cache) off |
| `COMPUSHADY_CACHE_DIR` | the shader cache's directory instead of the platform's cache directory |
| `COMPUSHADY_CACHE_MAX_MB` | the shader cache's size cap in MB (256 by default) |
| `COMPUSHADY_PIPELINE_CACHE` | `1` keeps the driver pipeline caches on disk for every device |
| `COMPUSHADY_D3D12_SDK` | folder with the [Agility SDK](#shader-execution-reordering-on-d3d12)'s `D3D12Core.dll` (and optionally WARP's `d3d10warp.dll`): every D3D12 device is created on that runtime (Shader Model 6.9) |
| `COMPUSHADY_NO_HIT_OBJECTS` | `1` runs ray tracing libraries without the device's [hit objects](#hit-objects) |
| `COMPUSHADY_VULKAN_NV_REORDER` | `1` prefers `VK_NV_ray_tracing_invocation_reorder` where Vulkan has the EXT extension too (tests) |
| `COMPUSHADY_RADV_DMASHADERS` | `0` stops compushady from adding `dmashaders` to `RADV_PERFTEST` while it creates the Vulkan instance. It does that on Linux when an AMD card has no resizable BAR: RADV can otherwise leave shader code in system RAM, and those shaders run slower |
| `COMPUSHADY_D3D12_WARP` | `1` makes D3D12 list only WARP, the software adapter (no GPU is probed or opened) |
| `COMPUSHADY_CROSS_DEVICE_RELAY` | `1` makes every [wait for another GPU](#several-gpus-one-buffer) go through a thread of the CPU (tests) |
| `COMPUSHADY_HTML_FLAT` | `1` makes the `html` page shader take its instances as flat varyings, `0` makes it load them from the buffer, on any device (by default flat on Adreno only); for measuring and testing either shader |

## Examples

The [examples](https://github.com/rdeioris/compushady/tree/main/crates/compushady/examples) run
from a clone of the repository with `cargo run -p compushady --example <name>`. They include
`devices`, `mandelbrot`, `triangle`, `indirect`, `meshlets`, `shading_rate`, `red_screen`, `raytracer` and `rtx_cube`.
`html_hud` draws an HTML and CSS HUD over a moving scene (`--features html,utils-window`) and
`html_hud_bench` measures what a HUD frame costs (`--features html`). There is also an
[Android example](https://github.com/rdeioris/compushady/tree/main/examples/android-mandelbrot).

## License

MIT
