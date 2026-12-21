# Adopting another compushady's device and resources

## Goal

A library that embeds its own copy of the compushady crate (a renderer built as a Python
extension, for example) owns a device and fills buffers and textures on it. Python compushady
runs a second copy of the crate inside `compushady_native`. Today a handle from one copy means
nothing to the other, so Python code cannot bind the library's resources without a GPU → CPU →
GPU round trip.

This adds an export/adopt pair. The owning copy exports raw native handles. The other copy
adopts them into ordinary `Device`, `Buffer` and `Texture` objects that live on the same GPU
device and alias the same memory. Nothing is copied.

## Non-goals

- Sharing across processes or across devices (OS external memory, NT handles, dma-buf).
- Adopting objects compushady did not create. The exporter must be compushady, of the same
  version, so the adopter can trust the extensions, features and queue setup it is told about.
- wgpu. It exposes no stable raw handles to adopt; export/adopt return Unsupported there.

## Crate API

```rust
/// Raw handles of a device, for another copy of compushady in the same process.
#[repr(C)]
pub struct NativeDevice {
    pub version: u32,              // NATIVE_VERSION; adopt refuses a mismatch
    pub backend: u32,              // Vulkan / D3D12 / Metal
    pub handles: [u64; 8],         // backend specific, see below
    pub features: u64,             // the Features bits the device was created with
    pub queue_lock: NativeLock,    // the exporter's lock around queue submission
}

#[repr(C)]
pub struct NativeLock {
    pub ctx: *const c_void,
    pub lock: unsafe extern "C" fn(*const c_void),
    pub unlock: unsafe extern "C" fn(*const c_void),
}

#[repr(C)]
pub struct NativeResource {
    pub version: u32,
    pub handles: [u64; 2],         // VkBuffer/VkImage + VkDeviceMemory, ID3D12Resource, MTLBuffer/MTLTexture
    pub offset: u64,               // byte offset of the memory binding (Vulkan)
    pub state: u32,                // the state the exporter leaves it in between uses (see Sync)
}

impl Device {
    /// The raw handles of this device. Valid while this Device (or a clone) lives.
    pub fn export_native(&self) -> Result<NativeDevice>;
    /// A device on the exporter's GPU device. Owns nothing: it never destroys the device or
    /// its queues. The caller keeps the exporter alive for as long as it uses the result.
    pub unsafe fn adopt_native(native: &NativeDevice) -> Result<Device>;
}

impl Resource {
    pub fn export_native(&self) -> Result<NativeResource>;
}

impl Device {
    /// A buffer or texture over the exporter's resource, described by `desc` (the adopter
    /// cannot query it). Owns nothing.
    pub unsafe fn adopt_buffer(&self, native: &NativeResource, desc: &BufferDesc) -> Result<Buffer>;
    pub unsafe fn adopt_texture(&self, native: &NativeResource, desc: &TextureDesc) -> Result<Texture>;
}
```

The handles for each backend:

- **Vulkan:** VkInstance, VkPhysicalDevice, VkDevice, the queue family index and VkQueue for
  each queue kind, and the instance and device dispatch entry points
  (`vkGetInstanceProcAddr`). The adopter loads its function pointers from those, not from its
  own loader, so both copies call the same driver.
- **D3D12:** ID3D12Device and the ID3D12CommandQueue for each queue kind. The adopter AddRefs
  them and releases them on drop. That is the only ownership it takes.
- **Metal:** MTLDevice and MTLCommandQueue, retained and released the same way.

An adopted device keeps its own tracker, descriptor heaps, pipelines and fences. Only the
native device, its queues and its memory are shared.

## Sync

Both copies submit to the same queues and use the same memory. There are three rules.

1. **Submission is serialised.** Every submit in the adopter takes `queue_lock`, and the
   exporter uses the same lock internally. Vulkan requires this for `vkQueueSubmit`, and it
   orders the two copies' work.
2. **Resources go back to a resting state.** Each copy tracks barriers on its own. An exported
   resource therefore has a resting state, carried in `NativeResource.state`: for buffers,
   D3D12 COMMON and Vulkan general access; for textures, D3D12 COMMON and Vulkan GENERAL.
   - The adopter starts tracking an adopted resource in that state.
   - The adopter transitions it back to that state at the end of every submission that used it.
   - The exporter does the same for resources it has exported, which `export_native` marks.
3. **Work doesn't overlap unless the host fences it.** compushady doesn't order the two
   copies' GPU work beyond queue order. On a single queue kind, queue order is enough. Across
   kinds (compute vs. graphics) the host must wait: the simple contract is "the exporter's
   frame has finished before the adopter touches the resources, and the adopter's work has
   finished before the exporter's next frame". Python compushady's synchronous calls meet
   the second half without extra work.

## C API and Python

- **C API:** `compushady_device_export_native`, `compushady_device_adopt_native`,
  `compushady_resource_export_native`, `compushady_device_adopt_buffer` and
  `compushady_device_adopt_texture`, over the same `#[repr(C)]` structs. Each comes with a
  header entry.
- **Python:**
  - `compushady.Device.adopt(native: bytes | int)` takes either the packed struct or a pointer
    to it.
  - `Buffer.adopt(device, native, size, heap_type=HEAP_DEFAULT, stride=0, format=0)` and
    `Texture2D.adopt(device, native, width, height, format)` return ordinary objects that can
    be bound anywhere.
  - A host library fills a `NativeDevice` and `NativeResource` with its own crate's
    `export_native` and passes them as bytes.
- **Lifetime:** adopted Python objects hold an optional `owner` reference, which the host
  supplies, so the exporter outlives them.

## Acceleration structures

Added 2026-12-10, so a host's scene can be traced, and its BLASes reused, by user shaders on the
adopted device. Vulkan, D3D12 and (since 2026-12-21) Metal.

- **Rust:** `Blas::export_native()`, `Tlas::export_native()`, `Device::adopt_blas(native)` and
  `Device::adopt_tlas(native, max_instances)`. Handles: Vulkan the `VkAccelerationStructureKHR`
  and its storage `VkBuffer`; D3D12 the `ID3D12Resource` (AddRef'd by the adopter); Metal the
  `MTLAccelerationStructure` and, for a TLAS, the list of its BLASes (both retained by the
  adopter).
- **Metal's list of BLASes:** whoever traces a TLAS must make its BLASes resident
  (`useResource`), and they change with its builds. An exported TLAS has an `NSMutableArray` of
  them, which each submitted build replaces and the adopter reads when it records a trace, both
  under the array's Objective-C lock (`objc_sync_enter`), which every copy shares. So the adopter
  records its trace after the exporter's build is submitted if the build changed the BLASes.
- **Built by the exporter only:** an adopted BLAS counts as built, so it can go in the adopter's
  own TLASes; an adopted TLAS is traced. Building or updating either on the adopter is a Value
  error.
- **Sync:** acceleration structures have no resting state; the shared queue's order is enough
  (every submission ends with a full barrier). Work the adopter submits after the exporter's
  build or refit sees it.
- **Lifetime:** the exporter keeps the structure (and a TLAS's BLASes) alive; a BLAS must keep
  its geometry while an adopter's TLAS references it.
- **C API:** `compushady_blas_export_native`, `compushady_tlas_export_native`,
  `compushady_device_adopt_blas`, `compushady_device_adopt_tlas`. **Python:**
  `BLAS.adopt(device, native, owner=None)`, `TLAS.adopt(device, native, max_instances,
  owner=None)` and their `export_native()`.

## Video encoding from Python

The crate's `VideoEncoder` (H.264 through Vulkan Video) has no C API or Python binding yet. A
host that only exposes its resources would otherwise have to keep its own encoder. This spec
adds the binding:

- **C API:** `compushady_device_create_video_encoder(desc)`, `compushady_video_encoder_encode(picture, force_idr)`
  returning the Annex B bytes, and `compushady_video_encoder_destroy`.
- **Python:** `compushady.VideoEncoder(width, height, bitrate, fps, gop, device=None)` with
  `encode(picture: Texture2D, force_idr=False) -> bytes`. The picture is the NV12 texture
  the crate's encoder takes, and `VideoEncoder.picture()` creates one of the right size.
- **Threads:** `encode` runs without the GIL (ctypes calls release it), so a Python thread can
  encode while the main thread runs the next frame.
- **Backends:** only where the crate's encoder exists (Vulkan with the video extensions).
  Elsewhere `VideoEncoder` raises Unsupported.

## Errors

- **Version or backend mismatch:** Unsupported, with both versions named.
- **Adopting on wgpu:** Unsupported.
- **Using an adopted resource after the exporter freed it:** undefined behaviour. Preventing
  this is the host's job: it holds the owner reference, and it invalidates the object when it
  reallocates.

## Testing

- **Crate tests on each backend:**
  - Export a device from one `Device`, adopt it into a second `Device` built through the same
    crate, which stands in for the other copy.
  - Write a buffer with a compute pass on the exporter, then read it through an adopted buffer
    with a compute pass on the adopter.
  - Do the same for a texture.
  - Check that the resting-state transitions leave validation layers / the D3D12 debug layer
    silent.
- **A real two-copy test:** a tiny cdylib test helper that embeds its own crate copy, exports
  a filled buffer, and is consumed from Python compushady.
- **Errors:** version mismatch and wgpu return Unsupported.
