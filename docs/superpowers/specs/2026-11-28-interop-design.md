# Interop: native handles, external devices, external sync, IOSurface textures and memory budgets

Status: approved by the user 2026-11-28. This is step 8 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1 (command lists) and step 3 (NV12 and planar formats).

The user asked for this spec to be written without the usual per-decision questions. The decisions below are the author's; §9 lists them for review.

## 1. Problem

compushady hides every native object. It has no way to:

- hand a native device, queue, buffer or texture to another library;
- build a `Device` around a native device that another library created;
- make compushady work wait for, or signal, a native GPU sync object;
- wrap memory another API owns as a texture;
- report how much video memory the process uses against its budget.

Sandtable reaches past wgpu for exactly these five things:

| Need | Sandtable today | File |
|---|---|---|
| A Vulkan device with video-encode queues shared with rendering | gpu-video (`third_party/gpu-video`, vendored) creates the `VkInstance` and `VkDevice` with the video extensions and builds the wgpu device on top (`create_device`, `device_from_raw`) | `render/gpu.rs:355`, `encode/vulkan.rs` |
| Rendered frames into the encoder | gpu-video copies Sandtable's wgpu textures into its encode inputs and syncs through wgpu-hal | `encode/vulkan.rs:103` |
| VideoToolbox input on Mac | `MTLTexture`s made with `newTextureWithDescriptor:iosurface:plane:` over `CVPixelBuffer` IOSurfaces, wrapped with `texture_from_raw` and `create_texture_from_hal` | `encode/videotoolbox.rs:296-330` |
| Memory budget | `VK_EXT_memory_budget`, `QueryVideoMemoryInfo` and `currentAllocatedSize` / `recommendedMaxWorkingSetSize`, all through `as_hal` | `render/memory.rs:92-130` |
| D3D12 adapter for the budget | `as_hal::<Dx12>()` | `render/memory.rs:117` |

When Sandtable drops wgpu, gpu-video's wgpu layer goes with it. gpu-video is vendored, and its `BATTLEROOM.md` patch log covers changes like this. Its encoder core is ash-based. With this step, Sandtable's port patches gpu-video to take a `VkImage` and a timeline wait, instead of a `wgpu::Texture`. That patch belongs to the Sandtable port, not here.

## 2. Goal

- `Device::memory_budget()` on every backend.
- Unsafe raw-handle getters for device, queue, buffers, textures and fences, per backend.
- `Device::from_raw_vulkan`: a compushady device over a `VkDevice` made elsewhere. compushady says which extensions and features it needs, so the creator can enable them.
- External waits and signals on a submission:
  - Vulkan timeline semaphores;
  - D3D12 `ID3D12Fence`s;
  - Metal `MTLSharedEvent`s.
- `Device::create_texture_from_iosurface` on Metal, including NV12 IOSurfaces as one two-plane texture (step 3).
- Front ends: the budget in every front end. The raw handles in C and Python as integers, so ctypes, PyObjC or cffi users can pass them on. Device import and IOSurface import in C and Python.

## 3. Memory budget

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    /// Bytes of device-local memory this process uses.
    pub usage: u64,
    /// Bytes the OS lets this process use before it starts evicting or failing (Metal: the recommended working set).
    pub budget: u64,
}
impl Device { pub fn memory_budget(&self) -> Option<MemoryBudget>; }
```

| | Source | `None` when |
|---|---|---|
| Vulkan | `VK_EXT_memory_budget`, enabled at device creation whenever the device offers it: the sum over `DEVICE_LOCAL` heaps of `heapUsage` and `heapBudget` | the extension is missing |
| D3D12 | `IDXGIAdapter3::QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)`: `CurrentUsage`, `Budget` | the adapter lacks `IDXGIAdapter3` |
| Metal | `currentAllocatedSize`, `recommendedMaxWorkingSetSize` | never |
| wgpu | `None` | always |

This is the same arithmetic as Sandtable's `render/memory.rs`, which moves into compushady.

## 4. Raw handles

All getters are `unsafe`. The handles stay owned by compushady and are valid as long as the compushady object is alive. The caller must not destroy them, and must not change their state in a way compushady can't see. External access goes through §6's sync and the documented layouts.

```rust
pub enum RawDevice {
    Vulkan(RawVulkanDevice),
    D3D12 { device: *mut c_void /* ID3D12Device */, queue: *mut c_void /* ID3D12CommandQueue (direct) */, adapter: *mut c_void /* IDXGIAdapter1 */ },
    Metal { device: *mut c_void /* id<MTLDevice> */, queue: *mut c_void /* id<MTLCommandQueue> */ },
    Wgpu,   // no raw access through compushady
}

pub struct RawVulkanDevice {
    pub get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    pub instance: vk::Instance,
    pub physical_device: vk::PhysicalDevice,
    pub device: vk::Device,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub queue_index: u32,
    pub api_version: u32,
    pub instance_extensions: Vec<CString>,
    pub device_extensions: Vec<CString>,
}

pub enum RawResource {
    VulkanBuffer { buffer: vk::Buffer, offset: u64 /* within the buffer, for sub-allocated resources */ },
    VulkanImage { image: vk::Image, layout: vk::ImageLayout /* always GENERAL between submissions (step 1) */,
                  format: vk::Format, usage: vk::ImageUsageFlags },
    D3D12 { resource: *mut c_void /* ID3D12Resource */, offset: u64, state: u32 /* D3D12_RESOURCE_STATES between submissions: COMMON (step 1) */ },
    MetalBuffer { buffer: *mut c_void /* id<MTLBuffer> */, offset: u64 },
    MetalTexture { texture: *mut c_void /* id<MTLTexture> */, planes: [*mut c_void; 2] /* NV12: Y and UV textures, else null */ },
    Wgpu,
}

pub enum RawFence {
    VulkanTimeline { semaphore: vk::Semaphore, value: u64 },
    D3D12 { fence: *mut c_void /* ID3D12Fence */, value: u64 },
    Metal { event: *mut c_void /* id<MTLSharedEvent> */, value: u64 },
    Wgpu,
}

impl Device   { pub unsafe fn raw(&self) -> RawDevice; }
impl Resource { pub unsafe fn raw(&self) -> RawResource; }   // a view gives its texture's handle; views' own handles are not exposed
impl Fence    { pub unsafe fn raw(&self) -> RawFence; }      // the value that is reached when the fence's submission completes
```

**Between submissions.** Step 1 promises the states and layouts above, and they hold between submissions. Every list's fix-up barriers assume them:

- Vulkan: `GENERAL`;
- D3D12: `COMMON`, which is promoted and decayed implicitly;
- Metal: no layouts.

External users who read a texture after `Fence::raw()` is reached, and finish before signalling a value compushady waits on (§6), need no further barriers.

**Fences.**

- `RawFence::VulkanTimeline` needs a device with timeline semaphores. On a device without them, the getter returns `RawFence::Wgpu` (no raw access), and §6 is unsupported there.
- Metal: step 1's command lists signal an `MTLSharedEvent` at completion, the device's single event with increasing values, so a raw handle exists. Today's Metal fences wait on command buffer completion.

## 5. A device over an external `VkDevice`

```rust
pub struct VulkanRequirements {
    pub api_version: u32,                       // the lowest compushady accepts (1.1)
    pub instance_extensions: Vec<&'static CStr>,// wanted; none mandatory
    pub device_extensions: Vec<&'static CStr>,  // wanted, by feature: timeline, ray tracing, mesh shaders, ...
}

impl Device {
    /// What compushady would enable on `physical_device`, to pass to the code creating the device.
    pub unsafe fn vulkan_requirements(get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr, instance: vk::Instance,
                                      physical_device: vk::PhysicalDevice) -> Result<VulkanRequirements>;
    /// Build `features` (a VkPhysicalDeviceFeatures2 chain) with every feature compushady wants and the device has.
    pub unsafe fn vulkan_fill_features(get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr, instance: vk::Instance,
                                       physical_device: vk::PhysicalDevice, features: &mut VulkanFeatureChain);
    /// Wrap a device someone else created. `raw` names what was really enabled; capabilities follow from it.
    /// The caller keeps the instance and device alive until the Device and all its objects are dropped,
    /// and destroys them afterwards (compushady never destroys external handles).
    pub unsafe fn from_raw_vulkan(raw: RawVulkanDevice, enabled_features: &VulkanFeatureChain) -> Result<Device>;
}
```

- `VulkanFeatureChain` is an owned set of the feature structs compushady uses, linked on demand:
  - `PhysicalDeviceFeatures2`;
  - Vulkan 1.1, 1.2 and 1.3 features;
  - acceleration structure, ray query, ray tracing pipeline and mesh shader features.

  The creator can extend the chain with its own structs, such as video features, through `push_next`.
- **What `from_raw_vulkan` checks.** API ≥ 1.1, and the queue supports graphics, compute and transfer. Otherwise it returns `Error::Value`. Capabilities come only from `raw.device_extensions` and `enabled_features`. A feature that was not enabled is reported as absent.
- **Sharing the queue.** The queue may be shared with the external code. compushady serialises its own `vkQueueSubmit` calls behind its queue mutex, and the caller must do the same: `RawVulkanDevice` comes with a lock accessor, `Device::with_vulkan_queue_lock(|| ...)`. External submissions to that queue run inside it. External submissions to other queues need no lock.
- **Validation and debug messages** are the creator's business: `BackendOptions::debug` doesn't change an external instance.

**Sandtable's flow.**
1. gpu-video, patched, creates the instance.
2. It gets `vulkan_requirements` and adds its video extensions and queues.
3. It creates the device with a feature chain that `vulkan_fill_features` filled, plus its own video features.
4. Sandtable calls `from_raw_vulkan`.
5. For each frame: render into a compushady texture, then `submit` and take the fence.
6. Hand gpu-video the `VkImage` (`Resource::raw`), the `GENERAL` layout and the timeline wait (`Fence::raw`).
7. gpu-video signals its own timeline when its copy is done, and compushady waits on it before the slot is reused (§6).

## 6. External waits and signals

```rust
pub struct SubmitOptions<'a> {
    pub wait: &'a [RawFence],     // the submission starts after each fence reaches its value
    pub signal: &'a [RawFence],   // each fence is set to its value when the submission completes
}
impl Device {
    pub unsafe fn submit_with(&self, list: CommandList, options: &SubmitOptions<'_>) -> Result<Fence>;
    /// Import a native fence object to use in SubmitOptions (keeps a reference; values are per use).
    pub unsafe fn import_fence(&self, raw: RawFence) -> Result<ExternalFence>;
}
```

| | Wait | Signal |
|---|---|---|
| Vulkan | `VkSemaphoreSubmitInfo` waits (timeline, at `ALL_COMMANDS`) in `vkQueueSubmit2`, or `VkTimelineSemaphoreSubmitInfo` on 1.2 without synchronization2 | the same, as signals |
| D3D12 | `ID3D12CommandQueue::Wait(fence, value)` before `ExecuteCommandLists` | `Signal(fence, value)` after it |
| Metal | `encodeWaitForEvent:value:` at the start of the command buffer | `encodeSignalEvent:value:` at the end |
| wgpu | `Error::Unsupported` | `Error::Unsupported` |

**Rules:**

- The fence objects must come from the same device: the same `VkDevice`, `ID3D12Device` or `MTLDevice`. D3D12 fences shared across devices or APIs work if opened on this device (`OpenSharedHandle`), and that opening is the caller's job.
- A wait on a value that nothing ever signals hangs the queue. compushady can't detect that; step 6's device-lost report is the diagnostic.
- `submit_present` (step 7) has no external-sync form, which is out of scope.

## 7. Textures over IOSurfaces (Metal)

```rust
impl Device {
    /// A texture over `iosurface` (an IOSurfaceRef). `desc` gives format and size, which must match the surface:
    /// BGRA8/RGBA8/RGB10A2/RGBA16F single-plane surfaces, or NV12 ('420v'/'420f') two-plane surfaces as an NV12
    /// texture (step 3) whose Y and UV planes are the surface's planes 0 and 1.
    /// The texture retains the surface. Metal only; Error::Unsupported elsewhere.
    pub unsafe fn create_texture_from_iosurface(&self, iosurface: *mut c_void, desc: &TextureDesc) -> Result<Texture>;
}
```

- Each plane is created with `newTextureWithDescriptor:iosurface:plane:`, usage `ShaderRead | ShaderWrite | RenderTarget`, storage mode shared, so a compute pass can write the NV12 planes for the encoder.
- **What is checked:** dimensions, pixel format, and plane count, against `IOSurfaceGetWidthOfPlane` and the related calls. `mips` must be 1, `slices` 1, `sparse` false. Otherwise it is an `Error::Value`.
- **CPU access.** The texture is an ordinary tracked resource. CPU code touching the surface (VideoToolbox) must wait for the list's fence, which is what Sandtable's ring of encode slots already does.
- Vulkan through MoltenVK can also import IOSurfaces (`VK_EXT_metal_objects`), but that path is out of scope: VideoToolbox runs with the Metal backend.

## 8. Front ends

- **Python:**
  - `Device.memory_budget` returns a `(usage, budget)` tuple or `None`;
  - `Device.raw`, `Resource.raw` and `Fence.raw` return dicts of integers, for example `{"backend": "vulkan", "image": 0x..., "layout": 1}`;
  - `Device.submit_with(list, wait=[...], signal=[...])` takes raw dicts;
  - `Device.create_texture_from_iosurface(iosurface_int, width, height, format)`.

  Python doesn't expose `from_raw_vulkan`, because a Python program that has a raw `VkDevice` already uses a Vulkan binding and can go through C.
- **C:**
  - `compushady_device_memory_budget(device, &usage, &budget)` returns false when unknown;
  - `compushady_device_raw`, `compushady_resource_raw` and `compushady_fence_raw` fill tagged structs;
  - `compushady_vulkan_requirements`;
  - `compushady_device_from_raw_vulkan`, which takes a `VkPhysicalDeviceFeatures2*` chain as created, and from which compushady reads the structs it knows;
  - `compushady_device_submit_with`;
  - `compushady_device_create_texture_from_iosurface`.
- **JS:** the budget only. Raw handles mean nothing in JS.

## 9. Decisions for review

Each was taken without a question, at the user's instruction:

1. **Direction of device sharing:** compushady wraps a device that another library created (`from_raw_vulkan`). compushady does not create devices with extra queues for others. gpu-video already owns device creation, and the reverse would need compushady to model video queues. (2026-12-03, async queues spec `2026-12-02-async-queues-design.md` §11: devices compushady creates may now have a compute and a copy queue of their own; an external device from `from_raw_vulkan` gets the main queue only, and both extra queues alias it. On compushady's own devices `compushady_fence_raw` returns the semaphore or fence of the fence's own queue with its value, and `submit_with`'s external waits and signals apply to the queue of the list's kind.)
2. **Imports:** IOSurface is the only memory import. There is no general native-texture import and no cross-API shared handles. Nothing in Sandtable needs them.
3. **Cross-API encoding:** none. On Windows with the D3D12 backend, video encode stays unavailable, as it is with wgpu's DX12 backend today. Encoding needs the Vulkan backend.
4. **Raw handles in Python** are integers in dicts. No typed wrappers.
5. **Timeline semaphores.** External sync on Vulkan needs them; binary semaphores aren't supported.

## 10. Testing

1. **Budget.** On every backend except wgpu, `memory_budget()` is `Some`, with `budget > 0`. After allocating a 256 MiB default-heap buffer and running a dispatch that touches it, `usage` grows by at least 200 MiB. This isn't asserted on Metal, where `currentAllocatedSize` can lag; there it is printed.
2. **Raw handles round trip.**
   - Vulkan: get `RawDevice`, load `vkGetBufferDeviceAddress` through `get_instance_proc_addr`, and compare with the address compushady uses for a buffer (bindless or ray tracing).
   - D3D12: `GetGPUVirtualAddress` on the raw resource matches.
   - Metal: `[buffer length]` matches.
3. **External device.** The test creates its own `VkInstance` and `VkDevice` with ash, following `vulkan_requirements` and `vulkan_fill_features`. It wraps them with `from_raw_vulkan` and runs the existing compute, rasterizer and (where enabled) ray-query tests through that `Device`. Then it drops everything and destroys the device itself. Validation (the test's own instance enables the layer) must report nothing.
4. **External sync.**
   - Vulkan: the test's timeline semaphore is waited on by a compushady `submit_with`. The CPU signals value 1 after 50 ms, and the compushady fence completes only after that.
   - D3D12: the same with an `ID3D12Fence` signalled from the CPU.
   - Metal: the same with an `MTLSharedEvent` whose `signaledValue` the CPU sets.
   - A `signal` is checked by waiting on it from the CPU.
5. **IOSurface (Mac).**
   - A BGRA IOSurface wrapped as a texture: a compute pass writes a gradient; after the fence, `IOSurfaceLock` and reading the bytes give the gradient.
   - An NV12 IOSurface: compute writes Y = 0x40 and UV = (0x80, 0xC0); the planes read back match.
   - A size mismatch is an `Error::Value`.
6. **Front ends.**
   - Python: budget; raw handles are integers; `submit_with` on Vulkan with a semaphore created through `vkCreateSemaphore` (via ctypes and `get_instance_proc_addr`), skipped without Vulkan; IOSurface on Mac (via `ctypes` `IOSurfaceCreate`).
   - C: the struct functions.

These run on Windows (D3D12, Vulkan), Linux (Vulkan) and Mac (Metal; MoltenVK for the Vulkan cases).

## 11. Compatibility and scope

- **Compatibility:** everything here is new. Nothing existing changes. `VK_EXT_memory_budget` is now enabled when present.
- **Out of scope:**
  - general native-texture and native-buffer import;
  - Win32 and Unix shared handles (`VK_KHR_external_memory_*`, D3D12 shared heaps);
  - D3D11 interop;
  - CUDA interop;
  - Android `AHardwareBuffer`;
  - external sync for `submit_present`;
  - an external `ID3D12Device` or `MTLDevice` (only Vulkan has a library that needs it);
  - the gpu-video patch itself (Sandtable port).
