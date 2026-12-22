# Buffers and waits across GPUs (Vulkan)

## Goal

Two GPUs of one machine, of any vendors, work on the same data without a copy through the CPU
and without the CPU waiting between them:

- one block of system RAM that is an ordinary compushady buffer on each GPU;
- `Queue::wait` takes the fence of another device.

Today `export_shared` works between devices on one physical GPU only, and `Queue::wait` refuses a
fence of another device.

## What was measured (2026-12-22)

Plain Vulkan probe: RX 6650 XT (RADV, Mesa 26.0.8, PCIe 4.0 x16) and GTX 1070 Ti (NVIDIA
580.196.07, PCIe 3.0 x4).

| Route | Result |
|---|---|
| One host allocation imported by both (`VK_EXT_external_memory_host`), copies | correct both ways; 7 GB/s on the AMD, 3 GB/s on the NVIDIA |
| dma-buf in system RAM, or allocated in the AMD's VRAM | correct, same speeds |
| dma-buf in the NVIDIA's VRAM, used by the AMD | every submission fails (-4) |
| Binary semaphore exported and imported as `SYNC_FD` | 10 of 10 rounds correct, where the memory route worked |
| Through the CPU, overlapping 8 MiB copies | 2.2 to 2.8 GB/s |

The first probe used transfers only. A second one passed the shader gate (see Tests) the same day:
compute shaders on both GPUs used the RAM as structured, typed and uniform buffers and with
atomics, 1,000 round trips in each direction ordered by `SYNC_FD` alone. No value was wrong, and
a run of 50 round trips under the validation layer gave no messages.

### compushady (2026-12-22)

The finished library, from Python with a release build, on the same machine (kernel 7.0.0-48,
RADV Mesa 26.0.8, NVIDIA 580.196.07), under the measure lock. The copy measurements started with
a load below 1.5; the machine is shared, and has 12 threads.

8 MiB from one GPU's VRAM to the other's, one hand-over at a time, each waited for. Shared:
`copy_to` the shared buffer, `Queue.wait` (direct route), `copy_to` VRAM. CPU: `copy_to` a
Readback buffer, `fence.wait()`, `upload` to an Upload buffer of the other device, `copy_to`
VRAM. Three runs of 10 s each, lowest and highest; the data was right after each.

| Direction | Route | GB/s | CPU time a round |
|---|---|---|---|
| AMD to NVIDIA | shared | 1.66 to 1.67 | 1.25 to 1.30 ms |
| AMD to NVIDIA | CPU | 1.29 to 1.84 | 3.1 to 4.8 ms |
| NVIDIA to AMD | shared | 1.83 to 1.84 | 1.59 to 1.61 ms |
| NVIDIA to AMD | CPU | 1.68 to 1.80 | 1.61 to 1.96 ms |

The shared buffer is not faster than the CPU route: both cross PCIe twice, one crossing after the
other (in the CPU route the CPU's write crosses it: these Upload buffers are in VRAM, going by the
speed of copies from them). It costs
less CPU time, mostly from the AMD to the NVIDIA, and needs no CPU wait between the two copies.
CPU time is the whole process's, the wait for the last copy included. An earlier set of runs, with
a build of someone else's starting during it, gave the same picture.

One copy between VRAM and the shared buffer (either direction):

| Copies | AMD | NVIDIA |
|---|---|---|
| 8 MiB, one at a time | 4.0 to 4.1 GB/s | 2.7 to 2.9 GB/s |
| 64 MiB, one at a time | 5.3 to 5.4 GB/s | 3.0 to 3.2 GB/s |
| 8 or 64 MiB, 8 in flight | 6.9 to 7.1 GB/s | 3.0 to 3.3 GB/s |

`examples/multi_gpu.py`, 20000 iterations, six runs: the RX 6650 XT alone 44 to 45 ms, the
GTX 1070 Ti alone 79 to 86 ms, both 29 to 30 ms (1.46 to 1.53 times the faster one, 11 or 12 of
the 32 tiles on the NVIDIA; load 1.5 to 6.7, just after a build). The image was complete.

## Non-goals

D3D12 and Metal (no machine with two GPUs to test them; the API leaves room for both), textures,
splitting work automatically, sharing between processes, memory in a GPU's VRAM.

## API

Rust:

```rust
let buffers: Vec<Resource> = Device::create_cross_device_buffer(&[&amd, &nvidia], &BufferDesc { size, stride: 4, ..Default::default() })?;

let fence = on_amd.dispatch_submit(64, 64, 1, &[])?;
nvidia.queue(QueueKind::Main).wait(&fence)?;
on_nvidia.dispatch_submit(64, 64, 1, &[])?;
```

Python:

```python
a, b = compushady.create_cross_device_buffer(size, devices=[amd, nvidia], stride=4, format=0)

fence = on_amd.dispatch_submit(64, 64, 1)
nvidia.queue(QueueKind.MAIN).wait(fence)
on_nvidia.dispatch_submit(64, 64, 1)
```

C: `compushady_create_cross_device_buffer(devices, count, size, stride, format, buffers)` fills
`count` handles, or none on failure. `compushady_queue_wait` keeps its signature.

`Capabilities::cross_device_buffers` says whether a device can take part (in Python
`has_cross_device_buffers`, and the name works in `has_feature` and `get_best_device(features=)`).
It needs `VK_EXT_external_memory_host` and timeline semaphores.

### Rules of the buffer

- One buffer per device, in the order given. At least two devices, none twice (`Error::Value`),
  each with the capability (`Error::Unsupported` naming the first without it). Two `Device`
  objects on one GPU count as two devices: useless in practice, but it lets tests run anywhere.
- `desc.heap_type` is Default; `sparse` and `shared` are refused (`Error::Value`).
- Everything a Default buffer does: SRV, UAV, CBV, copies, views, indirect arguments. Not
  acceleration structure input or storage in this version.
- The CPU reaches it too: `map`, `upload` and `readback` work on any of the buffers. As with
  Readback buffers, wait for the GPU's work first.
- `heap_type` still reports Default. `check_host_visible` asks the resource whether it is host
  memory instead of looking at the heap type alone.

### Rules of the wait

- Work submitted to the queue afterwards, command lists and blocking calls alike, waits on the
  GPU for the fence's work, as after `wait_shared`. Waits on fences of the same device are
  unchanged.
- The CPU does not wait. A finished fence adds nothing to the queue.
- compushady tracks each device alone, so it cannot see that two buffers are the same memory:
  the program calls `wait` before a device reads what another wrote, or writes what another still
  reads or writes. Without it the data may be old or wrong. The documentation says so next to
  `create_cross_device_buffer`.
- A present needs rendering that is not waiting for a CPU signal still to come, and a relayed wait
  is one: after a wait for another device, the program waits for the rendering's fence before it
  presents.
- `Error::Unsupported` when the devices are of different backends, when the backend is not
  Vulkan, or when the waiting device has no timeline semaphores.

## Memory

An `Arc<HostBlock>` owns the RAM: allocated at the largest `minImportedHostPointerAlignment` of
the devices, zeroed, as big as the largest `VkMemoryRequirements` size of the devices' buffers (a
driver may need more than the buffer's size) rounded up to that alignment. Every Vulkan buffer holds the `Arc` and
drops it after `vkFreeMemory`, so the RAM outlives every import. The existing parking of
resources in use (`Kept`) already keeps a buffer until its GPU work is done.

For each device:

1. `vkGetPhysicalDeviceExternalBufferProperties` for `HOST_ALLOCATION_EXT` must say IMPORTABLE for
   the buffer's usage.
2. `vkCreateBuffer` with `VkExternalMemoryBufferCreateInfo`.
3. `vkGetMemoryHostPointerPropertiesEXT`, its memory types intersected with the buffer's. A
   HOST_COHERENT type is required: preferably also HOST_CACHED.
4. `vkAllocateMemory` with `VkImportMemoryHostPointerInfoEXT`.

A failure on any device releases what the others made and names the device in the error.

Usage flags leave out acceleration structure input: a driver may refuse it for host memory, and
the rules above do not offer it.

The CPU address is the block's own: imported host memory is never mapped.

Visibility: every submission, recorded lists included, already ends with a barrier to
`HOST_READ` (`host_barrier`). Command lists do not begin with one from `HOST_WRITE`, so the batch
that waits for the other device holds that barrier (`full_barrier`).

`VK_EXT_external_memory_host` becomes a new `Chosen` bit, appended after the last one: the
positions are a public contract with adopters (spec 2026-12-08-native-adopt).

## The wait

`Queue::wait` compares devices. Same device: today's path. Another: a new backend hook,
`DeviceImpl::queue_wait_foreign(q, fence)`, with two routes on Vulkan.

**Direct** (both devices export and import `SYNC_FD` binary semaphores):

1. On the source queue, an empty batch after the work submitted so far signals a binary semaphore
   created exportable as `SYNC_FD`, and the queue's timeline. It may cover a little more than the
   fence, never less.
2. Export the file descriptor. The value -1 means already signalled: nothing to wait for.
3. Import it into a binary semaphore of the waiting device, with `VK_SEMAPHORE_IMPORT_TEMPORARY`.
4. On the waiting queue, a batch with one full barrier waits for that semaphore and signals the
   queue's own timeline, which the next submission waits for: what `queue_wait_fence` does today,
   plus the barrier.

A file descriptor Vulkan did not take over is closed. Semaphores are destroyed once the batches that
used them complete.

Exporting a `SYNC_FD` requires that everything the signal depends on has been submitted. The
direct route is therefore used only when no queue of the source device has a pending wait on a
shared fence (`wait_shared`) or on a relay: the source queue's work may depend on another queue's.

Nor is it used when another thread holds a lock of the source's queues at that moment. Such a lock
may be held until a queue is idle, which may take a CPU signal that comes only after this wait: the
direct route only tries the locks and never waits for one. So waits may take the relay when
several threads use the source device, and those that follow while a relayed one is pending do too.

A source device that was adopted, or whose native handles were exported, always uses the relay:
another copy's pending waits are invisible to us, and a `SYNC_FD` export would hang behind them.

**Relay** (all other cases): a thread waits for the source fence, then signals a timeline
semaphore of the waiting device from the CPU; the waiting queue waits for it with the same batch
as above. A thread per source queue, started on first use, and a new semaphore per wait. A
thread's jobs never go back: a wait for an earlier fence than the last relayed one gets a new
thread, and the old one finishes its jobs and ends. Without that (or with one thread per device)
a job could sit behind one that waits for a CPU signal that comes only after it: a deadlock.
`COMPUSHADY_CROSS_DEVICE_RELAY=1` forces this route (tests).

Locks: the source queue's lock and the waiting queue's are never held together, so two threads
that wait in opposite directions cannot deadlock. No lock of the source is held while the waiting
queue's are taken: the job is sent to the thread first, then the wait is submitted. The wait never
blocks on a lock of the source that may be held across a GPU wait (see the direct route). Work cannot
wait in a circle either: a fence exists only once its work is submitted.

## Errors and lifetimes

- **Source device lost:** the waiting queue is released, never left hanging (the relay signals on
  failure too). Its results are then meaningless, and the loss is reported by the source fence
  and the source device. The waiting device is not marked lost.
- **Waiting device lost:** its calls fail as they do today; the source is untouched.
- **Dropping a device** with a relayed wait pending, the source or the waiting one: the relay
  keeps a device compushady made (its Vulkan device and queues) until its waits are over, and the
  drop does not wait. Destructors do not wait for work behind a relayed wait, as for a shared
  fence's.
- **Dropping an adopted device** and everything made from it: the relay does not keep it, since its
  owner may destroy it next. The last object's drop blocks until the relayed waits that use it are over, so give any CPU signal they depend
  on first.
- **Dropping a `SharedTimeline`** waits, as before, until every queue of its device is idle, waits
  for another device included.

## Tests

1. **Gate, before anything else (passed):** a throwaway test on 111 where a compute shader on each GPU
   reads and writes the imported RAM as a storage buffer. If either driver fails, stop and revise
   this design.
2. **No GPU (fake backend):** argument checks, order of the results, release after a partial
   failure, `Queue::wait` routing for same device, other device and finished fence.
3. **Two devices** (two GPUs where there are two; else two `Device` objects on one GPU, which
   checks the logic but not the drivers against each other):
   - 1,000 rounds of increment and hand over, in both directions, integers checked at the end;
   - the same through the relay, and with a pending `wait_shared` on the source queue;
   - copies, uniform reads and typed views of the buffer; CPU `map` before and after;
   - command lists, recorded lists and blocking calls after a wait;
   - buffers and fences dropped while in use; each device dropped first;
   - two threads waiting in opposite directions;
   - a wait while another thread holds the source's or the waiting device's queue until it is idle;
   - that a single thread's waits take the direct route and leave no file open (Linux, a test
     binary of its own).
   All of them also run with the validation layer, with no messages. The relay runs under it
   with `COMPUSHADY_SYNC_VALIDATION=0`: layer 1.4.341 crashes when one thread calls
   `vkSignalSemaphore` while another submits (reproduced with the older shared-fence API alone).
   No test loses a device.
4. **Python and C:** the round trip, the errors, and `has_feature`.

A missing wait is not tested for failure: stale data is possible, not certain.

GPU runs on 111 take `~/refcheck/.measure.lock`.

## Documentation and example

README and crate README: a section after "Sharing GPU memory", with the rule about `wait`, the
PCIe cost, and the advice to copy into VRAM for heavy shader work.

`examples/multi_gpu.py`: the Mandelbrot split over two GPUs. Tiles go to whichever GPU is free,
and a slow GPU stops taking tiles it would finish after the others. It prints the time against the
best GPU alone. Floating-point results differ a little between vendors (7 to 12% of the pixels had
another iteration count in the probe), so the example says seams are possible.

## Order of work

1. The shader gate (done).
2. Buffer: Rust, tests.
3. Wait: direct route, then relay, tests.
4. C and Python, documentation, example, measurements against the copy through the CPU.
