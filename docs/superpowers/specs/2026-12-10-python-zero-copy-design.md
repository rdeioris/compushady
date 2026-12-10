# Mapped buffers and numpy in Python: design proposal

Status: approved by the user 2026-12-10.

## 1. Problem

Python moves bytes to and from host-visible buffers through `Buffer.upload` and
`Buffer.readback`. What happens today (`python/compushady/_native.py`):

- `upload(data)` with a writable buffer (bytearray, numpy array) passes its address straight to
  the C API: one copy, into the GPU-visible memory. With a read-only buffer (`bytes`, a
  read-only memoryview or numpy array) `_readable` first calls `view.tobytes()`: two copies.
- `readback(size)` allocates a zero-filled `ctypes.create_string_buffer`, lets the C API fill
  it, then takes `.raw`: zero-fill plus two copies. `readback2d` does the same.
- `readback(buffer)` (`readback_to_buffer`) fills the caller's buffer: one copy.
- There is no way to reach the memory itself. A script that updates a buffer every frame, or
  reads a large result, always pays a full copy, and so does numpy.
- numpy users write `numpy.frombuffer(b.readback(), dtype=...).reshape(...)` and have to know
  the row pitch of textures themselves.

## 2. Goal

1. **Mapped memory.** `Buffer.map()` gives a `memoryview` over the buffer's own memory, for
   Upload and Readback buffers. No copy in either direction. In Rust and C too.
2. **No hidden copies** in `upload`, `readback` and `readback2d`: exactly one copy each.
3. **numpy helpers** that know formats, shapes and row pitches. numpy stays optional: it is
   imported only inside these helpers.

Unchanged: every existing signature and return type (`readback` still returns `bytes`), and
Python 3.6 syntax.

Not a goal: sharing GPU memory with CUDA, torch or other GPU frameworks, and DLPack (the user
left it out on 2026-12-10). `numpy.frombuffer(buffer.map())` already gives the zero-copy CPU
array DLPack would.

## 3. Mapped memory

### 3.1 Rust

```rust
impl Resource {
    /// The CPU address of a host-visible buffer's memory, valid for the resource's lifetime.
    /// Upload and Readback buffers only; not views, not textures, not sparse buffers.
    pub fn map(&self) -> Result<Mapped>;
}

/// A mapped buffer. Keeps the buffer alive.
pub struct Mapped { /* resource: Resource, ptr: NonNull<u8>, len: usize */ }

impl Mapped {
    pub fn as_ptr(&self) -> *mut u8;
    pub fn len(&self) -> usize;
    /// # Safety: nothing the GPU is running writes these bytes.
    pub unsafe fn as_slice(&self) -> &[u8];
    /// # Safety: nothing the GPU is running reads or writes these bytes, and no other
    /// `Mapped` of the buffer is used meanwhile.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8];
}
```

Rules:

- `map` may be called any number of times; every call returns the same address. There is no
  unmap: the mapping lasts as long as the buffer, and `Mapped` holds a reference to it.
- The slices are `unsafe` because the GPU can write the memory while Rust holds a reference.
  The pointer accessors are safe.
- Reads of a Readback buffer see what finished submissions wrote. compushady does not wait:
  the caller waits for the work first (`submit`'s fence, or a synchronous `copy_to`), as with
  `readback`.
- Writes to an Upload buffer are visible to work submitted after the write.
- A lost device leaves the memory valid until the buffer is dropped; `map` itself returns
  `Error::DeviceLost` once the device is lost.

Errors: `Error::Value` for a Default-heap resource, a view, a texture (same wording as
`check_host_visible`); `Error::Unsupported` for sparse buffers and on wgpu.

### 3.2 Backends

New `ResourceImpl::map(&self) -> Result<*mut u8>`, defaulting to `Unsupported`.

| Backend | How |
|---|---|
| Vulkan | The memory object is already mapped once and kept (`backend/vulkan/resource.rs`, "the address of the whole memory object"); return it plus the buffer's offset. Upload and Readback memory is `HOST_COHERENT`, so no flush or invalidate is needed. Heap-placed buffers work the same way through the heap's mapping. |
| D3D12 | `ID3D12Resource::Map(0, null range)` once, kept until the resource is released (persistent mapping is allowed for Upload and Readback heaps). `write`/`read` keep their own Map/Unmap pairs; D3D12 reference-counts maps. |
| Metal | `MTLBuffer.contents()`, already used by `write`/`read`. Host-visible buffers use Shared storage (there is no `didModifyRange` call today), so nothing else is needed. |
| wgpu | `Error::Unsupported("mapped buffers on wgpu")`. Natively uploads go through a staging buffer and in browsers through a shadow copy, so there is no stable address of the real memory. |

To check in the plan's first task: an adopted Vulkan Upload/Readback buffer is already refused
("its memory is mapped by the exporter"), so `map` needs no extra rule there; adopted D3D12 and
Metal buffers map normally.

### 3.3 C

```c
/* The address and size of a host-visible buffer's memory. Valid until the resource is freed. */
int32_t compushady_resource_map(const CompushadyResource *resource, void **data, uint64_t *size);
```

### 3.4 Python

```python
class Buffer:
    def map(self):
        """A memoryview of the buffer's own memory (format 'B'). Writable for HEAP_UPLOAD
        buffers; read-only for HEAP_READBACK buffers on Python 3.8+. The view keeps the
        buffer alive."""
```

- Built as `(ctypes.c_ubyte * size).from_address(ptr)` with the native handle stored on the
  ctypes array, then `memoryview(array)`. The memoryview keeps the array alive, the array keeps
  the handle alive, so the memory cannot be freed under a live view.
- Readback buffers: D3D12 forbids writing Readback memory, so the view is made read-only with
  `memoryview.toreadonly()`. That method is 3.8+; on 3.6 and 3.7 the view is writable and the
  docstring says not to write it.
- `Buffer.view(...)` range views refuse `map` (ValueError), like `upload`.
- JS: not added (the wgpu backend cannot map).

## 4. No hidden copies

Both fixes are internal to `_native.py`.

**Read-only uploads.** `_readable` gets the address of any buffer-protocol object without
copying it:

- `bytes`: `ctypes.c_char_p(data)` already points into the object (no copy); keep that path and
  drop the `tobytes()` in front of it.
- other read-only exporters: `ctypes.pythonapi.PyObject_GetBuffer(obj, &view, PyBUF_SIMPLE)`
  with a `Py_buffer` structure, released with `PyBuffer_Release` after the call. Both exist in
  every CPython from 3.6. Where `ctypes.pythonapi` is missing (not CPython), fall back to
  today's `tobytes()`.

**`readback` and `readback2d` returning `bytes`.** Allocate the result with
`PyBytes_FromStringAndSize(NULL, n)` through `ctypes.pythonapi` and let the C API fill it
before anything else sees the object. This is how C extensions build `bytes`. One copy, no
zero-fill. `readback` may return fewer bytes than asked only at the end of the buffer, and the
size is known before the call (`min(size, self.size - offset)`), so no truncation is needed.
Fallback off CPython: today's code.

## 5. numpy helpers

numpy is imported inside each helper; without numpy they raise `ImportError` with a clear
message. No new dependency in `setup.py`.

```python
class Buffer:
    def numpy(self, dtype="uint8", shape=None, offset=0):
        """A numpy array over the mapped memory (no copy): `map()` wrapped with
        numpy.frombuffer. `shape` None: one dimension, as many whole elements as fit after
        `offset`. Read-only for readback buffers (on every Python version: numpy sets the
        flag itself)."""

    def upload_numpy(self, array, offset=0):
        """upload() of any array: non-contiguous arrays are made contiguous first (the only
        case that copies twice)."""

    def readback_numpy(self, dtype="uint8", shape=None, offset=0):
        """readback() into a new array of that dtype and shape (one copy; the array owns its
        memory, unlike numpy())."""

class Texture1D / Texture2D / Texture3D:
    def to_numpy(self, mip=0, slice=0, plane=PLANE_ALL):
        """The texels of one mip of one slice as a new array, through an internal readback
        buffer: shape (height, width, channels) for 2D ((width, channels) for 1D,
        (depth, height, width, channels) for 3D), row padding removed. dtype and channels
        come from the format."""

    def from_numpy(self, array, mip=0, slice=0, plane=PLANE_ALL):
        """Upload an array of that shape and dtype into one mip of one slice, through an
        internal upload buffer. A (h, w) array is accepted for 1-channel formats."""
```

Format to dtype: a table in `python/compushady/formats.py`, `numpy_layout(format) ->
(dtype string, channels)`, covering the uncompressed formats: `R8*`/`R8G8*`/`R8G8B8A8*`/
`B8G8R8A8*` → `uint8` (`int8` for SNORM/SINT), 16-bit UNORM/UINT → `uint16`, `*_FLOAT` 16-bit →
`float16`, 32-bit → `float32`/`uint32`/`int32`, `R10G10B10A2_*`, `R11G11B10_FLOAT` and
`R9G9B9E5` → `uint32` with 1 channel (packed), depth formats → `float32` or `uint16` for the
depth plane. BGRA formats are returned as stored (B first): `to_numpy` does not reorder
channels. Block-compressed and planar formats: `ValueError` naming `readback2d`.

`to_numpy`/`from_numpy` use `plane_layout(mip, plane)` for pitch and size, exactly as
`readback2d(texture=...)` does, and a `copy_to` between the texture and the staging buffer.
They create and drop a staging buffer per call; scripts that do this every frame should keep
their own readback buffer and use `Buffer.numpy()`.

## 6. Testing

Rust (`crates/compushady/tests/map.rs`, every backend through the usual device loop):

1. Upload buffer: write through `map`, `copy_to` a Default buffer, copy back to a Readback
   buffer, `readback` equals what was written.
2. Readback buffer: a compute shader fills a Default buffer, `copy_to` Readback, the mapped
   bytes equal `readback`.
3. `map` twice returns the same pointer; the `Mapped` outlives the last `Resource` handle and
   is still readable.
4. Heap-placed Upload buffer maps at its own offset (two buffers in one heap do not alias).
5. Refusals: Default buffer, buffer view, texture, sparse buffer; wgpu reports `Unsupported`.

C: one case in the existing C API test for `compushady_resource_map`.

Python (`test/test_map.py`, `test/test_numpy.py`; the numpy file is skipped without numpy):

6. `map()` round trip as in 1 and 2; the view is read-only for readback buffers on 3.8+;
   deleting the `Buffer` while holding the view keeps it readable.
7. `upload` of `bytes`, a read-only memoryview and a read-only numpy array gives the right
   contents; `readback` and `readback2d` return `bytes` of the right length and contents,
   including size 0 and reads that end at the buffer's end.
8. `numpy()` shares memory with `map()`; `to_numpy`/`from_numpy` round-trip for one format of
   each dtype, a non-zero mip and a slice of an array texture; odd widths (row padding) on
   D3D12; packed and compressed formats raise `ValueError`.

The unmodified legacy `test/*.py` stays the compatibility gate.

## 7. Compatibility

Additive. `readback` and `upload` keep their types and results. The one visible change: a
read-only buffer passed to `upload` is read in place instead of from a private copy, so another
thread changing it during the call would be seen. That call is synchronous and short.

## 8. Out of scope

- DLPack, `__array_interface__` on `Buffer` itself (use `numpy()`), CUDA or torch GPU interop.
- Mapping textures, Default-heap buffers, or anything on wgpu.
- An async `to_numpy`.
