# Mapped Buffers and numpy Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `Resource::map` / `compushady_resource_map` / `Buffer.map()` give the CPU address of Upload and Readback buffers; Python `upload`/`readback`/`readback2d` copy once; numpy helpers on buffers and textures.

**Architecture:** One new `ResourceImpl::map` returning a raw pointer that stays valid for the resource's life (Vulkan's kept mapping, a kept D3D12 `Map`, Metal `contents()`; wgpu refuses). The core wraps it in `Mapped`, which holds a `Resource`. Python builds a ctypes array at that address that references the native handle, and a memoryview over it. The copy fixes and numpy helpers are Python only.

**Tech Stack:** Rust (ash, windows-rs, objc2-metal), the ctypes Python module (3.6 syntax), `unittest`.

**Spec:** `docs/superpowers/specs/2026-12-10-python-zero-copy-design.md`

## Global Constraints

- Python sources stay Python 3.6 syntax (no f-strings with `=`, no walrus, no positional-only).
- Existing signatures and return types do not change; `readback` returns `bytes`.
- numpy is imported only inside the numpy helpers; no new entry in `setup.py`.
- `test/*.py` legacy tests pass unmodified.
- Commits: short human subject, no attribution trailers, on `main`, linear.
- Rust tests loop over `devices()` as in `crates/compushady/tests/buffer.rs`; `COMPUSHADY_TEST_BACKEND` restricts them.

---

### Task 1: `Resource::map` in the core and on every backend

**Files:**
- Modify: `crates/compushady/src/backend/mod.rs` (`ResourceImpl`), `crates/compushady/src/lib.rs` (`Resource::map`, `Mapped`)
- Modify: `crates/compushady/src/backend/vulkan/resource.rs`, `backend/d3d12/resource.rs`, `backend/metal/resource.rs`
- Test: `crates/compushady/tests/map.rs` (new)

**Interfaces:**
- Produces: `Resource::map(&self) -> Result<Mapped>`; `Mapped::{as_ptr() -> *mut u8, len() -> usize, is_empty(), unsafe as_slice() -> &[u8], unsafe as_mut_slice(&mut self) -> &mut [u8]}`; `Mapped: Send + Sync`.

- [ ] **Step 1: Write the failing tests** in `crates/compushady/tests/map.rs`:

```rust
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn buffer(device: &Device, size: u64, heap_type: HeapType) -> Buffer {
    device.create_buffer(BufferDesc { size, heap_type, ..Default::default() }).unwrap()
}

/// Devices that map; wgpu must refuse.
fn mapping(device: &Device) -> bool {
    if device.backend() != BackendKind::Wgpu {
        return true;
    }
    assert!(matches!(buffer(device, 8, HeapType::Upload).map(), Err(Error::Unsupported(_))));
    false
}

#[test]
fn written_through_the_mapping_reaches_the_gpu() {
    for device in devices().into_iter().filter(mapping) {
        let up = buffer(&device, 8, HeapType::Upload);
        let gpu = buffer(&device, 8, HeapType::Default);
        let rb = buffer(&device, 8, HeapType::Readback);
        let mut m = up.map().unwrap();
        assert_eq!(m.len(), 8);
        unsafe { m.as_mut_slice() }.copy_from_slice(b"mapped!!");
        up.copy_to(&gpu, &CopyRegion::default()).unwrap();
        gpu.copy_to(&rb, &CopyRegion::default()).unwrap();
        assert_eq!(rb.readback(0, 0).unwrap(), b"mapped!!", "{:?}", device.backend());
        // and the readback buffer's own mapping shows the same bytes
        assert_eq!(unsafe { rb.map().unwrap().as_slice() }, b"mapped!!", "{:?}", device.backend());
    }
}

#[test]
fn the_mapping_is_stable_and_outlives_the_handle() {
    for device in devices().into_iter().filter(mapping) {
        let up = buffer(&device, 16, HeapType::Upload);
        up.upload(&[7; 16], 0).unwrap();
        let a = up.map().unwrap();
        let b = up.map().unwrap();
        assert_eq!(a.as_ptr(), b.as_ptr(), "{:?}", device.backend());
        drop(b);
        drop(up);
        assert_eq!(unsafe { a.as_slice() }, [7; 16], "{:?}", device.backend());
    }
}

#[test]
fn what_cannot_be_mapped() {
    for device in devices().into_iter().filter(mapping) {
        let b = device.backend();
        assert!(matches!(buffer(&device, 8, HeapType::Default).map(), Err(Error::Value(_))), "{b:?}");
        let texture = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8B8A8_UNORM)).unwrap();
        assert!(matches!(texture.map(), Err(Error::Value(_))), "{b:?}");
        let up = buffer(&device, 512, HeapType::Upload);
        if let Ok(view) = up.buffer_view(&BufferViewDesc { offset: 256, size: 256, ..Default::default() }) {
            assert!(matches!(view.map(), Err(Error::Value(_))), "{b:?}");
        }
    }
}
```

Before relying on `buffer_view`/`BufferViewDesc`, check their real names in `crates/compushady/tests/buffer_views.rs` and use those. Add the heap-placed case (spec §6.4) using the pattern in `crates/compushady/tests/heap.rs`: two Upload buffers in one Upload heap, write different bytes through each mapping, read each back; skip where that test skips.

- [ ] **Step 2: Run** `cargo test -p compushady --test map` — expected: does not compile (`map` missing).

- [ ] **Step 3: Backend trait.** In `ResourceImpl` (`backend/mod.rs`), next to `write`/`read`:

```rust
    /// The CPU address of this host-visible buffer's memory, valid until the resource is
    /// dropped (`Resource::map`). The core refuses views, textures and Default-heap buffers.
    fn map(&self) -> Result<*mut u8> {
        Err(crate::Error::Unsupported("mapped buffers on this backend".into()))
    }
```

- [ ] **Step 4: Backends.**
  - Vulkan (`VulkanResource`): the inherent `fn map(&self) -> Result<*mut u8>` already returns the kept mapping plus offset. Rename it `mapped_ptr` (update `write`/`read_uninit`), and implement the trait's `map` as `self.mapped_ptr()`. Sparse buffers have no `mapping`: return `Error::Unsupported("mapped sparse buffers")` when `self.info.buffer.is_some_and(|b| b.sparse)`.
  - D3D12 (`D3d12Resource`): add a field `persistent: std::sync::OnceLock<usize>`. Trait `map`: on first call `Map(0, None /* whole resource read range */, Some(&mut ptr))` and store; never `Unmap` (the resource's release unmaps). Refuse sparse (reserved) buffers with `Unsupported`. Rename the existing closure helper `map` to `with_map` to avoid the name clash.
  - Metal: trait `map` returns `self.contents()`.
  - wgpu: leave the default, but with the message `"mapped buffers on wgpu"`.

- [ ] **Step 5: Core.** In `lib.rs` after `readback_into`:

```rust
    /// The CPU address of a host-visible buffer's memory: no copy in either direction. Upload
    /// and Readback buffers only (not views, textures or sparse buffers; not on wgpu). Every
    /// call returns the same address and the mapping lasts as long as the buffer, which the
    /// returned `Mapped` keeps alive. Readback memory shows what finished work wrote: wait for
    /// the work first, as with `readback`. Do not write Readback memory (D3D12 forbids it).
    pub fn map(&self) -> Result<Mapped> {
        self.device.alive()?;
        self.check_host_visible()?;
        if !self.info().is_buffer() {
            return Err(Error::Value("textures cannot be mapped".into()));
        }
        let ptr = self.device.observe(self.inner.map())?;
        let ptr = std::ptr::NonNull::new(ptr).ok_or_else(|| Error::Backend("the backend mapped the buffer at a null address".into()))?;
        Ok(Mapped { resource: self.clone(), ptr, len: self.size() as usize })
    }
```

and the type (exported from the crate root like `Resource`):

```rust
/// The memory of a mapped buffer ([`Resource::map`]). Keeps the buffer alive.
pub struct Mapped {
    resource: Resource,
    ptr: std::ptr::NonNull<u8>,
    len: usize,
}

// The pointer is to memory the resource owns; the unsafe accessors carry the aliasing rules.
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    pub fn as_ptr(&self) -> *mut u8 { self.ptr.as_ptr() }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
    pub fn resource(&self) -> &Resource { &self.resource }
    /// # Safety
    /// Nothing the GPU is running writes these bytes while the slice is alive.
    pub unsafe fn as_slice(&self) -> &[u8] { unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) } }
    /// # Safety
    /// Nothing the GPU is running reads or writes these bytes while the slice is alive, and
    /// no other `Mapped` of the buffer is used meanwhile.
    pub unsafe fn as_mut_slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) } }
}
```

Check the order of the checks gives `Error::Value` for a texture (textures are Default heap, so `check_host_visible` already answers) and for views.

- [ ] **Step 6: Run** `cargo test -p compushady --test map` and `--test buffer` on this machine (D3D12, Vulkan, wgpu). Expected: PASS. Run `cargo clippy -p compushady --all-targets` — no new warnings.

- [ ] **Step 7: Commit** `git commit -m "Map upload and readback buffers"`.

### Task 2: C API

**Files:**
- Modify: `crates/compushady-capi/src/lib.rs`
- Test: `test/test_capi.py` (follow the file's existing pattern for calling the library directly) or the capi crate's own tests if it has them — check first.

**Interfaces:**
- Consumes: `Resource::map`, `Mapped`.
- Produces: `int32_t compushady_resource_map(const CompushadyResource *resource, void **data, uint64_t *size)`.

- [ ] **Step 1:** Add after `compushady_resource_readback_into`:

```rust
/// The address and size of a host-visible buffer's own memory (no copy). Valid until the
/// resource is freed; every call returns the same address.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_resource_map(resource: *const CompushadyResource, data: *mut *mut u8, size: *mut u64) -> i32 {
    guard(|| {
        let mapped = unsafe { obj(resource)? }.0.map().check()?;
        if data.is_null() || size.is_null() {
            return Err(set_error(COMPUSHADY_ERROR_VALUE, "unexpected NULL output pointer".into()));
        }
        unsafe {
            *data = mapped.as_ptr();
            *size = mapped.len() as u64;
        }
        Ok(())
    })
}
```

The `Mapped` is dropped here; the pointer stays valid because the `CompushadyResource` holds the resource.

- [ ] **Step 2:** `cargo build -p compushady-capi`; commit with Task 3 (the Python test covers it).

### Task 3: Python `Buffer.map()`

**Files:**
- Modify: `python/compushady/_native.py` (signature, `Resource.map`), `python/compushady/__init__.py` (`Buffer.map`)
- Test: `test/test_map.py` (new)

**Interfaces:**
- Produces: `Buffer.map() -> memoryview` (format `'B'`, 1-D).

- [ ] **Step 1: Failing test** `test/test_map.py`:

```python
import gc
import sys
import unittest
from compushady import Buffer, HEAP_UPLOAD, HEAP_READBACK, get_current_device
import compushady.config

compushady.config.set_debug(True)


def can_map():
    try:
        Buffer(8, HEAP_UPLOAD).map()
        return True
    except Exception:
        return False


@unittest.skipUnless(can_map(), "the backend cannot map buffers")
class MapTests(unittest.TestCase):
    def test_write_through_the_mapping(self):
        up = Buffer(8, HEAP_UPLOAD)
        gpu = Buffer(8)
        rb = Buffer(8, HEAP_READBACK)
        view = up.map()
        self.assertEqual((view.format, view.ndim, view.nbytes, view.readonly), ("B", 1, 8, False))
        view[:] = b"mapped!!"
        up.copy_to(gpu)
        gpu.copy_to(rb)
        self.assertEqual(rb.readback(), b"mapped!!")
        self.assertEqual(bytes(rb.map()), b"mapped!!")

    def test_readback_mapping_is_read_only(self):
        view = Buffer(8, HEAP_READBACK).map()
        if sys.version_info >= (3, 8):
            self.assertTrue(view.readonly)

    def test_the_view_keeps_the_buffer(self):
        up = Buffer(16, HEAP_UPLOAD)
        up.upload(b"\x07" * 16)
        view = up.map()
        del up
        gc.collect()
        self.assertEqual(bytes(view), b"\x07" * 16)

    def test_refusals(self):
        self.assertRaises(Exception, Buffer(8).map)
        up = Buffer(512, HEAP_UPLOAD)
        self.assertRaises(ValueError, up.view(256, 256).map)
```

- [ ] **Step 2:** Run `cd test && set COMPUSHADY_BACKEND=d3d12 && python -m unittest test_map` — expected: FAIL (`map` missing). The module loads the native library from the cargo build: check `python/compushady/_native.py`'s loader for how the tests find it and build accordingly (`cargo build -p compushady-capi --release` or as the loader says).

- [ ] **Step 3: Native.** Signature next to `compushady_resource_readback_into`:

```python
_sig("compushady_resource_map", [_vp, ctypes.POINTER(_vp), ctypes.POINTER(_u64)])
```

and on the resource handle class, next to `readback_to_buffer`:

```python
    def map(self, readonly):
        ptr, size = _vp(), _u64()
        _check(_lib.compushady_resource_map(self, ctypes.byref(ptr), ctypes.byref(size)))
        array = (ctypes.c_ubyte * size.value).from_address(ptr.value)
        array._compushady_owner = self  # the memory lives as long as the native resource
        view = memoryview(array).cast("B")
        if readonly and hasattr(view, "toreadonly"):
            view = view.toreadonly()
        return view
```

Verify in the test that the memoryview keeps `array` (and so the handle) alive after `toreadonly()` and `cast` (the `test_the_view_keeps_the_buffer` case, run for a readback buffer too if it fails for one).

- [ ] **Step 4: Public.** In `Buffer`:

```python
    def map(self):
        """A memoryview (format 'B') of the buffer's own memory: no copy in either direction.
        HEAP_UPLOAD and HEAP_READBACK buffers only, not range views, not on the wgpu backend.
        Writable for upload buffers; read-only for readback buffers on Python 3.8+ (on older
        versions do not write it). The view keeps the buffer alive. Readback memory shows what
        finished work wrote."""
        if getattr(self, "_parent", None) is not None:
            raise ValueError("views cannot be mapped: map the buffer itself")
        return self.handle.map(self.heap_type == HEAP_READBACK)
```

`Buffer` has no `heap_type` attribute today: store `self.heap_type = heap_type` in `__init__` and `adopt` (check `Resource` for an existing property first and use it if there is one).

- [ ] **Step 5:** Run `run_tests.bat test_map` and `run_tests.bat test_buffer` — PASS on d3d12 and vulkan.

- [ ] **Step 6: Commit** `git commit -m "Map buffers from C and Python"`.

### Task 4: One copy in `upload`, `readback`, `readback2d`

**Files:**
- Modify: `python/compushady/_native.py` (`_readable`, `readback`, `readback2d`)
- Test: `test/test_map.py` (new class `CopyTests`)

- [ ] **Step 1: Tests** (they pass before the change for contents; they pin behaviour):

```python
class CopyTests(unittest.TestCase):
    def roundtrip(self, data, size=16):
        up = Buffer(size, HEAP_UPLOAD)
        rb = Buffer(size, HEAP_READBACK)
        up.upload(data)
        up.copy_to(rb)
        return rb

    def test_read_only_sources(self):
        payload = bytes(range(16))
        for source in (payload, memoryview(payload), memoryview(bytearray(payload)).toreadonly() if sys.version_info >= (3, 8) else payload, bytearray(payload)):
            self.assertEqual(self.roundtrip(source).readback(), payload)

    def test_readback_sizes(self):
        rb = self.roundtrip(bytes(range(16)))
        self.assertEqual(type(rb.readback()), bytes)
        self.assertEqual(rb.readback(4, 2), bytes(range(2, 6)))
        self.assertEqual(rb.readback(0, 16), b"")
        self.assertEqual(rb.readback(0, 12), bytes(range(12, 16)))
        self.assertEqual(rb.readback2d(8, 4, 2, 1), bytes(range(0, 4)) + bytes(range(8, 12)))
```

Check what `readback(0, 16)` returns today and keep it; adjust the assertion to today's result, not the other way round.

- [ ] **Step 2: `_readable`.** Replace the read-only branch:

```python
class _PyBuffer(ctypes.Structure):
    _fields_ = [("buf", ctypes.c_void_p), ("obj", ctypes.py_object), ("len", ctypes.c_ssize_t), ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int), ("ndim", ctypes.c_int), ("format", ctypes.c_char_p), ("shape", ctypes.c_void_p),
                ("strides", ctypes.c_void_p), ("suboffsets", ctypes.c_void_p), ("internal", ctypes.c_void_p)]


class _Pinned(object):
    """A read-only buffer's address through PyObject_GetBuffer, released when dropped."""

    def __init__(self, obj):
        self.view = _PyBuffer()
        _get_buffer(obj, ctypes.byref(self.view), 0)  # PyBUF_SIMPLE

    def __del__(self):
        if getattr(self, "view", None) is not None and self.view.obj is not None:
            _release_buffer(ctypes.byref(self.view))


try:
    _get_buffer = ctypes.pythonapi.PyObject_GetBuffer
    _get_buffer.argtypes = [ctypes.py_object, ctypes.POINTER(_PyBuffer), ctypes.c_int]
    _get_buffer.restype = ctypes.c_int
    _release_buffer = ctypes.pythonapi.PyBuffer_Release
    _release_buffer.argtypes = [ctypes.POINTER(_PyBuffer)]
    _release_buffer.restype = None
    _new_bytes = ctypes.pythonapi.PyBytes_FromStringAndSize
    _new_bytes.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
    _new_bytes.restype = ctypes.py_object
    _bytes_address = ctypes.pythonapi.PyBytes_AsString
    _bytes_address.argtypes = [ctypes.py_object]
    _bytes_address.restype = ctypes.c_void_p
    _CPYTHON = True
except Exception:
    _CPYTHON = False
```

`PyObject_GetBuffer` returning -1 raises through `ctypes.pythonapi` (it is a `PyDLL`, which propagates the Python exception). `PyBUF_SIMPLE` requires a C-contiguous exporter; a non-contiguous one raises `BufferError`, in which case fall back to `tobytes()`. In `_readable`, for read-only non-`bytes` objects: if `_CPYTHON`, `p = _Pinned(view)`, return `(_vp(p.view.buf), p.view.len, p)`; else today's `tobytes()`.

Reading `self.view.obj` when the field is NULL raises `ValueError` in ctypes: guard `__del__` with try/except instead of the `is not None` test if that happens.

- [ ] **Step 3: `readback`/`readback2d`.** A helper:

```python
def _filled_bytes(size, fill):
    """bytes of `size` filled by `fill(pointer)`: one copy on CPython."""
    if _CPYTHON and size > 0:
        out = _new_bytes(None, size)
        fill(_bytes_address(out))
        return out
    buf = ctypes.create_string_buffer(max(size, 1))
    fill(ctypes.addressof(buf))
    return buf.raw[:size]
```

`readback(size, offset)`: the C function reports `written`; compute `wanted` as today, call into a `_filled_bytes(wanted, ...)` and, only if `written.value != wanted`, slice. `readback2d`: `_filled_bytes(width * height * bytes_per_pixel, ...)`. If `fill` raises, the uninitialised `bytes` is dropped without being read.

- [ ] **Step 4:** Run `run_tests.bat` (whole suite) — PASS; `run_tests.bat test_map` — PASS.

- [ ] **Step 5: Commit** `git commit -m "Copy once in Python uploads and readbacks"`.

### Task 5: numpy helpers

**Files:**
- Modify: `python/compushady/formats.py` (`numpy_layout`), `python/compushady/__init__.py` (`Buffer.numpy/upload_numpy/readback_numpy`, `to_numpy`/`from_numpy` on the three texture classes via a shared mixin or module functions)
- Test: `test/test_numpy.py` (new; `numpy = pytest-free`: `try: import numpy` / `raise unittest.SkipTest`)

**Interfaces:**
- Consumes: `Buffer.map()`, `Texture.plane_layout(mip, plane)` (see `_rows` in `__init__.py` for its fields), `Resource.copy_to` keyword names for mip and slice (read `copy_to` at `__init__.py:276` and use its real names).
- Produces: `formats.numpy_layout(format) -> (dtype_str, channels)` raising `ValueError` for compressed, planar and unknown formats; the five methods of spec §5.

- [ ] **Step 1: Tests** `test/test_numpy.py`: `numpy()` shares memory with `map()` (write through one, read through the other; `numpy.shares_memory`); `readback_numpy` owns its memory; `upload_numpy` of a non-contiguous array (`a[::2]`); `to_numpy`/`from_numpy` round trip for `R8G8B8A8_UNORM` (uint8, (h, w, 4)), `R16G16B16A16_FLOAT` (float16), `R32_FLOAT` ((h, w) accepted and (h, w, 1) returned), `R32G32B32A32_UINT`, with width 5 (row padding on D3D12); mip 1 of a 2-mip texture and slice 1 of a 2-slice texture; `Texture1D` and `Texture3D` shapes; `ValueError` for `BC1_UNORM` and for a wrong shape or dtype in `from_numpy`.

- [ ] **Step 2: `numpy_layout`** in `formats.py`: a dict from format constant to `(dtype, channels)` built from the constants the file defines (only those that exist: guard with `globals().get`). Rules from spec §5.

- [ ] **Step 3: Buffer helpers.**

```python
    def numpy(self, dtype="uint8", shape=None, offset=0):
        numpy = _numpy()
        dtype = numpy.dtype(dtype)
        view = self.map()
        count = -1 if shape is None else int(numpy.prod(shape))
        if shape is None:
            count = (view.nbytes - offset) // dtype.itemsize
        array = numpy.frombuffer(view, dtype=dtype, count=count, offset=offset)
        return array if shape is None else array.reshape(shape)

    def upload_numpy(self, array, offset=0):
        self.upload(_numpy().ascontiguousarray(array), offset)

    def readback_numpy(self, dtype="uint8", shape=None, offset=0):
        numpy = _numpy()
        dtype = numpy.dtype(dtype)
        count = (self.size - offset) // dtype.itemsize if shape is None else int(numpy.prod(shape))
        out = numpy.empty(count, dtype=dtype)
        self.readback(out, offset)
        return out if shape is None else out.reshape(shape)
```

with `_numpy()` importing numpy or raising `ImportError("this method needs numpy (pip install numpy)")`. `upload` of a multi-dimensional contiguous array already works (`_readable` casts to bytes).

- [ ] **Step 4: Texture helpers.** One pair of module functions `_texture_to_numpy(texture, mip, slice, plane)` / `_texture_from_numpy(texture, array, mip, slice, plane)` used by the three classes. `to_numpy`: `numpy_layout(texture.format)`; `layout = texture.plane_layout(mip, plane)`; a `Buffer(layout size, HEAP_READBACK, device=texture.device)`; `texture.copy_to(buffer, <src mip/slice kwargs>)`; `buffer.readback2d(texture=texture, mip=mip, plane=plane)` for 1D/2D; for 3D read each depth slice at its offset (use the layout's slice pitch; check `plane_layout`'s fields) ; `numpy.frombuffer(...).reshape(shape)` then `.copy()` is not needed (bytes-backed arrays are read-only: return a writable array with `numpy.array(..., copy=True)` only if tests need writability; otherwise document read-only). `from_numpy` is the reverse with `upload2d(texture=texture, mip=mip, plane=plane)` and `copy_to(texture, <dst kwargs>)`; validates dtype and shape first (`ValueError` naming expected and given).

- [ ] **Step 5:** Run `run_tests.bat test_numpy` and the whole suite — PASS on d3d12 and vulkan.

- [ ] **Step 6: Docs.** Add a "Mapped buffers and numpy" section where the Python API is documented (find with `grep -rn "readback2d" README.md crates/compushady/README.md js/README.md docs`), and a line for `Resource::map` in the crate README's buffer section.

- [ ] **Step 7: Commit** `git commit -m "Add numpy helpers to buffers and textures"`.

### Task 6: Other platforms

- [ ] Run `cargo test -p compushady --test map` and the Python `test_map`/`test_numpy` on the Mac (Metal) and the Linux box (Vulkan) listed in the test-machines note. Fix what differs; record results in this file under "Results".

## Results

2026-12-10, commits fab2de3 to 5f653c0:

- Windows (RTX 3070): `tests/map.rs` passes on D3D12 and Vulkan, wgpu refuses as specified. Python `test_map` and `test_numpy` pass on D3D12, Vulkan and wgpu (map cases skipped on wgpu); the whole Python suite passes on D3D12 and Vulkan (253 tests). `test_map` also passes on Python 3.6, 3.7 and 3.8.
- Mac (M2 Pro): `tests/map.rs` and the Python tests pass on Metal and MoltenVK.
- Linux (RX 6650 XT, RADV): `tests/map.rs` and `test_map` pass; `test_numpy` is skipped there (numpy is not installed on that machine).
- Found on the way: a zero-length `readback` at the end of a buffer panicked on wgpu; the core now answers it without calling the backend (61a09cb).
- Texture `to_numpy`/`from_numpy` copy a 3D mip whole (its depth slices follow each other in the staging buffer), not slice by slice as the plan first said: buffer-texture copies always cover the whole mip.
