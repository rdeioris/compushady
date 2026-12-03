# 64-bit atomics

Status: approved by the user 2026-12-02. Written from the plan's open questions as amended by its review (`docs/superpowers/plans/2026-12-02-int64-atomics.review.md`). The plan's Task 1 research findings (`.superpowers/sdd/2026-12-02-int64-atomics/task-1-report.md` in the `compushady-atomics64` worktree) are folded in. The user ruled on §4.4 (byte-address buffers) on 2026-12-02. Plan: `docs/superpowers/plans/2026-12-02-int64-atomics.md`. What the implementation changed is in §9, Errata (2026-12-03).

## 1. Problem

compushady shaders can use 32-bit atomics only. There is no capability for 64-bit atomics, no device feature enables them, and nothing checks for them:
- **D3D12** compiles an HLSL shader with `InterlockedMin` on `RWStructuredBuffer<uint64_t>` at `cs_6_6`. Whether it runs depends on device options compushady never queries.
- **Vulkan** never enables `shaderBufferInt64Atomics` or `shaderSharedInt64Atomics`. Such a module is invalid on every device: the validation layer reports `VUID-RuntimeSpirv-None-06278` and `VUID-VkShaderModuleCreateInfo-pCode-08740`.
- **Metal:** the SPIRV-Cross that compushady builds throws "MSL currently does not support 64-bit atomics." for any such shader, and compushady reports it as a generic shader error.
- **wgpu** never requests its 64-bit atomic features.

The common need is one atomic over a value wider than 32 bits. A renderer that resolves the nearest of many samples per pixel packs `(depth << 32 | index)` and takes the atomic min. Without 64-bit atomics that takes two passes: a 32-bit depth min, then a pass that picks the sample at that depth. Measured on a ray tracing tick of 128 cameras at 256×256 (RTX 3070, D3D12), the second pass costs 0.78 of 3.0 ms of GPU time. Visibility buffers, software rasterizers and order-independent transparency need the same.

## 2. Goal

- Every 64-bit integer atomic operation in shaders: add, and, or, xor, exchange, compare-exchange (strong and weak), min and max, signed and unsigned.
  - In structured buffers and WGSL storage arrays, everywhere the capability is reported.
  - In byte-address buffers, on D3D12 only (§4.4).
  - In group-shared memory, where the device allows it.
- Two capabilities that say exactly what a device can run.
- A shader that needs more than the device has is refused with `Error::Unsupported` naming what is missing. It is never silently compiled into something that fails later or runs wrong.
- Available on D3D12, Vulkan, and wgpu over D3D12 (with DXC configured) or Vulkan.
- Each front end exposes the two capabilities the way it exposes timestamps today (§6).

Out of scope, and refused (§4.3):
- 64-bit atomics on images and typed buffers;
- 64-bit float atomics;
- Metal (§5.4).

GLSL with 64-bit types fails earlier, at parse (§4.3).

## 3. API

```rust
pub struct Capabilities {
    // ...
    /// Atomic operations on 64-bit integers in storage buffers. Byte-address buffers only on
    /// D3D12 (DXC can't compile them correctly to SPIR-V). D3D12: shader model 6.6,
    /// Int64ShaderOps and 64-bit atomics on descriptor-heap resources. Vulkan: shaderInt64 and
    /// shaderBufferInt64Atomics. wgpu: SHADER_INT64_ATOMIC_ALL_OPS. Never on Metal or MoltenVK.
    pub int64_atomics: bool,
    /// `int64_atomics`, and on group-shared memory too.
    pub int64_atomics_shared: bool,
}
```

The capabilities are split by where the memory is, not by which operation runs. That is the line D3D12 and Vulkan draw:
- D3D12: `AtomicInt64OnGroupSharedSupported`;
- Vulkan: `shaderBufferInt64Atomics` and `shaderSharedInt64Atomics`.

A min/max-only capability was considered and rejected:
- it would have served Apple GPUs, but compushady's translation to Metal can't express any 64-bit atomic (§5.4);
- naga's min/max-only level allows only atomics without a result, and DXC's SPIR-V always has one.

No compile option is added. The application asks for the shader model 64-bit atomics need:
- in HLSL, `cs_6_6` and the other 6.6 profiles. DXC refuses 64-bit atomics in DXIL below 6.6, but not in SPIR-V;
- in WGSL, `atomic<u64>` / `atomic<i64>`. compushady compiles such modules with 6.6 profiles for D3D12 by itself (§5.1).

## 4. Semantics

### 4.1 Where checks run

- **`Device::pipeline_blob`**, the single point every pipeline's code goes through, checks SPIR-V and DXIL blobs against the capabilities: compute, graphics, mesh and ray tracing, from source or precompiled.
- **On Metal,** the check runs before the SPIR-V is translated to MSL. That includes the ray tracing path, which doesn't go through `pipeline_blob`.
- **HLSL compiled to SPIR-V** gets one source-level check (§4.4).
- **MSL** given directly is not checked, as for 16-bit types.

### 4.2 What a blob needs

**SPIR-V:**
- A module without the `Int64Atomics` capability (12) needs nothing.
- Otherwise every atomic instruction is examined: opcodes 227–242, `OpAtomicLoad` to `OpAtomicXor`, with 231 (`OpAtomicCompareExchangeWeak`) treated like a compare-exchange.
- An atomic whose operand is a 64-bit integer is classified by the storage class of its pointer, read from the pointer's `OpTypePointer`. To find that type, the scan records the result type of every pointer producer:
  - `OpFunctionParameter` 55;
  - `OpVariable` 59;
  - `OpImageTexelPointer` 60;
  - `OpAccessChain` 65, `OpInBoundsAccessChain` 66, `OpPtrAccessChain` 67, `OpInBoundsPtrAccessChain` 70;
  - `OpCopyObject` 83;
  - `OpBitcast` 124.
- **The classes:**
  - `StorageBuffer`, `Uniform` and `PhysicalStorageBuffer` need `int64_atomics`. DXC's default environment emits storage buffers as `Uniform` with `BufferBlock`; `vulkan1.2` emits `StorageBuffer`;
  - `Workgroup` needs `int64_atomics_shared`;
  - `Image` is refused (§4.3);
  - a pointer whose type can't be found needs `int64_atomics_shared`, the stricter capability.
- The scan is bounded by the blob's length, and a malformed blob is never a crash.

**DXIL** (D3D12 only), from the shader's feature flags:
- 64-bit integer operations (`INT64_OPS`) need the device's `Int64ShaderOps`;
- group-shared 64-bit atomics need `int64_atomics_shared`;
- descriptor-heap 64-bit atomics need `int64_atomics`;
- typed-resource 64-bit atomics are refused (§4.3).

DXIL has no flag for 64-bit atomics on plain buffers: structured, byte-address, raygen (`lib_6_6`) and mesh (`ms_6_6`) containers all carry only `INT64_OPS`. So a device that had `Int64ShaderOps` but not 64-bit atomics on descriptor-heap resources would report no `int64_atomics`, yet compushady couldn't tell its buffer atomics apart from other 64-bit code. Such a pipeline would fail at creation with the driver's error. No device available for testing is in that case; the documentation says it can happen.

### 4.3 Refusals

These are `Error::Unsupported`, with messages of the form "64-bit atomic `<op>` on `<memory>` needs `Capabilities::<name>`, which `<device>` lacks", or naming the unsupported feature:
- a 64-bit atomic on a device without the capability its memory needs;
- 64-bit atomics on images (HLSL `[[vk::image_format("r64ui")]] RWTexture2D<uint64_t>` gives one) and typed resources;
- 64-bit float atomics: `OpAtomicFAddEXT` 6035 and `OpAtomicFMinEXT`/`OpAtomicFMaxEXT` 5614/5615, found through the capabilities `AtomicFloat64AddEXT` 6034 and `AtomicFloat64MinMaxEXT` 5613;
- on Metal, any 64-bit atomic;
- HLSL byte-address 64-bit min/max compiled to SPIR-V (§4.4).

naga's GLSL front end rejects `uint64_t` while parsing. GLSL with 64-bit types therefore fails with `Error::Shader` before any check, and needs no rule of its own.

### 4.4 Byte-address buffers: a DXC hazard

DXC compiles `RWByteAddressBuffer::InterlockedMin64` and `InterlockedMax64` to SPIR-V **wrongly and silently**:
- the 64-bit value is narrowed to 32 bits (`OpUConvert`), and the atomic becomes a 32-bit `OpAtomicUMin`/`OpAtomicUMax` on the buffer's 32-bit words;
- the module declares no `Int64Atomics`, so nothing in the SPIR-V shows it was meant as a 64-bit atomic.

On Vulkan and wgpu such a shader runs and gives wrong answers. The other byte-address 64-bit atomics (`InterlockedAdd64`, `Or64`, `Exchange64`, `CompareStore64`) fail to compile to SPIR-V with DXC's "method unimplemented". DXIL is correct for all of them.

**Ruled by the user, 2026-12-02: refuse.** When compushady compiles HLSL to SPIR-V, it refuses source whose preprocessed text calls `InterlockedMin64` or `InterlockedMax64`, with `Error::Unsupported` saying that byte-address 64-bit atomics work only on D3D12, and pointing at `RWStructuredBuffer<uint64_t>`.
- The preprocessed text includes includes and expanded macros.
- These method names exist only on byte-address buffers, so the check has no false positives.
- It costs a preprocessor pass only when the source or one of its includes contains `Interlocked`.

Documenting the hazard without refusing was rejected: it would leave a silent wrong-answer path open, against §2.

## 5. Backends

### 5.1 D3D12

- `int64_atomics` = shader model 6.6 && `OPTIONS1.Int64ShaderOps` && `OPTIONS11.AtomicInt64OnDescriptorHeapResourceSupported`. compushady binds every UAV through descriptor tables, which is why wgpu-hal also requires the descriptor-heap option for buffer atomics. The debug layer with GPU-based validation reported nothing for 64-bit atomics through a descriptor table on the RTX 3070. A device without the option wasn't available to test the negative case.
- `int64_atomics_shared` = `int64_atomics` && `OPTIONS9.AtomicInt64OnGroupSharedSupported`.
- **Measured:** the RTX 3070 and WARP both report shader model 6.8, with every option true.
- **WGSL** modules that use 64-bit atomics are compiled with the 6.6 profile of their stage. naga's HLSL is the same at 6.0 and 6.6, but DXC refuses 64-bit atomics below 6.6. naga's shader model option is raised to 6.6 as well.

### 5.2 Vulkan

- `VkPhysicalDeviceShaderAtomicInt64Features` is queried on Vulkan 1.2, or with `VK_KHR_shader_atomic_int64` before it. When either capability is available, it is chained at device creation with exactly the supported bits, adding the extension before 1.2. `shaderInt64` is already enabled with every base feature.
- `int64_atomics` = `shaderInt64 && shaderBufferInt64Atomics`; `int64_atomics_shared` also needs `shaderSharedInt64Atomics`.
- **Measured:** the RTX 3070, the Radeon RX 6650 XT (RADV) and llvmpipe report both. MoltenVK reports neither.
- **Portability (MoltenVK) devices report false regardless,** since MoltenVK translates to Metal through SPIRV-Cross too.

### 5.3 wgpu

- `SHADER_INT64_ATOMIC_ALL_OPS` is requested when the adapter has it. **Both capabilities equal it:** wgpu-hal sets it only on devices that also have group-shared 64-bit atomics, on Vulkan and D3D12 alike.
- **wgpu over D3D12** compiles with FXC unless DXC is configured (`COMPUSHADY_DXC_PATH`, `COMPUSHADY_LIB_DIR` or `WGPU_DX12_COMPILER`). With FXC it reports neither `SHADER_INT64` nor 64-bit atomics, so both capabilities are false.
- **wgpu over Metal** has only `SHADER_INT64_ATOMIC_MIN_MAX`, so both are false.
- **Browsers:** both false.

### 5.4 Metal

Both capabilities are false. compushady translates shaders to MSL through SPIRV-Cross, which rejects every 64-bit atomic (confirmed on Windows and on the Mac). Apple GPUs from the Apple 8 and 9 families do have 64-bit min and max on device memory. Supporting them would need a different translation, such as naga's MSL writer for WGSL, and is left for later. A shader with 64-bit atomics is refused with the message of §4.3, instead of SPIRV-Cross's exception.

## 6. Front ends

compushady exposes capabilities one by one, after the timestamps precedent: `compushady_device_has_timestamps` in C, `has_timestamps` in Python, `hasTimestamps` in JS. There is no general capability query, and this work doesn't add one. Following the precedent:
- **C:** `uint32_t compushady_device_has_int64_atomics(const CompushadyDevice*)` and `compushady_device_has_int64_atomics_shared`, each returning 1 or 0 (0 for a NULL device).
- **Python:** the `_native.Device` properties `has_int64_atomics` and `has_int64_atomics_shared`, reachable as the existing tests reach `has_timestamps`.
- **JS:** the getters `hasInt64Atomics` and `hasInt64AtomicsShared`, always `false` in browsers, with their typings.

## 7. Testing

On D3D12, Vulkan and wgpu, each test skips without the capability it needs (`println!("skipped: …")`). D3D12 and Vulkan also run with validation on, and the Vulkan runs must be free of the two VUIDs of §1.

1. **Min over many threads:** 16 slots of a `RWStructuredBuffer<uint64_t>` start at `u64::MAX`, and 1,024 threads each min `((hash(i) & 0xffff) << 32) | i` into slot `i % 16`. Every slot ends at the minimum the CPU computes. The values differ in the high word, so a 32-bit atomic fails this test.
2. **Max,** the same way, with the slots starting at 0.
3. **Add carries into the high word:** one slot starts at 0, and 4,096 threads each add `0x1_0000_0000 / 4096 + 1`. It ends at `0x1_0000_1000`.
4. **Compare-exchange crosses 2^32:** one slot starts at `0xFFFF_FF00`, and 1,024 threads each add 1 in a compare-exchange loop. It ends at `0x1_0000_0300`.
5. **Byte-address buffers, on D3D12 only:** `InterlockedMin64` at 8-byte offsets, checked as in test 1.
   - On Vulkan and wgpu the test must never run: it could pass by accident on values whose high words are equal.
   - A unit test checks §4.4's refusal, including through a macro and an include.
6. **Group-shared (`int64_atomics_shared`):** 64 groups of 64 threads min into a group-shared array of 4, with barriers around the atomics, and one thread writes it out. It matches the CPU.
7. **WGSL:** `atomicMin` and `atomicAdd` on `array<atomic<u64>>`, checked as in tests 1 and 3, on D3D12, Vulkan and wgpu.
8. **Unit tests of the check,** with blobs compiled by DXC at test time:
   - storage-buffer classification in both DXC forms (`Uniform`+`BufferBlock`, `StorageBuffer`);
   - group-shared, scalar and array;
   - no atomics, and 32-bit atomics, need nothing;
   - DXC's `Image` blob and hand-built float-atomic modules are refused;
   - malformed blobs;
   - messages under forced capabilities;
   - the Metal pre-check's message;
   - the DXIL flags of each blob kind (structured, byte-address, group-shared, heap, typed, `lib_6_6`, `ms_6_6`).
9. **Front ends:**
   - C: both functions match Rust;
   - Python: tests 1 and 3, skipping on the property;
   - JS: both getters present and `false`.

The wgpu-over-D3D12 leg of the gate sets `COMPUSHADY_DXC_PATH`; otherwise every test skips there.

## 8. Compatibility and scope

- **Nothing that ran correctly before changes.** Shaders without 64-bit atomics never reach a refusal, except for the cases of §9.1 and §9.2, which ran wrong or failed before.
- **What is new:**
  - clear refusals for shaders that already couldn't run: Vulkan without the features, Metal, D3D12 devices without the options;
  - a refusal for one that ran wrong (§4.4).
- **Rust source break:** the two `Capabilities` fields, for full struct literals.
- **The C API grows** by two functions.
- **The open points of the draft are settled by the plan's Task 1** (2026-12-02):
  - DXC's output, including the byte-address hazard of §4.4;
  - every test machine's options and features;
  - the D3D12 descriptor-heap rule (consistent with the debug layer; not testable in the negative);
  - wgpu's `ALL_OPS`, which covers group-shared memory;
  - naga's SPIR-V front end, which accepts DXC's output with `ALL_OPS`;
  - naga's GLSL front end, which rejects 64-bit types at parse.

  Later departures are in §9.

## 9. Errata

Departures found while implementing the plan (Tasks 2–6, 2026-12-02 to 2026-12-03). Where they differ from the sections above, these win.

### 9.1 wgpu over D3D12 refuses wide 64-bit literals, atomics or not (ruled by the user, 2026-12-03)

- **The hazard:** naga 30's HLSL writer prints `Literal::U64` as `<v>uL` and `Literal::I64` as `<v>L`. DXC (1.9.2609, at every `-HV`) reads both suffixes as **32-bit**: `4294967296uL` becomes 0 and `18446744073709551615uL` becomes `0xFFFFFFFF`. `ull` and `ll` are 64-bit. naga folds some constant expressions and leaves others to run time (`0x100000000lu / 4096lu` stays `naga_div(4294967296uL, 4096uL)`), so the truncation is silent and shows up in results. It concerns any 64-bit literal beyond 32 bits, not only atomics.
- **compushady's own HLSL (WGSL and GLSL to D3D12):** `naga_compile::to_hlsl` rewrites integer tokens `<digits>uL` to `ull` and `<digits>L` to `ll` (`wide_literals`). Float literals are untouched. This also fixes plain 64-bit WGSL on the d3d12 backend.
- **wgpu over D3D12:** wgpu-hal writes its own HLSL, which compushady can't post-process. So at compute and rasterizer creation, when the adapter's backend is DX12, any naga module with a `U64` literal above `u32::MAX` or an `I64` literal outside `i32` is refused with `Error::Unsupported` ("the 64-bit literal N on wgpu over DX12 (wgpu's HLSL would truncate it to 32 bits); use the d3d12 backend, or compute the value at run time"). Smaller literals are printed correctly and pass.
- **Ruling:** keep this refusal as implemented, atomics or not. It replaces the plan's "shaders without 64-bit atomics never reach a refusal" (Global Constraints, Compatibility). §8's "nothing that ran correctly before changes" still holds: such shaders already ran wrong. Remove the refusal once naga writes `ull`/`ll` upstream; an issue for naga is drafted and posted only on the user's say-so.
- **Tests:** `groupshared_min` (its `0xFFFFFFFFFFFFFFFF` initializer, through DXC's SPIR-V, naga and wgpu-hal's HLSL) and `wgsl_min_and_add` print `skipped: <message>` on wgpu over DX12 when refused this way. min, max, add and compare-exchange run there and pass.

### 9.2 D3D12: `int64_ops` and 64-bit integer shaders

- §4.2's DXIL rule "`INT64_OPS` needs `Int64ShaderOps`" applies to **every** DXIL blob that uses 64-bit integers, not only to atomics: DXIL can't tell buffer atomics apart from other 64-bit code. A D3D12 device without `Int64ShaderOps` refuses such shaders with `Error::Unsupported` ("64-bit integer operations (D3D_SHADER_REQUIRES_INT64_OPS) need Int64ShaderOps, which … lacks"). They would have failed at pipeline creation anyway.
- `DeviceImpl::int64_ops()` (default `false`) carries the device's `Int64ShaderOps` to `check_features`, as a `bool`. D3D12 reads it from `D3D12_FEATURE_DATA_D3D12_OPTIONS1` (the plan's Task 3 Step 0; Task 2 left it `false`, which refused every 64-bit integer shader on D3D12 until then). A failed `CheckFeatureSupport` counts as false, for `OPTIONS1`, `OPTIONS9` and `OPTIONS11` alike.
- **Vulkan doesn't implement `int64_ops()`.** It is read only for DXIL blobs, so a Vulkan override would be dead code. The other backends keep the default.
- `tests/atomics64.rs` gains `int64_arithmetic_without_atomics` (plain `uint64_t` arithmetic at `cs_6_0`, on D3D12 and Vulkan), so the gate catches a regression of the above.
- The DXIL rules exist only in builds with `cfg(all(windows, feature = "d3d12"))`.

### 9.3 The SPIR-V scan, in detail

The cases §4.2 doesn't spell out:
- A pointer of a storage class other than those listed counts as unknown: it needs `int64_atomics_shared`.
- An `OpAtomicStore` whose pointer can't be resolved counts as 64-bit.
- The 64-bit float capabilities (6034, 5613) are refused even without `Int64Atomics`.
- Big-endian modules are byte-swapped and scanned; a blob without the SPIR-V magic needs nothing.
- The scan doesn't stop at the first group-shared atomic, so an `Image` atomic anywhere is still refused. It reports the first group-shared (or unknown) atomic if any, else the first buffer one.
- The width comes from the pointer's pointee type, else from the atomic's result type.
- The need carries the operation and the memory (`Int64Atomic { op, memory }`), so the message names "a storage buffer", "group-shared memory" or "memory of an unknown storage class". For example: "64-bit atomic OpAtomicUMin on group-shared memory needs Capabilities::int64_atomics_shared, which NVIDIA GeForce RTX 3070 lacks". On Metal the device is named "Metal".

### 9.4 The byte-address refusal (§4.4), wider and narrower

- **Wider:** it also covers HLSL compiled to MSL and GLSL (both go through DXC's SPIR-V) and the Metal ray tracing emulation's HLSL, where the 32-bit miscompile would reach too and the Metal scan couldn't see it. It also triggers when a `CompileOptions` define mentions `Interlocked`, since a `-D ATOMIC=InterlockedMin64` is neither the source nor an include.
- **Narrower:** reflection (`reflect_hlsl`, `reflect_hlsl_with`, `Shader::reflect`) is exempt, so named bindings keep working for a D3D12 shader that uses `InterlockedMin64`. The low-level `shaders::dxc::compile*` functions are not checked.
- The preprocessor pass runs after the normal compile succeeded, only when the source, an include DXC loaded, or a define contains `Interlocked`. That includes every HLSL with 32-bit `Interlocked*` calls compiled to SPIR-V, MSL or GLSL: one extra DXC preprocess each.
- The message: "byte-address 64-bit atomics (InterlockedMin64) work only on D3D12: DXC compiles them to SPIR-V as 32-bit atomics. Use RWStructuredBuffer<uint64_t> with InterlockedMin/InterlockedMax".

### 9.5 WGSL on D3D12

Only modules that use 64-bit atomics (any `atomic` type of width 8) get naga's shader model 6.6 and the 6.6 profiles (`cs_6_6`, `vs_6_6`, `ps_6_6`). Every other module stays at 6.0, as before. WGSL group-shared 64-bit atomics on the d3d12 backend are covered by a unit test of the profile only; the WGSL integration test uses storage buffers.

### 9.6 wgpu

- The wgpu backend already requested `SHADER_INT64`; only `SHADER_INT64_ATOMIC_ALL_OPS` was added.
- **The capabilities come from the adapter** (`adapter.features()`), as `shader_16bit` and `timestamps` do. When DXC is unusable at device creation, compushady opens the adapter's FXC twin instead, which lacks `ALL_OPS`, while the capabilities still say true. A 64-bit atomic shader then fails with wgpu's validation error, not silently. This is shared with the other capabilities and predates this work.

### 9.7 Vulkan

- The feature struct is queried only on non-portability devices with `shaderInt64`.
- The pre-1.2 path (`VK_KHR_shader_atomic_int64` on a 1.0 or 1.1 device) is not exercised: every test device is 1.2 or later.

### 9.8 Tests

- `groupshared_min` has thread 0 of **every** group write its group's four slots (256 values checked against the CPU), not only group 0's. It is stricter and uses plain stores.
- `compare_exchange_crosses_2_32` bounds its loop at 4,096 iterations, so a broken atomic gives a wrong sum instead of a hang.
- No negative integration test on any backend: every D3D12 and Vulkan device available has every option and feature. The refusals are covered by the unit tests with forced capabilities, and the skips on Metal, MoltenVK and wgpu over Metal.
- The Python test's `setUp` skips without `has_int64_atomics`. The properties live on `_native.Device`, which `compushady.get_current_device()` returns; `__init__.py` didn't change.
- The JS test asserts both getters are strictly `false`, so a missing getter (`undefined`) fails.
