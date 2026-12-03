# Formats, views and samplers

Status: approved by the user 2026-11-28. This is step 3 of the work that lets a full renderer (Sandtable) run on compushady. It builds on step 1, command lists (`2026-11-28-command-lists-design.md`), and step 2, render passes (`2026-11-28-render-passes-design.md`).

## 1. Problem

Formats, views and samplers in compushady today cover what compute samples need:

- **Formats** are DXGI numbers with a `pixel_size()`. Every copy, upload and pitch calculation assumes one texel is N bytes. There are no block-compressed, packed-float, depth-stencil or planar formats. The only depth format is `D32_FLOAT`.
- **Views:** a texture can be viewed one mip at a time (`mip_view`), and nothing else. There is no view of one slice, a range of slices or a range of mips, no view in another format, and no view of one plane.
- **Samplers** have address modes and min/mag filters. The mip filter is fixed to nearest, the LOD is not clamped, and there is no anisotropy, comparison or border colour.
- **Capabilities:** nothing tells a program whether a format can be sampled, filtered, rendered to or written as storage.

Sandtable's wgpu code uses all of these:

- **Formats:** BC7 material textures, streamed by mip; `Rgb9e5Ufloat` and `Rg11b10Ufloat` HDR buffers; NV12 for video encoding.
- **Views:**
  - per-layer views of 2D arrays (×13): shadow cascades and GI probe layers as render targets, and translucency layers;
  - per-mip views (HZB, GI proxies);
  - one sRGB reinterpretation.
- **Samplers:**
  - trilinear filtering;
  - anisotropy 8 on materials;
  - one comparison sampler (`LessEqual`, for shadows).

Beyond Sandtable, the user chose to cover the full block-compressed families (BC, ETC2/EAC, ASTC), and to add depth-stencil and NV12 now, with plane views.

## 2. Goal

- Add these formats:
  - BC1–BC7;
  - ETC2/EAC;
  - ASTC LDR and HDR, every block size;
  - RGB9E5 and R11G11B10;
  - D24S8 and D32S8;
  - NV12.
- Copies, uploads, readbacks and pitch calculations work in blocks and planes.
- `Device::format_caps(format)` reports what a device can do with each format. Creating a texture in a format the device can't use is an error.
- `Texture::view(&ViewDesc)` covers any mip range, slice range, compatible format and plane. `mip_view` stays as shorthand.
- Samplers gain:
  - a mip filter;
  - anisotropy;
  - comparison;
  - an LOD range;
  - border colours.
- Barrier tracking goes from per mip to per subresource (mip, slice, plane).
- Every front end follows: Rust, C, Python, JS.

Defaults reproduce today's behaviour exactly (§9).

## 3. Formats

### 3.1 New format constants

`Format` stays a `u32` newtype. Formats that exist in DXGI keep their DXGI numbers, so existing values and the Python `compushady.formats` constants stay valid. Formats DXGI lacks get compushady-only numbers in reserved ranges.

| Constant | Value | Block | Bytes per block | Planes |
|---|---|---|---|---|
| `D32_FLOAT_S8X24_UINT` | 20 | 1×1 | 8 | depth, stencil |
| `R11G11B10_FLOAT` | 26 | 1×1 | 4 | — |
| `D24_UNORM_S8_UINT` | 45 | 1×1 | 4 | depth, stencil |
| `R9G9B9E5_SHAREDEXP` | 67 | 1×1 | 4 | — |
| `BC1_UNORM`, `BC1_UNORM_SRGB` | 71, 72 | 4×4 | 8 | — |
| `BC2_UNORM`, `BC2_UNORM_SRGB` | 74, 75 | 4×4 | 16 | — |
| `BC3_UNORM`, `BC3_UNORM_SRGB` | 77, 78 | 4×4 | 16 | — |
| `BC4_UNORM`, `BC4_SNORM` | 80, 81 | 4×4 | 8 | — |
| `BC5_UNORM`, `BC5_SNORM` | 83, 84 | 4×4 | 16 | — |
| `BC6H_UF16`, `BC6H_SF16` | 95, 96 | 4×4 | 16 | — |
| `BC7_UNORM`, `BC7_UNORM_SRGB` | 98, 99 | 4×4 | 16 | — |
| `NV12` | 103 | 1×1 per plane | — | Y (`R8_UNORM`, full size), UV (`R8G8_UNORM`, half width and half height) |
| `ETC2_R8G8B8_UNORM`, `_SRGB` | 0x1000, 0x1001 | 4×4 | 8 | — |
| `ETC2_R8G8B8A1_UNORM`, `_SRGB` | 0x1002, 0x1003 | 4×4 | 8 | — |
| `ETC2_R8G8B8A8_UNORM`, `_SRGB` | 0x1004, 0x1005 | 4×4 | 16 | — |
| `EAC_R11_UNORM`, `EAC_R11_SNORM` | 0x1006, 0x1007 | 4×4 | 8 | — |
| `EAC_R11G11_UNORM`, `EAC_R11G11_SNORM` | 0x1008, 0x1009 | 4×4 | 16 | — |
| `ASTC_{W}X{H}_UNORM`, `_SRGB`, `_HDR` | 0x1100 + 4·i + {0, 1, 2} | W×H | 16 | — |

For ASTC, `i` is the index of the block size in this list:

| i | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| block | 4×4 | 5×4 | 5×5 | 6×5 | 6×6 | 8×5 | 8×6 | 8×8 | 10×5 | 10×6 | 10×8 | 10×10 | 12×10 | 12×12 |

That gives 42 ASTC constants. For example, `ASTC_4X4_UNORM = 0x1100` and `ASTC_12X12_HDR = 0x1136`. `_HDR` is the ASTC HDR profile, which reads as float.

`D16_UNORM` is not added: value 55 has always been `R16_UNORM` in compushady (`format.rs`), and `D32_FLOAT` covers depth-only use.

### 3.2 Format metadata

The `formats!` table gains a block extent and an optional plane list. The `Format` methods become:

```rust
impl Format {
    pub const fn pixel_size(self) -> Option<u32>;      // unchanged for existing formats; None for block and planar formats
    pub const fn block_extent(self) -> (u32, u32);     // (1, 1) for uncompressed; (4, 4) BC/ETC2/EAC; (W, H) ASTC
    pub const fn block_size(self) -> Option<u32>;      // bytes per block (= pixel_size for 1×1); None for planar
    pub const fn planes(self) -> &'static [PlaneInfo]; // empty for single-plane formats
    pub const fn is_compressed(self) -> bool;
    pub const fn is_planar(self) -> bool;               // NV12
    pub fn is_depth(self) -> bool;                      // now also D24S8 and D32S8
    pub const fn has_stencil(self) -> bool;
    pub const fn is_srgb(self) -> bool;
    pub const fn view_family(self) -> u32;              // §4.2
}

pub struct PlaneInfo {
    pub plane: Plane,
    pub format: Format,         // the format the plane reads and copies as
    pub subsampling: (u32, u32),// divisor of the texture size: (1, 1), or (2, 2) for NV12 UV
}
```

The planes:

| Format | Planes |
|---|---|
| D24S8 | `Depth` copies as 4 bytes (24 bits of depth plus 8 unused, as D3D12 and Vulkan lay it out) and reads as float. `Stencil` is `R8_UINT`. |
| D32S8 | `Depth` is `R32_FLOAT` (4 bytes). `Stencil` is `R8_UINT`. |
| NV12 | `Y` is `R8_UNORM` (1, 1). `Uv` is `R8G8_UNORM` (2, 2). |

### 3.3 Texture creation rules

The core checks these before calling the backend. A failure is an `Error::Value`, or `Error::Unsupported` when the device lacks the format:

- A format whose `format_caps` are all `false` gives `Error::Unsupported("format X is not supported by this device")`.
- **BC formats:** mip 0 width and height must be multiples of 4. This is D3D12's rule, applied on every backend so programs stay portable. ETC2/EAC and ASTC textures can be any size; the last block row and column are partial.
- **Compressed formats:** dimension `D2` only; `D3` is rejected. Slices and mips are allowed.
- **NV12:** dimension `D2`, even width and height, `mips == 1`, `slices == 1`.
- **Depth-stencil formats:** dimension `D2`, slices and mips allowed. They can't be bound as storage.

### 3.4 Copies, uploads and readbacks in blocks

- `mip_extent(mip)` stays in texels. `mip_row_pitch(mip)` and `mip_size(mip)` become block-aware: one row is one row of blocks, and the row pitch is `ceil(width / bw) · block_size`, rounded up to the backend's row alignment. For planar formats they describe plane 0, and planes have their own call:

```rust
impl Texture {
    pub fn plane_layout(&self, mip: u32, plane: Plane) -> Result<SubresourceLayout>;
}
pub struct SubresourceLayout {
    pub width: u32, pub height: u32,          // texels of this mip and plane
    pub blocks_wide: u32, pub blocks_high: u32,
    pub block_size: u32,
    pub row_pitch: u32,                        // bytes, backend-aligned
    pub size: u64,                             // bytes of one slice
}
```

- `CopyRegion` gains `src_plane: Plane` and `dst_plane: Plane`, both defaulting to `Plane::All`. `Plane::All` is valid only for single-plane formats. A copy touching a multi-plane texture names one plane, and that plane copies as its plane format (§3.2). A depth-stencil copy can't copy both planes at once.
- **Offset and size rules for compressed textures:**
  - `src_x`, `src_y`, `dst_x` and `dst_y` must be multiples of the block extent;
  - `width` and `height` must be multiples of the block extent, unless the region reaches the right or bottom edge of the mip, where a partial block is allowed. A 2×2 BC mip copies as one block.
  - Buffer offsets must be multiples of the block size.
  - A texture-to-texture copy needs formats with the same block extent and block size; this covers D3D12's block-compatible copy rule.
- `upload2d` and `readback2d` keep their signatures and their texel meaning for uncompressed formats. For compressed formats, the caller passes `width` and `height` in blocks and `bytes_per_pixel` as the block size, the same as `plane_layout` reports them. The docs say so, and the Python wrappers compute it from the texture when given one.

## 4. Views

### 4.1 API

```rust
pub struct ViewDesc {
    pub mips: Range<u32>,      // default 0..texture.mips()
    pub slices: Range<u32>,    // default 0..texture.slices()
    pub format: Option<Format>,// None: the texture's format (or the plane's format)
    pub plane: Plane,          // default Plane::All
    pub array: Option<bool>,   // None: array iff slices.len() > 1; Some(true) forces a 2D array view of one slice
}

#[derive(Default)]
pub enum Plane { #[default] All, Depth, Stencil, Y, Uv }

impl Texture {
    pub fn view(&self, desc: &ViewDesc) -> Result<Texture>;
    pub fn mip_view(&self, mip: u32) -> Result<Texture>;  // = view(mips: mip..mip+1, everything else default)
}
impl ViewDesc { pub fn new() -> Self; /* plus with_mips, with_slices, with_format, with_plane, with_array */ }
```

What a view can be used for depends on its shape:

| Use | Requirements on the view |
|---|---|
| Sampled (SRV) | Any mip range and slice range. One plane for multi-plane formats: a depth-stencil texture binds through `Plane::Depth` or `Plane::Stencil`, and binding the whole texture for sampling is an error. |
| Storage (UAV) | One mip. Any slice range. Format and plane must have `storage` in `format_caps`, so compressed and depth-stencil views are excluded. NV12 `Y` and `Uv` views qualify where the device allows it. |
| Color target | One mip and one slice, and the format must be renderable. This is how a pass renders into cascade 2 of a shadow array. |
| Depth target | One mip and one slice, `Plane::All`, and a depth format. |
| Copy source or destination | Not allowed, as today: copy the texture itself, using `src_mip`, `src_slice` and `src_plane`. |

A view of a view is an error: views are taken from textures.

Each backend keeps its view objects inside the view resource, as it does for `mip_view` today:

- D3D12: SRV, UAV, RTV and DSV descriptors with `MostDetailedMip`, `MipLevels`, `FirstArraySlice`, `ArraySize` and `PlaneSlice`;
- Vulkan: a `VkImageView` with the matching `VkImageSubresourceRange`, aspect `DEPTH`, `STENCIL`, `PLANE_0` or `PLANE_1`, and `2D` or `2D_ARRAY`;
- Metal: `newTextureViewWithPixelFormat:textureType:levels:slices:`. A Metal NV12 texture is two textures, so its plane views are those textures (§5.3).

### 4.2 Viewing in another format

A view can change the format only within the texture's view family. The texture must be created with `TextureDesc::mutable_format = true` (new field, default `false`). The families are:

| Family | Members |
|---|---|
| `R8G8B8A8` | `_UNORM`, `_UNORM_SRGB`, `_UINT`, `_SNORM`, `_SINT` |
| `B8G8R8A8` | `_UNORM`, `_UNORM_SRGB` |
| `R32` | `_FLOAT`, `_UINT`, `_SINT` |
| Each compressed `X` with an sRGB twin | `X_UNORM` and `X_UNORM_SRGB` |
| Every other format | itself only |

`Format::view_family()` encodes these families. Backend mapping:

- D3D12 creates the resource with the family's `*_TYPELESS` format.
- Vulkan adds `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT`.
- Metal adds `MTLTextureUsagePixelFormatView`.

`mutable_format` is rejected for depth and planar formats; their plane views don't need it.

## 5. Format capabilities

### 5.1 API

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FormatCaps {
    pub sampled: bool,            // SRV + Load
    pub filterable: bool,         // Linear filtering
    pub storage: bool,            // UAV writes
    pub storage_read_write: bool, // UAV typed loads
    pub render: bool,             // color target
    pub blend: bool,
    pub depth: bool,              // depth target
    pub copy: bool,
}
impl Device { pub fn format_caps(&self, format: Format) -> FormatCaps; }
```

An unknown format gets all fields `false`. For planar formats the caps apply to the plane views. `sampled`, `storage` and `storage_read_write` for NV12 are true only when both plane views support them.

### 5.2 Backends

| Backend | Source of the caps | Device creation |
|---|---|---|
| D3D12 | `CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT)`, `Support1` and `Support2` bits | BC is always available. ETC2/EAC and ASTC report nothing. |
| Vulkan | `vkGetPhysicalDeviceFormatProperties`, optimal-tiling features | Enables `textureCompressionBC`, `textureCompressionETC2`, `textureCompressionASTC_LDR` and `samplerAnisotropy` when the device has them, and ASTC HDR (`textureCompressionASTC_HDR` in 1.3, or `VK_EXT_texture_compression_astc_hdr`). A family that is not enabled reports nothing. |
| Metal | A table from Apple's "pixel format capabilities", keyed by GPU family (`MTLGPUFamilyApple7+`, `Mac2`) | Nothing to enable. BC on Apple silicon macOS; ETC2/EAC and ASTC LDR and HDR on Apple7+. D24S8 is unsupported on Apple silicon. |
| wgpu | `adapter.get_texture_format_features` | Requests `TEXTURE_COMPRESSION_BC`, `_ETC2`, `_ASTC` and `_ASTC_HDR` when the adapter has them. NV12 is reported unsupported. |

Expected support:

| | BC | ETC2/EAC | ASTC LDR | ASTC HDR | D24S8 | NV12 |
|---|---|---|---|---|---|---|
| D3D12 | ✓ | — | — | — | ✓ | ✓ |
| Vulkan, Windows and Linux | ✓ | rarely | rarely | — | NVIDIA and Intel; not AMD | ✓ (`G8_B8R8_2PLANE_420_UNORM`) |
| Vulkan on Mac (MoltenVK) | ✓ | ✓ | ✓ | ✓ | — | ✓ |
| Metal, Apple silicon | ✓ | ✓ | ✓ | ✓ | — | ✓ (two textures, §5.3) |

### 5.3 NV12 per backend

- **D3D12:** a `DXGI_FORMAT_NV12` texture. Plane views use `PlaneSlice` 0 (`R8_UNORM`) and 1 (`R8G8_UNORM`). Storage on the planes depends on the format support reported in §5.2.
- **Vulkan:** `VK_FORMAT_G8_B8R8_2PLANE_420_UNORM` with `MUTABLE_FORMAT` and `EXTENDED_USAGE`. Views use aspect `PLANE_0` (`R8_UNORM`) and `PLANE_1` (`R8G8_UNORM`). Sampling goes through these views, so no `VkSamplerYcbcrConversion` is needed: YUV→RGB conversion is shader code, as in Sandtable today.
- **Metal:** there is no planar `MTLTexture`. The resource holds two textures, `R8Unorm` at w×h and `RG8Unorm` at w/2×h/2, sharing one tracker key per plane. The step-8 interop work will back them with an IOSurface.

## 6. Samplers

```rust
#[derive(Debug, Clone, Copy)]
pub struct SamplerDesc {
    pub address_mode_u: AddressMode,
    pub address_mode_v: AddressMode,
    pub address_mode_w: AddressMode,
    pub filter_min: Filter,
    pub filter_mag: Filter,
    pub filter_mip: Filter,           // default Point (today's fixed behaviour)
    pub anisotropy: u32,              // 0 or 1 = off (default); otherwise 2..=16, clamped to the device maximum
    pub compare: Option<CompareOp>,   // step 2's CompareOp; Some = comparison sampler (SamplerComparisonState)
    pub lod_min: f32,                 // default 0.0
    pub lod_max: f32,                 // default f32::MAX (today: no clamp)
    pub border: BorderColor,          // used by AddressMode::Border
}

pub enum AddressMode { Wrap = 0, Mirror = 1, Clamp = 2, Border = 3 }   // Border is new
pub enum BorderColor { #[default] TransparentBlack, OpaqueBlack, OpaqueWhite }
```

- `Default`, `PartialEq`, `Eq` and `Hash` are implemented by hand, comparing the floats by bits, so `SamplerDesc` keeps the traits it derives today.
- `anisotropy > 1` requires `filter_min`, `filter_mag` and `filter_mip` all `Linear`; otherwise it's an `Error::Sampler`. That makes D3D12's single `ANISOTROPIC` filter and the Vulkan and Metal settings mean the same thing.
- `lod_min <= lod_max` and both non-negative, or `Error::Sampler`.
- There is no LOD bias, because Metal samplers have none.

Backend mapping:

| | D3D12 | Vulkan | Metal |
|---|---|---|---|
| mip filter | `MIP_LINEAR` bit | `mipmapMode` | `mipFilter` |
| anisotropy | `D3D12_FILTER_ANISOTROPIC` (or `COMPARISON_ANISOTROPIC`), `MaxAnisotropy` | `anisotropyEnable`, `maxAnisotropy` (feature enabled at device creation, §5.2) | `maxAnisotropy` |
| compare | `COMPARISON_*` filter, `ComparisonFunc` | `compareEnable`, `compareOp` | `compareFunction`. SPIRV-Cross maps `SampleCmp` to `sample_compare`. |
| LOD range | `MinLOD`, `MaxLOD` | `minLod`, `maxLod` | `lodMinClamp`, `lodMaxClamp` |
| border | `BorderColor` (float4) | `borderColor` (`FLOAT_*`) | `borderColor` (macOS) |

The defaults match what each backend sets today: nearest mip, `MaxLOD = f32::MAX` on D3D12, `LOD_CLAMP_NONE` on Vulkan, `Nearest` on Metal.

## 7. Barriers per subresource

The step 1 tracker keys mipped textures as `Sub::Whole | Sub::Mip(m)`. Step 3 generalises this to `Sub::Whole | Sub::Sub(index)`, where `index = mip + slice·mips + plane·mips·slices`. That is D3D12's subresource index. Vulkan and Metal use it only for bookkeeping.

- The `ListTracker` per-mip entry `Mips(Vec<Option<State>>)` becomes `Subs(Vec<Option<State>>)`, with the same rules: an untouched subresource is "not yet used in this list", and its first use goes to the fixups. Commit merges per subresource.
- A view's use records one `Use` per subresource it covers. A full texture binding, or a copy of the whole texture, is `Sub::Whole`.
- **Barriers emitted:**
  - D3D12: one barrier per subresource index;
  - Vulkan: a `VkImageMemoryBarrier` with the matching mip, layer and aspect range;
  - Metal: a per-resource barrier, since Metal has no finer granularity. Planar NV12 is two textures, so its planes stay independent there.
- Writing slice 2 of a texture array no longer waits on a write to slice 1 in the same list. Test 9 in §8 checks this through `debug_barrier_count`.

## 8. Testing

All tests use `devices()` and `COMPUSHADY_TEST_BACKEND`, as in steps 1 and 2. A test needing a format checks `format_caps` first and skips with a printed reason, so every platform stays green and the skip shows in the log.

1. **Format table (unit, no GPU):** every constant's value, block extent, block size, planes, sRGB flag and view family against a hand-written table, and `name()` round-trips.
2. **Decode of known blocks**, one per family. Upload, sample with `Load` in a compute shader, read back, and compare exactly:
   - BC1: a solid-colour block (`color0 == color1`, indices 0);
   - BC4 and BC5: solid endpoints;
   - BC7: a mode-6 solid block;
   - BC6H: a solid HDR block;
   - ETC2 RGB and EAC R11: a solid block;
   - ASTC: a void-extent block (the format's own solid-colour encoding), for 4×4, 6×6 and 12×12, LDR and HDR.
3. **Round-trip copies** for each supported compressed format: buffer → texture (mip 0 and a 2×2 tail mip) → buffer, bytes identical. Partial copies at block-aligned origins work. Misaligned origins or sizes return `Error::Value`.
4. **Packed formats:** RGB9E5 and R11G11B10 sampled values match reference floats within one ULP of the packed format.
5. **Views:**
   - a pass renders into slice 2 of a 4-slice array, and slices 0, 1 and 3 keep their clear values;
   - a mip-range view (mips 1..3) sampled with `SampleLevel` returns those mips;
   - an `R8G8B8A8_UNORM` texture with `mutable_format` is written through an `_SRGB` view, and the readback is sRGB-encoded;
   - a single-slice view with `array: Some(true)` binds to a `Texture2DArray` shader;
   - a view outside a family, a view without `mutable_format`, and a multi-mip view used as a target are all errors.
6. **Depth-stencil** (D32S8 everywhere, D24S8 where supported): a pass renders depth with stencil `Clear(7)`. Compute then samples `Plane::Depth` (expected depths) and `Plane::Stencil` (7). Binding the whole texture for sampling is an error. Per-plane copies to a buffer have the expected sizes (4 and 1 bytes per texel).
7. **NV12:**
   - a compute shader writes the Y and UV planes through storage views, where caps allow;
   - per-plane readback matches;
   - per-plane upload followed by sampling matches;
   - odd sizes and mips > 1 are errors.
8. **Samplers:**
   - `filter_mip: Linear` between a mip filled with 0 and one filled with 1 at LOD 0.5 gives 0.5 (within filter precision);
   - `lod_max: 0` keeps mip 0 at any LOD;
   - an anisotropy-16 sampler can be created on every device (clamped);
   - anisotropy without linear filters is an error;
   - a `LessEqual` comparison sampler through `SampleCmpLevelZero` gives 1 or 0 on either side of a reference depth;
   - `AddressMode::Border` with `OpaqueWhite` gives 1 outside [0, 1].
9. **Tracker:** unit tests for `Sub::Sub` (the same five rules as the step 1 mip tests, using slices and planes), plus a command-list test that two passes writing different slices record no barrier between them (`debug_barrier_count`).
10. **Front ends:** Python mirrors tests 2 (BC7 and ASTC), 5 (slice view), 6 and 8 (comparison sampler), and the C and JS suites cover `format_caps`, `view` and the new sampler fields. All of these run on Windows (D3D12, Vulkan), Linux (Vulkan) and Mac (Metal, Vulkan through MoltenVK). wgpu runs the subset its caps allow.

## 9. Compatibility

- **Format values:** every existing value and its `pixel_size()` are unchanged. `pixel_size()` returns `None` for the new block and planar formats; existing callers only pass formats that already existed. `is_depth()` now also returns true for the two depth-stencil formats.
- **Unchanged:** `mip_view`, `mip_row_pitch`, `mip_size` and `mip_extent` behave as before for existing formats.
- **`SamplerDesc::default()`** gives today's sampler: nearest mip, no clamp, anisotropy off, no comparison. Code that builds a `SamplerDesc` with a struct literal and no `..Default::default()` needs the new fields: that is the one source break in Rust.
- **`TextureDesc`** gains `mutable_format` (default `false`). Its constructors (`d1`, `d2`, `d3`) set it, so only struct literals change.
- **`CopyRegion`** gains `src_plane` and `dst_plane`, defaulting to `Plane::All`, so all-zero regions still mean "the whole resource".
- **C API:** step 1 already renamed everything, so the new structs are extended in place: `CompushadySamplerDesc`, `CompushadyTextureDesc`, `CompushadyCopyRegion`. New functions are `compushady_texture_view`, `compushady_device_format_caps` and `compushady_texture_plane_layout`.
- **Python and JS:** new keyword arguments with today's defaults; new constants in `compushady.formats`.
- **Tracker:** `Sub::Mip` becomes `Sub::Sub`. It is crate-private, so this is internal only.

## 10. Out of scope

- Cube and cube-array views.
- MSAA.
- Stencil test state and stencil ops: step 3 only clears or keeps stencil, through `DepthTarget::stencil` (§10.1).
- Views of single 3D depth slices.
- `VkSamplerYcbcrConversion`.
- Planar formats other than NV12 (P010 and others).
- Sparse (tiled) compressed textures: the `sparse` flag is rejected with compressed formats until a later step checks tile shapes per format.
- Swapchain formats (step 7).

### 10.1 Render pass addition

`DepthTarget` from step 2 gains `stencil: Load<u8>`, defaulting to `DontCare`. Stencil is always stored. `Clear(v)` clears the stencil plane, and `Load` keeps it. With a depth-only format, any value other than `DontCare` is an error. The pipeline's `dsv_format` can be `D24_UNORM_S8_UINT` or `D32_FLOAT_S8X24_UINT`. The stencil test stays disabled.

## Addendum: limits (2026-12-01)

A renderer needs sizes and counts that `Capabilities` (booleans) and `FormatCaps` do not give. `Device::limits() -> Limits` returns them in one `Copy` struct. Every field is non-zero, and the values never change for a device.

| Field | Meaning | D3D12 | Vulkan | Metal | wgpu |
|---|---|---|---|---|---|
| `max_texture_2d` | Largest width or height of a 2D texture. | 16384 (`D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION`) | `maxImageDimension2D` | 16384 (Apple7+, Mac2) | `max_texture_dimension_2d` |
| `max_texture_array_layers` | Array layers of a texture. | 2048 | `maxImageArrayLayers` | 2048 | `max_texture_array_layers` |
| `max_buffer_size` | Largest buffer, in bytes. | 2 GiB (a view holds at most 2^31 elements) | `maxBufferSize` (Vulkan 1.3 properties, at least `maxStorageBufferRange`); `maxStorageBufferRange` before 1.3 | `maxBufferLength` | `max_buffer_size` |
| `max_structured_buffer_range` | Largest `StructuredBuffer` or `ByteAddressBuffer` view, in bytes. | 2 GiB | `maxStorageBufferRange` | `maxBufferLength` | `max_storage_buffer_binding_size` |
| `max_color_targets` | Colour targets of a pass or pipeline. | 8 | `maxColorAttachments`, at most 8 (compushady's own cap) | 8 | `max_color_attachments` |
| `max_color_target_bytes_per_sample` | Bytes per pixel the colour targets add up to. | 64 | 128: Vulkan has no such limit, this is WebGPU's | 64 (Apple7+) | `max_color_attachment_bytes_per_sample` |
| `max_compute_workgroup_size_x` | Largest `numthreads` x. | 1024 | `maxComputeWorkGroupSize[0]` | `maxThreadsPerThreadgroup.width` | `max_compute_workgroup_size_x` |
| `max_compute_workgroups_per_dimension` | Largest dispatch along one dimension. | 65535 | `maxComputeWorkGroupCount[0]` | 65535 (the feature set tables state none) | `max_compute_workgroups_per_dimension` |
| `max_srv_per_stage` | SRV slots (`t#`) of a pipeline, per stage. | By the resource binding tier: 128 on tier 1, 1,000,000 (the shader visible heap) from tier 2 | The smaller of `maxPerStageDescriptorSampledImages` and `maxPerStageDescriptorStorageBuffers` | 10: the graphics argument table (`msl_graphics::BUFFER_COUNT`); textures alone go to 64, and compute pipelines take 29 buffers and 128 textures | The smaller of `max_sampled_textures_per_shader_stage` and `max_storage_buffers_per_shader_stage` |
| `max_uav_per_stage` | UAV slots (`u#`), per stage. | 64 on tiers 1 and 2, 1,000,000 on tier 3 | The smaller of `maxPerStageDescriptorStorageImages` and `maxPerStageDescriptorStorageBuffers` | 10 (as the SRVs) | The smaller of `max_storage_textures_per_shader_stage` and `max_storage_buffers_per_shader_stage` |
| `max_samplers_per_stage` | Sampler slots (`s#`), per stage. | 16 on tier 1, 2048 from tier 2 | `maxPerStageDescriptorSamplers` | 16 (`msl_graphics::SAMPLER_COUNT`) | `max_samplers_per_shader_stage` |

The three per-stage counts are what compushady's own pipeline layouts give, not the device's maximums. A pipeline sizes its layout from the resources it is created with: the D3D12 root signature gets one descriptor table range per class, the Vulkan descriptor set layout one binding per slot, and the Metal argument tables fixed indices. Only the limits of those layouts apply: the D3D12 tier constants (the root signature's ranges are checked against them), the Vulkan per-stage descriptor limits (the layout's bindings count against them), and on Metal the argument table sizes of compushady's graphics layout, the smaller one. On D3D12, a device whose logical device cannot be created reports tier 1.

C and Python don't expose `Capabilities`, and they don't expose `Limits` either: the function is Rust only.

**Erratum (2026-12-03, big buffer views).** The D3D12 sizes above were wrong: D3D12 buffers go up to `MaxGPUVirtualAddressBitsPerResource` bits, and buffer SRVs and UAVs are what is limited. `max_structured_buffer_range` is now at most 2^32 - 1 on every backend (D3D12 2^32 - 1: HLSL's 32-bit byte offsets, and an RTX 3070 silently drops accesses past 4 GiB; Metal and wgpu cap theirs too) and covers typed views' bytes. Two fields were added: `max_texel_buffer_elements` (D3D12 2^27, `D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP`; Vulkan `maxTexelBufferElements`; Metal 2^28; wgpu the storage binding bytes) and `max_constant_buffer_range` (D3D12 64 KiB; Vulkan `maxUniformBufferRange`; Metal the buffer, capped at 2^32 - 1; wgpu `max_uniform_buffer_binding_size`). SRVs and UAVs past them are refused with `Error::Value` where they are bound; CBVs show their first `max_constant_buffer_range` bytes.
