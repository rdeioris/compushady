# EXR, Radiance HDR, DDS and KTX2 in compushady::utils: design proposal

Status: approved by the user 2026-12-10. Builds on `2026-12-09-utils-design.md`
(`utils-image`: PNG, JPEG, TIFF).

## 1. Problem

`compushady::utils::image` reads and writes PNG, JPEG and TIFF. Float data can only go to TIFF,
which few graphics tools read as HDR. And the module knows one shape of data: a single 2D image
(`ImageDesc`: width, height, channels, sample). `save_texture` and `load_texture` handle mip 0
of slice 0 only, and nothing can store block-compressed textures, mip chains, arrays or
cubemaps except `save_binary`, which keeps no description.

## 2. Goal

Two additions, both inside the `utils-image` feature:

- **Float image formats**: OpenEXR (`.exr`) and Radiance HDR (`.hdr`), read and write, through
  the existing `ImageDesc` API. They plug into `encode_image`, `decode_image`, `save_image`,
  `load_image`, `save_texture`, `load_texture`.
- **Texture containers**: DDS (`.dds`) and KTX2 (`.ktx2`), read and write, carrying every mip,
  array layer and cube face in the texture's own format, block-compressed formats included.
  A new `TextureFile` type describes them; `save_texture` and `load_texture` write and build
  whole textures.

Scope the user chose on 2026-12-10: EXR scanline files with no compression, RLE, ZIPS and ZIP;
containers stored as they are, with no transcoding (KTX2 Basis/UASTC refused).

## 3. EXR

Hand-written like `tiff.rs`, in `utils/image/exr.rs`, using `flate2` (already a dependency).

**Read:**

- Single-part scanline files, version 2, compression `NONE`, `RLE`, `ZIPS`, `ZIP`.
- Channel types `HALF`, `FLOAT`, `UINT` → `Sample::F16`, `F32`, `U32`. All channels of a file
  must have the same type and 1×1 sampling; anything else is an `Error::Value` naming it.
- Channel order in memory: `R, G, B, A` when the file has those names (any subset in that
  order, so `Y` alone or `Y, A` come out as 1 and 2 channels); other channels follow in the
  file's (alphabetical) order. Layered names (`diffuse.R`) are just other channels.
- `lineOrder` increasing and decreasing. Rows come out top to bottom. The image is the
  `dataWindow`; `displayWindow` is ignored.
- Refused with an `Error::Value` that says what was found: tiled, multi-part and deep files,
  compressions `PIZ`, `PXR24`, `B44`, `B44A`, `DWAA`, `DWAB`, subsampled channels, mixed
  channel types.
- Truncated or inconsistent files (offset table outside the file, chunk sizes past the end,
  decompressed size mismatch) are errors, never panics, as for TIFF.

**Write:**

- `Sample::F16`, `F32`, `U32`; 1 channel as `Y`, 2 as `Y, A`, 3 as `R, G, B`, 4 as `R, G, B, A`.
  More than 4 channels, or `U8`/`U16` samples, are refused (use TIFF).
- `Encoding::Exr { compression: ExrCompression }` with `None`, `Rle`, `Zips`, `Zip` (default
  `Zip`, 16 scanlines per chunk). Increasing line order, `pixelAspectRatio` 1, the standard
  required attributes.

The predictor and byte interleaving of the RLE and ZIP modes are part of the format and are
implemented once for both.

## 4. Radiance HDR

`utils/image/hdr.rs`, no dependency.

- **Read:** `#?RADIANCE` and `#?RGBE` files, `FORMAT=32-bit_rle_rgbe`; flat and new-style RLE
  scanlines (old-style RLE too, it is a few lines); `EXPOSURE` is ignored; the eight
  orientations of the resolution line are honoured (rows come out top to bottom, left to
  right). `FORMAT=32-bit_rle_xyze` is refused. Result: 3 × `Sample::F32`.
- **Write:** 3 channels of `F32` or `F16`, RLE scanlines, `-Y h +X w`. `Encoding::Hdr`.
  Values are clamped to RGBE's range; negative values become 0.
- 4 channels are refused by `encode_image`, as JPEG refuses them. See §7 for `save_texture`.

## 5. Recognising the new formats

- `decode_image` adds: `76 2F 31 01` → EXR; `#?RADIANCE` or `#?RGBE` → HDR. DDS (`DDS `) and
  KTX2 (`«KTX 20»\r\n\x1A\n`) files given to `decode_image` are decoded as their first mip,
  layer 0, when the format has an image form (§6.4); otherwise the error names
  `decode_texture_file`.
- `Encoding::from_path` adds `.exr` (ZIP), `.hdr`. `.dds` and `.ktx2` are not `Encoding`s:
  they belong to the texture-file API. `save_image` to those extensions says so.

## 6. Texture containers

### 6.1 Types

```rust
/// What a DDS or KTX2 file holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureFileDesc {
    pub dimension: TextureDimension,
    pub format: Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,     // 1 unless D3
    pub layers: u32,    // array layers; for cubemaps, 6 per cube
    pub mips: u32,
    pub cube: bool,     // layers are cube faces (+X, -X, +Y, -Y, +Z, -Z per cube)
}

/// A decoded DDS or KTX2: the description and every subresource, tightly packed.
pub struct TextureFile {
    pub desc: TextureFileDesc,
    pub data: Vec<u8>,
    // offsets of each (mip, layer) in `data`
}

impl TextureFile {
    pub fn new(desc: TextureFileDesc) -> Result<Self>;               // zeroed data of the right size
    pub fn subresource(&self, mip: u32, layer: u32) -> &[u8];        // rows (or block rows) tightly packed; all depth slices for D3
    pub fn subresource_mut(&mut self, mip: u32, layer: u32) -> &mut [u8];
    pub fn mip_size(&self, mip: u32) -> (u32, u32, u32);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureEncoding { Dds, Ktx2 }

pub fn decode_texture_file(data: &[u8]) -> Result<TextureFile>;      // by content
pub fn load_texture_file(path: impl AsRef<Path>) -> Result<TextureFile>;
pub fn encode_texture_file(out: impl Write, file: &TextureFile, enc: TextureEncoding) -> Result<()>;
pub fn save_texture_file(path: impl AsRef<Path>, file: &TextureFile, enc: Option<TextureEncoding>) -> Result<()>; // None: by extension
```

Sizes come from `Format::block_size` and `block_extent`, which already cover BC, ETC2/EAC and
ASTC. Planar (NV12) and depth-stencil formats are refused.

### 6.2 DDS

- **Write:** always the `DX10` extended header. `dxgiFormat` is the compushady `Format` value
  itself (formats keep DXGI numbering). ETC2/EAC and ASTC have no DXGI number that tools agree
  on, so DDS refuses them with an error naming KTX2. Cubemaps set the cube flags and
  `arraySize` = number of cubes.
- **Read:** `DX10` headers (any `dxgiFormat` compushady has); legacy FourCCs `DXT1`, `DXT3`,
  `DXT5`, `ATI1`/`BC4U`, `BC4S`, `ATI2`/`BC5U`, `BC5S`, and the D3D9 numeric codes for
  `R16G16B16A16` (36), `R16F`…`A32B32G32R32F` (111–116); legacy uncompressed masks for
  `B8G8R8A8`, `R8G8B8A8`, `B8G8R8X8` (read as BGRA with alpha set to 255), `R8` (luminance),
  `R8G8`, `R16`. `DXT2`/`DXT4` (premultiplied) are read as `DXT3`/`DXT5`. Other mask layouts
  (24-bit RGB, 565, 4444…) are refused by name. Legacy volume and cubemap flags are honoured;
  cubemaps missing faces are refused.
- sRGB: legacy files carry no sRGB flag and load as UNORM.

### 6.3 KTX2

- **Format mapping:** a table `Format` ↔ `VkFormat` number in `utils/image/ktx2.rs`, its own
  table so the feature works without the `vulkan` feature. A unit test, compiled when `vulkan`
  is enabled, checks it against `backend/vulkan/format.rs`.
- **Write:** no supercompression. Levels are stored smallest first, as KTX2 requires, with the
  level index pointing at them and `mipPadding` to `lcm(texel block size, 4)`. A Data Format
  Descriptor is mandatory: a basic DFD block is generated per format (colour model `RGBSDA` for
  uncompressed, `BC1A`…`BC7`, `ETC2`, `ASTC` for compressed; transfer `SRGB` for `_SRGB`
  formats, else `LINEAR`; primaries BT.709; sample entries from a per-format table). A
  `KTXwriter` key says `compushady`.
- **Read:** `vkFormat` through the table; `supercompressionScheme` 0 (none), 2 (Zstandard) and
  3 (ZLIB). `vkFormat` 0 or scheme 1 (BasisLZ), i.e. Basis Universal/UASTC payloads, are
  refused: "Basis Universal KTX2 files need transcoding, which compushady does not do". The
  DFD and key/value data are skipped, apart from `KTXorientation`: anything other than the
  default (`rd`, `rdi`) is refused rather than silently loaded flipped.
- `typeSize` > 1 formats are little-endian in the file, as in memory: no byte swapping.

**New dependency (approved with this spec, 2026-12-10):** Zstandard decoding uses `ruzstd`
(pure Rust, decode only, no C), optional and pulled in by `utils-image`.

### 6.4 Textures

`load_texture(device, path, format)` recognises DDS and KTX2 by content and builds the whole
texture: `TextureDesc` with the file's dimension, size, `mips`, and `slices` = `layers`. Each
subresource is uploaded through one upload buffer and `copy_to` with `dst_mip`/`dst_slice`.
`format` `Some(f)` must equal the file's format or be its sRGB/UNORM twin (to load a legacy DDS
as sRGB); anything else is an error. A format the device cannot create (BC on a mobile GPU,
ASTC on desktop) fails in `create_texture` with its usual error.

`TextureDesc` has no cube flag: a cubemap loads as a 2D texture with 6 slices per cube, and the
`cube` flag is available to callers that load with `load_texture_file` first. New
`load_texture_from(device, &TextureFile, format)` does the upload half for them.

`save_texture(path, texture, enc)`:

- `.dds`/`.ktx2` (new `save_texture_as(path, texture, TextureEncoding, cube: bool)` when the
  extension does not say, or to mark a 6·n-slice texture as a cubemap): every mip and slice is
  read back (one readback buffer, reused) into a `TextureFile` and encoded. Any format with a
  block size works, compressed ones included.
- `.exr`: float and `U32` formats per `image_layout`, mip 0 of slice 0, as today.
- `.hdr`: 3-channel float formats, and 4-channel float formats with **alpha dropped**. This is
  the one place that discards data silently, and only because no 3-channel 16-bit float texture
  format exists; it is documented on `save_texture`. (The alternative, refusing, makes
  `save_texture("x.hdr")` unusable for `R16G16B16A16_FLOAT`, the common HDR target.)

`decode_image` of a DDS/KTX2 (§5) uses `image_layout(format)`; BGRA is swapped to RGBA as
`save_texture` does.

## 7. Front ends

- **C** (`compushady-capi/src/utils.rs`): the image encoding enum gains EXR (with compression)
  and HDR. New: `compushady_utils_texture_file_load(path, &file)`, `..._decode(data, len,
  &file)`, `..._desc(file, &desc)`, `..._subresource(file, mip, layer, &ptr, &len)`,
  `..._new(&desc, &file)`, `..._save(file, path, encoding)`, `..._free`. `load_texture` and
  `save_texture` need no new functions for the common path; `save_texture_as` adds one.
- **Python** (`compushady.utils`): `save_image`/`save_texture`/`save_buffer_image` accept
  `encoding="exr"`/`"hdr"` and `compression="none"|"rle"|"zips"|"zip"` for EXR.
  `load_texture_file(path)` returns a `TextureFile` object with `format`, `dimension`,
  `width`, `height`, `depth`, `layers`, `mips`, `cube`, `subresource(mip, layer)` (bytes) and
  `save(path, encoding=None)`. `load_texture` returns the right class (`Texture1D/2D/3D`) with
  mips and slices. `save_texture(path, texture, cube=False)` for `.dds`/`.ktx2`.
- **JS:** none (utils is not on wasm32).

## 8. Testing

Unit tests next to each codec (no GPU):

1. EXR round trips: every sample type × 1–4 channels × every compression, sizes that are not a
   multiple of the chunk height, 1×1.
2. EXR reading of files written by other tools: small fixtures (a few hundred bytes each,
   generated once with OpenEXR's `exrmaketiled`-free tools or Python `OpenEXR`, committed under
   `tests/fixtures/images/`): ZIP half RGBA, RLE float Y, decreasing line order, a non-zero
   `dataWindow` origin, a layered file. Refusals: a PIZ file, a tiled file, a multi-part file,
   each with the expected message.
3. HDR round trips within RGBE precision (relative error < 1%), a flat-encoded fixture, a
   narrow image (width < 8, where RLE is not allowed), a flipped-orientation fixture.
4. DDS: round trips of uncompressed, BC1–BC7, a mip chain, an array, a cubemap, a 3D texture;
   legacy fixtures (`DXT1`, `DXT5`, `ATI2`, masked BGRA8 and BGRX8); refusals (24-bit RGB
   masks, an ETC2 write, a cubemap with missing faces).
5. KTX2: the same round trips plus ETC2 and ASTC; fixtures written by `toktx`/`ktx create`
   (uncompressed, BC7 with mips, zlib and zstd supercompressed, a UASTC file that must be
   refused, a `KTXorientation` `ru` file that must be refused). Written files are checked once,
   by hand, with `ktx validate` on Linux; that result is recorded in the plan, not automated.
6. Truncation: every fixture cut at ¼, ½ and ¾ is an `Error::Value`, never a panic; a fuzz-ish
   loop flips single header bytes and expects an error or a successful decode.

GPU (`tests/utils_image.rs`, every backend):

7. `save_texture` → `load_texture` for `.exr` and `.hdr` (float texture), and for `.dds` and
   `.ktx2` with a 4-mip, 3-slice `R8G8B8A8_UNORM` texture and a BC1 texture where the device
   has BC: every subresource reads back equal.

Python: one test per format through `compushady.utils`, and `TextureFile` access.

## 9. Compatibility

Additive. `Encoding` gains two variants and `decode_image` recognises four more signatures, so
exhaustive matches on `Encoding` in user code need a new arm (the enum is not
`non_exhaustive` today; this spec does not change that).

`load_texture` of a DDS or KTX2 used to be an "unknown image format" error and now succeeds.

## 10. Out of scope

- EXR: PIZ, PXR24, B44, DWA, tiled, multi-part and deep files, mixed channel types,
  chromaticity and other optional attributes.
- KTX2: Basis Universal (BasisLZ/ETC1S and UASTC) transcoding, writing supercompressed files,
  writing key/value data beyond `KTXwriter`.
- KTX 1 (`.ktx`), PVR, ASTC (`.astc`) files.
- Compressing textures (encoding BC/ASTC from RGBA) and generating mips: the containers store
  what the texture holds.
- A cube flag on `TextureDesc` and cube views (formats-views-samplers spec).
