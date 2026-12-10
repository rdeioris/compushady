//! Images to and from buffers and textures, through staging buffers.

use super::{Encoding, ImageDesc, Sample, load_image, save_with};
use crate::{Buffer, BufferDesc, CopyRegion, Device, Error, Format, HeapType, Plane, Resource, Result, Texture, TextureDesc, TextureDimension};
use std::path::Path;

/// How a texture format is stored as an image: channels, sample and whether the first and
/// third channels are swapped (BGRA textures are saved as RGBA). `None`: no image form.
pub fn image_layout(format: Format) -> Option<(u32, Sample, bool)> {
    use Sample::*;
    let f = format;
    Some(match f {
        _ if f == Format::R8_UNORM || f == Format::R8_UINT => (1, U8, false),
        _ if f == Format::R8G8_UNORM || f == Format::R8G8_UINT => (2, U8, false),
        _ if f == Format::R8G8B8A8_UNORM || f == Format::R8G8B8A8_UNORM_SRGB || f == Format::R8G8B8A8_UINT => (4, U8, false),
        _ if f == Format::B8G8R8A8_UNORM || f == Format::B8G8R8A8_UNORM_SRGB => (4, U8, true),
        _ if f == Format::R16_UNORM || f == Format::R16_UINT => (1, U16, false),
        _ if f == Format::R16G16_UNORM || f == Format::R16G16_UINT => (2, U16, false),
        _ if f == Format::R16G16B16A16_UNORM || f == Format::R16G16B16A16_UINT => (4, U16, false),
        _ if f == Format::R16_FLOAT => (1, F16, false),
        _ if f == Format::R16G16_FLOAT => (2, F16, false),
        _ if f == Format::R16G16B16A16_FLOAT => (4, F16, false),
        _ if f == Format::R32_FLOAT => (1, F32, false),
        _ if f == Format::R32G32_FLOAT => (2, F32, false),
        _ if f == Format::R32G32B32_FLOAT => (3, F32, false),
        _ if f == Format::R32G32B32A32_FLOAT => (4, F32, false),
        _ if f == Format::R32_UINT => (1, U32, false),
        _ if f == Format::R32G32_UINT => (2, U32, false),
        _ if f == Format::R32G32B32_UINT => (3, U32, false),
        _ if f == Format::R32G32B32A32_UINT => (4, U32, false),
        _ => return None,
    })
}

/// The texture format `load_texture` picks for an image (3 channels are loaded as 4).
pub fn texture_format(channels: u32, sample: Sample) -> Option<Format> {
    use Sample::*;
    Some(match (channels, sample) {
        (1, U8) => Format::R8_UNORM,
        (2, U8) => Format::R8G8_UNORM,
        (3 | 4, U8) => Format::R8G8B8A8_UNORM,
        (1, U16) => Format::R16_UNORM,
        (2, U16) => Format::R16G16_UNORM,
        (3 | 4, U16) => Format::R16G16B16A16_UNORM,
        (1, F16) => Format::R16_FLOAT,
        (2, F16) => Format::R16G16_FLOAT,
        (3 | 4, F16) => Format::R16G16B16A16_FLOAT,
        (1, F32) => Format::R32_FLOAT,
        (2, F32) => Format::R32G32_FLOAT,
        (3 | 4, F32) => Format::R32G32B32A32_FLOAT,
        (1, U32) => Format::R32_UINT,
        (2, U32) => Format::R32G32_UINT,
        (3 | 4, U32) => Format::R32G32B32A32_UINT,
        _ => return None,
    })
}

fn format_name(f: Format) -> String {
    f.name().map_or_else(|| format!("format {}", f.0), str::to_string)
}

fn swap_red_blue(pixels: &mut [u8]) {
    for p in pixels.chunks_exact_mut(4) {
        p.swap(0, 2);
    }
}

/// Mip 0, slice 0 of one plane, tightly packed.
fn download(texture: &Texture, plane: Plane) -> Result<Vec<u8>> {
    let l = texture.plane_layout(0, plane)?;
    // `readback2d` wants a full pitch even for a single row, which `l.size` omits.
    let size = l.size.max(l.row_pitch as u64);
    let rb = texture.device().create_buffer(BufferDesc { size, heap_type: HeapType::Readback, ..Default::default() })?;
    texture.copy_to(&rb, &CopyRegion { src_plane: plane, src_mip: 0, src_slice: 0, depth: 1, ..Default::default() })?;
    rb.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size)
}

/// `size` bytes of a buffer at `offset`: read directly when host visible, else through a
/// readback buffer (D3D12 cannot copy from a readback-heap buffer).
fn buffer_bytes(buffer: &Buffer, offset: u64, size: u64) -> Result<Vec<u8>> {
    if buffer.info().heap_type != HeapType::Default {
        return buffer.readback(size, offset);
    }
    let rb = buffer.device().create_buffer(BufferDesc { size, heap_type: HeapType::Readback, ..Default::default() })?;
    buffer.copy_to(&rb, &CopyRegion { size, src_offset: offset, ..Default::default() })?;
    rb.readback(size, 0)
}

/// Save mip 0, slice 0 of a 2D texture as an image (see `image_layout` for the formats).
///
/// Radiance HDR holds three channels and no texture format has three 16-bit floats, so saving a
/// four-channel float texture as `.hdr` **drops its alpha**. Every other encoding refuses what
/// it cannot hold.
pub fn save_texture(path: impl AsRef<Path>, texture: &Texture, enc: Option<Encoding>) -> Result<()> {
    let path = path.as_ref();
    let t = texture.info().texture.filter(|t| t.dimension == TextureDimension::D2).ok_or_else(|| Error::Value("save_texture takes a 2D texture".into()))?;
    let (mut channels, sample, swizzle) = image_layout(t.format).ok_or_else(|| Error::Value(format!("{} has no image form: use save_binary", format_name(t.format))))?;
    let enc = match enc {
        Some(e) => e,
        None => Encoding::from_path(path)?,
    };
    let mut pixels = download(texture, Plane::All)?;
    if swizzle {
        swap_red_blue(&mut pixels);
    }
    if enc == Encoding::Hdr && channels == 4 && sample.is_float() {
        let size = sample.size() as usize;
        pixels = pixels.chunks_exact(4 * size).flat_map(|p| &p[..3 * size]).copied().collect();
        channels = 3;
    }
    save_with(path, &pixels, &ImageDesc::new(t.width, t.height, channels, sample), Some(enc), t.format.is_srgb())
}

/// Save an image stored in a buffer at `offset` (rows at `desc.pitch()`).
pub fn save_buffer_image(path: impl AsRef<Path>, buffer: &Buffer, offset: u64, desc: &ImageDesc, enc: Option<Encoding>) -> Result<()> {
    if !buffer.info().is_buffer() {
        return Err(Error::Value("save_buffer_image takes a buffer (use save_texture)".into()));
    }
    desc.validate(usize::MAX)?;
    let needed = desc.pitch() as u64 * (desc.height as u64 - 1) + desc.packed_pitch() as u64;
    if offset.checked_add(needed).is_none_or(|end| end > buffer.size()) {
        return Err(Error::Value(format!("the image ({needed} bytes at offset {offset}) does not fit in the buffer ({} bytes)", buffer.size())));
    }
    let data = buffer_bytes(buffer, offset, needed)?;
    save_with(path.as_ref(), &data, desc, enc, false)
}

/// Save the raw bytes of a buffer, or of mip 0 / slice 0 of a texture (tightly packed; every
/// plane in order for multi-plane formats such as NV12).
pub fn save_binary(path: impl AsRef<Path>, resource: &Resource) -> Result<()> {
    let path = path.as_ref();
    let bytes = match resource.info().texture {
        None => buffer_bytes(resource, 0, resource.size())?,
        Some(t) if t.format.planes().is_empty() => download(resource, Plane::All)?,
        Some(t) => {
            let mut all = Vec::new();
            for p in t.format.planes() {
                all.extend(download(resource, p.plane)?);
            }
            all
        }
    };
    std::fs::write(path, bytes).map_err(|e| crate::utils::io(path, e))
}

/// The bytes of one sample of value "opaque" (1.0 / max) for alpha.
fn opaque(sample: Sample) -> &'static [u8] {
    match sample {
        Sample::U8 => &[0xFF],
        Sample::U16 => &[0xFF, 0xFF],
        Sample::U32 => &[0xFF; 4],
        Sample::F16 => &[0x00, 0x3C],
        Sample::F32 => &[0x00, 0x00, 0x80, 0x3F],
    }
}

/// Load an image into a new 2D texture (mip 0). `format` `None` picks `texture_format`.
pub fn load_texture(device: &Device, path: impl AsRef<Path>, format: Option<Format>) -> Result<Texture> {
    let (desc, mut data) = load_image(path)?;
    let format = match format {
        Some(f) => f,
        None => texture_format(desc.channels, desc.sample).ok_or_else(|| Error::Value(format!("no texture format holds {} channels of {:?} (use load_image)", desc.channels, desc.sample)))?,
    };
    let (channels, sample, swizzle) = image_layout(format).ok_or_else(|| Error::Value(format!("{} has no image form", format_name(format))))?;
    // 3 channels go into a 4-channel format with opaque alpha (R32G32B32 formats take them as they are).
    let expand = desc.channels == 3 && channels == 4;
    if sample != desc.sample || !(channels == desc.channels || expand) {
        return Err(Error::Value(format!("{} holds {channels} x {sample:?}, the image is {} x {:?}", format_name(format), desc.channels, desc.sample)));
    }
    if expand {
        let size = desc.sample.size() as usize;
        data = data.chunks_exact(3 * size).flat_map(|p| p.iter().chain(opaque(desc.sample)).copied()).collect();
    }
    if swizzle {
        swap_red_blue(&mut data);
    }
    let texture = device.create_texture(TextureDesc::d2(desc.width, desc.height, format))?;
    let l = texture.plane_layout(0, Plane::All)?;
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() })?;
    up.upload2d(&data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size)?;
    up.copy_to(&texture, &CopyRegion::default())?;
    Ok(texture)
}
