//! DDS (DirectDraw Surface): written with the DX10 header, read with it or with the legacy
//! FourCC and bit-mask pixel formats that are still common.
//!
//! The data is stored layer by layer (cube faces are layers), each with its mips, biggest first.

use super::texture_file::{TextureFile, TextureFileDesc};
use crate::{Error, Format, Result, TextureDimension};

pub(super) const MAGIC: [u8; 4] = *b"DDS ";

const HEADER: usize = 4 + 124;
const DX10_HEADER: usize = 20;

// DDS_HEADER.dwFlags
const DDSD_CAPS: u32 = 0x1;
const DDSD_HEIGHT: u32 = 0x2;
const DDSD_WIDTH: u32 = 0x4;
const DDSD_PITCH: u32 = 0x8;
const DDSD_PIXELFORMAT: u32 = 0x1000;
const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
const DDSD_LINEARSIZE: u32 = 0x8_0000;
const DDSD_DEPTH: u32 = 0x80_0000;
// DDS_PIXELFORMAT.dwFlags
const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDPF_LUMINANCE: u32 = 0x2_0000;
// dwCaps, dwCaps2
const DDSCAPS_COMPLEX: u32 = 0x8;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const DDSCAPS_MIPMAP: u32 = 0x40_0000;
const DDSCAPS2_CUBEMAP: u32 = 0x200;
const DDSCAPS2_ALL_FACES: u32 = 0xFC00;
const DDSCAPS2_VOLUME: u32 = 0x20_0000;
// DDS_HEADER_DXT10
const DIMENSION_1D: u32 = 2;
const DIMENSION_2D: u32 = 3;
const DIMENSION_3D: u32 = 4;
const MISC_TEXTURECUBE: u32 = 0x4;

fn err(what: impl std::fmt::Display) -> Error {
    Error::Value(format!("DDS: {what}"))
}

fn fourcc(code: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*code)
}

pub(super) fn encode(file: &TextureFile) -> Result<Vec<u8>> {
    let d = file.desc();
    if d.format.0 >= 0x1000 {
        // ETC2, EAC and ASTC have no DXGI number that tools agree on
        return Err(Error::Value(format!("DDS has no {} format: use KTX2", d.format.name().unwrap_or("such"))));
    }
    let compressed = d.format.is_compressed();
    let mut flags = DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT | if compressed { DDSD_LINEARSIZE } else { DDSD_PITCH };
    let mut caps = DDSCAPS_TEXTURE;
    let mut caps2 = 0;
    if d.mips > 1 {
        flags |= DDSD_MIPMAPCOUNT;
        caps |= DDSCAPS_COMPLEX | DDSCAPS_MIPMAP;
    }
    if d.dimension == TextureDimension::D3 {
        flags |= DDSD_DEPTH;
        caps2 |= DDSCAPS2_VOLUME;
    }
    if d.cube {
        caps |= DDSCAPS_COMPLEX;
        caps2 |= DDSCAPS2_CUBEMAP | DDSCAPS2_ALL_FACES;
    }
    let pitch_or_size = if compressed { d.subresource_size(0) / d.depth as u64 } else { d.width as u64 * d.format.block_size().unwrap_or(0) as u64 };
    let mut out = Vec::with_capacity(HEADER + DX10_HEADER + (0..d.mips).map(|m| d.subresource_size(m) as usize).sum::<usize>() * d.layers as usize);
    let mut put = |v: u32| out.extend_from_slice(&v.to_le_bytes());
    put(fourcc(&MAGIC));
    put(124);
    put(flags);
    put(d.height);
    put(d.width);
    put(u32::try_from(pitch_or_size).unwrap_or(0));
    put(if d.dimension == TextureDimension::D3 { d.depth } else { 0 });
    put(d.mips);
    (0..11).for_each(|_| put(0));
    // DDS_PIXELFORMAT: everything is in the DX10 header
    put(32);
    put(DDPF_FOURCC);
    put(fourcc(b"DX10"));
    (0..5).for_each(|_| put(0));
    put(caps);
    put(caps2);
    (0..3).for_each(|_| put(0));
    // DDS_HEADER_DXT10
    put(d.format.0);
    put(match d.dimension {
        TextureDimension::D1 => DIMENSION_1D,
        TextureDimension::D2 => DIMENSION_2D,
        TextureDimension::D3 => DIMENSION_3D,
    });
    put(if d.cube { MISC_TEXTURECUBE } else { 0 });
    put(if d.cube { d.layers / 6 } else { d.layers });
    put(0);
    for layer in 0..d.layers {
        for mip in 0..d.mips {
            out.extend_from_slice(file.subresource(mip, layer));
        }
    }
    Ok(out)
}

/// Some writers store a typeless DXGI format: read it as the family's UNORM member (float for
/// the 32-bit ones and BC6H).
fn typed(dxgi: u32) -> u32 {
    match dxgi {
        1 | 5 | 9 | 15 | 23 | 27 | 48 | 60 | 70 | 73 | 76 | 79 | 82 | 94 | 97 => dxgi + 1,
        // past the float (16-bit) and depth (32-bit) members
        33 | 39 | 53 => dxgi + 2,
        90 => 87,
        n => n,
    }
}

/// What a legacy pixel format becomes.
enum Legacy {
    Format(Format),
    /// 32 bits of B, G, R and an unused byte: read as BGRA with the alpha set.
    Bgrx,
}

fn legacy_format(pf_flags: u32, code: u32, bits: u32, masks: [u32; 4]) -> Result<Legacy> {
    if pf_flags & DDPF_FOURCC != 0 {
        let tag = code.to_le_bytes();
        return Ok(Legacy::Format(match &tag {
            b"DXT1" => Format::BC1_UNORM,
            // DXT2 and DXT4 are DXT3 and DXT5 with premultiplied alpha
            b"DXT2" | b"DXT3" => Format::BC2_UNORM,
            b"DXT4" | b"DXT5" => Format::BC3_UNORM,
            b"ATI1" | b"BC4U" => Format::BC4_UNORM,
            b"BC4S" => Format::BC4_SNORM,
            b"ATI2" | b"BC5U" => Format::BC5_UNORM,
            b"BC5S" => Format::BC5_SNORM,
            // D3DFORMAT numbers
            _ => match code {
                36 => Format::R16G16B16A16_UNORM,
                110 => Format::R16G16B16A16_SNORM,
                111 => Format::R16_FLOAT,
                112 => Format::R16G16_FLOAT,
                113 => Format::R16G16B16A16_FLOAT,
                114 => Format::R32_FLOAT,
                115 => Format::R32G32_FLOAT,
                116 => Format::R32G32B32A32_FLOAT,
                _ if tag.iter().all(|b| b.is_ascii_graphic()) => return Err(err(format!("'{}' pixels are not supported", String::from_utf8_lossy(&tag)))),
                n => return Err(err(format!("D3DFORMAT {n} pixels are not supported"))),
            },
        }));
    }
    let [r, g, b, a] = masks;
    let alpha = if pf_flags & DDPF_ALPHAPIXELS != 0 { a } else { 0 };
    Ok(match (bits, r, g, b, alpha) {
        (32, 0xFF_0000, 0xFF00, 0xFF, 0xFF00_0000) => Legacy::Format(Format::B8G8R8A8_UNORM),
        (32, 0xFF_0000, 0xFF00, 0xFF, 0) => Legacy::Bgrx,
        (32, 0xFF, 0xFF00, 0xFF_0000, 0xFF00_0000) => Legacy::Format(Format::R8G8B8A8_UNORM),
        (32, 0xFFFF, 0xFFFF_0000, 0, 0) => Legacy::Format(Format::R16G16_UNORM),
        (16, 0xFF, 0xFF00, 0, 0) if pf_flags & DDPF_RGB != 0 => Legacy::Format(Format::R8G8_UNORM),
        // luminance and alpha
        (16, 0xFF, 0, 0, 0xFF00) => Legacy::Format(Format::R8G8_UNORM),
        (16, 0xFFFF, 0, 0, 0) => Legacy::Format(Format::R16_UNORM),
        (8, 0xFF, 0, 0, 0) if pf_flags & (DDPF_LUMINANCE | DDPF_RGB) != 0 => Legacy::Format(Format::R8_UNORM),
        // 8 bits of luminance, whatever the masks say (Pillow sets the top byte)
        (8, _, _, _, 0) if pf_flags & DDPF_LUMINANCE != 0 => Legacy::Format(Format::R8_UNORM),
        _ => return Err(err(format!("{bits}-bit pixels with masks {r:#x}, {g:#x}, {b:#x}, {alpha:#x} are not supported"))),
    })
}

pub(super) fn decode(data: &[u8]) -> Result<TextureFile> {
    if data.len() < HEADER || data[..4] != MAGIC {
        return Err(err("truncated file"));
    }
    let word = |i: usize| u32::from_le_bytes(data[4 + i * 4..8 + i * 4].try_into().unwrap());
    if word(0) != 124 || word(18) != 32 {
        return Err(err("not a DDS header"));
    }
    let (flags, height, width, depth, mips) = (word(1), word(2), word(3), word(5), word(6));
    let (pf_flags, code, bits) = (word(19), word(20), word(21));
    let caps2 = word(27);
    let mut body = HEADER;
    let mut bgrx = false;
    let mut desc = if pf_flags & DDPF_FOURCC != 0 && code == fourcc(b"DX10") {
        let ext = data.get(HEADER..HEADER + DX10_HEADER).ok_or_else(|| err("truncated file"))?;
        body += DX10_HEADER;
        let ext = |i: usize| u32::from_le_bytes(ext[i * 4..i * 4 + 4].try_into().unwrap());
        let format = match ext(0) {
            // B8G8R8X8_UNORM: read as BGRA with the alpha set
            88 => {
                bgrx = true;
                Format::B8G8R8A8_UNORM
            }
            n => Format(typed(n)),
        };
        if format.block_size().is_none() || !format.planes().is_empty() {
            return Err(err(format!("DXGI format {} is not supported", ext(0))));
        }
        let cube = ext(2) & MISC_TEXTURECUBE != 0;
        let array = ext(3).max(1);
        let (dimension, height, depth) = match ext(1) {
            DIMENSION_1D => (TextureDimension::D1, 1, 1),
            DIMENSION_2D => (TextureDimension::D2, height, 1),
            DIMENSION_3D => (TextureDimension::D3, height, depth.max(1)),
            n => return Err(err(format!("unknown resource dimension {n}"))),
        };
        TextureFileDesc { dimension, format, width, height, depth, layers: array.checked_mul(if cube { 6 } else { 1 }).ok_or_else(|| err("too many layers"))?, mips, cube }
    } else {
        let format = match legacy_format(pf_flags, code, bits, [word(22), word(23), word(24), word(25)])? {
            Legacy::Format(f) => f,
            Legacy::Bgrx => {
                bgrx = true;
                Format::B8G8R8A8_UNORM
            }
        };
        let cube = caps2 & DDSCAPS2_CUBEMAP != 0;
        if cube && caps2 & DDSCAPS2_ALL_FACES != DDSCAPS2_ALL_FACES {
            return Err(err("cubemaps with missing faces are not supported"));
        }
        let volume = caps2 & DDSCAPS2_VOLUME != 0 || (flags & DDSD_DEPTH != 0 && depth > 1);
        TextureFileDesc {
            dimension: if volume { TextureDimension::D3 } else { TextureDimension::D2 },
            format,
            width,
            height,
            depth: if volume { depth.max(1) } else { 1 },
            layers: if cube { 6 } else { 1 },
            mips,
            cube,
        }
    };
    // many writers leave the mip count at 0 for a single level
    desc.mips = desc.mips.max(1);
    let total = TextureFile::size_of(&desc).map_err(err)?;
    let stored = data.get(body..body + total).ok_or_else(|| err(format!("truncated file: {total} bytes of texels expected, {} found", data.len() - body)))?;
    // layer by layer in the file, mip by mip here
    let mut file = TextureFile::new(desc)?;
    let mut at = 0;
    for layer in 0..desc.layers {
        for mip in 0..desc.mips {
            let dst = file.subresource_mut(mip, layer);
            dst.copy_from_slice(&stored[at..at + dst.len()]);
            at += dst.len();
            if bgrx {
                dst.chunks_exact_mut(4).for_each(|p| p[3] = 0xFF);
            }
        }
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use super::super::texture_file::tests::{filled, shapes};
    use super::*;

    #[test]
    fn round_trips() {
        for desc in shapes() {
            let file = filled(desc);
            let bytes = encode(&file).unwrap();
            assert_eq!(decode(&bytes).unwrap(), file, "{desc:?}");
        }
    }

    #[test]
    fn layers_come_before_mips_in_the_file() {
        let desc = TextureFileDesc { mips: 2, layers: 2, ..TextureFileDesc::d2(2, 2, Format::R8_UNORM) };
        let mut file = TextureFile::new(desc).unwrap();
        file.subresource_mut(0, 0).fill(1);
        file.subresource_mut(1, 0).fill(2);
        file.subresource_mut(0, 1).fill(3);
        file.subresource_mut(1, 1).fill(4);
        let bytes = encode(&file).unwrap();
        assert_eq!(bytes[HEADER + DX10_HEADER..], [1, 1, 1, 1, 2, 3, 3, 3, 3, 4]);
    }

    /// A legacy header: no DX10 extension.
    fn legacy(width: u32, height: u32, mips: u32, pf: [u32; 7], caps2: u32, depth: u32, texels: &[u8]) -> Vec<u8> {
        let mut words = vec![fourcc(&MAGIC), 124, DDSD_CAPS | DDSD_HEIGHT | DDSD_WIDTH | DDSD_PIXELFORMAT, height, width, 0, depth, mips];
        words.extend([0; 11]);
        words.push(32);
        words.extend(pf);
        words.extend([DDSCAPS_TEXTURE, caps2, 0, 0, 0]);
        let mut out: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        assert_eq!(out.len(), HEADER);
        out.extend_from_slice(texels);
        out
    }

    fn four(code: &[u8; 4]) -> [u32; 7] {
        [DDPF_FOURCC, fourcc(code), 0, 0, 0, 0, 0]
    }

    #[test]
    fn legacy_files() {
        // DXT1 with a mip chain: 8x8 is 4 blocks, 4x4, 2x2 and 1x1 one block each
        let texels: Vec<u8> = (0..(4 + 1 + 1 + 1) * 8).map(|i| i as u8).collect();
        let file = decode(&legacy(8, 8, 4, four(b"DXT1"), 0, 0, &texels)).unwrap();
        assert_eq!(*file.desc(), TextureFileDesc { mips: 4, ..TextureFileDesc::d2(8, 8, Format::BC1_UNORM) });
        assert_eq!(file.subresource(0, 0), &texels[..32]);
        assert_eq!(file.subresource(3, 0), &texels[48..]);
        for (code, format) in [(b"DXT3", Format::BC2_UNORM), (b"DXT5", Format::BC3_UNORM), (b"ATI2", Format::BC5_UNORM), (b"BC5S", Format::BC5_SNORM)] {
            assert_eq!(decode(&legacy(4, 4, 0, four(code), 0, 0, &[9; 16])).unwrap().desc().format, format);
        }
        assert_eq!(decode(&legacy(4, 4, 1, four(b"ATI1"), 0, 0, &[9; 8])).unwrap().desc().format, Format::BC4_UNORM);
        assert_eq!(decode(&legacy(1, 1, 1, [DDPF_FOURCC, 113, 0, 0, 0, 0, 0], 0, 0, &[0; 8])).unwrap().desc().format, Format::R16G16B16A16_FLOAT);
        // masked formats
        let bgra = [DDPF_RGB | DDPF_ALPHAPIXELS, 0, 32, 0xFF_0000, 0xFF00, 0xFF, 0xFF00_0000];
        let file = decode(&legacy(2, 1, 1, bgra, 0, 0, &[1, 2, 3, 4, 5, 6, 7, 8])).unwrap();
        assert_eq!((file.desc().format, file.subresource(0, 0)), (Format::B8G8R8A8_UNORM, &[1, 2, 3, 4, 5, 6, 7, 8][..]));
        let bgrx = [DDPF_RGB, 0, 32, 0xFF_0000, 0xFF00, 0xFF, 0];
        let file = decode(&legacy(2, 1, 1, bgrx, 0, 0, &[1, 2, 3, 4, 5, 6, 7, 8])).unwrap();
        assert_eq!((file.desc().format, file.subresource(0, 0)), (Format::B8G8R8A8_UNORM, &[1, 2, 3, 255, 5, 6, 7, 255][..]));
        let luminance = [DDPF_LUMINANCE, 0, 8, 0xFF, 0, 0, 0];
        assert_eq!(decode(&legacy(3, 1, 1, luminance, 0, 0, &[1, 2, 3])).unwrap().desc().format, Format::R8_UNORM);
        // a cubemap and a volume
        let cube = decode(&legacy(1, 1, 1, bgra, DDSCAPS2_CUBEMAP | DDSCAPS2_ALL_FACES, 0, &[7; 24])).unwrap();
        assert_eq!((cube.desc().layers, cube.desc().cube), (6, true));
        let volume = decode(&legacy(2, 2, 1, luminance, DDSCAPS2_VOLUME, 3, &[7; 12])).unwrap();
        assert_eq!((volume.desc().dimension, volume.desc().depth), (TextureDimension::D3, 3));
    }

    fn message(file: &[u8]) -> String {
        match decode(file) {
            Err(Error::Value(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn refusals() {
        let rgb24 = [DDPF_RGB, 0, 24, 0xFF_0000, 0xFF00, 0xFF, 0];
        assert!(message(&legacy(1, 1, 1, rgb24, 0, 0, &[0; 3])).contains("24-bit"));
        assert!(message(&legacy(4, 4, 1, four(b"PVR1"), 0, 0, &[0; 16])).contains("PVR1"));
        let bgra = [DDPF_RGB | DDPF_ALPHAPIXELS, 0, 32, 0xFF_0000, 0xFF00, 0xFF, 0xFF00_0000];
        assert!(message(&legacy(1, 1, 1, bgra, DDSCAPS2_CUBEMAP | 0x400, 0, &[0; 24])).contains("missing faces"));
        assert!(message(&legacy(2, 2, 1, bgra, 0, 0, &[0; 15])).contains("truncated"));
        assert!(message(&legacy(u32::MAX, u32::MAX, 1, bgra, 0, 0, &[0; 16])).contains("DDS"));
        let etc = TextureFile::new(TextureFileDesc::d2(4, 4, Format::ETC2_R8G8B8_UNORM)).unwrap();
        assert!(matches!(encode(&etc), Err(Error::Value(m)) if m.contains("KTX2")));
        // typeless and X8 formats in a DX10 header
        for (stored, format) in [(27, Format::R8G8B8A8_UNORM), (9, Format::R16G16B16A16_FLOAT), (53, Format::R16_UNORM), (39, Format::R32_FLOAT), (90, Format::B8G8R8A8_UNORM), (88, Format::B8G8R8A8_UNORM), (94, Format::BC6H_UF16)] {
            let mut file = encode(&TextureFile::new(TextureFileDesc::d2(4, 4, format)).unwrap()).unwrap();
            file[HEADER..HEADER + 4].copy_from_slice(&(stored as u32).to_le_bytes());
            let read = decode(&file).unwrap();
            assert_eq!(read.desc().format, format, "DXGI {stored}");
            assert_eq!(read.subresource(0, 0)[3], if stored == 88 { 255 } else { 0 });
        }
        // an unknown DXGI format in a DX10 header
        let mut unknown = encode(&TextureFile::new(TextureFileDesc::d2(1, 1, Format::R8_UNORM)).unwrap()).unwrap();
        unknown[HEADER..HEADER + 4].copy_from_slice(&5000u32.to_le_bytes());
        assert!(message(&unknown).contains("5000"));
    }

    #[test]
    fn damaged_files_are_errors() {
        let file = filled(TextureFileDesc { mips: 3, layers: 6, cube: true, ..TextureFileDesc::d2(4, 4, Format::R8G8B8A8_UNORM) });
        let bytes = encode(&file).unwrap();
        for cut in [0, 3, 100, HEADER, HEADER + 10, bytes.len() - 1] {
            assert!(matches!(decode(&bytes[..cut]), Err(Error::Value(_))), "cut at {cut}");
        }
        for i in 0..HEADER + DX10_HEADER {
            let mut damaged = bytes.clone();
            damaged[i] ^= 0xFF;
            let _ = decode(&damaged);
        }
    }
}
