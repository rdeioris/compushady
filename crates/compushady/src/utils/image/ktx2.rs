//! KTX 2: written without supercompression, read with none, Zstandard or zlib.
//!
//! The levels are stored smallest first; inside a level come the layers, the faces of each and
//! the depth slices of each, which is the order of a `TextureFile` too.

use super::texture_file::{TextureFile, TextureFileDesc};
use crate::{Error, Format, Result, TextureDimension};
use std::io::Read;

pub(super) const MAGIC: [u8; 12] = [0xAB, b'K', b'T', b'X', b' ', b'2', b'0', 0xBB, b'\r', b'\n', 0x1A, b'\n'];

/// Identifier, 9 words, the index of the DFD, key/values and supercompression data.
const HEADER: usize = 12 + 9 * 4 + 4 * 4 + 2 * 8;
const LEVEL_ENTRY: usize = 24;

const SCHEME_NONE: u32 = 0;
const SCHEME_BASIS_LZ: u32 = 1;
const SCHEME_ZSTD: u32 = 2;
const SCHEME_ZLIB: u32 = 3;

fn err(what: impl std::fmt::Display) -> Error {
    Error::Value(format!("KTX2: {what}"))
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Unorm,
    Snorm,
    Uint,
    Sint,
    Float,
}

/// Formats whose channels are whole bytes: VkFormat, channels in memory order, bits, kind, sRGB.
const PLAIN: &[(Format, u32, &str, u8, Kind, bool)] = &[
    (Format::R8_UNORM, 9, "R", 8, Kind::Unorm, false),
    (Format::R8_SNORM, 10, "R", 8, Kind::Snorm, false),
    (Format::R8_UINT, 13, "R", 8, Kind::Uint, false),
    (Format::R8_SINT, 14, "R", 8, Kind::Sint, false),
    (Format::R8G8_UNORM, 16, "RG", 8, Kind::Unorm, false),
    (Format::R8G8_SNORM, 17, "RG", 8, Kind::Snorm, false),
    (Format::R8G8_UINT, 20, "RG", 8, Kind::Uint, false),
    (Format::R8G8_SINT, 21, "RG", 8, Kind::Sint, false),
    (Format::R8G8B8A8_UNORM, 37, "RGBA", 8, Kind::Unorm, false),
    (Format::R8G8B8A8_SNORM, 38, "RGBA", 8, Kind::Snorm, false),
    (Format::R8G8B8A8_UINT, 41, "RGBA", 8, Kind::Uint, false),
    (Format::R8G8B8A8_SINT, 42, "RGBA", 8, Kind::Sint, false),
    (Format::R8G8B8A8_UNORM_SRGB, 43, "RGBA", 8, Kind::Unorm, true),
    (Format::B8G8R8A8_UNORM, 44, "BGRA", 8, Kind::Unorm, false),
    (Format::B8G8R8A8_UNORM_SRGB, 50, "BGRA", 8, Kind::Unorm, true),
    (Format::R16_UNORM, 70, "R", 16, Kind::Unorm, false),
    (Format::R16_SNORM, 71, "R", 16, Kind::Snorm, false),
    (Format::R16_UINT, 74, "R", 16, Kind::Uint, false),
    (Format::R16_SINT, 75, "R", 16, Kind::Sint, false),
    (Format::R16_FLOAT, 76, "R", 16, Kind::Float, false),
    (Format::R16G16_UNORM, 77, "RG", 16, Kind::Unorm, false),
    (Format::R16G16_SNORM, 78, "RG", 16, Kind::Snorm, false),
    (Format::R16G16_UINT, 81, "RG", 16, Kind::Uint, false),
    (Format::R16G16_SINT, 82, "RG", 16, Kind::Sint, false),
    (Format::R16G16_FLOAT, 83, "RG", 16, Kind::Float, false),
    (Format::R16G16B16A16_UNORM, 91, "RGBA", 16, Kind::Unorm, false),
    (Format::R16G16B16A16_SNORM, 92, "RGBA", 16, Kind::Snorm, false),
    (Format::R16G16B16A16_UINT, 95, "RGBA", 16, Kind::Uint, false),
    (Format::R16G16B16A16_SINT, 96, "RGBA", 16, Kind::Sint, false),
    (Format::R16G16B16A16_FLOAT, 97, "RGBA", 16, Kind::Float, false),
    (Format::R32_UINT, 98, "R", 32, Kind::Uint, false),
    (Format::R32_SINT, 99, "R", 32, Kind::Sint, false),
    (Format::R32_FLOAT, 100, "R", 32, Kind::Float, false),
    (Format::R32G32_UINT, 101, "RG", 32, Kind::Uint, false),
    (Format::R32G32_SINT, 102, "RG", 32, Kind::Sint, false),
    (Format::R32G32_FLOAT, 103, "RG", 32, Kind::Float, false),
    (Format::R32G32B32_UINT, 104, "RGB", 32, Kind::Uint, false),
    (Format::R32G32B32_SINT, 105, "RGB", 32, Kind::Sint, false),
    (Format::R32G32B32_FLOAT, 106, "RGB", 32, Kind::Float, false),
    (Format::R32G32B32A32_UINT, 107, "RGBA", 32, Kind::Uint, false),
    (Format::R32G32B32A32_SINT, 108, "RGBA", 32, Kind::Sint, false),
    (Format::R32G32B32A32_FLOAT, 109, "RGBA", 32, Kind::Float, false),
];

/// The other formats: packed 32-bit ones and the BC family. ETC2, EAC and ASTC follow Vulkan's
/// numbering and are computed.
const OTHER: &[(Format, u32)] = &[
    (Format::R10G10B10A2_UNORM, 64),
    (Format::R10G10B10A2_UINT, 68),
    (Format::R11G11B10_FLOAT, 122),
    (Format::R9G9B9E5_SHAREDEXP, 123),
    (Format::BC1_UNORM, 133),
    (Format::BC1_UNORM_SRGB, 134),
    (Format::BC2_UNORM, 135),
    (Format::BC2_UNORM_SRGB, 136),
    (Format::BC3_UNORM, 137),
    (Format::BC3_UNORM_SRGB, 138),
    (Format::BC4_UNORM, 139),
    (Format::BC4_SNORM, 140),
    (Format::BC5_UNORM, 141),
    (Format::BC5_SNORM, 142),
    (Format::BC6H_UF16, 143),
    (Format::BC6H_SF16, 144),
    (Format::BC7_UNORM, 145),
    (Format::BC7_UNORM_SRGB, 146),
];

const ETC_FIRST: u32 = Format::ETC2_R8G8B8_UNORM.0;
const ETC_LAST: u32 = Format::EAC_R11G11_SNORM.0;
const ASTC_FIRST: u32 = Format::ASTC_4X4_UNORM.0;
const ASTC_LAST: u32 = Format::ASTC_12X12_HDR.0;
/// VK_FORMAT_ASTC_4x4_SFLOAT_BLOCK
const VK_ASTC_HDR: u32 = 1_000_066_000;

/// The VkFormat number of `format`.
pub(super) fn vk_format(format: Format) -> Option<u32> {
    if let Some(p) = PLAIN.iter().find(|p| p.0 == format) {
        return Some(p.1);
    }
    if let Some(o) = OTHER.iter().find(|o| o.0 == format) {
        return Some(o.1);
    }
    match format.0 {
        v @ ETC_FIRST..=ETC_LAST => Some(147 + v - ETC_FIRST),
        v @ ASTC_FIRST..=ASTC_LAST => {
            let (size, variant) = ((v - ASTC_FIRST) / 4, (v - ASTC_FIRST) % 4);
            match variant {
                0 | 1 => Some(157 + size * 2 + variant),
                2 => Some(VK_ASTC_HDR + size),
                _ => None,
            }
        }
        _ => None,
    }
}

fn format_of(vk: u32) -> Option<Format> {
    match vk {
        // BC1 without the 1-bit alpha: the same blocks
        131 => Some(Format::BC1_UNORM),
        132 => Some(Format::BC1_UNORM_SRGB),
        _ => Format::ALL.iter().copied().find(|f| vk_format(*f) == Some(vk)),
    }
}

// Data format descriptor: colour models, channels and sample qualifiers
const MODEL_RGBSDA: u8 = 1;
const MODEL_BC1A: u8 = 128;
const MODEL_ETC2: u8 = 161;
const MODEL_ASTC: u8 = 162;
const PRIMARIES_BT709: u8 = 1;
const TRANSFER_LINEAR: u8 = 1;
const TRANSFER_SRGB: u8 = 2;
const CHANNEL_ALPHA: u8 = 15;
const Q_LINEAR: u8 = 0x10;
const Q_EXPONENT: u8 = 0x20;
const Q_SIGNED: u8 = 0x40;
const Q_FLOAT: u8 = 0x80;
const ONE: u32 = 0x3F80_0000;
const MINUS_ONE: u32 = 0xBF80_0000;

struct Sample {
    offset: u16,
    bits: u16,
    channel: u8,
    lower: u32,
    upper: u32,
}

fn sample(offset: u16, bits: u16, channel: u8, lower: u32, upper: u32) -> Sample {
    Sample { offset, bits, channel, lower, upper }
}

/// Colour model, sRGB transfer and samples of `format`.
fn describe(format: Format) -> (u8, bool, Vec<Sample>) {
    if let Some(&(_, _, channels, bits, kind, srgb)) = PLAIN.iter().find(|p| p.0 == format) {
        let bits = bits as u16;
        let samples = channels
            .bytes()
            .enumerate()
            .map(|(i, c)| {
                let id = match c {
                    b'R' => 0,
                    b'G' => 1,
                    b'B' => 2,
                    _ => CHANNEL_ALPHA,
                };
                let max = |b: u16| if b >= 32 { u32::MAX } else { (1u32 << b) - 1 };
                let (q, lower, upper) = match kind {
                    Kind::Unorm => (0, 0, max(bits)),
                    Kind::Snorm => (Q_SIGNED, (max(bits - 1) as i32).wrapping_neg() as u32, max(bits - 1)),
                    Kind::Uint => (0, 0, 1),
                    Kind::Sint => (Q_SIGNED, -1i32 as u32, 1),
                    Kind::Float => (Q_SIGNED | Q_FLOAT, MINUS_ONE, ONE),
                };
                // the alpha of an sRGB format is linear
                let q = if srgb && id == CHANNEL_ALPHA { q | Q_LINEAR } else { q };
                sample(i as u16 * bits, bits, id | q, lower, upper)
            })
            .collect();
        return (MODEL_RGBSDA, srgb, samples);
    }
    let block = |channel: u8, offset: u16, bits: u16| sample(offset, bits, channel, 0, u32::MAX);
    let signed = |channel: u8, offset: u16, bits: u16| sample(offset, bits, channel | Q_SIGNED, i32::MIN as u32, i32::MAX as u32);
    let srgb = format.name().is_some_and(|n| n.ends_with("_SRGB"));
    let alpha = CHANNEL_ALPHA | if srgb { Q_LINEAR } else { 0 };
    let (model, samples) = match format {
        Format::R10G10B10A2_UNORM => (MODEL_RGBSDA, vec![sample(0, 10, 0, 0, 1023), sample(10, 10, 1, 0, 1023), sample(20, 10, 2, 0, 1023), sample(30, 2, CHANNEL_ALPHA, 0, 3)]),
        Format::R10G10B10A2_UINT => (MODEL_RGBSDA, vec![sample(0, 10, 0, 0, 1), sample(10, 10, 1, 0, 1), sample(20, 10, 2, 0, 1), sample(30, 2, CHANNEL_ALPHA, 0, 1)]),
        // a mantissa and a 5-bit exponent (biased by 15) for each channel
        Format::R11G11B10_FLOAT => (
            MODEL_RGBSDA,
            [(0u16, 6u16, 0u8), (11, 6, 1), (22, 5, 2)]
                .into_iter()
                .flat_map(|(at, mantissa, c)| [sample(at, mantissa, c, 0, (1 << mantissa) - 1), sample(at + mantissa, 5, c | Q_EXPONENT, 15, 31)])
                .collect(),
        ),
        // three 9-bit mantissas sharing the exponent in the top 5 bits
        Format::R9G9B9E5_SHAREDEXP => (MODEL_RGBSDA, (0..3u8).flat_map(|c| [sample(c as u16 * 9, 9, c, 0, 8448), sample(27, 5, c | Q_EXPONENT, 15, 31)]).collect()),
        // channel 1 of the BC1A model: blocks may have 1-bit alpha
        Format::BC1_UNORM | Format::BC1_UNORM_SRGB => (MODEL_BC1A, vec![block(1, 0, 64)]),
        Format::BC2_UNORM | Format::BC2_UNORM_SRGB => (MODEL_BC1A + 1, vec![block(alpha, 0, 64), block(0, 64, 64)]),
        Format::BC3_UNORM | Format::BC3_UNORM_SRGB => (MODEL_BC1A + 2, vec![block(alpha, 0, 64), block(0, 64, 64)]),
        Format::BC4_UNORM => (MODEL_BC1A + 3, vec![block(0, 0, 64)]),
        Format::BC4_SNORM => (MODEL_BC1A + 3, vec![signed(0, 0, 64)]),
        Format::BC5_UNORM => (MODEL_BC1A + 4, vec![block(0, 0, 64), block(1, 64, 64)]),
        Format::BC5_SNORM => (MODEL_BC1A + 4, vec![signed(0, 0, 64), signed(1, 64, 64)]),
        Format::BC6H_UF16 => (MODEL_BC1A + 5, vec![sample(0, 128, Q_FLOAT, 0, ONE)]),
        Format::BC6H_SF16 => (MODEL_BC1A + 5, vec![sample(0, 128, Q_FLOAT | Q_SIGNED, MINUS_ONE, ONE)]),
        Format::BC7_UNORM | Format::BC7_UNORM_SRGB => (MODEL_BC1A + 6, vec![block(0, 0, 128)]),
        // ETC2 channels: 0 R, 1 G, 2 colour, 15 alpha
        Format::ETC2_R8G8B8_UNORM | Format::ETC2_R8G8B8_UNORM_SRGB => (MODEL_ETC2, vec![block(2, 0, 64)]),
        // punch-through alpha lives in the colour block
        Format::ETC2_R8G8B8A1_UNORM | Format::ETC2_R8G8B8A1_UNORM_SRGB => (MODEL_ETC2, vec![block(2, 0, 64), block(alpha, 0, 64)]),
        Format::ETC2_R8G8B8A8_UNORM | Format::ETC2_R8G8B8A8_UNORM_SRGB => (MODEL_ETC2, vec![block(alpha, 0, 64), block(2, 64, 64)]),
        Format::EAC_R11_UNORM => (MODEL_ETC2, vec![block(0, 0, 64)]),
        Format::EAC_R11_SNORM => (MODEL_ETC2, vec![signed(0, 0, 64)]),
        Format::EAC_R11G11_UNORM => (MODEL_ETC2, vec![block(0, 0, 64), block(1, 64, 64)]),
        Format::EAC_R11G11_SNORM => (MODEL_ETC2, vec![signed(0, 0, 64), signed(1, 64, 64)]),
        // ASTC
        f if f.0 % 4 == 2 => (MODEL_ASTC, vec![sample(0, 128, Q_FLOAT | Q_SIGNED, MINUS_ONE, ONE)]),
        _ => (MODEL_ASTC, vec![block(0, 0, 128)]),
    };
    (model, srgb, samples)
}

/// The data format descriptor: its total size, then one basic descriptor block.
fn dfd(format: Format) -> Vec<u8> {
    let (model, srgb, samples) = describe(format);
    let block = 24 + 16 * samples.len();
    let (bw, bh) = format.block_extent();
    let mut out = Vec::with_capacity(4 + block);
    out.extend_from_slice(&(4 + block as u32).to_le_bytes());
    // vendor 0 (Khronos), descriptor type 0 (basic format)
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&(block as u16).to_le_bytes());
    // straight alpha: no flags
    out.extend_from_slice(&[model, PRIMARIES_BT709, if srgb { TRANSFER_SRGB } else { TRANSFER_LINEAR }, 0]);
    out.extend_from_slice(&[bw as u8 - 1, bh as u8 - 1, 0, 0]);
    out.extend_from_slice(&[format.block_size().unwrap_or(0) as u8, 0, 0, 0, 0, 0, 0, 0]);
    for s in samples {
        out.extend_from_slice(&s.offset.to_le_bytes());
        out.push((s.bits - 1) as u8);
        out.push(s.channel);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&s.lower.to_le_bytes());
        out.extend_from_slice(&s.upper.to_le_bytes());
    }
    out
}

/// The size of the type an other-endian reader swaps.
fn type_size(format: Format) -> u32 {
    match PLAIN.iter().find(|p| p.0 == format) {
        Some(p) => p.3 as u32 / 8,
        None if format.is_compressed() => 1,
        None => 4,
    }
}

fn key_value(key: &str, value: &[u8]) -> Vec<u8> {
    let mut out = ((key.len() + 1 + value.len()) as u32).to_le_bytes().to_vec();
    out.extend_from_slice(key.as_bytes());
    out.push(0);
    out.extend_from_slice(value);
    out.resize(out.len().next_multiple_of(4), 0);
    out
}

pub(super) fn encode(file: &TextureFile) -> Result<Vec<u8>> {
    write(file, SCHEME_NONE, |level| level.to_vec())
}

/// `pack` supercompresses a level (the identity for scheme 0).
fn write(file: &TextureFile, scheme: u32, pack: impl Fn(&[u8]) -> Vec<u8>) -> Result<Vec<u8>> {
    let d = file.desc();
    let vk = vk_format(d.format).ok_or_else(|| Error::Value(format!("KTX2 has no {} format", d.format.name().unwrap_or("such"))))?;
    let dfd = dfd(d.format);
    let orientation: &[u8] = match d.dimension {
        TextureDimension::D1 => b"r\0",
        TextureDimension::D2 => b"rd\0",
        TextureDimension::D3 => b"rdi\0",
    };
    // keys sorted, as the specification asks
    let mut kvd = key_value("KTXorientation", orientation);
    kvd.extend(key_value("KTXwriter", b"compushady\0"));
    let levels: Vec<Vec<u8>> = (0..d.mips).map(|m| pack(file.mip(m))).collect();
    let index = HEADER + LEVEL_ENTRY * d.mips as usize;
    let mut out = Vec::with_capacity(index + dfd.len() + kvd.len() + levels.iter().map(|l| l.len() + 16).sum::<usize>());
    out.extend_from_slice(&MAGIC);
    let array = if d.cube { d.layers / 6 } else { d.layers };
    let words = [
        vk,
        type_size(d.format),
        d.width,
        if d.dimension == TextureDimension::D1 { 0 } else { d.height },
        if d.dimension == TextureDimension::D3 { d.depth } else { 0 },
        // 0: not an array
        if array > 1 { array } else { 0 },
        if d.cube { 6 } else { 1 },
        d.mips,
        scheme,
        index as u32,
        dfd.len() as u32,
        (index + dfd.len()) as u32,
        kvd.len() as u32,
    ];
    words.iter().for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
    // no supercompression global data, and the level index filled in below
    out.resize(index, 0);
    out.extend_from_slice(&dfd);
    out.extend_from_slice(&kvd);
    // smallest level first, each aligned to the least common multiple of 4 and the block size
    let align = if scheme != SCHEME_NONE {
        1
    } else {
        match d.format.block_size().unwrap_or(4) as usize {
            n if n % 4 == 0 => n,
            n if n % 2 == 0 => n * 2,
            n => n * 4,
        }
    };
    for mip in (0..d.mips).rev() {
        out.resize(out.len().next_multiple_of(align), 0);
        let entry = HEADER + LEVEL_ENTRY * mip as usize;
        let data = &levels[mip as usize];
        let at = out.len() as u64;
        out[entry..entry + 8].copy_from_slice(&at.to_le_bytes());
        out[entry + 8..entry + 16].copy_from_slice(&(data.len() as u64).to_le_bytes());
        out[entry + 16..entry + 24].copy_from_slice(&(file.mip(mip).len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    Ok(out)
}

/// Refuse an orientation other than the default (right, down, in): the texels would need flipping.
fn check_orientation(kvd: &[u8]) -> Result<()> {
    let mut rest = kvd;
    while rest.len() >= 4 {
        let len = u32::from_le_bytes(rest[..4].try_into().unwrap()) as usize;
        let Some(entry) = len.checked_add(4).and_then(|end| rest.get(4..end)) else { break };
        if let Some(value) = entry.strip_prefix(b"KTXorientation\0") {
            let value = value.strip_suffix(b"\0").unwrap_or(value);
            if !b"rdi".starts_with(value) {
                return Err(err(format!("orientation '{}' is not supported (only right, down, in)", String::from_utf8_lossy(value))));
            }
        }
        rest = rest.get((4 + len).next_multiple_of(4)..).unwrap_or(&[]);
    }
    Ok(())
}

pub(super) fn decode(data: &[u8]) -> Result<TextureFile> {
    if data.len() < HEADER || data[..12] != MAGIC {
        return Err(err("truncated file"));
    }
    let word = |i: usize| u32::from_le_bytes(data[12 + i * 4..16 + i * 4].try_into().unwrap());
    let (vk, width, height, depth, array, faces, levels, scheme) = (word(0), word(2), word(3), word(4), word(5), word(6), word(7), word(8));
    match scheme {
        SCHEME_NONE | SCHEME_ZSTD | SCHEME_ZLIB => {}
        SCHEME_BASIS_LZ => return Err(err("BasisLZ supercompression (Basis Universal) is not supported")),
        n => return Err(err(format!("unknown supercompression scheme {n}"))),
    }
    if vk == 0 {
        return Err(err("no VkFormat: Basis Universal (UASTC) textures are not supported"));
    }
    let format = format_of(vk).ok_or_else(|| err(format!("VkFormat {vk} is not supported")))?;
    if faces != 1 && faces != 6 {
        return Err(err(format!("{faces} faces: a texture has 1 or 6")));
    }
    let desc = TextureFileDesc {
        dimension: if depth > 0 {
            TextureDimension::D3
        } else if height > 0 {
            TextureDimension::D2
        } else {
            TextureDimension::D1
        },
        format,
        width,
        height: height.max(1),
        depth: depth.max(1),
        layers: array.max(1).checked_mul(faces).ok_or_else(|| err("too many layers"))?,
        // 0 asks the reader to generate the mips: there is one level in the file
        mips: levels.max(1),
        cube: faces == 6,
    };
    TextureFile::size_of(&desc).map_err(err)?;
    let (kvd_at, kvd_len) = (word(11) as usize, word(12) as usize);
    if kvd_len > 0 {
        check_orientation(kvd_at.checked_add(kvd_len).and_then(|end| data.get(kvd_at..end)).ok_or_else(|| err("truncated file"))?)?;
    }
    let index = data.get(HEADER..HEADER + LEVEL_ENTRY * desc.mips as usize).ok_or_else(|| err("truncated file"))?;
    // grown level by level: a file cannot make this allocate more than it decodes to
    let mut texels = Vec::new();
    for mip in 0..desc.mips {
        let entry = &index[mip as usize * LEVEL_ENTRY..][..LEVEL_ENTRY];
        let field = |i: usize| u64::from_le_bytes(entry[i * 8..i * 8 + 8].try_into().unwrap());
        let expected = desc.subresource_size(mip) * desc.layers as u64;
        let stored = usize::try_from(field(0))
            .ok()
            .zip(usize::try_from(field(1)).ok())
            .and_then(|(at, len)| data.get(at..at.checked_add(len)?))
            .ok_or_else(|| err(format!("truncated file: level {mip} is not all there")))?;
        if scheme == SCHEME_NONE {
            if stored.len() as u64 != expected {
                return Err(err(format!("level {mip} is {} bytes, {expected} expected", stored.len())));
            }
            texels.extend_from_slice(stored);
            continue;
        }
        let before = texels.len();
        // one byte more than expected, to tell a level that is too long
        let read = if scheme == SCHEME_ZSTD {
            let decoder = ruzstd::decoding::StreamingDecoder::new(stored).map_err(|e| err(format!("level {mip}: {e}")))?;
            decoder.take(expected + 1).read_to_end(&mut texels)
        } else {
            flate2::read::ZlibDecoder::new(stored).take(expected + 1).read_to_end(&mut texels)
        };
        read.map_err(|e| err(format!("level {mip}: {e}")))?;
        if (texels.len() - before) as u64 != expected {
            return Err(err(format!("level {mip} does not decompress to the {expected} bytes expected")));
        }
    }
    TextureFile::from_data(desc, texels)
}

#[cfg(test)]
mod tests {
    use super::super::texture_file::tests::{filled, shapes};
    use super::*;

    fn d2(width: u32, height: u32, format: Format) -> TextureFileDesc {
        TextureFileDesc::d2(width, height, format)
    }

    #[test]
    fn round_trips() {
        let mut all = shapes();
        all.extend([
            TextureFileDesc { mips: 3, ..d2(12, 8, Format::ETC2_R8G8B8A8_UNORM_SRGB) },
            d2(8, 8, Format::EAC_R11_SNORM),
            TextureFileDesc { mips: 2, layers: 6, cube: true, ..d2(12, 12, Format::ASTC_6X6_UNORM) },
            d2(10, 5, Format::ASTC_10X5_HDR),
            d2(2, 2, Format::R11G11B10_FLOAT),
            d2(2, 2, Format::R9G9B9E5_SHAREDEXP),
        ]);
        for desc in all {
            let file = filled(desc);
            let bytes = encode(&file).unwrap();
            assert_eq!(decode(&bytes).unwrap(), file, "{desc:?}");
        }
    }

    #[test]
    fn every_format_has_its_own_number_and_descriptor() {
        let mut seen = std::collections::HashSet::new();
        for &format in Format::ALL {
            let storable = format.block_size().is_some() && format.planes().is_empty() && !format.is_depth() && !format.has_stencil();
            let Some(vk) = vk_format(format) else {
                assert!(!storable, "{format:?}");
                continue;
            };
            assert!(storable && seen.insert(vk), "{format:?}");
            assert_eq!(format_of(vk), Some(format));
            let d = dfd(format);
            assert_eq!(u32::from_le_bytes(d[..4].try_into().unwrap()) as usize, d.len());
            assert_eq!(d.len() % 4, 0);
            assert_eq!(d[20] as u32, format.block_size().unwrap(), "{format:?}");
            // the samples of an uncompressed format cover its texel
            if !format.is_compressed() {
                let bits = d[28..].chunks_exact(16).map(|s| u16::from_le_bytes([s[0], s[1]]) as u32 + s[2] as u32 + 1).max().unwrap();
                assert_eq!(bits, format.block_size().unwrap() * 8, "{format:?}");
            }
        }
        assert_eq!((format_of(131), format_of(132)), (Some(Format::BC1_UNORM), Some(Format::BC1_UNORM_SRGB)));
        assert_eq!(vk_format(Format::ASTC_12X12_UNORM_SRGB), Some(184));
        assert_eq!(vk_format(Format::ASTC_12X12_HDR), Some(1_000_066_013));
        assert_eq!(vk_format(Format::EAC_R11G11_SNORM), Some(156));
    }

    #[test]
    fn the_header_says_what_the_texture_is() {
        let words = |b: &[u8]| (0..9).map(|i| u32::from_le_bytes(b[12 + i * 4..16 + i * 4].try_into().unwrap())).collect::<Vec<_>>();
        // format, type size, width, height, depth, layers, faces, levels, scheme
        let cube = encode(&filled(TextureFileDesc { mips: 2, layers: 6, cube: true, ..d2(4, 4, Format::R16G16B16A16_FLOAT) })).unwrap();
        assert_eq!(words(&cube), [97, 2, 4, 4, 0, 0, 6, 2, 0]);
        let array = encode(&filled(TextureFileDesc { layers: 3, ..d2(4, 4, Format::BC7_UNORM) })).unwrap();
        assert_eq!(words(&array), [145, 1, 4, 4, 0, 3, 1, 1, 0]);
        let volume = encode(&filled(TextureFileDesc { dimension: TextureDimension::D3, depth: 2, ..d2(4, 4, Format::R10G10B10A2_UNORM) })).unwrap();
        assert_eq!(words(&volume), [64, 4, 4, 4, 2, 0, 1, 1, 0]);
        let line = encode(&filled(TextureFileDesc { dimension: TextureDimension::D1, ..d2(4, 1, Format::R8_UNORM) })).unwrap();
        assert_eq!(words(&line), [9, 1, 4, 0, 0, 0, 1, 1, 0]);
    }

    #[test]
    fn levels_are_stored_smallest_first_and_aligned() {
        let file = filled(TextureFileDesc { mips: 3, ..d2(5, 3, Format::R32G32B32_FLOAT) });
        let bytes = encode(&file).unwrap();
        let entry = |mip: usize, i: usize| u64::from_le_bytes(bytes[HEADER + mip * LEVEL_ENTRY + i * 8..][..8].try_into().unwrap()) as usize;
        assert!(entry(2, 0) < entry(1, 0) && entry(1, 0) < entry(0, 0));
        for mip in 0..3 {
            assert_eq!(entry(mip, 0) % 12, 0);
            assert_eq!(entry(mip, 1), entry(mip, 2));
            assert_eq!(&bytes[entry(mip, 0)..][..entry(mip, 1)], file.subresource(mip as u32, 0));
        }
        assert_eq!(entry(0, 0) + entry(0, 1), bytes.len());
        let small = encode(&filled(TextureFileDesc { mips: 2, ..d2(3, 1, Format::R8_UNORM) })).unwrap();
        let at = |mip: usize| u64::from_le_bytes(small[HEADER + mip * LEVEL_ENTRY..][..8].try_into().unwrap());
        assert_eq!((at(0) % 4, at(1) % 4), (0, 0));
    }

    fn zlib(level: &[u8]) -> Vec<u8> {
        use std::io::Write;
        let mut e = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        e.write_all(level).unwrap();
        e.finish().unwrap()
    }

    fn zstd(level: &[u8]) -> Vec<u8> {
        ruzstd::encoding::compress_to_vec(level, ruzstd::encoding::CompressionLevel::Fastest)
    }

    #[test]
    fn supercompressed_files() {
        let desc = TextureFileDesc { mips: 5, layers: 2, ..d2(32, 16, Format::R8G8B8A8_UNORM) };
        let mut file = TextureFile::new(desc).unwrap();
        for mip in 0..5 {
            for layer in 0..2 {
                file.subresource_mut(mip, layer).iter_mut().enumerate().for_each(|(i, b)| *b = (i / 16) as u8 + layer as u8);
            }
        }
        let plain = encode(&file).unwrap();
        for (scheme, pack) in [(SCHEME_ZLIB, zlib as fn(&[u8]) -> Vec<u8>), (SCHEME_ZSTD, zstd)] {
            let bytes = write(&file, scheme, pack).unwrap();
            assert!(bytes.len() < plain.len(), "scheme {scheme}");
            assert_eq!(decode(&bytes).unwrap(), file, "scheme {scheme}");
            // levels that decompress to more, or less, than the header's size asks for
            for width in [16u32, 64] {
                let mut wrong = bytes.clone();
                wrong[12 + 2 * 4..12 + 3 * 4].copy_from_slice(&width.to_le_bytes());
                assert!(matches!(decode(&wrong), Err(Error::Value(m)) if m.contains("decompress")), "scheme {scheme}, width {width}");
            }
            // a damaged stream
            let at = u64::from_le_bytes(bytes[HEADER..HEADER + 8].try_into().unwrap()) as usize;
            let mut damaged = bytes.clone();
            damaged[at..at + 8].fill(0xA5);
            assert!(matches!(decode(&damaged), Err(Error::Value(_))), "scheme {scheme}");
        }
    }

    fn message(bytes: &[u8]) -> String {
        match decode(bytes) {
            Err(Error::Value(m)) => m,
            other => panic!("{other:?}"),
        }
    }

    fn patched(word: usize, value: u32) -> Vec<u8> {
        let mut bytes = encode(&filled(TextureFileDesc { mips: 2, ..d2(4, 4, Format::R8G8B8A8_UNORM) })).unwrap();
        bytes[12 + word * 4..16 + word * 4].copy_from_slice(&value.to_le_bytes());
        bytes
    }

    #[test]
    fn refusals() {
        assert!(message(&patched(8, 1)).contains("BasisLZ"));
        assert!(message(&patched(8, 7)).contains("scheme 7"));
        assert!(message(&patched(0, 0)).contains("Basis Universal"));
        // VK_FORMAT_R8G8B8_UNORM: three bytes per texel
        assert!(message(&patched(0, 23)).contains("VkFormat 23"));
        assert!(message(&patched(6, 3)).contains("faces"));
        assert!(message(&patched(7, 9)).contains("mips"));
        assert!(message(&patched(2, 8)).contains("expected"));
        assert!(message(&patched(2, u32::MAX)).contains("KTX2"));
        let bytes = encode(&filled(d2(4, 4, Format::R8_UNORM))).unwrap();
        let at = bytes.windows(3).position(|w| w == b"rd\0").unwrap();
        let mut flipped = bytes.clone();
        flipped[at + 1] = b'u';
        assert!(message(&flipped).contains("orientation 'ru'"));
        let nv12 = TextureFile::new(d2(4, 4, Format::NV12));
        assert!(nv12.is_err());
    }

    #[test]
    fn damaged_files_are_errors() {
        let file = filled(TextureFileDesc { mips: 3, layers: 6, cube: true, ..d2(4, 4, Format::R8G8B8A8_UNORM) });
        let bytes = encode(&file).unwrap();
        for cut in [0, 11, 50, HEADER, HEADER + 30, bytes.len() - 1] {
            assert!(matches!(decode(&bytes[..cut]), Err(Error::Value(_))), "cut at {cut}");
        }
        let texels = u64::from_le_bytes(bytes[HEADER + 2 * LEVEL_ENTRY..][..8].try_into().unwrap()) as usize;
        for i in 0..texels {
            let mut damaged = bytes.clone();
            damaged[i] ^= 0xFF;
            let _ = decode(&damaged);
        }
    }
}
