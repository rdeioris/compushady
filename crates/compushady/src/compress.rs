//! Block compression on the GPU: a compute shader that encodes each 4x4 block of a texture
//! (`Device::compress_texture`). Fast encoders, of the kind games run on textures made at run
//! time: endpoints from the block's bounding box, one mode a format.

use crate::{BufferDesc, ComputeDesc, CopyRegion, Device, Error, Format, Plane, Result, Texture, TextureDesc, TextureDimension, ViewDesc};

#[cfg(feature = "naga")]
const SOURCE: &str = r#"
struct P { size: vec2<u32>, row_words: u32, srgb: u32 }
var<immediate> p: P;
@group(0) @binding(1024) var src: texture_2d<f32>;
@group(0) @binding(2048) var<storage, read_write> out: array<u32>;

// The texels of a block as the bytes the format stores, 0 to 255 (the edge repeated past it).
fn load(block: vec2<u32>) -> array<vec4<f32>, 16> {
    var t: array<vec4<f32>, 16>;
    for (var i = 0u; i < 16u; i++) {
        let xy = min(block * 4u + vec2<u32>(i & 3u, i >> 2u), p.size - vec2<u32>(1u));
        var c = clamp(textureLoad(src, vec2<i32>(xy), 0), vec4<f32>(0.0), vec4<f32>(1.0));
        if (p.srgb != 0u) {
            let lo = c.rgb * 12.92;
            let hi = 1.055 * pow(c.rgb, vec3<f32>(1.0 / 2.4)) - 0.055;
            c = vec4<f32>(select(hi, lo, c.rgb <= vec3<f32>(0.0031308)), c.a);
        }
        t[i] = round(c * 255.0);
    }
    return t;
}

// `value` (already no wider than its field) at bit `pos` of a 128 bit block.
fn put(b: ptr<function, array<u32, 4>>, pos: u32, value: u32) {
    let w = pos >> 5u;
    let s = pos & 31u;
    (*b)[w] |= value << s;
    if (s != 0u && w < 3u) {
        (*b)[w + 1u] |= value >> (32u - s);
    }
}

fn store(block: vec2<u32>, b: array<u32, 4>, words: u32) {
    let at = block.y * p.row_words + block.x * words;
    for (var i = 0u; i < words; i++) {
        out[at + i] = b[i];
    }
}

// The two ends of the bounding box's diagonal that follows the texels: each channel runs with
// or against the channel of the widest range.
struct Ends { a: vec4<f32>, b: vec4<f32> }
fn diagonal(t: array<vec4<f32>, 16>, mask: vec4<f32>) -> Ends {
    var lo = t[0];
    var hi = t[0];
    for (var i = 1u; i < 16u; i++) {
        lo = min(lo, t[i]);
        hi = max(hi, t[i]);
    }
    let range = (hi - lo) * mask;
    var k = 0u;
    for (var c = 1u; c < 4u; c++) {
        if (range[c] > range[k]) { k = c; }
    }
    let center = (lo + hi) * 0.5;
    var cov = vec4<f32>(0.0);
    for (var i = 0u; i < 16u; i++) {
        let d = t[i] - center;
        cov += d * d[k];
    }
    let against = cov < vec4<f32>(0.0);
    return Ends(select(lo, hi, against), select(hi, lo, against));
}

// Where each texel falls between two colours, 0 to 1.
fn along(c: vec4<f32>, a: vec4<f32>, b: vec4<f32>, mask: vec4<f32>) -> f32 {
    let axis = (b - a) * mask;
    let len = dot(axis, axis);
    if (len == 0.0) { return 0.0; }
    return clamp(dot((c - a) * mask, axis) / len, 0.0, 1.0);
}

fn to565(c: vec4<f32>) -> u32 {
    let q = vec3<u32>(round(c.rgb * vec3<f32>(31.0, 63.0, 31.0) / 255.0));
    return (q.r << 11u) | (q.g << 5u) | q.b;
}
fn from565(v: u32) -> vec4<f32> {
    let r = (v >> 11u) & 31u;
    let g = (v >> 5u) & 63u;
    let b = v & 31u;
    return vec4<f32>(f32((r << 3u) | (r >> 2u)), f32((g << 2u) | (g >> 4u)), f32((b << 3u) | (b >> 2u)), 255.0);
}

// A BC1 colour block (four colours, no transparency) at bit `at`.
fn bc1_block(b: ptr<function, array<u32, 4>>, at: u32, t: array<vec4<f32>, 16>) {
    let rgb = vec4<f32>(1.0, 1.0, 1.0, 0.0);
    let ends = diagonal(t, rgb);
    // Inset: the interpolated colours then sit nearer the texels.
    let inset = max((abs(ends.b - ends.a)) / 16.0 - vec4<f32>(0.5), vec4<f32>(0.0)) * sign(ends.b - ends.a);
    var c0 = to565(ends.b - inset);
    var c1 = to565(ends.a + inset);
    if (c0 < c1) {
        let swap = c0;
        c0 = c1;
        c1 = swap;
    }
    put(b, at, c0);
    put(b, at + 16u, c1);
    if (c0 == c1) { return; }
    let d0 = from565(c0);
    let d1 = from565(c1);
    // Indices 0 and 1 are the ends, 2 and 3 the thirds between them.
    let order = array<u32, 4>(0u, 2u, 3u, 1u);
    for (var i = 0u; i < 16u; i++) {
        let q = u32(round(along(t[i], d0, d1, rgb) * 3.0));
        put(b, at + 32u + 2u * i, order[q]);
    }
}

// A BC4 block (eight values) of channel `channel` at bit `at`.
fn bc4_block(b: ptr<function, array<u32, 4>>, at: u32, t: array<vec4<f32>, 16>, channel: u32) {
    var lo = t[0][channel];
    var hi = lo;
    for (var i = 1u; i < 16u; i++) {
        lo = min(lo, t[i][channel]);
        hi = max(hi, t[i][channel]);
    }
    put(b, at, u32(hi));
    put(b, at + 8u, u32(lo));
    if (hi == lo) { return; }
    for (var i = 0u; i < 16u; i++) {
        // 0 is the high end, 7 the low end; indices 0 and 1 are the ends, 2 to 7 between them.
        let q = u32(round((hi - t[i][channel]) / (hi - lo) * 7.0));
        var index = q + 1u;
        if (q == 0u) { index = 0u; }
        if (q == 7u) { index = 1u; }
        put(b, at + 16u + 3u * i, index);
    }
}

fn blocks() -> vec2<u32> {
    return (p.size + vec2<u32>(3u)) / 4u;
}

@compute @workgroup_size(8, 8)
fn bc1(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    var b: array<u32, 4>;
    bc1_block(&b, 0u, load(id.xy));
    store(id.xy, b, 2u);
}

@compute @workgroup_size(8, 8)
fn bc3(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    var b: array<u32, 4>;
    let t = load(id.xy);
    bc4_block(&b, 0u, t, 3u);
    bc1_block(&b, 64u, t);
    store(id.xy, b, 4u);
}

@compute @workgroup_size(8, 8)
fn bc4(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    var b: array<u32, 4>;
    bc4_block(&b, 0u, load(id.xy), 0u);
    store(id.xy, b, 2u);
}

@compute @workgroup_size(8, 8)
fn bc5(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    var b: array<u32, 4>;
    let t = load(id.xy);
    bc4_block(&b, 0u, t, 0u);
    bc4_block(&b, 64u, t, 1u);
    store(id.xy, b, 4u);
}

// A BC7 endpoint: seven bits a channel and one low bit shared by the four.
fn bc7_end(e: vec4<f32>) -> vec4<f32> {
    let even = clamp(round(e / 2.0), vec4<f32>(0.0), vec4<f32>(127.0)) * 2.0;
    let odd = clamp(round((e - 1.0) / 2.0), vec4<f32>(0.0), vec4<f32>(127.0)) * 2.0 + 1.0;
    let de = abs(even - e);
    let dodd = abs(odd - e);
    if (de.x + de.y + de.z + de.w <= dodd.x + dodd.y + dodd.z + dodd.w) { return even; }
    return odd;
}

// BC7 mode 6: one pair of RGBA endpoints, four bit indices.
@compute @workgroup_size(8, 8)
fn bc7(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    let all = vec4<f32>(1.0);
    let t = load(id.xy);
    let ends = diagonal(t, all);
    var e0 = bc7_end(ends.a);
    var e1 = bc7_end(ends.b);
    var index: array<u32, 16>;
    for (var i = 0u; i < 16u; i++) {
        index[i] = u32(round(along(t[i], e0, e1, all) * 15.0));
    }
    // The first index has no top bit.
    if (index[0] >= 8u) {
        let swap = e0;
        e0 = e1;
        e1 = swap;
        for (var i = 0u; i < 16u; i++) {
            index[i] = 15u - index[i];
        }
    }
    var b: array<u32, 4>;
    put(&b, 0u, 64u);
    let q0 = vec4<u32>(e0);
    let q1 = vec4<u32>(e1);
    for (var c = 0u; c < 4u; c++) {
        put(&b, 7u + 14u * c, q0[c] >> 1u);
        put(&b, 14u + 14u * c, q1[c] >> 1u);
    }
    put(&b, 63u, q0.x & 1u);
    put(&b, 64u, q1.x & 1u);
    put(&b, 65u, index[0]);
    for (var i = 1u; i < 16u; i++) {
        put(&b, 64u + 4u * i, index[i]);
    }
    store(id.xy, b, 4u);
}

// ASTC 4x4: one partition, RGBA endpoints of eight bits (mode 12), a 4x4 grid of two bit
// weights.
@compute @workgroup_size(8, 8)
fn astc(@builtin(global_invocation_id) id: vec3<u32>) {
    if (any(id.xy >= blocks())) { return; }
    let all = vec4<f32>(1.0);
    let t = load(id.xy);
    let ends = diagonal(t, all);
    var e0 = ends.a;
    var e1 = ends.b;
    // The second endpoint is the brighter (otherwise a decoder takes the pair as swapped and
    // blue-contracted).
    if (e1.r + e1.g + e1.b < e0.r + e0.g + e0.b) {
        let swap = e0;
        e0 = e1;
        e1 = swap;
    }
    var b: array<u32, 4>;
    put(&b, 0u, 0x42u);
    put(&b, 13u, 12u);
    let q0 = vec4<u32>(e0);
    let q1 = vec4<u32>(e1);
    for (var c = 0u; c < 4u; c++) {
        put(&b, 17u + 16u * c, q0[c]);
        put(&b, 25u + 16u * c, q1[c]);
    }
    // Weights fill the block from its last bit down, each with its low bit first.
    for (var i = 0u; i < 16u; i++) {
        let w = u32(round(along(t[i], e0, e1, all) * 3.0));
        put(&b, 127u - 2u * i, w & 1u);
        put(&b, 126u - 2u * i, w >> 1u);
    }
    store(id.xy, b, 4u);
}
"#;

/// The entry point of `format`'s encoder.
fn entry(format: Format) -> Option<&'static str> {
    Some(match format {
        Format::BC1_UNORM | Format::BC1_UNORM_SRGB => "bc1",
        Format::BC3_UNORM | Format::BC3_UNORM_SRGB => "bc3",
        Format::BC4_UNORM => "bc4",
        Format::BC5_UNORM => "bc5",
        Format::BC7_UNORM | Format::BC7_UNORM_SRGB => "bc7",
        Format::ASTC_4X4_UNORM | Format::ASTC_4X4_UNORM_SRGB => "astc",
        _ => return None,
    })
}

impl Device {
    /// A block-compressed copy of `src`, encoded on the GPU: a new texture of `format` with the
    /// size, mips and slices of `src`. Sampled, it gives what `src` gives, as near as the
    /// format and a fast encoder get.
    ///
    /// `format` is one of `BC1_UNORM`, `BC3_UNORM`, `BC7_UNORM`, `ASTC_4X4_UNORM` (each also as
    /// `_SRGB`), `BC4_UNORM` (the red channel) and `BC5_UNORM` (red and green), and one the
    /// device has ([`format_caps`](Self::format_caps): desktops have the BC formats, phones and
    /// Apple GPUs ASTC). `src` is a 2D texture, array or cube of one sample, in a format a
    /// shader reads as floats; its values are clamped to 0..1, and BC1 drops its alpha.
    ///
    /// The encoders are the fast kind, for textures made while the program runs (procedural
    /// ones, captures, lightmaps, anything downloaded as PNG or JPEG): each block gets the two
    /// ends of its bounding box and every texel its nearest step between them; BC7 uses its
    /// mode 6 only and ASTC one partition. An offline encoder gets better pictures out of the
    /// same bits, at seconds a texture instead of milliseconds. Every mip is encoded from the
    /// mip of `src` ([`Resource::generate_mips`](crate::Resource::generate_mips) fills them
    /// first if they are empty). Waits for the result.
    pub fn compress_texture(&self, src: &Texture, format: Format) -> Result<Texture> {
        self.alive()?;
        let name = format.name().unwrap_or("?");
        let entry = entry(format).ok_or_else(|| Error::Value(format!("compress_texture to {name}: BC1, BC3, BC4, BC5, BC7 and ASTC 4x4 UNORM formats only")))?;
        let t = src.info().texture.ok_or_else(|| Error::Value("compress_texture takes a texture".into()))?;
        if src.inner.is_view() {
            return Err(Error::Value("compress_texture takes the texture, not a view of it".into()));
        }
        if t.dimension != TextureDimension::D2 || t.samples > 1 || t.subsampled {
            return Err(Error::Value("compress_texture takes 2D textures of one sample".into()));
        }
        if t.format.is_depth() || t.format.is_integer() || t.format.is_compressed() || t.format.is_planar() {
            return Err(Error::Value(format!("compress_texture of {}: depth, integer, compressed and planar formats are not read as colours", t.format.name().unwrap_or("?"))));
        }
        if !self.format_caps(format).sampled {
            return Err(Error::Unsupported(format!("{name} textures on this {} device", self.backend().name())));
        }
        let shader = shader(entry)?;
        let dst = self.create_texture(TextureDesc { format, mutable_format: false, shared: false, sparse: false, no_storage: false, ..t })?;
        let words = format.block_size().unwrap_or(16) / 4;
        let first = dst.plane_layout(0, Plane::All)?;
        let out = self.create_buffer(BufferDesc { size: (first.row_pitch as u64 * first.blocks_high as u64).max(16), stride: 4, ..Default::default() })?;
        let level = |mip: u32, slice: u32| src.view(&ViewDesc { mips: mip..mip + 1, slices: slice..slice + 1, ..ViewDesc::new() });
        let compute = self.create_compute(&shader, ComputeDesc { srv: &[&level(0, 0)?], uav: &[&out], push_size: 16, ..Default::default() })?;
        for slice in 0..t.slices.max(1) {
            for mip in 0..t.mips {
                let l = dst.plane_layout(mip, Plane::All)?;
                debug_assert_eq!(l.block_size, words * 4);
                compute.bind_srv(0, &level(mip, slice)?)?;
                let push: Vec<u8> = [l.width, l.height, l.row_pitch / 4, format.is_srgb() as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
                compute.dispatch(l.blocks_wide.div_ceil(8), l.blocks_high.div_ceil(8), 1, &push)?;
                out.copy_to(&dst, &CopyRegion { size: l.row_pitch as u64 * l.blocks_high as u64, dst_mip: mip, dst_slice: slice, ..Default::default() })?;
            }
        }
        Ok(dst)
    }
}

#[cfg(feature = "naga")]
fn shader(entry: &str) -> Result<crate::Shader> {
    Ok(crate::shaders::wgsl(SOURCE, entry))
}

#[cfg(not(feature = "naga"))]
fn shader(_entry: &str) -> Result<crate::Shader> {
    Err(Error::Unsupported("compress_texture needs the naga feature (its encoders are WGSL)".into()))
}
