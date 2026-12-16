//! The GPU side: the mask atlas, the two pipelines, the buffers, and recording the passes.

use std::collections::HashMap;

use crate::shaders;
use crate::{
    BlendComponent, BlendFactor, BlendOp, BlendState, Buffer, BufferDesc, ColorTarget, ColorWrites,
    CommandList, CopyRegion, CullMode, Device, Format, HeapType, Load, Rasterizer, RasterizerDesc,
    RenderPassDesc, Shader, Texture, TextureDesc,
};

use super::images::{ImageEntry, ImageUpload};
use super::masks::SEGMENT_FLOATS;
use super::{INSTANCE_FLOATS, Scene, Surface};

/// The CPU writes a staging buffer that an earlier, still running frame may be copying from:
/// the staging buffers rotate, so that takes more frames in flight than there are buffers.
const RING: usize = 3;

/// An atlas never grows past this side, whatever the device takes (8192 x 8192 x 2 bytes is
/// 128 MiB for the masks, and 256 MiB for the images at 4 bytes).
const ATLAS_CAP: u32 = 8192;

/// Opacity groups are blended as they are encoded.
const LAYER_FORMAT: Format = Format::R8G8B8A8_UNORM;

const MASK_WGSL: &str = r#"
struct Push { atlas: vec2<f32>, pad: vec2<f32> }
var<immediate> push: Push;

struct Segment { points: vec4<f32>, extra: vec4<f32> }
@group(0) @binding(0) var<storage, read> segments: array<Segment>;

struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) index: u32,
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Varyings {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0));
    let s = segments[instance];
    // Everything to the right of the segment, up to the right edge of its mask.
    let low = vec2<f32>(floor(min(s.points.x, s.points.z)), floor(min(s.points.y, s.points.w)));
    let high = vec2<f32>(s.extra.x, ceil(max(s.points.y, s.points.w)));
    let p = mix(low, high, corners[vertex]);
    var out: Varyings;
    out.position = vec4<f32>(2.0 * p.x / push.atlas.x - 1.0, 1.0 - 2.0 * p.y / push.atlas.y, 0.0, 1.0);
    out.index = instance;
    return out;
}

fn g(t: f32) -> f32 {
    if (t <= 0.0) { return t; }
    if (t >= 1.0) { return 0.5; }
    return t - 0.5 * t * t;
}

// The same as `masks::contribution` on the CPU.
@fragment
fn ps(in: Varyings) -> @location(0) vec4<f32> {
    let s = segments[in.index];
    let pixel = floor(in.position.xy);
    let y0 = s.points.y;
    let y1 = s.points.w;
    let ya = max(min(y0, y1), pixel.y);
    let yb = min(max(y0, y1), pixel.y + 1.0);
    if (yb <= ya) { return vec4<f32>(0.0); }
    let slope = (s.points.z - s.points.x) / (y1 - y0);
    let ta = s.points.x + (ya - y0) * slope - pixel.x;
    let tb = s.points.x + (yb - y0) * slope - pixel.x;
    var share = clamp(1.0 - ta, 0.0, 1.0);
    if (abs(tb - ta) >= 0.0001) { share = (g(tb) - g(ta)) / (tb - ta); }
    return vec4<f32>((yb - ya) * share * sign(y1 - y0), 0.0, 0.0, 0.0);
}
"#;

/// The page shader; `page_wgsl` puts in how the instance reaches the pixels.
const PAGE_WGSL: &str = r#"
struct Push {
    target_size: vec2<f32>,
    origin: vec2<f32>,
    // 1.0 when the target wants linear values (sRGB and float formats).
    linear: f32,
    white: f32,
    // The first instance of this draw, and where the records start, in vec4s.
    base: u32,
    records: u32,
}
var<immediate> push: Push;

struct Instance {
    rect: vec4<f32>,
    radii: vec4<f32>,
    // a, b, c, d of the transform to page pixels.
    lin: vec4<f32>,
    // e, f, stroke width, kind.
    misc: vec4<f32>,
    color: vec4<f32>,
    clip: vec4<f32>,
    // Atlas x, y, even-odd.
    mask: vec4<f32>,
    // Records: paint, innermost clip, extra.
    refs: vec4<f32>,
}
// Instances of eight vec4s, then the records.
@group(0) @binding(0) var<storage, read> data: array<vec4<f32>>;
@group(0) @binding(1) var atlas: texture_2d<f32>;
@group(0) @binding(2) var images: texture_2d<f32>;
@group(0) @binding(3) var layers: texture_2d<f32>;

fn instance_at(index: u32) -> Instance {
    let at = index * 8u;
    return Instance(data[at], data[at + 1u], data[at + 2u], data[at + 3u],
        data[at + 4u], data[at + 5u], data[at + 6u], data[at + 7u]);
}

fn record(i: u32) -> vec4<f32> {
    return data[push.records + i];
}

fn mask_coverage(texel: vec2<i32>, even_odd: f32) -> f32 {
    let acc = textureLoad(atlas, texel, 0).r;
    if (even_odd > 0.5) { return abs(acc - 2.0 * round(acc * 0.5)); }
    return min(abs(acc), 1.0);
}

/*VARYINGS*/
// Pixels per unit of the instance's own space.
fn scale_of(i: Instance) -> f32 {
    return sqrt(abs(i.lin.x * i.lin.w - i.lin.y * i.lin.z));
}

@vertex
fn vs(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> Varyings {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), vec2<f32>(1.0, 1.0));
    let index = push.base + instance;
    let i = instance_at(index);
    // Room for the stroke and for one pixel of anti-aliasing; masks are exact.
    var grow = i.misc.z * 0.5 + 1.0 / max(scale_of(i), 0.000001);
    if (i.misc.w > 3.5 || (i.misc.w > 1.5 && i.misc.w < 2.5)) { grow = 0.0; }
    let local = mix(i.rect.xy - vec2<f32>(grow), i.rect.zw + vec2<f32>(grow), corners[vertex]);
    let page = vec2<f32>(i.lin.x * local.x + i.lin.z * local.y + i.misc.x, i.lin.y * local.x + i.lin.w * local.y + i.misc.y);
    let p = page + push.origin;
    var out: Varyings;
    out.position = vec4<f32>(2.0 * p.x / push.target_size.x - 1.0, 1.0 - 2.0 * p.y / push.target_size.y, 0.0, 1.0);
    out.local = local;
/*VS_OUT*/    return out;
}

// Signed distance to a rounded rectangle centred on the origin; radii: top left, top right,
// bottom right, bottom left; y points down.
fn rounded(p: vec2<f32>, half_size: vec2<f32>, radii: vec4<f32>) -> f32 {
    let right = select(radii.x, radii.y, p.x > 0.0);
    let right_low = select(radii.w, radii.z, p.x > 0.0);
    let r = select(right, right_low, p.y > 0.0);
    let q = abs(p) - half_size + vec2<f32>(r);
    return min(max(q.x, q.y), 0.0) + length(max(q, vec2<f32>(0.0))) - r;
}

fn to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// The area of the pixel centred on `page` that lies inside the rectangle, 0 to 1.
fn area(page: vec2<f32>, rect: vec4<f32>) -> f32 {
    let low = max(page - vec2<f32>(0.5), rect.xy);
    let inside = clamp(min(page + vec2<f32>(0.5), rect.zw) - low, vec2<f32>(0.0), vec2<f32>(1.0));
    return inside.x * inside.y;
}

// The product of every clip of the chain: rounded rectangles and masks.
fn clip_chain(first: u32, page: vec2<f32>) -> f32 {
    var coverage = 1.0;
    var at = first;
    while (at != 0u) {
        let head = record(at);
        let rect = record(at + 1u);
        let more = record(at + 2u);
        if (head.x < 0.5) {
            let centre = (rect.xy + rect.zw) * 0.5;
            let half_size = (rect.zw - rect.xy) * 0.5;
            coverage = coverage * clamp(0.5 - rounded(page - centre, half_size, more), 0.0, 1.0);
        } else if (page.x < rect.x || page.y < rect.y || page.x >= rect.z || page.y >= rect.w) {
            return 0.0;
        } else {
            coverage = coverage * mask_coverage(vec2<i32>(floor(page - rect.xy) + head.zw), more.x);
        }
        if (coverage <= 0.0) { return 0.0; }
        at = u32(head.y);
    }
    return coverage;
}

// The colour of a gradient record at `p`, in the gradient's space; premultiplied.
fn gradient_at(at: u32, kind: f32, extend: f32, p: vec2<f32>) -> vec4<f32> {
    let head = record(at + 2u);
    var raw = p.x;
    if (kind > 2.5) {
        raw = 0.0;
        if (p.x != 0.0 || p.y != 0.0) { raw = atan2(p.y, p.x) / 6.283185307; }
        if (raw < 0.0) { raw = raw + 1.0; }
    } else if (kind > 1.5) {
        raw = length(p);
    }
    var t = raw * head.z + head.y;
    if (extend > 1.5) {
        t = 1.0 - abs(t - 2.0 * floor(t * 0.5) - 1.0);
    } else if (extend > 0.5) {
        t = t - floor(t);
    }
    var last = record(at + 3u).x;
    var last_color = record(at + 4u);
    if (t < last) { return last_color; }
    let count = u32(head.x);
    for (var k = 1u; k < count; k = k + 1u) {
        let offset = record(at + 3u + k * 2u).x;
        let color = record(at + 4u + k * 2u);
        if (t < offset) { return mix(last_color, color, (t - last) / max(offset - last, 0.0000001)); }
        last = offset;
        last_color = color;
    }
    return last_color;
}

// `v - period * floor(v / period)` in [0, period): the division is not exact, so at a
// multiple of the period the floor can be one off either way.
fn modulo(v: f32, period: f32) -> f32 {
    var x = v - period * floor(v / period);
    if (x >= period) { x = x - period; }
    if (x < 0.0) { x = x + period; }
    return x;
}

// `v` is a whole texel.
fn wrap(v: f32, size: f32, extend: f32) -> f32 {
    var x = v;
    if (extend > 1.5) {
        x = modulo(v, 2.0 * size);
        if (x >= size) { x = 2.0 * size - 1.0 - x; }
    } else if (extend > 0.5) {
        x = modulo(v, size);
    }
    return clamp(x, 0.0, size - 1.0);
}

fn image_texel(p: vec2<f32>, rect: vec4<f32>, how: vec4<f32>) -> vec4<f32> {
    let q = vec2<f32>(wrap(p.x, rect.z, how.x), wrap(p.y, rect.w, how.y));
    return textureLoad(images, vec2<i32>(rect.xy + q), 0);
}

// Filtered by hand: a sampler cannot wrap inside an atlas.
fn image_at(at: u32, p: vec2<f32>) -> vec4<f32> {
    let rect = record(at + 2u);
    let how = record(at + 3u);
    if (how.z < 0.5) { return image_texel(floor(p), rect, how); }
    let low = floor(p - vec2<f32>(0.5));
    let f = p - vec2<f32>(0.5) - low;
    let top = mix(image_texel(low, rect, how), image_texel(low + vec2<f32>(1.0, 0.0), rect, how), f.x);
    let bottom = mix(image_texel(low + vec2<f32>(0.0, 1.0), rect, how), image_texel(low + vec2<f32>(1.0, 1.0), rect, how), f.x);
    return mix(top, bottom, f.y);
}

// The premultiplied colour a paint record gives a pixel of the page.
fn paint_at(at: u32, page: vec2<f32>) -> vec4<f32> {
    let m = record(at);
    let more = record(at + 1u);
    let p = vec2<f32>(m.x * page.x + m.z * page.y + more.x, m.y * page.x + m.w * page.y + more.y);
    if (more.z > 3.5) { return image_at(at, p); }
    return gradient_at(at, more.z, more.w, p);
}

// vello's approximation of the error function.
fn erf7(v: f32) -> f32 {
    let x = clamp(v, -10.0, 10.0) * 1.1283791671;
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return y / sqrt(1.0 + y * y);
}

fn shape_coverage(p: vec2<f32>, rect: vec4<f32>, radii: vec4<f32>, scale: f32) -> f32 {
    let centre = (rect.xy + rect.zw) * 0.5;
    return clamp(0.5 - rounded(p - centre, (rect.zw - rect.xy) * 0.5, radii) * scale, 0.0, 1.0);
}

// A box shadow record (see shadows.rs); mode 0: outside the box, 1: everywhere, 2: inside.
fn shadow_coverage(at: u32, mode: f32, p: vec2<f32>, scale: f32) -> f32 {
    let rect = record(at);
    let a = record(at + 2u);
    let b = record(at + 3u);
    var shadow = 0.0;
    if (b.w > 0.0) {
        let q = abs(p - (rect.xy + rect.zw) * 0.5) - a.xy * 0.5 + vec2<f32>(a.w);
        let o = max(q, vec2<f32>(0.0));
        // The p-norm, by its larger part: `pow` of a small base underflows.
        let big = max(o.x, o.y);
        var d = min(max(q.x, q.y), 0.0) - a.w;
        if (big > 0.0) {
            // pow(0, y) is not defined everywhere (DXC, fast math): 0 by `select`.
            let ratio = min(o.x, o.y) / big;
            let part = select(pow(ratio, a.z), 0.0, ratio <= 0.0);
            d = d + big * pow(1.0 + part, 1.0 / a.z);
        }
        shadow = b.x * (erf7(b.y * (b.z + d)) - erf7(b.y * d));
    } else {
        shadow = shape_coverage(p, rect, record(at + 1u), scale);
    }
    let inside = shape_coverage(p, record(at + 4u), record(at + 5u), scale);
    if (mode > 1.5) { return (1.0 - shadow) * inside; }
    if (mode > 0.5) { return shadow; }
    return shadow * (1.0 - inside);
}

@fragment
fn ps(in: Varyings) -> @location(0) vec4<f32> {
/*PS_INSTANCE*/    let page = in.position.xy - push.origin;
    var coverage = 1.0;
    if (i.misc.w > 3.5) {
        coverage = 1.0;
    } else if (i.misc.w > 2.5) {
        coverage = shadow_coverage(u32(i.refs.z), i.mask.x, in.local, scale_of(i));
    } else if (i.misc.w > 1.5) {
        let texel = vec2<i32>(floor(page - i.rect.xy) + i.mask.xy);
        coverage = mask_coverage(texel, i.mask.z);
    } else {
        let s = scale_of(i);
        let centre = (i.rect.xy + i.rect.zw) * 0.5;
        let half_size = (i.rect.zw - i.rect.xy) * 0.5;
        let p = in.local - centre;
        if (i.misc.w > 0.5) {
            let w = i.misc.z * 0.5;
            // A sharp corner stays sharp on the outside (miter join).
            let outer_radii = select(vec4<f32>(0.0), i.radii + vec4<f32>(w), i.radii > vec4<f32>(0.0));
            let outer = clamp(0.5 - rounded(p, half_size + vec2<f32>(w), outer_radii) * s, 0.0, 1.0);
            let inner = clamp(0.5 - rounded(p, half_size - vec2<f32>(w), max(i.radii - vec4<f32>(w), vec4<f32>(0.0))) * s, 0.0, 1.0);
            coverage = outer * (1.0 - inner);
        } else if (all(i.radii == vec4<f32>(0.0)) && all(i.lin == vec4<f32>(1.0, 0.0, 0.0, 1.0))) {
            // A plain rectangle in page pixels (see `rounded_rect`): exact, also when it is
            // thinner than a pixel.
            coverage = area(page - i.misc.xy, i.rect);
        } else {
            coverage = clamp(0.5 - rounded(p, half_size, i.radii) * s, 0.0, 1.0);
        }
    }
    // The clip rectangle, by the area of the pixel inside it.
    coverage = coverage * area(page, i.clip);
    if (coverage > 0.0) { coverage = coverage * clip_chain(u32(i.refs.y), page); }
    var source = i.color;
    let paint = u32(i.refs.x);
    if (i.misc.w > 3.5) {
        source = source * textureLoad(layers, vec2<i32>(floor(page - i.rect.xy) + i.mask.xy), 0);
    } else if (paint != 0u) {
        source = source * paint_at(paint, page);
    }
    var color = source * coverage;
    if (push.linear > 0.5 && color.a > 0.0) {
        color = vec4<f32>(to_linear(color.rgb / color.a) * push.white * color.a, color.a);
    }
    return color;
}
"#;

/// Varyings, the lines of `vs` that fill them, and how `ps` gets its instance.
struct PageVariant {
    varyings: &'static str,
    vs_out: &'static str,
    ps_instance: &'static str,
}

/// Each pixel loads its instance from the storage buffer.
const STORAGE_INSTANCE: PageVariant = PageVariant {
    varyings: r#"struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) index: u32,
}
"#,
    vs_out: "    out.index = index;\n",
    ps_instance: "    let i = instance_at(in.index);\n",
};

/// The instance is read once per vertex and handed to its pixels unchanged.
const FLAT_INSTANCE: PageVariant = PageVariant {
    varyings: r#"// The instance is read once per vertex and handed to its pixels unchanged.
struct Varyings {
    @builtin(position) position: vec4<f32>,
    @location(0) local: vec2<f32>,
    @location(1) @interpolate(flat) rect: vec4<f32>,
    @location(2) @interpolate(flat) radii: vec4<f32>,
    @location(3) @interpolate(flat) lin: vec4<f32>,
    @location(4) @interpolate(flat) misc: vec4<f32>,
    @location(5) @interpolate(flat) color: vec4<f32>,
    @location(6) @interpolate(flat) clip: vec4<f32>,
    @location(7) @interpolate(flat) mask: vec4<f32>,
    @location(8) @interpolate(flat) refs: vec4<f32>,
}
"#,
    vs_out: r#"    out.rect = i.rect;
    out.radii = i.radii;
    out.lin = i.lin;
    out.misc = i.misc;
    out.color = i.color;
    out.clip = i.clip;
    out.mask = i.mask;
    out.refs = i.refs;
"#,
    ps_instance: "    let i = Instance(in.rect, in.radii, in.lin, in.misc, in.color, in.clip, in.mask, in.refs);\n",
};

/// The page shader, with the instance as flat varyings or loaded per pixel.
fn page_wgsl(flat: bool) -> String {
    let v = if flat { &FLAT_INSTANCE } else { &STORAGE_INSTANCE };
    PAGE_WGSL
        .replace("/*VARYINGS*/", v.varyings)
        .replace("/*VS_OUT*/", v.vs_out)
        .replace("/*PS_INSTANCE*/", v.ps_instance)
}

/// Qualcomm's vendor id (Adreno).
const QUALCOMM: u32 = 0x5143;

/// Whether the page shader takes the instance as flat varyings. Measured on the Quest 2
/// (Adreno 650, Vulkan, paced at 72 Hz, headset asleep): the page pass takes 4.2 -> 2.5 ms at
/// 1920 x 1080 and 10.5 -> 6.2 ms at 3840 x 2160 with them. Unpaced, 1920 x 1080 was about
/// equal (2.59 / 2.80 against 2.56 / 2.55 ms) and 3840 x 2160 about 50 % faster. Metal
/// (M2 Pro), Vulkan and wgpu (RX 6650 XT) are 18-50 % slower with them. Other mobile GPUs were
/// not measured. `forced` is COMPUSHADY_HTML_FLAT (1 or 0), to measure or test either shader
/// on any device.
fn flat_varyings(vendor_id: u32, forced: Option<bool>) -> bool {
    forced.unwrap_or(vendor_id == QUALCOMM)
}

/// COMPUSHADY_HTML_FLAT=1 or 0; any other value is ignored.
fn flat_override() -> Option<bool> {
    match std::env::var("COMPUSHADY_HTML_FLAT").as_deref() {
        Ok("1") => Some(true),
        Ok("0") => Some(false),
        _ => None,
    }
}

pub(crate) struct Gpu {
    device: Device,
    mask_format: Format,
    atlas: Texture,
    atlas_size: u32,
    /// Premultiplied RGBA8 images; 1 x 1 until one is used.
    images: Texture,
    /// The largest side of an atlas this device takes.
    max_texture_size: u32,
    /// New images of the last upload: staged here, then copied to `images` by `record`.
    image_uploads: Vec<(Buffer, Texture, ImageEntry)>,
    /// The two layer atlases (see `Caches::layers`); 1 x 1 until a group is drawn in one.
    layers: [Texture; 2],
    shaders: [Shader; 4],
    mask_pipeline: Rasterizer,
    /// By the target's format and the layer atlas they read.
    page_pipelines: HashMap<(Format, usize), Rasterizer>,
    data: Buffer,
    data_staging: Vec<Buffer>,
    data_capacity: usize,
    /// Where the records start in `data`, in vec4s, as of the last upload.
    records: u32,
    segments: Buffer,
    segment_staging: Vec<Buffer>,
    segment_capacity: usize,
    ring: usize,
}

fn buffers(
    device: &Device,
    floats: usize,
    count: usize,
) -> crate::Result<(Buffer, Vec<Buffer>)> {
    let size = (floats * count * 4) as u64;
    let gpu = device.create_buffer(BufferDesc {
        size,
        stride: (floats * 4) as u32,
        ..Default::default()
    })?;
    let mut staging = Vec::new();
    for _ in 0..RING {
        staging.push(device.create_buffer(BufferDesc {
            size,
            heap_type: HeapType::Upload,
            ..Default::default()
        })?);
    }
    Ok((gpu, staging))
}

/// The two stages of the mask shader, then the two of the page shader (see `page_wgsl`).
fn make_shaders(flat: bool) -> [Shader; 4] {
    let page = page_wgsl(flat);
    [
        shaders::wgsl(MASK_WGSL, "vs"),
        shaders::wgsl(MASK_WGSL, "ps"),
        shaders::wgsl(page.as_str(), "vs"),
        shaders::wgsl(page, "ps"),
    ]
}

fn mask_pipeline(
    device: &Device,
    shaders: &[Shader; 4],
    format: Format,
    segments: &Buffer,
) -> crate::Result<Rasterizer> {
    let add = BlendComponent {
        src: BlendFactor::One,
        dst: BlendFactor::One,
        op: BlendOp::Add,
    };
    device.create_rasterizer(
        &shaders[0],
        &shaders[1],
        RasterizerDesc {
            rtv_formats: &[format],
            srv: &[segments],
            push_size: 16,
            blend: &[BlendState {
                color: add,
                alpha: add,
                write_mask: ColorWrites::ALL,
            }],
            cull: CullMode::None,
            ..Default::default()
        },
    )
}

/// Whether the shader writes linear values to targets of this format; `None` when the format
/// is not one the painter draws to.
fn wants_linear(format: Format) -> Option<bool> {
    if format == Format::R8G8B8A8_UNORM || format == Format::B8G8R8A8_UNORM {
        Some(false)
    } else if format == Format::R8G8B8A8_UNORM_SRGB
        || format == Format::B8G8R8A8_UNORM_SRGB
        || format == Format::R16G16B16A16_FLOAT
    {
        Some(true)
    } else {
        None
    }
}

impl Gpu {
    /// `atlas_size` is clamped to what the device takes.
    pub(crate) fn new(device: &Device, atlas_size: u32) -> crate::Result<Self> {
        let capabilities = device.capabilities();
        if !capabilities.rasterizer || !capabilities.push_constants {
            return Err(crate::Error::Unsupported(
                "compushady::html needs a rasterizer with push constants".into(),
            ));
        }
        let blendable = |format| {
            let caps = device.format_caps(format);
            caps.render && caps.blend
        };
        let mask_format = if blendable(Format::R16_FLOAT) {
            Format::R16_FLOAT
        } else if blendable(Format::R32_FLOAT) {
            Format::R32_FLOAT
        } else {
            return Err(crate::Error::Unsupported(
                "no float render target that blends, for the mask atlas".into(),
            ));
        };
        let max_texture_size = device.limits().max_texture_2d.min(ATLAS_CAP);
        let atlas_size = atlas_size.clamp(1, max_texture_size);
        let atlas = device.create_texture(TextureDesc::d2(atlas_size, atlas_size, mask_format))?;
        let images = device.create_texture(TextureDesc::d2(1, 1, Format::R8G8B8A8_UNORM))?;
        let layers = [
            device.create_texture(TextureDesc::d2(1, 1, LAYER_FORMAT))?,
            device.create_texture(TextureDesc::d2(1, 1, LAYER_FORMAT))?,
        ];
        let capacity = 256 * INSTANCE_FLOATS / 4;
        let (data, data_staging) = buffers(device, 4, capacity)?;
        let (segments, segment_staging) = buffers(device, SEGMENT_FLOATS, 4096)?;
        let shaders = make_shaders(flat_varyings(device.info().vendor_id, flat_override()));
        let mask_pipeline = mask_pipeline(device, &shaders, mask_format, &segments)?;
        Ok(Self {
            device: device.clone(),
            mask_format,
            atlas,
            atlas_size,
            images,
            max_texture_size,
            image_uploads: Vec::new(),
            layers,
            shaders,
            mask_pipeline,
            page_pipelines: HashMap::new(),
            data,
            data_staging,
            data_capacity: capacity,
            records: 0,
            segments,
            segment_staging,
            segment_capacity: 4096,
            ring: 0,
        })
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn atlas_size(&self) -> u32 {
        self.atlas_size
    }

    /// The largest atlas side this device takes.
    pub(crate) fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// A new, empty atlas of another size. On an error nothing changes: the old atlas, its
    /// size and the pipelines that bind it stay.
    pub(crate) fn resize_atlas(&mut self, size: u32) -> crate::Result<()> {
        let atlas = self
            .device
            .create_texture(TextureDesc::d2(size, size, self.mask_format))?;
        self.atlas = atlas;
        self.atlas_size = size;
        self.page_pipelines.clear();
        Ok(())
    }

    /// A new, empty image atlas of another size. On an error nothing changes.
    pub(crate) fn resize_images(&mut self, size: u32) -> crate::Result<()> {
        let images = self
            .device
            .create_texture(TextureDesc::d2(size, size, Format::R8G8B8A8_UNORM))?;
        self.images = images;
        self.page_pipelines.clear();
        Ok(())
    }

    /// A new, empty layer atlas `index` of another size. On an error nothing changes.
    pub(crate) fn resize_layers(&mut self, index: usize, size: u32) -> crate::Result<()> {
        let layers = self
            .device
            .create_texture(TextureDesc::d2(size, size, LAYER_FORMAT))?;
        self.layers[index] = layers;
        self.page_pipelines.clear();
        Ok(())
    }

    /// Stages the scene, the new segments and the new images of a repaint. Larger buffers (and
    /// the mask pipeline that binds the segments) and the image textures are made first and
    /// replace the old ones only once all of them exist: on an error the old buffers,
    /// capacities and pipelines stay as they were.
    pub(crate) fn upload(
        &mut self,
        scene: &Scene,
        segments: &[f32],
        images: &[ImageUpload],
    ) -> crate::Result<()> {
        let needed = (scene.instances.len() + scene.records.len()) / 4;
        let grown_data = if needed > self.data_capacity {
            let capacity = needed.next_power_of_two();
            let (gpu, staging) = buffers(&self.device, 4, capacity)?;
            Some((capacity, gpu, staging))
        } else {
            None
        };
        let needed = segments.len() / SEGMENT_FLOATS;
        let grown_segments = if needed > self.segment_capacity {
            let capacity = needed.next_power_of_two();
            let (gpu, staging) = buffers(&self.device, SEGMENT_FLOATS, capacity)?;
            let pipeline = mask_pipeline(&self.device, &self.shaders, self.mask_format, &gpu)?;
            Some((capacity, gpu, staging, pipeline))
        } else {
            None
        };
        let mut image_uploads = Vec::new();
        for image in images {
            let (width, height) = (image.entry.width, image.entry.height);
            let texture = self
                .device
                .create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
            let staging = self.device.create_buffer(BufferDesc {
                size: texture.size(),
                heap_type: HeapType::Upload,
                ..Default::default()
            })?;
            staging.upload2d(&image.pixels, texture.row_pitch(), width, height, 4)?;
            image_uploads.push((staging, texture, image.entry));
        }
        if let Some((capacity, gpu, staging)) = grown_data {
            self.data_capacity = capacity;
            self.data = gpu;
            self.data_staging = staging;
            // They bind the old buffer.
            self.page_pipelines.clear();
        }
        if let Some((capacity, gpu, staging, pipeline)) = grown_segments {
            self.segment_capacity = capacity;
            self.segments = gpu;
            self.segment_staging = staging;
            self.mask_pipeline = pipeline;
        }
        self.image_uploads = image_uploads;
        self.ring = (self.ring + 1) % RING;
        let staging = &self.data_staging[self.ring];
        if !scene.instances.is_empty() {
            staging.upload(bytemuck::cast_slice(&scene.instances), 0)?;
        }
        if !scene.records.is_empty() {
            let offset = (scene.instances.len() * 4) as u64;
            staging.upload(bytemuck::cast_slice(&scene.records), offset)?;
        }
        self.records = (scene.instances.len() / 4) as u32;
        if !segments.is_empty() {
            self.segment_staging[self.ring].upload(bytemuck::cast_slice(segments), 0)?;
        }
        Ok(())
    }

    /// Makes the page pipeline for targets of `format` that reads layer atlas `source`, once.
    fn ensure_page_pipeline(&mut self, format: Format, source: usize) -> crate::Result<()> {
        if !self.page_pipelines.contains_key(&(format, source)) {
            let over = BlendComponent {
                src: BlendFactor::One,
                dst: BlendFactor::OneMinusSrcAlpha,
                op: BlendOp::Add,
            };
            let pipeline = self.device.create_rasterizer(
                &self.shaders[2],
                &self.shaders[3],
                RasterizerDesc {
                    rtv_formats: &[format],
                    srv: &[&self.data, &self.atlas, &self.images, &self.layers[source]],
                    push_size: 32,
                    blend: &[BlendState {
                        color: over,
                        alpha: over,
                        write_mask: ColorWrites::ALL,
                    }],
                    cull: CullMode::None,
                    ..Default::default()
                },
            )?;
            self.page_pipelines.insert((format, source), pipeline);
        }
        Ok(())
    }

    /// The push constants of a draw of the page shader.
    fn push(
        &self,
        size: [f32; 2],
        origin: [i32; 2],
        linear: bool,
        white: f32,
        base: u32,
    ) -> [f32; 8] {
        [
            size[0],
            size[1],
            origin[0] as f32,
            origin[1] as f32,
            if linear { 1.0 } else { 0.0 },
            white,
            f32::from_bits(base),
            f32::from_bits(self.records),
        ]
    }

    /// Records one frame. `staged` is what `upload` staged and has not been copied yet:
    /// `(data floats, segment floats)`, the data being the instances and the records;
    /// `clear_atlas` empties the atlas before its pass; `surfaces` are the scene's (none to
    /// draw nothing); `white_scale` multiplies the linear colour (sRGB and float targets).
    /// Nothing is recorded when the target is refused.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record(
        &mut self,
        list: &mut CommandList,
        target: &Texture,
        origin: [i32; 2],
        clear: Option<[f32; 4]>,
        white_scale: f32,
        surfaces: &[Surface],
        staged: Option<(usize, usize)>,
        clear_atlas: bool,
    ) -> crate::Result<()> {
        let info = target.info();
        let format = info
            .texture
            .as_ref()
            .map(|t| t.format)
            .ok_or_else(|| crate::Error::Value("the target is not a texture".into()))?;
        let linear = wants_linear(format).ok_or_else(|| {
            crate::Error::Value(format!("compushady::html does not draw to {format:?}"))
        })?;
        let (width, height) = (info.width() as f32, info.height() as f32);
        self.ensure_page_pipeline(format, 1)?;

        let mut segment_count = 0u32;
        if let Some((data_floats, segment_floats)) = staged {
            if data_floats > 0 {
                list.copy(
                    &self.data_staging[self.ring],
                    &self.data,
                    &CopyRegion {
                        size: (data_floats * 4) as u64,
                        ..Default::default()
                    },
                )?;
            }
            if segment_floats > 0 {
                list.copy(
                    &self.segment_staging[self.ring],
                    &self.segments,
                    &CopyRegion {
                        size: (segment_floats * 4) as u64,
                        ..Default::default()
                    },
                )?;
            }
            segment_count = (segment_floats / SEGMENT_FLOATS) as u32;
            for (staging, texture, entry) in &self.image_uploads {
                list.copy(staging, texture, &CopyRegion::default())?;
                list.copy(
                    texture,
                    &self.images,
                    &CopyRegion {
                        width: entry.width,
                        height: entry.height,
                        dst_x: entry.x,
                        dst_y: entry.y,
                        ..Default::default()
                    },
                )?;
            }
        }

        if segment_count > 0 || clear_atlas {
            let load = if clear_atlas {
                Load::Clear([0.0; 4])
            } else {
                Load::Load
            };
            list.begin_render(&RenderPassDesc {
                color: &[ColorTarget::new(&self.atlas, load, true)],
                depth: None,
            })?;
            if segment_count > 0 {
                let size = self.atlas_size as f32;
                let push: [f32; 4] = [size, size, 0.0, 0.0];
                list.draw(
                    &self.mask_pipeline,
                    6,
                    segment_count,
                    0,
                    0,
                    bytemuck::cast_slice(&push),
                )?;
            }
            list.end_render()?;
        }

        // One pass per depth, the deepest first; the atlases keep the groups until the next
        // repaint. The page pass makes them linear when the target wants it.
        if staged.is_some() {
            let mut cleared = [false; 2];
            let mut rest = &surfaces[..surfaces.len().saturating_sub(1)];
            while let Some(first) = rest.first() {
                let depth = first.depth;
                let same = rest.iter().take_while(|s| s.depth == depth).count();
                let (now, later) = rest.split_at(same);
                rest = later;
                let into = depth as usize % 2;
                self.ensure_page_pipeline(LAYER_FORMAT, 1 - into)?;
                let pipeline = &self.page_pipelines[&(LAYER_FORMAT, 1 - into)];
                let size = self.layers[into].info().width() as f32;
                let load = if cleared[into] {
                    Load::Load
                } else {
                    Load::Clear([0.0; 4])
                };
                cleared[into] = true;
                list.begin_render(&RenderPassDesc {
                    color: &[ColorTarget::new(&self.layers[into], load, true)],
                    depth: None,
                })?;
                for s in now {
                    let push = self.push([size, size], s.origin, false, 1.0, s.first);
                    list.draw(pipeline, 6, s.count, 0, 0, bytemuck::cast_slice(&push))?;
                }
                list.end_render()?;
            }
        }

        let pipeline = &self.page_pipelines[&(format, 1)];
        let load = match clear {
            Some(color) => Load::Clear(color),
            None => Load::Load,
        };
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget::new(target, load, true)],
            depth: None,
        })?;
        if let Some(page) = surfaces.last().filter(|page| page.count > 0) {
            let push = self.push([width, height], origin, linear, white_scale, page.first);
            list.draw(pipeline, 6, page.count, 0, 0, bytemuck::cast_slice(&push))?;
        }
        list.end_render()?;
        if staged.is_some() {
            // The list keeps them alive.
            self.image_uploads.clear();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ShaderBinaryType;

    /// Both shaders compile, with no device, for SPIR-V (Vulkan), MSL on Apple platforms (Metal,
    /// through SPIRV-Cross) and DXIL (D3D12, through naga's HLSL and DXC) when a DXC library is
    /// already there (`dxc::available` only loads one; nothing is downloaded at run time). A
    /// compiler feature missing from Cargo.toml shows here. wgpu takes the WGSL as is.
    #[test]
    fn the_shaders_compile() {
        let mut targets = vec![ShaderBinaryType::Spirv];
        if cfg!(target_vendor = "apple") {
            targets.push(ShaderBinaryType::Msl);
        }
        if shaders::dxc::available() {
            println!("the_shaders_compile: DXC found, compiling DXIL");
            targets.push(ShaderBinaryType::Dxil);
        } else {
            println!("the_shaders_compile: no DXC library, DXIL skipped");
        }
        let sources = [
            (MASK_WGSL.to_string(), "mask"),
            (page_wgsl(false), "page"),
            (page_wgsl(true), "flat page"),
        ];
        for (source, name) in &sources {
            for entry in ["vs", "ps"] {
                for &target in &targets {
                    let blob = shaders::compile_wgsl(source, entry, target)
                        .unwrap_or_else(|e| panic!("{name} {entry} {target:?}: {e}"));
                    assert!(!blob.code.is_empty(), "{name} {entry} {target:?}: empty");
                    println!("{name} {entry} {target:?}: {} bytes", blob.code.len());
                }
            }
        }
    }

    /// Adreno takes the flat varyings, other vendors the storage loads; COMPUSHADY_HTML_FLAT
    /// (passed in as a value) overrides both ways.
    #[test]
    fn the_page_shader_is_chosen_by_vendor() {
        assert!(flat_varyings(0x5143, None));
        assert!(!flat_varyings(0x1002, None));
        assert!(!flat_varyings(0x5143, Some(false)));
        assert!(flat_varyings(0x1002, Some(true)));
        assert!(!page_wgsl(false).contains("/*"));
        assert!(!page_wgsl(true).contains("/*"));
        assert!(page_wgsl(true).contains("@interpolate(flat) refs"));
        assert!(!page_wgsl(false).contains("@interpolate(flat) refs"));
    }
}
