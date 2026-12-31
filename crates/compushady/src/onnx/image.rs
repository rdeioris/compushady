//! Textures in and out of a model: one compute pass before it and one after it, recorded
//! between the application's own.

use super::kernels::{constants, literal};
use super::{ElementType, Tensor};
use crate::{
    CommandList, Compute, ComputeDesc, Device, Error, Format, Plane, Result, Texture, TextureDesc,
    TextureDimension, ViewDesc, shaders,
};

/// Threads in a group, across and down.
const GROUP: u32 = 8;

/// How a texture fills an input of another size. Every resize is bilinear with four texels, as
/// OpenCV's `INTER_LINEAR` is and most detectors were trained with: no filter widens when the
/// picture gets smaller.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Fit {
    /// The whole input, whatever becomes of the picture's proportions.
    Stretch,
    /// As large as the proportions allow, the rest filled with `pad` (a value as the texture
    /// gives it, before `mean` and `std`: YOLO models take 114/255). `centered` splits the
    /// filling between both sides, as Ultralytics' YOLO models want; otherwise the picture
    /// starts at the top left, as for YOLOX (which rounds the resized size down; this rounds to
    /// the nearest).
    Letterbox { pad: f32, centered: bool },
}

/// The order of a tensor's colour channels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChannelOrder {
    #[default]
    Rgb,
    Bgr,
}

/// How a video's luma and chroma were made from its colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum YuvMatrix {
    /// Standard definition video, and most webcams.
    Bt601,
    /// High definition video.
    #[default]
    Bt709,
    /// Ultra high definition and HDR video.
    Bt2020,
}

/// Options of a [`TextureToTensor`]. The default stretches, keeps the values as they are and
/// orders the channels red, green, blue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TextureToTensorDesc {
    pub fit: Fit,
    pub order: ChannelOrder,
    /// What the input holds is `(value - mean) / std`, with the values of the texture as a
    /// shader reads them (0 to 1 for the UNORM formats). A model that wants 0 to 255 has a
    /// `std` of 1/255. Both are in the order of the tensor's channels.
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// For NV12 and P010 textures.
    pub yuv_matrix: YuvMatrix,
    /// For NV12 and P010 textures: [`VideoInfo::full_range`](crate::VideoInfo::full_range).
    pub yuv_full_range: bool,
}

impl Default for TextureToTensorDesc {
    fn default() -> Self {
        Self {
            fit: Fit::Stretch,
            order: ChannelOrder::Rgb,
            mean: [0.0; 3],
            std: [1.0; 3],
            yuv_matrix: YuvMatrix::Bt709,
            yuv_full_range: false,
        }
    }
}

/// The part of an input the picture covers, in its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Placement {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Placement {
    /// Where a picture of width and height `from` goes in an input of width and height `to`.
    /// All of them are at least 1.
    pub fn new(fit: Fit, from: [u32; 2], to: [u32; 2]) -> Placement {
        let ([sw, sh], [dw, dh]) = (from, to);
        let Fit::Letterbox { centered, .. } = fit else {
            return Placement {
                x: 0,
                y: 0,
                width: dw,
                height: dh,
            };
        };
        let scale = (f64::from(dw) / f64::from(sw)).min(f64::from(dh) / f64::from(sh));
        let sized = |size: u32, most: u32| {
            ((f64::from(size) * scale).round_ties_even() as u32).clamp(1, most)
        };
        let (width, height) = (sized(sw, dw), sized(sh, dh));
        let start = |free: u32| if centered { free / 2 } else { 0 };
        Placement {
            x: start(dw - width),
            y: start(dh - height),
            width,
            height,
        }
    }
}

fn unsupported(what: String) -> Error {
    Error::Unsupported(what)
}

/// Channels, height and width of an image tensor.
fn image_size(element_type: ElementType, shape: &[usize]) -> Result<[u32; 3]> {
    if element_type != ElementType::Float32 {
        return Err(Error::Value(format!(
            "an image tensor is of floats, this one is of {element_type}"
        )));
    }
    let wrong = || {
        Error::Value(format!(
            "an image tensor is [1, C, H, W] or [C, H, W], this one is {shape:?}"
        ))
    };
    let (c, h, w) = match *shape {
        [1, c, h, w] | [c, h, w] => (c, h, w),
        _ => return Err(wrong()),
    };
    let size = |v: usize| u32::try_from(v).ok().filter(|v| *v > 0).ok_or_else(wrong);
    Ok([size(c)?, size(h)?, size(w)?])
}

fn name(format: Format) -> &'static str {
    format.name().unwrap_or("?")
}

/// The description of a texture a pass on `device` can take: 2D, one slice, one sample.
fn picture(texture: &Texture, device: &Device) -> Result<TextureDesc> {
    if !texture.device().same(device) {
        return Err(Error::Value(
            "the texture and the tensor are of different devices".into(),
        ));
    }
    let desc = texture
        .info()
        .texture
        .ok_or_else(|| Error::Value("a buffer where a texture is needed".into()))?;
    if desc.dimension != TextureDimension::D2 || desc.samples > 1 || desc.subsampled {
        return Err(Error::Value(
            "a model's picture is a 2D texture of one sample".into(),
        ));
    }
    if desc.slices > 1 {
        return Err(Error::Value(
            "a model's picture is one slice: give a view of it (ViewDesc::with_slices)".into(),
        ));
    }
    // Of one slice too, such a view is a 2D array to Vulkan, Metal and WebGPU, and the shaders
    // declare a 2D texture.
    if texture
        .backend_impl()
        .view_of()
        .is_some_and(|(_, view)| view.array)
    {
        return Err(Error::Value(
            "a model's picture is not an array view: leave ViewDesc::with_array out".into(),
        ));
    }
    Ok(desc)
}

/// The views of `texture` the shader reads: itself, or its luma and chroma.
fn planes(texture: &Texture, format: Format) -> Result<Vec<Texture>> {
    if !format.is_planar() {
        return Ok(vec![texture.clone()]);
    }
    [Plane::Y, Plane::Uv]
        .into_iter()
        .map(|plane| texture.view(&ViewDesc::new().with_plane(plane)))
        .collect()
}

fn same_kind(new: &TextureDesc, old: &TextureDesc) -> Result<()> {
    if (new.width, new.height, new.format) != (old.width, old.height, old.format) {
        return Err(Error::Value(format!(
            "this pass was made for {}x{} {} textures, not {}x{} {}",
            old.width,
            old.height,
            name(old.format),
            new.width,
            new.height,
            name(new.format)
        )));
    }
    Ok(())
}

fn finite(what: &str, values: &[f32]) -> Result<()> {
    if values.iter().all(|v| v.is_finite()) {
        return Ok(());
    }
    Err(Error::Value(format!(
        "{what} {values:?}: finite numbers only"
    )))
}

fn groups(tensor: &Tensor, width: u32, height: u32) -> Result<[u32; 2]> {
    let groups = [width.div_ceil(GROUP), height.div_ceil(GROUP)];
    let most = tensor
        .buffer()
        .device()
        .limits()
        .max_compute_workgroups_per_dimension;
    if groups.iter().any(|g| *g > most) {
        return Err(unsupported(format!(
            "an image tensor of {width}x{height}: this device dispatches at most {most} groups of {GROUP}"
        )));
    }
    Ok(groups)
}

fn compute(source: String, tensor: &Tensor, srv: &[&Texture], uav: &[&Texture]) -> Result<Compute> {
    let shader = shaders::wgsl_with(
        source,
        "main",
        shaders::WgslOptions {
            loop_bounding: false,
        },
    );
    tensor.buffer().device().create_compute(
        &shader,
        ComputeDesc {
            srv,
            uav,
            ..Default::default()
        },
    )
}

/// WGSL that turns linear values into sRGB ones.
const ENCODE: &str = "
fn encode(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055, v * 12.92, v <= vec3<f32>(0.0031308));
}
";

/// Whether a format's only colour channel is red.
fn one_channel(format: Format) -> bool {
    matches!(
        format,
        Format::R8_UNORM
            | Format::R8_SNORM
            | Format::R16_UNORM
            | Format::R16_SNORM
            | Format::R16_FLOAT
            | Format::R32_FLOAT
            | Format::BC4_UNORM
            | Format::BC4_SNORM
            | Format::EAC_R11_UNORM
            | Format::EAC_R11_SNORM
    )
}

/// The bindings of the picture and `texel`, its colour at a position.
fn texel(format: Format, desc: &TextureToTensorDesc) -> String {
    if !format.is_planar() {
        let (function, encoded) = if format.is_srgb() {
            (ENCODE, "encode(c)")
        } else {
            ("", "c")
        };
        let channels = if one_channel(format) { "rrr" } else { "rgb" };
        return format!(
            "@group(0) @binding(0) var picture: texture_2d<f32>;
{function}
fn texel(x: u32, y: u32) -> vec3<f32> {{
    let c = textureLoad(picture, vec2<u32>(x, y), 0).{channels};
    return {encoded};
}}
"
        );
    }
    let (kr, kb) = match desc.yuv_matrix {
        YuvMatrix::Bt601 => (0.299, 0.114),
        YuvMatrix::Bt709 => (0.2126, 0.0722),
        YuvMatrix::Bt2020 => (0.2627, 0.0593),
    };
    // Codes of 8 bits, or of 10 in the high bits of 16. `most` is the largest code and `read`
    // what a shader reads for it.
    let (most, read, step) = match format {
        Format::P010 => (1023.0, 1023.0 * 64.0 / 65535.0, 4.0),
        _ => (255.0, 1.0, 1.0),
    };
    let (black, luma, chroma) = if desc.yuv_full_range {
        (0.0, most, most)
    } else {
        (16.0 * step, 219.0 * step, 224.0 * step)
    };
    let scalar = |v: f64| literal("f32", v as f32);
    let kg = 1.0 - kr - kb;
    format!(
        "@group(0) @binding(0) var luma: texture_2d<f32>;
@group(0) @binding(1) var chroma: texture_2d<f32>;
fn texel(x: u32, y: u32) -> vec3<f32> {{
    let l = (textureLoad(luma, vec2<u32>(x, y), 0).r - {black}) * {luma};
    let c = (textureLoad(chroma, vec2<u32>(x / 2u, y / 2u), 0).rg - {middle}) * {chroma};
    let rgb = vec3<f32>(l + {rv} * c.y, l - {gu} * c.x - {gv} * c.y, l + {bu} * c.x);
    return clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
}}
",
        black = scalar(black * read / most),
        luma = scalar(most / (read * luma)),
        middle = scalar(128.0 * step * read / most),
        chroma = scalar(most / (read * chroma)),
        rv = scalar(2.0 * (1.0 - kr)),
        gu = scalar(2.0 * kb * (1.0 - kb) / kg),
        gv = scalar(2.0 * kr * (1.0 - kr) / kg),
        bu = scalar(2.0 * (1.0 - kb)),
    )
}

/// The shader of a [`TextureToTensor`]: one thread per pixel of the tensor.
fn to_tensor(
    format: Format,
    [sw, sh]: [u32; 2],
    [dw, dh]: [u32; 2],
    place: Placement,
    desc: &TextureToTensorDesc,
) -> String {
    let pad = match desc.fit {
        Fit::Letterbox { pad, .. } => pad,
        Fit::Stretch => 0.0,
    };
    let vector = |v: [f32; 3]| {
        format!(
            "vec3<f32>({}, {}, {})",
            literal("f32", v[0]),
            literal("f32", v[1]),
            literal("f32", v[2])
        )
    };
    let header = constants(
        &[
            ("SW", sw),
            ("SH", sh),
            ("DW", dw),
            ("DH", dh),
            ("PX", place.x),
            ("PY", place.y),
            ("PW", place.width),
            ("PH", place.height),
        ]
        .map(|(name, value)| (name, value as usize)),
        &[],
    );
    format!(
        "{header}{texel}@group(0) @binding({binding}) var<storage, read_write> y: array<f32>;
struct Taps {{ low: u32, high: u32, weight: f32 }}
// The two texels around the middle of pixel `at` of `to`, of a picture of `size`. In whole
// numbers: the weight is right however large the picture is.
fn taps(at: u32, size: u32, to: u32) -> Taps {{
    let position = max((2u * at + 1u) * size, to) - to;
    let low = position / (2u * to);
    return Taps(low, min(low + 1u, size - 1u), f32(position % (2u * to)) / f32(2u * to));
}}
@compute @workgroup_size({GROUP}, {GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= DW || id.y >= DH) {{ return; }}
    var c = {pad};
    // Left of or above the picture these wrap to more than its size.
    let x = id.x - PX;
    let row = id.y - PY;
    if (x < PW && row < PH) {{
        let h = taps(x, SW, PW);
        let v = taps(row, SH, PH);
        c = mix(
            mix(texel(h.low, v.low), texel(h.high, v.low), h.weight),
            mix(texel(h.low, v.high), texel(h.high, v.high), h.weight),
            v.weight);
    }}
    let t = (c.{order} - {mean}) / {std};
    let at = id.y * DW + id.x;
    y[at] = t.x;
    y[DW * DH + at] = t.y;
    y[2u * DW * DH + at] = t.z;
}}
",
        texel = texel(format, desc),
        binding = format.plane_count(),
        pad = vector([pad; 3]),
        order = match desc.order {
            ChannelOrder::Rgb => "rgb",
            ChannelOrder::Bgr => "bgr",
        },
        mean = vector(desc.mean),
        std = vector(desc.std),
    )
}

/// Width and height of an input that a picture of width and height `picture` goes into.
fn input_size(
    element_type: ElementType,
    shape: &[usize],
    picture: [u32; 2],
    desc: &TextureToTensorDesc,
) -> Result<[u32; 2]> {
    let [3, height, width] = image_size(element_type, shape)? else {
        return Err(unsupported(format!(
            "a texture into a tensor of {shape:?}: 3 channels only"
        )));
    };
    finite("mean", &desc.mean)?;
    finite("std", &desc.std)?;
    if desc.std.contains(&0.0) {
        return Err(Error::Value(format!(
            "std {:?}: a value divided by 0",
            desc.std
        )));
    }
    if let Fit::Letterbox { pad, .. } = desc.fit {
        finite("pad", &[pad])?;
    }
    // The shader counts texels times twice the pixels in 32 bits.
    if [(picture[0], width), (picture[1], height)]
        .iter()
        .any(|(s, d)| u64::from(*s) * u64::from(*d) * 2 > u64::from(u32::MAX))
    {
        return Err(unsupported(format!(
            "a {}x{} texture into a tensor of {width}x{height}",
            picture[0], picture[1]
        )));
    }
    Ok([width, height])
}

/// The WGSL and the groups of a [`TextureToTensor`] without a device, for a [`Plan`](super::Plan):
/// of a texture that is not planar, whose values are taken as they are read.
pub(super) fn plan_to_tensor(
    picture: [u32; 2],
    element_type: ElementType,
    shape: &[usize],
    desc: &TextureToTensorDesc,
) -> Result<(String, [u32; 3], Placement)> {
    if picture.contains(&0) {
        return Err(Error::Value("a texture of no pixels".into()));
    }
    let [width, height] = input_size(element_type, shape, picture, desc)?;
    let placement = Placement::new(desc.fit, picture, [width, height]);
    let format = Format::R8G8B8A8_UNORM;
    let source = to_tensor(format, picture, [width, height], placement, desc);
    Ok((source, plan_groups(width, height)?, placement))
}

/// As [`plan_to_tensor`], of a [`TensorToTexture`]; with the width and height of the texture.
pub(super) fn plan_to_texture(
    element_type: ElementType,
    shape: &[usize],
    format: Format,
    desc: &TensorToTextureDesc,
) -> Result<(String, [u32; 3], [u32; 2])> {
    let (wgsl, [channels, height, width]) = output_size(element_type, shape, format, desc)?;
    let source = to_texture(wgsl, channels, [width, height], desc);
    Ok((source, plan_groups(width, height)?, [width, height]))
}

fn plan_groups(width: u32, height: u32) -> Result<[u32; 3]> {
    let [x, y] = [width, height].map(|size| size.div_ceil(GROUP));
    if x.max(y) > super::plan::MOST_GROUPS {
        return Err(unsupported(format!("an image tensor of {width}x{height}")));
    }
    Ok([x, y, 1])
}

/// Writes a texture into a model's input: resized, normalised, one plane a channel.
///
/// The input is `[1, 3, H, W]` or `[3, H, W]`. The texture is a 2D one of any format a shader
/// reads as floats, or a decoded video picture (NV12, P010), of one slice and one sample; its
/// alpha is not read. A one-channel picture is grey; a two-channel one has no blue. The values
/// are those stored: an sRGB format's are not made linear, as no model wants them so. A view of
/// a smaller mip is a texture too: for a picture several times larger than the input it avoids
/// the aliasing of a bilinear resize.
///
/// Of a video picture give the NV12 or P010 texture itself, not a view of it. Its chroma, of half
/// the size, is the nearest sample, not a blend.
pub struct TextureToTensor {
    compute: Compute,
    groups: [u32; 2],
    placement: Placement,
    texture: TextureDesc,
    device: Device,
}

impl TextureToTensor {
    /// The pass from `texture` to `tensor`, an input of a session on the same device.
    pub fn new(texture: &Texture, tensor: &Tensor, desc: TextureToTensorDesc) -> Result<Self> {
        let picture = picture(texture, tensor.buffer().device())?;
        let format = picture.format;
        if format.is_depth() || format.is_integer() {
            return Err(unsupported(format!(
                "a {} texture into a tensor",
                name(format)
            )));
        }
        if !tensor.buffer().device().format_caps(format).sampled {
            return Err(unsupported(format!(
                "reading {} textures on this device",
                name(format)
            )));
        }
        let size = [picture.width, picture.height];
        let [width, height] = input_size(tensor.element_type(), tensor.shape(), size, &desc)?;
        let groups = groups(tensor, width, height)?;
        let placement = Placement::new(desc.fit, size, [width, height]);
        let source = to_tensor(format, size, [width, height], placement, &desc);
        let planes = planes(texture, format)?;
        let compute = compute(
            source,
            tensor,
            &planes.iter().collect::<Vec<_>>(),
            &[tensor.buffer()],
        )?;
        Ok(Self {
            compute,
            groups,
            placement,
            texture: picture,
            device: tensor.buffer().device().clone(),
        })
    }

    /// Reads another texture of the same size and format from the next [`record`](Self::record)
    /// on: the next picture of a video decoder, say. Not while another thread records this pass:
    /// a video picture is two binds, and the pass could get one of each picture.
    pub fn set_texture(&self, texture: &Texture) -> Result<()> {
        same_kind(&picture(texture, &self.device)?, &self.texture)?;
        for (slot, plane) in planes(texture, self.texture.format)?.iter().enumerate() {
            self.compute.bind_srv(slot as u32, plane)?;
        }
        Ok(())
    }

    /// Where the picture is in the input: all of it, but for the filling of a letterbox.
    pub fn placement(&self) -> Placement {
        self.placement
    }

    /// The point of the texture, in its pixels, that is at `(x, y)` in the input: what the
    /// corners of a detector's boxes need. Points of the filling are outside the texture. For a
    /// view of a mip the point is in that mip's pixels.
    pub fn texture_point(&self, x: f32, y: f32) -> (f32, f32) {
        let p = self.placement;
        (
            (x - p.x as f32) * self.texture.width as f32 / p.width as f32,
            (y - p.y as f32) * self.texture.height as f32 / p.height as f32,
        )
    }

    /// Appends the pass to `list`, before [`Session::record`](super::Session::record).
    pub fn record(&self, list: &mut CommandList) -> Result<()> {
        let [x, y] = self.groups;
        list.dispatch(&self.compute, x, y, 1, &[])
    }
}

/// Options of a [`TensorToTexture`]. The default copies the values and takes the channels as
/// red, green, blue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorToTextureDesc {
    pub order: ChannelOrder,
    /// What the texture gets is `value * scale + offset`, in the order of the tensor's channels;
    /// the last ones are not read for a tensor of fewer than 4. A UNORM format then clamps to 0
    /// to 1.
    pub scale: [f32; 4],
    pub offset: [f32; 4],
}

impl Default for TensorToTextureDesc {
    fn default() -> Self {
        Self {
            order: ChannelOrder::Rgb,
            scale: [1.0; 4],
            offset: [0.0; 4],
        }
    }
}

/// WGSL's name of a format a tensor is written to, and how many channels it has.
fn storage_format(format: Format) -> Option<(&'static str, u32)> {
    Some(match format {
        Format::R8_UNORM => ("r8unorm", 1),
        Format::R16_FLOAT => ("r16float", 1),
        Format::R32_FLOAT => ("r32float", 1),
        Format::R8G8B8A8_UNORM => ("rgba8unorm", 4),
        Format::B8G8R8A8_UNORM => ("bgra8unorm", 4),
        Format::R10G10B10A2_UNORM => ("rgb10a2unorm", 4),
        Format::R16G16B16A16_FLOAT => ("rgba16float", 4),
        Format::R32G32B32A32_FLOAT => ("rgba32float", 4),
        _ => return None,
    })
}

/// WGSL's name of `format`, and the channels, height and width of an output that goes into it.
fn output_size(
    element_type: ElementType,
    shape: &[usize],
    format: Format,
    desc: &TensorToTextureDesc,
) -> Result<(&'static str, [u32; 3])> {
    let Some((wgsl, takes)) = storage_format(format) else {
        return Err(unsupported(format!(
            "a tensor into a {} texture",
            name(format)
        )));
    };
    let [channels, height, width] = image_size(element_type, shape)?;
    if ![1, 3, 4].contains(&channels) {
        return Err(unsupported(format!(
            "a tensor of {shape:?} into a texture: 1, 3 or 4 channels only"
        )));
    }
    if channels > takes {
        return Err(Error::Value(format!(
            "a tensor of {channels} channels into a {} texture",
            name(format)
        )));
    }
    finite("scale", &desc.scale)?;
    finite("offset", &desc.offset)?;
    Ok((wgsl, [channels, height, width]))
}

/// The shader of a [`TensorToTexture`]: one thread per pixel.
fn to_texture(format: &str, channels: u32, [w, h]: [u32; 2], desc: &TensorToTextureDesc) -> String {
    let value = |channel: usize| {
        format!(
            "x[{channel}u * W * H + at] * {} + {}",
            literal("f32", desc.scale[channel]),
            literal("f32", desc.offset[channel])
        )
    };
    let (red, blue) = match desc.order {
        ChannelOrder::Rgb => (0, 2),
        ChannelOrder::Bgr => (2, 0),
    };
    let colour = match channels {
        1 => format!("vec4<f32>(vec3<f32>({}), 1.0)", value(0)),
        3 => format!(
            "vec4<f32>({}, {}, {}, 1.0)",
            value(red),
            value(1),
            value(blue)
        ),
        _ => format!(
            "vec4<f32>({}, {}, {}, {})",
            value(red),
            value(1),
            value(blue),
            value(3)
        ),
    };
    format!(
        "{header}@group(0) @binding(0) var<storage, read> x: array<f32>;
@group(0) @binding(1) var picture: texture_storage_2d<{format}, write>;
@compute @workgroup_size({GROUP}, {GROUP})
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= W || id.y >= H) {{ return; }}
    let at = id.y * W + id.x;
    textureStore(picture, id.xy, {colour});
}}
",
        header = constants(&[("W", w as usize), ("H", h as usize)], &[]),
    )
}

/// Writes a model's output into a texture of the same size.
///
/// The output is `[1, C, H, W]` or `[C, H, W]` with 1, 3 or 4 channels: grey, colours, colours
/// and alpha. Without an alpha channel the texture's is 1. The texture is a 2D one of one slice
/// and one sample that shaders can write ([`FormatCaps::storage`](crate::FormatCaps::storage)):
/// `R8_UNORM`, `R16_FLOAT` and `R32_FLOAT` take one channel; `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`,
/// `R10G10B10A2_UNORM`, `R16G16B16A16_FLOAT` and `R32G32B32A32_FLOAT` take any.
///
/// An sRGB texture cannot be written: make the texture UNORM with
/// [`TextureDesc::mutable_format`](crate::TextureDesc::mutable_format), write it, and show it
/// through an sRGB view. Writing a UNORM view of an sRGB texture made with `mutable_format` works
/// too, but not on WebGPU.
pub struct TensorToTexture {
    compute: Compute,
    groups: [u32; 2],
    texture: TextureDesc,
    device: Device,
}

impl TensorToTexture {
    /// The pass from `tensor`, an output of a session, to `texture`, on the same device.
    pub fn new(tensor: &Tensor, texture: &Texture, desc: TensorToTextureDesc) -> Result<Self> {
        let picture = picture(texture, tensor.buffer().device())?;
        let format = picture.format;
        let (wgsl, [channels, height, width]) =
            output_size(tensor.element_type(), tensor.shape(), format, &desc)?;
        if !tensor.buffer().device().format_caps(format).storage {
            return Err(unsupported(format!(
                "writing {} textures on this device",
                name(format)
            )));
        }
        if (picture.width, picture.height) != (width, height) {
            return Err(Error::Value(format!(
                "a tensor of {width}x{height} into a texture of {}x{}",
                picture.width, picture.height
            )));
        }
        let groups = groups(tensor, width, height)?;
        let source = to_texture(wgsl, channels, [width, height], &desc);
        let compute = compute(source, tensor, &[tensor.buffer()], &[texture])?;
        Ok(Self {
            compute,
            groups,
            texture: picture,
            device: tensor.buffer().device().clone(),
        })
    }

    /// Writes another texture of the same size and format from the next [`record`](Self::record)
    /// on.
    pub fn set_texture(&self, texture: &Texture) -> Result<()> {
        same_kind(&picture(texture, &self.device)?, &self.texture)?;
        self.compute.bind_uav(0, texture)
    }

    /// Appends the pass to `list`, after [`Session::record`](super::Session::record).
    pub fn record(&self, list: &mut CommandList) -> Result<()> {
        let [x, y] = self.groups;
        list.dispatch(&self.compute, x, y, 1, &[])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::kernels::{Kernel, tests::validate};

    /// Checks the shader alone, as the kernels' tests do.
    fn valid(source: String) -> String {
        let kernel = Kernel {
            label: "image".into(),
            source,
            reads: vec![],
            write: 0,
            groups: [1; 3],
        };
        validate(&kernel);
        kernel.source
    }

    fn placed(centered: bool, from: [u32; 2], to: [u32; 2]) -> [u32; 4] {
        let p = Placement::new(Fit::Letterbox { pad: 0.0, centered }, from, to);
        [p.x, p.y, p.width, p.height]
    }

    #[test]
    fn placements() {
        let p = Placement::new(Fit::Stretch, [1920, 1080], [640, 640]);
        assert_eq!([p.x, p.y, p.width, p.height], [0, 0, 640, 640]);
        assert_eq!(placed(true, [1920, 1080], [640, 640]), [0, 140, 640, 360]);
        assert_eq!(placed(false, [1920, 1080], [640, 640]), [0, 0, 640, 360]);
        assert_eq!(placed(true, [1080, 1920], [640, 640]), [140, 0, 360, 640]);
        assert_eq!(placed(true, [640, 640], [640, 640]), [0, 0, 640, 640]);
        // Smaller pictures grow; an odd filling has its extra line at the end.
        assert_eq!(placed(true, [2, 1], [9, 9]), [0, 2, 9, 4]);
        // Never nothing, however thin the picture is.
        assert_eq!(placed(true, [10000, 1], [32, 32]), [0, 15, 32, 1]);
    }

    #[test]
    fn shaders_of_textures_into_tensors() {
        let fits = [
            Fit::Stretch,
            Fit::Letterbox {
                pad: 0.447,
                centered: true,
            },
        ];
        for format in [
            Format::R8_UNORM,
            Format::R8G8_UNORM,
            Format::R8G8B8A8_UNORM,
            Format::R8G8B8A8_UNORM_SRGB,
            Format::R16G16B16A16_FLOAT,
            Format::NV12,
            Format::P010,
        ] {
            for fit in fits {
                for order in [ChannelOrder::Rgb, ChannelOrder::Bgr] {
                    let desc = TextureToTensorDesc {
                        fit,
                        order,
                        mean: [0.485, 0.456, f32::MAX],
                        std: [1e-7, -1.0, 0.225],
                        yuv_full_range: order == ChannelOrder::Bgr,
                        ..Default::default()
                    };
                    let place = Placement::new(fit, [1920, 1080], [640, 640]);
                    let source = valid(to_tensor(format, [1920, 1080], [640, 640], place, &desc));
                    assert_eq!(source.contains("encode(c)"), format.is_srgb());
                    assert_eq!(source.contains("chroma"), format.is_planar());
                    assert_eq!(source.contains(".rrr"), format == Format::R8_UNORM);
                }
            }
        }
    }

    #[test]
    fn shaders_of_tensors_into_textures() {
        for format in [
            Format::R8_UNORM,
            Format::R16_FLOAT,
            Format::R32_FLOAT,
            Format::R8G8B8A8_UNORM,
            Format::B8G8R8A8_UNORM,
            Format::R10G10B10A2_UNORM,
            Format::R16G16B16A16_FLOAT,
            Format::R32G32B32A32_FLOAT,
        ] {
            let (name, _) = storage_format(format).unwrap();
            for channels in [1, 3, 4] {
                valid(to_texture(
                    name,
                    channels,
                    [640, 480],
                    &TensorToTextureDesc {
                        offset: [-0.5; 4],
                        ..Default::default()
                    },
                ));
            }
        }
        assert_eq!(storage_format(Format::R8G8B8A8_UNORM_SRGB), None);
    }
}
