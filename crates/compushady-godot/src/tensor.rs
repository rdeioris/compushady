use compushady::onnx::{
    Array as Tensor, ChannelOrder, ElementType, Fit, Placement, TextureToTensorDesc,
};
use godot::classes::image::Format;
use godot::classes::{Image, Resource, Texture2D};
use godot::prelude::*;

/// Numbers of any shape, as a model takes and gives them.
///
/// The elements are in ONNX order: the last dimension varies fastest.
#[derive(GodotClass)]
#[class(no_init, tool, base = RefCounted)]
pub struct OnnxTensor {
    pub array: Tensor,
}

pub fn sizes(shape: &PackedInt64Array) -> Result<Vec<usize>, String> {
    let size = |d: &i64| usize::try_from(*d).map_err(|_| format!("a dimension of {d}"));
    shape.as_slice().iter().map(size).collect()
}

fn element_type(name: &str) -> Option<ElementType> {
    (1..=16)
        .map(ElementType::from_onnx)
        .find(|element_type| element_type.to_string() == name)
}

/// The elements, each through `f`; `None` for types that are no plain numbers.
fn each<T>(array: &Tensor, float: fn(f64) -> T, integer: fn(i64) -> T) -> Option<Vec<T>> {
    macro_rules! read {
        ($type:ty, $f:ident, $as:ty) => {
            array
                .to_vec::<$type>()
                .ok()?
                .into_iter()
                .map(|v| $f(v as $as))
                .collect()
        };
    }
    Some(match array.element_type() {
        ElementType::Float32 => read!(f32, float, f64),
        ElementType::Float64 => read!(f64, float, f64),
        ElementType::Int8 => read!(i8, integer, i64),
        ElementType::Int16 => read!(i16, integer, i64),
        ElementType::Int32 => read!(i32, integer, i64),
        ElementType::Int64 => read!(i64, integer, i64),
        ElementType::Uint8 => read!(u8, integer, i64),
        ElementType::Uint16 => read!(u16, integer, i64),
        ElementType::Uint32 => read!(u32, integer, i64),
        ElementType::Uint64 => read!(u64, integer, i64),
        ElementType::Bool => read!(bool, integer, i64),
        _ => return None,
    })
}

/// Channels, height and width of an image tensor.
fn image_shape(shape: &[usize]) -> Option<[usize; 3]> {
    match *shape {
        [1, c, h, w] | [c, h, w] if [1, 3, 4].contains(&c) && h > 0 && w > 0 => Some([c, h, w]),
        _ => None,
    }
}

impl OnnxTensor {
    pub fn of(array: Tensor) -> Gd<Self> {
        Gd::from_object(OnnxTensor { array })
    }

    fn made(array: Result<Tensor, String>) -> Option<Gd<Self>> {
        array
            .map(OnnxTensor::of)
            .inspect_err(|error| godot_error!("{error}"))
            .ok()
    }

    fn numbers<T: compushady::onnx::Scalar>(
        shape: &PackedInt64Array,
        values: &[T],
    ) -> Option<Gd<Self>> {
        OnnxTensor::made(
            sizes(shape)
                .and_then(|shape| Tensor::new(&shape, values).map_err(|error| error.to_string())),
        )
    }
}

/// An image of a tensor of `[1, C, H, W]` or `[C, H, W]`: `value * scale + offset`.
pub fn image_of(array: &Tensor, scale: f32, offset: f32, bgr: bool) -> Result<Gd<Image>, String> {
    let wrong = || {
        format!(
            "an image is made of floats of [1, C, H, W] or [C, H, W] with 1, 3 or 4 channels, not of {} {:?}",
            array.element_type(),
            array.shape()
        )
    };
    let [c, h, w] = image_shape(array.shape()).ok_or_else(wrong)?;
    let values = array.to_vec::<f32>().map_err(|_| wrong())?;
    let mut bytes = Vec::with_capacity(c * h * w);
    for at in 0..h * w {
        for channel in 0..c {
            let from = if bgr && c >= 3 && channel < 3 {
                2 - channel
            } else {
                channel
            };
            let value = values[from * h * w + at] * scale + offset;
            bytes.push((value.clamp(0.0, 1.0) * 255.0).round() as u8);
        }
    }
    let format = match c {
        1 => Format::L8,
        3 => Format::RGB8,
        _ => Format::RGBA8,
    };
    let bytes = PackedByteArray::from(bytes);
    Image::create_from_data(w as i32, h as i32, false, format, &bytes).ok_or_else(wrong)
}

#[godot_api]
impl OnnxTensor {
    /// 32-bit floats. Null, and an error in the log, when `values` are not as many as `shape` says.
    #[func]
    fn from_float32(shape: PackedInt64Array, values: PackedFloat32Array) -> Option<Gd<OnnxTensor>> {
        OnnxTensor::numbers(&shape, values.as_slice())
    }

    #[func]
    fn from_int32(shape: PackedInt64Array, values: PackedInt32Array) -> Option<Gd<OnnxTensor>> {
        OnnxTensor::numbers(&shape, values.as_slice())
    }

    #[func]
    fn from_int64(shape: PackedInt64Array, values: PackedInt64Array) -> Option<Gd<OnnxTensor>> {
        OnnxTensor::numbers(&shape, values.as_slice())
    }

    /// Elements of any type but strings, by ONNX's name for it ("float", "double", "float16",
    /// "uint8", "bool" and so on), little endian.
    #[func]
    fn from_bytes(
        element: GString,
        shape: PackedInt64Array,
        bytes: PackedByteArray,
    ) -> Option<Gd<OnnxTensor>> {
        let Some(element) = element_type(&element.to_string()) else {
            godot_error!("ONNX has no element type {element:?}");
            return None;
        };
        OnnxTensor::made(sizes(&shape).and_then(|shape| {
            Tensor::from_bytes(element, &shape, bytes.to_vec()).map_err(|error| error.to_string())
        }))
    }

    /// The dimensions, none for a single number.
    #[func]
    fn get_shape(&self) -> PackedInt64Array {
        self.array.shape().iter().map(|d| *d as i64).collect()
    }

    /// ONNX's name for the type of the elements: "float", "int64" and so on.
    #[func]
    fn get_element_type(&self) -> GString {
        GString::from(&self.array.element_type().to_string())
    }

    /// The elements, converted when they are of another type. Empty, and an error in the log, for
    /// strings and for floats of 16 bits.
    #[func]
    fn to_float32_array(&self) -> PackedFloat32Array {
        self.converted(|v| v as f32, |v| v as f32)
    }

    /// The elements as 64-bit integers; floats lose their fraction.
    #[func]
    fn to_int64_array(&self) -> PackedInt64Array {
        self.converted(|v| v as i64, |v| v)
    }

    /// The elements as they are, little endian. Empty for strings.
    #[func]
    fn to_byte_array(&self) -> PackedByteArray {
        PackedByteArray::from(self.array.bytes().unwrap_or_default())
    }

    /// The elements of a tensor of strings.
    #[func]
    fn to_string_array(&self) -> PackedStringArray {
        let strings = self.array.strings().unwrap_or_default();
        strings.iter().map(GString::from).collect()
    }

    /// An image of a tensor of floats of `[1, C, H, W]` or `[C, H, W]` with 1, 3 or 4 channels: 0
    /// is black and 1 white, and what is outside is clamped. Null, and an error in the log, for
    /// others.
    #[func]
    fn to_image(&self) -> Option<Gd<Image>> {
        image_of(&self.array, 1.0, 0.0, false)
            .inspect_err(|error| godot_error!("{error}"))
            .ok()
    }
}

impl OnnxTensor {
    fn converted<T: Copy, P: FromIterator<T> + Default>(
        &self,
        float: fn(f64) -> T,
        integer: fn(i64) -> T,
    ) -> P {
        match each(&self.array, float, integer) {
            Some(values) => values.into_iter().collect(),
            None => {
                godot_error!(
                    "a tensor of {} has no plain numbers",
                    self.array.element_type()
                );
                P::default()
            }
        }
    }
}

/// A picture for a model's input, and how it becomes numbers: resized to the input, then
/// `(value - mean) / std` for each channel, where the values of a picture are from 0 to 1.
///
/// The input is of floats of `[1, 3, H, W]` or `[3, H, W]`. Give an Image or a Texture2D to a
/// session alone for the default: stretched over the input, values of 0 to 1, red first. A texture
/// goes into the model on the GPU, without a copy through the CPU, when it is an ImageTexture, a
/// CompressedTexture2D, a ViewportTexture or a Texture2DRD.
#[derive(GodotClass)]
#[class(no_init, tool, base = RefCounted)]
pub struct OnnxImage {
    pub source: Gd<Resource>,
    pub desc: TextureToTensorDesc,
}

/// A Dictionary of options that may be left out.
#[derive(Debug, Clone, Default, GodotConvert)]
#[godot(transparent)]
pub struct Choices(pub VarDictionary);

// SAFETY: the one that is kept, as the default, is read-only.
unsafe impl godot::meta::GodotImmutable for Choices {
    fn into_runtime_immutable(self) -> Self {
        Choices(self.0.into_read_only())
    }
}

fn three(value: &Variant) -> Option<[f32; 3]> {
    if let Ok(v) = value.try_to::<Vector3>() {
        return Some([v.x, v.y, v.z]);
    }
    let v = value.try_to::<f32>().ok()?;
    Some([v; 3])
}

pub fn order(value: &Variant) -> Option<ChannelOrder> {
    match value.try_to::<GString>().ok()?.to_string().as_str() {
        "rgb" => Some(ChannelOrder::Rgb),
        "bgr" => Some(ChannelOrder::Bgr),
        _ => None,
    }
}

fn picture_options(options: &VarDictionary) -> Result<TextureToTensorDesc, String> {
    let mut desc = TextureToTensorDesc::default();
    let mut fit = "stretch".to_string();
    let mut pad = 0.0;
    for (key, value) in options.iter_shared() {
        let name = key.to_string();
        let taken = match name.as_str() {
            "fit" => value.try_to::<GString>().ok().map(|v| fit = v.to_string()),
            "pad" => value.try_to::<f32>().ok().map(|v| pad = v),
            "mean" => three(&value).map(|v| desc.mean = v),
            "std" => three(&value).map(|v| desc.std = v),
            "order" => order(&value).map(|v| desc.order = v),
            _ => return Err(format!("OnnxImage has no option {name:?}")),
        };
        taken.ok_or_else(|| format!("OnnxImage: {name} cannot be {value}"))?;
    }
    desc.fit = match fit.as_str() {
        "stretch" => Fit::Stretch,
        "letterbox" => Fit::Letterbox {
            pad,
            centered: true,
        },
        "letterbox_top_left" => Fit::Letterbox {
            pad,
            centered: false,
        },
        other => return Err(format!("OnnxImage: fit cannot be {other:?}")),
    };
    Ok(desc)
}

/// Width and height of an Image or a Texture2D.
pub fn picture_size(source: &Gd<Resource>) -> Option<[u32; 2]> {
    let (w, h) = match source.clone().try_cast::<Image>() {
        Ok(image) => (image.get_width(), image.get_height()),
        Err(source) => {
            let texture = source.try_cast::<Texture2D>().ok()?;
            (texture.get_width(), texture.get_height())
        }
    };
    (w > 0 && h > 0).then_some([w as u32, h as u32])
}

#[godot_api]
impl OnnxImage {
    /// `source` is an Image or a Texture2D. The options, all with a default:
    ///
    /// - `fit`: "stretch", or "letterbox" to keep the proportions with the rest filled evenly on
    ///   both sides (YOLO), or "letterbox_top_left" with the picture in that corner (YOLOX);
    /// - `pad`: the value that fills, before `mean` and `std` (YOLO: 114.0 / 255.0);
    /// - `mean`, `std`: a number, or a Vector3 in the order of the input's channels;
    /// - `order`: "rgb" or "bgr".
    ///
    /// Null, and an error in the log, for others.
    #[func]
    fn create(
        source: Gd<Resource>,
        #[opt(default = &Choices::default())] options: Choices,
    ) -> Option<Gd<OnnxImage>> {
        if source.clone().try_cast::<Image>().is_err()
            && source.clone().try_cast::<Texture2D>().is_err()
        {
            godot_error!(
                "OnnxImage takes an Image or a Texture2D, not a {}",
                source.get_class()
            );
            return None;
        }
        match picture_options(&options.0) {
            Ok(desc) => Some(Gd::from_object(OnnxImage { source, desc })),
            Err(error) => {
                godot_error!("{error}");
                None
            }
        }
    }

    /// The part of an input of `input_size` (width, height) that the picture covers.
    #[func]
    fn get_placement(&self, input_size: Vector2i) -> Rect2i {
        let (Some(from), true) = (
            picture_size(&self.source),
            input_size.x > 0 && input_size.y > 0,
        ) else {
            return Rect2i::default();
        };
        let to = [input_size.x as u32, input_size.y as u32];
        let p = Placement::new(self.desc.fit, from, to);
        Rect2i::from_components(p.x as i32, p.y as i32, p.width as i32, p.height as i32)
    }

    /// The point of the picture, in its pixels, that is at `point` of an input of `input_size`
    /// (width, height): what the corners of a detector's boxes need.
    #[func]
    fn to_source(&self, point: Vector2, input_size: Vector2i) -> Vector2 {
        let place = self.get_placement(input_size);
        let Some([w, h]) = picture_size(&self.source).filter(|_| place.size.x > 0) else {
            return Vector2::ZERO;
        };
        Vector2::new(
            (point.x - place.position.x as f32) * w as f32 / place.size.x as f32,
            (point.y - place.position.y as f32) * h as f32 / place.size.y as f32,
        )
    }
}

/// The pixels of a picture, four channels each.
pub struct Pixels {
    pub size: [u32; 2],
    /// Whether the channels are 32-bit floats and not bytes.
    pub float: bool,
    pub bytes: Vec<u8>,
}

impl Pixels {
    /// Of an Image or a Texture2D: a texture of the GPU is read back, which waits for it.
    pub fn of(source: &Gd<Resource>) -> Result<Pixels, String> {
        let image = match source.clone().try_cast::<Image>() {
            // Converting changes it, and it is the caller's.
            Ok(image) => Some(image.duplicate_resource()),
            Err(source) => source.cast::<Texture2D>().get_image(),
        };
        let mut image = image
            .filter(|image| !image.is_empty())
            .ok_or("a picture without pixels")?;
        if image.is_compressed() {
            image.decompress();
        }
        image.clear_mipmaps();
        let float = matches!(
            image.get_format(),
            Format::RF
                | Format::RGF
                | Format::RGBF
                | Format::RGBAF
                | Format::RH
                | Format::RGH
                | Format::RGBH
                | Format::RGBAH
                | Format::RGBE9995
        );
        image.convert(if float { Format::RGBAF } else { Format::RGBA8 });
        Ok(Pixels {
            size: [image.get_width() as u32, image.get_height() as u32],
            float,
            bytes: image.get_data().to_vec(),
        })
    }

    fn texel(&self, x: u32, y: u32) -> [f32; 3] {
        let at = 4 * (y as usize * self.size[0] as usize + x as usize);
        [0, 1, 2].map(|c| {
            if self.float {
                let bytes = &self.bytes[4 * (at + c)..][..4];
                f32::from_le_bytes(bytes.try_into().unwrap())
            } else {
                f32::from(self.bytes[at + c]) / 255.0
            }
        })
    }

    /// The tensor of `shape` that `compushady::onnx::TextureToTensor` makes on the GPU: the same
    /// sums, for a model that runs on the CPU.
    pub fn tensor(&self, shape: &[usize], desc: &TextureToTensorDesc) -> Result<Tensor, String> {
        let [3, h, w] = image_shape(shape).unwrap_or_default() else {
            return Err(format!(
                "a picture into an input of {shape:?}: it takes [1, 3, H, W] or [3, H, W]"
            ));
        };
        if desc.std.contains(&0.0) {
            return Err(format!("std {:?}: a value divided by 0", desc.std));
        }
        let place = Placement::new(desc.fit, self.size, [w as u32, h as u32]);
        let pad = match desc.fit {
            Fit::Letterbox { pad, .. } => pad,
            _ => 0.0,
        };
        // The two texels around the middle of pixel `at` of `to`, and the weight of the second.
        let taps = |at: u32, size: u32, to: u32| {
            let position =
                ((2 * u64::from(at) + 1) * u64::from(size)).max(to.into()) - u64::from(to);
            let low = (position / (2 * u64::from(to))) as u32;
            let weight = (position % (2 * u64::from(to))) as f32 / (2 * u64::from(to)) as f32;
            (low, (low + 1).min(size - 1), weight)
        };
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| [0, 1, 2].map(|c| a[c] * (1.0 - t) + b[c] * t);
        let mut out = vec![0f32; 3 * h * w];
        for y in 0..h as u32 {
            for x in 0..w as u32 {
                let (px, py) = (x.wrapping_sub(place.x), y.wrapping_sub(place.y));
                let mut colour = [pad; 3];
                if px < place.width && py < place.height {
                    let (left, right, across) = taps(px, self.size[0], place.width);
                    let (top, bottom, down) = taps(py, self.size[1], place.height);
                    colour = mix(
                        mix(self.texel(left, top), self.texel(right, top), across),
                        mix(self.texel(left, bottom), self.texel(right, bottom), across),
                        down,
                    );
                }
                if desc.order == ChannelOrder::Bgr {
                    colour.reverse();
                }
                for (c, value) in colour.iter().enumerate() {
                    let at = c * h * w + y as usize * w + x as usize;
                    out[at] = (value - desc.mean[c]) / desc.std[c];
                }
            }
        }
        Tensor::new(shape, &out).map_err(|error| error.to_string())
    }
}
