//! compushady::onnx over the C ABI (feature `onnx`): ONNX models on compute shaders.
//!
//! - Inputs and outputs are named by their kind (`COMPUSHADY_ONNX_INPUT` or `_OUTPUT`) and their
//!   index in the arrays of `compushady_onnx_session_tensors`.
//! - The arrays given out, and the strings in them, belong to the model or the session and live
//!   as long as it does. Resources and fences given out are the caller's to free.
//! - Models and sessions can be used from any thread. The runs of one session share its buffers.
//! - A NUL in a name of the file is given out as a space: an input with such a name cannot be
//!   given a shape.
//! - The layouts of the structs may grow until version 1.0.0: declare them as the version you load
//!   has them.

use super::*;
use cs::onnx::{ChannelOrder, Dim, Fit, Model, Options, Session, Tensor, TensorToTexture, TensorToTextureDesc, TextureToTensor, TextureToTensorDesc, ValueInfo, YuvMatrix};

pub const COMPUSHADY_ONNX_INPUT: u32 = 0;
pub const COMPUSHADY_ONNX_OUTPUT: u32 = 1;

/// One dimension of a model's input or output.
#[repr(C)]
pub struct CompushadyOnnxDim {
    /// 0 when the model leaves it open.
    pub size: u64,
    /// An open dimension's name in the file, or `?`; NULL when `size` is given.
    pub name: *const c_char,
}

/// What the file says of an input or an output.
#[repr(C)]
pub struct CompushadyOnnxValueInfo {
    pub name: *const c_char,
    /// ONNX's name of the element type: `float`, `int64`.
    pub element_type: *const c_char,
    pub dims: *const CompushadyOnnxDim,
    pub rank: u32,
    /// 0 when the file gives no shape.
    pub has_shape: u32,
}

#[repr(C)]
pub struct CompushadyOnnxOperator {
    pub name: *const c_char,
    /// The version of its operator set; 0 when the file does not give it.
    pub opset: i64,
    /// How many nodes of the model are this operator.
    pub count: u64,
}

/// The shape of an input whose dimensions the model leaves open.
#[repr(C)]
pub struct CompushadyOnnxShape {
    pub input: *const c_char,
    pub sizes: *const u64,
    pub rank: u32,
}

/// An input or an output of a session.
#[repr(C)]
pub struct CompushadyOnnxTensor {
    pub name: *const c_char,
    pub sizes: *const u64,
    pub rank: u32,
    /// What the buffer holds, by ONNX's name: `float`, or `int32` also where the model has int64.
    pub element_type: *const c_char,
}

pub const COMPUSHADY_ONNX_FIT_STRETCH: u32 = 0;
pub const COMPUSHADY_ONNX_FIT_LETTERBOX: u32 = 1;

pub const COMPUSHADY_ONNX_ORDER_RGB: u32 = 0;
pub const COMPUSHADY_ONNX_ORDER_BGR: u32 = 1;

pub const COMPUSHADY_ONNX_YUV_BT601: u32 = 0;
pub const COMPUSHADY_ONNX_YUV_BT709: u32 = 1;
pub const COMPUSHADY_ONNX_YUV_BT2020: u32 = 2;

/// NULL instead of it: stretched, RGB, `mean` 0 and `std` 1. A zeroed struct is refused, as its
/// `std` is 0.
#[repr(C)]
pub struct CompushadyOnnxTextureToTensorDesc {
    /// `COMPUSHADY_ONNX_FIT_*`.
    pub fit: u32,
    /// Letterbox: the value around the picture, before `mean` and `std`.
    pub pad: f32,
    /// Letterbox: not 0 to have the picture in the middle, 0 at the top left.
    pub centered: u32,
    /// `COMPUSHADY_ONNX_ORDER_*`.
    pub order: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// NV12 and P010: `COMPUSHADY_ONNX_YUV_*`.
    pub yuv_matrix: u32,
    /// NV12 and P010.
    pub yuv_full_range: u32,
}

/// NULL instead of it: RGB, `scale` 1 and `offset` 0.
#[repr(C)]
pub struct CompushadyOnnxTensorToTextureDesc {
    /// `COMPUSHADY_ONNX_ORDER_*`.
    pub order: u32,
    pub scale: [f32; 4],
    pub offset: [f32; 4],
}

/// Where the picture is in the input, in its pixels.
#[repr(C)]
pub struct CompushadyOnnxPlacement {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The strings and arrays that the structs given out point at.
#[derive(Default)]
struct Kept {
    strings: Vec<CString>,
    dims: Vec<Vec<CompushadyOnnxDim>>,
    sizes: Vec<Vec<u64>>,
}

impl Kept {
    // What a string or an array holds stays in place when the vector it is in grows.
    fn string(&mut self, s: &str) -> *const c_char {
        self.strings.push(c_string(s));
        self.strings[self.strings.len() - 1].as_ptr()
    }

    fn value(&mut self, info: &ValueInfo) -> CompushadyOnnxValueInfo {
        let dims: Vec<CompushadyOnnxDim> = (info.shape.iter().flatten())
            .map(|dim| match dim {
                Dim::Fixed(size) => CompushadyOnnxDim { size: *size as u64, name: ptr::null() },
                Dim::Free(name) => CompushadyOnnxDim { size: 0, name: self.string(name) },
            })
            .collect();
        let value = CompushadyOnnxValueInfo {
            name: self.string(&info.name),
            element_type: self.string(&info.element_type.to_string()),
            dims: dims.as_ptr(),
            rank: dims.len() as u32,
            has_shape: info.shape.is_some() as u32,
        };
        self.dims.push(dims);
        value
    }

    fn tensor(&mut self, (name, tensor): (&str, &Tensor)) -> CompushadyOnnxTensor {
        let sizes: Vec<u64> = tensor.shape().iter().map(|size| *size as u64).collect();
        let value = CompushadyOnnxTensor {
            name: self.string(name),
            sizes: sizes.as_ptr(),
            rank: sizes.len() as u32,
            element_type: self.string(&tensor.element_type().to_string()),
        };
        self.sizes.push(sizes);
        value
    }
}

/// A parsed file; free it with `compushady_onnx_model_free`.
pub struct CompushadyOnnxModel {
    model: Model,
    /// By kind.
    values: [Vec<CompushadyOnnxValueInfo>; 2],
    operators: Vec<CompushadyOnnxOperator>,
    _kept: Kept,
}

/// A model compiled for a device; free it with `compushady_onnx_session_free`.
pub struct CompushadyOnnxSession {
    session: Session,
    /// By kind.
    tensors: [Vec<CompushadyOnnxTensor>; 2],
    labels: Vec<*const c_char>,
    _kept: Kept,
}

// The pointers in them are to what they own, which nothing changes.
unsafe impl Send for CompushadyOnnxModel {}
unsafe impl Sync for CompushadyOnnxModel {}
unsafe impl Send for CompushadyOnnxSession {}
unsafe impl Sync for CompushadyOnnxSession {}

// The lines above would also hide a `Model` or a `Session` that stopped being one of the two.
const _: () = {
    const fn send_sync<T: Send + Sync>() {}
    send_sync::<Model>();
    send_sync::<Session>();
};

pub struct CompushadyOnnxTextureToTensor(TextureToTensor);
pub struct CompushadyOnnxTensorToTexture(TensorToTexture);

fn kind_arg(kind: u32) -> Result<usize, i32> {
    match kind {
        COMPUSHADY_ONNX_INPUT | COMPUSHADY_ONNX_OUTPUT => Ok(kind as usize),
        _ => Err(value_error(format!("invalid ONNX tensor kind: {kind}"))),
    }
}

unsafe fn tensor_arg<'a>(session: *const CompushadyOnnxSession, kind: u32, index: u32) -> Result<&'a Tensor, i32> {
    let s = unsafe { obj(session)? };
    let found = match kind_arg(kind)? as u32 {
        COMPUSHADY_ONNX_INPUT => s.session.inputs().nth(index as usize),
        _ => s.session.outputs().nth(index as usize),
    };
    found.map(|(_, tensor)| tensor).ok_or_else(|| value_error(format!("the ONNX session has no tensor {index} of this kind")))
}

fn order_arg(order: u32) -> Result<ChannelOrder, i32> {
    match order {
        COMPUSHADY_ONNX_ORDER_RGB => Ok(ChannelOrder::Rgb),
        COMPUSHADY_ONNX_ORDER_BGR => Ok(ChannelOrder::Bgr),
        _ => Err(value_error(format!("invalid channel order: {order}"))),
    }
}

unsafe fn put_array<T>(array: &[T], items: *mut *const T, count: *mut usize) -> Result<(), i32> {
    unsafe {
        put(items, array.as_ptr())?;
        put(count, array.len())
    }
}

/// Parses the contents of a `.onnx` file, which it copies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_load(data: *const u8, size: usize, model: *mut *mut CompushadyOnnxModel) -> i32 {
    guard(|| {
        if data.is_null() && size != 0 {
            return Err(value_error("NULL data".into()));
        }
        let m = Model::load(unsafe { bytes_arg(data, size) }).check()?;
        let mut kept = Kept::default();
        let values = [m.inputs(), m.outputs()].map(|values| values.iter().map(|value| kept.value(value)).collect());
        let operators = (m.operators().iter())
            .map(|operator| CompushadyOnnxOperator { name: kept.string(&operator.name), opset: operator.opset, count: operator.count as u64 })
            .collect();
        unsafe { out(model, CompushadyOnnxModel { model: m, values, operators, _kept: kept }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_free(model: *mut CompushadyOnnxModel) {
    unsafe { free(model) }
}

/// The inputs or the outputs of the file, in its order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_values(model: *const CompushadyOnnxModel, kind: u32, values: *mut *const CompushadyOnnxValueInfo, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(model)?.values[kind_arg(kind)?], values, count) })
}

/// The operators the model uses, supported or not, sorted by name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_operators(model: *const CompushadyOnnxModel, operators: *mut *const CompushadyOnnxOperator, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(model)?.operators, operators, count) })
}

/// Compiles the model for the device. `shapes` gives the inputs with open dimensions a shape.
/// `COMPUSHADY_ERROR_UNSUPPORTED` for a model with operators, types or sizes that cannot run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_create(
    device: *const CompushadyDevice, model: *const CompushadyOnnxModel, shapes: *const CompushadyOnnxShape, shape_count: u32, session: *mut *mut CompushadyOnnxSession,
) -> i32 {
    guard(|| {
        let (d, m) = unsafe { (obj(device)?, obj(model)?) };
        let mut options = Options::default();
        for shape in unsafe { array_arg(shapes, shape_count, "shapes")? } {
            let sizes = unsafe { array_arg(shape.sizes, shape.rank, "sizes")? };
            let sizes: Result<Vec<usize>, _> = sizes.iter().map(|size| usize::try_from(*size)).collect();
            options = options.shape(unsafe { str_arg(shape.input)? }, sizes.map_err(|_| value_error("a dimension is too large".into()))?);
        }
        let s = Session::new(&d.0, &m.model, options).check()?;
        let mut kept = Kept::default();
        let tensors = [s.inputs().map(|t| kept.tensor(t)).collect(), s.outputs().map(|t| kept.tensor(t)).collect()];
        let labels = s.kernel_labels().into_iter().map(|label| kept.string(label)).collect();
        unsafe { out(session, CompushadyOnnxSession { session: s, tensors, labels, _kept: kept }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_free(session: *mut CompushadyOnnxSession) {
    unsafe { free(session) }
}

/// The inputs or the outputs, in the model's order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_tensors(session: *const CompushadyOnnxSession, kind: u32, tensors: *mut *const CompushadyOnnxTensor, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(session)?.tensors[kind_arg(kind)?], tensors, count) })
}

/// The buffer of an input or an output: 32-bit floats or integers, as the tensor's `element_type`
/// says, in ONNX order, default heap, stride 4. Free it as any resource.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_buffer(session: *const CompushadyOnnxSession, kind: u32, index: u32, buffer: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let tensor = unsafe { tensor_arg(session, kind, index)? };
        unsafe { out(buffer, CompushadyResource(tensor.buffer().clone())) }
    })
}

/// One label for each dispatch, in order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_kernel_labels(session: *const CompushadyOnnxSession, labels: *mut *const *const c_char, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(session)?.labels, labels, count) })
}

/// Appends the model's dispatches to the list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_record(session: *const CompushadyOnnxSession, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let s = unsafe { obj(session)? };
        unsafe { with_list(list, |l| s.session.record(l).check()) }
    })
}

/// Runs the model on what the input buffers hold, and waits for it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_run(session: *const CompushadyOnnxSession) -> i32 {
    guard(|| unsafe { obj(session)? }.session.run().check())
}

/// Runs the model without waiting; `fence` receives its completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_run_submit(session: *const CompushadyOnnxSession, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        // Before the run: an error means that nothing was submitted.
        if fence.is_null() {
            return Err(value_error("NULL output pointer".into()));
        }
        let f = unsafe { obj(session)? }.session.run_submit().check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// What writes `texture` into an input of the session, of 3 channels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_create(
    texture: *const CompushadyResource, session: *const CompushadyOnnxSession, kind: u32, index: u32, desc: *const CompushadyOnnxTextureToTensorDesc, object: *mut *mut CompushadyOnnxTextureToTensor,
) -> i32 {
    guard(|| {
        let (texture, tensor) = unsafe { (&obj(texture)?.0, tensor_arg(session, kind, index)?) };
        let desc = match unsafe { desc.as_ref() } {
            None => TextureToTensorDesc::default(),
            Some(d) => TextureToTensorDesc {
                fit: match d.fit {
                    COMPUSHADY_ONNX_FIT_STRETCH => Fit::Stretch,
                    COMPUSHADY_ONNX_FIT_LETTERBOX => Fit::Letterbox { pad: d.pad, centered: d.centered != 0 },
                    other => return Err(value_error(format!("invalid fit: {other}"))),
                },
                order: order_arg(d.order)?,
                mean: d.mean,
                std: d.std,
                yuv_matrix: match d.yuv_matrix {
                    COMPUSHADY_ONNX_YUV_BT601 => YuvMatrix::Bt601,
                    COMPUSHADY_ONNX_YUV_BT709 => YuvMatrix::Bt709,
                    COMPUSHADY_ONNX_YUV_BT2020 => YuvMatrix::Bt2020,
                    other => return Err(value_error(format!("invalid YUV matrix: {other}"))),
                },
                yuv_full_range: d.yuv_full_range != 0,
            },
        };
        let t = TextureToTensor::new(texture, tensor, desc).check()?;
        unsafe { out(object, CompushadyOnnxTextureToTensor(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_free(object: *mut CompushadyOnnxTextureToTensor) {
    unsafe { free(object) }
}

/// Reads another texture of the same size and format from the next record on. Not while another
/// thread records this pass: a video picture is two binds, and the pass could get one of each
/// picture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_set_texture(object: *const CompushadyOnnxTextureToTensor, texture: *const CompushadyResource) -> i32 {
    guard(|| unsafe { obj(object)?.0.set_texture(&obj(texture)?.0).check() })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_placement(object: *const CompushadyOnnxTextureToTensor, placement: *mut CompushadyOnnxPlacement) -> i32 {
    guard(|| {
        let p = unsafe { obj(object)? }.0.placement();
        unsafe { put(placement, CompushadyOnnxPlacement { x: p.x, y: p.y, width: p.width, height: p.height }) }
    })
}

/// The point of the texture, in its pixels, that is at (`x`, `y`) of the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_texture_point(object: *const CompushadyOnnxTextureToTensor, x: f32, y: f32, texture_x: *mut f32, texture_y: *mut f32) -> i32 {
    guard(|| unsafe {
        let point = obj(object)?.0.texture_point(x, y);
        put(texture_x, point.0)?;
        put(texture_y, point.1)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_record(object: *const CompushadyOnnxTextureToTensor, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let t = unsafe { obj(object)? };
        unsafe { with_list(list, |l| t.0.record(l).check()) }
    })
}

/// What writes an output of the session, of 1, 3 or 4 channels, into `texture`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_create(
    session: *const CompushadyOnnxSession, kind: u32, index: u32, texture: *const CompushadyResource, desc: *const CompushadyOnnxTensorToTextureDesc, object: *mut *mut CompushadyOnnxTensorToTexture,
) -> i32 {
    guard(|| {
        let (tensor, texture) = unsafe { (tensor_arg(session, kind, index)?, &obj(texture)?.0) };
        let desc = match unsafe { desc.as_ref() } {
            None => TensorToTextureDesc::default(),
            Some(d) => TensorToTextureDesc { order: order_arg(d.order)?, scale: d.scale, offset: d.offset },
        };
        let t = TensorToTexture::new(tensor, texture, desc).check()?;
        unsafe { out(object, CompushadyOnnxTensorToTexture(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_free(object: *mut CompushadyOnnxTensorToTexture) {
    unsafe { free(object) }
}

/// Writes another texture of the same size and format from now on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_set_texture(object: *const CompushadyOnnxTensorToTexture, texture: *const CompushadyResource) -> i32 {
    guard(|| unsafe { obj(object)?.0.set_texture(&obj(texture)?.0).check() })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_record(object: *const CompushadyOnnxTensorToTexture, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let t = unsafe { obj(object)? };
        unsafe { with_list(list, |l| t.0.record(l).check()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cs::onnx::testing::ModelBuilder;

    unsafe fn text<'a>(p: *const c_char) -> &'a str {
        unsafe { CStr::from_ptr(p) }.to_str().unwrap()
    }

    #[test]
    fn a_model_is_described_in_arrays_it_owns() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1, 3]).input_of("open", 7, None).output("y", &[2, 3]);
        b.node("Relu", &["x"], &["y"], &[]);
        let bytes = b.build();
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(bytes.as_ptr(), bytes.len(), &mut model) }, COMPUSHADY_OK);
        drop(bytes);

        let (mut values, mut count) = (ptr::null(), 0);
        assert_eq!(unsafe { compushady_onnx_model_values(model, COMPUSHADY_ONNX_INPUT, &mut values, &mut count) }, COMPUSHADY_OK);
        let inputs = unsafe { slice::from_raw_parts(values, count) };
        let [x, open] = inputs else { panic!("{count} inputs") };
        assert_eq!(unsafe { (text(x.name), text(x.element_type), x.rank, x.has_shape) }, ("x", "float", 2, 1));
        let dims = unsafe { slice::from_raw_parts(x.dims, 2) };
        assert_eq!((dims[0].size, unsafe { text(dims[0].name) }), (0, "N"));
        assert_eq!((dims[1].size, dims[1].name.is_null()), (3, true));
        assert_eq!(unsafe { (text(open.name), text(open.element_type), open.rank, open.has_shape) }, ("open", "int64", 0, 0));

        let mut operators = ptr::null();
        assert_eq!(unsafe { compushady_onnx_model_operators(model, &mut operators, &mut count) }, COMPUSHADY_OK);
        assert_eq!(count, 1);
        let relu = unsafe { &*operators };
        assert_eq!((unsafe { text(relu.name) }, relu.opset, relu.count), ("Relu", 13, 1));

        assert_eq!(unsafe { compushady_onnx_model_values(model, 2, &mut values, &mut count) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_onnx_model_free(model) };
    }

    #[test]
    fn a_nul_in_a_name_is_given_out_as_a_space() {
        let mut b = ModelBuilder::new(13);
        b.input("x\0in", &[3]).output("y\0out", &[3]);
        b.node("Re\0lu", &["x\0in"], &["y\0out"], &[]);
        let bytes = b.build();
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(bytes.as_ptr(), bytes.len(), &mut model) }, COMPUSHADY_OK);
        for (kind, name) in [(COMPUSHADY_ONNX_INPUT, "x in"), (COMPUSHADY_ONNX_OUTPUT, "y out")] {
            let (mut values, mut count) = (ptr::null(), 0);
            assert_eq!(unsafe { compushady_onnx_model_values(model, kind, &mut values, &mut count) }, COMPUSHADY_OK);
            assert_eq!((count, unsafe { text((*values).name) }), (1, name));
        }
        let (mut operators, mut count) = (ptr::null(), 0);
        assert_eq!(unsafe { compushady_onnx_model_operators(model, &mut operators, &mut count) }, COMPUSHADY_OK);
        assert_eq!((count, unsafe { text((*operators).name) }), (1, "Re lu"));
        unsafe { compushady_onnx_model_free(model) };
    }

    #[test]
    fn null_output_pointers_are_errors() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[3]).output("y", &[3]).node("Relu", &["x"], &["y"], &[]);
        let bytes = b.build();
        assert_eq!(unsafe { compushady_onnx_model_load(bytes.as_ptr(), bytes.len(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(bytes.as_ptr(), bytes.len(), &mut model) }, COMPUSHADY_OK);
        let (mut values, mut operators, mut count) = (ptr::null(), ptr::null(), 0);
        unsafe {
            assert_eq!(compushady_onnx_model_values(model, COMPUSHADY_ONNX_INPUT, ptr::null_mut(), &mut count), COMPUSHADY_ERROR_VALUE);
            assert_eq!(compushady_onnx_model_values(model, COMPUSHADY_ONNX_INPUT, &mut values, ptr::null_mut()), COMPUSHADY_ERROR_VALUE);
            assert_eq!(compushady_onnx_model_operators(model, ptr::null_mut(), &mut count), COMPUSHADY_ERROR_VALUE);
            assert_eq!(compushady_onnx_model_operators(model, &mut operators, ptr::null_mut()), COMPUSHADY_ERROR_VALUE);
            compushady_onnx_model_free(model);
        }
    }

    #[test]
    fn broken_files_and_null_pointers_are_errors() {
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(b"not a model".as_ptr(), 11, &mut model) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_onnx_model_load(ptr::null(), 11, &mut model) }, COMPUSHADY_ERROR_VALUE);
        assert!(model.is_null());
        assert_eq!(unsafe { compushady_onnx_session_run(ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_onnx_session_run_submit(ptr::null(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_onnx_model_free(ptr::null_mut()) };
    }
}
