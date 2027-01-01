//! ONNX vision models on compute shaders (spec docs/superpowers/specs/2026-12-22-onnx-design.md).
//!
//! A model is compiled for fixed shapes into generated WGSL kernels, recorded once.
//! Inputs and outputs are ordinary buffers of 32-bit floats or integers in ONNX order, so a model
//! runs between an application's own passes with no copy through the CPU.
//!
//! ```no_run
//! use compushady::*;
//! use compushady::onnx::{Model, Options, Session};
//! let device = Device::best(BackendKind::platform_default())?;
//! let model = Model::load(&std::fs::read("resnet50.onnx").unwrap())?;
//! let session = Session::new(&device, &model, Options::default().shape("data", [1, 3, 224, 224]))?;
//! // fill session.input("data")?.buffer(), then:
//! session.run()?;
//! // read session.outputs().next().unwrap().1.buffer()
//! # Ok::<(), compushady::Error>(())
//! ```
//!
//! Supported: opsets 7 to 29, static shapes, 32-bit floats and integers (see below), and the
//! operators of classification, detection, segmentation and audio networks:
//!
//! - convolution and pooling: Conv, ConvTranspose, MaxPool, AveragePool, GlobalAveragePool;
//! - elementwise, with broadcasting: Add, Sub, Mul, Div, Mod, Pow, Max, Min, Sum, Mean, Where,
//!   Cast;
//! - elementwise, of one tensor: Abs, Neg, Sign, Ceil, Floor, Round,
//!   Sqrt, Reciprocal, Exp, Expm1, Log, Log1p, Erf, Sin, Cos, Tan, Asin, Acos, Atan, Sinh, Cosh,
//!   Tanh, Asinh, Acosh, Atanh;
//! - activations: Relu, PRelu, LeakyRelu, ThresholdedRelu, Clip, Shrink, Sigmoid, HardSigmoid,
//!   HardSwish, Swish, Softplus, Softsign, Mish, Gelu, Elu, Selu, Celu;
//! - comparisons and booleans: Equal, Less, LessOrEqual, Greater, GreaterOrEqual, And, Or, Xor,
//!   Not. A model has no booleans as inputs or outputs, only between its nodes;
//! - matrices and reductions: Gemm, MatMul, Einsum, Softmax, LogSoftmax, ReduceSum, ReduceProd,
//!   ReduceMin, ReduceMax, ReduceMean, ReduceL1, ReduceL2, ReduceLogSum, ReduceLogSumExp,
//!   ReduceSumSquare, ArgMax, ArgMin;
//! - resampling: Resize, nearest and linear;
//! - moving data: Concat, Split, Slice, Gather, Pad, Transpose, Expand, Reshape, Flatten, Squeeze,
//!   Unsqueeze, Identity;
//! - BatchNormalization and Dropout, as a trained model has them;
//! - computed when the session is built: Constant, ConstantOfShape, EyeLike, Shape, Range, and
//!   which branch an If takes.
//!
//! [`Session::new`] lists every operator of a model that is not supported, except for a model
//! with NonMaxSuppression (that error only says to export the model without it) or an operator
//! set out of range.
//!
//! # Integers
//!
//! Tensors of int32 and int64 are both signed 32-bit integers on the GPU, which has no others in
//! every backend: [`Tensor::element_type`] says which of the two kinds of numbers a buffer holds. A
//! constant with a larger integer is an error where the GPU would read it, and what the GPU
//! computes wraps around at 32 bits. Constants and shapes computed on the CPU have all 64.
//!
//! Integers go through Add, Sub, Mul, Div, Mod, Max, Min, PRelu, the comparisons, Where, Cast,
//! Concat, Gather (as the data and as the indices) and the operators that only move data; every
//! other one takes floats. A [`Runner`] keeps a PRelu of integers on the CPU. ArgMax and ArgMin
//! make integers. Pad and Pow of integers are unsupported. A Cast is between floats, integers and
//! booleans. From a float to an integer it loses the fraction, and one the GPU finds out of range
//! becomes the nearest end of the range that a float holds (at most 2147483520), and a NaN gives no
//! particular value. An index of a Gather that is out of range is an error in ONNX, and in a model
//! of constant indices here too; one the GPU reads takes the first slice or the last.
//!
//! # Computed when the session is built
//!
//! What depends on constants and shapes alone never reaches the GPU: Shape and EyeLike (of any
//! tensor), Range, ConstantOfShape, and the elementwise and data-moving operators (Equal, Where,
//! Cast, Concat, Gather, Reshape, Transpose, Slice and the like, except Pad) whose inputs are all
//! constants.
//!
//! The condition of an If must be a constant too. Of an If only the branch it takes becomes part
//! of the session, but both may only have supported operators, and no other If.
//!
//! The shapes, axes, sizes, scales and pads that operators take as inputs must be constants, which
//! may be computed this way. The weights and biases of Conv, ConvTranspose and Gemm, the statistics
//! of BatchNormalization and the bounds of Clip must be initializers or Constant nodes themselves.
//! The other operators do not take a constant as data (a Conv of a constant image is unsupported);
//! the elementwise ones of two or more inputs, Concat, Gather, MatMul and Einsum read a constant
//! beside a computed tensor.
//!
//! At most 4194304 values are computed on the CPU for one model. Every value made counts, so
//! the copy of an initializer through a Reshape or a Transpose counts too, and so do the tables of
//! the H and W positions of every Resize and the indices of a Gather, also when it picks nothing.
//!
//! # Textures
//!
//! [`TextureToTensor`] writes a texture into a model's input: resized (stretched or letterboxed),
//! normalised, in RGB or BGR order. It reads the formats of colours and the NV12 and P010 pictures
//! of a video decoder. [`TensorToTexture`] writes an output of 1, 3 or 4 channels into a texture.
//! Each is one compute pass, so a frame goes through a model in one command list:
//!
//! ```no_run
//! # use compushady::*;
//! # use compushady::onnx::*;
//! # fn frame(device: &Device, session: &Session, camera: &Texture, screen: &Texture) -> Result<()> {
//! let fit = Fit::Letterbox { pad: 114.0 / 255.0, centered: true };
//! let before = TextureToTensor::new(camera, session.input("images")?, TextureToTensorDesc { fit, ..Default::default() })?;
//! // "masks" is an output of 1, 3 or 4 channels, `screen` a texture of its size.
//! let after = TensorToTexture::new(session.output("masks")?, screen, TensorToTextureDesc::default())?;
//! let mut list = device.create_command_list()?;
//! before.record(&mut list)?;
//! session.record(&mut list)?;
//! after.record(&mut list)?;
//! device.submit(list)?.wait()?;
//! // A box corner at (x, y) of the input is at this pixel of the camera's picture:
//! let corner = before.texture_point(320.0, 200.0);
//! # Ok(())
//! # }
//! ```
//!
//! # A model of any shape
//!
//! [`Runner`] runs a model node by node. It takes and returns [`Value`]s in memory, and the shapes
//! may differ from run to run. It has the operators above, in operator sets 7 to 29, for any batch
//! size, any number of spatial dimensions and every element type and mode of theirs (Resize with
//! cubic, for one) but those below. It also has these big operators, which it turns into small ones
//! that the GPU can do too: Attention, RotaryEmbedding, LayerNormalization, RMSNormalization,
//! InstanceNormalization, GroupNormalization, MeanVarianceNormalization. And it has these, on the CPU
//! alone:
//!
//! - elementwise: IsInf, IsNaN, CastLike;
//! - bits: BitShift, BitwiseAnd, BitwiseOr, BitwiseXor, BitwiseNot, BitCast;
//! - along axes: CumSum, CumProd, LogCumSumExp, Hardmax;
//! - by index: GatherElements, GatherND, ScatterElements, Scatter, ScatterND, TensorScatter, Compress,
//!   NonZero, OneHot, TopK, Unique;
//! - moving elements: Tile, Trilu, DepthToSpace, SpaceToDepth, ReverseSequence, CenterCropPad,
//!   Upsample;
//! - losses and windows: NegativeLogLikelihoodLoss, SoftmaxCrossEntropyLoss, HannWindow,
//!   HammingWindow, BlackmanWindow;
//! - other big ones: LpNormalization, LRN, AffineGrid, GeGLU, SwiGLU, GroupedMatMul,
//!   LinearAttention, CausalConvWithState;
//! - Det, Size;
//! - loops: Loop, Scan and SequenceMap. The nodes of their bodies can go to the GPU, as those of the
//!   branches of an If.
//!
//! It also runs the functions that a model defines, in their own operator sets. One with the name of
//! an operator takes its place, as ONNX says.
//!
//! Without a device all of it runs on the CPU, which is written to give the right numbers and not
//! to be fast. With one ([`RunnerOptions::device`]) neighbouring nodes that a [`Session`] could run
//! go to the GPU together, and the CPU does the rest. A node that makes a single boolean of values
//! from before such a group, as a comparison of two numbers does, stays on the CPU: the boolean is
//! mostly the condition of an If or a loop, which would wait for it to come back from the GPU.
//! [`Runner::report`] says where each node ran, and why not on the GPU:
//!
//! ```no_run
//! use compushady::*;
//! use compushady::onnx::{Array, Model, Place, Runner, RunnerOptions};
//! let device = Device::best(BackendKind::platform_default())?;
//! let model = Model::load(&std::fs::read("resnet50.onnx").unwrap())?;
//! let runner = Runner::new(&model, RunnerOptions::default().device(&device))?;
//! let image = Array::new(&[1, 3, 224, 224], &vec![0.0f32; 3 * 224 * 224])?;
//! let outputs = runner.run(&[("data", image.into())])?;
//! for node in runner.report().iter().filter(|node| node.place == Place::Cpu) {
//!     println!("{} {:?} is on the CPU: {}", node.operator, node.name, node.why);
//! }
//! # Ok::<(), compushady::Error>(())
//! ```
//!
//! The report has one line for each node of the file. A big operator is on the GPU when all that it
//! is made of is, and a call of a function when all nodes of the function are. If not, the line has the
//! reason of the first part that stayed on the CPU and had something to compute. A node in the body
//! of a loop is on the GPU if it was there in every pass. An Attention with a
//! mask, `is_causal`, a window or `nonpad_kv_seqlen` is always `Cpu`: "its masks are made on the CPU",
//! unless a part before them stayed there for a reason of its own, such as too little work. Only the
//! masks need to be there: what is after them can go to the GPU, and what is before them too, as
//! another piece, if it is work enough.
//!
//! When a device is worth it:
//!
//! - An image model whose nodes all go to the GPU takes milliseconds a run, and seconds on the CPU.
//! - The first run of a set of shapes compiles, which takes from a tenth of a second to about
//!   two seconds for such a model. Values computed in the run that give shapes, axes or bounds are
//!   part of the set: others compile again. The last 4 sets are kept, each with up to three compiled
//!   copies, or as many as one run had in use at once if that is more. Nodes that meet a new set in
//!   8 runs in a row are not compiled for others any more, and run on the CPU.
//! - An Equal of values from the CPU of at most 32 elements each is read when the nodes are
//!   compiled, so that what it picks can be a shape: other values compile again. Longer ones are
//!   data, and one of those with an int64 beyond 32 bits runs on the CPU.
//! - Each pass of a loop counts as a run. A pass cannot use a compiled copy whose values the next one
//!   still reads, so the first passes compile up to three copies of the same nodes, or more for a loop
//!   inside of another, each with its own weights. Later passes and runs of the same shapes compile
//!   nothing. A Slice whose bounds come from the number of the pass meets a new set in every pass, and
//!   is soon on the CPU with the nodes compiled with it. A Gather that takes that number as its index
//!   needs no new set.
//! - What is only carried from pass to pass stays on the GPU. What is stacked is read back in every
//!   pass, but not what the node leaves out. A condition is computed on the CPU, so what the body
//!   computes it from is read back in every pass, also if the node has no condition input. The
//!   elements that a Scan walks along come from the CPU in every pass.
//! - A `past_key` and `past_value` that grow by a token make every run such a set, and not only for
//!   the Attention: the nodes around it are compiled together with its parts. After 8 of these runs
//!   whole transformer blocks run on the CPU. A cache of one size does not change the shapes, with
//!   `nonpad_kv_seqlen` to say how much of it is filled: each piece is compiled once.
//! - Small pieces of work stay on the CPU, which does them sooner: see
//!   [`RunnerOptions::gpu_work`].
//! - A device without compute shaders changes nothing: all runs on the CPU.
//!
//! Use a [`Session`] where the model fits one and its data is on the GPU already, or stays there:
//! the values of a Runner start and end in the memory of the CPU.
//!
//! Where the GPU's numbers may be others than the CPU's, the CPU is used: for arithmetic of int64,
//! Div and Mod of integers, a Cast from floats to integers, an Equal of a tensor of floats with
//! itself (the usual test for NaN, as IsNaN, which is on the CPU alone), and a Resize to the
//! nearest that would pick other elements with places in 32-bit floats than in 64-bit ones (many
//! scales that are no whole number do). What may still differ with a device:
//!
//! - the last digits of floats;
//! - an intermediate value past the range of 32-bit floats: Sum, Mean and the reductions add and
//!   multiply in 64 bits on the CPU and in 32 on the GPU, which then gives an infinity, or 0 for
//!   the squares and products of very small values (ReduceL2, ReduceSumSquare, ReduceProd);
//! - numbers at the ends of that range: a float comparison on a GPU may take a subnormal number
//!   for 0, and on Apple's GPUs a division by a number above about 8e37 can give 0;
//! - what becomes of a NaN or an infinity, which depends on the GPU (the logarithm of 0 may be a
//!   large negative number, and ReduceLogSumExp of values that are all -inf may not be -inf);
//! - what ReduceLogSumExp loses of values far below the largest one: of [0, -20] it gives 0, not
//!   2e-9. LogSoftmax does not lose it;
//! - an index of a Gather that is out of range: an error on the CPU, while the GPU takes the first
//!   slice or the last;
//! - a broken model: some are an error on the CPU and run with a device.
//!
//! An AveragePool with both `ceil_mode` and `count_include_pad` always runs on the CPU, because
//! there a Runner and a Session differ. For a window over the end that `ceil_mode` adds, a Runner
//! counts the whole kernel, as the test suite of ONNX 1.24 has it. A Session does not, and PyTorch
//! and onnxruntime agree with the Session.
//!
//! In a browser there is only [`Runner::run_async`], and missing GPU memory is found too late for
//! the CPU to take over: see there.
//!
//! What a Runner does not do is an `Unsupported` error that says what it is:
//!
//! - Elements of float8, complex and string types, and of those of 2, 4 and 6 bits, are only moved,
//!   and strings compared by Equal: there is no computing with them, and no Cast to or from them.
//!   Tensors of 2, 4 and 6 bits are not read from the file.
//! - A Constant with `value_strings` is unsupported.
//! - Gemm, ReduceLogSum and ReduceLogSumExp of integers are unsupported, as is a BitCast of elements
//!   of less than a byte.
//! - Shrink of integers with a bias or lambd that is not finite is unsupported.
//! - BatchNormalization with a `spatial` of 0 (before operator set 9), or in training mode before
//!   operator set 14, is unsupported.
//! - A Dropout in training mode with a ratio other than 0 is unsupported: it needs random numbers.
//! - A MaxPool window that covers padding alone is unsupported, as is one of an AveragePool without
//!   `count_include_pad`.
//! - The side of a kernel, a stride, a dilation or a pad of a convolution or a pool is less than
//!   16777216, and a dilated kernel reaches over at most 1073741824 elements.
//! - Resize with `antialias` and nearest is unsupported.
//! - The mask of an Attention is of booleans or floats: one of integers is unsupported.
//! - Graphs inside of one another are at most 64 deep. Sparse tensors and weights in external data
//!   files are unsupported.
//! - A Loop or Scan that makes no pass needs the type of what it stacks in the file, and how many
//!   dimensions that has: the size of one that the file leaves open is 0.
//! - A function with a graph among its attributes is unsupported. Functions call one another at most
//!   64 deep. All calls of a model together become at most 262144 nodes, with the parts of the big
//!   operators, and 1048576 names of inputs and outputs, and copy at most 1 GiB of attributes,
//!   constants and names, 256 MiB where `usize` has 32 bits, as in a browser. A name that a graph
//!   reads from further out counts again for each graph between. [`Runner::new`] refuses more.
//! - A tensor has at most 32 dimensions.
//!
//! The values of one run take at most [`RunnerOptions::memory`] bytes: more is an `Unsupported`
//! error too. The working copies of a node, of up to 16 bytes an element (of strings, their length
//! and 24 bytes), are each checked against what is left of it, but come on top of it. With a device
//! so do the buffers of a run, which can take about as much again, and the weights and what stays
//! compiled on the GPU are not limited by it.
//!
//! The loops of a run make at most [`RunnerOptions::passes`] passes together. Nothing else bounds the
//! time of a run unless [`RunnerOptions::time`] is given: a small file can ask for hours of it. Either
//! error names the node. A run can end later than its time: what the device computes or compiles is
//! waited for, and so is an operator whose work is in proportion to its data.
//!
//! # Limits
//!
//! These are the limits of a [`Session`].
//!
//! - A model that calls functions of its own is unsupported: a [`Runner`] runs it.
//! - Conv and ConvTranspose are 1D or 2D, the pools 2D. The images of a batch times the channels
//!   are at most 65535. The channels are those of the output, and in a Conv or ConvTranspose without
//!   groups a quarter of them, rounded up. A GlobalAveragePool takes 64 times as many.
//! - A Resize also takes at most 65535 images times channels, and a Gemm a batch of at most 65535.
//! - A model exported for one image takes one image: export it again with a free batch size to run
//!   more at once.
//! - `auto_pad` other than NOTSET, dilations of a pool and `output_shape` of a ConvTranspose are
//!   unsupported.
//! - BatchNormalization must come right after a Conv or ConvTranspose whose output nothing else
//!   reads. What an If returns is not such an output, also when a Conv in its branch computed it.
//! - Gemm takes an `[N, K]` input, no `transA`, and a bias of one value or one for each output
//!   column (`[N]` or `[1, N]`, with N columns in the output).
//! - Einsum takes at most two inputs, and sums over at most 8 dimensions, after those that every
//!   input walks in the same order are joined into one.
//! - What Max, Min, ReduceMax, ReduceMin, ArgMax and ArgMin make of a NaN in a computed tensor
//!   depends on the GPU.
//! - An Equal of a tensor with itself is no test for NaN: the compiler of the GPU may take it for
//!   true.
//! - Swish takes no alpha closer to 0 than 1e-30, and Celu an alpha from about 3e-39 to 8e37.
//! - Pad takes no negative pads and no `wrap` mode, and reflects at most the size of the dimension
//!   less one. The value it pads with must be a finite constant.
//! - ReduceL1, ReduceL2, ReduceSumSquare and ReduceLogSum over no axes are unsupported.
//! - Resize changes H and W of a 4D tensor. Cubic, `antialias`, `exclude_outside`, the
//!   aspect-keeping policies, the `tf_` coordinate modes and Resize of opset 10 are unsupported.
//!   Where it keeps a size with a scale other than 1, the input is resampled by the scale, as the
//!   ONNX definition says; onnxruntime returns the input there.
//! - A tensor with no elements cannot be computed on the GPU.
//! - Weights in external data files are unsupported: the `.onnx` file must hold them.
//! - An output of the model that is an initializer or a Constant is unsupported. Floats
//!   and integers computed when the session is built are an output like others.
//! - Each node has its own copy of the weights it takes (those of Conv, ConvTranspose, Gemm and
//!   BatchNormalization). Together they are at most 4 times the floats in the file's constants and
//!   4194304 more: only a model that shares one constant among very many nodes needs more.
//! - What one thread of the GPU walks is at most 1048576 values: a line of Softmax, LogSoftmax,
//!   ArgMax or ArgMin, the block of a reduction, a GlobalAveragePool plane, a MaxPool or AveragePool
//!   kernel, the taps of a Conv or ConvTranspose, the inner size of a MatMul, what an Einsum sums,
//!   the columns of a Gemm. Nothing bounds the total work of
//!   one dispatch: a large enough model or batch can still make the driver reset the device. A
//!   batch can be split over several runs.
//!
//! - A tensor has at most 32 dimensions, and a model at most 4096 dispatches.
//!
//! The device's own limits, on the size of a buffer and of a dispatch, are checked when the
//! session is built.
//!
//! The `onnx` feature turns on `naga`, which reads the kernels' WGSL. On D3D12 they then go
//! through DXC and on Metal through SPIRV-Cross: with `default-features = false`, enable `dxc`
//! or `spirv-cross` beside the backend. Vulkan needs neither.
//!
//! # Files from elsewhere
//!
//! A broken file is an error, and reading any file ([`Model::load`]) takes memory in proportion to
//! its size (up to a few hundred times it) and a bounded amount of work on the CPU. Creating a
//! session asks for much more: it makes a pipeline and a few buffers for each dispatch, so that
//! even a small valid file can take minutes and gigabytes of memory. Such a file can also want
//! buffers up to the device's limits, and dispatches long enough to lose the device. A [`Runner`]
//! with a device compiles in the same way, during its runs. Run models you do not trust in a
//! process, and on a device, that you can afford to lose.

mod control;
mod cpu;
mod graph;
mod image;
mod islands;
mod kernels;
mod passes;
mod plan;
mod proto;
mod rewrite;
mod runner;
mod session;
mod stack;
mod stretch;
#[doc(hidden)]
pub mod testing;
mod value;
mod view;

pub use image::{
    ChannelOrder, Fit, Placement, TensorToTexture, TensorToTextureDesc, TextureToTensor,
    TextureToTensorDesc, YuvMatrix,
};
pub use plan::{Plan, PlanBuffer, PlanDispatch, PlanShader, PlanTensor, TexturePass};
pub use runner::{NodeReport, Place, Runner, RunnerOptions};
pub use session::{Options, Session, Tensor};
pub use value::{Array, Scalar, Value};

use crate::Result;

/// One dimension of a model's input or output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Dim {
    Fixed(usize),
    /// Left open by the model (a batch size, an image size): its name there, or `?`.
    Free(String),
}

/// The type of a tensor's elements. [`Session`] takes inputs and outputs of
/// [`Float32`](Self::Float32), [`Int32`](Self::Int32) and [`Int64`](Self::Int64), and keeps the
/// last two both in 32 bits. It displays as ONNX's own name: `float`, `float16`, `int64`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ElementType {
    Float32,
    Float64,
    Float16,
    BFloat16,
    Int8,
    Int16,
    Int32,
    Int64,
    Uint8,
    Uint16,
    Uint32,
    Uint64,
    Bool,
    String,
    /// Another type, by its number in ONNX's `TensorProto.DataType`. 0 is a type the file does
    /// not give, or a value that is no tensor. A number may get a variant of its own later: name a
    /// type with [`from_onnx`](Self::from_onnx), not with this.
    Other(i32),
}

impl ElementType {
    /// Whether it is one of the floats that are computed with.
    pub(crate) fn is_float(self) -> bool {
        use ElementType::*;
        matches!(self, Float16 | BFloat16 | Float32 | Float64)
    }

    /// Its number in `TensorProto.DataType`.
    pub(crate) fn to_onnx(self) -> i32 {
        match self {
            ElementType::Other(number) => number,
            known => (1..=16)
                .find(|number| ElementType::from_onnx(*number) == known)
                .expect("every named type has a number up to 16"),
        }
    }

    /// The type of this number in `TensorProto.DataType`.
    pub fn from_onnx(number: i32) -> ElementType {
        match number {
            proto::FLOAT => ElementType::Float32,
            2 => ElementType::Uint8,
            3 => ElementType::Int8,
            4 => ElementType::Uint16,
            5 => ElementType::Int16,
            proto::INT32 => ElementType::Int32,
            proto::INT64 => ElementType::Int64,
            8 => ElementType::String,
            proto::BOOL => ElementType::Bool,
            10 => ElementType::Float16,
            11 => ElementType::Float64,
            12 => ElementType::Uint32,
            13 => ElementType::Uint64,
            16 => ElementType::BFloat16,
            other => ElementType::Other(other),
        }
    }
}

impl std::fmt::Display for ElementType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ElementType::Float32 => "float",
            ElementType::Float64 => "double",
            ElementType::Float16 => "float16",
            ElementType::BFloat16 => "bfloat16",
            ElementType::Int8 => "int8",
            ElementType::Int16 => "int16",
            ElementType::Int32 => "int32",
            ElementType::Int64 => "int64",
            ElementType::Uint8 => "uint8",
            ElementType::Uint16 => "uint16",
            ElementType::Uint32 => "uint32",
            ElementType::Uint64 => "uint64",
            ElementType::Bool => "bool",
            ElementType::String => "string",
            ElementType::Other(0) => "undefined",
            ElementType::Other(number) => return write!(f, "type {number}"),
        })
    }
}

/// What the file says of an input or an output of the model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValueInfo {
    /// The name [`Options::shape`], [`Session::input`] and [`Session::output`] take.
    pub name: String,
    pub element_type: ElementType,
    /// The dimensions in ONNX order, none for a scalar. `None` when the file gives no shape: an
    /// input then needs one in [`Options`].
    pub shape: Option<Vec<Dim>>,
}

/// An operator a model uses.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Operator {
    /// ONNX's name for it (`Conv`), after its domain when that is not ONNX's own
    /// (`com.microsoft.Gelu`).
    pub name: String,
    /// The version of its operator set the model asks for; 0 when the file does not give it.
    pub opset: i64,
    /// How many nodes of the model are this operator.
    pub count: usize,
}

/// A parsed ONNX file. It belongs to no device: [`Session`] compiles it for one.
pub struct Model {
    pub(crate) bytes: Vec<u8>,
    inputs: Vec<ValueInfo>,
    outputs: Vec<ValueInfo>,
    operators: Vec<Operator>,
}

pub(crate) fn info(value: &proto::ValueInfoProto) -> ValueInfo {
    let shape = value.dims.as_ref().map(|dims| {
        dims.iter()
            .map(|d| match d {
                proto::DimProto::Value(v) if *v > 0 => {
                    usize::try_from(*v).map_or_else(|_| Dim::Free("?".into()), Dim::Fixed)
                }
                proto::DimProto::Param(name) => Dim::Free(name.to_string()),
                _ => Dim::Free("?".into()),
            })
            .collect()
    });
    ValueInfo {
        name: value.name.to_string(),
        element_type: ElementType::from_onnx(value.elem_type),
        shape,
    }
}

impl Model {
    /// Reads the contents of a `.onnx` file. Operators and element types are checked later, by
    /// [`Session::new`]: a model it refuses can still be described.
    pub fn load(bytes: &[u8]) -> Result<Model> {
        let parsed = proto::parse_model(bytes)?;
        let constants: std::collections::HashSet<&str> =
            parsed.graph.initializers.iter().map(|t| t.name).collect();
        // Old exporters list the initializers among the inputs.
        let inputs = parsed
            .graph
            .inputs
            .iter()
            .filter(|i| !constants.contains(i.name))
            .map(info)
            .collect();
        let outputs = parsed.graph.outputs.iter().map(info).collect();
        let mut counts = std::collections::BTreeMap::new();
        let mut graphs = vec![&parsed.graph];
        while let Some(graph) = graphs.pop() {
            for node in &graph.nodes {
                *counts.entry(parsed.operator(node)).or_insert(0) += 1;
                graphs.extend(node.attributes.iter().filter_map(|a| a.g.as_deref()));
            }
        }
        Ok(Model {
            bytes: bytes.to_vec(),
            inputs,
            outputs,
            operators: counts
                .into_iter()
                .map(|((name, opset), count)| Operator { name, opset, count })
                .collect(),
        })
    }

    /// The inputs the caller fills, in the file's order: not the weights, which old files list too.
    pub fn inputs(&self) -> &[ValueInfo] {
        &self.inputs
    }

    /// The outputs, in the file's order.
    pub fn outputs(&self) -> &[ValueInfo] {
        &self.outputs
    }

    /// The operators the model uses, sorted by name, whether they are supported or not, with those of
    /// the graphs that its nodes have, as the branches of an If and the body of a Loop. A call of a
    /// function that the model defines is one of them, with the function's name after its domain; what
    /// the function itself uses is not listed.
    pub fn operators(&self) -> &[Operator] {
        &self.operators
    }
}
