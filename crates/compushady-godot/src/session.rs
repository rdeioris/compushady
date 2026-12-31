use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use compushady::onnx::{
    Array as Tensor, Dim, ElementType, Model, Runner, RunnerOptions, TensorToTextureDesc,
    TextureToTensorDesc, Value, ValueInfo,
};
use godot::classes::{
    Engine as GodotEngine, ImageTexture, Resource, SceneTree, Texture2D, Texture2Drd,
};
use godot::global::Error as GdError;
use godot::prelude::*;

use crate::gpu::{self, Gpu, Input, Refusal, Shared, on_render_thread};
use crate::model::OnnxModel;
use crate::tensor::{Choices, OnnxImage, OnnxTensor, Pixels, image_of, order, picture_size, sizes};

type Shapes = Vec<(String, Vec<usize>)>;

#[derive(Clone, Copy, PartialEq)]
enum Backend {
    Auto,
    Gpu,
    Cpu,
}

/// What other threads tell a session. Those about a model compiled for other shapes since are not
/// for it any more: the number is that of the compilation.
struct Event {
    of: u64,
    what: What,
}

enum What {
    Compiled(Result<Engine, String>),
    /// Whether the last weights are up.
    Uploaded(Result<bool, String>),
    /// The inputs of the run of this number.
    Written(u64, Result<(), String>),
    /// An output of the run of this number on the GPU.
    Read(u64, usize, Vec<u8>),
    /// All the outputs of a run on the CPU.
    Ran(Result<Vec<(String, Value)>, String>),
}

enum Engine {
    Gpu(Shared),
    /// With the reason that it is not the GPU.
    Cpu(Arc<Runner>, String),
}

/// A thread that compiles.
struct Worker {
    thread: Option<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
}

impl Drop for Worker {
    /// It uses the RenderingDevice, which must not go before it: the wait is for one pipeline.
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

enum Stage {
    /// Nothing is compiled.
    New,
    Compiling(#[allow(dead_code)] Worker),
    Uploading(Shared),
    Ready(Engine),
}

/// An input as it was given.
enum Given {
    Tensor(Tensor),
    Picture(Gd<Resource>, TextureToTensorDesc),
}

/// A run that was asked for.
enum Run {
    /// It waits for the model to be compiled.
    Waiting(Vec<Given>),
    /// The inputs are written; the dispatches from this one on are not recorded.
    Recording(usize),
    /// Everything is with the GPU; these outputs came back.
    Reading(Vec<Option<Vec<u8>>>),
    /// A thread runs it.
    Cpu,
}

/// A texture that shows an output.
struct Shown {
    output: usize,
    desc: TensorToTextureDesc,
    texture: Gd<Texture2D>,
}

/// What there is to tell the game.
enum News {
    Prepared,
    Completed(VarDictionary),
    Failed(String),
}

struct State {
    model: Arc<Model>,
    backend: Backend,
    /// Those of the options, for inputs that the model leaves open.
    given: Shapes,
    per_frame: usize,
    read_outputs: bool,
    stage: Stage,
    /// What the model is compiled for, or being so.
    shapes: Shapes,
    compilation: u64,
    run: Option<Run>,
    /// The number of the last run: one that failed may still have events to come.
    runs: u64,
    shown: Vec<Shown>,
    sender: Sender<Event>,
    events: Receiver<Event>,
    news: Vec<News>,
}

fn message(error: compushady::Error) -> String {
    error.to_string()
}

fn guarded<T>(f: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|_| Err("a bug in compushady: see the log".into()))
}

/// The dimensions of an input: those the options give, else the model's, where `None` is open.
fn dimensions(info: &ValueInfo, given: &Shapes) -> Option<Vec<Option<usize>>> {
    if let Some((_, shape)) = given.iter().find(|(name, _)| *name == info.name) {
        return Some(shape.iter().map(|d| Some(*d)).collect());
    }
    let dims = info.shape.as_ref()?;
    let size = |dim: &Dim| match dim {
        Dim::Fixed(size) => Some(*size),
        Dim::Free(_) => None,
    };
    Some(dims.iter().map(size).collect())
}

/// The shape of `count` numbers without one: one dimension may be open.
fn shape_of_count(info: &ValueInfo, given: &Shapes, count: usize) -> Result<Vec<usize>, String> {
    let more = || {
        format!(
            "input {:?} leaves its shape open: give an OnnxTensor, or the option \"shapes\"",
            info.name
        )
    };
    let dims = dimensions(info, given).ok_or_else(more)?;
    let known: usize = dims.iter().flatten().product();
    if dims.iter().filter(|dim| dim.is_none()).count() > 1 {
        return Err(more());
    }
    let open = count.checked_div(known).unwrap_or(0);
    let shape: Vec<usize> = dims.iter().map(|dim| dim.unwrap_or(open)).collect();
    if shape.iter().product::<usize>() != count {
        return Err(format!(
            "input {:?} takes {shape:?}, not {count} numbers",
            info.name
        ));
    }
    Ok(shape)
}

/// The shape of an input that a picture goes into: one image, the picture's own size where the
/// model leaves it open.
fn shape_of_picture(
    info: &ValueInfo,
    given: &Shapes,
    [w, h]: [u32; 2],
) -> Result<Vec<usize>, String> {
    let dims = dimensions(info, given).unwrap_or_else(|| vec![None; 4]);
    let own = [1, 3, h as usize, w as usize];
    let own = match dims.len() {
        4 => &own[..],
        3 => &own[1..],
        _ => {
            return Err(format!(
                "input {:?} takes no picture: it has {} dimensions",
                info.name,
                dims.len()
            ));
        }
    };
    Ok(dims
        .iter()
        .zip(own)
        .map(|(dim, own)| dim.unwrap_or(*own))
        .collect())
}

fn to_given(
    info: &ValueInfo,
    given: &Shapes,
    value: &Variant,
) -> Result<(Given, Vec<usize>), String> {
    fn numbers<T: compushady::onnx::Scalar>(
        info: &ValueInfo,
        given: &Shapes,
        values: &[T],
    ) -> Result<(Given, Vec<usize>), String> {
        let shape = shape_of_count(info, given, values.len())?;
        let array = Tensor::new(&shape, values).map_err(message)?;
        Ok((Given::Tensor(array), shape))
    }
    if let Ok(tensor) = value.try_to::<Gd<OnnxTensor>>() {
        let array = tensor.bind().array.clone();
        let shape = array.shape().to_vec();
        return Ok((Given::Tensor(array), shape));
    }
    if value.get_type() == VariantType::PACKED_FLOAT32_ARRAY {
        return numbers(info, given, value.to::<PackedFloat32Array>().as_slice());
    }
    if value.get_type() == VariantType::PACKED_INT64_ARRAY {
        return numbers(info, given, value.to::<PackedInt64Array>().as_slice());
    }
    if value.get_type() == VariantType::PACKED_INT32_ARRAY {
        return numbers(info, given, value.to::<PackedInt32Array>().as_slice());
    }
    let (source, desc) = match value.try_to::<Gd<OnnxImage>>() {
        Ok(image) => (image.bind().source.clone(), image.bind().desc),
        Err(_) => match value.try_to::<Gd<Resource>>() {
            Ok(source) => (source, TextureToTensorDesc::default()),
            Err(_) => {
                return Err(format!(
                    "input {:?} takes an OnnxTensor, a packed array, an Image, a Texture2D or an OnnxImage, not {value}",
                    info.name
                ));
            }
        },
    };
    let size = picture_size(&source)
        .ok_or_else(|| format!("input {:?}: a picture without pixels", info.name))?;
    let shape = shape_of_picture(info, given, size)?;
    Ok((Given::Picture(source, desc), shape))
}

/// Textures whose RID is the one of all their pixels, on the GPU.
fn is_direct(source: &Gd<Resource>) -> Option<Rid> {
    let direct = [
        "ImageTexture",
        "CompressedTexture2D",
        "ViewportTexture",
        "Texture2DRD",
    ];
    let class = source.get_class().to_string();
    direct
        .contains(&class.as_str())
        .then(|| source.clone().cast::<Texture2D>().get_rid())
}

impl State {
    fn tell(&self) -> impl Fn(What) + Send + Sync + 'static {
        let (sender, of) = (self.sender.clone(), self.compilation);
        move |what| {
            // Nobody listens once the session is gone.
            let _ = sender.send(Event { of, what });
        }
    }

    /// The shapes of all inputs, if they are known before a run.
    fn known(&self) -> Option<Shapes> {
        let shape = |info: &ValueInfo| {
            let shape: Option<Vec<usize>> = dimensions(info, &self.given)?.into_iter().collect();
            Some((info.name.clone(), shape?))
        };
        self.model.inputs().iter().map(shape).collect()
    }

    fn compile(&mut self, shapes: Shapes) {
        // The textures lose what they show.
        for shown in &mut self.shown {
            if let Ok(mut texture) = shown.texture.clone().try_cast::<Texture2Drd>() {
                texture.set_texture_rd_rid(Rid::Invalid);
            }
        }
        // Waits for a thread that compiles for others.
        self.stage = Stage::New;
        self.compilation += 1;
        self.shapes = shapes.clone();
        let cancelled = Arc::new(AtomicBool::new(false));
        let (model, backend, tell, stop) = (
            self.model.clone(),
            self.backend,
            self.tell(),
            cancelled.clone(),
        );
        let device = gpu::device().is_some();
        let thread = std::thread::spawn(move || {
            let made = guarded(|| {
                let refused = if backend == Backend::Cpu {
                    "the option \"backend\" is \"cpu\"".to_string()
                } else if !device {
                    "Godot has no RenderingDevice: it runs headless, or with the Compatibility renderer".to_string()
                } else {
                    match Gpu::compile(&model, &shapes, &stop) {
                        Ok(gpu) => return Ok(Engine::Gpu(Arc::new(Mutex::new(gpu)))),
                        Err(Refusal::Unsupported(why)) => why,
                        Err(Refusal::Error(why)) => return Err(why),
                        Err(Refusal::Cancelled) => return Err("cancelled".into()),
                    }
                };
                if backend == Backend::Gpu {
                    return Err(refused);
                }
                let runner = Runner::new(&model, RunnerOptions::default()).map_err(message)?;
                Ok(Engine::Cpu(Arc::new(runner), refused))
            });
            tell(What::Compiled(made));
        });
        self.stage = Stage::Compiling(Worker {
            thread: Some(thread),
            cancelled,
        });
    }

    /// Takes a run, which `step` then does.
    fn start(&mut self, inputs: &VarDictionary) -> Result<(), String> {
        let infos = self.model.inputs().to_vec();
        for key in inputs.keys_array().iter_shared() {
            if !infos.iter().any(|info| info.name == key.to_string()) {
                let names: Vec<&str> = infos.iter().map(|info| info.name.as_str()).collect();
                return Err(format!(
                    "the model has no input {:?}, only {names:?}",
                    key.to_string()
                ));
            }
        }
        let mut given = Vec::new();
        let mut shapes = Vec::new();
        for info in &infos {
            let value = inputs
                .get(info.name.as_str())
                .ok_or_else(|| format!("no value for the input {:?}", info.name))?;
            let (value, shape) = to_given(info, &self.given, &value)?;
            if let Given::Tensor(array) = &value
                && array.element_type() != info.element_type
            {
                return Err(format!(
                    "input {:?} takes {}, not {}",
                    info.name,
                    info.element_type,
                    array.element_type()
                ));
            }
            given.push(value);
            shapes.push((info.name.clone(), shape));
        }
        // The CPU takes any shapes.
        let any = matches!(self.stage, Stage::Ready(Engine::Cpu(..)));
        if matches!(self.stage, Stage::New) || !any && shapes != self.shapes {
            self.compile(shapes);
        } else if any {
            self.shapes = shapes;
        }
        self.runs += 1;
        self.run = Some(Run::Waiting(given));
        Ok(())
    }

    fn fail(&mut self, error: String) {
        self.run = None;
        self.news.push(News::Failed(error));
    }

    /// A frame's worth of work; with `all`, as much as there is.
    fn step(&mut self, all: bool) {
        match &self.stage {
            Stage::Uploading(gpu) => {
                let (gpu, tell) = (gpu.clone(), self.tell());
                on_render_thread(move |rd| {
                    tell(What::Uploaded(guarded(|| {
                        gpu.lock().unwrap().upload(rd, all)
                    })))
                });
            }
            Stage::Ready(engine) => match (engine, self.run.take()) {
                (Engine::Gpu(gpu), Some(Run::Waiting(given))) => {
                    let gpu = gpu.clone();
                    self.write(gpu, given);
                }
                (Engine::Gpu(gpu), Some(Run::Recording(first))) => {
                    let gpu = gpu.clone();
                    self.record(gpu, first, all);
                }
                (Engine::Cpu(runner, _), Some(Run::Waiting(given))) => {
                    let runner = runner.clone();
                    self.run_on_cpu(runner, given);
                }
                (_, run) => self.run = run,
            },
            Stage::New | Stage::Compiling(_) => {}
        }
    }

    fn write(&mut self, gpu: Shared, given: Vec<Given>) {
        let types: Vec<ElementType> = self
            .model
            .inputs()
            .iter()
            .map(|info| info.element_type)
            .collect();
        let inputs: Result<Vec<Input>, String> = given
            .into_iter()
            .zip(types)
            .map(|(given, element_type)| match given {
                Given::Tensor(array) => {
                    let takes = match element_type {
                        ElementType::Int64 => ElementType::Int32,
                        other => other,
                    };
                    gpu::words(&array, takes).map(Input::Bytes)
                }
                Given::Picture(source, desc) => match is_direct(&source) {
                    Some(rid) => Ok(Input::Texture(rid, desc)),
                    None => Pixels::of(&source).map(|pixels| Input::Pixels(pixels, desc)),
                },
            })
            .collect();
        let inputs = match inputs {
            Ok(inputs) => inputs,
            Err(error) => return self.fail(error),
        };
        let (tell, run) = (self.tell(), self.runs);
        on_render_thread(move |rd| {
            let mut gpu = gpu.lock().unwrap();
            let written = guarded(|| {
                let mut inputs = inputs.into_iter().enumerate();
                inputs.try_for_each(|(index, input)| gpu.write(rd, index, input))
            });
            tell(What::Written(run, written));
        });
        self.run = Some(Run::Recording(0));
    }

    fn record(&mut self, gpu: Shared, first: usize, all: bool) {
        let (total, outputs) = {
            let gpu = gpu.lock().unwrap();
            (gpu.dispatches(), gpu.outputs().len())
        };
        let count = if all || self.per_frame == 0 {
            usize::MAX
        } else {
            self.per_frame
        };
        let last = first.saturating_add(count) >= total;
        let tell = Arc::new(self.tell());
        let (read, run) = (self.read_outputs, self.runs);
        on_render_thread(move |rd| {
            let gpu = gpu.lock().unwrap();
            gpu.record(rd, first, count);
            if !last || !read {
                return;
            }
            for index in 0..outputs {
                let (buffer, size) = gpu.output(index);
                if size == 0 {
                    tell(What::Read(run, index, Vec::new()));
                } else if all {
                    let data = rd.buffer_get_data_ex(buffer).size_bytes(size).done();
                    tell(What::Read(run, index, data.to_vec()));
                } else {
                    let tell = tell.clone();
                    let done = Callable::from_sync_fn("compushady", move |args: &[&Variant]| {
                        let data = args[0].to::<PackedByteArray>();
                        tell(What::Read(run, index, data.to_vec()));
                    });
                    rd.buffer_get_data_async_ex(buffer, &done)
                        .size_bytes(size)
                        .done();
                }
            }
        });
        if !last {
            self.run = Some(Run::Recording(first + count));
        } else if read && outputs > 0 {
            self.run = Some(Run::Reading(vec![None; outputs]));
        } else {
            self.news.push(News::Completed(VarDictionary::new()));
        }
    }

    fn run_on_cpu(&mut self, runner: Arc<Runner>, given: Vec<Given>) {
        enum Ready {
            Tensor(Tensor),
            Pixels(Pixels, TextureToTensorDesc),
        }
        let given: Result<Vec<Ready>, String> = given
            .into_iter()
            .map(|given| match given {
                Given::Tensor(array) => Ok(Ready::Tensor(array)),
                Given::Picture(source, desc) => {
                    Pixels::of(&source).map(|pixels| Ready::Pixels(pixels, desc))
                }
            })
            .collect();
        let given = match given {
            Ok(given) => given,
            Err(error) => return self.fail(error),
        };
        let (tell, shapes) = (self.tell(), self.shapes.clone());
        std::thread::spawn(move || {
            tell(What::Ran(guarded(|| {
                let mut inputs = Vec::new();
                for (given, (name, shape)) in given.into_iter().zip(&shapes) {
                    let array = match given {
                        Ready::Tensor(array) => array,
                        Ready::Pixels(pixels, desc) => pixels.tensor(shape, &desc)?,
                    };
                    inputs.push((name.as_str(), Value::from(array)));
                }
                runner.run(&inputs).map_err(message)
            })));
        });
        self.run = Some(Run::Cpu);
    }

    fn handle(&mut self, event: Event) {
        if event.of != self.compilation {
            return;
        }
        match event.what {
            What::Compiled(Ok(Engine::Gpu(gpu))) => self.stage = Stage::Uploading(gpu),
            What::Compiled(Ok(engine)) => {
                self.stage = Stage::Ready(engine);
                self.show_again();
                self.news.push(News::Prepared);
            }
            What::Uploaded(Ok(true)) => {
                if let Stage::Uploading(gpu) = &self.stage {
                    self.stage = Stage::Ready(Engine::Gpu(gpu.clone()));
                    self.show_again();
                    self.news.push(News::Prepared);
                }
            }
            What::Uploaded(Ok(false)) | What::Written(_, Ok(())) => {}
            What::Compiled(Err(error)) | What::Uploaded(Err(error)) => {
                self.stage = Stage::New;
                self.fail(error);
            }
            What::Written(run, Err(error)) => {
                if run == self.runs && self.run.is_some() {
                    self.fail(error);
                }
            }
            What::Read(run, index, bytes) => {
                let Some(Run::Reading(read)) = &mut self.run else {
                    return;
                };
                if run != self.runs {
                    return;
                }
                read[index] = Some(bytes);
                if read.iter().any(|bytes| bytes.is_none()) {
                    return;
                }
                let Some(Run::Reading(read)) = self.run.take() else {
                    unreachable!()
                };
                match self.tensors(read.into_iter().flatten().collect()) {
                    Ok(outputs) => self.news.push(News::Completed(outputs)),
                    Err(error) => self.fail(error),
                }
            }
            What::Ran(Err(error)) => self.fail(error),
            What::Ran(Ok(values)) => {
                self.run = None;
                match self.ran(values) {
                    Ok(outputs) => self.news.push(News::Completed(outputs)),
                    Err(error) => self.fail(error),
                }
            }
        }
    }

    /// The outputs of the GPU, of the types the model gives them.
    fn tensors(&self, read: Vec<Vec<u8>>) -> Result<VarDictionary, String> {
        let Stage::Ready(Engine::Gpu(gpu)) = &self.stage else {
            return Err("the model was compiled again".into());
        };
        let gpu = gpu.lock().unwrap();
        let mut outputs = VarDictionary::new();
        for ((bytes, tensor), info) in read
            .into_iter()
            .zip(gpu.outputs())
            .zip(self.model.outputs())
        {
            let mut array =
                Tensor::from_bytes(tensor.element_type, &tensor.shape, bytes).map_err(message)?;
            if info.element_type == ElementType::Int64 {
                let wide: Vec<i64> = array
                    .to_vec::<i32>()
                    .map_err(message)?
                    .into_iter()
                    .map(i64::from)
                    .collect();
                array = Tensor::new(&tensor.shape, &wide).map_err(message)?;
            }
            outputs.set(tensor.name.as_str(), &OnnxTensor::of(array));
        }
        Ok(outputs)
    }

    fn ran(&mut self, values: Vec<(String, Value)>) -> Result<VarDictionary, String> {
        for shown in &mut self.shown {
            let array = values[shown.output]
                .1
                .array()
                .ok_or("an output that is no tensor")?;
            let bgr = shown.desc.order == compushady::onnx::ChannelOrder::Bgr;
            let image = image_of(array, shown.desc.scale[0], shown.desc.offset[0], bgr)?;
            if let Ok(mut texture) = shown.texture.clone().try_cast::<ImageTexture>() {
                texture.set_image(&image);
            }
        }
        let mut outputs = VarDictionary::new();
        if self.read_outputs {
            for (name, value) in values {
                let Value::Array(array) = value else {
                    return Err(format!("output {name:?} is no tensor"));
                };
                outputs.set(name.as_str(), &OnnxTensor::of(array));
            }
        }
        Ok(outputs)
    }

    /// The texture of an output, for a model that is ready.
    fn show(
        &self,
        output: usize,
        desc: TensorToTextureDesc,
        old: Option<Gd<Texture2D>>,
    ) -> Result<Shown, String> {
        let texture = match &self.stage {
            Stage::Ready(Engine::Gpu(gpu)) => {
                let mut rd = gpu::device().ok_or("Godot has no RenderingDevice")?;
                let rid = gpu.lock().unwrap().add_texture(&mut rd, output, &desc)?;
                let old = old.and_then(|old| old.try_cast::<Texture2Drd>().ok());
                let mut texture = old.unwrap_or_else(Texture2Drd::new_gd);
                texture.set_texture_rd_rid(rid);
                texture.upcast()
            }
            Stage::Ready(Engine::Cpu(..)) => old.unwrap_or_else(|| ImageTexture::new_gd().upcast()),
            _ => return Err("the model is not compiled yet: wait for the signal prepared".into()),
        };
        Ok(Shown {
            output,
            desc,
            texture,
        })
    }

    /// The textures given out before, for a model compiled again.
    fn show_again(&mut self) {
        for shown in std::mem::take(&mut self.shown) {
            match self.show(shown.output, shown.desc, Some(shown.texture)) {
                Ok(shown) => self.shown.push(shown),
                Err(error) => godot_error!("OnnxSession: {error}"),
            }
        }
    }

    fn is_idle(&self) -> bool {
        self.run.is_none() && matches!(self.stage, Stage::New | Stage::Ready(_))
    }
}

/// Runs an OnnxModel, a part of it each frame, so that the game goes on.
///
/// The model runs on the GPU, in compute shaders on the RenderingDevice that Godot draws with; or
/// on the CPU, on a thread of its own, which is slow: for a model with something the GPU does not
/// take, with the Compatibility renderer and headless.
///
/// ```gdscript
/// var session := OnnxSession.create(load("res://yolo11n.onnx"))
/// session.completed.connect(func(outputs): print(outputs["output0"].get_shape()))
/// session.failed.connect(func(error): push_error(error))
/// session.run_async({"images": OnnxImage.create(texture, {"fit": "letterbox"})})
/// ```
///
/// Keep the session in a variable: when nothing refers to it any more, its run is dropped. Use it
/// from the main thread.
#[derive(GodotClass)]
#[class(no_init, base = RefCounted)]
pub struct OnnxSession {
    state: State,
    connected: bool,
    base: Base<RefCounted>,
}

fn tree() -> Option<Gd<SceneTree>> {
    GodotEngine::singleton().get_main_loop()?.try_cast().ok()
}

#[godot_api]
impl OnnxSession {
    /// The model is compiled: a run starts at once. Also after a run with inputs of other shapes.
    #[signal]
    fn prepared();

    /// A run is done. `outputs` has an OnnxTensor for each name; it is empty when `read_outputs`
    /// is false.
    #[signal]
    fn completed(outputs: VarDictionary);

    /// The model could not be compiled, or a run failed.
    #[signal]
    fn failed(error: GString);

    /// A session of `model`. When the shapes of all its inputs are known it compiles the model
    /// now, on a thread; else at the first run, for the shapes of its inputs. The options, all with
    /// a default:
    ///
    /// - `backend`: "auto", or "gpu" or "cpu" for that one alone;
    /// - `shapes`: a Dictionary with the shapes of inputs that the model leaves open, as
    ///   `{"images": [1, 3, 640, 640]}`;
    /// - `dispatches_per_frame`: how many of the model's compute dispatches each frame gets, for a
    ///   model that takes too long for one. 0, the default, is all of them;
    /// - `read_outputs`: false leaves the outputs on the GPU, for `output_texture`.
    ///
    /// Null, and an error in the log, for others.
    #[func]
    fn create(
        model: Gd<OnnxModel>,
        #[opt(default = &Choices::default())] options: Choices,
    ) -> Option<Gd<OnnxSession>> {
        let (sender, events) = channel();
        let mut state = State {
            model: model.bind().model.clone(),
            backend: Backend::Auto,
            given: Vec::new(),
            per_frame: 0,
            read_outputs: true,
            stage: Stage::New,
            shapes: Vec::new(),
            compilation: 0,
            run: None,
            runs: 0,
            shown: Vec::new(),
            sender,
            events,
            news: Vec::new(),
        };
        if let Err(error) = state.set_options(&options.0) {
            godot_error!("OnnxSession: {error}");
            return None;
        }
        if let Some(shapes) = state.known() {
            state.compile(shapes);
        }
        let mut session = Gd::from_init_fn(|base| OnnxSession {
            state,
            connected: false,
            base,
        });
        session.bind_mut().connect();
        Some(session)
    }

    /// Starts a run and returns; the signal completed has its outputs, some frames later.
    /// `inputs` has a value for each input's name:
    ///
    /// - an OnnxTensor;
    /// - a PackedFloat32Array, PackedInt32Array or PackedInt64Array, for an input whose shape is
    ///   known but for one dimension;
    /// - an Image, a Texture2D or an OnnxImage.
    ///
    /// ERR_BUSY while another run is not done (skip the frame, or await completed), and
    /// ERR_INVALID_PARAMETER, with an error in the log, for inputs the model does not take.
    #[func]
    fn run_async(&mut self, inputs: VarDictionary) -> GdError {
        if self.state.run.is_some() {
            return GdError::ERR_BUSY;
        }
        if let Err(error) = self.state.start(&inputs) {
            godot_error!("OnnxSession: {error}");
            return GdError::ERR_INVALID_PARAMETER;
        }
        self.connect();
        GdError::OK
    }

    /// Runs the model and waits: the game stands still, also while the model compiles. For tools
    /// and tests. The outputs, as the signal completed has them; empty, and an error in the log,
    /// when it fails or another run is not done. It emits none of the signals but prepared.
    #[func(gd_self)]
    fn run(mut this: Gd<Self>, inputs: VarDictionary) -> VarDictionary {
        let outputs = {
            let mut this = this.bind_mut();
            this.run_now(&inputs)
        };
        let (outputs, prepared) = outputs.unwrap_or_else(|error| {
            godot_error!("OnnxSession: {error}");
            (VarDictionary::new(), false)
        });
        if prepared {
            this.signals().prepared().emit();
        }
        outputs
    }

    /// Whether a run is not done.
    #[func]
    fn is_busy(&self) -> bool {
        self.state.run.is_some()
    }

    /// Whether the model is compiled.
    #[func]
    fn is_prepared(&self) -> bool {
        matches!(self.state.stage, Stage::Ready(_))
    }

    /// "gpu" or "cpu", or "" before the model is compiled.
    #[func]
    fn get_backend(&self) -> GString {
        match &self.state.stage {
            Stage::Ready(Engine::Gpu(_)) => "gpu".into(),
            Stage::Ready(Engine::Cpu(..)) => "cpu".into(),
            _ => "".into(),
        }
    }

    /// Why the model does not run on the GPU; "" when it does.
    #[func]
    fn get_cpu_reason(&self) -> GString {
        match &self.state.stage {
            Stage::Ready(Engine::Cpu(_, why)) => GString::from(why),
            _ => "".into(),
        }
    }

    /// The model's compute dispatches, for the option `dispatches_per_frame`; 0 on the CPU and
    /// before the model is compiled.
    #[func]
    fn get_dispatch_count(&self) -> i64 {
        match &self.state.stage {
            Stage::Ready(Engine::Gpu(gpu)) => gpu.lock().unwrap().dispatches() as i64,
            _ => 0,
        }
    }

    /// A texture that shows an output of `[1, C, H, W]` or `[C, H, W]` with 1, 3 or 4 channels: each
    /// run from now on writes it, on the GPU without a copy through the CPU. Wait for the signal
    /// prepared first. The options, all with a default:
    ///
    /// - `scale`, `offset`: the texture gets `value * scale + offset`, where 0 is black and 1 white;
    /// - `order`: "rgb" or "bgr".
    ///
    /// Null, and an error in the log, for an output that is no picture. It shows nothing any more
    /// when the session is gone.
    #[func]
    fn output_texture(
        &mut self,
        name: GString,
        #[opt(default = &Choices::default())] options: Choices,
    ) -> Option<Gd<Texture2D>> {
        let shown = self.state.shown_output(&name.to_string(), &options.0);
        match shown {
            Ok(shown) => {
                let texture = shown.texture.clone();
                self.state.shown.push(shown);
                Some(texture)
            }
            Err(error) => {
                godot_error!("OnnxSession: {error}");
                None
            }
        }
    }

    /// Connected to SceneTree.process_frame while there is something to do.
    #[func(gd_self)]
    fn _advance(mut this: Gd<Self>) {
        let news = {
            let mut this = this.bind_mut();
            let state = &mut this.state;
            state.take_events();
            state.step(false);
            // What ran at once.
            state.take_events();
            let news = std::mem::take(&mut state.news);
            if state.is_idle() {
                this.disconnect();
            }
            news
        };
        // Nothing is borrowed: a handler may start the next run.
        for news in news {
            match news {
                News::Prepared => this.signals().prepared().emit(),
                News::Completed(outputs) => this.signals().completed().emit(&outputs),
                News::Failed(error) => this.signals().failed().emit(&GString::from(&error)),
            }
        }
    }
}

impl State {
    fn take_events(&mut self) {
        while let Ok(event) = self.events.try_recv() {
            self.handle(event);
        }
    }

    fn set_options(&mut self, options: &VarDictionary) -> Result<(), String> {
        for (key, value) in options.iter_shared() {
            let name = key.to_string();
            let taken = match name.as_str() {
                "backend" => {
                    let named = [
                        ("auto", Backend::Auto),
                        ("gpu", Backend::Gpu),
                        ("cpu", Backend::Cpu),
                    ];
                    let found = named.iter().find(|(name, _)| value.to_string() == *name);
                    found.map(|(_, backend)| self.backend = *backend)
                }
                "dispatches_per_frame" => {
                    let count = value
                        .try_to::<i64>()
                        .ok()
                        .and_then(|v| usize::try_from(v).ok());
                    count.map(|v| self.per_frame = v)
                }
                "read_outputs" => value.try_to::<bool>().ok().map(|v| self.read_outputs = v),
                "shapes" => match value.try_to::<VarDictionary>() {
                    Ok(shapes) => {
                        for (input, shape) in shapes.iter_shared() {
                            let input = input.to_string();
                            if !self.model.inputs().iter().any(|info| info.name == input) {
                                return Err(format!("shapes: the model has no input {input:?}"));
                            }
                            // An Array as well as a PackedInt64Array.
                            let packed = shape.try_to::<PackedInt64Array>().or_else(|_| {
                                shape.try_to::<VarArray>().map(|array| {
                                    array
                                        .iter_shared()
                                        .map(|d| d.try_to::<i64>().unwrap_or(-1))
                                        .collect()
                                })
                            });
                            let packed =
                                packed.map_err(|_| format!("shapes: {input} cannot be {shape}"))?;
                            self.given.push((input, sizes(&packed)?));
                        }
                        Some(())
                    }
                    Err(_) => None,
                },
                _ => return Err(format!("there is no option {name:?}")),
            };
            taken.ok_or_else(|| format!("{name} cannot be {value}"))?;
        }
        Ok(())
    }

    fn shown_output(&self, name: &str, options: &VarDictionary) -> Result<Shown, String> {
        let output = self
            .model
            .outputs()
            .iter()
            .position(|info| info.name == name)
            .ok_or_else(|| format!("the model has no output {name:?}"))?;
        let mut desc = TensorToTextureDesc::default();
        for (key, value) in options.iter_shared() {
            let name = key.to_string();
            let taken = match name.as_str() {
                "scale" => value.try_to::<f32>().ok().map(|v| desc.scale = [v; 4]),
                "offset" => value.try_to::<f32>().ok().map(|v| desc.offset = [v; 4]),
                "order" => order(&value).map(|v| desc.order = v),
                _ => return Err(format!("output_texture has no option {name:?}")),
            };
            taken.ok_or_else(|| format!("{name} cannot be {value}"))?;
        }
        self.show(output, desc, None)
    }
}

impl OnnxSession {
    fn connect(&mut self) {
        if self.connected {
            return;
        }
        let Some(mut tree) = tree() else {
            return;
        };
        let advance = self.base().callable("_advance");
        self.connected = tree.connect("process_frame", &advance) == GdError::OK;
    }

    fn disconnect(&mut self) {
        if let Some(mut tree) = tree().filter(|_| self.connected) {
            let advance = self.base().callable("_advance");
            tree.disconnect("process_frame", &advance);
        }
        self.connected = false;
    }

    /// The outputs, and whether the model got ready.
    fn run_now(&mut self, inputs: &VarDictionary) -> Result<(VarDictionary, bool), String> {
        let state = &mut self.state;
        if state.run.is_some() {
            return Err("another run is not done".into());
        }
        state.start(inputs)?;
        let mut prepared = false;
        loop {
            state.step(true);
            for news in std::mem::take(&mut state.news) {
                match news {
                    News::Prepared => prepared = true,
                    News::Completed(outputs) => return Ok((outputs, prepared)),
                    News::Failed(error) => return Err(error),
                }
            }
            // The sender is ours too: this ends with an event, never with an error.
            if !matches!(state.run, Some(Run::Recording(_))) {
                let event = state.events.recv().map_err(|error| error.to_string())?;
                state.handle(event);
            }
            state.take_events();
        }
    }
}

impl Drop for OnnxSession {
    fn drop(&mut self) {
        for shown in &mut self.state.shown {
            if let Ok(mut texture) = shown.texture.clone().try_cast::<Texture2Drd>() {
                texture.set_texture_rd_rid(Rid::Invalid);
            }
        }
    }
}
