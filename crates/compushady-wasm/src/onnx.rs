//! ONNX vision models: what js/onnx.js wraps (`compushady::onnx`).

use std::cell::Cell;
use std::rc::Rc;

use compushady as cs;
use compushady::onnx;
use wasm_bindgen::prelude::*;

use crate::{CommandList, Device, Errors, Fence, Resource, js_err, js_error, take_messages, uint};

fn dims(sizes: &[usize]) -> Vec<f64> {
    sizes.iter().map(|size| *size as f64).collect()
}

/// A parsed `.onnx` file (js/onnx.js wraps it).
#[wasm_bindgen]
pub struct OnnxModel {
    inner: onnx::Model,
}

#[wasm_bindgen]
impl OnnxModel {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: &[u8]) -> Result<OnnxModel, JsValue> {
        Ok(OnnxModel { inner: onnx::Model::load(bytes).map_err(js_err)? })
    }

    /// The inputs, or the outputs: an array of `[name, element type, shape]`, where the shape is
    /// null, or an array with a number for a fixed dimension and a string for a free one.
    pub fn values(&self, outputs: bool) -> js_sys::Array {
        let values = if outputs { self.inner.outputs() } else { self.inner.inputs() };
        values
            .iter()
            .map(|info| {
                let shape = info.shape.as_ref().map_or(JsValue::NULL, |shape| {
                    let sizes = shape.iter().map(|dim| match dim {
                        onnx::Dim::Fixed(size) => JsValue::from(*size as f64),
                        onnx::Dim::Free(name) => JsValue::from(name),
                    });
                    sizes.collect::<js_sys::Array>().into()
                });
                js_sys::Array::of3(&info.name.clone().into(), &info.element_type.to_string().into(), &shape)
            })
            .collect()
    }

    /// An array of `[name, opset, count]`.
    pub fn operators(&self) -> js_sys::Array {
        let operators = self.inner.operators().iter();
        operators.map(|o| js_sys::Array::of3(&o.name.clone().into(), &(o.opset as f64).into(), &(o.count as f64).into())).collect()
    }
}

/// The shapes given to the inputs of a session, by name.
#[wasm_bindgen]
#[derive(Default)]
pub struct OnnxShapes {
    options: onnx::Options,
}

#[wasm_bindgen]
impl OnnxShapes {
    #[wasm_bindgen(constructor)]
    pub fn new() -> OnnxShapes {
        OnnxShapes::default()
    }

    pub fn add(&mut self, input: &str, sizes: &[f64]) -> Result<(), JsValue> {
        let sizes = sizes.iter().map(|size| uint(*size, "a dimension").map(|size| size as usize)).collect::<Result<Vec<_>, _>>()?;
        self.options = std::mem::take(&mut self.options).shape(input, sizes);
        Ok(())
    }
}

/// Frees what the work submitted so far without a fence keeps, as the upload buffers of weights, when
/// it ends: without a fence after it, that would wait for the next submission.
fn free_when_done(device: &cs::Device) -> Option<Fence> {
    let fence = device.create_command_list().and_then(|list| device.submit(list)).ok()?;
    Some(Fence::new(fence, device))
}

/// A model compiled for a device.
#[wasm_bindgen]
pub struct OnnxSession {
    inner: onnx::Session,
    device: cs::Device,
}

impl OnnxSession {
    fn tensor(&self, output: bool, index: usize) -> Result<&onnx::Tensor, JsValue> {
        let tensor = if output { self.inner.outputs().nth(index) } else { self.inner.inputs().nth(index) };
        tensor.map(|(_, tensor)| tensor).ok_or_else(|| js_error("no such tensor"))
    }
}

#[wasm_bindgen]
impl OnnxSession {
    #[wasm_bindgen(constructor)]
    pub fn new(device: &Device, model: &OnnxModel, shapes: &OnnxShapes) -> Result<OnnxSession, JsValue> {
        let inner = onnx::Session::new(&device.inner, &model.inner, shapes.options.clone());
        // Also when the session failed.
        free_when_done(&device.inner);
        let inner = inner.map_err(js_err)?;
        Ok(OnnxSession { inner, device: device.inner.clone() })
    }

    /// The names of the inputs, or of the outputs.
    pub fn names(&self, outputs: bool) -> Vec<String> {
        if outputs { self.inner.outputs().map(|(name, _)| name.to_string()).collect() } else { self.inner.inputs().map(|(name, _)| name.to_string()).collect() }
    }

    pub fn shape(&self, output: bool, index: usize) -> Result<Vec<f64>, JsValue> {
        Ok(dims(self.tensor(output, index)?.shape()))
    }

    /// `float` or `int32`.
    #[wasm_bindgen(js_name = elementType)]
    pub fn element_type(&self, output: bool, index: usize) -> Result<String, JsValue> {
        Ok(self.tensor(output, index)?.element_type().to_string())
    }

    pub fn buffer(&self, output: bool, index: usize) -> Result<Resource, JsValue> {
        Ok(Resource { inner: self.tensor(output, index)?.buffer().clone(), device: self.device.clone() })
    }

    #[wasm_bindgen(js_name = kernelLabels)]
    pub fn kernel_labels(&self) -> Vec<String> {
        self.inner.kernel_labels().into_iter().map(str::to_string).collect()
    }

    pub fn record(&self, list: &mut CommandList) -> Result<(), JsValue> {
        self.inner.record(list.list()?).map_err(js_err)
    }

    /// Queue a run (it comes before any later readback).
    pub fn run(&self) -> Result<(), JsValue> {
        self.inner.run().map_err(js_err)
    }

    #[wasm_bindgen(js_name = runSubmit)]
    pub fn run_submit(&self) -> Result<Fence, JsValue> {
        Ok(Fence::new(self.inner.run_submit().map_err(js_err)?, &self.device))
    }
}

fn onnx_order(order: u32) -> onnx::ChannelOrder {
    if order == 1 { onnx::ChannelOrder::Bgr } else { onnx::ChannelOrder::Rgb }
}

fn array_of<const N: usize>(values: &[f32], what: &str) -> Result<[f32; N], JsValue> {
    values.try_into().map_err(|_| js_error(&format!("{what} has {N} values, not {}", values.len())))
}

/// A texture into an input of a session.
#[wasm_bindgen]
pub struct OnnxTextureToTensor {
    inner: onnx::TextureToTensor,
}

#[wasm_bindgen]
impl OnnxTextureToTensor {
    /// `pad`: missing to stretch. `order`: 0 RGB, 1 BGR.
    #[wasm_bindgen(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(texture: &Resource, session: &OnnxSession, output: bool, index: usize, pad: Option<f32>, centered: bool, order: u32, mean: &[f32], std: &[f32]) -> Result<OnnxTextureToTensor, JsValue> {
        let desc = onnx::TextureToTensorDesc {
            fit: pad.map_or(onnx::Fit::Stretch, |pad| onnx::Fit::Letterbox { pad, centered }),
            order: onnx_order(order),
            mean: array_of(mean, "mean")?,
            std: array_of(std, "std")?,
            ..Default::default()
        };
        Ok(OnnxTextureToTensor { inner: onnx::TextureToTensor::new(&texture.inner, session.tensor(output, index)?, desc).map_err(js_err)? })
    }

    #[wasm_bindgen(js_name = setTexture)]
    pub fn set_texture(&self, texture: &Resource) -> Result<(), JsValue> {
        self.inner.set_texture(&texture.inner).map_err(js_err)
    }

    /// x, y, width, height.
    pub fn placement(&self) -> Vec<u32> {
        let p = self.inner.placement();
        vec![p.x, p.y, p.width, p.height]
    }

    #[wasm_bindgen(js_name = texturePoint)]
    pub fn texture_point(&self, x: f32, y: f32) -> Vec<f32> {
        let (x, y) = self.inner.texture_point(x, y);
        vec![x, y]
    }

    pub fn record(&self, list: &mut CommandList) -> Result<(), JsValue> {
        self.inner.record(list.list()?).map_err(js_err)
    }
}

/// An output of a session into a texture.
#[wasm_bindgen]
pub struct OnnxTensorToTexture {
    inner: onnx::TensorToTexture,
}

#[wasm_bindgen]
impl OnnxTensorToTexture {
    /// `order`: 0 RGB, 1 BGR.
    #[wasm_bindgen(constructor)]
    pub fn new(session: &OnnxSession, output: bool, index: usize, texture: &Resource, order: u32, scale: &[f32], offset: &[f32]) -> Result<OnnxTensorToTexture, JsValue> {
        let desc = onnx::TensorToTextureDesc { order: onnx_order(order), scale: array_of(scale, "scale")?, offset: array_of(offset, "offset")? };
        Ok(OnnxTensorToTexture { inner: onnx::TensorToTexture::new(session.tensor(output, index)?, &texture.inner, desc).map_err(js_err)? })
    }

    #[wasm_bindgen(js_name = setTexture)]
    pub fn set_texture(&self, texture: &Resource) -> Result<(), JsValue> {
        self.inner.set_texture(&texture.inner).map_err(js_err)
    }

    pub fn record(&self, list: &mut CommandList) -> Result<(), JsValue> {
        self.inner.record(list.list()?).map_err(js_err)
    }
}

/// A model run node by node, on the CPU and on the device where it can.
#[wasm_bindgen]
pub struct OnnxRunner {
    inner: Rc<onnx::Runner>,
    /// Those of a device with compute shaders, and how many there were when islands were last
    /// forgotten: what was compiled before an error may be invalid, or have no weights.
    errors: Option<Rc<Errors>>,
    seen: Rc<Cell<u32>>,
}

impl OnnxRunner {
    fn with(model: &OnnxModel, options: onnx::RunnerOptions, device: Option<&cs::Device>) -> Result<OnnxRunner, JsValue> {
        let inner = onnx::Runner::new(&model.inner, options).map_err(js_err)?;
        let errors = device.filter(|device| device.capabilities().compute).map(Errors::watch);
        Ok(OnnxRunner { inner: inner.into(), errors, seen: Rc::default() })
    }
}

/// Values by name, on their way in or out: tensors as an element type's ONNX number, a shape and
/// the bytes of the elements.
#[wasm_bindgen]
#[derive(Default)]
pub struct OnnxValues {
    values: Vec<(String, onnx::Value)>,
}

#[wasm_bindgen]
impl OnnxValues {
    #[wasm_bindgen(constructor)]
    pub fn new() -> OnnxValues {
        OnnxValues::default()
    }

    pub fn add(&mut self, name: String, element_type: i32, shape: &[f64], bytes: Vec<u8>) -> Result<(), JsValue> {
        let shape = shape.iter().map(|size| uint(*size, "a dimension").map(|size| size as usize)).collect::<Result<Vec<_>, _>>()?;
        let array = onnx::Array::from_bytes(onnx::ElementType::from_onnx(element_type), &shape, bytes).map_err(js_err)?;
        self.values.push((name, array.into()));
        Ok(())
    }

    /// An array of `[name, element type, shape, bytes]`; the last three are left out of a value
    /// that is no tensor of numbers.
    pub fn all(&self) -> js_sys::Array {
        let one = |(name, value): &(String, onnx::Value)| {
            let row = js_sys::Array::of1(&name.clone().into());
            if let Some((array, bytes)) = value.array().and_then(|a| Some((a, a.bytes()?))) {
                row.push(&array.element_type().to_string().into());
                row.push(&dims(array.shape()).into());
                row.push(&js_sys::Uint8Array::from(bytes));
            }
            row
        };
        self.values.iter().map(one).collect()
    }
}

#[wasm_bindgen]
impl OnnxRunner {
    /// On the CPU alone.
    #[wasm_bindgen(constructor)]
    pub fn new(model: &OnnxModel) -> Result<OnnxRunner, JsValue> {
        OnnxRunner::with(model, onnx::RunnerOptions::default(), None)
    }

    /// `gpu_work` as `RunnerOptions::gpu_work`.
    #[wasm_bindgen(js_name = onDevice)]
    pub fn on_device(model: &OnnxModel, device: &Device, gpu_work: Option<f64>) -> Result<OnnxRunner, JsValue> {
        let mut options = onnx::RunnerOptions::default().device(&device.inner);
        if let Some(work) = gpu_work {
            options = options.gpu_work(uint(work, "gpu_work")?.into());
        }
        OnnxRunner::with(model, options, Some(&device.inner))
    }

    /// Resolves to the outputs, as `OnnxValues`.
    pub fn run(&self, inputs: OnnxValues) -> js_sys::Promise {
        let (runner, errors, seen) = (self.inner.clone(), self.errors.clone(), self.seen.clone());
        wasm_bindgen_futures::future_to_promise(async move {
            let inputs: Vec<(&str, onnx::Value)> = inputs.values.iter().map(|(n, v)| (n.as_str(), v.clone())).collect();
            let count = || errors.as_ref().map_or(0, |errors| errors.count.get());
            let forget = || {
                if seen.replace(count()) != count() {
                    runner.forget();
                }
            };
            forget();
            let before = count();
            let values = runner.run_async(&inputs).await;
            if let Some(errors) = &errors {
                let fence = free_when_done(&errors.device);
                // A run that ends early has not waited for the errors of its work.
                if let (Err(_), Some(fence)) = (&values, fence) {
                    let _ = fence.completed().await;
                }
                take_messages(&errors.device);
                forget();
                // They do not say of which of the runs under way they are.
                if count() != before {
                    errors.device.poll_lost().map_err(js_err)?;
                    return Err(js_error(&errors.last.borrow()));
                }
            }
            let values = values.map_err(js_err)?;
            Ok(OnnxValues { values }.into())
        })
    }

    /// For each node `[operator, name, place, why]`. After a run that was rejected it may be of that
    /// run.
    pub fn report(&self) -> js_sys::Array {
        let place = |place| match place {
            onnx::Place::Cpu => "cpu",
            onnx::Place::Gpu => "gpu",
            _ => "nowhere",
        };
        let nodes = self.inner.report();
        nodes.iter().map(|n| js_sys::Array::of4(&n.operator.clone().into(), &n.name.clone().into(), &place(n.place).into(), &n.why.clone().into())).collect()
    }
}
