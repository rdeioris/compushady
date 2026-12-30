//! Whole models against what onnxruntime computes (scripts/onnx_models.py writes the files
//! into the directory `COMPUSHADY_ONNX_MODELS` names). Skipped without it.
mod debug_common;

use compushady::onnx::{
    Array, ElementType, Model, Options, Place, Runner, RunnerOptions, Session, Value,
};
use compushady::*;
use debug_common::*;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

fn floats_of(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Of the files with the values of a tensor.
fn suffix(element: ElementType) -> &'static str {
    match element {
        ElementType::Int32 => "i32",
        _ => "f32",
    }
}

fn top(values: &[f32]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0
}

/// The shape of a detector's first output, and which of its elements are scores.
type Scores = (&'static [usize], fn(usize) -> bool);

fn scores_of(name: &str) -> Option<Scores> {
    // YOLO11: 4 coordinates, 80 scores (and 32 mask coefficients) for each of 8400 boxes, the
    // boxes last. YOLOX: 4 coordinates, the objectness and 80 scores, together for each box.
    match name {
        "yolo11n" => Some((&[1, 84, 8400], |i| (4..84).contains(&(i / 8400)))),
        "yolo11n-seg" => Some((&[1, 116, 8400], |i| (4..84).contains(&(i / 8400)))),
        "yolox_nano" => Some((&[1, 3549, 85], |i| i % 85 >= 4)),
        _ => None,
    }
}

/// A model of the directory, its input and the outputs that onnxruntime computed.
struct Case {
    name: String,
    model: Model,
    input_name: String,
    shape: Vec<usize>,
    input: Vec<f32>,
    outputs: Vec<Vec<f32>>,
}

/// The directory of the models; `None`, and said, when it is not named.
fn directory() -> Option<PathBuf> {
    let directory = std::env::var("COMPUSHADY_ONNX_MODELS").ok();
    if directory.is_none() {
        println!("skipped: COMPUSHADY_ONNX_MODELS is not set");
    }
    directory.map(PathBuf::from)
}

fn read(directory: &Path, name: &str) -> Case {
    let file = |suffix: &str| directory.join(format!("{name}{suffix}"));
    let model = Model::load(&std::fs::read(file(".onnx")).unwrap()).unwrap();
    let outputs: Vec<_> = (0..)
        .map(|index| file(&format!(".output{index}.f32")))
        .take_while(|path| path.exists())
        .map(|path| floats_of(&path))
        .collect();
    assert!(!outputs.is_empty(), "{name}: no reference file");
    Case {
        name: name.to_string(),
        input_name: model.inputs()[0].name.clone(),
        model,
        shape: std::fs::read_to_string(file(".shape"))
            .unwrap()
            .split_whitespace()
            .map(|d| d.parse().unwrap())
            .collect(),
        input: floats_of(&file(".input.f32")),
        outputs,
    }
}

impl Case {
    fn session(&self, device: &Device) -> Result<Session> {
        let options = Options::default().shape(&self.input_name, self.shape.clone());
        Session::new(device, &self.model, options)
    }

    /// Compares an output, the one of this index, with onnxruntime's.
    fn compare(&self, on: &str, index: usize, shape: &[usize], actual: &[f32]) {
        let expected = &self.outputs[index];
        // f32::max ignores NaN, here and in the values computed.
        assert!(
            expected.iter().all(|v| v.is_finite()),
            "{on}: a reference value that is not finite"
        );
        // A short output would pass the comparison below, which stops at the shorter side.
        assert_eq!(
            shape.iter().product::<usize>(),
            expected.len(),
            "{on} of {shape:?}"
        );
        assert_eq!(
            actual.len(),
            expected.len(),
            "{on}: the output buffer is too small"
        );
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "{on}: a value that is not finite"
        );
        let worst = |chosen: fn(usize) -> bool, scale: fn(f32) -> f32| {
            actual
                .iter()
                .zip(expected)
                .enumerate()
                .filter(|(i, _)| chosen(*i))
                .map(|(_, (a, e))| (a - e).abs() / scale(*e))
                .fold(0.0, f32::max)
        };
        let absolute = worst(|_| true, |_| 1.0);
        // Box coordinates reach the size of the image, scores stay below 1.
        let relative = worst(|_| true, |e| e.abs().max(1.0));
        println!("{on}: largest difference {absolute:e}, relative {relative:e}");
        // Rounding gives about 1e-5; a wrong kernel is off by far more.
        assert!(
            relative <= 1e-3,
            "{on}: largest relative difference {relative}"
        );
        // On noise many scores (nearly all those of YOLO11) are below 1e-3, where the check
        // above takes any small value for right.
        if let Some((scores, is_score)) = scores_of(&self.name).filter(|_| index == 0) {
            assert_eq!(shape, scores, "{on}: where the scores are");
            let relative = worst(is_score, |e| e.abs().max(1e-2));
            println!("{on}: scores, largest difference relative to 0.01 {relative:e}");
            assert!(
                relative <= 1e-3,
                "{on}: largest relative difference of a score {relative}"
            );
        }
        if CLASSIFIERS.contains(&self.name.as_str()) {
            assert_eq!(top(actual), top(expected), "{on}");
        }
    }
}

const CLASSIFIERS: [&str; 3] = ["mobilenetv2-12", "resnet50-v1-12", "squeezenet1.1-7"];
const DETECTORS: [&str; 3] = ["yolo11n", "yolo11n-seg", "yolox_nano"];

fn check(name: &str) {
    let Some(directory) = directory() else {
        return;
    };
    let case = read(&directory, name);
    for device in devices() {
        let session = case.session(&device).unwrap();
        let data = bytes(&case.input);
        let staging = device
            .create_buffer(BufferDesc {
                size: data.len() as u64,
                heap_type: HeapType::Upload,
                ..Default::default()
            })
            .unwrap();
        staging.upload(&data, 0).unwrap();
        staging
            .copy_to(
                session.input(&case.input_name).unwrap().buffer(),
                &CopyRegion::default(),
            )
            .unwrap();
        session.run().unwrap();
        let labels = session.kernel_labels();
        let on = format!("{name} on {} ({:?})", device.info().name, device.backend());
        println!("{on}: {} dispatches", labels.len());
        let unary = labels.iter().filter(|l| l.starts_with("Unary")).count();
        // 77 Convs of yolo11n have a SiLU: left alone, they are kernels of their own.
        assert!(
            name != "yolo11n" || unary <= 10,
            "{on}: {unary} Unary kernels, a fusion is missing: {labels:#?}"
        );
        assert_eq!(
            session.outputs().count(),
            case.outputs.len(),
            "{on}: outputs of the session, reference files"
        );
        for (index, (output_name, output)) in session.outputs().enumerate() {
            let on = format!("{on}, output {output_name}");
            let actual: Vec<f32> = words_of(&device, output.buffer())
                .into_iter()
                .map(f32::from_le_bytes)
                .take(case.outputs[index].len())
                .collect();
            case.compare(&on, index, output.shape(), &actual);
        }
        clean(&device);
    }
}

fn timed<T>(run: impl FnOnce() -> T) -> (Duration, T) {
    let start = Instant::now();
    let made = run();
    (start.elapsed(), made)
}

fn median(mut times: Vec<Duration>) -> Duration {
    times.sort();
    times[times.len() / 2]
}

/// A session with the buffers it is written and read through.
struct Direct {
    session: Session,
    upload: Buffer,
    readbacks: Vec<Buffer>,
}

impl Direct {
    fn new(case: &Case, device: &Device) -> Result<Direct> {
        let session = case.session(device)?;
        let buffer = |size, heap_type| {
            let desc = BufferDesc {
                size,
                heap_type,
                ..Default::default()
            };
            device.create_buffer(desc).unwrap()
        };
        let outputs = session.outputs();
        Ok(Direct {
            upload: buffer(4 * case.input.len() as u64, HeapType::Upload),
            readbacks: outputs
                .map(|(_, tensor)| buffer(tensor.buffer().size(), HeapType::Readback))
                .collect(),
            session,
        })
    }

    /// Writes the input, runs and reads the outputs, in one submission.
    fn run(&self, case: &Case, device: &Device) {
        self.upload.upload(&bytes(&case.input), 0).unwrap();
        let input = self.session.input(&case.input_name).unwrap().buffer();
        let mut list = device.create_command_list().unwrap();
        let whole = CopyRegion::default();
        list.copy(&self.upload, input, &whole).unwrap();
        self.session.record(&mut list).unwrap();
        for ((_, tensor), readback) in self.session.outputs().zip(&self.readbacks) {
            list.copy(tensor.buffer(), readback, &whole).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        for readback in &self.readbacks {
            std::hint::black_box(readback.readback(0, 0).unwrap());
        }
    }
}

/// A `Runner` with the device gives the same outputs. Of the models above every node is on the
/// GPU, of others it says which are not; a session may refuse those. The times mean something in a
/// release build only.
#[test]
fn models_in_a_runner() {
    let Some(directory) = directory() else {
        return;
    };
    let mut names: Vec<String> = std::fs::read_dir(&directory)
        .unwrap()
        .filter_map(|entry| entry.unwrap().file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(".onnx").map(str::to_string))
        .collect();
    names.sort();
    assert!(!names.is_empty(), "no model in {directory:?}");
    for name in names {
        let case = read(&directory, &name);
        for device in devices() {
            let on = format!("{name} on {} ({:?})", device.info().name, device.backend());
            let input = Array::new(&case.shape, &case.input).unwrap();
            let inputs = [(case.input_name.as_str(), input.into())];
            let compare = |outputs: &[(String, Value)], which: &str| {
                assert_eq!(outputs.len(), case.outputs.len(), "{on}: outputs");
                for (index, (output_name, value)) in outputs.iter().enumerate() {
                    let array = value.array().unwrap();
                    let on = format!("{on}, output {output_name} of a runner's {which} run");
                    case.compare(&on, index, array.shape(), &array.to_vec::<f32>().unwrap());
                }
            };
            // The first runs compile.
            let (first, (runner, outputs)) = timed(|| {
                let options = RunnerOptions::default().device(&device);
                let runner = Runner::new(&case.model, options).unwrap();
                let outputs = runner.run(&inputs).unwrap();
                (runner, outputs)
            });
            compare(&outputs, "first");
            let (session_first, direct) = timed(|| {
                let direct = Direct::new(&case, &device)?;
                direct.run(&case, &device);
                Ok::<_, Error>(direct)
            });
            // They take turns: the clocks of a GPU and what else it does change from one moment
            // to the next.
            let (mut later, mut session_later, mut outputs) = (vec![], vec![], outputs);
            for _ in 0..21 {
                let (time, made) = timed(|| runner.run(&inputs).unwrap());
                later.push(time);
                outputs = made;
                if let Ok(direct) = &direct {
                    session_later.push(timed(|| direct.run(&case, &device)).0);
                }
            }
            compare(&outputs, "last");
            let report = runner.report();
            let on_cpu: Vec<_> = report.iter().filter(|n| n.place == Place::Cpu).collect();
            for node in &on_cpu {
                println!(
                    "{on}: {} {:?} is on the CPU: {}",
                    node.operator, node.name, node.why
                );
            }
            let session = match direct {
                Ok(_) => format!("{session_first:.1?}, {:.2?}", median(session_later)),
                Err(ref why) => format!("refuses it: {why}"),
            };
            if CLASSIFIERS.iter().chain(&DETECTORS).any(|n| *n == name) {
                direct.unwrap();
                assert!(
                    report.iter().all(|n| n.place == Place::Gpu),
                    "{on}: a node is not on the GPU"
                );
            }
            println!(
                "{on}: {} islands, first run {first:.1?}, median {:.2?}; a session {session}",
                runner.compiled(),
                median(later)
            );
            clean(&device);
        }
    }
}

/// Every model in the directory that `COMPUSHADY_ONNX_OWN` names, for those that cannot be
/// downloaded. `scripts/onnx_models.py --own` writes the values beside them.
#[test]
fn own_models() {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_OWN") else {
        println!("skipped: COMPUSHADY_ONNX_OWN is not set");
        return;
    };
    let mut models: Vec<_> = std::fs::read_dir(&directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "onnx"))
        .collect();
    models.sort();
    assert!(!models.is_empty(), "no model in {directory}");
    for path in models {
        let model = Model::load(&std::fs::read(&path).unwrap()).unwrap();
        for device in devices() {
            let session = Session::new(&device, &model, Options::default()).unwrap();
            let on = format!("{:?} on {}", path.file_stem().unwrap(), device.info().name);
            println!("{on}: {} dispatches", session.kernel_labels().len());
            for (index, (name, tensor)) in session.inputs().enumerate() {
                let suffix = suffix(tensor.element_type());
                let data = std::fs::read(path.with_extension(format!("input{index}.{suffix}")));
                let data = data.unwrap();
                let count = tensor.shape().iter().product::<usize>();
                assert_eq!(data.len(), 4 * count, "{on}, input {name}");
                let staging = device
                    .create_buffer(BufferDesc {
                        size: data.len() as u64,
                        heap_type: HeapType::Upload,
                        ..Default::default()
                    })
                    .unwrap();
                staging.upload(&data, 0).unwrap();
                staging
                    .copy_to(tensor.buffer(), &CopyRegion::default())
                    .unwrap();
            }
            session.run().unwrap();
            // As many files as outputs: one too many is an output that the session lost.
            let prefix = format!("{}.output", path.file_stem().unwrap().to_str().unwrap());
            let files = std::fs::read_dir(&directory)
                .unwrap()
                .filter(|entry| {
                    let name = entry.as_ref().unwrap().file_name();
                    let ends = |n: &'_ str| {
                        let n = n.strip_prefix(&prefix)?;
                        (n.strip_suffix(".f32").or(n.strip_suffix(".i32"))).map(str::to_string)
                    };
                    name.to_str()
                        .and_then(ends)
                        .is_some_and(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit()))
                })
                .count();
            assert_eq!(files, session.outputs().count(), "{on}: output files");
            for (index, (name, output)) in session.outputs().enumerate() {
                let count = output.shape().iter().product::<usize>();
                if output.element_type() == ElementType::Int32 {
                    let file = path.with_extension(format!("output{index}.i32"));
                    let expected = std::fs::read(file).unwrap();
                    let actual = words_of(&device, output.buffer());
                    assert_eq!(expected.len(), 4 * count, "{on}, output {name}");
                    assert!(actual.len() >= count, "{on}, output {name}: too short");
                    assert_eq!(
                        actual[..count],
                        *expected.as_chunks().0,
                        "{on}, output {name}"
                    );
                    println!("{on}, output {name}: {count} integers, all equal");
                    continue;
                }
                let expected = floats_of(&path.with_extension(format!("output{index}.f32")));
                assert_eq!(expected.len(), count, "{on}, output {name}");
                let actual = words_of(&device, output.buffer());
                assert!(actual.len() >= count, "{on}, output {name}: too short");
                let actual = actual.into_iter().map(f32::from_le_bytes).take(count);
                let size = expected.iter().fold(0.0f32, |m, e| m.max(e.abs()));
                assert!(size.is_finite() && size > 0.0, "{on}: nothing to compare");
                let worst = (actual.zip(&expected))
                    .map(|(a, e)| (a - e).abs())
                    // NaN is above every number here, where f32::max would drop it.
                    .max_by(f32::total_cmp)
                    .unwrap();
                println!(
                    "{on}, output {name}: largest difference {worst:e}, of values to {size:e}"
                );
                assert!(
                    worst <= 1e-3 * size,
                    "{on}, output {name}: {worst} of {size}"
                );
            }
            clean(&device);
        }
    }
}

#[test]
fn squeezenet() {
    check("squeezenet1.1-7");
}

#[test]
fn mobilenet_v2() {
    check("mobilenetv2-12");
}

#[test]
fn resnet50() {
    check("resnet50-v1-12");
}

#[test]
fn yolo11n() {
    check("yolo11n");
}

#[test]
fn yolo11n_seg() {
    check("yolo11n-seg");
}

#[test]
fn yolox_nano() {
    check("yolox_nano");
}

/// A batch of different images gives what each gives alone, on a session and in a runner. The times
/// mean something in a release build only.
#[test]
fn classifiers_of_a_batch() {
    let Some(directory) = directory() else {
        return;
    };
    for name in ["mobilenetv2-12", "resnet50-v1-12"] {
        let case = read(&directory, name);
        for device in devices() {
            for batch in [1, 2, 8, 32] {
                let images: Vec<f32> = (0..batch)
                    .flat_map(|n| case.input.iter().map(move |v| v * (1.0 - n as f32 / 64.0)))
                    .collect();
                let mut shape = case.shape.clone();
                shape[0] = batch;
                let whole = Case {
                    shape: shape.clone(),
                    input: images.clone(),
                    ..read(&directory, name)
                };
                let direct = Direct::new(&whole, &device).unwrap();
                direct.run(&whole, &device);
                let times = (0..11).map(|_| timed(|| direct.run(&whole, &device)).0);
                let session = median(times.collect());
                let (_, output) = direct.session.outputs().next().unwrap();
                let count = output.shape().iter().product();
                let mut made: Vec<f32> = words_of(&device, output.buffer())
                    .into_iter()
                    .map(f32::from_le_bytes)
                    .collect();
                made.truncate(count);

                let options = RunnerOptions::default().device(&device);
                let runner = Runner::new(&case.model, options).unwrap();
                let run = |shape: &[usize], input: &[f32]| {
                    let input = Array::new(shape, input).unwrap();
                    let outputs = runner.run(&[(case.input_name.as_str(), input.into())]);
                    outputs.unwrap()[0]
                        .1
                        .array()
                        .unwrap()
                        .to_vec::<f32>()
                        .unwrap()
                };
                let ran = run(&shape, &images);
                let report = runner.report();
                assert!(report.iter().all(|n| n.place == Place::Gpu), "{report:#?}");
                let times = (0..11).map(|_| timed(|| run(&shape, &images)).0);
                let later = median(times.collect());
                let each = images.chunks(case.input.len());
                let alone: Vec<f32> = each.flat_map(|x| run(&case.shape, x)).collect();
                for (which, values) in [("session", &made), ("runner", &ran)] {
                    assert_eq!(values.len(), alone.len());
                    let pairs = values.iter().zip(&alone);
                    let worst = pairs
                        .map(|(a, e)| (a - e).abs() / e.abs().max(1.0))
                        .fold(0.0, f32::max);
                    assert!(worst <= 1e-3, "{name}, {batch} in a {which}: {worst}");
                }
                println!(
                    "{name} on {}, a batch of {batch}: a session {session:.2?}, a runner {later:.2?}",
                    device.info().name
                );
                clean(&device);
            }
        }
    }
}
