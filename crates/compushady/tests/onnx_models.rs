//! Whole models against what onnxruntime computes (scripts/onnx_models.py writes the files
//! into the directory `COMPUSHADY_ONNX_MODELS` names). Skipped without it.
mod debug_common;

use compushady::onnx::{ElementType, Model, Options, Session};
use compushady::*;
use debug_common::*;

fn floats_of(path: &std::path::Path) -> Vec<f32> {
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

fn check(name: &str, classifier: bool) {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_MODELS") else {
        println!("skipped: COMPUSHADY_ONNX_MODELS is not set");
        return;
    };
    let file = |suffix: &str| std::path::Path::new(&directory).join(format!("{name}{suffix}"));
    let model = Model::load(&std::fs::read(file(".onnx")).unwrap()).unwrap();
    let input = floats_of(&file(".input.f32"));
    let shape: Vec<usize> = std::fs::read_to_string(file(".shape"))
        .unwrap()
        .split_whitespace()
        .map(|d| d.parse().unwrap())
        .collect();
    let input_name = model.inputs()[0].name.clone();
    for device in devices() {
        let session = Session::new(
            &device,
            &model,
            Options::default().shape(&input_name, shape.clone()),
        )
        .unwrap();
        let data = bytes(&input);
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
                session.input(&input_name).unwrap().buffer(),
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
        let references = (0..)
            .take_while(|index| file(&format!(".output{index}.f32")).exists())
            .count();
        assert!(references > 0, "{on}: no reference file");
        assert_eq!(
            session.outputs().count(),
            references,
            "{on}: outputs of the session, reference files"
        );
        for (index, (output_name, output)) in session.outputs().enumerate() {
            let expected = floats_of(&file(&format!(".output{index}.f32")));
            let on = format!("{on}, output {output_name}");
            // f32::max ignores NaN, here and in the values computed.
            assert!(
                expected.iter().all(|v| v.is_finite()),
                "{on}: a reference value that is not finite"
            );
            // A short output would pass the comparison below, which stops at the shorter side.
            assert_eq!(
                output.shape().iter().product::<usize>(),
                expected.len(),
                "{on} of {:?}",
                output.shape()
            );
            let actual: Vec<f32> = words_of(&device, output.buffer())
                .into_iter()
                .map(f32::from_le_bytes)
                .take(expected.len())
                .collect();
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
                    .zip(&expected)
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
            if let Some((shape, is_score)) = scores_of(name).filter(|_| index == 0) {
                assert_eq!(output.shape(), shape, "{on}: where the scores are");
                let relative = worst(is_score, |e| e.abs().max(1e-2));
                println!("{on}: scores, largest difference relative to 0.01 {relative:e}");
                assert!(
                    relative <= 1e-3,
                    "{on}: largest relative difference of a score {relative}"
                );
            }
            if classifier {
                assert_eq!(top(&actual), top(&expected), "{on}");
            }
        }
        clean(&device);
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
    check("squeezenet1.1-7", true);
}

#[test]
fn mobilenet_v2() {
    check("mobilenetv2-12", true);
}

#[test]
fn resnet50() {
    check("resnet50-v1-12", true);
}

#[test]
fn yolo11n() {
    check("yolo11n", false);
}

#[test]
fn yolo11n_seg() {
    check("yolo11n-seg", false);
}

#[test]
fn yolox_nano() {
    check("yolox_nano", false);
}
