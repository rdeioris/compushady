//! Whole models against what onnxruntime computes (scripts/onnx_models.py writes the files
//! into the directory `COMPUSHADY_ONNX_MODELS` names). Skipped without it.
mod debug_common;

use compushady::onnx::{Model, Options, Session};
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

fn check(name: &str) {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_MODELS") else {
        println!("skipped: COMPUSHADY_ONNX_MODELS is not set");
        return;
    };
    let file = |suffix: &str| std::path::Path::new(&directory).join(format!("{name}{suffix}"));
    let model = Model::load(&std::fs::read(file(".onnx")).unwrap()).unwrap();
    let input = floats_of(&file(".input.f32"));
    let expected = floats_of(&file(".output.f32"));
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
        session.run().unwrap().wait().unwrap();
        let (_, output) = session.outputs().next().unwrap();
        // A short output would pass the comparison below, which stops at the shorter side.
        assert_eq!(
            output.shape().iter().product::<usize>(),
            expected.len(),
            "{name}: output of {:?}",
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
            "{name}: the output buffer is too small"
        );
        // f32::max ignores NaN.
        assert!(
            actual.iter().all(|v| v.is_finite()),
            "{name} on {:?}: a value that is not finite",
            device.backend()
        );
        let worst = actual
            .iter()
            .zip(&expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0.0, f32::max);
        println!(
            "{name} on {:?}: largest difference {worst:e}",
            device.backend()
        );
        // The spike measured 1e-5 against onnxruntime; a wrong kernel is off by far more.
        assert!(
            worst < 1e-3,
            "{name} on {:?}: largest difference {worst}",
            device.backend()
        );
        let top = |values: &[f32]| {
            values
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(
            top(&actual),
            top(&expected),
            "{name} on {:?}",
            device.backend()
        );
        clean(&device);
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
