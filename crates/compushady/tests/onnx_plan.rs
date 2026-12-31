//! compushady::onnx::Plan: run by hand on a device, it computes what a Session does.
mod debug_common;

use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{ElementType, Model, Options, Plan, PlanTensor, Session};
use compushady::*;
use debug_common::*;

fn upload(device: &Device, target: &Buffer, data: &[u8]) {
    let desc = BufferDesc {
        size: data.len() as u64,
        heap_type: HeapType::Upload,
        ..Default::default()
    };
    let staging = device.create_buffer(desc).unwrap();
    staging.upload(data, 0).unwrap();
    staging.copy_to(target, &CopyRegion::default()).unwrap();
}

/// Runs `plan` as its documentation says to; the bytes of each output.
fn run(device: &Device, plan: &Plan, inputs: &[&[u8]]) -> Vec<Vec<u8>> {
    let buffers: Vec<Buffer> = plan
        .buffers
        .iter()
        .map(|buffer| {
            assert_eq!(buffer.size % 4, 0);
            let desc = BufferDesc {
                size: buffer.size,
                stride: 4,
                ..Default::default()
            };
            let made = device.create_buffer(desc).unwrap();
            if let Some(data) = &buffer.data {
                assert_eq!(data.len() as u64, buffer.size);
                upload(device, &made, data);
            }
            made
        })
        .collect();
    assert_eq!(plan.inputs.len(), inputs.len());
    for (tensor, data) in plan.inputs.iter().zip(inputs) {
        upload(device, &buffers[tensor.buffer], data);
    }
    for dispatch in &plan.dispatches {
        let bound: Vec<&Buffer> = dispatch.buffers.iter().map(|i| &buffers[*i]).collect();
        let (write, reads) = bound.split_last().unwrap();
        let shader = shaders::wgsl(plan.shaders[dispatch.shader].wgsl(), "main");
        let desc = ComputeDesc {
            srv: reads,
            uav: &[write],
            ..Default::default()
        };
        let compute = device.create_compute(&shader, desc).unwrap();
        let [x, y, z] = dispatch.groups;
        compute.dispatch(x, y, z, &[]).unwrap();
    }
    let bytes_of = |tensor: &PlanTensor| read(device, &buffers[tensor.buffer], &tensor.shape);
    plan.outputs.iter().map(bytes_of).collect()
}

fn read(device: &Device, buffer: &Buffer, shape: &[usize]) -> Vec<u8> {
    let mut bytes = words_of(device, buffer).concat();
    bytes.truncate(4 * shape.iter().product::<usize>());
    bytes
}

/// A plan and a session of the model give the same bytes for the same inputs.
fn same(b: &ModelBuilder, options: Options, inputs: &[&[u8]]) -> Plan {
    let model = Model::load(&b.build()).unwrap();
    let plan = Plan::new(&model, options.clone()).unwrap();
    for shader in &plan.shaders {
        let spirv = shader.spirv().unwrap();
        assert_eq!(
            spirv[..4],
            0x0723_0203u32.to_le_bytes(),
            "SPIR-V's magic number"
        );
    }
    for device in devices() {
        let session = Session::new(&device, &model, options.clone()).unwrap();
        for ((_, tensor), data) in session.inputs().zip(inputs) {
            upload(&device, tensor.buffer(), data);
        }
        session.run().unwrap();
        let labels: Vec<&str> = plan.dispatches.iter().map(|d| d.label.as_str()).collect();
        assert_eq!(labels, session.kernel_labels());
        let actual = run(&device, &plan, inputs);
        assert_eq!(actual.len(), session.outputs().count());
        for ((actual, planned), (name, tensor)) in
            actual.iter().zip(&plan.outputs).zip(session.outputs())
        {
            assert_eq!(planned.name, name);
            assert_eq!(planned.shape, tensor.shape());
            assert_eq!(planned.element_type, tensor.element_type());
            assert_eq!(
                *actual,
                read(&device, tensor.buffer(), tensor.shape()),
                "{name}"
            );
        }
        clean(&device);
    }
    plan
}

fn ramp(count: usize) -> Vec<f32> {
    (0..count).map(|i| (i as f32 * 0.37).sin()).collect()
}

#[test]
fn a_small_network_is_that_of_a_session() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[-1, 3, 8, 8]).output("y", &[-1, 5]);
    b.floats("w", &[4, 3, 3, 3], &ramp(4 * 27));
    b.floats("bias", &[4], &ramp(4));
    b.floats("g", &[4, 5], &ramp(20));
    b.node(
        "Conv",
        &["x", "w", "bias"],
        &["c"],
        &[Attr::Ints("pads", &[1; 4])],
    );
    b.node("Relu", &["c"], &["r"], &[]);
    b.node("GlobalAveragePool", &["r"], &["p"], &[]);
    b.node("Flatten", &["p"], &["f"], &[]);
    b.node("Gemm", &["f", "g"], &["y"], &[]);
    let input = bytes(&ramp(3 * 64));
    let plan = same(&b, Options::default().shape("x", [1, 3, 8, 8]), &[&input]);
    assert_eq!(plan.inputs[0].shape, [1, 3, 8, 8]);
    assert_eq!(plan.outputs[0].shape, [1, 5]);
}

#[test]
fn a_shader_used_twice_is_there_once() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1, 8]).output("y", &[1, 8]);
    // Not fused: `a` is read twice.
    b.node("Sigmoid", &["x"], &["a"], &[]);
    b.node("Softmax", &["a"], &["b"], &[]);
    b.node("Softmax", &["b"], &["c"], &[]);
    b.node("Add", &["a", "c"], &["y"], &[]);
    let plan = same(&b, Options::default(), &[&bytes(&ramp(8))]);
    let softmax: Vec<_> = plan
        .dispatches
        .iter()
        .filter(|d| d.label.starts_with("Softmax"))
        .collect();
    assert_eq!(softmax.len(), 2);
    assert_eq!(softmax[0].shader, softmax[1].shader);
    assert!(plan.shaders.len() < plan.dispatches.len());
}

#[test]
fn integers_and_an_output_of_constants_alone() {
    let mut b = ModelBuilder::new(13);
    b.input_of("x", 7, Some(&[3]))
        .output_of("y", 7, Some(&[3]))
        .output_of("k", 7, Some(&[1]));
    b.ints("two", &[3], &[2, -2, 5]);
    b.node("Add", &["x", "two"], &["y"], &[]);
    b.node("Shape", &["x"], &["k"], &[]);
    let input: Vec<u8> = [7i32, -9, 1 << 30]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let plan = same(&b, Options::default(), &[&input]);
    assert_eq!(plan.inputs[0].element_type, ElementType::Int32);
    let k = &plan.outputs[1];
    assert_eq!(
        plan.buffers[k.buffer].data.as_deref(),
        Some(&3i32.to_le_bytes()[..])
    );
}

#[test]
fn free_shapes_and_unknown_operators_are_errors() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[-1, 2]).output("y", &[-1, 2]);
    b.node("Relu", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    let error = Plan::new(&model, Options::default())
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains('x'), "{error}");
    let mut b = ModelBuilder::new(13);
    b.input("x", &[1]).output("y", &[1]);
    b.node("Frobnicate", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    let error = Plan::new(&model, Options::default()).err().unwrap();
    assert!(
        matches!(&error, Error::Unsupported(m) if m.contains("Frobnicate")),
        "{error}"
    );
}
