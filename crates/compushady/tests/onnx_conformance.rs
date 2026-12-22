//! The ONNX project's own cases for the operators we support (scripts/onnx_conformance.py writes
//! them into the directory `COMPUSHADY_ONNX_CASES` names). Skipped without it.
mod debug_common;

use compushady::onnx::{Model, Options, Session};
use compushady::*;
use debug_common::*;
use std::path::Path;

/// The cases we refuse, under a part of the message each must give.
const REFUSED: &[(&str, &[&str])] = &[
    (
        "only 2D pools",
        &[
            "test_averagepool_1d_default",
            "test_averagepool_1d_dilations_same_lower",
            "test_averagepool_1d_dilations_same_upper",
            "test_averagepool_3d_default",
            "test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_False",
            "test_averagepool_3d_dilations_large_count_include_pad_is_0_ceil_mode_is_True",
            "test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_False",
            "test_averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True",
            "test_averagepool_3d_dilations_small",
            "test_maxpool_1d_default",
            "test_maxpool_3d_default",
            "test_maxpool_3d_dilations",
            "test_maxpool_3d_dilations_use_ref_impl",
            "test_maxpool_3d_dilations_use_ref_impl_large",
        ],
    ),
    (
        "only 2D convolutions",
        &["test_convtranspose_1d", "test_convtranspose_3d"],
    ),
    (
        "pooling with dilations",
        &[
            "test_averagepool_2d_dilations",
            "test_averagepool_2d_dilations_count_include_pad",
            "test_averagepool_2d_dilations_valid",
            "test_maxpool_2d_dilations",
        ],
    ),
    (
        "auto_pad",
        &[
            "test_averagepool_2d_precomputed_same_upper",
            "test_averagepool_2d_same_lower",
            "test_averagepool_2d_same_upper",
            "test_conv_with_autopad_same",
            "test_convtranspose_autopad_same",
            "test_maxpool_2d_precomputed_same_upper",
            "test_maxpool_2d_same_lower",
            "test_maxpool_2d_same_upper",
        ],
    ),
    (
        "ConvTranspose with output_shape",
        &[
            "test_convtranspose_kernel_shape",
            "test_convtranspose_output_shape",
        ],
    ),
    ("batch size 3", &["test_convtranspose_group_2_image_3"]),
    (
        "BatchNormalization that does not follow a Conv or ConvTranspose",
        &["test_batchnorm_epsilon", "test_batchnorm_example"],
    ),
    (
        "BatchNormalization with training_mode 1",
        &[
            "test_batchnorm_epsilon_training_mode",
            "test_batchnorm_example_training_mode",
        ],
    ),
    (
        "Dropout whose training_mode is not a constant false",
        &[
            "test_training_dropout",
            "test_training_dropout_default",
            "test_training_dropout_default_mask",
            "test_training_dropout_mask",
            "test_training_dropout_zero_ratio",
            "test_training_dropout_zero_ratio_mask",
        ],
    ),
    (
        "Gemm with transA",
        &[
            "test_gemm_all_attributes",
            "test_gemm_high_rank_transpose",
            "test_gemm_transposeA",
        ],
    ),
    (
        "Gemm with a bias of [3, 4]",
        &["test_gemm_default_matrix_bias"],
    ),
    (
        "(only [N, K])",
        &[
            "test_gemm_linear_rank3_bias",
            "test_gemm_linear_rank3_no_bias",
            "test_gemm_linear_rank4_bias",
            "test_gemm_linear_rank4_no_bias",
            "test_gemm_linear_vector_bias",
            "test_gemm_linear_vector_no_bias",
        ],
    ),
    (
        "Resize with mode cubic",
        &[
            "test_resize_downsample_scales_cubic",
            "test_resize_downsample_scales_cubic_A_n0p5_exclude_outside",
            "test_resize_downsample_scales_cubic_align_corners",
            "test_resize_downsample_scales_cubic_antialias",
            "test_resize_downsample_sizes_cubic",
            "test_resize_downsample_sizes_cubic_antialias",
            "test_resize_upsample_scales_cubic",
            "test_resize_upsample_scales_cubic_A_n0p5_exclude_outside",
            "test_resize_upsample_scales_cubic_align_corners",
            "test_resize_upsample_scales_cubic_asymmetric",
            "test_resize_upsample_sizes_cubic",
        ],
    ),
    (
        "Resize with antialias 1",
        &[
            "test_resize_downsample_scales_linear_antialias",
            "test_resize_downsample_sizes_linear_antialias",
        ],
    ),
    (
        "Resize with keep_aspect_ratio_policy",
        &[
            "test_resize_downsample_sizes_nearest_not_larger",
            "test_resize_downsample_sizes_nearest_not_smaller",
            "test_resize_upsample_sizes_nearest_not_larger",
            "test_resize_upsample_sizes_nearest_not_smaller",
        ],
    ),
    (
        "tf_crop_and_resize",
        &[
            "test_resize_tf_crop_and_resize",
            "test_resize_tf_crop_and_resize_axes_2_3",
            "test_resize_tf_crop_and_resize_axes_3_2",
            "test_resize_tf_crop_and_resize_extrapolation_value",
        ],
    ),
    (
        "Gather of a tensor the model computes",
        &[
            "test_gather_0",
            "test_gather_1",
            "test_gather_2d_indices",
            "test_gather_negative_indices",
            "test_groupedmatmul_expanded",
            "test_groupedmatmul_single_group_expanded",
            "test_groupedmatmul_transB_expanded",
            "test_groupedmatmul_transB_explicit_empty_bias_expanded",
            "test_groupedmatmul_transB_nonzero_-1_expanded",
            "test_groupedmatmul_transB_nonzero_2_expanded",
            "test_groupedmatmul_transB_with_bias_expanded",
            "test_groupedmatmul_with_bias_expanded",
            "test_groupedmatmul_with_unused_group_expanded",
            "test_groupedmatmul_without_bias_explicit_empty_input_expanded",
            "test_rotary_embedding_with_interleaved_rotary_dim_expanded",
            "test_rotary_embedding_with_rotary_dim_expanded",
        ],
    ),
    (
        "an output with no elements",
        &[
            "test_rotary_embedding_3d_input_expanded",
            "test_rotary_embedding_expanded",
            "test_rotary_embedding_interleaved_expanded",
            "test_rotary_embedding_no_position_ids_expanded",
            "test_rotary_embedding_no_position_ids_interleaved_expanded",
        ],
    ),
];

fn values(path: &Path) -> Vec<f32> {
    std::fs::read(path)
        .unwrap_or_else(|e| panic!("{path:?}: {e}"))
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// What onnx's own runner allows: relative 1e-3, absolute 1e-7. No actual value that is not
/// finite passes.
fn matches(actual: f32, expected: f32) -> bool {
    (actual - expected).abs() <= 1e-7 + 1e-3 * expected.abs()
}

/// The name and the shape of each output, as the case has them.
fn expected_outputs(path: &Path) -> Vec<(String, Vec<usize>)> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    let line = |line: &str| {
        let mut words = line.split(' ').skip(1);
        let name = words.next().unwrap().to_string();
        (name, words.map(|d| d.parse().unwrap()).collect())
    };
    text.lines().map(line).collect()
}

enum Ran {
    Refused(Error),
    Wrong(String),
    /// With how many expected values were not finite, and so not compared: an overflow is not
    /// defined in a shader.
    Matched(usize),
}

fn run(device: &Device, directory: &Path, name: &str) -> Ran {
    let file = |suffix: String| directory.join(format!("{name}{suffix}"));
    let compiled = Model::load(&std::fs::read(file(".onnx".into())).unwrap())
        .and_then(|model| Session::new(device, &model, Options::default()));
    let session = match compiled {
        Ok(session) => session,
        Err(error) => return Ran::Refused(error),
    };
    for (index, (input, tensor)) in session.inputs().enumerate() {
        let data = values(&file(format!(".input{index}.f32")));
        if tensor.shape().iter().product::<usize>() != data.len() {
            return Ran::Wrong(format!(
                "input {input:?} is {:?}, the case has {} values",
                tensor.shape(),
                data.len()
            ));
        }
        let filled =
            gpu_buffer(device, &bytes(&data), 4).copy_to(tensor.buffer(), &CopyRegion::default());
        if let Err(error) = filled {
            return Ran::Wrong(format!("filling input {input:?}: {error:?}"));
        }
    }
    if let Err(error) = session.run().and_then(|fence| fence.wait()) {
        return Ran::Wrong(format!("running it: {error:?}"));
    }
    let expected = expected_outputs(&file(".shapes".into()));
    let shapes: Vec<(String, Vec<usize>)> = session
        .outputs()
        .map(|(name, tensor)| (name.to_string(), tensor.shape().to_vec()))
        .collect();
    if shapes != expected {
        return Ran::Wrong(format!(
            "the outputs are {shapes:?} instead of {expected:?}"
        ));
    }
    let mut skipped = 0;
    for (index, (_, tensor)) in session.outputs().enumerate() {
        let expected = values(&file(format!(".output{index}.f32")));
        let actual = words_of(device, tensor.buffer());
        if actual.len() != expected.len() {
            return Ran::Wrong(format!(
                "output {index} has {} values instead of {}",
                actual.len(),
                expected.len()
            ));
        }
        let mut wrong = Vec::new();
        for (at, (a, e)) in actual.into_iter().zip(expected).enumerate() {
            let a = f32::from_le_bytes(a);
            if !e.is_finite() {
                skipped += 1;
            } else if !matches(a, e) {
                wrong.push(format!("value {at} is {a:?} instead of {e:?}"));
            }
        }
        if let Some(first) = wrong.first() {
            return Ran::Wrong(format!(
                "output {index}: {} values are wrong, {first}",
                wrong.len()
            ));
        }
    }
    Ran::Matched(skipped)
}

#[test]
fn conformance() {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_CASES") else {
        println!("skipped: COMPUSHADY_ONNX_CASES is not set");
        return;
    };
    let directory = Path::new(&directory);
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .filter_map(|entry| entry.unwrap().file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(".onnx").map(str::to_string))
        .collect();
    names.sort();
    // The script writes the manifest last: a set it did not finish, or copied in part, has none
    // or another one.
    let manifest = std::fs::read_to_string(directory.join("manifest.txt"))
        .unwrap_or_else(|e| panic!("{directory:?} has no manifest, run the script again: {e}"));
    let mut listed: Vec<&str> = manifest.lines().collect();
    let count: usize = listed.remove(0).parse().unwrap();
    listed.sort();
    assert!(count > 0 && listed.len() == count, "the manifest is cut");
    let differ: Vec<&str> = (listed.iter().copied())
        .filter(|name| !names.iter().any(|n| n == name))
        .chain((names.iter().map(String::as_str)).filter(|name| !listed.contains(name)))
        .collect();
    assert!(
        differ.is_empty(),
        "only in the directory or only in its manifest: {differ:?}"
    );
    // An entry of no case says nothing, and would hide that one was renamed.
    let mut stale = Vec::new();
    for listed in REFUSED.iter().flat_map(|(_, cases)| *cases) {
        if names.iter().all(|name| name != listed) {
            stale.push(format!(
                "{listed}: listed as refused, but there is no such case"
            ));
        }
    }
    assert!(stale.is_empty(), "{}", stale.join("\n"));
    let devices = devices();
    assert!(!devices.is_empty(), "no device to run the cases on");
    for device in devices {
        let mut wrong = Vec::new();
        let (mut passed, mut refused, mut skipped) = (0, 0, 0);
        for name in &names {
            let listed = REFUSED
                .iter()
                .find(|(_, cases)| cases.contains(&name.as_str()));
            match (run(&device, directory, name), listed) {
                (Ran::Matched(values), None) => {
                    passed += 1;
                    skipped += values;
                }
                (Ran::Matched(_), Some(_)) => {
                    wrong.push(format!("{name}: listed as refused, but it runs"));
                }
                (Ran::Wrong(what), Some(_)) => {
                    wrong.push(format!("{name}: listed as refused, but it runs: {what}"));
                }
                (Ran::Refused(Error::Unsupported(message)), Some((part, _)))
                    if message.contains(part) =>
                {
                    refused += 1;
                }
                (Ran::Refused(error), _) => wrong.push(format!("{name}: {error:?}")),
                (Ran::Wrong(what), None) => wrong.push(format!("{name}: {what}")),
            }
        }
        println!(
            "{:?} {}: {} cases, {passed} passed, {refused} refused as listed, {skipped} expected values not finite",
            device.backend(),
            device.info().name,
            names.len()
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        clean(&device);
    }
}
