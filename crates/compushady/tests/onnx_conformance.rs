//! The ONNX project's own cases for the operators we support (scripts/onnx_conformance.py writes
//! them into the directory `COMPUSHADY_ONNX_CASES` names). Skipped without it.
mod debug_common;

use compushady::onnx::{ElementType, Model, Options, Session};
use compushady::*;
use debug_common::*;
use std::path::Path;

/// The cases we refuse, each with a part of the message it must give. The browser tests
/// (js/test/onnx_tests.js) read the file too: a line that starts with a space is a case, under the
/// line of its message.
fn refused() -> Vec<(&'static str, &'static str)> {
    let mut message = "";
    let mut cases = Vec::new();
    let lines = include_str!("onnx_refused.txt").lines();
    // A blank line would be an empty message, which every message contains.
    for line in lines.filter(|line| !line.is_empty()) {
        match line.strip_prefix(' ') {
            Some(case) => cases.push((case, message)),
            None => message = line,
        }
    }
    cases
}

/// The values that `path` holds, of 4 bytes each. Its suffix is their type.
fn values(path: &str, element: ElementType) -> Vec<[u8; 4]> {
    let path = match element {
        ElementType::Int32 => format!("{path}.i32"),
        _ => format!("{path}.f32"),
    };
    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    data.as_chunks::<4>().0.to_vec()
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
        let path = file(format!(".input{index}"));
        let data = values(path.to_str().unwrap(), tensor.element_type());
        if tensor.shape().iter().product::<usize>() != data.len() {
            return Ran::Wrong(format!(
                "input {input:?} is {:?}, the case has {} values",
                tensor.shape(),
                data.len()
            ));
        }
        let filled = gpu_buffer(device, data.as_flattened(), 4)
            .copy_to(tensor.buffer(), &CopyRegion::default());
        if let Err(error) = filled {
            return Ran::Wrong(format!("filling input {input:?}: {error:?}"));
        }
    }
    if let Err(error) = session.run() {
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
        let path = file(format!(".output{index}"));
        let expected = values(path.to_str().unwrap(), tensor.element_type());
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
            if tensor.element_type() == ElementType::Int32 {
                if a != e {
                    let (a, e) = (i32::from_le_bytes(a), i32::from_le_bytes(e));
                    wrong.push(format!("value {at} is {a} instead of {e}"));
                }
                continue;
            }
            let (a, e) = (f32::from_le_bytes(a), f32::from_le_bytes(e));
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
    let refused_cases = refused();
    for (listed, _) in &refused_cases {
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
            let listed = refused_cases.iter().find(|(case, _)| case == name);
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
                (Ran::Refused(Error::Unsupported(message)), Some((_, part)))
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
