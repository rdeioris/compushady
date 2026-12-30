//! The ONNX project's own test suite, unmodified, on the CPU and with a device
//! (scripts/onnx_suite.py writes it into the directory `COMPUSHADY_ONNX_SUITE` names). Skipped
//! without it.

use compushady::Error;
use compushady::onnx::{Array, ElementType, Model, Place, Runner, RunnerOptions, Value};
use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

mod debug_common;

/// How many cases of onnx 1.24.0 pass. A change that makes more of them pass raises it.
const PASSED: usize = 1288;
/// How many of them with every node on the GPU, on a device with compute shaders.
const ON_THE_GPU: usize = 222;

/// The cases that do not pass for another reason than an operator we do not have, each with a part
/// of what the test says of it. In the file a line that starts with a space is a case, under the
/// line of its reason.
fn open_cases() -> Vec<(&'static str, &'static str)> {
    let mut reason = "";
    let mut cases = Vec::new();
    for line in include_str!("onnx_suite_open.txt")
        .lines()
        .filter(|line| !line.is_empty())
    {
        match line.strip_prefix(' ') {
            Some(case) => cases.push((case, reason)),
            None => reason = line,
        }
    }
    cases
}

/// Reads the format that scripts/onnx_suite.py describes.
struct File<'a>(&'a [u8]);

impl<'a> File<'a> {
    fn bytes(&mut self, count: usize) -> &'a [u8] {
        let (bytes, rest) = self.0.split_at(count);
        self.0 = rest;
        bytes
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.bytes(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.bytes(8).try_into().unwrap())
    }
    fn f64(&mut self) -> f64 {
        f64::from_bits(self.u64())
    }
    fn text(&mut self) -> String {
        let length = self.u32() as usize;
        String::from_utf8(self.bytes(length).to_vec()).unwrap()
    }
    fn value(&mut self) -> Value {
        match self.bytes(1)[0] {
            0 => Value::Nothing,
            1 => {
                let element_type = ElementType::from_onnx(self.u32() as i32);
                let shape: Vec<usize> = (0..self.u32()).map(|_| self.u64() as usize).collect();
                if element_type == ElementType::String {
                    let strings = (0..shape.iter().product()).map(|_| self.text()).collect();
                    return Array::from_strings(&shape, strings).unwrap().into();
                }
                let length = self.u64() as usize;
                let bytes = self.bytes(length).to_vec();
                Array::from_bytes(element_type, &shape, bytes)
                    .unwrap()
                    .into()
            }
            2 => Value::Sequence((0..self.u32()).map(|_| self.value()).collect()),
            kind => panic!("a value of kind {kind}"),
        }
    }
    fn named(&mut self) -> Vec<(String, Value)> {
        (0..self.u32())
            .map(|_| (self.text(), self.value()))
            .collect()
    }
}

/// The elements of a type that floats of 64 bits hold; `None` for others.
fn floats(array: &Array) -> Option<Vec<f64>> {
    let half = |exponent: i32, mantissa: i32| {
        let one = |b: &[u8]| {
            let bits = i32::from(u16::from_le_bytes([b[0], b[1]]));
            let power = bits >> mantissa & ((1 << exponent) - 1);
            let fraction = f64::from(bits & ((1 << mantissa) - 1)) / f64::from(1 << mantissa);
            let bias = (1 << (exponent - 1)) - 1;
            let sign = if bits >> 15 == 1 { -1.0 } else { 1.0 };
            sign * match power {
                0 => fraction * 2f64.powi(1 - bias),
                p if p == (1 << exponent) - 1 => {
                    if fraction == 0.0 {
                        f64::INFINITY
                    } else {
                        f64::NAN
                    }
                }
                p => (1.0 + fraction) * 2f64.powi(p - bias),
            }
        };
        array.bytes().unwrap().chunks(2).map(one).collect()
    };
    Some(match array.element_type() {
        ElementType::Float64 => array.to_vec().unwrap(),
        ElementType::Float32 => array
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f64::from)
            .collect(),
        ElementType::Float16 => half(5, 10),
        ElementType::BFloat16 => half(8, 7),
        _ => return None,
    })
}

/// What is wrong with `actual`, if anything: as onnx's own runner compares them.
fn compare(actual: &Value, expected: &Value, relative: f64, absolute: f64) -> Result<(), String> {
    let (a, e) = match (actual, expected) {
        (Value::Array(a), Value::Array(e)) => (a, e),
        (Value::Sequence(a), Value::Sequence(e)) if a.len() == e.len() => {
            return a
                .iter()
                .zip(e)
                .try_for_each(|(a, e)| compare(a, e, relative, absolute));
        }
        (Value::Nothing, Value::Nothing) => return Ok(()),
        _ => return Err("another kind of value".into()),
    };
    if (a.element_type(), a.shape()) != (e.element_type(), e.shape()) {
        return Err(format!(
            "{} {:?} instead of {} {:?}",
            a.element_type(),
            a.shape(),
            e.element_type(),
            e.shape()
        ));
    }
    let (Some(x), Some(y)) = (floats(a), floats(e)) else {
        return if a == e {
            Ok(())
        } else {
            Err(format!("wrong values of {}", a.element_type()))
        };
    };
    let close = |x: f64, y: f64| {
        x == y
            || (x.is_nan() && y.is_nan())
            || (x - y).abs() <= absolute + relative * y.abs() && y.is_finite()
    };
    match x.iter().zip(&y).position(|(x, y)| !close(*x, *y)) {
        Some(at) => Err(format!("value {at} is {:?} instead of {:?}", x[at], y[at])),
        None => Ok(()),
    }
}

/// `Ok`, what the runner refused, or what is wrong.
fn run(directory: &Path, name: &str, options: RunnerOptions) -> Result<bool, String> {
    let data = std::fs::read(directory.join(format!("{name}.case"))).unwrap();
    let mut file = File(&data);
    assert_eq!(file.bytes(8), b"ONNXCASE", "{name}");
    let (relative, absolute) = (file.f64(), file.f64());
    let (inputs, expected) = (file.named(), file.named());
    assert!(file.0.is_empty(), "{name} has more than its outputs");
    let model = std::fs::read(directory.join(format!("{name}.onnx"))).unwrap();
    let said = |error: Error| match error {
        Error::Unsupported(what) => format!("unsupported: {what}"),
        other => format!("error: {other}"),
    };
    let model = Model::load(&model).map_err(said)?;
    let runner = Runner::new(&model, options).map_err(said)?;
    let inputs: Vec<(&str, Value)> = inputs
        .iter()
        .map(|(n, v)| (n.as_str(), v.clone()))
        .collect();
    // The second time with what the first has compiled.
    for _ in 0..2 {
        let outputs = runner.run(&inputs).map_err(said)?;
        assert_eq!(outputs.len(), expected.len(), "{name}");
        for ((name, actual), (wanted, expected)) in outputs.iter().zip(&expected) {
            assert_eq!(name, wanted);
            compare(actual, expected, relative, absolute)
                .map_err(|e| format!("output {name:?}: {e}"))?;
        }
    }
    let report = runner.report();
    let mut places = report.iter().map(|node| node.place);
    Ok(places.clone().any(|p| p == Place::Gpu) && places.all(|p| p != Place::Cpu))
}

/// The directory of the cases and its manifest; `None`, and said, when it is not named.
fn cases() -> Option<(PathBuf, String)> {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_SUITE") else {
        println!("skipped: COMPUSHADY_ONNX_SUITE is not set");
        return None;
    };
    let directory = PathBuf::from(directory);
    // The script writes the manifest last: a set it did not finish has none.
    let manifest = std::fs::read_to_string(directory.join("manifest.txt"))
        .unwrap_or_else(|e| panic!("{directory:?} has no manifest, run the script again: {e}"));
    Some((directory, manifest))
}

/// What `test` makes of each case, on several threads: compiling for a device takes most of the
/// time, and the cases share nothing else.
fn on_each<T: Send>(names: &[&str], test: impl Fn(&str) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let results = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get().min(6)) {
            scope.spawn(|| {
                loop {
                    let at = next.fetch_add(1, Ordering::Relaxed);
                    let Some(name) = names.get(at) else { break };
                    let result = test(name);
                    results.lock().unwrap().push((at, result));
                }
            });
        }
    });
    let mut results = results.into_inner().unwrap();
    assert_eq!(results.len(), names.len());
    results.sort_by_key(|(at, _)| *at);
    results.into_iter().map(|(_, result)| result).collect()
}

#[test]
fn suite() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    let directory = &directory;
    let mut names = manifest.lines();
    let count: usize = names.next().unwrap().parse().unwrap();
    let names: Vec<&str> = names.collect();
    assert!(count > 0 && names.len() == count, "the manifest is cut");
    let open = open_cases();
    let stale: Vec<_> = open
        .iter()
        .filter(|(case, _)| !names.contains(case))
        .collect();
    assert!(
        stale.is_empty(),
        "listed as open, but there is no such case: {stale:?}"
    );

    let results = on_each(&names, |name| {
        let ran = std::panic::catch_unwind(|| run(directory, name, RunnerOptions::default()));
        ran.unwrap_or_else(|_| Err("a panic".into()))
    });
    let (mut passed, mut missing, mut listed, mut wrong) = (0, 0, 0, Vec::new());
    for (name, result) in names.iter().zip(results) {
        let reason = open
            .iter()
            .find(|(case, _)| case == name)
            .map(|(_, reason)| *reason);
        match (result, reason) {
            (Ok(_), None) => passed += 1,
            (Ok(_), Some(_)) => wrong.push(format!("{name}: listed as open, but it passes")),
            (Err(what), Some(reason)) if what.contains(reason) => listed += 1,
            (Err(what), None) if what.starts_with("unsupported: ONNX operators not supported") => {
                missing += 1
            }
            (Err(what), _) => wrong.push(format!("{name}: {what}")),
        }
    }
    println!(
        "{count} cases: {passed} pass, {missing} need operators we do not have, {listed} are open as listed"
    );
    assert!(
        wrong.is_empty(),
        "{} cases:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
    assert_eq!(passed, PASSED, "the number of cases that pass changed");
}

/// A copy with one byte changed, and which.
fn damaged(whole: &[u8], seed: &mut u64) -> (usize, Vec<u8>) {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    let mut bytes = whole.to_vec();
    let at = *seed as usize % bytes.len();
    bytes[at] = [0, 127, 255, bytes[at] ^ 1, (*seed >> 40) as u8][(*seed >> 60) as usize % 5];
    (at, bytes)
}

/// A file from elsewhere may be anything: whatever its bytes are, it must run or be an error.
#[test]
fn damaged_files() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    let (mut seed, mut built, mut ran) = (0x9E37_79B9_7F4A_7C15u64, 0, 0);
    for name in manifest.lines().skip(1) {
        let whole = std::fs::read(directory.join(format!("{name}.onnx"))).unwrap();
        let options = || RunnerOptions::default().memory(1 << 24);
        let runs = Model::load(&whole).and_then(|model| Runner::new(&model, options()));
        if runs.is_err() || whole.len() > 20000 {
            continue;
        }
        let data = std::fs::read(directory.join(format!("{name}.case"))).unwrap();
        // After the first word and the tolerances.
        let inputs = File(&data[24..]).named();
        let inputs: Vec<(&str, Value)> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.clone()))
            .collect();
        for _ in 0..20 {
            let (at, bytes) = damaged(&whole, &mut seed);
            let result = std::panic::catch_unwind(|| {
                let runner = Model::load(&bytes).and_then(|m| Runner::new(&m, options()));
                runner.map(|runner| runner.run(&inputs).is_ok())
            });
            let changed = || format!("{name} with byte {at} as {}", bytes[at]);
            let result = result.unwrap_or_else(|_| panic!("{} panics", changed()));
            built += usize::from(result.is_ok());
            ran += usize::from(matches!(result, Ok(true)));
        }
    }
    println!("{built} damaged models were built, {ran} of them ran to the end");
    assert!(built > 5000, "only {built} were built");
    assert!(ran > 1500, "only {ran} ran");
}

/// The suite with a device: every case that passes on the CPU passes, and so many of them with
/// every node on the GPU.
#[test]
fn suite_on_the_gpu() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    let names: Vec<&str> = manifest.lines().skip(1).collect();
    for device in debug_common::devices() {
        let results = on_each(&names, |name| {
            // Those that do not pass on the CPU are the other test's.
            run(&directory, name, RunnerOptions::default()).ok()?;
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let ran = AssertUnwindSafe(|| run(&directory, name, options));
            Some(match std::panic::catch_unwind(ran) {
                Ok(ran) => ran.map_err(|what| format!("{name}: {what}")),
                Err(_) => Err(format!("{name}: a panic")),
            })
        });
        let (mut passed, mut whole, mut wrong) = (0, 0, Vec::new());
        for result in results.into_iter().flatten() {
            match result {
                Ok(all) => {
                    passed += 1;
                    whole += usize::from(all);
                }
                Err(what) => wrong.push(what),
            }
        }
        println!(
            "{:?}: {passed} pass, {whole} with every node on the GPU",
            device.info().name
        );
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        assert_eq!(passed, PASSED, "the number of cases that pass changed");
        let expected = if device.capabilities().compute {
            ON_THE_GPU
        } else {
            0
        };
        assert_eq!(whole, expected, "the number of cases on the GPU changed");
        debug_common::clean(&device);
    }
}

/// Damaged files with a device: no panic, and what runs on the CPU runs there with the same
/// numbers. One that is an error on the CPU may run, as a session does not look at all of it.
#[test]
fn damaged_on_the_gpu() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    let names: Vec<&str> = manifest.lines().skip(1).collect();
    for device in debug_common::devices() {
        // How many ran, how many of them on the GPU, and what was wrong.
        let results = on_each(&names, |name| {
            let (mut ran, mut on_gpu, mut wrong) = (0, 0, Vec::new());
            // Its own numbers, whatever the other threads do.
            let place = names.iter().position(|n| *n == name).unwrap() as u64;
            let mut seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * place + 1);
            let whole = std::fs::read(directory.join(format!("{name}.onnx"))).unwrap();
            let cpu = || RunnerOptions::default().memory(1 << 24);
            let runs = Model::load(&whole).and_then(|model| Runner::new(&model, cpu()));
            if runs.is_err() || whole.len() > 20000 {
                return (ran, on_gpu, wrong);
            }
            let data = std::fs::read(directory.join(format!("{name}.case"))).unwrap();
            // After the first word and the tolerances.
            let inputs = File(&data[24..]).named();
            let inputs: Vec<(&str, Value)> = inputs
                .iter()
                .map(|(n, v)| (n.as_str(), v.clone()))
                .collect();
            for _ in 0..4 {
                let (at, bytes) = damaged(&whole, &mut seed);
                let changed = format!("{name} with byte {at} as {}", bytes[at]);
                let run = |options: RunnerOptions| {
                    let ran = AssertUnwindSafe(|| {
                        let model = Model::load(&bytes)?;
                        let runner = Runner::new(&model, options)?;
                        let outputs = runner.run(&inputs)?;
                        let report = runner.report();
                        Ok::<_, Error>((outputs, report.iter().any(|n| n.place == Place::Gpu)))
                    });
                    std::panic::catch_unwind(ran).unwrap_or_else(|_| panic!("{changed} panics"))
                };
                let with_device = run(cpu().device(&device).gpu_work(0));
                match (run(cpu()), with_device) {
                    (Ok((expected, _)), Ok((outputs, gpu))) => {
                        ran += 1;
                        on_gpu += usize::from(gpu);
                        let mut pairs = outputs.iter().zip(&expected);
                        let differs =
                            pairs.find_map(|((_, a), (_, e))| compare(a, e, 1e-3, 1e-4).err());
                        wrong.extend(differs.map(|what| format!("{changed}: {what}")));
                    }
                    (Ok(_), Err(error)) => wrong.push(format!("{changed}: {error}")),
                    (Err(_), _) => {}
                }
            }
            (ran, on_gpu, wrong)
        });
        let ran: usize = results.iter().map(|(ran, _, _)| ran).sum();
        let on_gpu: usize = results.iter().map(|(_, on_gpu, _)| on_gpu).sum();
        let wrong: Vec<String> = results
            .into_iter()
            .flat_map(|(_, _, wrong)| wrong)
            .collect();
        println!("{ran} damaged models ran, {on_gpu} of them on the GPU");
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        if device.capabilities().compute {
            assert!(on_gpu >= 200, "only {on_gpu} on the GPU");
        }
        debug_common::clean(&device);
    }
}
