//! The ONNX project's own test suite, unmodified, on the CPU (scripts/onnx_suite.py writes it into
//! the directory `COMPUSHADY_ONNX_SUITE` names). Skipped without it. No device is opened.

use compushady::Error;
use compushady::onnx::{Array, ElementType, Model, Place, Runner, RunnerOptions, Value};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

mod debug_common;

/// How many cases of onnx 1.24.0 pass. A change that makes more of them pass raises it.
const PASSED: usize = 524;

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
    let outputs = runner.run(&inputs).map_err(said)?;
    assert_eq!(outputs.len(), expected.len(), "{name}");
    for ((name, actual), (wanted, expected)) in outputs.iter().zip(&expected) {
        assert_eq!(name, wanted);
        compare(actual, expected, relative, absolute)
            .map_err(|e| format!("output {name:?}: {e}"))?;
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

    // No device: the cases share nothing, and a panic is a failure of its case like others.
    let (next, results) = (
        AtomicUsize::new(0),
        Mutex::new(vec![Ok(false); names.len()]),
    );
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get().min(6)) {
            scope.spawn(|| {
                while let Some(name) = names.get(next.fetch_add(1, Ordering::Relaxed)) {
                    let at = names.iter().position(|n| n == name).unwrap();
                    let ran =
                        std::panic::catch_unwind(|| run(directory, name, RunnerOptions::default()));
                    results.lock().unwrap()[at] = ran.unwrap_or_else(|_| Err("a panic".into()));
                }
            });
        }
    });
    let (mut passed, mut missing, mut listed, mut wrong) = (0, 0, 0, Vec::new());
    for (name, result) in names.iter().zip(results.into_inner().unwrap()) {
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
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut bytes = whole.clone();
            let at = seed as usize % bytes.len();
            bytes[at] = [0, 127, 255, bytes[at] ^ 1, (seed >> 40) as u8][(seed >> 60) as usize % 5];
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

/// The suite with a device: what passes on the CPU alone, and how much of it stays there.
#[test]
fn suite_on_the_gpu() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    for device in debug_common::devices() {
        let began = std::time::Instant::now();
        let (mut passed, mut whole, mut wrong) = (0, 0, Vec::new());
        for name in manifest.lines().skip(1) {
            let cpu = run(&directory, name, RunnerOptions::default());
            if cpu.is_err() {
                continue;
            }
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run(&directory, name, options)
            })) {
                Ok(Ok(all)) => {
                    passed += 1;
                    whole += usize::from(all);
                }
                Ok(Err(what)) => wrong.push(format!("{name}: {what}")),
                Err(_) => wrong.push(format!("{name}: a panic")),
            }
        }
        println!(
            "{:?}: {passed} pass, {whole} with every node on the GPU, {} wrong, {:?}\n{}",
            device.info().name,
            wrong.len(),
            began.elapsed(),
            wrong.join("\n")
        );
        assert!(wrong.is_empty());
    }
}

#[test]
fn speeds() {
    use compushady::onnx::testing::ModelBuilder;
    let options = |d: &compushady::Device, w| RunnerOptions::default().device(d).gpu_work(w);
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    for device in debug_common::devices() {
        println!("{}", device.info().name);
        for side in [16usize, 64, 128, 256, 512, 1024] {
            for op in ["Sigmoid", "MatMul"] {
                if op == "MatMul" && side > 256 {
                    continue;
                }
                let mut b = ModelBuilder::new(13);
                b.input("x", &[side as i64, side as i64])
                    .output("y", &[side as i64, side as i64]);
                b.node(
                    op,
                    if op == "MatMul" {
                        &["x", "x"][..]
                    } else {
                        &["x"][..]
                    },
                    &["y"],
                    &[],
                );
                let model = Model::load(&b.build()).unwrap();
                let x = Array::new(&[side, side], &vec![0.5f32; side * side]).unwrap();
                let time = |options| {
                    let runner = Runner::new(&model, options).unwrap();
                    let t = std::time::Instant::now();
                    runner.run(&[("x", x.clone().into())]).unwrap();
                    let first = ms(t);
                    let mut all: Vec<f64> = (0..9)
                        .map(|_| {
                            let t = std::time::Instant::now();
                            runner.run(&[("x", x.clone().into())]).unwrap();
                            ms(t)
                        })
                        .collect();
                    all.sort_by(f64::total_cmp);
                    (first, all[4])
                };
                let work = if op == "MatMul" {
                    side * side * side
                } else {
                    side * side
                };
                let (c, g) = (time(RunnerOptions::default()), time(options(&device, 0)));
                println!(
                    "{op} work {work}: cpu {:.3} ms, gpu {:.3} ms (first {:.1})",
                    c.1, g.1, g.0
                );
            }
        }
        let Ok(models) = std::env::var("COMPUSHADY_ONNX_MODELS9") else {
            continue;
        };
        let models = PathBuf::from(models);
        for name in std::fs::read_to_string(models.join("manifest.txt"))
            .unwrap()
            .lines()
            .skip(1)
        {
            let model =
                Model::load(&std::fs::read(models.join(format!("{name}.onnx"))).unwrap()).unwrap();
            let case = std::fs::read(models.join(format!("{name}.case"))).unwrap();
            let mut file = File(&case[24..]);
            let (inputs, expected) = (file.named(), file.named());
            let inputs: Vec<(&str, Value)> = inputs
                .iter()
                .map(|(n, v)| (n.as_str(), v.clone()))
                .collect();
            let runner = Runner::new(&model, options(&device, 1 << 18)).unwrap();
            let mut times = vec![];
            let mut out = vec![];
            for _ in 0..5 {
                let t = std::time::Instant::now();
                out = runner.run(&inputs).unwrap();
                times.push(ms(t));
            }
            let bad = out
                .iter()
                .zip(&expected)
                .find_map(|((_, a), (_, e))| compare(a, e, 1e-3, 1e-3).err());
            let report = runner.report();
            let on = |p| report.iter().filter(|n| n.place == p).count();
            println!(
                "{name}: {:.1?} ms, gpu {} cpu {}, {:?}",
                times,
                on(Place::Gpu),
                on(Place::Cpu),
                bad
            );
            for n in report.iter().filter(|n| n.place == Place::Cpu).take(12) {
                println!(
                    "   {} {}: {}",
                    n.operator,
                    n.name.chars().take(50).collect::<String>(),
                    n.why
                );
            }
        }
    }
}

/// Models with a batch of 2, whose convolutions a session refuses one by one.
#[test]
fn refusals() {
    let Ok(models) = std::env::var("COMPUSHADY_ONNX_MODELS9") else {
        return;
    };
    let models = PathBuf::from(models);
    for device in debug_common::devices() {
        for name in std::fs::read_to_string(models.join("manifest.txt"))
            .unwrap()
            .lines()
            .skip(1)
        {
            let model =
                Model::load(&std::fs::read(models.join(format!("{name}.onnx"))).unwrap()).unwrap();
            let case = std::fs::read(models.join(format!("{name}.case"))).unwrap();
            let (input, value) = File(&case[24..]).named().remove(0);
            let one = value.array().unwrap();
            let mut shape = one.shape().to_vec();
            if !matches!(
                model.inputs()[0].shape.as_ref().unwrap()[0],
                compushady::onnx::Dim::Free(_)
            ) {
                println!("{name}: fixed batch");
                continue;
            }
            shape[0] = 2;
            let two: Value =
                Array::from_bytes(one.element_type(), &shape, one.bytes().unwrap().repeat(2))
                    .unwrap()
                    .into();
            let time = |options: RunnerOptions| {
                let runner = Runner::new(&model, options).unwrap();
                let mut t = vec![];
                for _ in 0..2 {
                    let b = std::time::Instant::now();
                    runner.run(&[(&input, two.clone())]).unwrap();
                    t.push(b.elapsed().as_secs_f64());
                }
                let r = runner.report();
                (
                    t,
                    r.iter().filter(|n| n.place == Place::Gpu).count(),
                    r.iter()
                        .find(|n| n.place == Place::Cpu)
                        .map(|n| n.why.clone()),
                )
            };
            println!("{name}: cpu {:.2?}", time(RunnerOptions::default()).0);
            println!(
                "   gpu {:.2?}",
                time(RunnerOptions::default().device(&device))
            );
        }
    }
}

#[test]
fn damaged_on_the_gpu() {
    let Some((directory, manifest)) = cases() else {
        return;
    };
    let began = std::time::Instant::now();
    for device in debug_common::devices() {
        let (mut seed, mut ran, mut gpu, mut differ) = (0x9E37_79B9_7F4A_7C15u64, 0, 0, vec![]);
        for name in manifest.lines().skip(1) {
            if began.elapsed().as_secs() > 60 {
                println!("stopped at {name}");
                break;
            }
            let whole = std::fs::read(directory.join(format!("{name}.onnx"))).unwrap();
            let cpu = || RunnerOptions::default().memory(1 << 24);
            if whole.len() > 20000
                || Model::load(&whole)
                    .and_then(|m| Runner::new(&m, cpu()))
                    .is_err()
            {
                continue;
            }
            let data = std::fs::read(directory.join(format!("{name}.case"))).unwrap();
            let inputs = File(&data[24..]).named();
            let inputs: Vec<(&str, Value)> = inputs
                .iter()
                .map(|(n, v)| (n.as_str(), v.clone()))
                .collect();
            for _ in 0..4 {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mut bytes = whole.clone();
                let at = seed as usize % bytes.len();
                bytes[at] =
                    [0, 127, 255, bytes[at] ^ 1, (seed >> 40) as u8][(seed >> 60) as usize % 5];
                let go = |o: RunnerOptions| {
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let r = Model::load(&bytes).and_then(|m| Runner::new(&m, o))?;
                        let v = r.run(&inputs)?;
                        Ok::<_, Error>((v, r.report().iter().any(|n| n.place == Place::Gpu)))
                    }))
                    .unwrap_or_else(|_| panic!("{name} byte {at} = {}", bytes[at]))
                };
                let (a, b) = (go(cpu()), go(cpu().device(&device).gpu_work(0)));
                match (a, b) {
                    (Ok((a, _)), Ok((b, g))) => {
                        ran += 1;
                        gpu += usize::from(g);
                        if let Some(e) = a
                            .iter()
                            .zip(&b)
                            .find_map(|(a, b)| compare(&b.1, &a.1, 1e-3, 1e-4).err())
                        {
                            differ.push(format!("{name} byte {at} = {}: {e}", bytes[at]));
                        }
                    }
                    (Err(_), Err(_)) => {}
                    (a, b) => differ.push(format!(
                        "{name} byte {at} = {}: cpu {:?} gpu {:?}",
                        bytes[at],
                        a.err(),
                        b.err()
                    )),
                }
            }
        }
        println!(
            "{ran} ran, {gpu} on the GPU, {} differ\n{}",
            differ.len(),
            differ.join("\n")
        );
    }
}
