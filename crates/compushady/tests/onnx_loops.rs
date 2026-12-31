//! The operators of ONNX that run graphs of their own, in a `Runner` with and without a device.

use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{Array, Model, Place, Runner, RunnerOptions, Scalar, Value};
use compushady::{Device, Error};
use std::time::{Duration, Instant};

mod debug_common;

const FLOAT: i64 = 1;
const INT64: i64 = 7;
const STRING: i64 = 8;
const BOOL: i64 = 9;
const DOUBLE: i64 = 11;

fn array<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
    Array::new(shape, elements).unwrap().into()
}

fn with(b: &ModelBuilder, options: RunnerOptions) -> Result<Runner, Error> {
    Runner::new(&Model::load(&b.build())?, options)
}

fn cpu() -> RunnerOptions {
    RunnerOptions::default()
}

fn on(device: &Device) -> RunnerOptions {
    cpu().device(device).gpu_work(0)
}

fn floats(value: &Value) -> (Vec<usize>, Vec<f32>) {
    let array = value.array().unwrap();
    (array.shape().to_vec(), array.to_vec().unwrap())
}

fn refused(result: Result<Vec<(String, Value)>, Error>) -> String {
    match result {
        Err(Error::Unsupported(what)) => what,
        other => panic!("{other:?}"),
    }
}

/// A body that starts with the number of the pass and the condition, which it gives back.
fn body() -> ModelBuilder {
    let mut b = ModelBuilder::new(21);
    b.input("i", &[]).input("on", &[]);
    b.output("still", &[]);
    b.node("Identity", &["on"], &["still"], &[]);
    b
}

/// `passes` passes over a square matrix `x`: each multiplies the state by `m` and adds what is
/// around, and also gives the sum of the state.
fn recurrence(passes: i64, size: i64) -> ModelBuilder {
    let mut inner = body();
    inner
        .input("s", &[size, size])
        .output("next", &[size, size])
        .output("sum", &[size]);
    inner.node("MatMul", &["s", "m"], &["sm"], &[]);
    inner.node("Add", &["sm", "twice"], &["next"], &[]);
    inner.node(
        "ReduceSum",
        &["next", "axis"],
        &["sum"],
        &[Attr::Int("keepdims", 0)],
    );
    let mut b = ModelBuilder::new(21);
    b.input("x", &[size, size]).input("m", &[size, size]);
    b.output("last", &[size, size]).output("sums", &[-1, size]);
    b.ints("n", &[], &[passes]).ints("axis", &[1], &[1]);
    b.node("Add", &["x", "x"], &["twice"], &[]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last", "sums"],
        &[Attr::Graph("body", &inner)],
    );
    b
}

fn matrices(size: usize) -> [(&'static str, Value); 2] {
    let x: Vec<f32> = (0..size * size).map(|i| (i % 7) as f32 / 7.0).collect();
    let m: Vec<f32> = (0..size * size)
        .map(|i| {
            if i % (size + 1) == 0 {
                0.5
            } else {
                0.1 / size as f32
            }
        })
        .collect();
    [
        ("x", array(&[size, size], &x)),
        ("m", array(&[size, size], &m)),
    ]
}

fn assert_close(made: &[(String, Value)], expected: &[(String, Value)]) {
    assert_eq!(made.len(), expected.len());
    for ((name, a), (_, e)) in made.iter().zip(expected) {
        let ((shape, a), (wanted, e)) = (floats(a), floats(e));
        assert_eq!(shape, wanted, "{name}");
        let close = |(a, e): (&f32, &f32)| (a - e).abs() <= 1e-4 * e.abs().max(1.0);
        assert!(a.iter().zip(&e).all(close), "{name}: {a:?}, not {e:?}");
    }
}

/// A loop of `n` passes in each of `n` passes. The inner one reads what is outside of both, what
/// the pass around it has made, and its own state.
fn loop_in_a_loop(size: i64) -> ModelBuilder {
    let square = [size, size];
    let mut inner = body();
    inner.input("t", &square).output("t_next", &square);
    inner.node("MatMul", &["t", "m"], &["tm"], &[]);
    inner.node("Add", &["tm", "half"], &["t_next"], &[]);
    let mut middle = body();
    middle.input("s", &square).output("s_next", &square);
    middle.node("Mul", &["s", "m"], &["half"], &[]);
    middle.node(
        "Loop",
        &["n", "", "s"],
        &["t_last"],
        &[Attr::Graph("body", &inner)],
    );
    middle.node("Tanh", &["t_last"], &["s_next"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &square).input("m", &square);
    b.input_of("n", INT64, None).output("last", &square);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &middle)],
    );
    b
}

#[test]
fn later_runs_of_a_loop_in_a_loop_compile_nothing() {
    let b = loop_in_a_loop(8);
    let run = |runner: &Runner, passes: i64| {
        let [x, m] = matrices(8);
        runner.run(&[x, m, ("n", array(&[], &[passes]))]).unwrap()
    };
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        let mut counts = Vec::new();
        for passes in [4, 20, 20, 20] {
            assert_close(
                &run(&runner, passes),
                &run(&with(&b, cpu()).unwrap(), passes),
            );
            counts.push(runner.compiled());
        }
        println!("{counts:?}");
        assert_eq!(counts, [counts[0]; 4]);
        if device.capabilities().compute {
            for node in runner.report() {
                let wanted = match node.operator.as_str() {
                    "Loop" | "Identity" => Place::Cpu,
                    _ => Place::Gpu,
                };
                assert_eq!(node.place, wanted, "{node:?}");
            }
        }
        debug_common::clean(&device);
    }
}

/// The inner loop needs four islands of its body at once: one has `m` for the whole run, one has `c`
/// for a pass of the outer loop, one has the state and one makes the next.
#[test]
fn an_inner_loop_that_needs_more_islands_keeps_them() {
    let mut inner = body();
    inner.input("t", &[8]).output("t_next", &[8]);
    inner.node("Mul", &["t", "m"], &["tm"], &[]);
    inner.node("Add", &["tm", "c"], &["t_next"], &[]);
    let mut middle = body();
    middle.input("s", &[8]).output("s_next", &[8]);
    // This runs on the CPU.
    middle.node("Neg", &["s"], &["c"], &[]);
    middle.node(
        "Loop",
        &["n", "", "s"],
        &["s_next"],
        &[Attr::Graph("body", &inner)],
    );
    let mut b = ModelBuilder::new(21);
    b.input("x", &[8]).input("m", &[8]);
    b.ints("n", &[], &[20]).output("last", &[8]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &middle)],
    );
    let inputs = [
        ("x", array(&[8], &[0.1f32; 8])),
        ("m", array(&[8], &[0.5f32; 8])),
    ];
    let expected = with(&b, cpu()).unwrap().run(&inputs).unwrap();
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        let mut counts = Vec::new();
        for _ in 0..4 {
            assert_close(&runner.run(&inputs).unwrap(), &expected);
            counts.push(runner.compiled());
        }
        println!("{counts:?}");
        assert_eq!(counts, [counts[0]; 4]);
        debug_common::clean(&device);
    }
}

#[test]
fn threads_share_a_loop() {
    let b = loop_in_a_loop(8);
    let reference = with(&b, cpu()).unwrap();
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        std::thread::scope(|scope| {
            for thread in 0..3 {
                let (runner, reference) = (&runner, &reference);
                scope.spawn(move || {
                    for run in 0..6 {
                        // No two are alike: the island of another one would give other numbers.
                        let x: Vec<f32> = (0..64).map(|i| (i + thread * 7 + run) as f32).collect();
                        let m: Vec<f32> = x.iter().map(|x| x / 1000.0).collect();
                        let inputs = [
                            ("x", array(&[8, 8], &x)),
                            ("m", array(&[8, 8], &m)),
                            ("n", array(&[], &[5i64])),
                        ];
                        let made = runner.run(&inputs).unwrap();
                        assert_close(&made, &reference.run(&inputs).unwrap());
                    }
                });
            }
        });
        debug_common::clean(&device);
    }
}

#[test]
fn a_run_that_is_dropped_in_a_loop() {
    let b = loop_in_a_loop(8);
    let [x, m] = matrices(8);
    let good = [x, m, ("n", array(&[], &[4i64]))];
    let other = [
        ("x", array(&[8, 8], &[9.0f32; 64])),
        ("m", array(&[8, 8], &[0.5f32; 64])),
        ("n", array(&[], &[4i64])),
    ];
    let expected = with(&b, cpu()).unwrap().run(&good).unwrap();
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        runner.run(&good).unwrap();
        let compiled = runner.compiled();
        let mut ended = false;
        for polls in 1..200 {
            {
                let mut run = std::pin::pin!(runner.run_async(&other));
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                for _ in 0..polls {
                    if run.as_mut().poll(&mut context).is_ready() {
                        ended = true;
                        break;
                    }
                    std::thread::yield_now();
                }
            }
            assert_close(&runner.run(&good).unwrap(), &expected);
            if ended {
                break;
            }
        }
        println!("compiled {compiled}, then {}", runner.compiled());
        assert_eq!(runner.compiled(), compiled);
        debug_common::clean(&device);
    }
}

#[test]
fn a_loop_compiles_three_copies_of_its_body() {
    let b = recurrence(40, 16);
    let inputs = matrices(16);
    let expected = with(&b, cpu()).unwrap().run(&inputs).unwrap();
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        let mut counts = Vec::new();
        for _ in 0..4 {
            assert_close(&runner.run(&inputs).unwrap(), &expected);
            counts.push(runner.compiled());
        }
        println!("{counts:?} {:?}", runner.report());
        if device.capabilities().compute {
            // The Add around it, and three of the body.
            assert_eq!(counts, [4; 4]);
            let of = |op: &str| {
                runner
                    .report()
                    .into_iter()
                    .find(|n| n.operator == op)
                    .unwrap()
            };
            assert_eq!(of("MatMul").place, Place::Gpu);
            assert_eq!(of("Loop").place, Place::Cpu);
        }
        debug_common::clean(&device);
    }
}

#[test]
fn places_from_the_number_of_the_pass() {
    // Each pass adds a row of `table`: a Gather reads its place from a buffer, and the bounds of a
    // Slice are constants of a session.
    let gather = |inner: &mut ModelBuilder| {
        inner.node("Gather", &["table", "i"], &["row"], &[]);
    };
    let slice = |inner: &mut ModelBuilder| {
        inner.node("Unsqueeze", &["i", "zero"], &["from"], &[]);
        inner.node("Add", &["from", "one"], &["to"], &[]);
        inner.node("Slice", &["table", "from", "to", "zero"], &["row"], &[]);
    };
    let bodies: [(&str, &dyn Fn(&mut ModelBuilder), u64, Place); 2] = [
        ("Gather", &gather, 3, Place::Gpu),
        ("Slice", &slice, 8, Place::Cpu),
    ];
    let table: Vec<f32> = (0..40 * 16).map(|i| (i % 11) as f32 / 8.0 - 0.5).collect();
    let inputs = [
        ("x", array(&[1, 16], &[0.5f32; 16])),
        ("table", array(&[40, 16], &table)),
    ];
    for (op, row, compiled, place) in bodies {
        let mut inner = body();
        inner.input("s", &[1, 16]).output("next", &[1, 16]);
        row(&mut inner);
        inner.node("Add", &["s", "row"], &["sum"], &[]);
        inner.node("Sigmoid", &["sum"], &["next"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input("x", &[1, 16]).input("table", &[40, 16]);
        b.output("last", &[1, 16]).ints("n", &[], &[40]);
        b.ints("zero", &[1], &[0]).ints("one", &[1], &[1]);
        let attributes = [Attr::Graph("body", &inner)];
        b.node("Loop", &["n", "", "x"], &["last"], &attributes);
        let expected = with(&b, cpu()).unwrap().run(&inputs).unwrap();
        for device in debug_common::devices() {
            let runner = with(&b, on(&device)).unwrap();
            for _ in 0..2 {
                assert_close(&runner.run(&inputs).unwrap(), &expected);
                if device.capabilities().compute {
                    assert_eq!(runner.compiled(), compiled, "{op}");
                    for of in [op, "Sigmoid"] {
                        let report = runner.report();
                        let node = report.iter().find(|n| n.operator == of).unwrap();
                        assert_eq!(node.place, place, "{op}: {node:?}");
                        assert_eq!(node.why.contains("shapes change"), place == Place::Cpu);
                    }
                }
            }
            debug_common::clean(&device);
        }
    }
}

#[test]
fn a_loop_whose_shapes_change_stops_compiling() {
    // Each pass makes the state longer by one.
    let mut inner = body();
    inner.input("s", &[-1]).output("next", &[-1]);
    inner.node("Exp", &["s"], &["e"], &[]);
    inner.node("Sigmoid", &["e"], &["g"], &[]);
    inner.node("Concat", &["g", "one"], &["next"], &[Attr::Int("axis", 0)]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("last", &[-1]);
    b.input_of("n", INT64, None).floats("one", &[1], &[1.0]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &inner)],
    );
    let of = |length: usize, passes: i64| {
        [
            ("x", array(&[length], &vec![1.0f32; length])),
            ("n", array(&[], &[passes])),
        ]
    };
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        // The lengths 2 to 9 are compiled, and 6 to 9 are kept: 4 passes from 6 on need no others.
        for (length, passes, place) in [
            (2, 50, Place::Cpu),
            (2, 50, Place::Cpu),
            (2, 50, Place::Cpu),
            (6, 4, Place::Gpu),
            (6, 5, Place::Cpu),
            (6, 4, Place::Gpu),
        ] {
            let inputs = of(length, passes);
            let made = runner.run(&inputs).unwrap();
            assert_close(&made, &with(&b, cpu()).unwrap().run(&inputs).unwrap());
            if device.capabilities().compute {
                let report = runner.report();
                let exp = report.iter().find(|n| n.operator == "Exp").unwrap();
                assert_eq!(exp.place, place, "{length} {passes}");
                assert_eq!(exp.why.contains("shapes change"), place == Place::Cpu);
                assert_eq!(runner.compiled(), 8);
            }
        }
        debug_common::clean(&device);
    }
}

fn scan(attributes: &[Attr], x: Value) -> Result<Vec<(String, Value)>, Error> {
    let mut inner = ModelBuilder::new(21);
    inner.input("s", &[]).input("e", &[-1]);
    inner.output("next", &[]).output("same", &[3]);
    inner.node("ReduceSum", &["e"], &["sum"], &[Attr::Int("keepdims", 0)]);
    inner.node("Add", &["s", "sum"], &["next"], &[]);
    inner.node("Add", &["e", "s"], &["same"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input_of("x", FLOAT, None)
        .output("last", &[])
        .output("all", &[-1, -1]);
    b.floats("zero", &[], &[0.0]);
    let mut all = vec![Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
    let lists = attributes.iter().map(|a| match a {
        Attr::Ints(name, values) => Attr::Ints(name, values),
        _ => unreachable!(),
    });
    all.extend(lists);
    b.node("Scan", &["zero", "x"], &["last", "all"], &all);
    with(&b, cpu())?.run(&[("x", x)])
}

#[test]
fn a_scan_along_any_axis_in_any_direction() {
    let x = array(&[2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let run = |attributes: &[Attr]| {
        let made = scan(attributes, x.clone()).unwrap();
        (floats(&made[0].1).1[0], floats(&made[1].1))
    };
    let rows = vec![1.0, 2.0, 3.0, 10.0, 11.0, 12.0];
    assert_eq!(run(&[]), (21.0, (vec![2, 3], rows)));
    // Columns, whose sums before them are 0, 5 and 12.
    let axes = Attr::Ints("scan_input_axes", &[-1]);
    let columns = vec![1.0, 4.0, 7.0, 10.0, 15.0, 18.0];
    assert_eq!(run(&[axes]), (21.0, (vec![3, 2], columns)));
    let made = run(&[
        Attr::Ints("scan_input_axes", &[1]),
        Attr::Ints("scan_output_axes", &[-1]),
    ]);
    assert_eq!(made.1, (vec![2, 3], vec![1.0, 7.0, 15.0, 4.0, 10.0, 18.0]));
    // From the last row, whose sum is 15.
    let made = run(&[Attr::Ints("scan_input_directions", &[1])]);
    assert_eq!(made.1, (vec![2, 3], vec![4.0, 5.0, 6.0, 16.0, 17.0, 18.0]));
    let made = run(&[
        Attr::Ints("scan_input_directions", &[1]),
        Attr::Ints("scan_output_directions", &[1]),
        Attr::Ints("scan_output_axes", &[1]),
    ]);
    assert_eq!(made.1, (vec![3, 2], vec![16.0, 4.0, 17.0, 5.0, 18.0, 6.0]));
    // Nothing to walk.
    let made = scan(&[], array::<f32>(&[0, 3], &[])).unwrap();
    assert_eq!(floats(&made[0].1), (vec![], vec![0.0]));
    assert_eq!(floats(&made[1].1), (vec![0, 3], vec![]));
    for wrong in [
        Attr::Ints("scan_input_axes", &[2]),
        Attr::Ints("scan_input_axes", &[0, 0]),
        Attr::Ints("scan_output_axes", &[2]),
        Attr::Ints("scan_input_directions", &[2]),
    ] {
        assert!(matches!(scan(&[wrong], x.clone()), Err(Error::Value(_))));
    }
}

fn endless(nodes: impl FnOnce(&mut ModelBuilder)) -> ModelBuilder {
    let mut inner = body();
    nodes(&mut inner);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("x", &[-1]);
    b.node("Loop", &["", ""], &[], &[Attr::Graph("body", &inner)]);
    b
}

#[test]
fn a_loop_that_never_ends_is_an_error() {
    let x = [("x", array(&[1], &[1.0f32]))];
    let b = endless(|_| {});
    let start = Instant::now();
    let what = refused(with(&b, cpu().passes(100_000)).unwrap().run(&x));
    println!("100000 passes of one node: {:?}", start.elapsed());
    assert!(what.contains("passes"), "{what}");
    let start = Instant::now();
    let what = refused(with(&b, cpu().time(SOON)).unwrap().run(&x));
    println!("a loop without an end: {:?}", start.elapsed());
    assert!(what.contains(LATE) && start.elapsed() < ENOUGH, "{what}");
}

/// A limit of a run, the time in which it has to end then, and what it says.
const SOON: Duration = Duration::from_millis(100);
const ENOUGH: Duration = Duration::from_secs(5);
const LATE: &str = "the run takes more time than it may";

/// One node of any inputs. The model does not say what they are.
fn one_node(opset: i64, op: &str, inputs: &[Value], attributes: &[Attr]) -> ModelBuilder {
    let names: Vec<String> = (0..inputs.len()).map(|at| format!("x{at}")).collect();
    let mut b = ModelBuilder::new(opset);
    for name in &names {
        b.input_of(name, 0, None);
    }
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    b.node(op, &names, &["y"], attributes)
        .output_of("y", 0, None);
    b
}

/// The run ends soon after its limit, at the node of this operator.
fn stops(b: &ModelBuilder, op: &str, inputs: &[Value]) {
    let names: Vec<String> = (0..inputs.len()).map(|at| format!("x{at}")).collect();
    let given = names.iter().map(String::as_str);
    let given: Vec<(&str, Value)> = given.zip(inputs.iter().cloned()).collect();
    let runner = with(b, cpu().time(SOON)).unwrap();
    let start = Instant::now();
    let result = runner.run(&given);
    let took = start.elapsed();
    println!("{op}: {took:?}");
    let Err(Error::Unsupported(what)) = result else {
        panic!("{op} is done after {took:?}: {:?}", result.map(|_| ()));
    };
    assert!(what.contains(LATE), "{what}");
    assert!(what.contains(&format!("({op})")), "{what}");
    assert!(took >= SOON && took < ENOUGH, "{op}: {took:?}");
}

#[test]
fn a_large_node_stops_in_time() {
    let ones = |shape: &[usize]| array(shape, &vec![1.0f32; shape.iter().product()]);
    let whole = |shape: &[usize]| array(shape, &vec![1i64; shape.iter().product()]);
    let none = |shape: &[usize]| array::<f32>(shape, &[]);
    let texts = |shape: &[usize], length: usize| -> Value {
        let texts = vec!["a".repeat(length); shape.iter().product()];
        Array::from_strings(shape, texts).unwrap().into()
    };
    // Of full rank: of ones alone, the elimination ends after a column.
    let side = 1500;
    let mut full = vec![1.0f32; side * side];
    full.iter_mut()
        .step_by(side + 1)
        .for_each(|v| *v = side as f32);
    let kernel = || Attr::Ints("kernel_shape", &[4001]);
    let pads = || Attr::Ints("pads", &[2000, 2000]);
    let long = &[1, 1, 1 << 20][..];
    // Each takes far longer than the limit, also in a release build.
    let cases: Vec<(&str, i64, Vec<Value>, Vec<Attr>)> = vec![
        (
            "MatMul",
            21,
            vec![ones(&[1500, 1500]), ones(&[1500, 1500])],
            vec![],
        ),
        (
            "MatMul",
            21,
            vec![whole(&[1000, 1000]), whole(&[1000, 1000])],
            vec![],
        ),
        (
            "Gemm",
            21,
            vec![ones(&[1500, 1500]), ones(&[1500, 1500])],
            vec![],
        ),
        (
            "Einsum",
            21,
            vec![ones(&[200, 200]), ones(&[200, 200]), ones(&[200, 200])],
            vec![Attr::Str("equation", "ab,cb,db->ac")],
        ),
        (
            "Einsum",
            21,
            vec![whole(&[1000, 1000]), whole(&[1000, 1000])],
            vec![Attr::Str("equation", "ab,bc->ac")],
        ),
        (
            "Conv",
            21,
            vec![ones(long), ones(&[1, 1, 4001])],
            vec![pads()],
        ),
        // Nearly every window is over padding alone, which is seen only at its last dimension.
        (
            "Conv",
            21,
            vec![ones(&[1, 1, 4000, 1]), ones(&[1, 1, 4000, 1])],
            vec![
                Attr::Ints("pads", &[4000, 1000, 4000, 0]),
                Attr::Ints("strides", &[1, 2]),
            ],
        ),
        (
            "ConvTranspose",
            21,
            vec![ones(long), ones(&[1, 1, 4001])],
            vec![pads()],
        ),
        // Of many channels, with nearly every place in the padding or cut off by it.
        (
            "Conv",
            21,
            vec![ones(&[1, 100_000, 1]), ones(&[1, 100_000, 1])],
            vec![Attr::Ints("pads", &[1_000_000, 0])],
        ),
        (
            "ConvTranspose",
            21,
            vec![ones(&[1, 1, 1_000_000]), ones(&[1, 100_000, 1])],
            vec![Attr::Ints("pads", &[500_000, 499_999])],
        ),
        ("MaxPool", 21, vec![ones(long)], vec![kernel(), pads()]),
        ("AveragePool", 21, vec![ones(long)], vec![kernel(), pads()]),
        (
            "LRN",
            21,
            vec![ones(&[1, 100_000])],
            vec![Attr::Int("size", 50_001)],
        ),
        ("Det", 21, vec![array(&[side, side], &full)], vec![]),
        // A region far larger than the input, whose places are all on its only element.
        (
            "Resize",
            21,
            vec![
                ones(&[100_000, 1]),
                array(&[2], &[0.0f32, 1e6]),
                array(&[1], &[1e-4f32]),
            ],
            vec![
                Attr::Str("mode", "linear"),
                Attr::Str("coordinate_transformation_mode", "tf_crop_and_resize"),
                Attr::Int("antialias", 1),
                Attr::Ints("axes", &[1]),
            ],
        ),
        (
            "LinearAttention",
            29,
            vec![
                ones(&[1, 20_000, 200]),
                ones(&[1, 20_000, 200]),
                ones(&[1, 20_000, 200]),
            ],
            vec![
                Attr::Int("q_num_heads", 1),
                Attr::Int("kv_num_heads", 1),
                Attr::Str("update_rule", "linear"),
            ],
        ),
        (
            "CausalConvWithState",
            29,
            vec![ones(long), ones(&[1, 1, 4001])],
            vec![],
        ),
        (
            "GroupedMatMul",
            29,
            vec![
                ones(&[1500, 1500]),
                ones(&[1, 1500, 1500]),
                array(&[1500, 1], &[0i64; 1500]),
            ],
            vec![],
        ),
        // Two columns and rows of long strings that are all the same.
        (
            "Equal",
            21,
            vec![texts(&[2000, 1], 20_000), texts(&[2000], 20_000)],
            vec![],
        ),
    ];
    for (op, opset, inputs, attributes) in &cases {
        stops(&one_node(*opset, op, inputs, attributes), op, inputs);
    }
    // One tensor many times: the file is small, and so is what it takes.
    let many = |op: &str, first: &str, attributes: &[Attr]| {
        let names = [&[first][..], &["x1"; 5000]].concat();
        let mut b = ModelBuilder::new(21);
        b.input_of("x0", FLOAT, None).input_of("x1", FLOAT, None);
        b.node(op, &names, &["y"], attributes)
            .output_of("y", FLOAT, None);
        b
    };
    let large = [ones(&[1 << 20]), ones(&[1 << 20])];
    for op in ["Sum", "Max"] {
        stops(&many(op, "x0", &[]), op, &large);
    }
    let parts = [ones(&[1 << 21, 1]), none(&[1 << 21, 0])];
    stops(
        &many("Concat", "x0", &[Attr::Int("axis", 1)]),
        "Concat",
        &parts,
    );
}

#[test]
fn many_parts_of_a_batch_stop_in_time() {
    let none = |shape: &[usize]| array::<f32>(shape, &[]);
    // None of the parts has something to scan. The limit of the passes would come later.
    let sizes = [(1usize << 40, vec![0, 1]), (1 << 24, vec![0, 1])];
    for (batch, rest) in sizes {
        let x = none(&[&[batch][..], &rest].concat());
        let options = cpu().time(SOON).passes(u64::MAX);
        let start = Instant::now();
        let what = refused(scan_8(options, None, none(&[batch, 0]), x, true));
        println!("{batch} parts: {:?}", start.elapsed());
        assert!(what.contains(LATE) && what.contains("(Scan)"), "{what}");
        assert!(start.elapsed() < ENOUGH);
    }
}

#[test]
fn the_ends_of_a_time_limit() {
    let x = [("x", array(&[1], &[-1.0f32]))];
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("y", &[-1]);
    b.node("Relu", &["x"], &["y"], &[]);
    // Often: the clock may not have moved since the start.
    let none = with(&b, cpu().time(Duration::ZERO)).unwrap();
    for _ in 0..10_000 {
        let what = refused(none.run(&x));
        assert!(what.contains(LATE) && what.contains("(Relu)"), "{what}");
    }
    let what = refused(
        with(&nested(1), cpu().time(Duration::ZERO))
            .unwrap()
            .run(&x),
    );
    assert!(what.contains("(If)"), "{what}");
    // More than can be added to a clock.
    for time in [Duration::MAX, Duration::from_secs(u64::MAX)] {
        let made = with(&b, cpu().time(time)).unwrap().run(&x).unwrap();
        assert_eq!(floats(&made[0].1).1, [0.0]);
        with(&nested_loops(3, "Loop"), cpu().time(time))
            .unwrap()
            .run(&x)
            .unwrap();
    }
    // Nothing takes no time.
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("x", &[-1]);
    let made = with(&b, cpu().time(Duration::ZERO)).unwrap().run(&x);
    assert_eq!(floats(&made.unwrap()[0].1).1, [-1.0]);
}

/// The node that takes too long is named, and not the loops around it.
#[test]
fn a_large_node_in_a_loop_is_named() {
    let side = 1500;
    let mut inner = body();
    inner.input("s", &[-1, -1]).output("next", &[-1, -1]);
    inner.node("MatMul", &["s", "s"], &["next"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input_of("x0", FLOAT, None).output_of("y", FLOAT, None);
    b.ints("n", &[], &[3]);
    b.node(
        "Loop",
        &["n", "", "x0"],
        &["y"],
        &[Attr::Graph("body", &inner)],
    );
    stops(
        &b,
        "MatMul",
        &[array(&[side, side], &vec![1.0f32; side * side])],
    );
}

#[test]
fn a_run_after_one_that_took_too_long() {
    let b = loop_in_a_loop(8);
    let of = |passes: i64| {
        let [x, m] = matrices(8);
        [x, m, ("n", array(&[], &[passes]))]
    };
    let expected = with(&b, cpu()).unwrap().run(&of(4)).unwrap();
    // A good run has far more time than it needs, also on a computer with much else to do.
    let long = Some(Duration::from_secs(60));
    let ends_and_runs = |runner: &mut Runner| {
        for _ in 0..3 {
            runner.set_time(Some(SOON));
            // A million passes of the inner loops.
            let what = refused(runner.run(&of(1000)));
            assert!(what.contains(LATE), "{what}");
            assert!(what.starts_with("ONNX node "), "{what}");
            runner.set_time(long);
            assert_close(&runner.run(&of(4)).unwrap(), &expected);
        }
    };
    ends_and_runs(&mut with(&b, cpu()).unwrap());
    for device in debug_common::devices() {
        let mut runner = with(&b, on(&device)).unwrap();
        // What is compiled now is there when a run ends in the middle.
        assert_close(&runner.run(&of(4)).unwrap(), &expected);
        let compiled = runner.compiled();
        ends_and_runs(&mut runner);
        assert_eq!(runner.compiled(), compiled);
        debug_common::clean(&device);
    }
}

/// `count` graphs in one another, with an Identity in the last.
fn nested(count: usize) -> ModelBuilder {
    let mut inner = ModelBuilder::new(21);
    inner.output("y0", &[-1]);
    inner.node("Identity", &["x"], &["y0"], &[]);
    for depth in 1..=count {
        let name = format!("y{depth}");
        let mut outer = ModelBuilder::new(21);
        if depth == count {
            outer.input("x", &[-1]).bools("yes", &[], &[true]);
        }
        outer.output(&name, &[-1]);
        let graphs = [
            Attr::Graph("then_branch", &inner),
            Attr::Graph("else_branch", &{
                let mut other = ModelBuilder::new(21);
                other.output("other", &[-1]);
                other.node("Identity", &["x"], &["other"], &[]);
                other
            }),
        ];
        outer.node("If", &["yes"], &[&name], &graphs);
        inner = outer;
    }
    inner
}

/// `count` loops of one pass in one another, around an Exp. `op` "Scan 8" is the Scan of operator
/// set 8.
fn nested_loops(count: usize, op: &str) -> ModelBuilder {
    let opset = if op == "Scan 8" { 8 } else { 21 };
    let mut inner: Option<ModelBuilder> = None;
    for depth in (0..=count).rev() {
        let (from, to) = (format!("s{depth}"), format!("t{depth}"));
        let mut b = ModelBuilder::new(opset);
        if depth == 0 {
            b.ints("n", &[], &[1])
                .floats("w", &[1], &[0.0])
                .floats("w8", &[1, 1], &[0.0])
                .input("x", &[1]);
            b.node("Identity", &["x"], &[&from], &[]);
        } else if op == "Loop" {
            let (i, on, still) = (
                format!("i{depth}"),
                format!("o{depth}"),
                format!("p{depth}"),
            );
            b.input(&i, &[])
                .input(&on, &[])
                .input(&from, &[1])
                .output(&still, &[]);
            b.node("Identity", &[&on], &[&still], &[]);
        } else {
            b.input(&from, &[1]).input(&format!("e{depth}"), &[]);
        }
        b.output(&to, &[1]);
        let Some(body) = &inner else {
            b.node("Exp", &[&from], &[&to], &[]);
            inner = Some(b);
            continue;
        };
        let scan = [Attr::Graph("body", body), Attr::Int("num_scan_inputs", 1)];
        match op {
            "Loop" => b.node("Loop", &["n", "", &from], &[&to], &scan[..1]),
            "Scan" => b.node("Scan", &[&from, "w"], &[&to], &scan),
            _ => {
                // Its states and tensors have a batch, which is made here and taken away again.
                let (batch, made) = (format!("b{depth}"), format!("m{depth}"));
                let first = [Attr::Ints("axes", &[0])];
                b.node("Unsqueeze", &[&from], &[&batch], &first);
                b.node("Scan", &["", &batch, "w8"], &[&made], &scan);
                b.node("Squeeze", &[&made], &[&to], &first)
            }
        };
        inner = Some(b);
    }
    inner.unwrap()
}

/// `count` SequenceMap of one pass in one another, around an Exp. What one makes is a sequence,
/// which the body around it cannot give: that gives its input.
fn nested_maps(count: usize) -> ModelBuilder {
    let mut inner = ModelBuilder::new(21);
    inner.input("e", &[1]).output("e", &[1]);
    inner.node("Exp", &["e"], &["last"], &[]);
    for depth in (0..count).rev() {
        let mut b = ModelBuilder::new(21);
        if depth == 0 {
            b.input_of("s", 0, None).output_of("t0", 0, None);
        } else {
            let name = format!("e{depth}");
            b.input(&name, &[1]).output(&name, &[1]);
        }
        let body = [Attr::Graph("body", &inner)];
        b.node("SequenceMap", &["s"], &[&format!("t{depth}")], &body);
        inner = b;
    }
    inner
}

#[test]
fn graphs_in_one_another() {
    for (b, expected) in [
        (nested(64), 1.0f32),
        (nested_loops(64, "Loop"), 1.0f32.exp()),
        (nested_loops(64, "Scan"), 1.0f32.exp()),
        (nested_loops(64, "Scan 8"), 1.0f32.exp()),
    ] {
        let run = move || {
            let made = with(&b, cpu())
                .unwrap()
                .run(&[("x", array(&[1], &[1.0f32]))]);
            assert_eq!(floats(&made.unwrap()[0].1).1, [expected]);
        };
        // As small as the main thread of Windows and of a browser has it.
        let small = std::thread::Builder::new().stack_size(1 << 20);
        small.spawn(run).unwrap().join().unwrap();
    }
    // The Exp in the last of them has run, after 64 passes.
    let run = || {
        let runner = with(&nested_maps(64), cpu().passes(64)).unwrap();
        runner.run(&[("s", sequence(&[&[1.0]]))]).unwrap();
        let report = runner.report();
        let exp = report.iter().find(|n| n.operator == "Exp").unwrap();
        assert_eq!(exp.place, Place::Cpu);
    };
    let small = std::thread::Builder::new().stack_size(1 << 20);
    small.spawn(run).unwrap().join().unwrap();
    let error = with(&nested_maps(65), cpu()).map(|_| ()).unwrap_err();
    assert!(error.to_string().contains("more than 64 deep"), "{error}");
    for b in [nested(65), nested_loops(65, "Loop")] {
        let error = with(&b, cpu()).map(|_| ()).unwrap_err().to_string();
        assert!(error.contains("more than 64 deep"), "{error}");
        // The innermost node, and only that one.
        let innermost = [
            "ONNX node \"If_y1\" (If): ",
            "ONNX node \"Loop_t64\" (Loop): ",
        ];
        assert!(innermost.iter().any(|n| error.contains(n)), "{error}");
        assert_eq!(error.matches("ONNX node").count(), 1, "{error}");
    }
}

#[test]
fn the_passes_of_a_loop_take_the_memory_of_one() {
    let mut inner = body();
    inner.input("s", &[-1]).output("next", &[-1]);
    inner.node("Relu", &["s"], &["r"], &[]);
    inner.node("Identity", &["r"], &["next"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1])
        .output("last", &[-1])
        .ints("n", &[], &[1000]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &inner)],
    );
    let x = [("x", array(&[1000], &[1.0f32; 1000]))];
    for (bytes, fits) in [(24_000, true), (16_000, false)] {
        let made = with(&b, cpu().memory(bytes)).unwrap().run(&x);
        assert_eq!(made.is_ok(), fits, "{bytes}");
    }
    for device in debug_common::devices() {
        // What stays on the GPU is held once, not a thousand times.
        let runner = with(&b, on(&device).memory(100_000)).unwrap();
        runner.run(&x).unwrap();
        let report = runner.report();
        println!("{report:?}");
        if device.capabilities().compute {
            let relu = report.iter().find(|n| n.operator == "Relu").unwrap();
            assert_eq!(relu.place, Place::Gpu, "{relu:?}");
            assert!(report.iter().all(|n| !n.why.contains("memory")));
        }
        debug_common::clean(&device);
    }
}

/// How long loops take, for the documentation. Set SPEED to run it.
#[test]
#[ignore]
fn speed() {
    if std::env::var("SPEED").is_err() {
        return;
    }
    let time = |what: &str, passes: i64, runner: &Runner, x: &[(&str, Value)]| {
        runner.run(x).unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let start = Instant::now();
            runner.run(x).unwrap();
            best = best.min(start.elapsed().as_secs_f64());
        }
        println!(
            "{what}: {:.3} ms, {:.2} us per pass",
            best * 1e3,
            best * 1e6 / passes as f64
        );
    };
    let mut inner = body();
    inner.input("s", &[]).output("next", &[]);
    inner.node("Add", &["s", "s"], &["next"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[])
        .output("last", &[])
        .ints("n", &[], &[100_000]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &inner)],
    );
    let x = [("x", array(&[], &[0.0f32]))];
    time("a scalar Add, CPU", 100_000, &with(&b, cpu()).unwrap(), &x);
    let mut mat = ModelBuilder::new(21);
    mat.input("x", &[-1, -1])
        .input("m", &[-1, -1])
        .output("y", &[-1, -1]);
    mat.node("MatMul", &["x", "m"], &["y"], &[]);
    let runner = with(&mat, cpu()).unwrap();
    time("MatMul 400", 1, &runner, &matrices(400));
    let ones = |shape: &[usize]| array(shape, &vec![1.0f32; shape.iter().product()]);
    time(
        "MatMul 2000 x 1",
        1,
        &runner,
        &[("x", ones(&[2000, 2000])), ("m", ones(&[2000, 1]))],
    );
    for size in [64, 256] {
        let b = recurrence(100, size);
        let x = matrices(size as usize);
        time(
            &format!("recurrence {size}, CPU"),
            100,
            &with(&b, cpu()).unwrap(),
            &x,
        );
        for device in debug_common::devices() {
            let runner = with(&b, on(&device)).unwrap();
            time(
                &format!("recurrence {size}, {:?}", device.backend()),
                100,
                &runner,
                &x,
            );
            println!("compiled {}", runner.compiled());
            debug_common::clean(&device);
        }
    }
}

/// A Loop over a scalar `s`, that also gives `more` of its body. `n` and `go` are left out if none.
fn counting(
    given: [bool; 2],
    nodes: impl FnOnce(&mut ModelBuilder),
    more: &[&str],
) -> ModelBuilder {
    let mut inner = ModelBuilder::new(21);
    inner.input("i", &[]).input("on", &[]).input("s", &[]);
    inner.output("still", &[]).output("next", &[]);
    nodes(&mut inner);
    let mut b = ModelBuilder::new(21);
    b.input_of("n", INT64, None)
        .input_of("go", BOOL, None)
        .input("x", &[]);
    b.output("last", &[]);
    let mut outputs = vec!["last"];
    for name in more {
        inner.output(name, &[-1, 3]);
        b.output(name, &[-1, -1, 3]);
        outputs.push(name);
    }
    let inputs = [
        if given[0] { "n" } else { "" },
        if given[1] { "go" } else { "" },
        "x",
    ];
    b.node("Loop", &inputs, &outputs, &[Attr::Graph("body", &inner)]);
    b
}

fn count_to(b: &ModelBuilder, n: i64, go: bool) -> Result<Vec<(String, Value)>, Error> {
    let x = [
        ("n", array(&[], &[n])),
        ("go", array(&[], &[go])),
        ("x", array(&[], &[1.0f32])),
    ];
    with(b, cpu())?.run(&x)
}

#[test]
fn how_often_a_loop_goes_round() {
    // Doubles until it is 8 or more.
    let doubled = |b: &mut ModelBuilder| {
        b.floats("eight", &[], &[8.0]);
        b.node("Add", &["s", "s"], &["next"], &[]);
        b.node("Less", &["next", "eight"], &["still"], &[]);
    };
    let last = |given: [bool; 2], n: i64, go: bool| {
        let made = count_to(&counting(given, doubled, &[]), n, go).unwrap();
        floats(&made[0].1).1[0]
    };
    // As a while: until the condition is false.
    assert_eq!(last([false, true], 0, true), 8.0);
    assert_eq!(last([false, true], 0, false), 1.0);
    // Whichever of the two ends first.
    assert_eq!(last([true, true], 2, true), 4.0);
    assert_eq!(last([true, true], 9, true), 8.0);
    assert_eq!(last([true, true], 9, false), 1.0);
    // Without a condition the body's is not looked at.
    assert_eq!(last([true, false], 5, true), 32.0);
    assert_eq!(last([true, false], 0, true), 1.0);
    assert_eq!(last([true, false], -3, true), 1.0);
}

#[test]
fn what_a_loop_stacks() {
    let block = |b: &mut ModelBuilder| {
        b.node("Identity", &["on"], &["still"], &[]);
        b.node("Add", &["s", "s"], &["next"], &[]);
        b.ints("two", &[2], &[2, 3])
            .node("Expand", &["s", "two"], &["block"], &[]);
    };
    let b = counting([true, false], block, &["block"]);
    let made = count_to(&b, 2, true).unwrap();
    let blocks = [[1.0; 6], [2.0; 6]].concat();
    assert_eq!(floats(&made[1].1), (vec![2, 2, 3], blocks));
    // Without a pass, what the file says of the body: a dimension that it leaves open is 0.
    let made = count_to(&b, 0, true).unwrap();
    assert_eq!(floats(&made[1].1), (vec![0, 0, 3], vec![]));
    // Another shape in each pass.
    let growing = |b: &mut ModelBuilder| {
        b.node("Identity", &["on"], &["still"], &[]);
        b.node("Identity", &["s"], &["next"], &[]);
        b.ints("one", &[1], &[1]).ints("three", &[1], &[3]);
        b.node("Add", &["i", "one"], &["rows"], &[]);
        b.node(
            "Concat",
            &["rows", "three"],
            &["shape"],
            &[Attr::Int("axis", 0)],
        );
        b.node("Expand", &["s", "shape"], &["block"], &[]);
    };
    let b = counting([true, false], growing, &["block"]);
    assert_eq!(floats(&count_to(&b, 1, true).unwrap()[1].1).0, [1, 1, 3]);
    let error = count_to(&b, 2, true).unwrap_err().to_string();
    assert!(error.contains("[2, 3], and was"), "{error}");
}

#[test]
fn loops_that_make_no_sense() {
    let same = |b: &mut ModelBuilder| {
        b.node("Identity", &["on"], &["still"], &[]);
        b.node("Identity", &["s"], &["next"], &[]);
    };
    let of = |inputs: &[&str], outputs: &[&str]| {
        let mut inner = ModelBuilder::new(21);
        inner.input("i", &[]).input("on", &[]).input("s", &[]);
        inner.output("still", &[]).output("next", &[]);
        same(&mut inner);
        let mut b = ModelBuilder::new(21);
        b.input_of("n", INT64, None)
            .input("x", &[])
            .output(outputs[0], &[]);
        b.node("Loop", inputs, outputs, &[Attr::Graph("body", &inner)]);
        let x = [("n", array(&[2], &[1i64, 2])), ("x", array(&[], &[1.0f32]))];
        with(&b, cpu())
            .and_then(|r| r.run(&x))
            .unwrap_err()
            .to_string()
    };
    for (inputs, outputs, expected) in [
        (&["n", "", "x"][..], &["y"][..], "a trip count of [2]"),
        (&["", "", "x", "x"], &["y"], "a body of 3 inputs, needs 4"),
        (&["", "", ""], &["y"], "input 2 is missing"),
        (&["", "x", "x"], &["y"], "float"),
        (
            &["", "", "x"],
            &["y", "z"],
            "2 outputs, and its body gives 1",
        ),
    ] {
        let error = of(inputs, outputs);
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn a_node_of_a_body_that_was_once_on_the_cpu() {
    // The state is empty in the first pass, which no GPU computes.
    let mut inner = body();
    inner.input("s", &[-1]).output("next", &[-1]);
    inner.node("Exp", &["s"], &["e"], &[]);
    inner.node("Sigmoid", &["e"], &["g"], &[]);
    inner.node("Concat", &["g", "one"], &["next"], &[Attr::Int("axis", 0)]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("last", &[-1]);
    b.ints("n", &[], &[3]).floats("one", &[1], &[1.0]);
    b.node(
        "Loop",
        &["n", "", "x"],
        &["last"],
        &[Attr::Graph("body", &inner)],
    );
    for device in debug_common::devices() {
        let runner = with(&b, on(&device)).unwrap();
        for (x, place) in [(vec![1.0f32], Place::Gpu), (vec![], Place::Cpu)] {
            runner.run(&[("x", array(&[x.len()], &x))]).unwrap();
            let report = runner.report();
            let exp = report.iter().find(|n| n.operator == "Exp").unwrap();
            if device.capabilities().compute {
                assert_eq!(exp.place, place, "{exp:?}");
            }
        }
        debug_common::clean(&device);
    }
}

fn sequence(parts: &[&[f32]]) -> Value {
    Value::Sequence(parts.iter().map(|p| array(&[p.len()], p)).collect())
}

#[test]
fn a_sequence_map_over_sequences_and_tensors() {
    let mut inner = ModelBuilder::new(21);
    inner
        .input("a", &[-1])
        .input("b", &[-1])
        .output("sum", &[-1]);
    inner.node("Add", &["a", "b"], &["sum"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input_of("s", 0, None)
        .input_of("t", 0, None)
        .output_of("y", 0, None);
    b.node(
        "SequenceMap",
        &["s", "t"],
        &["y"],
        &[Attr::Graph("body", &inner)],
    );
    let run = |s: Value, t: Value| with(&b, cpu()).unwrap().run(&[("s", s), ("t", t)]);
    let parts = |made: Vec<(String, Value)>| match &made[0].1 {
        Value::Sequence(all) => all.iter().map(|v| floats(v).1).collect::<Vec<_>>(),
        other => panic!("{other:?}"),
    };
    let made = run(sequence(&[&[1.0, 2.0], &[3.0]]), array(&[1], &[10.0f32])).unwrap();
    assert_eq!(parts(made), [vec![11.0, 12.0], vec![13.0]]);
    let made = run(sequence(&[&[1.0], &[2.0]]), sequence(&[&[3.0], &[5.0]])).unwrap();
    assert_eq!(parts(made), [[4.0], [7.0]]);
    assert_eq!(
        parts(run(sequence(&[]), sequence(&[])).unwrap()),
        Vec::<Vec<f32>>::new()
    );
    for (s, t, expected) in [
        (sequence(&[&[1.0]]), sequence(&[]), "sequences of 1 and 0"),
        (array(&[1], &[1.0f32]), sequence(&[]), "no sequence"),
    ] {
        let error = run(s, t).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}

#[test]
fn the_scan_of_operator_set_8_has_lengths() {
    let mut inner = ModelBuilder::new(8);
    inner
        .input("s", &[1])
        .input("e", &[1])
        .output("next", &[1])
        .output("same", &[1]);
    inner.node("Add", &["s", "e"], &["next"], &[]);
    inner.node("Identity", &["next"], &["same"], &[]);
    let run = |back: i64, lengths: &[i64]| {
        let mut b = ModelBuilder::new(8);
        b.input_of("n", INT64, None)
            .input("s", &[2, 1])
            .input("x", &[2, 3, 1]);
        b.output("last", &[2, 1]).output("all", &[2, 3, 1]);
        let attributes = [
            Attr::Graph("body", &inner),
            Attr::Int("num_scan_inputs", 1),
            Attr::Ints("directions", &[back]),
        ];
        b.node("Scan", &["n", "s", "x"], &["last", "all"], &attributes);
        let x = [
            ("n", array(&[lengths.len()], lengths)),
            ("s", array(&[2, 1], &[0.0f32, 100.0])),
            ("x", array(&[2, 3, 1], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ];
        let made = with(&b, cpu()).unwrap().run(&x)?;
        Ok::<_, Error>((floats(&made[0].1).1, floats(&made[1].1)))
    };
    let (last, all) = run(0, &[3, 2]).unwrap();
    assert_eq!(last, [6.0, 109.0]);
    assert_eq!(all, (vec![2, 3, 1], vec![1.0, 3.0, 6.0, 104.0, 109.0, 0.0]));
    // From the last one that counts.
    let (last, all) = run(1, &[3, 2]).unwrap();
    assert_eq!(last, [6.0, 109.0]);
    assert_eq!(all.1, [3.0, 5.0, 6.0, 105.0, 109.0, 0.0]);
    assert_eq!(
        run(0, &[0, 0]).unwrap(),
        (vec![0.0, 100.0], (vec![2, 3, 1], vec![0.0; 6]))
    );
    assert!(run(0, &[4, 0]).is_err() && run(0, &[-1, 0]).is_err() && run(0, &[1]).is_err());
}

/// The error of a wrong model or input.
fn wrong(result: Result<Vec<(String, Value)>, Error>) -> String {
    match result {
        Err(Error::Value(what)) => what,
        other => panic!("{other:?}"),
    }
}

fn integers(value: &Value) -> (Vec<usize>, Vec<i64>) {
    let array = value.array().unwrap();
    (array.shape().to_vec(), array.to_vec().unwrap())
}

fn strings(value: &Value) -> (Vec<usize>, Vec<String>) {
    let array = value.array().unwrap();
    (array.shape().to_vec(), array.strings().unwrap().to_vec())
}

#[test]
fn what_the_body_of_a_loop_gives() {
    // The condition and the state are inputs of the body, and so is the number of the pass.
    let mut inner = ModelBuilder::new(21);
    inner.input("i", &[]).input("on", &[]).input("s", &[]);
    for name in ["on", "s", "i", "own", "far", "made"] {
        inner.output(name, &[]);
    }
    inner.floats("own", &[1], &[7.0]);
    let run = |outputs: &[&str], n: Value, go: Value| {
        let mut b = ModelBuilder::new(21);
        b.input_of("n", INT64, None)
            .input_of("go", BOOL, None)
            .input("x", &[]);
        b.floats("far", &[], &[8.0]);
        b.node("Neg", &["x"], &["made"], &[]);
        for name in outputs.iter().filter(|name| !name.is_empty()) {
            b.output_of(name, 0, None);
        }
        let body = [Attr::Graph("body", &inner)];
        b.node("Loop", &["n", "go", "x"], outputs, &body);
        let x = [("n", n), ("go", go), ("x", array(&[], &[1.0f32]))];
        with(&b, cpu()).unwrap().run(&x).unwrap()
    };
    let (three, yes) = (|| array(&[1], &[3i64]), || array(&[1], &[true]));
    let all = ["last", "numbers", "owns", "fars", "mades"];
    // One value in a tensor of one dimension is a trip count and a condition too.
    for (n, go) in [(three(), yes()), (array(&[], &[3i64]), array(&[], &[true]))] {
        let made = run(&all, n, go);
        assert_eq!(floats(&made[0].1), (vec![], vec![1.0]));
        assert_eq!(integers(&made[1].1), (vec![3], vec![0, 1, 2]));
        assert_eq!(floats(&made[2].1), (vec![3, 1], vec![7.0; 3]));
        assert_eq!(floats(&made[3].1), (vec![3], vec![8.0; 3]));
        assert_eq!(floats(&made[4].1), (vec![3], vec![-1.0; 3]));
    }
    // One in the middle and the last ones are left out.
    let made = run(&["last", "", "owns"], three(), yes());
    assert_eq!(made.len(), 2);
    assert_eq!(floats(&made[1].1), (vec![3, 1], vec![7.0; 3]));
    let made = run(&["", "numbers"], three(), yes());
    assert_eq!(integers(&made[0].1).1, [0, 1, 2]);
}

#[test]
fn a_loop_carries_sequences_and_strings() {
    let mut each = ModelBuilder::new(21);
    each.input("e", &[-1]).output("more", &[-1]);
    each.node("Add", &["e", "e"], &["more"], &[]);
    let mut inner = body();
    inner.input_of("s", 0, None).input_of("w", STRING, None);
    inner
        .output_of("next", 0, None)
        .output_of("word", STRING, None)
        .output_of("same", STRING, Some(&[-1]));
    inner.node(
        "SequenceMap",
        &["s"],
        &["next"],
        &[Attr::Graph("body", &each)],
    );
    inner.node("Gather", &["words", "i"], &["found"], &[]);
    inner.node("Unsqueeze", &["found", "zero"], &["word"], &[]);
    inner.node("Concat", &["w", "word"], &["same"], &[Attr::Int("axis", 0)]);
    let mut b = ModelBuilder::new(21);
    b.input_of("n", INT64, None)
        .input_of("s", 0, None)
        .input_of("w", STRING, None)
        .input_of("words", STRING, None);
    b.ints("zero", &[1], &[0]);
    b.output_of("all", 0, None)
        .output_of("last", STRING, None)
        .output_of("pairs", STRING, None);
    b.node(
        "Loop",
        &["n", "", "s", "w"],
        &["all", "last", "pairs"],
        &[Attr::Graph("body", &inner)],
    );
    let text = |words: &[&str]| -> Value {
        let words = words.iter().map(|w| w.to_string()).collect::<Vec<_>>();
        Array::from_strings(&[words.len()], words).unwrap().into()
    };
    let run = |n: i64| {
        let x = [
            ("n", array(&[], &[n])),
            ("s", sequence(&[&[1.0], &[2.0, 3.0]])),
            ("w", text(&["start"])),
            ("words", text(&["a", "", "long"])),
        ];
        with(&b, cpu()).unwrap().run(&x).unwrap()
    };
    let made = run(3);
    assert_eq!(made[0].1, sequence(&[&[8.0], &[16.0, 24.0]]));
    assert_eq!(strings(&made[1].1), (vec![1], vec!["long".to_string()]));
    let pairs = ["start", "a", "a", "", "", "long"].map(str::to_string);
    assert_eq!(strings(&made[2].1), (vec![3, 2], pairs.to_vec()));
    let made = run(0);
    assert_eq!(made[0].1, sequence(&[&[1.0], &[2.0, 3.0]]));
    assert_eq!(strings(&made[1].1), (vec![1], vec!["start".to_string()]));
    assert_eq!(strings(&made[2].1), (vec![0, 0], vec![]));
}

#[test]
fn no_pass_and_no_type_in_the_file() {
    let mut inner = body();
    inner
        .input("s", &[])
        .output("s", &[])
        .output_of("odd", 0, None);
    inner.node("Neg", &["s"], &["odd"], &[]);
    let run = |n: i64, outputs: &[&str]| {
        let mut b = ModelBuilder::new(21);
        b.input("x", &[]).ints("n", &[], &[n]).output("last", &[]);
        for name in &outputs[1..] {
            b.output(name, &[-1]);
        }
        b.node(
            "Loop",
            &["n", "", "x"],
            outputs,
            &[Attr::Graph("body", &inner)],
        );
        with(&b, cpu())?.run(&[("x", array(&[], &[2.0f32]))])
    };
    let what = refused(run(0, &["last", "all"]));
    assert!(
        what.contains("\"odd\"") && what.contains("Loop_last"),
        "{what}"
    );
    assert_eq!(floats(&run(2, &["last", "all"]).unwrap()[1].1).1, [-2.0; 2]);
    // Nobody asks for it.
    assert_eq!(floats(&run(0, &["last"]).unwrap()[0].1).1, [2.0]);
}

/// A Scan whose body gives back the elements of its one tensor.
fn copied(attributes: &[Attr], x: Value) -> Result<Vec<(String, Value)>, Error> {
    let mut inner = ModelBuilder::new(21);
    inner.input_of("e", FLOAT, None).output("same", &[-1, 5]);
    inner.node("Identity", &["e"], &["same"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input_of("x", FLOAT, None).output_of("y", FLOAT, None);
    let mut all = vec![Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
    all.extend(attributes.iter().map(|a| match a {
        Attr::Ints(name, values) => Attr::Ints(name, values),
        _ => unreachable!(),
    }));
    b.node("Scan", &["x"], &["y"], &all);
    with(&b, cpu())?.run(&[("x", x)])
}

#[test]
fn a_scan_of_three_dimensions_and_no_state() {
    let shape = [2usize, 3, 4];
    let x: Vec<f32> = (0..24).map(|v| v as f32).collect();
    for (from, back, to, to_back) in
        (0..6 * 2 * 6 * 2).map(|n| (n / 24 - 3, n / 12 % 2, n / 2 % 6 - 3, n % 2))
    {
        let made = copied(
            &[
                Attr::Ints("scan_input_axes", &[from]),
                Attr::Ints("scan_input_directions", &[back]),
                Attr::Ints("scan_output_axes", &[to]),
                Attr::Ints("scan_output_directions", &[to_back]),
            ],
            array(&shape, &x),
        );
        let (made_shape, made) = floats(&made.unwrap()[0].1);
        let (axis, to) = (from.rem_euclid(3) as usize, to.rem_euclid(3) as usize);
        let mut others = shape.to_vec();
        let length = others.remove(axis);
        let mut wanted = others.clone();
        wanted.insert(to, length);
        assert_eq!(made_shape, wanted);
        for (at, value) in made.iter().enumerate() {
            // Where it is in the output, then the pass that made it, then where that read it.
            let mut place = [
                at / (wanted[1] * wanted[2]),
                at / wanted[2] % wanted[1],
                at % wanted[2],
            ]
            .to_vec();
            let mut along = place.remove(to);
            if to_back == 1 {
                along = length - 1 - along;
            }
            if back == 1 {
                along = length - 1 - along;
            }
            place.insert(axis, along);
            let source = place[0] * 12 + place[1] * 4 + place[2];
            assert_eq!(*value, source as f32, "{from} {back} {to} {to_back}: {at}");
        }
    }
    for axis in [-4, 3] {
        for name in ["scan_input_axes", "scan_output_axes"] {
            let what = wrong(copied(&[Attr::Ints(name, &[axis])], array(&shape, &x)));
            assert!(what.contains("of 3 dimensions"), "{what}");
        }
    }
    // Nothing to walk: the shape is that of the file.
    let nothing = [
        Attr::Ints("scan_input_axes", &[1]),
        Attr::Ints("scan_output_axes", &[-1]),
        Attr::Ints("scan_output_directions", &[1]),
    ];
    let made = copied(&nothing, array::<f32>(&[2, 0, 4], &[])).unwrap();
    assert_eq!(floats(&made[0].1), (vec![0, 5, 0], vec![]));
}

#[test]
fn a_scan_of_two_tensors() {
    let mut inner = ModelBuilder::new(21);
    inner.input("a", &[-1]).input("b", &[]).output("y", &[-1]);
    inner.node("Mul", &["a", "b"], &["y"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input("a", &[-1, -1])
        .input("b", &[-1])
        .output("y", &[-1, -1]);
    let attributes = [
        Attr::Graph("body", &inner),
        Attr::Int("num_scan_inputs", 2),
        Attr::Ints("scan_input_axes", &[1, 0]),
        Attr::Ints("scan_input_directions", &[0, 1]),
    ];
    b.node("Scan", &["a", "b"], &["y"], &attributes);
    let run = |b_of: &[f32]| {
        let a = array(&[2, 3], &[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]);
        with(&b, cpu())?.run(&[("a", a), ("b", array(&[b_of.len()], b_of))])
    };
    let made = run(&[1.0, 10.0, 100.0]).unwrap();
    let wanted = vec![100.0, 400.0, 20.0, 50.0, 3.0, 6.0];
    assert_eq!(floats(&made[0].1), (vec![3, 2], wanted));
    for other in [&[1.0, 10.0][..], &[1.0; 4], &[]] {
        let what = wrong(run(other));
        assert!(what.contains("elements"), "{what}");
    }
}

#[test]
fn bodies_and_inputs_that_do_not_fit() {
    /// A node of `op` in operator set `opset`, whose body has so many inputs and outputs.
    fn run(opset: i64, op: &str, takes: usize, gives: usize, inputs: &[&str]) -> String {
        let mut inner = ModelBuilder::new(opset);
        for at in 0..takes {
            inner.input_of(&format!("i{at}"), 0, None);
        }
        for at in 0..gives {
            let name = format!("o{at}");
            inner.output_of(&name, 0, None);
            inner.node("Identity", &["x"], &[&name], &[]);
        }
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[2, 2])
            .input_of("s", 0, None)
            .output_of("y", 0, None);
        let mut attributes = vec![Attr::Graph("body", &inner)];
        if op == "Scan" {
            attributes.push(Attr::Int("num_scan_inputs", 1));
        }
        b.node(op, inputs, &["y"], &attributes);
        let x = [
            ("x", array(&[2, 2], &[0.0f32; 4])),
            ("s", sequence(&[&[1.0]])),
        ];
        wrong(with(&b, cpu()).unwrap().run(&x))
    }
    for (opset, op, takes, gives, inputs, expected) in [
        (
            21,
            "Loop",
            2,
            2,
            &["", "", "x"][..],
            "a body of 2 inputs, needs 3",
        ),
        (
            21,
            "Loop",
            4,
            2,
            &["", "", "x"],
            "a body of 4 inputs, needs 3",
        ),
        (
            21,
            "Loop",
            3,
            1,
            &["", "", "x"],
            "a body of 1 outputs, needs 2",
        ),
        (21, "Loop", 2, 0, &[], "a body of 0 outputs, needs 1"),
        (21, "Loop", 3, 2, &["", "", ""], "input 2 is missing"),
        (21, "Scan", 1, 1, &["x", "x"], "a body of 1 inputs, needs 2"),
        (21, "Scan", 3, 1, &["x", "x"], "a body of 3 inputs, needs 2"),
        (
            21,
            "Scan",
            2,
            0,
            &["x", "x"],
            "a body of 0 outputs, needs 1",
        ),
        (21, "Scan", 1, 0, &["x"], "1 outputs, and its body gives 0"),
        (21, "Scan", 2, 1, &["", "x"], "input 0 is missing"),
        (21, "Scan", 2, 1, &["x", ""], "input 1 is missing"),
        (21, "Scan", 0, 1, &[], "num_scan_inputs 1 of 0"),
        (
            8,
            "Scan",
            1,
            1,
            &["", "x", "x"],
            "a body of 1 inputs, needs 2",
        ),
        (
            8,
            "Scan",
            2,
            0,
            &["", "x", "x"],
            "a body of 0 outputs, needs 1",
        ),
        (8, "Scan", 2, 1, &["", "", "x"], "input 1 is missing"),
        (8, "Scan", 1, 1, &["x"], "num_scan_inputs 1 of 0"),
        (
            21,
            "SequenceMap",
            2,
            1,
            &["s"],
            "a body of 2 inputs, needs 1",
        ),
        (
            21,
            "SequenceMap",
            1,
            0,
            &["s"],
            "a body of 0 outputs, needs 1",
        ),
        (21, "SequenceMap", 2, 1, &["s", ""], "input 1 is missing"),
        (21, "SequenceMap", 0, 1, &[], "no sequence"),
    ] {
        let what = run(opset, op, takes, gives, inputs);
        assert!(what.contains(expected), "{op} {inputs:?}: {what}");
        assert!(what.contains(&format!("({op})")), "{what}");
    }
}

/// A Scan of operator set 8 over one tensor `x` with a state `s`, of open sizes in the file.
fn scan_8(
    options: RunnerOptions,
    lengths: Option<&[i64]>,
    s: Value,
    x: Value,
    typed: bool,
) -> Result<Vec<(String, Value)>, Error> {
    let mut inner = ModelBuilder::new(8);
    inner
        .input("s", &[-1])
        .input("e", &[-1])
        .output("next", &[-1]);
    inner.output_of(
        "same",
        if typed { FLOAT } else { 0 },
        typed.then_some(&[-1]),
    );
    inner.node("Add", &["s", "e"], &["next"], &[]);
    inner.node("Identity", &["next"], &["same"], &[]);
    let mut b = ModelBuilder::new(8);
    b.input_of("s", FLOAT, None).input_of("x", FLOAT, None);
    b.output_of("last", FLOAT, None)
        .output_of("all", FLOAT, None);
    if let Some(lengths) = lengths {
        b.ints("n", &[lengths.len() as i64], lengths);
    }
    let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
    let first = lengths.map_or("", |_| "n");
    b.node("Scan", &[first, "s", "x"], &["last", "all"], &attributes);
    with(&b, options)?.run(&[("s", s), ("x", x)])
}

#[test]
fn batches_of_the_scan_of_operator_set_8() {
    let s = || array(&[2, 1], &[0.0f32, 100.0]);
    let x = || array(&[2, 2, 1], &[1.0f32, 2.0, 3.0, 4.0]);
    let run = |lengths: Option<&[i64]>, typed: bool| {
        let made = scan_8(cpu(), lengths, s(), x(), typed).unwrap();
        (floats(&made[0].1).1, floats(&made[1].1))
    };
    let whole = (
        vec![3.0, 107.0],
        (vec![2, 2, 1], vec![1.0, 3.0, 103.0, 107.0]),
    );
    assert_eq!(run(None, true), whole);
    // A part of no passes is as large as the others, wherever it is and whatever the file says.
    for typed in [true, false] {
        let made = run(Some(&[2, 0]), typed);
        assert_eq!(
            made,
            (vec![3.0, 100.0], (vec![2, 2, 1], vec![1.0, 3.0, 0.0, 0.0]))
        );
        let made = run(Some(&[0, 1]), typed);
        assert_eq!(
            made,
            (
                vec![0.0, 103.0],
                (vec![2, 2, 1], vec![0.0, 0.0, 103.0, 0.0])
            )
        );
    }
    // No passes at all: the size is open in the file.
    assert_eq!(run(Some(&[0, 0]), true).1, (vec![2, 2, 0], vec![]));
    let what = refused(scan_8(cpu(), Some(&[0, 0]), s(), x(), false));
    assert!(what.contains("\"same\""), "{what}");
    // No batch.
    for lengths in [None, Some(&[][..])] {
        let nothing = |shape: &[usize]| array::<f32>(shape, &[]);
        let made = scan_8(cpu(), lengths, nothing(&[0, 1]), nothing(&[0, 2, 1]), true).unwrap();
        assert_eq!(floats(&made[0].1), (vec![0, 1], vec![]));
        assert_eq!(floats(&made[1].1), (vec![0, 2, 0], vec![]));
    }
    // Very many parts without a pass, in tensors of no elements: each counts as one.
    let nothing = |shape: &[usize]| array::<f32>(shape, &[]);
    let (states, parts) = (nothing(&[1 << 40, 0]), nothing(&[1 << 40, 0, 1]));
    let what = refused(scan_8(cpu().passes(1000), None, states, parts, true));
    assert!(what.contains("passes"), "{what}");
    // A state of another batch.
    let what = wrong(scan_8(cpu(), None, array(&[1, 1], &[0.0f32]), x(), true));
    assert!(what.contains("in a batch of 2"), "{what}");
}

#[test]
fn a_scan_has_the_attributes_of_its_operator_set() {
    let error = |opset: i64, name: &str| {
        let mut inner = ModelBuilder::new(opset);
        inner.input("e", &[]).output("e", &[]);
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[1, 1]).output("y", &[1, 1]);
        let attributes = [
            Attr::Graph("body", &inner),
            Attr::Int("num_scan_inputs", 1),
            Attr::Ints(name, &[0]),
        ];
        b.node("Scan", &["x"], &["y"], &attributes);
        with(&b, cpu()).map(|_| ())
    };
    for name in [
        "scan_input_axes",
        "scan_input_directions",
        "scan_output_axes",
        "scan_output_directions",
    ] {
        let Err(Error::Value(what)) = error(8, name) else {
            panic!("{name}")
        };
        assert!(what.contains(name), "{what}");
        error(9, name).unwrap();
    }
    for opset in [9, 21] {
        assert!(matches!(error(opset, "directions"), Err(Error::Value(_))));
    }
    error(8, "directions").unwrap();
}

#[test]
fn a_sequence_map_of_several_outputs() {
    let mut inner = ModelBuilder::new(21);
    inner.input_of("a", FLOAT, None);
    for name in ["n", "c", "u"] {
        inner.output_of(name, FLOAT, None);
    }
    inner.node("Neg", &["a"], &["n"], &[]);
    inner.node("Shape", &["a"], &["c"], &[]);
    inner.node("Exp", &["a"], &["u"], &[]);
    let run = |outputs: &[&str], s: Value| {
        let mut b = ModelBuilder::new(21);
        b.input_of("s", 0, None);
        for name in outputs.iter().filter(|name| !name.is_empty()) {
            b.output_of(name, 0, None);
        }
        b.node(
            "SequenceMap",
            &["s"],
            outputs,
            &[Attr::Graph("body", &inner)],
        );
        with(&b, cpu())?.run(&[("s", s)])
    };
    let s = || sequence(&[&[1.0, 2.0], &[3.0]]);
    let made = run(&["n", "c"], s()).unwrap();
    assert_eq!(made[0].1, sequence(&[&[-1.0, -2.0], &[-3.0]]));
    let sizes = [array(&[1], &[2i64]), array(&[1], &[1i64])];
    assert_eq!(made[1].1, Value::Sequence(sizes.to_vec()));
    assert_eq!(
        run(&["", "c"], s()).unwrap()[0].1,
        Value::Sequence(sizes.to_vec())
    );
    for (_, value) in run(&["n", "c", "u"], sequence(&[])).unwrap() {
        assert_eq!(value, Value::Sequence(vec![]));
    }
}

#[test]
fn sequences_of_sequences_are_not_of_onnx() {
    let run = |gives: &str, s: Value, t: Value| {
        let mut inner = ModelBuilder::new(21);
        inner.input_of("a", 0, None).input_of("b", 0, None);
        inner.output_of("y", 0, None);
        inner.node("Identity", &[gives], &["y"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input_of("s", 0, None).input_of("t", 0, None);
        b.output_of("all", 0, None);
        let body = [Attr::Graph("body", &inner)];
        b.node("SequenceMap", &["s", "t"], &["all"], &body);
        with(&b, cpu())?.run(&[("s", s), ("t", t)])
    };
    let flat = || sequence(&[&[1.0]]);
    let deep = || Value::Sequence(vec![flat()]);
    run("a", flat(), flat()).unwrap();
    for (gives, s, t) in [
        ("b", deep(), flat()),
        ("a", flat(), deep()),
        ("a", flat(), Value::Nothing),
        // `s` is the whole sequence here.
        ("s", flat(), flat()),
    ] {
        let what = wrong(run(gives, s, t));
        assert!(what.contains("no tensor"), "{what}");
        assert!(what.contains("(SequenceMap)"), "{what}");
    }
}

#[test]
fn every_pass_counts() {
    let x = [("x", array(&[1], &[1.0f32]))];
    let exactly = |b: &ModelBuilder, passes: u64| {
        with(b, cpu().passes(passes)).unwrap().run(&x).unwrap();
        if passes > 0 {
            let what = refused(with(b, cpu().passes(passes - 1)).unwrap().run(&x));
            assert!(what.contains("passes"), "{what}");
        }
    };
    // Loops of one pass in one another.
    for op in ["Loop", "Scan"] {
        exactly(&nested_loops(3, op), 3);
    }
    exactly(&nested(3), 0);
    /// Adds a Loop of `passes` over `from`, with these nodes in it.
    fn looped(b: &mut ModelBuilder, passes: i64, to: &str, inner: &mut ModelBuilder) {
        inner.input("s", &[-1]).output("next", &[-1]);
        let n = format!("n_{to}");
        b.constant(&n, &[], INT64, &passes.to_le_bytes());
        b.node("Loop", &[&n, "", "x"], &[to], &[Attr::Graph("body", inner)]);
    }
    let relu = |from: &str| {
        let mut b = body();
        b.node("Relu", &[from], &["next"], &[]);
        b
    };
    // 3, and 4 in each of them.
    let mut middle = ModelBuilder::new(21);
    middle.input("j", &[]).input("go", &[]).output("go", &[]);
    looped(&mut middle, 4, "z", &mut relu("s"));
    middle.node("Relu", &["z"], &["next"], &[]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("y", &[-1]);
    looped(&mut b, 3, "y", &mut middle);
    exactly(&b, 15);
    // A function that is called twice, beside a loop and an elementwise body of a Scan.
    let mut function = ModelBuilder::new(21);
    looped(&mut function, 5, "z", &mut relu("s"));
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("y", &[-1]);
    b.function("own", "Five", &["x"], &["z"], &[], &function);
    b.node_in("own", "Five", &["x"], &["a"], &[]);
    b.node_in("own", "Five", &["a"], &["b"], &[]);
    looped(&mut b, 2, "c", &mut relu("s"));
    b.node("Add", &["b", "c"], &["y"], &[]);
    exactly(&b, 12);
    // No pass is needed for a loop that makes none.
    let mut b = ModelBuilder::new(21);
    b.input("x", &[-1]).output("y", &[-1]);
    looped(&mut b, 0, "y", &mut relu("s"));
    exactly(&b, 0);
}

/// The least memory that a model runs in.
fn least(b: &ModelBuilder, inputs: &[(&str, Value)]) -> u64 {
    let (mut fails, mut runs) = (0, 1 << 24);
    while runs - fails > 1 {
        let bytes = (fails + runs) / 2;
        match with(b, cpu().memory(bytes)).unwrap().run(inputs) {
            Ok(_) => runs = bytes,
            Err(_) => fails = bytes,
        }
    }
    runs
}

#[test]
fn only_what_is_stacked_takes_more_memory() {
    let looped = |n: i64, outputs: &[&str]| {
        let mut inner = body();
        inner
            .input("s", &[-1])
            .output("next", &[-1])
            .output("next", &[-1]);
        inner.node("Relu", &["s"], &["next"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input("x", &[-1]).ints("n", &[], &[n]);
        for name in outputs {
            b.output_of(name, FLOAT, None);
        }
        b.node(
            "Loop",
            &["n", "", "x"],
            outputs,
            &[Attr::Graph("body", &inner)],
        );
        least(&b, &[("x", array(&[100], &[1.0f32; 100]))])
    };
    assert_eq!(looped(2, &["last"]), looped(1000, &["last"]));
    // 400 bytes in each pass.
    let (few, many) = (looped(2, &["last", "all"]), looped(1000, &["last", "all"]));
    assert!(few < 10_000 && many > 400_000, "{few} {many}");
    let scanned = |length: usize| {
        let mut inner = ModelBuilder::new(21);
        inner
            .input("s", &[-1])
            .input("e", &[-1])
            .output("next", &[-1]);
        inner.node("Add", &["s", "e"], &["next"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input("s", &[-1])
            .input("x", &[-1, -1])
            .output("last", &[-1]);
        let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
        b.node("Scan", &["s", "x"], &["last"], &attributes);
        let x = [
            ("s", array(&[100], &[1.0f32; 100])),
            ("x", array(&[length, 100], &vec![1.0f32; length * 100])),
        ];
        least(&b, &x)
    };
    assert_eq!(scanned(2), scanned(1000));
}

#[test]
fn a_loop_that_stacks_without_end() {
    for kind in [FLOAT, BOOL, STRING] {
        let mut inner = body();
        inner.input("s", &[-1]).output("s", &[-1]);
        inner.output_of("s", kind, None);
        let mut b = ModelBuilder::new(21);
        b.input_of("x", kind, None).ints("n", &[], &[1 << 40]);
        b.output_of("last", kind, None).output_of("all", kind, None);
        let body = [Attr::Graph("body", &inner)];
        b.node("Loop", &["n", "", "x"], &["last", "all"], &body);
        let x = match kind {
            FLOAT => array(&[8], &[1.0f32; 8]),
            BOOL => array(&[8], &[true; 8]),
            _ => Array::from_strings(&[1], vec!["word".into()])
                .unwrap()
                .into(),
        };
        let start = Instant::now();
        let what = refused(with(&b, cpu().memory(1 << 16)).unwrap().run(&[("x", x)]));
        assert!(what.contains("memory"), "{what}");
        assert!(start.elapsed().as_secs() < 10, "{:?}", start.elapsed());
    }
}

#[test]
fn elements_of_no_values_and_huge_sizes() {
    let huge = [1usize << 31, 1 << 31, 0];
    let of = |length: usize| [&[length][..], &huge].concat();
    let x = |length| array::<f32>(&of(length), &[]);
    for back in [0, 1] {
        let made = copied(&[Attr::Ints("scan_output_directions", &[back])], x(5)).unwrap();
        assert_eq!(floats(&made[0].1).0, of(5));
    }
    let made = copied(&[Attr::Ints("scan_output_axes", &[-1])], x(5)).unwrap();
    assert_eq!(floats(&made[0].1).0, [1 << 31, 1 << 31, 0, 5]);
    let x = array::<f32>(&[5, 1, 1 << 31, 1 << 31, 0], &[]);
    let s = array::<f32>(&[5, 1 << 31, 1 << 31, 0], &[]);
    let made = scan_8(cpu(), None, s, x, true).unwrap();
    assert_eq!(floats(&made[1].1).0, [5, 1, 1 << 31, 1 << 31, 0]);
}

#[test]
fn long_names_of_sizes_in_a_function_are_counted() {
    let mut inner = body();
    inner.output_of_size("on", BOOL, &"N".repeat(1 << 20));
    let mut function = ModelBuilder::new(21);
    function.constant("n", &[], INT64, &0i64.to_le_bytes());
    function.node("Loop", &["n", ""], &["y"], &[Attr::Graph("body", &inner)]);
    let calling = |calls: usize| {
        let mut b = ModelBuilder::new(21);
        b.function("own", "F", &[], &["y"], &[], &function);
        for call in 0..calls {
            b.node_in("own", "F", &[], &[&format!("y{call}")], &[]);
        }
        with(b.output("y0", &[0]), cpu()).map(|_| ())
    };
    calling(2).unwrap();
    let Err(Error::Unsupported(what)) = calling(200) else {
        panic!("it is built")
    };
    assert!(what.contains("too many bytes"), "{what}");
}

#[test]
fn a_model_lists_the_operators_of_all_its_graphs() {
    let mut last = ModelBuilder::new(21);
    last.input("a", &[]).output("b", &[]);
    last.node("Exp", &["a"], &["b"], &[]);
    let mut scanned = ModelBuilder::new(21);
    scanned.input_of("e", 0, None).output_of("m", 0, None);
    scanned.node("SequenceMap", &["e"], &["m"], &[Attr::Graph("body", &last)]);
    scanned.node_in("own", "Odd", &["m"], &["o"], &[]);
    let mut branch = ModelBuilder::new(21);
    branch.output_of("z", 0, None);
    let attributes = [
        Attr::Graph("body", &scanned),
        Attr::Int("num_scan_inputs", 1),
    ];
    branch.node("Scan", &["x"], &["z"], &attributes);
    let mut inner = body();
    inner.output_of("v", 0, None);
    let branches = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    inner.node("If", &["on"], &["v"], &branches);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[1]).output_of("y", 0, None);
    b.node("Loop", &["", ""], &["y"], &[Attr::Graph("body", &inner)]);
    b.node("Exp", &["x"], &["w"], &[]);
    let model = Model::load(&b.build()).unwrap();
    let listed = model.operators().iter().map(|o| (o.name.as_str(), o.count));
    let wanted = [
        ("Exp", 3),
        ("Identity", 1),
        ("If", 1),
        ("Loop", 1),
        ("Scan", 2),
        ("SequenceMap", 2),
        ("own.Odd", 2),
    ];
    assert_eq!(listed.collect::<Vec<_>>(), wanted);
}

/// As `damaged_functions` of `onnx_runner`, whose models have no loops.
#[test]
fn damaged_loops() {
    let x = || array(&[1], &[1.0f32]);
    let block = |b: &mut ModelBuilder| {
        b.node("Identity", &["on"], &["still"], &[]);
        b.node("Add", &["s", "s"], &["next"], &[]);
        b.ints("two", &[2], &[2, 3])
            .node("Expand", &["s", "two"], &["block"], &[]);
    };
    let scalars = vec![
        ("n", array(&[], &[2i64])),
        ("go", array(&[], &[true])),
        ("x", array(&[], &[1.0f32])),
    ];
    let start = Instant::now();
    for (b, given) in [
        (nested_loops(3, "Loop"), vec![("x", x())]),
        (nested_loops(3, "Scan"), vec![("x", x())]),
        (counting([true, false], block, &["block"]), scalars),
    ] {
        let whole = b.build();
        let run = |bytes: &[u8]| {
            let options = cpu().passes(1000).memory(1 << 24);
            Runner::new(&Model::load(bytes)?, options)?.run(&given)
        };
        run(&whole).unwrap();
        let (mut seed, mut ran) = (0x9E37_79B9_7F4A_7C15u64, 0);
        for _ in 0..2000 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let mut bytes = whole.clone();
            let at = seed as usize % bytes.len();
            bytes[at] = [0, 127, 255, bytes[at] ^ 1, (seed >> 40) as u8][(seed >> 60) as usize % 5];
            let made = std::panic::catch_unwind(|| run(&bytes).is_ok());
            ran +=
                usize::from(made.unwrap_or_else(|_| panic!("byte {at} as {} panics", bytes[at])));
        }
        println!("{ran} of 2000 ran");
        assert!((100..1900).contains(&ran), "{ran} ran");
    }
    assert!(start.elapsed().as_secs() < 60, "{:?}", start.elapsed());
}

#[test]
fn no_pass_and_no_shape_in_the_file() {
    // A scan output of a type but no shape is not one of scalars.
    let mut inner = body();
    inner.output_of("odd", FLOAT, None);
    inner.node("Cast", &["i"], &["odd"], &[Attr::Int("to", FLOAT)]);
    let mut b = ModelBuilder::new(21);
    b.input("x", &[]).ints("n", &[], &[0]);
    b.output_of("y", FLOAT, None);
    b.node("Loop", &["n", ""], &["y"], &[Attr::Graph("body", &inner)]);
    let looped = with(&b, cpu())
        .unwrap()
        .run(&[("x", array(&[], &[0.0f32]))]);
    let scanned = |axes: &[i64]| {
        let mut inner = ModelBuilder::new(21);
        inner.input("e", &[-1]).output_of("odd", FLOAT, None);
        inner.node("Neg", &["e"], &["odd"], &[]);
        let mut b = ModelBuilder::new(21);
        b.input("x", &[-1, -1]).output_of("y", FLOAT, None);
        let attributes = [
            Attr::Graph("body", &inner),
            Attr::Int("num_scan_inputs", 1),
            Attr::Ints("scan_output_axes", axes),
        ];
        b.node("Scan", &["x"], &["y"], &attributes);
        with(&b, cpu())?.run(&[("x", array::<f32>(&[0, 3], &[]))])
    };
    let batches = with(&many_outputs(1, 0, None), cpu()).unwrap();
    let batched = batches.run(&[("x", array(&[1, 1], &[0.0f32]))]);
    for made in [looped, scanned(&[1]), scanned(&[0]), batched] {
        let what = refused(made);
        assert!(what.contains("does not give the shape of \"odd"), "{what}");
    }
}

/// A Scan of operator set 8 over one element of `x` that makes `length` passes, whose body gives
/// `count` outputs of doubles of this size in the file.
fn many_outputs(count: usize, length: i64, size: Option<&[i64]>) -> ModelBuilder {
    let mut inner = ModelBuilder::new(8);
    inner.input("e", &[]);
    let mut b = ModelBuilder::new(8);
    b.input("x", &[1, 1]).ints("n", &[1], &[length]);
    let names = (0..count).map(|at| format!("y{at}")).collect::<Vec<_>>();
    for (at, name) in names.iter().enumerate() {
        let odd = format!("odd{at}");
        inner.output_of(&odd, DOUBLE, size);
        inner.node("Cast", &["e"], &[&odd], &[Attr::Int("to", DOUBLE)]);
        b.output_of(name, DOUBLE, None);
    }
    let names = names.iter().map(String::as_str).collect::<Vec<_>>();
    let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
    b.node("Scan", &["n", "x"], &names, &attributes);
    b
}

#[test]
fn the_outputs_of_a_loop_count_as_they_are_made() {
    // 262144 bytes each, in tensors of zeros, and 8 for the list of lengths. The fourth finds no room
    // to be made: were they counted when all are there, the error would be of a value and not of a
    // tensor that is asked for.
    let x = [("x", array(&[1, 1], &[0.0f32]))];
    let run = |count: usize| {
        let b = many_outputs(count, 0, Some(&[1 << 15]));
        with(&b, cpu().memory((1 << 20) + 64)).unwrap().run(&x)
    };
    assert_eq!(run(3).unwrap().len(), 3);
    let what = refused(run(100));
    assert!(what.contains("(Scan): a tensor of [1, 1, 32768]"), "{what}");
}

#[test]
fn what_was_stacked_before_counts_when_the_next_is_joined() {
    // 4000 bytes of the first output are there when the second one, of 2000 elements, asks for 16
    // bytes for each. Neither is computed.
    let both = |b: &mut ModelBuilder| {
        b.floats("one", &[1000], &[0.0; 1000])
            .floats("two", &[2000], &[0.0; 2000]);
        b.output_of("y", FLOAT, None).output_of("z", FLOAT, None);
    };
    let mut inner = body();
    inner.output("one", &[1000]).output("two", &[2000]);
    let mut b = ModelBuilder::new(21);
    b.ints("n", &[], &[1]);
    both(&mut b);
    b.node(
        "Loop",
        &["n", ""],
        &["y", "z"],
        &[Attr::Graph("body", &inner)],
    );
    let looped = least(&b, &[]);
    // A Scan that puts its passes along another axis has the second one twice.
    let mut inner = ModelBuilder::new(21);
    inner.input("e", &[]);
    inner.output("one", &[1000]).output("two", &[2000]);
    let mut b = ModelBuilder::new(21);
    b.floats("x", &[1], &[0.0]);
    both(&mut b);
    let attributes = [
        Attr::Graph("body", &inner),
        Attr::Int("num_scan_inputs", 1),
        Attr::Ints("scan_output_axes", &[0, 1]),
    ];
    b.node("Scan", &["x"], &["y", "z"], &attributes);
    let scanned = least(&b, &[]);
    let expected = (36_000..36_100).contains(&looped) && (44_000..44_100).contains(&scanned);
    assert!(expected, "{looped} {scanned}");
}

#[test]
fn the_lengths_of_scans_in_one_another_count() {
    const PARTS: usize = 1 << 16;
    // Each goes over all of the same `x`, whose elements have no values.
    let nested = |first: &str| {
        let mut inner = ModelBuilder::new(8);
        inner.input("e", &[0]).output("e", &[0]);
        for depth in (0..10).rev() {
            let mut b = ModelBuilder::new(8);
            if depth == 0 {
                b.input_of("n", INT64, None).input_of("x", FLOAT, None);
                b.output_of("t0", FLOAT, None);
            } else {
                b.input("e", &[0]).output("e", &[0]);
            }
            let attributes = [Attr::Graph("body", &inner), Attr::Int("num_scan_inputs", 1)];
            b.node("Scan", &[first, "x"], &[&format!("t{depth}")], &attributes);
            inner = b;
        }
        inner
    };
    let run = |first: &str, memory: u64| {
        let options = cpu().memory(memory).passes(100);
        let x = [
            ("n", array(&[PARTS], &[1i64; PARTS])),
            ("x", array::<f32>(&[PARTS, 1, 0], &[])),
        ];
        refused(with(&nested(first), options).unwrap().run(&x))
    };
    // A list takes 512 KiB, and twice that to be read: the third finds no room. Were they not
    // counted, all ten would be made and the passes would end.
    let what = run("n", 2 << 20);
    assert!(
        what.contains("\"Scan_t2\"") && what.contains("memory"),
        "{what}"
    );
    // Without lengths in the file there is no list.
    let what = run("", 1 << 10);
    assert!(what.contains("passes"), "{what}");
}
