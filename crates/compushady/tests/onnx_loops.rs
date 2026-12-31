//! The operators of ONNX that run graphs of their own, in a `Runner` with and without a device.

use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{Array, Model, Place, Runner, RunnerOptions, Scalar, Value};
use compushady::{Device, Error};
use std::time::Instant;

mod debug_common;

const FLOAT: i64 = 1;
const INT64: i64 = 7;
const BOOL: i64 = 9;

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

/// `count` loops of one pass in one another, around an Exp.
fn nested_loops(count: usize, op: &str) -> ModelBuilder {
    let mut inner: Option<ModelBuilder> = None;
    for depth in (0..=count).rev() {
        let (from, to) = (format!("s{depth}"), format!("t{depth}"));
        let mut b = ModelBuilder::new(21);
        if depth == 0 {
            b.ints("n", &[], &[1])
                .floats("w", &[1], &[0.0])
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
        match &inner {
            None => b.node("Exp", &[&from], &[&to], &[]),
            Some(body) if op == "Loop" => b.node(
                "Loop",
                &["n", "", &from],
                &[&to],
                &[Attr::Graph("body", body)],
            ),
            Some(body) => b.node(
                "Scan",
                &[&from, "w"],
                &[&to],
                &[Attr::Graph("body", body), Attr::Int("num_scan_inputs", 1)],
            ),
        };
        inner = Some(b);
    }
    inner.unwrap()
}

#[test]
fn graphs_in_one_another() {
    for (b, expected) in [
        (nested(64), 1.0f32),
        (nested_loops(64, "Loop"), 1.0f32.exp()),
        (nested_loops(64, "Scan"), 1.0f32.exp()),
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
    for b in [nested(65), nested_loops(65, "Loop")] {
        let error = with(&b, cpu()).map(|_| ()).unwrap_err();
        assert!(error.to_string().contains("more than 64 deep"), "{error}");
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
