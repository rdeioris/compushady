//! A `Runner` with a device: what goes to the GPU, what does not, and that the numbers are those
//! of a `Runner` without one.

use std::collections::HashSet;

use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{
    Array, Model, Options, Place, Runner, RunnerOptions, Scalar, Session, Value,
};
use compushady::{Device, Error};

mod debug_common;

/// A device whose validation layer, if it has one, has nothing to say in the end.
struct Checked(Device);

impl std::ops::Deref for Checked {
    type Target = Device;
    fn deref(&self) -> &Device {
        &self.0
    }
}

impl Drop for Checked {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            debug_common::clean(&self.0);
        }
    }
}

fn devices() -> impl Iterator<Item = Checked> {
    debug_common::devices().into_iter().map(Checked)
}

const FLOAT: i64 = 1;
const INT32: i64 = 6;
const INT64: i64 = 7;
const BOOL: i64 = 9;
const DOUBLE: i64 = 11;

fn array<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
    Array::new(shape, elements).unwrap().into()
}

fn list<T: Scalar>(elements: &[T]) -> Value {
    array(&[elements.len()], elements)
}

fn to(kind: i64) -> [Attr<'static>; 1] {
    [Attr::Int("to", kind)]
}

fn with(b: &ModelBuilder, options: RunnerOptions) -> Runner {
    Runner::new(&Model::load(&b.build()).unwrap(), options).unwrap()
}

/// On this device, however little the work.
fn on(b: &ModelBuilder, device: &Device) -> Runner {
    with(b, RunnerOptions::default().device(device).gpu_work(0))
}

/// Types and shapes are the same, integers too, floats nearly.
fn assert_close(actual: &[(String, Value)], expected: &[(String, Value)]) {
    assert_eq!(actual.len(), expected.len());
    for ((name, a), (wanted, e)) in actual.iter().zip(expected) {
        assert_eq!(name, wanted);
        let (a, e) = (a.array().unwrap(), e.array().unwrap());
        assert_eq!(a.element_type(), e.element_type(), "{name}");
        assert_eq!(a.shape(), e.shape(), "{name}");
        match (a.to_vec::<f32>(), e.to_vec::<f32>()) {
            (Ok(x), Ok(y)) => {
                let close =
                    |(x, y): (&f32, &f32)| x == y || (x - y).abs() <= 1e-5 * y.abs().max(1.0);
                assert!(x.iter().zip(&y).all(close), "{name}: {x:?}, not {y:?}");
            }
            _ => assert_eq!(a, e, "{name}"),
        }
    }
}

/// Runs twice, the second time on a compiled island, and compares with the CPU.
fn check(runner: &Runner, b: &ModelBuilder, inputs: &[(&str, Value)]) {
    let expected = with(b, RunnerOptions::default()).run(inputs).unwrap();
    for _ in 0..2 {
        assert_close(&runner.run(inputs).unwrap(), &expected);
    }
}

/// `G` for a node on the GPU, `C` for one on the CPU and `-` for one nowhere.
fn places(runner: &Runner) -> String {
    let letter = |place| match place {
        Place::Gpu => 'G',
        Place::Cpu => 'C',
        _ => '-',
    };
    runner.report().iter().map(|n| letter(n.place)).collect()
}

/// Checks the numbers and the places.
fn expect(b: &ModelBuilder, inputs: &[(&str, Value)], wanted: &str) {
    for device in devices() {
        let runner = on(b, &device);
        check(&runner, b, inputs);
        assert_eq!(places(&runner), wanted, "{:?}", runner.report());
        for node in runner.report() {
            assert_eq!(node.why.is_empty(), node.place != Place::Cpu, "{node:?}");
        }
    }
}

/// A model of operator set 13 of `x`, floats of any one dimension, and these outputs of any type.
fn model(outputs: &[&str]) -> ModelBuilder {
    let mut b = ModelBuilder::new(13);
    b.input_of("x", FLOAT, None);
    for name in outputs {
        b.output_of(name, 0, None);
    }
    b
}

#[test]
fn from_the_gpu_to_the_cpu_and_back() {
    let mut b = model(&["y"]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Cast", &["a"], &["b"], &to(INT32));
    b.node("Cast", &["b"], &["c"], &to(FLOAT));
    b.node("Sigmoid", &["c"], &["y"], &[]);
    expect(&b, &[("x", list(&[-1.5f32, 0.5, 1.5, 2.5]))], "GCGG");
}

#[test]
fn the_same_shapes_are_compiled_once() {
    let mut b = model(&["y"]);
    b.node("Relu", &["x"], &["y"], &[]);
    for device in devices() {
        let runner = on(&b, &device);
        assert_eq!(runner.compiled(), 0);
        for (length, compiled) in [(3, 1), (3, 1), (4, 2), (3, 2), (4, 2)] {
            check(&runner, &b, &[("x", list(&vec![2.0f32; length]))]);
            assert_eq!(runner.compiled(), compiled);
        }
    }
}

#[test]
fn shapes_that_always_change_stay_on_the_cpu() {
    let mut b = model(&["y"]);
    b.node("Relu", &["x"], &["y"], &[]);
    for device in devices() {
        let runner = on(&b, &device);
        for length in 1..=10 {
            let x = [("x", list(&vec![2.0f32; length]))];
            assert_eq!(runner.run(&x).unwrap()[0].1, x[0].1);
        }
        assert_eq!(places(&runner), "C");
        assert!(runner.report()[0].why.contains("shapes change"));
        assert_eq!(runner.compiled(), 8);
        // The last four that were compiled are still used, and give no more tries to others.
        for (length, wanted) in [(8, "G"), (5, "G"), (4, "C"), (7, "G"), (11, "C"), (6, "G")] {
            check(&runner, &b, &[("x", list(&vec![2.0f32; length]))]);
            assert_eq!(places(&runner), wanted, "{length}");
        }
        assert_eq!(runner.compiled(), 8);
    }
}

#[test]
fn integers_of_64_bits() {
    let mut b = ModelBuilder::new(13);
    b.input_of("x", INT64, None).output_of("y", INT64, None);
    b.node("Transpose", &["x"], &["y"], &[]);
    let of = |last: i64| [("x", array(&[2, 2], &[1i64, -2, 3, last]))];
    expect(&b, &of(1 << 31), "C");
    expect(&b, &of(-(1 << 31) - 1), "C");
    expect(&b, &of((1 << 31) - 1), "G");
    expect(&b, &of(-(1 << 31)), "G");
}

/// Large integers keep the node that reads them on the CPU, not those before it.
#[test]
fn large_integers_only_stop_who_reads_them() {
    let mut b = model(&["y", "z"]);
    b.input_of("n", INT64, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Transpose", &["n"], &["z"], &[]);
    let n = array(&[1, 2], &[1i64 << 40, 2]);
    expect(&b, &[("x", list(&[-1.0f32, 1.0])), ("n", n)], "GC");
}

/// Of the file, or made by a node that is known when the island is compiled.
#[test]
fn large_constants_are_not_cut() {
    for (large, wanted) in [(1i64 << 40, "C"), (1 << 30, "G")] {
        let mut b = ModelBuilder::new(13);
        b.input_of("n", INT64, None).output_of("y", INT64, None);
        b.ints("c", &[1], &[large]);
        b.node("Concat", &["n", "c"], &["y"], &[Attr::Int("axis", 0)]);
        expect(&b, &[("n", list(&[1i64, 2]))], wanted);
    }
    let mut b = ModelBuilder::new(13);
    b.input_of("n", INT64, None).output_of("y", INT64, None);
    b.ints("c", &[1], &[1 << 40]);
    b.node("Mul", &["c", "c"], &["zero"], &[]);
    b.node("Add", &["zero", "c"], &["large"], &[]);
    b.node("Concat", &["n", "large"], &["y"], &[Attr::Int("axis", 0)]);
    expect(&b, &[("n", list(&[1i64, 2]))], "CCC");
}

#[test]
fn an_input_read_for_its_shape_may_be_of_any_type() {
    let mut b = model(&["y", "s"]);
    b.input_of("d", DOUBLE, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Shape", &["d"], &["s"], &[]);
    let d = array(&[2, 3], &[0.5f64; 6]);
    expect(&b, &[("x", list(&[-1.0f32, 1.0])), ("d", d)], "GG");
}

#[test]
fn a_value_read_for_its_shape_and_then_as_data() {
    let mut b = model(&["s", "y"]);
    b.node("Shape", &["x"], &["s"], &[]);
    b.node("Relu", &["x"], &["y"], &[]);
    expect(&b, &[("x", list(&[-1.0f32, 1.0]))], "GG");
}

#[test]
fn a_shape_of_a_value_on_the_gpu_counts_as_there() {
    let mut b = model(&["a", "c", "s"]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Cast", &["x"], &["c"], &to(INT32));
    b.node("Shape", &["a"], &["s"], &[]);
    expect(&b, &[("x", list(&[-1.0f32, 1.0]))], "GCG");
}

#[test]
fn a_value_that_is_data_and_a_shape() {
    // In two nodes, in this order and in the other, and in one node.
    let n = [("x", list(&[1.0f32, 2.0])), ("n", list(&[3i64, 2]))];
    let mut b = model(&["y", "z"]);
    b.input_of("n", INT64, None);
    b.node("Concat", &["n", "n"], &["y"], &[Attr::Int("axis", 0)]);
    b.node("Expand", &["x", "n"], &["z"], &[]);
    expect(&b, &n, "GG");
    let mut b = model(&["y", "z"]);
    b.input_of("n", INT64, None);
    b.node("Expand", &["x", "n"], &["z"], &[]);
    b.node("Concat", &["n", "n"], &["y"], &[Attr::Int("axis", 0)]);
    expect(&b, &n, "GG");
    let mut b = model(&["y"]);
    b.input_of("n", INT64, None);
    b.node("Expand", &["n", "n"], &["y"], &[]);
    expect(&b, &n, "C");
}

#[test]
fn outputs_that_are_inputs_or_one_another() {
    let mut b = model(&["x", "a", "a", "same", "flat"]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Identity", &["a"], &["same"], &[]);
    b.node("Flatten", &["x"], &["flat"], &[]);
    let x = array(&[2, 2], &[-1.0f32, 1.0, 2.0, -3.0]);
    expect(&b, &[("x", x)], "GGG");
}

#[test]
fn a_tensor_with_no_elements() {
    let mut b = model(&["y"]);
    b.node("Relu", &["x"], &["y"], &[]);
    expect(&b, &[("x", array::<f32>(&[0, 3], &[]))], "C");
}

#[test]
fn islands_in_the_branches_of_an_if() {
    let branch = |op, name| {
        let mut b = ModelBuilder::new(13);
        b.output(name, &[-1]);
        b.node(op, &["a", "x"], &[name], &[]);
        b
    };
    let (then, other) = (branch("Mul", "m"), branch("Sub", "s"));
    let graphs = [
        Attr::Graph("then_branch", &then),
        Attr::Graph("else_branch", &other),
    ];
    let mut b = model(&["y"]);
    b.input_of("yes", BOOL, None);
    b.node("Exp", &["x"], &["a"], &[]);
    b.node("If", &["yes"], &["b"], &graphs);
    b.node("Relu", &["b"], &["y"], &[]);
    for (yes, wanted) in [(true, "GCGG-"), (false, "GCG-G")] {
        let x = list(&[-1.0f32, 1.0, 2.0]);
        expect(&b, &[("x", x), ("yes", array(&[], &[yes]))], wanted);
    }
}

/// What an If gives is another value in the next run, though a constant of each branch.
#[test]
fn constants_of_two_branches() {
    // A Constant, an initializer, and an initializer of the graph around it.
    for form in ["Constant", "initializer", "outer"] {
        for (op, length) in [("Add", 2), ("Add", 1), ("Gemm", 2)] {
            let shape = match op {
                "Gemm" => vec![2, length],
                _ => vec![length],
            };
            let mut b = model(&["y", "after"]);
            let branch = |b: &mut ModelBuilder, name: &str, value: f32, shape: &[i64]| {
                let elements = vec![value; shape.iter().product::<i64>() as usize];
                let bytes: Vec<u8> = elements.iter().flat_map(|v| v.to_le_bytes()).collect();
                let mut inner = ModelBuilder::new(13);
                inner.output(name, &[-1]);
                match form {
                    "Constant" => drop(inner.constant(name, shape, FLOAT, &bytes)),
                    "initializer" => drop(inner.floats(name, shape, &elements)),
                    _ => drop(b.floats(name, shape, &elements)),
                }
                inner
            };
            let then = branch(&mut b, "t", 1.0, if op == "Gemm" { &[2, 2] } else { &[2] });
            let other = branch(&mut b, "e", 5.0, &shape);
            let graphs = [
                Attr::Graph("then_branch", &then),
                Attr::Graph("else_branch", &other),
            ];
            b.input_of("yes", BOOL, None);
            b.node("If", &["yes"], &["c"], &graphs);
            b.node(op, &["x", "c"], &["y"], &[]);
            b.node("Relu", &["y"], &["after"], &[]);
            let cpu = with(&b, RunnerOptions::default());
            for device in devices() {
                let runner = on(&b, &device);
                for yes in [true, false, true, false, false, true] {
                    let x = array(&[1, 2], &[10.0f32, 20.0]);
                    let given = [("x", x), ("yes", array(&[], &[yes]))];
                    assert_close(&runner.run(&given).unwrap(), &cpu.run(&given).unwrap());
                }
            }
        }
    }
}

/// Old files list the initializers among the inputs: a caller cannot give another value.
#[test]
fn an_initializer_is_no_input() {
    let mut b = model(&["y"]);
    b.input_of("w", FLOAT, None).floats("w", &[1], &[3.0]);
    b.node("Add", &["x", "w"], &["y"], &[]);
    expect(&b, &[("x", list(&[1.0f32]))], "G");
    for device in devices() {
        let given = [("x", list(&[1.0f32])), ("w", list(&[4.0f32]))];
        assert!(on(&b, &device).run(&given).is_err());
    }
}

/// The node after an island has other shapes in each run: the island does not read them.
#[test]
fn an_island_is_found_by_what_it_reads() {
    let mut b = model(&["y", "z"]);
    b.input_of("b", FLOAT, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Hardmax", &["b"], &["z"], &[]);
    for device in devices() {
        let runner = on(&b, &device);
        for length in 1..=12 {
            let given = [
                ("x", list(&[-1.0f32, 1.0])),
                ("b", list(&vec![2.0f32; length])),
            ];
            check(&runner, &b, &given);
            assert_eq!(places(&runner), "GC", "{:?}", runner.report());
        }
        assert_eq!(runner.compiled(), 1);
    }
}

/// A Relu of 150,000 elements is too little work alone: it goes to the GPU with the node after it,
/// which one of the runs has a value for that keeps it on the CPU. `second` may add more nodes.
fn a_run_apart(second: &dyn Fn(&mut ModelBuilder), good: Value, bad: Value) {
    const LENGTH: usize = 150_000;
    let mut b = model(&["y", "z"]);
    b.input_of("v", 0, None);
    b.node("Relu", &["x"], &["y"], &[]);
    second(&mut b);
    let x = list(&vec![1.5f32; LENGTH]);
    let cpu = with(&b, RunnerOptions::default());
    for device in devices() {
        for order in [[true, false, true, true], [false, true, false, true]] {
            let runner = with(&b, RunnerOptions::default().device(&device));
            for is_good in order {
                let v = if is_good { &good } else { &bad };
                let given = [("x", x.clone()), ("v", v.clone())];
                assert_close(&runner.run(&given).unwrap(), &cpu.run(&given).unwrap());
                let wanted = if is_good { "G" } else { "C" };
                let wanted = wanted.repeat(runner.report().len());
                assert_eq!(places(&runner), wanted, "{:?}", runner.report());
            }
        }
    }
}

#[test]
fn large_integers_of_one_run() {
    let transpose = |b: &mut ModelBuilder| {
        b.node("Transpose", &["v"], &["z"], &[]);
    };
    let mut numbers = vec![7i64; 150_000];
    let good = array(&[300, 500], &numbers);
    numbers[5] = 1 << 40;
    a_run_apart(&transpose, good, array(&[300, 500], &numbers));
}

#[test]
fn an_empty_tensor_of_one_run() {
    let exp = |b: &mut ModelBuilder| {
        b.node("Relu", &["v"], &["z"], &[]);
    };
    a_run_apart(&exp, list(&vec![2.0f32; 150_000]), list::<f32>(&[]));
}

/// The end of a Slice, which the GPU has made in a run of small numbers: the Slice is not of an
/// island then. With a large one it was made on the CPU, and is built in.
#[test]
fn a_bound_that_is_on_the_gpu_in_one_run() {
    const LARGE: i64 = 1 << 40;
    let mut b = model(&["y", "z", "i"]);
    b.input_of("large", FLOAT, None).input_of("n", INT64, None);
    b.ints("one", &[1], &[1]);
    b.node("Relu", &["large"], &["l"], &[]);
    b.node("Transpose", &["n"], &["end"], &[]);
    b.node("Cast", &["l"], &["i"], &to(INT32));
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Slice", &["x", "one", "end"], &["z"], &[]);
    let large = list(&vec![1.0f32; 300_000]);
    let x = list(&vec![1.5f32; 150_000]);
    let cpu = with(&b, RunnerOptions::default());
    for device in devices() {
        for order in [
            [140_000, LARGE, 140_000, LARGE],
            [LARGE, 140_000, LARGE, 140_000],
        ] {
            let runner = with(&b, RunnerOptions::default().device(&device));
            for end in order {
                let n = list(&[end]);
                let given = [("large", large.clone()), ("x", x.clone()), ("n", n)];
                assert_close(&runner.run(&given).unwrap(), &cpu.run(&given).unwrap());
                let wanted = if end == LARGE { "GCCGG" } else { "GGCCC" };
                assert_eq!(places(&runner), wanted, "{:?}", runner.report());
            }
        }
    }
}

/// A session copies the weights for each node, and has a limit for all of them together: a node
/// over it is the first of the next island.
#[test]
fn many_nodes_of_one_weight() {
    let mut b = model(&["y"]);
    b.floats("w", &[1024, 1024], &vec![1.0 / 1024.0; 1024 * 1024]);
    let names: Vec<String> = (0..20).map(|i| format!("v{i}")).collect();
    let mut last = "x";
    for name in &names {
        b.node("Gemm", &[last, "w"], &[name], &[]);
        last = name;
    }
    b.node("Relu", &[last], &["y"], &[]);
    let x = array(&[1, 1024], &vec![1.0f32; 1024]);
    expect(&b, &[("x", x)], &"G".repeat(21));
}

#[test]
fn an_average_that_counts_pads_past_the_end() {
    for (ceil, include, wanted) in [(1, 1, "C"), (1, 0, "G"), (0, 1, "G")] {
        let mut b = model(&["y"]);
        let attrs = [
            Attr::Ints("kernel_shape", &[3, 3]),
            Attr::Ints("strides", &[2, 2]),
            Attr::Ints("pads", &[1, 1, 1, 1]),
            Attr::Int("ceil_mode", ceil),
            Attr::Int("count_include_pad", include),
        ];
        b.node("AveragePool", &["x"], &["y"], &attrs);
        let x: Vec<f32> = (0..16).map(|v| v as f32).collect();
        expect(&b, &[("x", array(&[1, 1, 4, 4], &x))], wanted);
    }
}

#[test]
fn threads_share_a_runner() {
    let mut b = model(&["y", "z"]);
    b.node("Exp", &["x"], &["a"], &[]);
    b.node("Cast", &["a"], &["z"], &to(INT32));
    b.node("Add", &["a", "x"], &["y"], &[]);
    for device in devices() {
        let runner = on(&b, &device);
        let cpu = with(&b, RunnerOptions::default());
        std::thread::scope(|scope| {
            for thread in 0..4 {
                let (runner, cpu) = (&runner, &cpu);
                scope.spawn(move || {
                    for run in 0..20 {
                        let x = [("x", list(&[thread as f32 / 4.0, run as f32 / 8.0]))];
                        assert_close(&runner.run(&x).unwrap(), &cpu.run(&x).unwrap());
                    }
                });
            }
        });
        assert_eq!(places(&runner), "GCG");
    }
}

/// A sum of two inputs: on the CPU it asks for 16000 bytes. An island has buffers of 4000 for
/// each of them, two more to write those through, one for the output and one to read it through,
/// and the output counts too.
fn a_sum() -> ModelBuilder {
    let mut b = model(&["y"]);
    b.input_of("z", FLOAT, None);
    b.node("Add", &["x", "z"], &["y"], &[]);
    b
}

fn thousands() -> [(&'static str, Value); 2] {
    [("x", list(&[1.0f32; 1000])), ("z", list(&[2.0f32; 1000]))]
}

#[test]
fn an_island_that_does_not_fit_runs_on_the_cpu() {
    let b = a_sum();
    for device in devices() {
        for (memory, wanted, compiled) in [(16_000, "C", 0), (27_999, "C", 0), (28_000, "G", 1)] {
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let runner = with(&b, options.memory(memory));
            check(&runner, &b, &thousands());
            assert_eq!(places(&runner), wanted, "{memory}");
            assert_eq!(runner.compiled(), compiled);
            let why = &runner.report()[0].why;
            assert_eq!(why.contains("memory"), wanted == "C", "{why}");
        }
    }
}

#[test]
fn a_compiled_island_asks_for_its_memory_in_every_run() {
    // `n` doubles are made on the CPU and live to the end.
    let mut b = model(&["zeros", "y"]);
    b.input_of("z", FLOAT, None).input_of("n", INT64, None);
    let zero = Attr::Tensor("value", &[1], DOUBLE, &[0; 8]);
    b.node("ConstantOfShape", &["n"], &["zeros"], &[zero]);
    b.node("Add", &["x", "z"], &["y"], &[]);
    let [x, z] = thousands();
    let of = |n: i64| [x.clone(), z.clone(), ("n", list(&[n]))];
    for device in devices() {
        for order in [[1, 1000], [1000, 1]] {
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let runner = with(&b, options.memory(30_000));
            for n in order.into_iter().chain(order) {
                check(&runner, &b, &of(n));
                let wanted = if n == 1 { "CG" } else { "CC" };
                assert_eq!(places(&runner), wanted, "{:?}", runner.report());
            }
            assert_eq!(runner.compiled(), 1);
        }
    }
}

/// The buffers of an island live to the end of the run.
#[test]
fn islands_of_one_run_share_its_memory() {
    let mut b = model(&["c", "d", "y"]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Cast", &["a"], &["c"], &to(INT32));
    b.node("Exp", &["x"], &["y"], &[]);
    b.node("Cast", &["y"], &["d"], &to(INT32));
    let x = [("x", list(&[1.0f32; 1000]))];
    for device in devices() {
        // The first island has 16000 in use when the second one asks for as much, and 4000 more
        // for its output, next to the 4000 of `c`.
        for (memory, wanted) in [(39_999, "GCCC"), (40_000, "GCGC")] {
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let runner = with(&b, options.memory(memory));
            check(&runner, &b, &x);
            assert_eq!(places(&runner), wanted, "{:?}", runner.report());
        }
    }
}

/// All outputs of an island are made at once: more than the CPU ever has at one time.
#[test]
fn an_output_of_64_bits_counts_whole() {
    let mut b = ModelBuilder::new(13);
    b.input_of("x", INT64, None).output_of("y", INT64, None);
    b.node("Transpose", &["x"], &["y"], &[]);
    let x = [("x", array(&[10, 100], &[7i64; 1000]))];
    for device in devices() {
        for (memory, wanted) in [(23_999, "C"), (24_000, "G")] {
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let runner = with(&b, options.memory(memory));
            check(&runner, &b, &x);
            assert_eq!(places(&runner), wanted, "{memory}");
        }
    }
}

#[test]
fn little_work_stays_on_the_cpu() {
    let mut b = model(&["y"]);
    b.node("Relu", &["x"], &["y"], &[]);
    for device in devices() {
        let runner = with(&b, RunnerOptions::default().device(&device));
        check(&runner, &b, &[("x", list(&[-1.0f32; 16]))]);
        assert_eq!(places(&runner), "C");
        let why = &runner.report()[0].why;
        assert!(why.contains("too little work"), "{why}");
    }
}

#[test]
fn a_constant_made_in_an_island_can_be_weights_after_it() {
    let mut b = model(&["y"]);
    let weights: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    b.node("Relu", &["x"], &["a"], &[]);
    b.constant("w", &[2, 2], FLOAT, &weights);
    b.node("Cast", &["a"], &["i"], &to(INT32));
    b.node("Cast", &["i"], &["f"], &to(FLOAT));
    b.node("Gemm", &["f", "w"], &["y"], &[]);
    expect(&b, &[("x", array(&[1, 2], &[1.5f32, 2.5]))], "GGCGG");
}

#[test]
fn a_constant_of_two_values_is_an_error() {
    let mut b = model(&["y", "c"]);
    b.node("Relu", &["x"], &["y"], &[]);
    let two = [
        Attr::Float("value_float", 1.0),
        Attr::Ints("value_ints", &[1, 2]),
    ];
    b.node("Constant", &[], &["c"], &two);
    let x = [("x", list(&[1.0f32]))];
    assert!(with(&b, RunnerOptions::default()).run(&x).is_err());
    for device in devices() {
        assert!(on(&b, &device).run(&x).is_err());
    }
}

/// What a session computes when it is compiled is exactly what the CPU computes. `nodes` add
/// `out`, next to a node for the GPU.
fn check_known(nodes: &dyn Fn(&mut ModelBuilder), wanted: &str) {
    let mut b = model(&["y", "out"]);
    b.node("Exp", &["x"], &["y"], &[]);
    nodes(&mut b);
    let x = [("x", array(&[1, 3], &[1.0f32, 2.0, 3.0]))];
    let cpu = with(&b, RunnerOptions::default()).run(&x).unwrap();
    for device in devices() {
        let runner = on(&b, &device);
        for _ in 0..2 {
            assert_eq!(runner.run(&x).unwrap()[1], cpu[1]);
        }
        assert_eq!(places(&runner), wanted, "{:?}", runner.report());
    }
}

#[test]
fn known_integers_wrap_as_on_the_cpu() {
    // 3 * 2^30 is over an int32: divided again it is not 3. The GPU can multiply them.
    let int32 = |b: &mut ModelBuilder| {
        b.raw("big", &[1], INT32, &(1i32 << 30).to_le_bytes());
        b.node("Shape", &["x"], &["s"], &[]);
        b.node("Cast", &["s"], &["i"], &to(INT32));
        b.node("Mul", &["i", "big"], &["m"], &[]);
        b.node("Div", &["m", "big"], &["out"], &[]);
    };
    check_known(&int32, "GGGGC");
    // Within int64 nothing wraps, and none of it is for a buffer.
    let int64 = |b: &mut ModelBuilder| {
        b.ints("big", &[1], &[1 << 40]);
        b.node("Shape", &["x"], &["s"], &[]);
        b.node("Mul", &["s", "big"], &["m"], &[]);
        b.node("Div", &["m", "big"], &["d"], &[]);
        b.node("Add", &["m", "d"], &["out"], &[]);
    };
    check_known(&int64, "GGGGG");
    // Towards zero, for both.
    let halves = |b: &mut ModelBuilder| {
        b.ints("odd", &[1], &[-7]).ints("two", &[1], &[2]);
        b.node("Div", &["odd", "two"], &["out"], &[]);
    };
    check_known(&halves, "GG");
}

#[test]
fn known_floats_are_the_same_to_the_last_bit() {
    // A zero with the sign of the divisor, on the CPU.
    let modulo = |b: &mut ModelBuilder| {
        b.floats("a", &[1], &[-6.0]).floats("b", &[1], &[3.0]);
        b.node("Mod", &["a", "b"], &["out"], &[]);
    };
    check_known(&modulo, "GC");
    let largest = |b: &mut ModelBuilder| {
        b.floats("a", &[1], &[f32::NAN]).floats("b", &[1], &[3.0]);
        b.node("Max", &["a", "b"], &["out"], &[]);
    };
    check_known(&largest, "GC");
    let range = |b: &mut ModelBuilder| {
        b.floats("a", &[], &[0.1]).floats("b", &[], &[9.0]);
        b.floats("c", &[], &[0.1]);
        b.node("Range", &["a", "b", "c"], &["out"], &[]);
    };
    check_known(&range, "GC");
    let sum = |b: &mut ModelBuilder| {
        b.floats("a", &[1], &[0.1]).floats("b", &[1], &[0.7]);
        b.node("Add", &["a", "b"], &["c"], &[]);
        b.node("Cast", &["c"], &["out"], &to(INT64));
    };
    check_known(&sum, "GGG");
}

#[test]
fn a_known_root_is_the_same_to_the_last_bit() {
    let numbers = [
        0.0f32,
        -0.0,
        1e-45,
        1e-38,
        0.1,
        2.0,
        3.0,
        1e-5,
        f32::MAX,
        f32::INFINITY,
    ];
    let root = |b: &mut ModelBuilder| {
        b.floats("a", &[10], &numbers);
        b.node("Sqrt", &["a"], &["out"], &[]);
    };
    check_known(&root, "GG");
    // Of a value cast to its own type, a NaN with its bits.
    let same = |b: &mut ModelBuilder| {
        b.floats("a", &[2], &[f32::from_bits(0x7fc0_1234), -0.0]);
        b.node("CastLike", &["a", "x"], &["out"], &[]);
    };
    check_known(&same, "GG");
}

/// The condition of a Where is given to its kernel as floats, under the same name.
#[test]
fn a_known_condition_stays_boolean() {
    let mut b = model(&["y", "yes"]);
    b.floats("one", &[2], &[1.0, 2.0]);
    b.floats("other", &[2], &[1.0, 3.0]);
    b.node("Equal", &["one", "other"], &["yes"], &[]);
    b.node("Where", &["yes", "x", "one"], &["y"], &[]);
    expect(&b, &[("x", list(&[7.0f32, 8.0]))], "GG");
}

/// A mask of values from the CPU, another one each run: it is a buffer, nothing compiles again.
#[test]
fn a_mask_that_changes_compiles_once() {
    let mut b = model(&["y"]);
    b.input_of("n", INT64, None).input_of("m", INT64, None);
    b.floats("low", &[], &[f32::NEG_INFINITY]);
    b.floats("w", &[64, 64], &[0.01; 64 * 64]);
    b.node("Less", &["n", "m"], &["mask"], &[]);
    b.node("MatMul", &["x", "w"], &["a"], &[]);
    b.node("Where", &["mask", "a", "low"], &["b"], &[]);
    b.node("Softmax", &["b"], &["c"], &[]);
    b.node("MatMul", &["c", "w"], &["y"], &[]);
    let x = array(
        &[64, 64],
        &(0..4096).map(|i| (i % 17) as f32).collect::<Vec<_>>(),
    );
    let n = list(&(0..64i64).collect::<Vec<_>>());
    let cpu = with(&b, RunnerOptions::default());
    for device in devices() {
        let runner = on(&b, &device);
        for m in 1..=12i64 {
            let inputs = [("x", x.clone()), ("n", n.clone()), ("m", list(&[m]))];
            let (found, wanted) = (runner.run(&inputs).unwrap(), cpu.run(&inputs).unwrap());
            assert_close(&found, &wanted);
            assert_eq!(places(&runner), "GGGGG", "run {m}");
        }
        assert_eq!(runner.compiled(), 1);
    }
}

/// `Equal(x, x)` is the usual test for NaN, which a shader's compiler may fold to true.
#[test]
fn a_test_for_nan_stays_on_the_cpu() {
    let mut b = model(&["y"]);
    b.floats("zero", &[], &[0.0]);
    b.node("Neg", &["x"], &["a"], &[]);
    b.node("Equal", &["a", "a"], &["m"], &[]);
    b.node("Where", &["m", "a", "zero"], &["y"], &[]);
    // Longer than an Equal that is built in.
    let mut x: Vec<f32> = (0..40).map(|i| i as f32).collect();
    x[7] = f32::NAN;
    expect(&b, &[("x", list(&x))], "GCG");
}

/// A value of the file may be named as the parts of a Sum of three are.
#[test]
fn a_name_of_the_file_is_that_of_a_part() {
    let mut b = model(&["s", "n"]);
    b.node("Relu", &["x"], &["a"], &[]);
    b.node("Sum", &["a", "a", "a"], &["s"], &[]);
    // A constant of the session that the CPU reads, which is looked up by its name.
    b.node("Shape", &["a"], &["Sum_s (a part)"], &[]);
    b.node("Size", &["Sum_s (a part)"], &["n"], &[]);
    let x: Vec<f32> = (-20..20).map(|i| i as f32).collect();
    for device in devices() {
        let runner = on(&b, &device);
        check(&runner, &b, &[("x", list(&x))]);
        assert_eq!(places(&runner), "GGGC", "{:?}", runner.report());
        // Taken for the part, the constant is none and the nodes are cut in two.
        assert_eq!(runner.compiled(), 1);
    }
}

/// No file says that its booleans are a mask: a session has no buffer for them.
#[test]
fn a_session_takes_no_input_of_booleans() {
    let mut b = model(&["y"]);
    b.input_of("mask", BOOL, None);
    b.node("Where", &["mask", "x", "x"], &["y"], &[]);
    let file = Model::load(&b.build()).unwrap();
    for device in devices() {
        let Err(Error::Unsupported(why)) = Session::new(&device, &file, Options::default()) else {
            panic!("not refused");
        };
        assert_eq!(
            why,
            "ONNX input \"mask\": element type bool (inputs of float, int32 and int64 are supported)"
        );
    }
}

/// What else takes booleans reads the mask on the GPU too, and gives booleans.
#[test]
fn a_mask_is_read_by_all_that_takes_booleans() {
    let mask = ("mask", list(&[true, false, true]));
    let given = [
        ("x", list(&[1.0f32, 2.0, 3.0])),
        mask,
        ("other", list(&[false, false, true])),
    ];
    let reads: [(&str, &[&str], &[Attr]); 11] = [
        ("Where", &["other", "mask", "other"], &[]),
        ("Where", &["other", "other", "mask"], &[]),
        ("Where", &["mask", "mask", "other"], &[]),
        ("Cast", &["mask"], &to(FLOAT)),
        ("Cast", &["mask"], &to(INT64)),
        ("Cast", &["x"], &to(BOOL)),
        ("Identity", &["mask"], &[]),
        ("Not", &["mask"], &[]),
        ("And", &["mask", "other"], &[]),
        ("Or", &["other", "mask"], &[]),
        ("Xor", &["mask", "other"], &[]),
    ];
    for (op, inputs, attributes) in reads {
        for first in [true, false] {
            let mut b = model(&["y", "z"]);
            b.input_of("mask", BOOL, None).input_of("other", BOOL, None);
            b.floats("low", &[], &[-9.0]);
            if first {
                b.node("Where", &["mask", "x", "low"], &["y"], &[]);
            }
            b.node(op, inputs, &["z"], attributes);
            if !first {
                b.node("Where", &["mask", "x", "low"], &["y"], &[]);
            }
            expect(&b, &given, "GG");
        }
    }
}

/// The shape of a mask, before and after it is a condition. An EyeLike of one makes booleans, in a
/// session too, which are the condition of a Where next to it.
#[test]
fn a_mask_read_for_its_shape() {
    let mut b = model(&["s", "y", "t", "e", "z"]);
    b.input_of("mask", BOOL, None);
    b.node("Shape", &["mask"], &["s"], &[]);
    b.node("Where", &["mask", "x", "x"], &["y"], &[]);
    b.node("Shape", &["mask"], &["t"], &[]);
    b.node("EyeLike", &["mask"], &["e"], &[]);
    b.node("Where", &["e", "x", "y"], &["z"], &[]);
    let x = array(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0]);
    let mask = array(&[2, 2], &[true, false, false, true]);
    expect(&b, &[("x", x), ("mask", mask)], "GGGGG");
}

/// The second island copies the mask from the first one.
#[test]
fn a_mask_of_two_islands() {
    let mut b = model(&["i", "z"]);
    b.input_of("mask", BOOL, None);
    b.floats("low", &[], &[-9.0]);
    b.node("Where", &["mask", "x", "low"], &["a"], &[]);
    b.node("Cast", &["a"], &["i"], &to(INT32));
    b.node("Cast", &["i"], &["f"], &to(FLOAT));
    b.node("Where", &["mask", "low", "f"], &["z"], &[]);
    let given = [
        ("x", list(&[1.0f32, 2.0, 3.0])),
        ("mask", list(&[true, false, true])),
    ];
    expect(&b, &given, "GCGG");
}

#[test]
fn conditions_that_broadcast() {
    let numbers = |shape: &[usize], from: f32| {
        let count = shape.iter().product::<usize>();
        let data: Vec<f32> = (0..count).map(|i| from + i as f32).collect();
        array(shape, &data)
    };
    let mask = |shape: &[usize]| {
        let count = shape.iter().product::<usize>();
        array(shape, &(0..count).map(|i| i % 3 == 0).collect::<Vec<_>>())
    };
    for (condition, x, z, wanted) in [
        (&[2, 1, 4][..], &[2, 3, 4][..], &[2, 3, 4][..], "G"),
        (&[3, 1], &[2, 3, 4], &[4], "G"),
        // The condition gives the output its shape.
        (&[2, 3, 4], &[4], &[], "G"),
        (&[5, 1, 1], &[3, 1], &[1, 4], "G"),
        // One element, with and without dimensions.
        (&[], &[2, 3], &[3], "G"),
        (&[1], &[2, 3], &[3], "G"),
        (&[1, 1, 1], &[3], &[], "G"),
        (&[], &[], &[], "G"),
        // None.
        (&[0], &[1], &[], "C"),
        (&[2, 0], &[2, 1], &[1], "C"),
        // More than are built in.
        (&[50, 60], &[60], &[50, 1], "G"),
    ] {
        let mut b = model(&["y"]);
        b.input_of("z", FLOAT, None).input_of("mask", BOOL, None);
        b.node("Where", &["mask", "x", "z"], &["y"], &[]);
        let given = [
            ("x", numbers(x, 1.0)),
            ("z", numbers(z, -5000.0)),
            ("mask", mask(condition)),
        ];
        expect(&b, &given, wanted);
    }
    // Both values of a single element, and integers to choose from.
    for yes in [true, false] {
        let mut b = ModelBuilder::new(13);
        b.input_of("n", INT64, None).input_of("mask", BOOL, None);
        b.output_of("y", INT64, None);
        b.ints("other", &[1], &[-7]);
        b.node("Where", &["mask", "n", "other"], &["y"], &[]);
        let given = [("n", list(&[1i64, 2])), ("mask", array(&[], &[yes]))];
        expect(&b, &given, "G");
    }
}

/// Four buffers of 4000 bytes, the mask's too, those the three inputs are written through, one to
/// read the output, and the output.
#[test]
fn a_mask_takes_four_bytes_for_each_element() {
    let mut b = model(&["y"]);
    b.input_of("z", FLOAT, None).input_of("mask", BOOL, None);
    b.node("Where", &["mask", "x", "z"], &["y"], &[]);
    let [x, z] = thousands();
    let given = [x, z, ("mask", list(&[true; 1000]))];
    for device in devices() {
        for (memory, wanted) in [(35_999, "C"), (36_000, "G")] {
            let options = RunnerOptions::default().device(&device).gpu_work(0);
            let runner = with(&b, options.memory(memory));
            check(&runner, &b, &given);
            assert_eq!(places(&runner), wanted, "{:?}", runner.report());
        }
    }
}

/// The Expand is on the GPU only if its shape, which the condition of the file chooses, is known
/// when the island is compiled.
#[test]
fn a_constant_condition_is_folded() {
    let mut b = model(&["y"]);
    b.bools("mask", &[2], &[true, false]);
    b.ints("a", &[2], &[3, 9]).ints("b", &[2], &[9, 2]);
    b.node("Where", &["mask", "a", "b"], &["shape"], &[]);
    b.node("Expand", &["x", "shape"], &["wide"], &[]);
    b.node("Relu", &["wide"], &["y"], &[]);
    expect(&b, &[("x", list(&[-1.0f32, 1.0]))], "GGG");
}

#[test]
fn an_exponent_that_no_float_holds() {
    for (exponent, wanted) in [((1i64 << 24) + 1, "C"), (3, "G")] {
        let mut b = model(&["y"]);
        b.ints("e", &[2], &[exponent; 2]);
        b.node("Pow", &["x", "e"], &["y"], &[]);
        expect(&b, &[("x", list(&[-1.0f32, 1.0]))], wanted);
    }
}

#[test]
fn a_resize_takes_the_elements_the_cpu_takes() {
    let third = 1.0f32 / 3.0;
    let floor = ("floor", "asymmetric");
    let usual = ("round_prefer_floor", "half_pixel");
    for (size, scale, (nearest, coordinates), wanted) in [
        (12, third, floor, "C"),
        (12, 2.0, floor, "G"),
        (12, 2.0, usual, "G"),
        (6, 1.3, usual, "C"),
    ] {
        let mut b = model(&["y"]);
        b.floats("scales", &[4], &[1.0, 1.0, scale, 1.0]);
        let attrs = [
            Attr::Str("nearest_mode", nearest),
            Attr::Str("coordinate_transformation_mode", coordinates),
        ];
        b.node("Resize", &["x", "", "scales"], &["y"], &attrs);
        let x: Vec<f32> = (0..size).map(|v| v as f32).collect();
        expect(&b, &[("x", array(&[1, 1, size, 1], &x))], wanted);
    }
    // By sizes, of two axes: 14 to 2 is a scale that no float holds.
    for (rows, wanted) in [(2i64, "C"), (7, "G")] {
        let mut b = ModelBuilder::new(18);
        b.input_of("x", FLOAT, None).output_of("y", 0, None);
        b.ints("sizes", &[2], &[4, rows]);
        let attrs = [
            Attr::Str("nearest_mode", "floor"),
            Attr::Str("coordinate_transformation_mode", "asymmetric"),
            Attr::Ints("axes", &[-1, 2]),
        ];
        b.node("Resize", &["x", "", "", "sizes"], &["y"], &attrs);
        let x: Vec<f32> = (0..28).map(|v| v as f32).collect();
        expect(&b, &[("x", array(&[1, 1, 14, 2], &x))], wanted);
    }
}

#[test]
fn an_output_can_be_the_next_input() {
    let mut b = model(&["y", "flat"]);
    b.node("Add", &["x", "x"], &["y"], &[]);
    b.node("Flatten", &["x"], &["flat"], &[]);
    for device in devices() {
        let runner = on(&b, &device);
        let mut x = array(&[1, 2], &[1.0f32, 3.0]);
        for run in 1..=5 {
            let made = runner.run(&[("x", x.clone())]).unwrap();
            assert_eq!(made[1].1, x);
            x = made[0].1.clone();
            let factor = f32::from(1u8 << run);
            assert_eq!(x, array(&[1, 2], &[factor, 3.0 * factor]));
        }
        assert_eq!(runner.compiled(), 1);
    }
}

#[test]
fn a_run_that_is_dropped_half_way() {
    let mut b = model(&["y", "z"]);
    b.node("MatMul", &["x", "x"], &["a"], &[]);
    b.node("Cast", &["a"], &["z"], &to(INT32));
    b.node("Add", &["a", "x"], &["y"], &[]);
    let of = |v: f32| [("x", array(&[128, 128], &vec![v; 128 * 128]))];
    for device in devices() {
        let runner = on(&b, &device);
        let mut dropped = 0;
        for run in 1..=8 {
            let inputs = of(run as f32);
            {
                let future = std::pin::pin!(runner.run_async(&inputs));
                let mut context = std::task::Context::from_waker(std::task::Waker::noop());
                dropped += usize::from(future.poll(&mut context).is_pending());
            }
            check(&runner, &b, &of(-run as f32));
        }
        assert!(dropped > 0, "every run ended at once");
        assert_eq!(places(&runner), "GCG");
        assert_eq!(runner.compiled(), 2);
    }
}

/// One Runner, batches of several sizes: the last one is of a size it has compiled.
#[test]
fn batches_of_several_sizes() {
    let mut b = ModelBuilder::new(13);
    b.input("x", &[-1, 2, 6, 6]).output_of("y", FLOAT, None);
    let weights: Vec<f32> = (0..6 * 2 * 9).map(|v| (v * 7 % 11) as f32 - 5.0).collect();
    b.floats("w", &[6, 2, 3, 3], &weights);
    b.ints("first", &[1], &[0]).ints("rest", &[1], &[-1]);
    b.node("Conv", &["x", "w"], &["c"], &[]);
    let two = [2i64, 2];
    let pool = [
        Attr::Ints("kernel_shape", &two),
        Attr::Ints("strides", &two),
    ];
    b.node("MaxPool", &["c"], &["p"], &pool);
    b.node("Shape", &["p"], &["s"], &[]);
    b.node("Gather", &["s", "first"], &["n"], &[]);
    b.node("Concat", &["n", "rest"], &["to"], &[Attr::Int("axis", 0)]);
    b.node("Reshape", &["p", "to"], &["y"], &[]);
    let cpu = with(&b, RunnerOptions::default());
    for device in devices() {
        let runner = on(&b, &device);
        for (run, (batch, compiled)) in [(1, 1), (3, 2), (2, 3), (3, 3)].into_iter().enumerate() {
            // No image is like another, in this run or in the others.
            let image = |v: usize| ((v * v + 31 * run) % 101) as f32 / 8.0;
            let x: Vec<f32> = (0..batch * 72).map(image).collect();
            let given = [("x", array(&[batch, 2, 6, 6], &x))];
            let made = runner.run(&given).unwrap();
            assert_eq!(made[0].1.array().unwrap().shape(), [batch, 24]);
            assert_close(&made, &cpu.run(&given).unwrap());
            assert_eq!(places(&runner), "GGGGGG", "{:?}", runner.report());
            assert_eq!(runner.compiled(), compiled);
        }
    }
}

#[test]
fn a_cast_like_floats_alone_is_of_the_gpu() {
    // x is on the GPU for the Exp too.
    let of = |from: i64, like: i64| {
        let mut b = ModelBuilder::new(19);
        b.input_of("x", from, None).input_of("like", like, None);
        b.input("z", &[-1])
            .output("e", &[-1])
            .output_of("y", 0, None);
        b.node("Exp", &["z"], &["e"], &[]);
        b.node("CastLike", &["x", "like"], &["y"], &[]);
        b
    };
    let two = |kind: i64| match kind {
        FLOAT => list(&[1.0f32, 2.5]),
        INT32 => list(&[1i32, 2]),
        INT64 => list(&[1i64, 2]),
        BOOL => list(&[true, false]),
        _ => list(&[1.0f64, 2.5]),
    };
    let kinds = [FLOAT, INT32, INT64, BOOL, DOUBLE];
    for (from, like) in kinds.iter().flat_map(|a| kinds.map(|b| (*a, b))) {
        let given = [("x", two(from)), ("like", two(like)), ("z", two(FLOAT))];
        let wanted = if (from, like) == (FLOAT, FLOAT) {
            "GG"
        } else {
            "GC"
        };
        expect(&of(from, like), &given, wanted);
    }
    // No bit changes, also of a NaN and of a number that shaders flush to 0.
    let bits = [
        0x7fc0_1234u32,
        0xffc0_0001,
        0x8000_0000,
        1,
        0x8000_0001,
        0x7f80_0000,
    ];
    let x = list(&bits.map(f32::from_bits));
    let given = [("x", x.clone()), ("like", two(FLOAT)), ("z", two(FLOAT))];
    for device in devices() {
        let runner = on(&of(FLOAT, FLOAT), &device);
        for _ in 0..2 {
            assert_eq!(runner.run(&given).unwrap()[1].1, x);
        }
        assert_eq!(places(&runner), "GG");
    }
}

type Case = (&'static str, ModelBuilder, Vec<(&'static str, Value)>);

/// Operators that become others: their models, and inputs that have a right shape.
fn rewritten() -> Vec<Case> {
    let mut all = Vec::new();
    let mut add = |what, opset, op: &str, shapes: &[&[usize]], attributes: &[Attr]| {
        let mut b = ModelBuilder::new(opset);
        let names = &["x", "a", "b"][..shapes.len()];
        let mut given = Vec::new();
        for (at, (name, shape)) in names.iter().zip(shapes).enumerate() {
            b.input_of(name, FLOAT, None);
            let count = shape.iter().product::<usize>();
            let number = |i: usize| ((i * i * 7 + i * 3 + at) % 23) as f32 / 4.0 - 2.0;
            let numbers: Vec<f32> = (0..count).map(number).collect();
            given.push((*name, array(shape, &numbers)));
        }
        b.output_of("y", 0, None);
        b.node(op, names, &["y"], attributes);
        all.push((what, b, given));
    };
    let image = &[2, 4, 3, 5][..];
    for axis in -4..4 {
        let axis = [Attr::Int("axis", axis)];
        add(
            "layer",
            17,
            "LayerNormalization",
            &[image, &[5], &[3, 1]],
            &axis,
        );
        add("root", 23, "RMSNormalization", &[image, &[5]], &axis);
    }
    for opset in [13, 14, 18, 22] {
        add(
            "instance",
            opset,
            "InstanceNormalization",
            &[image, &[4], &[4]],
            &[],
        );
        add("mean", opset, "MeanVarianceNormalization", &[image], &[]);
    }
    let groups = [Attr::Int("num_groups", 2)];
    add(
        "groups",
        18,
        "GroupNormalization",
        &[image, &[2], &[2]],
        &groups,
    );
    add(
        "groups",
        21,
        "GroupNormalization",
        &[image, &[4], &[4]],
        &groups,
    );
    // Of one dimension after the channels, and of none.
    let (signal, none) = (&[2, 4, 3][..], &[2, 4][..]);
    let instance = [signal, &[4], &[4]];
    add("signal", 13, "InstanceNormalization", &instance, &[]);
    for (opset, scales, shape) in [
        (18, 2, signal),
        (18, 2, none),
        (21, 4, signal),
        (21, 4, none),
    ] {
        let shapes = [shape, &[scales], &[scales]];
        add("signal", opset, "GroupNormalization", &shapes, &groups);
    }
    for interleaved in [0, 1] {
        for part in [0, 4] {
            let mut attributes = vec![
                Attr::Int("interleaved", interleaved),
                Attr::Int("rotary_embedding_dim", part),
            ];
            let half = if part == 0 { 4 } else { 2 };
            let cache = &[2, 3, half][..];
            let shapes = [&[2, 5, 3, 8][..], cache, cache];
            add("rotary", 23, "RotaryEmbedding", &shapes, &attributes);
            attributes.push(Attr::Int("num_heads", 5));
            let shapes = [&[2, 3, 40][..], cache, cache];
            add("rotary", 23, "RotaryEmbedding", &shapes, &attributes);
        }
    }
    let four = [&[2, 4, 3, 8][..], &[2, 2, 5, 8], &[2, 2, 5, 6]];
    let three = [&[2, 3, 32][..], &[2, 5, 16], &[2, 5, 12]];
    let heads = [Attr::Int("q_num_heads", 4), Attr::Int("kv_num_heads", 2)];
    add("shared keys", 23, "Attention", &four, &[]);
    add("shared keys", 24, "Attention", &three, &heads);
    let as_many = [&[2, 3, 16][..], &[2, 5, 16], &[2, 5, 12]];
    let heads = [
        Attr::Int("q_num_heads", 2),
        Attr::Int("kv_num_heads", 2),
        Attr::Float("scale", 0.3),
        Attr::Float("softcap", 1.5),
        Attr::Int("left_window_size", -1),
    ];
    add("as many keys", 25, "Attention", &as_many, &heads);
    all
}

#[test]
fn big_operators_on_the_gpu() {
    for (_, b, given) in rewritten() {
        expect(&b, &given, "G");
    }
}

/// The masks are made on the CPU, and the scores on the GPU: with every way to hide a key, and
/// queries that see none.
#[test]
fn an_attention_with_masks_and_a_device() {
    const NONE: f32 = f32::NEG_INFINITY;
    const LOW: f32 = f32::MIN;
    let number = |i: usize| ((i * i * 7 + i * 3) % 23) as f32 / 4.0 - 2.0;
    let of = |shape: &[usize]| {
        let count = shape.iter().product::<usize>();
        array(shape, &(0..count).map(number).collect::<Vec<_>>())
    };
    let booleans: Vec<bool> = (0..15).map(|i| i > 4 && i % 3 != 1).collect();
    let rows = [
        [NONE; 5],
        [LOW, NONE, LOW, NONE, NONE],
        [0.5, LOW, NONE, -1.0, 2.0],
    ];
    let odd = [
        [0.0, f32::NAN, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, f32::NAN],
        [0.0; 5],
    ];
    let sizes = [2, 1, 1, 5];
    let masks = [
        None,
        Some(array(&[3, 5], &booleans)),
        Some(array(&[3, 5], rows.as_flattened())),
        Some(array(&[3, 5], odd.as_flattened())),
        Some(array(&sizes, &booleans[..10])),
        Some(array(&[3, 2], &booleans[..6])),
    ];
    for (at, mask) in masks.iter().enumerate() {
        // A mask has all keys that are no padding.
        let padding = list(&[2i64, if at == 5 { 1 } else { 5 }]);
        for lengths in [None, Some(padding)] {
            for mode in 0..4 {
                let what = format!("mask {at}, {lengths:?}, mode {mode}");
                let mut b = ModelBuilder::new(25);
                let mut given = vec![
                    ("q", of(&[2, 4, 3, 8])),
                    ("k", of(&[2, 2, 5, 8])),
                    ("v", of(&[2, 2, 5, 6])),
                ];
                let mut names = vec!["q", "k", "v", "", "", "", ""];
                for (place, name, value) in [(3, "m", mask), (6, "n", &lengths)] {
                    if let Some(value) = value {
                        names[place] = name;
                        given.push((name, value.clone()));
                    }
                }
                for (name, _) in &given {
                    b.input_of(name, 0, None);
                }
                b.output_of("y", FLOAT, None).output_of("s", FLOAT, None);
                let mode = Attr::Int("qk_matmul_output_mode", mode);
                let window = Attr::Int("left_window_size", 3);
                let causal = Attr::Int("is_causal", 1);
                let attributes = [causal, mode, window, Attr::Float("softcap", 2.0)];
                b.node("Attention", &names, &["y", "", "", "s"], &attributes);
                let expected = with(&b, RunnerOptions::default()).run(&given).unwrap();
                for device in devices() {
                    let runner = on(&b, &device);
                    // The second time on a compiled island.
                    for _ in 0..2 {
                        let made = runner.run(&given).unwrap();
                        for ((_, made), (name, wanted)) in made.iter().zip(&expected) {
                            let (made, wanted) = (made.array().unwrap(), wanted.array().unwrap());
                            assert_eq!(made.shape(), wanted.shape(), "{what}");
                            let made = made.to_vec::<f32>().unwrap();
                            let wanted = wanted.to_vec::<f32>().unwrap();
                            let near = |(a, b): (&f32, &f32)| {
                                a == b || a.is_nan() && b.is_nan() || (a - b).abs() <= 1e-5
                            };
                            let all = made.iter().zip(&wanted).all(near);
                            assert!(all, "{what}, {name}: {made:?}, not {wanted:?}");
                        }
                    }
                    assert_eq!(places(&runner), "C", "{:?}", runner.report());
                    assert!(runner.compiled() > 0, "nothing of it is on the GPU");
                }
            }
        }
    }
}

/// Around the masks nothing else is on the CPU: a shape made before them, and joined with another
/// after them, would cut the part on the GPU in two.
#[test]
fn an_attention_is_cut_only_at_its_masks() {
    let of = |shape: &[usize]| {
        let count = shape.iter().product::<usize>();
        let numbers: Vec<f32> = (0..count).map(|i| (i % 7) as f32 / 4.0).collect();
        array(shape, &numbers)
    };
    let mut wrong = Vec::new();
    // Heads of queries and of keys, and whether the inputs are packed.
    for (heads, key_heads, packed) in [(4, 2, true), (2, 2, true), (4, 2, false), (2, 2, false)] {
        for past in [false, true] {
            // Of the masks, and what the fourth output is, if there is one.
            for (masked, causal) in [(true, false), (false, true), (true, true)] {
                for mode in [None, Some(0), Some(1), Some(2), Some(3)] {
                    let input = |heads: usize, length: usize, width: usize| match packed {
                        true => of(&[2, length, heads * width]),
                        false => of(&[2, heads, length, width]),
                    };
                    let mut given = vec![
                        ("q", input(heads, 3, 8)),
                        ("k", input(key_heads, 5, 8)),
                        ("v", input(key_heads, 5, 6)),
                    ];
                    let mut names = ["q", "k", "v", "", "", ""];
                    if masked {
                        names[3] = "m";
                        given.push(("m", array(&[3, 1], &[true, false, true])));
                    }
                    if past {
                        (names[4], names[5]) = ("pk", "pv");
                        given.push(("pk", of(&[2, key_heads, 2, 8])));
                        given.push(("pv", of(&[2, key_heads, 2, 6])));
                    }
                    let mut attributes = vec![
                        Attr::Int("is_causal", causal.into()),
                        Attr::Int("qk_matmul_output_mode", mode.unwrap_or(0)),
                    ];
                    if packed {
                        attributes.push(Attr::Int("q_num_heads", heads as i64));
                        attributes.push(Attr::Int("kv_num_heads", key_heads as i64));
                    }
                    let mut b = ModelBuilder::new(23);
                    for (name, _) in &given {
                        b.input_of(name, 0, None);
                    }
                    let outputs = &["y", "key", "value", "s"][..if mode.is_some() { 4 } else { 1 }];
                    for name in outputs {
                        b.output_of(name, 0, None);
                    }
                    b.node("Attention", &names, outputs, &attributes);
                    // Four dimensions without a past have nothing to compute before the masks.
                    let islands = if packed || past { 2 } else { 1 };
                    for device in devices() {
                        let runner = on(&b, &device);
                        check(&runner, &b, &given);
                        let found = (runner.compiled(), runner.report()[0].why.clone());
                        if found != (islands, "its masks are made on the CPU".to_string()) {
                            let what = format!("{heads} by {key_heads}, packed {packed}");
                            let what = format!("{what}, past {past}, {masked} {causal} {mode:?}");
                            wrong.push(format!("{what}: {found:?}, not {islands}"));
                        }
                    }
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} wrong:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A mean in 32 bits is not quite the number that all are, and what is left of them is divided by
/// next to nothing.
#[test]
fn numbers_that_are_all_the_same_become_zeros() {
    let groups = [Attr::Int("num_groups", 1)];
    let mut wrong = Vec::new();
    for (opset, op, scales, attributes) in [
        (13, "MeanVarianceNormalization", 0, &[][..]),
        (13, "InstanceNormalization", 2, &[]),
        (17, "LayerNormalization", 1, &[Attr::Int("axis", 1)]),
        (18, "GroupNormalization", 1, &groups),
        (21, "GroupNormalization", 2, &groups),
    ] {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[1, 2, -1, -1]).output_of("y", 0, None);
        let mut names = vec!["x"];
        if scales > 0 {
            b.floats("ones", &[scales], &vec![1.0; scales as usize]);
            b.floats("zeros", &[scales], &vec![0.0; scales as usize]);
            names.extend(["ones", "zeros"]);
        }
        b.node(op, &names, &["y"], attributes);
        for device in devices() {
            let runner = on(&b, &device);
            for [h, w] in [[3, 5], [32, 32], [224, 224]] {
                for number in [0.1f32, 100.1, 1000.1] {
                    let x = array(&[1, 2, h, w], &vec![number; 2 * h * w]);
                    let y = runner.run(&[("x", x)]).unwrap();
                    assert_eq!(places(&runner), "G", "{:?}", runner.report());
                    let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
                    // Not `max`, which drops a NaN.
                    if let Some(y) = y.iter().find(|y| y.is_nan() || y.abs() > 1e-5) {
                        wrong.push(format!("{op} {opset} of {number} at {h}x{w}: {y}"));
                    }
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Numbers around `middle`, of no order.
fn around(middle: f32, count: usize) -> Vec<f32> {
    let number = |i: usize| ((i as u32).wrapping_mul(2654435761) >> 7) % 4096;
    let small = (0..count).map(|i| number(i) as f32 / 2048.0 - 1.0);
    small.map(|v| v + middle).collect()
}

/// Each line less its mean, by the root of its variance and epsilon.
fn normal(x: &[f32], length: usize) -> impl Iterator<Item = f64> {
    x.chunks(length).flat_map(|line| {
        let count = line.len() as f64;
        let mean = line.iter().map(|v| f64::from(*v)).sum::<f64>() / count;
        let squares = line.iter().map(|v| (f64::from(*v) - mean).powi(2));
        let root = (squares.sum::<f64>() / count + 1e-5).sqrt();
        line.iter().map(move |v| (f64::from(*v) - mean) / root)
    })
}

/// A normalisation of `x` whose scales are 1 and biases 0.
fn normalisation(opset: i64, op: &str, scales: usize, attributes: &[Attr]) -> ModelBuilder {
    let mut b = ModelBuilder::new(opset);
    b.input_of("x", FLOAT, None).output_of("y", 0, None);
    let mut names = vec!["x"];
    if scales > 0 {
        b.floats("ones", &[scales as i64], &vec![1.0; scales]);
        names.push("ones");
        if op != "RMSNormalization" {
            b.floats("zeros", &[scales as i64], &vec![0.0; scales]);
            names.push("zeros");
        }
    }
    b.node(op, &names, &["y"], attributes);
    b
}

/// More numbers in one mean than a thread of the GPU walks, and far from 0.
#[test]
fn means_of_large_images_are_on_the_gpu() {
    let groups = [Attr::Int("num_groups", 2)];
    let axis = |axis: i64| [Attr::Int("axis", axis)];
    let (image, channels) = ([1, 2, 1032, 1030], [1, 4, 516, 1030]);
    let (half, all) = (1032 * 1030, 2 * 1032 * 1030);
    let (front, back) = (axis(1), axis(-3));
    for (opset, op, scales, attributes, shape, length) in [
        (13, "InstanceNormalization", 2, &[][..], &image, half),
        (18, "GroupNormalization", 2, &groups, &channels, half),
        (21, "GroupNormalization", 4, &groups, &channels, half),
        (17, "LayerNormalization", 1, &front, &channels, all),
        (17, "LayerNormalization", 1, &back, &channels, all),
    ] {
        let b = normalisation(opset, op, scales, attributes);
        for middle in [0.0, 1000.0] {
            let x = around(middle, all);
            let given = [("x", array(shape, &x))];
            for device in devices() {
                let runner = with(&b, RunnerOptions::default().device(&device));
                let y = runner.run(&given).unwrap();
                assert_eq!(places(&runner), "G", "{op} {opset}: {:?}", runner.report());
                let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
                let off = y.iter().zip(normal(&x, length));
                let off = off.map(|(y, wanted)| (f64::from(*y) - wanted).abs());
                let most = off.fold(0.0, |a, b| if b > a || b.is_nan() { b } else { a });
                println!("{op} {opset} around {middle}: {most:e}");
                assert!(most <= 1e-5, "{op} {opset} around {middle}: off by {most}");
            }
        }
    }
    let b = normalisation(23, "RMSNormalization", 1, &back);
    let given = [("x", array(&channels, &around(0.0, all)))];
    for device in devices() {
        let runner = with(&b, RunnerOptions::default().device(&device));
        check(&runner, &b, &given);
        assert_eq!(places(&runner), "G", "{:?}", runner.report());
    }
}

/// Not the parts before it that only give another shape, or are of the shape.
#[test]
fn a_report_says_what_kept_a_part_out() {
    let last = [Attr::Int("axis", -1)];
    let long = 1_100_000;
    for (op, opset, shape, attributes) in [
        ("LayerNormalization", 17, &[1, long][..], &last[..]),
        ("InstanceNormalization", 13, &[1, 1, long], &[]),
    ] {
        let b = normalisation(opset, op, 1, attributes);
        let given = [("x", array(shape, &around(0.0, long)))];
        for device in devices() {
            let runner = with(&b, RunnerOptions::default().device(&device));
            for _ in 0..2 {
                runner.run(&given).unwrap();
                assert_eq!(places(&runner), "C");
                let why = &runner.report()[0].why;
                let right = why.starts_with("its ReduceMean: ")
                    && why.contains("of 1100000 values, one thread walks at most 1048576");
                assert!(right, "{op}: {why}");
            }
        }
    }
    // Where there is nothing else to say, that is said.
    let mut b = model(&["y"]);
    b.node("Shape", &["x"], &["y"], &[]);
    for device in devices() {
        let runner = with(&b, RunnerOptions::default().device(&device));
        runner.run(&[("x", list(&[1.0f32, 2.0]))]).unwrap();
        assert_eq!(runner.report()[0].why, "nothing to compute on the GPU");
    }
}

/// The numbers are computed in 32 bits, where the GPU can.
#[test]
fn a_normalisation_of_16_bits_with_a_device() {
    const FLOAT16: i64 = 10;
    let groups = [Attr::Int("num_groups", 1)];
    let axis = [Attr::Int("axis", 1)];
    for (opset, op, attributes) in [
        (7, "InstanceNormalization", &[][..]),
        (22, "InstanceNormalization", &[]),
        (18, "GroupNormalization", &groups),
        (21, "GroupNormalization", &groups),
        (17, "LayerNormalization", &axis),
        (13, "MeanVarianceNormalization", &[]),
    ] {
        let mut b = ModelBuilder::new(opset);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("one", &[1], &[1.0]).floats("zero", &[1], &[0.0]);
        for name in ["x", "one", "zero"] {
            b.node("Cast", &[name], &[&format!("{name}16")], &to(FLOAT16));
        }
        let mut names = vec!["x16"];
        if op != "MeanVarianceNormalization" {
            names.extend(["one16", "zero16"]);
        }
        b.node(op, &names, &["y16"], attributes);
        b.node("Cast", &["y16"], &["y"], &to(FLOAT));
        let x = array(&[1, 1, 2, 2], &[-300.0f32, 300.0, -300.0, 300.0]);
        for device in devices() {
            let runner = on(&b, &device);
            let y = runner.run(&[("x", x.clone())]).unwrap();
            let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
            let mut pairs = y.iter().zip([-1.0f32, 1.0, -1.0, 1.0]);
            let near = pairs.all(|(a, b)| (a - b).abs() < 1e-3);
            assert!(near, "{op} {opset}: {y:?}");
            assert!(runner.compiled() > 0, "{op} {opset} has nothing on the GPU");
        }
    }
}

/// Its own operator set has a Shape with `start`, but a file can have it in an older one.
#[test]
fn a_mean_and_a_deviation_on_the_gpu() {
    for opset in [10, 14, 17] {
        for axis in [-3, -1, 1] {
            let mut b = ModelBuilder::new(opset);
            b.input_of("x", FLOAT, None).floats("one", &[1], &[1.0]);
            let outputs = ["y", "mean", "inverse"];
            for name in outputs {
                b.output_of(name, FLOAT, None);
            }
            let axis = [Attr::Int("axis", axis)];
            b.node("LayerNormalization", &["x", "one"], &outputs, &axis);
            expect(&b, &[("x", array(&[2, 3, 4], &around(0.5, 24)))], "G");
        }
    }
}

/// On the GPU a wrong shape would broadcast as it would on the CPU.
#[test]
fn wrong_shapes_are_errors_with_a_device() {
    let mut count = 0;
    for (what, b, given) in rewritten() {
        let cpu = with(&b, RunnerOptions::default());
        for at in 0..given.len() {
            let right = given[at].1.array().unwrap().shape().to_vec();
            for axis in 0..right.len() {
                for size in [1, 2, 3, 6] {
                    let mut shape = right.clone();
                    shape[axis] = size;
                    let numbers = vec![0.5f32; shape.iter().product()];
                    let mut given = given.clone();
                    given[at].1 = array(&shape, &numbers);
                    let Err(error) = cpu.run(&given) else {
                        continue;
                    };
                    count += 1;
                    for device in devices() {
                        let made = on(&b, &device).run(&given);
                        let made = made
                            .map(|_| format!("{shape:?} runs"))
                            .unwrap_or_else(|e| e.to_string());
                        assert_eq!(made, error.to_string(), "{what}, input {at}");
                    }
                }
            }
        }
    }
    println!("{count} wrong shapes");
    assert!(count > 100);
}

#[test]
fn a_report_has_the_nodes_of_the_file() {
    let layer = |b: &mut ModelBuilder, x: &str, y: &str| {
        b.node("LayerNormalization", &[x, "one"], &[y], &[]);
    };
    let branch = |name: &str| {
        let mut inside = ModelBuilder::new(17);
        inside.output(name, &[-1, -1]);
        let first = format!("first_{name}");
        layer(&mut inside, "a", &first);
        inside.node("Tanh", &[&first], &[name], &[]);
        inside
    };
    let (then, other) = (branch("t"), branch("e"));
    let graphs = [
        Attr::Graph("then_branch", &then),
        Attr::Graph("else_branch", &other),
    ];
    let mut b = ModelBuilder::new(17);
    b.input("x", &[-1, -1]).input_of("yes", BOOL, None);
    b.output("y", &[-1, -1]).floats("one", &[1], &[1.0]);
    b.node("Relu", &["x"], &["r"], &[]);
    layer(&mut b, "r", "a");
    b.node("If", &["yes"], &["c"], &graphs);
    layer(&mut b, "c", "y");
    let names = [
        "Relu_r",
        "LayerNormalization_a",
        "If_c",
        "LayerNormalization_y",
        "LayerNormalization_first_t",
        "Tanh_t",
        "LayerNormalization_first_e",
        "Tanh_e",
    ];
    let x = array(&[2, 3], &[1.0f32, 5.0, -2.0, 0.5, 3.0, 2.0]);
    let given = |yes: bool| [("x", x.clone()), ("yes", array(&[], &[yes]))];
    expect(&b, &given(true), "GGCGGG--");
    expect(&b, &given(false), "GGCG--GG");
    let cpu = with(&b, RunnerOptions::default());
    cpu.run(&given(true)).unwrap();
    assert_eq!(places(&cpu), "CCCCCC--");
    for (node, name) in cpu.report().iter().zip(names) {
        assert_eq!(node.name, name);
        assert_eq!(node.operator, name.split_once('_').unwrap().0);
        let ran = node.place == Place::Cpu;
        assert_eq!(node.why, if ran { "no device was given" } else { "" });
    }
}

/// Its first parts and its last ones are floats for the GPU, those between them are not.
#[test]
fn a_node_with_a_part_on_the_cpu_is_there() {
    let mut b = ModelBuilder::new(23);
    b.input("x", &[-1, -1]).input_of("scale", DOUBLE, None);
    b.output_of("z", FLOAT, None);
    b.node("RMSNormalization", &["x", "scale"], &["y"], &[]);
    b.node("Cast", &["y"], &["f"], &to(FLOAT));
    b.node("Relu", &["f"], &["z"], &[]);
    let x = array(&[2, 2], &[1.0f32, 5.0, -2.0, 0.5]);
    let given = [("x", x), ("scale", list(&[1.0f64, 2.0]))];
    expect(&b, &given, "CCG");
    for device in devices() {
        let runner = on(&b, &device);
        runner.run(&given).unwrap();
        assert!(runner.compiled() > 1, "nothing of it is on the GPU");
        let report = runner.report();
        // Our own operator is not named.
        let types = "this operator, or these element types";
        assert_eq!(report[0].why, types, "{report:?}");
        assert_eq!(report[1].why, types, "{report:?}");
    }
    // Nor is the Shape before it, which is on the CPU too but had nothing to compute.
    let mut b = ModelBuilder::new(17);
    b.input_of("x", DOUBLE, None).output_of("y", 0, None);
    b.floats("one", &[1], &[1.0]);
    b.raw("two", &[1], DOUBLE, &2.0f64.to_le_bytes());
    b.node("LayerNormalization", &["x", "two"], &["y"], &[]);
    let given = [("x", array(&[1, 2], &[1.0f64, 2.0]))];
    for device in devices() {
        let runner = on(&b, &device);
        runner.run(&given).unwrap();
        assert_eq!(places(&runner), "C");
        let why = &runner.report()[0].why;
        assert_eq!(why, "this operator, or these element types");
    }
}

#[test]
fn normalisations_of_no_elements_with_a_device() {
    let mut b = ModelBuilder::new(17);
    b.input("x", &[-1, -1]).output("y", &[-1, -1]);
    b.floats("one", &[1], &[1.0]);
    b.node("LayerNormalization", &["x", "one"], &["y"], &[]);
    for shape in [[0, 3], [3, 0]] {
        expect(&b, &[("x", array::<f32>(&shape, &[]))], "C");
    }
}

/// A graph of random nodes over tensors of 2, 3, 4 elements, and names for its values.
struct Mixed {
    b: ModelBuilder,
    seed: u64,
    made: usize,
    /// Floats, integers, booleans, and orders of the elements along the last axis.
    names: [Vec<String>; 4],
    /// What no node reads so far.
    unread: Vec<String>,
    /// Whether what MatMul makes is an output, before it is clipped.
    shows_products: bool,
}

const FLOATS: usize = 0;
const INTEGERS: usize = 1;
const BOOLEANS: usize = 2;
const ORDERS: usize = 3;

impl Mixed {
    fn below(&mut self, end: usize) -> usize {
        self.seed ^= self.seed << 13;
        self.seed ^= self.seed >> 7;
        self.seed ^= self.seed << 17;
        (self.seed >> 32) as usize % end
    }

    fn one(&mut self, of: &[&'static str]) -> &'static str {
        of[self.below(of.len())]
    }

    fn pick(&mut self, kind: usize) -> String {
        let at = self.below(self.names[kind].len());
        self.names[kind][at].clone()
    }

    fn node(&mut self, op: &str, inputs: &[&str], attributes: &[Attr]) -> String {
        self.made += 1;
        let name = format!("t{}", self.made);
        self.add(op, inputs, &[&name], attributes);
        name
    }

    fn add(&mut self, op: &str, inputs: &[&str], outputs: &[&str], attributes: &[Attr]) {
        self.unread.retain(|name| !inputs.contains(&name.as_str()));
        self.unread
            .extend(outputs.iter().map(|name| name.to_string()));
        self.b.node(op, inputs, outputs, attributes);
    }

    /// Clips a value to 64, so that the next step stays exact in 32 bits. The largest comes from
    /// two MatMul: 4 * 64 * 64 * 3 * 64 = 3 * 2^20, and a float has every whole number up to 2^24.
    fn float(&mut self, name: &str) {
        let name = self.node("Clip", &[name, "low", "high"], &[]);
        self.names[FLOATS].push(name);
    }

    fn grow(&mut self) {
        use Attr::{Int, Ints, Str};
        let (x, y) = (self.pick(FLOATS), self.pick(FLOATS));
        let (x, y) = (x.as_str(), y.as_str());
        match self.below(24) {
            0 => {
                let op = self.one(&["Add", "Sub", "Mul", "Max", "Min"]);
                let made = self.node(op, &[x, y], &[]);
                self.float(&made);
            }
            1 => {
                let op = self.one(&["Relu", "Neg", "Abs", "Sign", "Floor", "Ceil", "Round"]);
                let made = self.node(op, &[x], &[]);
                self.names[FLOATS].push(made);
            }
            2 => {
                let op = self.one(&["Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal"]);
                let made = self.node(op, &[x, y], &[]);
                self.names[BOOLEANS].push(made);
            }
            3 => {
                let (p, q) = (self.pick(BOOLEANS), self.pick(BOOLEANS));
                let op = self.one(&["And", "Or", "Xor"]);
                let made = self.node(op, &[&p, &q], &[]);
                self.names[BOOLEANS].push(made);
            }
            4 => {
                let p = self.pick(BOOLEANS);
                let made = self.node("Where", &[&p, x, y], &[]);
                self.names[FLOATS].push(made);
            }
            5 => {
                let from = [self.pick(INTEGERS), self.pick(BOOLEANS)][self.below(2)].clone();
                let made = self.node("Cast", &[&from], &to(FLOAT));
                self.float(&made);
            }
            6 => {
                let (m, n) = (self.pick(INTEGERS), self.pick(INTEGERS));
                let op = self.one(&["Add", "Max", "Min"]);
                let made = self.node(op, &[&m, &n], &[]);
                self.names[INTEGERS].push(made);
            }
            7 => {
                self.made += 1;
                let [values, places] = ["v", "p"].map(|c| format!("{c}{}", self.made));
                let largest = Int("largest", self.below(2) as i64);
                self.add("TopK", &[x, "four"], &[&values, &places], &[largest]);
                self.names[FLOATS].push(values);
                self.names[INTEGERS].push(places.clone());
                self.names[ORDERS].push(places);
            }
            8 => {
                let at = self.pick(ORDERS);
                let made = self.node("GatherElements", &[x, &at], &[Int("axis", 2)]);
                self.names[FLOATS].push(made);
            }
            9 => {
                let at = self.pick(ORDERS);
                let reduction = Str("reduction", self.one(&["none", "add", "max"]));
                let axis = Int("axis", -1);
                let made = self.node("ScatterElements", &[x, &at, y], &[axis, reduction]);
                self.float(&made);
            }
            10 => {
                let twice = self.node("Tile", &[x, "repeats"], &[]);
                let made = self.node("Slice", &[&twice, "two", "six", "two"], &[]);
                self.names[FLOATS].push(made);
            }
            11 => {
                let upper = Int("upper", self.below(2) as i64);
                let made = self.node("Trilu", &[x], &[upper]);
                self.names[FLOATS].push(made);
            }
            12 => {
                let block = [Int("blocksize", 2)];
                let deep = self.node("Reshape", &[x, "deep"], &[]);
                let wide = self.node("DepthToSpace", &[&deep], &block);
                let made = self.node("Reshape", &[&wide, "shape"], &[]);
                self.names[FLOATS].push(made);
            }
            13 => {
                let axes = [Int("batch_axis", 0), Int("time_axis", 1)];
                let made = self.node("ReverseSequence", &[x, "lengths"], &axes);
                self.names[FLOATS].push(made);
            }
            14 => {
                let places = self.node("NonZero", &[x], &[]);
                let sum = self.node("ReduceSum", &[&places], &[Int("keepdims", 0)]);
                let sum = self.node("Cast", &[&sum], &to(FLOAT));
                let made = self.node("Sub", &[y, &sum], &[]);
                self.float(&made);
            }
            15 => {
                let some = self.node("Unique", &[x], &[]);
                let size = self.node("Size", &[&some], &[]);
                let size = self.node("Cast", &[&size], &to(FLOAT));
                let made = self.node("Sub", &[&size, y], &[]);
                self.float(&made);
            }
            16 => {
                let some = self.node("Compress", &[x, "kept"], &[Int("axis", 2)]);
                let made = self.node("CenterCropPad", &[&some, "shape"], &[]);
                self.names[FLOATS].push(made);
            }
            17 => {
                // Not one of the orders: their places are all in range, and each maximum the same.
                let mut at = self.pick(INTEGERS);
                while self.names[ORDERS].contains(&at) {
                    at = self.pick(INTEGERS);
                }
                let ones = self.node("OneHot", &[&at, "four", "off_on"], &[Int("axis", 2)]);
                let made = self.node("ReduceMax", &[&ones, "two"], &[Int("keepdims", 0)]);
                self.float(&made);
            }
            18 => {
                let turned = self.node("Transpose", &[y], &[Ints("perm", &[0, 2, 1])]);
                let square = self.node("MatMul", &[x, &turned], &[]);
                let made = self.node("MatMul", &[&square, x], &[]);
                self.float(&made);
                if self.shows_products {
                    self.unread.push(made);
                }
            }
            19 => {
                let z = self.pick(FLOATS);
                let op = self.one(&["Sum", "Max", "Min"]);
                let made = self.node(op, &[x, y, &z], &[]);
                self.float(&made);
            }
            20 => {
                let p = self.pick(BOOLEANS);
                let made = self.node("Not", &[&p], &[]);
                self.names[BOOLEANS].push(made);
            }
            21 => {
                // At most 64 to the power of 4, which a float has.
                let op = self.one(&[
                    "ReduceSum",
                    "ReduceProd",
                    "ReduceMin",
                    "ReduceL1",
                    "ReduceSumSquare",
                ]);
                let one = self.node(op, &[x, "two"], &[]);
                let made = self.node("PRelu", &[y, &one], &[]);
                self.float(&made);
            }
            22 => {
                let op = self.one(&["ArgMax", "ArgMin"]);
                let last = Int("select_last_index", self.below(2) as i64);
                let one = self.node(op, &[x], &[Int("axis", 2), last]);
                let made = self.node("Expand", &[&one, "shape"], &[]);
                self.names[INTEGERS].push(made.clone());
                self.names[ORDERS].push(made);
            }
            _ => {
                let swapped = self.node("GatherND", &[x, "swap"], &[]);
                let add = [Str("reduction", "add")];
                let made = self.node("ScatterND", &[y, "swap", &swapped], &add);
                self.float(&made);
            }
        }
    }
}

/// What the suite's models of one operator do not show: values that go back and forth between the
/// GPU and the CPU. All are small whole numbers, so that every device makes the very same.
#[test]
fn random_graphs_are_the_same_on_the_gpu() {
    let (mut on_the_gpu, mut on_the_cpu) = (0, 0);
    // The operators that ran on the GPU in some graph.
    let mut there = HashSet::new();
    let devices: Vec<Checked> = devices().collect();
    for graph in 0..60u64 {
        let mut b = ModelBuilder::new(18);
        for (name, kind) in [("x", FLOAT), ("y", FLOAT), ("n", INT64)] {
            b.input_of(name, kind, None);
        }
        b.floats("low", &[], &[-64.0]).floats("high", &[], &[64.0]);
        b.floats("off_on", &[2], &[-1.0, 2.0]);
        b.ints("shape", &[3], &[2, 3, 4])
            .ints("deep", &[4], &[1, 4, 2, 3]);
        b.ints("repeats", &[3], &[1, 1, 2])
            .ints("swap", &[2, 1], &[1, 0]);
        b.ints("two", &[1], &[2]).ints("four", &[1], &[4]);
        b.ints("six", &[1], &[6]).ints("lengths", &[2], &[2, 3]);
        b.bools("kept", &[4], &[true, false, true, true]);
        b.bools("p", &[4], &[true, false, false, true]);
        b.node("Expand", &["p", "shape"], &["b"], &[]);
        b.ints("last", &[4], &[2, 0, 3, 1]);
        b.node("Expand", &["last", "shape"], &["o"], &[]);
        let mut mixed = Mixed {
            b,
            seed: 0x9E37_79B9_7F4A_7C15u64.wrapping_mul(2 * graph + 1),
            made: 0,
            names: [&["x", "y"][..], &["n", "o"], &["b"], &["o"]]
                .map(|names| names.iter().map(|name| name.to_string()).collect()),
            unread: Vec::new(),
            // Not in all: an output may change what is fused.
            shows_products: graph % 2 == 1,
        };
        let mut numbers = || -> Vec<i64> { (0..24).map(|_| mixed.below(9) as i64 - 4).collect() };
        let (x, y, n) = (numbers(), numbers(), numbers());
        let float = |v: Vec<i64>| {
            let v: Vec<f32> = v.into_iter().map(|v| v as f32).collect();
            array(&[2, 3, 4], &v)
        };
        let inputs = [
            ("x", float(x)),
            ("y", float(y)),
            ("n", array(&[2, 3, 4], &n)),
        ];
        for _ in 0..12 {
            mixed.grow();
        }
        // So that every node leads to an output. A wrong number may still hide on the way, as in a
        // Clip, a Max or a comparison.
        for name in &mixed.unread {
            mixed.b.output_of(name, 0, None);
        }
        let expected = with(&mixed.b, RunnerOptions::default())
            .run(&inputs)
            .unwrap();
        for device in &devices {
            let runner = on(&mixed.b, device);
            for _ in 0..2 {
                let made = runner.run(&inputs).unwrap();
                assert_eq!(made.len(), expected.len(), "graph {graph}");
                for ((name, a), (wanted, e)) in made.iter().zip(&expected) {
                    assert_eq!(name, wanted, "graph {graph}");
                    let (a, e) = (a.array().unwrap(), e.array().unwrap());
                    let kinds = (a.element_type(), e.element_type());
                    assert_eq!(kinds.0, kinds.1, "graph {graph}, {name}");
                    assert_eq!(a.shape(), e.shape(), "graph {graph}, {name}");
                    match (a.to_vec::<f32>(), e.to_vec::<f32>()) {
                        // 0.0 is -0.0 here.
                        (Ok(a), Ok(e)) => assert_eq!(a, e, "graph {graph}, {name}"),
                        _ => assert_eq!(a, e, "graph {graph}, {name}"),
                    }
                }
            }
            let places = places(&runner);
            on_the_gpu += places.matches('G').count();
            on_the_cpu += places.matches('C').count();
            let report = runner.report().into_iter();
            let on_it = report.filter(|node| node.place == Place::Gpu);
            there.extend(on_it.map(|node| node.operator));
        }
    }
    println!("{on_the_gpu} nodes on the GPU, {on_the_cpu} on the CPU");
    assert!(devices.is_empty() || (on_the_gpu > 500 && on_the_cpu > 500));
    // Each that `Mixed::grow` makes and a session has.
    let made = "Add Sub Mul Max Min Sum PRelu Clip MatMul Relu Neg Abs Sign Floor Ceil Round \
        Less LessOrEqual Greater GreaterOrEqual Equal And Or Xor Not Where Cast Transpose Slice \
        Reshape Expand ReduceSum ReduceProd ReduceMin ReduceMax ReduceL1 ReduceSumSquare \
        ArgMax ArgMin";
    for op in made.split_whitespace() {
        assert!(
            devices.is_empty() || there.contains(op),
            "{op} never ran on the GPU"
        );
    }
}

fn error_of(b: &ModelBuilder) -> String {
    let model = Model::load(&b.build());
    let runner = model.and_then(|model| Runner::new(&model, RunnerOptions::default()));
    runner.err().expect("an error").to_string()
}

/// x * by + 1, with `by` of the call, and what x was.
fn scaled_function(b: &mut ModelBuilder) {
    let mut body = ModelBuilder::new(17);
    body.node(
        "Constant",
        &[],
        &["one"],
        &[Attr::Float("value_float", 1.0)],
    );
    body.node(
        "Constant",
        &[],
        &["by"],
        &[Attr::Of("value_float", "by", 1)],
    );
    body.node("Mul", &["x", "by"], &["y"], &[]);
    body.node("Add", &["y", "one"], &["z"], &[]);
    let by = Attr::Typed(1, &Attr::Float("by", 3.0));
    b.domain_version("own", 1);
    b.function("own", "Scaled", &["x"], &["z", "x"], &[by], &body);
}

#[test]
fn a_function_of_the_model() {
    let mut b = ModelBuilder::new(13);
    scaled_function(&mut b);
    // Names of the function are its own: this y and z are other values.
    let mut twice = ModelBuilder::new(18);
    twice.node_in("own", "Scaled", &["y"], &["x"], &[Attr::Float("by", 2.0)]);
    twice.node_in("own", "Scaled", &["x"], &["z", ""], &[]);
    b.function("own", "Twice", &["y"], &["z"], &[], &twice);
    b.input("x", &[2]).output("z", &[2]).output("same", &[2]);
    b.node_in("own", "Twice", &["x"], &["y"], &[]);
    b.node_in("own", "Scaled", &["y"], &["z", "same"], &[]);
    let runner = with(&b, RunnerOptions::default());
    let made = runner.run(&[("x", array(&[2], &[1.0f32, 2.0]))]).unwrap();
    let all: Vec<Vec<f32>> = made
        .iter()
        .map(|(_, v)| v.array().unwrap().to_vec().unwrap())
        .collect();
    // 2x + 1 = 3, 5; 3x + 1 = 10, 16; again 31, 49.
    assert_eq!(all, [[31.0, 49.0], [10.0, 16.0]]);
    let operators: Vec<String> = runner.report().iter().map(|n| n.operator.clone()).collect();
    assert_eq!(operators, ["Twice", "Scaled"]);
}

#[test]
fn a_function_in_place_of_an_operator_and_within_an_if() {
    let mut b = ModelBuilder::new(17);
    let mut body = ModelBuilder::new(17);
    body.node("Sub", &["a", "a"], &["b"], &[]);
    b.function("", "Relu", &["a"], &["b"], &[], &body);
    let mut then = ModelBuilder::new(17);
    then.node("Relu", &["x"], &["t"], &[]).output("t", &[2]);
    let mut other = ModelBuilder::new(17);
    other.node("Neg", &["x"], &["e"], &[]).output("e", &[2]);
    b.input_of("c", 9, Some(&[]))
        .input("x", &[2])
        .output("y", &[2]);
    let branches = [
        Attr::Graph("then_branch", &then),
        Attr::Graph("else_branch", &other),
    ];
    b.node("If", &["c"], &["y"], &branches);
    let runner = with(&b, RunnerOptions::default());
    for (condition, wanted) in [(true, [0.0, 0.0]), (false, [-1.0, -2.0])] {
        let condition = Array::new(&[], &[condition]).unwrap().into();
        let made = runner
            .run(&[("c", condition), ("x", array(&[2], &[1.0f32, 2.0]))])
            .unwrap();
        assert_eq!(made[0].1.array().unwrap().to_vec::<f32>().unwrap(), wanted);
    }
}

/// The floats that a model gives for `x`.
fn floats_of(b: &ModelBuilder, x: &[f32]) -> Vec<Vec<f32>> {
    let runner = with(b, RunnerOptions::default());
    let made = runner.run(&[("x", list(x))]).unwrap();
    let floats = made.iter().map(|(_, v)| v.array().unwrap().to_vec());
    floats.collect::<Result<_, _>>().unwrap()
}

/// A model of operator set 17 of `x` and these outputs.
fn calling(outputs: &[&str]) -> ModelBuilder {
    let mut b = ModelBuilder::new(17);
    b.domain_version("own", 1).input("x", &[-1]);
    for name in outputs {
        b.output(name, &[-1]);
    }
    b
}

/// The nodes of a function.
fn body(nodes: impl FnOnce(&mut ModelBuilder)) -> ModelBuilder {
    let mut body = ModelBuilder::new(17);
    nodes(&mut body);
    body
}

#[test]
fn inputs_and_outputs_of_a_function() {
    let clip = body(|b| {
        b.node("Clip", &["v", "low", "high"], &["cut"], &[]);
    });
    let mut b = calling(&["x2", "a", "b", "c", "d"]);
    b.floats("low", &[], &[0.0]).floats("high", &[], &[2.0]);
    // An output that is an input, and one that is given twice.
    let (inputs, outputs) = (["v", "low", "high"], ["v", "cut", "cut"]);
    b.function("own", "Cut", &inputs, &outputs, &[], &clip);
    b.node_in("own", "Cut", &["x", "low", "high"], &["x2", "a", "b"], &[]);
    // Left out: one between others, the last ones, and the first outputs.
    b.node_in("own", "Cut", &["x", "", "high"], &["", "c"], &[]);
    b.node_in("own", "Cut", &["x"], &["", "", "d"], &[]);
    let (whole, cut) = (vec![-1.0, 1.0, 3.0], vec![0.0, 1.0, 2.0]);
    let wanted = [whole.clone(), cut.clone(), cut, vec![-1.0, 1.0, 2.0], whole];
    assert_eq!(floats_of(&b, &[-1.0, 1.0, 3.0]), wanted);

    let call = |inputs: &[&str], outputs: &[&str]| {
        let mut b = calling(&["y"]);
        b.function("own", "Cut", &["v", "low", "high"], &["cut"], &[], &clip);
        b.node_in("own", "Cut", inputs, outputs, &[]);
        error_of(&b)
    };
    let what = call(&["x", "", "", "x"], &["y"]);
    let wanted = "\"Cut_y\" (Cut): 4 inputs and 1 outputs of a function of 3 and 1";
    assert!(what.contains(wanted), "{what}");
    let what = call(&["x"], &["y", "z"]);
    assert!(what.contains("1 inputs and 2 outputs"), "{what}");
}

#[test]
fn attributes_of_a_call() {
    let slope = |default: &[Attr], given: &[Attr]| {
        let leaky = body(|b| {
            let alpha = [Attr::Of("alpha", "slope", FLOAT)];
            b.node("LeakyRelu", &["v"], &["w"], &alpha);
        });
        // Its call has the attribute under a third name, if it has it.
        let around = body(|b| {
            let slope = [Attr::Of("slope", "by", FLOAT)];
            b.node_in("own", "Leaky", &["v"], &["w"], &slope);
        });
        let mut b = calling(&["y"]);
        b.function("own", "Leaky", &["v"], &["w"], default, &leaky);
        b.function("own", "Around", &["v"], &["w"], &[], &around);
        b.node_in("own", "Around", &["x"], &["y"], given);
        floats_of(&b, &[-1.0])[0][0]
    };
    let default = [Attr::Typed(1, &Attr::Float("slope", 0.5))];
    let given = [Attr::Typed(1, &Attr::Float("by", 0.25))];
    assert_eq!(slope(&default, &given), -0.25);
    assert_eq!(slope(&default, &[]), -0.5);
    // The operator's own default.
    assert_eq!(slope(&[], &[]), -0.01);

    // Of every type, and in a branch.
    let mut branch = ModelBuilder::new(17);
    branch.node("Constant", &[], &["t"], &[Attr::Of("value", "tensor", 4)]);
    branch.node(
        "Constant",
        &[],
        &["i"],
        &[Attr::Of("value_ints", "ints", 7)],
    );
    branch.node("Cast", &["i"], &["f"], &[Attr::Of("to", "int", 2)]);
    branch.node(
        "Constant",
        &[],
        &["l"],
        &[Attr::Of("value_floats", "floats", 6)],
    );
    branch.node("Sum", &["t", "f", "l"], &["made"], &[]);
    branch.output("made", &[-1]);
    let inside = body(|b| {
        b.raw("no", &[], BOOL, &[0]);
        b.node(
            "Constant",
            &[],
            &["yes"],
            &[Attr::Tensor("value", &[], BOOL, &[1])],
        );
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        b.node("If", &["yes"], &["w"], &graphs);
    });
    let mut b = calling(&["y"]);
    b.function("own", "F", &[], &["w"], &[], &inside);
    let raw: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let given = [
        Attr::Tensor("tensor", &[2], FLOAT, &raw),
        Attr::Ints("ints", &[10, 20]),
        Attr::Int("int", FLOAT),
        Attr::Floats("floats", &[100.0, 200.0]),
    ];
    b.node_in("own", "F", &[], &["y"], &given);
    assert_eq!(floats_of(&b, &[0.0]), [[111.0, 222.0]]);
}

#[test]
fn attributes_that_do_not_fit() {
    let of = [Attr::Of("alpha", "slope", FLOAT)];
    let leaky = body(|b| {
        b.node("LeakyRelu", &["v"], &["w"], &of);
    });
    let call = |given: &[Attr]| {
        let mut b = calling(&["y"]);
        b.function("own", "Leaky", &["v"], &["w"], &[], &leaky);
        b.node_in("own", "Leaky", &["x"], &["y"], given);
        b
    };
    let what = error_of(&call(&[Attr::Graph("slope", &leaky)]));
    assert!(
        what.contains("\"LeakyRelu_w\"") && what.contains("a graph"),
        "{what}"
    );
    // Of another type than its operator takes.
    let b = call(&[Attr::Typed(2, &Attr::Int("slope", 1))]);
    let made = with(&b, RunnerOptions::default()).run(&[("x", list(&[1.0f32]))]);
    let what = made.unwrap_err().to_string();
    assert!(what.contains("\"LeakyRelu_w\" (LeakyRelu)"), "{what}");
    assert!(what.contains("alpha is of type 2"), "{what}");
    let mut b = calling(&["y"]);
    b.function(
        "own",
        "Leaky",
        &["v"],
        &["w"],
        &[Attr::Of("slope", "by", FLOAT)],
        &leaky,
    );
    b.node_in("own", "Leaky", &["x"], &["y"], &[]);
    let what = error_of(&b);
    assert!(what.contains("the default of \"slope\""), "{what}");
    // There is no call here.
    let mut b = calling(&["y"]);
    b.node("LeakyRelu", &["x"], &["y"], &of);
    let what = error_of(&b);
    assert!(what.contains("the node is in no function"), "{what}");
}

/// What is wrong in a function is said of the node of its body, with the names in the file.
#[test]
fn errors_in_a_function() {
    let run = |inputs: &[&str], nodes: &dyn Fn(&mut ModelBuilder)| {
        let mut b = calling(&["y"]);
        b.floats("outside", &[3], &[1.0; 3]);
        b.function("own", "F", inputs, &["w"], &[], &body(nodes));
        b.node_in("own", "F", &["x"], &["y"], &[]);
        let model = Model::load(&b.build()).unwrap();
        let made = Runner::new(&model, RunnerOptions::default().memory(1000))
            .and_then(|runner| runner.run(&[("x", list(&[1.0f32, 2.0]))]));
        let what = made.unwrap_err().to_string();
        assert!(
            !what.contains("u{1}") || what.contains("has the name"),
            "{what}"
        );
        what
    };
    let says = |what: String, wanted: &[&str]| {
        assert!(
            wanted.iter().all(|w| what.contains(w)),
            "{what}, not {wanted:?}"
        );
    };
    // The values of the graph are not those of the function.
    let what = run(&["v"], &|b| {
        b.node("Add", &["v", "outside"], &["w"], &[]);
    });
    says(what, &["\"Add_w\" reads \"outside\", which nothing wrote"]);
    let what = run(&["v"], &|b| {
        b.node("Neg", &["v"], &["other"], &[]);
    });
    says(what, &["\"F_y\" reads \"w\", which nothing wrote"]);
    let what = run(&["v"], &|b| {
        b.node("Neg", &["v"], &["w"], &[]);
        b.node("Abs", &["v"], &["w"], &[]);
    });
    says(what, &["writes \"w\" twice"]);
    // It would be the value of the caller.
    let what = run(&["v", "left_out"], &|b| {
        b.node("Neg", &["v"], &["left_out"], &[]);
        b.node("Abs", &["v"], &["w"], &[]);
    });
    says(
        what,
        &["\"Neg_left_out\"", "writes \"left_out\", which is an input"],
    );
    let mut branch = ModelBuilder::new(17);
    branch.floats("v", &[1], &[1.0]).output("v", &[1]);
    let graphs = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    let what = run(&["v"], &|b| {
        b.node("If", &["v"], &["w"], &graphs);
    });
    says(what, &["\"If_w\"", "writes \"v\", which is an input"]);
    let what = run(&["v", "v"], &|b| {
        b.node("Neg", &["v"], &["w"], &[]);
    });
    says(what, &["function \"F\" has two inputs of one name"]);
    // In a part of a node, and for want of room.
    let what = run(&["v"], &|b| {
        b.node("RMSNormalization", &["v", "v", "v"], &["w"], &[]);
    });
    says(
        what,
        &["\"RMSNormalization_w\" (RMSNormalization): 3 inputs"],
    );
    let what = run(&["v"], &|b| {
        b.node("Constant", &[], &["i"], &[Attr::Ints("value_ints", &[3])]);
        b.node("LayerNormalization", &["v", "i"], &["w"], &[]);
    });
    says(what, &["\"LayerNormalization_w\" (LayerNormalization): "]);
    let what = run(&["v"], &|b| {
        b.node("Constant", &[], &["i"], &[Attr::Ints("value_ints", &[500])]);
        b.node("Expand", &["i", "i"], &["w"], &[]);
    });
    says(what, &["\"Expand_w\" (Expand): "]);
    // Names that only we give.
    for name in ["\u{1}0", "\u{1}0.w"] {
        let what = run(&["v"], &|b| {
            b.node("Neg", &["v"], &[name], &[]);
        });
        says(what, &["has the name"]);
        let what = run(&[name], &|b| {
            b.node("Neg", &["v"], &["w"], &[]);
        });
        says(what, &["has the name"]);
    }
}

/// An If over `yes`, 1 or 0, that adds a value of the function or a function's to it.
fn choosing_function(b: &mut ModelBuilder) {
    let mut then = ModelBuilder::new(17);
    then.floats("ten", &[1], &[10.0]);
    then.node("Add", &["twice", "ten"], &["t"], &[]);
    then.output("t", &[-1]);
    let mut other = ModelBuilder::new(17);
    other.node_in("own", "Scaled", &["v"], &["e"], &[]);
    other.output("e", &[-1]);
    let graphs = [
        Attr::Graph("then_branch", &then),
        Attr::Graph("else_branch", &other),
    ];
    let choose = body(|b| {
        b.node("Add", &["v", "v"], &["twice"], &[]);
        b.node("Cast", &["yes"], &["condition"], &to(BOOL));
        b.node("If", &["condition"], &["t"], &graphs);
    });
    b.function("own", "Choose", &["yes", "v"], &["t"], &[], &choose);
}

#[test]
fn an_if_and_a_function_in_one_another() {
    let mut b = calling(&["y", "z"]);
    b.input_of("yes", INT64, None);
    scaled_function(&mut b);
    choosing_function(&mut b);
    // A branch that calls the function with the If: an If in an If, but not in the file.
    let mut branch = ModelBuilder::new(17);
    branch.floats("minus", &[], &[-1.0]);
    branch.node("Mul", &["x", "minus"], &["n"], &[]);
    branch.node_in("own", "Choose", &["yes", "n"], &["inside"], &[]);
    branch.output("inside", &[-1]);
    let graphs = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    b.node_in("own", "Choose", &["yes", "x"], &["y"], &[]);
    b.node("Cast", &["yes"], &["condition"], &to(BOOL));
    b.node("If", &["condition"], &["z"], &graphs);
    let run = |runner: &Runner, yes: i64| {
        let given = [("x", list(&[1.0f32])), ("yes", array(&[], &[yes]))];
        let made = runner.run(&given).unwrap();
        let number = |at: usize| made[at].1.array().unwrap().to_vec::<f32>().unwrap()[0];
        [number(0), number(1)]
    };
    // 2x + 10 or 3x + 1, of 1 and of -1.
    let cpu = with(&b, RunnerOptions::default());
    for _ in 0..2 {
        assert_eq!(run(&cpu, 1), [12.0, 8.0]);
        assert_eq!(run(&cpu, 0), [4.0, -2.0]);
    }
    // The nodes of a function are the call's, also those in its branches.
    let names = [
        "Choose_y",
        "Cast_condition",
        "If_z",
        "Mul_n",
        "Choose_inside",
        "Mul_n",
        "Choose_inside",
    ];
    let named: Vec<String> = cpu.report().into_iter().map(|n| n.name).collect();
    assert_eq!(named, names);
    assert_eq!(places(&cpu), "CCC--CC");
    for device in devices() {
        let runner = on(&b, &device);
        for _ in 0..2 {
            assert_eq!(run(&runner, 1), [12.0, 8.0]);
            assert_eq!(run(&runner, 0), [4.0, -2.0]);
        }
        assert_eq!(places(&runner), "CCC--GC", "{:?}", runner.report());
        for node in runner.report() {
            assert!(
                !node.why.contains('\u{1}') && !node.why.contains("u{1}"),
                "{node:?}"
            );
        }
    }
}

#[test]
fn a_function_has_its_own_operator_set() {
    // The axes are an attribute up to 12, and an input after that.
    let of = |opset: i64, called: bool| {
        let mut old = ModelBuilder::new(opset);
        old.node("ReduceSum", &["v"], &["w"], &[Attr::Ints("axes", &[0])]);
        let mut b = calling(&["y"]);
        b.function("own", "Total", &["v"], &["w"], &[], &old);
        let op = if called { "Total" } else { "Neg" };
        b.node_in(if called { "own" } else { "" }, op, &["x"], &["y"], &[]);
        b
    };
    assert_eq!(floats_of(&of(11, true), &[1.0, 2.0]), [[3.0]]);
    // Without one it has that of the model.
    let what = error_of(&of(17, true));
    assert!(
        what.contains("\"ReduceSum_w\"") && what.contains("axes"),
        "{what}"
    );
    let without = error_of(&of(0, true));
    assert_eq!(without, what);
    for opset in [6, 30] {
        let what = error_of(&of(opset, true));
        let wanted = format!("\"Total_y\" (Total): ONNX operator set {opset}");
        assert!(what.contains(&wanted), "{what}");
        assert_eq!(floats_of(&of(opset, false), &[1.0]), [[-1.0]]);
    }
}

#[test]
fn functions_of_one_name() {
    let add = |b: &mut ModelBuilder, domain: &str, op: &str| {
        let nodes = body(|b| {
            b.node(op, &["v"], &["w"], &[]);
        });
        b.function(domain, "F", &["v"], &["w"], &[], &nodes);
    };
    let mut b = calling(&["a", "b", "c"]);
    b.domain_version("other", 1);
    add(&mut b, "own", "Neg");
    add(&mut b, "own", "Exp");
    b.overload("second");
    add(&mut b, "other", "Abs");
    b.call("own", "F", "", &["x"], &["a"]);
    b.call("own", "F", "second", &["x"], &["b"]);
    b.node_in("other", "F", &["x"], &["c"], &[]);
    assert_eq!(floats_of(&b, &[0.0]), [[0.0], [1.0], [0.0]]);
    assert_eq!(floats_of(&b, &[-2.0])[2], [2.0]);

    b.call("own", "F", "third", &["x"], &["d"]);
    let what = error_of(&b);
    assert!(what.contains("not supported: own.F:third"), "{what}");
    // Nor is it the operator of that name.
    let mut b = calling(&["y"]);
    b.call("", "Relu", "b", &["x"], &["y"]);
    let what = error_of(&b);
    assert!(
        what.contains("not supported: Relu:b (opset 17; nodes Relu_y)"),
        "{what}"
    );
    for domains in [["own", "own"], ["", "ai.onnx"]] {
        let mut b = calling(&["y"]);
        b.node("Neg", &["x"], &["y"], &[]);
        domains.iter().for_each(|domain| add(&mut b, domain, "Neg"));
        let what = error_of(&b);
        assert!(what.contains("two functions \"F\""), "{what}");
    }
}

#[test]
fn what_a_function_lacks_is_named() {
    let mut b = calling(&["y"]);
    let mut branch = ModelBuilder::new(17);
    branch.node("compushady.AttentionBias", &["v"], &["e"], &[]);
    branch.output("e", &[-1]);
    let graphs = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    let mut lacking = ModelBuilder::new(18);
    lacking.node("Nothing", &["v"], &["t"], &[]);
    lacking.node("If", &["t"], &["w"], &graphs);
    b.function("own", "Inner", &["v"], &["w"], &[], &lacking);
    let outer = body(|b| {
        b.node_in("own", "Inner", &["v"], &["w"], &[]);
        b.node_in("own", "Inner", &["w"], &["again"], &[]);
    });
    b.function("own", "Outer", &["v"], &["w"], &[], &outer);
    b.node("Neg", &["x"], &["y"], &[]);
    // Nothing calls them yet.
    assert_eq!(floats_of(&b, &[1.0]), [[-1.0]]);
    b.node_in("own", "Outer", &["x"], &["z"], &[]);
    let what = error_of(&b);
    let bias = "compushady.AttentionBias (opset 18; nodes ";
    assert!(
        what.contains("ONNX operators not supported") && what.contains(bias),
        "{what}"
    );
    assert!(
        what.contains("Nothing (opset 18; nodes Nothing_t)"),
        "{what}"
    );

    // A function does not make one of ours a name for files.
    let mut b = calling(&["y"]);
    let nodes = body(|b| {
        b.node("Neg", &["v"], &["w"], &[]);
    });
    b.function("", "compushady.Same", &["v"], &["w"], &[], &nodes);
    b.node("compushady.Same", &["x"], &["y"], &[]);
    assert!(error_of(&b).contains("not supported: compushady.Same"));
}

/// A second, and more of code that is not optimised.
fn soon() -> std::time::Duration {
    std::time::Duration::from_secs(if cfg!(debug_assertions) { 5 } else { 1 })
}

/// The error of a model that asks for more than it may, which comes soon.
fn refused_soon(b: &ModelBuilder) -> String {
    let model = Model::load(&b.build()).unwrap();
    let start = std::time::Instant::now();
    let error = Runner::new(&model, RunnerOptions::default()).err();
    let took = start.elapsed();
    let what = error.expect("an error").to_string();
    assert!(took < soon(), "{took:?}: {what}");
    what
}

/// Functions `F0` to `F<levels - 1>`, each with `calls` calls of the next one, and a node that
/// calls `F0`. `last` makes the last one, of no inputs and one output.
fn calls_of_calls(
    levels: usize,
    calls: usize,
    last: impl FnOnce(&mut ModelBuilder),
) -> ModelBuilder {
    let mut b = calling(&["y"]);
    for at in 0..levels {
        let next = format!("F{}", at + 1);
        let nodes = body(|b| {
            for call in 0..calls {
                b.node_in("own", &next, &[], &[&format!("w{call}")], &[]);
            }
        });
        b.function("own", &format!("F{at}"), &[], &["w0"], &[], &nodes);
    }
    last(&mut b);
    b.node_in("own", "F0", &[], &["y"], &[]);
    b
}

#[test]
fn functions_that_do_not_end() {
    let mut b = calling(&["y"]);
    let again = body(|b| {
        b.node_in("own", "F", &["v"], &["w"], &[]);
    });
    b.function("own", "F", &["v"], &["w"], &[], &again);
    b.node_in("own", "F", &["x"], &["y"], &[]);
    let what = refused_soon(&b);
    assert!(what.contains("64 deep"), "{what}");

    let one = body(|b| {
        b.node("Constant", &[], &["w"], &[Attr::Float("value_float", 1.0)]);
    });
    let b = calls_of_calls(40, 2, |b| {
        b.function("own", "F40", &[], &["w"], &[], &one);
    });
    let what = refused_soon(&b);
    assert!(what.contains("too many nodes"), "{what}");
    // What a node is made of counts, and what is in a branch.
    let parts = body(|b| {
        b.node(
            "Constant",
            &[],
            &["v"],
            &[Attr::Floats("value_floats", &[1.0])],
        );
        b.node("LayerNormalization", &["v", "v"], &["w"], &[]);
    });
    let b = calls_of_calls(1, 100_000, |b| {
        b.function("own", "F1", &[], &["w"], &[], &parts);
    });
    let what = refused_soon(&b);
    assert!(what.contains("too many nodes"), "{what}");
}

#[test]
fn functions_that_copy_too_much() {
    let too_much = |what: &str, b: ModelBuilder| {
        let error = refused_soon(&b);
        assert!(error.contains("too many bytes"), "{what}: {error}");
    };
    let raw = vec![0u8; 1 << 20];
    let large = |name| Attr::Tensor(name, &[1 << 18], FLOAT, &raw);
    // A million calls of a function with a tensor, in a node and in a branch.
    let constant = body(|b| {
        b.node("Constant", &[], &["w"], &[large("value")]);
    });
    let million = |last: &dyn Fn(&mut ModelBuilder)| calls_of_calls(2, 1000, last);
    too_much(
        "a tensor",
        million(&|b| {
            b.function("own", "F2", &[], &["w"], &[], &constant);
        }),
    );
    let mut branch = ModelBuilder::new(17);
    branch.raw("t", &[1 << 18], FLOAT, &raw).output("t", &[-1]);
    let graphs = [Attr::Graph("then_branch", &branch)];
    let initializer = body(|b| {
        b.node("If", &["c"], &["w"], &graphs);
    });
    too_much(
        "an initializer",
        million(&|b| {
            b.function("own", "F2", &["c"], &["w"], &[], &initializer);
        }),
    );
    let floats = vec![0.0f32; 1 << 18];
    let floats = body(|b| {
        b.node(
            "Constant",
            &[],
            &["w"],
            &[Attr::Floats("value_floats", &floats)],
        );
    });
    too_much(
        "a list",
        million(&|b| {
            b.function("own", "F2", &[], &["w"], &[], &floats);
        }),
    );
    // The default of an attribute, with the calls in the graph itself.
    let short = body(|b| {
        b.node("Constant", &[], &["w"], &[Attr::Of("value", "t", 4)]);
    });
    let mut b = calling(&["y0"]);
    b.function("own", "F", &[], &["w"], &[large("t")], &short);
    for at in 0..2000 {
        b.node_in("own", "F", &[], &[&format!("y{at}")], &[]);
    }
    too_much("a default", b);
    // An attribute of one call, which many nodes have.
    let ints = vec![1i64; 1 << 17];
    let many = body(|b| {
        for at in 0..2000 {
            let of = [Attr::Of("value_ints", "ints", 7)];
            b.node("Constant", &[], &[&format!("w{at}")], &of);
        }
    });
    let mut b = calling(&["y"]);
    b.function("own", "F", &[], &["w0"], &[], &many);
    b.node_in("own", "F", &[], &["y"], &[Attr::Ints("ints", &ints)]);
    too_much("an attribute", b);
    // A long name of the caller.
    let long = "x".repeat(1 << 20);
    let reads = body(|b| {
        for at in 0..2000 {
            b.node("Neg", &["v"], &[&format!("w{at}")], &[]);
        }
    });
    let mut b = calling(&["y"]);
    b.function("own", "F", &["v"], &["w0"], &[], &reads);
    b.node("Neg", &["x"], &[&long], &[]);
    b.node_in("own", "F", &[&long], &["y"], &[]);
    too_much("a name", b);
    // Inputs that every call leaves out cost it nothing.
    let names: Vec<String> = (0..20_000).map(|at| format!("v{at}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let nothing = ModelBuilder::new(17);
    let what = refused_soon(&million(&|b| {
        b.function("own", "F2", &names, &["w"], &[], &nothing);
    }));
    assert!(what.contains("too many nodes"), "{what}");
}

/// Each is looked up once, and not in a list of all the others.
#[test]
fn a_call_of_many_attributes() {
    let names: Vec<String> = (0..30_000).map(|at| format!("a{at}")).collect();
    let given: Vec<Attr> = names.iter().map(|name| Attr::Int(name, 1)).collect();
    let of: Vec<Attr> = names.iter().map(|name| Attr::Of(name, name, 2)).collect();
    let nodes = body(|b| {
        b.node("Neg", &["v"], &["w"], &of);
    });
    let mut b = calling(&["y"]);
    b.function("own", "F", &["v"], &["w"], &given, &nodes);
    b.node_in("own", "F", &["x"], &["y"], &given);
    let model = Model::load(&b.build()).unwrap();
    let start = std::time::Instant::now();
    Runner::new(&model, RunnerOptions::default()).unwrap();
    assert!(start.elapsed() < soon(), "{:?}", start.elapsed());
}

/// Functions with an If in each, of which one branch calls the next. That branch of the last one
/// has the nodes of `innermost`, which make `t` of `v`.
fn nested(levels: usize, innermost: &dyn Fn(&mut ModelBuilder)) -> ModelBuilder {
    let mut b = calling(&["y"]);
    b.input_of("yes", BOOL, None);
    for at in 0..levels {
        let mut then = ModelBuilder::new(17);
        if at + 1 == levels {
            innermost(&mut then);
        } else {
            let next = format!("F{}", at + 1);
            then.node_in("own", &next, &["yes", "v"], &["t"], &[]);
        }
        then.output("t", &[-1]);
        let mut other = ModelBuilder::new(17);
        other.node("Neg", &["v"], &["e"], &[]).output("e", &[-1]);
        let graphs = [
            Attr::Graph("then_branch", &then),
            Attr::Graph("else_branch", &other),
        ];
        let nodes = body(|b| {
            b.node("If", &["yes"], &["w"], &graphs);
        });
        let name = format!("F{at}");
        b.function("own", &name, &["yes", "v"], &["w"], &[], &nodes);
    }
    b.node_in("own", "F0", &["yes", "x"], &["y"], &[]);
    b
}

/// What is in the innermost graph is not gone through again for each one around it.
#[test]
fn many_nodes_in_the_deepest_function() {
    let read = |what: &str, b: ModelBuilder| {
        let model = Model::load(&b.build()).unwrap();
        let start = std::time::Instant::now();
        let error = Runner::new(&model, RunnerOptions::default()).err();
        let took = start.elapsed();
        assert!(took < soon(), "{what}: {took:?}");
        error.map(|e| e.to_string())
    };
    let nodes = nested(62, &|b| {
        for at in 0..100_000 {
            b.node("Neg", &["v"], &[&format!("n{at}")], &[]);
        }
        b.node("Neg", &["v"], &["t"], &[]);
    });
    assert_eq!(read("nodes", nodes), None);
    let mut inputs = nested(62, &|b| {
        for at in 0..40 {
            b.node_in("own", "Wide", &["v"], &[&format!("n{at}")], &[]);
        }
        b.node("Neg", &["v"], &["t"], &[]);
    });
    let wide = body(|b| {
        b.node("Sum", &["v"; 20_000], &["w"], &[]);
    });
    inputs.function("own", "Wide", &["v"], &["w"], &[], &wide);
    assert_eq!(read("inputs", inputs), None);
    // Names that nothing writes are looked for in all the graphs around: that is counted.
    let names: Vec<String> = (0..20).map(|at| format!("{at}").repeat(20_000)).collect();
    let mut lost = nested(62, &|b| {
        b.node_in("own", "Many", &["v"], &["t"], &[]);
    });
    let many = body(|b| {
        for call in 0..100 {
            b.node_in("own", "Lost", &["v"], &[&format!("w{call}")], &[]);
        }
    });
    lost.function("own", "Many", &["v"], &["w0"], &[], &many);
    let reads = body(|b| {
        for (at, name) in names.iter().enumerate() {
            b.node("Neg", &[name], &[&format!("n{at}")], &[]);
        }
    });
    lost.function("own", "Lost", &["v"], &["n0"], &[], &reads);
    let what = read("long names", lost).expect("an error");
    assert!(what.contains("too many bytes"), "{what}");
    let lost = nested(62, &|b| {
        for at in 0..40_000 {
            b.node("Neg", &[&format!("l{at}")], &[&format!("n{at}")], &[]);
        }
        b.node("Neg", &["v"], &["t"], &[]);
    });
    let what = read("names", lost).expect("an error");
    assert!(what.contains("too many names"), "{what}");
}

/// A wide node costs little in the file, but each call of its function makes all its names.
#[test]
fn functions_that_make_too_many_names() {
    let names: Vec<String> = (0..20_000).map(|at| format!("n{at}")).collect();
    let distinct: Vec<&str> = names.iter().map(String::as_str).collect();
    for (what, names) in [("distinct", distinct), ("one", vec!["v"; 20_000])] {
        let sum = body(|b| {
            b.node("Sum", &names, &["w"], &[]);
        });
        let calls = |b: &mut ModelBuilder, x: &str| {
            for at in 0..1600 {
                b.node_in("own", "Wide", &[x], &[&format!("w{at}")], &[]);
            }
        };
        let mut graph = calling(&["w0"]);
        calls(&mut graph, "x");
        let mut branch = ModelBuilder::new(17);
        calls(&mut branch, "x");
        branch.output("w0", &[-1]);
        let graphs = [
            Attr::Graph("then_branch", &branch),
            Attr::Graph("else_branch", &branch),
        ];
        let mut in_a_branch = calling(&["y"]);
        in_a_branch.input_of("yes", BOOL, None);
        in_a_branch.node("If", &["yes"], &["y"], &graphs);
        let in_a_function = nested(1, &|b| {
            calls(b, "v");
            b.node("Neg", &["v"], &["t"], &[]);
        });
        let places = [
            ("graph", graph),
            ("branch", in_a_branch),
            ("function", in_a_function),
        ];
        for (place, mut b) in places {
            b.function("own", "Wide", &["v"], &["w"], &[], &sum);
            let error = refused_soon(&b);
            let wanted = "too many names";
            assert!(error.contains(wanted), "{what}, {place}: {error}");
        }
    }
}

/// Attributes that the calls leave out, and a domain of a million letters.
#[test]
fn functions_that_look_too_much_up() {
    let of: Vec<Attr> = (0..30_000).map(|_| Attr::Of("a", "left_out", 2)).collect();
    let refers = body(|b| {
        b.node("Neg", &["v"], &["w"], &of);
    });
    let long = "d".repeat(1 << 20);
    let calls = body(|b| {
        b.node_in(&long, "G", &["v"], &["w"], &[]);
    });
    let one = body(|b| {
        b.node("Neg", &["v"], &["w"], &[]);
    });
    for (what, last) in [("references", &refers), ("a domain", &calls)] {
        let b = calls_of_calls(2, 400, |b| {
            b.function("own", "F2", &["v"], &["w"], &[], last);
            b.function(&long, "G", &["v"], &["w"], &[], &one);
        });
        let error = refused_soon(&b);
        assert!(error.contains("too many bytes"), "{what}: {error}");
    }
}

/// One default for each attribute: each call goes over all of them.
#[test]
fn defaults_of_one_name() {
    let one = body(|b| {
        b.node(
            "Constant",
            &[],
            &["w"],
            &[Attr::Of("value_float", "a", FLOAT)],
        );
    });
    let default = || Attr::Float("a", 1.0);
    let many: Vec<Attr> = (0..10_000).map(|_| default()).collect();
    let b = calls_of_calls(2, 360, |b| {
        b.function("own", "F2", &[], &["w"], &many, &one);
    });
    let wanted = "function \"F2\" has two attributes \"a\"";
    let error = refused_soon(&b);
    assert!(error.contains(wanted), "{error}");
    // An attribute has a default or none, not both.
    let with_names = |names: &[&str]| {
        calls_of_calls(1, 1, |b| {
            b.function("own", "F1", &[], &["w"], &[default()], &one);
            names.iter().for_each(|name| {
                b.function_attribute(name);
            });
        })
    };
    let error = error_of(&with_names(&["b", "a"]));
    assert!(
        error.contains("function \"F1\" has two attributes \"a\""),
        "{error}"
    );
    let runner = with(&with_names(&["b", "c"]), RunnerOptions::default());
    let made = runner.run(&[("x", list(&[0.0f32]))]).unwrap();
    assert_eq!(made[0].1.array().unwrap().to_vec::<f32>().unwrap(), [1.0]);
    // Nothing calls this one.
    let mut b = calling(&["y"]);
    b.function("own", "F", &[], &["w"], &[default(), default()], &one);
    b.node("Neg", &["x"], &["y"], &[]);
    assert_eq!(floats_of(&b, &[1.0]), [[-1.0]]);
}

#[test]
fn outputs_that_many_calls_leave_out() {
    let empty = vec![""; 200_000];
    let names: Vec<String> = (0..200_000).map(|at| format!("o{at}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let calls = body(|b| {
        b.node_in("own", "G", &[], &empty, &[]);
    });
    let one = body(|b| {
        b.node("Constant", &[], &["w"], &[Attr::Float("value_float", 1.0)]);
    });
    let b = calls_of_calls(2, 250, |b| {
        b.function("own", "F2", &[], &["w"], &[], &calls);
        b.function("own", "G", &[], &names, &[], &one);
    });
    let error = refused_soon(&b);
    assert!(error.contains("too many names"), "{error}");
}

#[test]
fn a_function_that_a_model_calls_often() {
    let chain = body(|b| {
        b.node(
            "Constant",
            &[],
            &["one"],
            &[Attr::Float("value_float", 1.0)],
        );
        b.node("Add", &["v", "one"], &["n0"], &[]);
        for at in 0..48 {
            let op = ["Neg", "Identity"][at % 2];
            b.node(op, &[&format!("n{at}")], &[&format!("n{}", at + 1)], &[]);
        }
    });
    let mut b = calling(&["y2000"]);
    b.function("own", "Chain", &["v"], &["n48"], &[], &chain);
    b.node("Identity", &["x"], &["y0"], &[]);
    for at in 0..2000 {
        let (from, to) = (format!("y{at}"), format!("y{}", at + 1));
        b.node_in("own", "Chain", &[&from], &[&to], &[]);
    }
    // 24 times negated is not negated.
    assert_eq!(floats_of(&b, &[1.0, -3.0]), [[2001.0, 1997.0]]);
}

/// A value lives until the last branch that reads it, whatever the branch itself writes.
#[test]
fn values_that_a_branch_reads_of_the_graph_around_it() {
    let mut writes_it_too = ModelBuilder::new(17);
    writes_it_too.node("Neg", &["a"], &["n"], &[]);
    writes_it_too.node("Exp", &["n"], &["a"], &[]);
    writes_it_too.output("a", &[-1]);
    let mut only_gives_it = ModelBuilder::new(17);
    only_gives_it.output("c", &[-1]);
    let graphs = [
        Attr::Graph("then_branch", &writes_it_too),
        Attr::Graph("else_branch", &only_gives_it),
    ];
    let mut b = calling(&["y"]);
    b.input_of("yes", BOOL, None);
    b.node("Neg", &["x"], &["a"], &[]);
    b.node("Abs", &["x"], &["c"], &[]);
    b.node("If", &["yes"], &["y"], &graphs);
    let run = |runner: &Runner, yes: bool| {
        let given = [("x", list(&[0.0f32, 2.0])), ("yes", array(&[], &[yes]))];
        let made = runner.run(&given).unwrap();
        made[0].1.array().unwrap().to_vec::<f32>().unwrap()
    };
    let cpu = with(&b, RunnerOptions::default());
    // Of exp(x) the first number is exact.
    assert_eq!(run(&cpu, true)[0], 1.0);
    assert!((run(&cpu, true)[1] - 2.0f32.exp()).abs() < 1e-5);
    assert_eq!(run(&cpu, false), [0.0, 2.0]);
    for device in devices() {
        let runner = on(&b, &device);
        for _ in 0..2 {
            assert!((run(&runner, true)[1] - 2.0f32.exp()).abs() < 1e-4);
            assert_eq!(run(&runner, false), [0.0, 2.0]);
        }
    }
}

/// A browser gives a thread this much of a stack.
#[test]
fn the_deepest_functions_need_little_stack() {
    let nested = |levels: usize| {
        nested(levels, &|b| {
            b.node("Exp", &["v"], &["t"], &[]);
        })
    };
    let what = error_of(&nested(65));
    assert!(what.contains("64 deep"), "{what}");
    let b = nested(64);
    let model = Model::load(&b.build()).unwrap();
    let run = |device: Option<&Device>| {
        let options = RunnerOptions::default().gpu_work(0);
        let options = match device {
            Some(device) => options.device(device),
            None => options,
        };
        let runner = Runner::new(&model, options).unwrap();
        for yes in [true, false] {
            let given = [("x", list(&[0.0f32])), ("yes", array(&[], &[yes]))];
            let made = runner.run(&given).unwrap();
            let y = made[0].1.array().unwrap().to_vec::<f32>().unwrap();
            assert_eq!(y, [if yes { 1.0 } else { 0.0 }]);
        }
    };
    let on_a_small_stack = |device: Option<&Device>| {
        std::thread::scope(|scope| {
            let thread = std::thread::Builder::new().stack_size(1 << 20);
            let ran = thread.spawn_scoped(scope, || run(device)).unwrap();
            ran.join().unwrap();
        });
    };
    on_a_small_stack(None);
    devices().for_each(|device| on_a_small_stack(Some(&*device)));
}

/// As `damaged_files` of `onnx_suite`, whose models have no functions.
#[test]
fn damaged_functions() {
    let mut b = calling(&["y", "z"]);
    b.input_of("yes", INT64, None);
    scaled_function(&mut b);
    choosing_function(&mut b);
    let outer = body(|b| {
        b.node_in(
            "own",
            "Scaled",
            &["v"],
            &["s"],
            &[Attr::Of("by", "by", FLOAT)],
        );
        b.node_in("own", "Choose", &["yes", "s"], &["w"], &[]);
        b.node("LayerNormalization", &["w", "v"], &["n"], &[]);
    });
    b.function("own", "Outer", &["yes", "v"], &["w", "n"], &[], &outer);
    b.overload("one");
    b.call("own", "Outer", "one", &["yes", "x"], &["y", "z"]);
    let whole = b.build();
    let given = [("x", list(&[1.0f32, 2.0])), ("yes", array(&[], &[1i64]))];
    let run = |bytes: &[u8]| {
        let options = RunnerOptions::default().memory(1 << 24);
        let runner = Model::load(bytes).and_then(|model| Runner::new(&model, options));
        runner.and_then(|runner| runner.run(&given))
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
        ran += usize::from(made.unwrap_or_else(|_| panic!("byte {at} as {} panics", bytes[at])));
    }
    assert!((200..1900).contains(&ran), "{ran} ran");
}

/// The mask that exporters write: 0 or minus infinity, by a condition of the caller.
#[test]
fn a_mask_of_zeros_and_infinities_is_in_the_island() {
    let mut b = ModelBuilder::new(13);
    b.input("scores", &[-1, 2, 3, 3])
        .input_of("mask", BOOL, None);
    b.output("y", &[-1, 2, 3, 3]);
    b.floats("zero", &[], &[0.0])
        .floats("none", &[], &[f32::NEG_INFINITY]);
    b.node("Where", &["mask", "zero", "none"], &["bias"], &[]);
    b.node("Add", &["scores", "bias"], &["masked"], &[]);
    b.node("Softmax", &["masked"], &["y"], &[Attr::Int("axis", -1)]);
    let causal: Vec<bool> = (0..9).map(|i| i % 3 <= i / 3).collect();
    let given = [
        ("scores", array(&[2, 2, 3, 3], &around(0.0, 36))),
        ("mask", array(&[3, 3], &causal)),
    ];
    expect(&b, &given, "GGG");
    for device in devices() {
        let runner = on(&b, &device);
        let y = runner.run(&given).unwrap();
        assert_eq!(runner.compiled(), 1);
        let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
        let mut hidden = y.iter().enumerate().filter(|(i, _)| !causal[i % 9]);
        assert!(hidden.all(|(_, v)| *v == 0.0), "{y:?}");
        // The first query sees one key.
        assert!((y[0] - 1.0).abs() < 1e-6, "{y:?}");
    }
}

/// Little work before the masks is a reason of its own.
#[test]
fn a_small_attention_with_masks_and_the_usual_work() {
    let mut b = ModelBuilder::new(23);
    b.input("x", &[2, 4, 8]).output("y", &[2, 4, 8]);
    let heads = [
        Attr::Int("q_num_heads", 2),
        Attr::Int("kv_num_heads", 2),
        Attr::Int("is_causal", 1),
    ];
    b.node("Attention", &["x", "x", "x"], &["y"], &heads);
    let given = [("x", array(&[2, 4, 8], &around(0.0, 64)))];
    for device in devices() {
        let runner = with(&b, RunnerOptions::default().device(&device));
        check(&runner, &b, &given);
        assert_eq!(places(&runner), "C");
        let why = &runner.report()[0].why;
        assert!(why.contains("too little work for the GPU: "), "{why}");
    }
}

/// One token after another through a block. A past that grows is a new set of shapes in every run,
/// for what is around the Attention too; a cache of one size is not.
#[test]
fn a_past_that_grows_and_a_cache_that_does_not() {
    const LENGTH: usize = 12;
    let block = |past: bool| {
        let mut b = ModelBuilder::new(24);
        b.input("x", &[1, 1, 8]).output("y", &[1, 1, 8]);
        b.input("k", &[1, 2, -1, 4]).input("v", &[1, 2, -1, 4]);
        b.floats("scale", &[8], &[1.0; 8]);
        b.floats("w", &[8, 8], &around(0.0, 64));
        b.node("LayerNormalization", &["x", "scale"], &["n"], &[]);
        b.node("MatMul", &["n", "w"], &["q"], &[]);
        b.ints("split", &[4], &[1, 1, 2, 4]);
        b.node("Reshape", &["q", "split"], &["parts"], &[]);
        let perm = [Attr::Ints("perm", &[0, 2, 1, 3])];
        b.node("Transpose", &["parts"], &["heads"], &perm);
        if past {
            b.output("key", &[1, 2, -1, 4])
                .output("value", &[1, 2, -1, 4]);
            let inputs = ["heads", "heads", "heads", "", "k", "v"];
            let causal = [Attr::Int("is_causal", 1)];
            b.node("Attention", &inputs, &["a", "key", "value"], &causal);
        } else {
            b.input_of("count", INT64, None);
            let inputs = ["heads", "k", "v", "", "", "", "count"];
            b.node("Attention", &inputs, &["a"], &[]);
        }
        b.node("Transpose", &["a"], &["back"], &perm);
        b.ints("join", &[3], &[1, 1, 8]);
        b.node("Reshape", &["back", "join"], &["joined"], &[]);
        b.node("Add", &["x", "joined"], &["r"], &[]);
        b.node("RMSNormalization", &["r", "scale"], &["y"], &[]);
        b
    };
    let x = |step: usize| array(&[1, 1, 8], &around(step as f32 / 8.0, 8));
    for device in devices() {
        let b = block(true);
        let (runner, cpu) = (on(&b, &device), with(&b, RunnerOptions::default()));
        let mut past = [1.0, 2.0].map(|at| array(&[1, 2, 1, 4], &around(at, 8)));
        for step in 0..LENGTH {
            let given = [
                ("x", x(step)),
                ("k", past[0].clone()),
                ("v", past[1].clone()),
            ];
            let made = runner.run(&given).unwrap();
            assert_close(&made, &cpu.run(&given).unwrap());
            past = [made[1].1.clone(), made[2].1.clone()];
            let (wanted, compiled) = match step < 8 {
                true => ("GGGGCGGGG", 2 * (step as u64 + 1)),
                false => ("CCCCCCCCC", 16),
            };
            let report = runner.report();
            assert_eq!(places(&runner), wanted, "run {step}: {report:?}");
            assert_eq!(runner.compiled(), compiled, "run {step}");
        }
        let why = &runner.report()[0].why;
        assert!(why.contains("its shapes change with every run"), "{why}");

        let b = block(false);
        let (runner, cpu) = (on(&b, &device), with(&b, RunnerOptions::default()));
        for step in 0..LENGTH {
            let given = [
                ("x", x(step)),
                ("k", array(&[1, 2, LENGTH, 4], &around(1.0, LENGTH * 8))),
                ("v", array(&[1, 2, LENGTH, 4], &around(2.0, LENGTH * 8))),
                ("count", list(&[step as i64 + 1])),
            ];
            assert_close(&runner.run(&given).unwrap(), &cpu.run(&given).unwrap());
            let report = runner.report();
            assert_eq!(places(&runner), "GGGGCGGGG", "run {step}: {report:?}");
        }
        assert_eq!(runner.compiled(), 2);
    }
}

/// A block of a transformer: only the masks of its Attention cut it.
#[test]
fn a_transformer_block_is_two_islands() {
    let mut b = ModelBuilder::new(23);
    b.input("x", &[2, 4, 8]).output("y", &[2, 4, 8]);
    b.floats("scale", &[8], &[1.0; 8])
        .floats("bias", &[8], &[0.5; 8]);
    let w: Vec<f32> = (0..64).map(|i| (i % 7) as f32 * 0.1 - 0.3).collect();
    b.floats("w", &[8, 8], &w);
    b.node("LayerNormalization", &["x", "scale", "bias"], &["n"], &[]);
    for name in ["q", "k", "v"] {
        b.node("MatMul", &["n", "w"], &[name], &[]);
    }
    let heads = [
        Attr::Int("q_num_heads", 2),
        Attr::Int("kv_num_heads", 2),
        Attr::Int("is_causal", 1),
    ];
    b.node("Attention", &["q", "k", "v"], &["a"], &heads);
    b.node("Add", &["x", "a"], &["r"], &[]);
    b.node("RMSNormalization", &["r", "scale"], &["y"], &[]);
    let x: Vec<f32> = (0..64).map(|i| (i * 37 % 64) as f32 / 16.0 - 2.0).collect();
    let input = [("x", array(&[2, 4, 8], &x))];
    let expected = with(&b, RunnerOptions::default()).run(&input).unwrap();
    for device in devices() {
        let runner = on(&b, &device);
        for _ in 0..2 {
            let made = runner.run(&input).unwrap();
            let (made, wanted) = (made[0].1.array().unwrap(), expected[0].1.array().unwrap());
            let pairs = made
                .to_vec::<f32>()
                .unwrap()
                .into_iter()
                .zip(wanted.to_vec::<f32>().unwrap());
            pairs.for_each(|(a, e)| assert!((a - e).abs() < 1e-4, "{a} {e}"));
        }
        assert_eq!(runner.compiled(), 2);
        let report = runner.report().into_iter();
        let cpu: Vec<_> = report.filter(|n| n.place == Place::Cpu).collect();
        assert_eq!(cpu.len(), 1);
        assert_eq!(cpu[0].operator, "Attention");
        assert_eq!(cpu[0].why, "its masks are made on the CPU");
    }
}

/// Runs it with a stack as small as a browser gives a thread.
fn on_a_small_stack(run: impl FnOnce() + Send + 'static) {
    let small = std::thread::Builder::new().stack_size(1 << 20);
    small.spawn(run).unwrap().join().unwrap();
}

/// A model of `count` graphs in one another, each the attribute of a node `op`; `in_function`:
/// those are in the body of a function. Written from its end, as the lengths come first.
fn very_deep(op: &str, count: usize, in_function: bool) -> Vec<u8> {
    fn varint(back: &mut Vec<u8>, mut value: usize) {
        let mut bytes = Vec::new();
        while value >= 0x80 {
            bytes.push(value as u8 | 0x80);
            value >>= 7;
        }
        bytes.push(value as u8);
        back.extend(bytes.iter().rev());
    }
    /// Makes what was written after the first `from` bytes a field.
    fn field(back: &mut Vec<u8>, number: usize, from: usize) {
        varint(back, back.len() - from);
        varint(back, number << 3 | 2);
    }
    let mut back = Vec::new();
    for depth in (0..count).rev() {
        field(&mut back, 6, 0); // AttributeProto.g
        field(&mut back, 5, 0); // NodeProto.attribute
        let end = back.len();
        back.extend(op.bytes().rev());
        field(&mut back, 4, end); // NodeProto.op_type
        // GraphProto.node or FunctionProto.node
        field(&mut back, if in_function && depth == 0 { 7 } else { 1 }, 0);
    }
    field(&mut back, if in_function { 25 } else { 7 }, 0);
    back.reverse();
    // The operator set, and an empty graph beside the function.
    back.extend([0x42, 2, 0x10, 21]);
    if in_function {
        back.extend([0x3a, 0]);
    }
    back
}

#[test]
fn a_file_of_very_many_graphs_in_one_another() {
    for op in ["If", "NoSuch"] {
        for in_function in [false, true] {
            on_a_small_stack(move || {
                Model::load(&very_deep(op, 64, in_function)).unwrap();
                for count in [65, 100_000] {
                    let error = Model::load(&very_deep(op, count, in_function)).err();
                    let error = error.expect("too many graphs");
                    assert!(matches!(error, Error::Unsupported(_)), "{error}");
                    let what = error.to_string();
                    assert!(what.contains("more than 64 deep"), "{what}");
                    // A node without a name and outputs, whose operator comes before the graph.
                    let node = format!("ONNX node \"{op}:\" ({op}): ");
                    assert!(what.contains(&node), "{what}");
                    assert_eq!(what.matches("ONNX node").count(), 1, "{what}");
                }
            });
        }
    }
}

/// The fields of a message come in any order.
#[test]
fn too_many_graphs_before_the_name_of_their_node() {
    let field = |number: u8, bytes: &[u8]| {
        // A length of two bytes, also if one would do.
        let length = [bytes.len() as u8 | 0x80, (bytes.len() >> 7) as u8];
        [&[number << 3 | 2], &length[..], bytes].concat()
    };
    let mut graph = Vec::new();
    for depth in (0..65).rev() {
        let graphs = field(5, &field(6, &graph));
        let name = field(3, format!("n{depth}").as_bytes());
        graph = field(1, &[graphs, name, field(4, b"If")].concat());
    }
    let model = [field(7, &graph), field(8, &[0x10, 21])].concat();
    let what = Model::load(&model).err().expect("an error").to_string();
    assert!(
        what.contains("ONNX node \"n64\" (If): ONNX graphs"),
        "{what}"
    );
    assert_eq!(what.matches("ONNX node").count(), 1, "{what}");
}

/// As many graphs as the functions make of them, not as the file has.
#[test]
fn functions_with_an_if_each() {
    let of = |levels: usize| {
        nested(levels, &|b| {
            b.node("Exp", &["v"], &["t"], &[]);
        })
    };
    // 64 run: `the_deepest_functions_need_little_stack`. One more graph, but no more functions.
    let mut b = of(64);
    let mut branch = ModelBuilder::new(17);
    branch.node_in("own", "F0", &["yes", "x"], &["w"], &[]);
    branch.output("w", &[-1]);
    let graphs = [
        Attr::Graph("then_branch", &branch),
        Attr::Graph("else_branch", &branch),
    ];
    b.node("If", &["yes"], &["z"], &graphs).output("z", &[-1]);
    let what = error_of(&b);
    assert!(what.contains("graphs inside of one another"), "{what}");
    assert!(what.contains("more than 64 deep"), "{what}");
    let what = error_of(&of(65));
    assert!(what.contains("more than 64 deep"), "{what}");
}

/// Adds an If over `condition`, with a graph that gives `to` for each way.
fn choose(
    b: &mut ModelBuilder,
    condition: &str,
    to: &str,
    then: &ModelBuilder,
    other: &ModelBuilder,
) {
    let graphs = [
        Attr::Graph("then_branch", then),
        Attr::Graph("else_branch", other),
    ];
    b.node("If", &[condition], &[to], &graphs);
}

fn graph_of(output: &str, nodes: impl FnOnce(&mut ModelBuilder)) -> ModelBuilder {
    let mut b = body(nodes);
    b.output(output, &[-1]);
    b
}

/// Three graphs in one another over `p`, `q` and `r`. The last reads a value of each around it.
fn three_levels() -> ModelBuilder {
    let third = graph_of("l3", |b| {
        b.node("Sum", &["a", "b", "c", "hidden"], &["l3"], &[]);
    });
    let no_third = graph_of("m3", |b| {
        b.node("Sub", &["x", "a"], &["m3"], &[]);
    });
    let second = graph_of("l2", |b| {
        b.node("Mul", &["b", "x"], &["c"], &[]);
        // Of its own, and the one around it is still that after the If.
        b.node("Abs", &["b"], &["hidden"], &[]);
        choose(b, "r", "l2", &third, &no_third);
    });
    let no_second = graph_of("m2", |b| {
        b.node("Neg", &["hidden"], &["m2"], &[]);
    });
    let first = graph_of("l1", |b| {
        b.node("Add", &["x", "x"], &["b"], &[]);
        choose(b, "q", "i1", &second, &no_second);
        b.node("Add", &["i1", "hidden"], &["l1"], &[]);
    });
    let no_first = graph_of("m1", |b| {
        b.node("Neg", &["x"], &["m1"], &[]);
    });
    let mut b = calling(&["y"]);
    for name in ["p", "q", "r"] {
        b.input_of(name, BOOL, None);
    }
    // Only the third graph reads it.
    b.node("Mul", &["x", "x"], &["a"], &[]);
    b.node("Sub", &["x", "a"], &["hidden"], &[]);
    choose(&mut b, "p", "y", &first, &no_first);
    b
}

#[test]
fn a_graph_reads_those_of_all_the_graphs_around_it() {
    let b = three_levels();
    let run = |runner: &Runner, [p, q, r]: [bool; 3]| {
        let flag = |yes: bool| array(&[], &[yes]);
        let given = [
            ("x", list(&[3.0f32])),
            ("p", flag(p)),
            ("q", flag(q)),
            ("r", flag(r)),
        ];
        let made = runner.run(&given).unwrap();
        made[0].1.array().unwrap().to_vec::<f32>().unwrap()[0]
    };
    // x 3, a 9, hidden -6 outside; b 6; c 18, hidden 6 inside.
    let cases = [
        ([true, true, true], 9.0 + 6.0 + 18.0 + 6.0 - 6.0),
        ([true, true, false], 3.0 - 9.0 - 6.0),
        ([true, false, true], 6.0 - 6.0),
        ([false, true, true], -3.0),
    ];
    let cpu = with(&b, RunnerOptions::default());
    for (flags, wanted) in cases {
        assert_eq!(run(&cpu, flags), wanted, "{flags:?}");
    }
    for device in devices() {
        let runner = on(&b, &device);
        for _ in 0..2 {
            for (flags, wanted) in cases {
                assert_eq!(run(&runner, flags), wanted, "{flags:?}");
            }
        }
    }
}

#[test]
fn a_report_has_the_nodes_of_the_inner_graphs() {
    let runner = with(&three_levels(), RunnerOptions::default());
    let named: Vec<String> = runner.report().into_iter().map(|n| n.name).collect();
    // Those of a graph, then those of the graphs of its nodes.
    let names = [
        "Mul_a",
        "Sub_hidden",
        "If_y", // the model
        "Add_b",
        "If_i1",
        "Add_l1", // the first
        "Mul_c",
        "Abs_hidden",
        "If_l2", // the second
        "Sum_l3",
        "Sub_m3",
        "Neg_m2",
        "Neg_m1",
    ];
    assert_eq!(named, names);
    assert_eq!(places(&runner), "-------------");
    let cases = [
        ([true, true, true], "CCCCCCCCCC---"),
        ([true, true, false], "CCCCCCCCC-C--"),
        ([true, false, true], "CCCCCC-----C-"),
        ([false, true, true], "CCC---------C"),
    ];
    for (flags, wanted) in cases {
        let [p, q, r] = flags.map(|yes| array(&[], &[yes]));
        let given = [("x", list(&[3.0f32])), ("p", p), ("q", q), ("r", r)];
        runner.run(&given).unwrap();
        assert_eq!(places(&runner), wanted, "{flags:?}");
    }
    for device in devices() {
        let options = RunnerOptions::default().device(&device).gpu_work(0);
        let runner = with(&three_levels(), options);
        let yes = || array(&[], &[true]);
        let given = [
            ("x", list(&[3.0f32])),
            ("p", yes()),
            ("q", yes()),
            ("r", array(&[], &[false])),
        ];
        runner.run(&given).unwrap();
        let report = runner.report();
        let place = |name: &str| report.iter().find(|n| n.name == name).unwrap().place;
        // In the second graph and in the third.
        for name in ["Mul_c", "Sub_m3"] {
            assert_eq!(place(name), Place::Gpu, "{name}: {report:?}");
        }
        for name in ["Sum_l3", "Neg_m2", "Neg_m1"] {
            assert_eq!(place(name), Place::Nowhere, "{name}: {report:?}");
        }
    }
}

/// Each graph between a value and who reads it has the name again.
#[test]
fn many_names_through_many_graphs() {
    let names: Vec<String> = (0..100_000).map(|at| format!("n{at}")).collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut inner = graph_of("y0", |b| {
        b.node("Sum", &names, &["y0"], &[]);
    });
    let other = graph_of("other", |b| {
        b.node("Neg", &["x"], &["other"], &[]);
    });
    for depth in 1..64 {
        let to = format!("y{depth}");
        inner = graph_of(&to, |b| choose(b, "yes", &to, &inner, &other));
    }
    let mut b = calling(&["y"]);
    b.bools("yes", &[], &[true]);
    choose(&mut b, "yes", "y", &inner, &other);
    let what = refused_soon(&b);
    assert!(what.contains("too many names"), "{what}");
}

#[test]
fn a_missing_operator_of_the_innermost_graph() {
    let of = |op: &str| {
        let inner = graph_of("l2", |b| {
            b.node(op, &["x"], &["l2"], &[]);
        });
        let same = graph_of("m2", |b| {
            b.node("Neg", &["x"], &["m2"], &[]);
        });
        let middle = graph_of("l1", |b| choose(b, "yes", "l1", &same, &inner));
        let mut b = calling(&["y"]);
        b.bools("yes", &[], &[true]);
        choose(&mut b, "yes", "y", &middle, &same);
        b
    };
    with(&of("Neg"), RunnerOptions::default());
    let what = error_of(&of("NoSuch"));
    assert!(what.contains("ONNX operators not supported"), "{what}");
    assert!(
        what.contains("NoSuch (opset 17; nodes NoSuch_l2)"),
        "{what}"
    );
}

/// ONNX gives the graphs of an If no inputs. Nothing fills one: a value of its name of a graph
/// further out must not be taken for it.
#[test]
fn a_branch_takes_no_inputs() {
    let mut inner = graph_of("w", |b| {
        b.node("Identity", &["v"], &["w"], &[]);
    });
    inner.input("v", &[-1]);
    let middle = graph_of("u", |b| {
        b.node("Abs", &["x"], &["v"], &[]);
        choose(b, "yes", "u", &inner, &inner);
    });
    let mut b = calling(&["y", "v"]);
    b.bools("yes", &[], &[true]);
    b.node("Neg", &["x"], &["v"], &[]);
    choose(&mut b, "yes", "y", &middle, &middle);
    let runner = with(&b, RunnerOptions::default());
    let made = runner.run(&[("x", list(&[2.0f32]))]);
    let error = made.expect_err("an input that nothing gives");
    assert!(matches!(error, Error::Value(_)), "{error}");
    let what = error.to_string();
    assert!(
        what.contains("\"If_u\" (If)") && what.contains("inputs"),
        "{what}"
    );
}

/// Each operator that became one of the GPU's, with all its attributes, against the CPU.
#[test]
fn small_operators_on_the_gpu() {
    let x: Vec<f32> = (0..24).map(|i| (i * 7 % 24) as f32 * 0.37 - 4.1).collect();
    // Halves, equal ones and zeros.
    let z: Vec<f32> = (0..24).map(|i| (i * 5 % 9) as f32 * 0.5 - 2.0).collect();
    let unit: Vec<f32> = z.iter().map(|v| v / 2.1).collect();
    let above: Vec<f32> = x.iter().map(|v| v.abs() + 1.0).collect();
    let given = [
        ("x", array(&[2, 3, 4], &x)),
        ("z", array(&[2, 3, 4], &z)),
        ("unit", array(&[2, 3, 4], &unit)),
        ("above", array(&[2, 3, 4], &above)),
        ("row", array(&[4], &[0.25f32, -1.0, 2.0, -0.5])),
        ("column", array(&[3, 1], &[1.0f32, -0.5, 0.0])),
        (
            "n",
            array(&[2, 3, 4], &(0..24).map(|i| i % 5).collect::<Vec<i64>>()),
        ),
        ("i", array(&[4], &[3i64, 0, 2, 1])),
        ("j", array(&[4], &[1i32, 0, -7, i32::MAX])),
        // Longer than an Equal that is built in.
        ("xl", array(&[4, 3, 4], &x.repeat(2))),
        ("zl", array(&[4, 3, 4], &z.repeat(2))),
        (
            "nl",
            array(&[4, 3, 4], &(0..48).map(|i| i % 5).collect::<Vec<i64>>()),
        ),
        ("jl", array(&[40], &[1i32, 0, -7, i32::MAX].repeat(10))),
        // Axes of reductions.
        ("last", list(&[-1i64])),
        ("two", list(&[0i64, 2])),
    ];
    let f = Attr::Float;
    let mut cases: Vec<(&str, Vec<&str>, Vec<Attr>)> = Vec::new();
    for op in [
        "Abs",
        "Neg",
        "Sign",
        "Ceil",
        "Floor",
        "Round",
        "Softsign",
        "Sin",
        "Cos",
        "Tan",
        "Atan",
        "Sinh",
        "Cosh",
        "Asinh",
        "Expm1",
        "Mish",
        "Gelu",
        "Selu",
        "Celu",
        "Swish",
        "ThresholdedRelu",
        "Shrink",
    ] {
        cases.push((op, vec!["x"], vec![]));
        cases.push((op, vec!["z"], vec![]));
    }
    for op in ["Asin", "Acos", "Atanh", "Log1p"] {
        cases.push((op, vec!["unit"], vec![]));
    }
    cases.push(("Acosh", vec!["above"], vec![]));
    cases.push(("Gelu", vec!["x"], vec![Attr::Str("approximate", "tanh")]));
    cases.push(("Selu", vec!["x"], vec![f("alpha", 0.5), f("gamma", -2.0)]));
    cases.push(("Celu", vec!["x"], vec![f("alpha", 2.5)]));
    cases.push(("Swish", vec!["x"], vec![f("alpha", -0.7)]));
    cases.push(("ThresholdedRelu", vec!["z"], vec![f("alpha", -0.5)]));
    cases.push(("Shrink", vec!["z"], vec![f("bias", 0.3), f("lambd", 1.0)]));
    for (op, count) in [
        ("Sum", 2),
        ("Sum", 4),
        ("Mean", 3),
        ("Mean", 1),
        ("Max", 4),
        ("Min", 3),
    ] {
        cases.push((op, ["row", "x", "column", "z"][..count].to_vec(), vec![]));
    }
    cases.push(("PRelu", vec!["x", "row"], vec![]));
    cases.push(("PRelu", vec!["z", "column"], vec![]));
    for op in ["Less", "LessOrEqual", "Greater", "GreaterOrEqual", "Equal"] {
        for inputs in [
            ["x", "z"],
            ["z", "row"],
            ["column", "z"],
            ["n", "i"],
            ["j", "j"],
        ] {
            // A short Equal is built in, and alone is no work for the GPU.
            let long = |name| match name {
                "x" if op == "Equal" => "xl",
                "z" if op == "Equal" => "zl",
                "n" if op == "Equal" => "nl",
                "j" if op == "Equal" => "jl",
                name => name,
            };
            cases.push((op, inputs.map(long).to_vec(), vec![]));
        }
    }
    for op in [
        "ReduceSum",
        "ReduceProd",
        "ReduceMin",
        "ReduceMax",
        "ReduceMean",
        "ReduceL1",
        "ReduceL2",
        "ReduceSumSquare",
        "ReduceLogSum",
        "ReduceLogSumExp",
    ] {
        let of = if op == "ReduceLogSum" { "above" } else { "x" };
        for axes in ["last", "two"] {
            cases.push((op, vec![of, axes], vec![]));
            cases.push((op, vec![of, axes], vec![Attr::Int("keepdims", 0)]));
        }
        cases.push((op, vec![of], vec![]));
    }
    for op in ["ArgMax", "ArgMin"] {
        for axis in [0, 1, -1] {
            for (keep, last) in [(0, 0), (1, 1), (1, 0)] {
                let attributes = vec![
                    Attr::Int("axis", axis),
                    Attr::Int("keepdims", keep),
                    Attr::Int("select_last_index", last),
                ];
                cases.push((op, vec!["z"], attributes));
            }
        }
    }
    for axis in [0, 1, 2] {
        cases.push(("LogSoftmax", vec!["x"], vec![Attr::Int("axis", axis)]));
    }
    for device in devices() {
        for (op, inputs, attributes) in &cases {
            let mut b = ModelBuilder::new(24);
            b.output_of("y", 0, None);
            let given: Vec<_> = (given.iter().cloned())
                .filter(|(name, _)| inputs.contains(name))
                .collect();
            for (name, _) in &given {
                b.input_of(name, 0, None);
            }
            b.node(op, inputs, &["y"], attributes);
            let runner = on(&b, &device);
            check(&runner, &b, &given);
            assert_eq!(
                places(&runner),
                "G",
                "{op} {inputs:?}: {:?}",
                runner.report()
            );
        }
    }
}

/// What a loop or an If reads next stays where it is: nothing is waited for.
#[test]
fn a_single_boolean_stays_on_the_cpu() {
    let mut b = model(&["y", "still"]);
    b.input_of("i", INT64, None).input_of("n", INT64, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Less", &["i", "n"], &["still"], &[]);
    let given = [
        ("x", list(&[1.0f32, -2.0])),
        ("i", array(&[], &[3i64])),
        ("n", list(&[4i64])),
    ];
    expect(&b, &given, "GC");
    // Also when a Constant next to it gives one of the two.
    let mut b = model(&["y", "still"]);
    b.input_of("i", INT64, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.constant("n", &[1], INT64, &4i64.to_le_bytes());
    b.node("Less", &["i", "n"], &["still"], &[]);
    expect(&b, &given[..2], "GGC");
    // A short Equal is built in, of any type: it costs no wait, and cuts no island.
    let mut b = model(&["y", "still"]);
    b.input_of("i", INT64, None).input_of("n", INT64, None);
    b.node("Relu", &["x"], &["y"], &[]);
    b.node("Equal", &["i", "n"], &["still"], &[]);
    expect(&b, &given, "GG");
    let of = [
        (FLOAT, array(&[], &[1.0f32]), array(&[], &[2.0f32])),
        (BOOL, array(&[], &[true]), array(&[], &[false])),
    ];
    for (kind, one, other) in of {
        let mut b = model(&["y", "still"]);
        b.input_of("f", kind, None).input_of("one", kind, None);
        b.node("Relu", &["x"], &["r"], &[]);
        b.node("Equal", &["f", "one"], &["still"], &[]);
        b.node("Where", &["still", "r", "x"], &["w"], &[]);
        b.node("Relu", &["w"], &["y"], &[]);
        for f in [&one, &other] {
            let read = [("f", f.clone()), ("one", one.clone())];
            expect(&b, &[&given[..1], &read[..]].concat(), "GGGG");
        }
    }
    // Of what the GPU has made.
    let mut b = model(&["still"]);
    b.floats("most", &[], &[3.0]);
    b.node("ReduceMax", &["x"], &["top"], &[]);
    b.node("Less", &["top", "most"], &["still"], &[]);
    expect(&b, &given[..1], "GG");
}

/// Operators that only move elements move booleans too, between what makes and what reads them.
#[test]
fn booleans_are_moved_on_the_gpu() {
    let moves: [(&str, &[&str], &[Attr]); 10] = [
        ("Reshape", &["m", "flat"], &[]),
        ("Transpose", &["m"], &[]),
        ("Unsqueeze", &["m", "first"], &[]),
        ("Slice", &["m", "first", "one", "one"], &[]),
        ("Expand", &["m", "deep"], &[]),
        ("Gather", &["m", "swap"], &[]),
        ("Concat", &["m", "k", "m"], &[Attr::Int("axis", 0)]),
        ("Where", &["m", "k", "m"], &[]),
        ("Equal", &["m", "k"], &[]),
        ("Identity", &["m"], &[]),
    ];
    let given = [("x", array(&[2, 3], &[1.0f32, -2.0, 0.0, 4.0, -5.0, 6.0]))];
    for (op, inputs, attributes) in moves {
        let mut b = ModelBuilder::new(13);
        b.input_of("x", FLOAT, None);
        b.output_of("y", 0, None).output_of("z", 0, None);
        b.floats("zero", &[], &[0.0]);
        b.bools("k", &[2, 3], &[true, true, false, false, true, false]);
        b.ints("flat", &[1], &[-1]).ints("first", &[1], &[0]);
        b.ints("one", &[1], &[1]).ints("deep", &[3], &[2, 2, 3]);
        b.ints("swap", &[2], &[1, 0]);
        b.node("Less", &["x", "zero"], &["m"], &[]);
        b.node(op, inputs, &["y"], attributes);
        b.node("Cast", &["y"], &["z"], &to(INT32));
        expect(&b, &given, "GGG");
    }
}

/// A constant that 32 bits do not hold: the GPU would compare another number.
#[test]
fn a_comparison_with_a_large_integer_stays_on_the_cpu() {
    for (limit, place) in [(1i64 << 31, "C"), ((1 << 31) - 1, "G"), (i64::MIN, "C")] {
        let mut b = ModelBuilder::new(13);
        b.input_of("n", INT64, None).output_of("y", 0, None);
        b.ints("limit", &[1], &[limit]);
        b.node("Less", &["n", "limit"], &["y"], &[]);
        let n = list(&[1i64, -1, i64::from(i32::MAX), i64::from(i32::MIN)]);
        expect(&b, &[("n", n)], place);
    }
    let mut b = ModelBuilder::new(13);
    b.input_of("n", INT64, None).input_of("m", INT64, None);
    b.output_of("y", 0, None);
    b.node("Less", &["n", "m"], &["y"], &[]);
    let of = |v: i64| list(&[v, 2]);
    expect(&b, &[("n", of(1)), ("m", of(1 << 40))], "C");
}

/// Booleans are between the nodes of a session, not at its ends.
#[test]
fn a_session_has_booleans_inside_only() {
    for device in devices() {
        let of = |change: &dyn Fn(&mut ModelBuilder)| {
            let mut b = ModelBuilder::new(16);
            b.input("x", &[4]).floats("zero", &[], &[0.0]);
            b.node("Less", &["x", "zero"], &["m"], &[]);
            change(&mut b);
            let model = Model::load(&b.build()).unwrap();
            Session::new(&device, &model, Options::default()).map(|_| ())
        };
        let output = |b: &mut ModelBuilder| {
            b.output_of("m", BOOL, Some(&[4]));
        };
        let input = |b: &mut ModelBuilder| {
            b.input_of("p", BOOL, Some(&[4])).output("y", &[4]);
            b.node("Where", &["p", "x", "zero"], &["y"], &[]);
        };
        for refused in [&output as &dyn Fn(&mut ModelBuilder), &input] {
            let error = of(refused).unwrap_err();
            assert!(matches!(error, Error::Unsupported(_)), "{error}");
        }
        // Also when the file leaves the type of the output out.
        let untyped = of(&|b| {
            b.output_of("m", 0, None);
        });
        let error = untyped.unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        // The ones of an EyeLike are booleans as what it is like.
        of(&|b| {
            b.ints("first", &[1], &[0]);
            b.node("Unsqueeze", &["m", "first"], &["row"], &[]);
            b.node("EyeLike", &["row"], &["eye"], &[]);
            b.node("Where", &["eye", "x", "zero"], &["y"], &[]);
            b.output("y", &[1, 4]);
        })
        .unwrap();
        of(&|b| {
            b.node("Not", &["m"], &["n"], &[]);
            b.node("Where", &["n", "x", "zero"], &["y"], &[]);
            b.output("y", &[4]);
        })
        .unwrap();
        let wrong = of(&|b| {
            b.node("Add", &["m", "m"], &["y"], &[]).output("y", &[4]);
        });
        assert!(matches!(wrong.unwrap_err(), Error::Value(_)));
        // Booleans have no order.
        for op in ["Less", "LessOrEqual", "Greater", "GreaterOrEqual"] {
            let ordered = of(&|b| {
                b.node(op, &["m", "m"], &["n"], &[]);
                b.node("Where", &["n", "x", "zero"], &["y"], &[]);
                b.output("y", &[4]);
            });
            let error = ordered.unwrap_err();
            assert!(matches!(error, Error::Value(_)), "{op}: {error}");
        }
    }
}

/// Each joins two by two what it reads, in the shape that all have together.
#[test]
fn sums_of_many_inputs_of_many_shapes() {
    let given = [
        ("a", array(&[3, 1], &[1.0f32, 2.0, 3.0])),
        ("b", array(&[4], &[0.5f32, -0.5, 4.0, 8.0])),
        ("c", array(&[2, 1, 1], &[10.0f32, -20.0])),
    ];
    for op in ["Sum", "Mean", "Max", "Min"] {
        for count in [3, 7, 200] {
            let mut b = ModelBuilder::new(13);
            for (name, _) in &given {
                b.input_of(name, FLOAT, None);
            }
            b.output_of("y", 0, None);
            let inputs: Vec<&str> = (0..count).map(|i| given[i % 3].0).collect();
            b.node(op, &inputs, &["y"], &[]);
            expect(&b, &given, "G");
        }
    }
}

/// A number below the smallest normal one is not 0, which a GPU may take it for.
#[test]
fn a_cast_to_bool_is_of_the_bits() {
    let mut b = model(&["y"]);
    b.node("Cast", &["x"], &["set"], &to(BOOL));
    b.node("Cast", &["set"], &["y"], &to(INT32));
    let x = [
        f32::NAN,
        -0.0,
        0.0,
        1e-40,
        -1e-45,
        1e-38,
        f32::INFINITY,
        0.5,
    ];
    expect(&b, &[("x", list(&x))], "GG");
}

/// What a short Equal picks can be the shape of the nodes after it.
#[test]
fn a_shape_picked_by_an_equal_is_known() {
    let of = [
        (INT64, list(&[0i64, 0]), list(&[1i64, 1])),
        (FLOAT, list(&[0.0f32, 0.0]), list(&[1.0f32, 1.0])),
        (BOOL, list(&[false, false]), list(&[true, true])),
    ];
    let x = list(&[-1.0f32, 0.0, 1.0, 2.0, 3.0, 4.0]);
    for (kind, same, other) in of {
        let mut b = model(&["y"]);
        b.input_of("n", kind, None).input_of("zero", kind, None);
        b.ints("two", &[2], &[2, 3]).ints("three", &[2], &[3, 2]);
        b.node("Relu", &["x"], &["r"], &[]);
        b.node("Equal", &["n", "zero"], &["e"], &[]);
        b.node("Where", &["e", "two", "three"], &["shape"], &[]);
        b.node("Reshape", &["r", "shape"], &["q"], &[]);
        b.node("Relu", &["q"], &["y"], &[]);
        for n in [&same, &other] {
            let given = [("x", x.clone()), ("n", n.clone()), ("zero", same.clone())];
            expect(&b, &given, "GGGGG");
        }
    }
}

/// A longer one is compared on the GPU: other numbers compile nothing.
#[test]
fn a_long_equal_compiles_once() {
    let mut b = model(&["y"]);
    b.input_of("n", INT64, None).input_of("m", INT64, None);
    b.floats("low", &[], &[-1.0]);
    b.node("Equal", &["n", "m"], &["same"], &[]);
    b.node("Where", &["same", "x", "low"], &["y"], &[]);
    let x = list(&(0..64).map(|i| i as f32).collect::<Vec<_>>());
    let m = list(&(0..64i64).collect::<Vec<_>>());
    let cpu = with(&b, RunnerOptions::default());
    for device in devices() {
        let runner = on(&b, &device);
        for run in 1..=12i64 {
            let n = list(&(0..64i64).map(|i| i % run).collect::<Vec<_>>());
            let inputs = [("x", x.clone()), ("n", n), ("m", m.clone())];
            let (found, wanted) = (runner.run(&inputs).unwrap(), cpu.run(&inputs).unwrap());
            assert_close(&found, &wanted);
            assert_eq!(places(&runner), "GG", "run {run}");
        }
        assert_eq!(runner.compiled(), 1);
    }
}

/// The second island copies the mask that the first has computed.
#[test]
fn a_computed_mask_of_two_islands() {
    let mut b = model(&["y", "at"]);
    b.floats("zero", &[], &[0.0]);
    b.node("Less", &["x", "zero"], &["m"], &[]);
    b.node("NonZero", &["x"], &["at"], &[]);
    b.node("Where", &["m", "x", "zero"], &["y"], &[]);
    expect(&b, &[("x", list(&[-1.0f32, 0.0, 1.0, -2.0]))], "GCG");
}

/// Each pass reads the mask that the one before has computed.
#[test]
fn a_computed_mask_through_a_loop() {
    let mut body = ModelBuilder::new(13);
    body.input_of("i", INT64, Some(&[]))
        .input_of("c", BOOL, Some(&[]));
    body.input_of("m", BOOL, None);
    body.output_of("c2", BOOL, Some(&[]))
        .output_of("n", BOOL, None)
        .output_of("s", FLOAT, None);
    body.node("Not", &["m"], &["n"], &[]);
    body.node("Where", &["n", "x", "zero"], &["s"], &[]);
    body.node("Identity", &["c"], &["c2"], &[]);
    let mut b = model(&["last", "all"]);
    b.floats("zero", &[], &[0.0]).ints("count", &[], &[5]);
    b.node("Less", &["x", "zero"], &["first"], &[]);
    let graph = [Attr::Graph("body", &body)];
    b.node("Loop", &["count", "", "first"], &["last", "all"], &graph);
    expect(&b, &[("x", list(&[-1.0f32, 0.0, 1.0]))], "GCGGC");
}

/// The inputs of a Sum or Mean are floats, and those of a Max or Min no booleans, as on the CPU.
#[test]
fn a_session_refuses_sums_of_what_is_not_summed() {
    for device in devices() {
        let of = |op: &str, kind: i64, count: usize| {
            let mut b = ModelBuilder::new(13);
            b.input_of("p", kind, Some(&[4])).output_of("y", 0, None);
            b.node(op, &vec!["p"; count], &["y"], &[]);
            let model = Model::load(&b.build()).unwrap();
            Session::new(&device, &model, Options::default()).map(|_| ())
        };
        // A computed mask, which only a node makes.
        let of_mask = |op: &str, count: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[4]).floats("zero", &[], &[0.0]);
            b.node("Less", &["x", "zero"], &["m"], &[]);
            b.node(op, &vec!["m"; count], &["s"], &[]);
            b.node("Where", &["s", "x", "zero"], &["y"], &[]);
            b.output("y", &[4]);
            let model = Model::load(&b.build()).unwrap();
            Session::new(&device, &model, Options::default()).map(|_| ())
        };
        let refused = |result: Result<(), Error>, what: String| {
            let error = result.expect_err(&what);
            assert!(matches!(error, Error::Value(_)), "{what}: {error}");
        };
        for count in [1, 2, 3] {
            for op in ["Sum", "Mean"] {
                for kind in [INT32, INT64] {
                    refused(of(op, kind, count), format!("{op} of {count} of {kind}"));
                }
                refused(of_mask(op, count), format!("{op} of {count} masks"));
                of(op, FLOAT, count).unwrap();
            }
            for op in ["Max", "Min"] {
                refused(of_mask(op, count), format!("{op} of {count} masks"));
                for kind in [FLOAT, INT32, INT64] {
                    of(op, kind, count).unwrap();
                }
            }
        }
    }
}

/// Long lines keep their digits, and of equal values the first or the last is taken.
#[test]
fn long_lines_reduced_on_the_gpu() {
    const LENGTH: usize = 1_000_000;
    let given = [("x", array(&[1, LENGTH], &vec![0.1f32; LENGTH]))];
    let cases: [(&str, &[Attr], f64); 4] = [
        ("ReduceSum", &[], 1e5),
        ("ReduceL1", &[], 1e5),
        ("ReduceSumSquare", &[], 1e4),
        ("ReduceLogSumExp", &[], 0.1 + (LENGTH as f64).ln()),
    ];
    for device in devices() {
        for (op, attributes, wanted) in &cases {
            let mut b = ModelBuilder::new(18);
            b.input_of("x", FLOAT, None).output_of("y", 0, None);
            b.ints("last", &[1], &[1]);
            b.node(op, &["x", "last"], &["y"], attributes);
            let runner = on(&b, &device);
            let y = runner.run(&given).unwrap();
            let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap()[0];
            // One thread walks at most 2^20 values: more would go to the CPU.
            assert_eq!(places(&runner), "G", "{op}");
            assert!(
                (f64::from(y) / wanted - 1.0).abs() < 1e-4,
                "{op}: {y}, not {wanted}"
            );
        }
        // Every value of a LogSoftmax of equal ones is the logarithm of how many there are.
        let mut b = ModelBuilder::new(13);
        b.input_of("x", FLOAT, None).output_of("y", 0, None);
        b.node("LogSoftmax", &["x"], &["y"], &[]);
        let runner = on(&b, &device);
        let y = runner.run(&given).unwrap();
        let y = y[0].1.array().unwrap().to_vec::<f32>().unwrap();
        assert_eq!(places(&runner), "G");
        let wanted = -(LENGTH as f64).ln();
        let near = |y: &f32| (f64::from(*y) / wanted - 1.0).abs() < 1e-4;
        assert!(y.iter().all(near), "{}, not {wanted}", y[0]);
    }
    for (last, wanted) in [(0, 0), (1, LENGTH as i64 - 1)] {
        let mut b = ModelBuilder::new(13);
        b.input_of("x", FLOAT, None).output_of("y", 0, None);
        b.node(
            "ArgMax",
            &["x"],
            &["y"],
            &[Attr::Int("axis", 1), Attr::Int("select_last_index", last)],
        );
        for device in devices() {
            let runner = on(&b, &device);
            let y = runner.run(&given).unwrap();
            assert_eq!(places(&runner), "G");
            assert_eq!(y[0].1.array().unwrap().to_vec::<i64>().unwrap(), [wanted]);
        }
    }
}
