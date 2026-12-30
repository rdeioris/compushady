//! A `Runner` with a device: what goes to the GPU, what does not, and that the numbers are those
//! of a `Runner` without one.

use compushady::Device;
use compushady::onnx::testing::{Attr, ModelBuilder};
use compushady::onnx::{Array, Model, Place, Runner, RunnerOptions, Scalar, Value};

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
    b.input_of("yes", 9, None);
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
            b.input_of("yes", 9, None);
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
    b.node("Max", &["b", "b", "b"], &["z"], &[]);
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
/// which one of the runs has a value for that keeps it on the CPU.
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
                let wanted = if is_good { "GG" } else { "CC" };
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

#[test]
fn a_long_condition_of_one_run() {
    let pick = |b: &mut ModelBuilder| {
        b.node("Where", &["v", "x", "x"], &["z"], &[]);
    };
    a_run_apart(&pick, list(&[true]), list(&vec![true; 150_000]));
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
