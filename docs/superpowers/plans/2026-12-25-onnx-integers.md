# compushady::onnx step 8 (integer tensors) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Models with integer inputs, outputs and indices run unmodified, with Mod, Einsum and Gather by computed indices.

**Architecture:** Every value of the graph gets an element type, float or signed 32-bit integer; int32 and int64 are both the second on the GPU. The shape pass checks and carries the types, and the kernels declare their buffers by them. Mod is an elementwise step, a Gather by computed indices a small kernel of its own, and an Einsum becomes a view or a sum of products.

**Tech Stack:** Rust 2024, WGSL through naga, compushady core; Python with onnx and onnxruntime for reference values.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md` (Task 8 adds step 8 to it)

## Global Constraints

- `passes` and `kernels` stay pure functions over the graph, tested without a device. The public API gains only the element type of a tensor, in Rust, C, Python and JavaScript.
- An attribute, a form or an opset we do not handle is an error, not a guess: `Error::Unsupported` for what ONNX allows and we do not do, `Error::Value` for a wrong model. Both name the node.
- A model file is not trusted: no panic, no unbounded recursion, no allocation without a bound. What is computed on the CPU counts towards `MOST_FOLDED`, what one thread walks towards `MOST_WALKED`.
- One set of kernels for every backend: no kernel asks which GPU it runs on. Floats go into a shader only through `literal`, and only finite ones.
- No new dependencies. Models are never committed. The private model this step was tried with stays out of the repository: no name, no path and no description of it, in commits either.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Here, native tests run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a test filter or a `--test` name, and browser tests only with `--adapter swiftshader`. `CARGO_TARGET_DIR=X:/claude-onnx-target`.
- GPU runs go to `roberto@192.168.173.111` under `flock -E 75 -w 1800 ~/refcheck/.measure.lock`, in `/var/tmp/roberto-compushady-onnx` (`$R` below; its `/home` is full). If the lock is busy, wait; never stop the other job. Exit code 75 means the lock was not free and nothing ran: that is not a pass.
- The Mac is `roberta@192.168.173.5`, `~/compushady-work/onnx` (`. ~/.cargo/env` first; it has no `timeout`).
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`. `cargo fmt`, and `rustfmt` on `tests/*.rs` without that option, rewrite files that are not ours.
- To run the code of two source folders with one target folder, `touch` the sources of the one to build: cargo tells them apart by date only and otherwise runs the other's code.

## Before Task 1

The fix "onnx: a Tanh that keeps its digits near zero" must be committed on `main`: the diffs start from it. It is `crates/compushady/src/onnx/kernels/mod.rs` and `crates/compushady/tests/onnx.rs`, uncommitted in the main checkout when this was written.

## What a draft of this plan showed

The diffs below are a draft that was built and run. Each of the four Rust tasks passes the unit and device tests on WARP by itself; the whole passes everywhere it was run:

| | Device tests | ONNX project's cases |
|---|---|---|
| WARP (D3D12) | 67 passed | 303 passed, 89 refused as listed |
| RX 6650 XT, GTX 1070 Ti (Vulkan) | 67 passed | the same |
| M2 Pro (Metal, Vulkan) | 67 passed | the same |
| Chrome on SwiftShader, Safari 27.2 | the JavaScript tests pass | the same |

- The cases are a new set of 392, 303 of which pass; before it was 264 of 358.
- A private model that takes and returns integers runs unmodified: its floats are within 4e-7 of onnxruntime's and its integers equal, on every GPU above. Median `run`: 3.6 ms on the RX 6650 XT, 2.4 ms on the GTX 1070 Ti, 3.1 ms on the M2 Pro.
- Seven older models get the same shaders as before, byte for byte (1256 kernels compared), so they are no slower.

Not covered by the draft: Firefox, D3D12 on a real GPU, Intel and mobile GPUs.

## Decisions to know about

- int64 is 32 bits on the GPU, as WGSL has nothing wider. A constant that does not fit is an error; what the GPU computes wraps around. Constants and shapes computed on the CPU keep 64 bits.
- An index out of range takes the nearest slice, where onnxruntime raises an error: a shader cannot.
- Integers go through Add, Sub, Mul, Div, Mod, Max, Min, Where, Cast, Concat, Gather, Identity and the views. Every other operator refuses them, naming the node. Pad and Pow of integers are left out.
- An Einsum takes one or two inputs. Three or more need values between them.
- Inputs and outputs of other types (bool, int8, half floats) stay unsupported. int8 models are a step of their own.

To apply a diff, save it to a file outside the repository and run `git apply <file>`.

---

### Task 1: Integer tensors

`Element`, integers through the graph, the session and the kernels, and `Cast` between floats and integers.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/image.rs`
- Modify: `crates/compushady/src/onnx/kernels/map.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/fold.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/src/onnx/session.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: nothing beyond `main` with the Tanh fix
- Produces: `graph::Element { F32, I32 }`, `Graph::element(id) -> Option<Element>`, `Graph::declared`, `Op::Convert { to }`, `kernels::scalar`, `kernels::storage_of`, `Tensor::element_type() -> ElementType` (`Float32` or `Int32`)

`Mod` and Einsum are still unsupported; a Gather still needs evenly spaced constant indices, of integers too.

- [ ] **Step 1: Apply the device tests.**

````diff
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index cea70fa53fa198e040ecacd77bfb5b036be4d525..8a8aa528b6f1bd44825a6d1a13dde2da2a32b98e 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -7,12 +7,15 @@
 mod debug_common;
 
 use compushady::onnx::testing::{Attr, ModelBuilder};
-use compushady::onnx::{Model, Options, Session};
+use compushady::onnx::{ElementType, Model, Options, Session};
 use compushady::*;
 use debug_common::*;
 
 fn upload(device: &Device, target: &Buffer, values: &[f32]) {
-    let data = bytes(values);
+    upload_bytes(device, target, &bytes(values));
+}
+
+fn upload_bytes(device: &Device, target: &Buffer, data: &[u8]) {
     let staging = device
         .create_buffer(BufferDesc {
             size: data.len() as u64,
@@ -20,7 +23,7 @@ fn upload(device: &Device, target: &Buffer, values: &[f32]) {
             ..Default::default()
         })
         .unwrap();
-    staging.upload(&data, 0).unwrap();
+    staging.upload(data, 0).unwrap();
     staging.copy_to(target, &CopyRegion::default()).unwrap();
 }
 
@@ -2105,3 +2108,145 @@ fn a_kernel_too_large_to_write_out() {
         run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
     }
 }
+
+/// The values of an input or an output, in the type its tensor says.
+#[derive(Debug, Clone, PartialEq)]
+enum Values {
+    F(Vec<f32>),
+    I(Vec<i32>),
+}
+use Values::{F, I};
+
+/// Runs a model whose inputs are of either type, and compares the outputs: integers exactly.
+#[track_caller]
+fn run_typed(b: &ModelBuilder, inputs: &[(&str, Values)], outputs: &[(&str, &[usize], Values)]) {
+    let model = Model::load(&b.build()).unwrap();
+    for device in devices() {
+        let session = Session::new(&device, &model, Options::default()).unwrap();
+        for (name, values) in inputs {
+            let tensor = session.input(name).unwrap();
+            let (data, element) = match values {
+                F(values) => (bytes(values), ElementType::Float32),
+                I(values) => (
+                    values.iter().flat_map(|v| v.to_le_bytes()).collect(),
+                    ElementType::Int32,
+                ),
+            };
+            assert_eq!(tensor.element_type(), element, "{name}");
+            upload_bytes(&device, tensor.buffer(), &data);
+        }
+        session.run().unwrap();
+        for (name, shape, expected) in outputs {
+            let tensor = session.output(name).unwrap();
+            assert_eq!(tensor.shape(), *shape, "{name}");
+            let mut words = words_of(&device, tensor.buffer());
+            words.truncate(shape.iter().product());
+            match expected {
+                F(expected) => {
+                    assert_eq!(tensor.element_type(), ElementType::Float32, "{name}");
+                    let actual: Vec<f32> = words.into_iter().map(f32::from_le_bytes).collect();
+                    close(&actual, expected);
+                }
+                I(expected) => {
+                    assert_eq!(tensor.element_type(), ElementType::Int32, "{name}");
+                    let actual: Vec<i32> = words.into_iter().map(i32::from_le_bytes).collect();
+                    assert_eq!(&actual, expected, "{name}");
+                }
+            }
+        }
+        clean(&device);
+    }
+}
+
+type Integers = fn(i32, i32) -> i32;
+
+#[test]
+fn arithmetic_of_integers() {
+    let x = vec![7, -7, 7, -7, i32::MAX, 0];
+    let ops: [(&str, Integers); 6] = [
+        ("Add", i32::wrapping_add),
+        ("Sub", i32::wrapping_sub),
+        ("Mul", i32::wrapping_mul),
+        ("Div", |a, b| a / b),
+        ("Max", i32::max),
+        ("Min", i32::min),
+    ];
+    for (op, f) in ops {
+        let mut b = ModelBuilder::new(13);
+        b.input_of("x", 7, Some(&[3, 2]))
+            .input_of("z", 7, Some(&[2]))
+            .output_of("y", 7, None)
+            .output_of("c", 7, None);
+        b.ints("three", &[], &[3]);
+        b.node(op, &["x", "z"], &["y"], &[]);
+        b.node(op, &["three", "z"], &["c"], &[]);
+        let y = (0..6).map(|i| f(x[i], [2, -3][i % 2])).collect();
+        let c = vec![f(3, 2), f(3, -3)];
+        run_typed(
+            &b,
+            &[("x", I(x.clone())), ("z", I(vec![2, -3]))],
+            &[("y", &[3, 2], I(y)), ("c", &[2], I(c))],
+        );
+    }
+}
+
+#[test]
+fn views_joins_and_choices_of_integers() {
+    let mut b = ModelBuilder::new(13);
+    b.input_of("x", 6, Some(&[2, 3]));
+    for name in ["turned", "joined", "chosen", "same"] {
+        b.output_of(name, 6, None);
+    }
+    b.output_of("shape", 7, None);
+    // Not a float: as one, its bits are a signalling NaN, which a copy of floats could change.
+    let odd = 0x7f80_0001;
+    b.raw(
+        "c",
+        &[1, 3],
+        6,
+        &[10i32, 20, odd].map(i32::to_le_bytes).concat(),
+    );
+    b.bools("mask", &[3], &[true, false, false]);
+    b.node("Transpose", &["x"], &["turned"], &[]);
+    b.node("Concat", &["x", "c"], &["joined"], &[Attr::Int("axis", 0)]);
+    b.node("Where", &["mask", "x", "c"], &["chosen"], &[]);
+    b.node("Identity", &["x"], &["same"], &[]);
+    b.node("Shape", &["x"], &["shape"], &[]);
+    run_typed(
+        &b,
+        &[("x", I(vec![1, 2, odd, -4, 5, 6]))],
+        &[
+            ("turned", &[3, 2], I(vec![1, -4, 2, 5, odd, 6])),
+            ("joined", &[3, 3], I(vec![1, 2, odd, -4, 5, 6, 10, 20, odd])),
+            ("chosen", &[2, 3], I(vec![1, 20, odd, -4, 20, odd])),
+            ("same", &[2, 3], I(vec![1, 2, odd, -4, 5, 6])),
+            ("shape", &[2], I(vec![2, 3])),
+        ],
+    );
+}
+
+#[test]
+fn casts_between_floats_and_integers() {
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[5])
+        .input_of("i", 7, Some(&[3]))
+        .output_of("down", 7, None)
+        .output("up", &[3])
+        .output("steps", &[3]);
+    b.floats("half", &[], &[0.5]);
+    b.node("Cast", &["x"], &["down"], &[Attr::Int("to", 7)]);
+    b.node("Cast", &["i"], &["up"], &[Attr::Int("to", 1)]);
+    b.node("Mul", &["up", "half"], &["steps"], &[]);
+    run_typed(
+        &b,
+        &[
+            ("x", F(vec![1.9, -1.9, 0.0, -0.5, 1e6])),
+            ("i", I(vec![3, -5, 1 << 24])),
+        ],
+        &[
+            ("down", &[5], I(vec![1, -1, 0, 0, 1_000_000])),
+            ("up", &[3], F(vec![3.0, -5.0, 16_777_216.0])),
+            ("steps", &[3], F(vec![1.5, -2.5, 8_388_608.0])),
+        ],
+    );
+}
````

- [ ] **Step 2: See them fail.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: it does not compile (`element_type` is not there).

- [ ] **Step 3: Apply the code**, with its unit tests.

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 8926d49298f830c9e159143c2b4d1240bca0df20..11ce213de9617a6a4f7670071b93759c3cdb513b 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -22,6 +22,25 @@ pub(crate) enum Data {
     Bool(Vec<bool>),
 }
 
+/// What a buffer holds, 4 bytes an element. The integers of 32 and 64 bits are both `I32`: WGSL
+/// has no others.
+#[derive(Debug, Clone, Copy, PartialEq, Eq)]
+pub(crate) enum Element {
+    F32,
+    I32,
+}
+
+impl Element {
+    /// Of a tensor whose elements the file says are of this ONNX type.
+    pub(crate) fn from_onnx(number: i32) -> Option<Element> {
+        match number {
+            proto::FLOAT => Some(Element::F32),
+            proto::INT32 | proto::INT64 => Some(Element::I32),
+            _ => None,
+        }
+    }
+}
+
 pub(crate) struct Value {
     pub name: String,
     /// The shape the file gives a graph input, if it does (`None` for every other value).
@@ -29,6 +48,8 @@ pub(crate) struct Value {
     /// Known for constants at once, for the rest after `passes::shapes`.
     pub shape: Option<Vec<usize>>,
     pub data: Option<Data>,
+    /// Of what the caller or a node writes; `Graph::element` also knows that of constants.
+    pub element: Element,
 }
 
 #[derive(Debug, Clone, Copy, PartialEq)]
@@ -270,10 +291,14 @@ pub(crate) enum Op {
         fill: Fill,
         begins: Vec<usize>,
     },
-    /// To an ONNX element type.
+    /// To an ONNX element type. The shape pass makes it a `Convert` or an `Identity`.
     Cast {
         to: i32,
     },
+    /// From floats to integers, or back.
+    Convert {
+        to: Element,
+    },
     /// The numbers from input 0 to before input 1, in steps of input 2.
     Range,
     /// A tensor of the shape in input 0 filled with `value`, one element.
@@ -342,9 +367,21 @@ pub(crate) struct Graph {
     pub nodes: Vec<Node>,
     pub inputs: Vec<ValueId>,
     pub outputs: Vec<ValueId>,
+    /// What the file says each output holds, if it does.
+    pub declared: Vec<Option<Element>>,
 }
 
 impl Graph {
+    /// What the buffer of this value holds; `None` for constants that no kernel reads.
+    pub(crate) fn element(&self, value: ValueId) -> Option<Element> {
+        match &self.values[value].data {
+            Some(Data::F32(_)) => Some(Element::F32),
+            Some(Data::I64(_)) => Some(Element::I32),
+            Some(Data::U64(_) | Data::Bool(_)) => None,
+            None => Some(self.values[value].element),
+        }
+    }
+
     pub(crate) fn shape(&self, value: ValueId) -> &[usize] {
         self.values[value]
             .shape
@@ -781,6 +818,7 @@ impl Values<'_> {
             declared: None,
             shape: None,
             data: None,
+            element: Element::F32,
         });
         self.ids.insert(name.to_string(), self.values.len() - 1);
         self.values.len() - 1
@@ -890,9 +928,9 @@ fn is_readable(data_type: i32) -> bool {
     )
 }
 
-fn only_floats(value: &proto::ValueInfoProto, what: &str) -> Error {
+fn no_buffer(value: &proto::ValueInfoProto, what: &str) -> Error {
     Error::Unsupported(format!(
-        "ONNX {what} {:?}: element type {} (only 32-bit float {what}s are supported)",
+        "ONNX {what} {:?}: element type {} ({what}s of float, int32 and int64 are supported)",
         value.name,
         ElementType::from_onnx(value.elem_type)
     ))
@@ -1080,9 +1118,8 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         if constants.contains(input.name) {
             continue;
         }
-        if input.elem_type != proto::FLOAT {
-            return Err(only_floats(input, "input"));
-        }
+        let element = Element::from_onnx(input.elem_type);
+        let element = element.ok_or_else(|| no_buffer(input, "input"))?;
         if !written.insert(input.name) {
             return Err(Error::Value(format!(
                 "ONNX model has two inputs named {:?}",
@@ -1091,14 +1128,18 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         }
         let id = table.id_of(input.name);
         table.values[id].declared = super::info(input).shape;
+        table.values[id].element = element;
         inputs.push(id);
     }
 
+    let mut declared = Vec::new();
     for output in &model.graph.outputs {
-        // A type the file leaves out contradicts nothing: every output is computed as floats.
-        if output.elem_type != proto::FLOAT && output.elem_type != 0 {
-            return Err(only_floats(output, "output"));
+        // The file may leave the type out: the shape pass finds it.
+        let element = Element::from_onnx(output.elem_type);
+        if element.is_none() && output.elem_type != 0 {
+            return Err(no_buffer(output, "output"));
         }
+        declared.push(element);
     }
 
     outputs_of(nodes, &mut written)?;
@@ -1118,6 +1159,7 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         nodes,
         inputs,
         outputs,
+        declared,
     })
 }
 
@@ -2496,7 +2538,7 @@ mod tests {
     }
 
     #[test]
-    fn inputs_and_outputs_that_are_not_floats_are_unsupported() {
+    fn inputs_and_outputs_of_other_types_are_unsupported() {
         let relu = |input: i64, output: i64| {
             let mut b = ModelBuilder::new(13);
             b.input_of("x", input, Some(&[1, 4]))
@@ -2505,7 +2547,9 @@ mod tests {
             lowered(&b)
         };
         assert!(relu(1, 1).is_ok());
-        unsupported_error(relu(7, 1), &["input \"x\"", "int64"]);
+        // The shape pass refuses the operators that take no integers.
+        assert!(relu(7, 6).is_ok());
+        unsupported_error(relu(12, 1), &["input \"x\"", "uint32"]);
         unsupported_error(relu(10, 10), &["input \"x\"", "float16"]);
         unsupported_error(relu(1, 11), &["output \"y\"", "double"]);
         unsupported_error(relu(1, 9), &["output \"y\"", "bool"]);
diff --git a/crates/compushady/src/onnx/image.rs b/crates/compushady/src/onnx/image.rs
index a52474446dffa97bef7bba2df4800d1620daeee3..592181f2637d78584cd7398784d7a09ec34a27be 100644
--- a/crates/compushady/src/onnx/image.rs
+++ b/crates/compushady/src/onnx/image.rs
@@ -1,8 +1,8 @@
 //! Textures in and out of a model: one compute pass before it and one after it, recorded
 //! between the application's own.
 
-use super::Tensor;
 use super::kernels::{constants, literal};
+use super::{ElementType, Tensor};
 use crate::{
     CommandList, Compute, ComputeDesc, Device, Error, Format, Plane, Result, Texture, TextureDesc,
     TextureDimension, ViewDesc, shaders,
@@ -119,6 +119,12 @@ fn unsupported(what: String) -> Error {
 
 /// Channels, height and width of an image tensor.
 fn image_shape(tensor: &Tensor) -> Result<[u32; 3]> {
+    if tensor.element_type() != ElementType::Float32 {
+        return Err(Error::Value(format!(
+            "an image tensor is of floats, this one is of {}",
+            tensor.element_type()
+        )));
+    }
     let wrong = || {
         Error::Value(format!(
             "an image tensor is [1, C, H, W] or [C, H, W], this one is {:?}",
diff --git a/crates/compushady/src/onnx/kernels/map.rs b/crates/compushady/src/onnx/kernels/map.rs
index 6bd6e634269c0a0d7efdb41157bce0a4ced49c09..8bdf7468e1fbf496ce76431103d60d00c24de82b 100644
--- a/crates/compushady/src/onnx/kernels/map.rs
+++ b/crates/compushady/src/onnx/kernels/map.rs
@@ -2,7 +2,7 @@
 //! with broadcasting, the copies of Concat and those of views (Transpose, Slice, Split, Expand,
 //! Gather).
 
-use super::{Kernel, Operand, activation, constants, storage};
+use super::{Kernel, Operand, activation, constants, scalar, storage_of};
 use crate::onnx::graph::{Arithmetic, Graph, Node, Op, Unary, ValueId};
 use crate::onnx::view::{View, collapse};
 
@@ -63,6 +63,8 @@ pub(crate) fn address(view: &View) -> String {
 }
 
 pub(crate) struct Map<'a> {
+    /// It knows what the buffers hold.
+    pub graph: &'a Graph,
     pub label: String,
     /// The sizes of the iteration: one thread each.
     pub dims: &'a [usize],
@@ -79,8 +81,9 @@ pub(crate) fn map(map: Map) -> Kernel {
     let mut views: Vec<View> = map.reads.iter().map(|(_, view)| view.clone()).collect();
     views.push(map.write.1);
     let dims = collapse(map.dims, &mut views);
-    let names: Vec<String> = (0..map.reads.len())
-        .map(|index| format!("r{index}: array<f32>"))
+    let reads = map.reads.iter().enumerate();
+    let names: Vec<String> = reads
+        .map(|(index, (id, _))| format!("r{index}: array<{}>", scalar(map.graph, *id)))
         .collect();
     let names: Vec<&str> = names.iter().map(String::as_str).collect();
     let mut values = String::new();
@@ -101,7 +104,7 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
 }}
 ",
         header = constants(&[("N", count), ("ROW", ROW)], &[]),
-        decl = storage(&names, "y"),
+        decl = storage_of(&names, "y", scalar(map.graph, map.write.0)),
         functions = map.functions,
         coordinates = coordinates(&dims),
         expression = map.expression,
@@ -149,6 +152,7 @@ pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
         Arithmetic::Min => ("Min", "", "min(a, b)"),
     };
     map(Map {
+        graph,
         label: format!("{name} ({})", node.name),
         dims: shape,
         reads: node
@@ -167,6 +171,7 @@ pub(crate) fn choice(graph: &Graph, node: &Node) -> Kernel {
     let output = node.outputs[0];
     let shape = graph.shape(output);
     map(Map {
+        graph,
         label: format!("Where ({})", node.name),
         dims: shape,
         reads: node
@@ -187,6 +192,7 @@ pub(crate) fn unary(graph: &Graph, node: &Node) -> Kernel {
     };
     let shape = graph.shape(node.outputs[0]);
     map(Map {
+        graph,
         label: format!("Unary ({})", node.name),
         dims: shape,
         reads: vec![(node.inputs[0], View::of(shape))],
@@ -203,6 +209,7 @@ pub(crate) fn view(graph: &Graph, node: &Node) -> Kernel {
     };
     let shape = graph.shape(node.outputs[0]);
     map(Map {
+        graph,
         label: format!("Copy ({})", node.name),
         dims: shape,
         reads: vec![(node.inputs[0], view.clone())],
@@ -213,6 +220,22 @@ pub(crate) fn view(graph: &Graph, node: &Node) -> Kernel {
     })
 }
 
+/// A float to an integer drops its fraction; one that is out of range becomes the nearest integer
+/// of 32 bits.
+pub(crate) fn convert(graph: &Graph, node: &Node) -> Kernel {
+    let shape = graph.shape(node.outputs[0]);
+    map(Map {
+        graph,
+        label: format!("Cast ({})", node.name),
+        dims: shape,
+        reads: vec![(node.inputs[0], View::of(shape))],
+        functions: "",
+        expression: &format!("{}(a)", scalar(graph, node.outputs[0])),
+        act: &[],
+        write: (node.outputs[0], View::of(shape)),
+    })
+}
+
 /// One copy per input that has elements, each into its own part of the output.
 pub(crate) fn concat(graph: &Graph, node: &Node, axis: usize) -> Vec<Kernel> {
     let output = node.outputs[0];
@@ -224,6 +247,7 @@ pub(crate) fn concat(graph: &Graph, node: &Node, axis: usize) -> Vec<Kernel> {
             continue;
         }
         kernels.push(map(Map {
+            graph,
             label: format!("Concat part {part} ({})", node.name),
             dims: shape,
             reads: vec![(*input, View::of(shape))],
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 8cfd40cdaedeb7c0b6864e342fc98cdb368b60e1..b524dbd7bac6c87ec7b8adf42e002639b1164229 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -10,7 +10,7 @@ mod reduce;
 mod resize;
 
 use crate::onnx::graph::{
-    Activation, Arithmetic, Graph, Node, Op, Pool, Reduction, Unary, ValueId,
+    Activation, Arithmetic, Element, Graph, Node, Op, Pool, Reduction, Unary, ValueId,
 };
 use crate::{Error, Result};
 
@@ -29,7 +29,7 @@ pub(crate) struct Kernel {
     pub source: String,
     /// Read-only storage buffers, at bindings `0..reads.len()`.
     pub reads: Vec<Operand>,
-    /// The read-write storage buffer, an `array<f32>` at binding `reads.len()`.
+    /// The read-write storage buffer, at binding `reads.len()`.
     pub write: ValueId,
     pub groups: [u32; 3],
 }
@@ -243,14 +243,28 @@ pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
     out
 }
 
+/// How WGSL names what the buffer of `value` holds.
+pub(crate) fn scalar(graph: &Graph, value: ValueId) -> &'static str {
+    match graph.element(value) {
+        Some(Element::I32) => "i32",
+        Some(Element::F32) => "f32",
+        None => unreachable!("the shape pass checked what the kernels read"),
+    }
+}
+
 /// The declarations of the buffers: `reads` as `name: type`, then `write` as an `array<f32>`.
 pub(crate) fn storage(reads: &[&str], write: &str) -> String {
+    storage_of(reads, write, "f32")
+}
+
+/// `storage` with what `write` is an array of.
+pub(crate) fn storage_of(reads: &[&str], write: &str, scalar: &str) -> String {
     let mut out = String::new();
     for (binding, read) in reads.iter().enumerate() {
         out += &format!("@group(0) @binding({binding}) var<storage, read> {read};\n");
     }
     out + &format!(
-        "@group(0) @binding({}) var<storage, read_write> {write}: array<f32>;\n",
+        "@group(0) @binding({}) var<storage, read_write> {write}: array<{scalar}>;\n",
         reads.len()
     )
 }
@@ -424,6 +438,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         Op::Unary(_) => vec![map::unary(graph, node)],
         Op::Where => vec![map::choice(graph, node)],
         Op::View(_) => vec![map::view(graph, node)],
+        Op::Convert { .. } => vec![map::convert(graph, node)],
         Op::Concat { axis } => {
             let rank = graph.shape(node.outputs[0]).len() as i64;
             let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis })
diff --git a/crates/compushady/src/onnx/passes/fold.rs b/crates/compushady/src/onnx/passes/fold.rs
index 9c24ebe1bef757367cd3c5a2715ee61cc615861b..6da120218914f526f0c13967d32adb894ecba07b 100644
--- a/crates/compushady/src/onnx/passes/fold.rs
+++ b/crates/compushady/src/onnx/passes/fold.rs
@@ -429,7 +429,7 @@ pub(crate) fn cast(data: &Data, to: i32) -> Option<Data> {
 mod tests {
     use super::{evaluate, filled, gather, range, range_length};
     use crate::Error;
-    use crate::onnx::graph::{Arithmetic, Data, Graph, Node, Op, lower};
+    use crate::onnx::graph::{Arithmetic, Data, Element, Graph, Node, Op, lower};
     use crate::onnx::passes::shapes::infer;
     use crate::onnx::proto::{self, parse_model};
     use crate::onnx::testing::{Attr, ModelBuilder};
@@ -736,13 +736,16 @@ mod tests {
 
         let computed = |to: i32| {
             let mut b = ModelBuilder::new(13);
-            b.input("x", &[1, 4]).output("y", &[1, 4]);
+            b.input("x", &[1, 4])
+                .output_of("y", i64::from(to), Some(&[1, 4]));
             b.node("Cast", &["x"], &["y"], &[Attr::Int("to", i64::from(to))]);
             graph(&b)
         };
         let g = computed(proto::FLOAT).unwrap();
         assert!(matches!(g.nodes[0].op, Op::Identity));
-        unsupported_error(computed(proto::INT64), "Cast_y");
+        let g = computed(proto::INT64).unwrap();
+        assert!(matches!(g.nodes[0].op, Op::Convert { to: Element::I32 }));
+        unsupported_error(computed(proto::BOOL), "output \"y\"");
     }
 
     #[test]
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index 296bcad4781bf4627885998fce67262dee72a629..2958cc879919f25aa22dcdd096e00e000227cb8f 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -5,7 +5,7 @@ use std::collections::{HashMap, HashSet};
 
 use crate::onnx::Dim;
 use crate::onnx::graph::{
-    Activation, Arithmetic, Coordinates, Data, Fill, Graph, Interpolation, Node, Op, Pool,
+    Activation, Arithmetic, Coordinates, Data, Element, Fill, Graph, Interpolation, Node, Op, Pool,
     Reduction, Taps, Unary, Value, ValueId, few_dimensions,
 };
 use crate::onnx::passes::{fold, resize};
@@ -821,6 +821,7 @@ fn float_operand(
         name: old.name.clone(),
         declared: None,
         shape: old.shape.clone(),
+        element: Element::F32,
         data: old
             .data
             .as_ref()
@@ -967,6 +968,9 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
         return Err(invalid(node, "an input of Range is missing"));
     }
     let input = shape_of(node.inputs[0])?;
+    if let Op::Binary { op, .. } = node.op {
+        check_operands(graph, node, op)?;
+    }
     let shape = match &node.op {
         Op::Conv {
             transposed,
@@ -1080,6 +1084,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
                 Some(Data::I64(_)) => proto::INT64,
                 Some(Data::U64(_)) => proto::UINT64,
                 Some(Data::Bool(_)) => proto::BOOL,
+                None if graph.element(node.inputs[0]) == Some(Element::I32) => proto::INT64,
                 _ => proto::FLOAT,
             };
             let to = to.unwrap_or(own);
@@ -1225,18 +1230,20 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return Ok(Outcome::Constant(shape, picked));
         }
         Op::Cast { to } => {
-            // A constant is converted with the others; what the model computes is floats.
+            // A constant is converted with the others.
             if graph.values[node.inputs[0]].data.is_none() {
-                if *to != proto::FLOAT {
-                    return Err(unsupported(
+                let element = Element::from_onnx(*to).ok_or_else(|| {
+                    let kind = ElementType::from_onnx(*to);
+                    unsupported(
                         node,
-                        format!(
-                            "Cast to {} of a tensor the model computes",
-                            ElementType::from_onnx(*to)
-                        ),
-                    ));
+                        format!("Cast to {kind} of a tensor the model computes"),
+                    )
+                })?;
+                if graph.element(node.inputs[0]) == Some(element) {
+                    return Ok(reshaped(node, input.to_vec()));
                 }
-                return Ok(reshaped(node, input.to_vec()));
+                let op = Op::Convert { to: element };
+                return Ok(Outcome::Becomes(op, vec![node.inputs[0]], input.to_vec()));
             }
             input.to_vec()
         }
@@ -1375,31 +1382,63 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
         Op::If { .. } => unreachable!("its branch has taken its place"),
         Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
+        Op::Convert { .. } => unreachable!("only this pass makes conversions"),
     };
     product(node, &shape)?;
     Ok(Outcome::Shape(shape))
 }
 
-/// Only graph inputs and the outputs of nodes get their buffers filled.
-fn reads_floats(graph: &Graph, node: &Node) -> Result<()> {
-    // The session uploads a float constant for the kernels that read their operands as they are.
-    // A MatMul of two constants would be computed here, which it is not.
-    let takes_constants = match node.op {
-        Op::Binary { .. } | Op::Where | Op::Concat { .. } => true,
-        Op::MatMul => node
-            .inputs
-            .iter()
-            .any(|id| graph.values[*id].data.is_none()),
-        _ => false,
+/// The two sides of a Binary are of one type, and the types are those the operator takes.
+fn check_operands(graph: &Graph, node: &Node, op: Arithmetic) -> Result<()> {
+    let sides = [graph.element(node.inputs[0]), graph.element(node.inputs[1])];
+    // Of constants alone it is computed on the CPU, which has more types.
+    if node
+        .inputs
+        .iter()
+        .all(|id| graph.values[*id].data.is_some())
+    {
+        return Ok(());
+    }
+    match (op, sides) {
+        (Arithmetic::Pow, sides) if sides != [Some(Element::F32); 2] => {
+            Err(unsupported(node, "Pow of integers the model computes"))
+        }
+        (_, [Some(a), Some(b)]) if a != b => Err(invalid(node, "floats with integers")),
+        _ => Ok(()),
+    }
+}
+
+/// Whether a buffer of 32-bit integers holds these.
+fn fits_i32(data: &[i64]) -> bool {
+    data.iter().all(|value| i32::try_from(*value).is_ok())
+}
+
+/// Only graph inputs and the outputs of nodes get their buffers filled. `fitting` are the integer
+/// constants already seen to fit: very many nodes can read one.
+fn reads_data(graph: &Graph, node: &Node, fitting: &mut HashSet<ValueId>) -> Result<()> {
+    // The session uploads a constant for the kernels that read their operands as they are. A
+    // MatMul of two constants would be computed here, which it is not.
+    let (floats, integers) = match node.op {
+        Op::Binary { .. } | Op::Where | Op::Concat { .. } => (true, true),
+        Op::MatMul => {
+            let computed = |id: &ValueId| graph.values[*id].data.is_none();
+            (node.inputs.iter().any(computed), false)
+        }
+        _ => (false, false),
     };
     for id in &node.inputs {
         let value = &graph.values[*id];
-        let what = match value.data {
+        let what = match &value.data {
             None => continue,
-            Some(Data::F32(_)) if takes_constants => continue,
-            Some(Data::I64(_) | Data::U64(_) | Data::Bool(_)) if takes_constants => {
-                "integer constant"
+            Some(Data::F32(_)) if floats => continue,
+            Some(Data::I64(data)) if integers => {
+                if fitting.contains(id) || fits_i32(data) {
+                    fitting.insert(*id);
+                    continue;
+                }
+                "constant, with integers of more than 32 bits,"
             }
+            Some(Data::I64(_) | Data::U64(_) | Data::Bool(_)) if floats => "integer constant",
             Some(_) => "constant",
         };
         return Err(unsupported(
@@ -1410,13 +1449,60 @@ fn reads_floats(graph: &Graph, node: &Node) -> Result<()> {
     Ok(())
 }
 
-/// `computed` are the outputs that folding wrote: the session uploads those of floats.
+/// What the output of a node that stays holds. Refuses inputs that its kernel does not read.
+fn output_element(graph: &Graph, node: &Node) -> Result<Element> {
+    let element = |index: usize| {
+        let id = node.inputs[index];
+        (graph.element(id)).ok_or_else(|| unsupported(node, "a constant of this type as data"))
+    };
+    let same = |first: usize| {
+        let kind = element(first)?;
+        for index in first + 1..node.inputs.len() {
+            if element(index)? != kind {
+                return Err(invalid(node, "floats with integers"));
+            }
+        }
+        Ok(kind)
+    };
+    match &node.op {
+        Op::Convert { to } => Ok(*to),
+        Op::Identity | Op::View(_) => element(0),
+        Op::Binary { .. } | Op::Concat { .. } => same(0),
+        Op::Where => same(1),
+        _ => {
+            for (index, id) in node.inputs.iter().enumerate() {
+                if element(index)? != Element::F32 {
+                    let name = &graph.values[*id].name;
+                    return Err(unsupported(node, format!("the integers {name:?} as data")));
+                }
+            }
+            Ok(Element::F32)
+        }
+    }
+}
+
+/// `computed` are the outputs that folding wrote: the session uploads those of floats and of
+/// integers.
 fn check_outputs(graph: &Graph, computed: &HashSet<ValueId>) -> Result<()> {
-    for id in &graph.outputs {
+    // Many outputs can be one value.
+    let mut fitting = HashSet::new();
+    for (id, declared) in graph.outputs.iter().zip(&graph.declared) {
         let value = &graph.values[*id];
-        let uploaded = computed.contains(id)
-            && matches!(&value.data, Some(Data::F32(data)) if !data.is_empty());
-        if value.data.is_some() && !uploaded {
+        let uploaded = match &value.data {
+            None => true,
+            Some(Data::F32(data)) => computed.contains(id) && !data.is_empty(),
+            Some(Data::I64(data)) => {
+                if fitting.insert(*id) && !fits_i32(data) {
+                    return Err(Error::Unsupported(format!(
+                        "ONNX output {:?} has integers of more than 32 bits",
+                        value.name
+                    )));
+                }
+                computed.contains(id) && !data.is_empty()
+            }
+            Some(_) => false,
+        };
+        if !uploaded {
             return Err(Error::Unsupported(format!(
                 "ONNX output {:?} is a constant",
                 value.name
@@ -1428,6 +1514,12 @@ fn check_outputs(graph: &Graph, computed: &HashSet<ValueId>) -> Result<()> {
                 value.name
             )));
         }
+        if declared.is_some() && *declared != graph.element(*id) {
+            return Err(Error::Value(format!(
+                "ONNX output {:?} is not of the element type the file says",
+                value.name
+            )));
+        }
     }
     Ok(())
 }
@@ -1436,6 +1528,7 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
     set_inputs(graph, given)?;
     let mut converted = HashMap::new();
     let mut computed = HashSet::new();
+    let mut fitting = HashSet::new();
     let mut folded = 0;
     let mut kept = Vec::with_capacity(graph.nodes.len());
     // The next one last: the nodes of a branch take the place of its If.
@@ -1481,11 +1574,13 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
             continue;
         }
         folded += indices;
-        reads_floats(graph, &node)?;
+        reads_data(graph, &node, &mut fitting)?;
+        let element = output_element(graph, &node)?;
         if shape.contains(&0) {
             return Err(unsupported(&node, "an output with no elements"));
         }
         graph.values[output].shape = Some(shape);
+        graph.values[output].element = element;
         kept.push(node);
     }
     graph.nodes = kept;
@@ -2079,18 +2174,13 @@ mod tests {
             read("GlobalAveragePool", &["c"]),
             "the constant \"c\" as data",
         );
-        for name in ["i", "t"] {
-            unsupported_error(read("Add", &["x", name]), "Add_y");
-            unsupported_error(read("Add", &["x", name]), "the integer constant");
-        }
+        value_error(read("Add", &["x", "i"]), "floats with integers");
+        unsupported_error(read("Add", &["x", "t"]), "Add_y");
+        unsupported_error(read("Add", &["x", "t"]), "the integer constant");
     }
 
     #[test]
     fn a_constant_graph_output_is_unsupported() {
-        let mut b = ModelBuilder::new(12);
-        b.input("x", &[1, 4]).output("s", &[2]);
-        b.node("Shape", &["x"], &["s"], &[]);
-        unsupported_error(graph(&b, &[]), "output \"s\"");
         let mut b = ModelBuilder::new(12);
         b.input("x", &[1, 4]).output("c", &[1]);
         b.floats("c", &[1], &[1.0]);
@@ -2579,7 +2669,9 @@ mod tests {
     fn views_of_constants() {
         let build = |op: &str, integers: bool| {
             let mut b = ModelBuilder::new(13);
-            b.input("x", &[1]).output("y", &[-1]);
+            let element = if integers { proto::INT64 } else { proto::FLOAT };
+            b.input("x", &[1])
+                .output_of("y", element.into(), Some(&[-1]));
             if integers {
                 b.ints("c", &[1, 3], &[1, 2, 3]);
             } else {
@@ -2588,10 +2680,10 @@ mod tests {
             b.node(op, &["c"], &["y"], &[]);
             graph(&b, &[])
         };
-        // Computed here: floats are then uploaded, integers cannot be an output.
+        // Computed here and then uploaded.
         for op in ["Transpose", "Squeeze", "Identity"] {
             assert!(build(op, false).unwrap().nodes.is_empty(), "{op}");
-            unsupported_error(build(op, true), "output \"y\" is a constant");
+            assert!(build(op, true).unwrap().nodes.is_empty(), "{op}");
         }
         let mut b = ModelBuilder::new(13);
         b.input("x", &[1, 2]).output("y", &[1, 2]);
@@ -2839,7 +2931,7 @@ mod tests {
         assert_eq!(g.nodes[1].inputs[0], condition, "converted once");
         unsupported_error(of(&["x", "x", "low"]), "a condition the model computes");
         value_error(of(&["i", "x", "low"]), "not boolean");
-        unsupported_error(of(&["mask", "x", "i"]), "Where_y");
+        value_error(of(&["mask", "x", "i"]), "Where_y");
         value_error(of(&["wide", "x", "low"]), "broadcast");
     }
 
@@ -3534,4 +3626,105 @@ mod tests {
         assert_eq!(shape_of(&gathers(4).unwrap(), "g3"), [INDICES, 0]);
         unsupported_error(gathers(5), "values computed on the CPU");
     }
+
+    /// The model of one node on the integer inputs `i` and `j`, the floats `x` and what `more`
+    /// adds. The file leaves out the type of its output.
+    fn mixed(
+        op: &str,
+        inputs: &[&str],
+        attrs: &[Attr],
+        more: impl Fn(&mut ModelBuilder),
+    ) -> crate::Result<Graph> {
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[2, 3])
+            .input_of("i", 7, Some(&[2, 3]))
+            .input_of("j", 6, Some(&[3]))
+            .output_of("y", 0, None);
+        more(&mut b);
+        b.node(op, inputs, &["y"], attrs);
+        graph(&b, &[])
+    }
+
+    fn element(result: crate::Result<Graph>) -> Element {
+        let graph = result.unwrap();
+        graph.element(graph.outputs[0]).unwrap()
+    }
+
+    #[test]
+    fn integers_go_through_the_nodes_that_take_them() {
+        let same = |op: &str, inputs: &[&str]| element(mixed(op, inputs, &[], |_| ()));
+        for op in ["Add", "Sub", "Mul", "Div", "Max", "Min"] {
+            assert_eq!(same(op, &["i", "j"]), Element::I32, "{op}");
+        }
+        assert_eq!(same("Transpose", &["i"]), Element::I32);
+        assert_eq!(same("Identity", &["i"]), Element::I32);
+        // The shape alone, which is a constant.
+        assert_eq!(same("Shape", &["i"]), Element::I32);
+        let axis = [Attr::Int("axis", 0)];
+        let joined = mixed("Concat", &["i", "i"], &axis, |_| ());
+        assert_eq!(element(joined), Element::I32);
+        let chosen = mixed("Where", &["mask", "i", "j"], &[], |b| {
+            b.bools("mask", &[2, 1], &[true, false]);
+        });
+        assert_eq!(element(chosen), Element::I32);
+        let to = |to: i64, from: &str| mixed("Cast", &[from], &[Attr::Int("to", to)], |_| ());
+        assert_eq!(element(to(1, "i")), Element::F32);
+        assert_eq!(element(to(7, "x")), Element::I32);
+        // Both are 32 bits here.
+        assert!(matches!(to(6, "i").unwrap().nodes[0].op, Op::Identity));
+        unsupported_error(to(9, "i"), "Cast to bool");
+    }
+
+    #[test]
+    fn integers_where_only_floats_are_taken() {
+        let of = |op: &str, inputs: &[&str]| mixed(op, inputs, &[], |_| ());
+        for op in ["Relu", "Softmax", "ReduceMean"] {
+            unsupported_error(of(op, &["i"]), &format!("{op}_y"));
+        }
+        unsupported_error(of("MatMul", &["i", "j"]), "the integers \"i\" as data");
+        unsupported_error(of("Pow", &["i", "j"]), "Pow of integers");
+        unsupported_error(of("Pow", &["x", "j"]), "Pow of integers");
+        value_error(of("Add", &["x", "j"]), "floats with integers");
+        value_error(of("Add", &["i", "x"]), "floats with integers");
+        value_error(
+            mixed("Concat", &["x", "i"], &[Attr::Int("axis", 0)], |_| ()),
+            "floats with",
+        );
+    }
+
+    #[test]
+    fn integer_constants_must_fit_32_bits() {
+        let add = |value: i64| {
+            mixed("Add", &["i", "c"], &[], |b| {
+                b.ints("c", &[1], &[value]);
+            })
+        };
+        assert_eq!(element(add(i64::from(i32::MIN))), Element::I32);
+        assert_eq!(element(add(i64::from(i32::MAX))), Element::I32);
+        unsupported_error(add(i64::from(i32::MAX) + 1), "more than 32 bits");
+        // As an output too. In between, on the CPU, they have all their bits.
+        let output = |value: i64| {
+            mixed("Div", &["c", "d"], &[], |b| {
+                b.ints("c", &[1], &[value]).ints("d", &[1], &[4]);
+            })
+        };
+        assert_eq!(element(output(1 << 32)), Element::I32);
+        unsupported_error(
+            output(1 << 40),
+            "output \"y\" has integers of more than 32 bits",
+        );
+    }
+
+    #[test]
+    fn an_output_has_the_type_the_file_says() {
+        let of = |element: i64| {
+            let mut b = ModelBuilder::new(13);
+            b.input("x", &[2, 3]).output_of("y", element, None);
+            b.node("Shape", &["x"], &["y"], &[]);
+            graph(&b, &[])
+        };
+        assert_eq!(element(of(7)), Element::I32);
+        assert_eq!(element(of(0)), Element::I32);
+        value_error(of(1), "element type");
+    }
 }
diff --git a/crates/compushady/src/onnx/session.rs b/crates/compushady/src/onnx/session.rs
index f3870db9274c9ac02e29c4184b2ba221bb679d2e..6035a40bc1660341117dad9a7776bd4bf3e291e0 100644
--- a/crates/compushady/src/onnx/session.rs
+++ b/crates/compushady/src/onnx/session.rs
@@ -3,7 +3,7 @@
 use std::collections::HashMap;
 
 use super::kernels::{self, Operand};
-use super::{Model, graph, passes, proto};
+use super::{ElementType, Model, graph, passes, proto};
 use crate::{
     Buffer, BufferDesc, CommandList, Compute, ComputeDesc, CopyRegion, Device, Error, Fence,
     HeapType, RecordedList, Result, shaders,
@@ -25,7 +25,8 @@ impl Options {
     }
 }
 
-/// An input or an output: 32-bit floats in ONNX order in a default-heap buffer of stride 4.
+/// An input or an output: 32-bit floats, or signed 32-bit integers where the model has int32 or
+/// int64, in ONNX order in a default-heap buffer of stride 4.
 ///
 /// Reshape, Flatten, Squeeze, Unsqueeze, Identity (which Dropout is), a Cast to float, a Pow by 1,
 /// a Max or Min of one input, and an If that passes a value through move no data. Nor does a
@@ -36,10 +37,11 @@ impl Options {
 pub struct Tensor {
     buffer: Buffer,
     shape: Vec<usize>,
+    element_type: ElementType,
 }
 
 impl Tensor {
-    /// The elements as 32-bit floats in ONNX order.
+    /// The elements in ONNX order, 4 bytes each.
     pub fn buffer(&self) -> &Buffer {
         &self.buffer
     }
@@ -48,6 +50,12 @@ impl Tensor {
     pub fn shape(&self) -> &[usize] {
         &self.shape
     }
+
+    /// What the buffer holds: [`ElementType::Float32`], or [`ElementType::Int32`] also where the
+    /// model has int64.
+    pub fn element_type(&self) -> ElementType {
+        self.element_type
+    }
 }
 
 struct Step {
@@ -82,16 +90,19 @@ fn buffer_bytes(dimensions: &[usize], limit: u64, what: impl FnOnce() -> String)
     }
 }
 
+fn float_bytes(data: &[f32]) -> Vec<u8> {
+    data.iter().flat_map(|v| v.to_le_bytes()).collect()
+}
+
 /// Uploads weights into a buffer of `size` bytes.
-fn constant(device: &Device, data: &[f32], size: u64, stride: u32) -> Result<Buffer> {
-    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
+fn constant(device: &Device, bytes: &[u8], size: u64, stride: u32) -> Result<Buffer> {
     let size = size.max(u64::from(stride));
     let staging = device.create_buffer(BufferDesc {
         size,
         heap_type: HeapType::Upload,
         ..Default::default()
     })?;
-    staging.upload(&bytes, 0)?;
+    staging.upload(bytes, 0)?;
     let buffer = device.create_buffer(BufferDesc {
         size,
         stride,
@@ -129,10 +140,16 @@ impl Session {
             })?;
             let buffer = match &graph.values[root].data {
                 Some(data) => {
-                    let graph::Data::F32(data) = data else {
-                        unreachable!("the shape pass lets kernels read floats only")
+                    let bytes = match data {
+                        graph::Data::F32(data) => float_bytes(data),
+                        // The shape pass checked that they fit.
+                        graph::Data::I64(data) => data
+                            .iter()
+                            .flat_map(|v| (*v as i32).to_le_bytes())
+                            .collect(),
+                        _ => unreachable!("the shape pass lets kernels read no others"),
                     };
-                    constant(device, data, size, 4)?
+                    constant(device, &bytes, size, 4)?
                 }
                 None => device.create_buffer(BufferDesc {
                     size,
@@ -156,7 +173,7 @@ impl Session {
                             let size = buffer_bytes(&[data.len()], limit, || {
                                 format!("ONNX kernel {}: its weights", kernel.label)
                             })?;
-                            constant(device, data, size, *stride)?
+                            constant(device, &float_bytes(data), size, *stride)?
                         }
                     });
                 }
@@ -204,6 +221,10 @@ impl Session {
                 Tensor {
                     buffer: buffer_of(value)?,
                     shape: graph.shape(value).to_vec(),
+                    element_type: match graph.element(value) {
+                        Some(graph::Element::I32) => ElementType::Int32,
+                        _ => ElementType::Float32,
+                    },
                 },
             ))
         };
````

- [ ] **Step 4: Run both suites.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 256 and 61 passed, no warning about `onnx`. The conformance test is not run until Task 5: its list of refused cases is brought up to date there.

- [ ] **Step 5: Commit.**

```bash
git commit -m "onnx: tensors of integers"
```

### Task 2: Mod

`Mod` with both meanings of `fmod`, for integers and floats.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/map.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/fold.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Graph::element`
- Produces: `Arithmetic::Mod`, `Arithmetic::Fmod`

WGSL leaves an integer division by zero defined, so no guard is needed for it; a remainder by an infinite float is handled by its bits, as shader compilers may assume there are none.

- [ ] **Step 1: Apply the device tests.**

````diff
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 8a8aa528b6f1bd44825a6d1a13dde2da2a32b98e..f5beb51dedc29646d00857fb539cd5266d0ca7c9 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -2250,3 +2250,35 @@ fn casts_between_floats_and_integers() {
         ],
     );
 }
+
+#[test]
+fn remainders_of_every_sign() {
+    let (x, z) = (vec![7, -7, 7, -7, 6, 65536], vec![3, 3, -3, -3, -3, 65536]);
+    let mut b = ModelBuilder::new(13);
+    b.input_of("x", 7, Some(&[6]))
+        .input_of("z", 7, Some(&[6]))
+        .input("f", &[4])
+        .output_of("floor", 7, None)
+        .output_of("trunc", 7, None)
+        .output("float", &[4])
+        .output("round", &[4]);
+    b.floats("g", &[4], &[3.0, 3.0, -3.0, -2.5]);
+    b.node("Mod", &["x", "z"], &["floor"], &[]);
+    b.node("Mod", &["x", "z"], &["trunc"], &[Attr::Int("fmod", 1)]);
+    b.node("Mod", &["f", "g"], &["float"], &[Attr::Int("fmod", 1)]);
+    b.node("Mod", &["f", "g"], &["round"], &[]);
+    run_typed(
+        &b,
+        &[
+            ("x", I(x)),
+            ("z", I(z)),
+            ("f", F(vec![7.5, -7.5, 7.5, -6.0])),
+        ],
+        &[
+            ("floor", &[6], I(vec![1, 2, -2, -1, 0, 0])),
+            ("trunc", &[6], I(vec![1, -1, 1, -1, 0, 0])),
+            ("float", &[4], F(vec![1.5, -1.5, 1.5, -1.0])),
+            ("round", &[4], F(vec![1.5, 1.5, -1.5, -1.0])),
+        ],
+    );
+}
````

- [ ] **Step 2: See them fail.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: the new tests fail with an unsupported operator or form.

- [ ] **Step 3: Apply the code**, with its unit tests.

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 11ce213de9617a6a4f7670071b93759c3cdb513b..09c0ad990a846d81633fbe20ccf8333317e98c04 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -67,6 +67,11 @@ pub(crate) enum Arithmetic {
     Pow,
     Max,
     Min,
+    /// The remainder with the sign of the divisor. Of floats only since operator set 28; before it
+    /// they are not refused, as nothing else could be meant.
+    Mod,
+    /// The remainder with the sign of the dividend, C's `fmod`.
+    Fmod,
 }
 
 /// What a reduction makes of a block of values.
@@ -408,6 +413,7 @@ const SUPPORTED: &[&str] = &[
     "Mul",
     "Div",
     "Pow",
+    "Mod",
     "Relu",
     "Clip",
     "Sigmoid",
@@ -517,7 +523,7 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Split" | "Squeeze" | "Unsqueeze" if opset < 13 => 1,
         "Split" | "Squeeze" | "Unsqueeze" | "Expand" | "Gather" => 2,
         "Conv" | "ConvTranspose" | "Range" | "Where" => 3,
-        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Equal" | "MatMul" | "Reshape" => 2,
+        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "Equal" | "MatMul" | "Reshape" => 2,
         "ReduceMean" | "ReduceMax" | "ReduceL2" if opset >= 18 => 2,
         "Gemm" => 3,
         "Clip" if opset >= 11 => 3,
@@ -1438,6 +1444,15 @@ fn lower_nodes(protos: &[NodeProto], opset: i64, table: &mut Values) -> Result<V
                     _ => (Op::Identity, first()?),
                 }
             }
+            "Mod" => {
+                let op = match attrs.int("fmod", 0)? {
+                    0 => Arithmetic::Mod,
+                    1 => Arithmetic::Fmod,
+                    other => return Err(invalid(node, format!("fmod is {other}"))),
+                };
+                let act = Vec::new();
+                (Op::Binary { op, act }, all.clone())
+            }
             "Where" => (Op::Where, all.clone()),
             "Equal" => (Op::Equal, all.clone()),
             "Sigmoid" => (Op::Unary(vec![Unary::Sigmoid]), first()?),
diff --git a/crates/compushady/src/onnx/kernels/map.rs b/crates/compushady/src/onnx/kernels/map.rs
index 8bdf7468e1fbf496ce76431103d60d00c24de82b..8361e4572e9386dd08076f1571c84dd0585e7694 100644
--- a/crates/compushady/src/onnx/kernels/map.rs
+++ b/crates/compushady/src/onnx/kernels/map.rs
@@ -3,7 +3,7 @@
 //! Gather).
 
 use super::{Kernel, Operand, activation, constants, scalar, storage_of};
-use crate::onnx::graph::{Arithmetic, Graph, Node, Op, Unary, ValueId};
+use crate::onnx::graph::{Arithmetic, Element, Graph, Node, Op, Unary, ValueId};
 use crate::onnx::view::{View, collapse};
 
 /// Values a row of the dispatch: one dimension holds at most 65535 groups.
@@ -136,12 +136,41 @@ const POWER: &str = "fn power(a: f32, b: f32) -> f32 {
 }
 ";
 
+/// By way of the division, which WGSL defines for every two integers; Vulkan leaves the remainder of
+/// negative ones open.
+const REMAINDER: &str = "fn remainder(a: i32, b: i32) -> i32 { return a - a / b * b; }
+";
+
+/// All of `a` when `b` is infinite, seen by its bits: a compiler may take no float for infinite.
+const FLOAT_REMAINDER: &str = "fn remainder(a: f32, b: f32) -> f32 {
+    if ((bitcast<u32>(b) & 0x7fffffffu) == 0x7f800000u) { return a; }
+    return a % b;
+}
+";
+
+/// `remainder`, with the sign of `b`.
+fn modulo(scalar: &str, remainder: &str) -> String {
+    format!(
+        "{remainder}fn modulo(a: {scalar}, b: {scalar}) -> {scalar} {{
+    let rest = remainder(a, b);
+    if (rest != 0 && (rest < 0) != (b < 0)) {{ return rest + b; }}
+    return rest;
+}}
+"
+    )
+}
+
 pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
     let Op::Binary { op, act } = &node.op else {
         unreachable!()
     };
     let output = node.outputs[0];
     let shape = graph.shape(output);
+    let remainder = match graph.element(output) {
+        Some(Element::I32) => REMAINDER,
+        _ => FLOAT_REMAINDER,
+    };
+    let modulo = modulo(scalar(graph, output), remainder);
     let (name, functions, expression) = match op {
         Arithmetic::Add => ("Add", "", "a + b"),
         Arithmetic::Sub => ("Sub", "", "a - b"),
@@ -150,6 +179,8 @@ pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
         Arithmetic::Pow => ("Pow", POWER, "power(a, b)"),
         Arithmetic::Max => ("Max", "", "max(a, b)"),
         Arithmetic::Min => ("Min", "", "min(a, b)"),
+        Arithmetic::Mod => ("Mod", &modulo[..], "modulo(a, b)"),
+        Arithmetic::Fmod => ("Mod", remainder, "remainder(a, b)"),
     };
     map(Map {
         graph,
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index b524dbd7bac6c87ec7b8adf42e002639b1164229..581336403195c4e6c154a903b889a0c992200da7 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -228,7 +228,11 @@ pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
                     Arithmetic::Sub => "-",
                     Arithmetic::Mul => "*",
                     Arithmetic::Div => "/",
-                    Arithmetic::Pow | Arithmetic::Max | Arithmetic::Min => {
+                    Arithmetic::Pow
+                    | Arithmetic::Max
+                    | Arithmetic::Min
+                    | Arithmetic::Mod
+                    | Arithmetic::Fmod => {
                         unreachable!("the shape pass makes no such step")
                     }
                 };
diff --git a/crates/compushady/src/onnx/passes/fold.rs b/crates/compushady/src/onnx/passes/fold.rs
index 6da120218914f526f0c13967d32adb894ecba07b..f706b4754644f7853a05ea60ec0246446ff5343a 100644
--- a/crates/compushady/src/onnx/passes/fold.rs
+++ b/crates/compushady/src/onnx/passes/fold.rs
@@ -117,6 +117,11 @@ fn float(op: Arithmetic, a: f32, b: f32) -> f32 {
         Arithmetic::Pow => a.powf(b),
         Arithmetic::Max => a.max(b),
         Arithmetic::Min => a.min(b),
+        Arithmetic::Fmod => a % b,
+        Arithmetic::Mod => match a % b {
+            rest if rest != 0.0 && (rest < 0.0) != (b < 0.0) => rest + b,
+            rest => rest,
+        },
     }
 }
 
@@ -129,6 +134,15 @@ fn integer(node: &Node, op: Arithmetic, a: i64, b: i64) -> Result<i64> {
         Arithmetic::Pow => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
         Arithmetic::Max => Some(a.max(b)),
         Arithmetic::Min => Some(a.min(b)),
+        Arithmetic::Fmod => a.checked_rem(b),
+        // The sum is of two numbers of opposite signs.
+        Arithmetic::Mod => (a.checked_rem(b)).map(|rest| {
+            if rest != 0 && (rest < 0) != (b < 0) {
+                rest + b
+            } else {
+                rest
+            }
+        }),
     };
     result.ok_or_else(|| invalid(node, format!("{op:?} of the integers {a} and {b}")))
 }
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index 2958cc879919f25aa22dcdd096e00e000227cb8f..a89cdfdd1ebdb0cdec61820ae2ceece3652e574f 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -756,7 +756,7 @@ fn with_scalar(graph: &Graph, node: &Node, op: Arithmetic, shape: &[usize]) -> O
         Arithmetic::Pow if value == 1.0 => vec![],
         Arithmetic::Pow if value == 2.0 => vec![Unary::Square],
         Arithmetic::Pow if value == 0.5 => vec![Unary::Sqrt],
-        Arithmetic::Pow => return None,
+        Arithmetic::Pow | Arithmetic::Mod | Arithmetic::Fmod => return None,
         Arithmetic::Max => vec![Unary::Clamp(Activation {
             min: Some(value),
             max: None,
@@ -3653,7 +3653,7 @@ mod tests {
     #[test]
     fn integers_go_through_the_nodes_that_take_them() {
         let same = |op: &str, inputs: &[&str]| element(mixed(op, inputs, &[], |_| ()));
-        for op in ["Add", "Sub", "Mul", "Div", "Max", "Min"] {
+        for op in ["Add", "Sub", "Mul", "Div", "Max", "Min", "Mod"] {
             assert_eq!(same(op, &["i", "j"]), Element::I32, "{op}");
         }
         assert_eq!(same("Transpose", &["i"]), Element::I32);
@@ -3690,6 +3690,9 @@ mod tests {
             mixed("Concat", &["x", "i"], &[Attr::Int("axis", 0)], |_| ()),
             "floats with",
         );
+        assert_eq!(element(of("Mod", &["x", "x"])), Element::F32);
+        let whole = mixed("Mod", &["x", "x"], &[Attr::Int("fmod", 1)], |_| ());
+        assert_eq!(element(whole), Element::F32);
     }
 
     #[test]
@@ -3727,4 +3730,25 @@ mod tests {
         assert_eq!(element(of(0)), Element::I32);
         value_error(of(1), "element type");
     }
+
+    #[test]
+    fn a_mod_of_constants() {
+        let of = |fmod: i64| {
+            let g = mixed("Mod", &["a", "b"], &[Attr::Int("fmod", fmod)], |b| {
+                b.ints("a", &[4], &[7, -7, 7, -7])
+                    .ints("b", &[4], &[3, 3, -3, -3]);
+            });
+            constant(&g.unwrap(), "y").clone()
+        };
+        assert_eq!(of(0), Data::I64(vec![1, 2, -2, -1]));
+        assert_eq!(of(1), Data::I64(vec![1, -1, 1, -1]));
+        value_error(
+            mixed("Mod", &["i", "i"], &[Attr::Int("fmod", 2)], |_| ()),
+            "fmod is 2",
+        );
+        let by_zero = mixed("Mod", &["a", "b"], &[], |b| {
+            b.ints("a", &[1], &[1]).ints("b", &[1], &[0]);
+        });
+        value_error(by_zero, "Mod_y");
+    }
 }
````

- [ ] **Step 4: Run both suites.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 257 and 62 passed, no warning about `onnx`. The conformance test is not run until Task 5: its list of refused cases is brought up to date there.

- [ ] **Step 5: Commit.**

```bash
git commit -m "onnx: Mod"
```

### Task 3: Gather by indices the GPU reads

A Gather whose indices are computed, are an input, or are constants with uneven steps.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Create: `crates/compushady/src/onnx/kernels/gather.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Element`, `kernels::storage_of`
- Produces: `Op::Pick { axis }`, `kernels::gather::pick`

A negative index counts from the end. One out of range takes the nearest slice: a shader cannot raise an error.

- [ ] **Step 1: Apply the device tests.**

````diff
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index f5beb51dedc29646d00857fb539cd5266d0ca7c9..06528cbc6b09027e4b51ba40eb1354a85a2ec656 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -2282,3 +2282,82 @@ fn remainders_of_every_sign() {
         ],
     );
 }
+
+#[test]
+fn gather_by_indices_of_the_caller() {
+    let x = ramp(2 * 5 * 3, 0.1);
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[2, 5, 3])
+        .input_of("i", 7, Some(&[2, 2]))
+        .output("inner", &[2, 2, 2, 3])
+        .output("last", &[2, 5, 2, 2])
+        .output("table", &[2, 2, 2])
+        .output("uneven", &[2, 3, 3])
+        .output_of("whole", 7, None);
+    b.floats("t", &[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
+    b.ints("j", &[3], &[4, 0, -4])
+        .ints("n", &[3], &[10, 20, 30]);
+    b.node("Gather", &["x", "i"], &["inner"], &[Attr::Int("axis", 1)]);
+    b.node("Gather", &["x", "i"], &["last"], &[Attr::Int("axis", -1)]);
+    b.node("Gather", &["t", "i"], &["table"], &[]);
+    b.node("Gather", &["x", "j"], &["uneven"], &[Attr::Int("axis", 1)]);
+    b.node("Gather", &["n", "i"], &["whole"], &[]);
+    let i = [2, 0, -1, 1i32];
+    // Where an index of an axis of `size` is.
+    let at = |k: usize, size: i32| i[k].rem_euclid(size) as usize;
+    let inner = (0..2 * 4 * 3).map(|o| x[(o / 12 * 5 + at(o / 3 % 4, 5)) * 3 + o % 3]);
+    let last = (0..10 * 4).map(|o| x[o / 4 * 3 + at(o % 4, 3)]);
+    let table = (0..4 * 2).map(|o| (at(o / 2, 4) * 2 + o % 2) as f32);
+    let uneven = (0..2 * 3 * 3).map(|o| x[(o / 9 * 5 + [4, 0, 1][o / 3 % 3]) * 3 + o % 3]);
+    let whole = (0..4).map(|o| [10, 20, 30][at(o, 3)]);
+    run_typed(
+        &b,
+        &[("x", F(x.clone())), ("i", I(i.to_vec()))],
+        &[
+            ("inner", &[2, 2, 2, 3], F(inner.collect())),
+            ("last", &[2, 5, 2, 2], F(last.collect())),
+            ("table", &[2, 2, 2], F(table.collect())),
+            ("uneven", &[2, 3, 3], F(uneven.collect())),
+            ("whole", &[2, 2], I(whole.collect())),
+        ],
+    );
+}
+
+#[test]
+fn an_index_out_of_range_reads_the_nearest_slice() {
+    let mut b = ModelBuilder::new(13);
+    b.input_of("i", 7, Some(&[6])).output("y", &[6]);
+    b.floats("t", &[3], &[1.0, 2.0, 3.0]);
+    b.node("Gather", &["t", "i"], &["y"], &[]);
+    run_typed(
+        &b,
+        &[("i", I(vec![3, -4, i32::MAX, i32::MIN, 2, -3]))],
+        &[("y", &[6], F(vec![3.0, 1.0, 3.0, 1.0, 3.0, 1.0]))],
+    );
+}
+
+#[test]
+fn a_counter_that_picks_a_row_and_goes_round() {
+    // The state of a model that runs step by step: a table is read at the step, which is then
+    // increased and wraps.
+    let mut b = ModelBuilder::new(13);
+    b.input_of("step", 7, Some(&[1]))
+        .output("y", &[1, 2])
+        .output_of("next", 7, Some(&[1]));
+    b.floats("t", &[4, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
+    b.ints("one", &[], &[1]).ints("four", &[], &[4]);
+    b.node("Gather", &["t", "step"], &["y"], &[]);
+    b.node("Add", &["step", "one"], &["more"], &[]);
+    b.node("Mod", &["more", "four"], &["next"], &[]);
+    for step in 0..4 {
+        let row = vec![step as f32 * 2.0, step as f32 * 2.0 + 1.0];
+        run_typed(
+            &b,
+            &[("step", I(vec![step]))],
+            &[
+                ("y", &[1, 2], F(row)),
+                ("next", &[1], I(vec![(step + 1) % 4])),
+            ],
+        );
+    }
+}
````

- [ ] **Step 2: See them fail.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: the new tests fail with an unsupported operator or form.

- [ ] **Step 3: Apply the code**, with its unit tests.

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 09c0ad990a846d81633fbe20ccf8333317e98c04..1ae1f784bec3c52350f07b9550784139c2a03137 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -261,9 +261,14 @@ pub(crate) enum Op {
         start: i64,
         end: Option<i64>,
     },
+    /// As the file gives it, until the shape pass makes it a `View` or a `Pick`.
     Gather {
         axis: i64,
     },
+    /// The slices of input 0 along `axis` that the integers of input 1 say.
+    Pick {
+        axis: usize,
+    },
     Transpose {
         perm: Option<Vec<i64>>,
     },
diff --git a/crates/compushady/src/onnx/kernels/gather.rs b/crates/compushady/src/onnx/kernels/gather.rs
new file mode 100644
index 0000000000000000000000000000000000000000..c6e298605b4fae46c6bb3d7f13ab8e1955ec83f9
--- /dev/null
+++ b/crates/compushady/src/onnx/kernels/gather.rs
@@ -0,0 +1,65 @@
+//! Gather by indices that are read on the GPU: one thread per value of the output.
+
+use super::map::{ROW, address, coordinates, groups};
+use super::{Kernel, Operand, constants, scalar, storage_of};
+use crate::onnx::graph::{Graph, Node};
+use crate::onnx::view::{View, collapse};
+
+/// Slices of input 0 along `axis`. A negative index counts from the end. One that is out of range,
+/// which is an error in ONNX and only known here, takes the first slice or the last.
+pub(crate) fn pick(graph: &Graph, node: &Node, axis: usize) -> Kernel {
+    let (input, at) = (graph.shape(node.inputs[0]), graph.shape(node.inputs[1]));
+    let output = graph.shape(node.outputs[0]);
+    let own = View::of(input);
+    // The coordinates of the output are those of the input, with those of the indices in the
+    // place of the axis.
+    let after = input.len() - axis - 1;
+    let strides = [
+        &own.strides[..axis],
+        &vec![0; at.len()],
+        &own.strides[axis + 1..],
+    ]
+    .concat();
+    let slice = View { offset: 0, strides };
+    let strides = [vec![0; axis], View::of(at).strides, vec![0; after]].concat();
+    let index = View { offset: 0, strides };
+    let mut views = [slice, index];
+    let dims = collapse(output, &mut views);
+    let count: usize = output.iter().product();
+    let element = scalar(graph, node.outputs[0]);
+    let source = format!(
+        "{header}{decl}
+@compute @workgroup_size(64, 1, 1)
+fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
+    let i = id.y * ROW + id.x;
+    if (id.x >= ROW || i >= N) {{ return; }}
+{coordinates}    let given = at[{index}];
+    let place = clamp(select(given, given + SIZE, given < 0), 0, SIZE - 1);
+    y[i] = x[{slice} + u32(place) * STRIDE];
+}}
+",
+        header = constants(
+            &[
+                ("N", count),
+                ("ROW", ROW),
+                ("STRIDE", own.strides[axis] as usize)
+            ],
+            &[("SIZE", input[axis])],
+        ),
+        decl = storage_of(
+            &[&format!("x: array<{element}>"), "at: array<i32>"],
+            "y",
+            element
+        ),
+        coordinates = coordinates(&dims),
+        index = address(&views[1]),
+        slice = address(&views[0]),
+    );
+    Kernel {
+        label: format!("Gather ({})", node.name),
+        source,
+        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
+        write: node.outputs[0],
+        groups: groups(count),
+    }
+}
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 581336403195c4e6c154a903b889a0c992200da7..b680e5421f23f7eadcbfb2357076156b5c1188e8 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -2,6 +2,7 @@
 //! the kernels are WGSL, so another emitter can replace it.
 
 mod conv;
+mod gather;
 pub(crate) mod map;
 mod matrix;
 mod pad;
@@ -443,6 +444,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         Op::Where => vec![map::choice(graph, node)],
         Op::View(_) => vec![map::view(graph, node)],
         Op::Convert { .. } => vec![map::convert(graph, node)],
+        Op::Pick { axis } => vec![gather::pick(graph, node, *axis)],
         Op::Concat { axis } => {
             let rank = graph.shape(node.outputs[0]).len() as i64;
             let axis = usize::try_from(if *axis < 0 { axis + rank } else { *axis })
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index a89cdfdd1ebdb0cdec61820ae2ceece3652e574f..a4f27faf0bbfa5af9945fa076becb4d3d5bc10a5 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -1188,12 +1188,20 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return Ok(Outcome::Constant(vec![end - start], Data::I64(data)));
         }
         Op::Gather { axis: a } => {
-            let indices = integers(node.inputs[1])
-                .ok_or_else(|| unsupported(node, "indices that are not constant integers"))?;
             let a = axis(node, *a, input.len())?;
             let mut shape = input[..a].to_vec();
             shape.extend_from_slice(shape_of(node.inputs[1])?);
             shape.extend_from_slice(&input[a + 1..]);
+            let pick = |shape| Outcome::Becomes(Op::Pick { axis: a }, node.inputs.clone(), shape);
+            if graph.element(node.inputs[1]) != Some(Element::I32) {
+                return Err(invalid(node, "indices that are not int32 or int64"));
+            }
+            let Some(indices) = integers(node.inputs[1]) else {
+                if input[a] == 0 {
+                    return Err(invalid(node, "indices of no values"));
+                }
+                return Ok(pick(shape));
+            };
             // The indices are all resolved, also when they pick nothing.
             let data = graph.values[node.inputs[0]].data.as_ref();
             let resolved = product(node, shape_of(node.inputs[1])?)?;
@@ -1209,10 +1217,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
                 .collect::<Result<Vec<_>>>()?;
             let Some(data) = data else {
                 let Some((first, step)) = evenly(&at) else {
-                    return Err(unsupported(
-                        node,
-                        "Gather of a tensor the model computes, by indices that are not evenly spaced",
-                    ));
+                    return Ok(pick(shape));
                 };
                 let own = View::of(input);
                 let mut strides = own.strides[..a].to_vec();
@@ -1382,7 +1387,9 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
         Op::If { .. } => unreachable!("its branch has taken its place"),
         Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
-        Op::Convert { .. } => unreachable!("only this pass makes conversions"),
+        Op::Pick { .. } | Op::Convert { .. } => {
+            unreachable!("only this pass makes these")
+        }
     };
     product(node, &shape)?;
     Ok(Outcome::Shape(shape))
@@ -1419,7 +1426,7 @@ fn reads_data(graph: &Graph, node: &Node, fitting: &mut HashSet<ValueId>) -> Res
     // The session uploads a constant for the kernels that read their operands as they are. A
     // MatMul of two constants would be computed here, which it is not.
     let (floats, integers) = match node.op {
-        Op::Binary { .. } | Op::Where | Op::Concat { .. } => (true, true),
+        Op::Binary { .. } | Op::Where | Op::Concat { .. } | Op::Pick { .. } => (true, true),
         Op::MatMul => {
             let computed = |id: &ValueId| graph.values[*id].data.is_none();
             (node.inputs.iter().any(computed), false)
@@ -1466,7 +1473,7 @@ fn output_element(graph: &Graph, node: &Node) -> Result<Element> {
     };
     match &node.op {
         Op::Convert { to } => Ok(*to),
-        Op::Identity | Op::View(_) => element(0),
+        Op::Identity | Op::View(_) | Op::Pick { .. } => element(0),
         Op::Binary { .. } | Op::Concat { .. } => same(0),
         Op::Where => same(1),
         _ => {
@@ -1544,7 +1551,9 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
         // Asked before the outcome, which replaces the operator.
         let resizes = matches!(node.op, Op::Resize { .. });
         let indices = match (&node.op, &node.inputs[..]) {
-            (Op::Gather { .. }, [_, at]) => graph.values[*at].shape.as_deref().and_then(count),
+            (Op::Gather { .. }, [_, at]) if graph.values[*at].data.is_some() => {
+                graph.values[*at].shape.as_deref().and_then(count)
+            }
             _ => None,
         };
         let indices = indices.unwrap_or(0);
@@ -3030,7 +3039,9 @@ mod tests {
         check(of(-1, &[2], &[1, 1]), &[2, 10, 2], 1, &[30, 3, 0]);
         let whole = of(0, &[2], &[0, 1]).unwrap();
         assert!(matches!(whole.nodes[0].op, Op::Identity));
-        unsupported_error(of(1, &[3], &[0, 1, 3]), "not evenly spaced");
+        let uneven = of(1, &[3], &[0, 1, 3]).unwrap();
+        assert!(matches!(uneven.nodes[0].op, Op::Pick { axis: 1 }));
+        value_error(of(1, &[3], &[0, 1, 10]), "index 10");
         value_error(of(1, &[1], &[10]), "index 10");
         unsupported_error(of(1, &[0], &[]), "no elements");
     }
@@ -3658,6 +3669,8 @@ mod tests {
         }
         assert_eq!(same("Transpose", &["i"]), Element::I32);
         assert_eq!(same("Identity", &["i"]), Element::I32);
+        assert_eq!(same("Gather", &["x", "i"]), Element::F32);
+        assert_eq!(same("Gather", &["i", "j"]), Element::I32);
         // The shape alone, which is a constant.
         assert_eq!(same("Shape", &["i"]), Element::I32);
         let axis = [Attr::Int("axis", 0)];
@@ -3690,6 +3703,7 @@ mod tests {
             mixed("Concat", &["x", "i"], &[Attr::Int("axis", 0)], |_| ()),
             "floats with",
         );
+        value_error(of("Gather", &["x", "x"]), "indices");
         assert_eq!(element(of("Mod", &["x", "x"])), Element::F32);
         let whole = mixed("Mod", &["x", "x"], &[Attr::Int("fmod", 1)], |_| ());
         assert_eq!(element(whole), Element::F32);
@@ -3731,6 +3745,15 @@ mod tests {
         value_error(of(1), "element type");
     }
 
+    #[test]
+    fn a_gather_of_no_values_by_computed_indices() {
+        let mut b = ModelBuilder::new(13);
+        b.input_of("i", 7, Some(&[2])).output("y", &[-1]);
+        b.floats("none", &[0, 3], &[]);
+        b.node("Gather", &["none", "i"], &["y"], &[]);
+        value_error(graph(&b, &[]), "indices of no values");
+    }
+
     #[test]
     fn a_mod_of_constants() {
         let of = |fmod: i64| {
````

- [ ] **Step 4: Run both suites.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 258 and 65 passed, no warning about `onnx`. The conformance test is not run until Task 5: its list of refused cases is brought up to date there.

- [ ] **Step 5: Commit.**

```bash
git commit -m "onnx: Gather by indices the GPU reads"
```

### Task 4: Einsum

Einsum of one or two inputs, with `...`, repeated letters and an implicit output.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/matrix.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Create: `crates/compushady/src/onnx/passes/einsum.rs`
- Modify: `crates/compushady/src/onnx/passes/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Op::View` and its `View` type
- Produces: `passes::einsum::{Terms, terms}`, `Op::Einsum { equation }`, `Op::Product { views, sums }`, `kernels::matrix::product`

An Einsum of one input that sums nothing becomes a view and costs no pass of its own.

- [ ] **Step 1: Apply the device tests.**

````diff
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 06528cbc6b09027e4b51ba40eb1354a85a2ec656..19284c20ef3eaab42df58891d4d5c7c7542d3df9 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -2361,3 +2361,99 @@ fn a_counter_that_picks_a_row_and_goes_round() {
         );
     }
 }
+
+/// An Einsum as its definition has it: `letters` with their sizes, those of the output first; the
+/// value of each input at a point.
+fn reference_einsum(sizes: &[usize], kept: usize, value: impl Fn(&[usize]) -> f32) -> Vec<f32> {
+    let count = |sizes: &[usize]| sizes.iter().product::<usize>();
+    let mut out = vec![0.0; count(&sizes[..kept])];
+    let inner = count(&sizes[kept..]);
+    for point in 0..count(sizes) {
+        let (mut at, mut rest) = (vec![0; sizes.len()], point);
+        for axis in (0..sizes.len()).rev() {
+            at[axis] = rest % sizes[axis];
+            rest /= sizes[axis];
+        }
+        out[point / inner] += value(&at);
+    }
+    out
+}
+
+#[test]
+fn einsum_of_attention() {
+    let (n, t, s, h, d) = (2, 3, 4, 2, 5);
+    let (q, k) = (ramp(n * t * h * d, 0.02), ramp(n * s * h * d, 0.03));
+    let weights = ramp(n * h * t * s, 0.01);
+    let shape = |sizes: [usize; 4]| sizes.map(|size| size as i64);
+    let mut b = ModelBuilder::new(13);
+    b.input("q", &shape([n, t, h, d]))
+        .input("k", &shape([n, s, h, d]))
+        .input("w", &shape([n, h, t, s]))
+        .output("scores", &shape([n, h, t, s]))
+        .output("mixed", &shape([n, t, h, d]));
+    let equation = |text| [Attr::Str("equation", text)];
+    b.node(
+        "Einsum",
+        &["q", "k"],
+        &["scores"],
+        &equation("bthd,bshd->bhts"),
+    );
+    b.node(
+        "Einsum",
+        &["w", "k"],
+        &["mixed"],
+        &equation("bhts, bshd -> bthd"),
+    );
+    let scores = reference_einsum(&[n, h, t, s, d], 4, |at| {
+        let [b, i, y, x, c] = *at else { panic!() };
+        q[((b * t + y) * h + i) * d + c] * k[((b * s + x) * h + i) * d + c]
+    });
+    let mixed = reference_einsum(&[n, t, h, d, s], 4, |at| {
+        let [b, y, i, c, x] = *at else { panic!() };
+        weights[((b * h + i) * t + y) * s + x] * k[((b * s + x) * h + i) * d + c]
+    });
+    run_typed(
+        &b,
+        &[
+            ("q", F(q.clone())),
+            ("k", F(k.clone())),
+            ("w", F(weights.clone())),
+        ],
+        &[
+            ("scores", &[n, h, t, s], F(scores)),
+            ("mixed", &[n, t, h, d], F(mixed)),
+        ],
+    );
+}
+
+#[test]
+fn einsum_of_one_input_and_of_a_constant() {
+    let x = ramp(3 * 3, 0.1);
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[3, 3]);
+    for name in ["turned", "diagonal", "trace", "total", "outer"] {
+        b.output(name, &[-1]);
+    }
+    b.floats("c", &[2], &[2.0, -1.0]);
+    let equation = |text| [Attr::Str("equation", text)];
+    b.node("Einsum", &["x"], &["turned"], &equation("ij->ji"));
+    b.node("Einsum", &["x"], &["diagonal"], &equation("ii->i"));
+    b.node("Einsum", &["x"], &["trace"], &equation("ii"));
+    b.node("Einsum", &["x"], &["total"], &equation("ij->"));
+    b.node("Einsum", &["c", "x"], &["outer"], &equation("k,ij->ki"));
+    let row = |i: usize| x[i * 3..i * 3 + 3].iter().sum::<f32>();
+    let outer = (0..6).map(|o| [2.0, -1.0][o / 3] * row(o % 3));
+    let turned = (0..9).map(|o| x[o % 3 * 3 + o / 3]);
+    let trace = x[0] + x[4] + x[8];
+    run_typed(
+        &b,
+        &[("x", F(x.clone()))],
+        &[
+            ("turned", &[3, 3], F(turned.collect())),
+            ("diagonal", &[3], F(vec![x[0], x[4], x[8]])),
+            ("trace", &[], F(vec![trace])),
+            ("total", &[], F(vec![x.iter().sum()])),
+            ("outer", &[2, 3], F(outer.collect())),
+        ],
+    );
+}
````

- [ ] **Step 2: See them fail.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: the new tests fail with an unsupported operator or form.

- [ ] **Step 3: Apply the code**, with its unit tests.

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 1ae1f784bec3c52350f07b9550784139c2a03137..df83064cc630fd6716556125dce192582c387d8f 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -227,6 +227,16 @@ pub(crate) enum Op {
         to_end: bool,
     },
     MatMul,
+    /// As the file gives it, until the shape pass makes it a `Product` or a `View`.
+    Einsum {
+        equation: String,
+    },
+    /// The sum, over the dimensions `sums`, of the product of the inputs. Each is read through its
+    /// view of the output's dimensions and then those.
+    Product {
+        views: Vec<View>,
+        sums: Vec<usize>,
+    },
     /// As the file gives it, until the shape pass makes it a `Block` or an `Identity`.
     Reduce {
         reduction: Reduction,
@@ -439,6 +449,7 @@ const SUPPORTED: &[&str] = &[
     "Concat",
     "Softmax",
     "MatMul",
+    "Einsum",
     "ReduceMean",
     "ReduceMax",
     "ReduceL2",
@@ -536,7 +547,7 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Resize" => 4,
         "BatchNormalization" => 5,
         "Constant" => 0,
-        "Concat" | "Max" | "Min" => usize::MAX,
+        "Concat" | "Max" | "Min" | "Einsum" => usize::MAX,
         _ => 1,
     };
     if node.inputs.len() > most {
@@ -1549,6 +1560,11 @@ fn lower_nodes(protos: &[NodeProto], opset: i64, table: &mut Values) -> Result<V
                 first()?,
             ),
             "MatMul" => (Op::MatMul, all.clone()),
+            "Einsum" => {
+                let equation = attrs.text("equation", "")?.to_string();
+                first()?;
+                (Op::Einsum { equation }, all.clone())
+            }
             "ReduceMean" | "ReduceMax" | "ReduceL2" => (
                 Op::Reduce {
                     reduction: match node.op_type {
@@ -2286,13 +2302,13 @@ mod tests {
         b.input("x", &[1, 4]).output("y", &[1, 4]);
         b.node("Cosh", &["x"], &["a"], &[])
             .node("Cosh", &["a"], &["b"], &[])
-            .node("Einsum", &["b"], &["y"], &[]);
+            .node("Asin", &["b"], &["y"], &[]);
         let Err(Error::Unsupported(message)) = lowered(&b) else {
             panic!()
         };
         assert!(
             message.contains("Cosh (opset 12; nodes Cosh_a, Cosh_b)")
-                && message.contains("Einsum (opset 12; nodes Einsum_y)"),
+                && message.contains("Asin (opset 12; nodes Asin_y)"),
             "{message}"
         );
     }
@@ -3385,6 +3401,8 @@ mod tests {
                 "Concat" => assert!(result.is_ok()),
                 // Their number has no limit, but we take two.
                 "Max" | "Min" => unsupported_error(result, &["6 inputs"]),
+                // As many as its equation says, which the shape pass reads.
+                "Einsum" => assert!(result.is_ok()),
                 _ => value_error(result, &[&format!("{op}_y"), "inputs"]),
             }
         }
diff --git a/crates/compushady/src/onnx/kernels/matrix.rs b/crates/compushady/src/onnx/kernels/matrix.rs
index 4ab39c12aae9c5d2465c1577e1c74c5f185f0fe9..ce71879b4265211bebdcab21ef990f1a4f65cbf2 100644
--- a/crates/compushady/src/onnx/kernels/matrix.rs
+++ b/crates/compushady/src/onnx/kernels/matrix.rs
@@ -1,4 +1,4 @@
-//! Gemm (a fully connected layer) and MatMul.
+//! Gemm (a fully connected layer), MatMul and Einsum.
 
 use super::map::{ROW, address, coordinates, groups};
 use super::{Kernel, Operand, constants, storage, turns};
@@ -110,3 +110,67 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
         groups: groups(count),
     }
 }
+
+/// An Einsum: one output value per thread, the sum over `sums` of the product of the inputs.
+pub(crate) fn product(graph: &Graph, node: &Node, views: &[View], sums: &[usize]) -> Kernel {
+    let shape = graph.shape(node.outputs[0]);
+    // Each view is over the output's dimensions, which the thread is at, and then the sums, which
+    // it walks.
+    let part = |from: usize, to: usize| -> Vec<View> {
+        let part = views.iter().map(|view| View {
+            offset: 0,
+            strides: view.strides[from..to].to_vec(),
+        });
+        part.collect()
+    };
+    let mut places = part(0, shape.len());
+    let mut walks = part(shape.len(), shape.len() + sums.len());
+    let dims = collapse(shape, &mut places);
+    let sums = collapse(sums, &mut walks);
+    let count: usize = shape.iter().product();
+    let names = ["a", "b"];
+    let (mut begins, mut factors) = (String::new(), Vec::new());
+    for ((name, place), walk) in names.iter().zip(&places).zip(&walks) {
+        begins += &format!("    let {name}_begin = {};\n", address(place));
+        let mut at = format!("{name}_begin");
+        for (axis, stride) in walk.strides.iter().enumerate().filter(|(_, s)| **s != 0) {
+            at += &format!(" + s{axis} * {stride}u");
+        }
+        factors.push(format!("{name}[{at}]"));
+    }
+    let loops: String = (sums.iter().enumerate())
+        .map(|(axis, size)| {
+            format!("    for (var s{axis} = 0u; s{axis} < {size}u; s{axis}++) {{\n")
+        })
+        .collect();
+    let decl: Vec<String> = names[..views.len()]
+        .iter()
+        .map(|n| format!("{n}: array<f32>"))
+        .collect();
+    let decl: Vec<&str> = decl.iter().map(String::as_str).collect();
+    let source = format!(
+        "{header}{decl}
+@compute @workgroup_size(64, 1, 1)
+fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
+    let i = id.y * ROW + id.x;
+    if (id.x >= ROW || i >= N) {{ return; }}
+{coordinates}{begins}    var acc = 0.0;
+{loops}        acc += {factors};
+    {ends}
+    y[i] = acc;
+}}
+",
+        header = constants(&[("N", count), ("ROW", ROW)], &[]),
+        decl = storage(&decl, "y"),
+        coordinates = coordinates(&dims),
+        factors = factors.join(" * "),
+        ends = "}".repeat(sums.len()),
+    );
+    Kernel {
+        label: format!("Einsum ({})", node.name),
+        source,
+        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
+        write: node.outputs[0],
+        groups: groups(count),
+    }
+}
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index b680e5421f23f7eadcbfb2357076156b5c1188e8..da958369075d4ab7e23bf298c6fafb4ce6f8d3a7 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -317,6 +317,10 @@ fn fits(graph: &Graph, node: &Node) -> Result<()> {
         )),
         Op::GlobalAveragePool => Some(("a GlobalAveragePool plane", first[2] * first[3])),
         Op::MatMul => first.last().map(|k| ("the inner size of a MatMul", *k)),
+        Op::Product { sums, .. } => Some((
+            "what an Einsum sums for one value",
+            sums.iter().fold(1usize, |n, size| n.saturating_mul(*size)),
+        )),
         Op::Gemm { columns, .. } => Some(("the columns of a Gemm", *columns)),
         // Saturating, here and below: the sizes are the file's.
         Op::MaxPool(pool) => Some((
@@ -453,6 +457,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         }
         Op::Gemm { .. } => vec![matrix::gemm(graph, node)],
         Op::MatMul => vec![matrix::matmul(graph, node)],
+        Op::Product { views, sums } => vec![matrix::product(graph, node, views, sums)],
         Op::Softmax { .. } => vec![reduce::softmax(graph, node)],
         Op::Block { .. } => vec![reduce::block(graph, node)],
         Op::Sample { .. } => vec![resize::sample(graph, node)],
@@ -466,6 +471,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         | Op::BatchNormalization { .. }
         | Op::Shape { .. }
         | Op::Gather { .. }
+        | Op::Einsum { .. }
         | Op::Transpose { .. }
         | Op::Slice { .. }
         | Op::Split { .. }
diff --git a/crates/compushady/src/onnx/passes/einsum.rs b/crates/compushady/src/onnx/passes/einsum.rs
new file mode 100644
index 0000000000000000000000000000000000000000..f36a03b561ca605bce086fea8830183be6fa299d
--- /dev/null
+++ b/crates/compushady/src/onnx/passes/einsum.rs
@@ -0,0 +1,262 @@
+//! The equation of an Einsum, as views of its inputs.
+
+use crate::onnx::graph::Node;
+use crate::onnx::view::View;
+use crate::{Error, Result};
+
+/// A dimension that the equation names: by a letter, or one of those of `...`, counted from the
+/// last.
+#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
+enum Axis {
+    Rest(usize),
+    Letter(char),
+}
+
+pub(crate) struct Terms {
+    /// Of each input, over the dimensions of the output and then `sums`.
+    pub views: Vec<View>,
+    pub shape: Vec<usize>,
+    /// The sizes of the dimensions that the output does not have.
+    pub sums: Vec<usize>,
+}
+
+fn invalid(node: &Node, what: impl std::fmt::Display) -> Error {
+    Error::Value(format!("ONNX node {:?}: {what}", node.name))
+}
+
+/// The dimensions of one term, of which `rest` are those of its `...`.
+fn axes(node: &Node, term: &str, rest: usize) -> Result<Vec<Axis>> {
+    let wrong = || invalid(node, format!("the term {term:?} of an Einsum"));
+    let (before, after) = match term.split_once("...") {
+        Some((before, after)) => (before, Some(after)),
+        None => (term, None),
+    };
+    let letters = |part: &str| -> Result<Vec<Axis>> {
+        let letter = |c: char| c.is_ascii_alphabetic().then_some(Axis::Letter(c));
+        part.chars()
+            .map(letter)
+            .collect::<Option<_>>()
+            .ok_or_else(wrong)
+    };
+    let mut axes = letters(before)?;
+    if let Some(after) = after {
+        axes.extend((0..rest).rev().map(Axis::Rest));
+        axes.extend(letters(after)?);
+    }
+    Ok(axes)
+}
+
+/// Reads `equation` for inputs of these shapes: at least one, at most two.
+pub(crate) fn terms(node: &Node, equation: &str, shapes: &[&[usize]]) -> Result<Terms> {
+    if shapes.len() > 2 {
+        return Err(Error::Unsupported(format!(
+            "ONNX node {:?}: Einsum of {} inputs, at most 2 are supported",
+            node.name,
+            shapes.len()
+        )));
+    }
+    // A tensor has at most 32 dimensions: a longer equation fits none.
+    if equation.len() > 512 {
+        return Err(invalid(
+            node,
+            "an Einsum equation of more than 512 characters",
+        ));
+    }
+    let equation: String = equation.chars().filter(|c| *c != ' ').collect();
+    let (left, right) = match equation.split_once("->") {
+        Some((left, right)) => (left, Some(right)),
+        None => (&equation[..], None),
+    };
+    let given: Vec<&str> = left.split(',').collect();
+    if given.len() != shapes.len() {
+        let what = format!(
+            "{equation:?} is of {} inputs, not {}",
+            given.len(),
+            shapes.len()
+        );
+        return Err(invalid(node, what));
+    }
+    // Every dimension with its size; the sizes of one that is in both inputs broadcast.
+    let mut sizes: Vec<(Axis, usize)> = Vec::new();
+    let mut inputs = Vec::new();
+    let mut most = 0;
+    for (term, shape) in given.iter().zip(shapes) {
+        let letters = term.replacen("...", "", 1).len();
+        let rest = shape.len().checked_sub(letters);
+        let fits = |rest: &usize| *rest == 0 || term.contains("...");
+        let rest = rest.filter(fits).ok_or_else(|| {
+            invalid(
+                node,
+                format!("the term {term:?} of an Einsum for an input of {shape:?}"),
+            )
+        })?;
+        most = most.max(rest);
+        let axes = axes(node, term, rest)?;
+        for (axis, size) in axes.iter().zip(*shape) {
+            match sizes.iter_mut().find(|(known, _)| known == axis) {
+                None => sizes.push((*axis, *size)),
+                Some((_, known)) if *known == 1 => *known = *size,
+                Some((_, known)) if *size == 1 || known == size => {}
+                Some((_, known)) => {
+                    let what = format!("a dimension of {equation:?} is {known} and {size}");
+                    return Err(invalid(node, what));
+                }
+            }
+        }
+        inputs.push(axes);
+    }
+    let output = match right {
+        Some(term) => {
+            if most > 0 && !term.contains("...") {
+                let what = format!("the output of {equation:?} leaves out the dimensions of ...");
+                return Err(invalid(node, what));
+            }
+            axes(node, term, most)?
+        }
+        // The dimensions of `...`, then the letters there is one of, in the order of the alphabet.
+        None => {
+            let times = |axis: &Axis| inputs.iter().flatten().filter(|a| *a == axis).count();
+            let named = sizes.iter().map(|(axis, _)| *axis);
+            let mut letters: Vec<Axis> = named
+                .filter(|axis| matches!(axis, Axis::Letter(_)) && times(axis) == 1)
+                .collect();
+            letters.sort();
+            (0..most).rev().map(Axis::Rest).chain(letters).collect()
+        }
+    };
+    let mut shape = Vec::new();
+    for (index, axis) in output.iter().enumerate() {
+        let size = sizes.iter().find(|(known, _)| known == axis);
+        match size.filter(|_| !output[..index].contains(axis)) {
+            Some((_, size)) => shape.push(*size),
+            None => return Err(invalid(node, format!("the output of {equation:?}"))),
+        }
+    }
+    let summed: Vec<(Axis, usize)> = (sizes.iter().copied())
+        .filter(|(axis, _)| !output.contains(axis))
+        .collect();
+    let all: Vec<Axis> = output
+        .iter()
+        .copied()
+        .chain(summed.iter().map(|(a, _)| *a))
+        .collect();
+    let views = inputs.iter().zip(shapes).map(|(axes, shape)| {
+        let own = View::of(shape);
+        // A letter that the term repeats walks the diagonal; a dimension of 1 repeats its value.
+        let stride = |axis: &Axis| {
+            let places = (0..axes.len()).filter(|at| axes[*at] == *axis && shape[*at] != 1);
+            places.fold(0i64, |sum, at| sum.saturating_add(own.strides[at]))
+        };
+        View {
+            offset: 0,
+            strides: all.iter().map(stride).collect(),
+        }
+    });
+    Ok(Terms {
+        views: views.collect(),
+        shape,
+        sums: summed.into_iter().map(|(_, size)| size).collect(),
+    })
+}
+
+#[cfg(test)]
+mod tests {
+    use super::*;
+    use crate::onnx::graph::Op;
+
+    fn read(equation: &str, shapes: &[&[usize]]) -> Result<Terms> {
+        let node = Node {
+            name: "e".into(),
+            op: Op::Identity,
+            inputs: vec![],
+            outputs: vec![],
+        };
+        terms(&node, equation, shapes)
+    }
+
+    #[track_caller]
+    fn check(
+        (equation, shapes): (&str, &[&[usize]]),
+        shape: &[usize],
+        sums: &[usize],
+        strides: &[&[i64]],
+    ) {
+        let terms = read(equation, shapes).unwrap();
+        assert_eq!(
+            (&terms.shape[..], &terms.sums[..]),
+            (shape, sums),
+            "{equation}"
+        );
+        let found: Vec<&[i64]> = terms.views.iter().map(|view| &view.strides[..]).collect();
+        assert_eq!(found, strides, "{equation}");
+    }
+
+    #[test]
+    fn equations() {
+        let matrices: &[&[usize]] = &[&[2, 3], &[3, 4]];
+        check(
+            ("ij,jk->ik", matrices),
+            &[2, 4],
+            &[3],
+            &[&[3, 0, 1], &[0, 1, 4]],
+        );
+        check(
+            (" ij , jk ", matrices),
+            &[2, 4],
+            &[3],
+            &[&[3, 0, 1], &[0, 1, 4]],
+        );
+        // In the order of the alphabet, not of the inputs.
+        check(("ba", &[&[2, 3]]), &[3, 2], &[], &[&[1, 3]]);
+        check(("ii->i", &[&[3, 3]]), &[3], &[], &[&[4]]);
+        check(("ii", &[&[3, 3]]), &[], &[3], &[&[4]]);
+        check(("ij->", &[&[2, 3]]), &[], &[2, 3], &[&[3, 1]]);
+        check((",->", &[&[], &[]]), &[], &[], &[&[], &[]]);
+        check(
+            ("i,j->ij", &[&[2], &[3]]),
+            &[2, 3],
+            &[],
+            &[&[1, 0], &[0, 1]],
+        );
+        // The dimensions of ... line up at the last.
+        check(
+            ("...ij,...j->...i", &[&[5, 1, 2, 3], &[4, 3]]),
+            &[5, 4, 2],
+            &[3],
+            &[&[6, 0, 3, 1], &[0, 3, 0, 1]],
+        );
+        check(("...i", &[&[2, 3]]), &[2, 3], &[], &[&[3, 1]]);
+        // A size of 1 repeats.
+        check(("i,i->i", &[&[1], &[3]]), &[3], &[], &[&[0], &[1]]);
+    }
+
+    #[test]
+    fn equations_that_do_not_fit() {
+        let square: &[&[usize]] = &[&[2, 2]];
+        for (equation, shapes) in [
+            ("", square),
+            ("i", square),
+            ("ijk", square),
+            ("ij,jk->ik", square),
+            ("i1->i", square),
+            ("ij->ik", square),
+            ("ij->ii", square),
+            ("i.j->i", square),
+            ("...i...->i", square),
+            ("...i->i", square),
+            ("ij->i->j", square),
+            ("ij,jk->ik", &[&[2, 3], &[4, 2]]),
+            (&"i".repeat(600), square),
+        ] {
+            let Err(Error::Value(message)) = read(equation, shapes) else {
+                panic!("{equation}")
+            };
+            assert!(message.contains("\"e\""), "{message}");
+        }
+        let three: &[&[usize]] = &[&[2], &[2], &[2]];
+        assert!(matches!(
+            read("i,i,i->i", three),
+            Err(Error::Unsupported(_))
+        ));
+    }
+}
diff --git a/crates/compushady/src/onnx/passes/mod.rs b/crates/compushady/src/onnx/passes/mod.rs
index 50f99f00d8e4c1896e43829a33a48f6d15378c8f..05d47a992fe3c740f96db594927afc829daeccb9 100644
--- a/crates/compushady/src/onnx/passes/mod.rs
+++ b/crates/compushady/src/onnx/passes/mod.rs
@@ -1,5 +1,6 @@
 //! What happens to a graph between the file and the kernels.
 
+pub(crate) mod einsum;
 pub(crate) mod fold;
 pub(crate) mod fuse;
 pub(crate) mod memory;
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index a4f27faf0bbfa5af9945fa076becb4d3d5bc10a5..3a4142b2bde374a42aee7bae4875238d5359099e 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -8,6 +8,7 @@ use crate::onnx::graph::{
     Activation, Arithmetic, Coordinates, Data, Element, Fill, Graph, Interpolation, Node, Op, Pool,
     Reduction, Taps, Unary, Value, ValueId, few_dimensions,
 };
+use crate::onnx::passes::einsum::{Terms, terms};
 use crate::onnx::passes::{fold, resize};
 use crate::onnx::view::View;
 use crate::onnx::{ElementType, proto};
@@ -1100,6 +1101,23 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             axis(node, *a, input.len())?;
             input.to_vec()
         }
+        Op::Einsum { equation } => {
+            let shapes = node
+                .inputs
+                .iter()
+                .map(|id| shape_of(*id))
+                .collect::<Result<Vec<_>>>()?;
+            let Terms { views, shape, sums } = terms(node, equation, &shapes)?;
+            if views.len() == 1 && sums.is_empty() {
+                let view = views.into_iter().next().unwrap();
+                return Ok(viewing(node, input, (view, shape)));
+            }
+            if shapes.iter().any(|shape| shape.contains(&0)) {
+                return Err(unsupported(node, "Einsum of a tensor with no elements"));
+            }
+            let op = Op::Product { views, sums };
+            return Ok(Outcome::Becomes(op, node.inputs.clone(), shape));
+        }
         Op::MatMul => matrix_product(node, input, shape_of(node.inputs[1])?)?,
         Op::Reduce {
             reduction,
@@ -1387,7 +1405,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
         Op::If { .. } => unreachable!("its branch has taken its place"),
         Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
-        Op::Pick { .. } | Op::Convert { .. } => {
+        Op::Product { .. } | Op::Pick { .. } | Op::Convert { .. } => {
             unreachable!("only this pass makes these")
         }
     };
@@ -1427,7 +1445,7 @@ fn reads_data(graph: &Graph, node: &Node, fitting: &mut HashSet<ValueId>) -> Res
     // MatMul of two constants would be computed here, which it is not.
     let (floats, integers) = match node.op {
         Op::Binary { .. } | Op::Where | Op::Concat { .. } | Op::Pick { .. } => (true, true),
-        Op::MatMul => {
+        Op::MatMul | Op::Product { .. } => {
             let computed = |id: &ValueId| graph.values[*id].data.is_none();
             (node.inputs.iter().any(computed), false)
         }
````

- [ ] **Step 4: Run both suites.**

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 260 and 67 passed, no warning about `onnx`. The conformance test is not run until Task 5: its list of refused cases is brought up to date there.

- [ ] **Step 5: Commit.**

```bash
git commit -m "onnx: Einsum"
```

### Task 5: The ONNX project's cases, and models of one's own

**Files:** `scripts/onnx_conformance.py`, `scripts/onnx_models.py`, `crates/compushady/tests/onnx_conformance.rs`, `onnx_models.rs`, `onnx_refused.txt`

**Interfaces:** consumes `Tensor::element_type`; the scripts write integers as `.i32` files, which Task 7 reads.

- [ ] **Step 1: Apply the diff.**

````diff
diff --git a/crates/compushady/tests/onnx_conformance.rs b/crates/compushady/tests/onnx_conformance.rs
index 90c6906ff5e6bcf1a1b8a4e486c149907ab62cd3..3f3217bfb4add038b62fe8dafb037125cf353fa9 100644
--- a/crates/compushady/tests/onnx_conformance.rs
+++ b/crates/compushady/tests/onnx_conformance.rs
@@ -2,7 +2,7 @@
 //! them into the directory `COMPUSHADY_ONNX_CASES` names). Skipped without it.
 mod debug_common;
 
-use compushady::onnx::{Model, Options, Session};
+use compushady::onnx::{ElementType, Model, Options, Session};
 use compushady::*;
 use debug_common::*;
 use std::path::Path;
@@ -24,14 +24,14 @@ fn refused() -> Vec<(&'static str, &'static str)> {
     cases
 }
 
-fn values(path: &Path) -> Vec<f32> {
-    std::fs::read(path)
-        .unwrap_or_else(|e| panic!("{path:?}: {e}"))
-        .as_chunks::<4>()
-        .0
-        .iter()
-        .map(|c| f32::from_le_bytes(*c))
-        .collect()
+/// The values that `path` holds, of 4 bytes each. Its suffix is their type.
+fn values(path: &str, element: ElementType) -> Vec<[u8; 4]> {
+    let path = match element {
+        ElementType::Int32 => format!("{path}.i32"),
+        _ => format!("{path}.f32"),
+    };
+    let data = std::fs::read(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
+    data.as_chunks::<4>().0.to_vec()
 }
 
 /// What onnx's own runner allows: relative 1e-3, absolute 1e-7. No actual value that is not
@@ -68,7 +68,8 @@ fn run(device: &Device, directory: &Path, name: &str) -> Ran {
         Err(error) => return Ran::Refused(error),
     };
     for (index, (input, tensor)) in session.inputs().enumerate() {
-        let data = values(&file(format!(".input{index}.f32")));
+        let path = file(format!(".input{index}"));
+        let data = values(path.to_str().unwrap(), tensor.element_type());
         if tensor.shape().iter().product::<usize>() != data.len() {
             return Ran::Wrong(format!(
                 "input {input:?} is {:?}, the case has {} values",
@@ -76,8 +77,8 @@ fn run(device: &Device, directory: &Path, name: &str) -> Ran {
                 data.len()
             ));
         }
-        let filled =
-            gpu_buffer(device, &bytes(&data), 4).copy_to(tensor.buffer(), &CopyRegion::default());
+        let filled = gpu_buffer(device, data.as_flattened(), 4)
+            .copy_to(tensor.buffer(), &CopyRegion::default());
         if let Err(error) = filled {
             return Ran::Wrong(format!("filling input {input:?}: {error:?}"));
         }
@@ -97,7 +98,8 @@ fn run(device: &Device, directory: &Path, name: &str) -> Ran {
     }
     let mut skipped = 0;
     for (index, (_, tensor)) in session.outputs().enumerate() {
-        let expected = values(&file(format!(".output{index}.f32")));
+        let path = file(format!(".output{index}"));
+        let expected = values(path.to_str().unwrap(), tensor.element_type());
         let actual = words_of(device, tensor.buffer());
         if actual.len() != expected.len() {
             return Ran::Wrong(format!(
@@ -108,7 +110,14 @@ fn run(device: &Device, directory: &Path, name: &str) -> Ran {
         }
         let mut wrong = Vec::new();
         for (at, (a, e)) in actual.into_iter().zip(expected).enumerate() {
-            let a = f32::from_le_bytes(a);
+            if tensor.element_type() == ElementType::Int32 {
+                if a != e {
+                    let (a, e) = (i32::from_le_bytes(a), i32::from_le_bytes(e));
+                    wrong.push(format!("value {at} is {a} instead of {e}"));
+                }
+                continue;
+            }
+            let (a, e) = (f32::from_le_bytes(a), f32::from_le_bytes(e));
             if !e.is_finite() {
                 skipped += 1;
             } else if !matches(a, e) {
diff --git a/crates/compushady/tests/onnx_models.rs b/crates/compushady/tests/onnx_models.rs
index f21040435bfe14b15506e6aa6944e452f8917a6c..9c4670665e77ffb7f9519b6f5a97d1a2fb07b999 100644
--- a/crates/compushady/tests/onnx_models.rs
+++ b/crates/compushady/tests/onnx_models.rs
@@ -2,7 +2,7 @@
 //! into the directory `COMPUSHADY_ONNX_MODELS` names). Skipped without it.
 mod debug_common;
 
-use compushady::onnx::{Model, Options, Session};
+use compushady::onnx::{ElementType, Model, Options, Session};
 use compushady::*;
 use debug_common::*;
 
@@ -16,6 +16,14 @@ fn floats_of(path: &std::path::Path) -> Vec<f32> {
         .collect()
 }
 
+/// Of the files with the values of a tensor.
+fn suffix(element: ElementType) -> &'static str {
+    match element {
+        ElementType::Int32 => "i32",
+        _ => "f32",
+    }
+}
+
 fn top(values: &[f32]) -> usize {
     values
         .iter()
@@ -182,17 +190,19 @@ fn own_models() {
             let on = format!("{:?} on {}", path.file_stem().unwrap(), device.info().name);
             println!("{on}: {} dispatches", session.kernel_labels().len());
             for (index, (name, tensor)) in session.inputs().enumerate() {
-                let values = floats_of(&path.with_extension(format!("input{index}.f32")));
+                let suffix = suffix(tensor.element_type());
+                let data = std::fs::read(path.with_extension(format!("input{index}.{suffix}")));
+                let data = data.unwrap();
                 let count = tensor.shape().iter().product::<usize>();
-                assert_eq!(values.len(), count, "{on}, input {name}");
+                assert_eq!(data.len(), 4 * count, "{on}, input {name}");
                 let staging = device
                     .create_buffer(BufferDesc {
-                        size: 4 * values.len() as u64,
+                        size: data.len() as u64,
                         heap_type: HeapType::Upload,
                         ..Default::default()
                     })
                     .unwrap();
-                staging.upload(&bytes(&values), 0).unwrap();
+                staging.upload(&data, 0).unwrap();
                 staging
                     .copy_to(tensor.buffer(), &CopyRegion::default())
                     .unwrap();
@@ -204,15 +214,32 @@ fn own_models() {
                 .unwrap()
                 .filter(|entry| {
                     let name = entry.as_ref().unwrap().file_name();
+                    let ends = |n: &'_ str| {
+                        let n = n.strip_prefix(&prefix)?;
+                        (n.strip_suffix(".f32").or(n.strip_suffix(".i32"))).map(str::to_string)
+                    };
                     name.to_str()
-                        .and_then(|n| n.strip_prefix(&prefix)?.strip_suffix(".f32"))
+                        .and_then(ends)
                         .is_some_and(|i| !i.is_empty() && i.bytes().all(|b| b.is_ascii_digit()))
                 })
                 .count();
             assert_eq!(files, session.outputs().count(), "{on}: output files");
             for (index, (name, output)) in session.outputs().enumerate() {
-                let expected = floats_of(&path.with_extension(format!("output{index}.f32")));
                 let count = output.shape().iter().product::<usize>();
+                if output.element_type() == ElementType::Int32 {
+                    let file = path.with_extension(format!("output{index}.i32"));
+                    let expected = std::fs::read(file).unwrap();
+                    let actual = words_of(&device, output.buffer());
+                    assert_eq!(expected.len(), 4 * count, "{on}, output {name}");
+                    assert_eq!(
+                        actual[..count],
+                        *expected.as_chunks().0,
+                        "{on}, output {name}"
+                    );
+                    println!("{on}, output {name}: {count} integers, all equal");
+                    continue;
+                }
+                let expected = floats_of(&path.with_extension(format!("output{index}.f32")));
                 assert_eq!(expected.len(), count, "{on}, output {name}");
                 let actual = words_of(&device, output.buffer());
                 assert!(actual.len() >= count, "{on}, output {name}: too short");
diff --git a/crates/compushady/tests/onnx_refused.txt b/crates/compushady/tests/onnx_refused.txt
index bf9efd68efd84d59746d9ab0f97241fa986ca8c0..79bd8a0eb760f9820070db85ee06a2ff62ede621 100644
--- a/crates/compushady/tests/onnx_refused.txt
+++ b/crates/compushady/tests/onnx_refused.txt
@@ -19,10 +19,13 @@ Max of 3 inputs
  test_max_example
 Min of 3 inputs
  test_min_example
-Pad by -1
+Pad by -
+ test_constant_pad_negative_pads
+ test_negative_pad_axes
  test_negative_pad_reflect
 Pad with mode wrap
  test_negative_pad_wrap
+ test_wrap_pad
 pooling with dilations
  test_averagepool_2d_dilations
  test_averagepool_2d_dilations_count_include_pad
@@ -93,24 +96,17 @@ tf_crop_and_resize
  test_resize_tf_crop_and_resize_axes_2_3
  test_resize_tf_crop_and_resize_axes_3_2
  test_resize_tf_crop_and_resize_extrapolation_value
-Gather of a tensor the model computes
- test_gather_0
- test_gather_1
- test_gather_negative_indices
- test_groupedmatmul_expanded
- test_groupedmatmul_transB_expanded
- test_groupedmatmul_transB_explicit_empty_bias_expanded
- test_groupedmatmul_transB_nonzero_-1_expanded
- test_groupedmatmul_transB_nonzero_2_expanded
- test_groupedmatmul_transB_with_bias_expanded
- test_groupedmatmul_with_bias_expanded
- test_groupedmatmul_with_unused_group_expanded
- test_groupedmatmul_without_bias_explicit_empty_input_expanded
- test_rotary_embedding_with_interleaved_rotary_dim_expanded
- test_rotary_embedding_with_rotary_dim_expanded
 an output with no elements
  test_rotary_embedding_3d_input_expanded
  test_rotary_embedding_expanded
  test_rotary_embedding_interleaved_expanded
  test_rotary_embedding_no_position_ids_expanded
  test_rotary_embedding_no_position_ids_interleaved_expanded
+the integers "x" as data
+ test_edge_pad
+ test_reflect_pad
+Pow of integers
+ test_pow_types_int32_float32
+ test_pow_types_int32_int32
+ test_pow_types_int64_float32
+ test_pow_types_int64_int64
diff --git a/scripts/onnx_conformance.py b/scripts/onnx_conformance.py
index c0ca3efe5b3e71e2ae1475d23a612c71cf3877b4..7e1bb98d84872e0c86ede793ea8e2fb851469b8e 100644
--- a/scripts/onnx_conformance.py
+++ b/scripts/onnx_conformance.py
@@ -6,7 +6,8 @@ Needs the onnx package (1.24.0 was used), whose code holds the cases. The test
 (crates/compushady/tests/onnx_conformance.rs) reads the directory from COMPUSHADY_ONNX_CASES.
 Takes every case whose nodes are all supported operators, also those that spell a function out
 as several nodes. For each: <name>.onnx, the values of its inputs and outputs in order as 32-bit
-floats in <name>.input<i>.f32 and <name>.output<i>.f32, and <name>.shapes, a line for each output
+floats in <name>.input<i>.f32 and <name>.output<i>.f32, or, of int32 and int64, as 32-bit integers
+in files that end in .i32, and <name>.shapes, a line for each output
 with its position, its name and its dimensions. The last file is manifest.txt: the number of
 cases, then their names. Prints what was written and what was left out, by operator."""
 import collections
@@ -22,8 +23,10 @@ from onnx.backend.test.case.node import collect_testcases
 GRAPH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../crates/compushady/src/onnx/graph.rs")
 # The first input we give as a constant, with all after it: weights, bounds, shapes, scales. In a
 # model some can be computed (those of Gemm and Clip, say), which the module refuses.
-CONSTANTS_FROM = {"BatchNormalization": 1, "Clip": 1, "Conv": 1, "ConvTranspose": 1, "Dropout": 1, "Gemm": 1,
-                  "Pad": 1, "Resize": 1, "Range": 0, "ConstantOfShape": 0}
+CONSTANTS_FROM = {"BatchNormalization": 1, "Clip": 1, "Conv": 1, "ConvTranspose": 1, "CenterCropPad": 1, "Dropout": 1, "Gemm": 1,
+                  "Pad": 1, "Resize": 1, "Range": 0, "ConstantOfShape": 0, "Equal": 0, "Expand": 1,
+                  "ReduceL2": 1, "ReduceMax": 1, "ReduceMean": 1, "Reshape": 1, "Slice": 1, "Split": 1,
+                  "Squeeze": 1, "Unsqueeze": 1}
 
 
 def supported():
@@ -37,6 +40,13 @@ def floats(value):
     return isinstance(value, numpy.ndarray) and value.dtype == numpy.float32
 
 
+def integers(value):
+    """Those that a tensor of a session holds in its 32 bits."""
+    if not isinstance(value, numpy.ndarray) or value.dtype not in (numpy.int32, numpy.int64):
+        return False
+    return value.size == 0 or (value.min() >= -(1 << 31) and value.max() < 1 << 31)
+
+
 def array(value):
     """Some values are numpy's scalars, and those of the casts TensorProtos."""
     if isinstance(value, onnx.TensorProto):
@@ -44,7 +54,7 @@ def array(value):
     return numpy.asarray(value) if isinstance(value, numpy.generic) else value
 
 
-def write(case, directory, operators, moved):
+def write(case, operator, directory, operators, moved):
     """The reason the case is left out, or None. Counts in `moved` what the case has and the
     file does not."""
     model = onnx.ModelProto()
@@ -57,6 +67,10 @@ def write(case, directory, operators, moved):
     values, results = case.data_sets[0]
     parameters = {name for node in graph.node
                   for name in list(node.input)[CONSTANTS_FROM.get(node.op_type, len(node.input)):]}
+    # Of an operator that is spelled out: the case has its inputs, the nodes have others too.
+    parameters |= {info.name for info in list(graph.input)[CONSTANTS_FROM.get(operator, len(graph.input)):]}
+    # Only a constant one may be of integers.
+    exponents = {node.input[1] for node in graph.node if node.op_type == "Pow"}
     inputs = []
     constants = 0
     declared = list(graph.input)
@@ -64,12 +78,14 @@ def write(case, directory, operators, moved):
     del graph.input[:]
     for index, (info, value) in enumerate(zip(declared, values)):
         value = array(value)
+        kept = floats(value) or (integers(value) and info.name not in exponents)
         # Booleans in any place: the first input of a Where is its condition.
-        if info.name in parameters or (isinstance(value, numpy.ndarray) and not floats(value)
-                                       and (index > 0 or value.dtype == bool)):
+        if info.name in parameters or (isinstance(value, numpy.ndarray) and not kept
+                                         and (index > 0 or value.dtype == bool)):
             graph.initializer.append(numpy_helper.from_array(value, info.name))
             constants += 1
-        elif not floats(value):
+            continue
+        if not kept:
             return "input of %s" % getattr(value, "dtype", type(value).__name__)
         elif value.size == 0:
             return "an empty tensor"
@@ -84,11 +100,11 @@ def write(case, directory, operators, moved):
     del graph.output[:]
     for info, value in zip(declared, map(array, results)):
         # Dropout's mask and MaxPool's indices are not computed.
-        if floats(value):
+        if floats(value) or (integers(value) and graph.node[0].op_type != "MaxPool"):
             graph.output.append(info)
             outputs.append(value)
     if not outputs:
-        return "no output in float32"
+        return "no output of floats or integers"
     if any(value.size == 0 for value in outputs):
         return "an empty tensor"
     moved["inputs"] += constants
@@ -97,7 +113,8 @@ def write(case, directory, operators, moved):
     onnx.save(model, path + ".onnx")
     for kind, arrays in (("input", inputs), ("output", outputs)):
         for index, value in enumerate(arrays):
-            value.astype("<f4").tofile("%s.%s%d.f32" % (path, kind, index))
+            kind_of, suffix = ("<f4", "f32") if floats(value) else ("<i4", "i32")
+            value.astype(kind_of).tofile("%s.%s%d.%s" % (path, kind, index, suffix))
     with open(path + ".shapes", "w", newline="\n") as file:
         for index, (info, value) in enumerate(zip(graph.output, outputs)):
             print(index, info.name, *value.shape, file=file)
@@ -119,7 +136,7 @@ def main(directory):
         base, expanded, _ = case.name.partition("_expanded")
         name = whole.get(base, "?") + (" as its function" if expanded else "")
         total[name] += 1
-        reason = write(case, directory, operators, moved[name])
+        reason = write(case, whole.get(base), directory, operators, moved[name])
         if reason is None:
             written[name] += 1
             names.append(case.name)
diff --git a/scripts/onnx_models.py b/scripts/onnx_models.py
index 62ec691fb9c52053b3a09c82263731f49ceb9fa0..7ebac448814e70f831ac4d8394ea2e01c2d57c74 100644
--- a/scripts/onnx_models.py
+++ b/scripts/onnx_models.py
@@ -6,9 +6,9 @@ and the outputs onnxruntime computes for it on the CPU.
 
 Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS.
 The second form downloads nothing: it writes the inputs and outputs of the models that are in the
-directory already, of any number of float inputs of fixed shapes. An input file that exists
-(<model>.input0.f32, and so on in the model's order) is used: noise is not what every model is
-for. The test `own_models` reads the directory from COMPUSHADY_ONNX_OWN."""
+directory already, of any number of inputs of fixed shapes, of floats or integers. An input file
+that exists (<model>.input0.f32, and so on in the model's order; .i32 for int32 and int64) is used:
+noise, or ones for integers, is not what every model is for. The test `own_models` reads the directory from COMPUSHADY_ONNX_OWN."""
 import glob
 import hashlib
 import os
@@ -70,18 +70,24 @@ def own(directory):
         session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
         inputs = {}
         for index, declared in enumerate(session.get_inputs()):
-            file = f"{base}.input{index}.f32"
+            integers = {"tensor(int32)": "int32", "tensor(int64)": "int64"}.get(declared.type)
+            file = f"{base}.input{index}." + ("i32" if integers else "f32")
             if not os.path.exists(file):
-                print(file, "is missing: writing noise")
-                random.uniform(-1, 1, declared.shape).astype("<f4").tofile(file)
-            inputs[declared.name] = numpy.fromfile(file, "<f4").reshape(declared.shape)
+                print(file, "is missing: writing", "ones" if integers else "noise")
+                if integers:
+                    numpy.ones(declared.shape, "<i4").tofile(file)
+                else:
+                    random.uniform(-1, 1, declared.shape).astype("<f4").tofile(file)
+            data = numpy.fromfile(file, "<i4" if integers else "<f4").reshape(declared.shape)
+            inputs[declared.name] = data.astype(integers) if integers else data
         outputs = session.run(None, inputs)
-        for old in glob.glob(glob.escape(base) + ".output*.f32"):
-            # Only ours: <model>.output<number>.f32.
+        for old in glob.glob(glob.escape(base) + ".output*.[fi]32"):
+            # Only ours: <model>.output<number>.f32 or .i32.
             if old[len(base) + len(".output"):-len(".f32")].isdecimal():
                 os.remove(old)
         for index, output in enumerate(outputs):
-            output.astype("<f4").tofile(f"{base}.output{index}.f32")
+            integers = output.dtype.kind == "i"
+            output.astype("<i4" if integers else "<f4").tofile(f"{base}.output{index}." + ("i32" if integers else "f32"))
         print(os.path.basename(base), "outputs", *(output.shape for output in outputs))
 
 
````

- [ ] **Step 2: Run the tests.**

The cases come from onnx 1.24.0, which is in `$R/venv` on the Linux box; an older onnx has fewer. `$R/cases8` there and `cases8` on the Mac already hold them; to write them again:

```bash
$R/venv/bin/python scripts/onnx_conformance.py <directory>
```

```bash
COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 COMPUSHADY_ONNX_CASES=<cases8> cargo test -p compushady --features onnx --test onnx_conformance -- --nocapture --test-threads=1
```

Expected: `392 cases, 303 passed, 89 refused as listed, 8 expected values not finite`. Give the directory as `C:/...`.

- [ ] **Step 3: Commit.**

```bash
git commit -m "onnx: the tests of cases and models with integers"
```

### Task 6: C and Python

**Files:** `crates/compushady-capi/src/onnx.rs`, `python/compushady/onnx.py`, `test/test_onnx.py`

**Interfaces:** consumes `Tensor::element_type`; produces `CompushadyOnnxTensor.element_type` (its last field) and Python's `Tensor.element_type`, "float" or "int32". The library and the Python module must be of one version.

- [ ] **Step 1: Apply the diff.**

````diff
diff --git a/crates/compushady-capi/src/onnx.rs b/crates/compushady-capi/src/onnx.rs
index 1b071b5c6aa008e5e500db2a6de176e9930e9088..1f89deef72aa43eca73df244227208f3a526fdf1 100644
--- a/crates/compushady-capi/src/onnx.rs
+++ b/crates/compushady-capi/src/onnx.rs
@@ -60,6 +60,8 @@ pub struct CompushadyOnnxTensor {
     pub name: *const c_char,
     pub sizes: *const u64,
     pub rank: u32,
+    /// What the buffer holds, by ONNX's name: `float`, or `int32` also where the model has int64.
+    pub element_type: *const c_char,
 }
 
 pub const COMPUSHADY_ONNX_FIT_STRETCH: u32 = 0;
@@ -145,7 +147,12 @@ impl Kept {
 
     fn tensor(&mut self, (name, tensor): (&str, &Tensor)) -> CompushadyOnnxTensor {
         let sizes: Vec<u64> = tensor.shape().iter().map(|size| *size as u64).collect();
-        let value = CompushadyOnnxTensor { name: self.string(name), sizes: sizes.as_ptr(), rank: sizes.len() as u32 };
+        let value = CompushadyOnnxTensor {
+            name: self.string(name),
+            sizes: sizes.as_ptr(),
+            rank: sizes.len() as u32,
+            element_type: self.string(&tensor.element_type().to_string()),
+        };
         self.sizes.push(sizes);
         value
     }
diff --git a/python/compushady/onnx.py b/python/compushady/onnx.py
index 19685ff7a5f0908fcaa7153522b26d578beb37ab..9c3b27e52e40a0cc2fdffd93dbefef72ae3335c2 100644
--- a/python/compushady/onnx.py
+++ b/python/compushady/onnx.py
@@ -2,7 +2,7 @@
 
 Part of compushady's native library (the ``onnx`` feature of ``compushady-capi``, on by default).
 The operators it runs are listed in the documentation of the Rust module ``compushady::onnx``.
-Shapes are fixed when a session is made, and tensors are 32-bit floats.
+Shapes are fixed when a session is made, and tensors are 32-bit floats or 32-bit integers.
 
     model = Model("yolo11n.onnx")
     session = Session(model)  # shapes={"images": (1, 3, 640, 640)} when the file leaves them open
@@ -57,7 +57,7 @@ class _Shape(ctypes.Structure):
 
 
 class _Tensor(ctypes.Structure):
-    _fields_ = [("name", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32)]
+    _fields_ = [("name", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32), ("element_type", _cstr)]
 
 
 class _TextureToTensorDesc(ctypes.Structure):
@@ -182,13 +182,15 @@ class Model(_Handle):
 
 
 class Tensor(object):
-    """An input or an output of a ``Session``: ``buffer`` (a ``Buffer`` of 32-bit floats in ONNX
-    order, in the default heap) and ``shape`` (a tuple of ints). An output that only reshapes an
+    """An input or an output of a ``Session``: ``buffer`` (a ``Buffer`` in the default heap, in ONNX
+    order), ``shape`` (a tuple of ints) and ``element_type``, what the buffer holds: "float", or
+    "int32" also where the model has int64. An output that only reshapes an
     input, or another output, has the same memory as it."""
 
-    def __init__(self, session, kind, index, name, shape):
+    def __init__(self, session, kind, index, name, shape, element_type):
         self.name = name
         self.shape = shape
+        self.element_type = element_type
         # What the helpers below pass to the library. Not the session itself: a session and its
         # tensors that held each other would keep their memory until the garbage collector ran.
         self._at = (session._handle, kind, index)
@@ -201,7 +203,7 @@ class Tensor(object):
         self.buffer = buffer
 
     def __repr__(self):
-        return "<Tensor {0!r} {1}>".format(self.name, self.shape)
+        return "<Tensor {0!r} {1} {2}>".format(self.name, self.element_type, self.shape)
 
 
 class _SessionHandle(_Handle):
@@ -252,7 +254,8 @@ class Session(object):
         tensors = collections.OrderedDict()
         for index, info in enumerate(_array(_lib.compushady_onnx_session_tensors, _Tensor, self._handle, kind)):
             name = _text(info.name)
-            tensors[name] = Tensor(self, kind, index, name, tuple(int(info.sizes[i]) for i in range(info.rank)))
+            shape = tuple(int(info.sizes[i]) for i in range(info.rank))
+            tensors[name] = Tensor(self, kind, index, name, shape, _text(info.element_type))
         return tensors
 
     @property
@@ -277,8 +280,9 @@ class Session(object):
 
     def run_numpy(self, inputs):
         """Run the model on numpy arrays, one for each input by name, and return a dict of new
-        float32 arrays. Every input must be there, in its exact shape, of floats of any size:
-        integers are refused, as a model wants its pixels scaled first. It copies through an
+        arrays, of float32 or int32. Every input must be there, in its exact shape. One of floats
+        takes floats of any size: integers are refused, as a model wants its pixels scaled first.
+        One of integers takes integers of any size that fit in 32 bits. It copies through an
         upload and a readback buffer for each tensor, made at the first call and kept."""
         numpy = _numpy()
         if set(inputs) != set(self.inputs):
@@ -286,11 +290,15 @@ class Session(object):
         arrays = []
         for name, tensor in self.inputs.items():
             array = numpy.asarray(inputs[name])
-            if array.dtype.kind != "f":
-                raise ValueError("the input {0!r} takes floats, not {1}".format(name, array.dtype))
+            integers = tensor.element_type == "int32"
+            if array.dtype.kind not in ("iu" if integers else "f"):
+                raise ValueError("the input {0!r} takes {1}, not {2}".format(name, "integers" if integers else "floats", array.dtype))
             if array.shape != tensor.shape:
                 raise ValueError("the input {0!r} is {1}, not {2}".format(name, tensor.shape, array.shape))
-            arrays.append(numpy.ascontiguousarray(array, dtype=numpy.float32))
+            if integers and array.size and (array.min() < -(1 << 31) or array.max() >= 1 << 31):
+                raise ValueError("the input {0!r} has integers of more than 32 bits".format(name))
+            # Not ascontiguousarray, which makes a scalar a list of one.
+            arrays.append(numpy.array(array, dtype=numpy.int32 if integers else numpy.float32, order="C"))
         with self._lock:
             if self._staging is None:
                 self._staging = [
@@ -306,7 +314,7 @@ class Session(object):
             for tensor, staging in readbacks:
                 commands.copy(tensor.buffer, staging)
             commands.submit().wait()
-            return {tensor.name: staging.readback_numpy("float32", tensor.shape) for tensor, staging in readbacks}
+            return {tensor.name: staging.readback_numpy("int32" if tensor.element_type == "int32" else "float32", tensor.shape) for tensor, staging in readbacks}
 
 
 class TextureToTensor(_Handle):
diff --git a/test/test_onnx.py b/test/test_onnx.py
index 311eb23e1e6c7b3e297e69c213376b09bc5b219a..d9db5c29bc722e029d3877639090a5ca29e2303b 100644
--- a/test/test_onnx.py
+++ b/test/test_onnx.py
@@ -358,6 +358,29 @@ class NumpyTests(unittest.TestCase):
         for inputs in ({"a": a}, {"a": a, "b": b, "c": b}, {"a": a, "b": b[0]}, {"a": a.astype("uint8"), "b": b}):
             self.assertRaises(ValueError, self.session.run_numpy, inputs)
 
+    def test_integers(self):
+        # y = table[step], next = step + step.
+        file = onnx_file(
+            [node("Gather", ["table", "step"], ["y"]), node("Add", ["step", "step"], ["next"])],
+            [("step", (2,), 7)],
+            [("y", (2,)), ("next", (2,), 7)],
+            [floats("table", (3,), [1.5, 2.5, 3.5])],
+        )
+        model = Model(file)
+        self.assertEqual((model.inputs[0].element_type, model.outputs[1].element_type), ("int64", "int64"))
+        session = Session(model)
+        self.assertEqual((session.inputs["step"].element_type, session.outputs["y"].element_type), ("int32", "float"))
+        step = numpy.array([2, -3])
+        for kind in ("int64", "int32", "int8"):
+            outputs = session.run_numpy({"step": step.astype(kind)})
+            numpy.testing.assert_array_equal(outputs["y"], [3.5, 1.5])
+            self.assertEqual((outputs["next"].dtype, outputs["next"].tolist()), (numpy.dtype("int32"), [4, -6]))
+        numpy.testing.assert_array_equal(session.run_numpy({"step": numpy.array([1, 0], "uint64")})["next"], [2, 0])
+        for wrong in (step.astype("float32"), numpy.array([1 << 31, 0]), numpy.array([0, -(1 << 31) - 1]), step > 0):
+            self.assertRaises(ValueError, session.run_numpy, {"step": wrong})
+        texture = Texture2D(4, 4, R8G8B8A8_UNORM)
+        self.assertRaises(ValueError, TextureToTensor, texture, session.inputs["step"])
+
     def test_threads_do_not_mix_their_inputs(self):
         wrong = []
 
````

- [ ] **Step 2: Run the tests.**

```bash
cargo test -p compushady-capi onnx:: -- --test-threads=1
cargo build -p compushady-capi
cd test && COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1 PYTHONPATH=../python COMPUSHADY_NATIVE_LIB=X:/claude-onnx-target/debug/compushady_native.dll python -m unittest test_onnx
```

Expected: 4 passed; then 28 tests OK, 1 skipped.

- [ ] **Step 3: Commit.**

```bash
git commit -m "onnx: integer tensors in C and Python"
```

### Task 7: JavaScript

**Files:** `crates/compushady-wasm/src/onnx.rs`, `js/onnx.js`, `js/onnx.d.ts`, `js/test/onnx_tests.js`

**Interfaces:** consumes `Tensor::element_type` and the `.i32` files of Task 5; produces `tensor.elementType`, and `Int32Array` in and out of `runArrays`.

- [ ] **Step 1: Apply the diff.**

````diff
diff --git a/crates/compushady-wasm/src/onnx.rs b/crates/compushady-wasm/src/onnx.rs
index 377e734aced44848dc5381fe9818266707e119db..90ebb69209d1f602000b04728091e94ab09741f3 100644
--- a/crates/compushady-wasm/src/onnx.rs
+++ b/crates/compushady-wasm/src/onnx.rs
@@ -107,6 +107,12 @@ impl OnnxSession {
         Ok(dims(self.tensor(output, index)?.shape()))
     }
 
+    /// `float` or `int32`.
+    #[wasm_bindgen(js_name = elementType)]
+    pub fn element_type(&self, output: bool, index: usize) -> Result<String, JsValue> {
+        Ok(self.tensor(output, index)?.element_type().to_string())
+    }
+
     pub fn buffer(&self, output: bool, index: usize) -> Result<Resource, JsValue> {
         Ok(Resource { inner: self.tensor(output, index)?.buffer().clone(), device: self.device.clone() })
     }
diff --git a/js/onnx.d.ts b/js/onnx.d.ts
index ccd2fb67696ffbfe1b6291ffb28cd1fb7eab2c03..2fea3ae0de2ebf6979d16385925683e18f1f3541 100644
--- a/js/onnx.d.ts
+++ b/js/onnx.d.ts
@@ -35,7 +35,9 @@ export declare class Tensor {
   private constructor();
   readonly name: string;
   readonly shape: number[];
-  /** 32-bit floats in ONNX order. */
+  /** What the buffer holds: 32-bit floats, or 32-bit integers also where the model has int64. */
+  readonly elementType: 'float' | 'int32';
+  /** In ONNX order. */
   readonly buffer: Buffer;
 }
 
@@ -60,8 +62,11 @@ export declare class Session {
   run(): void;
   /** `run` that returns a `Fence`: await it for completion. */
   runSubmit(): Fence;
-  /** Run on an array for each input, by name. Calls may overlap. */
-  runArrays(arrays: Record<string, Float32Array>): Promise<Record<string, Float32Array>>;
+  /** Run on an array for each input, by name: a `Float32Array`, or an `Int32Array` where
+   * `elementType` is `'int32'`, and so for the outputs. Calls may overlap. */
+  runArrays<Outputs extends Record<string, Float32Array | Int32Array> = Record<string, Float32Array>>(
+    arrays: Record<string, Float32Array | Int32Array>,
+  ): Promise<Outputs>;
   /** Give the pipelines, the weights and the inner buffers back now. The buffers of `inputs` and
    * `outputs` stay. The session cannot be used afterwards. */
   free(): void;
diff --git a/js/onnx.js b/js/onnx.js
index 157cad0b415ba122c84a78850b968e909b93c7bb..0cfc0677dd6594658f5769cfffe71407c7c06435 100644
--- a/js/onnx.js
+++ b/js/onnx.js
@@ -62,13 +62,15 @@ export class Model {
   }
 }
 
-/** An input or an output of a `Session`: `name`, `shape` and `buffer`, a `Buffer` of 32-bit floats
- * in ONNX order in the default heap. An output that only reshapes an input, or another output, has
+/** An input or an output of a `Session`: `name`, `shape`, `buffer`, a `Buffer` in ONNX order in the
+ * default heap, and `elementType`, what it holds: `'float'` (32 bits), or `'int32'` also where the
+ * model has int64. An output that only reshapes an input, or another output, has
  * the same memory as it. */
 export class Tensor {
   constructor(session, isOutput, index, name) {
     this.name = name;
     this.shape = Array.from(session.handle.shape(isOutput, index));
+    this.elementType = session.handle.elementType(isOutput, index);
     this.buffer = Object.create(Buffer.prototype);
     this.buffer.device = session.device;
     this.buffer.handle = session.handle.buffer(isOutput, index);
@@ -76,6 +78,9 @@ export class Tensor {
   }
 }
 
+/** The array that `runArrays` takes and gives for a tensor. */
+const arrayOf = (tensor) => (tensor.elementType === 'int32' ? Int32Array : Float32Array);
+
 /** The tensor as the texture passes take it. */
 function placeOf(tensor) {
   const [session, isOutput, index] = tensor._at;
@@ -126,18 +131,20 @@ export class Session {
   runSubmit() {
     return new Fence(live(this, 'session').runSubmit());
   }
-  /** Run the model on a `Float32Array` for each input, by name, and resolve to an object with a new
-   * `Float32Array` for each output. The arrays are read before this returns, and calls may overlap. */
+  /** Run the model on an array for each input, by name, and resolve to an object with a new one for
+   * each output: a `Float32Array`, or an `Int32Array` where `elementType` is `'int32'`. The arrays are read before this returns, and calls may overlap. */
   async runArrays(arrays) {
     live(this, 'session');
     const names = Object.keys(arrays);
     if (names.length !== this.inputs.size || !names.every((name) => this.inputs.has(name))) {
       throw new TypeError(`the inputs are ${[...this.inputs.keys()].join(', ')}, not ${names.join(', ')}`);
     }
-    for (const { name, shape } of this.inputs.values()) {
+    for (const tensor of this.inputs.values()) {
+      const { name, shape } = tensor;
       const array = arrays[name];
+      const kind = arrayOf(tensor);
       const count = shape.reduce((a, b) => a * b, 1);
-      if (!(array instanceof Float32Array)) throw new TypeError(`the input ${name} takes a Float32Array`);
+      if (!(array instanceof kind)) throw new TypeError(`the input ${name} takes ${kind === Int32Array ? 'an Int32Array' : 'a Float32Array'}`);
       if (array.length !== count) throw new RangeError(`the input ${name} is [${shape}], ${count} values, not ${array.length}`);
     }
     const list = new CommandList(this.device);
@@ -157,13 +164,13 @@ export class Session {
       for (const tensor of this.outputs.values()) {
         const readback = buffer(tensor, HEAP_READBACK);
         list.copy(tensor.buffer, readback);
-        reads.push([tensor.name, readback]);
+        reads.push([tensor, readback]);
       }
       const done = list.submit();
       const read = await Promise.all([done, ...reads.map(([, readback]) => readback.readback())]);
-      return Object.fromEntries(reads.map(([name], index) => {
+      return Object.fromEntries(reads.map(([tensor], index) => {
         const data = read[index + 1];
-        return [name, new Float32Array(data.buffer, data.byteOffset, data.byteLength / 4)];
+        return [tensor.name, new (arrayOf(tensor))(data.buffer, data.byteOffset, data.byteLength / 4)];
       }));
     } finally {
       for (const b of staging) b.handle.free();
diff --git a/js/test/onnx_tests.js b/js/test/onnx_tests.js
index a83c840a35dcec718ca116cd505cfe1dd8c0cdf4..030b588165fcf6c77b5c8f86bbaaa5d405e14bf4 100644
--- a/js/test/onnx_tests.js
+++ b/js/test/onnx_tests.js
@@ -151,6 +151,24 @@ export function addTests({ test, STORAGE, assert, assertEqual, assertRejects, co
     await assertRejects(() => session.runArrays({ a: A, b: A }), /3 values, not 6/);
   });
 
+  test('onnx: integers', STORAGE, async () => {
+    // y = table[step], next = step + step.
+    const session = new Session(new Model(onnxFile({
+      nodes: [node('Gather', ['table', 'step'], ['y']), node('Add', ['step', 'step'], ['next'])],
+      inputs: [['step', [2], 7]],
+      outputs: [['y', [2]], ['next', [2], 7]],
+      constants: [floats('table', [3], [1.5, 2.5, 3.5])],
+    })));
+    same([...session.inputs.values(), ...session.outputs.values()].map((t) => t.elementType), ['int32', 'float', 'int32'], 'types');
+    const { y, next } = await session.runArrays({ step: Int32Array.of(2, -3) });
+    assert(y instanceof Float32Array && next instanceof Int32Array, 'the types of the outputs');
+    close(y, [3.5, 1.5]);
+    same([...next], [4, -6], 'next');
+    await assertRejects(() => session.runArrays({ step: Float32Array.of(2, 1) }), /step takes an Int32Array/);
+    const texture = new cs.Texture2D(4, 4, cs.R8G8B8A8_UNORM);
+    await assertRejects(() => new TextureToTensor(texture, session.inputs.get('step')), /floats/);
+  });
+
   test('onnx: another device', STORAGE, async () => {
     const device = await cs.requestDevice();
     const session = new Session(new Model(twoOutputs()), { ...SHAPES, device });
@@ -308,6 +326,10 @@ const get = async (url) => {
   return response;
 };
 const values = async (url) => new Float32Array(await (await get(url)).arrayBuffer());
+/** The values of a tensor of a session: the suffix of the file is their type. */
+const valuesOf = async (file, tensor) => (tensor.elementType === 'int32'
+  ? new Int32Array(await (await get(`${file}.i32`)).arrayBuffer())
+  : values(`${file}.f32`));
 const text = async (url) => (await get(url)).text();
 
 // The detectors' scores: most are below 1e-3, where a check relative to 1 takes anything small.
@@ -420,18 +442,19 @@ function load(bytes) {
 
 async function runCase(file, session) {
   const inputs = [...session.inputs.keys()];
-  const arrays = await Promise.all(inputs.map((_, index) => values(`${file}.input${index}.f32`)));
+  const arrays = await Promise.all([...session.inputs.values()].map((tensor, index) => valuesOf(`${file}.input${index}`, tensor)));
   const outputs = await session.runArrays(Object.fromEntries(inputs.map((name, index) => [name, arrays[index]])));
   // One line an output: its index, its name, its sizes.
   const expected = (await text(`${file}.shapes`)).trimEnd().split('\n').map((line) => line.split(' ').slice(1).join(' '));
   const shapes = [...session.outputs.values()].map((t) => [t.name, ...t.shape].join(' '));
   if (shapes.join('\n') !== expected.join('\n')) throw new Error(`the outputs are ${shapes} instead of ${expected}`);
-  for (const [index, name] of [...session.outputs.keys()].entries()) {
-    const reference = await values(`${file}.output${index}.f32`);
+  for (const [index, [name, tensor]] of [...session.outputs].entries()) {
+    const reference = await valuesOf(`${file}.output${index}`, tensor);
     const actual = outputs[name];
     if (actual.length !== reference.length) throw new Error(`output ${index} has ${actual.length} values instead of ${reference.length}`);
     // An overflow is not defined in a shader: values that are not finite are not compared.
-    const at = reference.findIndex((e, i) => Number.isFinite(e) && !(Math.abs(actual[i] - e) <= 1e-7 + 1e-3 * Math.abs(e)));
+    const integers = tensor.elementType === 'int32';
+    const at = reference.findIndex((e, i) => integers ? actual[i] !== e : Number.isFinite(e) && !(Math.abs(actual[i] - e) <= 1e-7 + 1e-3 * Math.abs(e)));
     if (at >= 0) throw new Error(`output ${index}: value ${at} is ${actual[at]} instead of ${reference[at]}`);
   }
 }
````

- [ ] **Step 2: Run the tests.**

```bash
python scripts/test_web.py --adapter swiftshader --layer js --timeout 300 --filter onnx --onnx-cases <cases8>
```

Expected: 18 passed, with `392 cases, 303 passed, 89 refused as listed`.

- [ ] **Step 3: Commit.**

```bash
git commit -m "onnx: integer tensors in JavaScript"
```

### Task 8: Every machine, and the docs

**Files:** `crates/compushady/src/onnx/mod.rs`, `crates/compushady/README.md`, `README.md`, `js/README.md`, the spec

**Interfaces:** consumes everything above; produces nothing for code.

- [ ] **Step 1: Apply the docs.**

````diff
diff --git a/README.md b/README.md
index d2d8da5ec608dac5403ab3ae1d8801ffc76e4bf3..30477a49145480f27f0d8dca3498a789a6cf482e 100644
--- a/README.md
+++ b/README.md
@@ -2567,7 +2567,7 @@ commands = CommandList()
 before.record(commands)
 session.record(commands)
 commands.submit().wait()
-output = session.outputs["output0"]    # output.buffer: a Buffer of 32-bit floats, output.shape: its shape
+output = session.outputs["output0"]    # output.buffer: a Buffer, output.shape and output.element_type: what is in it
 x, y = before.texture_point(320, 200)   # a point of the input in the pixels of the camera's picture
 ```
 
@@ -2575,8 +2575,10 @@ x, y = before.texture_point(320, 200)   # a point of the input in the pixels of
   `session.run_submit()` returns a `Fence` instead.
 * `Session` raises NotImplementedError for a model it cannot run; the message says why, for example
   the list of the operators that are missing. Export detectors without NonMaxSuppression. Batches of
-  more than one image, half floats and integer (quantized) models are not supported: the docs of the
+  more than one image, half floats and quantized (int8) models are not supported: the docs of the
   Rust module `compushady::onnx` (Cargo feature `onnx`) list the operators and the limits.
+* Tensors of int32 and int64 are both 32-bit integers on the GPU, and their `element_type` is
+  "int32": `run_numpy` takes integers of any size that fit, and returns int32.
 * `TextureToTensor` also takes the NV12 and P010 textures of the video decoder, `mean`, `std` and
   `order="bgr"`; `TensorToTexture` writes an output of 1, 3 or 4 channels into a texture.
 * A broken file is a ValueError. A valid file you do not trust can still ask for a lot: a session makes
diff --git a/crates/compushady/README.md b/crates/compushady/README.md
index 7a596013ceee2a0da5c6b159f4a49dae7ee3d350..2ec1e80e734adcc796446f9a19073cb1547672dc 100644
--- a/crates/compushady/README.md
+++ b/crates/compushady/README.md
@@ -2403,8 +2403,8 @@ window part on Android) and in Python as `compushady.utils`. File and device err
 
 The `onnx` feature runs ONNX vision models (classification, detection, segmentation) on compute
 shaders. A model is compiled for fixed shapes into generated WGSL kernels, recorded once. Inputs and
-outputs are ordinary buffers of 32-bit floats in ONNX order, so a model runs between your own passes
-with no copy through the CPU.
+outputs are ordinary buffers of 32-bit floats or integers in ONNX order, so a model runs between your
+own passes with no copy through the CPU.
 
 ```rust,no_run
 # #[cfg(feature = "onnx")]
@@ -2426,16 +2426,20 @@ session.run()?; // or run_submit(), which returns a Fence
 A YOLO-class detector runs the same way: export it without NonMaxSuppression, give the input's
 shape if the file leaves it free, and do the suppression on the CPU from the outputs.
 
-Supported: opsets 7 to 29, static shapes, 32-bit floats, and these operators: Conv, ConvTranspose,
-MaxPool, AveragePool, GlobalAveragePool, Gemm, MatMul, Softmax, ReduceMean, ReduceMax, ReduceL2,
-Add, Sub, Mul, Div, Pow, Max, Min, Where, Relu, Clip, Sigmoid, HardSigmoid, HardSwish, LeakyRelu,
+Supported: opsets 7 to 29, static shapes, 32-bit floats and integers, and these operators: Conv,
+ConvTranspose, MaxPool, AveragePool, GlobalAveragePool, Gemm, MatMul, Einsum (of one or two inputs),
+Softmax, ReduceMean, ReduceMax, ReduceL2, Add, Sub, Mul, Div, Mod, Pow, Max, Min, Where, Cast, Relu, Clip, Sigmoid, HardSigmoid, HardSwish, LeakyRelu,
 Tanh, Sqrt, Exp, Log, Erf, Reciprocal, Softplus, Resize (nearest, linear), Pad (constant, edge,
 reflect), Concat, Split, Slice, Gather, Transpose, Expand, Reshape, Flatten, Squeeze, Unsqueeze,
 BatchNormalization after a Conv or ConvTranspose, Dropout and Identity. Constant, ConstantOfShape,
-EyeLike, Shape, Equal, Cast, Range and the condition of an If are computed when the session is
-built. Of a tensor the model computes, a Gather must pick evenly spaced indices, a Cast can only be
-to float, and an Equal, a condition of a Where or one of an If are unsupported. Weights must be
-initializers or Constant nodes. The main limits:
+EyeLike, Shape, Equal, Range and the condition of an If are computed when the session is built: an
+Equal of a tensor the model computes, or such a condition of a Where or an If, is unsupported. Weights
+must be initializers or Constant nodes. The main limits:
+
+- int32 and int64 are both signed 32-bit integers on the GPU (`Tensor::element_type` tells them from
+  floats): a constant that does not fit is an error, what the GPU computes wraps around, and an index
+  of a Gather that the GPU finds out of range takes the first slice or the last. They go through the
+  arithmetic (but Pow), Where, Cast, Concat, Gather and what only moves data (but Pad);
 
 - Conv and ConvTranspose are 1D or 2D and the pools 2D, with a batch size of 1 and explicit pads;
 - what depends on constants and shapes alone is computed on the CPU when the session is built (a Pad
diff --git a/crates/compushady/src/onnx/mod.rs b/crates/compushady/src/onnx/mod.rs
index 6391357d26092d5b84ab87ec0f6c836e1b26a254..b185c2578623bbc824e1285b66d7c5b4b32c9ffe 100644
--- a/crates/compushady/src/onnx/mod.rs
+++ b/crates/compushady/src/onnx/mod.rs
@@ -1,8 +1,8 @@
 //! ONNX vision models on compute shaders (spec docs/superpowers/specs/2026-12-22-onnx-design.md).
 //!
 //! A model is compiled for fixed shapes into generated WGSL kernels, recorded once.
-//! Inputs and outputs are ordinary buffers of 32-bit floats in ONNX order, so a model runs
-//! between an application's own passes with no copy through the CPU.
+//! Inputs and outputs are ordinary buffers of 32-bit floats or integers in ONNX order, so a model
+//! runs between an application's own passes with no copy through the CPU.
 //!
 //! ```no_run
 //! use compushady::*;
@@ -16,41 +16,54 @@
 //! # Ok::<(), compushady::Error>(())
 //! ```
 //!
-//! Supported: opsets 7 to 29, static shapes, 32-bit floats, and the operators of
-//! classification, detection, segmentation and audio networks:
+//! Supported: opsets 7 to 29, static shapes, 32-bit floats and integers (see below), and the
+//! operators of classification, detection, segmentation and audio networks:
 //!
 //! - convolution and pooling: Conv, ConvTranspose, MaxPool, AveragePool, GlobalAveragePool;
-//! - elementwise, with broadcasting: Add, Sub, Mul, Div, Pow, Max, Min, Where, Relu, Clip,
-//!   Sigmoid, HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp, Log, Erf, Reciprocal, Softplus;
-//! - matrices and reductions: Gemm, MatMul, Softmax, ReduceMean, ReduceMax, ReduceL2;
+//! - elementwise, with broadcasting: Add, Sub, Mul, Div, Mod, Pow, Max, Min, Where, Cast, Relu,
+//!   Clip, Sigmoid, HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp, Log, Erf, Reciprocal,
+//!   Softplus;
+//! - matrices and reductions: Gemm, MatMul, Einsum, Softmax, ReduceMean, ReduceMax, ReduceL2;
 //! - resampling: Resize, nearest and linear;
 //! - moving data: Concat, Split, Slice, Gather, Pad, Transpose, Expand, Reshape, Flatten, Squeeze,
 //!   Unsqueeze, Identity;
 //! - BatchNormalization and Dropout, as a trained model has them;
-//! - computed when the session is built: Constant, ConstantOfShape, EyeLike, Shape, Equal, Cast,
-//!   Range, and which branch an If takes.
+//! - computed when the session is built: Constant, ConstantOfShape, EyeLike, Shape, Equal, Range,
+//!   and which branch an If takes.
 //!
 //! [`Session::new`] lists every operator of a model that is not supported, except for a model
 //! with NonMaxSuppression (that error only says to export the model without it) or an operator
 //! set out of range.
 //!
+//! # Integers
+//!
+//! Tensors of int32 and int64 are both signed 32-bit integers on the GPU, which has no others in
+//! every backend: [`Tensor::element_type`] says which of the two kinds of numbers a buffer holds.
+//! A constant with a larger integer is an error where the GPU would read it, and what the GPU
+//! computes wraps around at 32 bits. Constants and shapes computed on the CPU have all 64.
+//!
+//! Integers go through Add, Sub, Mul, Div, Mod, Max, Min, Where, Cast, Concat, Gather (as the data
+//! and as the indices) and the operators that only move data; every other one takes floats. Pad and
+//! Pow of integers are unsupported. A Cast is between floats and integers: a float loses its
+//! fraction, and one out of range becomes the nearest integer. An index of a Gather that is out of
+//! range is an error in ONNX, and in a model of constant indices here too; one the GPU reads
+//! takes the first slice or the last.
+//!
 //! # Computed when the session is built
 //!
 //! What depends on constants and shapes alone never reaches the GPU: Shape and EyeLike (of any
 //! tensor), Range, ConstantOfShape, and the elementwise and data-moving operators (Equal, Where,
 //! Cast, Concat, Gather, Reshape, Transpose, Slice and the like, except Pad) whose inputs are all
-//! constants. Of a tensor the model computes, a Cast can only be to float, a Gather must pick
-//! evenly spaced indices (one index is), and an Equal is unsupported.
+//! constants. An Equal of a tensor the model computes is unsupported.
 //!
 //! The conditions of Where and If must be constants too. Of an If only the branch it takes becomes
 //! part of the session, but both may only have supported operators, and no other If.
 //!
-//! The shapes, axes, sizes, scales, pads and indices that operators take as inputs must be
-//! constants, which may be computed this way. The weights and biases of Conv, ConvTranspose and
+//! The shapes, axes, sizes, scales and pads that operators take as inputs must be constants, which may be computed this way. The weights and biases of Conv, ConvTranspose and
 //! Gemm, the statistics of BatchNormalization and the bounds of Clip must be initializers or
 //! Constant nodes themselves. The other operators do not take a constant as data (a Conv of a
-//! constant image is unsupported); the elementwise ones of two or three inputs, Concat and MatMul
-//! read a float constant beside a computed tensor.
+//! constant image is unsupported); the elementwise ones of two or three inputs, Concat,
+//! Gather, MatMul and Einsum read a constant beside a computed tensor.
 //!
 //! At most 4194304 values are computed on the CPU for one model. Every value made counts, so
 //! the copy of an initializer through a Reshape or a Transpose counts too, and so do the tables of
@@ -91,7 +104,7 @@
 //!   reads. What an If returns is not such an output, also when a Conv in its branch computed it.
 //! - Gemm takes an `[N, K]` input, no `transA`, and a bias of one value or one for each output
 //!   column (`[N]` or `[1, N]`, with N columns in the output).
-//! - Max and Min take at most two inputs.
+//! - Max, Min and Einsum take at most two inputs.
 //! - What Max, Min and ReduceMax make of a NaN in a computed tensor depends on the GPU.
 //! - Pad takes no negative pads and no `wrap` mode, and reflects at most the size of the dimension
 //!   less one. The value it pads with must be a finite constant.
@@ -102,14 +115,14 @@
 //!   ONNX definition says; onnxruntime returns the input there.
 //! - A tensor with no elements cannot be computed on the GPU.
 //! - Weights in external data files are unsupported: the `.onnx` file must hold them.
-//! - An output of the model that is an initializer or a Constant is unsupported, and so is one of
-//!   integers computed when the session is built. Floats computed then are an output like others.
+//! - An output of the model that is an initializer or a Constant is unsupported. Floats
+//!   and integers computed when the session is built are an output like others.
 //! - Each node has its own copy of the weights it takes (those of Conv, ConvTranspose, Gemm and
 //!   BatchNormalization). Together they are at most 4 times the floats in the file's constants and
 //!   4194304 more: only a model that shares one constant among very many nodes needs more.
 //! - What one thread of the GPU walks is at most 1048576 values: a Softmax line, the block of a
 //!   reduction, a GlobalAveragePool plane, a MaxPool or AveragePool kernel, the taps of a Conv or
-//!   ConvTranspose, the inner size of a MatMul, the columns of a Gemm. Nothing bounds the total
+//!   ConvTranspose, the inner size of a MatMul, what an Einsum sums, the columns of a Gemm. Nothing bounds the total
 //!   work of one dispatch: a large enough model can still make the driver reset the device.
 //!
 //! - A tensor has at most 32 dimensions, and a model at most 4096 dispatches.
@@ -156,8 +169,9 @@ pub enum Dim {
     Free(String),
 }
 
-/// The type of a tensor's elements in a file. [`Session`] takes only [`Float32`](Self::Float32)
-/// inputs and outputs. It displays as ONNX's own name: `float`, `float16`, `int64`.
+/// The type of a tensor's elements. [`Session`] takes inputs and outputs of
+/// [`Float32`](Self::Float32), [`Int32`](Self::Int32) and [`Int64`](Self::Int64), and keeps the
+/// last two both in 32 bits. It displays as ONNX's own name: `float`, `float16`, `int64`.
 #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
 #[non_exhaustive]
 pub enum ElementType {
diff --git a/docs/superpowers/specs/2026-12-22-onnx-design.md b/docs/superpowers/specs/2026-12-22-onnx-design.md
index 3bb99a0ff41c87b813bc07966224707f1b5aeebd..a50c1974398f1af14f9134d48f30051c6d358473 100644
--- a/docs/superpowers/specs/2026-12-22-onnx-design.md
+++ b/docs/superpowers/specs/2026-12-22-onnx-design.md
@@ -68,7 +68,7 @@ Out:
   Shadewire's material IR does not fit (per-pixel expressions, no arrays, loops or buffers) and its
   shader syntax tree has no storage buffers, arrays or compute entry points today. When it gains
   them, a shadewire emitter can replace `kernels` without touching the passes.
-- **Tensors** are 32-bit floats in plain Buffers, in ONNX's own order (NCHW for images), index
+- **Tensors** are 32-bit floats, or signed 32-bit integers for int32 and int64 (step 8), in plain Buffers, in ONNX's own order (NCHW for images), index
   `((n * C + c) * H + y) * W + x`.
 - **No protobuf dependency.** A small hand-written reader for the part of the ONNX format we use.
 
@@ -132,7 +132,7 @@ upload and readback buffers. Python sources stay 3.6-compatible; the C API follo
 
 Kernel families: convolution (general, four output channels per thread; depthwise; transposed),
 pooling, elementwise (a fused expression chain with broadcasting; Where), copy (Concat, Split,
-Slice, Transpose, Expand, Gather), pad, resize, matrix (Gemm, MatMul), reduction (Softmax,
+Slice, Transpose, Expand, Gather), pad, resize, matrix (Gemm, MatMul, Einsum), reduction (Softmax,
 ReduceMean, ReduceMax, ReduceL2, GlobalAveragePool).
 
 ## Operators
@@ -148,10 +148,14 @@ Audio and attention networks (step 7): Conv and ConvTranspose of one dimension,
 reflect), Max, Min, Where, Log, Erf, Reciprocal, Softplus, ReduceMax, ReduceL2, and Gather of a
 computed tensor by evenly spaced indices, which is a view like a Slice.
 
-Folded at build time, never run on the GPU: Constant, ConstantOfShape, EyeLike, Shape, Equal, Cast,
-Range, and the elementwise and data-moving operators (except Pad) whose inputs are all constants.
-Shape, EyeLike, Equal, Cast and Range are not computed on the GPU at all (a Cast to float of a
-computed tensor changes nothing). The condition of an If must fold too: the nodes of the branch it
+Integers (step 8): Mod, Einsum of one or two inputs, Gather by indices that are read on the GPU, and
+Cast between floats and integers. int32 and int64 are both i32 on the GPU, as WGSL has nothing wider:
+an integer constant that does not fit is an error, and the GPU's arithmetic wraps. `Tensor` says which
+type it holds, in every language. The arithmetic operators (but Pow), Where, Concat, Gather and the
+views take integers; an operator that takes only floats refuses them, naming the node.
+
+Folded at build time, never run on the GPU: Constant, ConstantOfShape, EyeLike, Shape, Equal, Range, and the elementwise and data-moving operators (except Pad) whose inputs are all constants.
+Shape, EyeLike, Equal and Range are not computed on the GPU at all. The condition of an If must fold too: the nodes of the branch it
 takes then stand in its place, and those of the other are dropped.
 
 Opsets 7 to the current one are accepted where the operator's meaning is the same; an attribute
@@ -191,11 +195,12 @@ or opset we do not handle is an error, not a guess.
    small kernels and of Gemm.
 7. The operators of audio and attention networks, one-dimensional convolutions among them, with
    fixed shapes.
+8. Integer tensors, with Mod, Einsum and Gather by computed indices.
 
 Each step lands on its own and leaves main working.
 
 ## Later
 
 Four channels side by side in memory (NC4HW4), which may suit 1x1 convolutions better (not tried);
-Concat and Split without copies; half floats, int8-quantized models, Einsum, integer inputs, input
+Concat and Split without copies; half floats, int8-quantized models, input
 sizes that change without a rebuild, a shadewire emitter behind `kernels`.
diff --git a/js/README.md b/js/README.md
index b0f9ea1ed07fcd41548af8c57999a540b46160cf..6e8152976ce2a870e63e5ad64d4cf0fe422897a3 100644
--- a/js/README.md
+++ b/js/README.md
@@ -213,7 +213,7 @@ const list = new compushady.CommandList();
 before.record(list);
 session.record(list);
 await list.submit();
-const output = session.outputs.get('output0'); // output.buffer: a Buffer of 32-bit floats, output.shape: its shape
+const output = session.outputs.get('output0'); // output.buffer: a Buffer, output.shape and output.elementType: what is in it
 
 const readback = new compushady.Buffer(output.buffer.size, compushady.HEAP_READBACK);
 output.buffer.copyTo(readback);
@@ -222,6 +222,8 @@ const [x, y] = before.texturePoint(320, 200);  // a point of the input in the pi
 ```
 
 - `session.inputs` and `session.outputs` are Maps by name, in the model's order.
+- Tensors of int32 and int64 are both 32-bit integers on the GPU. Their `elementType` is `'int32'`, and
+  `runArrays` takes and gives an `Int32Array` for them.
 - `session.run()` queues a run on what the input buffers hold: a later copy or `readback` sees its
   results. `session.runSubmit()` also returns a `Fence` to await. Runs of one session share its
   buffers: each run overwrites the outputs of the one before, and `runArrays` the inputs too.
````

- [ ] **Step 2: See that they build.**

```bash
cargo doc -p compushady --features onnx --no-deps
cargo test -p compushady --features onnx --doc onnx -- --test-threads=1
```

Expected: no warning about a file of `onnx`, every doctest passed.

- [ ] **Step 3: Both Linux GPUs**, under the lock and with `COMPUSHADY_TEST_BACKEND=vulkan`, once with each `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/{radeon,nvidia}_icd.json`:

```bash
COMPUSHADY_ONNX_MODELS=$R/models COMPUSHADY_ONNX_CASES=$R/cases8 COMPUSHADY_ONNX_OWN=$R/own8 cargo test --release -p compushady --features onnx --test onnx --test onnx_image --test onnx_models --test onnx_conformance -- --test-threads=1
```

Expected: 67, 12, 7 and 1 passed. Run `onnx_models own_models` again with `$R/own7`. Build before taking the lock (`--no-run`).

- [ ] **Step 4: The same on the Mac**, without `COMPUSHADY_TEST_BACKEND`. Expected: the same, on Metal and Vulkan.

- [ ] **Step 5: Safari on the Mac**, with `js` (its `dist` built here) copied over:

```bash
python3 scripts/test_web.py --layer js --browser safari --no-build --timeout 60
python3 scripts/test_web.py --layer js --browser safari --no-build --timeout 60 --filter conformance --onnx-cases <cases8>
```

Expected: 74 passed; then 1 passed, with `392 cases, 303 passed, 89 refused as listed`. The Mac's shell is zsh: it does not split a variable that holds several arguments.

- [ ] **Step 6: Commit.**

```bash
git commit -m "onnx: the docs of integers"
```

- [ ] **Step 7: Clean up** the copies of the sources made for this on the box and the Mac. Keep `cases8` and `own8`.
