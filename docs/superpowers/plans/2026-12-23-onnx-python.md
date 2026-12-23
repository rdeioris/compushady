# compushady::onnx C API and Python module (build step 4) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `from compushady.onnx import Model, Session` runs an ONNX vision model from Python, on numpy arrays or on the GPU's own buffers and textures, and C programs do the same through `compushady_onnx_*`.

**Architecture:** the C library gets one file, `onnx.rs`, of opaque handles over `Model`, `Session` and the two texture helpers; it is on by default. The Python module is one ctypes file over it, as `compushady.html` is. Python makes it easy to open a file from anywhere, so the Rust core first gets the limits that keep a small hostile file from filling the memory.

**Tech Stack:** Rust (the compushady and compushady-capi crates), Python 3.6 or newer with ctypes. No new dependencies: numpy is optional, for `run_numpy` alone.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md`, the last paragraph of "Public API" and build step 4. The earlier plans are `2026-12-22-onnx-core.md`, `2026-12-22-onnx-detection.md` and `2026-12-22-onnx-textures.md`.

## Global Constraints

- Python sources stay 3.6-compatible: no walrus, no positional-only parameters, no `list[int]`.
- The C API follows the `compushady_html_*` pattern as `compushady_onnx_*`: opaque pointers from `*_create` or `*_load`, released with `*_free`; an i32 status everywhere else; bodies in `guard`.
- `onnx` is on by default in `compushady-capi` and adds no dependency.
- Errors: broken files and wrong arguments are ValueError (`COMPUSHADY_ERROR_VALUE`), what the module does not do is NotImplementedError (`COMPUSHADY_ERROR_UNSUPPORTED`).
- `compushady-capi` and the Python files have long lines and are not formatted with rustfmt or black: follow the lines around. The files under `crates/compushady/src/onnx/` are: check each one through standard input, `rustfmt --edition 2024 --check < FILE`. Never `cargo fmt`.
- GPU tests never run on the Windows PC's RTX 3070, and no `cargo test` runs there without a filter: that includes `compushady-capi`, whose other tests open devices. Locally only WARP: `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, for Python too, and `-- --test-threads=1`. Real GPUs: `roberto@192.168.173.111`, in `/var/tmp/roberto-compushady-onnx`, under `flock ~/refcheck/.measure.lock`, killing nobody's processes and never rebooting; and the Mac `roberta@192.168.173.5`, `~/compushady-work/onnx`.
- The drives of the Windows PC are nearly full: use `CARGO_TARGET_DIR=X:/claude-onnx-target`, and check for 10 GB free before building.
- Work on a branch `onnx-python` in a worktree. Commits: short human subjects starting with `onnx:`, no `Co-Authored-By` or Claude lines.
- Comments say why, not what.

**Applying the code:** a `diff` block changes files that exist. Save it to a file outside the repository and run `git apply --ignore-whitespace FILE` from the repository's root (the checkout may have CRLF line endings). The other blocks are whole new files.

## Decisions

The code below was built and run before this plan was written: on WARP (D3D12) with Python 3.6 and 3.14, on the RX 6650 XT and the GTX 1070 Ti (Vulkan, Python 3.14) and on the Mac (Metal, Python 3.9). On the last three it gives onnxruntime's results for the six real models.

| Question | Decision | Why |
|---|---|---|
| Hostile files | five limits in the core, before the C API | measured, see below; Rust ends the process when memory runs out, which Python cannot catch |
| How C names a tensor | its kind (input or output) and its index | a name in a file can hold a NUL, which a C string cannot |
| Descriptions in C | arrays of structs the handle owns, one call each | no string format to parse, nothing for the caller to free |
| `TextureToTensor` in Python | keyword arguments and short strings (`fit="letterbox"`) | no enums to import for a call made once |
| `run_numpy` input types | floats of any size are converted, integers refused | the usual mistake is a picture of 0 to 255 for a model that wants 0 to 1 |
| `run_numpy` from several threads | a lock for each session | the runs share the session's buffers |
| What a `Tensor` keeps alive | the session's native handle, not the `Session` | a cycle would keep its GPU memory until the garbage collector runs |
| The GIL | loading, compiling and freeing release it; recording and submitting hold it | as `device_submit_recorded` and the command lists |

Peak memory for reading a file and making its kernels, in a debug build:

| File | Size | Before | After |
|---|---|---|---|
| Concat of 2000 inputs, with a name of 1 MB | 3.0 MB | 4009 MB | 7.9 MB |
| 1000 nodes on a tensor of 100000 dimensions | 0.45 MB | 809 MB | 9.5 MB, refused |
| Concat of 300000 inputs | 0.9 MB | 335 MB, and 300000 pipelines to make | 14 MB, refused |
| 50000 activations in a row | 1.8 MB | 55 MB, one shader of 1.5 MB | 55 MB, 782 shaders of 2 KB |
| 20000 operator domains and nodes | 0.67 MB | 8.2 s | 0.2 s |

What stays unbounded is what a valid model asks of the GPU (large buffers, long dispatches). The docs say so.

## File Structure

| File | Responsibility |
|---|---|
| `crates/compushady/src/onnx/graph.rs`, `proto.rs`, `passes/{mod,shapes,fuse}.rs` | the limits |
| `crates/compushady-capi/src/onnx.rs` (new) | the C API |
| `crates/compushady-capi/Cargo.toml`, `src/lib.rs` | the feature and the module |
| `python/compushady/onnx.py` (new) | the Python module |
| `python/compushady/_native.py` | which of its calls hold the GIL |
| `test/test_onnx.py` (new), `test/test_gil.py` | Python tests |
| `scripts/release_smoke.py`, `scripts/release.py` | every wheel is checked for it |
| `README.md`, `Build.md`, `crates/compushady/README.md`, `onnx/mod.rs`, the spec | docs |

---

### Task 1: Limits for files from anywhere

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`, `proto.rs`, `mod.rs`, `passes/mod.rs`, `passes/shapes.rs`, `passes/fuse.rs`
- Modify: `crates/compushady/README.md` (the ONNX limits)
- Test: the `mod tests` of `graph.rs`, `proto.rs`, `passes/shapes.rs` and `passes/fuse.rs`

**Interfaces:**
- Produces: `graph::few_dimensions(rank: usize, what: impl FnOnce() -> String) -> Result<()>`. No public name changes; `Session::new` refuses more models, as `Error::Unsupported`.

- [ ] **Step 1: Write the failing tests**

````diff
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -3005,4 +3005,17 @@ mod tests {
             assert!(node.name.ends_with(&format!(" part {part}")));
         }
     }
+
+    #[test]
+    fn a_long_node_name_is_cut() {
+        let long = "n".repeat(1000);
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1]).output(&long, &[1]);
+        b.node("Relu", &["x"], &[&long], &[]);
+        let graph = lowered(&b).unwrap();
+        assert_eq!(graph.nodes[0].name.len(), 203);
+        assert!(graph.nodes[0].name.ends_with("n..."));
+        // The value keeps its own: it is what the caller asks for.
+        assert_eq!(graph.values[graph.outputs[0]].name, long);
+    }
 }
--- a/crates/compushady/src/onnx/passes/fuse.rs
+++ b/crates/compushady/src/onnx/passes/fuse.rs
@@ -549,4 +549,36 @@ mod tests {
         let [node] = &graph.nodes[..] else { panic!() };
         assert!(matches!(&node.op, Op::Conv { act, .. } if act.len() == 1));
     }
+
+    #[test]
+    fn a_kernel_takes_a_limited_number_of_steps() {
+        let mut b = ModelBuilder::new(13);
+        b.input("x0", &[4]).output("x130", &[4]);
+        for i in 0..130 {
+            b.node("Exp", &[&format!("x{i}")], &[&format!("x{}", i + 1)], &[]);
+        }
+        let (graph, _) = prepared(&b).unwrap();
+        let steps: Vec<usize> = (graph.nodes.iter())
+            .map(|node| match &node.op {
+                Op::Unary(steps) => steps.len(),
+                _ => panic!("not a Unary"),
+            })
+            .collect();
+        assert_eq!(steps, [64, 64, 2]);
+    }
+
+    #[test]
+    fn a_model_of_very_many_dispatches_is_unsupported() {
+        let concat = |parts: usize| {
+            let mut b = ModelBuilder::new(13);
+            b.input("x", &[1]).output("y", &[1]);
+            b.node("Concat", &vec!["x"; parts], &["y"], &[Attr::Int("axis", 0)]);
+            prepared(&b)
+        };
+        assert!(concat(1 << 14).is_ok());
+        let Err(Error::Unsupported(message)) = concat((1 << 14) + 1) else {
+            panic!("accepted")
+        };
+        assert!(message.contains("16385 dispatches"), "{message}");
+    }
 }
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -2792,4 +2792,34 @@ mod tests {
         let sizes = ["a", "b", "c", "d", "e", "f"].map(|name| shape_of(&g, name)[0]);
         assert_eq!(sizes, [1, 5, 4, 2, 3, 3]);
     }
+
+    #[test]
+    fn a_tensor_of_very_many_dimensions_is_unsupported() {
+        let refused = |result: crate::Result<Graph>, part: &str| match result {
+            Err(Error::Unsupported(message)) => assert!(message.contains(part), "{message}"),
+            Err(other) => panic!("{other}"),
+            Ok(_) => panic!("accepted, expected an error about {part}"),
+        };
+        let relu = |rank: usize| {
+            let mut b = ModelBuilder::new(13);
+            b.input("x", &vec![1; rank]).output("y", &[1]);
+            b.node("Relu", &["x"], &["y"], &[]);
+            graph(&b, &[])
+        };
+        assert_eq!(shape_of(&relu(32).unwrap(), "y").len(), 32);
+        refused(relu(33), "\"x\": 33 dimensions");
+
+        // Computed from a constant.
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1]).output("y", &[1]);
+        b.ints("shape", &[33], &[1; 33]);
+        b.node("Reshape", &["x", "shape"], &["y"], &[]);
+        refused(graph(&b, &[]), "\"Reshape_y\": 33 dimensions");
+
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1]).output("y", &[1]);
+        b.floats("c", &[1; 33], &[1.0]);
+        b.node("Add", &["x", "c"], &["y"], &[]);
+        refused(graph(&b, &[]), "\"c\": 33 dimensions");
+    }
 }
--- a/crates/compushady/src/onnx/proto.rs
+++ b/crates/compushady/src/onnx/proto.rs
@@ -676,4 +676,19 @@ mod tests {
         let model = parse_model(&bytes).unwrap();
         assert!(model.graph.initializers[0].f32s().is_err());
     }
+
+    #[test]
+    fn the_version_of_a_domain_is_the_first_one_given() {
+        let mut b = crate::onnx::testing::ModelBuilder::new(13);
+        b.domain_version("a", 2).domain_version("b", 3);
+        b.domain_version("a", 4);
+        b.node_in("a", "Q", &[], &["y"], &[]);
+        b.node_in("c", "Q", &[], &["z"], &[]);
+        let bytes = b.build();
+        let model = parse_model(&bytes).unwrap();
+        let operators: Vec<_> = (model.graph.nodes.iter())
+            .map(|node| model.operator(node))
+            .collect();
+        assert_eq!(operators, [("a.Q".to_string(), 2), ("c.Q".to_string(), 0)]);
+    }
 }
````

- [ ] **Step 2: Run them to see them fail**

```bash
export CARGO_TARGET_DIR=X:/claude-onnx-target CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
export COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1
cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
```

Expected: 4 failures, `a_long_node_name_is_cut`, `a_kernel_takes_a_limited_number_of_steps`, `a_model_of_very_many_dispatches_is_unsupported` and `a_tensor_of_very_many_dimensions_is_unsupported`. `the_version_of_a_domain_is_the_first_one_given` passes: it keeps the behaviour while the lookup changes.

- [ ] **Step 3: Add the limits**

````diff
--- a/crates/compushady/README.md
+++ b/crates/compushady/README.md
@@ -2439,6 +2439,7 @@ Constant nodes. The main limits:
   the like), but nothing bounds the total work of one dispatch;
 - the weights that all nodes take together are at most 4 times the floats in the file's constants
   and 4194304 more: only a model that shares one constant among very many nodes needs more;
+- a tensor has at most 32 dimensions, and a model at most 16384 dispatches;
 - where a Resize keeps a size with a scale other than 1, we resample as the ONNX definition says,
   and onnxruntime returns the input.
 
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -681,6 +681,7 @@ impl Values {
     }
 
     fn constant(&mut self, tensor: &proto::TensorProto, name: &str) -> Result<()> {
+        few_dimensions(tensor.dims.len(), || format!("ONNX tensor {name:?}"))?;
         // Known to fit when converted below: reading the data checks the dimensions.
         let data = data_of(tensor, name)?;
         let id = self.id_of(name);
@@ -791,13 +792,28 @@ fn only_floats(value: &proto::ValueInfoProto, what: &str) -> Error {
     ))
 }
 
-/// The name of one part of a Split. A long name is cut: repeated for each of very many outputs
-/// it would fill the memory.
-fn part_name(name: &str, part: usize) -> String {
+/// The most dimensions a tensor may have. Every value of the graph has its shape, so without a
+/// limit a small file of many nodes on one tensor of very many dimensions fills the memory.
+const MOST_DIMENSIONS: usize = 32;
+
+/// Refuses a shape of more than `MOST_DIMENSIONS`; `what` names the tensor.
+pub(crate) fn few_dimensions(rank: usize, what: impl FnOnce() -> String) -> Result<()> {
+    if rank > MOST_DIMENSIONS {
+        return Err(Error::Unsupported(format!(
+            "{}: {rank} dimensions, at most {MOST_DIMENSIONS} are supported",
+            what()
+        )));
+    }
+    Ok(())
+}
+
+/// The name a node goes by after lowering. A long one is cut: repeated for each part of a Split
+/// or a Concat of very many it would fill the memory.
+fn short_name(name: &str) -> String {
     const LONGEST: usize = 200;
     let short: String = name.chars().take(LONGEST).collect();
     let cut = if short.len() < name.len() { "..." } else { "" };
-    format!("{short}{cut} part {part}")
+    format!("{short}{cut}")
 }
 
 /// A file integer that must be a positive count.
@@ -1389,7 +1405,7 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                         continue;
                     }
                     nodes.push(Node {
-                        name: part_name(&node.name, part),
+                        name: format!("{} part {part}", short_name(&node.name)),
                         op: Op::Split {
                             axis,
                             part,
@@ -1409,7 +1425,7 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         // The others (Dropout's mask, MaxPool's indices) are not computed: a node that reads one
         // is refused by the shape pass, as it has no shape.
         nodes.push(Node {
-            name: node.name.to_string(),
+            name: short_name(&node.name),
             op,
             inputs,
             outputs: vec![outputs[0]],
--- a/crates/compushady/src/onnx/mod.rs
+++ b/crates/compushady/src/onnx/mod.rs
@@ -101,6 +101,15 @@
 //!   ConvTranspose, the inner size of a MatMul, the columns of a Gemm. Nothing bounds the total
 //!   work of one dispatch: a large enough model can still make the driver reset the device.
 //!
+//! - A tensor has at most 32 dimensions, and a model at most 16384 dispatches.
+//!
+//! # Files from elsewhere
+//!
+//! A broken or hostile file is an error, and reading it takes memory in proportion to its size (up
+//! to a few hundred times it). What nothing bounds is what a valid model asks of the GPU: a small
+//! file can want buffers up to the device's limits and dispatches of any length. Run models you do
+//! not trust in a process, and on a device, that you can afford to lose.
+//!
 //! The device's own limits, on the size of a buffer and of a dispatch, are checked when the
 //! session is built.
 //!
--- a/crates/compushady/src/onnx/passes/fuse.rs
+++ b/crates/compushady/src/onnx/passes/fuse.rs
@@ -105,10 +105,17 @@ fn walk(nodes: &mut [Option<Node>], links: &mut Links) -> Result<()> {
     Ok(())
 }
 
+/// The most steps one kernel applies to a value: each is a statement of its shader, and drivers
+/// take very long over a shader of thousands.
+const MOST_STEPS: usize = 64;
+
 /// Makes `source` compute what `node` does with its output, if it can.
 fn join(source: &mut Node, node: &Node) -> Result<bool> {
     match (&node.op, &mut source.op) {
         (Op::Unary(steps), Op::Conv { act, .. } | Op::Binary { act, .. } | Op::Unary(act)) => {
+            if act.len() + steps.len() > MOST_STEPS {
+                return Ok(false);
+            }
             act.extend(steps);
             Ok(true)
         }
--- a/crates/compushady/src/onnx/passes/mod.rs
+++ b/crates/compushady/src/onnx/passes/mod.rs
@@ -5,8 +5,12 @@ pub(crate) mod fuse;
 pub(crate) mod resize;
 pub(crate) mod shapes;
 
-use crate::Result;
 use crate::onnx::graph::{Graph, Op, ValueId};
+use crate::{Error, Result};
+
+/// The most dispatches of one model. Each has a pipeline, which takes far more memory than the
+/// few bytes of a file that ask for one.
+const MOST_KERNELS: usize = 1 << 14;
 
 /// Runs the passes. Returns, for every value, the value whose buffer it uses: itself, or the
 /// input of the Identity nodes it comes through (they move no data; after the shape pass, those
@@ -14,6 +18,19 @@ use crate::onnx::graph::{Graph, Op, ValueId};
 pub(crate) fn prepare(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<Vec<ValueId>> {
     shapes::infer(graph, given)?;
     fuse::fuse(graph)?;
+    // As `kernels::emit` makes them.
+    let kernels: usize = (graph.nodes.iter())
+        .map(|node| match node.op {
+            Op::Identity => 0,
+            Op::Concat { .. } => node.inputs.len(),
+            _ => 1,
+        })
+        .sum();
+    if kernels > MOST_KERNELS {
+        return Err(Error::Unsupported(format!(
+            "ONNX model of {kernels} dispatches, at most {MOST_KERNELS} are supported"
+        )));
+    }
     let mut storage: Vec<ValueId> = (0..graph.values.len()).collect();
     for node in &graph.nodes {
         if matches!(node.op, Op::Identity) {
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -6,7 +6,7 @@ use std::collections::{HashMap, HashSet};
 use crate::onnx::Dim;
 use crate::onnx::graph::{
     Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Taps, Unary, Value,
-    ValueId,
+    ValueId, few_dimensions,
 };
 use crate::onnx::passes::{fold, resize};
 use crate::onnx::view::View;
@@ -735,6 +735,7 @@ fn set_inputs(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<()> {
                 shape
             }
         };
+        few_dimensions(shape.len(), || format!("ONNX input {:?}", value.name))?;
         if count(&shape).is_none() {
             return Err(Error::Value(format!(
                 "ONNX input {:?}: {shape:?} is too large",
@@ -1227,6 +1228,7 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
             }
             Outcome::Shape(shape) => (shape, None),
         };
+        few_dimensions(shape.len(), || format!("ONNX node {:?}", node.name))?;
         let count = product(&node, &shape)?;
         if let Op::Sample { rows, columns, .. } = &node.op {
             folded += rows.low.len() + columns.low.len();
--- a/crates/compushady/src/onnx/proto.rs
+++ b/crates/compushady/src/onnx/proto.rs
@@ -1,6 +1,7 @@
 //! The protobuf wire format, and the ONNX messages we read (onnx.proto3 field numbers).
 
 use std::borrow::Cow;
+use std::collections::HashMap;
 
 use crate::{Error, Result};
 
@@ -453,8 +454,8 @@ pub(crate) struct GraphProto<'a> {
 pub(crate) struct ModelProto<'a> {
     /// The version of the default (`""` or `ai.onnx`) operator set.
     pub opset: i64,
-    /// The versions of the other operator domains.
-    domains: Vec<(&'a str, i64)>,
+    /// The versions of the other operator domains, the first one given of each.
+    domains: HashMap<&'a str, i64>,
     pub graph: GraphProto<'a>,
 }
 
@@ -465,10 +466,10 @@ impl ModelProto<'_> {
         if is_default(node.domain) {
             return (node.op_type.to_string(), self.opset);
         }
-        let version = self.domains.iter().find(|(d, _)| *d == node.domain);
+        let version = self.domains.get(node.domain);
         (
             format!("{}.{}", node.domain, node.op_type),
-            version.map_or(0, |(_, version)| *version),
+            version.copied().unwrap_or(0),
         )
     }
 }
@@ -480,7 +481,7 @@ pub(crate) fn is_default(domain: &str) -> bool {
 
 pub(crate) fn parse_model(data: &[u8]) -> Result<ModelProto<'_>> {
     let mut opset = 0;
-    let mut domains = Vec::new();
+    let mut domains = HashMap::new();
     let mut graph = None;
     let mut reader = Reader::new(data);
     while let Some((number, field)) = reader.next()? {
@@ -512,7 +513,7 @@ pub(crate) fn parse_model(data: &[u8]) -> Result<ModelProto<'_>> {
                 if is_default(domain) {
                     opset = version;
                 } else {
-                    domains.push((domain, version));
+                    domains.entry(domain).or_insert(version);
                 }
             }
             _ => {}
````

- [ ] **Step 4: Run the tests again**

The command of Step 2. Expected: all pass. Then the device tests, on WARP:

```bash
cargo test -p compushady --features onnx --test onnx --test onnx_image -- --test-threads=1
for f in graph.rs mod.rs proto.rs passes/mod.rs passes/shapes.rs passes/fuse.rs; do rustfmt --edition 2024 --check < crates/compushady/src/onnx/$f; done
```

Expected: 44 and 12 pass, and rustfmt prints nothing.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady
git commit -m "onnx: limits for files from anywhere"
```

### Task 2: The C API

**Files:**
- Create: `crates/compushady-capi/src/onnx.rs`
- Modify: `crates/compushady-capi/Cargo.toml` (`[features]`), `crates/compushady-capi/src/lib.rs` (the `mod` lines)

**Interfaces:**
- Consumes: the public API of `compushady::onnx`; from the C library's `lib.rs`: `guard`, `obj`, `out`, `put`, `free`, `str_arg`, `bytes_arg`, `array_arg`, `value_error`, `c_string`, `with_list`, `.check()`, `CompushadyDevice(.0)`, `CompushadyResource(.0)`, `CompushadyFence(.0)`.
- Produces, for Task 3: `compushady_onnx_model_{load, free, values, operators}`, `compushady_onnx_session_{create, free, tensors, buffer, kernel_labels, record, run}`, `compushady_onnx_texture_to_tensor_{create, free, set_texture, placement, texture_point, record}`, `compushady_onnx_tensor_to_texture_{create, free, set_texture, record}` and the structs in the file, whose layout the Python module repeats.

- [ ] **Step 1: Write the module, with its tests**

Create `crates/compushady-capi/src/onnx.rs`:

````rust
//! compushady::onnx over the C ABI (feature `onnx`): ONNX models on compute shaders.
//!
//! - Inputs and outputs are named by their kind (`COMPUSHADY_ONNX_INPUT` or `_OUTPUT`) and their
//!   index in the arrays of `compushady_onnx_session_tensors`.
//! - The arrays given out, and the strings in them, belong to the model or the session and live
//!   as long as it does. Resources and fences given out are the caller's to free.
//! - Models and sessions can be used from any thread. The runs of one session share its buffers.

use super::*;
use cs::onnx::{ChannelOrder, Dim, Fit, Model, Options, Session, Tensor, TensorToTexture, TensorToTextureDesc, TextureToTensor, TextureToTensorDesc, ValueInfo, YuvMatrix};

pub const COMPUSHADY_ONNX_INPUT: u32 = 0;
pub const COMPUSHADY_ONNX_OUTPUT: u32 = 1;

/// One dimension of a model's input or output.
#[repr(C)]
pub struct CompushadyOnnxDim {
    /// 0 when the model leaves it open.
    pub size: u64,
    /// An open dimension's name in the file, or `?`; NULL when `size` is given.
    pub name: *const c_char,
}

/// What the file says of an input or an output.
#[repr(C)]
pub struct CompushadyOnnxValueInfo {
    pub name: *const c_char,
    /// ONNX's name of the element type: `float`, `int64`.
    pub element_type: *const c_char,
    pub dims: *const CompushadyOnnxDim,
    pub rank: u32,
    /// 0 when the file gives no shape.
    pub has_shape: u32,
}

#[repr(C)]
pub struct CompushadyOnnxOperator {
    pub name: *const c_char,
    /// The version of its operator set; 0 when the file does not give it.
    pub opset: i64,
    /// How many nodes of the model are this operator.
    pub count: u64,
}

/// The shape of an input whose dimensions the model leaves open.
#[repr(C)]
pub struct CompushadyOnnxShape {
    pub input: *const c_char,
    pub sizes: *const u64,
    pub rank: u32,
}

/// An input or an output of a session.
#[repr(C)]
pub struct CompushadyOnnxTensor {
    pub name: *const c_char,
    pub sizes: *const u64,
    pub rank: u32,
}

pub const COMPUSHADY_ONNX_FIT_STRETCH: u32 = 0;
pub const COMPUSHADY_ONNX_FIT_LETTERBOX: u32 = 1;

pub const COMPUSHADY_ONNX_ORDER_RGB: u32 = 0;
pub const COMPUSHADY_ONNX_ORDER_BGR: u32 = 1;

pub const COMPUSHADY_ONNX_YUV_BT601: u32 = 0;
pub const COMPUSHADY_ONNX_YUV_BT709: u32 = 1;
pub const COMPUSHADY_ONNX_YUV_BT2020: u32 = 2;

/// NULL instead of it: stretched, RGB, `mean` 0 and `std` 1. A zeroed struct is refused, as its
/// `std` is 0.
#[repr(C)]
pub struct CompushadyOnnxTextureToTensorDesc {
    /// `COMPUSHADY_ONNX_FIT_*`.
    pub fit: u32,
    /// Letterbox: the value around the picture, before `mean` and `std`.
    pub pad: f32,
    /// Letterbox: not 0 to have the picture in the middle, 0 at the top left.
    pub centered: u32,
    /// `COMPUSHADY_ONNX_ORDER_*`.
    pub order: u32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    /// NV12 and P010: `COMPUSHADY_ONNX_YUV_*`.
    pub yuv_matrix: u32,
    /// NV12 and P010.
    pub yuv_full_range: u32,
}

/// NULL instead of it: RGB, `scale` 1 and `offset` 0.
#[repr(C)]
pub struct CompushadyOnnxTensorToTextureDesc {
    /// `COMPUSHADY_ONNX_ORDER_*`.
    pub order: u32,
    pub scale: [f32; 4],
    pub offset: [f32; 4],
}

/// Where the picture is in the input, in its pixels.
#[repr(C)]
pub struct CompushadyOnnxPlacement {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The strings and arrays that the structs given out point at.
#[derive(Default)]
struct Kept {
    strings: Vec<CString>,
    dims: Vec<Vec<CompushadyOnnxDim>>,
    sizes: Vec<Vec<u64>>,
}

impl Kept {
    // What a string or an array holds stays in place when the vector it is in grows.
    fn string(&mut self, s: &str) -> *const c_char {
        self.strings.push(c_string(s));
        self.strings[self.strings.len() - 1].as_ptr()
    }

    fn value(&mut self, info: &ValueInfo) -> CompushadyOnnxValueInfo {
        let dims: Vec<CompushadyOnnxDim> = (info.shape.iter().flatten())
            .map(|dim| match dim {
                Dim::Fixed(size) => CompushadyOnnxDim { size: *size as u64, name: ptr::null() },
                Dim::Free(name) => CompushadyOnnxDim { size: 0, name: self.string(name) },
            })
            .collect();
        let value = CompushadyOnnxValueInfo {
            name: self.string(&info.name),
            element_type: self.string(&info.element_type.to_string()),
            dims: dims.as_ptr(),
            rank: dims.len() as u32,
            has_shape: info.shape.is_some() as u32,
        };
        self.dims.push(dims);
        value
    }

    fn tensor(&mut self, (name, tensor): (&str, &Tensor)) -> CompushadyOnnxTensor {
        let sizes: Vec<u64> = tensor.shape().iter().map(|size| *size as u64).collect();
        let value = CompushadyOnnxTensor { name: self.string(name), sizes: sizes.as_ptr(), rank: sizes.len() as u32 };
        self.sizes.push(sizes);
        value
    }
}

/// A parsed file; free it with `compushady_onnx_model_free`.
pub struct CompushadyOnnxModel {
    model: Model,
    /// By kind.
    values: [Vec<CompushadyOnnxValueInfo>; 2],
    operators: Vec<CompushadyOnnxOperator>,
    _kept: Kept,
}

/// A model compiled for a device; free it with `compushady_onnx_session_free`.
pub struct CompushadyOnnxSession {
    session: Session,
    /// By kind.
    tensors: [Vec<CompushadyOnnxTensor>; 2],
    labels: Vec<*const c_char>,
    _kept: Kept,
}

// The pointers in them are to what they own, which nothing changes.
unsafe impl Send for CompushadyOnnxModel {}
unsafe impl Sync for CompushadyOnnxModel {}
unsafe impl Send for CompushadyOnnxSession {}
unsafe impl Sync for CompushadyOnnxSession {}

pub struct CompushadyOnnxTextureToTensor(TextureToTensor);
pub struct CompushadyOnnxTensorToTexture(TensorToTexture);

fn kind_arg(kind: u32) -> Result<usize, i32> {
    match kind {
        COMPUSHADY_ONNX_INPUT | COMPUSHADY_ONNX_OUTPUT => Ok(kind as usize),
        _ => Err(value_error(format!("invalid ONNX tensor kind: {kind}"))),
    }
}

unsafe fn tensor_arg<'a>(session: *const CompushadyOnnxSession, kind: u32, index: u32) -> Result<&'a Tensor, i32> {
    let s = unsafe { obj(session)? };
    let found = match kind_arg(kind)? as u32 {
        COMPUSHADY_ONNX_INPUT => s.session.inputs().nth(index as usize),
        _ => s.session.outputs().nth(index as usize),
    };
    found.map(|(_, tensor)| tensor).ok_or_else(|| value_error(format!("the ONNX session has no tensor {index} of this kind")))
}

fn order_arg(order: u32) -> Result<ChannelOrder, i32> {
    match order {
        COMPUSHADY_ONNX_ORDER_RGB => Ok(ChannelOrder::Rgb),
        COMPUSHADY_ONNX_ORDER_BGR => Ok(ChannelOrder::Bgr),
        _ => Err(value_error(format!("invalid channel order: {order}"))),
    }
}

unsafe fn put_array<T>(array: &[T], items: *mut *const T, count: *mut usize) -> Result<(), i32> {
    unsafe {
        put(items, array.as_ptr())?;
        put(count, array.len())
    }
}

/// Parses the contents of a `.onnx` file, which it copies.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_load(data: *const u8, size: usize, model: *mut *mut CompushadyOnnxModel) -> i32 {
    guard(|| {
        if data.is_null() && size != 0 {
            return Err(value_error("NULL data".into()));
        }
        let m = Model::load(unsafe { bytes_arg(data, size) }).check()?;
        let mut kept = Kept::default();
        let values = [m.inputs(), m.outputs()].map(|values| values.iter().map(|value| kept.value(value)).collect());
        let operators = (m.operators().iter())
            .map(|operator| CompushadyOnnxOperator { name: kept.string(&operator.name), opset: operator.opset, count: operator.count as u64 })
            .collect();
        unsafe { out(model, CompushadyOnnxModel { model: m, values, operators, _kept: kept }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_free(model: *mut CompushadyOnnxModel) {
    unsafe { free(model) }
}

/// The inputs or the outputs of the file, in its order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_values(model: *const CompushadyOnnxModel, kind: u32, values: *mut *const CompushadyOnnxValueInfo, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(model)?.values[kind_arg(kind)?], values, count) })
}

/// The operators the model uses, supported or not, sorted by name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_model_operators(model: *const CompushadyOnnxModel, operators: *mut *const CompushadyOnnxOperator, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(model)?.operators, operators, count) })
}

/// Compiles the model for the device. `shapes` gives the inputs with open dimensions a shape.
/// `COMPUSHADY_ERROR_UNSUPPORTED` for a model with operators, types or sizes that cannot run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_create(
    device: *const CompushadyDevice, model: *const CompushadyOnnxModel, shapes: *const CompushadyOnnxShape, shape_count: u32, session: *mut *mut CompushadyOnnxSession,
) -> i32 {
    guard(|| {
        let (d, m) = unsafe { (obj(device)?, obj(model)?) };
        let mut options = Options::default();
        for shape in unsafe { array_arg(shapes, shape_count, "shapes")? } {
            let sizes = unsafe { array_arg(shape.sizes, shape.rank, "sizes")? };
            let sizes: Result<Vec<usize>, _> = sizes.iter().map(|size| usize::try_from(*size)).collect();
            options = options.shape(unsafe { str_arg(shape.input)? }, sizes.map_err(|_| value_error("a dimension is too large".into()))?);
        }
        let s = Session::new(&d.0, &m.model, options).check()?;
        let mut kept = Kept::default();
        let tensors = [s.inputs().map(|t| kept.tensor(t)).collect(), s.outputs().map(|t| kept.tensor(t)).collect()];
        let labels = s.kernel_labels().into_iter().map(|label| kept.string(label)).collect();
        unsafe { out(session, CompushadyOnnxSession { session: s, tensors, labels, _kept: kept }) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_free(session: *mut CompushadyOnnxSession) {
    unsafe { free(session) }
}

/// The inputs or the outputs, in the model's order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_tensors(session: *const CompushadyOnnxSession, kind: u32, tensors: *mut *const CompushadyOnnxTensor, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(session)?.tensors[kind_arg(kind)?], tensors, count) })
}

/// The buffer of an input or an output: 32-bit floats in ONNX order, default heap, stride 4. Free
/// it as any resource.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_buffer(session: *const CompushadyOnnxSession, kind: u32, index: u32, buffer: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let tensor = unsafe { tensor_arg(session, kind, index)? };
        unsafe { out(buffer, CompushadyResource(tensor.buffer().clone())) }
    })
}

/// One label for each dispatch, in order.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_kernel_labels(session: *const CompushadyOnnxSession, labels: *mut *const *const c_char, count: *mut usize) -> i32 {
    guard(|| unsafe { put_array(&obj(session)?.labels, labels, count) })
}

/// Appends the model's dispatches to the list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_record(session: *const CompushadyOnnxSession, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let s = unsafe { obj(session)? };
        unsafe { with_list(list, |l| s.session.record(l).check()) }
    })
}

/// Runs the model on what the input buffers hold; `fence` receives its completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_session_run(session: *const CompushadyOnnxSession, fence: *mut *mut CompushadyFence) -> i32 {
    guard(|| {
        let f = unsafe { obj(session)? }.session.run().check()?;
        unsafe { out(fence, CompushadyFence(f)) }
    })
}

/// What writes `texture` into an input of the session, of 3 channels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_create(
    texture: *const CompushadyResource, session: *const CompushadyOnnxSession, kind: u32, index: u32, desc: *const CompushadyOnnxTextureToTensorDesc, object: *mut *mut CompushadyOnnxTextureToTensor,
) -> i32 {
    guard(|| {
        let (texture, tensor) = unsafe { (&obj(texture)?.0, tensor_arg(session, kind, index)?) };
        let desc = match unsafe { desc.as_ref() } {
            None => TextureToTensorDesc::default(),
            Some(d) => TextureToTensorDesc {
                fit: match d.fit {
                    COMPUSHADY_ONNX_FIT_STRETCH => Fit::Stretch,
                    COMPUSHADY_ONNX_FIT_LETTERBOX => Fit::Letterbox { pad: d.pad, centered: d.centered != 0 },
                    other => return Err(value_error(format!("invalid fit: {other}"))),
                },
                order: order_arg(d.order)?,
                mean: d.mean,
                std: d.std,
                yuv_matrix: match d.yuv_matrix {
                    COMPUSHADY_ONNX_YUV_BT601 => YuvMatrix::Bt601,
                    COMPUSHADY_ONNX_YUV_BT709 => YuvMatrix::Bt709,
                    COMPUSHADY_ONNX_YUV_BT2020 => YuvMatrix::Bt2020,
                    other => return Err(value_error(format!("invalid YUV matrix: {other}"))),
                },
                yuv_full_range: d.yuv_full_range != 0,
            },
        };
        let t = TextureToTensor::new(texture, tensor, desc).check()?;
        unsafe { out(object, CompushadyOnnxTextureToTensor(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_free(object: *mut CompushadyOnnxTextureToTensor) {
    unsafe { free(object) }
}

/// Reads another texture of the same size and format from now on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_set_texture(object: *const CompushadyOnnxTextureToTensor, texture: *const CompushadyResource) -> i32 {
    guard(|| unsafe { obj(object)?.0.set_texture(&obj(texture)?.0).check() })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_placement(object: *const CompushadyOnnxTextureToTensor, placement: *mut CompushadyOnnxPlacement) -> i32 {
    guard(|| {
        let p = unsafe { obj(object)? }.0.placement();
        unsafe { put(placement, CompushadyOnnxPlacement { x: p.x, y: p.y, width: p.width, height: p.height }) }
    })
}

/// The point of the texture, in its pixels, that is at (`x`, `y`) of the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_texture_point(object: *const CompushadyOnnxTextureToTensor, x: f32, y: f32, texture_x: *mut f32, texture_y: *mut f32) -> i32 {
    guard(|| unsafe {
        let point = obj(object)?.0.texture_point(x, y);
        put(texture_x, point.0)?;
        put(texture_y, point.1)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_texture_to_tensor_record(object: *const CompushadyOnnxTextureToTensor, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let t = unsafe { obj(object)? };
        unsafe { with_list(list, |l| t.0.record(l).check()) }
    })
}

/// What writes an output of the session, of 1, 3 or 4 channels, into `texture`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_create(
    session: *const CompushadyOnnxSession, kind: u32, index: u32, texture: *const CompushadyResource, desc: *const CompushadyOnnxTensorToTextureDesc, object: *mut *mut CompushadyOnnxTensorToTexture,
) -> i32 {
    guard(|| {
        let (tensor, texture) = unsafe { (tensor_arg(session, kind, index)?, &obj(texture)?.0) };
        let desc = match unsafe { desc.as_ref() } {
            None => TensorToTextureDesc::default(),
            Some(d) => TensorToTextureDesc { order: order_arg(d.order)?, scale: d.scale, offset: d.offset },
        };
        let t = TensorToTexture::new(tensor, texture, desc).check()?;
        unsafe { out(object, CompushadyOnnxTensorToTexture(t)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_free(object: *mut CompushadyOnnxTensorToTexture) {
    unsafe { free(object) }
}

/// Writes another texture of the same size and format from now on.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_set_texture(object: *const CompushadyOnnxTensorToTexture, texture: *const CompushadyResource) -> i32 {
    guard(|| unsafe { obj(object)?.0.set_texture(&obj(texture)?.0).check() })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_onnx_tensor_to_texture_record(object: *const CompushadyOnnxTensorToTexture, list: *mut CompushadyCommandList) -> i32 {
    guard(|| {
        let t = unsafe { obj(object)? };
        unsafe { with_list(list, |l| t.0.record(l).check()) }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cs::onnx::testing::ModelBuilder;

    unsafe fn text<'a>(p: *const c_char) -> &'a str {
        unsafe { CStr::from_ptr(p) }.to_str().unwrap()
    }

    #[test]
    fn a_model_is_described_in_arrays_it_owns() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[-1, 3]).input_of("open", 7, None).output("y", &[2, 3]);
        b.node("Relu", &["x"], &["y"], &[]);
        let bytes = b.build();
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(bytes.as_ptr(), bytes.len(), &mut model) }, COMPUSHADY_OK);
        drop(bytes);

        let (mut values, mut count) = (ptr::null(), 0);
        assert_eq!(unsafe { compushady_onnx_model_values(model, COMPUSHADY_ONNX_INPUT, &mut values, &mut count) }, COMPUSHADY_OK);
        let inputs = unsafe { slice::from_raw_parts(values, count) };
        let [x, open] = inputs else { panic!("{count} inputs") };
        assert_eq!(unsafe { (text(x.name), text(x.element_type), x.rank, x.has_shape) }, ("x", "float", 2, 1));
        let dims = unsafe { slice::from_raw_parts(x.dims, 2) };
        assert_eq!((dims[0].size, unsafe { text(dims[0].name) }), (0, "N"));
        assert_eq!((dims[1].size, dims[1].name.is_null()), (3, true));
        assert_eq!(unsafe { (text(open.name), text(open.element_type), open.rank, open.has_shape) }, ("open", "int64", 0, 0));

        let mut operators = ptr::null();
        assert_eq!(unsafe { compushady_onnx_model_operators(model, &mut operators, &mut count) }, COMPUSHADY_OK);
        assert_eq!(count, 1);
        let relu = unsafe { &*operators };
        assert_eq!((unsafe { text(relu.name) }, relu.opset, relu.count), ("Relu", 13, 1));

        assert_eq!(unsafe { compushady_onnx_model_values(model, 2, &mut values, &mut count) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_onnx_model_free(model) };
    }

    #[test]
    fn broken_files_and_null_pointers_are_errors() {
        let mut model = ptr::null_mut();
        assert_eq!(unsafe { compushady_onnx_model_load(b"not a model".as_ptr(), 11, &mut model) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_onnx_model_load(ptr::null(), 11, &mut model) }, COMPUSHADY_ERROR_VALUE);
        assert!(model.is_null());
        assert_eq!(unsafe { compushady_onnx_session_run(ptr::null(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_onnx_model_free(ptr::null_mut()) };
    }
}
````

- [ ] **Step 2: Run its tests to see that it is not built yet**

```bash
cargo test -p compushady-capi --no-default-features --features onnx --lib onnx:: -- --test-threads=1
```

Expected: an error, `the package 'compushady-capi' does not contain this feature: onnx`. Keep the filter `onnx::` in every run: the other tests of this crate open devices.

- [ ] **Step 3: Add the feature**

````diff
--- a/crates/compushady-capi/Cargo.toml
+++ b/crates/compushady-capi/Cargo.toml
@@ -16,12 +16,14 @@ name = "compushady_native"
 crate-type = ["cdylib"]
 
 [features]
-default = ["html"]
+default = ["html", "onnx"]
 # Gamepads on Linux: they need libudev (headers to build, libudev.so.1 to run). Windows and macOS always have them.
 gamepad = ["compushady/utils-gamepad"]
 # HTML pages (compushady::html, compushady_html_* in src/html.rs), in every build of the library:
 # the Python wheels and Android. --no-default-features leaves them out (Blitz is about 18 MB).
 html = ["compushady/html"]
+# ONNX models (compushady::onnx, compushady_onnx_* in src/onnx.rs), in every build too. It adds no dependency.
+onnx = ["compushady/onnx"]
 
 [dependencies]
 compushady = { workspace = true, features = ["vulkan", "d3d12", "metal", "kms", "naga", "dxc", "spirv-cross"] }
--- a/crates/compushady-capi/src/lib.rs
+++ b/crates/compushady-capi/src/lib.rs
@@ -36,6 +36,8 @@ use compushady::{BackendKind, BackendOptions};
 mod dlpack;
 #[cfg(feature = "html")]
 mod html;
+#[cfg(feature = "onnx")]
+mod onnx;
 mod utils;
 #[cfg(any(windows, target_os = "macos", all(target_os = "linux", feature = "gamepad")))]
 mod utils_gamepad;
````

- [ ] **Step 4: Run its tests**

The command of Step 2. Expected: 2 pass. Then `cargo clippy -p compushady-capi --no-default-features --features onnx --all-targets`: nothing about `onnx.rs`.

- [ ] **Step 5: Commit**

```bash
git add crates/compushady-capi
git commit -m "onnx: the C API"
```

### Task 3: The Python module

**Files:**
- Create: `python/compushady/onnx.py`, `test/test_onnx.py`
- Modify: `python/compushady/_native.py` (`_HOLD_GIL`), `test/test_gil.py`

**Interfaces:**
- Consumes: the functions and structs of Task 2; `_native.{_check, _create, _Handle, _sig, _out, Resource, Fence}`; `compushady.{Buffer, CommandList, _numpy, get_current_device}`.
- Produces: `Model(source)` with `inputs`, `outputs`, `operators`; `Session(model, shapes=None, device=None)` with `inputs`, `outputs` (ordered dicts of `Tensor`: `name`, `shape`, `buffer`), `kernel_labels`, `record(command_list)`, `run() -> Fence`, `run_numpy(dict) -> dict`; `TextureToTensor(texture, tensor, fit, pad, centered, order, mean, std, yuv_matrix, yuv_full_range)` with `set_texture`, `placement`, `texture_point`, `record`; `TensorToTexture(tensor, texture, order, scale, offset)` with `set_texture`, `record`.

- [ ] **Step 1: Write the failing tests**

Create `test/test_onnx.py`:

````python
import gc
import os
import struct
import tempfile
import threading
import unittest
import weakref

import compushady
import compushady.config
from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, Compute, Texture2D
from compushady.formats import R8G8B8A8_UNORM, R32G32B32A32_FLOAT
from compushady.shaders import wgsl

try:
    import numpy
except ImportError:
    numpy = None

try:
    from compushady.onnx import Model, Operator, Placement, Session, TensorToTexture, TextureToTensor, ValueInfo
except ImportError:
    Model = None

compushady.config.set_debug(True)


# A writer of small ONNX files: protobuf fields by number, so that the tests need no package.
def varint(value):
    value &= (1 << 64) - 1
    out = bytearray()
    while value >= 0x80:
        out.append(value & 0x7F | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def number(field, value):
    return varint(field << 3) + varint(value)


def data(field, value):
    value = value.encode("utf8") if isinstance(value, str) else value
    return varint(field << 3 | 2) + varint(len(value)) + value


def value_info(name, shape, element_type=1):
    """A str in `shape` is a dimension the model leaves open."""
    dims = b"".join(data(1, data(2, d) if isinstance(d, str) else number(1, d)) for d in shape)
    return data(1, name) + data(2, data(1, number(1, element_type) + data(2, dims)))


def node(op, inputs, outputs, domain="", **ints):
    out = b"".join(data(1, i) for i in inputs) + b"".join(data(2, o) for o in outputs)
    out += data(3, op + "_" + outputs[0]) + data(4, op) + data(7, domain)
    return out + b"".join(data(5, data(1, k) + number(3, v) + number(20, 2)) for k, v in sorted(ints.items()))


def floats(name, shape, values):
    return b"".join(number(1, d) for d in shape) + number(2, 1) + data(8, name) + data(9, struct.pack("<{0}f".format(len(values)), *values))


def onnx_file(nodes, inputs, outputs, constants=(), opset=13):
    graph = b"".join(data(1, n) for n in nodes) + b"".join(data(5, c) for c in constants)
    graph += b"".join(data(11, value_info(*i)) for i in inputs) + b"".join(data(12, value_info(*o)) for o in outputs)
    return number(1, 8) + data(7, graph) + data(8, number(2, opset))


def two_outputs():
    """sum = a + b, twice = 2 * sum; `b` has a free dimension."""
    return onnx_file(
        [node("Add", ["a", "b"], ["sum"]), node("Mul", ["sum", "two"], ["twice"])],
        [("a", (2, 3)), ("b", ("batch", 3))],
        [("sum", (2, 3)), ("twice", (2, 3))],
        [floats("two", (), [2.0])],
    )


def picture_file(op="Relu", shape=(1, 3, 2, 4)):
    return onnx_file([node(op, ["image"], ["out"])], [("image", shape)], [("out", shape)])


def write(buffer, values):
    upload = Buffer(len(values) * 4, HEAP_UPLOAD)
    upload.upload(struct.pack("<{0}f".format(len(values)), *values))
    upload.copy_to(buffer)


def read(buffer):
    readback = Buffer(buffer.size, HEAP_READBACK)
    buffer.copy_to(readback)
    return list(struct.unpack("<{0}f".format(buffer.size // 4), readback.readback()))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class ModelTests(unittest.TestCase):
    def test_description(self):
        model = Model(two_outputs())
        self.assertEqual(model.inputs, [ValueInfo("a", "float", (2, 3)), ValueInfo("b", "float", ("batch", 3))])
        self.assertEqual([o.name for o in model.outputs], ["sum", "twice"])
        self.assertEqual(model.operators, [Operator("Add", 13, 1), Operator("Mul", 13, 1)])

    def test_from_a_path_and_from_any_bytes(self):
        content = two_outputs()
        for source in (bytearray(content), memoryview(content)):
            self.assertEqual(len(Model(source).inputs), 2)
        directory = tempfile.mkdtemp()
        path = os.path.join(directory, "m\u00f6del.onnx")
        try:
            with open(path, "wb") as f:
                f.write(content)
            self.assertEqual(len(Model(path).inputs), 2)
        finally:
            os.remove(path)
            os.rmdir(directory)
        self.assertRaises(OSError, Model, path)

    def test_broken_files(self):
        for source in (b"", b"not a model", two_outputs()[:-20]):
            self.assertRaises(ValueError, Model, source)

    def test_a_model_that_cannot_run_is_described(self):
        content = onnx_file([node("Gelu", ["x"], ["y"], "com.microsoft")], [("x", (1,), 7)], [("y", (1,))])
        model = Model(content)
        self.assertEqual(model.operators, [Operator("com.microsoft.Gelu", 0, 1)])
        self.assertEqual(model.inputs[0].element_type, "int64")
        with self.assertRaises(NotImplementedError) as raised:
            Session(model)
        self.assertIn("com.microsoft.Gelu", str(raised.exception))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class SessionTests(unittest.TestCase):
    A = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    B = [10.0, 20.0, 30.0]

    def session(self):
        return Session(Model(two_outputs()), {"b": (1, 3)})

    def test_run_on_buffers(self):
        session = self.session()
        self.assertEqual(list(session.inputs), ["a", "b"])
        self.assertEqual(session.inputs["b"].shape, (1, 3))
        self.assertEqual((session.inputs["a"].buffer.size, session.inputs["a"].buffer.handle.stride), (24, 4))
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        session.run().wait()
        self.assertEqual(read(session.outputs["sum"].buffer), [11.0, 22.0, 33.0, 14.0, 25.0, 36.0])
        self.assertEqual(read(session.outputs["twice"].buffer), [22.0, 44.0, 66.0, 28.0, 50.0, 72.0])
        self.assertEqual(len(session.kernel_labels), 2)
        self.assertIn("Add_sum", session.kernel_labels[0])

    def test_record_between_copies(self):
        session = self.session()
        uploads = []
        commands = CommandList()
        for name, values in (("a", self.A), ("b", self.B)):
            upload = Buffer(len(values) * 4, HEAP_UPLOAD)
            upload.upload(struct.pack("<{0}f".format(len(values)), *values))
            commands.copy(upload, session.inputs[name].buffer)
            uploads.append(upload)
        session.record(commands)
        readback = Buffer(24, HEAP_READBACK)
        commands.copy(session.outputs["sum"].buffer, readback)
        commands.submit().wait()
        self.assertEqual(struct.unpack("<6f", readback.readback()), (11.0, 22.0, 33.0, 14.0, 25.0, 36.0))
        self.assertRaises(ValueError, session.record, commands)  # already submitted

    def test_an_output_in_a_shader(self):
        session = self.session()
        write(session.inputs["a"].buffer, self.A)
        write(session.inputs["b"].buffer, self.B)
        target = Buffer(24, stride=4)
        source = """
@group(0) @binding(0) var<storage, read> values: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(6) fn main(@builtin(global_invocation_id) id: vec3<u32>) { result[id.x] = values[id.x] + 0.5; }
"""
        after = Compute(wgsl.compile(source), srv=[session.outputs["sum"].buffer], uav=[target])
        commands = CommandList()
        session.record(commands)
        commands.dispatch(after, 1, 1, 1)
        commands.submit().wait()
        self.assertEqual(read(target), [11.5, 22.5, 33.5, 14.5, 25.5, 36.5])

    def test_shapes(self):
        model = Model(two_outputs())
        with self.assertRaises(ValueError) as raised:
            Session(model)
        self.assertIn("batch", str(raised.exception))
        for shapes in ({"b": (1, 4)}, {"b": (0, 3)}, {"b": (-1, 3)}, {"b": (1 << 64, 3)}, {"b": (1, 3), "c": (1,)}, {"b\0": (1, 3)}):
            self.assertRaises(ValueError, Session, model, shapes)

    def test_too_many_dimensions(self):
        content = onnx_file([node("Relu", ["x"], ["y"])], [("x", (1,) * 33)], [("y", (1,))])
        self.assertRaises(NotImplementedError, Session, Model(content))

    def test_a_dropped_session_is_freed_at_once(self):
        session = self.session()
        handle = weakref.ref(session._handle)
        tensor = session.outputs["sum"]
        gc.disable()
        try:
            del session
            self.assertIsNotNone(handle())  # a tensor keeps what it is part of
            del tensor
            self.assertIsNone(handle())
        finally:
            gc.enable()


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
@unittest.skipIf(numpy is None, "numpy is not installed")
class NumpyTests(unittest.TestCase):
    def setUp(self):
        self.session = Session(Model(two_outputs()), {"b": (1, 3)})

    def test_run_numpy(self):
        for start in (0, 100):
            # float64 and not contiguous: converted.
            a = numpy.arange(start, start + 12, dtype="float64").reshape(2, 6)[:, ::2]
            b = numpy.array([[0.5, 1.5, 2.5]], dtype="float16")
            outputs = self.session.run_numpy({"a": a, "b": b})
            self.assertEqual(sorted(outputs), ["sum", "twice"])
            self.assertEqual((outputs["sum"].dtype, outputs["sum"].shape), (numpy.dtype("float32"), (2, 3)))
            numpy.testing.assert_array_equal(outputs["sum"], a + b)
            numpy.testing.assert_array_equal(outputs["twice"], 2 * (a + b))

    def test_wrong_inputs(self):
        a, b = numpy.zeros((2, 3), "float32"), numpy.zeros((1, 3), "float32")
        for inputs in ({"a": a}, {"a": a, "b": b, "c": b}, {"a": a, "b": b[0]}, {"a": a.astype("uint8"), "b": b}):
            self.assertRaises(ValueError, self.session.run_numpy, inputs)

    def test_threads_do_not_mix_their_inputs(self):
        wrong = []

        def work(value):
            a, b = numpy.full((2, 3), value, "float32"), numpy.zeros((1, 3), "float32")
            for _ in range(20):
                if not (self.session.run_numpy({"a": a, "b": b})["sum"] == value).all():
                    wrong.append(value)

        threads = [threading.Thread(target=work, args=(value,)) for value in (1.0, 2.0, 3.0)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(wrong, [])


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
class TextureTests(unittest.TestCase):
    def picture(self, width, height, texel):
        texture = Texture2D(width, height, R8G8B8A8_UNORM)
        upload = Buffer(texture.size, HEAP_UPLOAD)
        upload.upload2d(b"".join(bytes(bytearray(texel(x, y))) for y in range(height) for x in range(width)), texture.row_pitch, width, height, 4)
        upload.copy_to(texture)
        return texture

    def test_a_texture_through_a_model(self):
        texture = self.picture(4, 2, lambda x, y: (x * 51, y * 255, 102, 255))
        session = Session(Model(picture_file()))
        target = Texture2D(4, 2, R32G32B32A32_FLOAT)
        before = TextureToTensor(texture, session.inputs["image"], order="bgr", std=(1 / 255.0,) * 3)
        after = TensorToTexture(session.outputs["out"], target, order="bgr", scale=(1, 1, 1, 1), offset=(0, 0, 5, 0))
        commands = CommandList()
        before.record(commands)
        session.record(commands)
        after.record(commands)
        commands.submit().wait()
        blue, green, red = [102.0] * 8, [0.0] * 4 + [255.0] * 4, [0.0, 51.0, 102.0, 153.0] * 2
        for value, expected in zip(read(session.inputs["image"].buffer), blue + green + red):
            self.assertAlmostEqual(value, expected, delta=0.61)
        readback = Buffer(target.size, HEAP_READBACK)
        target.copy_to(readback)
        texel = struct.unpack("<4f", readback.readback()[16:32])  # (1, 0)
        for value, expected in zip(texel, (56.0, 0.0, 102.0, 1.0)):
            self.assertAlmostEqual(value, expected, delta=0.61)

    def test_letterbox_and_the_next_texture(self):
        red, green = (self.picture(8, 2, lambda x, y, c=c: c) for c in ((255, 0, 0, 255), (0, 255, 0, 255)))
        session = Session(Model(picture_file(shape=(1, 3, 4, 4))))
        helper = TextureToTensor(red, session.inputs["image"], fit="letterbox", pad=0.5, centered=False)
        self.assertEqual(helper.placement, Placement(0, 0, 4, 1))
        self.assertEqual(helper.texture_point(4, 1), (8.0, 2.0))
        for texture, first in ((red, [1.0] * 4), (green, [0.0] * 4)):
            helper.set_texture(texture)
            commands = CommandList()
            helper.record(commands)
            commands.submit().wait()
            self.assertEqual(read(session.inputs["image"].buffer)[:16], first + [0.5] * 12)
        centred = TextureToTensor(red, session.inputs["image"], fit="letterbox")
        self.assertEqual(centred.placement, Placement(0, 1, 4, 1))

    def test_wrong_arguments(self):
        texture = self.picture(4, 2, lambda x, y: (0, 0, 0, 0))
        session = Session(Model(picture_file()))
        image = session.inputs["image"]
        for wrong in ({"fit": "crop"}, {"order": "rbg"}, {"std": (0, 1, 1)}, {"mean": (0, 0)}, {"yuv_matrix": 709}, {"mean": (float("nan"), 0, 0)}):
            self.assertRaises(ValueError, TextureToTensor, texture, image, **wrong)
        self.assertRaises(ValueError, TensorToTexture, session.outputs["out"], texture, scale=(1, 1, 1))
        self.assertRaises((ValueError, NotImplementedError), TextureToTensor, image.buffer, image)
        helper = TextureToTensor(texture, image)
        self.assertRaises(ValueError, helper.set_texture, self.picture(2, 2, lambda x, y: (0, 0, 0, 0)))


@unittest.skipIf(Model is None, "the native library was built without ONNX models")
@unittest.skipIf(numpy is None, "numpy is not installed")
@unittest.skipUnless(os.environ.get("COMPUSHADY_ONNX_MODELS"), "COMPUSHADY_ONNX_MODELS is not set")
class WholeModelTests(unittest.TestCase):
    """The models and the outputs of onnxruntime that scripts/onnx_models.py writes."""

    def test_models(self):
        directory = os.environ["COMPUSHADY_ONNX_MODELS"]
        names = sorted(f[:-5] for f in os.listdir(directory) if f.endswith(".onnx"))
        self.assertTrue(names)
        for name in names:
            path = os.path.join(directory, name)
            with open(path + ".shape") as f:
                shape = tuple(int(d) for d in f.read().split())
            model = Model(path + ".onnx")
            image = model.inputs[0].name
            outputs = Session(model, {image: shape}).run_numpy({image: numpy.fromfile(path + ".input.f32", "<f4").reshape(shape)})
            for index, output in enumerate(outputs.values()):
                expected = numpy.fromfile("{0}.output{1}.f32".format(path, index), "<f4").reshape(output.shape)
                worst = (abs(output - expected) / numpy.maximum(abs(expected), 1)).max()
                self.assertLess(worst, 1e-2, "{0}, output {1}".format(name, index))


if __name__ == "__main__":
    unittest.main()
````

````diff
--- a/test/test_gil.py
+++ b/test/test_gil.py
@@ -23,6 +23,10 @@ try:
     import compushady.html  # noqa: F401
 except ImportError:
     pass
+try:
+    import compushady.onnx  # noqa: F401
+except ImportError:
+    pass
 import compushady.utils  # noqa: F401
 
 
@@ -92,7 +96,7 @@ class GilTest(unittest.TestCase):
 
     def test_every_listed_name_is_a_function(self):
         for short in _native._HOLD_GIL | _native._RELEASE_GIL:
-            if short.startswith(("html_", "utils_")):
+            if short.startswith(("html_", "onnx_", "utils_")):
                 continue  # not in every build
             self.assertIsNotNone(declared(short), short)
 
@@ -143,6 +147,11 @@ class GilTest(unittest.TestCase):
             "html_draw",
             "html_render_to",
             "html_set_inner_html",
+            "onnx_model_load",
+            "onnx_session_create",
+            "onnx_session_free",
+            "onnx_texture_to_tensor_create",
+            "onnx_tensor_to_texture_create",
             "utils_mp4_write_frame",
             "utils_mp4_finish",
             "utils_load_image",
@@ -153,6 +162,12 @@ class GilTest(unittest.TestCase):
             if declared(short) is not None:
                 self.assertFalse(holds_gil(declared(short)), short)
 
+    def test_onnx_records_hold(self):
+        if declared("onnx_session_run") is None:
+            self.skipTest("a library without ONNX models")
+        for short in ("onnx_session_run", "onnx_session_record", "onnx_texture_to_tensor_record", "onnx_texture_to_tensor_set_texture"):
+            self.assertTrue(holds_gil(declared(short)), short)
+
     def test_html_edits_hold(self):
         if declared("html_set_text") is None:
             self.skipTest("a library without HTML pages")
````

- [ ] **Step 2: Run them to see that nothing is there**

```bash
cargo build -p compushady-capi --no-default-features --features onnx
export COMPUSHADY_NATIVE_LIB=X:/claude-onnx-target/debug/compushady_native.dll PYTHONPATH=$(cygpath -m $PWD/python)
cd test && python -m unittest test_onnx test_gil; cd ..
```

Expected: OK, with every test of `test_onnx` skipped ("built without ONNX models"), as the module does not exist.

- [ ] **Step 3: Write the module**

Create `python/compushady/onnx.py`:

````python
"""ONNX vision models on the GPU, on compute shaders: ``Model`` and ``Session``.

Part of compushady's native library (the ``onnx`` feature of ``compushady-capi``, on by default).
The operators it runs are listed in the documentation of the Rust module ``compushady::onnx``.
Shapes are fixed when a session is made, and tensors are 32-bit floats.

    model = Model("yolo11n.onnx")
    session = Session(model)  # shapes={"images": (1, 3, 640, 640)} when the file leaves them open
    outputs = session.run_numpy({"images": array})
    boxes = outputs["output0"]

Or with everything on the GPU, a texture in and the output's buffer to the next pass:

    before = TextureToTensor(camera, session.inputs["images"], fit="letterbox", pad=114 / 255)
    commands = CommandList()
    before.record(commands)
    session.record(commands)
    commands.submit().wait()
    session.outputs["output0"].buffer  # a Buffer of floats
"""
import collections
import ctypes
import os
import threading

from compushady import HEAP_READBACK, HEAP_UPLOAD, Buffer, CommandList, _numpy, get_current_device
from compushady._native import Fence, Resource, _check, _create, _cstr, _Handle, _lib, _out, _sig, _u32, _u64, _usize, _vp

if not hasattr(_lib, "compushady_onnx_model_load"):
    raise ImportError("this compushady library was built without ONNX models (the onnx feature of compushady-capi)")

__all__ = ["Model", "Session", "Tensor", "TextureToTensor", "TensorToTexture", "ValueInfo", "Operator", "Placement"]

_INPUT, _OUTPUT = 0, 1
_FITS = {"stretch": 0, "letterbox": 1}
_ORDERS = {"rgb": 0, "bgr": 1}
_YUV_MATRICES = {"bt601": 0, "bt709": 1, "bt2020": 2}

_f32 = ctypes.c_float


class _Dim(ctypes.Structure):
    _fields_ = [("size", _u64), ("name", _cstr)]


class _ValueInfo(ctypes.Structure):
    _fields_ = [("name", _cstr), ("element_type", _cstr), ("dims", ctypes.POINTER(_Dim)), ("rank", _u32), ("has_shape", _u32)]


class _Operator(ctypes.Structure):
    _fields_ = [("name", _cstr), ("opset", ctypes.c_int64), ("count", _u64)]


class _Shape(ctypes.Structure):
    _fields_ = [("input", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32)]


class _Tensor(ctypes.Structure):
    _fields_ = [("name", _cstr), ("sizes", ctypes.POINTER(_u64)), ("rank", _u32)]


class _TextureToTensorDesc(ctypes.Structure):
    _fields_ = [
        ("fit", _u32),
        ("pad", _f32),
        ("centered", _u32),
        ("order", _u32),
        ("mean", _f32 * 3),
        ("std", _f32 * 3),
        ("yuv_matrix", _u32),
        ("yuv_full_range", _u32),
    ]


class _TensorToTextureDesc(ctypes.Structure):
    _fields_ = [("order", _u32), ("scale", _f32 * 4), ("offset", _f32 * 4)]


class _Placement(ctypes.Structure):
    _fields_ = [("x", _u32), ("y", _u32), ("width", _u32), ("height", _u32)]


_pusize = ctypes.POINTER(_usize)
_pf32 = ctypes.POINTER(_f32)

_sig("compushady_onnx_model_load", [_cstr, _usize, _out])
_sig("compushady_onnx_model_free", [_vp], None)
_sig("compushady_onnx_model_values", [_vp, _u32, ctypes.POINTER(ctypes.POINTER(_ValueInfo)), _pusize])
_sig("compushady_onnx_model_operators", [_vp, ctypes.POINTER(ctypes.POINTER(_Operator)), _pusize])
_sig("compushady_onnx_session_create", [_vp, _vp, ctypes.POINTER(_Shape), _u32, _out])
_sig("compushady_onnx_session_free", [_vp], None)
_sig("compushady_onnx_session_tensors", [_vp, _u32, ctypes.POINTER(ctypes.POINTER(_Tensor)), _pusize])
_sig("compushady_onnx_session_buffer", [_vp, _u32, _u32, _out])
_sig("compushady_onnx_session_kernel_labels", [_vp, ctypes.POINTER(ctypes.POINTER(_cstr)), _pusize])
_sig("compushady_onnx_session_record", [_vp, _vp])
_sig("compushady_onnx_session_run", [_vp, _out])
_sig("compushady_onnx_texture_to_tensor_create", [_vp, _vp, _u32, _u32, ctypes.POINTER(_TextureToTensorDesc), _out])
_sig("compushady_onnx_texture_to_tensor_free", [_vp], None)
_sig("compushady_onnx_texture_to_tensor_set_texture", [_vp, _vp])
_sig("compushady_onnx_texture_to_tensor_placement", [_vp, ctypes.POINTER(_Placement)])
_sig("compushady_onnx_texture_to_tensor_texture_point", [_vp, _f32, _f32, _pf32, _pf32])
_sig("compushady_onnx_texture_to_tensor_record", [_vp, _vp])
_sig("compushady_onnx_tensor_to_texture_create", [_vp, _u32, _u32, _vp, ctypes.POINTER(_TensorToTextureDesc), _out])
_sig("compushady_onnx_tensor_to_texture_free", [_vp], None)
_sig("compushady_onnx_tensor_to_texture_set_texture", [_vp, _vp])
_sig("compushady_onnx_tensor_to_texture_record", [_vp, _vp])

ValueInfo = collections.namedtuple("ValueInfo", "name element_type shape")
ValueInfo.__doc__ = """What the file says of an input or an output. ``element_type`` is ONNX's name of it
("float", "int64"). ``shape`` is a tuple of ints, with a str (its name in the file, or "?") for a
dimension the model leaves open, or None when the file gives no shape."""
Operator = collections.namedtuple("Operator", "name opset count")
Operator.__doc__ = """An operator a model uses: its name, the version of its operator set (0 when the file
does not give it) and how many nodes are this operator."""
Placement = collections.namedtuple("Placement", "x y width height")
Placement.__doc__ = "Where the picture is in the input, in the input's pixels."


def _array(call, item, *args):
    """The array a call gives as a pointer and a count. It lives as long as the object asked."""
    items, count = ctypes.POINTER(item)(), _usize()
    _check(call(*(args + (ctypes.byref(items), ctypes.byref(count)))))
    return [items[i] for i in range(count.value)]


def _text(data):
    return data.decode("utf8", "replace")


def _choice(choices, value, what):
    try:
        return choices[value]
    except (KeyError, TypeError):
        raise ValueError("{0} is one of {1}, not {2!r}".format(what, ", ".join(sorted(choices)), value)) from None


def _floats(values, count, what):
    values = tuple(values)
    if len(values) != count:
        raise ValueError("{0} has {1} values, not {2}".format(what, count, len(values)))
    return (_f32 * count)(*values)


class Model(_Handle):
    """A parsed ``.onnx`` file: ``source`` is its path, or its contents as bytes. It belongs to
    no device. A model that ``Session`` refuses can still be described."""

    _free = _lib.compushady_onnx_model_free

    def __init__(self, source):
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        else:
            with open(os.fspath(source), "rb") as f:
                data = f.read()
        _Handle.__init__(self, _create(_lib.compushady_onnx_model_load, data, len(data)))

    def _values(self, kind):
        values = []
        for info in _array(_lib.compushady_onnx_model_values, _ValueInfo, self, kind):
            dims = [info.dims[i] for i in range(info.rank)]
            shape = tuple(int(d.size) if d.name is None else _text(d.name) for d in dims)
            values.append(ValueInfo(_text(info.name), _text(info.element_type), shape if info.has_shape else None))
        return values

    @property
    def inputs(self):
        """A list of ``ValueInfo``, in the file's order: what the caller fills, not the weights."""
        return self._values(_INPUT)

    @property
    def outputs(self):
        """A list of ``ValueInfo``, in the file's order."""
        return self._values(_OUTPUT)

    @property
    def operators(self):
        """A list of ``Operator``, sorted by name, whether they are supported or not."""
        return [Operator(_text(o.name), int(o.opset), int(o.count)) for o in _array(_lib.compushady_onnx_model_operators, _Operator, self)]


class Tensor(object):
    """An input or an output of a ``Session``: ``buffer`` (a ``Buffer`` of 32-bit floats in ONNX
    order, in the default heap) and ``shape`` (a tuple of ints). An output that only reshapes an
    input, or another output, has the same memory as it."""

    def __init__(self, session, kind, index, name, shape):
        self.name = name
        self.shape = shape
        # What the helpers below pass to the library. Not the session itself: a session and its
        # tensors that held each other would keep their memory until the garbage collector ran.
        self._at = (session._handle, kind, index)
        buffer = Buffer.__new__(Buffer)
        buffer.device = session.device
        buffer.heap = None
        buffer.shared = False
        buffer.handle = Resource(_create(_lib.compushady_onnx_session_buffer, session._handle, kind, index))
        self.buffer = buffer

    def __repr__(self):
        return "<Tensor {0!r} {1}>".format(self.name, self.shape)


class _SessionHandle(_Handle):
    _free = _lib.compushady_onnx_session_free


class Session(object):
    """``model`` compiled for ``device`` (None: the current one). ``shapes`` gives the inputs whose
    dimensions the model leaves open a shape: ``{"images": (1, 3, 640, 640)}``.

    ``inputs`` and ``outputs`` are ordered dicts of ``Tensor`` by name. Raises
    NotImplementedError for a model that cannot run, naming every operator that is missing, and
    ValueError for a broken file or a wrong shape."""

    def __init__(self, model, shapes=None, device=None):
        self.device = device if device else get_current_device()
        shapes = dict(shapes or {})
        native = (_Shape * len(shapes))()
        for item, (name, sizes) in zip(native, shapes.items()):
            sizes = [int(size) for size in sizes]
            if any(size < 0 or size >> 64 for size in sizes):
                raise ValueError("the shape of {0!r} is {1}".format(name, sizes))
            data = name.encode("utf8")
            if b"\0" in data:
                raise ValueError("ONNX model has no input {0!r}".format(name))
            item.input, item.sizes, item.rank = data, (_u64 * len(sizes))(*sizes), len(sizes)
        self._handle = _SessionHandle(_create(_lib.compushady_onnx_session_create, self.device, model, native, len(shapes)))
        self.inputs = self._tensors(_INPUT)
        self.outputs = self._tensors(_OUTPUT)
        self._lock = threading.Lock()
        self._staging = None

    def _tensors(self, kind):
        tensors = collections.OrderedDict()
        for index, info in enumerate(_array(_lib.compushady_onnx_session_tensors, _Tensor, self._handle, kind)):
            name = _text(info.name)
            tensors[name] = Tensor(self, kind, index, name, tuple(int(info.sizes[i]) for i in range(info.rank)))
        return tensors

    @property
    def kernel_labels(self):
        """One label for each dispatch, in order: the operator and the node's name."""
        return [_text(label) for label in _array(_lib.compushady_onnx_session_kernel_labels, _cstr, self._handle)]

    def record(self, command_list):
        """Append the model's dispatches to ``command_list``, between the caller's own passes."""
        _check(_lib.compushady_onnx_session_record(self._handle, command_list.handle))

    def run(self):
        """Run the model on what the input buffers hold. Returns a ``Fence`` (``wait()``,
        ``done``, ``await``): the outputs are complete when it is."""
        return Fence(_create(_lib.compushady_onnx_session_run, self._handle))

    def run_numpy(self, inputs):
        """Run the model on numpy arrays, one for each input by name, and return a dict of new
        float32 arrays. Every input must be there, in its exact shape, of floats of any size:
        integers are refused, as a model wants its pixels scaled first. It copies through an
        upload and a readback buffer for each tensor, made at the first call and kept."""
        numpy = _numpy()
        if set(inputs) != set(self.inputs):
            raise ValueError("the inputs are {0}, not {1}".format(sorted(self.inputs), sorted(inputs)))
        arrays = []
        for name, tensor in self.inputs.items():
            array = numpy.asarray(inputs[name])
            if array.dtype.kind != "f":
                raise ValueError("the input {0!r} takes floats, not {1}".format(name, array.dtype))
            if array.shape != tensor.shape:
                raise ValueError("the input {0!r} is {1}, not {2}".format(name, tensor.shape, array.shape))
            arrays.append(numpy.ascontiguousarray(array, dtype=numpy.float32))
        with self._lock:
            if self._staging is None:
                self._staging = [
                    [(tensor, Buffer(tensor.buffer.size, heap_type, device=self.device)) for tensor in tensors.values()]
                    for heap_type, tensors in ((HEAP_UPLOAD, self.inputs), (HEAP_READBACK, self.outputs))
                ]
            uploads, readbacks = self._staging
            commands = CommandList(device=self.device)
            for (tensor, staging), array in zip(uploads, arrays):
                staging.upload(array)
                commands.copy(staging, tensor.buffer)
            self.record(commands)
            for tensor, staging in readbacks:
                commands.copy(tensor.buffer, staging)
            commands.submit().wait()
            return {tensor.name: staging.readback_numpy("float32", tensor.shape) for tensor, staging in readbacks}


class TextureToTensor(_Handle):
    """Writes ``texture`` into ``tensor``, an input ``[1, 3, H, W]`` or ``[3, H, W]`` of a session:
    resized, normalised, channels in ``order`` ("rgb" or "bgr"). It reads the formats of colours
    and the NV12 and P010 pictures of a video decoder.

    ``fit`` is "stretch", or "letterbox": as large as the proportions allow, the rest filled with
    ``pad`` (a value as the texture gives it: YOLO models take 114 / 255), in the middle when
    ``centered`` and at the top left otherwise. The input gets ``(value - mean) / std`` with the
    values of the texture, 0 to 1 for the UNORM formats: a model that wants 0 to 255 has a ``std``
    of 1 / 255. ``yuv_matrix`` ("bt601", "bt709", "bt2020") and ``yuv_full_range`` are for NV12
    and P010."""

    _free = _lib.compushady_onnx_texture_to_tensor_free

    def __init__(
        self,
        texture,
        tensor,
        fit="stretch",
        pad=0.0,
        centered=True,
        order="rgb",
        mean=(0.0, 0.0, 0.0),
        std=(1.0, 1.0, 1.0),
        yuv_matrix="bt709",
        yuv_full_range=False,
    ):
        desc = _TextureToTensorDesc(
            _choice(_FITS, fit, "fit"),
            pad,
            1 if centered else 0,
            _choice(_ORDERS, order, "order"),
            _floats(mean, 3, "mean"),
            _floats(std, 3, "std"),
            _choice(_YUV_MATRICES, yuv_matrix, "yuv_matrix"),
            1 if yuv_full_range else 0,
        )
        session, kind, index = tensor._at
        create = _lib.compushady_onnx_texture_to_tensor_create
        _Handle.__init__(self, _create(create, texture.handle, session, kind, index, ctypes.byref(desc)))

    def set_texture(self, texture):
        """Read another texture of the same size and format from now on (a video's next frame)."""
        _check(_lib.compushady_onnx_texture_to_tensor_set_texture(self, texture.handle))

    @property
    def placement(self):
        """The ``Placement`` of the picture in the input: all of it unless letterboxed."""
        p = _Placement()
        _check(_lib.compushady_onnx_texture_to_tensor_placement(self, ctypes.byref(p)))
        return Placement(p.x, p.y, p.width, p.height)

    def texture_point(self, x, y):
        """The point of the texture, in its pixels, that is at (``x``, ``y``) of the input: puts a
        detector's boxes back on the picture."""
        tx, ty = _f32(), _f32()
        _check(_lib.compushady_onnx_texture_to_tensor_texture_point(self, x, y, ctypes.byref(tx), ctypes.byref(ty)))
        return tx.value, ty.value

    def record(self, command_list):
        """Append the pass to ``command_list``, before ``Session.record``."""
        _check(_lib.compushady_onnx_texture_to_tensor_record(self, command_list.handle))


class TensorToTexture(_Handle):
    """Writes ``tensor``, an output ``[1, C, H, W]`` or ``[C, H, W]`` of 1, 3 or 4 channels, into
    ``texture``, of the same size: ``value * scale + offset``, both in the order of the tensor's
    channels, which is ``order`` ("rgb" or "bgr")."""

    _free = _lib.compushady_onnx_tensor_to_texture_free

    def __init__(self, tensor, texture, order="rgb", scale=(1.0, 1.0, 1.0, 1.0), offset=(0.0, 0.0, 0.0, 0.0)):
        desc = _TensorToTextureDesc(_choice(_ORDERS, order, "order"), _floats(scale, 4, "scale"), _floats(offset, 4, "offset"))
        session, kind, index = tensor._at
        create = _lib.compushady_onnx_tensor_to_texture_create
        _Handle.__init__(self, _create(create, session, kind, index, texture.handle, ctypes.byref(desc)))

    def set_texture(self, texture):
        """Write another texture of the same size and format from now on."""
        _check(_lib.compushady_onnx_tensor_to_texture_set_texture(self, texture.handle))

    def record(self, command_list):
        """Append the pass to ``command_list``, after ``Session.record``."""
        _check(_lib.compushady_onnx_tensor_to_texture_record(self, command_list.handle))
````

````diff
--- a/python/compushady/_native.py
+++ b/python/compushady/_native.py
@@ -658,6 +658,20 @@ _HOLD_GIL = frozenset(
         "html_text_input",
         "html_poll_events",
         "html_events_free",
+        # ONNX: descriptions, recording and submits of a session (loading and compiling release it)
+        "onnx_model_values",
+        "onnx_model_operators",
+        "onnx_session_tensors",
+        "onnx_session_buffer",
+        "onnx_session_kernel_labels",
+        "onnx_session_record",
+        "onnx_session_run",
+        "onnx_texture_to_tensor_set_texture",
+        "onnx_texture_to_tensor_placement",
+        "onnx_texture_to_tensor_texture_point",
+        "onnx_texture_to_tensor_record",
+        "onnx_tensor_to_texture_set_texture",
+        "onnx_tensor_to_texture_record",
         # utils: lookups in memory
         "utils_key_name",
         "utils_mp4_frames",
````

- [ ] **Step 4: Run the tests, on the newest and the oldest Python**

```bash
cd test
python -m unittest test_onnx test_gil
/c/Users/rober/AppData/Local/Programs/Python/Python36/python -m unittest test_onnx test_gil
cd ..
```

Expected: 28 tests, OK in both. Skipped: 2 with Python 3.14 (no `COMPUSHADY_ONNX_MODELS`, no HTML in this build) and 5 with 3.6, which has no numpy. If the library is not found, or the device is not "Microsoft Basic Render Driver", stop: the environment of Task 1 is not set.

- [ ] **Step 5: Commit**

```bash
git add python/compushady/onnx.py python/compushady/_native.py test/test_onnx.py test/test_gil.py
git commit -m "onnx: the Python module"
```

### Task 4: Docs, the release check, and every machine

**Files:**
- Modify: `README.md`, `Build.md`, `scripts/release.py`, `scripts/release_smoke.py`, `docs/superpowers/specs/2026-12-22-onnx-design.md`

**Interfaces:**
- Consumes: the module of Task 3.
- Produces: `release_smoke.run_onnx() -> "ONNX OK"`, run on every wheel.

- [ ] **Step 1: The docs and the check**

````diff
--- a/Build.md
+++ b/Build.md
@@ -35,8 +35,8 @@ Note: you will get errors about llvm-strip and clang-strip (they need to be exec
 ## Releasing (local machines, no CI)
 
 `scripts/release.py` builds the wheels from a git commit on four machines and smoke tests them, one
-wheel per machine. The native library has HTML pages (the `html` feature of `compushady-capi`,
-on by default), so every build host needs Rust 1.96:
+wheel per machine. The native library has HTML pages and ONNX models (the `html` and `onnx` features of
+`compushady-capi`, on by default); the first needs Rust 1.96 on every build host:
 
 * Windows: this machine (`py -3.6` builds, so old-Python builds keep working)
 * Linux x86_64: over ssh, native library built in the manylinux Docker image, checked with
--- a/README.md
+++ b/README.md
@@ -61,6 +61,8 @@ Consider sponsoring the project by becoming a patron: https://www.patreon.com/rd
   buffers are arrays with no copy.
 * **HTML and CSS pages** drawn into textures by the GPU, for HUDs and panels
   ([compushady.html](#compushadyhtml)).
+* **ONNX vision models** (classification, detection, segmentation) on compute shaders, from textures
+  or numpy arrays ([compushady.onnx](#compushadyonnx)).
 * **GPU memory sharing:** shared buffers and textures export their memory as an OS handle, for
   another device or API; [CUDA frameworks](#sharing-gpu-memory-cuda-and-other-devices)
   (CuPy, PyTorch, Numba) see a shared buffer as a CUDA array, with no copy and no CUDA toolkit,
@@ -2534,7 +2536,52 @@ while running:
   [html.rs](https://github.com/rdeioris/compushady/blob/main/crates/compushady-capi/src/html.rs).
 
 In a source checkout, `cargo build --release -p compushady-capi` (Rust 1.96) builds the library with
-it; `--no-default-features` builds it without (about 18 MB smaller).
+it; `--no-default-features` builds it without (about 18 MB smaller), and without `compushady.onnx`.
+
+### compushady.onnx
+
+ONNX vision models (classification, detection, segmentation) on the GPU, through compute shaders: no
+vendor library, and the tensors are ordinary buffers of your device.
+
+```python
+import numpy
+from compushady.onnx import Model, Session
+
+model = Model("yolo11n.onnx")       # a path, or the file's bytes
+print(model.inputs)                 # [ValueInfo(name='images', element_type='float', shape=(1, 3, 640, 640))]
+session = Session(model)            # shapes={"images": (1, 3, 640, 640)} when the file leaves them open
+
+outputs = session.run_numpy({"images": numpy.zeros((1, 3, 640, 640), "float32")})
+boxes = outputs["output0"]          # a new float32 array
+```
+
+With no copy through the CPU, a texture in and the output's buffer to your next pass:
+
+```python
+from compushady import CommandList
+from compushady.onnx import TextureToTensor
+
+# resized with its proportions, the rest grey, as YOLO models want
+before = TextureToTensor(camera, session.inputs["images"], fit="letterbox", pad=114 / 255)
+commands = CommandList()
+before.record(commands)
+session.record(commands)
+commands.submit().wait()
+session.outputs["output0"].buffer   # a Buffer of 32-bit floats, .shape is its shape
+x, y = before.texture_point(320, 200)   # a point of the input in the pixels of the camera's picture
+```
+
+* `session.run()` runs the model on what the input buffers hold and returns a `Fence`.
+* `Session` raises NotImplementedError for a model it cannot run, with the list of the operators that
+  are missing. Batches of more than one image, half floats and integer (quantized) models are not
+  supported: the docs of the Rust module `compushady::onnx` (Cargo feature `onnx`) list the operators
+  and the limits.
+* `TextureToTensor` also takes the NV12 and P010 textures of the video decoder, `mean`, `std` and
+  `order="bgr"`; `TensorToTexture` writes an output of 1, 3 or 4 channels into a texture.
+* A broken file is a ValueError. A valid file you do not trust can still ask for very large buffers and
+  for GPU work long enough to lose the device.
+* From C: `compushady_onnx_*` in
+  [onnx.rs](https://github.com/rdeioris/compushady/blob/main/crates/compushady-capi/src/onnx.rs).
 
 ## Rust
 
--- a/docs/superpowers/specs/2026-12-22-onnx-design.md
+++ b/docs/superpowers/specs/2026-12-22-onnx-design.md
@@ -1,6 +1,6 @@
 # compushady::onnx — design
 
-Date: 2026-12-22. Status: approved design; steps 1, 2 and 3 of the build order are implemented, the
+Date: 2026-12-22. Status: approved design; steps 1 to 4 of the build order are implemented, the
 other steps are not.
 
 ## Goal
--- a/scripts/release.py
+++ b/scripts/release.py
@@ -12,8 +12,8 @@ Wheels are built from a git commit (not the working tree):
     python scripts/release.py publish --pypi testpypi|pypi
     python scripts/release.py publish --crate [--dry-run]
 
-Every wheel's native library has HTML pages (compushady.html: the html feature of
-compushady-capi, on by default), so every build host needs Rust 1.96.
+Every wheel's native library has HTML pages (compushady.html) and ONNX models (compushady.onnx): the
+html and onnx features of compushady-capi, on by default. HTML needs Rust 1.96 on every build host.
 
 Wheels land in dist/release/<version>/. The hosts come from scripts/release.local.json
 (gitignored; see DEFAULT_CONFIG for the keys). Publishing uses your own credentials:
--- a/scripts/release_smoke.py
+++ b/scripts/release_smoke.py
@@ -39,7 +39,8 @@ def run_backend():
     if values != expected:
         sys.exit("wrong results: {0}".format(values))
     html = run_html()
-    print("  {0}: {1} OK, {2}".format(compushady.get_backend().name, device.name, html))
+    onnx = run_onnx()
+    print("  {0}: {1} OK, {2}, {3}".format(compushady.get_backend().name, device.name, html, onnx))
 
 
 def run_html():
@@ -62,6 +63,33 @@ def run_html():
     return "HTML OK"
 
 
+# y = Relu(x), of 4 floats, as an ONNX file.
+RELU = (
+    b"\x08\x08\x3a\x30"  # IR version 8; the graph, of 48 bytes
+    b"\x0a\x0c\x0a\x01x\x12\x01y\x22\x04Relu"
+    b"\x5a\x0f\x0a\x01x\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x04"
+    b"\x62\x0f\x0a\x01y\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x04"
+    b"\x42\x02\x10\x0d"  # operator set 13
+)
+
+
+def run_onnx():
+    """A model of one operator; an ImportError here is a failure."""
+    from compushady import Buffer, HEAP_READBACK, HEAP_UPLOAD
+    from compushady.onnx import Model, Session
+
+    session = Session(Model(RELU))
+    upload, readback = Buffer(16, HEAP_UPLOAD), Buffer(16, HEAP_READBACK)
+    upload.upload(struct.pack("4f", -1, 2, -3, 4))
+    upload.copy_to(session.inputs["x"].buffer)
+    session.run().wait()
+    session.outputs["y"].buffer.copy_to(readback)
+    values = struct.unpack("4f", readback.readback())
+    if values != (0, 2, 0, 4):
+        sys.exit("wrong ONNX results: {0}".format(values))
+    return "ONNX OK"
+
+
 def installed_version():
     try:
         from importlib.metadata import version  # 3.8+
````

- [ ] **Step 2: Run the check on WARP**

```bash
python -c "import sys; sys.path.insert(0, 'scripts'); import release_smoke; print(release_smoke.run_onnx())"
```

Expected: `ONNX OK`.

- [ ] **Step 3: Commit**

```bash
git add README.md Build.md scripts docs
git commit -m "onnx: the Python module in the docs and the release check"
```

- [ ] **Step 4: The real GPUs**

Send the tree to both machines, through a file (one stream split in two breaks on the slower side):

```bash
git archive -o X:/onnx-step4.tar HEAD
ssh roberto@192.168.173.111 'mkdir -p /var/tmp/roberto-compushady-onnx/step4 && tar -x -m -C /var/tmp/roberto-compushady-onnx/step4' < X:/onnx-step4.tar
ssh roberta@192.168.173.5 'mkdir -p compushady-work/onnx/step4 && tar -x -m -C compushady-work/onnx/step4' < X:/onnx-step4.tar
```

On the Linux box (this builds the default features, HTML included):

```bash
ssh roberto@192.168.173.111 'bash -s' <<'EOF'
R=/var/tmp/roberto-compushady-onnx; cd $R/step4 && . ~/.cargo/env
export CARGO_TARGET_DIR=$R/target TMPDIR=$R/target/tmp COMPUSHADY_ONNX_MODELS=$R/models COMPUSHADY_ONNX_CASES=$R/cases COMPUSHADY_TEST_BACKEND=vulkan COMPUSHADY_BACKEND=vulkan
cargo build --release -p compushady-capi || exit 1
export COMPUSHADY_NATIVE_LIB=$R/target/release/libcompushady_native.so PYTHONPATH=$R/step4/python
export COMPUSHADY_DXC_PATH=$(find $R/target/release -name libdxcompiler.so | head -1)
for icd in radeon nvidia; do
  export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/${icd}_icd.json
  flock -w 700 ~/refcheck/.measure.lock cargo test --release -p compushady --features onnx --test onnx --test onnx_image --test onnx_models --test onnx_conformance -- --test-threads=1
  (cd test && flock -w 700 ~/refcheck/.measure.lock $R/venv/bin/python -m unittest test_onnx test_gil)
  $R/venv/bin/python -c "import sys; sys.path.insert(0, 'scripts'); import release_smoke as r, compushady; print(compushady.get_current_device().name, r.run_onnx(), r.run_html())"
done
EOF
```

Expected on each card: 44, 1, 12 and 6 Rust tests pass; 28 Python tests, OK, none skipped; `ONNX OK HTML OK`.

On the Mac:

```bash
ssh roberta@192.168.173.5 'bash -s' <<'EOF'
R=~/compushady-work/onnx; cd $R/step4 && . ~/.cargo/env
export CARGO_TARGET_DIR=$R/target COMPUSHADY_ONNX_MODELS=$R/models COMPUSHADY_ONNX_CASES=$R/onnx-cases
cargo build --release -p compushady-capi --no-default-features --features onnx || exit 1
export COMPUSHADY_NATIVE_LIB=$R/target/release/libcompushady_native.dylib PYTHONPATH=$R/step4/python
export COMPUSHADY_DXC_PATH=$(find $R/target/release -name libdxcompiler.dylib | head -1)
cargo test --release -p compushady --features onnx --test onnx --test onnx_image --test onnx_models --test onnx_conformance -- --test-threads=1
(cd test && python3 -m unittest test_onnx test_gil)
python3 -c "import sys; sys.path.insert(0, 'scripts'); import release_smoke as r, compushady; print(compushady.get_current_device().name, r.run_onnx())"
EOF
```

Expected: the same counts, one Python test skipped (no HTML in this build).

- [ ] **Step 5: The browser build still compiles**

```bash
cargo check -p compushady --lib --no-default-features --features webgpu,onnx --target wasm32-unknown-unknown
```

Expected: `Finished`, no errors.
