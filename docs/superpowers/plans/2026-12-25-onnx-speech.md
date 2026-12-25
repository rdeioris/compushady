# compushady::onnx step 7 (audio and attention networks) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An audio model of the user's own runs unmodified, with the values onnxruntime gives, in 3 to 6 ms.

**Architecture:** The 12 operators and 2 forms it lacks (and Min, beside Max) go through the passes there are: elementwise ones become steps or `Arithmetic`, reductions share ReduceMean's kernel, a 1D convolution is a 2D one with a row, a Gather of a computed tensor is a view, and an If is replaced by one of its branches in the shape pass. Only Pad needs a new kernel.

**Tech Stack:** Rust 2024, WGSL through naga, compushady core; Python with onnx and onnxruntime for reference values.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md` ("Operators", "Errors", "Tests"; this plan adds step 7 to its "Build order")

## Global Constraints

- `passes` and `kernels` stay pure functions over the graph, tested without a device. No change to the public API in Rust, C, Python or JavaScript.
- An attribute, a form or an opset we do not handle is an error, not a guess: `Error::Unsupported` for what ONNX allows and we do not do, `Error::Value` for a wrong model. Both name the node.
- A model file is not trusted: no panic, no unbounded recursion, no allocation without a bound. What is computed on the CPU counts towards `MOST_FOLDED`, what one thread walks towards `MOST_WALKED`.
- One set of kernels for every backend: no kernel asks which GPU it runs on. Floats go into a shader only through `literal`, and only finite ones.
- No new dependencies. Models are never committed. The test model is the user's own: it is not published, and nothing about it goes into the repository.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Here, native tests run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a test filter or a `--test` name, and browser tests only with `--adapter swiftshader`. `CARGO_TARGET_DIR=X:/claude-onnx-target`.
- GPU runs go to `roberto@192.168.173.111` under `flock -E 75 -w 1800 ~/refcheck/.measure.lock`, in `/var/tmp/roberto-compushady-onnx` (`$R` below; its `/home` is full). If the lock is busy, wait; never stop the other job. Exit code 75 means the lock was not free and nothing ran: that is not a pass.
- The Mac is `roberta@192.168.173.5`, `~/compushady-work/onnx` (`. ~/.cargo/env` first; it has no `timeout`).
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`. `cargo fmt`, and `rustfmt` on `tests/*.rs` without that option, rewrite files that are not ours.
- To run the code of two source folders with one target folder, `touch` the sources of the one to build: cargo tells them apart by date only and otherwise runs the other's code.

## What a draft of this plan showed

The diffs below are a draft that was built and run, one commit after the other: each task passes the module's tests on WARP by itself.

The unmodified model against onnxruntime 1.24.1 on the CPU; median `run` of 50, then of three launches on the Linux cards and two on the Mac:

| | Largest difference, first output | second output | Median |
|---|---|---|---|
| RX 6650 XT | 5.7e-7 | 4.3e-8 | 5.65 ms (best 4.3) |
| GTX 1070 Ti | 3.0e-7 | 4.3e-8 | 3.12 ms |
| M2 Pro, Metal | 6.0e-7 | 0 | 3.3 ms |
| WARP | 5.4e-7 | 3.5e-8 | not timed |

onnxruntime took 17.3 ms on the CPU of the Windows PC, another machine.

- All 56 device tests, the six older models and the ONNX project's cases (358, of which 264 passed and 94 refused as listed; 314 and 221 before) pass on the three GPUs, Metal and Vulkan on the Mac; the cases also pass on WARP and in Chrome on SwiftShader.
- The older models run as before. With `main` and the draft in turns, five launches each, the middle of the five medians: ResNet-50 4.69 and 4.74 ms on the RX 6650 XT, 13.04 and 13.02 on the GTX 1070 Ti; YOLO11n 4.64 and 4.54, 10.81 and 10.80; MobileNetV2 1.23 and 1.23 on the RX 6650 XT.

Not covered by the draft: C and Python (nothing of theirs changes), Firefox, Safari, D3D12 on a real GPU, Intel and mobile GPUs, and recorded input instead of a synthetic one.

## Decisions to know about

- Max and Min take at most two inputs. Three or more need values between them; no model here has them.
- The conditions of Where and If, and both sides of an Equal, must be constants (shapes are). Exported models often have them so, once the shapes are known.
- An If may hold only supported operators in both branches, although one is dropped: the message about unsupported operators comes before any shape is known.
- The feature keeps saying "vision models" in the READMEs. One audio model does not make it an audio runtime.
- Left for later: integer inputs, Einsum, and int8 models.

## Files

| File | Change |
|---|---|
| `crates/compushady/src/onnx/proto.rs` | graphs as attributes, one level deep |
| `crates/compushady/src/onnx/graph.rs` | the new operators, lowered; branches of an If |
| `crates/compushady/src/onnx/passes/shapes.rs` | their shapes; Pad, Gather, reductions and If resolved |
| `crates/compushady/src/onnx/passes/fold.rs` | Equal, Where, EyeLike and the new functions on the CPU |
| `crates/compushady/src/onnx/kernels/mod.rs`, `map.rs`, `reduce.rs`, `conv.rs` | new steps, `select`, reductions, planes of one row |
| `crates/compushady/src/onnx/kernels/pad.rs` | new: the Pad kernel |
| `crates/compushady/src/onnx/testing.rs` | a graph as an attribute |
| `crates/compushady/tests/onnx.rs` | seven tests on the device |
| `crates/compushady/tests/onnx_models.rs`, `scripts/onnx_models.py` | models of one's own |
| `crates/compushady/tests/onnx_refused.txt`, `scripts/onnx_conformance.py` | the ONNX project's cases |
| `crates/compushady/src/onnx/mod.rs`, `crates/compushady/README.md`, the spec | operators and limits |

To apply a diff, save it to a file outside the repository and run `git apply <file>`. `--include=<path>`, as often as needed, applies only those files.

---

### Task 1: Functions of one value, Max and Min

Log, Erf, Softplus and Reciprocal become steps of a `Unary`; Max and Min become `Arithmetic`, and next to a constant scalar a `Clamp`.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/map.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/fold.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Unary`, `Arithmetic`, `Activation { min, max }` in `graph.rs`; `steps` and `literal` in `kernels/mod.rs`.
- Produces: `Unary::{Log, Erf, Softplus}`, `Arithmetic::{Max, Min}`. Reciprocal is `Unary::Scalar { op: Div, value: 1.0, reversed: true }`.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository and apply only its device tests: `git apply --include=crates/compushady/tests/onnx.rs FILE`.

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: `erf_log_reciprocal_and_softplus` and `the_larger_and_the_smaller_of_two` fail with `Unsupported`, naming the operators.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 9a41e92..117080b 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -44,6 +44,8 @@ pub(crate) enum Arithmetic {
     Mul,
     Div,
     Pow,
+    Max,
+    Min,
 }
 
 /// One step on the value `v` a kernel is about to write.
@@ -69,7 +71,12 @@ pub(crate) enum Unary {
     Sqrt,
     Square,
     Exp,
-    /// `v op value`, or `value op v` when `reversed`. The value is finite, the operator not Pow.
+    Log,
+    Erf,
+    /// `log(exp(v) + 1)`
+    Softplus,
+    /// `v op value`, or `value op v` when `reversed`. The value is finite, the operator not Pow,
+    /// Max or Min.
     Scalar {
         op: Arithmetic,
         value: f32,
@@ -306,6 +313,12 @@ const SUPPORTED: &[&str] = &[
     "Tanh",
     "Sqrt",
     "Exp",
+    "Log",
+    "Erf",
+    "Reciprocal",
+    "Softplus",
+    "Max",
+    "Min",
     "Concat",
     "Softmax",
     "MatMul",
@@ -398,7 +411,7 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Resize" => 4,
         "BatchNormalization" => 5,
         "Constant" => 0,
-        "Concat" => usize::MAX,
+        "Concat" | "Max" | "Min" => usize::MAX,
         _ => 1,
     };
     if node.inputs.len() > most {
@@ -1141,6 +1154,26 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                 let act = Vec::new();
                 (Op::Binary { op, act }, all.clone())
             }
+            "Max" | "Min" => {
+                // One input is its own maximum; more than two would need a value between them.
+                if all.len() > 2 {
+                    return Err(Error::Unsupported(format!(
+                        "ONNX node {:?}: {} of {} inputs (at most 2)",
+                        node.name,
+                        node.op_type,
+                        all.len()
+                    )));
+                }
+                let op = match node.op_type {
+                    "Max" => Arithmetic::Max,
+                    _ => Arithmetic::Min,
+                };
+                let act = Vec::new();
+                match all.len() {
+                    2 => (Op::Binary { op, act }, all.clone()),
+                    _ => (Op::Identity, first()?),
+                }
+            }
             "Sigmoid" => (Op::Unary(vec![Unary::Sigmoid]), first()?),
             "HardSigmoid" => {
                 let (alpha, beta) = (finite("alpha", 0.2)?, finite("beta", 0.5)?);
@@ -1163,6 +1196,17 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
             "Tanh" => (Op::Unary(vec![Unary::Tanh]), first()?),
             "Sqrt" => (Op::Unary(vec![Unary::Sqrt]), first()?),
             "Exp" => (Op::Unary(vec![Unary::Exp]), first()?),
+            "Log" => (Op::Unary(vec![Unary::Log]), first()?),
+            "Erf" => (Op::Unary(vec![Unary::Erf]), first()?),
+            "Softplus" => (Op::Unary(vec![Unary::Softplus]), first()?),
+            "Reciprocal" => {
+                let step = Unary::Scalar {
+                    op: Arithmetic::Div,
+                    value: 1.0,
+                    reversed: true,
+                };
+                (Op::Unary(vec![step]), first()?)
+            }
             "Relu" => {
                 let relu = Activation {
                     min: Some(0.0),
@@ -1931,14 +1975,14 @@ mod tests {
     fn every_unsupported_operator_is_listed() {
         let mut b = ModelBuilder::new(12);
         b.input("x", &[1, 4]).output("y", &[1, 4]);
-        b.node("Erf", &["x"], &["a"], &[])
-            .node("Erf", &["a"], &["b"], &[])
+        b.node("Cosh", &["x"], &["a"], &[])
+            .node("Cosh", &["a"], &["b"], &[])
             .node("Einsum", &["b"], &["y"], &[]);
         let Err(Error::Unsupported(message)) = lowered(&b) else {
             panic!()
         };
         assert!(
-            message.contains("Erf (opset 12; nodes Erf_a, Erf_b)")
+            message.contains("Cosh (opset 12; nodes Cosh_a, Cosh_b)")
                 && message.contains("Einsum (opset 12; nodes Einsum_y)"),
             "{message}"
         );
@@ -2550,6 +2594,21 @@ mod tests {
         }
     }
 
+    #[test]
+    fn a_maximum_takes_one_input_or_two() {
+        for op in ["Max", "Min"] {
+            let one = with_inputs(13, op, 1, &[]).unwrap();
+            assert!(matches!(one.nodes[0].op, Op::Identity));
+            let two = with_inputs(13, op, 2, &[]).unwrap();
+            assert!(matches!(two.nodes[0].op, Op::Binary { .. }));
+            unsupported_error(
+                with_inputs(13, op, 3, &[]),
+                &[&format!("{op}_y"), "3 inputs"],
+            );
+            value_error(with_inputs(13, op, 0, &[]), &["no input"]);
+        }
+    }
+
     #[test]
     fn a_conv_takes_three_inputs_and_no_output_padding() {
         let of = |inputs: &[&str], attrs: &[Attr]| {
@@ -2949,6 +3008,8 @@ mod tests {
             let result = with_inputs(19, op, 6, &[Attr::Int("axis", 0)]);
             match *op {
                 "Concat" => assert!(result.is_ok()),
+                // Their number has no limit, but we take two.
+                "Max" | "Min" => unsupported_error(result, &["6 inputs"]),
                 _ => value_error(result, &[&format!("{op}_y"), "inputs"]),
             }
         }
@@ -3001,7 +3062,7 @@ mod tests {
         assert_eq!(of("Relu", &["x"], &["y"]).unwrap().nodes[0].name, "Relu:y");
         value_error(of("Relu", &["x", "x"], &["y"]), &["\"Relu:y\""]);
         value_error(of("Constant", &[], &["y"]), &["\"Constant:y\""]);
-        unsupported_error(of("Erf", &["x"], &["y"]), &["nodes Erf:y"]);
+        unsupported_error(of("Cosh", &["x"], &["y"]), &["nodes Cosh:y"]);
         // The first that is not omitted.
         let graph = of("Split", &["x"], &["", "y"]).unwrap();
         assert_eq!(graph.nodes[0].name, "Split:y part 1");
diff --git a/crates/compushady/src/onnx/kernels/map.rs b/crates/compushady/src/onnx/kernels/map.rs
index 7fa4d19..d63c81b 100644
--- a/crates/compushady/src/onnx/kernels/map.rs
+++ b/crates/compushady/src/onnx/kernels/map.rs
@@ -144,6 +144,8 @@ pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
         Arithmetic::Mul => ("Mul", "", "a * b"),
         Arithmetic::Div => ("Div", "", "a / b"),
         Arithmetic::Pow => ("Pow", POWER, "power(a, b)"),
+        Arithmetic::Max => ("Max", "", "max(a, b)"),
+        Arithmetic::Min => ("Min", "", "min(a, b)"),
     };
     map(Map {
         label: format!("{name} ({})", node.name),
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 1640094..3c0a0d2 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -93,6 +93,38 @@ pub(crate) fn literal(ty: &str, value: f32) -> String {
     format!("{ty}({:?})", f64::from(value))
 }
 
+/// Erf up to 1 is `v` times the first polynomial of `v * v`; from there on it is 1 minus the exp
+/// of the second one of `|v|`, which is cut at 4, where the result is 1. Least squares at the
+/// Chebyshev points; in f32 the largest difference is 2.3e-7. Lowest power first.
+const ERF_NEAR: [f32; 6] = [
+    std::f32::consts::FRAC_2_SQRT_PI,
+    -0.376_123_5,
+    0.112_803_645,
+    -0.026_716_385,
+    0.004_923_277_5,
+    -0.000_565_410_6,
+];
+const ERF_FAR: [f32; 8] = [
+    -0.000_756_968_6,
+    -1.125_925_9,
+    -0.639_093_34,
+    -0.103_318_98,
+    0.022_621_986,
+    -0.003_436_867_6,
+    0.000_317_572_03,
+    -0.000_013_309_391,
+];
+
+/// Erf as the kernels compute it.
+pub(crate) fn erf(v: f32) -> f32 {
+    let polynomial = |terms: &[f32], x: f32| terms.iter().rev().fold(0.0, |sum, c| sum * x + c);
+    if v.abs() < 1.0 {
+        v * polynomial(&ERF_NEAR, v * v)
+    } else {
+        v.signum() * (1.0 - polynomial(&ERF_FAR, v.abs().min(4.0)).exp())
+    }
+}
+
 /// Statements applying `act` to `variable`, of WGSL type `ty` (one f32 or a vector of them).
 pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
     let v = variable;
@@ -139,6 +171,37 @@ pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
             Unary::Sqrt => set(format!("sqrt({v})")),
             Unary::Square => set(format!("{v} * {v}")),
             Unary::Exp => set(format!("exp({v})")),
+            Unary::Log => set(format!("log({v})")),
+            // exp of v alone overflows above 88. 1 + e drops digits of a small e, all of them past
+            // -17: from 4 away from 0, the first terms of the series of log(1 + e).
+            Unary::Softplus => {
+                let series = format!(
+                    "e * ({} - e * ({} - e * ({} - e * {})))",
+                    l(1.0),
+                    l(0.5),
+                    l(1.0 / 3.0),
+                    l(0.25)
+                );
+                out += &format!(
+                    "    {{ let e = exp(-abs({v})); {v} = max({v}, {}) + select(log({} + e), {series}, abs({v}) > {}); }}\n",
+                    l(0.0),
+                    l(1.0),
+                    l(4.0)
+                );
+            }
+            Unary::Erf => {
+                let polynomial = |terms: &[f32], x: &str| {
+                    let mut terms = terms.iter().rev();
+                    let last = terms.next().map_or(String::new(), |c| l(*c));
+                    terms.fold(last, |sum, c| format!("({sum} * {x} + {})", l(*c)))
+                };
+                let near = polynomial(&ERF_NEAR, &format!("({v} * {v})"));
+                let far = polynomial(&ERF_FAR, &format!("min(abs({v}), {})", l(4.0)));
+                set(format!(
+                    "select(sign({v}) * ({one} - exp({far})), {v} * {near}, abs({v}) < {one})",
+                    one = l(1.0)
+                ));
+            }
             Unary::Scalar {
                 op,
                 value,
@@ -149,7 +212,9 @@ pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
                     Arithmetic::Sub => "-",
                     Arithmetic::Mul => "*",
                     Arithmetic::Div => "/",
-                    Arithmetic::Pow => unreachable!("the shape pass keeps Pow a Binary"),
+                    Arithmetic::Pow | Arithmetic::Max | Arithmetic::Min => {
+                        unreachable!("the shape pass makes no such step")
+                    }
                 };
                 set(if reversed {
                     format!("{} {sign} {v}", l(value))
@@ -1011,6 +1076,9 @@ pub(crate) mod tests {
             Unary::Sqrt,
             Unary::Square,
             Unary::Exp,
+            Unary::Log,
+            Unary::Erf,
+            Unary::Softplus,
             Unary::Scalar {
                 op: Arithmetic::Sub,
                 value: 1.5,
diff --git a/crates/compushady/src/onnx/passes/fold.rs b/crates/compushady/src/onnx/passes/fold.rs
index 23f24c3..57ac282 100644
--- a/crates/compushady/src/onnx/passes/fold.rs
+++ b/crates/compushady/src/onnx/passes/fold.rs
@@ -5,6 +5,7 @@
 
 use crate::onnx::ElementType;
 use crate::onnx::graph::{Activation, Arithmetic, Data, Node, Op, Unary};
+use crate::onnx::kernels::erf;
 use crate::onnx::proto;
 use crate::onnx::view::View;
 use crate::{Error, Result};
@@ -91,6 +92,9 @@ fn step(v: f32, step: &Unary) -> f32 {
         Unary::Sqrt => v.sqrt(),
         Unary::Square => v * v,
         Unary::Exp => v.exp(),
+        Unary::Log => v.ln(),
+        Unary::Erf => erf(v),
+        Unary::Softplus => v.max(0.0) + (-v.abs()).exp().ln_1p(),
         Unary::Scalar {
             op,
             value,
@@ -111,6 +115,8 @@ fn float(op: Arithmetic, a: f32, b: f32) -> f32 {
         Arithmetic::Mul => a * b,
         Arithmetic::Div => a / b,
         Arithmetic::Pow => a.powf(b),
+        Arithmetic::Max => a.max(b),
+        Arithmetic::Min => a.min(b),
     }
 }
 
@@ -121,6 +127,8 @@ fn integer(node: &Node, op: Arithmetic, a: i64, b: i64) -> Result<i64> {
         Arithmetic::Mul => a.checked_mul(b),
         Arithmetic::Div => a.checked_div(b),
         Arithmetic::Pow => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
+        Arithmetic::Max => Some(a.max(b)),
+        Arithmetic::Min => Some(a.min(b)),
     };
     result.ok_or_else(|| invalid(node, format!("{op:?} of the integers {a} and {b}")))
 }
@@ -410,6 +418,41 @@ mod tests {
         b.floats(name, &[], &[value]);
     }
 
+    #[test]
+    fn the_functions_of_one_value() {
+        let g = model(|b| {
+            b.floats("c", &[4], &[-2.0, 0.5, 1.0, 100.0]);
+            b.floats("d", &[], &[0.75]).ints("i", &[2], &[-3, 4]);
+            b.ints("j", &[], &[1]);
+            b.node("Erf", &["c"], &["erf"], &[])
+                .node("Softplus", &["c"], &["plus"], &[])
+                .node("Reciprocal", &["c"], &["one over"], &[])
+                .node("Exp", &["d"], &["e"], &[])
+                .node("Log", &["e"], &["log"], &[])
+                .node("Max", &["c", "d"], &["max"], &[])
+                .node("Min", &["i", "j"], &["min"], &[]);
+        })
+        .unwrap();
+        let near = |name: &str, expected: &[f32]| {
+            let (_, Data::F32(found)) = folded(&g, name) else {
+                panic!()
+            };
+            assert_eq!(found.len(), expected.len());
+            for (a, e) in found.iter().zip(expected) {
+                assert!(
+                    (a - e).abs() <= 3e-7 * e.abs().max(1.0),
+                    "{name}: {a}, not {e}"
+                );
+            }
+        };
+        near("erf", &[-0.995_322_3, 0.520_499_9, 0.842_700_8, 1.0]);
+        near("plus", &[0.126_928, 0.974_077, 1.313_261_7, 100.0]);
+        near("one over", &[-0.5, 2.0, 1.0, 0.01]);
+        near("log", &[0.75]);
+        near("max", &[0.75, 0.75, 1.0, 100.0]);
+        assert_eq!(folded(&g, "min").1, &Data::I64(vec![-3, 1]));
+    }
+
     #[test]
     fn an_anchor_grid() {
         let mut b = ModelBuilder::new(13);
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index cad4464..987d498 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -5,8 +5,8 @@ use std::collections::{HashMap, HashSet};
 
 use crate::onnx::Dim;
 use crate::onnx::graph::{
-    Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Taps, Unary, Value,
-    ValueId, few_dimensions,
+    Activation, Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Taps, Unary,
+    Value, ValueId, few_dimensions,
 };
 use crate::onnx::passes::{fold, resize};
 use crate::onnx::view::View;
@@ -612,6 +612,14 @@ fn with_scalar(graph: &Graph, node: &Node, op: Arithmetic, shape: &[usize]) -> O
         Arithmetic::Pow if value == 2.0 => vec![Unary::Square],
         Arithmetic::Pow if value == 0.5 => vec![Unary::Sqrt],
         Arithmetic::Pow => return None,
+        Arithmetic::Max => vec![Unary::Clamp(Activation {
+            min: Some(value),
+            max: None,
+        })],
+        Arithmetic::Min => vec![Unary::Clamp(Activation {
+            min: None,
+            max: Some(value),
+        })],
         _ => vec![Unary::Scalar {
             op,
             value,
@@ -1371,7 +1379,8 @@ mod tests {
         let g = graph(&b, &[("x", &[1, 4, 2])]).unwrap();
         assert_eq!(shape_of(&g, "y"), vec![1, 4, 2]);
         value_error(graph(&b, &[]), "\"x\"");
-        let how = "give its shape (`Options::shape`, `shapes=` in Python, `{ shapes }` in JavaScript)";
+        let how =
+            "give its shape (`Options::shape`, `shapes=` in Python, `{ shapes }` in JavaScript)";
         value_error(graph(&b, &[]), how);
         value_error(graph(&b, &[("x", &[1, 0])]), "\"x\"");
         // A shape of no dimensions is a scalar, whose rank is known.
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 187f2ab..939e19a 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -656,6 +656,81 @@ fn roots_exponentials_and_the_powers_that_are_steps() {
     check("Pow", Some(1.0), |v| v);
 }
 
+#[test]
+fn erf_log_reciprocal_and_softplus() {
+    // Erf changes its polynomial at 1 and is 1 from 4 on. Values from Python's math.erf.
+    let x = [-30.0, -1.5, -1.0, -0.3, -0.001, 0.0, 0.9999, 2.5, 5.0];
+    let erf = [
+        -1.0,
+        -0.966_105_1,
+        -0.842_700_8,
+        -0.328_626_76,
+        -0.001_128_378_8,
+        0.0,
+        0.842_659_3,
+        0.999_593,
+        1.0,
+    ];
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[9]).output("y", &[9]);
+    b.node("Erf", &["x"], &["y"], &[]);
+    run(&b, Options::default, &x, "y", |actual, _| {
+        for (a, e) in actual.iter().zip(&erf) {
+            assert!((a - e).abs() <= 1e-6, "{a} instead of {e}");
+        }
+    });
+    let ops: [(&str, &[f32], Unary); 3] = [
+        ("Log", &[1e-10, 0.5, 1.0, 3.0, 1e6], f32::ln),
+        ("Reciprocal", &[-4.0, 0.5, 1e4], |v| 1.0 / v),
+        ("Softplus", &[-100.0, -2.0, 0.0, 3.0, 1000.0], |v| {
+            v.max(0.0) + (-v.abs()).exp().ln_1p()
+        }),
+    ];
+    // Far below 0 the values are small, and their digits count: Tanh(Softplus(x)) reads them.
+    let far = [-3.9f32, -4.1, -10.0, -20.0, -50.0];
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[5]).output("y", &[5]);
+    b.node("Softplus", &["x"], &["y"], &[]);
+    run(&b, Options::default, &far, "y", |actual, _| {
+        for (a, v) in actual.iter().zip(&far) {
+            let e = v.exp().ln_1p();
+            assert!((a - e).abs() <= 2e-5 * e, "{a} instead of {e} at {v}");
+        }
+    });
+    for (op, x, f) in ops {
+        let mut b = ModelBuilder::new(13);
+        let size = [x.len() as i64];
+        b.input("x", &size).output("y", &size);
+        b.node(op, &["x"], &["y"], &[]);
+        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
+        run(&b, Options::default, x, "y", |actual, _| {
+            close(actual, &expected)
+        });
+    }
+}
+
+#[test]
+fn the_larger_and_the_smaller_of_two() {
+    let x = ramp(6, 0.1);
+    let row = [x[0], x[1], x[2]];
+    for (op, f) in [("Max", f32::max as fn(f32, f32) -> f32), ("Min", f32::min)] {
+        // Both computed and broadcast, and a constant that becomes a bound.
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[2, 3])
+            .output("y", &[2, 3])
+            .output("z", &[2, 3]);
+        b.ints("from", &[1], &[0]).ints("to", &[1], &[1]);
+        b.floats("half", &[], &[0.5]);
+        b.node("Slice", &["x", "from", "to"], &["row"], &[]);
+        b.node(op, &["row", "x"], &["y"], &[]);
+        b.node(op, &["half", "x"], &["z"], &[]);
+        let y: Vec<f32> = (0..6).map(|i| f(row[i % 3], x[i])).collect();
+        let z: Vec<f32> = x.iter().map(|v| f(*v, 0.5)).collect();
+        run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
+        run(&b, Options::default, &x, "z", |actual, _| close(actual, &z));
+    }
+}
+
 #[test]
 fn activations_far_from_zero() {
     let x = [-1000.0, -20.0, -5.0, -0.4, 0.0, 0.6, 5.0, 90.0, 1000.0];
````

Two things are easy to get wrong. WGSL has no erf: the polynomials are a fit of this plan, off by at most 2.3e-7. And `log(1 + e)` loses the digits of a small `e`: without the series, `test_mish_expanded` fails on Metal.

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 238 and 51 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: Log, Erf, Reciprocal, Softplus, Max and Min"
```

---

### Task 2: Where, Equal and EyeLike

Attention masks. The comparison and the condition are computed when the session is built; only the choice runs on the GPU.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/map.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/fold.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `fold::evaluate`, `fold::cast`, `Outcome::Constant`, `bounded`.
- Produces: `Op::Where`, `Op::Equal`, `Op::EyeLike { offset: i64, to: Option<i32> }`; `float_operand` (was `float_exponent`), which gives a constant condition to the node again as floats, once.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository and apply only its device tests: `git apply --include=crates/compushady/tests/onnx.rs FILE`.

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: `attention_hides_what_a_mask_says` fails with `Unsupported`.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 117080b..1898785 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -157,6 +157,10 @@ pub(crate) enum Op {
         act: Vec<Unary>,
     },
     Unary(Vec<Unary>),
+    /// Input 1 where the condition, input 0, is not 0, and input 2 elsewhere; all three broadcast.
+    Where,
+    /// Only of constants: its output is one of booleans.
+    Equal,
     Concat {
         axis: i64,
     },
@@ -231,6 +235,12 @@ pub(crate) enum Op {
     ConstantOfShape {
         value: Data,
     },
+    /// Ones where the column is the row plus `offset`, in the shape of the input. The type is
+    /// `to`, an ONNX element type, or the input's.
+    EyeLike {
+        offset: i64,
+        to: Option<i32>,
+    },
     /// The axes are an attribute, or input 1 when `None`.
     Squeeze {
         axes: Option<Vec<i64>>,
@@ -319,6 +329,8 @@ const SUPPORTED: &[&str] = &[
     "Softplus",
     "Max",
     "Min",
+    "Where",
+    "Equal",
     "Concat",
     "Softmax",
     "MatMul",
@@ -339,6 +351,7 @@ const SUPPORTED: &[&str] = &[
     "Cast",
     "Range",
     "ConstantOfShape",
+    "EyeLike",
     "Resize",
     "Constant",
 ];
@@ -402,8 +415,8 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Slice" => 5,
         "Split" | "Squeeze" | "Unsqueeze" if opset < 13 => 1,
         "Split" | "Squeeze" | "Unsqueeze" | "Expand" | "Gather" => 2,
-        "Conv" | "ConvTranspose" | "Range" => 3,
-        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "MatMul" | "Reshape" => 2,
+        "Conv" | "ConvTranspose" | "Range" | "Where" => 3,
+        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Equal" | "MatMul" | "Reshape" => 2,
         "ReduceMean" if opset >= 18 => 2,
         "Gemm" => 3,
         "Clip" if opset >= 11 => 3,
@@ -1174,6 +1187,8 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                     _ => (Op::Identity, first()?),
                 }
             }
+            "Where" => (Op::Where, all.clone()),
+            "Equal" => (Op::Equal, all.clone()),
             "Sigmoid" => (Op::Unary(vec![Unary::Sigmoid]), first()?),
             "HardSigmoid" => {
                 let (alpha, beta) = (finite("alpha", 0.2)?, finite("beta", 0.5)?);
@@ -1392,6 +1407,16 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                 (Op::Cast { to }, first()?)
             }
             "Range" => (Op::Range, all.clone()),
+            "EyeLike" => {
+                let to = match attrs.find("dtype", AttributeType::Int)?.map(|a| a.i) {
+                    Some(to) => Some(
+                        i32::try_from(to).map_err(|_| invalid(node, format!("dtype is {to}")))?,
+                    ),
+                    None => None,
+                };
+                let offset = attrs.int("k", 0)?;
+                (Op::EyeLike { offset, to }, first()?)
+            }
             "Resize" => {
                 first()?;
                 (resize(node, &attrs, opset)?, all.clone())
@@ -2576,6 +2601,9 @@ mod tests {
             (18, "ReduceMean", 2),
             (13, "Transpose", 1),
             (13, "Range", 3),
+            (16, "Where", 3),
+            (13, "Equal", 2),
+            (13, "EyeLike", 1),
             (13, "Gather", 2),
             (13, "Cast", 1),
             (13, "ConstantOfShape", 1),
diff --git a/crates/compushady/src/onnx/kernels/map.rs b/crates/compushady/src/onnx/kernels/map.rs
index d63c81b..91e5a46 100644
--- a/crates/compushady/src/onnx/kernels/map.rs
+++ b/crates/compushady/src/onnx/kernels/map.rs
@@ -83,7 +83,7 @@ pub(crate) fn map(map: Map) -> Kernel {
         .collect();
     let names: Vec<&str> = names.iter().map(String::as_str).collect();
     let mut values = String::new();
-    for (name, (index, view)) in ["a", "b"]
+    for (name, (index, view)) in ["a", "b", "c"]
         .iter()
         .zip(views.iter().take(map.reads.len()).enumerate())
     {
@@ -162,6 +162,24 @@ pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
     })
 }
 
+pub(crate) fn choice(graph: &Graph, node: &Node) -> Kernel {
+    let output = node.outputs[0];
+    let shape = graph.shape(output);
+    map(Map {
+        label: format!("Where ({})", node.name),
+        dims: shape,
+        reads: node
+            .inputs
+            .iter()
+            .map(|id| (*id, View::broadcast(graph.shape(*id), shape)))
+            .collect(),
+        functions: "",
+        expression: "select(c, b, a != 0.0)",
+        act: &[],
+        write: (output, View::of(shape)),
+    })
+}
+
 pub(crate) fn unary(graph: &Graph, node: &Node) -> Kernel {
     let Op::Unary(act) = &node.op else {
         unreachable!()
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 3c0a0d2..c7d27a9 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -393,6 +393,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         Op::GlobalAveragePool => vec![pool::global_average(graph, node)],
         Op::Binary { .. } => vec![map::binary(graph, node)],
         Op::Unary(_) => vec![map::unary(graph, node)],
+        Op::Where => vec![map::choice(graph, node)],
         Op::View(_) => vec![map::view(graph, node)],
         Op::Concat { axis } => {
             let rank = graph.shape(node.outputs[0]).len() as i64;
@@ -420,6 +421,8 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         | Op::Cast { .. }
         | Op::Range
         | Op::ConstantOfShape { .. }
+        | Op::EyeLike { .. }
+        | Op::Equal
         | Op::Squeeze { .. }
         | Op::Unsqueeze { .. } => {
             return Err(Error::Unsupported(format!(
diff --git a/crates/compushady/src/onnx/passes/fold.rs b/crates/compushady/src/onnx/passes/fold.rs
index 57ac282..9979c97 100644
--- a/crates/compushady/src/onnx/passes/fold.rs
+++ b/crates/compushady/src/onnx/passes/fold.rs
@@ -142,7 +142,8 @@ pub(crate) fn evaluate(
 ) -> Option<Result<Data>> {
     let taken = match node.op {
         Op::Identity | Op::View(_) | Op::Unary(_) | Op::Cast { .. } => 1,
-        Op::Binary { .. } => 2,
+        Op::Binary { .. } | Op::Equal => 2,
+        Op::Where => 3,
         Op::Concat { .. } => inputs.len().max(1),
         _ => return None,
     };
@@ -169,6 +170,15 @@ fn computed(
     let mixed = || unsupported(node, "constants of these types");
     let inconsistent = || invalid(node, "constants that do not fit their shapes");
     let first = inputs[0].1;
+    // An input broadcast to the output.
+    let spread = |(from, data): (&[usize], &Data)| {
+        let missing = shape.len().checked_sub(from.len())?;
+        let mut pairs = from.iter().zip(&shape[missing..]);
+        if !pairs.all(|(from, to)| *from == 1 || from == to) {
+            return None;
+        }
+        pick(data, &indices(shape, total, &View::broadcast(from, shape)))
+    };
     match &node.op {
         Op::Identity => Ok(first.clone()),
         Op::View(view) => {
@@ -184,14 +194,6 @@ fn computed(
             _ => Err(mixed()),
         },
         Op::Binary { op, act } => {
-            let spread = |(from, data): (&[usize], &Data)| {
-                let missing = shape.len().checked_sub(from.len())?;
-                let mut pairs = from.iter().zip(&shape[missing..]);
-                if !pairs.all(|(from, to)| *from == 1 || from == to) {
-                    return None;
-                }
-                pick(data, &indices(shape, total, &View::broadcast(from, shape)))
-            };
             let a = spread(inputs[0]).ok_or_else(inconsistent)?;
             let b = spread(inputs[1]).ok_or_else(inconsistent)?;
             match (a, b) {
@@ -210,6 +212,19 @@ fn computed(
                 _ => Err(mixed()),
             }
         }
+        Op::Equal => {
+            let a = spread(inputs[0]).ok_or_else(inconsistent)?;
+            let b = spread(inputs[1]).ok_or_else(inconsistent)?;
+            equal(&a, &b).ok_or_else(mixed)
+        }
+        Op::Where => {
+            let Data::Bool(chosen) = spread(inputs[0]).ok_or_else(inconsistent)? else {
+                return Err(mixed());
+            };
+            let a = spread(inputs[1]).ok_or_else(inconsistent)?;
+            let b = spread(inputs[2]).ok_or_else(inconsistent)?;
+            either(&chosen, &a, &b).ok_or_else(mixed)
+        }
         Op::Concat { axis } => {
             let rank = shape.len();
             let axis = if *axis < 0 {
@@ -233,6 +248,37 @@ fn computed(
     }
 }
 
+/// `None` when the two are of different types.
+fn equal(a: &Data, b: &Data) -> Option<Data> {
+    fn each<T: PartialEq>(a: &[T], b: &[T]) -> Vec<bool> {
+        a.iter().zip(b).map(|(a, b)| a == b).collect()
+    }
+    Some(Data::Bool(match (a, b) {
+        (Data::F32(a), Data::F32(b)) => each(a, b),
+        (Data::I64(a), Data::I64(b)) => each(a, b),
+        (Data::U64(a), Data::U64(b)) => each(a, b),
+        (Data::Bool(a), Data::Bool(b)) => each(a, b),
+        _ => return None,
+    }))
+}
+
+/// The elements of `a` where `chosen`, those of `b` elsewhere. `None` when the two are of
+/// different types.
+fn either(chosen: &[bool], a: &Data, b: &Data) -> Option<Data> {
+    fn each<T: Copy>(chosen: &[bool], a: &[T], b: &[T]) -> Vec<T> {
+        let pairs = a.iter().zip(b);
+        let one = |(chosen, (a, b)): (&bool, (&T, &T))| if *chosen { *a } else { *b };
+        chosen.iter().zip(pairs).map(one).collect()
+    }
+    Some(match (a, b) {
+        (Data::F32(a), Data::F32(b)) => Data::F32(each(chosen, a, b)),
+        (Data::I64(a), Data::I64(b)) => Data::I64(each(chosen, a, b)),
+        (Data::U64(a), Data::U64(b)) => Data::U64(each(chosen, a, b)),
+        (Data::Bool(a), Data::Bool(b)) => Data::Bool(each(chosen, a, b)),
+        _ => return None,
+    })
+}
+
 /// `None` when the parts are of different types, or too short. `total` is not 0.
 fn joined(
     shape: &[usize],
@@ -343,6 +389,19 @@ pub(crate) fn filled(value: &Data, length: usize) -> Option<Data> {
     })
 }
 
+/// The integers of an EyeLike; `length` is `rows * columns`.
+pub(crate) fn eye([rows, columns]: [usize; 2], length: usize, offset: i64) -> Data {
+    let mut out = vec![0; length];
+    for row in 0..rows {
+        let column = i64::try_from(row).ok().and_then(|r| r.checked_add(offset));
+        let column = column.and_then(|c| usize::try_from(c).ok());
+        if let Some(column) = column.filter(|c| *c < columns) {
+            out[row * columns + column] = 1;
+        }
+    }
+    Data::I64(out)
+}
+
 /// `None` for a type constants are not kept in.
 pub(crate) fn cast(data: &Data, to: i32) -> Option<Data> {
     let numbers: Data = match data {
@@ -453,6 +512,73 @@ mod tests {
         assert_eq!(folded(&g, "min").1, &Data::I64(vec![-3, 1]));
     }
 
+    #[test]
+    fn a_mask_from_a_comparison() {
+        let g = model(|b| {
+            b.floats("c", &[2, 2], &[1.0, 0.0, 1.0, 1.0]);
+            b.floats("zero", &[], &[0.0]).ints("i", &[2], &[7, 8]);
+            b.ints("j", &[], &[8]).ints("k", &[1], &[-1]);
+            b.node("Equal", &["c", "zero"], &["masked"], &[])
+                .node("Cast", &["masked"], &["mask"], &[Attr::Int("to", 9)])
+                .node("Where", &["mask", "zero", "c"], &["floats"], &[])
+                .node("Equal", &["i", "j"], &["same"], &[])
+                .node("Where", &["same", "k", "i"], &["integers"], &[])
+                .node("Equal", &["same", "mask"], &["booleans"], &[]);
+        })
+        .unwrap();
+        let mask = Data::Bool(vec![false, true, false, false]);
+        assert_eq!(folded(&g, "mask"), (&[2, 2][..], &mask));
+        assert_eq!(folded(&g, "floats").1, folded(&g, "c").1);
+        assert_eq!(folded(&g, "integers").1, &Data::I64(vec![7, -1]));
+        let booleans = Data::Bool(vec![true, true, true, false]);
+        assert_eq!(folded(&g, "booleans"), (&[2, 2][..], &booleans));
+        // Two types, and a condition that is not one.
+        let mixed = |op: &'static str, inputs: &'static [&str]| {
+            model(|b| {
+                b.floats("f", &[1], &[1.0]).ints("i", &[1], &[1]);
+                b.bools("t", &[1], &[true]);
+                b.node(op, inputs, &["z"], &[]);
+            })
+        };
+        unsupported_error(mixed("Equal", &["f", "i"]), "Equal_z");
+        unsupported_error(mixed("Where", &["t", "f", "i"]), "Where_z");
+        unsupported_error(mixed("Where", &["i", "f", "f"]), "Where_z");
+        unsupported_error(mixed("Equal", &["x", "f"]), "Equal of a tensor");
+    }
+
+    #[test]
+    fn an_identity_matrix() {
+        let of = |attrs: &[Attr]| {
+            model(|b| {
+                b.ints("s", &[2], &[2, 3]).ints("i", &[1, 2], &[5, 6]);
+                b.node("ConstantOfShape", &["s"], &["c"], &[]);
+                b.node("EyeLike", &["c"], &["e"], attrs);
+                b.node("EyeLike", &["i"], &["own"], &[]);
+            })
+        };
+        let g = of(&[]).unwrap();
+        let ones = Data::F32(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
+        assert_eq!(folded(&g, "e"), (&[2, 3][..], &ones));
+        assert_eq!(folded(&g, "own").1, &Data::I64(vec![1, 0]));
+        let g = of(&[Attr::Int("k", 1), Attr::Int("dtype", 7)]).unwrap();
+        assert_eq!(folded(&g, "e").1, &Data::I64(vec![0, 1, 0, 0, 0, 1]));
+        let g = of(&[Attr::Int("k", -1), Attr::Int("dtype", 9)]).unwrap();
+        let below = Data::Bool(vec![false, false, false, true, false, false]);
+        assert_eq!(folded(&g, "e").1, &below);
+        for far in [i64::MIN, i64::MAX] {
+            let g = of(&[Attr::Int("k", far)]).unwrap();
+            assert_eq!(folded(&g, "e").1, &Data::F32(vec![0.0; 6]));
+        }
+        unsupported_error(of(&[Attr::Int("dtype", 11)]), "EyeLike_e");
+        // The shape alone is read, so a computed tensor will do; it must be a matrix.
+        value_error(
+            model(|b| {
+                b.node("EyeLike", &["x"], &["e"], &[]);
+            }),
+            "EyeLike_e",
+        );
+    }
+
     #[test]
     fn an_anchor_grid() {
         let mut b = ModelBuilder::new(13);
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index 987d498..ac97bac 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -633,42 +633,41 @@ fn with_scalar(graph: &Graph, node: &Node, op: Arithmetic, shape: &[usize]) -> O
     ))
 }
 
-/// Since opset 12 the exponent of a Pow may be an integer. The kernels read floats, so a
-/// constant one is given to the node again as floats; the old value is left for its other
-/// readers. `converted` has the new value of each old one, so that it is uploaded once.
-/// Returns the number of values it made, at most `left`.
-fn float_exponent(
+/// Since opset 12 the exponent of a Pow may be an integer, and the condition of a Where is
+/// boolean. The kernels read floats, so a constant one is given to the node again as floats; the
+/// old value is left for its other readers. `converted` has the new value of each old one, so that
+/// it is uploaded once. Returns the number of values it made, at most `left`.
+fn float_operand(
     graph: &mut Graph,
     node: &mut Node,
     converted: &mut HashMap<ValueId, ValueId>,
     left: usize,
 ) -> Result<usize> {
-    let &[base, exponent] = &node.inputs[..] else {
-        return Ok(0);
+    let data = |id: ValueId| graph.values[id].data.as_ref();
+    let index = match (&node.op, &node.inputs[..]) {
+        // Integers to integer powers are computed as integers.
+        (
+            Op::Binary {
+                op: Arithmetic::Pow,
+                ..
+            },
+            &[base, _],
+        ) if matches!(data(base), None | Some(Data::F32(_))) => 1,
+        // Of constants alone, a Where is computed on the CPU.
+        (Op::Where, &[_, a, b]) if data(a).is_none() || data(b).is_none() => 0,
+        _ => return Ok(0),
     };
-    // Integers to integer powers are computed as integers.
-    let integers = matches!(
-        graph.values[base].data,
-        Some(Data::I64(_) | Data::U64(_) | Data::Bool(_))
-    );
-    if !matches!(
-        node.op,
-        Op::Binary {
-            op: Arithmetic::Pow,
-            ..
-        }
-    ) || integers
-    {
-        return Ok(0);
-    }
-    if let Some(&value) = converted.get(&exponent) {
-        node.inputs[1] = value;
+    let operand = node.inputs[index];
+    if let Some(&value) = converted.get(&operand) {
+        node.inputs[index] = value;
         return Ok(0);
     }
-    let old = &graph.values[exponent];
-    let count = match &old.data {
-        Some(Data::I64(data)) => data.len(),
-        Some(Data::U64(data)) => data.len(),
+    let old = &graph.values[operand];
+    let count = match (index, &old.data) {
+        (1, Some(Data::I64(data))) => data.len(),
+        (1, Some(Data::U64(data))) => data.len(),
+        (0, Some(Data::Bool(data))) => data.len(),
+        (0, Some(_)) => return Err(invalid(node, "a condition that is not boolean")),
         _ => return Ok(0),
     };
     let made = bounded(node, count, left)?;
@@ -681,8 +680,8 @@ fn float_exponent(
             .as_ref()
             .and_then(|data| fold::cast(data, proto::FLOAT)),
     };
-    converted.insert(exponent, graph.values.len());
-    node.inputs[1] = graph.values.len();
+    converted.insert(operand, graph.values.len());
+    node.inputs[index] = graph.values.len();
     graph.values.push(value);
     Ok(made)
 }
@@ -783,8 +782,13 @@ fn bounded(node: &Node, count: usize, left: usize) -> Result<usize> {
 /// `left` is how many values may still be made on the CPU.
 fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
     let needed = match node.op {
-        Op::Binary { .. } | Op::MatMul | Op::Gather { .. } | Op::Reshape { .. } | Op::Expand => 2,
-        Op::Slice { given: None } | Op::Range => 3,
+        Op::Binary { .. }
+        | Op::Equal
+        | Op::MatMul
+        | Op::Gather { .. }
+        | Op::Reshape { .. }
+        | Op::Expand => 2,
+        Op::Slice { given: None } | Op::Range | Op::Where => 3,
         _ => 1,
     };
     // The kernel reads every input of a Binary, broadcast to the output: a third one would have
@@ -907,6 +911,39 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             product(node, &shape)?;
             return Ok(with_scalar(graph, node, *op, &shape).unwrap_or(Outcome::Shape(shape)));
         }
+        Op::Equal => {
+            let computed = |id: &ValueId| graph.values[*id].data.is_none();
+            if node.inputs.iter().any(computed) {
+                return Err(unsupported(node, "Equal of a tensor the model computes"));
+            }
+            broadcast(node, input, shape_of(node.inputs[1])?)?
+        }
+        Op::Where => {
+            if graph.values[node.inputs[0]].data.is_none() {
+                return Err(unsupported(node, "Where by a condition the model computes"));
+            }
+            let either = broadcast(node, shape_of(node.inputs[1])?, shape_of(node.inputs[2])?)?;
+            broadcast(node, input, &either)?
+        }
+        Op::EyeLike { offset, to } => {
+            let [rows, columns] = input[..] else {
+                return Err(invalid(node, format!("EyeLike of {input:?}, not a matrix")));
+            };
+            let length = bounded(node, product(node, input)?, left)?;
+            let own = match &graph.values[node.inputs[0]].data {
+                Some(Data::I64(_)) => proto::INT64,
+                Some(Data::U64(_)) => proto::UINT64,
+                Some(Data::Bool(_)) => proto::BOOL,
+                _ => proto::FLOAT,
+            };
+            let to = to.unwrap_or(own);
+            let ones = fold::cast(&fold::eye([rows, columns], length, *offset), to);
+            let ones = ones.ok_or_else(|| {
+                let kind = ElementType::from_onnx(to);
+                unsupported(node, format!("EyeLike of element type {kind}"))
+            })?;
+            return Ok(Outcome::Constant(input.to_vec(), ones));
+        }
         Op::Unary(_) | Op::Identity | Op::BatchNormalization { .. } => input.to_vec(),
         Op::Softmax { axis: a, .. } => {
             axis(node, *a, input.len())?;
@@ -1174,7 +1211,7 @@ fn reads_floats(graph: &Graph, node: &Node) -> Result<()> {
     // The session uploads a float constant for the kernels that read their operands as they are.
     // A MatMul of two constants would be computed here, which it is not.
     let takes_constants = match node.op {
-        Op::Binary { .. } | Op::Concat { .. } => true,
+        Op::Binary { .. } | Op::Where | Op::Concat { .. } => true,
         Op::MatMul => node
             .inputs
             .iter()
@@ -1223,12 +1260,12 @@ fn check_outputs(graph: &Graph, computed: &HashSet<ValueId>) -> Result<()> {
 
 pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<()> {
     set_inputs(graph, given)?;
-    let mut exponents = HashMap::new();
+    let mut converted = HashMap::new();
     let mut computed = HashSet::new();
     let mut folded = 0;
     let mut kept = Vec::with_capacity(graph.nodes.len());
     for mut node in std::mem::take(&mut graph.nodes) {
-        folded += float_exponent(graph, &mut node, &mut exponents, MOST_FOLDED - folded)?;
+        folded += float_operand(graph, &mut node, &mut converted, MOST_FOLDED - folded)?;
         let output = node.outputs[0];
         // Asked before the outcome, which replaces the operator.
         let resizes = matches!(node.op, Op::Resize { .. });
@@ -2549,6 +2586,35 @@ mod tests {
         assert_eq!(*constant(&g, "y"), Data::F32(vec![1.0, 2.0]));
     }
 
+    #[test]
+    fn a_where_reads_its_constant_condition_as_floats() {
+        let of = |inputs: &[&str]| {
+            let mut b = ModelBuilder::new(16);
+            b.input("x", &[2, 1, 3])
+                .output("y", &[-1])
+                .output("z", &[-1]);
+            b.bools("mask", &[2, 1], &[true, false]);
+            b.floats("low", &[], &[f32::NEG_INFINITY]);
+            b.ints("i", &[1], &[1]).bools("wide", &[4], &[true; 4]);
+            b.node("Where", inputs, &["y"], &[]);
+            b.node("Where", &["mask", "x", "x"], &["z"], &[]);
+            graph(&b, &[])
+        };
+        let g = of(&["mask", "low", "x"]).unwrap();
+        assert_eq!(shape_of(&g, "y"), [2, 2, 3]);
+        let condition = g.nodes[0].inputs[0];
+        assert_eq!(
+            g.values[condition].data,
+            Some(Data::F32(vec![1.0, 0.0])),
+            "as floats"
+        );
+        assert_eq!(g.nodes[1].inputs[0], condition, "converted once");
+        unsupported_error(of(&["x", "x", "low"]), "a condition the model computes");
+        value_error(of(&["i", "x", "low"]), "not boolean");
+        unsupported_error(of(&["mask", "x", "i"]), "Where_y");
+        value_error(of(&["wide", "x", "low"]), "broadcast");
+    }
+
     #[test]
     fn softmax_takes_any_axis_and_shape() {
         let softmax = |opset: i64, x: &[i64], attrs: &[Attr]| {
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 939e19a..0acc10b 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -731,6 +731,42 @@ fn the_larger_and_the_smaller_of_two() {
     }
 }
 
+#[test]
+fn attention_hides_what_a_mask_says() {
+    // The mask of a causal attention: scores above the diagonal are -infinity before a Softmax.
+    let x = ramp(2 * 4 * 4, 0.05);
+    let mut b = ModelBuilder::new(16);
+    b.input("x", &[2, 4, 4])
+        .output("y", &[2, 4, 4])
+        .output("z", &[2, 4, 4]);
+    let hidden: Vec<bool> = (0..16).map(|i| i % 4 > i / 4).collect();
+    b.bools("hidden", &[1, 4, 4], &hidden);
+    b.floats("low", &[], &[f32::NEG_INFINITY]);
+    b.floats("row", &[4], &[1.0, 2.0, 3.0, 4.0]);
+    b.node("Where", &["hidden", "low", "x"], &["scores"], &[]);
+    b.node("Softmax", &["scores"], &["y"], &[Attr::Int("axis", -1)]);
+    b.node("Where", &["hidden", "x", "row"], &["z"], &[]);
+    let mut y = vec![0.0; 32];
+    for (line, (from, to)) in x.chunks(4).zip(y.chunks_mut(4)).enumerate() {
+        let shown = line % 4 + 1;
+        let total: f32 = from[..shown].iter().map(|v| v.exp()).sum();
+        for i in 0..shown {
+            to[i] = from[i].exp() / total;
+        }
+    }
+    let z: Vec<f32> = (0..32)
+        .map(|i| {
+            if hidden[i % 16] {
+                x[i]
+            } else {
+                (i % 4 + 1) as f32
+            }
+        })
+        .collect();
+    run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
+    run(&b, Options::default, &x, "z", |actual, _| close(actual, &z));
+}
+
 #[test]
 fn activations_far_from_zero() {
     let x = [-1000.0, -20.0, -5.0, -0.4, 0.0, 0.6, 5.0, 90.0, 1000.0];
````

A Where of constants alone stays on the CPU and keeps its booleans. The fills may be infinite (`-inf` is what masks use): they are data in a buffer, never literals in a shader.

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 241 and 52 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: Where, Equal and EyeLike"
```

---

### Task 3: ReduceMax and ReduceL2

ReduceMean's kernel, with two more ways to join the values.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/kernels/reduce.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Op::ReduceMean` and `Op::Mean`, which this task renames.
- Produces: `Reduction::{Mean, Max, L2}`, `Op::Reduce { reduction, axes, keep, noop }`, `Op::Block { reduction, axes }`.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository and apply only its device tests: `git apply --include=crates/compushady/tests/onnx.rs FILE`.

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: `the_largest_value_and_the_length` fails with `Unsupported`.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index 1898785..a27cfe4 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -48,6 +48,26 @@ pub(crate) enum Arithmetic {
     Min,
 }
 
+/// What a reduction makes of a block of values.
+#[derive(Debug, Clone, Copy, PartialEq)]
+pub(crate) enum Reduction {
+    Mean,
+    Max,
+    /// The square root of the sum of the squares.
+    L2,
+}
+
+impl Reduction {
+    /// The operator's name.
+    pub(crate) fn name(self) -> &'static str {
+        match self {
+            Reduction::Mean => "ReduceMean",
+            Reduction::Max => "ReduceMax",
+            Reduction::L2 => "ReduceL2",
+        }
+    }
+}
+
 /// One step on the value `v` a kernel is about to write.
 #[derive(Debug, Clone, Copy, PartialEq)]
 pub(crate) enum Unary {
@@ -170,16 +190,18 @@ pub(crate) enum Op {
         to_end: bool,
     },
     MatMul,
-    /// As the file gives it, until the shape pass makes it a `Mean` or an `Identity`.
-    ReduceMean {
+    /// As the file gives it, until the shape pass makes it a `Block` or an `Identity`.
+    Reduce {
+        reduction: Reduction,
         /// The attribute, before opset 18; from it on, input 1.
         axes: Option<Vec<i64>>,
         keep: bool,
         /// Without axes the input is left as it is, instead of reducing every one.
         noop: bool,
     },
-    /// The mean over `axes`, in ascending order and not empty.
-    Mean {
+    /// The reduction over `axes`, in ascending order and not empty.
+    Block {
+        reduction: Reduction,
         axes: Vec<usize>,
     },
     BatchNormalization {
@@ -335,6 +357,8 @@ const SUPPORTED: &[&str] = &[
     "Softmax",
     "MatMul",
     "ReduceMean",
+    "ReduceMax",
+    "ReduceL2",
     "BatchNormalization",
     "Reshape",
     "Flatten",
@@ -417,7 +441,7 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Split" | "Squeeze" | "Unsqueeze" | "Expand" | "Gather" => 2,
         "Conv" | "ConvTranspose" | "Range" | "Where" => 3,
         "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Equal" | "MatMul" | "Reshape" => 2,
-        "ReduceMean" if opset >= 18 => 2,
+        "ReduceMean" | "ReduceMax" | "ReduceL2" if opset >= 18 => 2,
         "Gemm" => 3,
         "Clip" if opset >= 11 => 3,
         "Dropout" if opset >= 12 => 3,
@@ -445,8 +469,8 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
         "Split" if opset >= 13 => &["split", "num_outputs"],
         "Split" => &["num_outputs"],
         "Squeeze" | "Unsqueeze" if opset >= 13 => &["axes"],
-        "ReduceMean" if opset >= 18 => &["axes"],
-        "ReduceMean" => &["noop_with_empty_axes"],
+        "ReduceMean" | "ReduceMax" | "ReduceL2" if opset >= 18 => &["axes"],
+        "ReduceMean" | "ReduceMax" | "ReduceL2" => &["noop_with_empty_axes"],
         "Shape" if opset < 15 => &["start", "end"],
         "Reshape" if opset < 14 => &["allowzero"],
         "Cast" if opset < 19 => &["saturate", "round_mode"],
@@ -1278,8 +1302,13 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                 first()?,
             ),
             "MatMul" => (Op::MatMul, all.clone()),
-            "ReduceMean" => (
-                Op::ReduceMean {
+            "ReduceMean" | "ReduceMax" | "ReduceL2" => (
+                Op::Reduce {
+                    reduction: match node.op_type {
+                        "ReduceMean" => Reduction::Mean,
+                        "ReduceMax" => Reduction::Max,
+                        _ => Reduction::L2,
+                    },
                     axes: attrs.ints("axes")?.map(<[i64]>::to_vec),
                     keep: attrs.int("keepdims", 1)? != 0,
                     noop: attrs.int("noop_with_empty_axes", 0)? != 0,
@@ -2599,6 +2628,10 @@ mod tests {
             (13, "Softmax", 1),
             (17, "ReduceMean", 1),
             (18, "ReduceMean", 2),
+            (17, "ReduceMax", 1),
+            (18, "ReduceMax", 2),
+            (17, "ReduceL2", 1),
+            (18, "ReduceL2", 2),
             (13, "Transpose", 1),
             (13, "Range", 3),
             (16, "Where", 3),
@@ -2667,6 +2700,8 @@ mod tests {
             (13, "Unsqueeze", "axes"),
             (18, "ReduceMean", "axes"),
             (17, "ReduceMean", "noop_with_empty_axes"),
+            (18, "ReduceMax", "axes"),
+            (17, "ReduceL2", "noop_with_empty_axes"),
             (10, "Slice", "starts"),
             (10, "Slice", "ends"),
             (10, "Slice", "axes"),
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index c7d27a9..b0f94c1 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -8,7 +8,9 @@ mod pool;
 mod reduce;
 mod resize;
 
-use crate::onnx::graph::{Activation, Arithmetic, Graph, Node, Op, Pool, Unary, ValueId};
+use crate::onnx::graph::{
+    Activation, Arithmetic, Graph, Node, Op, Pool, Reduction, Unary, ValueId,
+};
 use crate::{Error, Result};
 
 pub(crate) enum Operand {
@@ -263,8 +265,12 @@ fn fits(graph: &Graph, node: &Node) -> Result<()> {
         Op::Softmax { axis, to_end } => {
             Some(("a Softmax line", reduce::line(first, *axis, *to_end).1))
         }
-        Op::Mean { axes } => Some((
-            "a ReduceMean block",
+        Op::Block { reduction, axes } => Some((
+            match reduction {
+                Reduction::Mean => "a ReduceMean block",
+                Reduction::Max => "a ReduceMax block",
+                Reduction::L2 => "a ReduceL2 block",
+            },
             axes.iter().map(|a| first[*a]).product(),
         )),
         Op::GlobalAveragePool => Some(("a GlobalAveragePool plane", first[2] * first[3])),
@@ -404,10 +410,10 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         Op::Gemm { .. } => vec![matrix::gemm(graph, node)],
         Op::MatMul => vec![matrix::matmul(graph, node)],
         Op::Softmax { .. } => vec![reduce::softmax(graph, node)],
-        Op::Mean { .. } => vec![reduce::mean(graph, node)],
+        Op::Block { .. } => vec![reduce::block(graph, node)],
         Op::Sample { .. } => vec![resize::sample(graph, node)],
         Op::Resize { .. }
-        | Op::ReduceMean { .. }
+        | Op::Reduce { .. }
         | Op::Reshape { .. }
         | Op::Flatten { .. }
         | Op::Identity
@@ -1252,6 +1258,14 @@ pub(crate) mod tests {
             let (_, kernels) = kernels_of(&b);
             let [kernel] = &kernels[..] else { panic!() };
             validate(kernel);
+            for op in ["ReduceMax", "ReduceL2"] {
+                let mut b = ModelBuilder::new(13);
+                b.input("x", &[2, 3, 4, 5]).output("y", &[-1]);
+                b.node(op, &["x"], &["y"], &attrs);
+                let (_, kernels) = kernels_of(&b);
+                assert!(kernels[0].label.starts_with(op));
+                validate(&kernels[0]);
+            }
             let part = format!("const EACH: u32 = {each}u;");
             assert!(kernel.source.contains(&part), "{}", kernel.source);
             assert_eq!(
diff --git a/crates/compushady/src/onnx/kernels/reduce.rs b/crates/compushady/src/onnx/kernels/reduce.rs
index 7962a05..92ba688 100644
--- a/crates/compushady/src/onnx/kernels/reduce.rs
+++ b/crates/compushady/src/onnx/kernels/reduce.rs
@@ -1,8 +1,9 @@
-//! Kernels that read a line or a block of the input for what they write: Softmax, ReduceMean.
+//! Kernels that read a line or a block of the input for what they write: Softmax, and the
+//! reductions ReduceMean, ReduceMax and ReduceL2.
 
 use super::map::{ROW, address, coordinates, groups};
 use super::{Kernel, Operand, constants, storage, sum};
-use crate::onnx::graph::{Graph, Node, Op};
+use crate::onnx::graph::{Graph, Node, Op, Reduction};
 use crate::onnx::view::{View, collapse};
 
 /// The axis of a Softmax from the front, the number of values in each of its lines, and the
@@ -67,8 +68,8 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
 }
 
 /// One thread per output value, which reads every value of its block.
-pub(crate) fn mean(graph: &Graph, node: &Node) -> Kernel {
-    let Op::Mean { axes } = &node.op else {
+pub(crate) fn block(graph: &Graph, node: &Node) -> Kernel {
+    let Op::Block { reduction, axes } = &node.op else {
         unreachable!()
     };
     let shape = graph.shape(node.inputs[0]);
@@ -95,7 +96,18 @@ pub(crate) fn mean(graph: &Graph, node: &Node) -> Kernel {
         at += &format!(" + k{axis} * {stride}u");
     }
     let close = "    }\n".repeat(reduced.len());
-    let total = sum(&open, &format!("x[{at}]"), &close);
+    let value = format!("x[{at}]");
+    let (total, result) = match reduction {
+        Reduction::Mean => (sum(&open, &value, &close), "acc / f32(EACH)"),
+        Reduction::L2 => (
+            sum(&open, &format!("{value} * {value}"), &close),
+            "sqrt(acc)",
+        ),
+        Reduction::Max => (
+            format!("    var acc = x[first];\n{open}        acc = max(acc, {value});\n{close}"),
+            "acc",
+        ),
+    };
     let source = format!(
         "{header}{decl}
 @compute @workgroup_size(64, 1, 1)
@@ -103,7 +115,7 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     let i = id.y * ROW + id.x;
     if (id.x >= ROW || i >= COUNT) {{ return; }}
 {coordinates}    let first = {first};
-{total}    y[i] = acc / f32(EACH);
+{total}    y[i] = {result};
 }}
 ",
         header = constants(&[("COUNT", count), ("ROW", ROW), ("EACH", each)], &[]),
@@ -112,7 +124,7 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
         first = address(&start),
     );
     Kernel {
-        label: format!("ReduceMean of {each} ({})", node.name),
+        label: format!("{} of {each} ({})", reduction.name(), node.name),
         source,
         reads: vec![Operand::Value(node.inputs[0])],
         write: node.outputs[0],
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index ac97bac..e6cff3c 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -5,8 +5,8 @@ use std::collections::{HashMap, HashSet};
 
 use crate::onnx::Dim;
 use crate::onnx::graph::{
-    Activation, Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Taps, Unary,
-    Value, ValueId, few_dimensions,
+    Activation, Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Reduction,
+    Taps, Unary, Value, ValueId, few_dimensions,
 };
 use crate::onnx::passes::{fold, resize};
 use crate::onnx::view::View;
@@ -412,8 +412,15 @@ fn matrix_product(node: &Node, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
     Ok(shape)
 }
 
-/// ReduceMean as a `Mean` over the axes it reduces, or an `Identity` when there are none.
-fn mean(node: &Node, input: &[usize], axes: &[i64], keep: bool, noop: bool) -> Result<Outcome> {
+/// A reduction as a `Block` over the axes it reduces, or an `Identity` when there are none.
+fn reduced(
+    node: &Node,
+    input: &[usize],
+    reduction: Reduction,
+    axes: &[i64],
+    keep: bool,
+    noop: bool,
+) -> Result<Outcome> {
     let mut reduced = vec![axes.is_empty() && !noop; input.len()];
     for given in axes {
         let a = axis(node, *given, input.len())?;
@@ -423,6 +430,10 @@ fn mean(node: &Node, input: &[usize], axes: &[i64], keep: bool, noop: bool) -> R
     }
     let chosen: Vec<usize> = (0..input.len()).filter(|a| reduced[*a]).collect();
     if chosen.is_empty() {
+        // Of one value alone it is the absolute value, which nobody asks for this way.
+        if reduction == Reduction::L2 {
+            return Err(unsupported(node, "ReduceL2 over no axes"));
+        }
         return Ok(reshaped(node, input.to_vec()));
     }
     let shape = input
@@ -434,7 +445,10 @@ fn mean(node: &Node, input: &[usize], axes: &[i64], keep: bool, noop: bool) -> R
             (true, false) => None,
         })
         .collect();
-    let op = Op::Mean { axes: chosen };
+    let op = Op::Block {
+        reduction,
+        axes: chosen,
+    };
     Ok(Outcome::Becomes(op, vec![node.inputs[0]], shape))
 }
 
@@ -950,12 +964,18 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             input.to_vec()
         }
         Op::MatMul => matrix_product(node, input, shape_of(node.inputs[1])?)?,
-        Op::ReduceMean { axes, keep, noop } => {
+        Op::Reduce {
+            reduction,
+            axes,
+            keep,
+            noop,
+        } => {
             let axes = match axes {
                 Some(axes) => Some(&axes[..]),
                 None => numbers(graph, node, 1, "axes")?,
             };
-            return mean(node, input, axes.unwrap_or_default(), *keep, *noop);
+            let axes = axes.unwrap_or_default();
+            return reduced(node, input, *reduction, axes, *keep, *noop);
         }
         Op::Concat { axis: a } => {
             let a = axis(node, *a, input.len())?;
@@ -1199,7 +1219,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return resized(graph, node, input, rules, axes.as_deref(), left);
         }
         Op::Sample { .. } => unreachable!("only this pass makes samples"),
-        Op::Mean { .. } => unreachable!("only this pass makes means"),
+        Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
     };
     product(node, &shape)?;
@@ -2531,7 +2551,11 @@ mod tests {
     }
 
     fn mean_of(g: &Graph) -> (&[usize], Vec<usize>) {
-        let Op::Mean { axes } = &g.nodes[0].op else {
+        let Op::Block {
+            reduction: Reduction::Mean,
+            axes,
+        } = &g.nodes[0].op
+        else {
             panic!("not a mean")
         };
         assert_eq!(g.nodes[0].inputs.len(), 1);
@@ -2615,6 +2639,40 @@ mod tests {
         value_error(of(&["wide", "x", "low"]), "broadcast");
     }
 
+    #[test]
+    fn the_other_reductions_take_the_same_axes() {
+        for (op, expected) in [("ReduceMax", Reduction::Max), ("ReduceL2", Reduction::L2)] {
+            for opset in [13, 18] {
+                let mut b = ModelBuilder::new(opset);
+                b.input("x", &[2, 3, 4]).output("y", &[-1]);
+                b.ints("a", &[1], &[-2]);
+                if opset < 18 {
+                    b.node(op, &["x"], &["y"], &[Attr::Ints("axes", &[1])]);
+                } else {
+                    b.node(op, &["x", "a"], &["y"], &[]);
+                }
+                let g = graph(&b, &[]).unwrap();
+                let Op::Block { reduction, axes } = &g.nodes[0].op else {
+                    panic!("{op} {opset}")
+                };
+                assert_eq!((*reduction, &axes[..]), (expected, &[1][..]));
+                assert_eq!(shape_of(&g, "y"), [2, 1, 4]);
+            }
+        }
+        // Over no axes a maximum is the value, the other one is not.
+        let none = |op: &str| {
+            let mut b = ModelBuilder::new(18);
+            b.input("x", &[2]).output("y", &[2]);
+            b.node(op, &["x"], &["y"], &[Attr::Int("noop_with_empty_axes", 1)]);
+            graph(&b, &[])
+        };
+        assert!(matches!(
+            none("ReduceMax").unwrap().nodes[0].op,
+            Op::Identity
+        ));
+        unsupported_error(none("ReduceL2"), "ReduceL2 over no axes");
+    }
+
     #[test]
     fn softmax_takes_any_axis_and_shape() {
         let softmax = |opset: i64, x: &[i64], attrs: &[Attr]| {
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 0acc10b..23adca8 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -1494,6 +1494,38 @@ fn mean_over_two_separate_axes() {
     }
 }
 
+#[test]
+fn the_largest_value_and_the_length() {
+    // All below zero: a maximum that starts from 0 would stay there.
+    let x: Vec<f32> = ramp(2 * 3 * 4 * 5, 0.1).iter().map(|v| v - 7.0).collect();
+    type Fold = fn(f32, f32) -> f32;
+    let ops: [(&str, f32, Fold, Unary); 2] = [
+        ("ReduceMax", f32::MIN, f32::max, |v| v),
+        ("ReduceL2", 0.0, |sum, v| sum + v * v, f32::sqrt),
+    ];
+    for (op, start, fold, finish) in ops {
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[2, 3, 4, 5])
+            .output("y", &[2, 4])
+            .output("z", &[]);
+        let dropped = Attr::Int("keepdims", 0);
+        b.node(op, &["x"], &["y"], &[Attr::Ints("axes", &[1, 3]), dropped]);
+        b.node(op, &["x"], &["z"], &[Attr::Int("keepdims", 0)]);
+        let mut y = vec![start; 8];
+        for (at, v) in x.iter().enumerate() {
+            let to = &mut y[at / 60 * 4 + at / 5 % 4];
+            *to = fold(*to, *v);
+        }
+        let y: Vec<f32> = y.into_iter().map(finish).collect();
+        let z = [finish(x.iter().fold(start, |a, v| fold(a, *v)))];
+        run(&b, Options::default, &x, "y", |actual, _| close(actual, &y));
+        run(&b, Options::default, &x, "z", |actual, shape| {
+            assert_eq!(shape, [0usize; 0]);
+            close(actual, &z);
+        });
+    }
+}
+
 #[test]
 fn gemm_of_a_batch() {
     let (x, w, c) = (ramp(3 * 5, 0.05), ramp(70 * 5, 0.02), ramp(70, 0.1));
````

ReduceL2 over no axes is refused: it would be the absolute value, not an `Identity`.

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 242 and 53 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: ReduceMax and ReduceL2"
```

---

### Task 4: Convolutions of one dimension

A `[N, C, W]` tensor is an image with one row. The kernels stay as they are; the shapes they are given gain an H of 1.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/conv.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `Op::Conv`, `pair`, `pads`, `image` as they are on `main`.
- Produces: `line: bool` in `Op::Conv`; `kernels::plane(shape) -> [usize; 4]`; `shapes::convolved`.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository and apply only its device tests: `git apply --include=crates/compushady/tests/onnx.rs FILE`.

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: `convolutions_of_one_dimension` fails with `only 2D convolutions`.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index a27cfe4..f9751c4 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -147,6 +147,8 @@ pub(crate) enum Op {
     Conv {
         /// The input is spread by the stride: ConvTranspose.
         transposed: bool,
+        /// Its tensors are `[N, C, W]`: H is 1 in the numbers here.
+        line: bool,
         /// Rows and columns added at the end of a transposed output.
         output_padding: [usize; 2],
         kernel: [usize; 2],
@@ -487,17 +489,27 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
     Ok(())
 }
 
-/// A kernel, stride or dilation pair: zero would divide by zero or never advance.
-fn pair(node: &NodeProto, values: Option<&[i64]>, default: usize) -> Result<[usize; 2]> {
+/// A kernel, stride or dilation pair: zero would divide by zero or never advance. That of a
+/// `line` has one number, for W.
+fn pair(
+    node: &NodeProto,
+    values: Option<&[i64]>,
+    default: usize,
+    line: bool,
+) -> Result<[usize; 2]> {
     match values {
         None => Ok([default; 2]),
-        Some([a, b]) => Ok([
+        Some([b]) if line => Ok([1, positive(node, *b, "a kernel, stride or dilation")?]),
+        Some([a, b]) if !line => Ok([
             positive(node, *a, "a kernel, stride or dilation")?,
             positive(node, *b, "a kernel, stride or dilation")?,
         ]),
         Some(other) => Err(invalid(
             node,
-            format!("only 2D kernels, strides and dilations are supported, got {other:?}"),
+            format!(
+                "a kernel, strides or dilations of {other:?} for {} dimensions",
+                if line { 1 } else { 2 }
+            ),
         )),
     }
 }
@@ -570,7 +582,7 @@ fn resize(node: &NodeProto, attrs: &Attrs, opset: i64) -> Result<Op> {
 }
 
 /// `auto_pad` is written by exporters as `NOTSET` (use `pads`); the others compute padding from the shapes.
-fn pads(node: &NodeProto, attrs: &Attrs) -> Result<[usize; 4]> {
+fn pads(node: &NodeProto, attrs: &Attrs, line: bool) -> Result<[usize; 4]> {
     if let Some(auto) = attrs
         .find("auto_pad", AttributeType::String)?
         .filter(|a| a.s != b"NOTSET")
@@ -583,12 +595,15 @@ fn pads(node: &NodeProto, attrs: &Attrs) -> Result<[usize; 4]> {
     }
     match attrs.ints("pads")? {
         None => Ok([0; 4]),
-        Some(all @ &[t, l, b, r]) => {
+        Some(all) => {
             let pad =
                 |p: i64| usize::try_from(p).map_err(|_| invalid(node, format!("pads {all:?}")));
-            Ok([pad(t)?, pad(l)?, pad(b)?, pad(r)?])
+            match *all {
+                [l, r] if line => Ok([0, pad(l)?, 0, pad(r)?]),
+                [t, l, b, r] if !line => Ok([pad(t)?, pad(l)?, pad(b)?, pad(r)?]),
+                _ => Err(invalid(node, format!("pads {all:?}"))),
+            }
         }
-        Some(other) => Err(invalid(node, format!("pads {other:?}"))),
     }
 }
 
@@ -670,9 +685,9 @@ fn pool(node: &NodeProto, attrs: &Attrs) -> Result<Pool> {
         )));
     }
     Ok(Pool {
-        kernel: pair(node, Some(kernel), 1)?,
-        strides: pair(node, attrs.ints("strides")?, 1)?,
-        pads: pads(node, attrs)?,
+        kernel: pair(node, Some(kernel), 1, false)?,
+        strides: pair(node, attrs.ints("strides")?, 1, false)?,
+        pads: pads(node, attrs, false)?,
         ceil: attrs.int("ceil_mode", 0)? != 0,
     })
 }
@@ -1056,14 +1071,19 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                 let weights = values.floats(weights_id, node, "weights")?;
                 let shape = values.weight_shape(weights_id, node)?;
                 // [out][in / group] for a Conv, [in][out / group] transposed.
-                let [first_channels, second_channels, kh, kw] = shape[..] else {
-                    if shape.len() < 3 {
+                let line = shape.len() == 3;
+                let (first_channels, second_channels, kh, kw) = match shape[..] {
+                    [a, b, kw] => (a, b, 1, kw),
+                    [a, b, kh, kw] => (a, b, kh, kw),
+                    [] | [_] | [_, _] => {
                         return Err(invalid(node, format!("weights are {shape:?}")));
                     }
-                    return Err(Error::Unsupported(format!(
-                        "ONNX node {:?}: only 2D convolutions, weights are {shape:?}",
-                        node.name
-                    )));
+                    _ => {
+                        return Err(Error::Unsupported(format!(
+                            "ONNX node {:?}: only 1D and 2D convolutions, weights are {shape:?}",
+                            node.name
+                        )));
+                    }
                 };
                 let group = positive(node, attrs.int("group", 1)?, "group")?;
                 let (out_channels, weights) = if transposed {
@@ -1072,7 +1092,10 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                     (first_channels, weights)
                 };
                 if let Some(given) = attrs.ints("kernel_shape")?
-                    && given != [kh as i64, kw as i64]
+                    && !given
+                        .iter()
+                        .copied()
+                        .eq(shape[2..].iter().map(|d| *d as i64))
                 {
                     return Err(invalid(
                         node,
@@ -1089,20 +1112,25 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
                         format!("{} bias values for {out_channels} channels", bias.len()),
                     ));
                 }
-                let strides = pair(node, attrs.ints("strides")?, 1)?;
-                let dilations = pair(node, attrs.ints("dilations")?, 1)?;
+                let strides = pair(node, attrs.ints("strides")?, 1, line)?;
+                let dilations = pair(node, attrs.ints("dilations")?, 1, line)?;
                 let output_padding = match attrs.ints("output_padding")? {
                     // `check_form` refuses it on a Conv.
+                    Some(&[w]) if line => output_padding(node, &[0, w], strides, dilations)?,
+                    Some(given) if line => {
+                        return Err(invalid(node, format!("output_padding {given:?}")));
+                    }
                     Some(given) => output_padding(node, given, strides, dilations)?,
                     None => [0; 2],
                 };
                 let op = Op::Conv {
                     transposed,
+                    line,
                     output_padding,
                     kernel: [kh, kw],
                     strides,
                     dilations,
-                    pads: pads(node, &attrs)?,
+                    pads: pads(node, &attrs, line)?,
                     group,
                     out_channels,
                     weights,
@@ -1851,19 +1879,22 @@ mod tests {
     /// ONNX defines them; what is not supported is no malformed model.
     #[test]
     fn convolutions_and_pools_of_other_ranks_are_unsupported() {
-        let unsupported = |result: crate::Result<Graph>, node: &str| {
+        let unsupported = |result: crate::Result<Graph>, node: &str, only: &str| {
             let Err(Error::Unsupported(message)) = result else {
                 panic!("{node}")
             };
             assert!(
-                message.contains(node) && message.contains("only 2D"),
+                message.contains(node) && message.contains(only),
                 "{message}"
             );
         };
-        for dims in [&[4, 1, 3][..], &[4, 1, 3, 3, 3]] {
-            unsupported(conv(dims, None, &[]), "Conv_y");
-            unsupported(transposed(dims, None, &[]), "ConvTranspose_y");
-        }
+        let dims = &[4, 1, 3, 3, 3];
+        unsupported(conv(dims, None, &[]), "Conv_y", "only 1D and 2D");
+        unsupported(
+            transposed(dims, None, &[]),
+            "ConvTranspose_y",
+            "only 1D and 2D",
+        );
         let pool = |op: &str, kernel: &[i64], dilations: &[i64]| {
             let mut b = ModelBuilder::new(19);
             b.input("x", &[1, 1, 8]).output("y", &[1, 1, 7]);
@@ -1877,8 +1908,8 @@ mod tests {
         for op in ["MaxPool", "AveragePool"] {
             let node = format!("{op}_y");
             // The rank first: without the dilations they would still be refused.
-            unsupported(pool(op, &[2], &[2]), &node);
-            unsupported(pool(op, &[2, 2, 2], &[1, 1, 1]), &node);
+            unsupported(pool(op, &[2], &[2]), &node, "only 2D");
+            unsupported(pool(op, &[2, 2, 2], &[1, 1, 1]), &node, "only 2D");
             assert!(matches!(pool(op, &[], &[]), Err(Error::Value(_))));
         }
         // Fewer than three dimensions are no weights of a convolution.
diff --git a/crates/compushady/src/onnx/kernels/conv.rs b/crates/compushady/src/onnx/kernels/conv.rs
index 744926d..c3b2ee6 100644
--- a/crates/compushady/src/onnx/kernels/conv.rs
+++ b/crates/compushady/src/onnx/kernels/conv.rs
@@ -5,7 +5,7 @@
 //! thread asks for all their values before it waits for the first (on an RX 6650 XT, 4.0 ms of
 //! ResNet-50's 3x3 convolutions became 1.3); a large Conv and a ConvTranspose loop over them.
 
-use super::{Kernel, Operand, activation, constants, storage, turns};
+use super::{Kernel, Operand, activation, constants, plane, storage, turns};
 use crate::onnx::graph::{Graph, Node, Op};
 
 /// The most taps of a kernel that are written out: those of 7x7.
@@ -70,9 +70,8 @@ pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
     else {
         unreachable!()
     };
-    let input = graph.shape(node.inputs[0]);
-    let output = graph.shape(node.outputs[0]);
-    let (channels, ih, iw, oh, ow) = (input[1], input[2], input[3], output[2], output[3]);
+    let [_, channels, ih, iw] = plane(graph.shape(node.inputs[0]));
+    let [_, _, oh, ow] = plane(graph.shape(node.outputs[0]));
     let per_group = channels / group;
     let header = constants(
         &[
@@ -97,7 +96,9 @@ pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
             ("PL", pads[1]),
         ],
     );
-    let groups_xy = [ow.div_ceil(8) as u32, oh.div_ceil(8) as u32];
+    // Of a square of 64 threads a single row uses 8.
+    let [gw, gh] = if oh == 1 { [64, 1] } else { [8, 8] };
+    let groups_xy = [ow.div_ceil(gw) as u32, oh.div_ceil(gh) as u32];
     // Which input value a tap meets, as the lines of the two loops over the taps. Transposed, an
     // output position meets one only where the input, spread by the stride, has a value. Not
     // transposed, the part that no tap changes (`y0`, `x0`) stays outside the loops.
@@ -166,7 +167,7 @@ pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
         bias4.resize(quads * 4, 0.0);
         let source = format!(
             "{header}{decl}
-@compute @workgroup_size(8, 8, 1)
+@compute @workgroup_size({gw}, {gh}, 1)
 fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     if (id.x >= OW || id.y >= OH) {{ return; }}
     let quad = id.z;
@@ -212,7 +213,7 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
 
     let source = format!(
         "{header}{decl}
-@compute @workgroup_size(8, 8, 1)
+@compute @workgroup_size({gw}, {gh}, 1)
 fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     if (id.x >= OW || id.y >= OH) {{ return; }}
     let oc = id.z;
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index b0f94c1..01210a7 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -241,6 +241,15 @@ pub(crate) fn storage(reads: &[&str], write: &str) -> String {
     )
 }
 
+/// The shape of an image, with an H of 1 for `[N, C, W]`.
+fn plane(shape: &[usize]) -> [usize; 4] {
+    match *shape {
+        [n, c, w] => [n, c, 1, w],
+        [n, c, h, w] => [n, c, h, w],
+        _ => unreachable!("the shape pass checked the rank"),
+    }
+}
+
 /// Checks that the kernels can hold the node's numbers: they count and index in 32 bits, signed
 /// where padding makes a position negative.
 fn fits(graph: &Graph, node: &Node) -> Result<()> {
@@ -372,7 +381,7 @@ fn fits(graph: &Graph, node: &Node) -> Result<()> {
         } => &node.outputs,
         _ => &node.inputs,
     };
-    let from = graph.shape(from[0]);
+    let from = plane(graph.shape(from[0]));
     for axis in 0..2 {
         let window = (kernel[axis] - 1).saturating_mul(dilations[axis]);
         let reach = [from[2 + axis], pads[axis], pads[axis + 2], window, 1]
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index e6cff3c..3ba572f 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -107,6 +107,17 @@ fn window(
     }
 }
 
+/// The input of a convolution, with an H of 1 for that of a `line`.
+fn convolved(node: &Node, shape: &[usize], line: bool) -> Result<[usize; 4]> {
+    if !line {
+        return image(node, shape);
+    }
+    let [n, c, w] = shape[..] else {
+        return Err(invalid(node, format!("needs a 3D input, got {shape:?}")));
+    };
+    image(node, &[n, c, 1, w])
+}
+
 fn image(node: &Node, shape: &[usize]) -> Result<[usize; 4]> {
     let [n, c, h, w] = shape[..] else {
         return Err(invalid(node, format!("needs a 4D input, got {shape:?}")));
@@ -838,6 +849,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
     let shape = match &node.op {
         Op::Conv {
             transposed,
+            line,
             output_padding,
             kernel,
             strides,
@@ -848,7 +860,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             weights,
             ..
         } => {
-            let [n, c, h, w] = image(node, input)?;
+            let [n, c, h, w] = convolved(node, input, *line)?;
             if *group == 0
                 || c % group != 0
                 || out_channels % group != 0
@@ -885,12 +897,11 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
                     pads[0] + pads[1],
                 ))
             };
-            vec![
-                n,
-                *out_channels,
-                size(h, 0, [top, bottom])?,
-                size(w, 1, [left, right])?,
-            ]
+            let (h, w) = (size(h, 0, [top, bottom])?, size(w, 1, [left, right])?);
+            match line {
+                true => vec![n, *out_channels, w],
+                false => vec![n, *out_channels, h, w],
+            }
         }
         Op::MaxPool(pool) | Op::AveragePool { pool, .. } => pooled(node, pool, input)?,
         Op::GlobalAveragePool => {
@@ -1479,6 +1490,47 @@ mod tests {
         assert_eq!(shape_of(&g, "y"), vec![1, 8, 1, 1]);
     }
 
+    #[test]
+    fn a_conv_of_one_dimension() {
+        let of = |op: &str, x: &[i64], w: &[i64], attrs: &[Attr]| {
+            let mut b = ModelBuilder::new(13);
+            b.input("x", x).output("y", &[-1]);
+            b.floats("w", w, &vec![0.0; w.iter().product::<i64>() as usize]);
+            b.node(op, &["x", "w"], &["y"], attrs);
+            graph(&b, &[])
+        };
+        let wide = [
+            Attr::Ints("strides", &[2]),
+            Attr::Ints("pads", &[1, 2]),
+            Attr::Ints("dilations", &[3]),
+            Attr::Ints("kernel_shape", &[3]),
+        ];
+        let g = of("Conv", &[1, 2, 20], &[4, 2, 3], &wide).unwrap();
+        assert_eq!(shape_of(&g, "y"), [1, 4, 9]);
+        let more = [
+            Attr::Ints("strides", &[3]),
+            Attr::Ints("output_padding", &[1]),
+        ];
+        let g = of("ConvTranspose", &[1, 2, 5], &[2, 4, 3], &more).unwrap();
+        assert_eq!(shape_of(&g, "y"), [1, 4, 16]);
+        value_error(of("Conv", &[1, 2, 5, 5], &[4, 2, 3], &[]), "needs a 3D");
+        value_error(of("Conv", &[1, 2, 5], &[4, 2, 3, 3], &[]), "needs a 4D");
+        unsupported_error(of("Conv", &[2, 2, 5], &[4, 2, 3], &[]), "batch size 2");
+        for attr in [
+            Attr::Ints("strides", &[1, 1]),
+            Attr::Ints("dilations", &[1, 1]),
+            Attr::Ints("pads", &[1, 1, 1, 1]),
+            Attr::Ints("kernel_shape", &[1, 3]),
+        ] {
+            value_error(of("Conv", &[1, 2, 5], &[4, 2, 3], &[attr]), "Conv_y");
+        }
+        for padding in [&[0, 0][..], &[1]] {
+            let attr = [Attr::Ints("output_padding", padding)];
+            let result = of("ConvTranspose", &[1, 2, 5], &[2, 4, 3], &attr);
+            value_error(result, "output_padding");
+        }
+    }
+
     #[test]
     fn a_global_pool_of_another_rank_is_unsupported() {
         let pooled = |x: &[i64]| {
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 23adca8..ee4cc84 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -197,6 +197,62 @@ fn depthwise_and_grouped_conv() {
     }
 }
 
+#[test]
+fn convolutions_of_one_dimension() {
+    // Plain, strided over more than one group of 64 threads, depthwise, and with a kernel too
+    // long to write out.
+    for (channels, out, group, size, stride, pad, length) in [
+        (3, 6, 1, 3, 1, 1, 40),
+        (2, 5, 1, 3, 2, 1, 200),
+        (4, 4, 4, 3, 1, 1, 70),
+        (1, 6, 1, 80, 16, 0, 400),
+    ] {
+        let x = ramp(channels * length, 0.02);
+        let w = ramp(out * channels / group * size, 0.01);
+        let c = ramp(out, 0.1);
+        let window = Window {
+            kernel: [1, size],
+            strides: [1, stride],
+            dilations: [1; 2],
+            pads: [0, pad, 0, pad],
+        };
+        let (y, [_, _, width]) = reference_conv(&x, [channels, 1, length], &w, &c, window, group);
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1, channels as i64, length as i64])
+            .output("y", &[1, out as i64, width as i64]);
+        b.floats(
+            "w",
+            &[out as i64, (channels / group) as i64, size as i64],
+            &w,
+        )
+        .floats("c", &[out as i64], &c);
+        let attrs = [
+            Attr::Int("group", group as i64),
+            Attr::Ints("strides", &[stride as i64]),
+            Attr::Ints("pads", &[pad as i64, pad as i64]),
+        ];
+        b.node("Conv", &["x", "w", "c"], &["y"], &attrs);
+        run(&b, Options::default, &x, "y", |actual, shape| {
+            assert_eq!(shape, [1, out, width]);
+            close(actual, &y);
+        });
+    }
+    // Each value of x adds the weights from twice its place on.
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[1, 1, 3]).output("y", &[1, 1, 7]);
+    b.floats("w", &[1, 1, 3], &[1.0, 10.0, 100.0]);
+    b.node(
+        "ConvTranspose",
+        &["x", "w"],
+        &["y"],
+        &[Attr::Ints("strides", &[2])],
+    );
+    let y = [1.0, 10.0, 102.0, 20.0, 203.0, 30.0, 300.0];
+    run(&b, Options::default, &[1.0, 2.0, 3.0], "y", |actual, _| {
+        close(actual, &y)
+    });
+}
+
 #[test]
 fn conv_batch_normalization_clip() {
     let (x, w) = (ramp(2 * 4 * 4, 0.05), ramp(2 * 2, 0.3));
````

The workgroup is 64x1 when the output has one row: 8x8 would leave seven threads of eight without work. Every 2D convolution must keep its workgroup and its source.

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 243 and 54 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: Conv and ConvTranspose of one dimension"
```

---

### Task 5: Pad, and Gather of a computed tensor

Pad is a kernel of its own. A Gather by evenly spaced constant indices (one index is) is what a Slice is: a `View`, without a copy where the next kernel can read through it.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Create: `crates/compushady/src/onnx/kernels/pad.rs`
- Modify: `crates/compushady/src/onnx/passes/fold.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `View`, `viewing`, `numbers`, `map::{coordinates, groups, ROW}`.
- Produces: `Fill::{Value(f32), Edge, Reflect}`, `Op::Pad { fill, pads }`, `Op::Padded { fill, begins }`, `kernels::pad::pad(&Graph, &Node) -> Kernel`.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository and apply only its device tests: `git apply --include=crates/compushady/tests/onnx.rs FILE`.

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: `gather_of_a_computed_tensor` and `pads_of_every_mode` fail with `Unsupported`.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index f9751c4..d2c676a 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -133,6 +133,15 @@ pub(crate) enum Interpolation {
     RoundPreferCeil,
 }
 
+/// What a Pad puts around its input.
+#[derive(Debug, Clone, Copy, PartialEq)]
+pub(crate) enum Fill {
+    /// A finite one.
+    Value(f32),
+    Edge,
+    Reflect,
+}
+
 /// For every position of the output on one axis: the two input positions it lies between and
 /// how far it is towards the second. Nearest has the same one twice.
 #[derive(Debug, Clone, PartialEq)]
@@ -249,6 +258,18 @@ pub(crate) enum Op {
         offsets: Arc<OnceLock<Vec<usize>>>,
     },
     Expand,
+    /// As the file gives it, until the shape pass makes it a `Padded` or an `Identity`. Before
+    /// opset 11 the pads and the value are attributes; from it on, inputs 1 and 2.
+    Pad {
+        fill: Fill,
+        pads: Option<Vec<i64>>,
+    },
+    /// `begins` is how many positions are added before each axis; those after it are what else
+    /// the output has more.
+    Padded {
+        fill: Fill,
+        begins: Vec<usize>,
+    },
     /// To an ONNX element type.
     Cast {
         to: i32,
@@ -373,6 +394,7 @@ const SUPPORTED: &[&str] = &[
     "Slice",
     "Split",
     "Expand",
+    "Pad",
     "Squeeze",
     "Cast",
     "Range",
@@ -438,6 +460,9 @@ fn invalid(node: &NodeProto, what: impl std::fmt::Display) -> Error {
 fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
     let most = match node.op_type {
         "Slice" if opset < 10 => 1,
+        "Pad" if opset < 11 => 1,
+        "Pad" if opset < 18 => 3,
+        "Pad" => 4,
         "Slice" => 5,
         "Split" | "Squeeze" | "Unsqueeze" if opset < 13 => 1,
         "Split" | "Squeeze" | "Unsqueeze" | "Expand" | "Gather" => 2,
@@ -467,6 +492,7 @@ fn check_form(node: &NodeProto, opset: i64) -> Result<()> {
     let absent: &[&str] = match node.op_type {
         "Slice" if opset >= 10 => &["starts", "ends", "axes"],
         "Clip" if opset >= 11 => &["min", "max"],
+        "Pad" if opset >= 11 => &["pads", "value"],
         "Split" if opset >= 18 => &["split"],
         "Split" if opset >= 13 => &["split", "num_outputs"],
         "Split" => &["num_outputs"],
@@ -1455,6 +1481,22 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
             }
             "Slice" => (Op::Slice { given: None }, all.clone()),
             "Expand" => (Op::Expand, all.clone()),
+            "Pad" => {
+                let fill = match attrs.text("mode", "constant")? {
+                    "constant" => Fill::Value(finite("value", 0.0)?),
+                    "edge" => Fill::Edge,
+                    "reflect" => Fill::Reflect,
+                    "wrap" if opset >= 19 => {
+                        return Err(Error::Unsupported(format!(
+                            "ONNX node {:?}: Pad with mode wrap",
+                            node.name
+                        )));
+                    }
+                    other => return Err(invalid(node, format!("unknown mode {other:?}"))),
+                };
+                let pads = attrs.ints("pads")?.map(<[i64]>::to_vec);
+                (Op::Pad { fill, pads }, all.clone())
+            }
             "Cast" => {
                 let to = attrs
                     .find("to", AttributeType::Int)?
@@ -2649,6 +2691,9 @@ mod tests {
             (9, "Slice", 1),
             (13, "Slice", 5),
             (13, "Expand", 2),
+            (10, "Pad", 1),
+            (17, "Pad", 3),
+            (18, "Pad", 4),
             (12, "Split", 1),
             (13, "Split", 2),
             (12, "Squeeze", 1),
@@ -2733,6 +2778,7 @@ mod tests {
             (17, "ReduceMean", "noop_with_empty_axes"),
             (18, "ReduceMax", "axes"),
             (17, "ReduceL2", "noop_with_empty_axes"),
+            (11, "Pad", "pads"),
             (10, "Slice", "starts"),
             (10, "Slice", "ends"),
             (10, "Slice", "axes"),
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 01210a7..b053b78 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -4,6 +4,7 @@
 mod conv;
 pub(crate) mod map;
 mod matrix;
+mod pad;
 mod pool;
 mod reduce;
 mod resize;
@@ -421,7 +422,9 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         Op::Softmax { .. } => vec![reduce::softmax(graph, node)],
         Op::Block { .. } => vec![reduce::block(graph, node)],
         Op::Sample { .. } => vec![resize::sample(graph, node)],
+        Op::Padded { .. } => vec![pad::pad(graph, node)],
         Op::Resize { .. }
+        | Op::Pad { .. }
         | Op::Reduce { .. }
         | Op::Reshape { .. }
         | Op::Flatten { .. }
@@ -1286,6 +1289,25 @@ pub(crate) mod tests {
         }
     }
 
+    #[test]
+    fn pads_of_every_kind_are_valid() {
+        for mode in ["constant", "edge", "reflect"] {
+            // Four dimensions, the first and the last unchanged; and no dimension left.
+            for (x, pads) in [
+                (&[2i64, 3, 4, 5][..], &[0i64, 1, 0, 0, 0, 0, 2, 0][..]),
+                (&[1, 1, 7], &[0, 0, 6, 0, 0, 6]),
+            ] {
+                let mut b = ModelBuilder::new(13);
+                b.input("x", x).output("y", &[-1]);
+                b.ints("p", &[pads.len() as i64], pads);
+                b.node("Pad", &["x", "p"], &["y"], &[Attr::Str("mode", mode)]);
+                let (_, kernels) = kernels_of(&b);
+                let [kernel] = &kernels[..] else { panic!() };
+                validate(kernel);
+            }
+        }
+    }
+
     #[test]
     fn a_gemm_of_a_batch_dispatches_its_rows() {
         let gemm = |batch: i64, rows: i64| {
diff --git a/crates/compushady/src/onnx/kernels/pad.rs b/crates/compushady/src/onnx/kernels/pad.rs
new file mode 100644
index 0000000..83a87fc
--- /dev/null
+++ b/crates/compushady/src/onnx/kernels/pad.rs
@@ -0,0 +1,73 @@
+//! Pad: one thread per value of the output, which works out where in the input it comes from.
+
+use super::map::{ROW, coordinates, groups};
+use super::{Kernel, Operand, constants, literal, storage};
+use crate::onnx::graph::{Fill, Graph, Node, Op};
+use crate::onnx::view::View;
+
+pub(crate) fn pad(graph: &Graph, node: &Node) -> Kernel {
+    let Op::Padded { fill, begins } = &node.op else {
+        unreachable!()
+    };
+    let input = graph.shape(node.inputs[0]);
+    let output = graph.shape(node.outputs[0]);
+    let own = View::of(input);
+    let count: usize = output.iter().product();
+    // A dimension of 1 in the output is not padded, and its coordinate is 0.
+    let axes: Vec<usize> = (0..output.len()).filter(|a| output[*a] != 1).collect();
+    let dims: Vec<usize> = axes.iter().map(|a| output[*a]).collect();
+    let (mut places, mut terms, mut inside) = (String::new(), Vec::new(), Vec::new());
+    for (index, a) in axes.iter().enumerate() {
+        let stride = own.strides[*a];
+        if input[*a] == output[*a] {
+            terms.push(format!("c{index} * {stride}u"));
+            continue;
+        }
+        let from = format!("i32(c{index}) - {}", begins[*a]);
+        let last = input[*a] - 1;
+        let place = match fill {
+            Fill::Value(_) => {
+                inside.push(format!("p{index} >= 0 && p{index} <= {last}"));
+                from
+            }
+            Fill::Edge => format!("clamp({from}, 0, {last})"),
+            // Mirrored at the first value and at the last, neither of which is repeated. A pad is
+            // shorter than the dimension, so once at each end is enough.
+            Fill::Reflect => format!("{last} - abs(abs({from}) - {last})"),
+        };
+        places += &format!("    let p{index} = {place};\n");
+        terms.push(format!("u32(p{index}) * {stride}u"));
+    }
+    let at = match terms.is_empty() {
+        true => "0u".to_string(),
+        false => terms.join(" + "),
+    };
+    let value = match fill {
+        // The index is only used where it is inside: elsewhere the first value is read.
+        Fill::Value(value) if !inside.is_empty() => format!(
+            "    let inside = {};\n    y[i] = select({}, x[select(0u, {at}, inside)], inside);\n",
+            inside.join(" && "),
+            literal("f32", *value)
+        ),
+        _ => format!("    y[i] = x[{at}];\n"),
+    };
+    let source = format!(
+        "{header}{decl}
+@compute @workgroup_size(64, 1, 1)
+fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
+    let i = id.y * ROW + id.x;
+    if (id.x >= ROW || i >= N) {{ return; }}
+{coordinates}{places}{value}}}
+",
+        header = constants(&[("N", count), ("ROW", ROW)], &[]),
+        decl = storage(&["x: array<f32>"], "y"),
+        coordinates = coordinates(&dims),
+    );
+    Kernel {
+        label: format!("Pad ({})", node.name),
+        source,
+        reads: vec![Operand::Value(node.inputs[0])],
+        write: node.outputs[0],
+        groups: groups(count),
+    }
+}
diff --git a/crates/compushady/src/onnx/passes/fold.rs b/crates/compushady/src/onnx/passes/fold.rs
index 9979c97..1897575 100644
--- a/crates/compushady/src/onnx/passes/fold.rs
+++ b/crates/compushady/src/onnx/passes/fold.rs
@@ -738,11 +738,6 @@ mod tests {
         let g = gathered(&[], &[-1]).unwrap();
         assert_eq!(folded(&g, "g"), (&[2][..], &Data::I64(vec![3, 6])));
         value_error(gathered(&[1], &[3]), "Gather_g");
-        let computed = model(|b| {
-            b.ints("i", &[], &[0]);
-            b.node("Gather", &["x", "i"], &["g"], &[]);
-        });
-        unsupported_error(computed, "Gather of a tensor the model computes");
     }
 
     #[test]
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index 3ba572f..bc41b67 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -5,8 +5,8 @@ use std::collections::{HashMap, HashSet};
 
 use crate::onnx::Dim;
 use crate::onnx::graph::{
-    Activation, Arithmetic, Coordinates, Data, Graph, Interpolation, Node, Op, Pool, Reduction,
-    Taps, Unary, Value, ValueId, few_dimensions,
+    Activation, Arithmetic, Coordinates, Data, Fill, Graph, Interpolation, Node, Op, Pool,
+    Reduction, Taps, Unary, Value, ValueId, few_dimensions,
 };
 use crate::onnx::passes::{fold, resize};
 use crate::onnx::view::View;
@@ -600,6 +600,88 @@ fn resized(
     Ok(Outcome::Becomes(op, vec![node.inputs[0]], sizes))
 }
 
+/// A Pad as a `Padded`, or an `Identity` when it adds nothing.
+fn padded(
+    graph: &Graph,
+    node: &Node,
+    input: &[usize],
+    mut fill: Fill,
+    pads: Option<&[i64]>,
+) -> Result<Outcome> {
+    let pads = match pads {
+        Some(pads) => pads,
+        None => numbers(graph, node, 1, "pads")?.ok_or_else(|| invalid(node, "no pads"))?,
+    };
+    if let (Fill::Value(value), Some(id)) = (&mut fill, given(graph, node, 2)) {
+        *value = match &graph.values[id].data {
+            Some(Data::F32(data)) if data.len() == 1 && data[0].is_finite() => data[0],
+            Some(Data::F32(data)) if data.len() == 1 => {
+                return Err(unsupported(node, format!("Pad with {}", data[0])));
+            }
+            Some(_) => return Err(invalid(node, "a value to pad with that is not one float")),
+            None => {
+                return Err(unsupported(node, "Pad with a value the model computes"));
+            }
+        };
+    }
+    let axes: Vec<usize> = match numbers(graph, node, 3, "axes")? {
+        None => (0..input.len()).collect(),
+        Some(axes) => axes
+            .iter()
+            .map(|a| axis(node, *a, input.len()))
+            .collect::<Result<_>>()?,
+    };
+    if axes.len().checked_mul(2) != Some(pads.len()) {
+        return Err(invalid(
+            node,
+            format!("{} pads for {} axes", pads.len(), axes.len()),
+        ));
+    }
+    let (mut begins, mut shape) = (vec![0; input.len()], input.to_vec());
+    let mut seen = vec![false; input.len()];
+    for (index, a) in axes.iter().enumerate() {
+        if std::mem::replace(&mut seen[*a], true) {
+            return Err(invalid(node, format!("axis {a} twice")));
+        }
+        let pad = |value: i64| {
+            usize::try_from(value).map_err(|_| unsupported(node, format!("Pad by {value}")))
+        };
+        let (begin, end) = (pad(pads[index])?, pad(pads[axes.len() + index])?);
+        // Further than that it would have to turn round again.
+        if fill == Fill::Reflect && begin.max(end) >= input[*a].max(1) {
+            return Err(unsupported(
+                node,
+                format!(
+                    "Pad reflecting {} positions of a dimension of {}",
+                    begin.max(end),
+                    input[*a]
+                ),
+            ));
+        }
+        begins[*a] = begin;
+        shape[*a] = begin
+            .checked_add(end)
+            .and_then(|added| added.checked_add(input[*a]))
+            .ok_or_else(|| invalid(node, "the output is too large"))?;
+    }
+    if shape == input {
+        return Ok(reshaped(node, shape));
+    }
+    let op = Op::Padded { fill, begins };
+    Ok(Outcome::Becomes(op, vec![node.inputs[0]], shape))
+}
+
+/// The positions of `at` as the first of them and the distance between neighbours, when that is
+/// the same for all.
+fn evenly(at: &[usize]) -> Option<(i64, i64)> {
+    let place = |index: usize| at.get(index).map_or(0, |p| *p as i64);
+    let (first, step) = (place(0), if at.len() > 1 { place(1) - place(0) } else { 0 });
+    let even = at
+        .windows(2)
+        .all(|pair| pair[1] as i64 - pair[0] as i64 == step);
+    even.then_some((first, step))
+}
+
 /// The node reads its first input through `view`, or is that input when this changes nothing.
 fn viewing(node: &Node, input: &[usize], (view, shape): (View, Vec<usize>)) -> Outcome {
     let op = if view.is_whole(&shape, input) {
@@ -1062,9 +1144,6 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return Ok(Outcome::Constant(vec![end - start], Data::I64(data)));
         }
         Op::Gather { axis: a } => {
-            let Some(data) = &graph.values[node.inputs[0]].data else {
-                return Err(unsupported(node, "Gather of a tensor the model computes"));
-            };
             let indices = integers(node.inputs[1])
                 .ok_or_else(|| unsupported(node, "indices that are not constant integers"))?;
             let a = axis(node, *a, input.len())?;
@@ -1072,8 +1151,10 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             shape.extend_from_slice(shape_of(node.inputs[1])?);
             shape.extend_from_slice(&input[a + 1..]);
             // The indices are all resolved, also when they pick nothing.
+            let data = graph.values[node.inputs[0]].data.as_ref();
             let resolved = product(node, shape_of(node.inputs[1])?)?;
-            bounded(node, product(node, &shape)?.max(resolved), left)?;
+            let picked = product(node, &shape)?;
+            bounded(node, data.map_or(resolved, |_| picked.max(resolved)), left)?;
             let at = indices
                 .iter()
                 .map(|index| {
@@ -1082,6 +1163,23 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
                     })
                 })
                 .collect::<Result<Vec<_>>>()?;
+            let Some(data) = data else {
+                let Some((first, step)) = evenly(&at) else {
+                    return Err(unsupported(
+                        node,
+                        "Gather of a tensor the model computes, by indices that are not evenly spaced",
+                    ));
+                };
+                let own = View::of(input);
+                let mut strides = own.strides[..a].to_vec();
+                let picks = View::of(shape_of(node.inputs[1])?);
+                // No product of these passes the size of the input, unless there is no element.
+                let stride = own.strides[a].saturating_mul(step);
+                strides.extend(picks.strides.iter().map(|s| s.saturating_mul(stride)));
+                strides.extend_from_slice(&own.strides[a + 1..]);
+                let offset = own.strides[a].saturating_mul(first);
+                return Ok(viewing(node, input, (View { offset, strides }, shape)));
+            };
             let picked = fold::gather(input, data, a, &at)
                 .ok_or_else(|| invalid(node, "constants that do not fit their shapes"))?;
             return Ok(Outcome::Constant(shape, picked));
@@ -1230,6 +1328,10 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return resized(graph, node, input, rules, axes.as_deref(), left);
         }
         Op::Sample { .. } => unreachable!("only this pass makes samples"),
+        Op::Pad { fill, pads } => {
+            return padded(graph, node, input, *fill, pads.as_deref());
+        }
+        Op::Padded { .. } => unreachable!("only this pass makes pads"),
         Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
     };
@@ -1300,7 +1402,11 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
         let output = node.outputs[0];
         // Asked before the outcome, which replaces the operator.
         let resizes = matches!(node.op, Op::Resize { .. });
-        let gathers = matches!(node.op, Op::Gather { .. });
+        let indices = match (&node.op, &node.inputs[..]) {
+            (Op::Gather { .. }, [_, at]) => graph.values[*at].shape.as_deref().and_then(count),
+            _ => None,
+        };
+        let indices = indices.unwrap_or(0);
         let (shape, constant) = match node_outcome(graph, &node, MOST_FOLDED - folded)? {
             Outcome::Constant(shape, data) => (shape, Some(data)),
             Outcome::Becomes(op, inputs, shape) => {
@@ -1320,15 +1426,13 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
             None => fold_node(graph, &node, &shape, MOST_FOLDED - folded)?,
         };
         if let Some(data) = constant {
-            folded += match gathers {
-                true => count.max(graph.shape(node.inputs[1]).iter().product()),
-                false => count,
-            };
+            folded += count.max(indices);
             graph.values[output].shape = Some(shape);
             graph.values[output].data = Some(data);
             computed.insert(output);
             continue;
         }
+        folded += indices;
         reads_floats(graph, &node)?;
         if shape.contains(&0) {
             return Err(unsupported(&node, "an output with no elements"));
@@ -2725,6 +2829,126 @@ mod tests {
         unsupported_error(none("ReduceL2"), "ReduceL2 over no axes");
     }
 
+    #[test]
+    fn a_gather_of_evenly_spaced_indices_is_a_view() {
+        let of = |axis: i64, dims: &[i64], at: &[i64]| {
+            let mut b = ModelBuilder::new(13);
+            b.input("x", &[2, 10, 3]).output("y", &[-1]);
+            b.ints("i", dims, at);
+            b.node("Gather", &["x", "i"], &["y"], &[Attr::Int("axis", axis)]);
+            graph(&b, &[])
+        };
+        let check = |g: crate::Result<Graph>, shape: &[usize], offset: i64, strides: &[i64]| {
+            let g = g.unwrap();
+            assert_eq!(shape_of(&g, "y"), shape);
+            let Op::View(view) = &g.nodes[0].op else {
+                panic!("not a view")
+            };
+            assert_eq!((view.offset, &view.strides[..]), (offset, strides));
+            assert_eq!(g.nodes[0].inputs.len(), 1);
+        };
+        // One index takes its dimension away; a list of one does not.
+        check(of(1, &[], &[-4]), &[2, 3], 18, &[30, 1]);
+        check(of(1, &[1], &[6]), &[2, 1, 3], 18, &[30, 0, 1]);
+        check(
+            of(1, &[2, 2], &[9, 7, 5, 3]),
+            &[2, 2, 2, 3],
+            27,
+            &[30, -12, -6, 1],
+        );
+        check(of(-1, &[2], &[1, 1]), &[2, 10, 2], 1, &[30, 3, 0]);
+        let whole = of(0, &[2], &[0, 1]).unwrap();
+        assert!(matches!(whole.nodes[0].op, Op::Identity));
+        unsupported_error(of(1, &[3], &[0, 1, 3]), "not evenly spaced");
+        value_error(of(1, &[1], &[10]), "index 10");
+        unsupported_error(of(1, &[0], &[]), "no elements");
+    }
+
+    #[test]
+    fn a_pad_takes_its_numbers_from_attributes_or_inputs() {
+        // `x` is [1, 4, 3]; "p" the pads, "v" the value, "a" the axes.
+        let of = |opset: i64, inputs: &[&str], pads: &[i64], attrs: &[Attr]| {
+            let mut b = ModelBuilder::new(opset);
+            b.input("x", &[1, 4, 3]).output("y", &[-1]);
+            b.ints("p", &[pads.len() as i64], pads);
+            b.floats("v", &[], &[2.5]).ints("a", &[2], &[-1, 1]);
+            b.floats("low", &[], &[f32::NEG_INFINITY])
+                .floats("two", &[2], &[0.0; 2]);
+            b.node("Pad", inputs, &["y"], attrs);
+            graph(&b, &[])
+        };
+        let check = |g: crate::Result<Graph>, shape: &[usize], fill: Fill, begins: &[usize]| {
+            let g = g.unwrap();
+            assert_eq!(shape_of(&g, "y"), shape);
+            let Op::Padded {
+                fill: found,
+                begins: at,
+            } = &g.nodes[0].op
+            else {
+                panic!("not padded")
+            };
+            assert_eq!((*found, &at[..]), (fill, begins));
+            assert_eq!(g.nodes[0].inputs.len(), 1);
+        };
+        let pads = [0i64, 1, 0, 0, 2, 5];
+        let old = [Attr::Ints("pads", &pads), Attr::Float("value", 1.5)];
+        check(
+            of(7, &["x"], &[], &old),
+            &[1, 7, 8],
+            Fill::Value(1.5),
+            &[0, 1, 0],
+        );
+        check(
+            of(13, &["x", "p"], &pads, &[]),
+            &[1, 7, 8],
+            Fill::Value(0.0),
+            &[0, 1, 0],
+        );
+        check(
+            of(13, &["x", "p", "v"], &pads, &[]),
+            &[1, 7, 8],
+            Fill::Value(2.5),
+            &[0, 1, 0],
+        );
+        let reflect = [Attr::Str("mode", "reflect")];
+        let by_axes = of(18, &["x", "p", "", "a"], &[2, 3, 0, 1], &reflect);
+        check(by_axes, &[1, 8, 5], Fill::Reflect, &[0, 3, 2]);
+        let edge = [Attr::Str("mode", "edge")];
+        check(
+            of(13, &["x", "p"], &pads, &edge),
+            &[1, 7, 8],
+            Fill::Edge,
+            &[0, 1, 0],
+        );
+        let none = of(13, &["x", "p"], &[0; 6], &[]).unwrap();
+        assert!(matches!(none.nodes[0].op, Op::Identity));
+
+        value_error(of(13, &["x", "p"], &[1; 5], &[]), "5 pads for 3 axes");
+        value_error(of(13, &["x"], &[], &[]), "no pads");
+        value_error(of(7, &["x"], &[], &[]), "no pads");
+        unsupported_error(of(13, &["x", "x"], &[], &[]), "pads that are not");
+        unsupported_error(of(13, &["x", "p"], &[0, -1, 0, 0, 0, 0], &[]), "Pad by -1");
+        unsupported_error(
+            of(13, &["x", "p"], &[0, 4, 0, 0, 0, 0], &reflect),
+            "Pad reflecting 4",
+        );
+        unsupported_error(of(13, &["x", "p", "low"], &pads, &[]), "Pad with -inf");
+        unsupported_error(
+            of(13, &["x", "p", "x"], &pads, &[]),
+            "a value the model computes",
+        );
+        value_error(of(13, &["x", "p", "two"], &pads, &[]), "not one float");
+        value_error(of(13, &["x", "p"], &[i64::MAX; 6], &[]), "Pad_y");
+        unsupported_error(
+            of(19, &["x", "p"], &pads, &[Attr::Str("mode", "wrap")]),
+            "mode wrap",
+        );
+        value_error(
+            of(13, &["x", "p"], &pads, &[Attr::Str("mode", "wrap")]),
+            "unknown mode",
+        );
+    }
+
     #[test]
     fn softmax_takes_any_axis_and_shape() {
         let softmax = |opset: i64, x: &[i64], attrs: &[Attr]| {
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index ee4cc84..fa25843 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -1003,6 +1003,63 @@ fn transpose_slice_split_expand() {
     });
 }
 
+#[test]
+fn gather_of_a_computed_tensor() {
+    let x = ramp(2 * 5 * 3, 0.1);
+    let mut b = ModelBuilder::new(13);
+    b.input("x", &[2, 5, 3])
+        .output("y", &[2, 3])
+        .output("z", &[2, 2, 3]);
+    b.ints("i", &[], &[-2]).ints("j", &[2], &[4, 1]);
+    b.node("Gather", &["x", "i"], &["y"], &[Attr::Int("axis", 1)]);
+    b.node("Gather", &["x", "j"], &["z"], &[Attr::Int("axis", 1)]);
+    let rows = |rows: &[usize]| -> Vec<f32> {
+        (0..2)
+            .flat_map(|n| rows.iter().map(move |r| (n * 5 + r) * 3))
+            .flat_map(|first| x[first..first + 3].to_vec())
+            .collect()
+    };
+    run(&b, Options::default, &x, "y", |actual, _| {
+        close(actual, &rows(&[3]))
+    });
+    run(&b, Options::default, &x, "z", |actual, _| {
+        close(actual, &rows(&[4, 1]))
+    });
+}
+
+#[test]
+fn pads_of_every_mode() {
+    let x = ramp(2 * 3 * 4, 0.1);
+    let at = |c: usize, h: i64, w: i64| x[(c * 3 + h as usize) * 4 + w as usize];
+    // Where a position before the start or past the end is read from.
+    let mirror = |p: i64, size: i64| (size - 1) - (p.abs() - (size - 1)).abs();
+    for mode in ["constant", "edge", "reflect"] {
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[2, 3, 4]).output("y", &[2, 6, 9]);
+        b.ints("p", &[6], &[0, 2, 3, 0, 1, 2])
+            .floats("v", &[], &[-7.5]);
+        let inputs = if mode == "constant" {
+            &["x", "p", "v"][..]
+        } else {
+            &["x", "p"]
+        };
+        b.node("Pad", inputs, &["y"], &[Attr::Str("mode", mode)]);
+        let mut y = Vec::new();
+        for i in 0..2 * 6 * 9 {
+            let (c, h, w) = (i / 54, (i / 9 % 6) as i64 - 2, (i % 9) as i64 - 3);
+            y.push(match mode {
+                "constant" if !(0..3).contains(&h) || !(0..4).contains(&w) => -7.5,
+                "reflect" => at(c, mirror(h, 3), mirror(w, 4)),
+                _ => at(c, h.clamp(0, 2), w.clamp(0, 3)),
+            });
+        }
+        run(&b, Options::default, &x, "y", |actual, shape| {
+            assert_eq!(shape, [2, 6, 9]);
+            close(actual, &y);
+        });
+    }
+}
+
 #[test]
 fn concat_on_the_last_axis() {
     let parts = [
````

Refused: negative pads, `wrap`, a reflection as long as the dimension or longer, a fill that is not finite, indices that are not evenly spaced. No kernel sees an empty tensor: inputs and outputs of size 0 are refused before.

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 246 and 56 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: Pad, and Gather of a computed tensor"
```

---

### Task 6: If with a constant condition

Exporters write an If where a Squeeze depends on a shape. With fixed shapes the condition is a constant, so the shape pass puts the nodes of the branch it takes in its place.

**Files:**
- Modify: `crates/compushady/src/onnx/graph.rs`
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`
- Modify: `crates/compushady/src/onnx/passes/shapes.rs`
- Modify: `crates/compushady/src/onnx/proto.rs`
- Modify: `crates/compushady/src/onnx/testing.rs`

**Interfaces:**
- Consumes: `Values`, `lower`, `check_form` in `graph.rs`; the parser in `proto.rs`.
- Produces: `AttributeProto::g: Option<Box<GraphProto>>`, `AttributeType::Graph`, `Op::If { then_branch: Branch, else_branch: Branch }`, `Branch { nodes, outputs }`; in the tests `Attr::Graph(name, &ModelBuilder)`.

- [ ] **Step 1: Write the failing tests.** Save the diff of Step 3 to a file outside the repository. Apply its part of `testing.rs` (`git apply --include=crates/compushady/src/onnx/testing.rs FILE`) and, by hand, the test `an_if_of_a_constant_is_the_branch_it_takes` with its helper `conditional` in the `tests` module of `shapes.rs`. Before Step 3, take the test out again, so that the diff applies (`git checkout` the two files).

- [ ] **Step 2: Run them to see them fail** (with the variables of "Global Constraints"):

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
```

Expected: `an_if_of_a_constant_is_the_branch_it_takes` fails: `If` is among the unsupported operators.

- [ ] **Step 3: Write the rest.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/graph.rs b/crates/compushady/src/onnx/graph.rs
index d2c676a..b3da21e 100644
--- a/crates/compushady/src/onnx/graph.rs
+++ b/crates/compushady/src/onnx/graph.rs
@@ -4,7 +4,7 @@ use std::cell::Cell;
 use std::collections::{BTreeMap, HashMap, HashSet};
 use std::sync::{Arc, OnceLock};
 
-use super::proto::{self, AttributeProto, AttributeType, ModelProto, NodeProto};
+use super::proto::{self, AttributeProto, AttributeType, GraphProto, ModelProto, NodeProto};
 use super::view::View;
 use super::{Dim, ElementType};
 use crate::{Error, Result};
@@ -293,6 +293,11 @@ pub(crate) enum Op {
     Unsqueeze {
         axes: Option<Vec<i64>>,
     },
+    /// The nodes of one branch take its place in the shape pass, where the condition is known.
+    If {
+        then_branch: Branch,
+        else_branch: Branch,
+    },
     /// The output's coordinates read the input through this.
     View(View),
     /// As the file gives it, until the shape pass makes it a `Sample` or an `Identity`. The
@@ -312,6 +317,13 @@ pub(crate) enum Op {
     },
 }
 
+/// One graph of an If. Its values are among those of the graph around it.
+pub(crate) struct Branch {
+    pub nodes: Vec<Node>,
+    /// What the outputs of the If are, in order.
+    pub outputs: Vec<ValueId>,
+}
+
 pub(crate) struct SliceAttrs {
     pub starts: Vec<i64>,
     pub ends: Vec<i64>,
@@ -401,6 +413,7 @@ const SUPPORTED: &[&str] = &[
     "ConstantOfShape",
     "EyeLike",
     "Resize",
+    "If",
     "Constant",
 ];
 
@@ -748,7 +761,9 @@ const MOST_TAKEN: usize = 4;
 const MORE_TAKEN: usize = 1 << 22;
 
 /// The values of a graph under construction, by name.
-struct Values {
+struct Values<'r> {
+    /// The names that a node or an output reads.
+    read: HashSet<&'r str>,
     values: Vec<Value>,
     ids: HashMap<String, ValueId>,
     /// The floats that `floats` has given so far, and the most it may.
@@ -756,7 +771,7 @@ struct Values {
     most_taken: usize,
 }
 
-impl Values {
+impl Values<'_> {
     fn id_of(&mut self, name: &str) -> ValueId {
         if let Some(id) = self.ids.get(name) {
             return *id;
@@ -915,6 +930,88 @@ fn positive(node: &NodeProto, value: i64, what: &str) -> Result<usize> {
         .ok_or_else(|| invalid(node, format!("{what} is {value}")))
 }
 
+/// The graphs of an If; none for another operator.
+fn branches<'n, 'a>(node: &'n NodeProto<'a>) -> impl Iterator<Item = &'n GraphProto<'a>> {
+    let graphs = node.attributes.iter().filter_map(|a| a.g.as_deref());
+    graphs.filter(|_| node.op_type == "If")
+}
+
+/// Whether nothing reads this constant, whose type we do not read.
+fn skipped(table: &Values, tensor: &proto::TensorProto, name: &str) -> bool {
+    !is_readable(tensor.data_type) && !table.read.contains(name)
+}
+
+/// Puts the initializers of `graph` in the table. Returns their names.
+fn initializers<'a>(graph: &GraphProto<'a>, table: &mut Values) -> Result<HashSet<&'a str>> {
+    // The passes and the kernels take a value to have one writer.
+    let mut constants = HashSet::new();
+    for tensor in &graph.initializers {
+        if !constants.insert(tensor.name) {
+            return Err(Error::Value(format!(
+                "ONNX model has two initializers named {:?}",
+                tensor.name
+            )));
+        }
+        if !skipped(table, tensor, tensor.name) {
+            table.constant(tensor, tensor.name)?;
+        }
+    }
+    Ok(constants)
+}
+
+/// Adds the outputs of the nodes to `written`, which has those of nothing else twice.
+fn outputs_of<'a>(nodes: &[NodeProto<'a>], written: &mut HashSet<&'a str>) -> Result<()> {
+    for node in nodes {
+        // The first output is the one every operator here must have, but for Split, any of
+        // whose outputs may be left out; an empty name omits one.
+        if node.op_type == "Split" {
+            if node.outputs.iter().all(|name| name.is_empty()) {
+                return Err(invalid(node, "no outputs"));
+            }
+        } else if node.outputs.first().is_none_or(|name| name.is_empty()) {
+            return Err(invalid(node, "no first output"));
+        }
+        for name in node.outputs.iter().filter(|name| !name.is_empty()) {
+            if !written.insert(name) {
+                return Err(invalid(
+                    node,
+                    format!(
+                        "writes {name:?}, which is already an input, a constant or the output of a node"
+                    ),
+                ));
+            }
+        }
+    }
+    Ok(())
+}
+
+/// Puts the Constant nodes in the table: before the other nodes, whose attributes some are.
+fn constant_nodes(nodes: &[NodeProto], opset: i64, table: &mut Values) -> Result<()> {
+    for node in nodes.iter().filter(|n| n.op_type == "Constant") {
+        check_form(node, opset)?;
+        let given = value_of(node)?;
+        if let Some((shape, data)) = listed_constant(node, given, opset)? {
+            let id = table.id_of(node.outputs[0]);
+            table.values[id].shape = Some(shape);
+            table.values[id].data = Some(data);
+            continue;
+        }
+        let value = Attrs(node).find("value", AttributeType::Tensor)?;
+        let value = value.ok_or_else(|| {
+            Error::Unsupported(format!(
+                "ONNX node {:?}: a Constant given by {} (only by a tensor or numbers)",
+                node.name, given.name
+            ))
+        })?;
+        let tensor = value.t.as_ref();
+        let tensor = tensor.ok_or_else(|| invalid(node, "value holds no tensor"))?;
+        if !skipped(table, tensor, node.outputs[0]) {
+            table.constant(tensor, node.outputs[0])?;
+        }
+    }
+    Ok(())
+}
+
 pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
     let opset = model.opset;
     if opset < OLDEST_OPSET {
@@ -928,7 +1025,9 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         )));
     }
     let mut unsupported: BTreeMap<(String, i64), Vec<&str>> = BTreeMap::new();
-    for node in &model.graph.nodes {
+    let nodes = &model.graph.nodes;
+    let inner = || nodes.iter().flat_map(branches);
+    for node in nodes.iter().chain(inner().flat_map(|g| &g.nodes)) {
         if !SUPPORTED.contains(&node.op_type) || !proto::is_default(node.domain) {
             let nodes = unsupported.entry(model.operator(node)).or_default();
             nodes.push(&node.name);
@@ -950,33 +1049,19 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         )));
     }
 
+    // A constant of a type we do not read only matters if something reads it.
+    let read = (nodes.iter().chain(inner().flat_map(|g| &g.nodes)))
+        .flat_map(|n| n.inputs.iter().copied())
+        .chain(model.graph.outputs.iter().map(|o| o.name))
+        .chain(inner().flat_map(|g| g.outputs.iter().map(|o| o.name)));
     let mut table = Values {
+        read: read.collect(),
         values: Vec::new(),
         ids: HashMap::new(),
         taken: Cell::new(0),
         most_taken: 0,
     };
-    // A constant of a type we do not read only matters if something reads it.
-    let read: HashSet<&str> = (model.graph.nodes.iter())
-        .flat_map(|n| n.inputs.iter().copied())
-        .chain(model.graph.outputs.iter().map(|o| o.name))
-        .collect();
-    let skipped =
-        |tensor: &proto::TensorProto, name| !is_readable(tensor.data_type) && !read.contains(name);
-    // The passes and the kernels take a value to have one writer.
-    let mut constants = HashSet::new();
-    for tensor in &model.graph.initializers {
-        if !constants.insert(tensor.name) {
-            return Err(Error::Value(format!(
-                "ONNX model has two initializers named {:?}",
-                tensor.name
-            )));
-        }
-        if !skipped(tensor, tensor.name) {
-            table.constant(tensor, tensor.name)?;
-        }
-    }
-
+    let constants = initializers(&model.graph, &mut table)?;
     let mut written = constants.clone();
     let mut inputs = Vec::new();
     for input in &model.graph.inputs {
@@ -1005,50 +1090,8 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
         }
     }
 
-    for node in &model.graph.nodes {
-        // The first output is the one every operator here must have, but for Split, any of
-        // whose outputs may be left out; an empty name omits one.
-        if node.op_type == "Split" {
-            if node.outputs.iter().all(|name| name.is_empty()) {
-                return Err(invalid(node, "no outputs"));
-            }
-        } else if node.outputs.first().is_none_or(|name| name.is_empty()) {
-            return Err(invalid(node, "no first output"));
-        }
-        for name in node.outputs.iter().filter(|name| !name.is_empty()) {
-            if !written.insert(name) {
-                return Err(invalid(
-                    node,
-                    format!(
-                        "writes {name:?}, which is already an input, a constant or the output of a node"
-                    ),
-                ));
-            }
-        }
-    }
-    // Before the other nodes, whose attributes some constants are.
-    for node in model.graph.nodes.iter().filter(|n| n.op_type == "Constant") {
-        check_form(node, opset)?;
-        let given = value_of(node)?;
-        if let Some((shape, data)) = listed_constant(node, given, opset)? {
-            let id = table.id_of(node.outputs[0]);
-            table.values[id].shape = Some(shape);
-            table.values[id].data = Some(data);
-            continue;
-        }
-        let value = Attrs(node).find("value", AttributeType::Tensor)?;
-        let value = value.ok_or_else(|| {
-            Error::Unsupported(format!(
-                "ONNX node {:?}: a Constant given by {} (only by a tensor or numbers)",
-                node.name, given.name
-            ))
-        })?;
-        let tensor = value.t.as_ref();
-        let tensor = tensor.ok_or_else(|| invalid(node, "value holds no tensor"))?;
-        if !skipped(tensor, node.outputs[0]) {
-            table.constant(tensor, node.outputs[0])?;
-        }
-    }
+    outputs_of(nodes, &mut written)?;
+    constant_nodes(nodes, opset, &mut table)?;
     let floats = table.values.iter().map(|value| match &value.data {
         Some(Data::F32(data)) => data.len(),
         _ => 0,
@@ -1056,13 +1099,90 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
     let floats: usize = floats.sum();
     table.most_taken = floats.saturating_mul(MOST_TAKEN).saturating_add(MORE_TAKEN);
 
+    let nodes = lower_nodes(nodes, opset, &mut table)?;
+    let outputs = model
+        .graph
+        .outputs
+        .iter()
+        .map(|o| table.id_of(o.name))
+        .collect();
+    Ok(Graph {
+        values: table.values,
+        nodes,
+        inputs,
+        outputs,
+    })
+}
+
+/// An If with the nodes of its two graphs, which can read the values around them.
+fn conditional(node: &NodeProto, opset: i64, table: &mut Values) -> Result<Node> {
+    let condition = match node.inputs[..] {
+        [name] if !name.is_empty() => table.id_of(name),
+        _ => return Err(invalid(node, "no condition")),
+    };
+    let mut branch = |name: &str| -> Result<Branch> {
+        let graph = Attrs(node).find(name, AttributeType::Graph)?;
+        let graph = graph.and_then(|a| a.g.as_deref());
+        let graph = graph.ok_or_else(|| invalid(node, format!("no {name}")))?;
+        if graph.outputs.len() != node.outputs.len() {
+            return Err(invalid(
+                node,
+                format!(
+                    "{name} has {} outputs, the node {}",
+                    graph.outputs.len(),
+                    node.outputs.len()
+                ),
+            ));
+        }
+        if graph.nodes.iter().any(|inner| inner.op_type == "If") {
+            return Err(Error::Unsupported(format!(
+                "ONNX node {:?}: an If inside {name}",
+                node.name
+            )));
+        }
+        // Its own names are not seen outside it: the other branch may have the same ones.
+        let mut own: HashSet<&str> = graph.initializers.iter().map(|t| t.name).collect();
+        outputs_of(&graph.nodes, &mut own)?;
+        if let Some(name) = own.iter().find(|name| table.ids.contains_key(**name)) {
+            return Err(invalid(
+                node,
+                format!("{name:?} is a value of the graph around it too"),
+            ));
+        }
+        initializers(graph, table)?;
+        constant_nodes(&graph.nodes, opset, table)?;
+        let nodes = lower_nodes(&graph.nodes, opset, table)?;
+        let outputs = graph.outputs.iter().map(|o| table.id_of(o.name)).collect();
+        for name in own {
+            table.ids.remove(name);
+        }
+        Ok(Branch { nodes, outputs })
+    };
+    let op = Op::If {
+        then_branch: branch("then_branch")?,
+        else_branch: branch("else_branch")?,
+    };
+    Ok(Node {
+        name: short_name(&node.name),
+        op,
+        inputs: vec![condition],
+        outputs: node.outputs.iter().map(|name| table.id_of(name)).collect(),
+    })
+}
+
+/// The nodes other than the Constant ones, which are in the table already.
+fn lower_nodes(protos: &[NodeProto], opset: i64, table: &mut Values) -> Result<Vec<Node>> {
     let mut nodes = Vec::new();
-    for node in model.graph.nodes.iter().filter(|n| n.op_type != "Constant") {
+    for node in protos.iter().filter(|n| n.op_type != "Constant") {
         check_form(node, opset)?;
+        if node.op_type == "If" {
+            nodes.push(conditional(node, opset, table)?);
+            continue;
+        }
         let attrs = Attrs(node);
         let all: Vec<ValueId> = node.inputs.iter().map(|name| table.id_of(name)).collect();
         let outputs: Vec<ValueId> = node.outputs.iter().map(|name| table.id_of(name)).collect();
-        let values = &table;
+        let values = &*table;
         let first = || {
             all.first()
                 .copied()
@@ -1599,19 +1719,7 @@ pub(crate) fn lower(model: &ModelProto) -> Result<Graph> {
             outputs: vec![outputs[0]],
         });
     }
-
-    let outputs = model
-        .graph
-        .outputs
-        .iter()
-        .map(|o| table.id_of(o.name))
-        .collect();
-    Ok(Graph {
-        values: table.values,
-        nodes,
-        inputs,
-        outputs,
-    })
+    Ok(nodes)
 }
 
 #[cfg(test)]
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index b053b78..47550f9 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -441,6 +441,7 @@ pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
         | Op::ConstantOfShape { .. }
         | Op::EyeLike { .. }
         | Op::Equal
+        | Op::If { .. }
         | Op::Squeeze { .. }
         | Op::Unsqueeze { .. } => {
             return Err(Error::Unsupported(format!(
diff --git a/crates/compushady/src/onnx/passes/shapes.rs b/crates/compushady/src/onnx/passes/shapes.rs
index bc41b67..d73cc88 100644
--- a/crates/compushady/src/onnx/passes/shapes.rs
+++ b/crates/compushady/src/onnx/passes/shapes.rs
@@ -186,6 +186,37 @@ fn broadcast(node: &Node, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
         .collect()
 }
 
+/// The nodes of the branch an If takes, and the ones that give its outputs their values.
+fn taken(graph: &Graph, node: Node) -> Result<Vec<Node>> {
+    let condition = match &graph.values[node.inputs[0]].data {
+        Some(Data::Bool(data)) if data.len() == 1 => data[0],
+        Some(_) => return Err(invalid(&node, "a condition that is not one boolean")),
+        None => return Err(unsupported(&node, "If of a condition the model computes")),
+    };
+    let Op::If {
+        then_branch,
+        else_branch,
+    } = node.op
+    else {
+        unreachable!("only an If has branches")
+    };
+    let branch = if condition { then_branch } else { else_branch };
+    let mut nodes = branch.nodes;
+    // An output may be left out, but for the first.
+    let outputs = branch.outputs.into_iter().zip(node.outputs);
+    nodes.extend(
+        outputs
+            .filter(|(_, output)| !graph.values[*output].name.is_empty())
+            .map(|(value, output)| Node {
+                name: node.name.clone(),
+                op: Op::Identity,
+                inputs: vec![value],
+                outputs: vec![output],
+            }),
+    );
+    Ok(nodes)
+}
+
 /// Input `index`, unless the node omits it.
 fn given(graph: &Graph, node: &Node, index: usize) -> Option<ValueId> {
     node.inputs
@@ -1332,6 +1363,7 @@ fn node_outcome(graph: &Graph, node: &Node, left: usize) -> Result<Outcome> {
             return padded(graph, node, input, *fill, pads.as_deref());
         }
         Op::Padded { .. } => unreachable!("only this pass makes pads"),
+        Op::If { .. } => unreachable!("its branch has taken its place"),
         Op::Block { .. } => unreachable!("only this pass makes blocks"),
         Op::View(_) => unreachable!("only this pass makes views"),
     };
@@ -1397,7 +1429,14 @@ pub(crate) fn infer(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result
     let mut computed = HashSet::new();
     let mut folded = 0;
     let mut kept = Vec::with_capacity(graph.nodes.len());
-    for mut node in std::mem::take(&mut graph.nodes) {
+    // The next one last: the nodes of a branch take the place of its If.
+    let mut waiting = std::mem::take(&mut graph.nodes);
+    waiting.reverse();
+    while let Some(mut node) = waiting.pop() {
+        if matches!(node.op, Op::If { .. }) {
+            waiting.extend(taken(graph, node)?.into_iter().rev());
+            continue;
+        }
         folded += float_operand(graph, &mut node, &mut converted, MOST_FOLDED - folded)?;
         let output = node.outputs[0];
         // Asked before the outcome, which replaces the operator.
@@ -2949,6 +2988,92 @@ mod tests {
         );
     }
 
+    /// `If(c)` of `x: [1, 4]`: [4] with a Squeeze whose axis is a constant of the branch, or x.
+    fn conditional(condition: &str, change: impl Fn(&mut ModelBuilder)) -> crate::Result<Graph> {
+        let mut then_branch = ModelBuilder::new(13);
+        then_branch.output("out", &[4]).ints("axis", &[1], &[0]);
+        then_branch.node("Relu", &["x"], &["r"], &[]);
+        then_branch.node("Squeeze", &["r", "axis"], &["out"], &[]);
+        // The same names as the other's: neither sees the other.
+        let mut else_branch = ModelBuilder::new(13);
+        else_branch.output("out", &[1, 4]);
+        else_branch.node("Identity", &["x"], &["out"], &[]);
+        change(&mut else_branch);
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1, 4]).output("y", &[-1]);
+        b.ints("s", &[1], &[1]).ints("one", &[1], &[1]);
+        b.bools("no", &[], &[false]).bools("two", &[2], &[true; 2]);
+        b.node("Equal", &["s", "one"], &["yes"], &[]);
+        let branches = [
+            Attr::Typed(5, &Attr::Graph("then_branch", &then_branch)),
+            Attr::Graph("else_branch", &else_branch),
+        ];
+        b.node("If", &[condition], &["v"], &branches);
+        b.node("Tanh", &["v"], &["y"], &[]);
+        graph(&b, &[])
+    }
+
+    #[test]
+    fn an_if_of_a_constant_is_the_branch_it_takes() {
+        let g = conditional("yes", |_| {}).unwrap();
+        assert_eq!(shape_of(&g, "y"), [4]);
+        assert_eq!(g.nodes.len(), 4, "Relu, two that move nothing, Tanh");
+        assert!(matches!(g.nodes[0].op, Op::Unary(_)));
+        let g = conditional("no", |_| {}).unwrap();
+        assert_eq!(shape_of(&g, "y"), [1, 4]);
+        assert_eq!(g.nodes.len(), 3);
+
+        unsupported_error(conditional("x", |_| {}), "a condition the model computes");
+        value_error(conditional("two", |_| {}), "not one boolean");
+        value_error(conditional("one", |_| {}), "not one boolean");
+        value_error(conditional("", |_| {}), "no condition");
+        let more = |b: &mut ModelBuilder| {
+            b.output("more", &[1]);
+        };
+        value_error(
+            conditional("yes", more),
+            "else_branch has 2 outputs, the node 1",
+        );
+        let nested = |b: &mut ModelBuilder| {
+            b.node("If", &["no"], &["z"], &[]);
+        };
+        unsupported_error(conditional("yes", nested), "an If inside else_branch");
+        let unknown = |b: &mut ModelBuilder| {
+            b.node("Cosh", &["x"], &["z"], &[]);
+        };
+        unsupported_error(conditional("yes", unknown), "nodes Cosh_z");
+        let twice = |b: &mut ModelBuilder| {
+            b.node("Relu", &["x"], &["out"], &[]);
+        };
+        value_error(conditional("yes", twice), "already an input");
+        let shadow = |b: &mut ModelBuilder| {
+            b.node("Relu", &["x"], &["one"], &[]);
+        };
+        value_error(conditional("yes", shadow), "the graph around it");
+        // What a branch names is not there after it.
+        let mut b = ModelBuilder::new(13);
+        let mut branch = ModelBuilder::new(13);
+        branch
+            .output("out", &[1])
+            .node("Relu", &["x"], &["out"], &[]);
+        b.input("x", &[1])
+            .output("y", &[1])
+            .bools("yes", &[], &[true]);
+        let both = [
+            Attr::Graph("then_branch", &branch),
+            Attr::Graph("else_branch", &branch),
+        ];
+        b.node("If", &["yes"], &["v"], &both);
+        b.node("Relu", &["out"], &["y"], &[]);
+        value_error(graph(&b, &[]), "has no shape");
+        let mut b = ModelBuilder::new(13);
+        b.input("x", &[1])
+            .output("y", &[1])
+            .bools("yes", &[], &[true]);
+        b.node("If", &["yes"], &["y"], &both[..1]);
+        value_error(graph(&b, &[]), "no else_branch");
+    }
+
     #[test]
     fn softmax_takes_any_axis_and_shape() {
         let softmax = |opset: i64, x: &[i64], attrs: &[Attr]| {
diff --git a/crates/compushady/src/onnx/proto.rs b/crates/compushady/src/onnx/proto.rs
index 68403a3..aa61dc4 100644
--- a/crates/compushady/src/onnx/proto.rs
+++ b/crates/compushady/src/onnx/proto.rs
@@ -298,6 +298,7 @@ pub(crate) enum AttributeType {
     Int = 2,
     String = 3,
     Tensor = 4,
+    Graph = 5,
     Floats = 6,
     Ints = 7,
 }
@@ -310,12 +311,15 @@ pub(crate) struct AttributeProto<'a> {
     pub f: f32,
     pub i: i64,
     pub t: Option<TensorProto<'a>>,
+    /// `None` also for a graph inside one of these: we read one level.
+    pub g: Option<Box<GraphProto<'a>>>,
     pub floats: Vec<f32>,
     pub ints: Vec<i64>,
     pub s: &'a [u8],
 }
 
-fn parse_attribute(data: &[u8]) -> Result<AttributeProto<'_>> {
+/// `inner`: the node is in a graph that is itself an attribute.
+fn parse_attribute(data: &[u8], inner: bool) -> Result<AttributeProto<'_>> {
     let mut a = AttributeProto::default();
     let mut reader = Reader::new(data);
     while let Some((number, field)) = reader.next()? {
@@ -325,6 +329,8 @@ fn parse_attribute(data: &[u8]) -> Result<AttributeProto<'_>> {
             (3, Field::Varint(v)) => a.i = v as i64,
             (4, Field::Bytes(b)) => a.s = b,
             (5, Field::Bytes(b)) => a.t = Some(parse_tensor(b)?),
+            // Reading them all would nest as deep as the file says.
+            (6, Field::Bytes(b)) if !inner => a.g = Some(Box::new(parse_graph(b, true)?)),
             (7, f) => push_floats(&mut a.floats, f)?,
             (8, f) => push_ints(&mut a.ints, f)?,
             (20, Field::Varint(v)) => a.kind = v as i32,
@@ -346,7 +352,7 @@ pub(crate) struct NodeProto<'a> {
     pub attributes: Vec<AttributeProto<'a>>,
 }
 
-fn parse_node(data: &[u8]) -> Result<NodeProto<'_>> {
+fn parse_node(data: &[u8], inner: bool) -> Result<NodeProto<'_>> {
     let mut n = NodeProto::default();
     let mut reader = Reader::new(data);
     while let Some((number, field)) = reader.next()? {
@@ -355,7 +361,7 @@ fn parse_node(data: &[u8]) -> Result<NodeProto<'_>> {
             (2, Field::Bytes(b)) => n.outputs.push(text(b)?),
             (3, Field::Bytes(b)) => n.name = text(b)?.into(),
             (4, Field::Bytes(b)) => n.op_type = text(b)?,
-            (5, Field::Bytes(b)) => n.attributes.push(parse_attribute(b)?),
+            (5, Field::Bytes(b)) => n.attributes.push(parse_attribute(b, inner)?),
             (7, Field::Bytes(b)) => n.domain = text(b)?,
             _ => {}
         }
@@ -451,6 +457,21 @@ pub(crate) struct GraphProto<'a> {
     pub outputs: Vec<ValueInfoProto<'a>>,
 }
 
+fn parse_graph(data: &[u8], inner: bool) -> Result<GraphProto<'_>> {
+    let mut g = GraphProto::default();
+    let mut reader = Reader::new(data);
+    while let Some((number, field)) = reader.next()? {
+        match (number, field) {
+            (1, Field::Bytes(b)) => g.nodes.push(parse_node(b, inner)?),
+            (5, Field::Bytes(b)) => g.initializers.push(parse_tensor(b)?),
+            (11, Field::Bytes(b)) => g.inputs.push(parse_value_info(b)?),
+            (12, Field::Bytes(b)) => g.outputs.push(parse_value_info(b)?),
+            _ => {}
+        }
+    }
+    Ok(g)
+}
+
 pub(crate) struct ModelProto<'a> {
     /// The version of the default (`""` or `ai.onnx`) operator set.
     pub opset: i64,
@@ -486,20 +507,7 @@ pub(crate) fn parse_model(data: &[u8]) -> Result<ModelProto<'_>> {
     let mut reader = Reader::new(data);
     while let Some((number, field)) = reader.next()? {
         match (number, field) {
-            (7, Field::Bytes(b)) => {
-                let mut g = GraphProto::default();
-                let mut graph_reader = Reader::new(b);
-                while let Some((number, field)) = graph_reader.next()? {
-                    match (number, field) {
-                        (1, Field::Bytes(b)) => g.nodes.push(parse_node(b)?),
-                        (5, Field::Bytes(b)) => g.initializers.push(parse_tensor(b)?),
-                        (11, Field::Bytes(b)) => g.inputs.push(parse_value_info(b)?),
-                        (12, Field::Bytes(b)) => g.outputs.push(parse_value_info(b)?),
-                        _ => {}
-                    }
-                }
-                graph = Some(g);
-            }
+            (7, Field::Bytes(b)) => graph = Some(parse_graph(b, false)?),
             (8, Field::Bytes(b)) => {
                 let (mut domain, mut version) = ("", 0);
                 let mut opset_reader = Reader::new(b);
diff --git a/crates/compushady/src/onnx/testing.rs b/crates/compushady/src/onnx/testing.rs
index e6936f8..1ec5fb8 100644
--- a/crates/compushady/src/onnx/testing.rs
+++ b/crates/compushady/src/onnx/testing.rs
@@ -29,6 +29,8 @@ pub enum Attr<'a> {
     Bytes(&'a str, &'a [u8]),
     /// A tensor, as `dims`, element type and bytes.
     Tensor(&'a str, &'a [i64], i64, &'a [u8]),
+    /// A graph: the nodes, constants and outputs of this model, whose operator set is not used.
+    Graph(&'a str, &'a ModelBuilder),
     /// Another one, with the attribute's type (AttributeProto.type) in the file: exporters write
     /// it, the variants above do not.
     Typed(i64, &'a Attr<'a>),
@@ -59,6 +61,10 @@ fn attribute(attr: &Attr) -> Vec<u8> {
             bytes_field(&mut a, 1, name.as_bytes());
             bytes_field(&mut a, 5, &tensor("", dims, *data_type, raw));
         }
+        Attr::Graph(name, model) => {
+            bytes_field(&mut a, 1, name.as_bytes());
+            bytes_field(&mut a, 6, &model.graph);
+        }
         Attr::Float(name, value) => {
             bytes_field(&mut a, 1, name.as_bytes());
             varint(&mut a, 2 << 3 | 5);
````

What a reviewer should look at: the parser reads graphs one level deep only, so a file cannot make it recurse; a branch may not hold another If; the names a branch makes are not seen outside it, and may not hide those around it; the list of unsupported operators includes both branches. Most of the diff of `graph.rs` is code that moved into functions, so that a branch goes through the same checks as the main graph (`git diff --color-moved` shows it).

- [ ] **Step 4: Run all the tests of the module.**

```bash
cargo test --offline -j 6 -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test --offline -j 6 -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 247 and 56 passed.

- [ ] **Step 5: Commit** the files listed above, after `rustfmt --edition 2024 --config skip_children=true` on the `.rs` ones and a `cargo clippy --offline -p compushady --features onnx --all-targets` without a new warning in `onnx`:

```bash
git commit -m "onnx: If with a constant condition"
```

---

### Task 7: The real model and the ONNX project's cases

The model cannot be downloaded, so it gets a test that reads a directory of one's own. The new operators bring 44 more of the ONNX project's cases.

**Files:**
- Modify: `crates/compushady/tests/onnx_models.rs`
- Modify: `crates/compushady/tests/onnx_refused.txt`
- Modify: `scripts/onnx_conformance.py`
- Modify: `scripts/onnx_models.py`

**Interfaces:**
- Consumes: Tasks 1 to 6; `devices()`, `floats_of`, `words_of`, `bytes`, `clean` in `onnx_models.rs`.
- Produces: the test `own_models`, which reads `COMPUSHADY_ONNX_OWN`; `python scripts/onnx_models.py --own DIR`, which writes `<model>.input<i>.f32` (unless it exists) and `<model>.output<i>.f32` beside every `.onnx` in it.

- [ ] **Step 1: Apply the change.**

````diff
diff --git a/crates/compushady/tests/onnx_models.rs b/crates/compushady/tests/onnx_models.rs
index ab352eb..7f6f635 100644
--- a/crates/compushady/tests/onnx_models.rs
+++ b/crates/compushady/tests/onnx_models.rs
@@ -160,6 +160,70 @@ fn check(name: &str, classifier: bool) {
     }
 }
 
+/// Every model in the directory that `COMPUSHADY_ONNX_OWN` names, for those that cannot be
+/// downloaded. `scripts/onnx_models.py --own` writes the values beside them.
+#[test]
+fn own_models() {
+    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_OWN") else {
+        println!("skipped: COMPUSHADY_ONNX_OWN is not set");
+        return;
+    };
+    let mut models: Vec<_> = std::fs::read_dir(&directory)
+        .unwrap()
+        .map(|entry| entry.unwrap().path())
+        .filter(|path| path.extension().is_some_and(|e| e == "onnx"))
+        .collect();
+    models.sort();
+    assert!(!models.is_empty(), "no model in {directory}");
+    for path in models {
+        let model = Model::load(&std::fs::read(&path).unwrap()).unwrap();
+        for device in devices() {
+            let session = Session::new(&device, &model, Options::default()).unwrap();
+            let on = format!("{:?} on {}", path.file_stem().unwrap(), device.info().name);
+            println!("{on}: {} dispatches", session.kernel_labels().len());
+            for (index, (name, tensor)) in session.inputs().enumerate() {
+                let values = floats_of(&path.with_extension(format!("input{index}.f32")));
+                let count = tensor.shape().iter().product::<usize>();
+                assert_eq!(values.len(), count, "{on}, input {name}");
+                let staging = device
+                    .create_buffer(BufferDesc {
+                        size: 4 * values.len() as u64,
+                        heap_type: HeapType::Upload,
+                        ..Default::default()
+                    })
+                    .unwrap();
+                staging.upload(&bytes(&values), 0).unwrap();
+                staging
+                    .copy_to(tensor.buffer(), &CopyRegion::default())
+                    .unwrap();
+            }
+            session.run().unwrap().wait().unwrap();
+            for (index, (name, output)) in session.outputs().enumerate() {
+                let expected = floats_of(&path.with_extension(format!("output{index}.f32")));
+                let count = output.shape().iter().product::<usize>();
+                assert_eq!(expected.len(), count, "{on}, output {name}");
+                let actual = words_of(&device, output.buffer());
+                let actual = actual.into_iter().map(f32::from_le_bytes).take(count);
+                let size = expected.iter().fold(0.0f32, |m, e| m.max(e.abs()));
+                assert!(size.is_finite() && size > 0.0, "{on}: nothing to compare");
+                let worst = (actual.zip(&expected))
+                    .map(|(a, e)| (a - e).abs())
+                    // NaN is above every number here, where f32::max would drop it.
+                    .max_by(f32::total_cmp)
+                    .unwrap();
+                println!(
+                    "{on}, output {name}: largest difference {worst:e}, of values to {size:e}"
+                );
+                assert!(
+                    worst <= 1e-3 * size,
+                    "{on}, output {name}: {worst} of {size}"
+                );
+            }
+            clean(&device);
+        }
+    }
+}
+
 #[test]
 fn squeezenet() {
     check("squeezenet1.1-7", true);
diff --git a/crates/compushady/tests/onnx_refused.txt b/crates/compushady/tests/onnx_refused.txt
index 17f2f54..bf9efd6 100644
--- a/crates/compushady/tests/onnx_refused.txt
+++ b/crates/compushady/tests/onnx_refused.txt
@@ -13,9 +13,16 @@ only 2D pools
  test_maxpool_3d_dilations
  test_maxpool_3d_dilations_use_ref_impl
  test_maxpool_3d_dilations_use_ref_impl_large
-only 2D convolutions
- test_convtranspose_1d
+only 1D and 2D convolutions
  test_convtranspose_3d
+Max of 3 inputs
+ test_max_example
+Min of 3 inputs
+ test_min_example
+Pad by -1
+ test_negative_pad_reflect
+Pad with mode wrap
+ test_negative_pad_wrap
 pooling with dilations
  test_averagepool_2d_dilations
  test_averagepool_2d_dilations_count_include_pad
@@ -89,10 +96,8 @@ tf_crop_and_resize
 Gather of a tensor the model computes
  test_gather_0
  test_gather_1
- test_gather_2d_indices
  test_gather_negative_indices
  test_groupedmatmul_expanded
- test_groupedmatmul_single_group_expanded
  test_groupedmatmul_transB_expanded
  test_groupedmatmul_transB_explicit_empty_bias_expanded
  test_groupedmatmul_transB_nonzero_-1_expanded
diff --git a/scripts/onnx_conformance.py b/scripts/onnx_conformance.py
index 3b782f5..c0ca3ef 100644
--- a/scripts/onnx_conformance.py
+++ b/scripts/onnx_conformance.py
@@ -23,7 +23,7 @@ GRAPH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../crates/comp
 # The first input we give as a constant, with all after it: weights, bounds, shapes, scales. In a
 # model some can be computed (those of Gemm and Clip, say), which the module refuses.
 CONSTANTS_FROM = {"BatchNormalization": 1, "Clip": 1, "Conv": 1, "ConvTranspose": 1, "Dropout": 1, "Gemm": 1,
-                  "Resize": 1, "Range": 0, "ConstantOfShape": 0}
+                  "Pad": 1, "Resize": 1, "Range": 0, "ConstantOfShape": 0}
 
 
 def supported():
@@ -64,7 +64,9 @@ def write(case, directory, operators, moved):
     del graph.input[:]
     for index, (info, value) in enumerate(zip(declared, values)):
         value = array(value)
-        if info.name in parameters or (index > 0 and isinstance(value, numpy.ndarray) and not floats(value)):
+        # Booleans in any place: the first input of a Where is its condition.
+        if info.name in parameters or (isinstance(value, numpy.ndarray) and not floats(value)
+                                       and (index > 0 or value.dtype == bool)):
             graph.initializer.append(numpy_helper.from_array(value, info.name))
             constants += 1
         elif not floats(value):
diff --git a/scripts/onnx_models.py b/scripts/onnx_models.py
index 9ba2c4a..c379e6a 100644
--- a/scripts/onnx_models.py
+++ b/scripts/onnx_models.py
@@ -2,8 +2,13 @@
 and the outputs onnxruntime computes for it on the CPU.
 
     python scripts/onnx_models.py third_party/onnx-models
+    python scripts/onnx_models.py --own my-onnx-models
 
-Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS."""
+Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS.
+The second form downloads nothing: it writes the inputs and outputs of the models that are in the
+directory already, of any number of float inputs of fixed shapes. An input file that exists
+(<model>.input0.f32, and so on in the model's order) is used: noise is not what every model is
+for. The test `own_models` reads the directory from COMPUSHADY_ONNX_OWN."""
 import glob
 import hashlib
 import os
@@ -55,6 +60,28 @@ def download(name, url, model):
     os.replace(part, model)
 
 
+def own(directory):
+    models = sorted(glob.glob(os.path.join(glob.escape(directory), "*.onnx")))
+    if not models:
+        raise SystemExit(f"no .onnx file in {directory}")
+    for path in models:
+        base = path[:-len(".onnx")]
+        random = numpy.random.default_rng(0)
+        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
+        inputs = {}
+        for index, declared in enumerate(session.get_inputs()):
+            file = f"{base}.input{index}.f32"
+            if not os.path.exists(file):
+                random.uniform(-1, 1, declared.shape).astype("<f4").tofile(file)
+            inputs[declared.name] = numpy.fromfile(file, "<f4").reshape(declared.shape)
+        outputs = session.run(None, inputs)
+        for old in glob.glob(glob.escape(base) + ".output*.f32"):
+            os.remove(old)
+        for index, output in enumerate(outputs):
+            output.astype("<f4").tofile(f"{base}.output{index}.f32")
+        print(os.path.basename(base), "outputs", *(output.shape for output in outputs))
+
+
 def main(directory):
     os.makedirs(directory, exist_ok=True)
     for name, (url, shape, largest) in MODELS.items():
@@ -83,4 +110,7 @@ def main(directory):
 
 
 if __name__ == "__main__":
-    main(sys.argv[1])
+    if sys.argv[1] == "--own":
+        own(sys.argv[2])
+    else:
+        main(sys.argv[1])
````

- [ ] **Step 2: Write the cases** on the Linux box, with the script of this branch (`git archive HEAD | ssh roberto@192.168.173.111 "mkdir -p $R/src7 && tar -xm -C $R/src7"`), then copy them here and to the Mac:

```bash
$R/venv/bin/python $R/src7/scripts/onnx_conformance.py $R/cases7
```

Expected: `358 of 2228 cases written`. (`$R/cases` stays: `main` is tested with it.)

- [ ] **Step 3: Run them and the model on WARP.** `$R/own7` on the box has the model and its values: copy it to a folder outside the repository.

```bash
COMPUSHADY_ONNX_CASES=<cases7> COMPUSHADY_ONNX_OWN=<own7> cargo test --offline -j 6 -p compushady --features onnx --test onnx_conformance --test onnx_models -- --test-threads=1 --nocapture
```

Expected: `358 cases, 264 passed, 94 refused as listed`, and for the model differences near 5e-7 and 4e-8 in its two outputs.

- [ ] **Step 4: See that the model's test can fail.** Change one byte in the middle of the copy of `*.output0.f32` that you made, run Step 3 again and see `own_models` fail; then restore the file.

- [ ] **Step 5: Commit** (never the model or its values):

```bash
git commit -m "onnx: tests of one's own models, and the cases of the new operators"
```

---

### Task 8: Every machine, the timings and the docs

**Files:**
- Modify: `crates/compushady/README.md`
- Modify: `crates/compushady/src/onnx/mod.rs`
- Modify: `docs/superpowers/specs/2026-12-22-onnx-design.md`

**Interfaces:**
- Consumes: everything above, `$R/cases7`, `$R/own7`, and on the Mac `onnx-cases7` and `own7`.
- Produces: the operator lists and limits users read.

- [ ] **Step 1: Both Linux GPUs.** `git archive HEAD` into `$R/src7`, `touch` its sources, then, under the lock, once with each of `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/{radeon,nvidia}_icd.json`:

```bash
COMPUSHADY_TEST_BACKEND=vulkan COMPUSHADY_ONNX_MODELS=$R/models COMPUSHADY_ONNX_CASES=$R/cases7 COMPUSHADY_ONNX_OWN=$R/own7 CARGO_TARGET_DIR=$R/target \
cargo test --release -p compushady --features onnx --test onnx_models --test onnx_conformance --test onnx --test onnx_image -- --test-threads=1 --nocapture
```

Expected on each: 7, 1, 56 and 12 passed; `358 cases, 264 passed, 94 refused as listed`. Build before taking the lock (`--no-run`).

- [ ] **Step 2: The same on the Mac**, without `COMPUSHADY_TEST_BACKEND`. Expected: the same numbers, on Metal and on Vulkan.

- [ ] **Step 3: The browser**, on this PC:

```bash
python scripts/test_web.py --adapter swiftshader --onnx-cases <cases7>
```

Expected: the Rust layer passes; in the JavaScript layer 74 passed, with `358 cases, 264 passed, 94 refused as listed`.

- [ ] **Step 4: C and Python.** On WARP: `cargo test -p compushady-capi onnx:: -- --test-threads=1` (4 passed) and, with the library built as Task 3 of `2026-12-23-onnx-python.md` says, `cd test && python -m unittest test_onnx` with the same WARP variables. Expected: OK, none skipped for a missing module.

- [ ] **Step 5: Time them** on both Linux GPUs, under the lock: the user's model, and `resnet50-v1-12`, `yolo11n`, `mobilenetv2-12` and `yolox_nano` with a build of `main` and one of this branch in turns, five launches each. `cargo test` builds the example without its `main`, so:

```bash
cargo build --release -p compushady --features onnx --example onnx_bench
$R/target/release/examples/onnx_bench $R/models/yolo11n.onnx $(cat $R/models/yolo11n.shape)
```

Expected: near the numbers above. If an older model is more than 5% slower than on `main` in the median of its launches on either card, stop and report it.

- [ ] **Step 6: Apply the docs.**

````diff
diff --git a/crates/compushady/README.md b/crates/compushady/README.md
index 8abed5f..349c7f6 100644
--- a/crates/compushady/README.md
+++ b/crates/compushady/README.md
@@ -2427,15 +2427,17 @@ A YOLO-class detector runs the same way: export it without NonMaxSuppression, gi
 shape if the file leaves it free, and do the suppression on the CPU from the outputs.
 
 Supported: opsets 7 to 29, static shapes, 32-bit floats, and these operators: Conv, ConvTranspose,
-MaxPool, AveragePool, GlobalAveragePool, Gemm, MatMul, Softmax, ReduceMean, Add, Sub, Mul, Div, Pow,
-Relu, Clip, Sigmoid, HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp, Resize (nearest, linear),
-Concat, Split, Slice, Transpose, Expand, Reshape, Flatten, Squeeze, Unsqueeze, BatchNormalization
-after a Conv or ConvTranspose, Dropout and Identity. Constant, ConstantOfShape, Shape, Gather, Cast
-and Range are computed when the session is built: a Gather of a tensor the model computes is
-unsupported, and so is a Cast of one to another type than float. Weights must be initializers or
-Constant nodes. The main limits:
-
-- Conv, ConvTranspose and the pools are 2D, with a batch size of 1 and explicit pads;
+MaxPool, AveragePool, GlobalAveragePool, Gemm, MatMul, Softmax, ReduceMean, ReduceMax, ReduceL2,
+Add, Sub, Mul, Div, Pow, Max, Min, Where, Relu, Clip, Sigmoid, HardSigmoid, HardSwish, LeakyRelu,
+Tanh, Sqrt, Exp, Log, Erf, Reciprocal, Softplus, Resize (nearest, linear), Pad (constant, edge,
+reflect), Concat, Split, Slice, Gather, Transpose, Expand, Reshape, Flatten, Squeeze, Unsqueeze,
+BatchNormalization after a Conv or ConvTranspose, Dropout and Identity. Constant, ConstantOfShape,
+EyeLike, Shape, Equal, Cast, Range and the condition of an If are computed when the session is
+built. Of a tensor the model computes, a Gather must pick evenly spaced indices, a Cast can only be
+to float, and an Equal, a condition of a Where or one of an If are unsupported. Weights must be
+initializers or Constant nodes. The main limits:
+
+- Conv and ConvTranspose are 1D or 2D and the pools 2D, with a batch size of 1 and explicit pads;
 - what depends on constants and shapes alone is computed on the CPU when the session is built,
   at most 4194304 values for one model (copies of initializers through a Reshape or a Transpose
   count, and so do the position tables of a Resize and the indices of a Gather);
diff --git a/crates/compushady/src/onnx/mod.rs b/crates/compushady/src/onnx/mod.rs
index 502defb..7ac6cce 100644
--- a/crates/compushady/src/onnx/mod.rs
+++ b/crates/compushady/src/onnx/mod.rs
@@ -20,14 +20,15 @@
 //! classification, detection and segmentation networks:
 //!
 //! - convolution and pooling: Conv, ConvTranspose, MaxPool, AveragePool, GlobalAveragePool;
-//! - elementwise, with broadcasting: Add, Sub, Mul, Div, Pow, Relu, Clip, Sigmoid,
-//!   HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp;
-//! - matrices and reductions: Gemm, MatMul, Softmax, ReduceMean;
+//! - elementwise, with broadcasting: Add, Sub, Mul, Div, Pow, Max, Min, Where, Relu, Clip,
+//!   Sigmoid, HardSigmoid, HardSwish, LeakyRelu, Tanh, Sqrt, Exp, Log, Erf, Reciprocal, Softplus;
+//! - matrices and reductions: Gemm, MatMul, Softmax, ReduceMean, ReduceMax, ReduceL2;
 //! - resampling: Resize, nearest and linear;
-//! - moving data: Concat, Split, Slice, Transpose, Expand, Reshape, Flatten, Squeeze,
+//! - moving data: Concat, Split, Slice, Gather, Pad, Transpose, Expand, Reshape, Flatten, Squeeze,
 //!   Unsqueeze, Identity;
 //! - BatchNormalization and Dropout, as a trained model has them;
-//! - computed when the session is built: Constant, ConstantOfShape, Shape, Gather, Cast, Range.
+//! - computed when the session is built: Constant, ConstantOfShape, EyeLike, Shape, Equal, Cast,
+//!   Range, and which branch an If takes.
 //!
 //! [`Session::new`] lists every operator of a model that is not supported, except for a model
 //! with NonMaxSuppression (that error only says to export the model without it) or an operator
@@ -35,17 +36,21 @@
 //!
 //! # Computed when the session is built
 //!
-//! What depends on constants and shapes alone never reaches the GPU: Shape (of any tensor),
-//! Gather, Range, ConstantOfShape, and the elementwise and data-moving operators (Cast, Concat,
-//! Reshape, Transpose, Slice and the like) whose inputs are all constants. A Gather of a tensor
-//! the model computes is unsupported, and so is a Cast of one to another type than float.
+//! What depends on constants and shapes alone never reaches the GPU: Shape and EyeLike (of any
+//! tensor), Range, ConstantOfShape, and the elementwise and data-moving operators (Equal, Where,
+//! Cast, Concat, Gather, Reshape, Transpose, Slice and the like) whose inputs are all constants. Of
+//! a tensor the model computes, a Cast can only be to float, a Gather must pick evenly spaced
+//! indices (one index is), and an Equal is unsupported.
 //!
-//! The shapes, axes, sizes, scales and indices that operators take as inputs must be constants,
-//! which may be computed this way. The weights and biases of Conv, ConvTranspose and Gemm, the
-//! statistics of BatchNormalization and the bounds of Clip must be initializers or Constant
-//! nodes themselves. The other operators do not take a constant as data (a Conv of a constant
-//! image is unsupported); the elementwise ones, Concat and MatMul read a float constant beside a
-//! computed tensor.
+//! The conditions of Where and If must be constants too. Of an If only the branch it takes becomes
+//! part of the session, but both may only have supported operators, and no other If.
+//!
+//! The shapes, axes, sizes, scales, pads and indices that operators take as inputs must be
+//! constants, which may be computed this way. The weights and biases of Conv, ConvTranspose and
+//! Gemm, the statistics of BatchNormalization and the bounds of Clip must be initializers or
+//! Constant nodes themselves. The other operators do not take a constant as data (a Conv of a
+//! constant image is unsupported); the elementwise ones of two or three inputs, Concat and MatMul
+//! read a float constant beside a computed tensor.
 //!
 //! At most 4194304 values are computed on the CPU for one model. Every value made counts, so
 //! the copy of an initializer through a Reshape or a Transpose counts too, and so do the tables of
@@ -79,13 +84,17 @@
 //!
 //! # Limits
 //!
-//! - Conv, ConvTranspose and the pools are 2D and take a batch size of 1 only.
+//! - Conv and ConvTranspose are 1D or 2D, the pools 2D. All take a batch size of 1 only.
 //! - `auto_pad` other than NOTSET, dilations of a pool and `output_shape` of a ConvTranspose are
 //!   unsupported.
 //! - BatchNormalization must come right after a Conv or ConvTranspose whose output nothing else
 //!   reads.
 //! - Gemm takes an `[N, K]` input, no `transA`, and a bias of one value or one for each output
 //!   column (`[N]` or `[1, N]`, with N columns in the output).
+//! - Max and Min take at most two inputs.
+//! - Pad takes no negative pads and no `wrap` mode, and reflects at most the size of the dimension
+//!   less one.
+//! - ReduceL2 over no axes is unsupported.
 //! - Resize changes H and W of a 4D tensor. Cubic, `antialias`, `exclude_outside`, the
 //!   aspect-keeping policies, the `tf_` coordinate modes and Resize of opset 10 are unsupported.
 //!   Where it keeps a size with a scale other than 1, the input is resampled by the scale, as the
@@ -97,8 +106,8 @@
 //! - Each node has its own copy of the weights it takes (those of Conv, ConvTranspose, Gemm and
 //!   BatchNormalization). Together they are at most 4 times the floats in the file's constants and
 //!   4194304 more: only a model that shares one constant among very many nodes needs more.
-//! - What one thread of the GPU walks is at most 1048576 values: a Softmax line, a ReduceMean
-//!   block, a GlobalAveragePool plane, a MaxPool or AveragePool kernel, the taps of a Conv or
+//! - What one thread of the GPU walks is at most 1048576 values: a Softmax line, the block of a
+//!   reduction, a GlobalAveragePool plane, a MaxPool or AveragePool kernel, the taps of a Conv or
 //!   ConvTranspose, the inner size of a MatMul, the columns of a Gemm. Nothing bounds the total
 //!   work of one dispatch: a large enough model can still make the driver reset the device.
 //!
diff --git a/docs/superpowers/specs/2026-12-22-onnx-design.md b/docs/superpowers/specs/2026-12-22-onnx-design.md
index 00871d5..0a6fbf0 100644
--- a/docs/superpowers/specs/2026-12-22-onnx-design.md
+++ b/docs/superpowers/specs/2026-12-22-onnx-design.md
@@ -1,6 +1,6 @@
 # compushady::onnx — design
 
-Date: 2026-12-22. Status: approved design; the six steps of the build order are
+Date: 2026-12-22. Status: approved design; the seven steps of the build order are
 implemented.
 
 ## Goal
@@ -141,10 +141,15 @@ Detection and segmentation: ConvTranspose, Resize (nearest, linear), Sigmoid, Ha
 HardSwish, LeakyRelu, Tanh, Mul, Sub, Div, Pow, Sqrt, Exp, MatMul, Split, Slice, Transpose,
 Expand, Squeeze, Unsqueeze, ReduceMean.
 
-Folded at build time, never run on the GPU: Constant, ConstantOfShape, Shape, Gather, Cast, Range,
-and the elementwise and data-moving operators whose inputs are all constants. Shape, Gather, Cast
-and Range are not computed on the GPU at all (a Cast to float of a computed tensor changes
-nothing).
+Audio and attention networks (step 7): Conv and ConvTranspose of one dimension, Pad (constant, edge,
+reflect), Max, Min, Where, Log, Erf, Reciprocal, Softplus, ReduceMax, ReduceL2, and Gather of a
+computed tensor by evenly spaced indices, which is a view like a Slice.
+
+Folded at build time, never run on the GPU: Constant, ConstantOfShape, EyeLike, Shape, Equal, Cast,
+Range, and the elementwise and data-moving operators whose inputs are all constants. Shape, EyeLike,
+Equal, Cast and Range are not computed on the GPU at all (a Cast to float of a computed tensor
+changes nothing). The condition of an If must fold too: the nodes of the branch it takes then stand
+in its place, and those of the other are dropped.
 
 Opsets 7 to the current one are accepted where the operator's meaning is the same; an attribute
 or opset we do not handle is an error, not a guess.
@@ -166,7 +171,8 @@ or opset we do not handle is an error, not a guess.
   the `onnx` package by a script into a git-ignored directory and run on each backend. They came
   with step 2, beside the tests that compare operators with results computed in the tests.
 - Whole models: outputs compared with references produced once by onnxruntime (a script writes
-  them); models are downloaded by the script, not committed, and the tests skip when absent.
+  them); models are downloaded by the script, not committed, and the tests skip when absent. A model
+  that cannot be downloaded is tested from a directory of one's own (`COMPUSHADY_ONNX_OWN`).
 - Machines: GPU runs on the Linux AMD box and the Mac; D3D12 locally on WARP only.
 - Speed: a benchmark example prints per-model timings; ResNet-50 should stay near the 4.7 ms
   of step 6 on the RX 6650 XT (the spike took 10-12 ms).
@@ -180,11 +186,13 @@ or opset we do not handle is an error, not a guess.
 5. wasm and JS package.
 6. Buffer reuse and depthwise-convolution tuning, which became the tuning of convolutions with
    small kernels and of Gemm.
+7. The operators of audio and attention networks, one-dimensional convolutions among them, with
+   fixed shapes.
 
 Each step lands on its own and leaves main working.
 
 ## Later
 
 Four channels side by side in memory (NC4HW4), which may suit 1x1 convolutions better (not tried);
-Concat and Split without copies; half floats, int8-quantized models, transformers, input sizes that
-change without a rebuild, a shadewire emitter behind `kernels`.
+Concat and Split without copies; half floats, int8-quantized models, Einsum, integer inputs, input
+sizes that change without a rebuild, a shadewire emitter behind `kernels`.
````

- [ ] **Step 7: See that the documentation builds** and that its examples compile:

```bash
cargo doc --offline -j 6 -p compushady --features onnx --no-deps
cargo test --offline -j 6 -p compushady --features onnx --doc onnx:: -- --test-threads=1
```

Expected: no warning about `onnx`, every doctest passed. The doctests that would open a device are `no_run`; do not run the other modules' here.

- [ ] **Step 8: Commit.**

```bash
git commit -m "onnx: the docs of the new operators"
```

- [ ] **Step 9: Clean up** `$R/src7` on the box and `src7` on the Mac. Keep `cases7` and `own7`.
