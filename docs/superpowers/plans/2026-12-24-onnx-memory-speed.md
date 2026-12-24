# compushady::onnx step 6 (memory and speed) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A session takes a fraction of the memory between its nodes, and models run 1.4 to 2.8 times faster on the AMD card tested.

**Architecture:** A last pass over the graph lets tensors that are never needed at the same time share a buffer; it only rewrites the value-to-buffer table `prepare` already returns, so `session.rs` does not change. The kernels of small convolutions and of Gemm get their taps written out, so that a thread asks for all the values of a loop turn before it waits for the first.

**Tech Stack:** Rust 2024, WGSL through naga, compushady core.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md` (step 6 of "Build order"; "liveness-based buffer reuse" under "Units")

## Global Constraints

- `passes` and `kernels` stay pure functions over the graph, tested without a device. No change to the public API in Rust, C, Python or JavaScript.
- The inputs and the outputs keep buffers of their own: the caller reads and writes them between runs.
- One set of kernels for every backend: no kernel asks which GPU it runs on.
- No new dependencies. Models are never committed (YOLO11 is AGPL-3.0, YOLOX Apache-2.0: tests only).
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Here, native tests run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a test filter or a `--test` name, and browser tests only with `--adapter swiftshader`. `CARGO_TARGET_DIR=X:/claude-onnx-target`.
- GPU runs go to `roberto@192.168.173.111` under `flock ~/refcheck/.measure.lock`, in `/var/tmp/roberto-compushady-onnx` (its `/home` is full). If the lock is busy, wait; never stop the other job. Exit code 75 means the lock was not free and nothing ran: that is not a pass.
- The Mac is `roberta@192.168.173.5`, `~/compushady-work/onnx` (`. ~/.cargo/env` first).
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`. `cargo fmt` would rewrite files that are not ours.
- To run the code of two source folders with one target folder, `touch` the sources of the one to build: cargo tells them apart by date only and otherwise runs the other's code.

## What was measured first

Each dispatch was timed with GPU timestamps, on `main` at bb22355. The step was named "depthwise-convolution tuning" on a guess of the spike; the guess was wrong.

| Share of the GPU time | RX 6650 XT | GTX 1070 Ti |
|---|---|---|
| MobileNetV2: 1x1 Conv | 71% | 72% |
| MobileNetV2: depthwise Conv | 6% | 16% |
| MobileNetV2: Gemm | 21% | 6% |
| ResNet-50: 1x1 and 3x3 Conv | 91% | 94% |
| YOLO11n: 1x1 and 3x3 Conv | 86% | 86% |
| YOLO11n: Concat and Copy (85 of 203 dispatches) | 7% | 8% |

The cause: a loop that reads one value, adds it and goes on makes the thread wait for memory at every turn. Reading several values before the first sum fixes it.

Tried and dropped:

- Four pixels a thread, depthwise: no better on AMD, 6% better on NVIDIA, and worse with 2x8x4 groups. For 1x1 convolutions it was up to three times slower on NVIDIA.
- Eight or sixteen channels a turn in 1x1 convolutions: a little better on AMD, up to 40% slower on NVIDIA. Four is never clearly worse than the old kernel on either.
- Two channels a turn in 3x3 convolutions: better on AMD (1.0 instead of 1.3 ms in ResNet-50) and NVIDIA, but ResNet-50 went from 13.0 to 17.6 ms on the M2 Pro. One channel a turn is good on all three.

## What a draft of this plan showed

The three diffs below are a draft that was built and run. Milliseconds of `run`, median of 50, then of three launches (Mac before: one or two launches):

| Model | RX 6650 XT | GTX 1070 Ti | M2 Pro (Metal) |
|---|---|---|---|
| SqueezeNet 1.1 | 1.12 to 0.62 | 1.95 to 1.60 | not timed before, 1.52 |
| MobileNetV2 | 2.86 to 1.03 | 1.85 to 1.73 | 2.2 to 1.69 |
| ResNet-50 | 10.35 to 4.50 | 14.42 to 13.06 | 13.0 to 13.8 |
| YOLO11n | 6.14 to 4.29 | 11.24 to 11.00 | 11.6 to 9.4 |
| YOLO11n-seg | 8.42 to 5.99 | 16.53 to 16.64 | not timed before, 13.6 |
| YOLOX-Nano | 2.85 to 1.94 (noisy) | 2.48 to 2.46 | 3.0 to 2.8 |

Memory between the nodes (weights, inputs and outputs come on top); "at once" is the least any sharing of whole buffers could reach:

| Model | Before | After | At once |
|---|---|---|---|
| SqueezeNet 1.1 | 16.7 MB in 37 buffers | 4.7 MB in 4 | 3.7 MB |
| MobileNetV2 | 26.3 MB in 63 | 7.2 MB in 4 | 5.7 MB |
| ResNet-50 | 62.2 MB in 71 | 9.2 MB in 3 | 9.2 MB |
| YOLO11n | 140.5 MB in 168 | 18.5 MB in 9 | 13.7 MB |
| YOLO11n-seg | 158.7 MB in 181 | 22.5 MB in 11 | 18.0 MB |
| YOLOX-Nano | 53.5 MB in 151 | 7.0 MB in 7 | 4.6 MB |

- Largest first beats buffers handed out in order of use on five of the six models (YOLO11n 22.2 MB, YOLO11n-seg 30.0 MB that way; YOLOX-Nano 6.8 MB).
- Two costs: YOLO11n-seg alone is 3% slower on NVIDIA with shared buffers (16.5 to 17.1 ms, which the kernels win back), probably because dispatches that could overlap now wait for each other; ResNet-50 is 6% slower on the M2 Pro.
- The draft passes the device tests (47), the picture helpers (12), the six models and the conformance cases (221 passed, 93 refused as listed) on the RX 6650 XT, the GTX 1070 Ti and the M2 Pro (Metal and Vulkan); on WARP the library tests (235) and the device tests.
- A session took 0.1 to 0.3 s longer to build with the longer shaders, when the driver had not seen them.

Not covered by the draft: browsers, Python and C, D3D12 on a real GPU, Intel and mobile GPUs.

## Decisions to know about

- Tasks 1 and 2 are independent and land as separate commits, so either can be reverted alone.
- Kernels of up to 49 taps (7x7) are written out; larger ones and ConvTranspose keep their loops.
- In a written-out kernel a tap outside the input adds `0 * weight` instead of nothing. It differs only for a weight that is not finite.
- Concat and Split keep their copies (7 to 8% of YOLO11n). Removing them means tensors that are parts of a buffer, which WebGPU does not let one dispatch read and write at once.
- Left for later, in the spec: four channels side by side in memory. 1x1 convolutions are now about half or more of the time on AMD.

## Files

| File | Change |
|---|---|
| `crates/compushady/src/onnx/passes/memory.rs` | new: the pass that shares buffers |
| `crates/compushady/src/onnx/passes/mod.rs` | calls it last |
| `crates/compushady/src/onnx/kernels/mod.rs` | `turns`, a loop of several values a turn; tests |
| `crates/compushady/src/onnx/kernels/conv.rs` | the taps of small kernels written out |
| `crates/compushady/src/onnx/kernels/matrix.rs` | Gemm reads four columns a turn |
| `crates/compushady/tests/onnx.rs` | three tests on the device |
| `crates/compushady/README.md`, the spec | timings, memory, status |

To apply a diff, save it to a file outside the repository and run `git apply <file>`. `--include=<path>`, as often as needed, applies only those files.

---

### Task 1: Tensors that are not needed at the same time share a buffer

**Files:**
- Create: `crates/compushady/src/onnx/passes/memory.rs`
- Modify: `crates/compushady/src/onnx/passes/mod.rs`
- Test: `crates/compushady/tests/onnx.rs`, and the tests in `memory.rs`

**Interfaces:**
- Consumes: `prepare(&mut Graph, &[(String, Vec<usize>)]) -> Result<Vec<ValueId>>`; `Graph { values, nodes, inputs, outputs }`, `Graph::shape(ValueId) -> &[usize]`.
- Produces: `memory::share(graph: &Graph, storage: &mut [ValueId])`. After it, `storage[value]` may be another, larger value; `storage[storage[value]] == storage[value]` still holds. `session.rs` makes one buffer for each value named there, of that value's size.

- [ ] **Step 1: Write the failing tests.** From the diff below, create `memory.rs` with its imports, its `tests` module and an empty `pub(crate) fn share(_graph: &Graph, _storage: &mut [ValueId]) {}`; apply the change of `passes/mod.rs` and the test of `tests/onnx.rs`.

- [ ] **Step 2: Run them to see them fail.**

```bash
export CARGO_TARGET_DIR=X:/claude-onnx-target COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1
cargo test -p compushady --features onnx --lib onnx::passes::memory -- --test-threads=1
```

Expected: `a_chain_takes_turns_in_two_buffers`, `a_buffer_is_as_large_as_the_largest_value_in_it` and `an_output_read_by_a_later_node_and_constants_keep_their_buffers` FAIL; `a_value_read_late_keeps_its_buffer_until_then` passes (it guards against sharing too much). `tensors_that_share_buffers_do_not_mix` of `--test onnx` passes too, for the same reason.

- [ ] **Step 3: Write the pass.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/passes/memory.rs b/crates/compushady/src/onnx/passes/memory.rs
new file mode 100644
index 0000000..9b9d2f4
--- /dev/null
+++ b/crates/compushady/src/onnx/passes/memory.rs
@@ -0,0 +1,186 @@
+//! Tensors that are never needed at the same time share a buffer.
+
+use std::cmp::Reverse;
+use std::collections::{BTreeMap, HashMap, HashSet};
+
+use crate::onnx::graph::{Graph, Op, ValueId};
+
+/// Points `storage` (for every value, the value whose buffer it uses) of the values between the
+/// nodes to the largest of those that take turns in one buffer. The inputs, the outputs and the
+/// constants keep theirs: the caller reads and writes the first two between the runs.
+pub(crate) fn share(graph: &Graph, storage: &mut [ValueId]) {
+    let kept: HashSet<ValueId> = (graph.inputs.iter().chain(&graph.outputs))
+        .map(|value| storage[*value])
+        .collect();
+    // The first and the last node that uses each buffer. A node reads and writes at once, so its
+    // inputs and its output are all in use there.
+    let mut lives: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
+    for (index, node) in graph.nodes.iter().enumerate() {
+        if matches!(node.op, Op::Identity) {
+            continue;
+        }
+        for value in node.inputs.iter().chain(&node.outputs) {
+            let root = storage[*value];
+            if graph.values[root].data.is_none() && !kept.contains(&root) {
+                lives.entry(root).or_insert((index, index)).1 = index;
+            }
+        }
+    }
+    let size = |value: ValueId| graph.shape(value).iter().product::<usize>();
+    // The largest first: each buffer is as large as the first value it gets.
+    let mut order: Vec<ValueId> = lives.keys().copied().collect();
+    order.sort_by_key(|value| (Reverse(size(*value)), lives[value]));
+    let mut buffers: Vec<(ValueId, Vec<(usize, usize)>)> = Vec::new();
+    let mut shared: HashMap<ValueId, ValueId> = HashMap::new();
+    for value in order {
+        let (first, last) = lives[&value];
+        let free = buffers
+            .iter_mut()
+            .find(|(_, taken)| (taken.iter()).all(|(from, to)| last < *from || *to < first));
+        match free {
+            Some((owner, taken)) => {
+                taken.push((first, last));
+                shared.insert(value, *owner);
+            }
+            None => buffers.push((value, vec![(first, last)])),
+        }
+    }
+    for root in storage.iter_mut() {
+        if let Some(owner) = shared.get(root) {
+            *root = *owner;
+        }
+    }
+}
+
+#[cfg(test)]
+mod tests {
+    use crate::onnx::graph::{Graph, Op, lower};
+    use crate::onnx::passes::prepare;
+    use crate::onnx::proto::parse_model;
+    use crate::onnx::testing::{Attr, ModelBuilder};
+
+    fn prepared(b: &ModelBuilder) -> (Graph, Vec<usize>) {
+        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
+        let storage = prepare(&mut graph, &[]).unwrap();
+        (graph, storage)
+    }
+
+    fn id(graph: &Graph, name: &str) -> usize {
+        graph.values.iter().position(|v| v.name == name).unwrap()
+    }
+
+    /// `count` average pools in a row, which nothing fuses: x -> v1 -> v2 -> .. -> y.
+    fn chain(count: usize) -> ModelBuilder {
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
+        for index in 0..count {
+            let from = if index == 0 {
+                "x".to_string()
+            } else {
+                format!("v{index}")
+            };
+            let to = if index + 1 == count {
+                "y".to_string()
+            } else {
+                format!("v{}", index + 1)
+            };
+            pool(&mut b, &from, &to);
+        }
+        b
+    }
+
+    fn pool(b: &mut ModelBuilder, from: &str, to: &str) {
+        let attrs = [
+            Attr::Ints("kernel_shape", &[3, 3]),
+            Attr::Ints("pads", &[1, 1, 1, 1]),
+        ];
+        b.node("AveragePool", &[from], &[to], &attrs);
+    }
+
+    #[test]
+    fn a_chain_takes_turns_in_two_buffers() {
+        let (graph, storage) = prepared(&chain(6));
+        let of = |name: &str| storage[id(&graph, name)];
+        assert_ne!(of("v1"), of("v2"));
+        assert_eq!([of("v3"), of("v5")], [of("v1"); 2]);
+        assert_eq!(of("v4"), of("v2"));
+        // The caller's own.
+        assert_eq!(of("x"), id(&graph, "x"));
+        assert_eq!(of("y"), id(&graph, "y"));
+    }
+
+    #[test]
+    fn a_value_read_late_keeps_its_buffer_until_then() {
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
+        pool(&mut b, "x", "early");
+        // Read again below, through a Reshape and back, which move no data.
+        b.ints("flat", &[2], &[1, 16])
+            .ints("whole", &[4], &[1, 1, 4, 4]);
+        b.node("Reshape", &["early", "flat"], &["f"], &[]);
+        b.node("Reshape", &["f", "whole"], &["again"], &[]);
+        pool(&mut b, "early", "a");
+        pool(&mut b, "a", "b");
+        pool(&mut b, "b", "c");
+        b.node("Add", &["c", "again"], &["d"], &[]);
+        pool(&mut b, "d", "e");
+        pool(&mut b, "e", "y");
+        let (graph, storage) = prepared(&b);
+        let of = |name: &str| storage[id(&graph, name)];
+        assert_eq!(of("early"), of("again"));
+        for other in ["a", "b", "c", "d"] {
+            assert_ne!(of("early"), of(other), "{other}");
+        }
+    }
+
+    #[test]
+    fn a_buffer_is_as_large_as_the_largest_value_in_it() {
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
+        let shrink = [
+            Attr::Ints("kernel_shape", &[2, 2]),
+            Attr::Ints("strides", &[2, 2]),
+        ];
+        b.node("AveragePool", &["x"], &["small"], &shrink);
+        b.floats("w", &[1, 1, 2, 2], &[1.0; 4]);
+        let grow = [Attr::Ints("strides", &[2, 2])];
+        b.node("ConvTranspose", &["small", "w"], &["large"], &grow);
+        b.node("AveragePool", &["large"], &["last"], &shrink);
+        b.node("ConvTranspose", &["last", "w"], &["y"], &grow);
+        let (graph, storage) = prepared(&b);
+        for value in 0..graph.values.len() {
+            let owner = storage[value];
+            assert_eq!(storage[owner], owner);
+            let size = |v: usize| graph.shape(v).iter().product::<usize>();
+            if graph
+                .nodes
+                .iter()
+                .any(|n| n.inputs.contains(&value) || n.outputs.contains(&value))
+            {
+                assert!(size(value) <= size(owner));
+            }
+        }
+        assert_eq!(storage[id(&graph, "last")], storage[id(&graph, "small")]);
+    }
+
+    #[test]
+    fn an_output_read_by_a_later_node_and_constants_keep_their_buffers() {
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, 1, 4, 4])
+            .output("middle", &[1, 1, 4, 4])
+            .output("y", &[1, 1, 4, 4]);
+        b.floats("k", &[1, 1, 4, 4], &[2.0; 16]);
+        pool(&mut b, "x", "middle");
+        b.node("Add", &["middle", "k"], &["a"], &[]);
+        pool(&mut b, "a", "b");
+        pool(&mut b, "b", "c");
+        pool(&mut b, "c", "y");
+        let (graph, storage) = prepared(&b);
+        for own in ["x", "middle", "k", "y"] {
+            let own = id(&graph, own);
+            assert_eq!(storage.iter().filter(|root| **root == own).count(), 1);
+        }
+        assert_eq!(storage[id(&graph, "a")], storage[id(&graph, "c")]);
+        assert!(!graph.nodes.iter().any(|n| matches!(n.op, Op::Identity)));
+    }
+}
diff --git a/crates/compushady/src/onnx/passes/mod.rs b/crates/compushady/src/onnx/passes/mod.rs
index 38e7668..c5f200f 100644
--- a/crates/compushady/src/onnx/passes/mod.rs
+++ b/crates/compushady/src/onnx/passes/mod.rs
@@ -2,6 +2,7 @@
 
 pub(crate) mod fold;
 pub(crate) mod fuse;
+pub(crate) mod memory;
 pub(crate) mod resize;
 pub(crate) mod shapes;
 
@@ -12,9 +13,10 @@ use crate::{Error, Result};
 /// few bytes of a file that ask for one.
 const MOST_KERNELS: usize = 1 << 12;
 
-/// Runs the passes. Returns, for every value, the value whose buffer it uses: itself, or the
+/// Runs the passes. Returns, for every value, the value whose buffer it uses: itself, the
 /// input of the Identity nodes it comes through (they move no data; after the shape pass, those
-/// of Reshape, Flatten and whatever else changes no element are Identity).
+/// of Reshape, Flatten and whatever else changes no element are Identity), or a larger value that
+/// is never needed at the same time.
 pub(crate) fn prepare(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Result<Vec<ValueId>> {
     shapes::infer(graph, given)?;
     fuse::fuse(graph)?;
@@ -37,5 +39,6 @@ pub(crate) fn prepare(graph: &mut Graph, given: &[(String, Vec<usize>)]) -> Resu
             storage[node.outputs[0]] = storage[node.inputs[0]];
         }
     }
+    memory::share(graph, &mut storage);
     Ok(storage)
 }
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 76c9568..7e5b245 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -1571,3 +1571,43 @@ fn an_average_pool_of_a_large_window_keeps_its_precision() {
         close(actual, &[0.1])
     });
 }
+
+#[test]
+fn tensors_that_share_buffers_do_not_mix() {
+    // Every step adds to a sum that is read again two steps later, so that values of different
+    // lives take turns in the buffers. Two runs: the second starts with what the first left.
+    const STEPS: usize = 12;
+    let mut b = ModelBuilder::new(12);
+    b.input("x", &[1, 2, 5, 7]).output("y", &[1, 2, 5, 7]);
+    let name = |step: usize| match step {
+        0 => "x".to_string(),
+        STEPS => "y".to_string(),
+        _ => format!("v{step}"),
+    };
+    for step in 1..=STEPS {
+        let (one, two) = (name(step - 1), name(step.saturating_sub(2)));
+        b.node("Sigmoid", &[&one], &[&format!("s{step}")], &[]);
+        b.node("Sub", &[&format!("s{step}"), &two], &[&name(step)], &[]);
+    }
+    let expected = |x: &[f32]| {
+        let mut values = vec![x.to_vec()];
+        for step in 1..=STEPS {
+            let two = &values[step.saturating_sub(2)];
+            let next = values[step - 1].iter().zip(two);
+            values.push(next.map(|(v, two)| 1.0 / (1.0 + (-v).exp()) - two).collect());
+        }
+        values.pop().unwrap()
+    };
+    let model = Model::load(&b.build()).unwrap();
+    for device in devices() {
+        let session = Session::new(&device, &model, Options::default()).unwrap();
+        for scale in [0.1, -0.3] {
+            let x = ramp(70, scale);
+            upload(&device, session.input("x").unwrap().buffer(), &x);
+            session.run().unwrap().wait().unwrap();
+            let y = floats(&device, session.output("y").unwrap().buffer());
+            close(&y[..70], &expected(&x));
+        }
+        clean(&device);
+    }
+}
````

- [ ] **Step 4: Run the tests.**

```bash
cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test -p compushady --features onnx --test onnx -- --test-threads=1
```

Expected: 232 and 45 passed.

- [ ] **Step 5: See that the device test catches a wrong pass.** In `share`, replace `.or_insert((index, index)).1 = index;` with `.or_insert((index, index));` and `*to < first` with `*to <= first` and `last < *from` with `last <= *from`, and run `--test onnx` again. Expected: `tensors_that_share_buffers_do_not_mix` FAILS. Undo the three replacements and see it pass.

- [ ] **Step 6: Commit.**

```bash
git add crates/compushady/src/onnx/passes crates/compushady/tests/onnx.rs
git commit -m "onnx: tensors not needed at the same time share a buffer"
```

---

### Task 2: A thread asks for its values together

**Files:**
- Modify: `crates/compushady/src/onnx/kernels/mod.rs`, `conv.rs`, `matrix.rs`
- Test: the tests of `kernels/mod.rs`, `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `constants`, `storage`, `activation` of `kernels/mod.rs`; the weights' order `[quad][ic][ky][kx]` (vec4) and `[oc][ic][ky][kx]`, which stays.
- Produces: `turns(name: &str, count: usize, step: usize, body: impl Fn(usize) -> String) -> String`. `Kernel` and the bindings do not change.

- [ ] **Step 1: Write the failing tests.** Apply only the tests of the diff below: `conv_of`, `a_small_kernel_reads_all_its_taps_before_it_adds_them`, `a_point_conv_reads_four_channels_a_turn` and `the_taps_of_a_large_kernel_stay_in_loops` in `kernels/mod.rs`; `convs_over_every_number_of_channels_left_over` and `a_kernel_too_large_to_write_out` in `tests/onnx.rs`.

- [ ] **Step 2: Run them to see them fail** (same variables as in Task 1).

```bash
cargo test -p compushady --features onnx --lib onnx::kernels -- --test-threads=1
```

Expected: the three new kernel tests FAIL. The two on the device pass already: they compare results, which must not change.

- [ ] **Step 3: Write the kernels.** The whole change:

````diff
diff --git a/crates/compushady/src/onnx/kernels/conv.rs b/crates/compushady/src/onnx/kernels/conv.rs
index bbafd4e..a9c248c 100644
--- a/crates/compushady/src/onnx/kernels/conv.rs
+++ b/crates/compushady/src/onnx/kernels/conv.rs
@@ -1,11 +1,58 @@
 //! Convolution. Without groups, a thread computes four output channels at once: the input is
 //! read once for the four (ResNet-50 went from 17 ms to 10 ms in the spike). With groups
 //! (depthwise included), one output value per thread. ConvTranspose uses the same two shaders:
-//! only the input value a tap meets differs.
+//! only the input value a tap meets differs. The taps of a small kernel are written out, so that a
+//! thread asks for all their values before it waits for the first (on an RX 6650 XT, 4.0 ms of
+//! ResNet-50's 3x3 convolutions became 1.3).
 
-use super::{Kernel, Operand, activation, constants, storage};
+use super::{Kernel, Operand, activation, constants, storage, turns};
 use crate::onnx::graph::{Graph, Node, Op};
 
+/// The most taps of a kernel that are written out: those of 7x7.
+const MOST_WRITTEN: usize = 49;
+
+/// `acc`, plus the taps of a convolution over `count` input channels, all written out. `x` is read
+/// from channel `first` on; `row` is the index of the first of the weights, a run of them for each
+/// channel. `guarded` when a tap can fall outside the input.
+fn written(kernel: [usize; 2], count: usize, [first, row]: [&str; 2], guarded: bool) -> String {
+    let taps: Vec<(usize, usize)> = (0..kernel[0])
+        .flat_map(|ky| (0..kernel[1]).map(move |kx| (ky, kx)))
+        .collect();
+    let mut out = String::new();
+    // Where each tap is in a channel: the same for all of them.
+    for (tap, (ky, kx)) in taps.iter().enumerate() {
+        out += &format!("    let iy{tap} = y0 + {ky} * DH;\n    let ix{tap} = x0 + {kx} * DW;\n");
+        let place = format!("u32(iy{tap} * IW + ix{tap})");
+        out += &if guarded {
+            format!(
+                "    let in{tap} = iy{tap} >= 0 && iy{tap} < IH && ix{tap} >= 0 && ix{tap} < IW;
+    let p{tap} = select(0u, {place}, in{tap});\n"
+            )
+        } else {
+            format!("    let p{tap} = {place};\n")
+        };
+    }
+    // Four channels a turn where a channel is one value.
+    let step = if taps.len() == 1 { 4 } else { 1 };
+    out + &turns("ic", count, step, |channels| {
+        let (mut reads, mut sums) = (String::new(), String::new());
+        for channel in 0..channels {
+            for tap in 0..taps.len() {
+                let at = channel * taps.len() + tap;
+                let value = format!("x[({first} + ic + {channel}u) * PLANE + p{tap}]");
+                reads += &if guarded {
+                    format!("        let v{at} = select(0.0, {value}, in{tap});\n")
+                } else {
+                    format!("        let v{at} = {value};\n")
+                };
+                reads += &format!("        let w{at} = w[({row} + ic) * TAPS + {at}u];\n");
+                sums += &format!("        acc += v{at} * w{at};\n");
+            }
+        }
+        reads + &sums
+    })
+}
+
 pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
     let Op::Conv {
         transposed,
@@ -34,6 +81,8 @@ pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
             ("OCG", out_channels / group),
             ("OH", oh),
             ("OW", ow),
+            ("PLANE", ih * iw),
+            ("TAPS", kernel[0] * kernel[1]),
         ],
         &[
             ("IH", ih),
@@ -74,6 +123,33 @@ pub(crate) fn conv(graph: &Graph, node: &Node) -> Kernel {
     } else {
         "    let y0 = i32(id.y) * SH - PT;\n    let x0 = i32(id.x) * SW - PL;\n"
     };
+    // A transposed kernel skips most of its taps, a large one would make a long shader.
+    let is_written = !transposed && kernel[0] * kernel[1] <= MOST_WRITTEN;
+    // Whether the last position of an axis reaches past the input.
+    let past = |axis: usize, size: usize, count: usize| {
+        let window = (kernel[axis] - 1).saturating_mul(dilations[axis]);
+        let last = count.saturating_sub(1).saturating_mul(strides[axis]);
+        last.saturating_add(window) >= size
+    };
+    let guarded = pads.iter().any(|pad| *pad != 0) || past(0, ih, oh) || past(1, iw, ow);
+    // The sum over the taps: `x` from channel `first` on, by the weights from the run `row` on.
+    let sums = |first: &str, row_of: &str| {
+        if is_written {
+            return written(*kernel, per_group, [first, row_of], guarded);
+        }
+        format!(
+            "    for (var ic = 0u; ic < ICG; ic++) {{
+        for (var ky = 0; ky < KH; ky++) {{
+            {row}
+            for (var kx = 0; kx < KW; kx++) {{
+                {column}
+                acc += x[(({first} + ic) * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[(({row_of} + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
+            }}
+        }}
+    }}
+"
+        )
+    };
     let name = if *transposed { "ConvTranspose" } else { "Conv" };
     let label = format!(
         "{name} {}x{} {channels}->{out_channels} g{group} @{oh}x{ow} ({})",
@@ -99,16 +175,7 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     if (id.x >= OW || id.y >= OH) {{ return; }}
     let quad = id.z;
     var acc = b[quad];
-{origin}    for (var ic = 0u; ic < ICG; ic++) {{
-        for (var ky = 0; ky < KH; ky++) {{
-            {row}
-            for (var kx = 0; kx < KW; kx++) {{
-                {column}
-                acc += x[(ic * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[((quad * ICG + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
-            }}
-        }}
-    }}
-{act}    let plane = OH * OW;
+{origin}{sums}{act}    let plane = OH * OW;
     let o = quad * 4u * plane + id.y * OW + id.x;
     y[o] = acc.x;
     if (quad * 4u + 1u < OC) {{ y[o + plane] = acc.y; }}
@@ -116,7 +183,15 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     if (quad * 4u + 3u < OC) {{ y[o + 3u * plane] = acc.w; }}
 }}
 ",
-            decl = storage(&["x: array<f32>", "w: array<vec4<f32>>", "b: array<vec4<f32>>"], "y"),
+            decl = storage(
+                &[
+                    "x: array<f32>",
+                    "w: array<vec4<f32>>",
+                    "b: array<vec4<f32>>"
+                ],
+                "y"
+            ),
+            sums = sums("0u", "quad * ICG"),
             act = activation("acc", "vec4<f32>", act),
         );
         let reads = vec![
@@ -147,19 +222,11 @@ fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     let oc = id.z;
     let first = (oc / OCG) * ICG;
     var acc = b[oc];
-{origin}    for (var ic = 0u; ic < ICG; ic++) {{
-        for (var ky = 0; ky < KH; ky++) {{
-            {row}
-            for (var kx = 0; kx < KW; kx++) {{
-                {column}
-                acc += x[((first + ic) * u32(IH) + u32(iy)) * u32(IW) + u32(ix)] * w[((oc * ICG + ic) * u32(KH) + u32(ky)) * u32(KW) + u32(kx)];
-            }}
-        }}
-    }}
-{act}    y[(oc * OH + id.y) * OW + id.x] = acc;
+{origin}{sums}{act}    y[(oc * OH + id.y) * OW + id.x] = acc;
 }}
 ",
         decl = storage(&["x: array<f32>", "w: array<f32>", "b: array<f32>"], "y"),
+        sums = sums("first", "oc * ICG"),
         act = activation("acc", "f32", act),
     );
     let reads = vec![
diff --git a/crates/compushady/src/onnx/kernels/matrix.rs b/crates/compushady/src/onnx/kernels/matrix.rs
index 102ff3f..4ab39c1 100644
--- a/crates/compushady/src/onnx/kernels/matrix.rs
+++ b/crates/compushady/src/onnx/kernels/matrix.rs
@@ -1,7 +1,7 @@
 //! Gemm (a fully connected layer) and MatMul.
 
 use super::map::{ROW, address, coordinates, groups};
-use super::{Kernel, Operand, constants, storage};
+use super::{Kernel, Operand, constants, storage, turns};
 use crate::onnx::graph::{Graph, Node, Op};
 use crate::onnx::view::{View, collapse};
 
@@ -18,14 +18,22 @@ pub(crate) fn gemm(graph: &Graph, node: &Node) -> Kernel {
     };
     // `fits` keeps it within the groups of a dimension.
     let batch = graph.shape(node.inputs[0])[0];
+    let sums = turns("i", *columns, 4, |count| {
+        let (mut reads, mut sums) = (String::new(), String::new());
+        for at in 0..count {
+            reads += &format!("        let v{at} = x[id.y * COLUMNS + i + {at}u];\n");
+            reads += &format!("        let w{at} = w[id.x * COLUMNS + i + {at}u];\n");
+            sums += &format!("        acc += v{at} * w{at};\n");
+        }
+        reads + &sums
+    });
     let source = format!(
         "{header}{decl}
 @compute @workgroup_size(64, 1, 1)
 fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
     if (id.x >= ROWS) {{ return; }}
     var acc = b[id.x];
-    for (var i = 0u; i < COLUMNS; i++) {{ acc += x[id.y * COLUMNS + i] * w[id.x * COLUMNS + i]; }}
-    y[id.y * ROWS + id.x] = acc;
+{sums}    y[id.y * ROWS + id.x] = acc;
 }}
 ",
         header = constants(&[("ROWS", *rows), ("COLUMNS", *columns)], &[]),
diff --git a/crates/compushady/src/onnx/kernels/mod.rs b/crates/compushady/src/onnx/kernels/mod.rs
index 7db54f7..b353959 100644
--- a/crates/compushady/src/onnx/kernels/mod.rs
+++ b/crates/compushady/src/onnx/kernels/mod.rs
@@ -52,6 +52,28 @@ fn sum(open: &str, value: &str, close: &str) -> String {
     )
 }
 
+/// A loop of `name` over `count` values, `step` of them a turn: `body` writes the statements of a
+/// turn over as many values as it is told, from `name` on. What is left over gets a turn of its
+/// own. A thread that waits for one value before it asks for the next is slow: a turn asks for
+/// all of its values first.
+fn turns(name: &str, count: usize, step: usize, body: impl Fn(usize) -> String) -> String {
+    let whole = count - count % step;
+    let mut out = String::new();
+    if whole > 0 {
+        out += &format!(
+            "    for (var {name} = 0u; {name} < {whole}u; {name} += {step}u) {{\n{}    }}\n",
+            body(step)
+        );
+    }
+    if whole < count {
+        out += &format!(
+            "    {{\n        let {name} = {whole}u;\n{}    }}\n",
+            body(count - whole)
+        );
+    }
+    out
+}
+
 /// Constants of these values, which `fits` keeps within the types.
 pub(crate) fn constants(unsigned: &[(&str, usize)], signed: &[(&str, usize)]) -> String {
     let mut out = String::new();
@@ -487,6 +509,67 @@ pub(crate) mod tests {
         assert!(kernel.source.contains("max(acc, vec4<f32>(0.0))"));
     }
 
+    /// The kernel of a Conv of `channels` channels to 4 on a 9x9 input.
+    fn conv_of(channels: i64, kernel: i64, group: i64, attrs: &[Attr]) -> Kernel {
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, channels, 9, 9]).output_of("y", 1, None);
+        let dims = [4, channels / group, kernel, kernel];
+        b.floats(
+            "w",
+            &dims,
+            &vec![1.0; dims.iter().product::<i64>() as usize],
+        );
+        let mut all = vec![Attr::Int("group", group)];
+        all.extend(attrs.iter().map(|attr| match attr {
+            Attr::Ints(name, values) => Attr::Ints(name, values),
+            _ => unreachable!(),
+        }));
+        b.node("Conv", &["x", "w"], &["y"], &all);
+        let (_, mut kernels) = kernels_of(&b);
+        validate(&kernels[0]);
+        kernels.remove(0)
+    }
+
+    #[test]
+    fn a_small_kernel_reads_all_its_taps_before_it_adds_them() {
+        let padded = [Attr::Ints("pads", &[1, 1, 1, 1])];
+        for (channels, group) in [(4, 1), (4, 2), (4, 4)] {
+            let source = conv_of(channels, 3, group, &padded).source;
+            assert!(source.contains("let v8 = select(0.0, x["), "{source}");
+            assert!(!source.contains("let v9"), "{source}");
+            let (last_read, first_sum) = (source.rfind("= w["), source.find("acc +="));
+            assert!(last_read < first_sum, "{source}");
+        }
+        // Nothing falls outside: no test for it.
+        assert!(!conv_of(4, 3, 1, &[]).source.contains("select"));
+        // An even kernel with a stride and a dilation, whose last position ends inside.
+        let spread = [
+            Attr::Ints("strides", &[2, 2]),
+            Attr::Ints("dilations", &[2, 2]),
+        ];
+        assert!(!conv_of(4, 2, 1, &spread).source.contains("select"));
+    }
+
+    #[test]
+    fn a_point_conv_reads_four_channels_a_turn() {
+        // 6 channels: a turn of 4 and one of 2. 3: no loop.
+        let source = conv_of(6, 1, 1, &[]).source;
+        assert!(source.contains("ic < 4u; ic += 4u"), "{source}");
+        assert!(source.contains("let ic = 4u;"), "{source}");
+        assert!(!conv_of(3, 1, 1, &[]).source.contains("for ("));
+        assert!(!conv_of(8, 1, 1, &[]).source.contains("let ic ="));
+    }
+
+    #[test]
+    fn the_taps_of_a_large_kernel_stay_in_loops() {
+        let pads = [Attr::Ints("pads", &[4, 4, 4, 4])];
+        assert!(conv_of(4, 7, 1, &[]).source.contains("let v48"));
+        for group in [1, 4] {
+            let source = conv_of(4, 9, group, &pads).source;
+            assert!(source.contains("ky < KH"), "{source}");
+        }
+    }
+
     #[test]
     fn grouped_conv_computes_one_output_a_thread() {
         let mut b = ModelBuilder::new(12);
diff --git a/crates/compushady/tests/onnx.rs b/crates/compushady/tests/onnx.rs
index 7e5b245..5dc511c 100644
--- a/crates/compushady/tests/onnx.rs
+++ b/crates/compushady/tests/onnx.rs
@@ -1594,7 +1594,10 @@ fn tensors_that_share_buffers_do_not_mix() {
         for step in 1..=STEPS {
             let two = &values[step.saturating_sub(2)];
             let next = values[step - 1].iter().zip(two);
-            values.push(next.map(|(v, two)| 1.0 / (1.0 + (-v).exp()) - two).collect());
+            values.push(
+                next.map(|(v, two)| 1.0 / (1.0 + (-v).exp()) - two)
+                    .collect(),
+            );
         }
         values.pop().unwrap()
     };
@@ -1611,3 +1614,52 @@ fn tensors_that_share_buffers_do_not_mix() {
         clean(&device);
     }
 }
+
+#[test]
+fn convs_over_every_number_of_channels_left_over() {
+    // A 1x1 Conv and a Gemm read four values a turn: 1 to 9 channels leave 0 to 3 of them over.
+    for channels in 1..=9usize {
+        let x = ramp(channels * 5 * 6, 0.02);
+        let weights = ramp(5 * channels, 0.01);
+        let bias = ramp(5, 0.1);
+        let mut b = ModelBuilder::new(12);
+        let dims = [5, channels as i64, 1, 1];
+        b.input("x", &[1, channels as i64, 5, 6])
+            .output("y", &[1, 5, 5, 6]);
+        b.floats("w", &dims, &weights).floats("c", &[5], &bias);
+        b.node("Conv", &["x", "w", "c"], &["y"], &[]);
+        let window = square(1, 1, 0);
+        let (expected, _) = reference_conv(&x, [channels, 5, 6], &weights, &bias, window, 1);
+        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
+
+        let x = ramp(channels, 0.02);
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, channels as i64]).output("y", &[1, 5]);
+        b.floats("w", &dims[..2], &weights).floats("c", &[5], &bias);
+        b.node("Gemm", &["x", "w", "c"], &["y"], &[Attr::Int("transB", 1)]);
+        let expected: Vec<f32> = (weights.chunks(channels).zip(&bias))
+            .map(|(row, bias)| row.iter().zip(&x).fold(*bias, |sum, (w, x)| sum + w * x))
+            .collect();
+        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
+    }
+}
+
+#[test]
+fn a_kernel_too_large_to_write_out() {
+    let pad9 = square(9, 1, 4);
+    let x = ramp(4 * 10 * 11, 0.02);
+    for group in [1usize, 4] {
+        let per_group = 4 / group;
+        let weights = ramp(4 * per_group * 81, 0.01);
+        let mut b = ModelBuilder::new(12);
+        b.input("x", &[1, 4, 10, 11]).output("y", &[1, 4, 10, 11]);
+        b.floats("w", &[4, per_group as i64, 9, 9], &weights);
+        let attrs = [
+            Attr::Int("group", group as i64),
+            Attr::Ints("pads", &[4, 4, 4, 4]),
+        ];
+        b.node("Conv", &["x", "w"], &["y"], &attrs);
+        let (expected, _) = reference_conv(&x, [4, 10, 11], &weights, &[0.0; 4], pad9, group);
+        run(&b, Options::default, &x, "y", |y, _| close(y, &expected));
+    }
+}
````

- [ ] **Step 4: Run the tests.**

```bash
cargo test -p compushady --features onnx --lib onnx:: -- --test-threads=1
cargo test -p compushady --features onnx --test onnx -- --test-threads=1
cargo clippy -p compushady --features onnx --tests
```

Expected: 235 and 47 passed, no new clippy warning in `src/onnx`.

- [ ] **Step 5: Commit.**

```bash
git add crates/compushady/src/onnx/kernels crates/compushady/tests/onnx.rs
git commit -m "onnx: a thread asks for its values together"
```

---

### Task 3: Every machine, the timings and the docs

**Files:**
- Modify: `crates/compushady/README.md` ("Timings"), `docs/superpowers/specs/2026-12-22-onnx-design.md`

**Interfaces:**
- Consumes: the commits of Tasks 1 and 2. Produces: nothing for later tasks.

- [ ] **Step 1: The models and the conformance cases on both Linux GPUs.** `git archive HEAD` into a new folder there, `touch` its sources, then `--release`, with `COMPUSHADY_ONNX_MODELS=$R/models COMPUSHADY_ONNX_CASES=$R/cases COMPUSHADY_TEST_BACKEND=vulkan CARGO_TARGET_DIR=$R/target` (`R=/var/tmp/roberto-compushady-onnx`), once with each of `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/{radeon,nvidia}_icd.json`:

```bash
cargo test --release -p compushady --features onnx --test onnx_models --test onnx_conformance --test onnx --test onnx_image -- --test-threads=1 --nocapture
```

Expected on each: 6, 1, 47 and 12 passed; `314 cases, 221 passed, 93 refused as listed`.

- [ ] **Step 2: The same on the Mac**, with `COMPUSHADY_ONNX_CASES=$HOME/compushady-work/onnx/onnx-cases`. Expected: the same numbers, on Metal and on Vulkan.

- [ ] **Step 3: The browser.** On this PC:

```bash
python scripts/test_web.py --adapter swiftshader
```

Expected: 11 Rust and 73 JavaScript tests passed. Then in Chrome on the RX 6650 XT, with `--adapter gpu --layer js --no-build --onnx-models $R/models --onnx-cases $R/cases` and a `js/dist` built here. Expected: 80 passed, the six models match.

- [ ] **Step 4: C and Python.** On WARP: `cargo test -p compushady-capi onnx:: -- --test-threads=1` (4 passed) and, with the library built as Task 3 of `2026-12-23-onnx-python.md` says, `cd test && python -m unittest test_onnx` with the same WARP variables. Expected: OK, none skipped for a missing module.

- [ ] **Step 5: Time the six models** on both Linux GPUs, three launches each, before (`main`) and after, with `examples/onnx_bench.rs`, under the lock:

```bash
$R/target/release/examples/onnx_bench $R/models/yolo11n.onnx $(cat $R/models/yolo11n.shape)
```

Expected: near the table above. If a model is more than 5% slower than before on either card (YOLO11n-seg on NVIDIA is the one to watch), stop and report it.

- [ ] **Step 6: Apply the docs**, with the numbers of Step 5 in place of the draft's:

````diff
diff --git a/crates/compushady/README.md b/crates/compushady/README.md
index 3215a72..b311774 100644
--- a/crates/compushady/README.md
+++ b/crates/compushady/README.md
@@ -2509,18 +2509,21 @@ device.submit(list)?.wait()?;
 `examples/onnx_bench.rs` times a model:
 `cargo run --release -p compushady --features onnx --example onnx_bench -- model.onnx 1 3 224 224`.
 
-Milliseconds for one run, Vulkan, 2026-12-22 (median of 50 runs, then of three launches). The GPU
+Milliseconds for one run, Vulkan, 2026-12-24 (median of 50 runs, then of three launches). The GPU
 times are of `run` and the wait for it: upload and readback are not included, and the input buffer
-is not filled. onnxruntime 1.32.0 ran on the CPU, an Intel Core i7-8700.
+is not filled. onnxruntime 1.32.0, timed on 2026-12-22, ran on the CPU, an Intel Core i7-8700.
 
 | Model | Input | Radeon RX 6650 XT | GeForce GTX 1070 Ti | onnxruntime, i7-8700 |
 |---|---|---|---|---|
-| SqueezeNet 1.1 | 1x3x224x224 | 1.33 | 1.73 | not timed |
-| MobileNetV2 | 1x3x224x224 | 3.28 | 1.79 | not timed |
-| ResNet-50 | 1x3x224x224 | 10.66 | 14.52 | not timed |
-| YOLO11n | 1x3x640x640 | 6.84 | 11.36 | 24.95 |
-| YOLO11n-seg | 1x3x640x640 | 9.21 | 16.62 | 33.19 |
-| YOLOX-Nano | 1x3x416x416 | 2.81 | 2.41 | 4.63 |
+| SqueezeNet 1.1 | 1x3x224x224 | 0.62 | 1.60 | not timed |
+| MobileNetV2 | 1x3x224x224 | 1.03 | 1.73 | not timed |
+| ResNet-50 | 1x3x224x224 | 4.50 | 13.06 | not timed |
+| YOLO11n | 1x3x640x640 | 4.29 | 11.00 | 24.95 |
+| YOLO11n-seg | 1x3x640x640 | 5.99 | 16.64 | 33.19 |
+| YOLOX-Nano | 1x3x416x416 | 1.94 | 2.46 | 4.63 |
+
+The tensors between the nodes take turns in a few buffers: 18.5 MB for YOLO11n, whose tensors add up
+to 140.5 MB, and 9.2 MB for ResNet-50 (62.2 MB). The weights, the inputs and the outputs come on top.
 
 ### Tests
 
diff --git a/docs/superpowers/specs/2026-12-22-onnx-design.md b/docs/superpowers/specs/2026-12-22-onnx-design.md
index 304d4ae..66037ea 100644
--- a/docs/superpowers/specs/2026-12-22-onnx-design.md
+++ b/docs/superpowers/specs/2026-12-22-onnx-design.md
@@ -1,7 +1,7 @@
 # compushady::onnx — design
 
-Date: 2026-12-22. Status: approved design; steps 1 to 5 of the build order are implemented, step
-6 is not.
+Date: 2026-12-22. Status: approved design; the six steps of the build order are
+implemented.
 
 ## Goal
 
@@ -27,9 +27,10 @@ RADV), batch 1, 224x224, with another job loading the machine:
 Outputs matched onnxruntime to about 1e-5 with identical top-5. Naive convolution (one thread per
 output value, no fusion) gave 17 ms for ResNet-50; computing four output channels per thread and
 folding BatchNormalization, Relu and Clip into the convolution gave the numbers above. Depthwise
-convolutions stayed naive, which is why MobileNetV2 only ties the CPU. compushady itself needed no
-changes. Not measured: GPU runtimes (onnxruntime GPU providers, TensorRT, ncnn), other backends,
-memory use.
+convolutions stayed naive. (Step 6 measured each dispatch: they were 6% of MobileNetV2 on that card,
+not what held it back. Threads that waited for one value before asking for the next were.) compushady
+itself needed no changes. Not measured: GPU runtimes (onnxruntime GPU providers, TensorRT, ncnn),
+other backends, memory use.
 
 ## Scope of the first version
 
@@ -177,11 +178,13 @@ or opset we do not handle is an error, not a guess.
 3. Texture helpers.
 4. C API and Python module.
 5. wasm and JS package.
-6. Buffer reuse and depthwise-convolution tuning.
+6. Buffer reuse and depthwise-convolution tuning, which became the tuning of every convolution and
+   of Gemm.
 
 Each step lands on its own and leaves main working.
 
 ## Later
 
-Half floats, int8-quantized models, transformers, input sizes that change without a rebuild,
-a shadewire emitter behind `kernels`.
+Four channels side by side in memory (NC4HW4), which may suit 1x1 convolutions better (not tried);
+Concat and Split without copies; half floats, int8-quantized models, transformers, input sizes that
+change without a rebuild, a shadewire emitter behind `kernels`.
````

- [ ] **Step 7: Commit.**

```bash
git add crates/compushady/README.md docs/superpowers/specs/2026-12-22-onnx-design.md
git commit -m "onnx: timings and memory after step 6"
```

- [ ] **Step 8: Clean up** the folders this plan made on Linux and the Mac (`spike6`, `prof6`, `draft6`, `x-base`, `x-mem`, `x-all`, `b10-*`, `bench6-*`, `bench9`, `run6.sh` to `run10.sh`, `check8.sh` to `check10.sh`). Leave `models`, `cases`, `target` and everything else.
