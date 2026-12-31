# compushady::onnx step 11, part 4 (loops and nested graphs) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `Runner` Loop, Scan, SequenceMap and an If inside of an If, which takes the ONNX suite from 1747 to 1802 passing cases of 2251, with loops that keep their work on the GPU and limits on what a file can ask for.

**Architecture:** A new unit, `control.rs`, runs the operators that have graphs of their own. One small async function makes the passes; what each operator does between them is a plain state machine (`trait Passes`). Values that are only carried from pass to pass stay on the GPU, and a compiled island goes back for the next pass. `Room`, which counts the memory of a run, also counts passes and looks at the clock.

**Tech Stack:** Rust 2024. No new crates: the `onnx` feature turns on `js-sys` on wasm32, which the browser build has already.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 11, part 4; "Files from elsewhere" under "Costs and risks").

## Global Constraints

- What we do not handle is an error that names the node of the file: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- A model file is not trusted: no panic, no endless loop with default options, no overflow of a stack of 1 MiB (debug build), and no tensor or working copy before `Room` or `Call` finds room for it.
- `Session` gives the same results as before for every model it takes, and goes on refusing an If inside of an If, Loop, Scan and SequenceMap.
- The text of ONNX 1.24 decides. Python's evaluator does not follow it for a Loop without a condition, and cannot check a Scan with other axes or directions: expected values for these are worked out by hand in the test.
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`, `COMPUSHADY_ONNX_CASES=X:/claude-onnx-cases8`.
- Build once with `--no-run`, then run the test programs side by side.
- Linux: the Linux box, in its test folder, `nice` builds with `-j 4`, GPU runs under the lock, one card after the other. Send the whole tree with `git archive`: the workspace names crates in `examples`. Check that the binary is the new one.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole part was built and run. It is four commits on the local branch `onnx-loops-draft`, one for each of the tasks 1 to 4, on top of `eb623f7`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code. The draft has not been reviewed.

| Task | Commit | Cases that pass | Need operators we lack | Open, listed |
|---|---|---|---|---|
| before | | 1747 | 300 | 204 |
| 1 | 4b9fca2 | 1751 | 300 | 200 |
| 2 | a5ea170 | 1802 | 249 | 200 |
| 3 | 6aed56b | 1802 | 249 | 200 |
| 4 | 345a3f9 | 1802 | 249 | 200 |

What else the draft showed, on this PC:

- On WARP the suite passes 1802 cases with a device, 324 of them wholly on the GPU (324 before too). 670 unit tests of `onnx::`, `onnx` 72, `onnx_runner` 87, `onnx_loops` 13, `onnx_suite` 4 and `onnx_conformance` pass.
- A loop of 40 passes with a MatMul and an Add compiles its islands once: `compiled()` is 4 after the first run and after the fourth. A loop whose state grows in every pass stops compiling after 8 passes, in later runs too.
- Stack: 64 graphs in one another, of If, Loop or Scan, run in 768 KB in a debug build. With async code for each operator a Loop took 3 MB and a Scan 8 MB: that is why there is one driver.
- Time (release, CPU): 5.4 µs for a pass with one Add of a scalar, so 2^24 passes take about 90 seconds. Recurrence (MatMul, Add, ReduceSum) for each pass: 0.46 ms on the CPU and 2.1 ms on WARP at 64x64, 24.5 and 18.4 ms at 256x256.
- With a time limit of 100 ms, nine operators that would take minutes stop after 0.1 to 1.4 seconds (debug build).
- The browser package compiles for wasm32. **It was not run in a browser.**

**No real GPU has run the draft.** It builds on the Linux box, but the lock was taken by other work: Task 3 runs it there first.

Not covered: the Mac, a browser, damaged models with loops in them, and the speed of a real model with a loop.

## Decisions to know about

- **Two limits, not one.** `RunnerOptions::passes(most)` limits the passes of all loops of a run together and is on by default, at 2^24: it is the same on every computer. `RunnerOptions::time(Duration)` is off unless given: a default would make slow computers fail where fast ones pass. With default options a file can still ask for hours, with large nodes in a long loop. The documentation has to say so.
- **The limits are not in the JavaScript, Python, C or Godot interfaces.** Those use the defaults. Add them when somebody asks.
- **A time limit does not stop a device.** The clock is looked at before each node and pass, and inside of the CPU operators whose work is not in proportion to their data: MatMul, Gemm, Einsum, Conv, ConvTranspose, the pools, LRN, Det, LinearAttention, CausalConvWithState, GroupedMatMul. Dispatches and compiling are waited for.
- **A Loop without a condition input ignores the condition of its body,** as ONNX's text says. A negative trip count is no pass.
- **A loop that makes no pass** gives its scan outputs the type and shape that the file says of the body's outputs, with 0 for a dimension it leaves open, as onnxruntime does. If the file does not give the type, it is `Unsupported`.
- **The shape of a state may change in a Loop, not in a Scan.** Scan outputs keep one shape and type, else the model is wrong.
- **The 8 cases with other sequence operators stay out** (6 expanded SequenceMap, test_loop13_seq, test_loop16_seq_none): their operators come with step 13. SequenceMap itself is here, as it is one more loop.
- **`runner.rs` changes its shape.** `Graph::run` becomes a small async function around `Going`, whose `to_next_graph` runs all nodes up to the next one with a graph. What it does for each node is unchanged.
- **Three idle copies of an island are kept instead of two:** one loop uses three. They hold up to half as much more GPU memory.
- **After 8 new sets of shapes in a row a node is not compiled for others ever again** in that `Runner`. Today the count starts again as soon as a run meets a set that was kept, which a growing loop does in every run: it compiled 24 times in three runs. This is what the documentation says already, but it also holds for models without loops.
- **A Slice whose bounds come from the pass number** meets new constants in every pass and goes to the CPU after 8. Left for step 15.

## Files

| File | What it does after this part |
|---|---|
| `src/onnx/control.rs` (new) | If, Loop, Scan, SequenceMap: `knows`, `run`, `Around`, `Running`, `trait Passes` |
| `src/onnx/proto.rs` | Reads graphs up to 64 deep (`MOST_GRAPHS`) |
| `src/onnx/runner.rs` | `Graph`, `Going`, the options `passes` and `time` |
| `src/onnx/islands.rs` | Islands that go back between passes |
| `src/onnx/cpu/mod.rs` | `Room`: memory, passes, time |
| `tests/onnx_loops.rs` (new) | All tests of this part but the suite |

All paths below are in `crates/compushady`.

---

### Task 1: Graphs inside of one another

**Files:**
- Create: `src/onnx/control.rs`
- Modify: `src/onnx/{proto,runner,mod,islands,stretch}.rs`, `src/onnx/cpu/mod.rs`, `tests/onnx_suite.rs`, `tests/onnx_suite_open.txt`
- Test: `tests/onnx_runner.rs`

**Interfaces:**
- Produces: `control::knows(op: &str) -> bool`; `control::run<'a>(node: &'a Node, slots: &'a [Option<&'a Slot>], around: Around<'a>)`, a boxed future of `Result<Vec<Slot>>`; `Around { scope, room, gpu, report }`, `Copy`; `Graph::run_inside(&self, inputs: Vec<Slot>, around: Around)`; `Room::new(bytes)`, `Room::take(bytes, name)`, `Room::give(bytes)`; `proto::MOST_GRAPHS` and `proto::too_many_graphs()`; `cpu::Kernel`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 4b9fca2`, reworded to "onnx: graphs inside of one another".
- [ ] **Step 2: Run the suite's CPU test**

```bash
cargo test -p compushady --features onnx --test onnx_suite -- --nocapture --exact suite
```

Expected: `1751 pass, 300 need operators we do not have, 200 are open as listed`.

- [ ] **Step 3: Test the depth** in `onnx_runner.rs`. The full helper `nested(count)` is in `tests/onnx_loops.rs` of `345a3f9` (`git show 345a3f9:crates/compushady/tests/onnx_loops.rs`); Task 2 brings that file, so call the copy here `nested_ifs` and let Task 2 delete it.

```rust
#[test]
fn ifs_in_one_another() {
    let run = || {
        let model = Model::load(&nested_ifs(64).build()).unwrap();
        let runner = Runner::new(&model, RunnerOptions::default()).unwrap();
        let made = runner.run(&[("x", list(&[1.0f32]))]).unwrap();
        assert_eq!(made[0].1.array().unwrap().to_vec::<f32>().unwrap(), [1.0]);
    };
    let small = std::thread::Builder::new().stack_size(1 << 20);
    small.spawn(run).unwrap().join().unwrap();
    let error = Model::load(&nested_ifs(65).build()).and_then(|m| Runner::new(&m, RunnerOptions::default()));
    assert!(error.err().unwrap().to_string().contains("more than 64 deep"));
}
```

- [ ] **Step 4: Read the code against these rules,** adding a test in `onnx_runner.rs` for each that has none:
  - A branch reads names of every graph around it, and its own name hides one of the same name outside. A name that only a graph three levels in reads is not dropped before the outer node.
  - A file with 100,000 graphs in one another is an error of `Model::load` and does not overflow the stack; so is one in a function's body, and in a node that no `Runner` knows.
  - 64 functions that each hold an If work, and one more is an error.
  - An operator that is missing in the innermost graph is in "ONNX operators not supported".
  - `Runner::report` names the nodes of the inner graphs, `Nowhere` for those not taken.
  - A `Session` refuses an If inside of an If with the same message as before.
  - The memory a run holds is 0 again after it: with `Room` counted by hand in a unit test, for a taken inner branch and for one that fails.
- [ ] **Step 5: Run** `onnx::` unit tests, `onnx`, `onnx_runner` and `onnx_suite` on WARP. Format and commit as "onnx: tests of graphs inside of one another".

### Task 2: Loop, Scan and SequenceMap on the CPU

**Files:**
- Create: `tests/onnx_loops.rs`
- Modify: `src/onnx/{control,runner,graph,stretch}.rs`, `src/onnx/cpu/mod.rs`, `Cargo.toml` (the test), `tests/onnx_suite.rs`, `tests/onnx_runner.rs`

**Interfaces:**
- Consumes: Task 1.
- Produces: `trait Passes { next, reads, take, done }`, implemented by `Loop`, `Scan`, `Batches` (Scan of operator set 8) and `Mapped`; `RunnerOptions::passes(self, most: u64) -> Self`; `Room::limited(bytes, passes)`, `Room::pass() -> Result<()>`; `Graph.declared: Vec<(ElementType, Option<Vec<Dim>>)>`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick a5ea170`, reworded to "onnx: Loop, Scan and SequenceMap". Delete `nested_ifs` and its test from `onnx_runner.rs`: `graphs_in_one_another` is the same for all four.
- [ ] **Step 2: Run the suite and the tests**

```bash
cargo test -p compushady --features onnx --test onnx_suite -- --nocapture --exact suite
cargo test -p compushady --features onnx --test onnx_loops -- --test-threads=1
```

Expected: `1802 pass, 249 need operators we do not have, 200 are open as listed`, and 10 tests pass.

- [ ] **Step 3: Read the code against these rules,** adding a test in `onnx_loops.rs` for each that has none:
  - Loop: M of shape `[]` and `[1]`; the condition may be of shape `[1]`; pass numbers are int64 from 0; an output of the body that is one of its inputs, an initializer, or a name from outside; trailing outputs of the node left out, and one in the middle with an empty name; a state that is a sequence; strings as state and as scan output.
  - Loop with no pass: the outputs are the initial values, and a scan output without a declared type is `Unsupported` that names it.
  - Scan: every combination of axis and direction of an input and an output of rank 3; negative axes; two scan inputs of different lengths are an error; no states; a length of 0; an axis of an output is one of rank + 1.
  - Scan of operator set 8: a batch of 0; without `sequence_lens`; outputs of the shorter ones end in zeros. Set 9 refuses `directions`, set 8 the four attributes of set 9.
  - SequenceMap: sequences of sequences are not of ONNX, and an error; no elements gives empty sequences; several outputs.
  - A body with the wrong number of inputs or outputs, and a missing initial value, are `Error::Value`.
  - Every pass counts, also in loops inside of loops and of functions. `passes(0)` lets a model without loops run.
  - Memory: 1000 passes need what 2 do. Stacked outputs count while they grow; the last joining may take a working copy, checked before it is made. Ask for 2^40 passes with a scan output and little memory: an error soon.
- [ ] **Step 4: Damaged models.** Add the models of `nested_loops(3, "Loop")`, `nested_loops(3, "Scan")` and the Loop of `what_a_loop_stacks` to the way `damaged_functions` in `onnx_runner.rs` works (2,000 copies, one byte changed each, `RunnerOptions::default().passes(1000).memory(1 << 24)`): each runs or is an error, without a panic, in under a minute together.
- [ ] **Step 5: Run** `onnx::` unit tests, `onnx_loops`, `onnx_runner` and `onnx_suite` on WARP. Format and commit as "onnx: tests of loops".

### Task 3: Islands inside of loops

**Files:**
- Modify: `src/onnx/{islands,control}.rs`
- Test: `tests/onnx_loops.rs`

**Interfaces:**
- Consumes: `control::Running` of Task 2.
- Produces: `Gpu::in_use(&self) -> usize`; `Gpu::next_pass(&self, before: usize) -> Result<()>`, async; `Islands::give_back(place, id, compiled)`; `Compiled.fence: Option<Fence>`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 6aed56b`, reworded to "onnx: islands that serve every pass of a loop".
- [ ] **Step 2: Run its tests.** Expected: PASS, `[4, 4, 4, 4]` compiled in `a_loop_compiles_its_body_once`.

```bash
cargo test -p compushady --features onnx --test onnx_loops -- --test-threads=1 --nocapture compil
```

- [ ] **Step 3: Check the test can fail.** Leave out the call of `next_pass` in `control.rs` for a moment: `compiled` must grow with the passes. Put it right again.
- [ ] **Step 4: Read the code against these rules,** adding a test for each that has none:
  - No buffer is written while work that reads it is in flight: the fence is waited for before an island goes back in `next_pass`. An island that goes back when the run ends (`Drop for Gpu`) has a fence too: if one of its outputs was never read, the next run could write its inputs too early. Wait for the fence there or where the island is used again. A browser cannot block and its queue is in order: nothing to wait for.
  - A run that is dropped during `next_pass` (`run_async`) loses at most its islands: the next run compiles or uses others and is right.
  - A state that stays on the GPU holds its island until the pass after the next one, and `held` goes down when it goes back: 1000 passes under a memory limit of 100,000 bytes stay on the GPU.
  - A loop inside of a loop: the inner one gives back only its own islands (`in_use`), and 20 passes of 20 compile no more than one of each.
  - Two threads with one `Runner` and a loop: right results, and nobody's island is used twice at once.
  - The report says `Gpu` for a node of a body only if it was there in every pass.
  - After 8 new sets of shapes in a row a place compiles no more, but still uses the up to 4 sets that it has, with and without loops: a test of each.
- [ ] **Step 5: Both Linux cards.** WARP computes on the CPU and hides mistakes in what waits for what. Run `onnx_loops` in a release build on the AMD and the NVIDIA card, with `COMPUSHADY_TEST_DEBUG=1` and without, under the lock with a wait long enough for the queue. Expected: all pass, no validation message, `[4, 4, 4, 4]` compiled. A failure here is to be understood before Task 4.
- [ ] **Step 6: Run** `onnx::` unit tests, `onnx_loops` and `onnx_runner` on WARP. Format and commit as "onnx: tests of islands inside of loops".

### Task 4: A limit on the time of a run

**Files:**
- Modify: `src/onnx/cpu/{mod,matrix,einsum,window,recurrent}.rs`, `src/onnx/runner.rs`, `Cargo.toml`
- Test: `tests/onnx_loops.rs`

**Interfaces:**
- Produces: `RunnerOptions::time(self, most: Duration) -> Self`; `Room::limited(bytes, passes, time: Option<Duration>)`, `Room::in_time() -> Result<()>`, `Room::work(steps: usize) -> Result<()>`, which looks at the clock after every 2^20 multiplications.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 345a3f9`, reworded to "onnx: a limit on the time of a run".
- [ ] **Step 2: Run its tests.** Expected: each operator prints a time under 5 seconds.

```bash
cargo test -p compushady --features onnx --test onnx_loops -- --test-threads=1 --nocapture in_time never_ends
```

- [ ] **Step 3: Look for what is missing.** For every function in `cpu::kernel`: is its work in proportion to its inputs and outputs, up to a logarithm? If not, it calls `Room::work`, and joins `a_large_node_stops_in_time`. Known to look at: Resize with `antialias`, the sum of a CumSum with `reverse`, TopK, Unique by an axis, OneHot, LinearAttention, CausalConvWithState and GroupedMatMul (the last three call it, but no test has them).
- [ ] **Step 4: Read the code against these rules,** adding a test for each that has none:
  - `Duration::ZERO` is an error for a model with a node, `Duration::MAX` is no limit and no panic.
  - Products given to `work` do not overflow on wasm32, where a `usize` has 32 bits: saturate.
  - Without a limit nothing asks for the time (`end` is `None`).
  - After an error of time the same `Runner` runs again, with the right result.
  - The error in a loop names the node.
- [ ] **Step 5: Is it free?** Release build, `onnx_suite`'s CPU test and a Conv of `[1, 64, 112, 112]` by `[64, 1, 3, 3]` with 64 groups and one of `[1, 64, 56, 56]` by `[64, 64, 1, 1]`, median of 20, before and after this task. More than 3% slower is a finding.
- [ ] **Step 6: Run** `onnx::` unit tests, `onnx_loops`, `onnx_suite` and `cargo check -p compushady-wasm --target wasm32-unknown-unknown`. Format and commit as "onnx: tests of the time limit".

### Task 5: Documentation, speed, other platforms

**Files:**
- Modify: `src/onnx/mod.rs`, `js/test/onnx_tests.js`, `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (from the root)

- [ ] **Step 1: The documentation** in `onnx/mod.rs`:
  - Replace "An If inside of an If is unsupported, unless it is in a function that a branch of the outer one calls. So are sparse tensors and weights in external data files." with "Graphs inside of one another are at most 64 deep. Sparse tensors and weights in external data files are unsupported." It stays true for a `Session` in the list above.
  - Add to that list: "A Loop or Scan that makes no pass needs the type of what it stacks in the file."
  - Replace "Nothing bounds the time of a run: a small file can ask for hours of it." with "The loops of a run make at most [`RunnerOptions::passes`] passes together. Nothing else bounds the time of a run unless [`RunnerOptions::time`] is given: a small file can ask for hours of it."
  - In "When a device is worth it": "The nodes in the body of a Loop or Scan are compiled once for all passes if their shapes stay the same, and each pass counts as a run. What is only carried from pass to pass stays on the GPU; a condition that the body computes, and what is stacked, is read back in every pass."
  - In the text about the report: "A node in the body of a loop is on the GPU if it was there in every pass."
  - Add Loop, Scan and SequenceMap to the lists of what a `Runner` has.
- [ ] **Step 2: Run everything of `onnx` on WARP.** Expected: `onnx::` unit tests, `onnx`, `onnx_image` 13, `onnx_loops`, `onnx_runner`, `onnx_conformance`, `onnx_suite` (1802) and `onnx::` of `compushady-capi` pass; `cargo check` of `compushady-godot` too; clippy and `cargo doc` say nothing new of `onnx`.
- [ ] **Step 3: The browser.** Build the JavaScript package and run its tests on SwiftShader, WebGPU and WebGL2, with one new test in `onnx_tests.js`: the recurrence of `onnx_loops.rs`, 40 passes of 16x16, with and without the device. In the suite expect the native number less the cases that need strings, sequences or optionals in JavaScript: every difference is explained by name. Write the size of the wasm file before and after, plain and with gzip -9, into the spec under "Size".
- [ ] **Step 4: Linux and the Mac.** `onnx_loops`, `onnx_suite` and `onnx_runner` on both Linux cards, with and without validation layers, and on the Mac. Expected: the same numbers and no validation message.
- [ ] **Step 5: Measure** with `SPEED=1 onnx_loops --ignored speed` in a release build on both Linux cards, when the box is idle enough that two runs agree within 10%. Write into the spec from which size on a loop is faster on the device.
- [ ] **Step 6: The spec.** Mark part 4 as done, with 1802. Take "Nothing limits the time of a run. Step 11." out of what is open. Add for step 15: a Slice or Gather whose place comes from the pass number, inside the island; the condition of a loop without a read back. Commit as "onnx: score, speed and size of the loops".
