# compushady::onnx step 11, part 2 (moving data by index) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `Runner` 19 more operators on the CPU (gathering and scattering by index, sorting, rearranging, Upsample and Det), which takes the ONNX suite from 1288 to 1404 passing cases of 2251, and test random graphs of mixed operators against the GPU.

**Architecture:** An operator of this kind works out one offset for each element of its output, and `Array::take` copies the elements, whatever their type. Four new files hold the families: `cpu/index.rs`, `cpu/scatter.rs`, `cpu/rearrange.rs` and `cpu/order.rs`. A scatter without a reduction takes from the data and the updates joined into one tensor. `Session` and the islands do not change.

**Tech Stack:** Rust 2024, plain JavaScript for the browser test. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 11, whose parts are listed there).

## Global Constraints

- `Session`, `passes`, `kernels`, `stretch` and `islands` do not change, and their tests stay as they are. In `graph.rs` only `check_form` learns the new operators.
- What we do not handle is an error that names the node: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- A model file is not trusted: no panic, and no tensor or working copy is allocated before `Call::elements`, `numbers`, `copies_fit`, `strings_fit` or `bytes_fit` finds room for it. Every index is checked before it is used.
- Operators that only move elements take every type, strings and those of less than a byte too. Those that compute or compare take what `Array::numbers` reads.
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`, `COMPUSHADY_ONNX_CASES=X:/claude-onnx-cases8`.
- Build once with `--no-run`, then run the test programs side by side, but `onnx_suite` on its own: its device tests use six threads.
- Linux: the Linux box, in its test folder, `nice` builds with `-j 4`, GPU runs under the lock, one card after the other. Build again after new sources are unpacked, and check that the binary is the new one.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole part was built and run. It is five commits on the local branch `onnx-indexing-draft`, one for each task, on top of `d01a8ad`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code. The draft has not been reviewed, and it has no unit tests of the new operators.

| Task | Commit | Cases that pass | Need operators we lack | Open, listed |
|---|---|---|---|---|
| before | | 1288 | 769 | 194 |
| 1 | 6241225 | 1325 | 728 | 198 |
| 2 | df1f429 | 1349 | 704 | 198 |
| 3 | e066411 | 1387 | 666 | 198 |
| 4 | 1358531 | 1404 | 649 | 198 |
| 5 | 4bea85f | 1404 | 649 | 198 |

What else the draft showed, all on this PC:

- With a device (WARP) the same 1404 cases pass, and 222 of them are wholly on the GPU, as before.
- 8,472 random models of one node, 18 of the 19 operators, against the evaluator of onnx 1.24.0: 8,446 agree. The other 26 are Trilu of strings, where the evaluator puts `"0"` in the empty triangle and we put empty strings. It has no Scatter, and refused half of the cases of OneHot.
- 60 random graphs of 12 steps, CPU against WARP, are the same to the last bit, with 724 nodes on the GPU and 870 on the CPU, in 7 seconds.
- 16,570 damaged models were built and 7,377 of them ran to the end; none panicked.
- `onnx_runner` (39) and `onnx_conformance` pass, and the browser's crate compiles.

Not covered: Linux, the Mac, a browser, and any GPU.

## Decisions to know about

- **4 cases stay open,** not the 0 that the spec's "up to 1408" hoped for: AffineGrid spelled out as simpler operators has an If inside of an If. Part 4 does those.
- **No operator gets a GPU kernel.** That is step 15. A GatherElements in the middle of a model splits its island in two.
- **Several updates for one place, without a reduction:** the last one stays. ONNX does not allow them.
- **The mean of floats** is right also where the sum is too large for an f64, as ONNX asks. That of integers is rounded down.
- **`add` of booleans is their Or, `mul` their And,** as numpy has it. ONNX does not say. A mean of booleans, and any reduction of strings, is an error.
- **A NaN is larger than every number and equal to another NaN,** in TopK and in Unique. ONNX does not say; numpy sorts so.
- **TopK with a k of 0 gives empty tensors.** ONNX speaks of a positive k, but models compute k as the smaller of two sizes, and onnxruntime takes 0.
- **TopK with `sorted` 0 sorts all the same:** any order is right then.
- **Indices of int32 in GatherND and ScatterND** are taken in every operator set, though ONNX has them from 29 on. Nothing else could be meant.
- **Upsample runs through the code of Resize,** which has the same rules in operator set 10. Scales below 1 are an error, as ONNX says.
- **Scatter from operator set 11 on and Upsample from 10 on** are errors: ONNX replaced them.

---

### Task 1: Reading by index

**Files:**
- Create: `crates/compushady/src/onnx/cpu/index.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,data}.rs`, `crates/compushady/src/onnx/graph.rs` (`check_form`), `crates/compushady/tests/onnx_suite.rs` (`PASSED`), `crates/compushady/tests/onnx_suite_open.txt`

**Interfaces:**
- Consumes: `Call`, `strides`, `signed`, `walk`, `Array::take`.
- Produces: `Call::place(index: i64, size: usize) -> Result<usize>`; `index::{gather, gather_elements, gather_nd, compress, non_zero, one_hot}`, each `fn(&Call) -> Result<Vec<Value>>`; for Task 2 `index::elements_at(call, data: &Array, axis: usize) -> Result<Vec<usize>>` and `index::slices_at(call, data: &[usize], first: usize, k: usize) -> Result<Vec<usize>>`. `data::gather` is gone: `index::gather` does it.

Operators: GatherElements, GatherND, Compress, NonZero, OneHot (and Gather, moved).

- [ ] **Step 1: Apply the draft:** `git cherry-pick 6241225`, and reword it to "onnx: reading by index on the CPU".
- [ ] **Step 2: Run the suite's CPU test**

```bash
COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9 cargo test -p compushady --features onnx --test onnx_suite -- --nocapture --exact suite
```

Expected: `1325 pass, 728 need operators we do not have, 198 are open as listed`.

- [ ] **Step 3: Move the tests of Gather** from `data.rs` to `index.rs`, with the helpers they need. They pass unchanged.
- [ ] **Step 4: Read the code against these rules,** adding a unit test in `index.rs` for each that has none:
  - A negative index counts from the end; one outside of `-size..size` is an error, also where the output has no elements for another reason, and `i64::MIN` is no panic.
  - GatherElements: indices of another rank, or larger than the data in a dimension other than the axis, are an error; smaller is right. Data of `[2^40, 2^40, 0]` with indices of `[0, 2^40, 0]`, whose strides do not fit, is no panic.
  - GatherND: `batch_dims` from 0 to less than both ranks, with the same leading sizes; tuples of 1 to `r - b` numbers; a slice where the tuple is shorter. `batch_dims` is an error before operator set 12.
  - Compress: no axis flattens. A condition shorter than the axis drops the rest; a true beyond the axis is an error; a condition that is not of booleans in one dimension is an error.
  - NonZero of a scalar has the shape `[0, 1]` or `[0, 0]`; -0.0 is zero and a NaN is not; a string is zero when it is empty.
  - OneHot: an index outside of `-depth..depth` leaves its line off; indices and depth of floats lose their fraction, towards 0; the axis is from `-r - 1` to `r`; a negative depth or one that is a NaN is an error; a depth of 1e300 is an error of memory and no panic; `values` of any type, strings too.
  - Every one of them asks for room: a test with `run_in` and little memory each, which asserts "this run may take".
- [ ] **Step 5: Run and commit**

```bash
cargo test -p compushady --features onnx --lib onnx::cpu
rustfmt --edition 2024 --config skip_children=true crates/compushady/src/onnx/cpu/{index,data}.rs
git commit -am "onnx: tests of reading by index on the CPU"
```

### Task 2: Writing by index

**Files:**
- Create: `crates/compushady/src/onnx/cpu/scatter.rs`
- Modify: `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `index::{elements_at, slices_at}` of Task 1, `data::joined`.
- Produces: `scatter::{scatter_elements, scatter_nd, tensor_scatter}`.

Operators: ScatterElements, Scatter, ScatterND, TensorScatter.

- [ ] **Step 1: Apply the draft:** `git cherry-pick df1f429`, reworded to "onnx: writing by index on the CPU".
- [ ] **Step 2: Run the suite** (as in Task 1). Expected: `1349 pass, 704 need operators we do not have, 198 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test in `scatter.rs` for each that has none:
  - Updates of another type than the data, or of a shape that does not fit, are an error. Without updates the data comes back as it was.
  - `reduction` is an error before operator set 16, `max` and `min` before 18, `mean` from 29 on only; an unknown one is an error; Scatter has none.
  - Without a reduction every type works: strings, booleans, float8 and complex numbers.
  - `add` and `mul` of integers wrap at the size of their type, `mul` of many uint64 is no panic, and an int64 beyond 2^53 is exact.
  - `max` and `min` keep a NaN.
  - The mean counts the data once: 1 with 2 and 6 gives 3. Integers round down, -1 with -2 to -2. Of two f64 at their largest it is that number and not infinity; infinities of both signs give a NaN; elements that no update touches keep their bits.
  - The count of the parts of a mean is a `u32` in the draft: make it one that a long list of updates cannot overflow.
  - ScatterND takes tuples of 0 numbers, each for the whole tensor.
  - TensorScatter: axis 0 is an error, the default is -2. A linear write beyond the end or before the start is an error; a circular one goes around, from any int64. `write_indices` has one number for each batch, and is 0 where it is left out.
  - Room is asked for the data, the updates, and their copies joined: a test with little memory for each operator, with strings too.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format, and commit as "onnx: tests of writing by index on the CPU".

### Task 3: Rearranging, Upsample and Det

**Files:**
- Create: `crates/compushady/src/onnx/cpu/rearrange.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,data,matrix,resize}.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `Call`, `strides`, `signed`, `walk`.
- Produces: `rearrange::{trilu, tile, depth_and_space, reverse_sequence, center_crop_pad}`, `matrix::det`; `resize::resize` also does Upsample. `rearrange::combined(shape: &[usize], places: &[Vec<Option<usize>>]) -> Vec<usize>`, which `data::pad` uses too.

Operators: Trilu, Tile, DepthToSpace, SpaceToDepth, ReverseSequence, CenterCropPad, Upsample, Det.

- [ ] **Step 1: Apply the draft:** `git cherry-pick e066411`, reworded to "onnx: rearranging elements, Upsample and Det on the CPU".
- [ ] **Step 2: Run the suite.** Expected: `1387 pass, 666 need operators we do not have, 198 are open as listed`.
- [ ] **Step 3: Read the code against these rules,** adding a unit test next to each operator for each that has none:
  - Pad gives what it gave before `combined` left it: its tests pass unchanged.
  - Trilu needs two dimensions or more; `k` is left out, a scalar or one number, and `i64::MIN` and `i64::MAX` are no panic. The empty triangle of strings has empty strings.
  - Tile needs one repeat for each dimension; 0 gives an empty tensor, a negative one is an error, and a size that does not fit is an error, not a panic.
  - DepthToSpace and SpaceToDepth take 4 dimensions and a `blocksize` of 1 or more that divides; DCR and CRD differ; one undoes the other in both modes. `mode` is an error before operator set 11 for DepthToSpace and 28 for SpaceToDepth. A `blocksize` of `i64::MAX` is no panic.
  - ReverseSequence: the axes are 0 and 1, in either order; a length of 0 or 1 changes nothing; one that is negative or longer than the axis is an error.
  - CenterCropPad cuts and pads in one go, on different axes. Of an odd number to cut, the extra one is cut at the end; of an odd number to add, it is added at the end. A negative size, or an axis twice, is an error. An input of no elements gives zeros.
  - Upsample has `scales` as an attribute in operator sets 7 and 8 and as an input in 9; nearest and linear; a scale below 1 or a NaN is an error. Resize refuses operator set 9 as before.
  - Det of `[*, 0, 0]` is 1; of a singular matrix 0; a row that must be swapped changes the sign; matrices that are not square and integers are errors; a NaN inside gives a NaN.
  - Room is asked for in each: a test with little memory.
- [ ] **Step 4: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format, and commit as "onnx: tests of rearranging elements on the CPU".

### Task 4: TopK and Unique

**Files:**
- Create: `crates/compushady/src/onnx/cpu/order.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,reduce}.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `reduce::{Lines, lines}`, which are `pub(super)` from here on.
- Produces: `order::{top_k, unique}`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 1358531`, reworded to "onnx: TopK and Unique on the CPU".
- [ ] **Step 2: Run the suite.** Expected: `1404 pass, 649 need operators we do not have, 198 are open as listed`.
- [ ] **Step 3: Let the groups of Unique have room.** The draft has a `Vec` for each unique element, which takes far more than the 16 bytes an element that `Call::elements` asks for. Keep one sorted list of places and where each group starts in it, and test that a run of `run_in` with 100 bytes for each element works, while one with less than 16 is refused with "this run may take".
- [ ] **Step 4: Read the code against these rules,** adding a unit test in `order.rs` for each that has none:
  - TopK: `k` is an attribute before operator set 10 and an input from there on, `largest` and `sorted` are of 11: the wrong one is an error. Of equal elements the first comes first, for the largest and for the smallest. A k beyond the axis or below 0 is an error, one of 0 gives empty tensors. NaNs are the largest. Two int64 that one f64 would hold as the same number are told apart. Negative axes. Booleans and strings are an error.
  - Unique: without an axis the input is flattened; with one, slices are compared from their first element on. `Y` has the bits of the first of equal ones (0.0 before -0.0). `sorted` 0 keeps the order of first places. The outputs are `Y`, first places, the group of each place, counts; a node may ask for fewer. Strings sort by their bytes, all NaNs are one. An empty input gives empty outputs; slices of no elements are all the same one.
- [ ] **Step 5: Run** `cargo test -p compushady --features onnx --lib onnx::`, format, and commit as "onnx: tests of TopK and Unique on the CPU".

### Task 5: Random mixed graphs, documentation, other platforms

**Files:**
- Modify: `crates/compushady/tests/onnx_runner.rs`, `crates/compushady/src/onnx/mod.rs`, `js/test/onnx_tests.js`, the spec

- [ ] **Step 1: Apply the draft:** `git cherry-pick 4bea85f`, reworded to "onnx: random mixed graphs, the operators by index in the documentation".
- [ ] **Step 2: Check that the random graphs can fail.** Every one of the 20 kinds of steps is used in the 60 graphs (count them once), and every value is a whole number that an f32 holds exactly. Then compute `expected` for a moment from a model whose `high` is 63 and see the test fail and name the graph; put it back.
- [ ] **Step 3: Compare with ONNX's evaluator once more.** `X:/claude-onnx-probe/gen_index.py` makes the cases (on the Linux box, whose onnx is 1.24.0). Expected: only Trilu of strings differs.
- [ ] **Step 4: Run everything of `onnx` on WARP.** Expected: `onnx::` unit tests, `onnx` 70, `onnx_image` 13, `onnx_runner` 39, `onnx_conformance`, `onnx_suite` (1404 and 222) and `onnx::` of `compushady-capi` pass; clippy and `cargo doc` say nothing new of `onnx`. The documentation lists each of the 82 operators of the `Runner` alone once.
- [ ] **Step 5: The browser.** Build the JavaScript package and run its tests on SwiftShader, WebGPU and WebGL2. Expected in the suite: 1400 on the CPU and 1400 with a device, 222 wholly on the GPU with WebGPU and 0 with WebGL2. Write the size of the wasm file before and after, plain and with gzip, into the spec under "Size".
- [ ] **Step 6: Linux and the Mac.** `onnx_suite` and `onnx_runner` on both Linux cards, with and without validation layers, and on the Mac. Expected: the same numbers and no validation message. A random graph that differs on one card is a finding, not something to skip.
- [ ] **Step 7: The spec.** In the table of the parts of step 11 mark part 2 as done, with 1404, and take the line on random graphs out of what is open. Commit as "onnx: score and size of the operators by index".
