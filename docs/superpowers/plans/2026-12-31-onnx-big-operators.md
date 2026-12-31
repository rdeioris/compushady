# compushady::onnx step 11, part 3 (big operators and model functions) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give `Runner` Attention, the normalisations, RotaryEmbedding, the losses, the windows, the recurrent operators and the functions a model defines itself, which takes the ONNX suite from 1404 to 1747 passing cases of 2251, and stop masks that change with every run from compiling again.

**Architecture:** A new unit, `rewrite.rs`, puts small nodes in the place of a big one when a `Runner` is made, before any island is cut, so an island goes on from the nodes before a normalisation to those after it. Only operators that the GPU gains from are rewritten (7); the 13 others are plain CPU functions. The calls of a model's functions are replaced by their nodes in the same pass. A computed condition of a Where becomes a buffer of floats that the island reads.

**Tech Stack:** Rust 2024, plain JavaScript for the browser test. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 11, whose parts are listed there; "Small computed masks" under what is open).

## Global Constraints

- What we do not handle is an error that names the node of the file: `Error::Unsupported` for what ONNX allows, `Error::Value` for a wrong model or input. Never a wrong answer.
- A model file is not trusted: no panic, no endless loop, and no tensor or working copy is allocated before `Call::elements`, `numbers`, `copies_fit`, `strings_fit` or `bytes_fit` finds room for it.
- `Session` gives the same results as before for every model it takes. Only what the tasks name changes in `passes`, `kernels`, `stretch` and `islands`.
- An operator whose name starts with `compushady.` exists only inside of `rewrite.rs`. A file that names one gets "ONNX operators not supported".
- The definition of ONNX 1.24 decides: the operator's text, then its function body, and Python's evaluator last.
- No new dependencies. Nothing of the suite is committed but the list of open cases.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`, `COMPUSHADY_ONNX_CASES=X:/claude-onnx-cases8`.
- Build once with `--no-run`, then run the test programs side by side, but `onnx_suite` on its own: its device tests use six threads.
- Linux: the Linux box, in its test folder, `nice` builds with `-j 4`, GPU runs under the lock, one card after the other. Build again after new sources are unpacked, and check that the binary is the new one.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of the whole part was built and run. It is five commits on the local branch `onnx-rewrites-draft`, one for each of the tasks 1 to 5, on top of `2674326`. A task starts from its commit and is done when what it says below holds and a reviewer has read the code. The draft has not been reviewed. It has tests in `onnx_runner`, but no unit tests of the new CPU functions or of `rewrite.rs`.

| Task | Commit | Cases that pass | Need operators we lack | Open, listed | Wholly on the GPU (WARP) |
|---|---|---|---|---|---|
| before | | 1404 | 649 | 198 | 222 |
| 1 | 90cf5d5 | 1404 | 649 | 198 | 222 |
| 2 | 16c162b | 1606 | 447 | 198 | 222 |
| 3 | 7472d13 | 1660 | 393 | 198 | 299 |
| 4 | 1a8d26d | 1747 | 300 | 204 | 320 |
| 5 | 73e70d7 | 1747 | 300 | 204 | 320 |

What else the draft showed, all on this PC:

- 3,418 random models of one node, all 20 operators, against onnx 1.24.0. 3,415 agree, on the CPU and on WARP. The other three are settled below: two of MeanVarianceNormalization with hardly any variance, one of Attention where the evaluator is wrong.
- 12 different masks in a row (Less, Where, Softmax between two MatMul) compile once, and stay on the GPU.
- A block of LayerNormalization, three MatMul, Attention, Add and RMSNormalization is two islands. Only the mask of the Attention is made on the CPU, between them.
- 19,718 damaged models were built and 9,243 of them ran to the end; none panicked. None of them has a function: no case of the suite does.
- `onnx::` unit tests (591), `onnx` 70, `onnx_image` 13, `onnx_runner` 44 and `onnx_conformance` pass.

Not covered: Linux, the Mac, a browser, and any GPU. **The speed was not measured:** that the rewritten operators are faster on a GPU, and by how much, is an expectation until Task 6.

## Decisions to know about

- **Fewer operators are rewritten than the spec says.** It rewrites all big ones. The draft rewrites LayerNormalization, RMSNormalization, InstanceNormalization, GroupNormalization, MeanVarianceNormalization, RotaryEmbedding and Attention. The losses, the windows, LpNormalization, LRN, AffineGrid, GeGLU, SwiGLU, LinearAttention, CausalConvWithState and GroupedMatMul are one CPU function each: they are used in training, run once, or have no kernels for their parts, and one function is shorter and faster on the CPU than a graph.
- **10 cases fewer than the spec's "up to 1757".** 4 spell out AffineGrid with an If inside of an If (part 4). 6 are Attention in 16-bit floats, off by one step of such a float, as the spelled-out forms of the same six already are (step 12). Those 6 join the list of open cases.
- **The mask of Attention is made on the CPU,** by one node that no file can name. It gives the lowest float in place of minus infinity, which a shader need not know, and a factor of 0 for a query that sees no key. So each Attention with a mask ends an island. To fold it into the island is left for step 15.
- **An Attention or a normalisation is reported as one node.** It is on the GPU only if all of its parts are; otherwise the reason names the part: "its compushady.AttentionBias: ...". An Attention with a mask, or causal, therefore always says `Cpu`, though most of its work is on the GPU. The documentation has to say so.
- **`qk_matmul_output_mode` 0 is before the softcap,** as the text and the function body of ONNX say. Python's evaluator gives it after the softcap.
- **MeanVarianceNormalization takes the mean of the squared differences,** not the mean of the squares less the square of the mean, which loses all digits where the variance is small. For two elements that hardly differ ONNX's own form gave 0.80 where 1 is right.
- **A symmetric window of one element is a NaN:** ONNX divides 0 by 0 there.
- **A function of the model wins over an operator of the same name,** as ONNX says. An island never joins nodes of two operator sets.
- **Functions are bounded:** 64 deep, 2^20 nodes after all calls, and a limit on the bytes of the constants copied. More is `Error::Unsupported`. A graph passed as an attribute of a function is `Unsupported` too.
- **A `Session` ignores functions today,** and computes the built-in operator where the model has its own of that name: a wrong answer. Found while drafting, not in the draft; Task 5 makes it an error.
- **FlexAttention is not in this part:** it is of ONNX's preview domain (step 13).
- **Elu on the GPU is being added elsewhere,** in a worktree `onnx-elu` that touches `graph.rs`, `kernels/mod.rs`, `stretch.rs` and `mod.rs`. If it is on main first, rebase, and expect a higher number wholly on the GPU.

---

### Task 1: Masks as buffers

**Files:**
- Modify: `crates/compushady/src/onnx/{graph,proto,stretch,islands}.rs`, `crates/compushady/src/onnx/kernels/mod.rs`, `crates/compushady/src/onnx/passes/shapes.rs`, `crates/compushady/src/onnx/mod.rs` (documentation)
- Test: `crates/compushady/tests/onnx_runner.rs`

**Interfaces:**
- Produces: `Element::Mask`, booleans as the floats 1 and 0; `ModelProto.masks: bool`, true only for the models that `stretch::prepare` makes; the constant `islands::NEW_SHAPES`, which says "its shapes change with every run, or what a session needs as constants".

- [ ] **Step 1: Apply the draft:** `git cherry-pick 90cf5d5`, reworded to "onnx: a mask that a run computes is a buffer".
- [ ] **Step 2: Run its test.** Expected: PASS, with places "CGGGG" and `compiled()` of 1 after 12 masks.

```bash
cargo test -p compushady --features onnx --test onnx_runner -- --test-threads=1 a_mask_that_changes_compiles_once
```

- [ ] **Step 3: Check the test can fail.** Put "Where" back into `constant_inputs` in `stretch.rs` for a moment: the test must fail. Put it right again.
- [ ] **Step 4: Read the code against these rules,** adding a test in `onnx_runner.rs` for each that has none:
  - A file loaded into a `Session` with an input of booleans is refused with the same message as before.
  - A mask that is the condition of one node and any other input of a second (the second input of a Where on booleans, a Cast) does not enter the island as a `Mask` there.
  - One mask for two Where of one island is uploaded once.
  - Conditions that broadcast, one of a single element, and an empty one give the CPU's numbers.
  - The room of an island counts a mask as 4 bytes for each element, not 1.
  - A constant condition is still folded.
- [ ] **Step 5: The documentation** in `onnx/mod.rs`, "When a device is worth it": delete the sentence "So is the condition of a Where of at most 1024 elements, ... makes a new set each time." It is no longer so.
- [ ] **Step 6: Run** `onnx::` unit tests, `onnx`, `onnx_runner` and `onnx_suite` on WARP. Expected: 1404 and 222. Format and commit as "onnx: tests of masks as buffers".

### Task 2: The big operators that stay on the CPU

**Files:**
- Create: `crates/compushady/src/onnx/cpu/loss.rs`, `crates/compushady/src/onnx/cpu/recurrent.rs`
- Modify: `crates/compushady/src/onnx/cpu/{mod,matrix,elementwise}.rs`, `crates/compushady/src/onnx/graph.rs` (`check_form`), `crates/compushady/tests/onnx_suite.rs` (`PASSED`)

**Interfaces:**
- Produces: `loss::{loss, window, affine_grid}`, `recurrent::{linear_attention, causal_conv, grouped_mat_mul}`, `matrix::{log_softmax, lp_normalization, local_response}`, `elementwise::gated`, each reached through the table `cpu::kernel`.

Operators: NegativeLogLikelihoodLoss, SoftmaxCrossEntropyLoss, HannWindow, HammingWindow, BlackmanWindow, AffineGrid, LpNormalization, LRN, GeGLU, SwiGLU, LinearAttention, CausalConvWithState, GroupedMatMul.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 16c162b`, reworded to "onnx: losses, windows and recurrent operators on the CPU".
- [ ] **Step 2: Run the suite's CPU test**

```bash
COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9 cargo test -p compushady --features onnx --test onnx_suite -- --nocapture --exact suite
```

Expected: `1606 pass, 447 need operators we do not have, 198 are open as listed`.

- [ ] **Step 3: The window of one element.** The draft of Task 5 changes `loss::window` so that a symmetric window of one is a NaN. Take that change here, with a unit test: `periodic` 0 and size 1 is a NaN, `periodic` 1 and size 1 is `alpha - beta`.
- [ ] **Step 4: Read the code against these rules,** adding a unit test beside the code for each that has none:
  - Losses: a class outside of `0..C` is an error, unless it is `ignore_index`, which may be any number, negative too. A mean in which everything is ignored is a NaN, 0 by 0. Weights of another length than C are an error. Targets of int32 and int64. The second output of SoftmaxCrossEntropyLoss has the shape of the scores.
  - Windows: every `output_datatype` that is a number; booleans and strings are an error; a negative size is an error; one of 2^62 asks for room and is an error; `alpha` and `beta` of HammingWindow are an error before operator set 29, and its numbers there are 25/46 and 21/46.
  - AffineGrid: 2 and 3 spatial dimensions; sizes that do not fit theta are an error; a size of 1 with `align_corners` is no division by 0.
  - LpNormalization: `p` is 1 or 2; a line of zeros gives what operator set 22 says. LRN: an even `size` is as ONNX counts it, `size` below 1 is an error.
  - GeGLU and SwiGLU: two inputs of the same shape, and no broadcasting; an unknown `approximate` is an error.
  - LinearAttention: inputs are query, key, value, past state, decay, beta, in this order. Each of the four rules takes exactly its own of decay and beta. The recurrence is in 32-bit floats whatever the type of the inputs, the state keeps the type of the past state. No tokens gives the initial state. `v_num_heads` is an error before operator set 29.
  - CausalConvWithState: input shorter than the state, a kernel of 1, no input at all; `dilation` of 2^62 is an error and no overflow.
  - GroupedMatMul: an index outside of `0..G` is an error, a negative one too. `transB`.
  - Every one of them asks for room: a test with `run_in` and little memory each, which asserts "this run may take".
- [ ] **Step 5: Run** `cargo test -p compushady --features onnx --lib onnx::cpu`, format the files of this task, and commit as "onnx: tests of the losses, windows and recurrent operators".

### Task 3: Rewriting, with the normalisations and RotaryEmbedding

**Files:**
- Create: `crates/compushady/src/onnx/rewrite.rs`
- Modify: `crates/compushady/src/onnx/{mod,runner,stretch,graph}.rs`, `crates/compushady/src/onnx/cpu/mod.rs` (`Node.part_of`), `crates/compushady/tests/onnx_suite.rs`

**Interfaces:**
- Consumes: `cpu::{Node, Attribute}`.
- Produces: `rewrite::knows(op: &str) -> bool`; `rewrite::rewritten(node: Node) -> Result<Vec<Node>>`, the node itself when there is no other form (Task 5 adds the argument `names: &Cell<usize>`); `rewrite::OWN`, the prefix of our own operators; `Node.part_of: usize`, the place in its graph of the file's node; in `Body` the helpers `op`, `with`, `node`, `give`, `list`, `number_like`, `sizes`, `joined`, `mean`, `unsqueezed`, `centred`, `of_rank` and `unpacked`, which Task 4 uses.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 7472d13`, reworded to "onnx: normalisations and RotaryEmbedding as small operators".
- [ ] **Step 2: Run the suite with and without a device.** Expected: `1660 pass, 393 need operators we do not have, 198 are open as listed`, and 299 cases wholly on the GPU.
- [ ] **Step 3: Read `rewrite.rs`, `runner.rs` and `stretch.rs` against these rules,** adding a test for each that has none (of the nodes made in `rewrite.rs`, of whole runs in `onnx_runner.rs`):
  - An error in a part names the node of the file and its operator, not the part.
  - The report has one line for each node of the file, in its order, also inside of an If. A node is on the GPU only when all of its parts are; the first part on the CPU gives the reason.
  - A name made for a part cannot meet one of the file: a file made to have such a name is an error and not a wrong answer.
  - LayerNormalization: every axis from `-r` to `r - 1`; a scale or bias that broadcasts to the input; one that would make the output larger is an error; the mean and the inverse deviation have the input's rank with 1 from the axis on; the first stage is in `stash_type`; inputs of 16 bits; an input with no elements.
  - RMSNormalization has the type of the scale. GroupNormalization has a scale for each group before operator set 21 and for each channel from it on; channels that the groups do not divide are an error. InstanceNormalization has 3 dimensions or more. MeanVarianceNormalization has the default axes 0, 2 and 3 and adds its epsilon to the deviation.
  - RotaryEmbedding: `[batch, heads, length, width]`, and `[batch, length, all]` with `num_heads`; caches by position and caches for each batch; a part of the width only; interleaved; caches of another width are an error, one of width 1 too; an odd width is an error.
  - A stretch stops where the operator set changes, says so, and the next island starts there.
  - A CastLike between types that are not both float32 stays on the CPU, and one that is an Identity changes no bit.
  - The numbers known while an island is prepared are the CPU's to the last bit, or `Lowered::agrees` refuses the island.
- [ ] **Step 4: Run** `onnx::` unit tests and `onnx_runner` on WARP, format, and commit as "onnx: tests of the normalisations and RotaryEmbedding".

### Task 4: Attention

**Files:**
- Create: `crates/compushady/src/onnx/cpu/attention.rs`
- Modify: `crates/compushady/src/onnx/rewrite.rs`, `crates/compushady/src/onnx/cpu/mod.rs`, `crates/compushady/src/onnx/graph.rs`, `crates/compushady/tests/{onnx_suite.rs,onnx_suite_open.txt}`

**Interfaces:**
- Consumes: the helpers of `Body` from Task 3.
- Produces: `rewrite::ATTENTION_BIAS`, `"compushady.AttentionBias"`, whose inputs are the shapes of the queries and of all keys, the mask, the shape of the past keys and `nonpad_kv_seqlen`, and whose outputs are what to add to the scores, 1 or 0 for whether a query sees any key, and the exact sum with minus infinities; `attention::bias(&Call) -> Result<Vec<Value>>`, which computes it.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 1a8d26d`, reworded to "onnx: Attention as small operators".
- [ ] **Step 2: Run the suite with and without a device.** Expected: `1747 pass, 300 need operators we do not have, 204 are open as listed`, and 320 cases wholly on the GPU.
- [ ] **Step 3: Make the third output of the bias only when it is wanted.** It is for `qk_matmul_output_mode` 2 alone, and the draft always makes it: ask for two outputs otherwise, and do not allocate the third.
- [ ] **Step 4: Read the code against these rules,** adding a test for each that has none:
  - Inputs of three dimensions need both `q_num_heads` and `kv_num_heads`, and those of four must have neither; anything else is an error and no guess.
  - Heads of the queries that are a multiple of the keys' (grouped), in three and in four dimensions; no multiple is an error.
  - Past keys and values: both or none; longer keys after them; the present ones are given back.
  - A mask of booleans (true is seen) or floats (added), of 2, 3 or 4 dimensions, each broadcast; one shorter than the keys hides the rest, one longer is an error.
  - `is_causal` counts the past: query `i` sees the past and keys up to `i`. `nonpad_kv_seqlen` with a past is an error, and so is a length beyond the keys.
  - `left_window_size` and `right_window_size` are an error before operator set 25; -1 is no limit; below it is an error.
  - A query that sees no key gives zeros, not NaN, on the CPU and with a device, and mode 3 gives a row of zeros.
  - The four modes of `qk_matmul_output_mode`, each with a softcap: 0 before it, 1 after it, 2 with the mask, 3 after the softmax.
  - `softmax_precision`; 16-bit floats; a value width other than the key width; no queries, and no keys.
  - A NaN in a float mask stays one.
  - The bias asks for the room of all its working copies: a test with `run_in` and little memory.
- [ ] **Step 5: Run** `onnx::` unit tests and `onnx_runner` on WARP, format, and commit as "onnx: tests of Attention".

### Task 5: Functions of a model

**Files:**
- Modify: `crates/compushady/src/onnx/{proto,runner,rewrite,stretch,graph,testing}.rs`
- Test: `crates/compushady/tests/onnx_runner.rs`, `crates/compushady/tests/onnx.rs`

**Interfaces:**
- Consumes: `rewrite::rewritten`, now with `names: &Cell<usize>`, the count of names given in this model.
- Produces: `proto::FunctionProto { name, domain, overload, inputs, outputs, defaults, nodes, opset }`, `ModelProto.functions`, `NodeProto.overload`, `AttributeProto.reference`; in the tests `ModelBuilder::function(domain, name, inputs, outputs, defaults, body)` and `Attr::Of(name, name_in_the_call, type)`.

- [ ] **Step 1: Apply the draft:** `git cherry-pick 73e70d7`, reworded to "onnx: functions of a model". Its change of `loss::window` is there since Task 2: keep one of the two.
- [ ] **Step 2: Run its tests.** Expected: 5 tests pass, `a_transformer_block_is_one_island` among them.

```bash
cargo test -p compushady --features onnx --test onnx_runner -- --test-threads=1 function transformer
```

- [ ] **Step 3: Rename and finish the test of the block.** It is two islands and the test only prints it. Call it `a_transformer_block_is_two_islands`, and in place of the `println!` assert:

```rust
        assert_eq!(runner.compiled(), 2);
        let cpu: Vec<_> = runner.report().into_iter().filter(|n| n.place == Place::Cpu).collect();
        assert_eq!(cpu.len(), 1);
        assert_eq!(cpu[0].operator, "Attention");
        assert!(cpu[0].why.starts_with("its compushady.AttentionBias"), "{}", cpu[0].why);
```

- [ ] **Step 4: Write the failing test of a Session** in `tests/onnx.rs`, with the device and helpers of the tests there:

```rust
#[test]
fn a_session_refuses_functions() {
    let mut b = ModelBuilder::new(17);
    let mut body = ModelBuilder::new(17);
    body.node("Sub", &["a", "a"], &["b"], &[]);
    b.function("", "Relu", &["a"], &["b"], &[], &body);
    b.input("x", &[1, 2]).output("y", &[1, 2]);
    b.node("Relu", &["x"], &["y"], &[]);
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let error = Session::new(&device, &model, Options::default()).err();
        let error = error.expect("the model has its own Relu").to_string();
        assert!(error.contains("Relu") && error.contains("function"), "{error}");
    }
}
```

Run it: it fails, because the Session is built with the operator Relu.

- [ ] **Step 5: Make it pass** in `graph.rs`, where a `Session` reads the nodes and before it looks an operator up: a node whose domain, name and overload are those of one of `model.functions` is `Error::Unsupported` that names the node and says that a function of the model needs a `Runner`. `""` and `"ai.onnx"` are the same domain, as in `Reading`. A function that no node calls changes nothing.
- [ ] **Step 6: Read the code against these rules,** adding a test in `onnx_runner.rs` for each that has none:
  - Names in a function are its own; two calls do not meet; an output that is an input, or given twice, works; a call may leave inputs and outputs out.
  - An attribute of the call goes to the node that refers to it, under another name too; else the default of the function; else it is left out. More inputs or outputs than the function has are an error.
  - An If inside of a function sees the function's names, and a function called inside of an If works.
  - A function of another operator set is read by that set's rules. One outside of 7 to 29 is an error.
  - Overloads are told apart. Two functions of the same domain, name and overload are an error: in the draft the last one wins.
  - Recursion, 2^40 nodes from 40 functions, and a large constant in a function called a million times are errors within a second. 64 levels do not overflow the stack of a thread of 1 MiB, the size a browser has.
  - `MOST_COPIED` is 1 GiB where a `usize` has 64 bits but 4 MiB where it has 32, as in a browser: make it 256 MiB there.
  - What is missing in a function that is called is in "ONNX operators not supported"; one that is never called does not matter.
  - 2,000 copies of a model with nested functions, each with one byte damaged as in `onnx_suite`, run or are an error, without a panic.
- [ ] **Step 7: Run** `onnx`, `onnx_runner`, `onnx::` unit tests and `onnx_suite` on WARP. Expected: still 1747 and 320. Format and commit as "onnx: a Session refuses functions, tests of functions".

### Task 6: Speed, documentation, other platforms

**Files:**
- Modify: `crates/compushady/src/onnx/mod.rs`, `js/test/onnx_tests.js`, the spec

- [ ] **Step 1: The documentation** in `onnx/mod.rs`. Add to the lists of what a `Runner` has: Attention, RotaryEmbedding, LayerNormalization, RMSNormalization, InstanceNormalization, GroupNormalization and MeanVarianceNormalization, on the GPU too; the 13 operators of Task 2, on the CPU; and functions of the model, with their limits. Say that a node made of parts is reported as one, and that an Attention with a mask says `Cpu` though only its mask is made there.
- [ ] **Step 2: Compare with ONNX's evaluator once more.** `X:/claude-onnx-probe/gen_big.py OUT 2500` and `gen_big.py OUT2 1000 5000` make the cases, on the Linux box, whose onnx is 1.24.0. Expected: only the three cases of "The draft" differ on the CPU, and none between the CPU and a device.
- [ ] **Step 3: Run everything of `onnx` on WARP.** Expected: `onnx::` unit tests, `onnx`, `onnx_image` 13, `onnx_runner`, `onnx_conformance`, `onnx_suite` (1747 and 320) and `onnx::` of `compushady-capi` pass; clippy and `cargo doc` say nothing new of `onnx`.
- [ ] **Step 4: The browser.** Build the JavaScript package and run its tests on SwiftShader, WebGPU and WebGL2. Expected in the suite: 4 fewer than the native 1747, as in part 2, and 0 wholly on the GPU with WebGL2. Any other difference is a finding. Write the size of the wasm file before and after, plain and with gzip -9, into the spec under "Size".
- [ ] **Step 5: Linux and the Mac.** `onnx_suite`, `onnx_runner` and the random cases of Step 2 on both Linux cards, with and without validation layers, and `onnx_suite` and `onnx_runner` on the Mac. Expected: the same numbers and no validation message.
- [ ] **Step 6: Measure what rewriting is worth,** on both Linux cards, release build, the median of 20 runs after the first: 4 blocks as in the test of Task 5, length 256, width 512, 8 heads, `is_causal`. Three ways: a `Runner` without a device, one with a device, and one with a device on the commit before Task 3 with the same model written in small operators. Write the numbers into the spec, whatever they are. If the device is not faster than the CPU, say so to the user before merging: it was the reason to rewrite.
- [ ] **Step 7: The spec.** Mark part 3 as done, with 1747. In "Big operators are rewritten as small ones" say which are and why the others are not. Take "Small computed masks" out of what is open. Add for step 15: the mask of Attention inside the island, kernels of Gelu and Swish. Commit as "onnx: score, speed and size of the big operators".
