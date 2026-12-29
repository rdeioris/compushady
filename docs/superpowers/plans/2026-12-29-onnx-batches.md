# compushady::onnx: batches in convolutions and pools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Conv, ConvTranspose, MaxPool, AveragePool and GlobalAveragePool take any batch size on the GPU, in a `Session` and in the islands of a `Runner`.

**Architecture:** The shape pass stops refusing a batch over 1. Each of the five shaders already spends the third dimension of its dispatch on channels: it now counts the channels of every image, one image after the other. For one image the shaders of the convolutions stay letter for letter what they are.

**Tech Stack:** Rust 2024, WGSL, plain JavaScript for the browser test. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md` (step 15, and "What step 10 leaves"). This is the first part of step 15, done before steps 11 to 14 because it is small and models that take several images gain nothing from the GPU without it.

## Global Constraints

- A batch of 1 costs nothing more: the source of the Conv shaders does not change for it, nor do the times.
- Every image of a batch gives what it gives alone.
- A dispatch over the limits is an `Unsupported` error that names the node, never a panic or a lost device. In a `Runner` the CPU then does the node.
- The public API does not change.
- No new dependencies. Third-party models are never committed.
- Commits: short human subjects, no `Co-Authored-By` or other Claude lines, linear history.
- The RTX 3070 of this PC must not be opened. Device tests here run only on WARP (`COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, `--test-threads=1`), always with a filter or a `--test` name. The browser runs only with `--adapter swiftshader`.
- `CARGO_TARGET_DIR=X:/claude-onnx-target`, `CARGO_BUILD_JOBS=6`. Cases: `COMPUSHADY_ONNX_SUITE=X:/claude-onnx-cases9`.
- Build once with `--no-run`, then run the test programs side by side: each is a process of its own. Times are measured with nothing beside them.
- Linux: the Linux box, in its test folder (sources in `src11`, `models`, `cases9`), `nice` builds with `-j 4`, GPU runs under the lock, one card after the other.
- Format only the files a task touches: `rustfmt --edition 2024 --config skip_children=true FILE...`.

## The draft

A draft of Task 1 was built and run. It is commit `45dfe86` on the local branch `onnx-batches-draft`, on top of `2261531`. It has not been reviewed.

| Where | What ran | Result |
|---|---|---|
| WARP | unit tests of `onnx::`, `onnx`, `onnx_runner`, `onnx_suite` | 432, 70, 37 and 4 pass; the suite is at 524 and 222, as before |
| RX 6650 XT, GTX 1070 Ti | `onnx`, `classifiers_of_a_batch` | 70 and 1 pass |

The suite has the same 222 cases whole on the GPU as before: none of them covers a larger batch, so the tests below are the only ones that do.

Median of 11 runs in milliseconds, input and output copied, optimised build:

| Model | Batch | AMD, `Session` | AMD, `Runner` | NVIDIA, `Session` | NVIDIA, `Runner` |
|---|---|---|---|---|---|
| mobilenetv2-12 | 1 | 1.7 | 2.1 | 2.6 | 2.8 |
| | 2 | 2.2 | 3.0 | 3.9 | 4.6 |
| | 8 | 5.2 | 9.7 | 14.4 | 13.5 |
| | 32 | 20.6 | 30.5 | 58.1 | 58.8 |
| resnet50-v1-12 | 1 | 4.6 | 7.0 | 15.7 | 17.1 |
| | 2 | 7.0 | 7.9 | 26.0 | 28.8 |
| | 8 | 27.6 | 43.8 | 95.0 | 105.0 |
| | 32 | 120.3 | 151.8 | 357.7 | 391.6 |

Before, a batch of 2 of resnet50 in a `Runner` took 13 to 19 seconds, on the CPU.

Not covered: Metal, a browser, `onnx_runner` and `onnx_suite` on the two cards.

## Decisions to know about

- **The largest batch.** A dispatch has at most 65535 groups a dimension, and the third one counts the images times their channels (times a quarter of them in a Conv without groups). So the batch is at most 65535 divided by the channels of the widest depthwise Conv or pool: 68 for mobilenetv2 (960), 127 for resnet50 (2048 / 4). A larger one is refused. Folding the rest into the second dimension would lift this. It waits for someone who needs it.
- **Memory grows with the batch.** Every buffer between the nodes does, and one over the device's limit is refused as before. WebGPU binds 128 MB unless the device was asked for more.
- **A batch of 0** stays refused: the shape pass takes no output without elements.
- **Models exported for one image stay at one image.** A file that says 1, or that reshapes to a fixed 1, has to be exported again with a free batch size. The documentation says so.
- **`TextureToTensor` and `TensorToTexture` stay at one image**, and their error for a batch already says which shapes they take. A batch is filled through its buffer.
- **`Runner` needs no code.** Its islands use what `Session` takes. One of its tests used a batch of 2 as an example of a refusal and needs another.

---

### Task 1: The kernels take a batch

**Files:**
- Modify: `crates/compushady/src/onnx/passes/shapes.rs` (`image`), `crates/compushady/src/onnx/kernels/{conv,pool,mod}.rs`
- Test: the unit tests of those files and of `crates/compushady/src/onnx/islands.rs`; `crates/compushady/tests/{onnx,onnx_models}.rs`

**Interfaces:**
- Consumes: nothing new.
- Produces: `Session::new` and the islands accept `[N, C, H, W]` and `[N, C, W]` with N over 1. The tests `convolutions_and_pools_of_a_batch` (`onnx.rs`) and `classifiers_of_a_batch` (`onnx_models.rs`), which Task 2 runs elsewhere.

- [ ] **Step 1: The tests first.** `git cherry-pick -n 45dfe86`, then `git restore --staged .` and put the three kernels and `image` back as they were (`git checkout HEAD -- crates/compushady/src/onnx/kernels/conv.rs crates/compushady/src/onnx/kernels/pool.rs`; in `mod.rs` and `shapes.rs` only the code outside `mod tests`). Run `--test onnx convolutions_and_pools_of_a_batch` on WARP. Expected: FAIL with `batch size 3 (only 1 for now)`.
- [ ] **Step 2: The code of the draft.** `git checkout 45dfe86 -- crates/compushady/src/onnx`. The heart of it, in `conv.rs` without groups:

```rust
let (layer, first, planes) = if batch == 1 {
    ("let quad = id.z;".to_string(), "0u", "quad * 4u")
} else {
    (
        format!("let n = id.z / {quads}u;\n    let quad = id.z % {quads}u;"),
        "n * ICG",
        "(n * OC + quad * 4u)",
    )
};
```

  With groups `oc` is `id.z % OC` and the input starts at `id.z / OC` images. The pools need no new shader: `id.z` is a plane, whichever image it is in, and only the number of groups grows.
- [ ] **Step 3: Close what the draft leaves open.**
  - `convolutions_and_pools_of_a_batch` has no ConvTranspose or Conv with groups in one dimension with pads that differ, no BatchNormalization folded into a Conv, and no pool with `ceil_mode`. Add one case or test of each.
  - `label` of a kernel says nothing of the batch: add ` x{batch}` after the group when it is over 1, for `kernel_labels`.
  - A GlobalAveragePool of more than 65535 times 64 planes is caught by `Session::compile`, not by `fits`. Check in a unit test with the fake device that it is `Unsupported` and names the node.
- [ ] **Step 4: One image is unchanged.** Write the shader sources of a plain, a depthwise and a transposed Conv of one image from `2261531` and from this tree to files and compare them: no difference. This is a check for the report, not a test to keep.
- [ ] **Step 5: Run** on WARP the unit tests of `onnx::`, `--test onnx`, `onnx_runner` and `onnx_suite`. Expected: all pass, 524 and 222. Format, commit: `onnx: convolutions and pools of a batch`.

### Task 2: The browser, the other machines, the documentation

**Files:**
- Modify: `js/test/onnx_tests.js`, `js/README.md`, `README.md`, `crates/compushady/README.md`, `crates/compushady/src/onnx/mod.rs`, `docs/superpowers/specs/2026-12-26-onnx-full-suite-design.md`

**Interfaces:**
- Consumes: Task 1.

- [ ] **Step 1: A browser test**, after `onnx: integers`:

```js
  test('onnx: a batch', STORAGE, async () => {
    // y = the first channel + 10 times the second, mean = that of each channel.
    const session = new Session(new Model(onnxFile({
      nodes: [node('Conv', ['x', 'w'], ['y']), node('GlobalAveragePool', ['x'], ['mean'])],
      inputs: [['x', ['n', 2, 1, 3]]],
      outputs: [['y', ['n', 1, 1, 3]], ['mean', ['n', 2, 1, 1]]],
      constants: [floats('w', [1, 2, 1, 1], [1, 10])],
    })), { shapes: { x: [2, 2, 1, 3] } });
    const { y, mean } = await session.runArrays({ x: Float32Array.of(1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3) });
    close(y, [41, 52, 63, 17, 28, 39]);
    close(mean, [2, 5, 8, 2]);
  });
```

- [ ] **Step 2: Run** the js layer on WebGPU and on WebGL2 with `--adapter swiftshader --onnx-suite X:/claude-onnx-cases9`. Expected: 520, 520 and 222 on WebGPU, 520, 520 and 0 on WebGL2.
- [ ] **Step 3: The two Linux cards and the Mac**: `onnx`, `onnx_runner`, `onnx_suite`, `onnx_models` and `onnx_conformance`, on Linux also with validation layers. Then `classifiers_of_a_batch` alone, for the times. A batch of 1 must be within the noise of step 10's times (AMD, NVIDIA, Mac: mobilenetv2 2.0, 2.8, 2.1; resnet50 4.8, 14.7, 13.6, a `Runner`'s later runs); measure again before calling it slower.
- [ ] **Step 4: Documentation.**
  - `mod.rs`, limits of a `Session`: "Conv and ConvTranspose are 1D or 2D, the pools 2D. The images of a batch times their channels (in a Conv without groups, a quarter of its output channels) are at most 65535." Remove the item of "When a device is worth it" that says a batch over 1 runs on the CPU. Say that a model exported for one image has to be exported again with a free batch size.
  - `crates/compushady/README.md`: remove "with a batch size of 1" from the limits. It and `README.md` give "larger batches" as an example of what a `Session` refuses: make it "3D convolutions". `README.md` and `js/README.md`: batches of more than one image are supported now, half floats and int8 are not.
  - The spec: remove the first item of "What step 10 leaves", and note at step 15 that batches are done.
- [ ] **Step 5: Run** `cargo test -p compushady --features onnx --doc onnx` on WARP, `cargo doc` and clippy (nothing new in the files of onnx). Commit.

## Done when

- Every image of a batch gives what it gives alone, on WARP, both Linux cards, Metal and Chrome.
- mobilenetv2 and resnet50 with batches of 2, 8 and 32 have every node on the GPU in a `Runner`.
- The suite is still at 524 and 222, and one image takes the time it took.
- No page of documentation says that a batch is refused.
