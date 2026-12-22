# compushady::onnx detection and segmentation (build step 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `compushady::onnx` runs YOLO11n, YOLO11n-seg and YOLOX-nano from their `.onnx` files with outputs matching onnxruntime, and passes the ONNX project's own conformance cases for every operator it supports.

**Architecture:** the pipeline of step 1 stays (`proto` → `graph::lower` → `passes` → `kernels` → `session`). Three ideas carry the new operators. (1) A `View` (an offset and a stride per dimension) describes how a thread's coordinates map to a buffer: broadcasting, Transpose, Slice, Split, Expand and Concat are all views of one generated "map" kernel. (2) The shape pass *resolves* nodes: once the shapes are known, a Slice becomes a view, a Resize becomes two lookup tables, a Squeeze becomes an Identity, and what only reads constants is computed on the CPU. (3) Activations are a list of `Unary` steps that fuses into the kernel before it, SiLU (`x * sigmoid(x)`) included.

**Tech Stack:** Rust (edition and MSRV of the compushady crate), naga, WGSL. Python with `onnx` 1.24 and `onnxruntime` for the test data only. No new crate dependencies.

**Spec:** `docs/superpowers/specs/2026-12-22-onnx-design.md`, its build step 2. The first plan is `2026-12-22-onnx-core.md`.

## Global Constraints

- A module, not a crate: everything under `crates/compushady/src/onnx/`, feature `onnx = ["naga"]`. No new dependencies.
- Shaders are WGSL through `shaders::wgsl_with(.., "main", WgslOptions { loop_bounding: false })`: every loop of a kernel must count up to a constant. No HLSL.
- Tensors are 32-bit floats in default-heap Buffers with `stride: 4`, in ONNX order; a 4D tensor is indexed `((n * C + c) * H + y) * W + x`.
- WGSL bindings: read-only storage buffers first (`@binding(0..)`), the written one last. One written buffer per kernel.
- WGSL literals must be finite and written with the digits of a double (`f64::from(v)` with `{:?}`): Tint refuses a literal above f32::MAX.
- A node keeps exactly one output in our graph. An operator with several (Split) lowers to one node per output.
- Operator sets 7 to 29. An attribute or opset we do not handle is an error, not a guess.
- Errors use `crate::Error`: `Value` for a malformed or inconsistent model, `Unsupported` for what we do not implement; both name the node.
- Limits that stay in this step, each an `Error::Unsupported` naming the node: batch size other than 1 for Conv, ConvTranspose and the pools; BatchNormalization that does not follow a Conv or ConvTranspose; `auto_pad` other than NOTSET; `output_shape` of ConvTranspose; cubic, antialiased and cropping Resize, and Resize of opset 10; tensors with no elements on the GPU.
- Unit tests of `proto`, `graph`, `passes`, `kernels` open no device; every kernel they emit goes through `kernels::tests::validate`.
- GPU tests never run on the Windows PC's RTX 3070, and no unfiltered `cargo test` runs there. Locally only WARP: `COMPUSHADY_TEST_BACKEND=d3d12 COMPUSHADY_BACKEND=d3d12 COMPUSHADY_D3D12_WARP=1`, with `-- --test-threads=1`. Real GPUs: `roberto@192.168.173.111`, in `/var/tmp/roberto-compushady-onnx`, under `flock ~/refcheck/.measure.lock`, killing nobody's processes and never rebooting; and the Mac `roberta@192.168.173.5`, `~/compushady-work/onnx`.
- Drives C:, F: and X: of the Windows PC are nearly full. Before building, pick one with at least 15 GB free for `CARGO_TARGET_DIR`; on LNK1318 the drive is full.
- Work on a branch `onnx-detection` in a worktree. Commits: short human subjects starting with `onnx:`, no `Co-Authored-By` or Claude lines, one or more per task.
- The YOLO11 models are AGPL-3.0 and YOLOX is Apache-2.0: they are downloaded by the script, used for tests only, never committed.
- `cargo fmt`; comments say why, not what.

## What the models need (measured on 2026-12-22)

Run once on the CPU by onnxruntime at 640x640 (YOLOX 416x416); nodes that do not depend on the input are folded:

| Model | On the GPU | Folded |
|---|---|---|
| yolo11n (opset 22) | Conv 88, Sigmoid 78, Mul 79, Split 11, Add 16, Concat 23, MaxPool 3, Reshape 8, Transpose 3, MatMul 2, Softmax 2, Resize 2, Slice 2, Sub 2, Div 1 | Shape, Gather, Mul, Unsqueeze, Concat, Cast, Range, Add, ConstantOfShape, Reshape, Expand, Transpose; up to 16800 floats each |
| yolo11n-seg | the same with Conv 100, Reshape 11 and ConvTranspose 1 | nothing |
| yolox_nano | Conv 113 (30 depthwise), Sigmoid 110, Mul 104, Slice 8, Concat 18, Add 7, MaxPool 3, Resize 2, Reshape 3, Transpose 1 | nothing |

Details that decide the design:

- `Mul(Conv, Sigmoid(Conv))` is almost every activation: unfused it is three dispatches instead of one.
- Softmax runs on `[1, 2, 400, 400]` axis -1 and `[1, 16, 4, 8400]` axis 1. The step 1 kernel (every thread re-reads its line) would do 256 million reads on the first.
- MatMul is `[1, 2, 400, 32] x [1, 2, 32, 400]` and `[1, 2, 64, 400] x [1, 2, 400, 400]`.
- Constants are operands: `Sub(const[1, 2, 8400], x)`, `Mul(x, const[1, 8400])`, `Div(x, 2.0)`.
- YOLOX slices with `ends = i64::MAX` and step 2, and passes an empty `roi` tensor to Resize.
- Every Resize is nearest, asymmetric, floor, scale 2. Linear is there for segmentation heads other than these.

## File Structure

| File | Responsibility |
|---|---|
| `src/onnx/view.rs` (new) | `View`, its constructors, `collapse` |
| `src/onnx/graph.rs` | `Unary`, `Arithmetic`, the new `Op`s, their lowering |
| `src/onnx/passes/shapes.rs` | shapes and resolving; the walk over the nodes |
| `src/onnx/passes/fold.rs` (new) | computes nodes whose inputs are all constants |
| `src/onnx/passes/resize.rs` (new) | Resize to lookup tables |
| `src/onnx/passes/fuse.rs` | BatchNormalization and `Unary` steps into the node before; SiLU |
| `src/onnx/kernels/map.rs` (new, replaces `elementwise.rs`) | one value per thread through views: Unary, Binary, View, Concat |
| `src/onnx/kernels/conv.rs` | also transposed |
| `src/onnx/kernels/matrix.rs` | Gemm of a batch, MatMul |
| `src/onnx/kernels/reduce.rs` (new) | Softmax on any axis, ReduceMean |
| `src/onnx/kernels/resize.rs` (new) | nearest and linear sampling through the tables |
| `src/onnx/session.rs` | uploads constants that kernels read as values |
| `tests/onnx.rs`, `tests/onnx_models.rs` | more operators, the three detectors |
| `tests/onnx_conformance.rs` (new) | the ONNX project's cases |
| `scripts/onnx_conformance.py` (new), `scripts/onnx_models.py` | test data |

Paths are relative to `crates/compushady/` except `scripts/`.

---

### Task 1: Views

**Files:**
- Create: `crates/compushady/src/onnx/view.rs`
- Modify: `crates/compushady/src/onnx/mod.rs` (`mod view;` after `mod session;`)

**Interfaces:**
- Consumes: nothing.
- Produces: `View { offset: i64, strides: Vec<i64> }`; `View::of(shape: &[usize]) -> View`; `View::broadcast(from: &[usize], to: &[usize]) -> View`; `collapse(dims: &[usize], views: &mut [View]) -> Vec<usize>`; `View::is_whole(&self, shape: &[usize], source: &[usize]) -> bool`.

- [ ] **Step 1: Write the file with its tests**

```rust
//! How the coordinates of an iteration map to a buffer: broadcasting, permuting, slicing and
//! joining tensors differ only in this.

/// The element at `offset + sum(coordinate * stride)`. A stride is 0 on a broadcast dimension
/// and negative on one read backwards.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct View {
    pub offset: i64,
    pub strides: Vec<i64>,
}

impl View {
    /// A whole tensor of this shape, in order. The number of its elements must fit an i64.
    pub(crate) fn of(shape: &[usize]) -> View {
        let mut strides = vec![0; shape.len()];
        let mut stride = 1i64;
        for (axis, size) in shape.iter().enumerate().rev() {
            strides[axis] = stride;
            stride *= *size as i64;
        }
        View { offset: 0, strides }
    }

    /// A tensor of shape `from` read over the coordinates of `to`, which it broadcasts to: its
    /// dimensions line up with the last ones of `to`, and those of 1 repeat.
    pub(crate) fn broadcast(from: &[usize], to: &[usize]) -> View {
        let own = View::of(from);
        let missing = to.len() - from.len();
        let strides = (0..to.len())
            .map(|axis| match axis.checked_sub(missing) {
                Some(axis) if from[axis] != 1 => own.strides[axis],
                _ => 0,
            })
            .collect();
        View { offset: 0, strides }
    }

    /// Whether this view of a tensor of shape `source`, over `shape`, is that tensor unchanged.
    pub(crate) fn is_whole(&self, shape: &[usize], source: &[usize]) -> bool {
        let mut views = [self.clone()];
        let dims = collapse(shape, &mut views);
        let count = |s: &[usize]| s.iter().product::<usize>();
        self.offset == 0
            && count(shape) == count(source)
            && (count(shape) == 1 || (dims.len() == 1 && views[0].strides == [1]))
    }
}

/// Drops the dimensions of 1 and joins neighbours that every view walks as one. Fewer
/// dimensions are fewer divisions in the kernel; a tensor read in order becomes one dimension.
pub(crate) fn collapse(dims: &[usize], views: &mut [View]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    let mut kept: Vec<Vec<i64>> = vec![Vec::new(); views.len()];
    for (axis, size) in dims.iter().enumerate() {
        if *size == 1 {
            continue;
        }
        let joins = !out.is_empty()
            && views
                .iter()
                .zip(&kept)
                .all(|(view, kept)| kept.last() == Some(&(view.strides[axis] * *size as i64)));
        if joins {
            *out.last_mut().unwrap() *= size;
        } else {
            out.push(*size);
        }
        for (view, kept) in views.iter().zip(&mut kept) {
            if joins {
                *kept.last_mut().unwrap() = view.strides[axis];
            } else {
                kept.push(view.strides[axis]);
            }
        }
    }
    if out.is_empty() {
        out.push(1);
        kept.iter_mut().for_each(|kept| kept.push(0));
    }
    for (view, kept) in views.iter_mut().zip(kept) {
        view.strides = kept;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn view(offset: i64, strides: &[i64]) -> View {
        View {
            offset,
            strides: strides.to_vec(),
        }
    }

    #[test]
    fn strides_of_a_shape() {
        assert_eq!(View::of(&[2, 3, 4]), view(0, &[12, 4, 1]));
        assert_eq!(View::of(&[]), view(0, &[]));
    }

    #[test]
    fn broadcasting_repeats_missing_dimensions_and_ones() {
        assert_eq!(View::broadcast(&[3, 1], &[2, 3, 4]), view(0, &[0, 1, 0]));
        assert_eq!(View::broadcast(&[], &[2, 3]), view(0, &[0, 0]));
        assert_eq!(View::broadcast(&[2, 3], &[2, 3]), View::of(&[2, 3]));
    }

    #[test]
    fn whole_tensors_collapse_to_one_dimension() {
        let mut views = [View::of(&[1, 2, 3, 4]), View::broadcast(&[], &[1, 2, 3, 4])];
        assert_eq!(collapse(&[1, 2, 3, 4], &mut views), [24]);
        assert_eq!(views, [view(0, &[1]), view(0, &[0])]);
    }

    #[test]
    fn a_permutation_keeps_what_it_separates() {
        // [2, 3, 4, 5] with the middle two swapped.
        let mut views = [view(0, &[60, 5, 20, 1]), View::of(&[2, 4, 3, 5])];
        assert_eq!(collapse(&[2, 4, 3, 5], &mut views), [2, 4, 3, 5]);
        // The last two stay together when they move as one.
        let mut views = [view(0, &[20, 60, 5, 1]), View::of(&[3, 2, 4, 5])];
        assert_eq!(collapse(&[3, 2, 4, 5], &mut views), [3, 2, 20]);
        assert_eq!(views[0], view(0, &[20, 60, 1]));
    }

    #[test]
    fn a_tensor_of_one_element_still_has_a_dimension() {
        let mut views = [View::of(&[1, 1])];
        assert_eq!(collapse(&[1, 1], &mut views), [1]);
        assert_eq!(views[0], view(0, &[0]));
    }

    #[test]
    fn whole_or_not() {
        assert!(View::of(&[2, 3]).is_whole(&[2, 3], &[2, 3]));
        assert!(View::of(&[1, 1]).is_whole(&[1, 1], &[1]));
        // Swapping a dimension of 1 moves nothing.
        assert!(view(0, &[1, 3]).is_whole(&[3, 1], &[1, 3]));
        assert!(!view(0, &[1, 3]).is_whole(&[3, 2], &[2, 3]));
        // The first half of a tensor is in order, but not all of it.
        assert!(!View::of(&[2]).is_whole(&[2], &[4]));
        assert!(!view(2, &[1]).is_whole(&[2], &[2]));
        assert!(!view(0, &[0]).is_whole(&[4], &[1]));
    }
}
```

- [ ] **Step 2: Run the tests**

Run: `cargo test -p compushady --features onnx --lib onnx::view`
Expected: 6 passed (`dead_code` warnings until Task 2 uses it; do not silence them).

- [ ] **Step 3: Commit** — `git commit -m "onnx: views, how coordinates map to a buffer"`

---

### Task 2: Elementwise operators, broadcasting and constants as operands

**Files:**
- Modify: `src/onnx/graph.rs`, `src/onnx/passes/shapes.rs`, `src/onnx/passes/fuse.rs`, `src/onnx/kernels/mod.rs`, `src/onnx/kernels/conv.rs`, `src/onnx/session.rs`
- Create: `src/onnx/kernels/map.rs`; Delete: `src/onnx/kernels/elementwise.rs`
- Test: in those files, and `tests/onnx.rs`

**Interfaces:**
- Consumes: `View`, `collapse` (Task 1).
- Produces:

```rust
// graph.rs
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Arithmetic { Add, Sub, Mul, Div, Pow }

/// One step on the value `v` a kernel is about to write.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Unary {
    Clamp(Activation),
    Sigmoid,
    HardSigmoid { alpha: f32, beta: f32 },
    /// `v * sigmoid(v)`, called SiLU or Swish.
    TimesSigmoid,
    /// `v * hard_sigmoid(v)`: HardSwish with 1/6 and 0.5.
    TimesHardSigmoid { alpha: f32, beta: f32 },
    LeakyRelu { alpha: f32 },
    Tanh,
    Sqrt,
    Square,
    Exp,
    /// `v op value`, or `value op v` when `reversed`. The value is finite, the operator not Pow.
    Scalar { op: Arithmetic, value: f32, reversed: bool },
}
// Op::Conv's `act` becomes `act: Vec<Unary>`; Op::Clamp becomes Op::Unary(Vec<Unary>);
// Op::Add becomes:
Op::Binary { op: Arithmetic, act: Vec<Unary> }

// kernels/mod.rs
pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String;

// kernels/map.rs
pub(crate) struct Map<'a> {
    pub label: String,
    /// The sizes of the iteration: one thread each.
    pub dims: &'a [usize],
    /// Read as `a`, `b`, .. in `expression`.
    pub reads: Vec<(ValueId, View)>,
    pub functions: &'a str,
    pub expression: &'a str,
    pub act: &'a [Unary],
    pub write: (ValueId, View),
}
pub(crate) fn map(map: Map) -> Kernel;
/// `let c0 = ..;` lines giving the coordinates of thread `i`; and the index of a view.
pub(crate) fn coordinates(dims: &[usize]) -> String;
pub(crate) fn address(view: &View) -> String;
pub(crate) fn groups(count: usize) -> [u32; 3];
pub(crate) const ROW: usize = 65536;
```

- [ ] **Step 1: Write the failing kernel tests** (in `kernels/mod.rs` tests; replace the `elementwise_and_concat` assertions on `OFFSET` with those below once the kernel exists)

```rust
    #[test]
    fn a_broadcast_operand_is_read_through_its_own_strides() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 2, 3, 4]).input("z", &[2, 1, 1]).output("y", &[1, 2, 3, 4]);
        b.node("Mul", &["x", "z"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // Two channels of 12 values: z changes only with the channel.
        assert!(kernel.source.contains("let c0 = i / 12u;"), "{}", kernel.source);
        assert!(kernel.source.contains("let a = r0[c0 * 12u + c1];"), "{}", kernel.source);
        assert!(kernel.source.contains("let b = r1[c0];"), "{}", kernel.source);
    }

    #[test]
    fn a_scalar_constant_becomes_a_literal() {
        for (inputs, text) in [
            (["x", "two"], "acc = acc / f32(2.0);"),
            (["two", "x"], "acc = f32(2.0) / acc;"),
        ] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 4]).output("y", &[1, 4]).floats("two", &[], &[2.0]);
            b.node("Div", &inputs, &["y"], &[]);
            let (_, kernels) = kernels_of(&b);
            let [kernel] = &kernels[..] else { panic!() };
            validate(kernel);
            assert_eq!(kernel.reads.len(), 1);
            assert!(kernel.source.contains(text), "{}", kernel.source);
        }
    }

    #[test]
    fn every_unary_step_is_valid_for_one_value_and_for_four() {
        let steps = [
            Unary::Clamp(Activation { min: Some(-1.0), max: Some(f32::MAX) }),
            Unary::Sigmoid,
            Unary::HardSigmoid { alpha: 0.2, beta: 0.5 },
            Unary::TimesSigmoid,
            Unary::TimesHardSigmoid { alpha: 1.0 / 6.0, beta: 0.5 },
            Unary::LeakyRelu { alpha: 0.01 },
            Unary::Tanh,
            Unary::Sqrt,
            Unary::Square,
            Unary::Exp,
            Unary::Scalar { op: Arithmetic::Sub, value: 1.5, reversed: true },
        ];
        for ty in ["f32", "vec4<f32>"] {
            let source = format!(
                "@group(0) @binding(0) var<storage, read_write> y: array<{ty}>;\n@compute @workgroup_size(1)\nfn main() {{\n    var acc = y[0];\n{}    y[0] = acc;\n}}\n",
                activation("acc", ty, &steps)
            );
            validate(&Kernel { label: ty.into(), source, reads: vec![], write: 0, groups: [1; 3] });
        }
    }
```

- [ ] **Step 2: Run them** — `cargo test -p compushady --features onnx --lib onnx::kernels`. Expected: does not compile (`Unary` missing).

- [ ] **Step 3: `graph.rs`.** Add the types above. Add to `SUPPORTED`: `Sub`, `Mul`, `Div`, `Pow`, `Sigmoid`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Tanh`, `Sqrt`, `Exp`. Lower them (a float attribute that is not finite has no WGSL literal and is an error):

```rust
        let finite = |name: &str, default: f32| {
            let value = attrs.float(name, default)?;
            if value.is_finite() {
                Ok(value)
            } else {
                Err(invalid(node, format!("{name} is {value}")))
            }
        };
        // in the match:
            "Add" | "Sub" | "Mul" | "Div" | "Pow" => {
                let op = match node.op_type {
                    "Add" => Arithmetic::Add,
                    "Sub" => Arithmetic::Sub,
                    "Mul" => Arithmetic::Mul,
                    "Div" => Arithmetic::Div,
                    _ => Arithmetic::Pow,
                };
                (Op::Binary { op, act: Vec::new() }, all.clone())
            }
            "Sigmoid" => (Op::Unary(vec![Unary::Sigmoid]), first()?),
            "HardSigmoid" => {
                let (alpha, beta) = (finite("alpha", 0.2)?, finite("beta", 0.5)?);
                (Op::Unary(vec![Unary::HardSigmoid { alpha, beta }]), first()?)
            }
            "HardSwish" => {
                let step = Unary::TimesHardSigmoid { alpha: 1.0 / 6.0, beta: 0.5 };
                (Op::Unary(vec![step]), first()?)
            }
            "LeakyRelu" => {
                let alpha = finite("alpha", 0.01)?;
                (Op::Unary(vec![Unary::LeakyRelu { alpha }]), first()?)
            }
            "Tanh" => (Op::Unary(vec![Unary::Tanh]), first()?),
            "Sqrt" => (Op::Unary(vec![Unary::Sqrt]), first()?),
            "Exp" => (Op::Unary(vec![Unary::Exp]), first()?),
```

Relu and Clip now give `Op::Unary(vec![Unary::Clamp(..)])`.

- [ ] **Step 4: `kernels/mod.rs`.** Replace `activation`:

```rust
/// `value` as a WGSL literal of type `ty`. It must be finite. Written with the digits of a
/// double: the short form of an f32 can lie above f32::MAX (3.4028235e38), which Tint, in the
/// browser, refuses.
fn literal(ty: &str, value: f32) -> String {
    format!("{ty}({:?})", f64::from(value))
}

/// Statements applying `act` to `variable`, of WGSL type `ty` (one f32 or a vector of them).
pub(crate) fn activation(variable: &str, ty: &str, act: &[Unary]) -> String {
    let v = variable;
    let l = |value: f32| literal(ty, value);
    let mut out = String::new();
    for step in act {
        let hard = |alpha: f32, beta: f32| {
            format!("clamp({v} * {} + {}, {}, {})", l(alpha), l(beta), l(0.0), l(1.0))
        };
        // exp overflows above 88: past -87 the result is 0 in any case.
        let logistic = format!("({} + exp(-max({v}, {})))", l(1.0), l(-87.0));
        let mut set = |expression: String| out += &format!("    {v} = {expression};\n");
        match *step {
            Unary::Clamp(Activation { min, max }) => {
                if let Some(min) = min {
                    set(format!("max({v}, {})", l(min)));
                }
                if let Some(max) = max {
                    set(format!("min({v}, {})", l(max)));
                }
            }
            Unary::Sigmoid => set(format!("{} / {logistic}", l(1.0))),
            Unary::TimesSigmoid => set(format!("{v} / {logistic}")),
            Unary::HardSigmoid { alpha, beta } => set(hard(alpha, beta)),
            Unary::TimesHardSigmoid { alpha, beta } => {
                set(format!("{v} * {}", hard(alpha, beta)))
            }
            Unary::LeakyRelu { alpha } => {
                set(format!("select({v}, {v} * {}, {v} < {})", l(alpha), l(0.0)))
            }
            // WARP's tanh passes 1 (1.92 at 20). The other form cancels near 0, where tanh is good.
            Unary::Tanh => set(format!(
                "select(sign({v}) * ({} / ({} + exp({} * abs({v}))) - {}), tanh({v}), abs({v}) < {})",
                l(2.0), l(1.0), l(-2.0), l(1.0), l(0.5)
            )),
            Unary::Sqrt => set(format!("sqrt({v})")),
            Unary::Square => set(format!("{v} * {v}")),
            Unary::Exp => set(format!("exp({v})")),
            Unary::Scalar { op, value, reversed } => {
                let sign = match op {
                    Arithmetic::Add => "+",
                    Arithmetic::Sub => "-",
                    Arithmetic::Mul => "*",
                    Arithmetic::Div => "/",
                    Arithmetic::Pow => unreachable!("the shape pass keeps Pow a Binary"),
                };
                set(if reversed {
                    format!("{} {sign} {v}", l(value))
                } else {
                    format!("{v} {sign} {}", l(value))
                });
            }
        }
    }
    out
}
```

The existing tests of `activation` keep their expected text (`Clamp` prints what it did); only their argument changes to `&[Unary::Clamp(..)]`, and `&None` to `&[]`. `conv.rs`: pass `act` as is.

- [ ] **Step 5: `kernels/map.rs`** (delete `elementwise.rs`):

```rust
//! One value per thread, each buffer read and written through a view: the elementwise operators
//! with broadcasting, and the copies of Transpose, Slice, Split, Expand and Concat.

use super::{Kernel, Operand, activation, constants};
use crate::onnx::graph::{Arithmetic, Graph, Node, Op, Unary, ValueId};
use crate::onnx::view::{View, collapse};

/// Values a row of the dispatch: one dimension holds at most 65535 groups.
pub(crate) const ROW: usize = 65536;

pub(crate) fn groups(count: usize) -> [u32; 3] {
    [
        count.div_ceil(64).min(ROW / 64) as u32,
        count.div_ceil(ROW) as u32,
        1,
    ]
}

/// The coordinates `c0`, `c1`, .. of thread `i` in an iteration of these sizes, last fastest.
pub(crate) fn coordinates(dims: &[usize]) -> String {
    let mut out = String::new();
    let mut inner: usize = dims.iter().product();
    for (axis, size) in dims.iter().enumerate() {
        inner /= size;
        let mut expression = "i".to_string();
        if inner != 1 {
            expression += &format!(" / {inner}u");
        }
        // The first one cannot pass its size.
        if axis != 0 {
            expression = if inner == 1 {
                format!("i % {size}u")
            } else {
                format!("({expression}) % {size}u")
            };
        }
        out += &format!("    let c{axis} = {expression};\n");
    }
    out
}

/// The index `view` gives at the coordinates above. In u32 with wrap-around, as WGSL defines:
/// a negative stride is its two's complement, and the sum comes out right.
pub(crate) fn address(view: &View) -> String {
    let mut terms: Vec<String> = Vec::new();
    for (axis, stride) in view.strides.iter().enumerate() {
        match stride {
            0 => {}
            1 => terms.push(format!("c{axis}")),
            _ => terms.push(format!("c{axis} * {}u", *stride as u32)),
        }
    }
    if view.offset != 0 {
        terms.push(format!("{}u", view.offset as u32));
    }
    if terms.is_empty() {
        return "0u".to_string();
    }
    terms.join(" + ")
}

pub(crate) struct Map<'a> {
    pub label: String,
    /// The sizes of the iteration: one thread each.
    pub dims: &'a [usize],
    /// Read as `a`, `b`, .. in `expression`.
    pub reads: Vec<(ValueId, View)>,
    pub functions: &'a str,
    pub expression: &'a str,
    pub act: &'a [Unary],
    pub write: (ValueId, View),
}

pub(crate) fn map(map: Map) -> Kernel {
    let count: usize = map.dims.iter().product();
    let mut views: Vec<View> = map.reads.iter().map(|(_, view)| view.clone()).collect();
    views.push(map.write.1);
    let dims = collapse(map.dims, &mut views);
    let names: Vec<String> = (0..map.reads.len())
        .map(|index| format!("r{index}: array<f32>"))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut values = String::new();
    for (name, (index, view)) in ["a", "b"].iter().zip(views.iter().take(map.reads.len()).enumerate()) {
        values += &format!("    let {name} = r{index}[{}];\n", address(view));
    }
    let source = format!(
        "{header}{decl}{functions}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
{coordinates}{values}    var acc = {expression};
{act}    y[{target}] = acc;
}}
",
        header = constants(&[("N", count), ("ROW", ROW)], &[]),
        decl = super::storage(&names, "y"),
        functions = map.functions,
        coordinates = coordinates(&dims),
        expression = map.expression,
        act = activation("acc", "f32", map.act),
        target = address(&views[map.reads.len()]),
    );
    Kernel {
        label: map.label,
        source,
        reads: map.reads.iter().map(|(id, _)| Operand::Value(*id)).collect(),
        write: map.write.0,
        groups: groups(count),
    }
}

/// WGSL's `pow` is only defined for a base above zero.
const POWER: &str = "fn power(a: f32, b: f32) -> f32 {
    if (b == 0.0) { return 1.0; }
    if (a == 0.0 && b > 0.0) { return 0.0; }
    if (a >= 0.0 || b != floor(b)) { return pow(a, b); }
    let size = pow(-a, b);
    // Every float from 2^24 on is even.
    if (abs(b) < 16777216.0 && (i32(b) & 1) != 0) { return -size; }
    return size;
}
";

pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
    let Op::Binary { op, act } = &node.op else {
        unreachable!()
    };
    let output = node.outputs[0];
    let shape = graph.shape(output);
    let (name, functions, expression) = match op {
        Arithmetic::Add => ("Add", "", "a + b"),
        Arithmetic::Sub => ("Sub", "", "a - b"),
        Arithmetic::Mul => ("Mul", "", "a * b"),
        Arithmetic::Div => ("Div", "", "a / b"),
        Arithmetic::Pow => ("Pow", POWER, "power(a, b)"),
    };
    map(Map {
        label: format!("{name} ({})", node.name),
        dims: shape,
        reads: node
            .inputs
            .iter()
            .map(|id| (*id, View::broadcast(graph.shape(*id), shape)))
            .collect(),
        functions,
        expression,
        act,
        write: (output, View::of(shape)),
    })
}

pub(crate) fn unary(graph: &Graph, node: &Node) -> Kernel {
    let Op::Unary(act) = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.outputs[0]);
    map(Map {
        label: format!("Unary ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], View::of(shape))],
        functions: "",
        expression: "a",
        act,
        write: (node.outputs[0], View::of(shape)),
    })
}

/// One copy per input, each into its own part of the output.
pub(crate) fn concat(graph: &Graph, node: &Node, axis: usize) -> Vec<Kernel> {
    let output = node.outputs[0];
    let mut target = View::of(graph.shape(output));
    let mut kernels = Vec::new();
    for (part, input) in node.inputs.iter().enumerate() {
        let shape = graph.shape(*input);
        kernels.push(map(Map {
            label: format!("Concat part {part} ({})", node.name),
            dims: shape,
            reads: vec![(*input, View::of(shape))],
            functions: "",
            expression: "a",
            act: &[],
            write: (output, target.clone()),
        }));
        target.offset += shape[axis] as i64 * target.strides[axis];
    }
    kernels
}
```

In `emit`: `Op::Binary` → `map::binary`, `Op::Unary` → `map::unary`, `Op::Concat { axis }` → `map::concat(graph, node, axis)` with the axis resolved from its end (`usize::try_from(if *axis < 0 { axis + rank } else { *axis })`, which the shape pass has checked).

- [ ] **Step 6: shapes, constants as operands, session.**

`shapes.rs`:

```rust
/// The shape two tensors broadcast to.
fn broadcast(node: &Node, a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let size = |shape: &[usize], axis: usize| {
        (axis + shape.len()).checked_sub(rank).map_or(1, |axis| shape[axis])
    };
    (0..rank)
        .map(|axis| match (size(a, axis), size(b, axis)) {
            (a, b) if a == b => Ok(a),
            (1, other) | (other, 1) => Ok(other),
            _ => Err(invalid(node, format!("{a:?} and {b:?} do not broadcast"))),
        })
        .collect()
}
```

`Op::Binary` needs 2 inputs and gives `broadcast(node, input, other)?`; `Op::Unary` keeps its input's shape. Remove the "an inner axis" refusal of Concat.

Outcome gains a variant, applied by `infer`:

```rust
    /// The node is this operator on these inputs instead.
    Becomes(Op, Vec<ValueId>, Vec<usize>),
```

After the shape of a Binary is known, a finite constant of one element that does not widen the other operand becomes a step:

```rust
/// A Binary with a constant of one element, as a step on the other operand.
fn with_scalar(graph: &Graph, node: &Node, op: Arithmetic, shape: &[usize]) -> Option<Outcome> {
    let single = |id: ValueId| match &graph.values[id].data {
        Some(Data::F32(data)) if data.len() == 1 && data[0].is_finite() => Some(data[0]),
        _ => None,
    };
    let (value, other, reversed) = match (single(node.inputs[0]), single(node.inputs[1])) {
        (None, Some(value)) => (value, node.inputs[0], false),
        (Some(value), None) => (value, node.inputs[1], true),
        _ => return None,
    };
    // A constant of shape [1, 1, 1] can add dimensions.
    if graph.values[other].data.is_some() || graph.shape(other) != shape {
        return None;
    }
    let steps = match op {
        Arithmetic::Pow if reversed => return None,
        Arithmetic::Pow if value == 1.0 => vec![],
        Arithmetic::Pow if value == 2.0 => vec![Unary::Square],
        Arithmetic::Pow if value == 0.5 => vec![Unary::Sqrt],
        Arithmetic::Pow => return None,
        _ => vec![Unary::Scalar { op, value, reversed }],
    };
    Some(Outcome::Becomes(Op::Unary(steps), vec![other], shape.to_vec()))
}
```

`Pow` may have an integer exponent (opset 12 on): in `infer`, before the outcome, a `Data::I64` second input of a Pow whose first input is not a constant is replaced by a new value holding the same numbers as floats (push a `Value` named after the old one; do not change the old one, others may read it).

`reads_no_constant` becomes `reads_floats`: a node that stays may read `Data::F32` constants if it is `Binary` or `Concat` (Task 3 adds the views, Task 7 MatMul); `Data::I64`/`Data::Bool` is `unsupported(node, "the integer constant {name:?} as data")`; for every other operator the message stays "the constant {name:?} as data".

`session.rs`, in `buffer_of` before creating the buffer: a constant is uploaded.

```rust
            if let Some(data) = &graph.values[root].data {
                let graph::Data::F32(data) = data else {
                    unreachable!("the shape pass lets kernels read floats only")
                };
                let buffer = constant(device, data, size, 4)?;
                buffers.insert(root, buffer.clone());
                return Ok(buffer);
            }
```

- [ ] **Step 7: `fuse.rs`** — only what the new types need: `act: act @ None` becomes a match on `act` with `act.is_empty()` for BatchNormalization, and `Op::Unary(steps)` *extends* the `act` of a Conv, Binary or Unary before it (an earlier activation no longer stops the next one). Update the tests to `Vec<Unary>`; add:

```rust
    #[test]
    fn a_chain_of_steps_joins_the_conv() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]).floats("two", &[], &[2.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Mul", &["c", "two"], &["m"], &[]);
        b.node("Sigmoid", &["m"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        let Op::Conv { act, .. } = &node.op else { panic!() };
        let double = Unary::Scalar { op: Arithmetic::Mul, value: 2.0, reversed: false };
        assert_eq!(act[..], [double, Unary::Sigmoid]);
    }
```

- [ ] **Step 8: Update the tests that asserted the old limits.** `add_needs_equal_shapes` becomes: `[1,2,3,3] + [1,2,1,1]` is `[1,2,3,3]`, `[2,3] + [3,2]` is an `Error::Value` naming the node. `a_node_that_stays_cannot_read_a_constant` keeps Relu (until Task 4 folds it) and gains an integer constant given to Add. `a_clip_without_bounds_copies_its_input` checks `var acc = a;`. `elementwise_and_concat` checks the second Concat copy with `"y[c0 + 180000u] = acc;"`.

- [ ] **Step 9: Device tests** in `tests/onnx.rs`: a helper that takes several inputs, and one test over the operators.

```rust
/// `run` for a model with several inputs, given by name.
fn run_with(
    b: &ModelBuilder,
    inputs: &[(&str, &[f32])],
    output: &str,
    check: impl Fn(&[f32], &[usize]),
) {
    let model = Model::load(&b.build()).unwrap();
    for device in devices() {
        let session = Session::new(&device, &model, Options::default()).unwrap();
        for (name, values) in inputs {
            upload(&device, session.input(name).unwrap().buffer(), values);
        }
        session.run().unwrap().wait().unwrap();
        let out = session.output(output).unwrap();
        let count: usize = out.shape().iter().product();
        check(&floats(&device, out.buffer())[..count], out.shape());
        clean(&device);
    }
}

#[test]
fn arithmetic_broadcasts_both_ways() {
    let (x, z) = (ramp(6, 0.1), ramp(8, 0.07));
    let ops: [(&str, fn(f32, f32) -> f32); 4] = [
        ("Add", |a, b| a + b),
        ("Sub", |a, b| a - b),
        ("Mul", |a, b| a * b),
        ("Div", |a, b| a / b),
    ];
    for (op, f) in ops {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[2, 3, 1]).input("z", &[2, 1, 4]).output("y", &[2, 3, 4]);
        b.node(op, &["x", "z"], &["y"], &[]);
        let expected: Vec<f32> = (0..24)
            .map(|i| f(x[i / 12 * 3 + i / 4 % 3], z[i / 12 * 4 + i % 4]))
            .collect();
        run_with(&b, &[("x", &x), ("z", &z)], "y", |actual, shape| {
            assert_eq!(shape, [2, 3, 4]);
            close(actual, &expected);
        });
    }
}

#[test]
fn powers_of_negative_numbers() {
    let x = [-2.0, -2.0, -2.0, 0.0, 3.0, 0.0];
    let e = [3.0, 2.0, 0.0, 2.0, -1.0, 0.0];
    let mut b = ModelBuilder::new(15);
    b.input("x", &[6]).input("e", &[6]).output("y", &[6]);
    b.node("Pow", &["x", "e"], &["y"], &[]);
    run_with(&b, &[("x", &x), ("e", &e)], "y", |actual, _| {
        close(actual, &[-8.0, 4.0, 1.0, 0.0, 1.0 / 3.0, 1.0])
    });
}

#[test]
fn activations_far_from_zero() {
    let x = [-1000.0, -20.0, -5.0, -0.4, 0.0, 0.6, 5.0, 90.0, 1000.0];
    let ops: [(&str, fn(f32) -> f32); 5] = [
        ("Sigmoid", |v| 1.0 / (1.0 + (-v).exp())),
        ("Tanh", f32::tanh),
        ("HardSigmoid", |v| (0.2 * v + 0.5).clamp(0.0, 1.0)),
        ("HardSwish", |v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)),
        ("LeakyRelu", |v| if v < 0.0 { 0.01 * v } else { v }),
    ];
    for (op, f) in ops {
        let mut b = ModelBuilder::new(14);
        b.input("x", &[9]).output("y", &[9]);
        b.node(op, &["x"], &["y"], &[]);
        let expected: Vec<f32> = x.iter().map(|v| f(*v)).collect();
        run(&b, Options::default, &x, "y", |actual, _| {
            assert!(actual.iter().all(|v| v.is_finite()), "{op}: {actual:?}");
            close(actual, &expected)
        });
    }
}
```

- [ ] **Step 10: Run** `--lib onnx::` (all pass) and WARP `--test onnx -- --test-threads=1` (all pass).

- [ ] **Step 11: Commit** — `git commit -m "onnx: elementwise operators with broadcasting, constants as operands"`

---

### Task 3: Transpose, Slice, Split, Expand, Squeeze, Unsqueeze and Concat on any axis

**Files:** `src/onnx/graph.rs`, `src/onnx/passes/{mod,shapes}.rs`, `src/onnx/kernels/{mod,map}.rs`, `tests/onnx.rs`

**Interfaces:**
- Consumes: `View`, `map::map`, `Outcome::Becomes`.
- Produces, in `Op` (before the shape pass → after it):

```rust
    Transpose { perm: Option<Vec<i64>> },          // → View
    /// Before opset 10 the numbers are attributes; from it on, inputs 1 to 4.
    Slice { given: Option<SliceAttrs> },           // → View
    /// One of the `parts` outputs. `uneven` (opset 18): the last part may be smaller.
    Split { axis: i64, part: usize, parts: usize, sizes: Option<Vec<i64>>, uneven: bool }, // → View
    Expand,                                        // → View
    Squeeze { axes: Option<Vec<i64>> },            // → Identity
    Unsqueeze { axes: Option<Vec<i64>> },          // → Identity
    /// The output's coordinates read the input through this.
    View(View),
```

with `pub(crate) struct SliceAttrs { pub starts: Vec<i64>, pub ends: Vec<i64>, pub axes: Option<Vec<i64>> }`. After the shape pass only `View` and `Identity` remain of these, and `Reshape` and `Flatten` become `Identity` too.

- [ ] **Step 1: Failing shape tests**

```rust
    /// The view a node on x of this shape resolves to, and its output's shape.
    fn viewed(x: &[i64], op: &str, extra: &[(&str, &[i64])], attrs: &[Attr]) -> crate::Result<(View, Vec<usize>)> {
        let mut b = ModelBuilder::new(13);
        b.input("x", x).output("y", &[-1]);
        let mut inputs = vec!["x"];
        for (name, data) in extra {
            b.ints(name, &[data.len() as i64], data);
            inputs.push(name);
        }
        b.node(op, &inputs, &["y"], attrs);
        let g = graph(&b, &[])?;
        let shape = shape_of(&g, "y");
        match &g.nodes[0].op {
            Op::View(view) => Ok((view.clone(), shape)),
            Op::Identity => Ok((View::of(&shape), shape)),
            _ => panic!("{op} was not resolved"),
        }
    }

    #[test]
    fn slices() {
        let view = |offset, strides: &[i64]| View { offset, strides: strides.to_vec() };
        // YOLOX: every second row from the second, to an end past the last.
        let (v, shape) = viewed(&[1, 3, 4, 6], "Slice",
            &[("s", &[1]), ("e", &[i64::MAX]), ("a", &[2]), ("p", &[2])], &[]).unwrap();
        assert_eq!((v, shape), (view(6, &[72, 24, 12, 1]), vec![1, 3, 2, 6]));
        // Backwards from the last to the first.
        let (v, shape) = viewed(&[5], "Slice",
            &[("s", &[-1]), ("e", &[i64::MIN]), ("a", &[0]), ("p", &[-2])], &[]).unwrap();
        assert_eq!((v, shape), (view(4, &[-2]), vec![3]));
        unsupported_error(slice_error(&[("s", &[3]), ("e", &[3])]), "Slice_y");
        value_error(slice_error(&[("s", &[0]), ("e", &[1]), ("a", &[0]), ("p", &[0])]), "Slice_y");
        value_error(slice_error(&[("s", &[0, 0]), ("e", &[1, 1]), ("a", &[0, 0])]), "Slice_y");
        value_error(slice_error(&[("s", &[0, 0]), ("e", &[1])]), "Slice_y");
    }
```

`slice_error` builds the same node on `x = [5]` and returns `graph(..)`. Write in the same way: `transposes` (default reverses; `[0, 2, 1]` of `[2, 3, 4]` is shape `[2, 4, 3]` with strides `[12, 1, 4]`; `[0, 0, 1]`, `[0, 1]` and `[0, 1, 3]` are `Error::Value`), `splits` (attribute at opset 11, input at 13, `num_outputs` 4 of 7 at 18 is 2, 2, 2, 1; 3 equal parts of 7 at opset 13 is an error; sizes that do not add up are an error; second output has the first's size as its offset), `expands` (`[3, 1]` to `[2, 1, 6]` is `[2, 3, 6]` with strides `[0, 1, 0]`; to `[3]` it is `[3, 3]`; to `[2, 2]` an error), `squeezes_and_unsqueezes` (no axes drops every 1; an axis whose size is not 1 is an error; `[2, 4, 5]` on `[3, 4, 5]` is `[3, 4, 1, 5, 1, 1]`; a repeated axis is an error), and `whole_views_are_identities` (a Slice of everything and a Transpose that only moves a 1 give `Op::Identity`).

- [ ] **Step 2: Run** — does not compile.

- [ ] **Step 3: Lower them.** Add the six names to `SUPPORTED`. The node loop pushes one node per Split output (skipping empty names, and never dropping `part` numbering); every other operator pushes one as today.

```rust
            "Split" => {
                let axis = attrs.int("axis", 0)?;
                let sizes = attrs.ints("split")?.map(<[i64]>::to_vec);
                let parts = node.outputs.len();
                let count = attrs.int("num_outputs", parts as i64)?;
                if usize::try_from(count).ok() != Some(parts) {
                    return Err(invalid(node, format!("num_outputs is {count} for {parts} outputs")));
                }
                for (part, name) in node.outputs.iter().enumerate().filter(|(_, n)| !n.is_empty()) {
                    let output = table.id_of(name);
                    nodes.push(Node {
                        name: node.name.to_string(),
                        op: Op::Split { axis, part, parts, sizes: sizes.clone(), uneven: opset >= 18 },
                        inputs: all.clone(),
                        outputs: vec![output],
                    });
                }
                continue;
            }
```

(`values` borrows `table`: take the ids of the outputs before that borrow, as `first_output` is.)

`Squeeze`/`Unsqueeze`: `axes` from the attribute, else `None` with all inputs kept, so that axes computed by shape arithmetic work. `Slice`: attributes `starts`, `ends` (both required), `axes` below opset 10. `Transpose`: `perm`. `Expand`: nothing.

- [ ] **Step 4: Resolve them in `shapes.rs`.** An omitted optional input is a value with an empty name:

```rust
/// Input `index`, unless the node omits it.
fn given(graph: &Graph, node: &Node, index: usize) -> Option<ValueId> {
    node.inputs
        .get(index)
        .copied()
        .filter(|id| !graph.values[*id].name.is_empty())
}

/// The integers of an input that must be known now; `None` when the node omits it.
fn numbers<'g>(graph: &'g Graph, node: &Node, index: usize, what: &str) -> Result<Option<&'g [i64]>> {
    let Some(id) = given(graph, node, index) else {
        return Ok(None);
    };
    match &graph.values[id].data {
        Some(Data::I64(data)) => Ok(Some(data)),
        _ => Err(unsupported(node, format!("{what} that are not constant integers"))),
    }
}

fn sliced(
    node: &Node,
    input: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: Option<&[i64]>,
    steps: Option<&[i64]>,
) -> Result<(View, Vec<usize>)> {
    let count = starts.len();
    if ends.len() != count
        || axes.is_some_and(|a| a.len() != count)
        || steps.is_some_and(|s| s.len() != count)
    {
        return Err(invalid(node, "starts, ends, axes and steps of different lengths"));
    }
    let (mut view, mut shape) = (View::of(input), input.to_vec());
    let mut seen = vec![false; input.len()];
    for index in 0..count {
        let a = axis(node, axes.map_or(index as i64, |a| a[index]), input.len())?;
        if std::mem::replace(&mut seen[a], true) {
            return Err(invalid(node, format!("axis {a} twice")));
        }
        let step = steps.map_or(1, |s| s[index]);
        if step == 0 {
            return Err(invalid(node, "a step of 0"));
        }
        // The shape pass checked that the elements of every tensor count within usize.
        let size = i64::try_from(input[a]).map_err(|_| invalid(node, "a dimension is too large"))?;
        if size == 0 {
            continue;
        }
        let resolve = |value: i64| if value < 0 { value.saturating_add(size) } else { value };
        let (start, end) = (resolve(starts[index]), resolve(ends[index]));
        // Backwards, the end is one before the last one taken: -1 takes the first.
        let (start, span) = if step > 0 {
            let start = start.clamp(0, size);
            (start, end.clamp(0, size) - start)
        } else {
            let start = start.clamp(0, size - 1);
            (start, start - end.clamp(-1, size - 1))
        };
        let taken = span.max(0).unsigned_abs().div_ceil(step.unsigned_abs());
        shape[a] = usize::try_from(taken).map_err(|_| invalid(node, "too large"))?;
        if taken > 0 {
            view.offset += start * view.strides[a];
            // With one element the step is not used, and could overflow.
            view.strides[a] = if taken > 1 { view.strides[a] * step } else { 0 };
        }
    }
    Ok((view, shape))
}

fn permuted(node: &Node, input: &[usize], perm: Option<&[i64]>) -> Result<(View, Vec<usize>)> {
    let rank = input.len();
    let order: Vec<usize> = match perm {
        None => (0..rank).rev().collect(),
        Some(perm) => {
            let mut seen = vec![false; rank];
            let order = perm
                .iter()
                .map(|p| usize::try_from(*p).ok().filter(|p| *p < rank))
                .map(|p| p.filter(|p| !std::mem::replace(&mut seen[*p], true)))
                .collect::<Option<Vec<_>>>();
            order
                .filter(|order| order.len() == rank)
                .ok_or_else(|| invalid(node, format!("perm {perm:?} of {input:?}")))?
        }
    };
    let own = View::of(input);
    let view = View {
        offset: 0,
        strides: order.iter().map(|axis| own.strides[*axis]).collect(),
    };
    Ok((view, order.iter().map(|axis| input[*axis]).collect()))
}

fn part(
    node: &Node,
    input: &[usize],
    a: usize,
    sizes: Option<&[i64]>,
    (index, parts): (usize, usize),
    uneven: bool,
) -> Result<(View, Vec<usize>)> {
    let size = input[a];
    let sizes: Vec<usize> = match sizes {
        Some(sizes) => sizes
            .iter()
            .map(|s| usize::try_from(*s).ok())
            .collect::<Option<_>>()
            .ok_or_else(|| invalid(node, format!("parts of {sizes:?}")))?,
        None if uneven || size % parts == 0 => {
            let each = size.div_ceil(parts);
            (0..parts).map(|p| size.saturating_sub(p * each).min(each)).collect()
        }
        None => return Err(invalid(node, format!("{size} in {parts} equal parts"))),
    };
    if sizes.len() != parts || count_sum(&sizes) != Some(size) {
        return Err(invalid(node, format!("parts of {sizes:?} for {parts} outputs of {size}")));
    }
    let (mut view, mut shape) = (View::of(input), input.to_vec());
    view.offset = sizes[..index].iter().sum::<usize>() as i64 * view.strides[a];
    shape[a] = sizes[index];
    Ok((view, shape))
}

/// The sum of these, `None` when it does not fit.
fn count_sum(sizes: &[usize]) -> Option<usize> {
    sizes.iter().try_fold(0usize, |n, s| n.checked_add(*s))
}
```

Expand: `broadcast(node, input, &target)?` and `View::broadcast(input, &shape)`, with a target dimension that is not positive an error. Squeeze and Unsqueeze compute a shape only. `node_outcome` returns `Becomes(Op::View(view), vec![node.inputs[0]], shape)`, or `Becomes(Op::Identity, ..)` when `view.is_whole(&shape, input)`; Reshape and Flatten also return `Becomes(Op::Identity, vec![node.inputs[0]], shape)`, which replaces the `inputs.truncate(1)` in `infer`.

A tensor with no elements stays on the CPU: in `infer`, a node that stays and whose shape contains 0 is `unsupported(node, "an output with no elements")`.

- [ ] **Step 5: The walk without quadratic removal.** `infer` takes the nodes out and keeps the ones that stay:

```rust
    let mut kept = Vec::with_capacity(graph.nodes.len());
    for mut node in std::mem::take(&mut graph.nodes) {
        let output = node.outputs[0];
        let shape = match node_outcome(graph, &node)? {
            Outcome::Constant(shape, data) => {
                graph.values[output].data = Some(data);
                graph.values[output].shape = Some(shape);
                continue;
            }
            Outcome::Becomes(op, inputs, shape) => {
                (node.op, node.inputs) = (op, inputs);
                shape
            }
            Outcome::Shape(shape) => shape,
        };
        product(&node, &shape)?;
        reads_floats(graph, &node)?;
        // here: the check for no elements
        graph.values[output].shape = Some(shape);
        kept.push(node);
    }
    graph.nodes = kept;
```

`passes::prepare` shares storage for `Op::Identity` only. `emit` skips `Op::Identity`, sends `Op::View` to the kernel below, and lists the operators the shape pass resolves among the "left over after the passes".

- [ ] **Step 6: The kernel** in `map.rs`:

```rust
pub(crate) fn view(graph: &Graph, node: &Node) -> Kernel {
    let Op::View(view) = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.outputs[0]);
    map(Map {
        label: format!("Copy ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], view.clone())],
        functions: "",
        expression: "a",
        act: &[],
        write: (node.outputs[0], View::of(shape)),
    })
}
```

Kernel test: a Slice with step -2 validates and its source contains `4294967294u` (the stride) and the right offset.

- [ ] **Step 7: Device tests**: `transpose_slice_split_expand` on `[2, 3, 4, 5]` against indices computed in the test: a Transpose by `[2, 0, 3, 1]`; a Slice with steps `[-1, 2]` on axes `[1, 3]`; a Split into `[1, 2]` on axis 1 whose *second* output is read; an Expand of `[3, 1]` to `[2, 3, 4]`; and `concat_on_the_last_axis` of `[2, 3, 1]`, `[2, 3, 4]` and `[2, 3, 2]`.

- [ ] **Step 8: Update** `unsqueeze_only_makes_a_list_of_a_scalar`: Unsqueeze now takes every rank; axes out of range and repeated stay errors. `the_reshape_of_mobilenet_folds` expects `Op::Identity`.

- [ ] **Step 9: Run** the unit tests and WARP. **Step 10: Commit** — `git commit -m "onnx: Transpose, Slice, Split, Expand, Squeeze and Concat on any axis"`

---

### Task 4: Constants computed when the model is built

**Files:** create `src/onnx/passes/fold.rs`; modify `src/onnx/graph.rs`, `src/onnx/passes/{mod,shapes}.rs`, `src/onnx/testing.rs`

**Interfaces:**
- Consumes: `Op` after resolving, `View`.
- Produces: `fold::evaluate(node: &Node, shape: &[usize], inputs: &[(&[usize], &Data)]) -> Option<Result<Data>>` (`None`: not an operator we compute here); `fold::gather`, `fold::range`, `fold::cast`. New ops: `Op::Cast { to: i32 }`, `Op::Range`, `Op::ConstantOfShape { value: Data }`. `Attr::Tensor(&str, &[i64], i64, &[u8])` in `testing.rs`.

YOLO11 builds its anchor grid this way: Shape → Gather → Cast → Range → Add 0.5 → Reshape → Expand → Unsqueeze → Concat → Transpose, up to 16800 floats a node.

- [ ] **Step 1: Failing tests** in `fold.rs`: helpers build a model with `x: [1, 4, 3, 5]` and a folded value used as the second operand of an Add, then read `graph.values[..].data`:
  - `an_anchor_grid`: the chain above for a 3x5 image gives `[[0.5, 1.5, 2.5, 3.5, 4.5, 0.5, ..], [0.5, 0.5, 0.5, 0.5, 0.5, 1.5, ..]]` (write out all 30 numbers), and the graph keeps one node.
  - `integers_divide_towards_zero`: `-7 / 2` is `-3`; a division by 0 and `i64::MAX + 1` are `Error::Value` naming the node.
  - `ranges`: `(0, 5, 2)` is `0, 2, 4`; `(5, 0, -2)` is `5, 3, 1`; `(0, 5, -1)` is empty; `(0.0, 1.0, 0.25)` has 4 values; a delta of 0 is an error.
  - `casts`: `1.9` to int64 is 1, `-1.9` is -1; 3 to float is 3.0; a target of float16 is unsupported by name; a Cast to float of a value that is not a constant becomes `Op::Identity`, to int64 it is unsupported.
  - `gather_on_an_inner_axis`: `[[1, 2, 3], [4, 5, 6]]` with indices `[[2, 0]]` on axis 1 has shape `[2, 1, 2]` and `3, 1, 6, 4`; a scalar index drops the axis.
  - `a_constant_convolution_is_unsupported`: Conv, MatMul, Softmax, Resize of a constant name the constant.
  - `folded_values_are_bounded`: 21 doublings of a one-value Concat pass (4194302 values in all), 22 do not (replaces `folded_lists_are_bounded`); a ConstantOfShape of `[1 << 40]` fails without allocating.

- [ ] **Step 2: Run** — does not compile.

- [ ] **Step 3: `fold.rs`**

```rust
//! Nodes whose inputs are all constants, computed on the CPU: shape arithmetic, and the grids
//! detectors add to their outputs.

use crate::onnx::graph::{Activation, Arithmetic, Data, Node, Op, Unary};
use crate::onnx::proto;
use crate::onnx::view::View;
use crate::{Error, Result};

fn invalid(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Value(format!("ONNX node {:?}: {what}", node.name))
}

fn unsupported(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("ONNX node {:?}: {what}", node.name))
}

/// The indices `view` gives, over the coordinates of `shape` in order.
fn indices(shape: &[usize], view: &View) -> Vec<usize> {
    let count = shape.iter().product();
    let mut out = Vec::with_capacity(count);
    let mut at = vec![0usize; shape.len()];
    let mut index = view.offset;
    for _ in 0..count {
        out.push(index as usize);
        for axis in (0..shape.len()).rev() {
            at[axis] += 1;
            index += view.strides[axis];
            if at[axis] < shape[axis] {
                break;
            }
            index -= view.strides[axis] * shape[axis] as i64;
            at[axis] = 0;
        }
    }
    out
}

fn pick(data: &Data, at: &[usize]) -> Data {
    match data {
        Data::F32(d) => Data::F32(at.iter().map(|i| d[*i]).collect()),
        Data::I64(d) => Data::I64(at.iter().map(|i| d[*i]).collect()),
        Data::Bool(d) => Data::Bool(at.iter().map(|i| d[*i]).collect()),
    }
}

fn step(v: f32, step: &Unary) -> f32 {
    let hard = |alpha: f32, beta: f32| (alpha * v + beta).clamp(0.0, 1.0);
    let sigmoid = 1.0 / (1.0 + (-v).exp());
    match *step {
        Unary::Clamp(Activation { min, max }) => {
            let v = min.map_or(v, |min| v.max(min));
            max.map_or(v, |max| v.min(max))
        }
        Unary::Sigmoid => sigmoid,
        Unary::TimesSigmoid => v * sigmoid,
        Unary::HardSigmoid { alpha, beta } => hard(alpha, beta),
        Unary::TimesHardSigmoid { alpha, beta } => v * hard(alpha, beta),
        Unary::LeakyRelu { alpha } => if v < 0.0 { alpha * v } else { v },
        Unary::Tanh => v.tanh(),
        Unary::Sqrt => v.sqrt(),
        Unary::Square => v * v,
        Unary::Exp => v.exp(),
        Unary::Scalar { op, value, reversed: false } => float(op, v, value),
        Unary::Scalar { op, value, reversed: true } => float(op, value, v),
    }
}

fn float(op: Arithmetic, a: f32, b: f32) -> f32 {
    match op {
        Arithmetic::Add => a + b,
        Arithmetic::Sub => a - b,
        Arithmetic::Mul => a * b,
        Arithmetic::Div => a / b,
        Arithmetic::Pow => a.powf(b),
    }
}

fn integer(node: &Node, op: Arithmetic, a: i64, b: i64) -> Result<i64> {
    let result = match op {
        Arithmetic::Add => a.checked_add(b),
        Arithmetic::Sub => a.checked_sub(b),
        Arithmetic::Mul => a.checked_mul(b),
        Arithmetic::Div => a.checked_div(b),
        Arithmetic::Pow => u32::try_from(b).ok().and_then(|b| a.checked_pow(b)),
    };
    result.ok_or_else(|| invalid(node, format!("{op:?} of the integers {a} and {b}")))
}

/// The data of a node after the shape pass resolved it. `shape` is its output's, whose size the
/// caller has bounded. `None` for an operator that is not computed here.
pub(crate) fn evaluate(
    node: &Node,
    shape: &[usize],
    inputs: &[(&[usize], &Data)],
) -> Option<Result<Data>> {
    let mixed = || unsupported(node, "constants of these types");
    Some(match &node.op {
        Op::Identity => Ok(inputs[0].1.clone()),
        Op::View(view) => Ok(pick(inputs[0].1, &indices(shape, view))),
        Op::Unary(steps) => match inputs[0].1 {
            Data::F32(data) => Ok(Data::F32(
                data.iter().map(|v| steps.iter().fold(*v, step)).collect(),
            )),
            _ => Err(mixed()),
        },
        Op::Binary { op, .. } => {
            let at = |index: usize| indices(shape, &View::broadcast(inputs[index].0, shape));
            match (pick(inputs[0].1, &at(0)), pick(inputs[1].1, &at(1))) {
                (Data::F32(a), Data::F32(b)) => Ok(Data::F32(
                    a.iter().zip(&b).map(|(a, b)| float(*op, *a, *b)).collect(),
                )),
                (Data::I64(a), Data::I64(b)) => a
                    .iter()
                    .zip(&b)
                    .map(|(a, b)| integer(node, *op, *a, *b))
                    .collect::<Result<_>>()
                    .map(Data::I64),
                _ => Err(mixed()),
            }
        }
        Op::Concat { axis } => joined(shape, *axis, inputs).ok_or_else(mixed),
        _ => return None,
    })
}

/// `None` when the parts are of different types.
fn joined(shape: &[usize], axis: i64, inputs: &[(&[usize], &Data)]) -> Option<Data> {
    let axis = if axis < 0 { axis + shape.len() as i64 } else { axis } as usize;
    // Every part gives a run of values for each position before the axis.
    let runs: usize = shape[..axis].iter().product();
    macro_rules! join {
        ($kind:ident) => {{
            let mut parts = Vec::new();
            for (shape, data) in inputs {
                let Data::$kind(data) = data else { return None };
                parts.push((shape[axis..].iter().product::<usize>(), data));
            }
            let mut out = Vec::with_capacity(shape.iter().product());
            for run in 0..runs {
                for (length, data) in &parts {
                    out.extend_from_slice(&data[run * length..(run + 1) * length]);
                }
            }
            Some(Data::$kind(out))
        }};
    }
    match inputs[0].1 {
        Data::F32(_) => join!(F32),
        Data::I64(_) => join!(I64),
        Data::Bool(_) => join!(Bool),
    }
}

/// `at` are indices of `axis`, already within it, in the order of their own tensor.
pub(crate) fn gather(shape: &[usize], data: &Data, axis: usize, at: &[usize]) -> Data {
    let outer: usize = shape[..axis].iter().product();
    let inner: usize = shape[axis + 1..].iter().product();
    let mut picked = Vec::with_capacity(outer * at.len() * inner);
    for before in 0..outer {
        for index in at {
            let first = (before * shape[axis] + index) * inner;
            picked.extend(first..first + inner);
        }
    }
    pick(data, &picked)
}

/// How many values a Range has; `None` for a delta of 0 or numbers that are not finite.
pub(crate) fn range_length(start: &Data, limit: &Data, delta: &Data) -> Option<usize> {
    let length = match (start, limit, delta) {
        (Data::I64(s), Data::I64(l), Data::I64(d)) => {
            let (s, l, d) = (i128::from(*s.first()?), i128::from(*l.first()?), i128::from(*d.first()?));
            if d == 0 {
                return None;
            }
            // Rounded up, for either sign.
            let span = (l - s) * d.signum();
            usize::try_from((span.max(0) + d.abs() - 1) / d.abs()).ok()?
        }
        (Data::F32(s), Data::F32(l), Data::F32(d)) => {
            let (s, l, d) = (f64::from(*s.first()?), f64::from(*l.first()?), f64::from(*d.first()?));
            let length = ((l - s) / d).ceil();
            if !length.is_finite() {
                return None;
            }
            length.max(0.0) as usize
        }
        _ => return None,
    };
    Some(length)
}

pub(crate) fn range(start: &Data, delta: &Data, length: usize) -> Data {
    match (start, delta) {
        (Data::I64(s), Data::I64(d)) => {
            Data::I64((0..length as i64).map(|i| s[0] + i * d[0]).collect())
        }
        (Data::F32(s), Data::F32(d)) => {
            Data::F32((0..length).map(|i| s[0] + i as f32 * d[0]).collect())
        }
        _ => unreachable!("range_length checked the types"),
    }
}

/// `None` for a type constants are not kept in.
pub(crate) fn cast(data: &Data, to: i32) -> Option<Data> {
    let numbers: Data = match data {
        Data::Bool(d) => Data::I64(d.iter().map(|v| i64::from(*v)).collect()),
        other => other.clone(),
    };
    match (numbers, to) {
        (Data::I64(d), proto::FLOAT) => Some(Data::F32(d.iter().map(|v| *v as f32).collect())),
        (data @ Data::F32(_), proto::FLOAT) => Some(data),
        (Data::F32(d), proto::INT64) => Some(Data::I64(d.iter().map(|v| *v as i64).collect())),
        (Data::F32(d), proto::INT32) => {
            Some(Data::I64(d.iter().map(|v| i64::from(*v as i32)).collect()))
        }
        (data @ Data::I64(_), proto::INT64) => Some(data),
        (Data::I64(d), proto::INT32) => Some(Data::I64(d.iter().map(|v| i64::from(*v as i32)).collect())),
        (Data::F32(d), proto::BOOL) => Some(Data::Bool(d.iter().map(|v| *v != 0.0).collect())),
        (Data::I64(d), proto::BOOL) => Some(Data::Bool(d.iter().map(|v| *v != 0).collect())),
        _ => None,
    }
}
```

`Range` in integers cannot overflow in `range`: `range_length` bounds the values by `limit`.

- [ ] **Step 4: Call it.** In `graph.rs`: add `Cast` (attribute `to`, required; as `i32`), `Range`, `ConstantOfShape` (attribute tensor `value`, one element, default `F32([0.0])`) to `SUPPORTED` and lower them; factor the tensor-to-`Data` part of `Values::constant` out so that `value` can use it. In `shapes.rs`:

```rust
/// The most values folding may produce for one model. Detectors need some hundred thousand;
/// without a limit, a node that joins a list to itself doubles it, and a small file fills the
/// memory.
const MOST_FOLDED: usize = 1 << 22;
```

`infer` keeps `folded: usize`. A closure `room(node, count)` (checked before anything is allocated, `count` from `count(&shape)`) errors with `"more than {MOST_FOLDED} values computed on the CPU"` when `folded + count` passes the limit; `node_outcome` receives the room left, for Gather, Range, ConstantOfShape and Shape. After an outcome of `Shape` or `Becomes`, when every input of the (new) node has data, `fold::evaluate` is tried; a `Some` makes the output a constant and drops the node. `with_scalar` (Task 2) runs after that, so that integers reach `integer`. Remove `LONGEST_LIST` and the special cases it served (integers in Concat, Unsqueeze of a scalar).

Gather: `data` and `indices` must both be constants (`"Gather of a tensor the model computes"` otherwise); each index resolved with `from_end`; output shape is `data[..axis] + indices.shape + data[axis + 1..]`.

- [ ] **Step 5: Run** the unit tests: all pass, those of step 1's MobileNetV2 reshape too. **Step 6: WARP** `--test onnx`. **Step 7: Commit** — `git commit -m "onnx: compute what depends on no input when the model is built"`

---

### Task 5: SiLU, and fusing in one pass over the nodes

**Files:** `src/onnx/passes/fuse.rs`; tests there and in `tests/onnx.rs`

**Interfaces:**
- Consumes: `Unary::TimesSigmoid`, `Unary::TimesHardSigmoid`.
- Produces: `fuse(graph: &mut Graph) -> Result<()>` (same signature).

- [ ] **Step 1: Failing tests**

```rust
    #[test]
    fn a_silu_joins_its_conv() {
        for inputs in [["c", "s"], ["s", "c"]] {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
            b.floats("w", &[1, 1, 1, 1], &[1.0]);
            b.node("Conv", &["x", "w"], &["c"], &[]);
            b.node("Sigmoid", &["c"], &["s"], &[]);
            b.node("Mul", &inputs, &["y"], &[]);
            let (graph, _) = prepared(&b).unwrap();
            let [node] = &graph.nodes[..] else { panic!() };
            let Op::Conv { act, .. } = &node.op else { panic!() };
            assert_eq!(act[..], [Unary::TimesSigmoid]);
            assert_eq!(graph.values[node.outputs[0]].name, "y");
        }
    }

    #[test]
    fn a_sigmoid_read_elsewhere_is_kept() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]).output("s", &[1, 4]);
        b.node("Sigmoid", &["x"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        assert_eq!(prepared(&b).unwrap().0.nodes.len(), 2);
        // The sigmoid of something else is no SiLU.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).input("z", &[1, 4]).output("y", &[1, 4]);
        b.node("Sigmoid", &["z"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        assert_eq!(prepared(&b).unwrap().0.nodes.len(), 2);
    }

    #[test]
    fn a_hard_swish_written_out() {
        // As exporters before opset 14 write it.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("HardSigmoid", &["x"], &["s"], &[Attr::Float("alpha", 0.25)]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        let step = Unary::TimesHardSigmoid { alpha: 0.25, beta: 0.5 };
        assert!(matches!(&node.op, Op::Unary(steps) if steps[..] == [step]));
    }
```

- [ ] **Step 2: Run** — the three fail. **Step 3: Rewrite `fuse`**

```rust
/// What the walk below knows of every value: how many read it (graph outputs count), and the
/// node writing it.
struct Links {
    uses: Vec<usize>,
    writer: Vec<Option<usize>>,
}

/// `x * Sigmoid(x)` as one step on x. The nodes before this one are in `kept`; the Sigmoid
/// leaves it when nothing else reads it.
fn gate(node: &mut Node, kept: &mut [Option<Node>], links: &mut Links) {
    let Op::Binary { op: Arithmetic::Mul, act } = &node.op else {
        return;
    };
    let [a, b] = node.inputs[..] else { return };
    for (x, gate) in [(a, b), (b, a)] {
        let Some(writer) = links.writer[gate].filter(|_| links.uses[gate] == 1) else {
            continue;
        };
        let Some(Node { op: Op::Unary(steps), inputs, .. }) = &kept[writer] else {
            continue;
        };
        let step = match steps[..] {
            [Unary::Sigmoid] => Unary::TimesSigmoid,
            [Unary::HardSigmoid { alpha, beta }] => Unary::TimesHardSigmoid { alpha, beta },
            _ => continue,
        };
        if inputs[0] != x {
            continue;
        }
        let steps = std::iter::once(step).chain(act.iter().copied()).collect();
        (node.op, node.inputs) = (Op::Unary(steps), vec![x]);
        kept[writer] = None;
        links.uses[x] -= 1;
        return;
    }
}

pub(crate) fn fuse(graph: &mut Graph) -> Result<()> {
    let mut links = Links {
        uses: vec![0; graph.values.len()],
        writer: vec![None; graph.values.len()],
    };
    for id in graph.nodes.iter().flat_map(|n| &n.inputs).chain(&graph.outputs) {
        links.uses[*id] += 1;
    }
    let mut kept: Vec<Option<Node>> = Vec::with_capacity(graph.nodes.len());
    for mut node in std::mem::take(&mut graph.nodes) {
        gate(&mut node, &mut kept, &mut links);
        let (input, output) = (node.inputs[0], node.outputs[0]);
        // Joining removes the value between the two nodes: nothing else may read it.
        let before = links.writer[input].filter(|_| links.uses[input] == 1);
        if let Some(index) = before
            && let Some(source) = kept[index].as_mut()
            && join(source, &node)?
        {
            source.outputs[0] = output;
            links.writer[output] = Some(index);
            continue;
        }
        if matches!(node.op, Op::BatchNormalization { .. }) {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?}: BatchNormalization that does not follow a Conv",
                node.name
            )));
        }
        links.writer[output] = Some(kept.len());
        kept.push(Some(node));
    }
    graph.nodes = kept.into_iter().flatten().collect();
    Ok(())
}

/// Makes `source` compute what `node` does with its output, if it can.
fn join(source: &mut Node, node: &Node) -> Result<bool> {
    match (&node.op, &mut source.op) {
        (Op::Unary(steps), Op::Conv { act, .. } | Op::Binary { act, .. } | Op::Unary(act)) => {
            act.extend(steps);
            Ok(true)
        }
        (Op::BatchNormalization { .. }, Op::Conv { act, .. }) if act.is_empty() => {
            normalize(source, node)
        }
        _ => Ok(false),
    }
}
```

`normalize(source: &mut Node, node: &Node) -> Result<bool>` is the existing length check and weight folding, moved unchanged; it returns `Ok(true)`. The error for wrong lengths must still come before any weight changes (its test stays).

- [ ] **Step 4: Run** the unit tests (all pass). **Step 5: Device test** `silu_after_a_conv`: a 3x3 Conv with 6 channels, Sigmoid, Mul, against `reference_conv` then `v / (1 + exp(-v))`; assert `session.kernel_labels().len() == 1`. **Step 6: WARP. Step 7: Commit** — `git commit -m "onnx: SiLU and HardSwish join the kernel before them"`

---

### Task 6: ConvTranspose

**Files:** `src/onnx/graph.rs`, `src/onnx/passes/shapes.rs`, `src/onnx/kernels/{mod,conv}.rs`, `tests/onnx.rs`

**Interfaces:** `Op::Conv` gains `transposed: bool` and `output_padding: [usize; 2]`. Weights are `[out_channels][in / group][kh][kw]` for both kinds, so BatchNormalization, activations and the four-channel packing need no change.

- [ ] **Step 1: Failing tests.** Unit, in `graph.rs`: `transposed_weights_are_kept_by_output`: weights of shape `[4, 3, 1, 1]` with group 2 (values 0..12) lower to `out_channels` 6 and `[0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]`; `output_shape` and `auto_pad` are unsupported by name; an `output_padding` not below its stride or dilation is an `Error::Value`. In `shapes.rs`: input 3, kernel 3, stride 2, pad 1, output padding 1 gives 6; pads larger than the output are an error. Device, in `tests/onnx.rs`:

```rust
/// The definition: every input value adds the kernel, scaled, to the output.
fn reference_transposed(
    x: &[f32],
    [c, h, w]: [usize; 3],
    weights: &[f32],
    out_channels: usize,
    window: Window,
    group: usize,
    [oh, ow]: [usize; 2],
) -> Vec<f32> {
    let Window { kernel: [kh, kw], strides: [sh, sw], dilations: [dh, dw], pads: [top, left, ..] } = window;
    let (per_group, out_per_group) = (c / group, out_channels / group);
    let mut y = vec![0.0; out_channels * oh * ow];
    for ic in 0..c {
        for oc in 0..out_per_group {
            for (iy, ix, ky, kx) in (0..h * w * kh * kw)
                .map(|i| (i / (w * kh * kw), i / (kh * kw) % w, i / kw % kh, i % kw))
            {
                let (oy, ox) = ((iy * sh + ky * dh).wrapping_sub(top), (ix * sw + kx * dw).wrapping_sub(left));
                if oy < oh && ox < ow {
                    let channel = ic / per_group * out_per_group + oc;
                    y[(channel * oh + oy) * ow + ox] += x[(ic * h + iy) * w + ix]
                        * weights[((ic * out_per_group + oc) * kh + ky) * kw + kx];
                }
            }
        }
    }
    y
}
```

with `transposed_convolutions` over three cases, each with different numbers on each axis: YOLO's (2x2, stride 2, 8 → 6 channels); kernel `[3, 4]`, strides `[2, 3]`, dilations `[2, 1]`, pads `[1, 0, 2, 1]`, output padding `[1, 2]`; and group 2 with 4 → 6 channels. Input 9x11.

- [ ] **Step 2: Run** — fail. **Step 3: Lower**

```rust
            "ConvTranspose" => {
                if attrs.ints("output_shape")?.is_some() {
                    return Err(Error::Unsupported(format!(
                        "ONNX node {:?}: ConvTranspose with output_shape",
                        node.name
                    )));
                }
                let weights_id = *all.get(1).ok_or_else(|| invalid(node, "no weights"))?;
                let given = values.floats(weights_id, node, "weights")?;
                let shape = values.weight_shape(weights_id, node)?;
                let [in_channels, per_group_out, kh, kw] = shape[..] else {
                    return Err(invalid(node, format!("only 2D convolutions, weights are {shape:?}")));
                };
                let group = positive(node, attrs.int("group", 1)?, "group")?;
                if in_channels % group != 0 {
                    return Err(invalid(node, format!("{in_channels} input channels in {group} groups")));
                }
                let out_channels = per_group_out
                    .checked_mul(group)
                    .ok_or_else(|| invalid(node, "too many channels"))?;
                let (per_group_in, taps) = (in_channels / group, kh * kw);
                // From [in][out / group] to [out][in / group], as a Conv has them.
                let mut weights = Vec::with_capacity(given.len());
                for out in 0..out_channels {
                    for tap in 0..per_group_in {
                        let row = out / per_group_out * per_group_in + tap;
                        let first = (row * per_group_out + out % per_group_out) * taps;
                        weights.extend_from_slice(&given[first..first + taps]);
                    }
                }
                // then kernel_shape, bias, strides, dilations and pads as for Conv
```

The checks of `kernel_shape` and of the bias move from the Conv arm to two closures both use. `output_padding`: `attrs.ints`, two non-negative numbers, each below `max(stride, dilation)` of its axis.

- [ ] **Step 4: Shape.** For `transposed`, the channel check is the same (`count(&[out_channels, c / group, kh, kw]) == weights.len()`), and the size of an axis is computed with checked arithmetic: `stride * (input - 1) + output_padding + dilation * (kernel - 1) + 1 - pads`; not positive is an error. In `kernels::fits`, "reach" starts from the *output's* size when transposed.

- [ ] **Step 5: Kernel.** `conv.rs` builds the two lines that find the input position, and both of its shaders use them in place of the present ones (`{row}` where `let iy = ..` and its test are, `{column}` for `ix`):

```rust
    // Which input value a tap of the kernel meets. Transposed, an output position meets one only
    // where the input, spread by the stride, has a value.
    let tap = |out: &str, i: &str, k: &str, [stride, dilation, pad, size]: [&str; 4]| {
        if *transposed {
            format!(
                "let t{i} = i32({out}) + {pad} - {k} * {dilation};
                if (t{i} < 0 || t{i} % {stride} != 0) {{ continue; }}
                let {i} = t{i} / {stride};
                if ({i} >= {size}) {{ continue; }}"
            )
        } else {
            format!(
                "let {i} = i32({out}) * {stride} - {pad} + {k} * {dilation};
                if ({i} < 0 || {i} >= {size}) {{ continue; }}"
            )
        }
    };
    let row = tap("id.y", "iy", "ky", ["SH", "DH", "PT", "IH"]);
    let column = tap("id.x", "ix", "kx", ["SW", "DW", "PL", "IW"]);
```

Keep `y0` and `x0` outside the loops for a plain Conv if the benchmark of Task 9 shows any difference (the compilers should hoist them). The label says `ConvTranspose`.

- [ ] **Step 6: Run** the unit tests and WARP. **Step 7: Commit** — `git commit -m "onnx: ConvTranspose"`

---

### Task 7: MatMul, Softmax on any axis, ReduceMean, Gemm of a batch

**Files:** `src/onnx/graph.rs`, `src/onnx/passes/shapes.rs`, `src/onnx/kernels/{mod,matrix}.rs`, create `src/onnx/kernels/reduce.rs`, `tests/onnx.rs`

**Interfaces:** `Op::MatMul`; `Op::Softmax { axis: i64, to_end: bool }`; `Op::ReduceMean { axes: Option<Vec<i64>>, keep: bool, noop: bool }`, which the shape pass turns into `Op::Mean { axes: Vec<usize> }` (or `Identity` for no axes). `map::{coordinates, address, groups, ROW}` are used by the new kernels.

- [ ] **Step 1: Failing tests.** Shapes: MatMul `[1, 2, 4, 3] x [1, 2, 3, 5]` is `[1, 2, 4, 5]`; `[3, 1, 3, 4] x [1, 2, 4, 2]` is `[3, 2, 3, 2]`; `[4] x [2, 4, 1]` is `[2, 1]`; `[1, 2, 4, 3] x [3]` is `[1, 2, 4]`; `[3] x [3]` is `[]`; widths that differ are an error. ReduceMean: axes from the attribute (opset 13) and from the input (18), negative, repeated (error), `keepdims` 0, an empty list with and without `noop_with_empty_axes`. Softmax: opset 13 on `[1, 16, 4, 9]` axis 1 has lines of 16 a stride of 36 apart; opset 11 on axis 1 has one line of 576. Gemm: `[3, 5]` by 4 rows is `[3, 4]`; a bias of shape `[1, 4]`, `[4]`, `[1]`, `[]` is accepted, `[3, 1]`, `[4, 1]` and `[3, 4]` are unsupported by name (step 1 took `[N, 1]` for `[1, N]`). Kernels: all validate.

- [ ] **Step 2: Run** — fail. **Step 3: Lower and infer.** Softmax: `to_end: opset < 13`: before 13 the dimensions from the axis on are one. Remove its `[1, C]` limit. Gemm keeps constant weights but takes a batch `[N, K]`; its bias is checked by shape:

```rust
                        let shape = values.values[id].shape.as_deref().unwrap_or_default();
                        let given = values.floats(id, node, "a bias")?;
                        match (shape, &given[..]) {
                            ([] | [1] | [1, 1], [single]) => vec![single * beta; rows],
                            ([n] | [1, n], given) if *n == rows => given.iter().map(|v| v * beta).collect(),
                            _ => return Err(/* Unsupported: Gemm with a bias of {shape:?} for {rows} rows */),
                        }
```

- [ ] **Step 4: `matrix.rs`.** Gemm: `id.y` is the row of the batch, `groups: [rows.div_ceil(64), batch, 1]`, reads `x[id.y * COLUMNS + i]`, writes `y[id.y * ROWS + id.x]`. MatMul:

```rust
/// One output value per thread: a row of `a` by a column of `b`, for every matrix of the batch.
pub(crate) fn matmul(graph: &Graph, node: &Node) -> Kernel {
    let (a, b) = (graph.shape(node.inputs[0]), graph.shape(node.inputs[1]));
    // A vector is a row on the left and a column on the right; the output has no such dimension.
    let a = if let [k] = *a { vec![1, k] } else { a.to_vec() };
    let b = if let [k] = *b { vec![k, 1] } else { b.to_vec() };
    let (batch_a, [m, k]) = a.split_last_chunk::<2>().unwrap();
    let (batch_b, [_, n]) = b.split_last_chunk::<2>().unwrap();
    // The output's shape without the dimensions of vectors: the shape pass checked the batches.
    let rank = batch_a.len().max(batch_b.len());
    let size = |batch: &[usize], axis: usize| {
        (axis + batch.len()).checked_sub(rank).map_or(1, |axis| batch[axis])
    };
    let mut dims: Vec<usize> = (0..rank)
        .map(|axis| size(batch_a, axis).max(size(batch_b, axis)))
        .collect();
    let view = |batch: &[usize], matrix: usize, last: [i64; 2]| {
        let mut view = View::broadcast(batch, &dims);
        view.strides.iter_mut().for_each(|s| *s *= matrix as i64);
        view.strides.extend(last);
        view
    };
    let mut views = [
        view(batch_a, m * k, [*k as i64, 0]),
        view(batch_b, k * n, [0, 1]),
    ];
    dims.extend([*m, *n]);
    let count: usize = dims.iter().product();
    let dims = collapse(&dims, &mut views);
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= COUNT) {{ return; }}
{coordinates}    let row = {row};
    let column = {column};
    var acc = 0.0;
    for (var k = 0u; k < K; k++) {{ acc += a[row + k] * b[column + k * N]; }}
    y[i] = acc;
}}
",
        header = constants(&[("COUNT", count), ("ROW", ROW), ("K", *k), ("N", *n)], &[]),
        decl = storage(&["a: array<f32>", "b: array<f32>"], "y"),
        coordinates = coordinates(&dims),
        row = address(&views[0]),
        column = address(&views[1]),
    );
    Kernel {
        label: format!("MatMul {m}x{k}x{n} ({})", node.name),
        source,
        reads: node.inputs.iter().map(|id| Operand::Value(*id)).collect(),
        write: node.outputs[0],
        groups: groups(count),
    }
}
```

`reads_floats` accepts constants for MatMul.

- [ ] **Step 5: `reduce.rs`**

```rust
//! Kernels that read a line or a block of the input for what they write: Softmax, ReduceMean.

/// One thread per line. It writes the whole line, so nothing is read twice: with one thread per
/// value, as many times as the line is long.
pub(crate) fn softmax(graph: &Graph, node: &Node) -> Kernel {
    let Op::Softmax { axis, to_end } = node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.inputs[0]);
    let axis = if axis < 0 { axis + shape.len() as i64 } else { axis } as usize;
    let count: usize = shape.iter().product();
    let line: usize = if to_end { shape[axis..].iter().product() } else { shape[axis] };
    // Neighbours in a line are `stride` apart; lines start at every value before that.
    let stride: usize = if to_end { 1 } else { shape[axis + 1..].iter().product() };
    let lines = count / line;
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= LINES) {{ return; }}
    let first = (i / STRIDE) * STRIDE * C + i % STRIDE;
    var top = x[first];
    for (var k = 1u; k < C; k++) {{ top = max(top, x[first + k * STRIDE]); }}
    var sum = 0.0;
    for (var k = 0u; k < C; k++) {{ sum += exp(x[first + k * STRIDE] - top); }}
    for (var k = 0u; k < C; k++) {{
        y[first + k * STRIDE] = exp(x[first + k * STRIDE] - top) / sum;
    }}
}}
",
        header = constants(&[("LINES", lines), ("ROW", ROW), ("C", line), ("STRIDE", stride)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
    );
    Kernel {
        label: format!("Softmax of {line} ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: groups(lines),
    }
}

pub(crate) fn mean(graph: &Graph, node: &Node) -> Kernel {
    let Op::Mean { axes } = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.inputs[0]);
    let own = View::of(shape);
    let choose = |reduced: bool| {
        let chosen: Vec<usize> = (0..shape.len()).filter(|a| axes.contains(a) == reduced).collect();
        let dims: Vec<usize> = chosen.iter().map(|a| shape[*a]).collect();
        let mut views = [View { offset: 0, strides: chosen.iter().map(|a| own.strides[*a]).collect() }];
        let dims = collapse(&dims, &mut views);
        (dims, views[0].clone())
    };
    let ((kept, start), (reduced, walk)) = (choose(false), choose(true));
    let count: usize = kept.iter().product();
    let each: usize = reduced.iter().product();
    // One loop per dimension left of those reduced.
    let (mut open, mut at) = (String::new(), "first".to_string());
    for (axis, (size, stride)) in reduced.iter().zip(&walk.strides).enumerate() {
        open += &format!("    for (var k{axis} = 0u; k{axis} < {size}u; k{axis}++) {{\n");
        at += &format!(" + k{axis} * {stride}u");
    }
    let close = "    }\n".repeat(reduced.len());
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= COUNT) {{ return; }}
{coordinates}    let first = {first};
    var acc = 0.0;
{open}    acc += x[{at}];
{close}    y[i] = acc / f32(EACH);
}}
",
        header = constants(&[("COUNT", count), ("ROW", ROW), ("EACH", each)], &[]),
        decl = storage(&["x: array<f32>"], "y"),
        coordinates = coordinates(&kept),
        first = address(&start),
    );
    Kernel {
        label: format!("ReduceMean of {each} ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0])],
        write: node.outputs[0],
        groups: groups(count),
    }
}
```

- [ ] **Step 6: Device tests** (expected values computed in the test by plain loops): `matmul_of_a_batch` (`[2, 1, 3, 4] x [2, 4, 5]`, broadcasting the left one's 1), `matmul_by_a_constant`, `softmax_on_an_inner_axis` (`[1, 16, 4, 70]` on axis 1, so that more than one group runs; values from -300 to 300 stay finite), `softmax_before_opset_13`, `mean_over_two_separate_axes` (`[2, 3, 4, 5]` on axes 1 and 3), `gemm_of_a_batch`.

- [ ] **Step 7: Run** the unit tests and WARP. **Step 8: Commit** — `git commit -m "onnx: MatMul, Softmax on any axis, ReduceMean, Gemm of a batch"`

---

### Task 8: Resize

**Files:** create `src/onnx/passes/resize.rs`, `src/onnx/kernels/resize.rs`; modify `src/onnx/graph.rs`, `src/onnx/passes/{mod,shapes}.rs`, `src/onnx/kernels/mod.rs`, `tests/onnx.rs`

**Interfaces:**

```rust
// graph.rs
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Coordinates { HalfPixel, HalfPixelSymmetric, PytorchHalfPixel, AlignCorners, Asymmetric }
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Interpolation { Linear, Floor, Ceil, RoundPreferFloor, RoundPreferCeil }
/// For every position of the output on one axis: the two input positions it lies between and
/// how far it is towards the second. Nearest has the same one twice.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Taps { pub low: Vec<usize>, pub high: Vec<usize>, pub weight: Vec<f32> }
Op::Resize { interpolation: Interpolation, coordinates: Coordinates, axes: Option<Vec<i64>> }
Op::Sample { rows: Taps, columns: Taps, linear: bool }   // after the shape pass
// passes/resize.rs
pub(crate) fn taps(input: usize, output: usize, scale: f32, i: Interpolation, c: Coordinates) -> Taps;
```

The tables hold every coordinate rule, computed once on the CPU in f32 as onnxruntime does, so the kernel is the same for all of them and no GPU rounds a coordinate its own way.

- [ ] **Step 1: Failing tests** of `taps`: scale 2 asymmetric floor from 2 is `0, 0, 1, 1`; 2 → 4 linear half_pixel is weights `0, 0.25, 0.75, 0` on `(0,1), (0,1), (0,1), (1,1)`; align_corners 4 → 8 linear ends exactly on 3; nearest `round_prefer_floor` of 2.5 is 2 and `round_prefer_ceil` is 3; every index stays below the input's size for scales 0.3, 0.6, 1.0, 1.7, 3.0 and every rule. Shapes: scales `[1, 1, 2, 2]`, an empty roi and an omitted one; `sizes`; `axes` `[3, 2]`; a scale on the channels, a rank other than 4, both scales and sizes, neither, a scale of 0, NaN or infinity are errors. Lowering: cubic, `antialias` 1, `tf_crop_and_resize`, `exclude_outside` 1, `keep_aspect_ratio_policy` other than stretch and opset 10 are unsupported by name.

- [ ] **Step 2: Run** — fail. **Step 3: `passes/resize.rs`**

```rust
//! Resize as lookup tables: where each row and column of the output reads the input.

use crate::onnx::graph::{Coordinates, Interpolation, Taps};

/// `scale` is the one the file gives, or `output / input` where it gives sizes. `input` and
/// `output` are at least 1 and below 2^24, so an f32 holds every position.
pub(crate) fn taps(
    input: usize,
    output: usize,
    scale: f32,
    interpolation: Interpolation,
    coordinates: Coordinates,
) -> Taps {
    let last = (input - 1) as f32;
    let mut taps = Taps { low: Vec::new(), high: Vec::new(), weight: Vec::new() };
    for position in 0..output {
        let x = position as f32;
        let half_pixel = (x + 0.5) / scale - 0.5;
        let at = match coordinates {
            Coordinates::HalfPixel => half_pixel,
            Coordinates::PytorchHalfPixel if output == 1 => 0.0,
            Coordinates::PytorchHalfPixel => half_pixel,
            Coordinates::HalfPixelSymmetric => {
                let adjustment = output as f32 / (scale * input as f32);
                input as f32 / 2.0 * (1.0 - adjustment) + half_pixel
            }
            Coordinates::AlignCorners if output == 1 => 0.0,
            Coordinates::AlignCorners => x * last / (output - 1) as f32,
            Coordinates::Asymmetric => x / scale,
        };
        let nearest = match interpolation {
            Interpolation::Linear => {
                let at = at.clamp(0.0, last);
                let low = at.floor();
                taps.low.push(low as usize);
                taps.high.push((low as usize + 1).min(input - 1));
                taps.weight.push(at - low);
                continue;
            }
            Interpolation::Floor => at.floor(),
            Interpolation::Ceil => at.ceil(),
            Interpolation::RoundPreferFloor => (at - 0.5).ceil(),
            Interpolation::RoundPreferCeil => (at + 0.5).floor(),
        };
        let index = nearest.clamp(0.0, last) as usize;
        taps.low.push(index);
        taps.high.push(index);
        taps.weight.push(0.0);
    }
    taps
}
```

Shape pass: with scales, a size is `(input as f32 * scale).floor()` and the scale is kept as given; with sizes, `scale = size as f32 / input as f32`. Sizes below 1 or at 2^24 and above are errors. Axes not listed keep scale 1. When both axes keep their size and every table is the identity, the node becomes `Op::Identity`.

- [ ] **Step 4: `kernels/resize.rs`.** One thread per output value, 8x8 groups, `id.z` over `N * C` planes. The tables are one `Operand::Constant` of stride 4: `low, high, weight` of the rows, then of the columns.

```rust
pub(crate) fn sample(graph: &Graph, node: &Node) -> Kernel {
    let Op::Sample { rows, columns, linear } = &node.op else {
        unreachable!()
    };
    let [n, c, ih, iw] = graph.shape(node.inputs[0])[..] else {
        unreachable!("the shape pass checked the rank")
    };
    let (oh, ow) = (rows.low.len(), columns.low.len());
    let value = if *linear {
        "let ky = t[2u * OH + id.y];
    let kx = t[COLUMNS + 2u * OW + id.x];
    let y1 = u32(t[OH + id.y]);
    let x1 = u32(t[COLUMNS + OW + id.x]);
    let top = mix(x[plane + y0 * IW + x0], x[plane + y0 * IW + x1], kx);
    let bottom = mix(x[plane + y1 * IW + x0], x[plane + y1 * IW + x1], kx);
    let v = mix(top, bottom, ky);"
    } else {
        "let v = x[plane + y0 * IW + x0];"
    };
    let source = format!(
        "{header}{decl}
@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x >= OW || id.y >= OH) {{ return; }}
    let plane = id.z * IH * IW;
    let y0 = u32(t[id.y]);
    let x0 = u32(t[COLUMNS + id.x]);
    {value}
    y[(id.z * OH + id.y) * OW + id.x] = v;
}}
",
        header = constants(
            &[("IH", ih), ("IW", iw), ("OH", oh), ("OW", ow), ("COLUMNS", 3 * oh)],
            &[],
        ),
        decl = storage(&["x: array<f32>", "t: array<f32>"], "y"),
    );
    let mut table = Vec::with_capacity(3 * (oh + ow));
    for taps in [rows, columns] {
        table.extend(taps.low.iter().map(|v| *v as f32));
        table.extend(taps.high.iter().map(|v| *v as f32));
        table.extend(&taps.weight);
    }
    Kernel {
        label: format!("Resize {ih}x{iw} to {oh}x{ow} ({})", node.name),
        source,
        reads: vec![Operand::Value(node.inputs[0]), Operand::Constant { data: table, stride: 4 }],
        write: node.outputs[0],
        groups: [ow.div_ceil(8) as u32, oh.div_ceil(8) as u32, (n * c) as u32],
    }
}
```

- [ ] **Step 5: Device tests**: `resize_nearest_doubles` (`[1, 3, 5, 7]`, scale 2, against index halving) and `resize_linear` (`[1, 2, 4, 5]` to 7x9, half_pixel, against bilinear interpolation written in the test).

- [ ] **Step 6: Run** the unit tests and WARP. **Step 7: Commit** — `git commit -m "onnx: Resize, nearest and linear"`

---

### Task 9: The detectors against onnxruntime, and how fast they run

**Files:** `scripts/onnx_models.py`, `crates/compushady/tests/onnx_models.rs`, `crates/compushady/examples/onnx_bench.rs`

**Interfaces:** the script writes `<name>.onnx`, `<name>.shape`, `<name>.input.f32` and `<name>.output<index>.f32` for *every* output (`.output.f32` is no longer read).

- [ ] **Step 1: The script.** `MODELS` maps a name to a full URL, the input shape and the range of the random input:

```python
CLASSIFICATION = "https://github.com/onnx/models/raw/main/validated/vision/classification/"
YOLO11 = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
# Name: URL, input shape, largest input value (None for a normal distribution).
# The YOLO11 models are AGPL-3.0, YOLOX is Apache-2.0: downloaded for tests, never shipped.
MODELS = {
    "squeezenet1.1-7": (CLASSIFICATION + "squeezenet/model/squeezenet1.1-7.onnx", (1, 3, 224, 224), None),
    "mobilenetv2-12": (CLASSIFICATION + "mobilenet/model/mobilenetv2-12.onnx", (1, 3, 224, 224), None),
    "resnet50-v1-12": (CLASSIFICATION + "resnet/model/resnet50-v1-12.onnx", (1, 3, 224, 224), None),
    "yolo11n": (YOLO11 + "yolo11n.onnx", (1, 3, 640, 640), 1.0),
    "yolo11n-seg": (YOLO11 + "yolo11n-seg.onnx", (1, 3, 640, 640), 1.0),
    "yolox_nano": (YOLOX + "yolox_nano.onnx", (1, 3, 416, 416), 255.0),
}
```

Download to `<name>.onnx.part` and rename, so that an interrupted one is not taken for a model. The three files already on the Linux box have these SHA-256 sums; the script checks them after a download: yolo11n `634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b`, yolo11n-seg `0bc32bc92e985b881141ef9bd2216e2a746f70519d0d24da9fc85decc4428cf4`, yolox_nano `c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d`.

- [ ] **Step 2: The test.** `check(name)` compares every output of `session.outputs()` with its file: length, all finite, and `|a - e| <= 1e-3 * max(1, |e|)` (box coordinates reach 640, scores stay below 1). It prints the largest absolute and the largest such relative difference per output. The top class is compared only for the three classifiers (`check(name, true)`). Add `yolo11n`, `yolo11n_seg`, `yolox_nano`. A missing model file is a failure when the variable is set, as now.

- [ ] **Step 3: Run it** on real GPUs only. On the Linux box: regenerate the references with the script, then `flock ~/refcheck/.measure.lock` and `cargo test --release -p compushady --features onnx --test onnx_models -- --nocapture --test-threads=1` once per GPU. `Device::best` ignores `COMPUSHADY_DEVICE`, so the Vulkan loader chooses: `VK_DRIVER_FILES=<icd>` with `radeon_icd.json` or `nvidia_icd.json` of `/usr/share/vulkan/icd.d`. Make the test print `device.info().name`, and check it. Expected: 6 passed on both. A difference above 1e-3 is a defect in a kernel, not a reason to raise the tolerance: find the first tensor that differs by making intermediate values outputs of the model with the `onnx` package.

- [ ] **Step 4: Dispatch counts.** Print `session.kernel_labels().len()` in the test, and assert that yolo11n has no label starting with `Unary (` for a Sigmoid next to a Conv: at most 10 `Unary` kernels in all. If more remain, a fusion is missing.

- [ ] **Step 5: Timings.** `onnx_bench` for the six models on both cards, three runs each, medians; the three classifiers must not be slower than step 1 by more than the spread of its runs (1.54, 3.31 and 10.66 ms on the RX 6650 XT). Also onnxruntime on the CPU of the same machine for the detectors. Record the table in the task report and in the module's docs (Task 11). No target is set for the detectors: there is no earlier number to compare with.

- [ ] **Step 6: Mac**: build and run `--test onnx --test onnx_models` there.

- [ ] **Step 7: Commit** — `git commit -m "onnx: YOLO11, its segmentation variant and YOLOX against onnxruntime"`

---

### Task 10: The ONNX project's conformance cases

**Files:** create `scripts/onnx_conformance.py`, `crates/compushady/tests/onnx_conformance.rs`; modify `crates/compushady/Cargo.toml` (the `[[test]]` entry with `required-features = ["onnx"]`, beside `onnx_models`)

The `onnx` package holds the cases as Python code, not as files: `onnx.backend.test.case.node.collect_testcases` builds them (2228 in 1.24.0), so nothing is downloaded.

- [ ] **Step 1: The script**

```python
"""Writes the ONNX project's conformance cases for the operators compushady::onnx supports.

    python scripts/onnx_conformance.py third_party/onnx-cases

Needs the onnx package (1.24.0 was used), whose code holds the cases. The test reads the
directory from COMPUSHADY_ONNX_CASES. For each case: <name>.onnx, and the values of its inputs
and outputs in order as 32-bit floats in <name>.input<i>.f32 and <name>.output<i>.f32."""
import os
import sys

import numpy
import onnx
from onnx import numpy_helper
from onnx.backend.test.case.node import collect_testcases

OPERATORS = set("""Add AveragePool BatchNormalization Clip Concat Conv ConvTranspose Div Dropout Exp Expand
Flatten Gemm GlobalAveragePool HardSigmoid HardSwish Identity LeakyRelu MatMul MaxPool Mul Pow ReduceMean
Relu Reshape Resize Sigmoid Slice Softmax Split Sqrt Squeeze Sub Tanh Transpose Unsqueeze""".split())
# Their inputs after the first are weights or parameters: constants in every real model.
CONSTANTS_AFTER_FIRST = {"BatchNormalization", "Clip", "Conv", "ConvTranspose", "Dropout", "Gemm", "Resize"}


def floats(value):
    return isinstance(value, numpy.ndarray) and value.dtype == numpy.float32


def write(case, directory):
    """The reason the case is left out, or None."""
    model = onnx.ModelProto()
    model.CopyFrom(case.model)
    graph = model.graph
    if len(graph.node) != 1 or graph.node[0].op_type not in OPERATORS:
        return "another operator"
    values, results = case.data_sets[0]
    inputs = []
    declared = list(graph.input)
    del graph.input[:]
    for index, (info, value) in enumerate(zip(declared, values)):
        constant = index > 0 and graph.node[0].op_type in CONSTANTS_AFTER_FIRST
        if constant or (index > 0 and not floats(value)):
            graph.initializer.append(numpy_helper.from_array(numpy.asarray(value), info.name))
        elif not floats(value):
            return "an input that is not float32"
        elif value.size == 0:
            return "an empty tensor"
        else:
            graph.input.append(info)
            inputs.append(value)
    outputs = []
    declared = list(graph.output)
    del graph.output[:]
    for info, value in zip(declared, results):
        # Dropout's mask and MaxPool's indices are not computed.
        if floats(numpy.asarray(value)):
            graph.output.append(info)
            outputs.append(numpy.asarray(value))
    if not inputs or not outputs:
        return "nothing in float32 to compute"
    if any(value.size == 0 for value in outputs):
        return "an empty tensor"
    path = os.path.join(directory, case.name)
    onnx.save(model, path + ".onnx")
    for kind, arrays in (("input", inputs), ("output", outputs)):
        for index, value in enumerate(arrays):
            value.astype("<f4").tofile("%s.%s%d.f32" % (path, kind, index))
    return None


def main(directory):
    os.makedirs(directory, exist_ok=True)
    counts = {}
    for case in collect_testcases(None):
        reason = write(case, directory) or "written"
        counts[reason] = counts.get(reason, 0) + 1
    print(counts)


if __name__ == "__main__":
    main(sys.argv[1])
```

- [ ] **Step 2: The test.** Every case either matches or is refused for a reason written down here; a case that starts to work, or to fail another way, fails the test until the list says so.

```rust
//! The ONNX project's own cases for the operators we support (scripts/onnx_conformance.py writes
//! them into the directory `COMPUSHADY_ONNX_CASES` names). Skipped without it.
mod debug_common;

use compushady::onnx::{Model, Options, Session};
use compushady::*;
use debug_common::*;

/// Cases we refuse: the start of their names, and a part of the message. The first that matches
/// counts.
const REFUSED: &[(&str, &str)] = &[
    ("test_averagepool_1d", "4D"),
    ("test_averagepool_3d", "3"),
    ("test_averagepool_2d_dilations", "dilations"),
    ("test_averagepool_2d_precomputed_same", "auto_pad"),
    ("test_averagepool_2d_same", "auto_pad"),
    ("test_batchnorm", "BatchNormalization"),
    ("test_conv_with_autopad_same", "auto_pad"),
    // Step 3 adds the rest: only the cases of the reasons it lists.
];

fn values(path: &std::path::Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// What onnx's own runner allows: relative 1e-3, absolute 1e-7.
fn matches(actual: f32, expected: f32) -> bool {
    // An overflow is not defined in a shader: only finite results are compared.
    !expected.is_finite() || (actual - expected).abs() <= 1e-7 + 1e-3 * expected.abs()
}

/// `None` when the case matches; else what is wrong.
fn run(device: &Device, directory: &std::path::Path, name: &str) -> Option<Error> {
    let file = |suffix: String| directory.join(format!("{name}{suffix}"));
    let model = Model::load(&std::fs::read(file(".onnx".into())).unwrap()).unwrap();
    let session = match Session::new(device, &model, Options::default()) {
        Ok(session) => session,
        Err(error) => return Some(error),
    };
    for (index, (_, tensor)) in session.inputs().enumerate() {
        let data = bytes(&values(&file(format!(".input{index}.f32"))));
        gpu_buffer(device, &data, 4).copy_to(tensor.buffer(), &CopyRegion::default()).unwrap();
    }
    session.run().unwrap().wait().unwrap();
    for (index, (_, tensor)) in session.outputs().enumerate() {
        let expected = values(&file(format!(".output{index}.f32")));
        assert_eq!(tensor.shape().iter().product::<usize>(), expected.len(), "{name}: {:?}", tensor.shape());
        let actual = words_of(device, tensor.buffer()).into_iter().map(f32::from_le_bytes);
        for (at, (a, e)) in actual.zip(&expected).enumerate() {
            assert!(matches(a, *e), "{name}: output {index}, value {at} is {a} instead of {e}");
        }
    }
    None
}

#[test]
fn conformance() {
    let Ok(directory) = std::env::var("COMPUSHADY_ONNX_CASES") else {
        println!("skipped: COMPUSHADY_ONNX_CASES is not set");
        return;
    };
    let directory = std::path::Path::new(&directory);
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .unwrap()
        .filter_map(|entry| entry.unwrap().file_name().into_string().ok())
        .filter_map(|name| name.strip_suffix(".onnx").map(str::to_string))
        .collect();
    names.sort();
    assert!(names.len() > 100, "only {} cases in {directory:?}", names.len());
    for device in devices() {
        let mut wrong = Vec::new();
        let (mut passed, mut refused) = (0, 0);
        for name in &names {
            let listed = REFUSED.iter().find(|(start, _)| name.starts_with(start));
            match (run(&device, directory, name), listed) {
                (None, None) => passed += 1,
                (None, Some(_)) => wrong.push(format!("{name}: listed as refused, but it runs")),
                (Some(Error::Unsupported(message)), Some((_, part))) if message.contains(part) => refused += 1,
                (Some(error), _) => wrong.push(format!("{name}: {error}")),
            }
        }
        println!("{:?}: {passed} passed, {refused} refused as listed", device.backend());
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
        clean(&device);
    }
}
```

`debug_common::gpu_buffer` returns a filled default-heap buffer; if it cannot be a copy source on some backend, use the staging helper of `tests/onnx.rs`.

- [ ] **Step 3: Complete `REFUSED`.** Generate the cases on the Linux box, run the test on WARP or there, and go through the failures one by one. Only these reasons are accepted, each a limit in "Global Constraints" or in the spec: 1D and 3D pools and convolutions, `auto_pad`, `output_shape`, dilated pools, a batch above 1 for Conv and pools, BatchNormalization alone, training modes of Dropout and BatchNormalization, `transA` and biases or inputs of other shapes for Gemm, cubic, antialiased, cropping and aspect-keeping Resize. **Anything else is a defect: fix it in the kernel or the pass, with a unit test, not in the list.** Expected from the case list of 1.24.0: all of Add, Sub, Mul, Div, Pow, Concat, Exp, Expand, Flatten, HardSigmoid, HardSwish, LeakyRelu, MatMul, ReduceMean, Relu, Reshape, Sigmoid, Slice, Softmax, Split, Sqrt, Squeeze, Tanh, Transpose and Unsqueeze pass, except those with empty tensors (left out by the script); of Gemm, `test_gemm_default_no_bias`, `_scalar_bias`, `_single_elem_vector_bias`, `_vector_bias`, `_zero_bias`, `transposeB`, `alpha` and `beta` pass.

- [ ] **Step 4: Run** on WARP, both GPUs of the Linux box and the Mac; the numbers of passed and refused must be the same everywhere.

- [ ] **Step 5: Commit** — `git commit -m "onnx: the ONNX project's conformance cases"`

---

### Task 11: What is left from step 1, docs, full suites

**Files:** `src/onnx/graph.rs`, `src/onnx/mod.rs`, the README section on onnx (find it with `grep -rn "onnx_bench\|compushady::onnx" --include=*.md .`), the spec, `.gitignore`

- [ ] **Step 1: The leftovers, each with its test.** `Concat` without `axis` is `Error::Value` (it is required since opset 4), not axis 1. A `Constant` whose `value` attribute holds no tensor is `Error::Value`, not `Unsupported`. (The Gemm bias and the cost of Softmax went with Task 7, the quadratic passes with Tasks 3 and 5.)

- [ ] **Step 2: Docs.** Module docs of `mod.rs`: the operator list in the families of the spec, the limits of "Global Constraints", what is computed at build time, "`Session::new` lists every operator that is not supported, except for a model with NonMaxSuppression or an operator set out of range". README: detectors in the example text, the timing table of Task 9 with the cards named and the date. Spec: status of steps 1 and 2, `Expand` in the list of operators, constants folded for elementwise and data-moving operators only, conformance cases from the package.

- [ ] **Step 3: Checks**, independent ones at the same time: `cargo fmt --check`; `cargo clippy -p compushady --features onnx --all-targets` (nothing in `onnx`); build without the feature; `cargo check --target wasm32-unknown-unknown -p compushady --no-default-features --features webgpu,webgl2,naga,onnx`; `--lib onnx::`; on the Linux box the full crate suite with `onnx` in release, serial; on the Mac `--test onnx --test onnx_models --test onnx_conformance`; on WARP `--test onnx` and `--test onnx_conformance`.

- [ ] **Step 4: Commit** — `git commit -m "onnx: detection and segmentation in the docs"`

---

## How far this plan was checked

The code of `view.rs`, `fold.rs`, `map.rs`, the shape functions of Task 3, `fuse`, `taps`, the resize, MatMul, Softmax and ReduceMean kernels was compiled in a throwaway crate on 2026-12-22. Views were compared with plain index arithmetic and every kernel source passed naga 30.0.2's validator. Not compiled: the lowering snippets of `graph.rs`, the `conv.rs` change, the session change and the test files. Nothing ran on a GPU.

## Not in this step

Batch sizes above 1 for convolutions and pools, `auto_pad`, `output_shape`, cubic Resize, Upsample, Gather on the GPU, comparison operators and Where, half floats: none of the three models needs them. Depthwise tuning and buffer reuse are step 6; the texture helpers step 3. No kernel has run on WebGPU yet: that is step 5, and the constraint on literals and constant loop bounds keeps these kernels ready for it.
