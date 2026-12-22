//! The seam: from a node and its shapes to shader source. Nothing above this module knows
//! the kernels are WGSL, so another emitter can replace it.

mod conv;
mod elementwise;
mod matrix;
mod pool;

use crate::Result;
use crate::onnx::graph::{Activation, Graph, Node, Op, ValueId};

pub(crate) enum Operand {
    Value(ValueId),
    /// Weights: uploaded once into a buffer of this element size.
    Constant {
        data: Vec<f32>,
        stride: u32,
    },
}

pub(crate) struct Kernel {
    pub label: String,
    /// The shader's source, entry point `main`.
    pub source: String,
    /// Read-only storage buffers, at bindings `0..reads.len()`.
    pub reads: Vec<Operand>,
    /// The read-write storage buffer, an `array<f32>` at binding `reads.len()`.
    pub write: ValueId,
    pub groups: [u32; 3],
}

pub(crate) fn constants(unsigned: &[(&str, usize)], signed: &[(&str, usize)]) -> String {
    let mut out = String::new();
    for (name, value) in unsigned {
        out += &format!("const {name}: u32 = {value}u;\n");
    }
    for (name, value) in signed {
        out += &format!("const {name}: i32 = {value};\n");
    }
    out
}

/// Statements clamping `variable` (of WGSL type `ty`). The bounds must be finite (`lower` sees
/// to it). They are written with the digits of a double: the short form of an f32 can lie above
/// f32::MAX (3.4028235e38), which Tint, in the browser, refuses.
pub(crate) fn activation(variable: &str, ty: &str, act: &Option<Activation>) -> String {
    let mut out = String::new();
    if let Some(Activation { min, max }) = act {
        if let Some(min) = min {
            out += &format!(
                "    {variable} = max({variable}, {ty}({:?}));\n",
                f64::from(*min)
            );
        }
        if let Some(max) = max {
            out += &format!(
                "    {variable} = min({variable}, {ty}({:?}));\n",
                f64::from(*max)
            );
        }
    }
    out
}

/// The declarations of the buffers: `reads` as `name: type`, then `write` as an `array<f32>`.
pub(crate) fn storage(reads: &[&str], write: &str) -> String {
    let mut out = String::new();
    for (binding, read) in reads.iter().enumerate() {
        out += &format!("@group(0) @binding({binding}) var<storage, read> {read};\n");
    }
    out + &format!(
        "@group(0) @binding({}) var<storage, read_write> {write}: array<f32>;\n",
        reads.len()
    )
}

/// The kernels computing `node`'s output, in order; none for a node that moves no data.
pub(crate) fn emit(graph: &Graph, node: &Node) -> Result<Vec<Kernel>> {
    Ok(match &node.op {
        Op::Conv { .. } => vec![conv::conv(graph, node)],
        Op::MaxPool(_) | Op::AveragePool { .. } => vec![pool::pool(graph, node)],
        Op::GlobalAveragePool => vec![pool::global_average(graph, node)],
        Op::Add { .. } => vec![elementwise::add(graph, node)],
        Op::Clamp(_) => vec![elementwise::clamp(graph, node)],
        Op::Concat { .. } => elementwise::concat(graph, node),
        Op::Gemm { .. } => vec![matrix::gemm(graph, node)],
        Op::Softmax { .. } => vec![matrix::softmax(graph, node)],
        Op::Reshape { .. } | Op::Flatten { .. } | Op::Identity => Vec::new(),
        Op::BatchNormalization { .. }
        | Op::Shape { .. }
        | Op::Gather { .. }
        | Op::Unsqueeze { .. } => {
            return Err(crate::Error::Unsupported(format!(
                "ONNX node {:?}: left over after the passes",
                node.name
            )));
        }
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::onnx::graph::{Graph, lower};
    use crate::onnx::passes::prepare;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    pub(crate) fn kernels_of(b: &ModelBuilder) -> (Graph, Vec<Kernel>) {
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        prepare(&mut graph, &[]).unwrap();
        let kernels = graph
            .nodes
            .iter()
            .flat_map(|node| emit(&graph, node).unwrap())
            .collect();
        (graph, kernels)
    }

    /// naga parses and validates the kernel: what every backend's compilation starts with.
    pub(crate) fn validate(kernel: &Kernel) {
        let module = naga::front::wgsl::parse_str(&kernel.source).unwrap_or_else(|e| {
            panic!(
                "{}:\n{}\n{}",
                kernel.label,
                e.emit_to_string(&kernel.source),
                kernel.source
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{}: {e:?}\n{}", kernel.label, kernel.source));
    }

    #[test]
    fn helpers() {
        assert_eq!(
            constants(&[("OC", 8)], &[("PT", 1)]),
            "const OC: u32 = 8u;\nconst PT: i32 = 1;\n"
        );
        assert_eq!(activation("acc", "f32", &None), "");
        let relu6 = activation(
            "acc",
            "vec4<f32>",
            &Some(Activation {
                min: Some(0.0),
                max: Some(6.0),
            }),
        );
        assert_eq!(
            relu6,
            "    acc = max(acc, vec4<f32>(0.0));\n    acc = min(acc, vec4<f32>(6.0));\n"
        );
        let decl = storage(&["x: array<f32>"], "y");
        assert!(
            decl.contains("@group(0) @binding(0) var<storage, read> x: array<f32>;")
                && decl.contains("@group(0) @binding(1) var<storage, read_write> y: array<f32>;")
        );
    }

    #[test]
    fn extreme_bounds_are_literals_wgsl_accepts() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.floats("lo", &[], &[-f32::MAX])
            .floats("hi", &[], &[1e-30]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Clip", &["c", "lo", "hi"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // Written as doubles: Tint refuses a literal above f32::MAX, such as its short form
        // 3.4028235e38.
        assert!(
            kernel.source.contains("vec4<f32>(-3.4028234663852886e38)"),
            "{}",
            kernel.source
        );
        let negative_zero = activation(
            "acc",
            "f32",
            &Some(Activation {
                min: Some(-0.0),
                max: Some(f32::MAX),
            }),
        );
        assert_eq!(
            negative_zero,
            "    acc = max(acc, f32(-0.0));\n    acc = min(acc, f32(3.4028234663852886e38));\n"
        );
    }

    #[test]
    fn plain_conv_computes_four_outputs_a_thread() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3, 9, 9]).output("y", &[1, 6, 5, 5]);
        b.floats("w", &[6, 3, 3, 3], &[0.25; 162]).floats(
            "c",
            &[6],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        b.node(
            "Conv",
            &["x", "w", "c"],
            &["r"],
            &[
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        b.node("Relu", &["r"], &["y"], &[]);
        let (graph, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        // 5x5 outputs in 8x8 groups, 6 channels in 2 groups of 4.
        assert_eq!(kernel.groups, [1, 1, 2]);
        assert_eq!(graph.values[kernel.write].name, "y");
        let [
            Operand::Value(x),
            Operand::Constant {
                data: weights,
                stride: 16,
            },
            Operand::Constant {
                data: bias,
                stride: 16,
            },
        ] = &kernel.reads[..]
        else {
            panic!()
        };
        assert_eq!(graph.values[*x].name, "x");
        // [quad][ic][ky][kx] vec4: 2 quads * 3 * 3 * 3 * 4 floats, the last 2 channels zero.
        assert_eq!(weights.len(), 216);
        assert_eq!(&weights[..4], &[0.25; 4]);
        assert_eq!(&weights[108..112], &[0.25, 0.25, 0.0, 0.0]);
        assert_eq!(bias, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 0.0]);
        assert!(kernel.source.contains("max(acc, vec4<f32>(0.0))"));
    }

    #[test]
    fn grouped_conv_computes_one_output_a_thread() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 4, 6, 6]).output("y", &[1, 4, 6, 6]);
        b.floats("w", &[4, 1, 3, 3], &[1.0; 36]);
        b.node(
            "Conv",
            &["x", "w"],
            &["y"],
            &[Attr::Int("group", 4), Attr::Ints("pads", &[1, 1, 1, 1])],
        );
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.groups, [1, 1, 4]);
        assert!(
            matches!(&kernel.reads[1], Operand::Constant { data, stride: 4 } if data.len() == 36)
        );
    }

    #[test]
    fn pooling() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 3, 8, 8]).output("y", &[1, 3, 1, 1]);
        b.node(
            "MaxPool",
            &["x"],
            &["m"],
            &[
                Attr::Ints("kernel_shape", &[3, 3]),
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 1, 1]),
            ],
        );
        b.node(
            "AveragePool",
            &["m"],
            &["a"],
            &[Attr::Ints("kernel_shape", &[2, 2])],
        );
        b.node("GlobalAveragePool", &["a"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        assert_eq!(kernels.len(), 3);
        kernels.iter().for_each(validate);
        assert_eq!(kernels[0].groups, [1, 1, 3]);
        assert!(kernels[0].source.contains("max(acc, v)"));
        assert!(kernels[1].source.contains("acc / max(count, 1.0)"));
        assert_eq!(kernels[2].groups, [1, 1, 1]);
    }

    #[test]
    fn average_pool_counts_the_padding_but_nothing_past_it() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 5, 5]).output("y", &[1, 2, 3, 3]);
        // The last window of each axis starts at 3 and reaches 5, one past the padded input.
        b.node(
            "AveragePool",
            &["x"],
            &["y"],
            &[
                Attr::Ints("kernel_shape", &[3, 3]),
                Attr::Ints("strides", &[2, 2]),
                Attr::Ints("pads", &[1, 1, 0, 0]),
                Attr::Int("ceil_mode", 1),
                Attr::Int("count_include_pad", 1),
            ],
        );
        let (graph, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(graph.shape(kernel.write), [1, 2, 3, 3]);
        assert_eq!(kernel.groups, [1, 1, 2]);
        assert!(
            kernel.source.contains(
                "acc = acc / f32(min(KH, IH + PB - (i32(id.y) * SH - PT)) * min(KW, IW + PR - (i32(id.x) * SW - PL)));"
            ),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn elementwise_and_concat() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 300, 300])
            .input("z", &[1, 2, 300, 300])
            .output("y", &[1, 4, 300, 300]);
        b.node("Add", &["x", "z"], &["s"], &[]);
        b.node("Relu", &["s"], &["r"], &[]);
        b.node(
            "Clip",
            &["z"],
            &["c"],
            &[Attr::Float("min", -1.0), Attr::Float("max", 1.0)],
        );
        b.node("Concat", &["r", "c"], &["y"], &[Attr::Int("axis", 1)]);
        let (graph, kernels) = kernels_of(&b);
        // Add with its Relu fused, Clip, and one copy per Concat input.
        assert_eq!(kernels.len(), 4);
        kernels.iter().for_each(validate);
        // 180000 values: 1024 groups of 64 a row of 65536, 3 rows.
        assert_eq!(kernels[0].groups, [1024, 3, 1]);
        assert_eq!(kernels[0].reads.len(), 2);
        assert!(kernels[0].source.contains("max(acc, f32(0.0))"));
        assert!(
            kernels[2].source.contains("const OFFSET: u32 = 0u;")
                && kernels[3].source.contains("const OFFSET: u32 = 180000u;")
        );
        assert_eq!(graph.values[kernels[3].write].name, "y");
    }

    #[test]
    fn a_clip_without_bounds_copies_its_input() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 100]).output("y", &[1, 100]);
        b.node("Clip", &["x"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        let [kernel] = &kernels[..] else { panic!() };
        validate(kernel);
        assert_eq!(kernel.groups, [2, 1, 1]);
        assert!(
            kernel
                .source
                .contains("var acc = a[i];\n    y[OFFSET + i] = acc;"),
            "{}",
            kernel.source
        );
    }

    #[test]
    fn gemm_and_softmax() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 3]).output("y", &[1, 2]);
        b.floats("w", &[2, 3], &[1.0; 6])
            .floats("c", &[2], &[0.0; 2]);
        b.node("Gemm", &["x", "w", "c"], &["g"], &[Attr::Int("transB", 1)]);
        b.node("Softmax", &["g"], &["y"], &[]);
        let (_, kernels) = kernels_of(&b);
        assert_eq!(kernels.len(), 2);
        kernels.iter().for_each(validate);
        assert_eq!(kernels[0].groups, [1, 1, 1]);
        assert!(
            matches!(&kernels[0].reads[1], Operand::Constant { data, stride: 4 } if data.len() == 6)
        );
    }
}
