//! BatchNormalization into the convolution before it, `x * Sigmoid(x)` into one step on x,
//! and steps on one value into the Conv, Binary or Unary that computes it.

use std::cell::Cell;

use crate::onnx::graph::{Arithmetic, Function, Graph, Node, Op, Unary};
use crate::{Error, Result};

/// What the walk below knows of every value: how many read it (graph outputs count), and the
/// node writing it.
struct Links {
    uses: Vec<usize>,
    writer: Vec<Option<usize>>,
}

/// `x * Sigmoid(x)` as one step on x. `before` holds the nodes before this one; the Sigmoid
/// leaves it when nothing else reads it.
fn gate(node: &mut Node, before: &mut [Option<Node>], links: &mut Links) {
    let Op::Binary {
        op: Arithmetic::Mul,
        act,
    } = &node.op
    else {
        return;
    };
    let [a, b] = node.inputs[..] else { return };
    for (x, gate) in [(a, b), (b, a)] {
        let Some(writer) = links.writer[gate].filter(|_| links.uses[gate] == 1) else {
            continue;
        };
        let Some(Node {
            op: Op::Unary(steps),
            inputs,
            ..
        }) = &before[writer]
        else {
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
        before[writer] = None;
        links.uses[x] -= 1;
        return;
    }
}

pub(crate) fn fuse(graph: &mut Graph) -> Result<()> {
    let mut links = Links {
        uses: vec![0; graph.values.len()],
        writer: vec![None; graph.values.len()],
    };
    for id in graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .chain(&graph.outputs)
    {
        links.uses[*id] += 1;
    }
    // A node that joins another leaves its slot empty, so that the indices stay.
    let mut nodes: Vec<Option<Node>> = std::mem::take(&mut graph.nodes)
        .into_iter()
        .map(Some)
        .collect();
    let walked = walk(&mut nodes, &mut links, &graph.at);
    graph.nodes = nodes.into_iter().flatten().collect();
    walked
}

fn walk(nodes: &mut [Option<Node>], links: &mut Links, at: &Cell<Option<usize>>) -> Result<()> {
    for index in 0..nodes.len() {
        let (before, rest) = nodes.split_at_mut(index);
        let Some(node) = &mut rest[0] else { continue };
        at.set(Some(node.source));
        gate(node, before, links);
        let (input, output) = (node.inputs[0], node.outputs[0]);
        // Joining removes the value between the two nodes: nothing else may read it.
        if let Some(writer) = links.writer[input].filter(|_| links.uses[input] == 1)
            && let Some(source) = &mut before[writer]
            && join(source, node)?
        {
            source.outputs[0] = output;
            links.writer[output] = Some(writer);
            rest[0] = None;
            continue;
        }
        if matches!(node.op, Op::BatchNormalization { .. }) {
            return Err(Error::Unsupported(format!(
                "ONNX node {:?}: BatchNormalization that does not follow a Conv or ConvTranspose",
                node.name
            )));
        }
        // A Pow by 1 that nothing took: it has no step, and moves no data. Not before here, where
        // it would keep a convolution and what follows it apart.
        if matches!(&node.op, Op::Unary(steps) if steps.is_empty()) {
            node.op = Op::Identity;
        }
        links.writer[output] = Some(index);
    }
    at.set(None);
    Ok(())
}

/// The most steps one kernel applies to a value, counted by their `weight`: each is a statement of
/// its shader, and drivers take very long over a shader of thousands.
const MOST_STEPS: usize = 64;

/// How much longer than a plain one a step takes to build, so that a kernel with as many as it may
/// have is built, and run for the first time, in about a second. Measured on WARP, after a Conv of
/// 4 channels, where a step is written for each: 8 of Sin, Cos or Tan take 1 s (32 take 6 to 13 s),
/// 16 of Erf 0.8 s (64 take 10 s), 32 of Elu or Celu 1.2 s (64 take 2.5 to 3.4 s). The other
/// functions take half a second or less for 16.
fn weight(step: &Unary) -> usize {
    match step {
        Unary::Function(Function::Sin | Function::Cos | Function::Tan) => 8,
        Unary::Function(_) | Unary::Erf => 4,
        Unary::Elu { .. }
        | Unary::Celu { .. }
        | Unary::Tanh
        | Unary::Softplus
        | Unary::GeluTanh => 2,
        _ => 1,
    }
}

/// Makes `source` compute what `node` does with its output, if it can.
fn join(source: &mut Node, node: &Node) -> Result<bool> {
    match (&node.op, &mut source.op) {
        (Op::Unary(steps), Op::Conv { act, .. } | Op::Binary { act, .. } | Op::Unary(act)) => {
            if act.iter().chain(steps).map(weight).sum::<usize>() > MOST_STEPS {
                return Ok(false);
            }
            act.extend(steps);
            Ok(true)
        }
        (Op::BatchNormalization { .. }, Op::Conv { act, .. }) if act.is_empty() => {
            normalize(source, node)
        }
        _ => Ok(false),
    }
}

/// Folds the BatchNormalization `node` into the weights and bias of the convolution `source`.
fn normalize(source: &mut Node, node: &Node) -> Result<bool> {
    let (
        Op::BatchNormalization {
            scale,
            bias: beta,
            mean,
            variance,
            epsilon,
        },
        Op::Conv {
            weights,
            bias,
            out_channels,
            ..
        },
    ) = (&node.op, &mut source.op)
    else {
        return Ok(false);
    };
    // Checked here, before any weight of the convolution is touched.
    if [scale, beta, mean, variance]
        .iter()
        .any(|v| v.len() != *out_channels)
    {
        return Err(Error::Value(format!(
            "ONNX node {:?}: BatchNormalization of {}, {}, {} and {} values (scale, bias, mean, variance) after a Conv or ConvTranspose of {out_channels} channels",
            node.name,
            scale.len(),
            beta.len(),
            mean.len(),
            variance.len()
        )));
    }
    let per_output = weights.len() / *out_channels;
    for output in 0..*out_channels {
        let factor = scale[output] / (variance[output] + epsilon).sqrt();
        weights[output * per_output..(output + 1) * per_output]
            .iter_mut()
            .for_each(|w| *w *= factor);
        bias[output] = (bias[output] - mean[output]) * factor + beta[output];
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::fuse;
    use crate::Error;
    use crate::onnx::graph::{Activation, Arithmetic, Graph, Op, Unary, lower};
    use crate::onnx::passes::prepare;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn prepared(b: &ModelBuilder) -> crate::Result<(Graph, Vec<usize>)> {
        let mut graph = lower(&parse_model(&b.build())?)?;
        let storage = prepare(&mut graph, &[])?;
        Ok((graph, storage))
    }

    /// The node that a graph is refused at.
    fn refused_at(b: &ModelBuilder) -> Option<usize> {
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        assert!(prepare(&mut graph, &[]).is_err());
        graph.at.get()
    }

    #[test]
    fn a_refused_batch_normalization_knows_its_node() {
        // With no convolution before it.
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("v", &[1], &[1.0]);
        b.node("Relu", &["x"], &["a"], &[]);
        b.node(
            "BatchNormalization",
            &["a", "v", "v", "v", "v"],
            &["y"],
            &[],
        );
        assert_eq!(refused_at(&b), Some(1));

        // With more values than the convolution has channels.
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0])
            .floats("v", &[2], &[1.0; 2]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node(
            "BatchNormalization",
            &["c", "v", "v", "v", "v"],
            &["y"],
            &[],
        );
        assert_eq!(refused_at(&b), Some(1));
    }

    fn conv_bn(b: &mut ModelBuilder) {
        b.floats("w", &[2, 1, 1, 1], &[1.0, 2.0])
            .floats("cb", &[2], &[0.5, -0.5]);
        b.floats("scale", &[2], &[2.0, 3.0])
            .floats("beta", &[2], &[1.0, 1.0])
            .floats("mean", &[2], &[0.5, 0.5])
            .floats("var", &[2], &[4.0, 9.0]);
        b.node("Conv", &["x", "w", "cb"], &["c"], &[]);
        b.node(
            "BatchNormalization",
            &["c", "scale", "beta", "mean", "var"],
            &["n"],
            &[Attr::Float("epsilon", 0.0)],
        );
    }

    #[test]
    fn batch_normalization_folds_into_the_conv() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 2, 2, 2]);
        conv_bn(&mut b);
        b.node("Relu", &["n"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        assert_eq!(graph.nodes.len(), 1);
        let Op::Conv {
            weights, bias, act, ..
        } = &graph.nodes[0].op
        else {
            panic!()
        };
        // factor = scale / sqrt(var) = [1, 1]; bias = (cb - mean) * factor + beta
        assert_eq!(weights, &[1.0, 2.0]);
        assert_eq!(bias, &[1.0, 0.0]);
        assert_eq!(
            act[..],
            [Unary::Clamp(Activation {
                min: Some(0.0),
                max: None
            })]
        );
        assert_eq!(graph.values[graph.nodes[0].outputs[0]].name, "y");
    }

    #[test]
    fn an_output_read_twice_is_not_fused() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Relu", &["c"], &["r"], &[]);
        b.node("Add", &["c", "r"], &["s"], &[]);
        b.floats("six", &[], &[6.0]);
        b.node("Clip", &["s", "", "six"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        assert_eq!(graph.nodes.len(), 3);
        assert!(matches!(&graph.nodes[0].op, Op::Conv { act, .. } if act.is_empty()));
        assert!(matches!(&graph.nodes[1].op, Op::Unary(_)));
        let six = Unary::Clamp(Activation {
            min: None,
            max: Some(6.0),
        });
        assert!(matches!(&graph.nodes[2].op, Op::Binary { act, .. } if act[..] == [six]));
    }

    #[test]
    fn a_graph_output_is_not_fused_away() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2])
            .output("c", &[1, 1, 2, 2])
            .output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Relu", &["c"], &["y"], &[]);
        assert_eq!(prepared(&b).unwrap().0.nodes.len(), 2);
    }

    #[test]
    fn batch_normalization_alone_is_unsupported() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 2, 2]).output("y", &[1, 2, 2, 2]);
        b.floats("scale", &[2], &[1.0; 2])
            .floats("beta", &[2], &[0.0; 2])
            .floats("mean", &[2], &[0.0; 2])
            .floats("var", &[2], &[1.0; 2]);
        b.node(
            "BatchNormalization",
            &["x", "scale", "beta", "mean", "var"],
            &["y"],
            &[],
        );
        assert!(matches!(prepared(&b), Err(Error::Unsupported(_))));
    }

    #[test]
    fn reshapes_share_storage() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 2, 2]).output("y", &[1, 8]);
        b.node("Relu", &["x"], &["r"], &[]);
        b.node("Flatten", &["r"], &["f"], &[]);
        b.node("Dropout", &["f"], &["y"], &[]);
        let (graph, storage) = prepared(&b).unwrap();
        let id = |name: &str| graph.values.iter().position(|v| v.name == name).unwrap();
        assert_eq!(storage[id("y")], id("r"));
        assert_eq!(storage[id("f")], id("r"));
        assert_eq!(storage[id("r")], id("r"));
        assert_eq!(storage[id("x")], id("x"));
    }

    #[test]
    fn every_weight_of_an_output_is_scaled_by_its_factor() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 2, 2, 1]);
        b.floats("w", &[2, 1, 1, 2], &[1.0, 2.0, 3.0, 4.0]);
        b.floats("scale", &[2], &[4.0, 9.0])
            .floats("beta", &[2], &[1.0, 2.0]);
        b.floats("mean", &[2], &[0.5, 1.0])
            .floats("var", &[2], &[4.0, 9.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node(
            "BatchNormalization",
            &["c", "scale", "beta", "mean", "var"],
            &["y"],
            &[Attr::Float("epsilon", 0.0)],
        );
        let (graph, _) = prepared(&b).unwrap();
        let Op::Conv { weights, bias, .. } = &graph.nodes[0].op else {
            panic!()
        };
        // factors 2 and 3
        assert_eq!(weights, &[2.0, 4.0, 9.0, 12.0]);
        assert_eq!(bias, &[0.0, -1.0]);
    }

    #[test]
    fn batch_normalization_of_another_length_than_the_conv_is_an_error() {
        // Scale, bias, mean and variance in turn, too short and too long.
        for (wrong, length) in (0..4).flat_map(|wrong| [(wrong, 1), (wrong, 3)]) {
            let mut b = ModelBuilder::new(12);
            b.input("x", &[1, 1, 2, 2]).output("y", &[1, 2, 2, 2]);
            b.floats("w", &[2, 1, 1, 1], &[1.0, 2.0]);
            let names = ["scale", "beta", "mean", "var"];
            for (index, name) in names.into_iter().enumerate() {
                let length = if index == wrong { length } else { 2 };
                b.floats(name, &[length], &vec![4.0; length as usize]);
            }
            b.node("Conv", &["x", "w"], &["c"], &[]);
            b.node(
                "BatchNormalization",
                &["c", "scale", "beta", "mean", "var"],
                &["y"],
                &[],
            );
            let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
            let Err(Error::Value(message)) = prepare(&mut graph, &[]) else {
                panic!("{length} values of {}", names[wrong])
            };
            assert!(message.contains("BatchNormalization_y"), "{message}");
            let Op::Conv { weights, bias, .. } = &graph.nodes[0].op else {
                panic!()
            };
            assert_eq!(
                (weights.as_slice(), bias.as_slice()),
                (&[1.0, 2.0][..], &[0.0, 0.0][..])
            );
        }
    }

    #[test]
    fn a_reshape_shares_the_storage_of_its_input() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 2, 2, 2]).output("y", &[1, 8]);
        b.ints("shape", &[2], &[1, -1]);
        b.node("Reshape", &["x", "shape"], &["y"], &[]);
        let (graph, storage) = prepared(&b).unwrap();
        let id = |name: &str| graph.values.iter().position(|v| v.name == name).unwrap();
        assert_eq!(storage[id("y")], id("x"));
    }

    #[test]
    fn a_chain_of_steps_joins_the_conv() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0])
            .floats("two", &[], &[2.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Mul", &["c", "two"], &["m"], &[]);
        b.node("Sigmoid", &["m"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        let Op::Conv { act, .. } = &node.op else {
            panic!()
        };
        let double = Unary::Scalar {
            op: Arithmetic::Mul,
            value: 2.0,
            reversed: false,
        };
        assert_eq!(act[..], [double, Unary::Sigmoid]);
    }

    #[test]
    fn steps_join_a_binary_and_an_earlier_unary() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4])
            .output("y", &[1, 4])
            .output("z", &[1, 4]);
        b.node("Add", &["x", "x"], &["a"], &[]);
        b.node("Relu", &["a"], &["r"], &[]);
        b.node("Sqrt", &["r"], &["y"], &[]);
        b.node("Exp", &["x"], &["e"], &[]);
        b.node("Tanh", &["e"], &["z"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [sum, exp] = &graph.nodes[..] else {
            panic!()
        };
        assert!(
            matches!(&sum.op, Op::Binary { act, .. } if act.len() == 2 && act[1] == Unary::Sqrt)
        );
        assert!(matches!(&exp.op, Op::Unary(act) if act[..] == [Unary::Exp, Unary::Tanh]));
        assert_eq!(graph.values[sum.outputs[0]].name, "y");
        assert_eq!(graph.values[exp.outputs[0]].name, "z");
    }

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
            let Op::Conv { act, .. } = &node.op else {
                panic!()
            };
            assert_eq!(act[..], [Unary::TimesSigmoid]);
            assert_eq!(graph.values[node.outputs[0]].name, "y");
        }
    }

    #[test]
    fn a_sigmoid_read_elsewhere_is_kept() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4])
            .output("y", &[1, 4])
            .output("s", &[1, 4]);
        b.node("Sigmoid", &["x"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [sigmoid, product] = &graph.nodes[..] else {
            panic!()
        };
        assert!(matches!(&sigmoid.op, Op::Unary(steps) if steps[..] == [Unary::Sigmoid]));
        assert!(matches!(&product.op, Op::Binary { act, .. } if act.is_empty()));
        assert_eq!(graph.values[sigmoid.outputs[0]].name, "s");
        // The sigmoid of something else is no SiLU.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4])
            .input("z", &[1, 4])
            .output("y", &[1, 4]);
        b.node("Sigmoid", &["z"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        assert_eq!(prepared(&b).unwrap().0.nodes.len(), 2);
    }

    #[test]
    fn a_sigmoid_times_itself_is_no_silu() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("Sigmoid", &["x"], &["s"], &[]);
        b.node("Mul", &["s", "s"], &["y"], &[]);
        assert_eq!(prepared(&b).unwrap().0.nodes.len(), 2);
    }

    #[test]
    fn a_conv_output_that_is_a_graph_output_keeps_its_value() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 1, 2, 2])
            .output("c", &[1, 1, 2, 2])
            .output("y", &[1, 1, 2, 2]);
        b.floats("w", &[1, 1, 1, 1], &[1.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Sigmoid", &["c"], &["s"], &[]);
        b.node("Mul", &["c", "s"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [conv, silu] = &graph.nodes[..] else {
            panic!()
        };
        assert!(matches!(&conv.op, Op::Conv { act, .. } if act.is_empty()));
        assert_eq!(graph.values[conv.outputs[0]].name, "c");
        assert!(matches!(&silu.op, Op::Unary(steps) if steps[..] == [Unary::TimesSigmoid]));
        assert_eq!(silu.inputs, conv.outputs);
    }

    #[test]
    fn steps_after_a_silu_follow_it() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("Sigmoid", &["x"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["m"], &[]);
        b.node("Sqrt", &["m"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        let steps = [Unary::TimesSigmoid, Unary::Sqrt];
        assert!(matches!(&node.op, Op::Unary(found) if found[..] == steps));
        assert_eq!(graph.values[node.outputs[0]].name, "y");
    }

    #[test]
    fn the_steps_of_a_product_come_after_its_gate() {
        // No file gives a Mul steps of its own before this pass, so they are put there by hand.
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.node("Sigmoid", &["x"], &["s"], &[]);
        b.node("Mul", &["x", "s"], &["y"], &[]);
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        crate::onnx::passes::shapes::infer(&mut graph, &[]).unwrap();
        let Op::Binary { act, .. } = &mut graph.nodes[1].op else {
            panic!()
        };
        act.push(Unary::Sqrt);
        fuse(&mut graph).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        let steps = [Unary::TimesSigmoid, Unary::Sqrt];
        assert!(matches!(&node.op, Op::Unary(found) if found[..] == steps));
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
        let step = Unary::TimesHardSigmoid {
            alpha: 0.25,
            beta: 0.5,
        };
        assert!(matches!(&node.op, Op::Unary(steps) if steps[..] == [step]));
    }

    /// A step with a function of its own takes far longer to build than one without.
    #[test]
    fn fewer_functions_than_other_steps_go_into_one_kernel() {
        let kernels = |op: &str| {
            let mut b = ModelBuilder::new(22);
            b.input("x", &[1, 1, 1, 4]).output("v64", &[1, 1, 1, 4]);
            b.floats("w", &[1, 1, 1, 1], &[1.0]);
            b.node("Conv", &["x", "w"], &["v0"], &[]);
            for i in 0..64 {
                let (from, to) = (format!("v{i}"), format!("v{}", i + 1));
                b.node(op, &[&from], &[&to], &[]);
            }
            let (graph, _) = prepared(&b).unwrap();
            let steps = graph.nodes.iter().map(|node| match &node.op {
                Op::Conv { act, .. } => act.len(),
                Op::Unary(steps) => steps.len(),
                _ => panic!("{}", node.name),
            });
            steps.collect::<Vec<_>>()
        };
        assert_eq!(kernels("Relu"), [64]);
        let sines = kernels("Sin");
        assert_eq!(sines.iter().sum::<usize>(), 64);
        assert!(sines.iter().all(|steps| *steps <= 8), "{sines:?}");
    }

    #[test]
    fn a_power_of_one_is_no_step() {
        let mut b = ModelBuilder::new(13);
        b.input("x", &[1, 4]).output("y", &[1, 4]);
        b.floats("one", &[], &[1.0]);
        b.node("Pow", &["x", "one"], &["y"], &[]);
        let (graph, storage) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        assert!(matches!(node.op, Op::Identity));
        assert_eq!(storage[node.outputs[0]], node.inputs[0]);
        // Between a convolution and what joins it, it is not in the way.
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 2, 2]).output("y", &[1, 2, 2, 2]);
        b.floats("w", &[2, 1, 1, 1], &[1.0; 2])
            .floats("ones", &[2], &[1.0; 2])
            .floats("one", &[], &[1.0]);
        b.node("Conv", &["x", "w"], &["c"], &[]);
        b.node("Pow", &["c", "one"], &["p"], &[]);
        let inputs = ["p", "ones", "ones", "ones", "ones"];
        b.node("BatchNormalization", &inputs, &["n"], &[]);
        b.node("Relu", &["n"], &["y"], &[]);
        let (graph, _) = prepared(&b).unwrap();
        let [node] = &graph.nodes[..] else { panic!() };
        assert!(matches!(&node.op, Op::Conv { act, .. } if act.len() == 1));
    }

    #[test]
    fn a_kernel_takes_a_limited_number_of_steps() {
        let mut b = ModelBuilder::new(13);
        b.input("x0", &[4]).output("x130", &[4]);
        for i in 0..130 {
            b.node("Exp", &[&format!("x{i}")], &[&format!("x{}", i + 1)], &[]);
        }
        let (graph, _) = prepared(&b).unwrap();
        let steps: Vec<usize> = (graph.nodes.iter())
            .map(|node| match &node.op {
                Op::Unary(steps) => steps.len(),
                _ => panic!("not a Unary"),
            })
            .collect();
        assert_eq!(steps, [64, 64, 2]);
    }

    #[test]
    fn a_model_of_very_many_dispatches_is_unsupported() {
        let concat = |parts: usize| {
            let mut b = ModelBuilder::new(13);
            b.input("x", &[1]).output("y", &[1]);
            b.node("Concat", &vec!["x"; parts], &["y"], &[Attr::Int("axis", 0)]);
            prepared(&b)
        };
        assert!(concat(1 << 12).is_ok());
        let Err(Error::Unsupported(message)) = concat((1 << 12) + 1) else {
            panic!("accepted")
        };
        assert!(message.contains("4097 dispatches"), "{message}");
    }
}
