//! BatchNormalization into the convolution before it, steps on one value into the Conv, Binary
//! or Unary that computes it.

use crate::onnx::graph::{Graph, Op, ValueId};
use crate::{Error, Result};

fn uses(graph: &Graph, value: ValueId) -> usize {
    graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .chain(&graph.outputs)
        .filter(|id| **id == value)
        .count()
}

/// The index of the node writing `value`.
fn producer(graph: &Graph, value: ValueId) -> Option<usize> {
    graph.nodes.iter().position(|n| n.outputs[0] == value)
}

pub(crate) fn fuse(graph: &mut Graph) -> Result<()> {
    let mut index = 0;
    while index < graph.nodes.len() {
        let input = graph.nodes[index].inputs[0];
        // Fusing removes the value between the two nodes: nothing else may read it.
        let source = producer(graph, input).filter(|_| uses(graph, input) == 1);
        // Checked here, before any weight of the convolution is touched.
        if let (
            Op::BatchNormalization {
                scale,
                bias,
                mean,
                variance,
                ..
            },
            Some(source),
        ) = (&graph.nodes[index].op, source)
            && let Op::Conv { out_channels, .. } = &graph.nodes[source].op
            && [scale, bias, mean, variance]
                .iter()
                .any(|v| v.len() != *out_channels)
        {
            return Err(Error::Value(format!(
                "ONNX node {:?}: BatchNormalization of {}, {}, {} and {} values (scale, bias, mean, variance) after a Conv of {out_channels} channels",
                graph.nodes[index].name,
                scale.len(),
                bias.len(),
                mean.len(),
                variance.len()
            )));
        }
        let fused = match (&graph.nodes[index].op, source) {
            (
                Op::BatchNormalization {
                    scale,
                    bias: beta,
                    mean,
                    variance,
                    epsilon,
                },
                Some(source),
            ) => {
                let factors: Vec<f32> = scale
                    .iter()
                    .zip(variance)
                    .map(|(s, v)| s / (v + epsilon).sqrt())
                    .collect();
                let (beta, mean) = (beta.clone(), mean.clone());
                match &mut graph.nodes[source].op {
                    Op::Conv {
                        weights,
                        bias,
                        out_channels,
                        act,
                        ..
                    } if act.is_empty() => {
                        let per_output = weights.len() / *out_channels;
                        for (output, factor) in factors.iter().enumerate() {
                            weights[output * per_output..(output + 1) * per_output]
                                .iter_mut()
                                .for_each(|w| *w *= factor);
                            bias[output] = (bias[output] - mean[output]) * factor + beta[output];
                        }
                        Some(source)
                    }
                    _ => None,
                }
            }
            (Op::Unary(steps), Some(source)) => {
                let steps = steps.clone();
                match &mut graph.nodes[source].op {
                    Op::Conv { act, .. } | Op::Binary { act, .. } | Op::Unary(act) => {
                        act.extend(steps);
                        Some(source)
                    }
                    _ => None,
                }
            }
            _ => None,
        };
        match fused {
            Some(source) => {
                graph.nodes[source].outputs[0] = graph.nodes[index].outputs[0];
                graph.nodes.remove(index);
            }
            None => index += 1,
        }
    }
    if let Some(node) = graph
        .nodes
        .iter()
        .find(|n| matches!(n.op, Op::BatchNormalization { .. }))
    {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: BatchNormalization that does not follow a Conv",
            node.name
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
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
        b.node("Clip", &["s"], &["y"], &[Attr::Float("max", 6.0)]);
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
}
