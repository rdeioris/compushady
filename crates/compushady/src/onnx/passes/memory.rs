//! Tensors that are never needed at the same time share a buffer.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet};

use crate::onnx::graph::{Graph, Op, ValueId};

/// Points `storage` (for every value, the value whose buffer it uses) of the values between the
/// nodes to the largest of those that take turns in one buffer. The inputs, the outputs and the
/// constants keep theirs: the caller reads and writes the first two between the runs.
pub(crate) fn share(graph: &Graph, storage: &mut [ValueId]) {
    let kept: HashSet<ValueId> = (graph.inputs.iter().chain(&graph.outputs))
        .map(|value| storage[*value])
        .collect();
    // The first and the last node that uses each buffer. A node reads and writes at once, so its
    // inputs and its output are all in use there.
    let mut lives: BTreeMap<ValueId, (usize, usize)> = BTreeMap::new();
    for (index, node) in graph.nodes.iter().enumerate() {
        if matches!(node.op, Op::Identity) {
            continue;
        }
        for value in node.inputs.iter().chain(&node.outputs) {
            let root = storage[*value];
            if graph.values[root].data.is_none() && !kept.contains(&root) {
                lives.entry(root).or_insert((index, index)).1 = index;
            }
        }
    }
    let size = |value: ValueId| graph.shape(value).iter().product::<usize>();
    // The largest first: each buffer is as large as the first value it gets.
    let mut order: Vec<ValueId> = lives.keys().copied().collect();
    order.sort_by_key(|value| (Reverse(size(*value)), lives[value]));
    let mut buffers: Vec<(ValueId, Vec<(usize, usize)>)> = Vec::new();
    let mut shared: HashMap<ValueId, ValueId> = HashMap::new();
    for value in order {
        let (first, last) = lives[&value];
        let free = buffers
            .iter_mut()
            .find(|(_, taken)| (taken.iter()).all(|(from, to)| last < *from || *to < first));
        match free {
            Some((owner, taken)) => {
                taken.push((first, last));
                shared.insert(value, *owner);
            }
            None => buffers.push((value, vec![(first, last)])),
        }
    }
    for root in storage.iter_mut() {
        if let Some(owner) = shared.get(root) {
            *root = *owner;
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::onnx::graph::{Graph, Op, lower};
    use crate::onnx::passes::prepare;
    use crate::onnx::proto::parse_model;
    use crate::onnx::testing::{Attr, ModelBuilder};

    fn prepared(b: &ModelBuilder) -> (Graph, Vec<usize>) {
        let mut graph = lower(&parse_model(&b.build()).unwrap()).unwrap();
        let storage = prepare(&mut graph, &[]).unwrap();
        (graph, storage)
    }

    fn id(graph: &Graph, name: &str) -> usize {
        graph.values.iter().position(|v| v.name == name).unwrap()
    }

    /// `count` average pools in a row, which nothing fuses: x -> v1 -> v2 -> .. -> y.
    fn chain(count: usize) -> ModelBuilder {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
        for index in 0..count {
            let from = if index == 0 {
                "x".to_string()
            } else {
                format!("v{index}")
            };
            let to = if index + 1 == count {
                "y".to_string()
            } else {
                format!("v{}", index + 1)
            };
            pool(&mut b, &from, &to);
        }
        b
    }

    fn pool(b: &mut ModelBuilder, from: &str, to: &str) {
        let attrs = [
            Attr::Ints("kernel_shape", &[3, 3]),
            Attr::Ints("pads", &[1, 1, 1, 1]),
        ];
        b.node("AveragePool", &[from], &[to], &attrs);
    }

    #[test]
    fn a_chain_takes_turns_in_two_buffers() {
        let (graph, storage) = prepared(&chain(6));
        let of = |name: &str| storage[id(&graph, name)];
        assert_ne!(of("v1"), of("v2"));
        assert_eq!([of("v3"), of("v5")], [of("v1"); 2]);
        assert_eq!(of("v4"), of("v2"));
        // The caller's own.
        assert_eq!(of("x"), id(&graph, "x"));
        assert_eq!(of("y"), id(&graph, "y"));
    }

    #[test]
    fn a_value_read_late_keeps_its_buffer_until_then() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
        pool(&mut b, "x", "early");
        // Read again below, through a Reshape and back, which move no data.
        b.ints("flat", &[2], &[1, 16])
            .ints("whole", &[4], &[1, 1, 4, 4]);
        b.node("Reshape", &["early", "flat"], &["f"], &[]);
        b.node("Reshape", &["f", "whole"], &["again"], &[]);
        pool(&mut b, "early", "a");
        pool(&mut b, "a", "b");
        pool(&mut b, "b", "c");
        b.node("Add", &["c", "again"], &["d"], &[]);
        pool(&mut b, "d", "e");
        pool(&mut b, "e", "y");
        let (graph, storage) = prepared(&b);
        let of = |name: &str| storage[id(&graph, name)];
        assert_eq!(of("early"), of("again"));
        for other in ["a", "b", "c", "d"] {
            assert_ne!(of("early"), of(other), "{other}");
        }
    }

    #[test]
    fn a_buffer_is_as_large_as_the_largest_value_in_it() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4]).output("y", &[1, 1, 4, 4]);
        b.floats("w", &[1, 1, 2, 2], &[1.0; 4]);
        let shrink = [
            Attr::Ints("kernel_shape", &[2, 2]),
            Attr::Ints("strides", &[2, 2]),
        ];
        let grow = [Attr::Ints("strides", &[2, 2])];
        // Two small values that are done before the large ones, and two that come after them.
        b.node("AveragePool", &["x"], &["small"], &shrink);
        pool(&mut b, "small", "small2");
        b.node("ConvTranspose", &["small2", "w"], &["large"], &grow);
        pool(&mut b, "large", "large2");
        b.node("AveragePool", &["large2"], &["small3"], &shrink);
        pool(&mut b, "small3", "small4");
        b.node("ConvTranspose", &["small4", "w"], &["y"], &grow);
        let (graph, storage) = prepared(&b);
        for value in 0..graph.values.len() {
            let owner = storage[value];
            assert_eq!(storage[owner], owner);
            let size = |v: usize| graph.shape(v).iter().product::<usize>();
            if graph
                .nodes
                .iter()
                .any(|n| n.inputs.contains(&value) || n.outputs.contains(&value))
            {
                assert!(size(value) <= size(owner));
            }
        }
        let of = |name: &str| storage[id(&graph, name)];
        assert_eq!(of("small"), id(&graph, "large"));
        assert_eq!(of("small3"), id(&graph, "large"));
    }

    #[test]
    fn an_output_read_by_a_later_node_and_constants_keep_their_buffers() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[1, 1, 4, 4])
            .output("middle", &[1, 1, 4, 4])
            .output("y", &[1, 1, 4, 4]);
        b.floats("k", &[1, 1, 4, 4], &[2.0; 16]);
        pool(&mut b, "x", "middle");
        b.node("Add", &["middle", "k"], &["a"], &[]);
        pool(&mut b, "a", "b");
        pool(&mut b, "b", "c");
        pool(&mut b, "c", "y");
        let (graph, storage) = prepared(&b);
        for own in ["x", "middle", "k", "y"] {
            let own = id(&graph, own);
            assert_eq!(storage.iter().filter(|root| **root == own).count(), 1);
        }
        assert_eq!(storage[id(&graph, "a")], storage[id(&graph, "c")]);
        assert!(!graph.nodes.iter().any(|n| matches!(n.op, Op::Identity)));
    }
}
