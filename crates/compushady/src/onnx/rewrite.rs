//! Big operators as small ones, for a `Runner`: the small ones have kernels on the GPU, and the
//! nodes around a big one can then be of the same island. Written as ONNX defines them, but of
//! operations that a session has where there is a choice.

use super::cpu::{Attribute, Node};
use super::proto::{AttributeType, FLOAT};
use super::value::Array;
use crate::{Error, Result};

/// The start of the names of operators that only this file makes.
pub(crate) const OWN: &str = "compushady.";

type Rewrite = fn(&mut Body) -> Result<()>;

fn rewrite(op: &str) -> Option<Rewrite> {
    Some(match op {
        "LayerNormalization" => layer_normalization,
        "RMSNormalization" => rms_normalization,
        "InstanceNormalization" => instance_normalization,
        "GroupNormalization" => group_normalization,
        "MeanVarianceNormalization" => mean_variance_normalization,
        "RotaryEmbedding" => rotary_embedding,
        _ => return None,
    })
}

/// Whether [`rewritten`] has another form of this operator.
pub(crate) fn knows(op: &str) -> bool {
    rewrite(op).is_some()
}

/// The nodes that do what a node does, or the node itself.
pub(crate) fn rewritten(node: Node) -> Result<Vec<Node>> {
    let Some(rewrite) = rewrite(&node.op) else {
        return Ok(vec![node]);
    };
    let mut body = Body {
        node: &node,
        names: 0,
        nodes: Vec::new(),
    };
    rewrite(&mut body)?;
    Ok(body.nodes)
}

fn attribute(name: &str, kind: AttributeType) -> Attribute {
    Attribute {
        name: name.into(),
        kind: kind as i32,
        float: 0.0,
        int: 0,
        floats: Vec::new(),
        ints: Vec::new(),
        text: Vec::new(),
        tensor: None,
        graph: None,
    }
}

fn int(name: &str, int: i64) -> Attribute {
    Attribute {
        int,
        ..attribute(name, AttributeType::Int)
    }
}

fn ints(name: &str, ints: &[i64]) -> Attribute {
    Attribute {
        ints: ints.to_vec(),
        ..attribute(name, AttributeType::Ints)
    }
}

/// The nodes in the place of one.
struct Body<'n> {
    node: &'n Node,
    names: usize,
    nodes: Vec<Node>,
}

impl Body<'_> {
    fn invalid(&self, what: impl std::fmt::Display) -> Error {
        Error::Value(what.to_string())
    }

    fn optional(&self, index: usize) -> Option<String> {
        let name = self.node.inputs.get(index);
        name.filter(|name| !name.is_empty()).cloned()
    }

    fn input(&self, index: usize) -> Result<String> {
        let missing = || self.invalid(format!("input {index} is missing"));
        self.optional(index).ok_or_else(missing)
    }

    fn wants(&self, output: usize) -> bool {
        let name = self.node.outputs.get(output);
        name.is_some_and(|name| !name.is_empty())
    }

    fn found(&self, name: &str, kind: AttributeType) -> Result<Option<&Attribute>> {
        let found = self.node.attributes.iter().find(|a| a.name == name);
        match found {
            Some(a) if a.kind != 0 && a.kind != kind as i32 => {
                Err(self.invalid(format!("attribute {name} is of type {}", a.kind)))
            }
            _ => Ok(found),
        }
    }

    fn int(&self, name: &str) -> Result<Option<i64>> {
        Ok(self.found(name, AttributeType::Int)?.map(|a| a.int))
    }

    fn float(&self, name: &str) -> Result<Option<f32>> {
        Ok(self.found(name, AttributeType::Float)?.map(|a| a.float))
    }

    /// An attribute that must be of 1 or more.
    fn positive(&self, name: &str) -> Result<Option<i64>> {
        match self.int(name)? {
            Some(other) if other < 1 => Err(self.invalid(format!("{name} {other}"))),
            found => Ok(found),
        }
    }

    /// Adds a node of as many outputs, and gives their names.
    fn node(
        &mut self,
        op: &str,
        inputs: &[&str],
        attributes: Vec<Attribute>,
        outputs: usize,
    ) -> Vec<String> {
        let mut names = Vec::new();
        for _ in 0..outputs {
            // No file has such a name, but for one made to: it is then written twice, an error.
            names.push(format!("\u{1}{}.{}", self.node.part_of, self.names));
            self.names += 1;
        }
        self.nodes.push(Node {
            name: self.node.name.clone(),
            op: op.into(),
            opset: self.node.opset,
            inputs: inputs.iter().map(|name| name.to_string()).collect(),
            outputs: names.clone(),
            attributes,
            part_of: self.node.part_of,
        });
        names
    }

    fn with(&mut self, op: &str, inputs: &[&str], attributes: Vec<Attribute>) -> String {
        self.node(op, inputs, attributes, 1).remove(0)
    }

    fn op(&mut self, op: &str, inputs: &[&str]) -> String {
        self.with(op, inputs, vec![])
    }

    /// Gives a value the name of an output, if it is wanted.
    fn give(&mut self, output: usize, value: &str) {
        if self.wants(output) {
            self.op("Identity", &[value]);
            let name = self.node.outputs[output].clone();
            self.nodes.last_mut().expect("just made").outputs = vec![name];
        }
    }

    fn constant(&mut self, array: Array) -> String {
        let value = Attribute {
            tensor: Some(array),
            ..attribute("value", AttributeType::Tensor)
        };
        self.with("Constant", &[], vec![value])
    }

    /// A list of integers.
    fn list(&mut self, ints: &[i64]) -> String {
        self.constant(Array::new(&[ints.len()], ints).expect("as many as its shape says"))
    }

    fn number(&mut self, value: f32) -> String {
        self.constant(Array::new(&[], &[value]).expect("one"))
    }

    /// A number of the type of `like`.
    fn number_like(&mut self, value: f32, like: &str) -> String {
        let number = self.number(value);
        self.op("CastLike", &[&number, like])
    }

    /// The type that the first stage of a normalisation is computed in: `stash_type`.
    fn stashed(&mut self, value: &str) -> Result<String> {
        let to = self.int("stash_type")?.unwrap_or(FLOAT.into());
        Ok(self.with("Cast", &[value], vec![int("to", to)]))
    }

    /// Dimensions `start` to `end`.
    fn sizes(&mut self, of: &str, start: i64, end: Option<i64>) -> String {
        let end = end.map(|end| int("end", end));
        let attributes = [int("start", start)].into_iter().chain(end).collect();
        self.with("Shape", &[of], attributes)
    }

    fn joined(&mut self, lists: &[&str]) -> String {
        self.with("Concat", lists, vec![int("axis", 0)])
    }

    /// The mean over the last dimension, which is kept with a size of 1.
    fn mean(&mut self, value: &str, axes: &[i64]) -> String {
        if self.node.opset < 18 {
            return self.with("ReduceMean", &[value], vec![ints("axes", axes)]);
        }
        let axes = self.list(axes);
        self.op("ReduceMean", &[value, &axes])
    }

    fn unsqueezed(&mut self, value: &str, axis: i64) -> String {
        if self.node.opset < 13 {
            return self.with("Unsqueeze", &[value], vec![ints("axes", &[axis])]);
        }
        let axis = self.list(&[axis]);
        self.op("Unsqueeze", &[value, &axis])
    }

    /// `value` less its mean over the axes, and the mean of the squares of that.
    fn centred(&mut self, value: &str, axes: &[i64]) -> (String, String, String) {
        let mean = self.mean(value, axes);
        let rest = self.op("Sub", &[value, &mean]);
        let squares = self.op("Mul", &[&rest, &rest]);
        let variance = self.mean(&squares, axes);
        (mean, rest, variance)
    }

    /// Of a variance: one by the root of it and epsilon.
    fn inverse_deviation(&mut self, variance: &str) -> Result<String> {
        let epsilon = self.float("epsilon")?.unwrap_or(1e-5);
        let epsilon = self.number_like(epsilon, variance);
        let sum = self.op("Add", &[variance, &epsilon]);
        let deviation = self.op("Sqrt", &[&sum]);
        Ok(self.op("Reciprocal", &[&deviation]))
    }
}

/// The input as `[before the axis, from the axis on]`: a session reduces the last dimension of any
/// number of them.
fn lines(b: &mut Body, x: &str) -> Result<(String, i64)> {
    let axis = b.int("axis")?.unwrap_or(-1);
    Ok(match axis {
        -1 => (x.to_string(), axis),
        _ => (b.with("Flatten", &[x], vec![int("axis", axis)]), axis),
    })
}

fn layer_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.optional(2));
    let shape = b.op("Shape", &[&x]);
    let wide = b.stashed(&x)?;
    let (flat, axis) = lines(b, &wide)?;
    let (mean, rest, variance) = b.centred(&flat, &[-1]);
    let inverse = b.inverse_deviation(&variance)?;
    let normal = b.op("Mul", &[&rest, &inverse]);
    let normal = b.op("CastLike", &[&normal, &x]);
    let normal = b.op("Reshape", &[&normal, &shape]);
    let mut y = b.op("Mul", &[&normal, &scale]);
    if let Some(bias) = bias {
        y = b.op("Add", &[&y, &bias]);
    }
    // A scale or bias that is larger than the input is an error here.
    let y = b.op("Reshape", &[&y, &shape]);
    b.give(0, &y);
    if b.wants(1) || b.wants(2) {
        let before = b.sizes(&x, 0, Some(axis));
        let after = b.sizes(&x, axis, None);
        let ones = b.op("Shape", &[&after]);
        let one = Attribute {
            tensor: Some(Array::new(&[1], &[1i64])?),
            ..attribute("value", AttributeType::Tensor)
        };
        let ones = b.with("ConstantOfShape", &[&ones], vec![one]);
        let kept = b.joined(&[&before, &ones]);
        for (output, value) in [(1, mean), (2, inverse)] {
            if b.wants(output) {
                let value = b.op("Reshape", &[&value, &kept]);
                b.give(output, &value);
            }
        }
    }
    Ok(())
}

fn rms_normalization(b: &mut Body) -> Result<()> {
    let (x, scale) = (b.input(0)?, b.input(1)?);
    let shape = b.op("Shape", &[&x]);
    let wide = b.stashed(&x)?;
    let (flat, _) = lines(b, &wide)?;
    let squares = b.op("Mul", &[&flat, &flat]);
    let mean = b.mean(&squares, &[-1]);
    let inverse = b.inverse_deviation(&mean)?;
    let normal = b.op("Mul", &[&flat, &inverse]);
    let normal = b.op("CastLike", &[&normal, &scale]);
    let normal = b.op("Reshape", &[&normal, &shape]);
    let y = b.op("Mul", &[&normal, &scale]);
    let y = b.op("Reshape", &[&y, &shape]);
    b.give(0, &y);
    Ok(())
}

/// `value`, whose dimension 1 is of channels, times and plus a number for each.
fn by_channel(b: &mut Body, value: &str, scale: &str, bias: &str) -> String {
    let scale = b.unsqueezed(scale, 1);
    let bias = b.unsqueezed(bias, 1);
    let y = b.op("Mul", &[value, &scale]);
    b.op("Add", &[&y, &bias])
}

fn instance_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let shape = b.op("Shape", &[&x]);
    let lines = b.list(&[0, 0, -1]);
    let flat = b.op("Reshape", &[&x, &lines]);
    let (_, rest, variance) = b.centred(&flat, &[-1]);
    let inverse = b.inverse_deviation(&variance)?;
    let normal = b.op("Mul", &[&rest, &inverse]);
    let y = by_channel(b, &normal, &scale, &bias);
    let y = b.op("Reshape", &[&y, &shape]);
    b.give(0, &y);
    Ok(())
}

fn group_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let groups = b.positive("num_groups")?;
    let groups = groups.ok_or_else(|| b.invalid("no num_groups"))?;
    let shape = b.op("Shape", &[&x]);
    let own = b.node.opset < 21;
    let wide = match own {
        true => x.clone(),
        false => b.stashed(&x)?,
    };
    let lines = b.list(&[0, groups, -1]);
    let flat = b.op("Reshape", &[&wide, &lines]);
    let (_, rest, variance) = b.centred(&flat, &[-1]);
    let inverse = b.inverse_deviation(&variance)?;
    let normal = b.op("Mul", &[&rest, &inverse]);
    let mut normal = b.op("CastLike", &[&normal, &x]);
    // Before operator set 21 there is a scale for each group, and not for each channel.
    if !own {
        let leading = b.sizes(&x, 0, Some(2));
        let rest = b.list(&[-1]);
        let channels = b.joined(&[&leading, &rest]);
        normal = b.op("Reshape", &[&normal, &channels]);
    }
    let y = by_channel(b, &normal, &scale, &bias);
    let y = b.op("Reshape", &[&y, &shape]);
    b.give(0, &y);
    Ok(())
}

fn mean_variance_normalization(b: &mut Body) -> Result<()> {
    let x = b.input(0)?;
    let axes = b.found("axes", AttributeType::Ints)?;
    let axes = axes.map_or(vec![0, 2, 3], |a| a.ints.clone());
    let epsilon = b.float("epsilon")?.unwrap_or(1e-9);
    let (_, rest, variance) = b.centred(&x, &axes);
    let deviation = b.op("Sqrt", &[&variance]);
    let epsilon = b.number_like(epsilon, &deviation);
    let sum = b.op("Add", &[&deviation, &epsilon]);
    let y = b.op("Div", &[&rest, &sum]);
    b.give(0, &y);
    Ok(())
}

/// A tensor that must have this many dimensions, or the run is an error.
fn of_rank(b: &mut Body, value: &str, rank: i64) -> String {
    let same: Vec<i64> = (0..rank).collect();
    b.with("Transpose", &[value], vec![ints("perm", &same)])
}

/// `[batch, length, heads * width]` as `[batch, length, heads, width]`.
fn unpacked(b: &mut Body, value: &str, heads: i64) -> String {
    let value = of_rank(b, value, 3);
    let sizes = b.list(&[0, 0, heads, -1]);
    b.op("Reshape", &[&value, &sizes])
}

fn rotary_embedding(b: &mut Body) -> Result<()> {
    let (x, cos, sin) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let shape = b.op("Shape", &[&x]);
    // [batch, length, heads, width] of a packed one, and [batch, heads, length, width].
    let (all, heads_at) = match b.positive("num_heads")? {
        Some(heads) => (unpacked(b, &x, heads), 2),
        None => (of_rank(b, &x, 4), 1),
    };
    let width = b.int("rotary_embedding_dim")?.unwrap_or(0);
    if width < 0 || width % 2 != 0 {
        return Err(b.invalid(format!("rotary_embedding_dim {width}")));
    }
    let slice = |b: &mut Body, value: &str, from: i64, to: i64, step: i64| {
        let (from, to, step) = (b.list(&[from]), b.list(&[to]), b.list(&[step]));
        let axis = b.list(&[-1]);
        b.op("Slice", &[value, &from, &to, &axis, &step])
    };
    let turned = match width {
        0 => all.clone(),
        _ => slice(b, &all, 0, width, 1),
    };
    let interleaved = b.int("interleaved")?.unwrap_or(0) != 0;
    let (first, second) = if interleaved {
        (
            slice(b, &turned, 0, i64::MAX, 2),
            slice(b, &turned, 1, i64::MAX, 2),
        )
    } else {
        let halves = b.node(
            "Split",
            &[&turned],
            vec![int("axis", -1), int("num_outputs", 2)],
            2,
        );
        (halves[0].clone(), halves[1].clone())
    };
    let half = b.sizes(&second, -1, None);
    let positions = b.optional(3);
    let angle = |b: &mut Body, cache: &str| {
        let picked = match &positions {
            Some(positions) => {
                let cache = of_rank(b, cache, 2);
                b.op("Gather", &[&cache, positions])
            }
            None => cache.to_string(),
        };
        // An error if it is not of this width: one of 1 would be read as if it were.
        let leading = b.sizes(&picked, 0, Some(2));
        let sizes = b.joined(&[&leading, &half]);
        let picked = b.op("Reshape", &[&picked, &sizes]);
        b.unsqueezed(&picked, heads_at)
    };
    let (cos, sin) = (angle(b, &cos), angle(b, &sin));
    let mix = |b: &mut Body, op: &str, [a, x, c, y]: [&str; 4]| {
        let (left, right) = (b.op("Mul", &[a, x]), b.op("Mul", &[c, y]));
        b.op(op, &[&left, &right])
    };
    let mut real = mix(b, "Sub", [&cos, &first, &sin, &second]);
    let mut imaginary = mix(b, "Add", [&sin, &first, &cos, &second]);
    if interleaved {
        real = b.unsqueezed(&real, -1);
        imaginary = b.unsqueezed(&imaginary, -1);
    }
    let mut out = b.with("Concat", &[&real, &imaginary], vec![int("axis", -1)]);
    if interleaved {
        let sizes = b.op("Shape", &[&turned]);
        out = b.op("Reshape", &[&out, &sizes]);
    }
    if width != 0 {
        let rest = slice(b, &all, width, i64::MAX, 1);
        out = b.with("Concat", &[&out, &rest], vec![int("axis", -1)]);
    }
    let y = b.op("Reshape", &[&out, &shape]);
    b.give(0, &y);
    Ok(())
}
