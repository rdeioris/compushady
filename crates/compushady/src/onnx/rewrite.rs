//! Big operators as small ones, for a `Runner`: the small ones have kernels on the GPU, and the
//! nodes around a big one can then be of the same island. Written as ONNX defines them, but of
//! operations that a session has where there is a choice.

use super::ElementType;
use super::cpu::{Attribute, Node};
use super::proto::{AttributeType, FLOAT};
use super::value::Array;
use crate::{Error, Result};

/// The start of the names of operators that only this file makes.
pub(crate) const OWN: &str = "compushady.";
/// Gives its input, which must be of floats: others would be computed with, and cut. With `wide`
/// those of 16 bits become float32.
pub(crate) const FLOATS: &str = "compushady.Floats";
/// Gives its first input, a list of integers that must be the second one: `what` says of what.
/// Most wrong shapes would broadcast, or have as many elements as the right one.
pub(crate) const SAME: &str = "compushady.Same";
/// The start of the names of the values between the nodes: no file may have one.
pub(crate) const INSIDE: &str = "\u{1}";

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
    let given = |name: &String| body.nodes.iter().any(|made| made.outputs.contains(name));
    let missing = |name: &&String| !name.is_empty() && !given(name);
    if node.outputs.iter().any(|name| missing(&name)) {
        return Err(body.invalid(format!("{} outputs, has not as many", node.outputs.len())));
    }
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

fn text(name: &str, text: impl Into<Vec<u8>>) -> Attribute {
    Attribute {
        text: text.into(),
        ..attribute(name, AttributeType::String)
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
            names.push(format!("{INSIDE}{}.{}", self.node.part_of, self.names));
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

    /// The value in the type that the first stage of a normalisation is computed in: `stash_type`.
    fn stashed(&mut self, value: &str) -> Result<String> {
        let to = self.int("stash_type")?.unwrap_or(FLOAT.into());
        let kind = i32::try_from(to).map(ElementType::from_onnx);
        if !kind.is_ok_and(ElementType::is_float) {
            return Err(self.invalid(format!("stash_type {to}")));
        }
        let value = self.op(FLOATS, &[value]);
        Ok(self.with("Cast", &[&value], vec![int("to", to)]))
    }

    /// An error if the first list is not the second.
    fn same(&mut self, what: &str, given: &str, wanted: &str) {
        self.with(SAME, &[given, wanted], vec![text("what", what)]);
    }

    /// One size of a shape, as a list. An error if there is no such dimension.
    fn size(&mut self, shape: &str, axis: i64) -> String {
        let axis = self.list(&[axis]);
        self.op("Gather", &[shape, &axis])
    }

    /// The value in a shape that is all known: a 0 is no element, and not the size it had there.
    fn shaped(&mut self, value: &str, shape: &str) -> String {
        self.with("Reshape", &[value, shape], vec![int("allowzero", 1)])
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

    /// Of a variance: the root of it and epsilon.
    fn deviation(&mut self, variance: &str) -> Result<String> {
        let epsilon = self.float("epsilon")?.unwrap_or(1e-5);
        let epsilon = self.number_like(epsilon, variance);
        let sum = self.op("Add", &[variance, &epsilon]);
        Ok(self.op("Sqrt", &[&sum]))
    }
}

/// The input as `[before the axis, from the axis on]`: a session reduces the last dimension of any
/// number of them. Gives the axis too.
fn lines(b: &mut Body, x: &str, shape: &str) -> Result<(String, i64)> {
    let axis = b.int("axis")?.unwrap_or(-1);
    // A Flatten takes one past the last.
    if axis >= 0 {
        b.size(shape, axis);
    }
    Ok(match axis {
        -1 => (x.to_string(), axis),
        _ => (b.with("Flatten", &[x], vec![int("axis", axis)]), axis),
    })
}

/// A scale and a bias broadcast to the input, and not the input to them.
fn as_large(b: &mut Body, y: &str, shape: &str) {
    let made = b.op("Shape", &[y]);
    b.same("a scale or bias makes the output", &made, shape);
}

fn layer_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.optional(2));
    let shape = b.op("Shape", &[&x]);
    let wide = b.stashed(&x)?;
    let (flat, axis) = lines(b, &wide, &shape)?;
    let (mean, rest, variance) = b.centred(&flat, &[-1]);
    let deviation = b.deviation(&variance)?;
    let inverse = b.op("Reciprocal", &[&deviation]);
    let normal = b.op("Mul", &[&rest, &inverse]);
    let normal = b.op("CastLike", &[&normal, &x]);
    let normal = b.shaped(&normal, &shape);
    let mut y = b.op("Mul", &[&normal, &scale]);
    if let Some(bias) = bias {
        y = b.op("Add", &[&y, &bias]);
    }
    as_large(b, &y, &shape);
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
                let value = b.shaped(&value, &kept);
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
    let (flat, _) = lines(b, &wide, &shape)?;
    let squares = b.op("Mul", &[&flat, &flat]);
    let mean = b.mean(&squares, &[-1]);
    let deviation = b.deviation(&mean)?;
    let normal = b.op("Div", &[&flat, &deviation]);
    let scale = b.op(FLOATS, &[&scale]);
    let normal = b.op("CastLike", &[&normal, &scale]);
    let normal = b.shaped(&normal, &shape);
    let y = b.op("Mul", &[&normal, &scale]);
    as_large(b, &y, &shape);
    b.give(0, &y);
    Ok(())
}

/// `value`, whose dimension 1 is of `count` channels, times and plus a number for each.
fn by_channel(b: &mut Body, value: &str, [scale, bias]: [&str; 2], count: &str) -> String {
    for (what, one_for_each) in [("the scale", scale), ("the bias", bias)] {
        let shape = b.op("Shape", &[one_for_each]);
        b.same(what, &shape, count);
    }
    let scale = b.unsqueezed(scale, 1);
    let bias = b.unsqueezed(bias, 1);
    let y = b.op("Mul", &[value, &scale]);
    b.op("Add", &[&y, &bias])
}

/// The number of elements of a channel. An error without a dimension for the channels.
fn of_a_channel(b: &mut Body, x: &str) -> String {
    let flat = b.with("Flatten", &[x], vec![int("axis", 2)]);
    let flat = b.op("Shape", &[&flat]);
    b.size(&flat, 1)
}

fn instance_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let shape = b.op("Shape", &[&x]);
    let each = of_a_channel(b, &x);
    // Without a third dimension every element would be less its own mean.
    b.size(&shape, 2);
    let (batch, channels) = (b.size(&shape, 0), b.size(&shape, 1));
    let lines = b.joined(&[&batch, &channels, &each]);
    let flat = b.op(FLOATS, &[&x]);
    let flat = b.shaped(&flat, &lines);
    let (_, rest, variance) = b.centred(&flat, &[-1]);
    let deviation = b.deviation(&variance)?;
    let normal = b.op("Div", &[&rest, &deviation]);
    let y = by_channel(b, &normal, [&scale, &bias], &channels);
    let y = b.shaped(&y, &shape);
    b.give(0, &y);
    Ok(())
}

fn group_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let count = b.positive("num_groups")?;
    let count = count.ok_or_else(|| b.invalid("no num_groups"))?;
    let shape = b.op("Shape", &[&x]);
    let each = of_a_channel(b, &x);
    let (batch, channels) = (b.size(&shape, 0), b.size(&shape, 1));
    let what = format!("channels that {count} groups do not divide");
    let (groups, of_group) = divided(b, &channels, count, &what);
    let of_group = b.op("Mul", &[&of_group, &each]);
    let lines = b.joined(&[&batch, &groups, &of_group]);
    // Before operator set 21 there is a scale for each group, and not for each channel.
    let by_group = b.node.opset < 21;
    let wide = match by_group {
        true => b.op(FLOATS, &[&x]),
        false => b.stashed(&x)?,
    };
    let flat = b.shaped(&wide, &lines);
    let (_, rest, variance) = b.centred(&flat, &[-1]);
    let deviation = b.deviation(&variance)?;
    let normal = b.op("Div", &[&rest, &deviation]);
    let mut normal = b.op("CastLike", &[&normal, &x]);
    if !by_group {
        let lines = b.joined(&[&batch, &channels, &each]);
        normal = b.shaped(&normal, &lines);
    }
    let count = if by_group { &groups } else { &channels };
    let y = by_channel(b, &normal, [&scale, &bias], count);
    let y = b.shaped(&y, &shape);
    b.give(0, &y);
    Ok(())
}

/// A size as so many parts and what each has, both as lists; an error, `what`, if it is none.
fn divided(b: &mut Body, size: &str, parts: i64, what: &str) -> (String, String) {
    let parts = b.list(&[parts]);
    let each = b.op("Div", &[size, &parts]);
    let whole = b.op("Mul", &[&each, &parts]);
    b.same(what, size, &whole);
    (parts, each)
}

fn mean_variance_normalization(b: &mut Body) -> Result<()> {
    let x = b.input(0)?;
    let axes = b.found("axes", AttributeType::Ints)?;
    let axes = axes.map_or(vec![0, 2, 3], |a| a.ints.clone());
    let epsilon = b.float("epsilon")?.unwrap_or(1e-9);
    let wide = b.with(FLOATS, &[&x], vec![int("wide", 1)]);
    let (_, rest, variance) = b.centred(&wide, &axes);
    let deviation = b.op("Sqrt", &[&variance]);
    let epsilon = b.number_like(epsilon, &deviation);
    let sum = b.op("Add", &[&deviation, &epsilon]);
    let y = b.op("Div", &[&rest, &sum]);
    let y = b.op("CastLike", &[&y, &x]);
    b.give(0, &y);
    Ok(())
}

/// A tensor that must have this many dimensions, or the run is an error.
fn of_rank(b: &mut Body, value: &str, rank: i64) -> String {
    let shape = b.op("Shape", &[value]);
    let (given, wanted) = (b.op("Shape", &[&shape]), b.list(&[rank]));
    b.same("the number of dimensions", &given, &wanted);
    value.to_string()
}

/// `[batch, length, heads * width]` as `[batch, length, heads, width]`.
fn unpacked(b: &mut Body, value: &str, heads: i64) -> String {
    let value = of_rank(b, value, 3);
    let (leading, all) = (b.sizes(&value, 0, Some(2)), b.sizes(&value, 2, None));
    let what = format!("a width that {heads} heads do not divide");
    let (heads, width) = divided(b, &all, heads, &what);
    let sizes = b.joined(&[&leading, &heads, &width]);
    b.shaped(&value, &sizes)
}

fn rotary_embedding(b: &mut Body) -> Result<()> {
    let (x, cos, sin) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let shape = b.op("Shape", &[&x]);
    let x = b.op(FLOATS, &[&x]);
    // [batch, length, heads, width] of a packed one, and [batch, heads, length, width].
    let (all, heads_at, length_at) = match b.int("num_heads")?.unwrap_or(0) {
        0 => (of_rank(b, &x, 4), 1, 2),
        heads if heads < 0 => return Err(b.invalid(format!("num_heads {heads}"))),
        heads => {
            let (given, packed) = (b.op("Shape", &[&shape]), b.list(&[3]));
            let what = text("what", "with num_heads the number of dimensions");
            let attributes = vec![what, ints("allowed", &[4])];
            b.with(SAME, &[&given, &packed], attributes);
            (unpacked(b, &x, heads), 2, 1)
        }
    };
    let width = b.int("rotary_embedding_dim")?.unwrap_or(0);
    if width < 0 || width % 2 != 0 {
        return Err(b.invalid(format!("rotary_embedding_dim {width}")));
    }
    let all_width = b.sizes(&all, -1, None);
    let (_, mut half) = divided(b, &all_width, 2, "an odd width");
    let slice = |b: &mut Body, value: &str, from: i64, to: i64, step: i64| {
        let (from, to, step) = (b.list(&[from]), b.list(&[to]), b.list(&[step]));
        let axis = b.list(&[-1]);
        b.op("Slice", &[value, &from, &to, &axis, &step])
    };
    let mut turned = all.clone();
    if width != 0 {
        turned = slice(b, &all, 0, width, 1);
        // A Slice gives what there is.
        let (given, wanted) = (b.sizes(&turned, -1, None), b.list(&[width]));
        b.same("a width for rotary_embedding_dim", &given, &wanted);
        half = b.list(&[width / 2]);
    }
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
    let positions = b.optional(3);
    let (batch, length) = (b.size(&shape, 0), b.size(&shape, length_at));
    let sizes = b.joined(&[&batch, &length, &half]);
    let angle = |b: &mut Body, cache: &str, what: &str| {
        let picked = match &positions {
            Some(positions) => {
                let cache = of_rank(b, cache, 2);
                b.op("Gather", &[&cache, positions])
            }
            None => cache.to_string(),
        };
        // Of a width, a length or a batch of 1 it would be read as if it were larger.
        let given = b.op("Shape", &[&picked]);
        b.same(what, &given, &sizes);
        b.unsqueezed(&picked, heads_at)
    };
    let (cos, sin) = (angle(b, &cos, "the cosines"), angle(b, &sin, "the sines"));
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
        out = b.shaped(&out, &sizes);
    }
    if width != 0 {
        let rest = slice(b, &all, width, i64::MAX, 1);
        out = b.with("Concat", &[&out, &rest], vec![int("axis", -1)]);
    }
    let y = b.shaped(&out, &shape);
    b.give(0, &y);
    Ok(())
}
