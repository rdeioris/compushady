//! Big operators as small ones, for a `Runner`: the small ones have kernels on the GPU, and the
//! nodes around a big one can then be of the same island. Written as ONNX defines them, but of
//! operations that a session has where there is a choice.

use std::cell::Cell;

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
/// Gives what the masks of an Attention add to its scores: `cpu::attention` says of what, and how.
pub(crate) const ATTENTION_BIAS: &str = "compushady.AttentionBias";
/// The start of the names of the values between the nodes: no file may have one.
pub(crate) const INSIDE: &str = "\u{1}";

/// A name that no file may have, and no other value of the model has.
pub(crate) fn own_name(names: &Cell<usize>) -> String {
    let number = names.get();
    names.set(number + 1);
    format!("{INSIDE}{number}")
}

/// A message with the names of the file in the place of ours. Names are quoted in all of them.
pub(crate) fn told(what: &str) -> String {
    let ours = format!("{INSIDE:?}");
    let ours = ours.trim_end_matches('"');
    let mut told = String::new();
    let mut rest = what;
    while let Some(at) = rest.find(ours) {
        told += &rest[..at];
        rest = rest[at + ours.len()..].trim_start_matches(|c: char| c.is_ascii_digit());
        // The name of a value in a function is after the number of the call.
        if let Some(name) = rest.strip_prefix('.') {
            told.push('"');
            rest = name;
        } else {
            told += "a value inside of it";
            rest = rest.strip_prefix('"').unwrap_or(rest);
        }
    }
    told + rest
}

type Rewrite = fn(&mut Body) -> Result<()>;

fn rewrite(op: &str) -> Option<Rewrite> {
    Some(match op {
        "LayerNormalization" => layer_normalization,
        "RMSNormalization" => rms_normalization,
        "InstanceNormalization" => instance_normalization,
        "GroupNormalization" => group_normalization,
        "MeanVarianceNormalization" => mean_variance_normalization,
        "RotaryEmbedding" => rotary_embedding,
        "Attention" => attention,
        _ => return None,
    })
}

/// Whether [`rewritten`] has another form of this operator.
pub(crate) fn knows(op: &str) -> bool {
    rewrite(op).is_some()
}

/// The nodes that do what a node does, or the node itself.
/// `names` counts the names given in this model.
pub(crate) fn rewritten(node: Node, names: &Cell<usize>) -> Result<Vec<Node>> {
    let Some(rewrite) = rewrite(&node.op) else {
        return Ok(vec![node]);
    };
    let mut body = Body {
        node: &node,
        names,
        nodes: Vec::new(),
    };
    rewrite(&mut body)?;
    let given = |name: &String| body.nodes.iter().any(|made| made.outputs.contains(name));
    let missing = |name: &&String| !name.is_empty() && !given(name);
    if node.outputs.iter().any(|name| missing(&name)) {
        return Err(invalid(format!(
            "{} outputs, has not as many",
            node.outputs.len()
        )));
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
    names: &'n Cell<usize>,
    nodes: Vec<Node>,
}

fn invalid(what: impl std::fmt::Display) -> Error {
    Error::Value(what.to_string())
}

impl Body<'_> {
    fn optional(&self, index: usize) -> Option<String> {
        let name = self.node.inputs.get(index);
        name.filter(|name| !name.is_empty()).cloned()
    }

    fn input(&self, index: usize) -> Result<String> {
        let missing = || invalid(format!("input {index} is missing"));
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
                Err(invalid(format!("attribute {name} is of type {}", a.kind)))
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
            Some(other) if other < 1 => Err(invalid(format!("{name} {other}"))),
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
            names.push(own_name(self.names));
        }
        self.nodes.push(Node {
            name: self.node.name.clone(),
            op: op.into(),
            opset: self.node.opset,
            inputs: inputs.iter().map(|name| name.to_string()).collect(),
            outputs: names.clone(),
            attributes,
            part_of: self.node.part_of,
            file_op: self.node.file_op.clone(),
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
            return Err(invalid(format!("stash_type {to}")));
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
        // A session knows the attributes of a Shape from operator set 15 on, and a Slice with
        // inputs from 10 on.
        if (10..15).contains(&self.node.opset) {
            let shape = self.op("Shape", &[of]);
            let (start, end) = (self.list(&[start]), self.list(&[end.unwrap_or(i64::MAX)]));
            return self.op("Slice", &[&shape, &start, &end]);
        }
        let end = end.map(|end| int("end", end));
        let attributes = [int("start", start)].into_iter().chain(end).collect();
        self.with("Shape", &[of], attributes)
    }

    fn joined(&mut self, lists: &[&str]) -> String {
        self.with("Concat", lists, vec![int("axis", 0)])
    }

    /// The mean over the axes of all the steps, which are kept with a size of 1: over those of the
    /// first step, then of these means over those of the next. They are of as many numbers each, so
    /// it is the mean of all. One thread of the GPU walks what one mean of one step is made of: with
    /// two steps that is less, more threads share the work, and the sums are shorter and so closer.
    fn mean(&mut self, value: &str, steps: &[&[i64]]) -> String {
        let mut mean = value.to_string();
        for axes in steps {
            mean = if self.node.opset < 18 {
                self.with("ReduceMean", &[&mean], vec![ints("axes", axes)])
            } else {
                let axes = self.list(axes);
                self.op("ReduceMean", &[&mean, &axes])
            };
        }
        mean
    }

    fn unsqueezed(&mut self, value: &str, axes: &[i64]) -> String {
        if self.node.opset < 13 {
            return self.with("Unsqueeze", &[value], vec![ints("axes", axes)]);
        }
        let axes = self.list(axes);
        self.op("Unsqueeze", &[value, &axes])
    }

    /// The input in floats of 32 bits or more: the largest of float16 is 65504, which the squares
    /// of most images are above.
    fn wide(&mut self, value: &str) -> String {
        self.with(FLOATS, &[value], vec![int("wide", 1)])
    }

    /// The mean of `value` as `mean` takes it, `value` less that, and the mean of the squares of
    /// that.
    fn centred(&mut self, value: &str, steps: &[&[i64]]) -> (String, String, String) {
        let mean = self.mean(value, steps);
        let rest = self.op("Sub", &[value, &mean]);
        // Twice: a mean in 32 bits is off by a rounding. Of numbers that are all the same that is
        // all there is left, and the division by their deviation would make it up to 1.
        let left = self.mean(&rest, steps);
        let rest = self.op("Sub", &[&rest, &left]);
        let squares = self.op("Mul", &[&rest, &rest]);
        let variance = self.mean(&squares, steps);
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

/// The steps of a mean over the last two dimensions, and over the last one.
const LAST_TWO: &[&[i64]] = &[&[-1], &[-2]];
const LAST: &[&[i64]] = &[&[-1]];

/// The input as `[before the axis, its size, after it]`, with the steps of a mean from the axis on,
/// and the axis. With an axis of -1 it is the input as it is. A positive one can be the last too, but
/// that is not known here: it only takes a step more.
fn lines(b: &mut Body, x: &str, shape: &str) -> Result<(String, &'static [&'static [i64]], i64)> {
    let axis = b.int("axis")?.unwrap_or(-1);
    if axis == -1 {
        return Ok((x.to_string(), LAST, axis));
    }
    let around = |b: &mut Body, axis: i64, side: i64| {
        let flat = b.with("Flatten", &[x], vec![int("axis", axis)]);
        let flat = b.op("Shape", &[&flat]);
        b.size(&flat, side)
    };
    let before = around(b, axis, 0);
    // Here one past the last is an error, which a Flatten takes.
    let size = b.size(shape, axis);
    let after = around(b, axis + 1, 1);
    let lines = b.joined(&[&before, &size, &after]);
    Ok((b.shaped(x, &lines), LAST_TWO, axis))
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
    let (flat, steps, axis) = lines(b, &wide, &shape)?;
    let (mean, rest, variance) = b.centred(&flat, steps);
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
    let (flat, steps, _) = lines(b, &wide, &shape)?;
    let squares = b.op("Mul", &[&flat, &flat]);
    let mean = b.mean(&squares, steps);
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

/// `value`, of four dimensions, times and plus a number for each of the `count` of dimension 1.
fn by_channel(b: &mut Body, value: &str, [scale, bias]: [&str; 2], count: &str) -> String {
    for (what, one_for_each) in [("the scale", scale), ("the bias", bias)] {
        let shape = b.op("Shape", &[one_for_each]);
        b.same(what, &shape, count);
    }
    let scale = b.unsqueezed(scale, &[1, 2]);
    let bias = b.unsqueezed(bias, &[1, 2]);
    let y = b.op("Mul", &[value, &scale]);
    b.op("Add", &[&y, &bias])
}

/// The elements of a channel as two sizes, the first dimension after the channels and the rest: of
/// one that is not there, 1.
fn of_a_channel(b: &mut Body, x: &str, shape: &str) -> (String, String) {
    let one = b.list(&[1]);
    let longer = b.joined(&[shape, &one]);
    let flat = b.shaped(x, &longer);
    let flat = b.with("Flatten", &[&flat], vec![int("axis", 3)]);
    let flat = b.op("Shape", &[&flat]);
    (b.size(&longer, 2), b.size(&flat, 1))
}

fn instance_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let shape = b.op("Shape", &[&x]);
    // Without a third dimension every element would be less its own mean.
    b.size(&shape, 2);
    let (batch, channels) = (b.size(&shape, 0), b.size(&shape, 1));
    let (first, others) = of_a_channel(b, &x, &shape);
    let lines = b.joined(&[&batch, &channels, &first, &others]);
    let wide = b.wide(&x);
    let flat = b.shaped(&wide, &lines);
    let (_, rest, variance) = b.centred(&flat, LAST_TWO);
    let deviation = b.deviation(&variance)?;
    let normal = b.op("Div", &[&rest, &deviation]);
    let normal = b.op("CastLike", &[&normal, &x]);
    let y = by_channel(b, &normal, [&scale, &bias], &channels);
    let y = b.shaped(&y, &shape);
    b.give(0, &y);
    Ok(())
}

fn group_normalization(b: &mut Body) -> Result<()> {
    let (x, scale, bias) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let count = b.positive("num_groups")?;
    let count = count.ok_or_else(|| invalid("no num_groups"))?;
    let shape = b.op("Shape", &[&x]);
    let (batch, channels) = (b.size(&shape, 0), b.size(&shape, 1));
    let (first, others) = of_a_channel(b, &x, &shape);
    let what = format!("channels that {count} groups do not divide");
    let (groups, of_group) = divided(b, &channels, count, &what);
    let of_group = b.op("Mul", &[&of_group, &first]);
    let lines = b.joined(&[&batch, &groups, &of_group, &others]);
    // Before operator set 21 there is a scale for each group, and not for each channel.
    let by_group = b.node.opset < 21;
    let wide = match by_group {
        true => b.wide(&x),
        false => b.stashed(&x)?,
    };
    let flat = b.shaped(&wide, &lines);
    let (_, rest, variance) = b.centred(&flat, LAST_TWO);
    let deviation = b.deviation(&variance)?;
    let normal = b.op("Div", &[&rest, &deviation]);
    let mut normal = b.op("CastLike", &[&normal, &x]);
    if !by_group {
        let lines = b.joined(&[&batch, &channels, &first, &others]);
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
    let wide = b.wide(&x);
    // In one step: the 1e-9 here hides less than the epsilon of the others. Of 224x224 numbers that
    // are all 1000.1 two steps leave enough to become 0.3.
    let (_, rest, variance) = b.centred(&wide, &[&axes]);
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
        heads if heads < 0 => return Err(invalid(format!("num_heads {heads}"))),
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
        return Err(invalid(format!("rotary_embedding_dim {width}")));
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
        b.unsqueezed(&picked, &[heads_at])
    };
    let (cos, sin) = (angle(b, &cos, "the cosines"), angle(b, &sin, "the sines"));
    let mix = |b: &mut Body, op: &str, [a, x, c, y]: [&str; 4]| {
        let (left, right) = (b.op("Mul", &[a, x]), b.op("Mul", &[c, y]));
        b.op(op, &[&left, &right])
    };
    let mut real = mix(b, "Sub", [&cos, &first, &sin, &second]);
    let mut imaginary = mix(b, "Add", [&sin, &first, &cos, &second]);
    if interleaved {
        real = b.unsqueezed(&real, &[-1]);
        imaginary = b.unsqueezed(&imaginary, &[-1]);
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

/// `[batch, heads, length, width]` of an input that is packed if there is a number of heads.
fn by_heads(b: &mut Body, value: &str, heads: Option<i64>) -> String {
    match heads {
        Some(heads) => {
            let value = unpacked(b, value, heads);
            b.with("Transpose", &[&value], vec![ints("perm", &[0, 2, 1, 3])])
        }
        None => of_rank(b, value, 4),
    }
}

/// An error if two tensors differ in dimensions `start` to `end`.
fn alike(b: &mut Body, what: &str, [given, wanted]: [&str; 2], start: i64, end: Option<i64>) {
    let (given, wanted) = (b.sizes(given, start, end), b.sizes(wanted, start, end));
    b.same(what, &given, &wanted);
}

fn attention(b: &mut Body) -> Result<()> {
    let (q, k, v) = (b.input(0)?, b.input(1)?, b.input(2)?);
    let (mask, lengths) = (b.optional(3), b.optional(6));
    let past = match (b.optional(4), b.optional(5)) {
        (Some(key), Some(value)) => Some((key, value)),
        (None, None) => None,
        _ => return Err(invalid("one of past_key and past_value without the other")),
    };
    if past.is_some() && lengths.is_some() {
        return Err(invalid("nonpad_kv_seqlen with a past"));
    }
    let not_multiple = "heads of queries that are no multiple of those of the keys";
    let heads = match (b.positive("q_num_heads")?, b.positive("kv_num_heads")?) {
        (Some(q), Some(kv)) if q % kv == 0 => Some((q, kv)),
        (Some(q), Some(kv)) => return Err(invalid(format!("{not_multiple}: {q} and {kv}"))),
        (None, None) => None,
        _ => {
            return Err(invalid(
                "one of q_num_heads and kv_num_heads without the other",
            ));
        }
    };
    let causal = b.int("is_causal")?.unwrap_or(0);
    let left = b.int("left_window_size")?.unwrap_or(-1);
    let right = b.int("right_window_size")?.unwrap_or(-1);
    let mode = b.int("qk_matmul_output_mode")?.unwrap_or(0);
    let precision = b.int("softmax_precision")?;
    for (name, value, fits) in [
        ("is_causal", causal, (0..=1).contains(&causal)),
        ("left_window_size", left, left >= -1),
        ("right_window_size", right, right >= -1),
        ("qk_matmul_output_mode", mode, (0..=3).contains(&mode)),
    ] {
        if !fits {
            return Err(invalid(format!("{name} {value}")));
        }
    }
    if let Some(to) = precision.filter(|to| ![1, 10, 11, 16].contains(to)) {
        return Err(invalid(format!("softmax_precision {to}")));
    }

    let floats = b.op(FLOATS, &[&q]);
    let query = by_heads(b, &floats, heads.map(|h| h.0));
    let mut key = by_heads(b, &k, heads.map(|h| h.1));
    let floats = b.op(FLOATS, &[&v]);
    let mut value = by_heads(b, &floats, heads.map(|h| h.1));
    // Most of these would broadcast, or be right again with the past before them.
    alike(b, "the batches of the keys", [&key, &query], 0, Some(1));
    alike(b, "the width of the keys", [&key, &query], 3, None);
    let sizes = "batches, heads and length of the values";
    alike(b, sizes, [&value, &key], 0, Some(3));
    if let Some((past_key, past_value)) = &past {
        let sizes = "batches, heads and length of the past values";
        alike(b, sizes, [past_value, past_key], 0, Some(3));
        key = b.with("Concat", &[past_key, &key], vec![int("axis", 2)]);
        value = b.with("Concat", &[past_value, &value], vec![int("axis", 2)]);
    }
    b.give(1, &key);
    b.give(2, &value);

    // Queries that share a key: [batch, key heads, sharing, length, width], times keys of
    // [batch, key heads, 1, length, width].
    let shared = heads.is_none_or(|(q, kv)| q != kv);
    // Both shapes are made before the bias. After it, a list from before it would be data to join,
    // which the GPU does, and a shape has to be known.
    let apart = shared.then(|| {
        let batch = b.sizes(&query, 0, Some(1));
        let heads = b.sizes(&query, 1, Some(2));
        let key_heads = b.sizes(&key, 1, Some(2));
        let sharing = b.op("Div", &[&heads, &key_heads]);
        let whole = b.op("Mul", &[&sharing, &key_heads]);
        b.same(not_multiple, &heads, &whole);
        let leading = b.joined(&[&batch, &key_heads, &sharing]);
        let rest = b.sizes(&query, 2, None);
        let of_queries = b.joined(&[&leading, &rest]);
        let (length, keys) = (b.sizes(&query, 2, Some(3)), b.sizes(&key, 2, Some(3)));
        let of_scores = b.joined(&[&leading, &length, &keys]);
        (b.shaped(&query, &of_queries), of_scores)
    });
    let together = |b: &mut Body, value: &str| match shared {
        true => b.unsqueezed(value, &[2]),
        false => value.to_string(),
    };
    // A product of the two, with the heads of the queries again.
    let by_query = |b: &mut Body, product: &str| match shared {
        true => {
            let leading = b.sizes(&query, 0, Some(3));
            let last = b.sizes(product, -1, None);
            let sizes = b.joined(&[&leading, &last]);
            b.shaped(product, &sizes)
        }
        false => product.to_string(),
    };

    // In 32 bits first, whatever the queries are: so ONNX has it.
    let scale = match b.float("scale")? {
        Some(scale) => b.number(scale.sqrt()),
        None => {
            let width = b.sizes(&query, 3, None);
            let width = b.with("Cast", &[&width], vec![int("to", FLOAT.into())]);
            let root = b.op("Sqrt", &[&width]);
            let one = b.number(1.0);
            let scale = b.op("Div", &[&one, &root]);
            b.op("Sqrt", &[&scale])
        }
    };
    let scale = b.op("CastLike", &[&scale, &q]);

    // The bias before the rest: it is of the CPU, and what follows can be one island.
    let bounded = left != -1 || right != -1;
    let whole_sum = mode == 2 && b.wants(3);
    let bias = (mask.is_some() || causal == 1 || bounded || lengths.is_some()).then(|| {
        let query_shape = b.op("Shape", &[&query]);
        let key_shape = b.op("Shape", &[&key]);
        let past_shape = past.as_ref().map(|(key, _)| b.op("Shape", &[key]));
        let inputs = [
            &query_shape,
            &key_shape,
            mask.as_deref().unwrap_or_default(),
            past_shape.as_deref().unwrap_or_default(),
            lengths.as_deref().unwrap_or_default(),
            &scale,
        ];
        let attributes = vec![
            int("is_causal", causal),
            int("left_window_size", left),
            int("right_window_size", right),
        ];
        let outputs = if whole_sum { 3 } else { 2 };
        b.node(ATTENTION_BIAS, &inputs, attributes, outputs)
    });

    let queries = apart.as_ref().map_or(&query, |(queries, _)| queries);
    let queries = b.op("Mul", &[queries, &scale]);
    let keys = b.with("Transpose", &[&key], vec![ints("perm", &[0, 1, 3, 2])]);
    let keys = b.op("Mul", &[&keys, &scale]);
    let keys = together(b, &keys);
    let scores = b.op("MatMul", &[&queries, &keys]);
    let mut scores = by_query(b, &scores);
    if mode == 0 {
        b.give(3, &scores);
    }
    let cap = b.float("softcap")?.unwrap_or(0.0);
    if cap != 0.0 {
        let cap = b.number_like(cap, &scores);
        let part = b.op("Div", &[&scores, &cap]);
        let part = b.op("Tanh", &[&part]);
        scores = b.op("Mul", &[&part, &cap]);
    }
    if mode == 1 {
        b.give(3, &scores);
    }
    if mode == 2 {
        let whole = match &bias {
            Some(bias) if whole_sum => b.op("Add", &[&scores, &bias[2]]),
            _ => scores.clone(),
        };
        b.give(3, &whole);
    }
    if let Some(bias) = &bias {
        scores = b.op("Add", &[&scores, &bias[0]]);
    }
    if let Some(to) = precision {
        scores = b.with("Cast", &[&scores], vec![int("to", to)]);
    }
    let mut parts = b.with("Softmax", &[&scores], vec![int("axis", -1)]);
    if precision.is_some() {
        parts = b.op("CastLike", &[&parts, &q]);
    }
    // Of the causal mask alone every query sees a key.
    if let Some(bias) = &bias
        && (mask.is_some() || bounded || lengths.is_some())
    {
        let zero = b.number_like(0.0, &parts);
        parts = b.op("Where", &[&bias[1], &parts, &zero]);
    }
    if mode == 3 {
        b.give(3, &parts);
    }
    if let Some((_, of_scores)) = &apart {
        parts = b.shaped(&parts, of_scores);
    }
    let values = b.op("CastLike", &[&value, &q]);
    let values = together(b, &values);
    let y = b.op("MatMul", &[&parts, &values]);
    let mut y = by_query(b, &y);
    if let Some((heads, _)) = heads {
        y = b.with("Transpose", &[&y], vec![ints("perm", &[0, 2, 1, 3])]);
        let leading = b.sizes(&q, 0, Some(2));
        let width = b.sizes(&value, 3, None);
        let count = b.list(&[heads]);
        let width = b.op("Mul", &[&width, &count]);
        let sizes = b.joined(&[&leading, &width]);
        y = b.shaped(&y, &sizes);
    }
    b.give(0, &y);
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::onnx::cpu::tests::{
        counting, empty, line, made, refused, run, run_in, texts, value, wrong, wrong_for,
    };
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::value::Value;
    use crate::onnx::{ElementType, Model, Runner, RunnerOptions};

    pub(crate) const FLOAT16: i64 = 10;
    pub(crate) const DOUBLE: i64 = 11;
    pub(crate) const BFLOAT16: i64 = 16;

    /// Not in order, and no line of them like another.
    pub(crate) fn mixed(shape: &[usize]) -> Vec<f32> {
        let count: usize = shape.iter().product();
        let number = |i: usize| ((i * i * 7 + i * 3) % 23) as f32 / 4.0 - 2.0;
        (0..count).map(number).collect()
    }

    pub(crate) fn cast(from: &Value, to: i64) -> Value {
        let to = [Attr::Int("to", to)];
        run(13, "Cast", std::slice::from_ref(from), &to)
            .unwrap()
            .into()
    }

    pub(crate) fn floats(value: &Value) -> Vec<f32> {
        let wide = cast(value, 1);
        wide.array().unwrap().to_vec().unwrap()
    }

    fn close(made: &[f32], wanted: &[f64], within: f64, what: &str) {
        assert_eq!(made.len(), wanted.len(), "{what}");
        let near = |(a, b): (&f32, &f64)| (f64::from(*a) - b).abs() <= within;
        assert!(
            made.iter().zip(wanted).all(near),
            "{what}: {made:?}, not {wanted:?}"
        );
    }

    /// The mean of a line, one by the root of its variance and epsilon, and the line without them.
    fn standard(line: &[f32], epsilon: f64) -> (f64, f64, Vec<f64>) {
        let count = line.len() as f64;
        let mean = line.iter().map(|v| f64::from(*v)).sum::<f64>() / count;
        let rest: Vec<f64> = line.iter().map(|v| f64::from(*v) - mean).collect();
        let variance = rest.iter().map(|v| v * v).sum::<f64>() / count;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        (mean, inverse, rest.iter().map(|v| v * inverse).collect())
    }

    #[test]
    fn a_layer_normalization_from_every_axis() {
        let shape = [2, 3, 4];
        let x = mixed(&shape);
        let inputs = [
            value(&shape, &x),
            line(&[1.0f32, 2.0, 3.0, 4.0]),
            value(&[3, 1], &[0.5f32, -1.0, 0.0]),
        ];
        for axis in -3i64..3 {
            let what = format!("axis {axis}");
            let first = axis.rem_euclid(3) as usize;
            let attributes = [Attr::Int("axis", axis), Attr::Float("epsilon", 0.1)];
            let out = run_in(1 << 20, 17, "LayerNormalization", &inputs, &attributes, 3).unwrap();
            let shapes: Vec<_> = out.iter().map(|v| v.array().unwrap().shape()).collect();
            let mut kept = shape;
            kept[first..].fill(1);
            assert_eq!(shapes, [&shape[..], &kept, &kept], "{what}");
            let length = shape[first..].iter().product();
            let lines: Vec<_> = x
                .chunks(length)
                .map(|l| standard(l, f64::from(0.1f32)))
                .collect();
            let normal = lines.iter().flat_map(|l| &l.2).enumerate();
            let y: Vec<f64> = normal
                .map(|(i, v)| v * (i % 4 + 1) as f64 + [0.5, -1.0, 0.0][i / 4 % 3])
                .collect();
            close(&floats(&out[0]), &y, 1e-5, &what);
            let means: Vec<f64> = lines.iter().map(|l| l.0).collect();
            close(&floats(&out[1]), &means, 1e-5, &what);
            let inverses: Vec<f64> = lines.iter().map(|l| l.1).collect();
            close(&floats(&out[2]), &inverses, 1e-5, &what);
        }
    }

    /// One past the last is an axis of the Flatten inside, and of no normalisation.
    #[test]
    fn an_axis_the_input_does_not_have() {
        let one = || line(&[1.0f32]);
        for op in ["LayerNormalization", "RMSNormalization"] {
            let wrong = |reason: &str, x: Value, axis: i64| {
                wrong_for(reason, 23, op, &[x, one()], &[Attr::Int("axis", axis)]);
            };
            wrong("index 3 of 3", counting(&[2, 3, 4]), 3);
            wrong("axis -4 of 3", counting(&[2, 3, 4]), -4);
            wrong("axis -1 of 0", value(&[], &[1.0f32]), -1);
            wrong("index 0 of 0", value(&[], &[1.0f32]), 0);
        }
    }

    #[test]
    fn a_scale_makes_no_output_larger() {
        for op in ["LayerNormalization", "RMSNormalization"] {
            let inputs = |x: &[usize], scale: &[usize]| [counting(x), counting(scale)];
            for (x, scale) in [
                (&[1, 3][..], &[2, 3][..]),
                (&[2, 1], &[3]),
                (&[1, 1], &[4]),
                (&[2, 3], &[5, 1, 1]),
                (&[1, 0], &[4, 1]),
                (&[2, 3], &[1, 2, 3]),
            ] {
                wrong_for(
                    "a scale or bias makes the output",
                    23,
                    op,
                    &inputs(x, scale),
                    &[],
                );
            }
            for scale in [&[][..], &[1], &[3], &[2, 1], &[1, 3], &[2, 3]] {
                assert!(run(23, op, &inputs(&[2, 3], scale), &[]).is_ok());
            }
        }
        let bias = [counting(&[1, 3]), counting(&[3]), counting(&[2, 3])];
        wrong_for(
            "a scale or bias makes the output",
            17,
            "LayerNormalization",
            &bias,
            &[],
        );
    }

    #[test]
    fn the_first_stage_is_in_its_own_type() {
        // The nearest f32 of all four is the same.
        let x = value(&[1, 4], &[1e9f64, 1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0]);
        let one = line(&[1.0f64]);
        let inputs = [x, one];
        let stage = |op: &str, stash: Option<i64>, outputs: usize| {
            let stash = stash.map(|to| Attr::Int("stash_type", to));
            let attributes: Vec<Attr> = stash.into_iter().collect();
            run_in(1 << 20, 23, op, &inputs, &attributes, outputs).unwrap()
        };
        let kind = |v: &Value| v.array().unwrap().element_type();
        for stash in [None, Some(1)] {
            let out = stage("LayerNormalization", stash, 3);
            assert_eq!(
                [0, 1, 2].map(|i| kind(&out[i])),
                [
                    ElementType::Float64,
                    ElementType::Float32,
                    ElementType::Float32
                ]
            );
            assert_eq!(floats(&out[0]), [0.0; 4]);
        }
        let out = stage("LayerNormalization", Some(DOUBLE), 3);
        assert_eq!(kind(&out[1]), ElementType::Float64);
        let wanted = standard(&[0.0, 1.0, 2.0, 3.0], f64::from(1e-5f32)).2;
        close(&floats(&out[0]), &wanted, 1e-6, "in 64 bits");
        let out = stage("LayerNormalization", Some(BFLOAT16), 2);
        assert_eq!(kind(&out[1]), ElementType::BFloat16);

        for op in ["LayerNormalization", "RMSNormalization"] {
            for to in [0, 7, 9, 17, -1, 1 << 40] {
                let attributes = [Attr::Int("stash_type", to)];
                wrong_for("stash_type", 23, op, &inputs, &attributes);
            }
        }
        let group = [counting(&[1, 2, 3]), counting(&[2]), counting(&[2])];
        let attributes = [Attr::Int("num_groups", 1), Attr::Int("stash_type", 7)];
        wrong_for("stash_type", 21, "GroupNormalization", &group, &attributes);
    }

    #[test]
    fn normalisations_of_16_bits() {
        let shape = [2, 4, 3];
        let x = mixed(&shape);
        let groups = [Attr::Int("num_groups", 2)];
        for (opset, op, length, scale, attributes) in [
            (17, "LayerNormalization", 3, &[1][..], &[][..]),
            (18, "GroupNormalization", 6, &[2], &groups),
            (21, "GroupNormalization", 6, &[4], &groups),
            (22, "InstanceNormalization", 3, &[4], &[]),
        ] {
            for kind in [FLOAT16, BFLOAT16] {
                let count: usize = scale.iter().product();
                let inputs = [
                    value(&shape, &x),
                    value(scale, &vec![1.0f32; count]),
                    value(scale, &vec![0.0f32; count]),
                ];
                let inputs = inputs.map(|v| cast(&v, kind));
                let y = run(opset, op, &inputs, attributes).unwrap();
                assert_eq!(y.element_type(), ElementType::from_onnx(kind as i32));
                let wanted: Vec<f64> = x.chunks(length).flat_map(|l| standard(l, 1e-5).2).collect();
                close(
                    &floats(&y.into()),
                    &wanted,
                    if kind == FLOAT16 { 4e-3 } else { 4e-2 },
                    op,
                );
            }
        }
    }

    /// The largest number of 16 bits is 65504: the square of 300 is an infinity there.
    #[test]
    fn squares_of_16_bits_do_not_overflow() {
        let axis = [Attr::Int("axis", 2)];
        let groups = [Attr::Int("num_groups", 1)];
        for (opset, op, scales, attributes) in [
            (7, "InstanceNormalization", 2, &[][..]),
            (13, "InstanceNormalization", 2, &[]),
            (22, "InstanceNormalization", 2, &[]),
            (18, "GroupNormalization", 2, &groups),
            (21, "GroupNormalization", 2, &groups),
            (17, "LayerNormalization", 2, &axis),
            (23, "RMSNormalization", 1, &axis),
            (13, "MeanVarianceNormalization", 0, &[]),
        ] {
            let x = cast(
                &value(&[1, 1, 2, 2], &[-300.0f32, 300.0, -300.0, 300.0]),
                FLOAT16,
            );
            let one = |v: f32| cast(&line(&[v]), FLOAT16);
            let inputs = &[x, one(1.0), one(0.0)][..scales + 1];
            let y = run(opset, op, inputs, attributes).unwrap();
            assert_eq!(y.element_type(), ElementType::Float16, "{op} {opset}");
            let what = format!("{op} {opset}");
            close(&floats(&y.into()), &[-1.0, 1.0, -1.0, 1.0], 1e-3, &what);
        }
    }

    #[test]
    fn a_mean_and_a_deviation_of_every_operator_set() {
        let x = mixed(&[2, 3, 4]);
        for opset in [9, 10, 13, 14, 15, 17] {
            for axis in [-3i64, -2, -1, 0, 1, 2] {
                let first = axis.rem_euclid(3) as usize;
                let inputs = [value(&[2, 3, 4], &x), line(&[1.0f32])];
                let axis = [Attr::Int("axis", axis)];
                let made = run_in(1 << 20, opset, "LayerNormalization", &inputs, &axis, 3);
                let made = made.unwrap_or_else(|e| panic!("{opset}: {e}"));
                let mut kept = vec![2, 3, 4];
                let length = kept[first..].iter().product();
                kept[first..].fill(1);
                let lines: Vec<_> = x.chunks(length).map(|l| standard(l, 1e-5)).collect();
                let means: Vec<f64> = lines.iter().map(|l| l.0).collect();
                let inverses: Vec<f64> = lines.iter().map(|l| l.1).collect();
                for (at, wanted) in [(1, means), (2, inverses)] {
                    assert_eq!(made[at].array().unwrap().shape(), kept);
                    close(&floats(&made[at]), &wanted, 1e-4, &format!("{opset}, {at}"));
                }
            }
        }
    }

    #[test]
    fn normalisations_of_nothing() {
        let scale = || line(&[1.0f32]);
        for shape in [&[0][..], &[0, 4], &[3, 0], &[3, 0, 4], &[2, 3, 0], &[0, 0]] {
            let rank = shape.len();
            for axis in 0..rank {
                let attributes = [Attr::Int("axis", axis as i64)];
                let inputs = [empty(shape), scale(), scale()];
                let out = run_in(1 << 20, 17, "LayerNormalization", &inputs, &attributes, 3);
                let out = out.unwrap_or_else(|e| panic!("{shape:?} from {axis}: {e}"));
                let mut kept = shape.to_vec();
                kept[axis..].fill(1);
                let shapes: Vec<_> = out.iter().map(|v| v.array().unwrap().shape()).collect();
                assert_eq!(shapes, [shape, &kept, &kept]);
                let inputs = [empty(shape), scale()];
                let y = run(23, "RMSNormalization", &inputs, &attributes).unwrap();
                assert_eq!(y.shape(), shape);
            }
        }
        for shape in [[0, 4, 3, 5], [2, 4, 0, 5], [2, 4, 3, 0]] {
            for (opset, op, count) in [
                (7, "InstanceNormalization", 4),
                (22, "InstanceNormalization", 4),
                (18, "GroupNormalization", 2),
                (21, "GroupNormalization", 4),
            ] {
                let inputs = [empty(&shape), counting(&[count]), counting(&[count])];
                let groups = [Attr::Int("num_groups", 2)];
                let attributes = match op {
                    "GroupNormalization" => &groups[..],
                    _ => &[],
                };
                let y = run(opset, op, &inputs, attributes);
                let y = y.unwrap_or_else(|e| panic!("{op} {opset} of {shape:?}: {e}"));
                assert_eq!(y.shape(), shape);
            }
        }
    }

    #[test]
    fn they_take_floats_alone() {
        let ints = |shape: &[usize]| cast(&counting(shape), 7);
        let groups = [Attr::Int("num_groups", 1)];
        let x = || ints(&[1, 2, 3, 4]);
        for (opset, op, inputs, attributes) in [
            (17, "LayerNormalization", vec![x(), ints(&[4])], &[][..]),
            (23, "RMSNormalization", vec![x(), counting(&[4])], &[]),
            (
                22,
                "InstanceNormalization",
                vec![x(), ints(&[2]), ints(&[2])],
                &[],
            ),
            (
                18,
                "GroupNormalization",
                vec![x(), ints(&[1]), ints(&[1])],
                &groups,
            ),
            (
                21,
                "GroupNormalization",
                vec![x(), ints(&[2]), ints(&[2])],
                &groups,
            ),
            (13, "MeanVarianceNormalization", vec![x()], &[]),
            (
                23,
                "RotaryEmbedding",
                vec![x(), ints(&[1, 3, 2]), ints(&[1, 3, 2])],
                &[],
            ),
        ] {
            wrong_for("an input of int64", opset, op, &inputs, attributes);
        }
        // The output is of the scale's type.
        let inputs = [counting(&[2, 4]), ints(&[4])];
        wrong_for("an input of int64", 23, "RMSNormalization", &inputs, &[]);
        let inputs = [texts(&[2]), line(&[1.0f32])];
        wrong_for("an input of string", 17, "LayerNormalization", &inputs, &[]);
        // Of one type.
        let inputs = [cast(&counting(&[2, 4]), DOUBLE), line(&[1.0f32])];
        wrong_for("double", 17, "LayerNormalization", &inputs, &[]);
    }

    #[test]
    fn a_root_mean_square_has_the_type_of_the_scale() {
        let shape = [2, 3, 2];
        let x = mixed(&shape);
        for (from, to, kind) in [
            (1, DOUBLE, ElementType::Float64),
            (DOUBLE, 1, ElementType::Float32),
            (FLOAT16, 1, ElementType::Float32),
            (1, FLOAT16, ElementType::Float16),
        ] {
            for axis in -3i64..3 {
                let inputs = [
                    cast(&value(&shape, &x), from),
                    cast(&line(&[1.0f32, -2.0]), to),
                ];
                let attributes = [Attr::Int("axis", axis), Attr::Float("epsilon", 0.5)];
                let y = run(23, "RMSNormalization", &inputs, &attributes).unwrap();
                assert_eq!((y.element_type(), y.shape()), (kind, &shape[..]));
                let length = shape[axis.rem_euclid(3) as usize..].iter().product();
                let of_line = |line: &[f32]| {
                    let squares = line.iter().map(|v| f64::from(v * v)).sum::<f64>();
                    let root = (squares / length as f64 + 0.5).sqrt();
                    let made = line.iter().map(move |v| f64::from(*v) / root);
                    made.collect::<Vec<_>>()
                };
                let normal = x.chunks(length).flat_map(of_line).enumerate();
                let wanted: Vec<f64> = normal.map(|(i, v)| v * [1.0, -2.0][i % 2]).collect();
                close(&floats(&y.into()), &wanted, 3e-3, &format!("axis {axis}"));
            }
        }
    }

    #[test]
    fn a_group_has_a_scale_and_later_a_channel() {
        let shape = [2, 4, 3];
        let x = mixed(&shape);
        let of = |opset: i64, scale: &[f32], bias: &[f32]| {
            let inputs = [value(&shape, &x), line(scale), line(bias)];
            let groups = [Attr::Int("num_groups", 2)];
            run(opset, "GroupNormalization", &inputs, &groups)
        };
        let normal: Vec<f64> = x.chunks(6).flat_map(|l| standard(l, 1e-5).2).collect();
        let normal = normal.iter().enumerate();
        let y = of(18, &[2.0, 3.0], &[10.0, 20.0]).unwrap();
        let wanted = normal.clone().map(|(i, v)| {
            let group = i / 6 % 2;
            v * [2.0, 3.0][group] + [10.0, 20.0][group]
        });
        close(&floats(&y.into()), &wanted.collect::<Vec<_>>(), 1e-5, "18");
        let y = of(21, &[1.0, 2.0, 3.0, 4.0], &[10.0, 20.0, 30.0, 40.0]).unwrap();
        let wanted = normal.map(|(i, v)| {
            let channel = (i / 3 % 4 + 1) as f64;
            v * channel + 10.0 * channel
        });
        close(&floats(&y.into()), &wanted.collect::<Vec<_>>(), 1e-5, "21");

        // One for all would broadcast, and three are of nothing.
        for (opset, right, others) in [(18, 2, [1, 3, 4]), (21, 4, [1, 2, 3])] {
            let ones = |count: usize| vec![1.0f32; count];
            for count in others {
                let scale = of(opset, &ones(count), &ones(right)).unwrap_err();
                assert!(scale.to_string().contains("the scale"), "{scale}");
                let bias = of(opset, &ones(right), &ones(count)).unwrap_err();
                assert!(bias.to_string().contains("the bias"), "{bias}");
            }
        }
    }

    #[test]
    fn groups_divide_the_channels() {
        let wrong = |reason: &str, x: &[usize], groups: i64| {
            let scale = || value(&[x[1]], &vec![1.0f32; x[1]]);
            let inputs = [counting(x), scale(), scale()];
            let groups = [Attr::Int("num_groups", groups)];
            wrong_for(reason, 21, "GroupNormalization", &inputs, &groups);
        };
        // The elements could be divided.
        wrong("channels that 2 groups do not divide", &[1, 3, 4], 2);
        wrong("channels that 6 groups do not divide", &[2, 3, 4], 6);
        wrong("num_groups 0", &[1, 3, 4], 0);
        wrong("num_groups -1", &[1, 3, 4], -1);
        let inputs = [counting(&[1, 3, 4]), counting(&[3]), counting(&[3])];
        wrong_for("no num_groups", 21, "GroupNormalization", &inputs, &[]);
        // No channels at all.
        let inputs = [counting(&[6]), counting(&[1]), counting(&[1])];
        let groups = [Attr::Int("num_groups", 1)];
        wrong_for("index 1 of 1", 21, "GroupNormalization", &inputs, &groups);
        // Of channels alone.
        let inputs = [
            value(&[1, 4], &[1.0f32, 3.0, 5.0, 9.0]),
            line(&[1.0f32; 4]),
            line(&[0.0f32; 4]),
        ];
        let groups = [Attr::Int("num_groups", 2)];
        let y = run(21, "GroupNormalization", &inputs, &groups).unwrap();
        close(
            &y.to_vec::<f32>().unwrap(),
            &[-1.0, 1.0, -1.0, 1.0],
            1e-4,
            "",
        );
    }

    #[test]
    fn an_instance_has_a_line_for_each_channel() {
        for opset in [7, 13, 14, 18, 22] {
            for shape in [&[2, 3, 4][..], &[2, 3, 2, 2], &[1, 3, 2, 1, 4]] {
                let x = mixed(shape);
                let length = shape[2..].iter().product();
                let inputs = [
                    value(shape, &x),
                    line(&[1.0f32, 2.0, 3.0]),
                    line(&[10.0f32, 20.0, 30.0]),
                ];
                let epsilon = [Attr::Float("epsilon", 0.25)];
                let y = run(opset, "InstanceNormalization", &inputs, &epsilon).unwrap();
                assert_eq!(y.shape(), shape);
                let lines = x.chunks(length).enumerate();
                let wanted = lines.flat_map(|(i, l)| {
                    let channel = (i % 3 + 1) as f64;
                    let normal = standard(l, 0.25).2.into_iter();
                    normal.map(move |v| v * channel + 10.0 * channel)
                });
                let wanted: Vec<f64> = wanted.collect();
                close(&floats(&y.into()), &wanted, 1e-5, &format!("{opset}"));
            }
        }
    }

    #[test]
    fn an_instance_that_is_none() {
        let wrong = |reason: &str, x: &[usize], scale: &[usize], bias: &[usize]| {
            let inputs = [counting(x), counting(scale), counting(bias)];
            wrong_for(reason, 22, "InstanceNormalization", &inputs, &[]);
        };
        wrong("index 2 of 2", &[2, 3], &[3], &[3]);
        wrong("index 2 of 1", &[3], &[3], &[3]);
        // Each of these broadcasts.
        for shape in [&[1][..], &[], &[3, 1], &[1, 3], &[6]] {
            wrong("the scale", &[2, 3, 3], shape, &[3]);
            wrong("the bias", &[2, 3, 3], &[3], shape);
        }
        wrong("the scale", &[2, 1, 3], &[3], &[1]);
    }

    #[test]
    fn a_mean_and_a_variance_over_axes() {
        let shape = [2, 3, 2, 2];
        let x = mixed(&shape);
        let of = |opset: i64, attributes: &[Attr]| {
            run(
                opset,
                "MeanVarianceNormalization",
                &[value(&shape, &x)],
                attributes,
            )
        };
        // Epsilon is added to the deviation, not to the variance.
        let wanted = |same: &dyn Fn(usize) -> usize, epsilon: f64| -> Vec<f64> {
            let group = |at: usize| -> Vec<f32> {
                let of_it = (0..x.len()).filter(|i| same(*i) == same(at));
                of_it.map(|i| x[i]).collect()
            };
            let one = |at: usize| {
                let (mean, inverse, _) = standard(&group(at), 0.0);
                (f64::from(x[at]) - mean) / (1.0 / inverse + epsilon)
            };
            (0..x.len()).map(one).collect()
        };
        let channel = |i: usize| i / 4 % 3;
        for opset in [9, 13, 18, 29] {
            let y = of(opset, &[]).unwrap();
            assert_eq!(y.shape(), shape);
            close(&floats(&y.into()), &wanted(&channel, 0.0), 1e-5, "default");
            let y = of(opset, &[Attr::Ints("axes", &[1, -1])]).unwrap();
            let other = |i: usize| i / 12 * 2 + i / 2 % 2;
            close(&floats(&y.into()), &wanted(&other, 0.0), 1e-5, "two");
        }
        let y = of(29, &[Attr::Float("epsilon", 0.5)]).unwrap();
        close(&floats(&y.into()), &wanted(&channel, 0.5), 1e-5, "epsilon");
        // A list that is there and is empty: only its type is in the file.
        let none = Attr::Ints("axes", &[]);
        for opset in [13, 29] {
            let y = of(opset, &[Attr::Typed(7, &none)]).unwrap();
            close(&floats(&y.into()), &wanted(&|_| 0, 0.0), 1e-5, "all");
        }
        let inputs = [counting(&[2, 3, 4])];
        let op = "MeanVarianceNormalization";
        wrong_for("axis 3 of 3", 13, op, &inputs, &[]);
        let epsilon = [Attr::Float("epsilon", 0.5)];
        wrong_for("no attribute epsilon", 13, op, &inputs, &epsilon);
    }

    /// 1e-9 is 0 in 16 bits: numbers that are all the same would be a NaN.
    #[test]
    fn a_variance_of_16_bits_is_computed_in_32() {
        for kind in [FLOAT16, BFLOAT16] {
            let x = cast(&value(&[1, 1, 2, 2], &[3.0f32; 4]), kind);
            for opset in [13, 29] {
                let y = run(
                    opset,
                    "MeanVarianceNormalization",
                    std::slice::from_ref(&x),
                    &[],
                )
                .unwrap();
                assert_eq!(y.element_type(), ElementType::from_onnx(kind as i32));
                assert_eq!(floats(&y.into()), [0.0; 4]);
            }
        }
        // And what it is computed in otherwise.
        let x = value(&[1, 1, 1, 2], &[1e9f64, 1e9 + 1.0]);
        let (_, y) = made::<f64>(13, "MeanVarianceNormalization", &[x], &[]);
        assert!((y[1] - 1.0).abs() < 1e-6 && (y[0] + 1.0).abs() < 1e-6);
    }

    const BATCH: usize = 2;
    const HEADS: usize = 3;
    const LENGTH: usize = 4;

    /// ONNX's algorithm on `[batch, heads, length, width]`, with an angle for each batch, place
    /// and pair.
    fn turned(
        x: &[f32],
        width: usize,
        rotary: usize,
        interleaved: bool,
        [cos, sin]: [&dyn Fn(usize, usize, usize) -> f64; 2],
    ) -> Vec<f64> {
        let mut y: Vec<f64> = x.iter().map(|v| f64::from(*v)).collect();
        let half = rotary / 2;
        for (at, line) in y.chunks_mut(width).enumerate() {
            let (batch, place) = (at / (HEADS * LENGTH), at % LENGTH);
            for pair in 0..half {
                let (i, j) = match interleaved {
                    true => (2 * pair, 2 * pair + 1),
                    false => (pair, pair + half),
                };
                let (c, s) = (cos(batch, place, pair), sin(batch, place, pair));
                let (a, b) = (line[i], line[j]);
                (line[i], line[j]) = (c * a - s * b, s * a + c * b);
            }
        }
        y
    }

    /// `[batch, heads, length, width]` as `[batch, length, heads * width]`, or back.
    fn packed<T: Copy>(x: &[T], width: usize) -> Vec<T> {
        let mut out = Vec::new();
        for batch in 0..BATCH {
            for place in 0..LENGTH {
                for head in 0..HEADS {
                    let at = ((batch * HEADS + head) * LENGTH + place) * width;
                    out.extend_from_slice(&x[at..at + width]);
                }
            }
        }
        out
    }

    #[test]
    fn an_embedding_that_is_turned() {
        const WIDTH: usize = 8;
        let flat = [BATCH, HEADS, LENGTH, WIDTH];
        let x = mixed(&flat);
        let ids = [5i64, 0, 1, 3, 2, 2, 4, 0];
        for rotary in [0, 4, 6, 8] {
            let used = if rotary == 0 { WIDTH } else { rotary };
            let half = used / 2;
            for (by_position, interleaved) in
                [(false, false), (false, true), (true, false), (true, true)]
            {
                let lines = if by_position { 6 } else { BATCH * LENGTH };
                let cos: Vec<f32> = (0..lines * half).map(|i| 0.5 - i as f32 / 32.0).collect();
                let sin: Vec<f32> = (0..lines * half).map(|i| i as f32 / 16.0 - 1.0).collect();
                let at = |batch: usize, place: usize, pair: usize| {
                    let line = batch * LENGTH + place;
                    let line = if by_position {
                        ids[line] as usize
                    } else {
                        line
                    };
                    line * half + pair
                };
                let angles: [&dyn Fn(usize, usize, usize) -> f64; 2] =
                    [&|b, l, p| f64::from(cos[at(b, l, p)]), &|b, l, p| {
                        f64::from(sin[at(b, l, p)])
                    }];
                let wanted = turned(&x, WIDTH, used, interleaved, angles);
                let cache = |angles: &[f32]| match by_position {
                    true => value(&[6, half], angles),
                    false => value(&[BATCH, LENGTH, half], angles),
                };
                let mut inputs = vec![value(&flat, &x), cache(&cos), cache(&sin)];
                if by_position {
                    inputs.push(value(&[BATCH, LENGTH], &ids));
                }
                let what = format!("{rotary} {by_position} {interleaved}");
                let mut attributes = vec![
                    Attr::Int("interleaved", interleaved.into()),
                    Attr::Int("rotary_embedding_dim", rotary as i64),
                    // As exporters say that there is none.
                    Attr::Int("num_heads", 0),
                ];
                let (shape, y) = made::<f32>(23, "RotaryEmbedding", &inputs, &attributes);
                assert_eq!(shape, flat, "{what}");
                close(&y, &wanted, 1e-5, &what);

                attributes[2] = Attr::Int("num_heads", HEADS as i64);
                let whole = [BATCH, LENGTH, HEADS * WIDTH];
                inputs[0] = value(&whole, &packed(&x, WIDTH));
                let (shape, y) = made::<f32>(23, "RotaryEmbedding", &inputs, &attributes);
                assert_eq!(shape, whole, "{what}");
                close(&y, &packed(&wanted, WIDTH), 1e-5, &what);
            }
        }
    }

    #[test]
    fn an_embedding_that_does_not_fit() {
        let wrong = |reason: &str, inputs: &[&[usize]], attributes: &[Attr]| {
            let inputs: Vec<Value> = inputs.iter().map(|shape| counting(shape)).collect();
            wrong_for(reason, 23, "RotaryEmbedding", &inputs, attributes);
        };
        let x = &[2, 3, 4, 8][..];
        let right = &[2, 4, 4][..];
        // Of another width, one that broadcasts among them, another length and another batch.
        for other in [
            &[2, 4, 1][..],
            &[2, 4, 2],
            &[2, 4, 8],
            &[2, 1, 4],
            &[1, 4, 4],
            &[4, 2, 4],
            &[4, 4],
            &[1, 2, 4, 4],
            &[2, 3, 4],
        ] {
            wrong("the cosines", &[x, other, right], &[]);
            wrong("the sines", &[x, right, other], &[]);
        }
        let part = |size: i64| [Attr::Int("rotary_embedding_dim", size)];
        wrong("the cosines", &[x, right, right], &part(4));
        wrong("rotary_embedding_dim 3", &[x, right, right], &part(3));
        wrong("rotary_embedding_dim -2", &[x, right, right], &part(-2));
        // As much as it says is not there.
        for cache in [&[2, 4, 4][..], &[2, 4, 8]] {
            wrong("rotary_embedding_dim", &[x, cache, cache], &part(16));
        }
        for size in [1, 2] {
            for interleaved in [0, 1] {
                let cache = &[2, 4, size][..];
                let odd = [Attr::Int("interleaved", interleaved)];
                wrong("an odd width", &[&[2, 3, 4, 3], cache, cache], &odd);
            }
        }
        wrong(
            "an odd width",
            &[&[2, 3, 4, 5], &[2, 4, 2], &[2, 4, 2]],
            &part(4),
        );
        // Three dimensions need the number of heads, which divides the last.
        let packed = &[2, 4, 24][..];
        let heads = |count: i64| [Attr::Int("num_heads", count)];
        wrong("the number of dimensions", &[packed, right, right], &[]);
        wrong(
            "the number of dimensions",
            &[packed, right, right],
            &heads(0),
        );
        wrong("num_heads -1", &[packed, right, right], &heads(-1));
        wrong(
            "a width that 5 heads do not divide",
            &[packed, right, right],
            &heads(5),
        );
        wrong(
            "the number of dimensions",
            &[&[4, 24], right, right],
            &heads(3),
        );
        // ONNX allows this one.
        let inputs = [counting(x), counting(right), counting(right)];
        let what = refused(23, "RotaryEmbedding", &inputs, &heads(3));
        assert!(what.contains("num_heads"), "{what}");
    }

    #[test]
    fn positions_of_an_embedding() {
        let wrong = |reason: &str, cache: &[usize], ids: Value| {
            let inputs = [counting(&[2, 1, 3, 4]), counting(cache), counting(cache)];
            let inputs = [&inputs[..], &[ids]].concat();
            wrong_for(reason, 23, "RotaryEmbedding", &inputs, &[]);
        };
        let ids = |shape: &[usize]| value(shape, &vec![1i64; shape.iter().product()]);
        wrong(
            "index 5 of 5",
            &[5, 2],
            value(&[2, 3], &[0i64, 1, 2, 3, 4, 5]),
        );
        // For another batch or length, and in the wrong order.
        for shape in [&[1, 3][..], &[2, 1], &[3, 2], &[3], &[2, 3, 1]] {
            wrong("the cosines", &[5, 2], ids(shape));
        }
        wrong("the cosines", &[5, 1], ids(&[2, 3]));
        wrong("the number of dimensions", &[2, 5, 2], ids(&[2, 3]));
    }

    #[test]
    fn an_embedding_of_nothing() {
        for (x, attributes) in [
            (&[0, 3, 4, 8][..], &[][..]),
            (&[2, 3, 0, 8], &[]),
            (&[0, 4, 24], &[Attr::Int("num_heads", 3)]),
            (&[2, 0, 24], &[Attr::Int("num_heads", 3)]),
        ] {
            let length = if x.len() == 4 { x[2] } else { x[1] };
            let cache = || empty(&[x[0], length, 4]);
            for interleaved in [0, 1] {
                let mut all = vec![Attr::Int("interleaved", interleaved)];
                all.extend(attributes.iter().map(|_| Attr::Int("num_heads", 3)));
                let y = run(23, "RotaryEmbedding", &[empty(x), cache(), cache()], &all);
                let y = y.unwrap_or_else(|e| panic!("{x:?}: {e}"));
                assert_eq!(y.shape(), x);
            }
        }
    }

    #[test]
    fn an_embedding_of_16_bits() {
        let x = mixed(&[1, 1, 2, 4]);
        for kind in [FLOAT16, BFLOAT16] {
            let ones = cast(&value(&[1, 2, 2], &[0.0f32; 4]), kind);
            let sines = cast(&value(&[1, 2, 2], &[1.0f32; 4]), kind);
            let inputs = [cast(&value(&[1, 1, 2, 4], &x), kind), ones, sines];
            let y = run(23, "RotaryEmbedding", &inputs, &[]).unwrap();
            assert_eq!(y.element_type(), ElementType::from_onnx(kind as i32));
            let wanted: Vec<f32> = (x.chunks(4))
                .flat_map(|l| [-l[2], -l[3], l[0], l[1]])
                .collect();
            assert_eq!(floats(&y.into()), wanted);
        }
    }

    fn built(b: &ModelBuilder) -> Result<Runner> {
        Runner::new(&Model::load(&b.build())?, RunnerOptions::default())
    }

    fn message<T>(result: Result<T>) -> String {
        match result {
            Err(Error::Value(what)) => what,
            Err(other) => panic!("{other:?}"),
            Ok(_) => panic!("no error"),
        }
    }

    /// With the operator of the file, also where one of its parts has found it.
    #[test]
    fn an_error_in_a_part_names_the_node() {
        let name = "ONNX node \"LayerNormalization_o0\" (LayerNormalization): ";
        let starts = |what: String| {
            assert!(what.starts_with(name), "{what}");
            assert_eq!(what.matches("ONNX node").count(), 1, "{what}");
        };
        let op = "LayerNormalization";
        let x = || counting(&[2, 3]);
        let axis = |axis: i64| [Attr::Int("axis", axis)];
        // When the nodes are made, in a kernel of ONNX's, and in one of our own.
        starts(wrong(17, op, &[x()], &[]));
        starts(wrong(17, op, &[x(), x()], &axis(-3)));
        starts(wrong(17, op, &[counting(&[1, 3]), x()], &[]));
        // Without room for a kernel, and for a value.
        for (memory, reason) in [
            (3000, "a value inside of it"),
            (10_000, "this run may take"),
        ] {
            let x = counting(&[1000]);
            let error = run_in(memory, 17, op, &[x, line(&[1.0f32])], &[], 1).unwrap_err();
            let Error::Unsupported(what) = error else {
                panic!("{error}")
            };
            assert!(what.contains(reason), "{what}");
            assert!(!what.contains('\u{1}') && !what.contains("u{1}"), "{what}");
            starts(what);
        }
    }

    #[test]
    fn no_file_has_the_names_of_the_parts() {
        let ours = |of: usize| {
            let node = Node {
                name: "n".into(),
                op: "LayerNormalization".into(),
                opset: 17,
                inputs: vec!["x".into(), "one".into()],
                outputs: vec!["y".into()],
                attributes: Vec::new(),
                part_of: 0,
                file_op: "LayerNormalization".into(),
            };
            rewritten(node, &Cell::new(of)).unwrap()[0].outputs[0].clone()
        };
        let model = |edit: &dyn Fn(&mut ModelBuilder)| {
            let mut b = ModelBuilder::new(17);
            b.input("x", &[-1]).output("y", &[-1]);
            b.floats("one", &[1], &[1.0]);
            b.node("LayerNormalization", &["x", "one"], &["y"], &[]);
            edit(&mut b);
            b
        };
        assert!(built(&model(&|_| {})).is_ok());
        let first = ours(0);
        let first = first.as_str();
        let branch = |read: &str, op: &str, name: &str| {
            let mut branch = ModelBuilder::new(17);
            branch.output("inside", &[-1]);
            branch.node("LayerNormalization", &["x", "one"], &["n"], &[]);
            branch.node("Identity", &[read], &[name], &[]);
            branch.node(op, &["n"], &["inside"], &[]);
            branch
        };
        let with_if = |b: &mut ModelBuilder, branch: &ModelBuilder| {
            let graphs = [
                Attr::Graph("then_branch", branch),
                Attr::Graph("else_branch", branch),
            ];
            b.bools("yes", &[], &[true]);
            b.node("If", &["yes"], &["z"], &graphs);
        };
        let edits: [&dyn Fn(&mut ModelBuilder); 8] = [
            &|b| {
                b.input(first, &[-1]);
            },
            &|b| {
                b.output(first, &[-1]);
            },
            &|b| {
                b.floats(first, &[1], &[1.0]);
            },
            // Read without being written, and written.
            &|b| {
                b.node("Identity", &[first], &["z"], &[]);
            },
            &|b| {
                b.node("Identity", &["x"], &[first], &[]);
            },
            &|b| {
                b.node("Identity", &["x"], &[&ours(77)], &[]);
            },
            &|b| with_if(b, &branch(first, "Relu", "other")),
            &|b| with_if(b, &branch("x", "Relu", first)),
        ];
        for (at, edit) in edits.iter().enumerate() {
            let what = message(built(&model(edit)));
            assert!(what.contains("has the name"), "{at}: {what}");
        }
    }

    #[test]
    fn a_message_has_the_names_of_the_file() {
        let names = Cell::new(41);
        let (part, call) = (own_name(&names), own_name(&names) + ".y");
        let what = format!("{:?} and {part:?}, {call:?} of {call:?}", "x");
        let wanted = "\"x\" and a value inside of it, \"y\" of \"y\"";
        assert_eq!(told(&what), wanted);
        assert_eq!(told(wanted), wanted);
    }

    #[test]
    fn our_operators_are_not_of_a_file() {
        for op in [FLOATS, SAME, ATTENTION_BIAS, "compushady.Other"] {
            let error = run(17, op, &[line(&[1.0f32])], &[]).unwrap_err();
            let what = error.to_string();
            assert!(matches!(error, Error::Unsupported(_)), "{what}");
            assert!(what.contains("ONNX operators not supported"), "{what}");
        }
    }

    #[test]
    fn an_output_that_nothing_gives() {
        let x = || counting(&[2, 3]);
        for (op, inputs, given) in [
            ("LayerNormalization", vec![x(), line(&[1.0f32])], 3),
            ("RMSNormalization", vec![x(), line(&[1.0f32])], 1),
        ] {
            assert!(run_in(1 << 20, 23, op, &inputs, &[], given).is_ok());
            let what = message(run_in(1 << 20, 23, op, &inputs, &[], given + 1));
            assert!(
                what.contains(&format!("{} outputs", given + 1)) && what.contains(op),
                "{what}"
            );
        }
    }

    #[test]
    fn outputs_that_are_left_out() {
        let mut b = ModelBuilder::new(17);
        b.input("x", &[-1, -1]).output("inverse", &[-1, -1]);
        b.floats("one", &[1], &[1.0]);
        let names = ["", "", "inverse"];
        b.node("LayerNormalization", &["x", "one"], &names, &[]);
        let x = value(&[1, 2], &[0.0f32, 4.0]);
        let y = built(&b).unwrap().run(&[("x", x)]).unwrap();
        close(&floats(&y[0].1), &[0.5], 1e-5, "one by 2");
    }
}
