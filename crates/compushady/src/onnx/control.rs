//! The operators that run graphs of their own: If, Loop, Scan and SequenceMap.
//!
//! One function runs the passes of all of them, and it is the only one that waits. What an operator
//! does before, between and after them is in functions that do not: those that wait are on the stack
//! as often as graphs are in one another.

use std::cell::RefCell;
use std::pin::Pin;

use super::cpu::{Call, Holding, Node, Room, signed, strides, walk};
use super::islands::{Gpu, Slot};
use super::proto::AttributeType;
use super::runner::{Graph, NodeReport, Scope};
use super::value::{Array, Value, count, element_size};
use super::{Dim, ElementType};
use crate::Result;

pub(crate) fn knows(op: &str) -> bool {
    matches!(op, "If" | "Loop" | "Scan" | "SequenceMap")
}

/// What a graph runs in: the values around it and what the whole run shares.
#[derive(Clone, Copy)]
pub(crate) struct Around<'a> {
    pub scope: &'a Scope<'a>,
    pub room: &'a Room,
    pub gpu: Option<&'a Gpu<'a>>,
    pub report: &'a RefCell<Vec<NodeReport>>,
}

type Made<'a> = Pin<Box<dyn Future<Output = Result<Vec<Slot>>> + 'a>>;

/// Runs a node that `knows` takes. Values that it only hands on can stay on the GPU.
pub(crate) fn run<'a>(
    node: &'a Node,
    slots: &'a [Option<&'a Slot>],
    around: Around<'a>,
) -> Made<'a> {
    // Only this waits for the graphs, so it holds as little as it can.
    Box::pin(async move {
        let mut running = Box::pin(Running::begin(node, slots, around)).await?;
        while let Some(inputs) = running.inputs.take() {
            let made = running.graph.run_inside(inputs, around).await;
            Box::pin(running.after(made)).await?;
        }
        running.done()
    })
}

struct Running<'a> {
    call: Call<'a>,
    around: Around<'a>,
    graph: &'a Graph,
    /// None for an If, which runs its branch once: `made` is what that has given.
    passes: Option<Box<dyn Passes + 'a>>,
    made: Vec<Slot>,
    /// Of the next pass, if there is one.
    inputs: Option<Vec<Slot>>,
    /// How many islands were in use before the first pass.
    in_use: usize,
}

impl<'a> Running<'a> {
    async fn begin(
        node: &'a Node,
        slots: &'a [Option<&'a Slot>],
        around: Around<'a>,
    ) -> Result<Box<Running<'a>>> {
        if let Some(gpu) = around.gpu {
            gpu.fetch(looked_at(node, slots).flatten()).await?;
        }
        let inputs = looked_at(node, slots).map(|slot| slot.map(Slot::value));
        let call = Call {
            node,
            inputs: inputs.collect(),
            room: around.room,
        };
        let (graph, passes) = begin(&call, slots)?;
        let mut running = Running {
            call,
            around,
            graph,
            passes,
            made: Vec::new(),
            inputs: Some(Vec::new()),
            in_use: around.gpu.map_or(0, Gpu::in_use),
        };
        if running.passes.is_some() {
            running.next()?;
        }
        Ok(Box::new(running))
    }

    fn next(&mut self) -> Result<()> {
        if let Some(passes) = &mut self.passes {
            self.inputs = passes.next(&self.call)?;
        }
        match self.inputs {
            Some(_) => self.around.room.pass(),
            None => Ok(()),
        }
    }

    /// Between two passes, and after the last one.
    async fn after(&mut self, made: Result<Vec<Slot>>) -> Result<()> {
        // Another run, pass or branch makes other values.
        let made: Vec<Slot> = made?.into_iter().map(Slot::of_this_run).collect();
        let Some(passes) = &mut self.passes else {
            self.made = made;
            return Ok(());
        };
        if let Some(gpu) = self.around.gpu {
            let read = made
                .iter()
                .enumerate()
                .filter(|(at, _)| passes.reads(&self.call, *at));
            gpu.fetch(read.map(|(_, slot)| slot)).await?;
        }
        passes.take(&self.call, made)?;
        if let Some(gpu) = self.around.gpu {
            gpu.next_pass(self.in_use).await?;
        }
        self.next()
    }

    fn done(self: Box<Self>) -> Result<Vec<Slot>> {
        match self.passes {
            Some(passes) => passes.done(&self.call),
            None => Ok(self.made),
        }
    }
}

/// What an operator does between the passes of its body. What it has taken of the room goes back when
/// it is dropped, wherever the node fails.
trait Passes {
    /// The inputs of the next pass, or none after the last one.
    fn next(&mut self, call: &Call) -> Result<Option<Vec<Slot>>>;

    /// Whether it has to look at this output of the body, now that a pass has made it.
    fn reads(&self, call: &Call, output: usize) -> bool;

    /// Takes what the pass has made.
    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()>;

    fn done(self: Box<Self>, call: &Call) -> Result<Vec<Slot>>;
}

/// The inputs of a node that it has to look at, and none in the place of the others.
fn looked_at<'a>(
    node: &Node,
    slots: &'a [Option<&'a Slot>],
) -> impl Iterator<Item = Option<&'a Slot>> {
    let range = match node.op.as_str() {
        "Loop" => 0..2,
        "Scan" if node.opset >= 9 => {
            let walked = node.attributes.iter().find(|a| a.name == "num_scan_inputs");
            let walked = walked.map_or(0, |a| a.int);
            let walked = usize::try_from(walked).unwrap_or(0);
            slots.len().saturating_sub(walked)..slots.len()
        }
        _ => 0..slots.len(),
    };
    let look = move |(at, slot): (usize, &Option<&'a Slot>)| slot.filter(|_| range.contains(&at));
    slots.iter().enumerate().map(look)
}

/// The graph that the node runs, and its passes. An If has none: it runs its branch once.
fn begin<'g>(
    call: &Call<'g>,
    slots: &[Option<&Slot>],
) -> Result<(&'g Graph, Option<Box<dyn Passes + 'g>>)> {
    if call.node.op == "If" {
        return Ok((branch(call)?, None));
    }
    let body = graph(call, "body")?;
    let passes: Box<dyn Passes> = match call.node.op.as_str() {
        "Loop" => Box::new(Loop::new(call, slots, body)?),
        "Scan" if call.node.opset < 9 => Box::new(Batches::new(call, body)?),
        "Scan" => Box::new(Scan::new(call, slots, body)?),
        _ => Box::new(Mapped::new(call, slots, body)?),
    };
    Ok((body, Some(passes)))
}

fn graph<'g>(call: &Call<'g>, name: &str) -> Result<&'g Graph> {
    let graph = call.attribute(name, AttributeType::Graph)?;
    let graph = graph.and_then(|a| a.graph.as_ref());
    graph.ok_or_else(|| call.invalid(format!("no {name}")))
}

/// The branch that an If takes.
fn branch<'g>(call: &Call<'g>) -> Result<&'g Graph> {
    let name = match truth(call, call.array(0)?)? {
        true => "then_branch",
        false => "else_branch",
    };
    let taken = graph(call, name)?;
    // Nothing fills them, and a value further out may have the name of one.
    if !taken.inputs.is_empty() {
        return Err(call.invalid(format!("{name} has inputs")));
    }
    let wanted = call.node.outputs.len();
    match taken.outputs.len() == wanted {
        true => Ok(taken),
        false => Err(call.invalid(format!(
            "{wanted} outputs, and {name} has {}",
            taken.outputs.len()
        ))),
    }
}

/// Refuses a body that does not take `inputs`, or gives fewer outputs than `states`, or than the
/// node has beside the first `own`.
fn check_body(call: &Call, body: &Graph, inputs: usize, states: usize, own: usize) -> Result<()> {
    let (takes, gives) = (body.inputs.len(), body.outputs.len());
    if takes != inputs {
        return Err(call.invalid(format!("a body of {takes} inputs, needs {inputs}")));
    }
    if gives < states {
        return Err(call.invalid(format!("a body of {gives} outputs, needs {states} or more")));
    }
    let wanted = call.node.outputs.len();
    match wanted + own <= gives {
        true => Ok(()),
        false => Err(call.invalid(format!(
            "{wanted} outputs, and its body gives {}",
            gives - own
        ))),
    }
}

/// The initial states, all of which must be there.
fn initial(
    call: &Call,
    slots: &[Option<&Slot>],
    range: std::ops::Range<usize>,
) -> Result<Vec<Slot>> {
    let slot = |at: usize| match slots.get(at).copied().flatten() {
        // An initializer is the same in every run, but not what is carried after it.
        Some(slot) => Ok(slot.clone().of_this_run()),
        None => Err(call.invalid(format!("input {at} is missing"))),
    };
    range.map(slot).collect()
}

struct Loop<'g> {
    body: &'g Graph,
    /// The number of the next pass.
    at: i64,
    most: Option<i64>,
    on: bool,
    /// Whether the node has a condition. ONNX: without it, that of the body is not looked at.
    asks: bool,
    carried: Carried<'g>,
    stacks: Vec<Stack<'g>>,
}

impl<'g> Loop<'g> {
    fn new(call: &Call<'g>, slots: &[Option<&Slot>], body: &'g Graph) -> Result<Loop<'g>> {
        let states = slots.len().saturating_sub(2);
        check_body(call, body, 2 + states, 1 + states, 1)?;
        let most = match call.optional(0)? {
            Some(array) if array.len() != 1 => {
                return Err(call.invalid(format!("a trip count of {:?}", array.shape())));
            }
            Some(_) => call.ints(0)?.map(|count| count[0]),
            None => None,
        };
        let asks = call.optional(1)?;
        Ok(Loop {
            body,
            at: 0,
            most,
            on: asks.map_or(Ok(true), |array| truth(call, array))?,
            asks: asks.is_some(),
            carried: Carried::new(call.room, initial(call, slots, 2..2 + states)?),
            stacks: stacks(call.room, call.node, 1 + states..body.outputs.len(), 1),
        })
    }
}

impl Passes for Loop<'_> {
    fn next(&mut self, _: &Call) -> Result<Option<Vec<Slot>>> {
        if !self.on || self.most.is_some_and(|most| self.at >= most) {
            return Ok(None);
        }
        let mut inputs = vec![
            Slot::from(Value::from(Array::new(&[], &[self.at])?)),
            Slot::from(Value::from(Array::new(&[], &[true])?)),
        ];
        inputs.extend(self.carried.slots.iter().cloned());
        self.at += 1;
        Ok(Some(inputs))
    }

    fn reads(&self, _: &Call, output: usize) -> bool {
        match output.checked_sub(1 + self.carried.slots.len()) {
            Some(index) => self.stacks[index].wanted,
            None => output == 0 && self.asks,
        }
    }

    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()> {
        let mut made = made.into_iter();
        let condition = made.next().expect("the body has one");
        if self.asks {
            let condition = condition.value().array();
            let condition = condition.ok_or_else(|| call.invalid("a condition of no tensor"))?;
            self.on = truth(call, condition)?;
        }
        let names = &self.body.outputs[1..];
        self.carried.next(&mut made, names)?;
        stack_all(
            call,
            &mut self.stacks,
            made,
            &names[self.carried.slots.len()..],
        )
    }

    fn done(self: Box<Self>, call: &Call) -> Result<Vec<Slot>> {
        let first = 1 + self.carried.slots.len();
        let mut made = self.carried.slots;
        let mut held = call.room.holding();
        for (index, stack) in self.stacks.into_iter().enumerate() {
            let length = stack.count;
            let like = |call: &Call| declared(call, self.body, first + index);
            made.push(stack.given(call, length, &like, &mut held)?);
        }
        Ok(made)
    }
}

/// One walk along the tensors of a Scan.
struct Walk<'g> {
    body: &'g Graph,
    arrays: Vec<Array>,
    /// The axis of each, and whether it is walked from the end.
    ways: Vec<(usize, bool)>,
    length: usize,
    at: usize,
    /// What the elements of this pass take.
    held: Holding<'g>,
    carried: Carried<'g>,
    /// The type and shape of each state.
    like: Vec<Option<(ElementType, Vec<usize>)>>,
    stacks: Vec<Stack<'g>>,
}

impl<'g> Walk<'g> {
    fn new(
        node: &Node,
        body: &'g Graph,
        carried: Carried<'g>,
        arrays: Vec<Array>,
        ways: Vec<(usize, bool)>,
        length: usize,
    ) -> Walk<'g> {
        let room = carried.held.room;
        Walk {
            body,
            arrays,
            ways,
            length,
            at: 0,
            held: room.holding(),
            like: carried.slots.iter().map(Slot::tensor).collect(),
            stacks: stacks(room, node, carried.slots.len()..body.outputs.len(), 0),
            carried,
        }
    }

    fn next(&mut self, call: &Call) -> Result<Option<Vec<Slot>>> {
        if self.at == self.length {
            return Ok(None);
        }
        let mut inputs = self.carried.slots.clone();
        for (array, (axis, back)) in self.arrays.iter().zip(&self.ways) {
            let at = match back {
                true => self.length - 1 - self.at,
                false => self.at,
            };
            let slot = Slot::from(Value::from(element(call, array, *axis, at)?));
            self.held.take(slot.bytes(), "an element of a scan")?;
            inputs.push(slot);
        }
        self.at += 1;
        Ok(Some(inputs))
    }

    /// Whether it puts this output of the body on a stack.
    fn stacks_output(&self, output: usize) -> bool {
        let index = output.checked_sub(self.like.len());
        index.is_some_and(|index| self.stacks[index].wanted)
    }

    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()> {
        self.held.clear();
        let mut made = made.into_iter();
        let names = &self.body.outputs;
        self.carried.next(&mut made, names)?;
        for ((slot, like), name) in self.carried.slots.iter().zip(&self.like).zip(names) {
            let now = slot.tensor();
            if now.is_none() || now != *like {
                let what = format!("{name:?} of its body is not like the state before it");
                return Err(call.invalid(what));
            }
        }
        stack_all(call, &mut self.stacks, made, &names[self.like.len()..])
    }
}

/// The number of tensors to walk, which are the last inputs, and of the states before them.
fn walked_inputs(call: &Call, first: usize) -> Result<(usize, usize)> {
    let walked = call.int("num_scan_inputs", 0)?;
    let given = call.inputs.len().saturating_sub(first);
    let count = usize::try_from(walked).ok();
    let count = count
        .filter(|n| (1..=given).contains(n))
        .ok_or_else(|| call.invalid(format!("num_scan_inputs {walked} of {given} inputs")))?;
    Ok((given - count, count))
}

/// One number for each of `count` tensors, 0 unless given.
fn numbers(call: &Call, name: &str, count: usize) -> Result<Vec<i64>> {
    let given = call.list(name)?;
    let given = given.map_or_else(|| vec![0; count], <[i64]>::to_vec);
    match given.len() == count {
        true => Ok(given),
        false => Err(call.invalid(format!("{name} {given:?} for {count} tensors"))),
    }
}

/// Whether each of `count` tensors goes from the end.
fn directions(call: &Call, name: &str, count: usize) -> Result<Vec<bool>> {
    let given = numbers(call, name, count)?;
    match given.iter().all(|d| (0..=1).contains(d)) {
        true => Ok(given.into_iter().map(|d| d == 1).collect()),
        false => Err(call.invalid(format!("{name} {given:?}"))),
    }
}

struct Scan<'g> {
    walk: Walk<'g>,
    /// The axis of each output after the states, and whether it is filled from the end.
    ways: Vec<(i64, bool)>,
}

impl<'g> Scan<'g> {
    fn new(call: &Call<'g>, slots: &[Option<&Slot>], body: &'g Graph) -> Result<Scan<'g>> {
        let (states, count) = walked_inputs(call, 0)?;
        check_body(call, body, states + count, states, 0)?;
        let others = body.outputs.len() - states;
        let backs = directions(call, "scan_input_directions", count)?;
        let axes = numbers(call, "scan_input_axes", count)?;
        let to_backs = directions(call, "scan_output_directions", others)?;
        let to_axes = numbers(call, "scan_output_axes", others)?;
        let (mut arrays, mut ways, mut lengths) = (Vec::new(), Vec::new(), Vec::new());
        for (index, (axis, back)) in axes.into_iter().zip(backs).enumerate() {
            let array = call.array(states + index)?;
            let axis = call.axis(axis, array.shape().len())?;
            lengths.push(array.shape()[axis]);
            arrays.push(array.clone());
            ways.push((axis, back));
        }
        if lengths.iter().any(|length| *length != lengths[0]) {
            return Err(call.invalid(format!("scans {lengths:?} elements")));
        }
        let carried = Carried::new(call.room, initial(call, slots, 0..states)?);
        Ok(Scan {
            walk: Walk::new(call.node, body, carried, arrays, ways, lengths[0]),
            ways: to_axes.into_iter().zip(to_backs).collect(),
        })
    }
}

impl Passes for Scan<'_> {
    fn next(&mut self, call: &Call) -> Result<Option<Vec<Slot>>> {
        self.walk.next(call)
    }

    fn reads(&self, _: &Call, output: usize) -> bool {
        self.walk.stacks_output(output)
    }

    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()> {
        self.walk.take(call, made)
    }

    fn done(self: Box<Self>, call: &Call) -> Result<Vec<Slot>> {
        let Walk {
            body,
            carried,
            stacks,
            length,
            like: states,
            ..
        } = self.walk;
        let mut made = carried.slots;
        let mut held = call.room.holding();
        for (index, (stack, (axis, back))) in stacks.into_iter().zip(self.ways).enumerate() {
            if !stack.wanted {
                made.push(Slot::from(Value::Nothing));
                continue;
            }
            let like = |call: &Call| declared(call, body, states.len() + index);
            let array = stack.joined(call, length, &like, &mut held)?;
            let axis = call.axis(axis, array.shape().len())?;
            made.push(Slot::from(Value::from(placed(call, array, axis, back)?)));
        }
        Ok(made)
    }
}

/// Scan of operator set 8: over the second axis of each part of a batch by itself, with a length of
/// its own if there is a first input.
struct Batches<'g> {
    body: &'g Graph,
    initial: Vec<Array>,
    arrays: Vec<Array>,
    backs: Vec<bool>,
    longest: usize,
    /// How many passes each part makes, if it is not as many as there can be, and what the list
    /// takes.
    lengths: Option<Vec<usize>>,
    _listed: Holding<'g>,
    /// The part of the batch that is walked now, after `walked` others.
    walk: Option<Walk<'g>>,
    walked: usize,
    /// What the tensors of that part take: they are copies.
    held: Holding<'g>,
    finals: Vec<Stack<'g>>,
    others: Vec<Stack<'g>>,
}

impl<'g> Batches<'g> {
    fn new(call: &Call<'g>, body: &'g Graph) -> Result<Batches<'g>> {
        let (states, count) = walked_inputs(call, 1)?;
        check_body(call, body, states + count, states, 0)?;
        let backs = directions(call, "directions", count)?;
        let all = (1..call.inputs.len()).map(|at| call.array(at).cloned());
        let mut initial = all.collect::<Result<Vec<Array>>>()?;
        let arrays = initial.split_off(states);
        let first = arrays[0].shape();
        let [batch, longest, ..] = *first else {
            return Err(call.invalid(format!("scans {first:?}")));
        };
        if let Some(array) = arrays.iter().find(|a| !a.shape().starts_with(&first[..2])) {
            return Err(call.invalid(format!("scans {first:?} and {:?}", array.shape())));
        }
        if let Some(array) = initial.iter().find(|a| a.shape().first() != Some(&batch)) {
            let what = format!("a state of {:?} in a batch of {batch}", array.shape());
            return Err(call.invalid(what));
        }
        let mut listed = call.room.holding();
        let lengths = match call.optional(0)? {
            None => None,
            Some(array) => {
                let wrong =
                    || call.invalid(format!("sequence_lens are not {batch} of up to {longest}"));
                if array.shape() != [batch] {
                    return Err(wrong());
                }
                listed.take((batch * size_of::<usize>()) as u64, "sequence_lens")?;
                let given = call.ints(0)?.unwrap_or_default();
                // Collected into an Option it would grow, to more than what is held for it.
                let mut lengths = Vec::with_capacity(batch);
                for length in given {
                    let length = usize::try_from(length).ok().filter(|n| *n <= longest);
                    lengths.push(length.ok_or_else(wrong)?);
                }
                Some(lengths)
            }
        };
        Ok(Batches {
            body,
            backs,
            longest,
            lengths,
            _listed: listed,
            walk: None,
            walked: 0,
            held: call.room.holding(),
            finals: stacks(call.room, call.node, 0..states, 0),
            others: stacks(call.room, call.node, states..body.outputs.len(), 0),
            initial,
            arrays,
        })
    }

    /// Begins with the next part of the batch.
    fn begin(&mut self, call: &Call, length: usize) -> Result<Walk<'g>> {
        const PART: &str = "a part of a batch";
        let mut carried = Carried::new(self.held.room, Vec::new());
        for array in &self.initial {
            let state = Slot::from(Value::from(element(call, array, 0, self.walked)?));
            carried.held.take(state.bytes(), PART)?;
            carried.slots.push(state);
        }
        let mut arrays = Vec::new();
        for array in &self.arrays {
            let array = element(call, array, 0, self.walked)?;
            self.held.take(Value::from(array.clone()).bytes(), PART)?;
            arrays.push(array);
        }
        let ways = self.backs.iter().map(|back| (0, *back)).collect();
        self.walked += 1;
        Ok(Walk::new(
            call.node, self.body, carried, arrays, ways, length,
        ))
    }

    /// Puts what a part has made beside that of those before it.
    fn end(&mut self, call: &Call, walk: Walk) -> Result<()> {
        let names = &self.body.outputs;
        let states = self.initial.len();
        stack_all(call, &mut self.finals, walk.carried.slots, names)?;
        for (index, stack) in walk.stacks.into_iter().enumerate() {
            let name = &names[states + index];
            if stack.count == 0 {
                self.others[index].skip(call, name)?;
                continue;
            }
            let like = |call: &Call| declared(call, self.body, states + index);
            let mut held = call.room.holding();
            let array = stack.joined(call, self.longest, &like, &mut held)?;
            self.others[index].add(call, name, &array.into())?;
        }
        // The tensors of the part went with its walk.
        self.held.clear();
        Ok(())
    }
}

impl Passes for Batches<'_> {
    fn next(&mut self, call: &Call) -> Result<Option<Vec<Slot>>> {
        loop {
            if let Some(mut walk) = self.walk.take() {
                if let Some(inputs) = walk.next(call)? {
                    self.walk = Some(walk);
                    return Ok(Some(inputs));
                }
                self.end(call, walk)?;
            }
            if self.walked == self.arrays[0].shape()[0] {
                return Ok(None);
            }
            let length = (self.lengths.as_ref()).map_or(self.longest, |all| all[self.walked]);
            if length == 0 {
                // It takes its time too, and there can be very many.
                call.room.pass()?;
            }
            self.walk = Some(self.begin(call, length)?);
        }
    }

    fn reads(&self, _: &Call, output: usize) -> bool {
        let walk = self.walk.as_ref().expect("a pass is of a walk");
        // The last states of the part are put beside those of the others.
        let last = walk.at == walk.length;
        walk.stacks_output(output) || last && self.finals.get(output).is_some_and(|s| s.wanted)
    }

    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()> {
        let walk = self.walk.as_mut().expect("a pass is of a walk");
        walk.take(call, made)
    }

    fn done(self: Box<Self>, call: &Call) -> Result<Vec<Slot>> {
        let batch = self.arrays[0].shape()[0];
        let mut made = Vec::new();
        let mut held = call.room.holding();
        for (stack, state) in self.finals.into_iter().zip(&self.initial) {
            let like = |_: &Call| Ok((state.element_type(), state.shape()[1..].to_vec()));
            made.push(stack.given(call, batch, &like, &mut held)?);
        }
        for (index, stack) in self.others.into_iter().enumerate() {
            let like = |call: &Call| {
                let (kind, mut shape) = declared(call, self.body, self.initial.len() + index)?;
                shape.insert(0, self.longest);
                Ok((kind, shape))
            };
            made.push(stack.given(call, batch, &like, &mut held)?);
        }
        Ok(made)
    }
}

/// SequenceMap: a pass for each element of its sequences. A tensor is whole in each of them.
struct Mapped<'g> {
    body: &'g Graph,
    inputs: Vec<Slot>,
    length: usize,
    at: usize,
    made: Vec<Vec<Value>>,
    held: Holding<'g>,
}

impl<'g> Mapped<'g> {
    fn new(call: &Call<'g>, slots: &[Option<&Slot>], body: &'g Graph) -> Result<Mapped<'g>> {
        check_body(call, body, slots.len(), 1, 0)?;
        let inputs = initial(call, slots, 0..slots.len())?;
        let length = |slot: &Slot| match slot.value() {
            Value::Sequence(all) => Some(all.len()),
            _ => None,
        };
        let first = inputs.first().and_then(length);
        let first = first.ok_or_else(|| call.invalid("its first input is no sequence"))?;
        if let Some(other) = inputs.iter().filter_map(length).find(|n| *n != first) {
            return Err(call.invalid(format!("sequences of {first} and {other}")));
        }
        for (at, slot) in inputs.iter().enumerate() {
            let tensors = match slot.value() {
                Value::Sequence(all) => all.iter().all(|value| value.array().is_some()),
                value => value.array().is_some(),
            };
            if !tensors {
                let what = format!("input {at} is or has something that is no tensor");
                return Err(call.invalid(what));
            }
        }
        Ok(Mapped {
            body,
            inputs,
            length: first,
            at: 0,
            made: body.outputs.iter().map(|_| Vec::new()).collect(),
            held: call.room.holding(),
        })
    }
}

impl Passes for Mapped<'_> {
    fn next(&mut self, _: &Call) -> Result<Option<Vec<Slot>>> {
        if self.at == self.length {
            return Ok(None);
        }
        let inputs = self.inputs.iter().map(|slot| match slot.value() {
            Value::Sequence(all) => Slot::from(all[self.at].clone()),
            _ => slot.clone(),
        });
        let inputs = inputs.collect();
        self.at += 1;
        Ok(Some(inputs))
    }

    fn reads(&self, call: &Call, output: usize) -> bool {
        wants(call.node, output)
    }

    fn take(&mut self, call: &Call, made: Vec<Slot>) -> Result<()> {
        for (index, (slot, name)) in made.iter().zip(&self.body.outputs).enumerate() {
            if !wants(call.node, index) {
                continue;
            }
            if slot.value().array().is_none() {
                return Err(call.invalid(format!("{name:?} of its body is no tensor")));
            }
            self.held.take(slot.bytes(), name)?;
            self.made[index].push(slot.value().clone());
        }
        Ok(())
    }

    fn done(self: Box<Self>, _: &Call) -> Result<Vec<Slot>> {
        let made = self.made.into_iter();
        Ok(made.map(|v| Slot::from(Value::Sequence(v))).collect())
    }
}

/// Elements of one type and shape, put one after another.
struct Stack<'g> {
    /// The node gives them. Else nothing is kept.
    wanted: bool,
    like: Option<(ElementType, Vec<usize>)>,
    count: usize,
    /// How many of zeros come before the first one.
    skipped: usize,
    bytes: Vec<u8>,
    strings: Vec<String>,
    held: Holding<'g>,
}

/// The element at `at` along `axis` of a tensor, without that axis.
fn element(call: &Call, array: &Array, axis: usize, at: usize) -> Result<Array> {
    let mut shape = array.shape().to_vec();
    let mut steps = strides(&shape);
    shape.remove(axis);
    let step = steps.remove(axis);
    call.elements(&shape)?;
    if array.len() == 0 {
        // The other sizes can be so large that a place has no number.
        return Ok(array.reshaped(shape));
    }
    let offsets = walk(&shape, (at * step) as isize, &signed(steps));
    call.take(array, shape, &offsets, None)
}

/// A tensor whose first axis comes to stand at `axis`, from its end if `back`.
fn placed(call: &Call, array: Array, axis: usize, back: bool) -> Result<Array> {
    if axis == 0 && !back {
        return Ok(array);
    }
    let mut shape = array.shape().to_vec();
    if array.len() == 0 {
        // As in `element`.
        let length = shape.remove(0);
        shape.insert(axis, length);
        return Ok(array.reshaped(shape));
    }
    let mut steps = signed(strides(&shape));
    let (length, step) = (shape.remove(0), steps.remove(0));
    shape.insert(axis, length);
    steps.insert(axis, if back { -step } else { step });
    call.elements(&shape)?;
    let first = if back {
        (length as isize - 1) * step
    } else {
        0
    };
    let offsets = walk(&shape, first, &steps);
    call.take(&array, shape, &offsets, None)
}

impl<'g> Stack<'g> {
    fn new(room: &'g Room, wanted: bool) -> Stack<'g> {
        Stack {
            wanted,
            like: None,
            count: 0,
            skipped: 0,
            bytes: Vec::new(),
            strings: Vec::new(),
            held: room.holding(),
        }
    }

    fn add(&mut self, call: &Call, name: &str, value: &Value) -> Result<()> {
        let Some(array) = value.array() else {
            return Err(call.invalid(format!("{name:?} of its body is no tensor")));
        };
        let like = (array.element_type(), array.shape().to_vec());
        match &self.like {
            Some(first) if *first != like => {
                return Err(call.invalid(format!(
                    "{name:?} of its body is {} {:?}, and was {} {:?}",
                    like.0, like.1, first.0, first.1
                )));
            }
            Some(_) => {}
            None => {
                self.like = Some(like);
                for _ in 0..std::mem::take(&mut self.skipped) {
                    self.zeros(call, name)?;
                }
            }
        }
        self.held.take(value.bytes(), name)?;
        self.count += 1;
        match (array.bytes(), array.strings()) {
            (Some(bytes), _) => {
                grow(call, &mut self.bytes, bytes.len())?;
                self.bytes.extend_from_slice(bytes);
            }
            (_, strings) => {
                let strings = strings.unwrap_or_default();
                grow(call, &mut self.strings, strings.len())?;
                self.strings.extend_from_slice(strings);
            }
        }
        Ok(())
    }

    /// Adds one of zeros, of the type and shape of the others: they can come later.
    fn skip(&mut self, call: &Call, name: &str) -> Result<()> {
        if self.like.is_some() {
            return self.zeros(call, name);
        }
        self.skipped += 1;
        Ok(())
    }

    fn zeros(&mut self, call: &Call, name: &str) -> Result<()> {
        let (kind, shape) = self.like.as_ref().expect("there is another one");
        // As many as one that is in memory has.
        let total = count(shape).expect("it is in memory");
        self.count += 1;
        let Some(size) = element_size(*kind) else {
            self.held.take(24 * total as u64, name)?;
            grow(call, &mut self.strings, total)?;
            self.strings
                .resize(self.strings.len() + total, String::new());
            return Ok(());
        };
        self.held.take((total * size) as u64, name)?;
        grow(call, &mut self.bytes, total * size)?;
        self.bytes.resize(self.bytes.len() + total * size, 0);
        Ok(())
    }

    /// All of them in one tensor, up to `length` of them with zeros. `like` is for none. The tensor
    /// counts in `made`, which has to live as long as nothing else counts it.
    fn joined(
        mut self,
        call: &Call,
        length: usize,
        like: Like,
        made: &mut Holding,
    ) -> Result<Array> {
        const JOINED: &str = "what the passes give";
        // The tensor takes their place.
        self.held.clear();
        let (kind, inner) = match self.like.take() {
            Some(like) => like,
            None => like(call)?,
        };
        let mut shape = vec![length];
        shape.extend(inner);
        let total = call.elements(&shape)?;
        if kind == ElementType::String {
            call.bytes_fit((total as u64).saturating_mul(24), &shape)?;
            let letters = self.strings.iter().map(|s| s.len() as u64).sum::<u64>();
            made.take(24 * total as u64 + letters, JOINED)?;
            self.strings.resize(total, String::new());
            self.strings.shrink_to_fit();
            return Array::from_strings(&shape, self.strings);
        }
        let size = element_size(kind)
            .ok_or_else(|| call.unsupported(format!("a tensor of {kind} without elements")))?;
        made.take((total * size) as u64, JOINED)?;
        self.bytes.resize(total * size, 0);
        self.bytes.shrink_to_fit();
        Array::from_bytes(kind, &shape, self.bytes)
    }

    /// [`joined`](Self::joined) as an output of the node.
    fn given(self, call: &Call, length: usize, like: Like, made: &mut Holding) -> Result<Slot> {
        Ok(Slot::from(match self.wanted {
            true => self.joined(call, length, like, made)?.into(),
            false => Value::Nothing,
        }))
    }
}

/// Makes a list ready for `more`. It is copied to a longer one, if there is room for that: twice as
/// long, or near the end of the room a little longer, so that the copies stay few.
fn grow<T>(call: &Call, list: &mut Vec<T>, more: usize) -> Result<()> {
    let needed = list.len() + more;
    if needed <= list.capacity() {
        return Ok(());
    }
    let size = |length: usize| (length as u64).saturating_mul(size_of::<T>() as u64);
    let fits = |length: usize| call.bytes_fit(size(length), [needed]);
    let twice = needed.max(list.len().saturating_mul(2));
    let little = needed.saturating_add(list.len() / 8);
    let length = if fits(twice).is_ok() { twice } else { little };
    fits(length)?;
    list.reserve_exact(length - list.len());
    Ok(())
}

/// What the elements would be when there are none.
type Like<'l> = &'l dyn Fn(&Call) -> Result<(ElementType, Vec<usize>)>;

/// One for each of these outputs of the body, of which the first `own` are not of the node.
fn stacks<'g>(
    room: &'g Room,
    node: &Node,
    outputs: std::ops::Range<usize>,
    own: usize,
) -> Vec<Stack<'g>> {
    let stack = |output| Stack::new(room, wants(node, output - own));
    outputs.map(stack).collect()
}

/// Whether the node gives this output a name.
fn wants(node: &Node, output: usize) -> bool {
    node.outputs
        .get(output)
        .is_some_and(|name| !name.is_empty())
}

/// Puts one more on each stack.
fn stack_all(
    call: &Call,
    stacks: &mut [Stack],
    made: impl IntoIterator<Item = Slot>,
    names: &[String],
) -> Result<()> {
    for ((stack, slot), name) in stacks.iter_mut().zip(made).zip(names) {
        if stack.wanted {
            stack.add(call, name, slot.value())?;
        }
    }
    Ok(())
}

/// The states that go from one pass to the next, and the bytes that they take.
struct Carried<'g> {
    slots: Vec<Slot>,
    held: Holding<'g>,
}

impl<'g> Carried<'g> {
    /// The first ones are held by the graph around, as are the last ones once the node is done.
    fn new(room: &'g Room, slots: Vec<Slot>) -> Carried<'g> {
        Carried {
            slots,
            held: room.holding(),
        }
    }

    /// Takes as many from `made`, whose names these are.
    fn next(&mut self, made: &mut impl Iterator<Item = Slot>, names: &[String]) -> Result<()> {
        let slots: Vec<Slot> = made.take(self.slots.len()).collect();
        // Those before go once these are there.
        let mut held = self.held.room.holding();
        for (slot, name) in slots.iter().zip(names) {
            held.take(slot.bytes(), name)?;
        }
        (self.slots, self.held) = (slots, held);
        Ok(())
    }
}

/// The only element of a tensor of booleans.
fn truth(call: &Call, array: &Array) -> Result<bool> {
    if array.len() != 1 {
        return Err(call.invalid(format!("a condition of {} values", array.len())));
    }
    Ok(array.to_vec::<bool>()?[0])
}

/// What the file says of an output of a body that never ran. A dimension that it leaves open is 0.
fn declared(call: &Call, body: &Graph, index: usize) -> Result<(ElementType, Vec<usize>)> {
    let (kind, shape) = &body.declared[index];
    let unknown = |what: &str| {
        let name = super::rewrite::told(&format!("{:?}", body.outputs[index]));
        call.unsupported(format!(
            "no pass, and the file does not give the {what} of {name} of its body"
        ))
    };
    if *kind == ElementType::Other(0) {
        return Err(unknown("type"));
    }
    let Some(shape) = shape else {
        return Err(unknown("shape"));
    };
    let size = |d: &Dim| match d {
        Dim::Fixed(size) => *size,
        Dim::Free(_) => 0,
    };
    let shape = shape.iter().map(size).collect();
    Ok((*kind, shape))
}
