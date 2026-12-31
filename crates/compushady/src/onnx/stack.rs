//! What the passes of a loop make, put one after another in one tensor, and the way back: one
//! element of a tensor for a pass.

use super::cpu::{Call, Holding, Node, Room, signed, strides, walk};
use super::islands::Slot;
use super::runner::Graph;
use super::value::{Array, Value, count, element_size};
use super::{Dim, ElementType};
use crate::Result;

/// Elements of one type and shape, put one after another.
pub(super) struct Stack<'g> {
    /// The node gives them. Else nothing is kept.
    pub(super) wanted: bool,
    like: Option<(ElementType, Vec<usize>)>,
    pub(super) count: usize,
    /// How many of zeros come before the first one.
    skipped: usize,
    bytes: Vec<u8>,
    strings: Vec<String>,
    held: Holding<'g>,
}

/// The element at `at` along `axis` of a tensor, without that axis.
pub(super) fn element(call: &Call, array: &Array, axis: usize, at: usize) -> Result<Array> {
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
pub(super) fn placed(call: &Call, array: Array, axis: usize, back: bool) -> Result<Array> {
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
    pub(super) fn new(room: &'g Room, wanted: bool) -> Stack<'g> {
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

    pub(super) fn add(&mut self, call: &Call, name: &str, value: &Value) -> Result<()> {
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
    pub(super) fn skip(&mut self, call: &Call, name: &str) -> Result<()> {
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
    pub(super) fn joined(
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
    pub(super) fn given(
        self,
        call: &Call,
        length: usize,
        like: Like,
        made: &mut Holding,
    ) -> Result<Slot> {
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
pub(super) type Like<'l> = &'l dyn Fn(&Call) -> Result<(ElementType, Vec<usize>)>;

/// One for each of these outputs of the body, of which the first `own` are not of the node.
pub(super) fn stacks<'g>(
    room: &'g Room,
    node: &Node,
    outputs: std::ops::Range<usize>,
    own: usize,
) -> Vec<Stack<'g>> {
    let stack = |output| Stack::new(room, wants(node, output - own));
    outputs.map(stack).collect()
}

/// Whether the node gives this output a name.
pub(super) fn wants(node: &Node, output: usize) -> bool {
    node.outputs
        .get(output)
        .is_some_and(|name| !name.is_empty())
}

/// Puts one more on each stack.
pub(super) fn stack_all(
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

/// What the file says of an output of a body that never ran. A dimension that it leaves open is 0.
pub(super) fn declared(
    call: &Call,
    body: &Graph,
    index: usize,
) -> Result<(ElementType, Vec<usize>)> {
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
