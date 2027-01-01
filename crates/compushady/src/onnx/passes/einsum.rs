//! The equation of an Einsum, as views of its inputs.

use crate::onnx::graph::Node;
use crate::onnx::view::View;
use crate::{Error, Result};

/// A dimension that the equation names: by a letter, or one of those of `...`, counted from the
/// last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Axis {
    Rest(usize),
    Letter(char),
}

pub(crate) struct Terms {
    /// Of each input, over the dimensions of the output and then `sums`.
    pub views: Vec<View>,
    pub shape: Vec<usize>,
    /// The sizes of the dimensions that the output does not have.
    pub sums: Vec<usize>,
}

fn invalid(node: &Node, what: impl std::fmt::Display) -> Error {
    Error::Value(format!("ONNX node {:?}: {what}", node.name))
}

/// The dimensions of one term, of which `rest` are those of its `...`.
fn axes(node: &Node, term: &str, rest: usize) -> Result<Vec<Axis>> {
    let wrong = || invalid(node, format!("the term {term:?} of an Einsum"));
    let (before, after) = match term.split_once("...") {
        Some((before, after)) => (before, Some(after)),
        None => (term, None),
    };
    let letters = |part: &str| -> Result<Vec<Axis>> {
        let letter = |c: char| c.is_ascii_alphabetic().then_some(Axis::Letter(c));
        part.chars()
            .map(letter)
            .collect::<Option<_>>()
            .ok_or_else(wrong)
    };
    let mut axes = letters(before)?;
    if let Some(after) = after {
        axes.extend((0..rest).rev().map(Axis::Rest));
        axes.extend(letters(after)?);
    }
    Ok(axes)
}

/// Reads `equation` for inputs of these shapes: at least one, at most two.
pub(crate) fn terms(node: &Node, equation: &str, shapes: &[&[usize]]) -> Result<Terms> {
    if shapes.len() > 2 {
        return Err(Error::Unsupported(format!(
            "ONNX node {:?}: Einsum of {} inputs, at most 2 are supported",
            node.name,
            shapes.len()
        )));
    }
    // A tensor has at most 32 dimensions: a longer equation fits none.
    if equation.len() > 512 {
        return Err(invalid(
            node,
            "an Einsum equation of more than 512 characters",
        ));
    }
    let equation: String = equation.chars().filter(|c| *c != ' ').collect();
    let (left, right) = match equation.split_once("->") {
        Some((left, right)) => (left, Some(right)),
        None => (&equation[..], None),
    };
    let given: Vec<&str> = left.split(',').collect();
    if given.len() != shapes.len() {
        let what = format!(
            "{equation:?} is of {} inputs, not {}",
            given.len(),
            shapes.len()
        );
        return Err(invalid(node, what));
    }
    // Every dimension with its size; the sizes of one that is in both inputs broadcast.
    let mut sizes: Vec<(Axis, usize)> = Vec::new();
    let mut inputs = Vec::new();
    let mut most = 0;
    for (term, shape) in given.iter().zip(shapes) {
        let letters = term.replacen("...", "", 1).len();
        let rest = shape.len().checked_sub(letters);
        let fits = |rest: &usize| *rest == 0 || term.contains("...");
        let rest = rest.filter(fits).ok_or_else(|| {
            invalid(
                node,
                format!("the term {term:?} of an Einsum for an input of {shape:?}"),
            )
        })?;
        most = most.max(rest);
        let axes = axes(node, term, rest)?;
        for (at, (axis, size)) in axes.iter().zip(*shape).enumerate() {
            // Only between inputs does a size of 1 repeat.
            let first = axes[..at].iter().position(|earlier| earlier == axis);
            if first.is_some_and(|first| shape[first] != *size) {
                let what = format!("the term {term:?} of an Einsum for an input of {shape:?}");
                return Err(invalid(node, what));
            }
            match sizes.iter_mut().find(|(known, _)| known == axis) {
                None => sizes.push((*axis, *size)),
                Some((_, known)) if *known == 1 => *known = *size,
                Some((_, known)) if *size == 1 || known == size => {}
                Some((_, known)) => {
                    let what = format!("a dimension of {equation:?} is {known} and {size}");
                    return Err(invalid(node, what));
                }
            }
        }
        inputs.push(axes);
    }
    let output = match right {
        Some(term) => {
            if most > 0 && !term.contains("...") {
                let what = format!("the output of {equation:?} leaves out the dimensions of ...");
                return Err(invalid(node, what));
            }
            axes(node, term, most)?
        }
        // The dimensions of `...`, then the letters there is one of, in the order of the alphabet.
        None => {
            let times = |axis: &Axis| inputs.iter().flatten().filter(|a| *a == axis).count();
            let named = sizes.iter().map(|(axis, _)| *axis);
            let mut letters: Vec<Axis> = named
                .filter(|axis| matches!(axis, Axis::Letter(_)) && times(axis) == 1)
                .collect();
            letters.sort();
            (0..most).rev().map(Axis::Rest).chain(letters).collect()
        }
    };
    let mut shape = Vec::new();
    for (index, axis) in output.iter().enumerate() {
        let size = sizes.iter().find(|(known, _)| known == axis);
        match size.filter(|_| !output[..index].contains(axis)) {
            Some((_, size)) => shape.push(*size),
            None => return Err(invalid(node, format!("the output of {equation:?}"))),
        }
    }
    let summed: Vec<(Axis, usize)> = (sizes.iter().copied())
        .filter(|(axis, _)| !output.contains(axis))
        .collect();
    let all: Vec<Axis> = output
        .iter()
        .copied()
        .chain(summed.iter().map(|(a, _)| *a))
        .collect();
    let views = inputs.iter().zip(shapes).map(|(axes, shape)| {
        let own = View::of(shape);
        // A letter that the term repeats walks the diagonal; a dimension of 1 repeats its value.
        let stride = |axis: &Axis| {
            let places = (0..axes.len()).filter(|at| axes[*at] == *axis && shape[*at] != 1);
            places.fold(0i64, |sum, at| sum.saturating_add(own.strides[at]))
        };
        View {
            offset: 0,
            strides: all.iter().map(stride).collect(),
        }
    });
    Ok(Terms {
        views: views.collect(),
        shape,
        sums: summed.into_iter().map(|(_, size)| size).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::graph::{Kinds, Op};

    fn read(equation: &str, shapes: &[&[usize]]) -> Result<Terms> {
        let node = Node {
            source: 0,
            kinds: Kinds::Any,
            name: "e".into(),
            op: Op::Identity,
            inputs: vec![],
            outputs: vec![],
        };
        terms(&node, equation, shapes)
    }

    #[track_caller]
    fn check(
        (equation, shapes): (&str, &[&[usize]]),
        shape: &[usize],
        sums: &[usize],
        strides: &[&[i64]],
    ) {
        let terms = read(equation, shapes).unwrap();
        assert_eq!(
            (&terms.shape[..], &terms.sums[..]),
            (shape, sums),
            "{equation}"
        );
        let found: Vec<&[i64]> = terms.views.iter().map(|view| &view.strides[..]).collect();
        assert_eq!(found, strides, "{equation}");
    }

    #[test]
    fn equations() {
        let matrices: &[&[usize]] = &[&[2, 3], &[3, 4]];
        check(
            ("ij,jk->ik", matrices),
            &[2, 4],
            &[3],
            &[&[3, 0, 1], &[0, 1, 4]],
        );
        check(
            (" ij , jk ", matrices),
            &[2, 4],
            &[3],
            &[&[3, 0, 1], &[0, 1, 4]],
        );
        // In the order of the alphabet, not of the inputs.
        check(("ba", &[&[2, 3]]), &[3, 2], &[], &[&[1, 3]]);
        check(("ii->i", &[&[3, 3]]), &[3], &[], &[&[4]]);
        check(("ii", &[&[3, 3]]), &[], &[3], &[&[4]]);
        check(("ij->", &[&[2, 3]]), &[], &[2, 3], &[&[3, 1]]);
        check((",->", &[&[], &[]]), &[], &[], &[&[], &[]]);
        check(
            ("i,j->ij", &[&[2], &[3]]),
            &[2, 3],
            &[],
            &[&[1, 0], &[0, 1]],
        );
        // The dimensions of ... line up at the last.
        check(
            ("...ij,...j->...i", &[&[5, 1, 2, 3], &[4, 3]]),
            &[5, 4, 2],
            &[3],
            &[&[6, 0, 3, 1], &[0, 3, 0, 1]],
        );
        check(("...i", &[&[2, 3]]), &[2, 3], &[], &[&[3, 1]]);
        // A size of 1 repeats.
        check(("i,i->i", &[&[1], &[3]]), &[3], &[], &[&[0], &[1]]);
        // One scalar, as it is.
        check(("", &[&[]]), &[], &[], &[&[]]);
    }

    #[test]
    fn equations_that_do_not_fit() {
        let square: &[&[usize]] = &[&[2, 2]];
        for (equation, shapes) in [
            ("", square),
            ("i", square),
            ("ijk", square),
            ("ij,jk->ik", square),
            ("i1->i", square),
            ("ij->ik", square),
            ("ij->ii", square),
            ("i.j->i", square),
            ("...i...->i", square),
            ("...i->i", square),
            ("ij->i->j", square),
            ("ij,jk->ik", &[&[2, 3], &[4, 2]]),
            (&"i".repeat(600), square),
            // Within one term, a 1 does not repeat.
            ("ii->i", &[&[1, 3]]),
            ("ii", &[&[3, 1]]),
            ("ii,i->i", &[&[1, 3], &[3]]),
        ] {
            let Err(Error::Value(message)) = read(equation, shapes) else {
                panic!("{equation}")
            };
            assert!(message.contains("\"e\""), "{message}");
        }
        let three: &[&[usize]] = &[&[2], &[2], &[2]];
        assert!(matches!(
            read("i,i,i->i", three),
            Err(Error::Unsupported(_))
        ));
    }
}
