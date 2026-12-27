//! Einsum, of any number of inputs: a sum over every place of all the letters together.

use super::{Call, strides, walk};
use crate::Result;
use crate::onnx::value::{Array, Numbers, Value};

/// The dimensions of one term. Those of `...` are digits from the last: they broadcast by it.
fn letters(call: &Call, term: &str, rank: Option<usize>, rest: &mut usize) -> Result<Vec<char>> {
    let wrong = || call.invalid(format!("the term {term:?}"));
    let named = |part: &str| part.chars().all(|c| c.is_ascii_alphabetic());
    let Some((before, after)) = term.split_once("...") else {
        return if named(term) && rank.is_none_or(|r| r == term.len()) {
            Ok(term.chars().collect())
        } else {
            Err(wrong())
        };
    };
    if !named(before) || !named(after) {
        return Err(wrong());
    }
    let hidden = match rank {
        Some(rank) => rank
            .checked_sub(before.len() + after.len())
            .ok_or_else(wrong)?,
        None => *rest,
    };
    *rest = (*rest).max(hidden);
    let digits = (0..hidden as u32)
        .rev()
        .filter_map(|i| char::from_u32(0xE000 + i));
    Ok(before.chars().chain(digits).chain(after.chars()).collect())
}

pub(super) fn einsum(call: &Call) -> Result<Vec<Value>> {
    let arrays = call.arrays()?;
    let equation: String = call.text("equation", "")?.split_whitespace().collect();
    if equation.is_empty() {
        return Err(call.invalid("no equation"));
    }
    let (left, right) = match equation.split_once("->") {
        Some((left, right)) => (left, Some(right)),
        None => (equation.as_str(), None),
    };
    let mut rest = 0;
    let given: Vec<&str> = left.split(',').collect();
    if given.len() != arrays.len() {
        return Err(call.invalid(format!("{equation:?} of {} inputs", arrays.len())));
    }
    let mut terms = Vec::new();
    for (term, array) in given.iter().zip(&arrays) {
        if array.element_type() != arrays[0].element_type() {
            return Err(call.invalid("inputs of different types"));
        }
        terms.push(letters(call, term, Some(array.shape().len()), &mut rest)?);
    }
    let out = match right {
        Some(right) => letters(call, right, None, &mut rest)?,
        None => {
            // The dimensions of `...`, then the letters that are there once, sorted.
            let mut all: Vec<char> = terms.concat();
            all.sort();
            let hidden = (0..rest as u32)
                .rev()
                .filter_map(|i| char::from_u32(0xE000 + i));
            let once =
                |c: &&char| c.is_ascii_alphabetic() && all.iter().filter(|a| a == c).count() == 1;
            hidden.chain(all.iter().filter(once).copied()).collect()
        }
    };
    // All of them: those of the output first.
    let mut order = out.clone();
    for c in terms.concat() {
        if !order.contains(&c) {
            order.push(c);
        }
    }
    let mut sizes = vec![0; order.len()];
    let mut moves = Vec::new();
    for (term, array) in terms.iter().zip(&arrays) {
        let mut steps = vec![0isize; order.len()];
        for ((c, size), stride) in term.iter().zip(array.shape()).zip(strides(array.shape())) {
            let at = order.iter().position(|o| o == c).expect("all are listed");
            if sizes[at] <= 1 && (sizes[at] == 0 || *size != 1) {
                sizes[at] = *size;
            }
            // A dimension of 1 broadcasts, as everywhere in ONNX.
            if *size != sizes[at] && *size != 1 {
                return Err(
                    call.invalid(format!("{equation:?}: {c:?} is {size} and {}", sizes[at]))
                );
            }
            if *size != 1 {
                steps[at] += stride as isize;
            }
        }
        moves.push(steps);
    }
    let twice = (1..out.len()).any(|i| out[..i].contains(&out[i]));
    if twice || out.iter().any(|c| !terms.iter().any(|t| t.contains(c))) {
        return Err(call.invalid(format!("the output of {equation:?}")));
    }
    let (shape, summed) = (sizes[..out.len()].to_vec(), sizes[out.len()..].to_vec());
    let total = call.elements(&shape)?;
    call.elements(&summed)?;
    let firsts: Vec<_> = moves
        .iter()
        .map(|m| walk(&shape, 0, &m[..out.len()]))
        .collect();
    let others: Vec<_> = moves
        .iter()
        .map(|m| walk(&summed, 0, &m[out.len()..]))
        .collect();
    let terms = others[0].len();
    let numbers = arrays
        .iter()
        .map(|a| a.numbers())
        .collect::<Result<Vec<_>>>()?;
    let integers = matches!(numbers[0], Numbers::Integers(_));
    let made = if integers {
        let factor = |i: usize, at: usize, s: usize| match &numbers[i] {
            Numbers::Integers(v) => v[firsts[i][at] + others[i][s]],
            Numbers::Floats(_) => unreachable!("they are of one type"),
        };
        Numbers::Integers(
            (0..total)
                .map(|at| {
                    (0..terms).fold(0i128, |sum, s| {
                        sum.wrapping_add(
                            (0..numbers.len()).fold(1i128, |p, i| p.wrapping_mul(factor(i, at, s))),
                        )
                    })
                })
                .collect(),
        )
    } else {
        let factor = |i: usize, at: usize, s: usize| match &numbers[i] {
            Numbers::Floats(v) => v[firsts[i][at] + others[i][s]],
            Numbers::Integers(_) => unreachable!("they are of one type"),
        };
        Numbers::Floats(
            (0..total)
                .map(|at| {
                    (0..terms)
                        .map(|s| {
                            (0..numbers.len())
                                .map(|i| factor(i, at, s))
                                .product::<f64>()
                        })
                        .sum()
                })
                .collect(),
        )
    };
    Ok(vec![
        Array::of_numbers(arrays[0].element_type(), shape, &made)?.into(),
    ])
}
