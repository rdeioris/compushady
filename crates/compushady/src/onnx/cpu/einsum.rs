//! Einsum, of any number of inputs: a sum over every place of all the letters together.

use super::{Call, Room, strides, walk};
use crate::Result;
use crate::onnx::graph::few_dimensions;
use crate::onnx::value::{Array, Numbers, Value};

/// The private characters that stand for the dimensions of `...`, which are at most as many as a
/// tensor has.
fn hidden(count: usize) -> impl Iterator<Item = char> {
    (0..count as u32).filter_map(|i| char::from_u32(0xE000 + i))
}

/// The dimensions of one term. `ellipsis` is how many `...` stands for, once a term has said it.
fn letters(
    call: &Call,
    term: &str,
    rank: Option<usize>,
    ellipsis: &mut Option<usize>,
) -> Result<Vec<char>> {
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
    let count = match rank {
        Some(rank) => {
            let count = rank
                .checked_sub(before.len() + after.len())
                .ok_or_else(wrong)?;
            if *ellipsis.get_or_insert(count) != count {
                return Err(call.invalid("`...` for different numbers of dimensions"));
            }
            count
        }
        None => ellipsis.unwrap_or(0),
    };
    Ok(before
        .chars()
        .chain(hidden(count))
        .chain(after.chars())
        .collect())
}

/// The terms of the inputs and that of the output.
fn parse(call: &Call, arrays: &[&Array]) -> Result<(Vec<Vec<char>>, Vec<char>)> {
    let equation: String = call.text("equation", "")?.split_whitespace().collect();
    if equation.is_empty() {
        return Err(call.invalid("no equation"));
    }
    let (left, right) = match equation.split_once("->") {
        Some((left, right)) => (left, Some(right)),
        None => (equation.as_str(), None),
    };
    let mut ellipsis = None;
    let given: Vec<&str> = left.split(',').collect();
    if given.len() != arrays.len() {
        return Err(call.invalid(format!("{equation:?} of {} inputs", arrays.len())));
    }
    let mut terms = Vec::new();
    for (term, array) in given.iter().zip(arrays) {
        if array.element_type() != arrays[0].element_type() {
            return Err(call.invalid("inputs of different types"));
        }
        let rank = Some(array.shape().len());
        terms.push(letters(call, term, rank, &mut ellipsis)?);
    }
    let out = match right {
        Some(right) => letters(call, right, None, &mut ellipsis)?,
        None => {
            // The dimensions of `...`, then the letters that are there once, sorted.
            let mut all: Vec<char> = terms.concat();
            all.sort();
            let once = all
                .chunk_by(|a, b| a == b)
                .filter(|same| same.len() == 1 && same[0].is_ascii_alphabetic());
            hidden(ellipsis.unwrap_or(0))
                .chain(once.map(|same| same[0]))
                .collect()
        }
    };
    // Before the searches in it: the text can be long.
    few_dimensions(out.len(), || "the output".into())?;
    let twice = (1..out.len()).any(|i| out[..i].contains(&out[i]));
    if twice || out.iter().any(|c| !terms.iter().any(|t| t.contains(c))) {
        return Err(call.invalid(format!("the output of {equation:?}")));
    }
    Ok((terms, out))
}

/// For each element of the output the sum, over the `count` places of the summed letters, of the
/// products of the elements that the inputs have there.
fn sum(
    numbers: &[Numbers],
    firsts: &[Vec<usize>],
    others: &[Vec<usize>],
    total: usize,
    count: usize,
    room: &Room,
) -> Result<Numbers> {
    let each = count.saturating_mul(numbers.len());
    Ok(if matches!(numbers[0], Numbers::Integers(_)) {
        let factor = |i: usize, at: usize, s: usize| match &numbers[i] {
            Numbers::Integers(v) => v[firsts[i][at] + others[i][s]],
            Numbers::Floats(_) => unreachable!("they are of one type"),
        };
        Numbers::Integers(
            (0..total)
                .map(|at| {
                    room.work(each)?;
                    Ok((0..count).fold(0i128, |sum, s| {
                        sum.wrapping_add(
                            (0..numbers.len()).fold(1i128, |p, i| p.wrapping_mul(factor(i, at, s))),
                        )
                    }))
                })
                .collect::<Result<_>>()?,
        )
    } else {
        let factor = |i: usize, at: usize, s: usize| match &numbers[i] {
            Numbers::Floats(v) => v[firsts[i][at] + others[i][s]],
            Numbers::Integers(_) => unreachable!("they are of one type"),
        };
        Numbers::Floats(
            (0..total)
                .map(|at| {
                    room.work(each)?;
                    Ok((0..count)
                        .map(|s| {
                            (0..numbers.len())
                                .map(|i| factor(i, at, s))
                                .product::<f64>()
                        })
                        // Not `sum`: that of nothing is -0.
                        .fold(0.0, |sum, v| sum + v))
                })
                .collect::<Result<_>>()?,
        )
    })
}

pub(super) fn einsum(call: &Call) -> Result<Vec<Value>> {
    let arrays = call.arrays()?;
    call.numeric(&arrays)?;
    let (terms, out) = parse(call, &arrays)?;
    // All of them: those of the output first.
    let mut order = out.clone();
    for c in terms.concat() {
        if !order.contains(&c) {
            order.push(c);
        }
    }
    let summed_letters = order.len() - out.len();
    few_dimensions(summed_letters, || "the summed letters".into())?;
    // A step of every input for every letter: any number of inputs.
    let each = order.len() as u64 * 8 + 24;
    let steps_bytes = (arrays.len() as u64).saturating_mul(each);
    call.bytes_fit(steps_bytes, order.len())?;
    let mut sizes = vec![None; order.len()];
    let mut moves = Vec::new();
    for (term, array) in terms.iter().zip(&arrays) {
        let mut steps = vec![0isize; order.len()];
        let dimensions = term.iter().zip(array.shape());
        for (i, ((c, size), stride)) in dimensions.zip(strides(array.shape())).enumerate() {
            let at = order.iter().position(|o| o == c).expect("all are listed");
            let differ = |other: usize| {
                let equation = call.text("equation", "").unwrap_or_default();
                call.invalid(format!("{equation:?}: {c:?} is {size} and {other}"))
            };
            // The dimensions of a diagonal are of one size.
            if let Some(first) = term[..i].iter().position(|o| o == c)
                && array.shape()[first] != *size
            {
                return Err(differ(array.shape()[first]));
            }
            // A dimension of 1 broadcasts, as everywhere in ONNX.
            match sizes[at] {
                None | Some(1) => sizes[at] = Some(*size),
                Some(other) if other != *size && *size != 1 => return Err(differ(other)),
                _ => {}
            }
            if *size != 1 {
                steps[at] = steps[at].wrapping_add(stride as isize);
            }
        }
        moves.push(steps);
    }
    let sizes: Vec<usize> = sizes.into_iter().map(|s| s.expect("in a term")).collect();
    let (shape, summed) = sizes.split_at(out.len());
    let shape = shape.to_vec();
    let total = call.elements(&shape)?;
    // Without an output element nothing is summed.
    let count = if total == 0 {
        0
    } else {
        call.elements(summed)?
    };
    // The copies of all inputs, and the places of each: any number of them.
    let bytes = arrays.iter().fold(steps_bytes, |bytes, a| {
        let places = (total as u64).saturating_add(count as u64);
        let copy = (a.len() as u64).saturating_mul(16);
        bytes.saturating_add(copy.saturating_add(places.saturating_mul(8)))
    });
    call.bytes_fit(bytes, &shape)?;
    // With nothing to sum or nowhere to put it, the inputs can be empty: their strides need not
    // fit, and they are not walked.
    let walked = if total == 0 || count == 0 {
        0
    } else {
        moves.len()
    };
    let firsts: Vec<_> = moves[..walked]
        .iter()
        .map(|m| walk(&shape, 0, &m[..out.len()]))
        .collect();
    let others: Vec<_> = moves[..walked]
        .iter()
        .map(|m| walk(summed, 0, &m[out.len()..]))
        .collect();
    let numbers = arrays
        .iter()
        .map(|a| call.numbers(a))
        .collect::<Result<Vec<_>>>()?;
    let made = sum(&numbers, &firsts, &others, total, count, call.room)?;
    Ok(vec![
        Array::of_numbers(arrays[0].element_type(), shape, &made)?.into(),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{run, run_in};
    use crate::onnx::testing::Attr;
    use crate::onnx::value::Scalar;

    const HUGE: usize = 1 << (usize::BITS - 2);

    fn value<T: Scalar>(shape: &[usize], elements: &[T]) -> Value {
        Array::new(shape, elements).unwrap().into()
    }

    fn empty(shape: &[usize]) -> Value {
        value::<f32>(shape, &[])
    }

    fn made(equation: &str, inputs: &[Value]) -> (Vec<usize>, Vec<f32>) {
        let array = run(13, "Einsum", inputs, &[Attr::Str("equation", equation)]).unwrap();
        (array.shape().to_vec(), array.to_vec().unwrap())
    }

    fn wrong(equation: &str, inputs: &[Value]) -> String {
        match run(13, "Einsum", inputs, &[Attr::Str("equation", equation)]) {
            Err(Error::Value(what)) => what,
            other => panic!("{equation}: {other:?}"),
        }
    }

    fn square() -> Value {
        value(&[2, 2], &[1.0f32, 2.0, 3.0, 4.0])
    }

    #[test]
    fn a_letter_twice_is_a_diagonal() {
        assert_eq!(made("ii->i", &[square()]), (vec![2], vec![1.0, 4.0]));
        assert_eq!(made("ii", &[square()]), (vec![], vec![5.0]));
        // Its two dimensions are of one tensor: nothing broadcasts.
        wrong("ii->i", &[value(&[1, 2], &[1.0f32, 2.0])]);
    }

    #[test]
    fn letters_without_an_output_are_sorted() {
        assert_eq!(
            made("ba", &[square()]),
            (vec![2, 2], vec![1.0, 3.0, 2.0, 4.0])
        );
        // Capitals come first, a letter that is there twice not at all.
        assert_eq!(
            made(" a B, a c", &[square(), square()]).1,
            [10.0, 14.0, 14.0, 20.0]
        );
        assert_eq!(made("aB", &[square()]).1, [1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn the_dimensions_of_an_ellipsis_broadcast() {
        let a = value(&[2, 1, 1], &[1.0f32, 2.0]);
        let b = value(&[1, 3, 1], &[1.0f32, 10.0, 100.0]);
        // They have to be as many in every term.
        let fewer = value(&[3, 1], &[1.0f32, 10.0, 100.0]);
        for equation in ["...i,...i->...", "...i,...i", "...i,i...->"] {
            wrong(equation, &[a.clone(), fewer.clone()]);
        }
        wrong("...i,...->", &[value(&[2], &[1.0f32, 2.0]), a.clone()]);
        let both = [a, b];
        let (shape, product) = made("...i,...i->...", &both);
        assert_eq!(shape, [2, 3]);
        assert_eq!(product, [1.0, 10.0, 100.0, 2.0, 20.0, 200.0]);
        assert_eq!(made("...i,...i", &both).0, [2, 3]);
        assert_eq!(made("i...", &[square()]).1, [1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn any_number_of_inputs() {
        let inputs = [square(), square(), square()];
        assert_eq!(made("ab,bc,cd->ad", &inputs).1, [37.0, 54.0, 81.0, 118.0]);
        let ints = value(&[2], &[100i8, 100]);
        let array = run(
            13,
            "Einsum",
            &[ints.clone(), ints],
            &[Attr::Str("equation", "i,i")],
        );
        assert_eq!(array.unwrap().to_vec::<i8>().unwrap(), [32]);
    }

    #[test]
    fn sizes_have_to_agree() {
        let of = |n: usize| value(&[n], &vec![1.0f32; n]);
        assert_eq!(made("i,i->", &[of(1), of(3)]).1, [3.0]);
        for sizes in [[2, 3], [0, 3], [3, 0]] {
            wrong("i,i->", &[of(sizes[0]), of(sizes[1])]);
        }
        for sizes in [[0, 1], [1, 0]] {
            assert_eq!(made("i,i->i", &[of(sizes[0]), of(sizes[1])]).0, [0]);
        }
    }

    #[test]
    fn a_sum_of_nothing_is_0() {
        let none = [empty(&[0])];
        assert_eq!(made("i->", &none).1[0].to_bits(), 0);
        let inputs = [empty(&[3, 0, HUGE])];
        assert_eq!(made("abc->a", &inputs), (vec![3], vec![0.0; 3]));
        // Nothing to sum for: the letters that would be summed are not walked.
        let inputs = [empty(&[0, HUGE]), empty(&[HUGE, 0])];
        assert_eq!(made("ab,cd->a", &inputs).0, [0]);
    }

    #[test]
    fn wrong_equations() {
        let v = value(&[2], &[1.0f32, 2.0]);
        for equation in [
            "", "i->j", "i->ii", "ij", "i,i", "i->i->i", "i->i,i", "1", "......", "..i", "i->.",
        ] {
            wrong(equation, std::slice::from_ref(&v));
        }
        // A long output is refused at once.
        let long = format!("i->{}", "i".repeat(1 << 20));
        let equation = [Attr::Str("equation", &long)];
        assert!(run(13, "Einsum", std::slice::from_ref(&v), &equation).is_err());
        wrong("i,i", &[v.clone(), value(&[2], &[1.0f64, 2.0])]);
        let bools = value(&[1], &[true]);
        wrong("i", &[bools]);
        let strings = Array::from_strings(&[1], vec!["a".into()]).unwrap();
        wrong("i", &[strings.into()]);
    }

    #[test]
    fn the_memory_of_all_inputs_is_asked_for() {
        let n = 100;
        let v = value(&[1000], &[0.0f32; 1000]);
        let inputs = vec![v; n];
        let equation = vec!["i"; n].join(",") + "->";
        let equation = [Attr::Str("equation", &equation)];
        let out = run_in(1 << 16, 13, "Einsum", &inputs, &equation, 1);
        assert!(out.unwrap_err().to_string().contains("memory"));
    }

    #[test]
    fn an_output_without_the_ellipsis_sums_it() {
        assert_eq!(made("...i->i", &[square()]), (vec![2], vec![4.0, 6.0]));
    }

    #[test]
    fn the_steps_of_all_inputs_are_asked_for() {
        // 32 letters and 1000 scalars: each input has a step for every letter.
        let letters = "abcdefghijklmnopqrstuvwxyzABCDEF";
        let mut inputs = vec![value(&[1; 32], &[2.0f32])];
        inputs.resize(1001, value(&[], &[1.0f32]));
        let equation = format!("{letters}{}->{letters}", ",".repeat(1000));
        let attributes = [Attr::Str("equation", &equation)];
        let run = |memory| run_in(memory, 13, "Einsum", &inputs, &attributes, 1);
        assert!(run(1 << 17).unwrap_err().to_string().contains("memory"));
        let made = run(1 << 20).unwrap();
        assert_eq!(made[0].array().unwrap().to_vec::<f32>().unwrap(), [2.0]);
    }
}
