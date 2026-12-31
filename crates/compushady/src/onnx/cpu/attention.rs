//! What an Attention adds to its scores, made of its masks: the rest of it is other operators.

use super::super::ElementType;
use super::super::value::{Array, Numbers, Value};
use super::{Call, spread};
use crate::Result;

/// `rewrite::ATTENTION_BIAS`. Its inputs, 2 to 4 of them optional:
///
/// - 0 and 1: the shapes of the queries and of all keys, `[batch, heads, length, width]`;
/// - 2: the mask, of booleans (true is seen) or of floats to add;
/// - 3: the shape of the past keys;
/// - 4: how many keys of each batch are no padding;
/// - 5: anything of the type of the scores.
///
/// It makes what to add to the scores, whether a query sees any key at all, and, if a third output
/// is asked for, the sum as ONNX defines it. The first has no infinity where the scores are
/// float32, as a shader need not know it: see [`finite`].
pub(super) fn bias(call: &Call) -> Result<Vec<Value>> {
    let sizes = |index: usize| -> Result<Option<[usize; 4]>> {
        let Some(shape) = call.dimensions(index)? else {
            return Ok(None);
        };
        let sizes: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
        let wrong = |_| call.invalid(format!("a tensor of {shape:?}"));
        sizes.try_into().map(Some).map_err(wrong)
    };
    let missing = || call.invalid("no shapes");
    let [batch, heads, rows, _] = sizes(0)?.ok_or_else(missing)?;
    let [_, _, columns, _] = sizes(1)?.ok_or_else(missing)?;
    let past = sizes(3)?.map(|shape| shape[2]);
    let kind = call.array(5)?.element_type();
    let causal = call.flag("is_causal", false)?;
    let left = call.int("left_window_size", -1)?;
    let right = call.int("right_window_size", -1)?;

    let mask = call.optional(2)?;
    let given = mask.map_or(&[][..], Array::shape);
    if mask.is_some() && given.is_empty() {
        return Err(call.invalid("a mask of no dimensions"));
    }
    // It may be shorter than the keys: the rest is hidden.
    let width = given.last().copied().unwrap_or(columns);
    let wanted = [batch, heads, rows, width];
    let fits = given.len() <= 4 && call.broadcast(&[given, &wanted]).is_ok_and(|b| b == wanted);
    if width > columns || !fits {
        let scores = [batch, heads, rows, columns];
        return Err(call.invalid(format!("a mask of {given:?} for {scores:?}")));
    }
    if let Some(lengths) = call.optional(4)?
        && lengths.shape() != [batch]
    {
        let shape = lengths.shape();
        return Err(call.invalid(format!("nonpad_kv_seqlen of {shape:?}, not {batch}")));
    }
    let lengths = call.ints(4)?;
    let known = 0..=width as i64;
    if let Some(length) = lengths.iter().flatten().find(|n| !known.contains(n)) {
        let what = format!("nonpad_kv_seqlen {length} of {columns} keys, {width} in the mask");
        return Err(call.invalid(what));
    }

    // As few dimensions of more than 1 as the inputs have.
    let own = |axis: usize| {
        (axis + given.len())
            .checked_sub(4)
            .map_or(1, |at| given[at])
    };
    let batches = if lengths.is_some() { batch } else { own(0) };
    let shape = vec![batches, own(1), rows, columns];
    let lines = vec![batches, own(1), rows, 1];
    let (count, line_count) = (call.elements(&shape)?, call.elements(&lines)?);
    let outputs = call.node.outputs.len();
    // The numbers and the tensor of each sum, and for a line its place in the mask, its numbers
    // and whether it is seen. The mask is copied up to four times.
    let sums = if outputs > 2 { 2 } else { 1 };
    let bytes = (count as u64).saturating_mul(16 * sums);
    let bytes = bytes.saturating_add((line_count as u64).saturating_mul(16));
    let bytes = bytes.saturating_add((columns as u64).saturating_mul(8));
    let of_mask = mask.map_or(0, |mask| mask.len() as u64).saturating_mul(24);
    call.bytes_fit(bytes.saturating_add(of_mask), &shape)?;

    let numbers = mask.map(|mask| numbers(call, mask, kind)).transpose()?;
    let starts = match given.split_last() {
        Some((_, leading)) => spread(leading, &lines[..3]),
        None => vec![0; line_count],
    };
    let mut line = Vec::with_capacity(columns);
    let mut near = Vec::with_capacity(count);
    let mut exact = Vec::with_capacity(if outputs > 2 { count } else { 0 });
    let mut seen = Vec::with_capacity(line_count);
    for (at, start) in starts.into_iter().enumerate() {
        let row = (at % rows) as i64;
        let length = lengths.as_ref().map(|n| n[at / (lines[1] * rows)]);
        // How many keys come before the first query.
        let before = match (past, length) {
            (Some(past), _) => past as i64,
            (None, Some(length)) => length - rows as i64,
            (None, None) => 0,
        };
        let place = before + row;
        let sees = |column: i64| {
            (!causal || column <= place)
                && (left < 0 || column >= place.saturating_sub(left))
                && (right < 0 || column <= place.saturating_add(right))
                && length.is_none_or(|length| column < length)
        };
        line.clear();
        line.extend((0..columns).map(|column| {
            let own = match &numbers {
                Some(_) if column >= width => f64::NEG_INFINITY,
                Some(numbers) => numbers[start * width + column],
                None => 0.0,
            };
            // Added and not put in its place, as ONNX does: a NaN stays one.
            let hidden = !sees(column as i64);
            own + if hidden { f64::NEG_INFINITY } else { 0.0 }
        }));
        if outputs > 2 {
            exact.extend_from_slice(&line);
        }
        seen.push(line.iter().any(|v| *v != f64::NEG_INFINITY));
        if kind == ElementType::Float32 {
            finite(&mut line);
        }
        near.extend_from_slice(&line);
    }
    let made = |sums: Vec<f64>| Array::of_numbers(kind, shape.clone(), &Numbers::Floats(sums));
    let mut out = vec![made(near)?.into(), Array::new(&lines, &seen)?.into()];
    if outputs > 2 {
        out.push(made(exact)?.into());
    }
    Ok(out)
}

/// What a mask adds, in the precision of the scores.
fn numbers(call: &Call, mask: &Array, kind: ElementType) -> Result<Vec<f64>> {
    let given = mask.element_type();
    if given == ElementType::Bool {
        let bias = |seen: bool| if seen { 0.0 } else { f64::NEG_INFINITY };
        return Ok(mask.to_vec::<bool>()?.into_iter().map(bias).collect());
    }
    if !given.is_float() {
        // Among ONNX's types, but its text has no meaning for one.
        return Err(call.unsupported(format!("a mask of {given}")));
    }
    let numbers = if given == kind {
        mask.numbers()?
    } else {
        Array::of_numbers(kind, mask.shape().to_vec(), &mask.numbers()?)?.numbers()?
    };
    match numbers {
        Numbers::Floats(floats) => Ok(floats),
        Numbers::Integers(_) => Err(call.invalid(format!("scores of {kind}"))),
    }
}

/// Puts other numbers in the place of minus infinity, for the same Softmax: 0 where all are, and
/// else the lowest float. Numbers of a mask that are near to that one, as many models have them,
/// must stay larger: half of it is enough to be all that counts next to it.
///
/// It is not the same where the scores of all keys that are seen are minus infinity, or become it
/// in the sum: ONNX has a NaN there, and here the hidden keys can be all that counts.
fn finite(line: &mut [f64]) {
    let lowest = f64::from(f32::MIN);
    let most = line.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for v in line.iter_mut().filter(|v| !v.is_nan()) {
        *v = match most {
            f64::NEG_INFINITY => 0.0,
            most if most > lowest / 2.0 => v.max(lowest),
            most if *v == most => lowest / 2.0,
            _ => lowest,
        };
    }
}

#[cfg(test)]
mod tests {
    use crate::onnx::cpu::tests::{counting, empty, line, texts, value};
    use crate::onnx::rewrite::tests::{BFLOAT16, DOUBLE, FLOAT16, cast, floats, mixed};
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::value::Value;
    use crate::onnx::{ElementType, Model, Runner, RunnerOptions};
    use crate::{Error, Result};

    const HIDDEN: f64 = f64::NEG_INFINITY;

    /// An Attention whose inputs can be left out.
    fn run_in(
        memory: u64,
        opset: i64,
        inputs: &[Option<Value>],
        attributes: &[Attr],
        outputs: usize,
    ) -> Result<Vec<Value>> {
        let names = ["q", "k", "v", "mask", "past_key", "past_value", "lengths"];
        let given = names.iter().zip(inputs);
        let given: Vec<_> = given
            .filter_map(|(name, v)| Some((*name, v.clone()?)))
            .collect();
        let mut b = ModelBuilder::new(opset);
        for (name, _) in &given {
            b.input_of(name, 0, None);
        }
        let made = &["y", "key", "value", "scores"][..outputs];
        for name in made {
            b.output_of(name, 0, None);
        }
        let read = names.iter().zip(inputs);
        let read: Vec<_> = read
            .map(|(name, v)| v.as_ref().map_or("", |_| *name))
            .collect();
        b.node("Attention", &read, made, attributes);
        let options = RunnerOptions::default().memory(memory);
        let runner = Runner::new(&Model::load(&b.build())?, options)?;
        Ok(runner.run(&given)?.into_iter().map(|(_, v)| v).collect())
    }

    fn run(inputs: &[Option<Value>], attributes: &[Attr], outputs: usize) -> Result<Vec<Value>> {
        run_in(1 << 24, 25, inputs, attributes, outputs)
    }

    /// The node is an error of the model or of an input, for this reason.
    fn wrong_in(opset: i64, reason: &str, inputs: &[Option<Value>], attributes: &[Attr]) {
        let what = match run_in(1 << 24, opset, inputs, attributes, 1) {
            Err(Error::Value(what)) => what,
            other => panic!("{other:?}, not {reason}"),
        };
        assert!(what.contains(reason), "{what}, not {reason}");
        assert!(
            what.starts_with("ONNX node \"Attention_y\" (Attention): "),
            "{what}"
        );
    }

    fn wrong(reason: &str, inputs: &[Option<Value>], attributes: &[Attr]) {
        wrong_in(25, reason, inputs, attributes);
    }

    fn shape(value: &Value) -> &[usize] {
        value.array().unwrap().shape()
    }

    fn kind(value: &Value) -> ElementType {
        value.array().unwrap().element_type()
    }

    fn close(made: &Value, wanted: &[f64], within: f64, what: &str) {
        let made = floats(made);
        assert_eq!(made.len(), wanted.len(), "{what}");
        let near = |(a, b): (&f32, &f64)| {
            let a = f64::from(*a);
            a == *b || a.is_nan() && b.is_nan() || (a - b).abs() <= within
        };
        let all = made.iter().zip(wanted).all(near);
        assert!(all, "{what}: {made:?}, not {wanted:?}");
    }

    const BATCH: usize = 2;
    const QUERIES: usize = 3;
    const KEYS: usize = 4;
    const PAST: usize = 2;
    const WIDTH: usize = 4;
    const VALUE_WIDTH: usize = 3;

    /// What an Attention is asked for, besides its queries, keys and values.
    #[derive(Clone, Default)]
    struct Asked {
        /// What it adds: `HIDDEN` for a false of a mask of booleans.
        mask: Option<(Vec<usize>, Vec<f64>)>,
        booleans: bool,
        past: bool,
        lengths: Option<[i64; BATCH]>,
        causal: bool,
        window: [Option<i64>; 2],
        softcap: Option<f32>,
        scale: Option<f32>,
        precision: Option<i64>,
    }

    /// The numbers of `[batch, heads, length, width]`.
    fn numbers(heads: usize, length: usize, width: usize, seed: usize) -> Vec<f32> {
        let mut all = mixed(&[BATCH * heads * length * width + seed]);
        all.drain(..seed);
        all
    }

    /// `[batch, heads, length, width]` as `[batch, length, heads * width]`.
    fn packed(x: &[f32], heads: usize, length: usize) -> Value {
        let width = x.len() / (BATCH * heads * length);
        let mut out = Vec::new();
        for batch in 0..BATCH {
            for place in 0..length {
                for head in 0..heads {
                    let at = ((batch * heads + head) * length + place) * width;
                    out.extend_from_slice(&x[at..at + width]);
                }
            }
        }
        value(&[BATCH, length, heads * width], &out)
    }

    impl Asked {
        /// ONNX's text, one query after the other: the output of four dimensions, and the scores
        /// of the four modes.
        fn wanted(&self, heads: usize, key_heads: usize) -> (Vec<f64>, [Vec<f64>; 4]) {
            let past = if self.past { PAST } else { 0 };
            let all = past + KEYS;
            let q = numbers(heads, QUERIES, WIDTH, 0);
            let sources = |width: usize, seeds: [usize; 2]| {
                let now = numbers(key_heads, KEYS, width, seeds[0]);
                let before = numbers(key_heads, PAST, width, seeds[1]);
                move |batch: usize, head: usize, place: usize, i: usize| {
                    let head = batch * key_heads + head;
                    f64::from(match place.checked_sub(past) {
                        Some(place) => now[(head * KEYS + place) * width + i],
                        None => before[(head * PAST + place) * width + i],
                    })
                }
            };
            let (key, value) = (sources(WIDTH, [1, 2]), sources(VALUE_WIDTH, [3, 4]));
            let scale = self.scale.map_or(1.0 / (WIDTH as f64).sqrt(), f64::from);
            let (mut y, mut modes) = (Vec::new(), [const { Vec::new() }; 4]);
            for at in 0..BATCH * heads * QUERIES {
                let (batch, head, i) = (at / (heads * QUERIES), at / QUERIES % heads, at % QUERIES);
                let key_head = head * key_heads / heads;
                let product = |j: usize| -> f64 {
                    let one = |w: usize| f64::from(q[at * WIDTH + w]) * key(batch, key_head, j, w);
                    (0..WIDTH).map(one).sum::<f64>() * scale
                };
                let scores: Vec<f64> = (0..all).map(product).collect();
                modes[0].extend(&scores);
                let cap = self.softcap.map(f64::from);
                let capped = |s: &f64| cap.map_or(*s, |cap| cap * (s / cap).tanh());
                let scores: Vec<f64> = scores.iter().map(capped).collect();
                modes[1].extend(&scores);
                let offset = match self.lengths {
                    Some(lengths) => lengths[batch] - QUERIES as i64,
                    None => past as i64,
                };
                let p = offset + i as i64;
                let bias = |j: usize| {
                    let column = j as i64;
                    let hidden = self.causal && column > p
                        || self.window[0].is_some_and(|w| w >= 0 && column < p.saturating_sub(w))
                        || self.window[1].is_some_and(|w| w >= 0 && column > p.saturating_add(w))
                        || self.lengths.is_some_and(|n| column >= n[batch]);
                    let own = self.mask.as_ref().map_or(0.0, |(shape, mask)| {
                        let full = [batch, head, i, j];
                        let full = &full[4 - shape.len()..];
                        let rank = shape.len();
                        if j >= shape[rank - 1] {
                            return HIDDEN;
                        }
                        let place = |at: usize, axis: usize| match shape[axis] {
                            1 => at,
                            size => at * size + full[axis],
                        };
                        mask[(0..rank).fold(0, place)]
                    });
                    own + if hidden { HIDDEN } else { 0.0 }
                };
                let bias: Vec<f64> = (0..all).map(bias).collect();
                let sums: Vec<f64> = scores.iter().zip(&bias).map(|(s, b)| s + b).collect();
                modes[2].extend(&sums);
                let most = sums.iter().copied().fold(HIDDEN, f64::max);
                let powers = sums.iter().map(|s| (s - most).exp());
                let total: f64 = powers.clone().sum();
                let blind = bias.iter().all(|b| *b == HIDDEN);
                let parts: Vec<f64> = match blind {
                    true => vec![0.0; all],
                    false => powers.map(|p| p / total).collect(),
                };
                modes[3].extend(&parts);
                y.extend((0..VALUE_WIDTH).map(|w| {
                    let one = |j: usize| parts[j] * value(batch, key_head, j, w);
                    (0..all).map(one).sum::<f64>()
                }));
            }
            (y, modes)
        }

        /// Its inputs of four dimensions, or of three.
        fn inputs(&self, heads: usize, key_heads: usize, pack: bool) -> Vec<Option<Value>> {
            let of = |heads: usize, length: usize, width: usize, seed: usize| {
                let numbers = numbers(heads, length, width, seed);
                match pack {
                    true => packed(&numbers, heads, length),
                    false => value(&[BATCH, heads, length, width], &numbers),
                }
            };
            let past = |width: usize, seed: usize| {
                let numbers = numbers(key_heads, PAST, width, seed);
                (self.past).then(|| value(&[BATCH, key_heads, PAST, width], &numbers))
            };
            let mask = self.mask.as_ref().map(|(shape, mask)| match self.booleans {
                true => value(shape, &mask.iter().map(|v| *v == 0.0).collect::<Vec<_>>()),
                false => value(shape, &mask.iter().map(|v| *v as f32).collect::<Vec<_>>()),
            });
            vec![
                Some(of(heads, QUERIES, WIDTH, 0)),
                Some(of(key_heads, KEYS, WIDTH, 1)),
                Some(of(key_heads, KEYS, VALUE_WIDTH, 3)),
                mask,
                past(WIDTH, 2),
                past(VALUE_WIDTH, 4),
                self.lengths.map(|lengths| line(&lengths)),
            ]
        }

        fn attributes(&self) -> Vec<Attr<'static>> {
            let ints = [
                ("is_causal", self.causal.then_some(1)),
                ("left_window_size", self.window[0]),
                ("right_window_size", self.window[1]),
                ("softmax_precision", self.precision),
            ];
            let ints = ints.into_iter();
            let ints = ints.filter_map(|(name, given)| Some(Attr::Int(name, given?)));
            let floats = [("softcap", self.softcap), ("scale", self.scale)].into_iter();
            let floats = floats.filter_map(|(name, given)| Some(Attr::Float(name, given?)));
            ints.chain(floats).collect()
        }

        /// In all four modes, packed or not in turn, and with several numbers of heads.
        fn check(&self, what: &str) {
            let past = if self.past { PAST } else { 0 };
            for (heads, key_heads) in [(2, 2), (4, 2), (2, 1)] {
                let mask = self.mask.as_ref().map(|(shape, _)| shape);
                if mask.is_some_and(|s| s.len() > 2 && ![1, heads].contains(&s[s.len() - 3])) {
                    continue;
                }
                let (y, modes) = self.wanted(heads, key_heads);
                for (mode, scores) in modes.iter().enumerate() {
                    let pack = (heads / 2 + mode) % 2 == 0;
                    let what = format!("{what}, {heads} by {key_heads}, mode {mode}, {pack}");
                    let mut attributes = self.attributes();
                    attributes.push(Attr::Int("qk_matmul_output_mode", mode as i64));
                    let mut wanted = y.clone();
                    let mut y_shape = vec![BATCH, heads, QUERIES, VALUE_WIDTH];
                    if pack {
                        attributes.push(Attr::Int("q_num_heads", heads as i64));
                        attributes.push(Attr::Int("kv_num_heads", key_heads as i64));
                        let narrow: Vec<f32> = y.iter().map(|v| *v as f32).collect();
                        let narrow = floats(&packed(&narrow, heads, QUERIES));
                        wanted = narrow.into_iter().map(f64::from).collect();
                        y_shape = vec![BATCH, QUERIES, heads * VALUE_WIDTH];
                    }
                    let inputs = self.inputs(heads, key_heads, pack);
                    let out =
                        run(&inputs, &attributes, 4).unwrap_or_else(|e| panic!("{what}: {e}"));
                    assert_eq!(shape(&out[0]), y_shape, "{what}");
                    close(&out[0], &wanted, 2e-5, &what);
                    let all = past + KEYS;
                    assert_eq!(shape(&out[3]), [BATCH, heads, QUERIES, all], "{what}");
                    close(&out[3], scores, 2e-5, &what);
                    for (at, width, seeds) in [(1, WIDTH, [2, 1]), (2, VALUE_WIDTH, [4, 3])] {
                        assert_eq!(shape(&out[at]), [BATCH, key_heads, all, width], "{what}");
                        let before = numbers(key_heads, PAST, width, seeds[0]);
                        let now = numbers(key_heads, KEYS, width, seeds[1]);
                        let mut present = Vec::new();
                        for head in 0..BATCH * key_heads {
                            present
                                .extend_from_slice(&before[head * PAST * width..][..past * width]);
                            present.extend_from_slice(&now[head * KEYS * width..][..KEYS * width]);
                        }
                        assert_eq!(floats(&out[at]), present, "{what}");
                    }
                }
            }
        }
    }

    /// `HIDDEN` or 0 by whether a number that looks random is.
    fn some_hidden(shape: &[usize]) -> Vec<f64> {
        let hidden = |v: f32| if v < -0.5 { HIDDEN } else { 0.0 };
        mixed(shape).into_iter().map(hidden).collect()
    }

    #[test]
    fn heads_that_are_as_many_or_shared() {
        Asked::default().check("plain");
        let past = Asked {
            past: true,
            ..Asked::default()
        };
        past.check("with a past");
        let scaled = Asked {
            scale: Some(0.25),
            ..Asked::default()
        };
        scaled.check("scaled");
    }

    #[test]
    fn masks_of_booleans_and_of_floats() {
        for past in [false, true] {
            let all = if past { PAST + KEYS } else { KEYS };
            for shape in [
                &[all][..],
                &[QUERIES, all],
                &[1, all],
                &[2, QUERIES, all],
                &[4, QUERIES, all],
                &[1, 1, all],
                &[BATCH, 1, QUERIES, all],
                &[BATCH, 2, 1, all],
                &[1, 4, QUERIES, all],
                // The rest of the keys is hidden.
                &[all - 1],
                &[QUERIES, all - 2],
                &[QUERIES, 1],
                &[BATCH, 1, 1, all - 1],
                &[QUERIES, 0],
            ] {
                for booleans in [true, false] {
                    for softcap in [None, Some(1.5)] {
                        let mask = match booleans {
                            true => some_hidden(shape),
                            false => mixed(shape).into_iter().map(f64::from).collect(),
                        };
                        let asked = Asked {
                            mask: Some((shape.to_vec(), mask)),
                            booleans,
                            past,
                            softcap,
                            ..Asked::default()
                        };
                        asked.check(&format!("{shape:?} {booleans} {past} {softcap:?}"));
                    }
                }
            }
        }
    }

    /// The offset of a query is the past, or the keys that are no padding less the queries.
    #[test]
    fn keys_before_and_after_a_query() {
        // With the last ones no key is left for the first queries.
        let lengths = [None, Some([4, 3]), Some([1, 2]), Some([0, 4])];
        let windows = [
            [None, None],
            [Some(-1), Some(-1)],
            [Some(0), Some(0)],
            [Some(1), None],
            [None, Some(1)],
            [Some(2), Some(1)],
            [Some(i64::MAX), Some(i64::MAX)],
        ];
        for (lengths, window) in lengths.iter().flat_map(|l| windows.map(|w| (*l, w))) {
            for (causal, past, masked) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (false, true, true),
                (true, false, true),
            ] {
                if past && lengths.is_some() {
                    continue;
                }
                let all = if past { PAST + KEYS } else { KEYS };
                let shape = vec![QUERIES, all];
                let asked = Asked {
                    mask: masked.then(|| (shape.clone(), some_hidden(&shape))),
                    booleans: true,
                    past,
                    lengths,
                    causal,
                    window,
                    ..Asked::default()
                };
                asked.check(&format!("{lengths:?} {window:?} {causal} {past} {masked}"));
            }
        }
    }

    #[test]
    fn a_softmax_in_its_own_precision() {
        for precision in [1, FLOAT16, DOUBLE, BFLOAT16] {
            let asked = Asked {
                precision: Some(precision),
                causal: true,
                window: [Some(0), None],
                lengths: Some([2, 3]),
                ..Asked::default()
            };
            let mut attributes = asked.attributes();
            attributes.push(Attr::Int("qk_matmul_output_mode", 3));
            let out = run(&asked.inputs(2, 2, false), &attributes, 4).unwrap();
            assert_eq!([kind(&out[0]), kind(&out[3])], [ElementType::Float32; 2]);
            let (y, modes) = asked.wanted(2, 2);
            close(&out[0], &y, 1e-5, "a query sees one key or none");
            close(&out[3], &modes[3], 1e-5, "a query sees one key or none");
        }
        // Between 1 and the next number of 16 bits.
        let q = value(&[1, 1, 1, 1], &[1.0f32]);
        let k = value(&[1, 1, 2, 1], &[0.0f32, 1.0]);
        let of = |precision: i64| {
            let attributes = [
                Attr::Int("softmax_precision", precision),
                Attr::Int("qk_matmul_output_mode", 3),
            ];
            let inputs = [&q, &k, &k].map(|v| Some(v.clone()));
            floats(&run(&inputs, &attributes, 4).unwrap()[3])[1]
        };
        let exact = std::f32::consts::E / (1.0 + std::f32::consts::E);
        assert!((of(1) - exact).abs() < 1e-7);
        for (precision, steps) in [(FLOAT16, 2048.0), (BFLOAT16, 256.0)] {
            assert_eq!(of(precision), (exact * steps).round() / steps);
        }
        let inputs = Asked::default().inputs(2, 2, false);
        for precision in [0, 7, 9, 17, -1, 1 << 40] {
            let attributes = [Attr::Int("softmax_precision", precision)];
            wrong(
                &format!("softmax_precision {precision}"),
                &inputs,
                &attributes,
            );
        }
    }

    #[test]
    fn scores_of_other_types() {
        let shape = vec![QUERIES, KEYS];
        for (to, within) in [(FLOAT16, 2e-2), (BFLOAT16, 0.2), (DOUBLE, 1e-6)] {
            for booleans in [true, false] {
                let asked = Asked {
                    mask: Some((shape.clone(), some_hidden(&shape))),
                    booleans,
                    causal: true,
                    softcap: Some(2.0),
                    ..Asked::default()
                };
                let (y, modes) = asked.wanted(4, 2);
                let mut inputs = asked.inputs(4, 2, false);
                // The mask stays as it is: one of another type is added too.
                for input in &mut inputs[..3] {
                    *input = input.as_ref().map(|v| cast(v, to));
                }
                for mode in 0..4 {
                    let mut attributes = asked.attributes();
                    attributes.push(Attr::Int("qk_matmul_output_mode", mode));
                    let out = run(&inputs, &attributes, 4).unwrap();
                    let what = format!("{to}, {booleans}, mode {mode}");
                    let same = ElementType::from_onnx(to as i32);
                    assert_eq!([0, 1, 2, 3].map(|i| kind(&out[i])), [same; 4], "{what}");
                    close(&out[0], &y, within, &what);
                    close(&out[3], &modes[mode as usize], within, &what);
                }
            }
        }
        // Values may be of another type than queries and keys: the output is of the queries'.
        let asked = Asked {
            past: true,
            ..Asked::default()
        };
        let (y, _) = asked.wanted(2, 2);
        for (of_keys, of_values) in [(1, DOUBLE), (1, FLOAT16), (DOUBLE, 1), (FLOAT16, 1)] {
            let mut inputs = asked.inputs(2, 2, false);
            for (at, to) in [
                (0, of_keys),
                (1, of_keys),
                (4, of_keys),
                (2, of_values),
                (5, of_values),
            ] {
                inputs[at] = inputs[at].as_ref().map(|v| cast(v, to));
            }
            let out = run(&inputs, &[], 3).unwrap();
            let kinds = [of_keys, of_keys, of_values].map(|to| ElementType::from_onnx(to as i32));
            assert_eq!([0, 1, 2].map(|i| kind(&out[i])), kinds);
            let within = if of_keys == FLOAT16 { 2e-2 } else { 1e-5 };
            close(&out[0], &y, within, &format!("{of_keys} {of_values}"));
        }
    }

    #[test]
    fn types_that_are_none_of_its_own() {
        let inputs = Asked {
            past: true,
            ..Asked::default()
        };
        let inputs = inputs.inputs(2, 2, false);
        let with = |changes: &[usize], to: i64| {
            let mut inputs = inputs.clone();
            for at in changes {
                inputs[*at] = inputs[*at].as_ref().map(|v| cast(v, to));
            }
            inputs
        };
        wrong("an input of int64", &with(&[0, 1, 2, 4, 5], 7), &[]);
        wrong("an input of int64", &with(&[0, 1, 4], 7), &[]);
        wrong("an input of int64", &with(&[2, 5], 7), &[]);
        for other in [7, DOUBLE] {
            wrong("inputs of", &with(&[1, 4], other), &[]);
            wrong("inputs of", &with(&[4], other), &[]);
            wrong("inputs of", &with(&[5], other), &[]);
        }
        let mut lengths = with(&[], 1);
        lengths[4..].fill(None);
        lengths[6] = Some(line(&[1.0f32, 2.0]));
        wrong("needs int64", &lengths, &[]);
        // ONNX has these among the types of a mask, and its text says nothing of them.
        let mut masked = inputs.clone();
        masked[3] = Some(value(
            &[QUERIES, PAST + KEYS],
            &[1i64; QUERIES * (PAST + KEYS)],
        ));
        let error = run(&masked, &[], 1).unwrap_err();
        assert!(matches!(error, Error::Unsupported(_)), "{error}");
        let error = error.to_string();
        let named = error.contains("ONNX node \"Attention_y\" (Attention): a mask of int64");
        assert!(named, "{error}");
        masked[3] = Some(texts(&[QUERIES, PAST + KEYS]));
        assert!(run(&masked, &[], 1).is_err());
    }

    #[test]
    fn heads_that_do_not_fit() {
        let four = Asked::default().inputs(2, 2, false);
        let three = Asked::default().inputs(2, 2, true);
        let heads = |q: i64, kv: i64| [Attr::Int("q_num_heads", q), Attr::Int("kv_num_heads", kv)];
        // Neither is guessed.
        wrong("the number of dimensions", &three, &[]);
        for one in [heads(2, 2)[..1].as_ref(), &heads(2, 2)[1..]] {
            wrong("without the other", &three, one);
            wrong("without the other", &four, one);
        }
        wrong("the number of dimensions", &four, &heads(2, 2));
        for at in 0..3 {
            let mut mixed = three.clone();
            mixed[at] = four[at].clone();
            wrong("the number of dimensions", &mixed, &heads(2, 2));
            let mut mixed = four.clone();
            mixed[at] = three[at].clone();
            wrong("the number of dimensions", &mixed, &[]);
        }
        wrong("q_num_heads 0", &three, &heads(0, 2));
        wrong("kv_num_heads -2", &three, &heads(2, -2));
        let multiple = "no multiple of those of the keys";
        wrong(multiple, &three, &heads(1, 2));
        wrong(multiple, &three, &heads(4, 8));
        wrong("a width that 3 heads do not divide", &three, &heads(3, 1));
        let four = |q: usize, kv: usize| {
            let of = |heads: usize| Some(counting(&[1, heads, 2, 2]));
            vec![of(q), of(kv), of(kv)]
        };
        for (q, kv) in [(3, 2), (2, 4), (1, 2)] {
            wrong(multiple, &four(q, kv), &[]);
        }
        let none = || Some(empty(&[1, 0, 2, 2]));
        wrong(
            "divided by 0",
            &[four(2, 2)[0].clone(), none(), none()],
            &[],
        );
    }

    /// Most of them would broadcast.
    #[test]
    fn shapes_that_do_not_fit() {
        let right = [
            [2, 2, 3, 4],
            [2, 2, 5, 4],
            [2, 2, 5, 3],
            [2, 2, 1, 4],
            [2, 2, 1, 3],
        ];
        let given = |shapes: &[[usize; 4]]| {
            let mut inputs: Vec<_> = shapes.iter().map(|s| Some(counting(s))).collect();
            if inputs.len() > 3 {
                inputs.insert(3, None);
            }
            inputs
        };
        assert!(run(&given(&right), &[], 1).is_ok());
        let wrong = |reason: &str, at: usize, shape: [usize; 4]| {
            let mut shapes = right;
            shapes[at] = shape;
            if at < 3 {
                wrong(reason, &given(&shapes[..3]), &[]);
            }
            wrong(reason, &given(&shapes), &[]);
        };
        wrong("the batches of the keys", 0, [1, 2, 3, 4]);
        wrong("the batches of the keys", 0, [4, 2, 3, 4]);
        wrong("the width of the keys", 0, [2, 2, 3, 1]);
        wrong("the width of the keys", 1, [2, 2, 5, 2]);
        let values = "length of the values";
        for shape in [
            [1, 2, 5, 3],
            [2, 1, 5, 3],
            [2, 2, 4, 3],
            [2, 2, 1, 3],
            [2, 2, 6, 3],
        ] {
            wrong(values, 2, shape);
        }
        let past = "length of the past values";
        for shape in [[1, 2, 1, 3], [2, 1, 1, 3], [2, 2, 2, 3], [2, 2, 0, 3]] {
            wrong(past, 4, shape);
        }
        wrong("inputs of", 4, [2, 2, 1, 1]);
        // As many keys as values in all.
        let mut shapes = right;
        (shapes[2][2], shapes[4][2]) = (4, 2);
        super::tests::wrong(values, &given(&shapes), &[]);
        // Both of the past, for another batch, other heads and another width.
        for shape in [[1, 2, 1], [2, 1, 1]] {
            let mut shapes = right;
            shapes[3][..3].copy_from_slice(&shape);
            shapes[4][..3].copy_from_slice(&shape);
            super::tests::wrong("inputs of", &given(&shapes), &[]);
        }
        wrong("inputs of", 3, [2, 2, 1, 1]);
        // A past of three dimensions.
        let mut inputs = given(&right);
        inputs[4] = Some(counting(&[2, 1, 8]));
        inputs[5] = Some(counting(&[2, 1, 8]));
        super::tests::wrong("inputs of", &inputs, &[]);
    }

    #[test]
    fn a_past_that_does_not_fit() {
        let asked = Asked {
            past: true,
            ..Asked::default()
        };
        for at in [4, 5] {
            let mut inputs = asked.inputs(2, 2, false);
            inputs[at] = None;
            wrong("without the other", &inputs, &[]);
        }
        let mut inputs = asked.inputs(2, 2, false);
        inputs[6] = Some(line(&[1i64, 1]));
        wrong("nonpad_kv_seqlen with a past", &inputs, &[]);
    }

    #[test]
    fn masks_that_do_not_fit() {
        let inputs = |mask: Value| {
            let mut inputs = Asked::default().inputs(2, 2, false);
            inputs[3] = Some(mask);
            inputs
        };
        for shape in [
            &[QUERIES, KEYS + 1][..],
            &[KEYS + 1],
            &[2, KEYS],
            &[3, QUERIES, KEYS],
            &[3, 1, QUERIES, KEYS],
            &[1, 1, 1, QUERIES, KEYS],
        ] {
            let count = shape.iter().product();
            let reason = format!("a mask of {shape:?}");
            wrong(&reason, &inputs(counting(shape)), &[]);
            wrong(&reason, &inputs(value(shape, &vec![true; count])), &[]);
        }
        wrong("a mask of no dimensions", &inputs(value(&[], &[true])), &[]);
        // For more batches or heads than there are.
        let one = |mask: &[usize]| {
            let x = || Some(counting(&[1, 1, 2, 2]));
            vec![x(), x(), x(), Some(counting(mask))]
        };
        for shape in [&[2, 1, 2, 2][..], &[2, 2, 2]] {
            wrong("a mask of", &one(shape), &[]);
        }
    }

    #[test]
    fn padding_that_does_not_fit() {
        let inputs = |lengths: Value, mask: Option<Value>| {
            let mut inputs = Asked::default().inputs(2, 2, false);
            (inputs[3], inputs[6]) = (mask, Some(lengths));
            inputs
        };
        for lengths in [[5, 1], [1, 5], [-1, 1], [i64::MIN, 1], [1, i64::MAX]] {
            wrong("nonpad_kv_seqlen", &inputs(line(&lengths), None), &[]);
        }
        for shape in [&[1][..], &[3], &[2, 1], &[1, 2], &[]] {
            let lengths = value(shape, &vec![1i64; shape.iter().product()]);
            wrong("nonpad_kv_seqlen of", &inputs(lengths, None), &[]);
        }
        // A shorter mask has all that is no padding.
        let mask = || Some(counting(&[QUERIES, 3]));
        assert!(run(&inputs(line(&[3i64, 2]), mask()), &[], 1).is_ok());
        wrong("3 in the mask", &inputs(line(&[2i64, 4]), mask()), &[]);
        // It came with operator set 24.
        let given = inputs(line(&[1i64, 1]), None);
        assert!(run_in(1 << 24, 24, &given, &[], 1).is_ok());
        wrong_in(23, "7 inputs, takes at most 6", &given, &[]);
    }

    #[test]
    fn attributes_that_do_not_fit() {
        let inputs = &Asked::default().inputs(2, 2, false)[..3];
        for name in ["left_window_size", "right_window_size"] {
            for size in [-1, 0, 2] {
                let window = [Attr::Int(name, size)];
                assert!(run(inputs, &window, 1).is_ok());
                for opset in [23, 24] {
                    let reason = format!("operator set {opset} has no attribute {name}");
                    wrong_in(opset, &reason, inputs, &window);
                }
            }
            for size in [-2, i64::MIN] {
                wrong(&format!("{name} {size}"), inputs, &[Attr::Int(name, size)]);
            }
        }
        for (name, others) in [("is_causal", [-1, 2]), ("qk_matmul_output_mode", [-1, 4])] {
            for other in others {
                wrong(
                    &format!("{name} {other}"),
                    inputs,
                    &[Attr::Int(name, other)],
                );
            }
        }
    }

    /// Also where its scores are no numbers: that of a padding that was never written may be.
    #[test]
    fn a_query_that_sees_nothing_gives_zeros() {
        let q = value(&[1, 1, 2, 1], &[1.0f32, 2.0]);
        for odd in [1.0, f32::NAN, f32::INFINITY, f32::MIN] {
            let k = value(&[1, 1, 2, 1], &[1.0, odd]);
            let v = value(&[1, 1, 2, 1], &[3.0f32, 5.0]);
            for mask in [
                value(&[2, 2], &[false; 4]),
                value(&[2, 2], &[f32::NEG_INFINITY; 4]),
                value(&[2, 0], &[0.0f32; 0]),
            ] {
                let inputs = [&q, &k, &v, &mask].map(|v| Some(v.clone()));
                let mode = [Attr::Int("qk_matmul_output_mode", 3)];
                let out = run(&inputs, &mode, 4).unwrap();
                assert_eq!(floats(&out[0]), [0.0; 2], "{odd}");
                assert_eq!(floats(&out[3]), [0.0; 4], "{odd}");
            }
        }
    }

    #[test]
    fn a_nan_in_a_mask_stays_one() {
        let x = value(&[1, 1, 2, 1], &[1.0f32, 2.0]);
        // Also where the causal mask hides it: ONNX adds the two.
        for (at, row) in [(0, 0), (1, 0), (2, 1)] {
            for to in [1, FLOAT16, DOUBLE] {
                let mut mask = [0.0f32; 4];
                mask[at] = f32::NAN;
                let x = cast(&x, to);
                let mask = cast(&value(&[2, 2], &mask), to);
                let inputs = [&x, &x, &x, &mask].map(|v| Some(v.clone()));
                for mode in [2, 3] {
                    let attributes = [
                        Attr::Int("is_causal", 1),
                        Attr::Int("qk_matmul_output_mode", mode),
                    ];
                    let out = run(&inputs, &attributes, 4).unwrap();
                    let y = floats(&out[0]);
                    assert!(y[row].is_nan() && !y[1 - row].is_nan(), "{at}: {y:?}");
                    assert!(floats(&out[3])[at].is_nan(), "{at}");
                }
            }
        }
    }

    /// Many models have the lowest float in a mask, and not minus infinity: a query that has only
    /// these still sees them.
    #[test]
    fn the_lowest_floats_of_a_mask_are_seen() {
        const LOW: f32 = f32::MIN;
        const NONE: f32 = f32::NEG_INFINITY;
        let q = value(&[1, 1, 1, 1], &[1.0f32]);
        let k = value(&[1, 1, 3, 1], &[0.0f32, 1.0, 2.0]);
        let of = |to: i64, mask: [f32; 3]| {
            let inputs = [
                cast(&q, to),
                cast(&k, to),
                cast(&k, to),
                value(&[1, 3], &mask),
            ];
            let mode = [Attr::Int("qk_matmul_output_mode", 3)];
            floats(&run(&inputs.map(Some), &mode, 4).unwrap()[3])
        };
        for to in [1, DOUBLE] {
            assert_eq!(of(to, [LOW, NONE, NONE]), [1.0, 0.0, 0.0]);
            assert_eq!(of(to, [NONE, LOW, LOW / 1.5]), [0.0, 0.0, 1.0]);
            assert_eq!(of(to, [LOW, 0.0, NONE]), [0.0, 1.0, 0.0]);
            assert_eq!(of(to, [NONE; 3]), [0.0; 3]);
        }
        // Next to it a score is nothing.
        assert_eq!(of(1, [LOW, LOW, NONE]), [0.5, 0.5, 0.0]);
        // It is minus infinity in 16 bits, and the mask is one of those there.
        assert_eq!(of(FLOAT16, [LOW; 3]), [0.0; 3]);
        assert_eq!(of(FLOAT16, [LOW, 0.0, LOW]), [0.0, 1.0, 0.0]);
    }

    #[test]
    fn no_queries_and_no_keys() {
        // Batches, heads of queries and of keys, queries, keys, past.
        for [b, h, kh, l, n, past] in [
            [2, 4, 2, 0, 3, 0],
            [2, 4, 2, 0, 3, 1],
            [2, 4, 2, 3, 0, 0],
            [2, 2, 2, 3, 0, 0],
            [2, 2, 2, 3, 0, 2],
            [2, 2, 2, 3, 2, 0],
            [2, 4, 2, 0, 0, 0],
            [0, 4, 2, 3, 3, 0],
            [0, 4, 2, 3, 3, 1],
        ] {
            let all = n + past;
            for (pack, masks) in [false, true]
                .iter()
                .flat_map(|p| (0..4).map(move |m| (p, m)))
            {
                let what = format!("{b} {h} {kh} {l} {n} {past}, {pack}, {masks}");
                let of = |heads: usize, length: usize, width: usize| match pack {
                    true => Some(counting(&[b, length, heads * width])),
                    false => Some(counting(&[b, heads, length, width])),
                };
                let mut inputs = vec![of(h, l, 2), of(kh, n, 2), of(kh, n, 3)];
                inputs.push((masks == 1).then(|| value(&[l, all], &vec![true; l * all])));
                // A past of no keys is one too.
                let with_past = past > 0 || masks == 2;
                for width in [2, 3] {
                    inputs.push(with_past.then(|| counting(&[b, kh, past, width])));
                }
                if masks == 3 && !with_past {
                    inputs.push(Some(line(&vec![n as i64; b])));
                }
                let mut attributes = vec![
                    Attr::Int("is_causal", i64::from(masks > 0)),
                    Attr::Int("qk_matmul_output_mode", 2),
                ];
                if *pack {
                    attributes.push(Attr::Int("q_num_heads", h as i64));
                    attributes.push(Attr::Int("kv_num_heads", kh as i64));
                }
                let out = run(&inputs, &attributes, 4).unwrap_or_else(|e| panic!("{what}: {e}"));
                let y = match pack {
                    true => vec![b, l, h * 3],
                    false => vec![b, h, l, 3],
                };
                assert_eq!(shape(&out[0]), y, "{what}");
                assert_eq!(shape(&out[1]), [b, kh, all, 2], "{what}");
                assert_eq!(shape(&out[2]), [b, kh, all, 3], "{what}");
                assert_eq!(shape(&out[3]), [b, h, l, all], "{what}");
                if all == 0 {
                    assert!(floats(&out[0]).iter().all(|v| *v == 0.0), "{what}");
                }
            }
        }
    }

    #[test]
    fn the_masks_ask_for_all_their_room() {
        let x = || Some(counting(&[1, 1, 100, 1]));
        let mask = Some(value(&[1, 1, 100, 100], &[true; 10_000]));
        let inputs = [x(), x(), x(), mask];
        let of = |memory: u64, mode: i64| {
            let mode = [Attr::Int("qk_matmul_output_mode", mode)];
            run_in(memory, 25, &inputs, &mode, 4)
        };
        // The copies of the mask and what is made of it, with a sum for the fourth output or not.
        let (once, twice) = (400_000, 560_000);
        for (memory, mode) in [(once, 0), (once, 2), (twice, 2)] {
            let Err(Error::Unsupported(what)) = of(memory, mode) else {
                panic!("mode {mode} runs in {memory}");
            };
            let wanted = "(Attention): a tensor of [1, 1, 100, 100] is more than the memory";
            assert!(what.contains(wanted), "{what}");
        }
        assert!(of(once + 10_000, 0).is_ok());
        assert!(of(twice + 10_000, 2).is_ok());
        // Queries of no width take no room, and what the masks make of them would.
        for keys in [0, 1] {
            let many = empty(&[1, 1, 1 << 30, 0]);
            let keys = empty(&[1, 1, keys, 0]);
            let inputs = [many, keys.clone(), keys].map(Some);
            let causal = [Attr::Int("is_causal", 1)];
            let error = run(&inputs, &causal, 1).unwrap_err();
            assert!(error.to_string().contains("memory"), "{error}");
        }
    }
}
