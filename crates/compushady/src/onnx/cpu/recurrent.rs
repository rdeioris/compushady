//! What a model that makes one token after the other keeps between them, and the products by
//! experts.

use super::super::ElementType;
use super::super::value::{Array, Value};
use super::Call;
use crate::Result;

/// The heads of a tensor of `[batch, length, heads * width]`: its width.
fn width(call: &Call, name: &str, shape: &[usize], heads: usize) -> Result<usize> {
    match *shape {
        [_, _, packed] if packed % heads == 0 => Ok(packed / heads),
        _ => Err(call.invalid(format!("{name} of {shape:?} for {heads} heads"))),
    }
}

/// One state for each head, which every token changes and reads.
pub(super) fn linear_attention(call: &Call) -> Result<Vec<Value>> {
    let heads = |name: &str| -> Result<usize> {
        let count = call.int(name, 0)?;
        let found = usize::try_from(count).ok().filter(|count| *count > 0);
        found.ok_or_else(|| call.invalid(format!("{name} {count}")))
    };
    let (query_heads, key_heads) = (heads("q_num_heads")?, heads("kv_num_heads")?);
    let own_states = call.int("v_num_heads", 0)? != 0;
    let states = match own_states {
        true => heads("v_num_heads")?,
        false => key_heads,
    };
    // Those of the output: many queries read one state, or many states one query.
    let out_heads = query_heads.max(states);
    let fits = match own_states {
        true => query_heads == key_heads && states.is_multiple_of(key_heads),
        false => query_heads.is_multiple_of(key_heads),
    };
    if !fits {
        return Err(call.invalid(format!(
            "{query_heads} heads of queries, {key_heads} of keys and {states} of values"
        )));
    }
    let (gated, delta) = match call.text("update_rule", "gated_delta")? {
        "linear" => (false, false),
        "gated" => (true, false),
        "delta" => (false, true),
        "gated_delta" => (true, true),
        other => return Err(call.invalid(format!("update_rule {other:?}"))),
    };
    let (query, key, value) = (call.array(0)?, call.array(1)?, call.array(2)?);
    let (past, decay, beta) = (call.optional(3)?, call.optional(4)?, call.optional(5)?);
    if decay.is_some() != gated || beta.is_some() != delta {
        return Err(call.invalid("decay or beta, against its update_rule"));
    }
    call.same_type(query, &[Some(key), Some(value), decay, beta])?;
    // Doubles are none of its types: the recurrence is in 32 bits.
    for array in [Some(query), past].into_iter().flatten() {
        let kind = array.element_type();
        if !kind.is_float() || kind == ElementType::Float64 {
            return Err(call.invalid(format!("an input of {kind}")));
        }
    }
    let d_k = width(call, "query", query.shape(), query_heads)?;
    let d_v = width(call, "value", value.shape(), states)?;
    let leading = &query.shape()[..2];
    let (batch, length) = (leading[0], leading[1]);
    if width(call, "key", key.shape(), key_heads)? != d_k
        || [key, value].iter().any(|a| a.shape()[..2] != *leading)
        || d_k == 0
        || d_v == 0
    {
        return Err(call.invalid(format!(
            "query, key and value of {:?}, {:?} and {:?}",
            query.shape(),
            key.shape(),
            value.shape()
        )));
    }
    let state_shape = vec![batch, states, d_k, d_v];
    if past.is_some_and(|past| past.shape() != state_shape) {
        return Err(call.invalid(format!("a past state that is not {state_shape:?}")));
    }
    // One number for each head, or as many as `or`.
    let gate = |name: &str, given: &Array, or: Option<usize>| match *given.shape() {
        [b, t, n] if [b, t] == *leading && (n == states || Some(n) == or) => Ok(n),
        ref other => Err(call.invalid(format!("{name} of {other:?}"))),
    };
    let decays = decay
        .map(|d| gate("decay", d, states.checked_mul(d_k)))
        .transpose()?;
    let betas = beta.map(|b| gate("beta", b, Some(1))).transpose()?;

    let state_size = call.elements(&state_shape)?;
    // With no tokens the sizes can be any: their products are taken only where there is a state.
    let out_width = out_heads.checked_mul(d_v);
    let out_width =
        out_width.ok_or_else(|| call.invalid(format!("{out_heads} heads of {d_v} numbers")))?;
    let out_shape = vec![batch, length, out_width];
    let out_size = call.elements(&out_shape)?;
    let trail_shape = vec![batch, length, states, d_k, d_v];
    let wants_trail = call
        .node
        .outputs
        .get(2)
        .is_some_and(|name| !name.is_empty());
    let trail_size = if wants_trail {
        call.elements(&trail_shape)?
    } else {
        0
    };

    // ONNX has the recurrence in 32 bits, whatever the types.
    let singles = |index: usize| -> Result<Vec<f32>> {
        call.copies_fit(call.array(index)?, size_of::<f64>() + size_of::<f32>())?;
        Ok(call.floats(index)?.into_iter().map(|v| v as f32).collect())
    };
    let (q, k, v) = (singles(0)?, singles(1)?, singles(2)?);
    let mut state = match past {
        Some(_) => singles(3)?,
        None => vec![0.0; state_size],
    };
    let decay = decay.map(|_| singles(4)).transpose()?;
    let beta = beta.map(|_| singles(5)).transpose()?;
    let scale = match call.float("scale", 0.0)? {
        0.0 => 1.0 / (d_k as f32).sqrt(),
        given => given as f32,
    };
    let mut out = vec![0.0; out_size];
    let mut trail = Vec::with_capacity(trail_size);
    // [batch][token], of tokens in turn; the batches do not see each other, but the trail is in
    // their order.
    for b in 0..batch {
        let block = states * d_k * d_v;
        let state = &mut state[b * block..][..block];
        for t in 0..length {
            let at = b * length + t;
            for (head, state) in state.chunks_mut(d_k * d_v).enumerate() {
                call.room.work(d_k.saturating_mul(d_v))?;
                let key_head = head / (states / key_heads);
                let k = &k[(at * key_heads + key_head) * d_k..][..d_k];
                let v = &v[(at * states + head) * d_v..][..d_v];
                if let (Some(decay), Some(n)) = (&decay, decays) {
                    let row = &decay[at * n..][..n];
                    for (i, line) in state.chunks_mut(d_v).enumerate() {
                        let gate = row[if n == states { head } else { head * d_k + i }].exp();
                        line.iter_mut().for_each(|s| *s *= gate);
                    }
                }
                let mut update = v.to_vec();
                if let (Some(beta), Some(n)) = (&beta, betas) {
                    let rate = beta[at * n + if n == 1 { 0 } else { head }];
                    for (j, u) in update.iter_mut().enumerate() {
                        let known: f32 = (0..d_k).map(|i| state[i * d_v + j] * k[i]).sum();
                        *u = rate * (*u - known);
                    }
                }
                for (line, k) in state.chunks_mut(d_v).zip(k) {
                    line.iter_mut().zip(&update).for_each(|(s, u)| *s += k * u);
                }
            }
            if wants_trail {
                trail.extend_from_slice(state);
            }
            for (head, out) in out[at * out_width..][..out_width]
                .chunks_mut(d_v)
                .enumerate()
            {
                call.room.work(d_k.saturating_mul(d_v))?;
                let q = &q[(at * query_heads + head / (out_heads / query_heads)) * d_k..][..d_k];
                let state = &state[head / (out_heads / states) * d_k * d_v..];
                for (j, out) in out.iter_mut().enumerate() {
                    let sum: f32 = (0..d_k).map(|i| q[i] * state[i * d_v + j]).sum();
                    *out = scale * sum;
                }
            }
        }
    }
    let kept = past.unwrap_or(query);
    let wide = |v: Vec<f32>| v.into_iter().map(f64::from).collect();
    let mut made = call.result(query, out_shape, wide(out))?;
    made.extend(call.result(kept, state_shape, wide(state))?);
    if wants_trail {
        made.extend(call.result(kept, trail_shape, wide(trail))?);
    }
    Ok(made)
}

/// A convolution of each channel by itself over the past only, whose last samples are the state.
pub(super) fn causal_conv(call: &Call) -> Result<Vec<Value>> {
    let (input, weight) = (call.array(0)?, call.array(1)?);
    let (bias, past) = (call.optional(2)?, call.optional(3)?);
    let odd = || {
        call.invalid(format!(
            "an input of {:?} with a weight of {:?}",
            input.shape(),
            weight.shape()
        ))
    };
    let [batch, channels, length] = *input.shape() else {
        return Err(odd());
    };
    let kernel = match *weight.shape() {
        [c, 1, kernel] if c == channels && kernel > 0 => kernel,
        _ => return Err(odd()),
    };
    call.same_type(input, &[Some(weight), bias, past])?;
    let given = call.int("dilation", 1)?;
    let dilation = usize::try_from(given).ok().filter(|d| *d > 0);
    // With the sample itself it has to fit in an int64.
    let kept = dilation.and_then(|d| (kernel - 1).checked_mul(d));
    let kept = kept.filter(|kept| (*kept as u64) < i64::MAX as u64);
    let (Some(dilation), Some(kept)) = (dilation, kept) else {
        return Err(call.invalid(format!("dilation {given}")));
    };
    let silu = match call.text("activation", "none")? {
        "none" => false,
        "silu" | "swish" => true,
        other => return Err(call.invalid(format!("activation {other:?}"))),
    };
    if bias.is_some_and(|bias| bias.shape() != [channels]) {
        return Err(call.invalid("a bias that is not one number for each channel"));
    }
    let state_shape = vec![batch, channels, kept];
    if past.is_some_and(|past| past.shape() != state_shape) {
        return Err(call.invalid(format!("a past state that is not {state_shape:?}")));
    }
    let too_long = || call.invalid(format!("dilation {given}"));
    let whole = kept.checked_add(length).ok_or_else(too_long)?;
    let all_size = call.elements(&[batch, channels, whole])?;
    let state_size = call.elements(&state_shape)?;
    let count = call.elements(&[batch, channels, length])?;
    let (samples, weights) = (call.floats(0)?, call.floats(1)?);
    let bias = bias.map(|_| call.floats(2)).transpose()?;
    let past = past.map(|_| call.floats(3)).transpose()?;
    let mut all = Vec::with_capacity(all_size);
    let mut out = Vec::with_capacity(count);
    let mut state = Vec::with_capacity(state_size);
    // Without a sample there can be any number of lines of nothing.
    let lines = if all_size == 0 { 0 } else { batch * channels };
    for line in 0..lines {
        let from = all.len();
        match &past {
            Some(past) => all.extend_from_slice(&past[line * kept..][..kept]),
            None => all.resize(from + kept, 0.0),
        }
        all.extend_from_slice(&samples[line * length..][..length]);
        let all = &all[from..];
        let channel = line % channels;
        let weights = &weights[channel * kernel..][..kernel];
        let bias = bias.as_ref().map_or(0.0, |bias| bias[channel]);
        for t in 0..length {
            call.room.work(kernel)?;
            let taps = weights.iter().enumerate();
            let sum: f64 = taps.map(|(j, w)| w * all[t + j * dilation]).sum();
            let z = sum + bias;
            out.push(if silu { z / (1.0 + (-z).exp()) } else { z });
        }
        state.extend_from_slice(&all[length..]);
    }
    let mut made = call.result(input, input.shape().to_vec(), out)?;
    made.extend(call.result(input, state_shape, state)?);
    Ok(made)
}

/// Each row times the matrices that its indices pick.
pub(super) fn grouped_mat_mul(call: &Call) -> Result<Vec<Value>> {
    let (input, weights, picks) = (call.array(0)?, call.array(1)?, call.array(2)?);
    let bias = call.optional(3)?;
    let turned = call.int("transB", 0)? != 0;
    let odd = || {
        call.invalid(format!(
            "an input of {:?}, weights of {:?} and indices of {:?}",
            input.shape(),
            weights.shape(),
            picks.shape()
        ))
    };
    let (&[rows, inner], &[groups, a, b], &[same_rows, each]) =
        (input.shape(), weights.shape(), picks.shape())
    else {
        return Err(odd());
    };
    let (depth, columns) = if turned { (b, a) } else { (a, b) };
    if depth != inner || same_rows != rows {
        return Err(odd());
    }
    call.same_type(input, &[Some(weights), bias])?;
    if bias.is_some_and(|bias| bias.shape() != [groups, columns]) {
        return Err(call.invalid(format!("a bias that is not {:?}", [groups, columns])));
    }
    let shape = vec![rows, each, columns];
    let count = call.elements(&shape)?;
    let (x, w) = (call.floats(0)?, call.floats(1)?);
    let picks = call.ints(2)?.expect("read above");
    let bias = bias.map(|_| call.floats(3)).transpose()?;
    let (step, across) = if turned { (1, inner) } else { (columns, 1) };
    let mut out = Vec::with_capacity(count);
    for (at, pick) in picks.iter().enumerate() {
        let group = usize::try_from(*pick).ok().filter(|group| *group < groups);
        let group = group.ok_or_else(|| call.invalid(format!("group {pick} of {groups}")))?;
        let row = &x[at / each * inner..][..inner];
        for column in 0..columns {
            call.room.work(inner)?;
            let first = group * (a * b) + column * across;
            let sum: f64 = row
                .iter()
                .enumerate()
                .map(|(i, x)| x * w[first + i * step])
                .sum();
            out.push(
                sum + bias
                    .as_ref()
                    .map_or(0.0, |bias| bias[group * columns + column]),
            );
        }
    }
    call.result(input, shape, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Error;
    use crate::onnx::cpu::tests::{HUGE, empty, line, made, needs_room, refused, run_in, value};
    use crate::onnx::cpu::tests::{wrong, wrong_for};
    use crate::onnx::testing::{Attr, ModelBuilder};
    use crate::onnx::value::Numbers;
    use crate::onnx::{Model, Runner, RunnerOptions};

    /// A LinearAttention of operator set 29, with inputs that are left out.
    fn attend(
        memory: u64,
        inputs: &[Option<Value>],
        attributes: &[Attr],
        outputs: usize,
    ) -> Result<Vec<Array>> {
        let mut b = ModelBuilder::new(29);
        let names: Vec<String> = (0..inputs.len()).map(|i| format!("i{i}")).collect();
        let named = names.iter().map(String::as_str).zip(inputs);
        for (name, _) in named.clone().filter(|(_, value)| value.is_some()) {
            b.input_of(name, 0, None);
        }
        let made = &["o0", "o1", "o2"][..outputs];
        for name in made {
            b.output_of(name, 0, None);
        }
        let read = named
            .clone()
            .map(|(name, value)| value.as_ref().map_or("", |_| name));
        b.node(
            "LinearAttention",
            &read.collect::<Vec<_>>(),
            made,
            attributes,
        );
        let options = RunnerOptions::default().memory(memory);
        let runner = Runner::new(&Model::load(&b.build())?, options)?;
        let given: Vec<(&str, Value)> = named
            .filter_map(|(name, value)| Some((name, value.clone()?)))
            .collect();
        let made = runner.run(&given)?.into_iter();
        Ok(made.map(|(_, v)| v.array().unwrap().clone()).collect())
    }

    /// The model or the inputs are to blame, for this reason.
    fn blamed_for(reason: &str, made: Result<Vec<Array>>) {
        match made {
            Err(Error::Value(what)) => assert!(what.contains(reason), "{what}"),
            other => panic!("{other:?}"),
        }
    }

    fn rule(name: &str) -> [Attr<'_>; 3] {
        [
            Attr::Int("q_num_heads", 1),
            Attr::Int("kv_num_heads", 1),
            Attr::Str("update_rule", name),
        ]
    }

    /// One number for each token.
    fn tokens(v: &[f32]) -> Option<Value> {
        Some(value(&[1, v.len(), 1], v))
    }

    fn of(kind: ElementType, shape: &[usize], v: &[f64]) -> Option<Value> {
        let made = Array::of_numbers(kind, shape.to_vec(), &Numbers::Floats(v.to_vec()));
        Some(made.unwrap().into())
    }

    #[test]
    fn each_rule_takes_its_own_inputs() {
        let given = |decay: bool, beta: bool| {
            [
                tokens(&[1.0, 1.0]),
                tokens(&[1.0, 2.0]),
                tokens(&[3.0, 5.0]),
                Some(value(&[1, 1, 1, 1], &[10.0f32])),
                tokens(&[0.0, std::f32::consts::LN_2]).filter(|_| decay),
                tokens(&[0.5, 0.5]).filter(|_| beta),
            ]
        };
        for (name, decay, beta, expected) in [
            ("linear", false, false, [13.0, 23.0]),
            ("gated", true, false, [13.0, 36.0]),
            ("delta", false, true, [6.5, -1.5]),
            ("gated_delta", true, true, [6.5, -8.0]),
        ] {
            let near = |found: &Array, expected: &[f32]| {
                let found = found.to_vec::<f32>().unwrap();
                assert_eq!(found.len(), expected.len());
                for (a, b) in found.iter().zip(expected) {
                    assert!((a - b).abs() < 1e-5, "{name}: {a} {b}");
                }
            };
            let made = attend(1 << 20, &given(decay, beta), &rule(name), 3).unwrap();
            near(&made[0], &expected);
            near(&made[1], &expected[1..]);
            near(&made[2], &expected);
            for (d, b) in [(false, false), (false, true), (true, false), (true, true)] {
                if (d, b) != (decay, beta) {
                    let made = attend(1 << 20, &given(d, b), &rule(name), 2);
                    blamed_for("decay or beta, against", made);
                }
            }
        }
        let none = attend(1 << 20, &given(true, true), &rule("other"), 2);
        blamed_for("update_rule \"other\"", none);
    }

    #[test]
    fn the_recurrence_is_in_32_bits() {
        // 1e8 + 1 is 1e8 there.
        let ones = || tokens(&[1.0; 3]);
        let given = [ones(), ones(), tokens(&[1e8, 1.0, -1e8])];
        let made = attend(1 << 20, &given, &rule("linear"), 2).unwrap();
        assert_eq!(made[0].to_vec::<f32>().unwrap(), [1e8, 1e8, 0.0]);
        assert_eq!(made[1].to_vec::<f32>().unwrap(), [0.0]);
    }

    #[test]
    fn a_state_keeps_its_type() {
        let (half, brain, single) = (
            ElementType::Float16,
            ElementType::BFloat16,
            ElementType::Float32,
        );
        let run = |kind, past| {
            let x = || of(kind, &[1, 2, 1], &[1.0, 1.0]);
            attend(1 << 20, &[x(), x(), x(), past], &rule("linear"), 3).unwrap()
        };
        for (kind, past, state) in [
            (half, None, half),
            (half, Some(single), single),
            (brain, Some(half), half),
            (single, Some(brain), brain),
        ] {
            // 2049 is one more than what float16 counts to.
            let past = past.and_then(|past| of(past, &[1, 1, 1, 1], &[2048.0]));
            let start = if past.is_some() { 2048.0 } else { 0.0 };
            let made = run(kind, past);
            let kinds: Vec<_> = made.iter().map(Array::element_type).collect();
            assert_eq!(kinds, [kind, state, state]);
            // Not rounded between the tokens: 2048 + 1 + 1.
            let Numbers::Floats(last) = made[1].numbers().unwrap() else {
                panic!("a state of integers")
            };
            let rounded = if state == brain { 2048.0 } else { start + 2.0 };
            assert_eq!(last, [rounded]);
        }
        // Neither the inputs nor the state can be of what 32 bits cut.
        let x = |kind| of(kind, &[1, 1, 1], &[1.0]);
        let double = ElementType::Float64;
        let past = of(double, &[1, 1, 1, 1], &[1.0]);
        for (odd, reason) in [
            (vec![x(double), x(double), x(double)], "an input of double"),
            (
                vec![x(single), x(single), x(half)],
                "inputs of float and float16",
            ),
            (
                vec![x(single), x(single), x(single), past],
                "an input of double",
            ),
        ] {
            let made = attend(1 << 20, &odd, &rule("linear"), 2);
            blamed_for(reason, made);
        }
    }

    #[test]
    fn no_tokens_leave_the_state() {
        let x = || Some(empty(&[1, 0, 2]));
        let past = Some(value(&[1, 1, 2, 2], &[1.0f32, 2.0, 3.0, 4.0]));
        for (past, state) in [(past, [1.0, 2.0, 3.0, 4.0]), (None, [0.0; 4])] {
            let made = attend(1 << 20, &[x(), x(), x(), past], &rule("linear"), 3).unwrap();
            assert_eq!(made[0].shape(), [1, 0, 2]);
            assert_eq!(made[1].shape(), [1, 1, 2, 2]);
            assert_eq!(made[1].to_vec::<f32>().unwrap(), state);
            assert_eq!(made[2].shape(), [1, 0, 1, 2, 2]);
        }
    }

    #[test]
    fn heads_of_an_attention() {
        let op = "LinearAttention";
        let x = |n: usize| value(&[1, 1, n], &vec![1.0f32; n]);
        let heads = |q, kv, v| {
            [
                Attr::Int("q_num_heads", q),
                Attr::Int("kv_num_heads", kv),
                Attr::Str("update_rule", "linear"),
                Attr::Int("v_num_heads", v),
            ]
        };
        let shape = |inputs: &[Value], heads: &[Attr]| {
            let made = run_in(1 << 20, 29, op, inputs, heads, 2).unwrap();
            [0, 1].map(|i| made[i].array().unwrap().shape().to_vec())
        };
        // Four queries read two states, and four states one query each two.
        let many = shape(&[x(4), x(2), x(2)], &heads(4, 2, 0));
        assert_eq!(many, [vec![1, 1, 4], vec![1, 2, 1, 1]]);
        let more = shape(&[x(2), x(2), x(4)], &heads(2, 2, 4));
        assert_eq!(more, [vec![1, 1, 4], vec![1, 4, 1, 1]]);
        for (q, kv, v, reason) in [
            (0, 1, 0, ": q_num_heads 0"),
            (1, 0, 0, ": kv_num_heads 0"),
            (-1, 1, 0, ": q_num_heads -1"),
            (1, 1, -1, ": v_num_heads -1"),
        ] {
            let error = wrong(29, op, &[x(1), x(1), x(1)], &heads(q, kv, v));
            assert!(error.ends_with(reason), "{error}");
        }
        // One number for each head, so that nothing else is wrong. Values with heads of their own
        // need as many queries as keys, also where they are as many as the keys.
        for (q, kv, v) in [(3, 2, 0), (4, 2, 4), (4, 2, 2), (2, 2, 3)] {
            let states = if v == 0 { kv } else { v };
            let given = [q, kv, states].map(|n| x(n as usize));
            let error = wrong(29, op, &given, &heads(q, kv, v));
            assert!(error.contains("heads of queries"), "{error}");
        }
        wrong_for("q_num_heads 0", 29, op, &[x(1), x(1), x(1)], &[]);
        wrong_for(
            "query of [1, 1, 3] for 2 heads",
            29,
            op,
            &[x(3), x(3), x(3)],
            &heads(2, 2, 0),
        );
        wrong_for(
            "query, key and value of [1, 1, 0]",
            29,
            op,
            &[x(0), x(0), x(1)],
            &heads(1, 1, 0),
        );
        let error = wrong(28, op, &[x(1), x(1), x(1)], &heads(1, 1, 1));
        assert!(error.contains("no attribute v_num_heads"), "{error}");
        run_in(
            1 << 20,
            28,
            op,
            &[x(1), x(1), x(1)],
            &heads(1, 1, 0)[..3],
            2,
        )
        .unwrap();
    }

    #[test]
    fn sizes_of_no_tokens_do_not_overflow() {
        let huge = 1 << (usize::BITS - 2);
        let x = |batch| Some(empty(&[batch, 0, huge]));
        let none = attend(1 << 20, &[x(0), x(0), x(0)], &rule("linear"), 3).unwrap();
        assert_eq!(none[1].shape(), [0, 1, huge, huge]);
        let made = attend(1 << 20, &[x(1), x(1), x(1)], &rule("linear"), 2);
        assert!(made.unwrap_err().to_string().contains("this run may take"));
        // The width of the output, and of a decay for each element of a key.
        let heads = [
            Attr::Int("q_num_heads", huge as i64),
            Attr::Int("kv_num_heads", 1),
            Attr::Str("update_rule", "linear"),
        ];
        let made = attend(1 << 20, &[x(0), Some(empty(&[0, 0, 1])), x(0)], &heads, 2);
        blamed_for(&format!("{huge} heads of {huge} numbers"), made);
        let heads = [
            Attr::Int("q_num_heads", 1),
            Attr::Int("kv_num_heads", 1),
            Attr::Int("v_num_heads", huge as i64),
            Attr::Str("update_rule", "gated"),
        ];
        let made = attend(1 << 20, &[x(0), x(0), x(0), None, x(0)], &heads, 2).unwrap();
        assert_eq!(made[1].shape(), [0, huge, huge, 1]);
    }

    #[test]
    fn an_attention_needs_room() {
        let given = [(); 3].map(|_| value(&[1, 100, 1], &[1.0f32; 100]));
        needs_room(900, 29, "LinearAttention", &given, &rule("linear"));
        // All the states are more than the output and one state, and made only when asked for.
        let given = [(); 3].map(|_| Some(value(&[1, 10, 8], &[1.0f32; 80])));
        assert!(attend(5000, &given, &rule("linear"), 2).is_ok());
        let error = attend(5000, &given, &rule("linear"), 3).unwrap_err();
        assert!(error.to_string().contains("this run may take"), "{error}");
    }

    const CAUSAL: &str = "CausalConvWithState";

    /// The output and the state, of one batch of one channel.
    fn causal(inputs: &[Value], dilation: i64) -> [(Vec<usize>, Vec<f32>); 2] {
        let dilation = [Attr::Int("dilation", dilation)];
        let made = run_in(1 << 20, 29, CAUSAL, inputs, &dilation, 2).unwrap();
        [0, 1].map(|i| {
            let array = made[i].array().unwrap();
            (array.shape().to_vec(), array.to_vec().unwrap())
        })
    }

    #[test]
    fn a_causal_convolution_keeps_the_last_samples() {
        let x = |v: &[f32]| value(&[1, 1, v.len()], v);
        let weight = || x(&[1.0, 10.0, 100.0]);
        // Shorter than the state, of nothing and of samples.
        let first = causal(&[x(&[3.0]), weight()], 2);
        assert_eq!(first[0], (vec![1, 1, 1], vec![300.0]));
        assert_eq!(first[1], (vec![1, 1, 4], vec![0.0, 0.0, 0.0, 3.0]));
        let bias = || line(&[0.5f32]);
        let past = || x(&[4.0, 5.0, 6.0, 7.0]);
        let next = causal(&[x(&[3.0]), weight(), bias(), past()], 2);
        assert_eq!(next[0].1, [4.0 + 60.0 + 300.0 + 0.5]);
        assert_eq!(next[1].1, [5.0, 6.0, 7.0, 3.0]);
        // No samples.
        let none = causal(&[x(&[]), weight(), bias(), past()], 2);
        assert_eq!(none[0], (vec![1, 1, 0], vec![]));
        assert_eq!(none[1].1, [4.0, 5.0, 6.0, 7.0]);
        assert_eq!(causal(&[x(&[]), weight()], 2)[1].1, [0.0; 4]);
        // A kernel of 1 has no state, however far apart its samples are.
        for dilation in [1, 1 << 62] {
            let one = causal(&[x(&[1.0, 2.0]), x(&[3.0]), bias(), x(&[])], dilation);
            assert_eq!(one[0].1, [3.5, 6.5]);
            assert_eq!(one[1], (vec![1, 1, 0], vec![]));
        }
        // Channels, each with its own weights.
        let two = causal(
            &[
                value(&[1, 2, 1], &[1.0f32, 1.0]),
                value(&[2, 1, 1], &[2.0f32, 3.0]),
            ],
            1,
        );
        assert_eq!(two[0].1, [2.0, 3.0]);
    }

    #[test]
    fn a_dilation_that_is_too_far() {
        let x = |n: usize| value(&[1, 1, n], &vec![1.0f32; n]);
        let error = refused(29, CAUSAL, &[x(1), x(2)], &[Attr::Int("dilation", 1 << 62)]);
        assert!(error.contains("this run may take"), "{error}");
        for batch in [1, 0] {
            let input = || value(&[batch, 1, 1], &vec![1.0f32; batch]);
            for (kernel, dilation) in [(3, 1 << 62), (5, 1 << 62), (2, i64::MAX), (2, 0), (2, -1)] {
                let far = [Attr::Int("dilation", dilation)];
                let error = wrong(29, CAUSAL, &[input(), x(kernel)], &far);
                assert!(error.ends_with(&format!("dilation {dilation}")), "{error}");
            }
        }
    }

    #[test]
    fn inputs_that_do_not_fit_a_causal_convolution() {
        let x = |shape: &[usize]| value(shape, &vec![1.0f32; shape.iter().product()]);
        let input = || x(&[1, 2, 3]);
        wrong_for(
            "an input of [2, 3] with",
            29,
            CAUSAL,
            &[x(&[2, 3]), x(&[2, 1, 2])],
            &[],
        );
        for weight in [&[2, 1, 0][..], &[1, 1, 2], &[2, 2, 2], &[2, 2]] {
            wrong_for(
                &format!("with a weight of {weight:?}"),
                29,
                CAUSAL,
                &[input(), x(weight)],
                &[],
            );
        }
        let weight = || x(&[2, 1, 2]);
        wrong_for(
            "a bias that is not",
            29,
            CAUSAL,
            &[input(), weight(), x(&[1])],
            &[],
        );
        wrong_for(
            "a past state that is not [1, 2, 1]",
            29,
            CAUSAL,
            &[input(), weight(), x(&[2]), x(&[1, 2, 2])],
            &[],
        );
        wrong_for(
            "activation \"relu\"",
            29,
            CAUSAL,
            &[input(), weight()],
            &[Attr::Str("activation", "relu")],
        );
        wrong_for(
            "inputs of float and double",
            29,
            CAUSAL,
            &[input(), value(&[2, 1, 2], &[1.0f64; 4])],
            &[],
        );
    }

    #[test]
    fn a_causal_convolution_needs_room() {
        let x = |n: usize| value(&[1, 1, n], &vec![1.0f32; n]);
        needs_room(900, 29, CAUSAL, &[x(100), x(1)], &[]);
        // Also for the state.
        needs_room(
            900,
            29,
            CAUSAL,
            &[x(1), x(2)],
            &[Attr::Int("dilation", 100)],
        );
    }

    #[test]
    fn many_batches_of_no_samples() {
        let given = [empty(&[HUGE, 1, 0]), value(&[1, 1, 1], &[1.0f32])];
        assert_eq!(causal(&given, 1)[0].0, [HUGE, 1, 0]);
    }

    const GROUPED: &str = "GroupedMatMul";

    #[test]
    fn groups_that_are_picked() {
        let x = || value(&[2, 2], &[1.0f32, 0.0, 1.0, 1.0]);
        // Two groups of two rows and three columns.
        let weights = || {
            value(
                &[2, 2, 3],
                &[
                    1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 10., 20., 30., 40., 50., 60.,
                ],
            )
        };
        let bias = || value(&[2, 3], &[0.0f32, 0.0, 0.0, 0.5, 0.5, 0.5]);
        let picks = value(&[2, 2], &[1i64, 0, 0, 1]);
        let (shape, plain) =
            made::<f32>(29, GROUPED, &[x(), weights(), picks.clone(), bias()], &[]);
        assert_eq!(shape, [2, 2, 3]);
        assert_eq!(
            plain,
            [10.5, 20.5, 30.5, 1., 2., 3., 5., 7., 9., 50.5, 70.5, 90.5]
        );
        // The same weights, by columns.
        let turned = value(
            &[2, 3, 2],
            &[
                1.0f32, 4.0, 2.0, 5.0, 3.0, 6.0, 10., 40., 20., 50., 30., 60.,
            ],
        );
        for by in [1, 2, -1] {
            let by = [Attr::Int("transB", by)];
            let given = [x(), turned.clone(), picks.clone(), bias()];
            assert_eq!(made::<f32>(29, GROUPED, &given, &by).1, plain);
            wrong_for(
                "an input of [2, 2], weights of [2, 2, 3]",
                29,
                GROUPED,
                &[x(), weights(), picks.clone()],
                &by,
            );
        }
        wrong_for(
            "an input of [2, 2], weights of [2, 3, 2]",
            29,
            GROUPED,
            &[x(), turned, picks.clone()],
            &[],
        );
        for odd in [2, -1, i64::MIN, i64::MAX] {
            let reason = format!("group {odd} of 2");
            let odd = value(&[2, 1], &[0i64, odd]);
            let error = wrong(29, GROUPED, &[x(), weights(), odd], &[]);
            assert!(error.ends_with(&reason), "{error}");
        }
        wrong_for(
            "group -1 of 2",
            29,
            GROUPED,
            &[x(), weights(), value(&[2, 1], &[0i32, -1])],
            &[],
        );
        wrong_for(
            "input 2 is of float",
            29,
            GROUPED,
            &[x(), weights(), value(&[2, 1], &[0.0f32; 2])],
            &[],
        );
        wrong_for(
            "indices of [1, 2]",
            29,
            GROUPED,
            &[x(), weights(), value(&[1, 2], &[0i64; 2])],
            &[],
        );
        wrong_for(
            "a bias that is not [2, 3]",
            29,
            GROUPED,
            &[x(), weights(), picks.clone(), value(&[3, 2], &[0.0f32; 6])],
            &[],
        );
        wrong_for(
            "inputs of float and double",
            29,
            GROUPED,
            &[x(), value(&[2, 2, 3], &[1.0f64; 12]), picks],
            &[],
        );
    }

    #[test]
    fn groups_of_nothing() {
        // The last of very many matrices of no columns, turned.
        let groups = 1 << (usize::BITS - 2);
        let given = [
            empty(&[1, 0]),
            empty(&[groups, 8, 0]),
            value(&[1, 1], &[groups as i64 - 1]),
        ];
        let found = made::<f32>(29, GROUPED, &given, &[Attr::Int("transB", 1)]);
        assert_eq!(found, (vec![1, 1, 8], vec![0.0; 8]));
        let picks = || value::<i64>(&[1, 0], &[]);
        let given = [empty(&[1, 0]), empty(&[1, 0, HUGE]), picks()];
        assert_eq!(made::<f32>(29, GROUPED, &given, &[]).0, [1, 0, HUGE]);
        let given = [empty(&[1, 0]), empty(&[0, 0, 1]), value(&[1, 1], &[0i64])];
        wrong_for("group 0 of 0", 29, GROUPED, &given, &[]);
    }

    #[test]
    fn a_grouped_product_needs_room() {
        let one = || value(&[1, 1], &[1.0f32]);
        let weights = value(&[1, 1, 100], &[1.0f32; 100]);
        needs_room(
            900,
            29,
            GROUPED,
            &[one(), weights, value(&[1, 1], &[0i64])],
            &[],
        );
        // For the weights, where the output is small.
        let weights = value(&[200, 1, 1], &[1.0f32; 200]);
        needs_room(
            900,
            29,
            GROUPED,
            &[one(), weights, value(&[1, 1], &[0i64])],
            &[],
        );
    }
}
