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
    let states = match call.int("v_num_heads", 0)? {
        0 => key_heads,
        _ => heads("v_num_heads")?,
    };
    // Those of the output: many queries read one state, or many states one query.
    let out_heads = query_heads.max(states);
    let fits = match states == key_heads {
        true => query_heads.is_multiple_of(key_heads),
        false => query_heads == key_heads && states.is_multiple_of(key_heads),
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
