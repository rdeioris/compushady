//! 64-bit atomic min and max on Metal (`Capabilities::int64_atomics_min_max`).
//!
//! SPIRV-Cross refuses every 64-bit atomic ("MSL currently does not support 64-bit atomics"),
//! but Apple GPUs from the M2 (Apple8) have non-returning `atomic_min_explicit` and
//! `atomic_max_explicit` on `atomic_ulong` and `atomic_long` in device memory (MSL 3.1). So
//! before translation, every 64-bit `OpAtomicUMin` and `OpAtomicUMax` on a storage buffer whose
//! result is unused becomes a call to a helper function
//! (`cs_atomic64_*`) that the module gains: `(pointer, value)`, its body a plain store.
//! SPIRV-Cross translates that as any function; `patch_msl` then replaces the helper's body with
//! the Metal atomic. Other 64-bit atomics, signed min and max included (MSL has no
//! `atomic_long`), are refused before this (`shaders::check_int64_need`).

use std::collections::{HashMap, HashSet};

use crate::{Error, Result};

/// A helper the module gained: its MSL name and whether its atomic is a max.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Helper {
    pub name: String,
    pub max: bool,
}

const OP_NAME: u32 = 5;
const OP_TYPE_VOID: u32 = 19;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_POINTER: u32 = 32;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_END: u32 = 56;
const OP_FUNCTION_CALL: u32 = 57;
const OP_STORE: u32 = 62;
const OP_LABEL: u32 = 248;
const OP_RETURN: u32 = 253;
const OP_ATOMIC_UMIN: u32 = 237;
const OP_ATOMIC_UMAX: u32 = 239;

pub(crate) fn inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(operands.len() + 1);
    out.push(((operands.len() as u32 + 1) << 16) | opcode);
    out.extend_from_slice(operands);
    out
}

/// A literal string operand (nul-terminated, padded to words).
fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The instructions of `words` (from word 5): (start, word count, opcode).
pub(crate) fn instructions(words: &[u32]) -> Vec<(usize, usize, u32)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < words.len() {
        let count = (words[i] >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        out.push((i, count, words[i] & 0xffff));
        i += count;
    }
    out
}

/// Rewrite the module's 64-bit min and max atomics on storage buffers into helper calls (see
/// the module). `Error::Unsupported` for one whose result is used (Metal's return nothing).
pub(crate) fn rewrite(words: &mut Vec<u32>) -> Result<Vec<Helper>> {
    if words.len() < 5 {
        return Ok(Vec::new());
    }
    let list = instructions(words);
    let mut int_types: HashMap<u32, (u32, bool)> = HashMap::new();
    let mut pointer_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut pointers: HashMap<u32, u32> = HashMap::new();
    let mut void = None;
    // (instruction start, opcode, result type, result id, pointer, value)
    let mut atomics = Vec::new();
    for &(at, count, opcode) in &list {
        let w = &words[at..at + count];
        match opcode {
            OP_TYPE_VOID => void = Some(w[1]),
            OP_TYPE_INT if count >= 4 => {
                int_types.insert(w[1], (w[2], w[3] != 0));
            }
            OP_TYPE_POINTER if count >= 4 => {
                pointer_types.insert(w[1], (w[2], w[3]));
            }
            55 | 59 | 60 | 65 | 66 | 67 | 70 | 83 | 124 if count >= 3 => {
                if pointer_types.contains_key(&w[1]) {
                    pointers.insert(w[2], w[1]);
                }
            }
            OP_ATOMIC_UMIN | OP_ATOMIC_UMAX if count == 7 => {
                let storage_buffer = pointers.get(&w[3]).and_then(|t| pointer_types.get(t)).is_some_and(|(class, _)| matches!(class, 2 | 12));
                if int_types.get(&w[1]).is_some_and(|(width, _)| *width == 64) && storage_buffer {
                    atomics.push((at, opcode, w[1], w[2], w[3], w[6]));
                }
            }
            _ => {}
        }
    }
    if atomics.is_empty() {
        return Ok(Vec::new());
    }
    let void = void.ok_or_else(|| Error::Unsupported("64-bit atomics on Metal: no void type in the module".into()))?;
    // A result is used if any other instruction (but names and decorations) names its id.
    let results: HashSet<u32> = atomics.iter().map(|a| a.3).collect();
    for &(at, count, opcode) in &list {
        if matches!(opcode, OP_NAME | 6 | 71 | 72 | 332) || atomics.iter().any(|a| a.0 == at) {
            continue;
        }
        if words[at + 1..at + count].iter().any(|w| results.contains(w)) {
            return Err(Error::Unsupported("a 64-bit atomic min or max whose result is used: Metal's return nothing".into()));
        }
    }
    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // One helper per (operation, pointer type, value type).
    let mut helpers: Vec<Helper> = Vec::new();
    let mut helper_ids: HashMap<(u32, u32, u32), u32> = HashMap::new();
    let (mut types, mut names, mut functions) = (Vec::new(), Vec::new(), Vec::new());
    let mut calls: HashMap<usize, Vec<u32>> = HashMap::new();
    for &(at, opcode, result_type, result, pointer, value) in &atomics {
        let pointer_type = pointers[&pointer];
        let key = (opcode, pointer_type, result_type);
        let function = match helper_ids.get(&key) {
            Some(f) => *f,
            None => {
                let (fn_type, function, p, v, label) = (fresh(), fresh(), fresh(), fresh(), fresh());
                let max = opcode == OP_ATOMIC_UMAX;
                let name = format!("cs_atomic64_u{}_{}", if max { "max" } else { "min" }, helpers.len());
                types.extend(inst(OP_TYPE_FUNCTION, &[fn_type, void, pointer_type, result_type]));
                for (id, n) in [(function, name.as_str()), (p, "cs_p"), (v, "cs_v")] {
                    let mut operands = vec![id];
                    operands.extend(string_words(n));
                    names.extend(inst(OP_NAME, &operands));
                }
                functions.extend(inst(OP_FUNCTION, &[void, function, 0, fn_type]));
                functions.extend(inst(OP_FUNCTION_PARAMETER, &[pointer_type, p]));
                functions.extend(inst(OP_FUNCTION_PARAMETER, &[result_type, v]));
                functions.extend(inst(OP_LABEL, &[label]));
                functions.extend(inst(OP_STORE, &[p, v]));
                functions.extend(inst(OP_RETURN, &[]));
                functions.extend(inst(OP_FUNCTION_END, &[]));
                helpers.push(Helper { name, max });
                helper_ids.insert(key, function);
                function
            }
        };
        calls.insert(at, inst(OP_FUNCTION_CALL, &[void, result, function, pointer, value]));
    }
    // Names go before the annotations and types; the function types before the first
    // function; the helpers at the end.
    let names_at = list
        .iter()
        .find(|(_, _, op)| !matches!(*op, 17 | 10 | 11 | 14 | 15 | 16 | 331 | 7 | 3 | 4 | 2 | OP_NAME | 6 | 330 | 8))
        .map_or(words.len(), |(at, _, _)| *at);
    let types_at = list.iter().find(|(_, _, op)| *op == OP_FUNCTION).map_or(words.len(), |(at, _, _)| *at);
    let mut out = Vec::with_capacity(words.len() + names.len() + types.len() + functions.len());
    out.extend_from_slice(&words[..5]);
    for &(at, count, _) in &list {
        if at == names_at {
            out.extend_from_slice(&names);
        }
        if at == types_at {
            out.extend_from_slice(&types);
        }
        match calls.get(&at) {
            Some(call) => out.extend_from_slice(call),
            None => out.extend_from_slice(&words[at..at + count]),
        }
    }
    if names_at == words.len() {
        out.extend_from_slice(&names);
    }
    if types_at == words.len() {
        out.extend_from_slice(&types);
    }
    out.extend_from_slice(&functions);
    out[3] = bound;
    *words = out;
    Ok(helpers)
}

/// Replace each helper in SPIRV-Cross's MSL (signature and body: SPIRV-Cross declares the
/// pointer parameter in the `constant` address space) with the Metal atomic. Call sites pass the
/// element's address (`&buffer._m0[i]`), a `device` pointer.
pub(crate) fn patch_msl(msl: &str, helpers: &[Helper]) -> Result<String> {
    let mut out = msl.to_string();
    for h in helpers {
        let head = format!("void {}(", h.name);
        let missing = || Error::Backend(format!("64-bit atomics on Metal: the helper {} is not in SPIRV-Cross's MSL", h.name));
        let start = out.find(&head).ok_or_else(missing)?;
        let open = start + out[start..].find('{').ok_or_else(missing)?;
        let close = open + out[open..].find('}').ok_or_else(missing)?;
        let definition = format!(
            "void {}(device void* cs_p, ulong cs_v)\n{{\n    atomic_{}_explicit((device atomic_ulong*)cs_p, cs_v, memory_order_relaxed);\n}}",
            h.name,
            if h.max { "max" } else { "min" }
        );
        out.replace_range(start..close + 1, &definition);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_replaces_the_helper() {
        let msl = "static inline __attribute__((always_inline))\nvoid cs_atomic64_umax_0(constant ulong* const& cs_p, thread const ulong& cs_v)\n{\n    *cs_p = cs_v;\n}\n\nkernel void main0()\n{\n}\n";
        let h = Helper { name: "cs_atomic64_umax_0".into(), max: true };
        let got = patch_msl(msl, &[h]).unwrap();
        let want = "static inline __attribute__((always_inline))\nvoid cs_atomic64_umax_0(device void* cs_p, ulong cs_v)\n{\n    atomic_max_explicit((device atomic_ulong*)cs_p, cs_v, memory_order_relaxed);\n}\n\nkernel void main0()\n{\n}\n";
        assert_eq!(got, want);
    }
}
