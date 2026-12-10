//! Ray query instance user IDs on Metal. compushady's Metal TLASes carry an instance's hit group
//! offset in the top 8 bits of its user ID (`backend::metal::raytracing`), below them its
//! `InstanceID()`. Before SPIRV-Cross, which translates `CandidateInstanceID()` and
//! `CommittedInstanceID()` as the whole user ID and refuses
//! `...InstanceContributionToHitGroupIndex()`, this splits them in the SPIR-V: the hit group
//! offset is the user ID shifted right by 24, and (with `mask`) the instance ID its low 24 bits.

use std::collections::HashMap;

use super::msl_int64::{inst, instructions};

const OP_TYPE_INT: u32 = 21;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_BITWISE_AND: u32 = 199;
const OP_CUSTOM_INDEX: u32 = 6019;
const OP_SBT_OFFSET: u32 = 6021;

/// Rewrite `words` (see the module); `mask`: mask the instance IDs too (not for the emulated
/// RayTracer, which reads whole user IDs). Unchanged without ray query instance IDs.
pub(crate) fn rewrite(words: &mut Vec<u32>, mask: bool) {
    if words.len() < 5 {
        return;
    }
    let list = instructions(words);
    let wanted = |op: u32| op == OP_SBT_OFFSET || (mask && op == OP_CUSTOM_INDEX);
    if !list.iter().any(|&(at, count, op)| wanted(op) && count == 5 && at + 5 <= words.len()) {
        return;
    }
    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // 32-bit unsigned integer types, for the constants' type.
    let mut uints = Vec::new();
    for &(at, count, op) in &list {
        if op == OP_TYPE_INT && count == 4 && words[at + 2] == 32 {
            uints.push(words[at + 1]);
        }
    }
    // (value, type) -> constant id, declared before the first function.
    let mut constants: HashMap<(u32, u32), u32> = HashMap::new();
    let mut declared = Vec::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    for &(at, count, op) in &list {
        if !wanted(op) || count != 5 {
            continue;
        }
        let (ty, result, query, intersection) = (words[at + 1], words[at + 2], words[at + 3], words[at + 4]);
        if !uints.contains(&ty) {
            continue;
        }
        let (value, combine) = if op == OP_SBT_OFFSET { (24, OP_SHIFT_RIGHT_LOGICAL) } else { (0xff_ffff, OP_BITWISE_AND) };
        let constant = *constants.entry((value, ty)).or_insert_with(|| {
            let id = fresh();
            declared.extend(inst(OP_CONSTANT, &[ty, id, value]));
            id
        });
        let user = fresh();
        let mut out = inst(OP_CUSTOM_INDEX, &[ty, user, query, intersection]);
        out.extend(inst(combine, &[ty, result, user, constant]));
        replaced.insert(at, out);
    }
    if replaced.is_empty() {
        return;
    }
    let first_function = list.iter().find(|(_, _, op)| *op == OP_FUNCTION).map_or(words.len(), |(at, _, _)| *at);
    let mut out = Vec::with_capacity(words.len() + declared.len() + 5 * replaced.len());
    out.extend_from_slice(&words[..5]);
    for &(at, count, _) in &list {
        if at == first_function {
            out.extend_from_slice(&declared);
        }
        match replaced.get(&at) {
            Some(r) => out.extend_from_slice(r),
            None => out.extend_from_slice(&words[at..at + count]),
        }
    }
    out[3] = bound;
    *words = out;
}
