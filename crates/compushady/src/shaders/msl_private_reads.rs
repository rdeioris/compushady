//! Reads of private and workgroup variables on Metal, which has neither at module scope:
//! SPIRV-Cross makes them locals of the entry point, and from then on no longer counts them
//! among what a function call may change. A value read from one before a call that writes it was
//! put after the call, where it is used (`let was = top; push(v); return was;` returned the new
//! `top`), and so was a call that only reads them. Before SPIRV-Cross this pins both, in the
//! functions that call others:
//!
//! - loads become volatile, which SPIRV-Cross keeps where they are (the MSL has no `volatile`);
//! - a call that reads them and writes nothing goes through a local variable.
//!
//! SPIRV-Cross's own option, `force_temporary`, does not cover loads of whole variables.

use std::collections::{HashMap, HashSet};

use super::msl_int64::{inst, instructions};

const OP_TYPE_BOOL: u32 = 20;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_PARAMETER: u32 = 55;
const OP_FUNCTION_CALL: u32 = 57;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_COPY_OBJECT: u32 = 83;
const OP_LABEL: u32 = 248;

const WORKGROUP: u32 = 4;
const PRIVATE: u32 = 6;
const FUNCTION: u32 = 7;

const VOLATILE: u32 = 1;

/// What a function does, itself or through the functions it calls.
#[derive(Default)]
struct Function {
    reads: bool,
    writes: bool,
    calls: Vec<u32>,
}

/// Rewrite `words` (see the module). Unchanged without calls or without such variables.
pub(crate) fn rewrite(words: &mut Vec<u32>) {
    if words.len() < 5 {
        return;
    }
    let list = instructions(words);
    // Pointer type -> (storage class, type pointed to), and pointer -> storage class.
    let mut pointer_types: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut storage: HashMap<u32, u32> = HashMap::new();
    // Types a local variable can hold.
    let mut values: HashSet<u32> = HashSet::new();
    let mut functions: HashMap<u32, Function> = HashMap::new();
    let mut current = 0;
    let global = |class: Option<&u32>| class.is_some_and(|c| [WORKGROUP, PRIVATE].contains(c));
    for &(at, count, op) in &list {
        match op {
            OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY | OP_TYPE_STRUCT if count >= 2 => {
                values.insert(words[at + 1]);
            }
            OP_TYPE_POINTER if count == 4 => {
                pointer_types.insert(words[at + 1], (words[at + 2], words[at + 3]));
            }
            OP_VARIABLE | OP_FUNCTION_PARAMETER | OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN | OP_COPY_OBJECT if count >= 3 => {
                if let Some((class, _)) = pointer_types.get(&words[at + 1]) {
                    storage.insert(words[at + 2], *class);
                }
            }
            OP_FUNCTION if count == 5 => {
                current = words[at + 2];
                functions.insert(current, Function::default());
            }
            OP_LOAD if count >= 4 && global(storage.get(&words[at + 3])) => functions.entry(current).or_default().reads = true,
            OP_STORE if count >= 3 && storage.get(&words[at + 1]).is_some_and(|c| *c != FUNCTION) => functions.entry(current).or_default().writes = true,
            OP_FUNCTION_CALL if count >= 4 => functions.entry(current).or_default().calls.push(words[at + 3]),
            _ => {}
        }
    }
    if functions.values().all(|f| f.calls.is_empty()) || !functions.values().any(|f| f.reads) {
        return;
    }
    // Through the calls (SPIR-V has no recursion in shaders; a cycle would only stop growing).
    loop {
        let mut grown = false;
        let ids: Vec<u32> = functions.keys().copied().collect();
        for id in ids {
            let (mut reads, mut writes) = (functions[&id].reads, functions[&id].writes);
            for callee in functions[&id].calls.iter().filter_map(|c| functions.get(c)) {
                reads |= callee.reads;
                writes |= callee.writes;
            }
            let f = functions.get_mut(&id).unwrap();
            grown |= (reads, writes) != (f.reads, f.writes);
            (f.reads, f.writes) = (reads, writes);
        }
        if !grown {
            break;
        }
    }

    let mut bound = words[3];
    let mut fresh = || {
        bound += 1;
        bound - 1
    };
    // Type -> pointer to a local of it.
    let mut locals: HashMap<u32, u32> = pointer_types.iter().filter(|(_, (class, _))| *class == FUNCTION).map(|(id, (_, ty))| (*ty, *id)).collect();
    let mut declared = Vec::new();
    // After its first label a function declares its variables.
    let mut variables: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    let (mut calls, mut label) = (false, None);
    for &(at, count, op) in &list {
        match op {
            OP_FUNCTION if count == 5 => {
                calls = !functions[&words[at + 2]].calls.is_empty();
                label = None;
            }
            OP_LABEL if label.is_none() => label = Some(at),
            OP_LOAD if calls && count >= 4 && global(storage.get(&words[at + 3])) => {
                let mut load = words[at..at + count].to_vec();
                if count == 4 {
                    load[0] = (5 << 16) | OP_LOAD;
                    load.push(VOLATILE);
                } else {
                    load[4] |= VOLATILE;
                }
                replaced.insert(at, load);
            }
            OP_FUNCTION_CALL if count >= 4 => {
                let (ty, result) = (words[at + 1], words[at + 2]);
                // SPIRV-Cross keeps a call that writes where it is.
                let moves = functions.get(&words[at + 3]).is_some_and(|f| f.reads && !f.writes);
                let (true, true, Some(label)) = (moves, values.contains(&ty), label) else { continue };
                let pointer = *locals.entry(ty).or_insert_with(|| {
                    let id = fresh();
                    declared.extend(inst(OP_TYPE_POINTER, &[id, FUNCTION, ty]));
                    id
                });
                let (variable, value) = (fresh(), fresh());
                variables.entry(label).or_default().extend(inst(OP_VARIABLE, &[pointer, variable, FUNCTION]));
                let mut out = words[at..at + count].to_vec();
                out[2] = value;
                out.extend(inst(OP_STORE, &[variable, value]));
                out.extend(inst(OP_LOAD, &[ty, result, variable, VOLATILE]));
                replaced.insert(at, out);
            }
            _ => {}
        }
    }
    if replaced.is_empty() {
        return;
    }
    let first_function = list.iter().find(|(_, _, op)| *op == OP_FUNCTION).map_or(words.len(), |(at, _, _)| *at);
    let mut out = Vec::with_capacity(words.len() + declared.len() + 16 * replaced.len());
    out.extend_from_slice(&words[..5]);
    for &(at, count, _) in &list {
        if at == first_function {
            out.extend_from_slice(&declared);
        }
        match replaced.get(&at) {
            Some(r) => out.extend_from_slice(r),
            None => out.extend_from_slice(&words[at..at + count]),
        }
        if let Some(v) = variables.get(&at) {
            out.extend_from_slice(v);
        }
    }
    out[3] = bound;
    *words = out;
}
