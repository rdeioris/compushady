//! Tightly packed vectors in storage buffers on WebGPU (the webgpu and wgpu backends).
//!
//! HLSL structured buffers are packed with 4-byte alignment (`struct { float3 a; float3 b; }`
//! is 24 bytes, `b` at offset 12), WGSL storage layout aligns `vec3` (and `vec4`) to 16 bytes and
//! `vec2` to 8, so naga rejects such modules. Before naga sees the SPIR-V, every such member
//! becomes an array of scalars (same bytes, 4-byte alignment) and every load or store of the
//! member converts between the array and the vector the shader uses.

use std::collections::{HashMap, HashSet};

const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;

const DEC_BLOCK: u32 = 2;
const DEC_BUFFER_BLOCK: u32 = 3;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_OFFSET: u32 = 35;
const STORAGE_UNIFORM: u32 = 2;
const STORAGE_STORAGE_BUFFER: u32 = 12;

fn push(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// The repacked module, or `code` itself when it has no misaligned storage vectors.
pub(crate) fn rewrite(code: &[u8]) -> Vec<u8> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return code.to_vec();
    }
    let mut instructions = Vec::new();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if len == 0 || offset + len > words.len() {
            return code.to_vec();
        }
        instructions.push((op, &words[offset..offset + len]));
        offset += len;
    }

    let mut scalars = HashMap::new(); // id -> byte size
    let mut ints32 = Vec::new();
    let mut vectors = HashMap::new(); // id -> (component, count)
    let mut structs: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut arrays = HashMap::new(); // array or runtime array -> element
    let mut pointers = HashMap::new(); // id -> (storage class, pointee)
    let mut constants = HashMap::new();
    let mut offsets = HashMap::new(); // (struct, member) -> offset
    let mut buffer_blocks = HashSet::new();
    let mut blocks = HashSet::new();
    for (op, w) in &instructions {
        match *op {
            OP_TYPE_INT => {
                scalars.insert(w[1], w[2] / 8);
                if w[2] == 32 {
                    ints32.push(w[1]);
                }
            }
            OP_TYPE_FLOAT => {
                scalars.insert(w[1], w[2] / 8);
            }
            OP_TYPE_VECTOR => {
                vectors.insert(w[1], (w[2], w[3]));
            }
            OP_TYPE_STRUCT => {
                structs.insert(w[1], w[2..].to_vec());
            }
            OP_TYPE_ARRAY | OP_TYPE_RUNTIME_ARRAY => {
                arrays.insert(w[1], w[2]);
            }
            OP_TYPE_POINTER => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_CONSTANT if w.len() == 4 => {
                constants.insert(w[2], w[3]);
            }
            OP_MEMBER_DECORATE if w[3] == DEC_OFFSET => {
                offsets.insert((w[1], w[2]), w[4]);
            }
            OP_DECORATE if w[2] == DEC_BUFFER_BLOCK => {
                buffer_blocks.insert(w[1]);
            }
            OP_DECORATE if w[2] == DEC_BLOCK => {
                blocks.insert(w[1]);
            }
            _ => {}
        }
    }

    // the structs laid out in storage buffers
    let mut pending: Vec<u32> = pointers
        .values()
        .filter(|(class, pointee)| *class == STORAGE_STORAGE_BUFFER && blocks.contains(pointee) || *class == STORAGE_UNIFORM && buffer_blocks.contains(pointee))
        .map(|(_, pointee)| *pointee)
        .collect();
    let mut storage = HashSet::new();
    while let Some(ty) = pending.pop() {
        if let Some(element) = arrays.get(&ty) {
            pending.push(*element);
        } else if let Some(members) = structs.get(&ty) {
            if storage.insert(ty) {
                pending.extend(members);
            }
        }
    }
    // (struct, member) -> vector type
    let mut packed = HashMap::new();
    for ty in &storage {
        for (member, member_ty) in structs[ty].iter().enumerate() {
            let Some((component, count)) = vectors.get(member_ty) else { continue };
            let Some(size) = scalars.get(component) else { continue };
            let align = size * if *count == 2 { 2 } else { 4 };
            let at = offsets.get(&(*ty, member as u32)).copied().unwrap_or(0);
            if *count == 3 || at % align != 0 {
                packed.insert((*ty, member as u32), *member_ty);
            }
        }
    }
    if packed.is_empty() {
        return code.to_vec();
    }

    let mut bound = words[3];
    let mut id = || {
        bound += 1;
        bound - 1
    };
    // array type of each packed vector type, and pointers to it
    let mut declarations = Vec::new();
    let mut decorations = Vec::new();
    let first_struct = instructions
        .iter()
        .position(|(op, w)| *op == OP_TYPE_STRUCT && (0..w.len() - 2).any(|m| packed.contains_key(&(w[1], m as u32))))
        .unwrap_or(0);
    // an int declared before that struct (where the array types go)
    let declared_before: HashSet<u32> = instructions[..first_struct].iter().filter(|(op, _)| *op == OP_TYPE_INT).map(|(_, w)| w[1]).collect();
    let length_type = ints32.iter().copied().find(|t| declared_before.contains(t));
    let length_type = length_type.unwrap_or_else(|| {
        let ty = id();
        push(&mut declarations, OP_TYPE_INT, &[ty, 32, 0]);
        ty
    });
    let mut array_of = HashMap::new();
    let mut vector_types: Vec<u32> = packed.values().copied().collect();
    vector_types.sort_unstable();
    vector_types.dedup();
    for vector in &vector_types {
        let (component, count) = vectors[vector];
        let (length, array) = (id(), id());
        push(&mut declarations, OP_CONSTANT, &[length_type, length, count]);
        push(&mut declarations, OP_TYPE_ARRAY, &[array, component, length]);
        push(&mut decorations, OP_DECORATE, &[array, DEC_ARRAY_STRIDE, scalars[&component]]);
        array_of.insert(*vector, array);
    }
    let mut array_pointer = HashMap::new();
    for class in [STORAGE_UNIFORM, STORAGE_STORAGE_BUFFER] {
        for vector in &vector_types {
            let pointer = id();
            push(&mut declarations, OP_TYPE_POINTER, &[pointer, class, array_of[vector]]);
            array_pointer.insert((class, *vector), pointer);
        }
    }

    // pointers and loaded structs that need converting
    let mut pointer_type_of = HashMap::new(); // pointer id -> original pointer type
    let mut packed_pointer = HashMap::new(); // pointer id -> vector type
    let mut loaded_struct = HashMap::new(); // value id -> struct type
    let mut out = words[..5].to_vec();
    let first_type = instructions.iter().position(|(op, _)| (19..=39).contains(op)).unwrap_or(first_struct);
    for (i, (op, w)) in instructions.iter().enumerate() {
        if i == first_type {
            out.extend_from_slice(&decorations);
        }
        if i == first_struct {
            // the array types go right before the first struct using one; their pointers too
            out.extend_from_slice(&declarations);
        }
        match *op {
            OP_TYPE_STRUCT if storage.contains(&w[1]) => {
                let mut members = vec![w[1]];
                for (member, ty) in w[2..].iter().enumerate() {
                    members.push(if packed.contains_key(&(w[1], member as u32)) { array_of[ty] } else { *ty });
                }
                push(&mut out, OP_TYPE_STRUCT, &members);
            }
            OP_VARIABLE => {
                pointer_type_of.insert(w[2], w[1]);
                out.extend_from_slice(w);
            }
            OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN => {
                pointer_type_of.insert(w[2], w[1]);
                // walk the chain on the original types
                let mut last_member = None;
                let walk = pointer_type_of.get(&w[3]).and_then(|p| pointers.get(p)).map(|(class, pointee)| (*class, *pointee));
                let mut result_type = w[1];
                if let Some((class, mut ty)) = walk {
                    for index in &w[4..] {
                        last_member = None;
                        if let Some(members) = structs.get(&ty) {
                            let Some(member) = constants.get(index) else { break };
                            last_member = Some((ty, *member));
                            ty = members[*member as usize];
                        } else if let Some(element) = arrays.get(&ty) {
                            ty = *element;
                        } else {
                            break;
                        }
                    }
                    if let Some(vector) = last_member.and_then(|m| packed.get(&m)) {
                        if let Some(pointer) = array_pointer.get(&(class, *vector)) {
                            result_type = *pointer;
                            packed_pointer.insert(w[2], *vector);
                        }
                    }
                }
                let mut words = w[1..].to_vec();
                words[0] = result_type;
                push(&mut out, *op, &words);
            }
            OP_LOAD if packed_pointer.contains_key(&w[3]) => {
                let vector = packed_pointer[&w[3]];
                let (component, count) = vectors[&vector];
                let array = id();
                let mut words = w[1..].to_vec();
                words[0] = array_of[&vector];
                words[1] = array;
                push(&mut out, OP_LOAD, &words);
                let mut parts = vec![vector, w[2]];
                for c in 0..count {
                    let part = id();
                    push(&mut out, OP_COMPOSITE_EXTRACT, &[component, part, array, c]);
                    parts.push(part);
                }
                push(&mut out, OP_COMPOSITE_CONSTRUCT, &parts);
            }
            OP_STORE if packed_pointer.contains_key(&w[1]) => {
                let vector = packed_pointer[&w[1]];
                let (component, count) = vectors[&vector];
                let array = id();
                let mut parts = vec![array_of[&vector], array];
                for c in 0..count {
                    let part = id();
                    push(&mut out, OP_COMPOSITE_EXTRACT, &[component, part, w[2], c]);
                    parts.push(part);
                }
                push(&mut out, OP_COMPOSITE_CONSTRUCT, &parts);
                let mut words = w[1..].to_vec();
                words[1] = array;
                push(&mut out, OP_STORE, &words);
            }
            OP_LOAD => {
                if storage.contains(&w[1]) {
                    loaded_struct.insert(w[2], w[1]);
                }
                out.extend_from_slice(w);
            }
            OP_COMPOSITE_EXTRACT if w.len() == 5 && loaded_struct.get(&w[3]).is_some_and(|s| packed.contains_key(&(*s, w[4]))) => {
                let vector = packed[&(loaded_struct[&w[3]], w[4])];
                let (component, count) = vectors[&vector];
                let array = id();
                push(&mut out, OP_COMPOSITE_EXTRACT, &[array_of[&vector], array, w[3], w[4]]);
                let mut parts = vec![vector, w[2]];
                for c in 0..count {
                    let part = id();
                    push(&mut out, OP_COMPOSITE_EXTRACT, &[component, part, array, c]);
                    parts.push(part);
                }
                push(&mut out, OP_COMPOSITE_CONSTRUCT, &parts);
            }
            _ => out.extend_from_slice(w),
        }
    }
    out[3] = bound;
    out.iter().flat_map(|w| w.to_le_bytes()).collect()
}
