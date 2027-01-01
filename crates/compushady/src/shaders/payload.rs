//! A fault of NVIDIA's Vulkan driver in any hit shaders, and the SPIR-V that avoids it.
//!
//! Seen on an RTX PRO 4000 Blackwell, driver 595.112.07. A ray is traced into a hit object, the
//! thread is reordered, then the hit's shader runs. An any hit shader changed a payload member
//! and ignored the hit; where it lets a hit through it stores in the same member the value it
//! has just loaded from it. That store changes nothing, but with it the member has its value from
//! before the trace again once the shader of the hit has run. Without it, without the reordering,
//! or with `OpTraceRayKHR`, the payload is right. Both reordering extensions do it, and the
//! validation layers have nothing to say.
//!
//! DXC writes such stores in every any hit shader: `inout` copies the payload in, and out again
//! at each way out, whole. [`without_unchanged_stores`] leaves out what was not changed.

use super::reorder::instructions;
use std::collections::HashMap;

const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_ENTRY_POINT: u32 = 15;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_MATRIX: u32 = 24;
const OP_TYPE_ARRAY: u32 = 28;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_FUNCTION_END: u32 = 56;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_IN_BOUNDS_ACCESS_CHAIN: u32 = 66;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_COMPOSITE_INSERT: u32 = 82;
const OP_LABEL: u32 = 248;
const ANY_HIT: u32 = 5315;
const INCOMING_RAY_PAYLOAD: u32 = 5342;

/// A part of a payload: its variable, and the indices from it.
type Place = (u32, Vec<u32>);

/// Whether a library traces rays into hit objects (either extension).
pub(crate) fn traces_hit_objects(words: &[u32]) -> bool {
    // OpHitObjectTraceRayEXT, its motion form, OpHitObjectTraceRayNV, its motion form.
    instructions(words).flatten().any(|i| matches!(i[0] & 0xffff, 5316 | 5317 | 5260 | 5256))
}

#[derive(Default)]
struct Module {
    structs: HashMap<u32, Vec<u32>>,
    /// Vectors, matrices and arrays: the type of an element, and how many (arrays: the constant).
    elements: HashMap<u32, (u32, u32, bool)>,
    /// Pointers to (parts of) payloads, by the type pointed to.
    pointers: HashMap<u32, u32>,
    /// Payload variables and the type of what they hold.
    payloads: HashMap<u32, u32>,
    uint: Option<u32>,
    int_types: Vec<u32>,
    constants: HashMap<u32, u32>,
    /// Types and constants to add, before the first function.
    added: Vec<u32>,
    bound: u32,
}

impl Module {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    /// The type of what is at `path` in a `ty`.
    fn type_at(&self, mut ty: u32, path: &[u32]) -> Option<u32> {
        for &index in path {
            ty = match self.structs.get(&ty) {
                Some(members) => *members.get(index as usize)?,
                None => self.elements.get(&ty)?.0,
            };
        }
        Some(ty)
    }

    /// How many parts an `OpCompositeConstruct` of this struct or array has, one for each member.
    fn parts(&self, ty: u32) -> Option<u32> {
        match (self.structs.get(&ty), self.elements.get(&ty)) {
            (Some(members), _) => Some(members.len() as u32),
            (_, Some(&(_, count, true))) => self.constants.get(&count).copied(),
            _ => None,
        }
    }

    fn pointer(&mut self, ty: u32) -> u32 {
        if let Some(&p) = self.pointers.get(&ty) {
            return p;
        }
        let p = self.id();
        self.added.extend([(4 << 16) | OP_TYPE_POINTER, p, INCOMING_RAY_PAYLOAD, ty]);
        self.pointers.insert(ty, p);
        p
    }

    fn constant(&mut self, value: u32) -> u32 {
        // The smallest id: HashMap's order would make another module each time.
        if let Some(c) = self.constants.iter().filter(|c| *c.1 == value).map(|c| *c.0).min() {
            return c;
        }
        let uint = self.uint.unwrap_or_else(|| {
            let uint = self.id();
            self.added.extend([(4 << 16) | OP_TYPE_INT, uint, 32, 0]);
            self.uint = Some(uint);
            uint
        });
        let c = self.id();
        self.added.extend([(4 << 16) | OP_CONSTANT, uint, c, value]);
        self.constants.insert(c, value);
        c
    }
}

/// A function's pointers into payloads, and what its values are made of.
#[derive(Default)]
struct Function<'a> {
    pointers: HashMap<u32, Place>,
    values: HashMap<u32, &'a [u32]>,
}

impl Function<'_> {
    /// The part of a payload `value` was loaded from.
    fn loaded_from(&self, value: u32) -> Option<Place> {
        let i = self.values.get(&value)?;
        match i[0] & 0xffff {
            OP_LOAD => self.pointers.get(&i[3]).cloned(),
            OP_COMPOSITE_EXTRACT => self.loaded_from(i[3]).map(|(variable, mut path)| {
                path.extend_from_slice(&i[4..]);
                (variable, path)
            }),
            _ => None,
        }
    }

    /// The parts of `value` that storing it at `place` changes.
    fn changed(&self, module: &Module, place: &Place, value: u32, out: &mut Vec<(Place, u32)>) {
        if self.loaded_from(value).as_ref() == Some(place) {
            return;
        }
        let ty = module.payloads.get(&place.0).and_then(|t| module.type_at(*t, &place.1));
        let inside = |more: &[u32]| (place.0, [&place.1, more].concat());
        match self.values.get(&value) {
            Some(i) if i[0] & 0xffff == OP_COMPOSITE_CONSTRUCT && ty.and_then(|t| module.parts(t)) == Some(i.len() as u32 - 3) => {
                for (k, part) in i[3..].iter().enumerate() {
                    self.changed(module, &inside(&[k as u32]), *part, out);
                }
            }
            Some(i) if i[0] & 0xffff == OP_COMPOSITE_INSERT && ty.is_some_and(|t| module.type_at(t, &i[5..]).is_some()) => {
                self.changed(module, place, i[4], out);
                // After the rest, and even if it was loaded from there: the rest may be from elsewhere.
                out.push((inside(&i[5..]), i[3]));
            }
            _ => out.push((place.clone(), value)),
        }
    }
}

/// `words` with any hit shaders that store in their payload only what they changed, or None when
/// they already do (or do it in a way this does not follow: then they are left alone).
pub(crate) fn without_unchanged_stores(words: &[u32]) -> Option<Vec<u32>> {
    if words.len() < 5 {
        return None;
    }
    let all: Vec<&[u32]> = instructions(words).collect::<Option<_>>()?;
    let mut module = Module { bound: words[3], ..Default::default() };
    let mut any_hit = Vec::new();
    let mut debug_info = Vec::new();
    for i in &all {
        match (i[0] & 0xffff, i.len()) {
            (OP_EXT_INST_IMPORT, 3..) if i[2] == u32::from_le_bytes(*b"NonS") => debug_info.push(i[1]),
            (OP_ENTRY_POINT, 4..) if i[1] == ANY_HIT => any_hit.push(i[2]),
            (OP_TYPE_INT, 4) if i[2] == 32 => {
                module.int_types.push(i[1]);
                if i[3] == 0 {
                    module.uint = Some(i[1]);
                }
            }
            (OP_TYPE_STRUCT, 2..) => drop(module.structs.insert(i[1], i[2..].to_vec())),
            (op @ (OP_TYPE_VECTOR | OP_TYPE_MATRIX | OP_TYPE_ARRAY), 4) => drop(module.elements.insert(i[1], (i[2], i[3], op == OP_TYPE_ARRAY))),
            (OP_TYPE_POINTER, 4) if i[2] == INCOMING_RAY_PAYLOAD => drop(module.pointers.insert(i[3], i[1])),
            (OP_CONSTANT, 4) if module.int_types.contains(&i[1]) => drop(module.constants.insert(i[2], i[3])),
            (OP_VARIABLE, 4..) if i[3] == INCOMING_RAY_PAYLOAD => {
                let ty = module.pointers.iter().find(|p| *p.1 == i[1]).map(|p| *p.0)?;
                module.payloads.insert(i[2], ty);
            }
            (OP_FUNCTION, _) => break,
            _ => {}
        }
    }
    // What replaces the stores, by instruction.
    let mut replaced: HashMap<usize, Vec<u32>> = HashMap::new();
    let mut start = 0;
    while let Some(f) = (start..all.len()).find(|&k| all[k][0] & 0xffff == OP_FUNCTION) {
        let end = (f..all.len()).find(|&k| all[k][0] & 0xffff == OP_FUNCTION_END)?;
        start = end;
        if any_hit.contains(&all[f][2]) {
            replace_stores(&mut module, &all, f..end, &debug_info, &mut replaced);
        }
    }
    if replaced.is_empty() {
        return None;
    }
    let mut out = words[..5].to_vec();
    out[3] = module.bound;
    let mut added = Some(&module.added);
    for (k, i) in all.iter().enumerate() {
        if i[0] & 0xffff == OP_FUNCTION {
            out.extend(added.take().into_iter().flatten());
        }
        match replaced.get(&k) {
            Some(stores) => out.extend_from_slice(stores),
            None => out.extend_from_slice(i),
        }
    }
    Some(out)
}

fn replace_stores(module: &mut Module, all: &[&[u32]], range: std::ops::Range<usize>, debug_info: &[u32], replaced: &mut HashMap<usize, Vec<u32>>) {
    let mut function = Function { pointers: module.payloads.keys().map(|v| (*v, (*v, Vec::new()))).collect(), ..Default::default() };
    // The stores in payloads, by block.
    let mut blocks: Vec<Vec<usize>> = vec![Vec::new()];
    for k in range {
        let i = all[k];
        match (i[0] & 0xffff, i.len()) {
            (OP_LABEL, _) => blocks.push(Vec::new()),
            (OP_ACCESS_CHAIN | OP_IN_BOUNDS_ACCESS_CHAIN, 4..) => {
                let Some((variable, path)) = function.pointers.get(&i[3]) else { continue };
                // Only constant indices.
                let Some(more) = i[4..].iter().map(|c| module.constants.get(c).copied()).collect::<Option<Vec<u32>>>() else { return };
                let place = (*variable, [&path[..], &more].concat());
                function.pointers.insert(i[2], place);
            }
            (OP_LOAD | OP_COMPOSITE_CONSTRUCT | OP_COMPOSITE_EXTRACT | OP_COMPOSITE_INSERT, 4..) => drop(function.values.insert(i[2], i)),
            (OP_STORE, 3..) if function.pointers.contains_key(&i[1]) => blocks.last_mut().unwrap().push(k),
            (OP_EXT_INST, 5..) if debug_info.contains(&i[3]) => {}
            // No pointers here, but literals that may look like one: OpLine, OpVectorShuffle,
            // the merges, OpSwitch.
            (8 | 79 | 246 | 247 | 251, _) => {}
            // Written by something else (a function, an atomic...).
            _ if i[1..].iter().any(|w| function.pointers.contains_key(w)) => return,
            _ => {}
        }
        // A block that does not leave the shader (OpReturn, OpIgnoreIntersectionKHR,
        // OpTerminateRayKHR) may come before another's stores: none of them is followed.
        if matches!(i[0] & 0xffff, 249..=252 | 254 | 255) && !blocks.last().unwrap().is_empty() {
            return;
        }
    }
    for stores in blocks {
        let mut written: Vec<Place> = Vec::new();
        for k in stores {
            let (pointer, value) = (all[k][1], all[k][2]);
            let place = function.pointers[&pointer].clone();
            // Loaded before something else was stored there: not what is there now. And nothing
            // is known of volatile stores.
            let known = all[k].len() == 3 && !written.iter().any(|w| w.0 == place.0 && w.1.iter().zip(&place.1).all(|(a, b)| a == b));
            written.push(place.clone());
            if !known {
                continue;
            }
            let mut changed = Vec::new();
            function.changed(module, &place, value, &mut changed);
            if changed == [(place, value)] {
                continue;
            }
            let mut out = Vec::new();
            for ((variable, path), value) in changed {
                let Some(ty) = module.type_at(module.payloads[&variable], &path) else { return };
                let mut pointer = variable;
                if !path.is_empty() {
                    let indices: Vec<u32> = path.iter().map(|k| module.constant(*k)).collect();
                    let ty = module.pointer(ty);
                    pointer = module.id();
                    out.extend([((4 + indices.len() as u32) << 16) | OP_ACCESS_CHAIN, ty, pointer, variable]);
                    out.extend(indices);
                }
                out.extend([(3 << 16) | OP_STORE, pointer, value]);
            }
            replaced.insert(k, out);
        }
    }
}

#[cfg(all(test, feature = "dxc"))]
mod tests {
    use super::*;
    use crate::shaders::dxc::{self, DxcOutput};
    use crate::shaders::{CompileOptions, Optimization};

    fn words(any_hit: &str, options: &CompileOptions) -> Vec<u32> {
        let source = format!(
            r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
struct Inner {{ uint n[3]; float2 uv; }};
struct Payload {{ float3 color; float t; Inner inner; uint holes; }};
[shader("raygeneration")]
void raygen()
{{
    RayDesc ray = {{ float3(DispatchRaysIndex().x, 10, 0), 0, float3(0, -1, 0), 100 }};
    Payload p = (Payload)0;
    dx::HitObject hit = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, p);
    dx::MaybeReorderThread(hit);
    dx::HitObject::Invoke(hit, p);
    result[DispatchRaysIndex().x] = float4(p.color, p.t + p.holes + p.inner.n[1] + p.inner.uv.y);
}}
[shader("miss")] void miss(inout Payload p) {{ p.t = -1; }}
[shader("closesthit")] void closest(inout Payload p, BuiltInTriangleIntersectionAttributes a) {{ p.t = a.barycentrics.x; }}
[shader("anyhit")] void any(inout Payload p, BuiltInTriangleIntersectionAttributes a) {{ float2 b = a.barycentrics; {any_hit} }}
"#
        );
        let code = dxc::compile_with_options(&source, "", "lib_6_5", DxcOutput::Spirv, &[], options).unwrap();
        code.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    /// The stores of the any hit shader in its payload: how many at each way out.
    fn stores(words: &[u32]) -> Vec<usize> {
        let all: Vec<&[u32]> = instructions(words).map(|i| i.expect("well formed")).collect();
        let op = |i: &[u32]| i[0] & 0xffff;
        let entry = all.iter().find(|i| op(i) == OP_ENTRY_POINT && i[1] == ANY_HIT).unwrap()[2];
        let start = all.iter().position(|i| op(i) == OP_FUNCTION && i[2] == entry).unwrap();
        let mut pointers: Vec<u32> = all.iter().filter(|i| op(i) == OP_VARIABLE && i[3] == INCOMING_RAY_PAYLOAD).map(|i| i[2]).collect();
        let (mut out, mut block) = (Vec::new(), 0);
        for i in all[start..].iter().take_while(|i| op(i) != OP_FUNCTION_END) {
            match op(i) {
                OP_LABEL => block = 0,
                OP_ACCESS_CHAIN if pointers.contains(&i[3]) => pointers.push(i[2]),
                OP_STORE if pointers.contains(&i[1]) => block += 1,
                253 | 4448 | 4449 => out.push(block),
                _ => {}
            }
        }
        out
    }

    /// Written for spirv-val by hand, as `hit_object`'s: `COMPUSHADY_TEST_SPIRV_DIR`.
    fn keep(name: &str, words: &[u32]) {
        if let Some(dir) = std::env::var_os("COMPUSHADY_TEST_SPIRV_DIR") {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(format!("payload-{name}.spv")), bytes).unwrap();
        }
    }

    #[test]
    fn any_hit_shaders_store_only_what_they_change() {
        if !dxc::available() {
            return;
        }
        // The stores left where the hit is ignored, and where it is let through.
        for (name, any_hit, ignored, kept) in [
            ("one", "if (b.x > 0.5) { p.holes++; IgnoreHit(); }", 1, 0),
            ("none", "if (b.x > 0.5) IgnoreHit();", 0, 0),
            ("nested", "if (b.x > 0.5) { p.inner.n[1]++; p.inner.uv.y = 1; p.holes++; IgnoreHit(); }", 3, 0),
            ("kept", "if (b.x > 0.5) { p.holes++; IgnoreHit(); } p.t = b.y;", 1, 1),
            ("swapped", "if (b.x > 0.5) { uint n = p.inner.n[0]; p.inner.n[0] = p.inner.n[2]; p.inner.n[2] = n; IgnoreHit(); }", 2, 0),
        ] {
            let code = words(any_hit, &CompileOptions::default());
            assert!(traces_hit_objects(&code));
            assert_eq!(stores(&code), [1, 1], "{name}: DXC stores the whole payload at both ways out");
            let patched = without_unchanged_stores(&code).unwrap();
            keep(name, &patched);
            let mut got = stores(&patched);
            got.sort();
            let mut want = [ignored, kept];
            want.sort();
            assert_eq!(got, want, "{name}");
            assert!(without_unchanged_stores(&patched).is_none(), "{name}: nothing left to do");
            assert_eq!(without_unchanged_stores(&code).unwrap(), patched, "{name}: the same module each time");
        }
    }

    #[test]
    fn debug_info_and_unoptimized_code_stay_well_formed() {
        if !dxc::available() {
            return;
        }
        let any_hit = "if (b.x > 0.5) { p.holes++; IgnoreHit(); }";
        let code = words(any_hit, &CompileOptions::default().debug_info());
        let patched = without_unchanged_stores(&code).expect("debug info is no reason to leave it");
        keep("debug", &patched);
        let code = words(any_hit, &CompileOptions { optimization: Optimization::O0, ..Default::default() });
        if let Some(patched) = without_unchanged_stores(&code) {
            assert!(instructions(&patched).all(|i| i.is_some()));
            keep("o0", &patched);
        }
    }

    #[test]
    fn other_shaders_are_left_alone() {
        if !dxc::available() {
            return;
        }
        // No any hit shader.
        let source = "struct P { float x, y; };\n[shader(\"miss\")] void miss(inout P p) { p.x = 1; }";
        let code = dxc::compile(source, "", "lib_6_5", DxcOutput::Spirv, &[]).unwrap();
        let code: Vec<u32> = code.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert!(!traces_hit_objects(&code) && without_unchanged_stores(&code).is_none());
        assert!(without_unchanged_stores(&[0; 3]).is_none());
    }
}
