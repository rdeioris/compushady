//! Shader Execution Reordering's hit objects, `dx::HitObject` (HLSL Shader Model 6.9), in every
//! ray tracing library: `dx::HitObject::TraceRay`, `dx::MaybeReorderThread(hit)` and `(hit,
//! hint, bits)`, `dx::HitObject::Invoke`, and the queries of [`CAPTURED`] and [`prelude`].
//!
//! D3D12 with a `lib_6_9` (or later) target gets DXC's own type. Elsewhere DXC has none, so the
//! library is compiled with a prelude declaring a struct of compushady's under that name. It
//! keeps the ray, and:
//!
//! - **SPIR-V** carries two paths, chosen by a constant. The native one uses
//!   SPV_EXT_shader_invocation_reorder: its hit object cannot be copied, so there is one per
//!   module, and the struct remembers whether the object still holds its hit (`serial`).
//!   Invoking a hit that a later trace replaced traces its ray again, into a copy of the payload,
//!   then runs its shader on the payload. DXC has no way to pass a payload to an instruction it
//!   does not know, so the prelude calls `TraceRay` after a marker and [`finish_spirv`] turns the pair
//!   into `OpHitObjectTraceRayEXT` or `OpHitObjectExecuteShaderEXT`. The Vulkan backend keeps
//!   the module, translates it for NV-only devices or sets the constant to false and removes the
//!   instructions (`reorder::patch`).
//! - **The other path, and DXIL below 6.9** (the fallback): `Invoke` does the whole `TraceRay`,
//!   and a library with queries first finds the hit with a ray query. That one cannot run any
//!   hit or intersection shaders, so pipelines that have both are refused ([`needs_plain_hits`]).
//! - **Metal**: `rt_emulation` has its own, which needs none of this.

use super::reorder::{self, HIT_OBJECT_TYPE_EXT};
use crate::{Error, Result, ShaderBinaryType, ShaderBlob};

/// The SpecId DXC gives the constant that chooses the path; [`finish_spirv`] removes it, so it never
/// meets the application's own.
const NATIVE_SPEC_ID: u32 = 0x4350_4853;
/// Marks the next `OpTraceRayKHR` as `OpHitObjectTraceRayEXT` (`OpHitObjectRecordEmptyEXT`).
const MARK_TRACE: u32 = 5318;
/// Marks it as `OpHitObjectExecuteShaderEXT` (`OpHitObjectSetShaderBindingTableRecordIndexEXT`).
const MARK_EXECUTE: u32 = 5309;
const OP_HIT_OBJECT_TRACE_RAY_EXT: u32 = 5316;
const OP_HIT_OBJECT_EXECUTE_SHADER_EXT: u32 = 5319;
const OP_TRACE_RAY: u32 = 4445;
const OP_FUNCTION_END: u32 = 56;
const OP_DECORATE: u32 = 71;
const DECORATION_SPEC_ID: u32 = 1;

/// A function DXIL libraries export when they find hits with a ray query ([`needs_plain_hits`]).
const QUERIES_EXPORT: &str = "compushady_hit_object_queries";

/// A query of what was hit: its value is taken when the ray is traced, if the library names it.
struct Captured {
    /// `dx::HitObject`'s method.
    name: &'static str,
    ty: &'static str,
    /// The SPV_EXT_shader_invocation_reorder instruction.
    opcode: u32,
    /// The same from the ray query `q`.
    query: &'static str,
    /// Its value for a miss, as in Shader Model 6.9.
    miss: &'static str,
}

const CAPTURED: [Captured; 6] = [
    Captured { name: "GetInstanceIndex", ty: "uint", opcode: 5325, query: "q.CommittedInstanceIndex()", miss: "0" },
    Captured { name: "GetInstanceID", ty: "uint", opcode: 5326, query: "q.CommittedInstanceID()", miss: "0" },
    Captured { name: "GetGeometryIndex", ty: "uint", opcode: 5324, query: "q.CommittedGeometryIndex()", miss: "0" },
    Captured { name: "GetPrimitiveIndex", ty: "uint", opcode: 5323, query: "q.CommittedPrimitiveIndex()", miss: "0" },
    Captured { name: "GetHitKind", ty: "uint", opcode: 5322, query: "(q.CommittedTriangleFrontFace() ? HIT_KIND_TRIANGLE_FRONT_FACE : HIT_KIND_TRIANGLE_BACK_FACE)", miss: "0" },
    Captured { name: "GetRayTCurrent", ty: "float", opcode: 5333, query: "q.CommittedRayT()", miss: "r.TMax" },
];

/// `COMPUSHADY_NO_HIT_OBJECTS=1` (tests): devices with hit objects run libraries without them.
pub(crate) fn turned_off() -> bool {
    std::env::var("COMPUSHADY_NO_HIT_OBJECTS").is_ok_and(|v| v == "1")
}

/// HLSL text using `dx::HitObject` (not a `HitObject` of its own).
pub(crate) fn uses_hit_objects(text: &str) -> bool {
    text.match_indices("HitObject").any(|(at, _)| {
        text[..at].trim_end().strip_suffix("::").is_some_and(|before| {
            let before = before.trim_end();
            before.strip_suffix("dx").is_some_and(|b| !b.ends_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
        })
    }) || (text.contains("using namespace dx") && text.contains("HitObject"))
}

/// HLSL text calling the method `name`.
fn calls(text: &str, name: &str) -> bool {
    text.match_indices(name).any(|(at, _)| text[..at].trim_end().ends_with('.') && !text[at + name.len()..].starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
}

/// The prelude of a ray tracing library using `dx::HitObject` that DXC cannot compile by itself,
/// and the profile to compile it for. `texts`: the library preprocessed, or as far as it is known.
pub(crate) fn prelude(target: &str, spirv: bool, texts: &[&str]) -> (String, String) {
    let captured: Vec<&Captured> = CAPTURED.iter().filter(|c| texts.iter().any(|t| calls(t, c.name))).collect();
    let queries = !captured.is_empty() || texts.iter().any(|t| calls(t, "IsHit") || calls(t, "IsMiss"));
    let ray = "RaytracingAccelerationStructure s, uint f, uint m, uint o, uint g, uint i, RayDesc r, inout P p";
    let mut t = String::new();
    if spirv {
        let first = "[[vk::ext_extension(\"SPV_EXT_shader_invocation_reorder\")]] [[vk::ext_capability(5388)]]";
        t += &format!(
            "namespace dx {{\n\
             typedef vk::SpirvOpaqueType<{HIT_OBJECT_TYPE_EXT}> compushady_Hit;\n\
             [[vk::ext_storage_class(6)]] static compushady_Hit compushady_hit;\n\
             [[vk::constant_id({NATIVE_SPEC_ID})]] const bool compushady_native = true;\n\
             static uint compushady_serial = 0;\n\
             static uint compushady_current = 0;\n\
             {first} [[vk::ext_instruction({MARK_TRACE})]] void compushady_mark_trace([[vk::ext_reference]] compushady_Hit h);\n\
             {first} [[vk::ext_instruction({MARK_EXECUTE})]] void compushady_mark_execute([[vk::ext_reference]] compushady_Hit h, uint record);\n\
             {first} [[vk::ext_instruction(5314)]] void compushady_reorder(uint hint, uint bits);\n\
             {first} [[vk::ext_instruction(5315)]] void compushady_reorder([[vk::ext_reference]] compushady_Hit h);\n\
             {first} [[vk::ext_instruction(5315)]] void compushady_reorder([[vk::ext_reference]] compushady_Hit h, uint hint, uint bits);\n\
             {first} [[vk::ext_instruction(5351)]] bool compushady_is_hit([[vk::ext_reference]] compushady_Hit h);\n"
        );
        for c in &captured {
            t += &format!("{first} [[vk::ext_instruction({})]] {} compushady_{}([[vk::ext_reference]] compushady_Hit h);\n", c.opcode, c.ty, c.name);
        }
        t += "}\n";
        for what in ["trace", "execute"] {
            let record = if what == "execute" { ", 0" } else { "" };
            t += &format!("template<typename P> void compushady_hit_{what}({ray}) {{ dx::compushady_mark_{what}(dx::compushady_hit{record}); TraceRay(s, f, m, o, g, i, r, p); }}\n");
        }
    } else if queries {
        t += &format!("export void {QUERIES_EXPORT}() {{}}\n");
    }
    t += &format!("template<typename P> void compushady_plain_trace({ray}) {{ TraceRay(s, f, m, o, g, i, r, p); }}\n");

    t += "namespace dx {\nstruct compushady_HitObject\n{\n\
          RaytracingAccelerationStructure scene; RayDesc ray; uint flags, mask, offset, stride, miss, serial;\n";
    if queries {
        t += "bool hit;\n";
    }
    for c in &captured {
        t += &format!("{} captured_{};\n", c.ty, c.name);
    }
    t += &format!(
        "template<typename P> static compushady_HitObject TraceRay({ray})\n{{\n\
         compushady_HitObject h;\n\
         h.scene = s; h.ray = r; h.flags = f; h.mask = m; h.offset = o; h.stride = g; h.miss = i; h.serial = 0;\n"
    );
    if queries {
        t += "h.hit = false;\n";
    }
    for c in &captured {
        t += &format!("h.captured_{} = {};\n", c.name, c.miss);
    }
    if spirv {
        t += "h.serial = ++compushady_serial;\ncompushady_current = h.serial;\nif (compushady_native)\n{\ncompushady_hit_trace(s, f, m, o, g, i, r, p);\n";
        if queries {
            t += "h.hit = compushady_is_hit(compushady_hit);\n";
        }
        if !captured.is_empty() {
            t += "if (h.hit)\n{\n";
            for c in &captured {
                t += &format!("h.captured_{0} = compushady_{0}(compushady_hit);\n", c.name);
            }
            t += "}\n";
        }
        t += "}\n";
    }
    if queries {
        // DXC cannot keep an acceleration structure in a struct through two returns: one, below.
        if spirv {
            t += "if (!compushady_native)\n";
        }
        t += "{\n";
        // No hit group has an any hit shader (needs_plain_hits), so every triangle met is a hit,
        // and no intersection shader, so no box is.
        t += "RayQuery<RAY_FLAG_NONE> q;\n\
              q.TraceRayInline(s, f & ~RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, m, r);\n\
              while (q.Proceed()) { if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) q.CommitNonOpaqueTriangleHit(); }\n\
              h.hit = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT;\n";
        if !captured.is_empty() {
            t += "if (h.hit)\n{\n";
            for c in &captured {
                t += &format!("h.captured_{} = {};\n", c.name, c.query);
            }
            t += "}\n";
        }
        t += "}\n";
    }
    t += "return h;\n}\n";
    t += "template<typename P> static void Invoke(compushady_HitObject h, inout P p)\n{\n";
    if spirv {
        t += "if (compushady_native)\n{\n\
              if (h.serial != compushady_current)\n{\n\
              P copy = p;\n\
              compushady_hit_trace(h.scene, h.flags, h.mask, h.offset, h.stride, h.miss, h.ray, copy);\n\
              compushady_current = h.serial;\n}\n\
              compushady_hit_execute(h.scene, h.flags, h.mask, h.offset, h.stride, h.miss, h.ray, p);\n}\nelse\n";
    }
    t += "compushady_plain_trace(h.scene, h.flags, h.mask, h.offset, h.stride, h.miss, h.ray, p);\n}\n";
    if queries {
        t += "bool IsHit() { return hit; }\nbool IsMiss() { return !hit; }\n";
    }
    for c in &captured {
        t += &format!("{} {1}() {{ return captured_{1}; }}\n", c.ty, c.name);
    }
    t += "uint GetRayFlags() { return flags; }\n\
          float GetRayTMin() { return ray.TMin; }\n\
          float3 GetWorldRayOrigin() { return ray.Origin; }\n\
          float3 GetWorldRayDirection() { return ray.Direction; }\n\
          };\n";
    let renamed = reorder::RENAMED;
    if spirv {
        t += &format!(
            "static void {renamed}(uint hint, uint bits) {{ compushady_reorder(hint, bits); }}\n\
             static void {renamed}(compushady_HitObject h) {{ if (compushady_native && h.serial == compushady_current) compushady_reorder(compushady_hit); }}\n\
             static void {renamed}(compushady_HitObject h, uint hint, uint bits)\n{{\n\
             if (compushady_native)\n{{\n\
             if (h.serial == compushady_current) compushady_reorder(compushady_hit, hint, bits);\n\
             else compushady_reorder(hint, bits);\n}}\n}}\n"
        );
    } else {
        t += &format!(
            "static void {renamed}(uint hint, uint bits) {{}}\n\
             static void {renamed}(compushady_HitObject h) {{}}\n\
             static void {renamed}(compushady_HitObject h, uint hint, uint bits) {{}}\n"
        );
    }
    t += &format!("}}\n#define HitObject compushady_HitObject\n#define MaybeReorderThread {renamed}\n#line 1\n");
    // Ray queries need Shader Model 6.5.
    let profile = if queries && reorder::shader_model(target).is_some_and(|sm| sm < (6, 5)) { "lib_6_5".to_string() } else { target.to_string() };
    (t, profile)
}

/// What DXC made of a library with [`prelude`]. The one thing it cannot do with the struct, choose
/// between the acceleration structures of two traces, gets an error that says so.
pub(crate) fn finish(result: Result<Vec<u8>>, spirv: bool) -> Result<Vec<u8>> {
    match result {
        Ok(code) if spirv => finish_spirv(code),
        Err(Error::Shader { message, diagnostics }) if message.contains("OpTypeAccelerationStructureKHR") || message.contains("local resource not guaranteed") => Err(Error::Shader {
            message: format!(
                "a dx::HitObject set by different TraceRay calls in different branches: here choose the ray in the branches, then trace it with one call\n{message}"
            ),
            diagnostics,
        }),
        result => result,
    }
}

/// The marked `TraceRay`s become the hit object's instructions, and the constant loses its
/// SpecId.
fn finish_spirv(code: Vec<u8>) -> Result<Vec<u8>> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let broken = || Error::Shader { message: "dx::HitObject: DXC's SPIR-V is not the expected one".into(), diagnostics: Vec::new() };
    if words.len() < 5 {
        return Err(broken());
    }
    let mut out = words[..5].to_vec();
    // The marker met and its hit object, until its TraceRay.
    let mut marked: Option<(u32, u32)> = None;
    for instruction in reorder::instructions(&words) {
        let instruction = instruction.ok_or_else(broken)?;
        match (instruction[0] & 0xffff, instruction.len()) {
            (OP_DECORATE, 4) if instruction[2] == DECORATION_SPEC_ID && instruction[3] == NATIVE_SPEC_ID => {}
            (op @ (MARK_TRACE | MARK_EXECUTE), 2..) => {
                if marked.replace((op, instruction[1])).is_some() {
                    return Err(broken());
                }
            }
            (OP_TRACE_RAY, 12) if marked.is_some() => {
                let (mark, hit) = marked.take().unwrap();
                if mark == MARK_TRACE {
                    out.extend([(13 << 16) | OP_HIT_OBJECT_TRACE_RAY_EXT, hit]);
                    out.extend_from_slice(&instruction[1..]);
                } else {
                    out.extend([(3 << 16) | OP_HIT_OBJECT_EXECUTE_SHADER_EXT, hit, instruction[11]]);
                }
            }
            (OP_FUNCTION_END, _) if marked.is_some() => return Err(broken()),
            _ => out.extend_from_slice(instruction),
        }
    }
    Ok(out.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Whether `library`, on a device with (`native`) or without hit objects, finds what its hit
/// objects hit with a ray query, which runs no any hit or intersection shaders.
pub(crate) fn needs_plain_hits(library: &ShaderBlob, native: bool) -> bool {
    match library.binary_type {
        ShaderBinaryType::Spirv if !native => {
            let words: Vec<u32> = library.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            words.len() >= 5 && reorder::instructions(&words).flatten().any(|i| i[0] & 0xffff == 5351 || CAPTURED.iter().any(|c| c.opcode == i[0] & 0xffff))
        }
        // A library compiled below Shader Model 6.9 has only the fallback.
        ShaderBinaryType::Dxil => library.code.windows(QUERIES_EXPORT.len()).any(|w| w == QUERIES_EXPORT.as_bytes()),
        _ => false,
    }
}

#[cfg(all(test, feature = "dxc"))]
mod tests {
    use super::*;
    use crate::shaders::dxc::{self, DxcOutput};
    use crate::shaders::reorder::{Reorder, patch};
    use crate::shaders::{CompileOptions, IncludeMap, Optimization};

    /// A library whose raygen shader is `body`, with miss, closest hit and any hit shaders.
    fn library(body: &str) -> String {
        format!(
            r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float4> result : register(u0);
struct Payload {{ float t; float3 c; }};
struct Shadow {{ float lit; }};
RayDesc make_ray(uint i)
{{
    RayDesc r;
    r.Origin = float3(i, 10, 0);
    r.Direction = float3(0, -1, 0);
    r.TMin = 0;
    r.TMax = 100;
    return r;
}}
dx::HitObject shoot(RayDesc r, inout Payload p) {{ return dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, r, p); }}
[shader("raygeneration")]
void raygen()
{{
    uint i = DispatchRaysIndex().x;
    RayDesc ray = make_ray(i);
    Payload p = (Payload)0;
{body}
    result[i] = float4(p.t, p.c);
}}
[shader("miss")] void miss(inout Payload p) {{ p.t = -1; }}
[shader("closesthit")] void closest(inout Payload p, BuiltInTriangleIntersectionAttributes a) {{ p.t = RayTCurrent(); }}
[shader("anyhit")] void any(inout Payload p, BuiltInTriangleIntersectionAttributes a) {{ if (a.barycentrics.x > 0.5) IgnoreHit(); }}
"#
        )
    }

    const PLAIN: &str = "dx::HitObject hit = shoot(ray, p);\ndx::MaybeReorderThread(hit);\ndx::HitObject::Invoke(hit, p);";
    const QUERIES: &str = "dx::HitObject hit = shoot(ray, p);\n\
        dx::MaybeReorderThread(hit, hit.GetInstanceIndex(), 2);\n\
        dx::HitObject::Invoke(hit, p);\n\
        p.c = float3(hit.IsHit(), hit.IsMiss(), hit.GetInstanceID() + hit.GetGeometryIndex() + hit.GetPrimitiveIndex() + hit.GetHitKind());\n\
        p.t += hit.GetRayTCurrent() + hit.GetRayTMin() + hit.GetRayFlags();\n\
        p.c += hit.GetWorldRayOrigin() + hit.GetWorldRayDirection();";
    /// Two hits alive at once, another payload type, a hit object in a loop, one assigned in a branch.
    const TWO: &str = "Payload q = p;\ndx::HitObject a = shoot(ray, p);\ndx::HitObject b = shoot(make_ray(i + 1), q);\n\
        dx::HitObject::Invoke(a, p);\ndx::HitObject::Invoke(b, q);\np.c = q.t;";
    const LOOP: &str = "dx::HitObject hit;\nfor (uint k = 0; k < 4; k++)\n{\n    hit = shoot(make_ray(i + k), p);\n    dx::MaybeReorderThread(hit, k, 2);\n\
        if (hit.IsMiss()) break;\n    dx::HitObject::Invoke(hit, p);\n}\n\
        Shadow s = { 0 };\ndx::HitObject shadow = dx::HitObject::TraceRay(scene, RAY_FLAG_FORCE_OPAQUE, 0xff, 0, 1, 1, ray, s);\np.c = shadow.IsMiss();";
    const BRANCH: &str = "dx::HitObject hit;\nif (i & 1) hit = shoot(ray, p); else hit = shoot(make_ray(i * 2), p);\ndx::HitObject::Invoke(hit, p);";

    fn words(code: &[u8]) -> Vec<u32> {
        code.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn count(words: &[u32], op: u32) -> usize {
        reorder::instructions(words).flatten().filter(|i| i[0] & 0xffff == op).count()
    }

    /// Written for spirv-val by hand: `COMPUSHADY_TEST_SPIRV_DIR`.
    fn keep(name: &str, words: &[u32]) {
        if let Some(dir) = std::env::var_os("COMPUSHADY_TEST_SPIRV_DIR") {
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join(format!("{name}.spv")), bytes).unwrap();
        }
    }

    /// Anything of either reordering extension.
    fn reorders(words: &[u32]) -> bool {
        reorder::instructions(words).flatten().any(|i| matches!(i[0] & 0xffff, 5249..=5281 | 5304..=5333 | 5347..=5352) || (i[0] & 0xffff == 17 && matches!(i[1], 5383 | 5388)))
    }

    #[test]
    fn found_in_the_source() {
        assert!(uses_hit_objects("dx::HitObject h;") && uses_hit_objects("dx :: HitObject h;") && uses_hit_objects("using namespace dx; HitObject h;"));
        assert!(!uses_hit_objects("struct HitObject { float t; };") && !uses_hit_objects("mydx::HitObject h;"));
        assert!(calls("h.IsHit()", "IsHit") && !calls("bool IsHit()", "IsHit") && !calls("h.IsHitting()", "IsHit"));
    }

    #[test]
    fn spirv_traces_reorders_and_executes() {
        if !dxc::available() {
            return;
        }
        for (name, body, queries) in [("plain", PLAIN, false), ("queries", QUERIES, true), ("two", TWO, false), ("loop", LOOP, true)] {
            for optimization in [Optimization::O3, Optimization::O0] {
                let options = CompileOptions { optimization, ..Default::default() };
                let code = dxc::compile_with_options(&library(body), "", "lib_6_3", DxcOutput::Spirv, &[], &options).unwrap_or_else(|e| panic!("{name} {optimization:?}: {e}"));
                let ext = words(&code);
                keep(&format!("{name}-{optimization:?}-ext"), &ext);
                assert!(count(&ext, OP_HIT_OBJECT_TRACE_RAY_EXT) > 0 && count(&ext, OP_HIT_OBJECT_EXECUTE_SHADER_EXT) > 0, "{name}");
                assert_eq!((count(&ext, MARK_TRACE), count(&ext, MARK_EXECUTE)), (0, 0), "{name}");
                assert!(patch(&ext, Reorder::Ext, true).unwrap().is_none());
                let blob = ShaderBlob { binary_type: ShaderBinaryType::Spirv, code, entry_point: None, workgroup_size: [0; 3] };
                assert_eq!((needs_plain_hits(&blob, false), needs_plain_hits(&blob, true)), (queries, false), "{name}");

                let nv = patch(&ext, Reorder::Nv, true).unwrap().unwrap();
                keep(&format!("{name}-{optimization:?}-nv"), &nv);
                assert_eq!(count(&nv, 5260), count(&ext, OP_HIT_OBJECT_TRACE_RAY_EXT), "{name}: OpHitObjectTraceRayNV");
                assert_eq!(count(&nv, 5264), count(&ext, OP_HIT_OBJECT_EXECUTE_SHADER_EXT), "{name}: OpHitObjectExecuteShaderNV");
                assert!(!reorder::instructions(&nv).flatten().any(|i| matches!(i[0] & 0xffff, 5304..=5333 | 5347..=5352)), "{name}");

                let none = patch(&ext, Reorder::None, false).unwrap().unwrap();
                keep(&format!("{name}-{optimization:?}-none"), &none);
                assert!(!reorders(&none) && count(&none, OP_TRACE_RAY) > 0, "{name}");
                // EXT devices with hit objects turned off keep the hint.
                let off = patch(&ext, Reorder::Ext, false).unwrap().unwrap();
                keep(&format!("{name}-{optimization:?}-off"), &off);
                assert_eq!((count(&off, reorder::HIT_OBJECT_TYPE_EXT), count(&off, OP_HIT_OBJECT_TRACE_RAY_EXT)), (0, 0), "{name}");
            }
        }
    }

    #[test]
    fn spirv_of_one_hit_traces_once() {
        if !dxc::available() {
            return;
        }
        // The usual sequence never needs the second trace: DXC sees that the hit is still there.
        let code = words(&dxc::compile(&library(QUERIES), "", "lib_6_5", DxcOutput::Spirv, &[]).unwrap());
        assert_eq!((count(&code, OP_HIT_OBJECT_TRACE_RAY_EXT), count(&code, OP_HIT_OBJECT_EXECUTE_SHADER_EXT), count(&code, 5315)), (1, 1, 1));
        // The library's own spec constants keep their ids, ours has none.
        let own = format!("[[vk::constant_id(7)]] const bool own = true;\n{}", library("if (own) p.t = 1;\ndx::HitObject::Invoke(shoot(ray, p), p);"));
        let code = words(&dxc::compile(&own, "", "lib_6_5", DxcOutput::Spirv, &[]).unwrap());
        let ids: Vec<u32> = reorder::instructions(&code).flatten().filter(|i| i[0] & 0xffff == OP_DECORATE && i[2] == DECORATION_SPEC_ID).map(|i| i[3]).collect();
        assert_eq!(ids, [7]);
        let none = patch(&code, Reorder::None, false).unwrap().unwrap();
        assert_eq!((count(&code, 48), count(&none, 48)), (2, 1), "OpSpecConstantTrue");
    }

    #[test]
    fn hits_of_two_branches_are_explained() {
        if !dxc::available() {
            return;
        }
        match dxc::compile(&library(BRANCH), "", "lib_6_5", DxcOutput::Spirv, &[]) {
            Err(Error::Shader { message, .. }) => assert!(message.contains("in different branches"), "{message}"),
            other => panic!("{:?}", other.map(|_| ())),
        }
        dxc::compile(&library(BRANCH), "", "lib_6_5", DxcOutput::Dxil, &[]).unwrap();
        dxc::compile(&library(BRANCH), "", "lib_6_9", DxcOutput::Dxil, &["-disable-payload-qualifiers"]).unwrap();
    }

    #[test]
    fn debug_info_keeps_the_markers() {
        if !dxc::available() {
            return;
        }
        let code = dxc::compile_with_options(&library(QUERIES), "", "lib_6_5", DxcOutput::Spirv, &[], &CompileOptions::default().debug_info()).unwrap();
        assert!(count(&words(&code), OP_HIT_OBJECT_TRACE_RAY_EXT) > 0);
    }

    #[test]
    fn the_prelude_has_no_warnings() {
        if !dxc::available() {
            return;
        }
        for body in [PLAIN, QUERIES] {
            for output in [DxcOutput::Spirv, DxcOutput::Dxil] {
                dxc::compile_with_options(&library(body), "", "lib_6_5", output, &[], &CompileOptions::default().warnings_as_errors()).unwrap_or_else(|e| panic!("{output:?}: {e}"));
            }
        }
    }

    #[test]
    fn dxil_below_and_at_6_9() {
        if !dxc::available() {
            return;
        }
        let blob = |code| ShaderBlob { binary_type: ShaderBinaryType::Dxil, code, entry_point: None, workgroup_size: [0; 3] };
        for (name, body, queries) in [("plain", PLAIN, false), ("queries", QUERIES, true), ("two", TWO, false), ("loop", LOOP, true)] {
            let code = dxc::compile(&library(body), "", "lib_6_3", DxcOutput::Dxil, &[]).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(needs_plain_hits(&blob(code), false), queries, "{name}");
            let raised = reorder::raised_profile("lib_6_3", &library(body)).unwrap();
            assert_eq!(raised, "lib_6_9");
            let code = dxc::compile(&library(body), "", &raised, DxcOutput::Dxil, &["-disable-payload-qualifiers"]).unwrap_or_else(|e| panic!("{name} lib_6_9: {e}"));
            assert!(!needs_plain_hits(&blob(code), true), "{name}");
        }
    }

    #[test]
    fn includes_get_the_prelude_they_need() {
        if !dxc::available() {
            return;
        }
        let whole = library(QUERIES);
        // The type only in the include; then the type in the source and the queries in the include.
        let options = CompileOptions::default().includes(IncludeMap::new([("all.hlsl", whole.as_str())]));
        let split = library("dx::HitObject hit = shoot(ray, p);\np.t = instance_of(hit);\ndx::HitObject::Invoke(hit, p);").replace("[shader(\"raygeneration\")]", "#include \"query.hlsl\"\n[shader(\"raygeneration\")]");
        let query = CompileOptions::default().includes(IncludeMap::new([("query.hlsl", "uint instance_of(dx::HitObject h) { return h.GetInstanceIndex(); }\n")]));
        for output in [DxcOutput::Spirv, DxcOutput::Dxil] {
            dxc::compile_with_options("#include \"all.hlsl\"\n", "", "lib_6_5", output, &[], &options).unwrap();
            dxc::compile_with_options(&split, "", "lib_6_5", output, &[], &query).unwrap();
        }
    }

    #[test]
    fn queries_compiled_out_do_not_count() {
        if !dxc::available() {
            return;
        }
        let source = library(&format!("{PLAIN}\n#ifdef QUERIES\np.t = hit.IsHit(); // hit.GetInstanceIndex()\n#endif"));
        for (output, binary_type) in [(DxcOutput::Spirv, ShaderBinaryType::Spirv), (DxcOutput::Dxil, ShaderBinaryType::Dxil)] {
            for (options, queries) in [(CompileOptions::default(), false), (CompileOptions::default().define("QUERIES", "1"), true)] {
                let code = dxc::compile_with_options(&source, "", "lib_6_5", output, &[], &options).unwrap();
                assert_eq!(needs_plain_hits(&ShaderBlob { binary_type, code, entry_point: None, workgroup_size: [0; 3] }, false), queries, "{output:?}");
            }
        }
    }

    #[test]
    fn errors_keep_their_line_and_old_hlsl_is_refused() {
        if !dxc::available() {
            return;
        }
        let broken = format!("{}\nvoid broken() {{ undefined_thing(); }}\n", library(QUERIES));
        let line = broken.lines().position(|l| l.contains("undefined_thing")).unwrap() + 1;
        for output in [DxcOutput::Spirv, DxcOutput::Dxil] {
            let message = dxc::compile(&broken, "", "lib_6_6", output, &[]).unwrap_err().to_string();
            assert!(message.contains(&format!(":{line}:")), "{message}");
            let old = dxc::compile_with_options(&library(PLAIN), "", "lib_6_6", output, &[], &CompileOptions::default().hlsl_version(2018));
            assert!(matches!(old, Err(Error::Unsupported(m)) if m.contains("HLSL 2021")));
        }
    }

    #[test]
    fn hand_written_hit_objects_have_no_fallback() {
        // OpCapability ShaderInvocationReorderEXT, OpTypeHitObjectEXT %1.
        let module = [0x0723_0203, 0x0001_0500, 0, 2, 0, (2 << 16) | 17, 5388, (2 << 16) | reorder::HIT_OBJECT_TYPE_EXT, 1];
        assert!(patch(&module, Reorder::Ext, true).unwrap().is_none());
        assert!(patch(&module, Reorder::Nv, true).unwrap().is_some());
        assert!(matches!(patch(&module, Reorder::None, false), Err(Error::Unsupported(_))));
    }
}
