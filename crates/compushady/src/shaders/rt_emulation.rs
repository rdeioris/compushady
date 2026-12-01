//! Ray tracing pipelines on top of inline ray queries (for Metal, which has no shader binding
//! table and no MSL target in SPIRV-Cross for raygen/miss/hit shaders).
//!
//! The HLSL library becomes a compute shader:
//!
//! - `[shader("...")]` attributes are dropped and DXR intrinsics become macros reading a hit
//!   state (`RayTCurrent()`, `InstanceID()`, `ObjectToWorld3x4()`, ...);
//! - `TraceRay` is a `RayQuery` loop: procedural candidates run the hit group's intersection
//!   shader (`ReportHit` runs its any hit shader), then the committed hit runs the closest hit
//!   shader or the miss shader runs. Hit groups are picked as on D3D12:
//!   `RayContributionToHitGroupIndex + MultiplierForGeometryContributionToHitGroupIndex *
//!   GeometryIndex() + instance hit group` (the TLAS user ID's top 8 bits on Metal);
//! - shaders are reached through switches generated per payload/attribute/parameter type and
//!   bound late through templates, so a closest hit shader may trace rays with *another*
//!   payload type (shadow rays): true recursion (tracing its own payload type) is not possible;
//! - the ray generation shader runs on an 8x8 grid, `DispatchRaysDimensions()` comes from a
//!   constant buffer at `b1023` that the backend fills per dispatch.
//!
//! Triangles are opaque (as on D3D12/Vulkan), so any hit shaders run for procedural hits only.

use crate::backend::RayTracerDescImpl;
use crate::{Error, Result, ShaderBinaryType, ShaderBlob};

/// First line of the "MSL" blob of an HLSL ray tracing library: the HLSL source follows.
const LIBRARY_MARKER: &str = "// compushady: HLSL ray tracing library, emulated with inline ray queries: ";

/// What `compile_hlsl` returns for a `lib_6_x` profile and MSL: the HLSL source itself (also
/// what the Python `hlsl.compile(..., target_type=SHADER_TARGET_TYPE_LIB)` hands over), turned
/// into a compute shader when the RayTracer is created.
pub fn library_blob(source: &str, profile: &str) -> ShaderBlob {
    ShaderBlob { binary_type: ShaderBinaryType::Msl, code: format!("{LIBRARY_MARKER}{profile}\n{source}").into_bytes(), entry_point: None, workgroup_size: [0; 3] }
}

/// `(source, profile)` of a `library_blob`.
pub fn parse_library_blob(blob: &ShaderBlob) -> Option<(&str, &str)> {
    let text = std::str::from_utf8(&blob.code).ok()?.strip_prefix(LIBRARY_MARKER)?;
    let (profile, source) = text.split_once('\n')?;
    Some((source, profile))
}

/// The emulation's entry point and threadgroup size.
pub const ENTRY: &str = "cs_rt_main";
pub const THREADS: [u32; 3] = [8, 8, 1];

/// Remove `[shader("...")]` attributes.
fn strip_shader_attributes(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(open) = rest.find('[') {
        let after = rest[open + 1..].trim_start();
        let is_shader = after.starts_with("shader") && after["shader".len()..].trim_start().starts_with('(');
        match (is_shader, rest[open..].find(']')) {
            (true, Some(close)) => {
                out.push_str(&rest[..open]);
                rest = &rest[open + close + 1..];
            }
            _ => {
                out.push_str(&rest[..=open]);
                rest = &rest[open + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn is_ident(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Parameter types of `void name(...)` in `source`.
fn signature(source: &str, name: &str) -> Result<Vec<String>> {
    let mut search = 0;
    while let Some(found) = source[search..].find(name) {
        let start = search + found;
        let end = start + name.len();
        search = end;
        let before = source[..start].chars().next_back();
        let after = source[end..].chars().next();
        if before.is_some_and(is_ident) || after.is_some_and(is_ident) {
            continue;
        }
        if !source[..start].trim_end().ends_with("void") {
            continue;
        }
        let rest = source[end..].trim_start();
        if !rest.starts_with('(') {
            continue;
        }
        let mut depth = 0;
        let mut close = None;
        for (i, c) in rest.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else { continue };
        let params = rest[1..close].trim();
        if params.is_empty() || params == "void" {
            return Ok(Vec::new());
        }
        return params
            .split(',')
            .map(|p| {
                let p = p.split(':').next().unwrap_or("");
                let tokens: Vec<&str> = p.split_whitespace().filter(|t| !matches!(*t, "in" | "out" | "inout" | "const" | "uniform")).collect();
                if tokens.len() < 2 {
                    return Err(Error::Value(format!("cannot read the parameters of '{name}'")));
                }
                Ok(tokens[..tokens.len() - 1].join(" "))
            })
            .collect();
    }
    Err(Error::Value(format!("entry point '{name}' not found in the ray tracing library")))
}

/// Index of `ty` in `types` (added if new).
fn type_index(types: &mut Vec<String>, ty: &str) -> usize {
    match types.iter().position(|t| t == ty) {
        Some(i) => i,
        None => {
            types.push(ty.to_string());
            types.len() - 1
        }
    }
}

const PRELUDE: &str = r#"
// ---- compushady: ray tracing pipeline emulated with inline ray queries
cbuffer cs_rt_dispatch : register(b1023) { uint3 cs_rt_dimensions; uint cs_rt_padding; };

struct cs_rt_State
{
    uint3 index;
    float3 world_origin;
    float3 world_direction;
    float tmin;
    float t;
    uint flags;
    uint instance_index;
    uint instance_id;
    uint geometry_index;
    uint primitive_index;
    uint hit_kind;
    float3 object_origin;
    float3 object_direction;
    float3x4 object_to_world;
    float3x4 world_to_object;
    float2 barycentrics;
};
static cs_rt_State cs_rt;
// ReportHit / any hit bookkeeping of the current procedural candidate.
static uint cs_rt_group;
static float cs_rt_limit;
static uint cs_rt_action;
static bool cs_rt_reported;
static float cs_rt_report_t;
static uint cs_rt_report_kind;
static bool cs_rt_end;
static uint cs_rt_committed_kind;

struct cs_rt_TriangleAttributes { float2 barycentrics; };

#define BuiltInTriangleIntersectionAttributes cs_rt_TriangleAttributes
#define HIT_KIND_TRIANGLE_FRONT_FACE 0xFEu
#define HIT_KIND_TRIANGLE_BACK_FACE 0xFFu
#define DispatchRaysIndex() (cs_rt.index)
#define DispatchRaysDimensions() (cs_rt_dimensions)
#define WorldRayOrigin() (cs_rt.world_origin)
#define WorldRayDirection() (cs_rt.world_direction)
#define RayTMin() (cs_rt.tmin)
#define RayTCurrent() (cs_rt.t)
#define RayFlags() (cs_rt.flags)
#define InstanceIndex() (cs_rt.instance_index)
#define InstanceID() (cs_rt.instance_id)
#define GeometryIndex() (cs_rt.geometry_index)
#define PrimitiveIndex() (cs_rt.primitive_index)
#define HitKind() (cs_rt.hit_kind)
#define ObjectRayOrigin() (cs_rt.object_origin)
#define ObjectRayDirection() (cs_rt.object_direction)
#define ObjectToWorld3x4() (cs_rt.object_to_world)
#define ObjectToWorld4x3() (transpose(cs_rt.object_to_world))
#define ObjectToWorld() (cs_rt.object_to_world)
#define WorldToObject3x4() (cs_rt.world_to_object)
#define WorldToObject4x3() (transpose(cs_rt.world_to_object))
#define WorldToObject() (cs_rt.world_to_object)
#define IgnoreHit() { cs_rt_action = 1; return; }
#define AcceptHitAndEndSearch() { cs_rt_action = 2; return; }
#define TraceRay(s, f, m, o, g, i, r, p) cs_rt_TraceRay(s, f, m, o, g, i, r, p)
#define CallShader(i, p) cs_rt_CallShader(i, p)
#define ReportHit(t, k, a) cs_rt_ReportHit(t, k, a)

template<typename P>
void cs_rt_TraceRay(RaytracingAccelerationStructure scene, uint flags, uint mask, uint hit_offset, uint geometry_stride, uint miss_index, RayDesc ray, inout P payload)
{
    cs_rt_State saved = cs_rt;
    cs_rt.world_origin = ray.Origin;
    cs_rt.world_direction = ray.Direction;
    cs_rt.tmin = ray.TMin;
    cs_rt.flags = flags;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, flags & ~RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, mask, ray);
    cs_rt_store_payload(payload);
    while (q.Proceed())
    {
        if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE)
            continue;
        uint user = q.CandidateInstanceID();
        cs_rt.instance_index = q.CandidateInstanceIndex();
        cs_rt.instance_id = user & 0xFFFFFFu;
        cs_rt.geometry_index = q.CandidateGeometryIndex();
        cs_rt.primitive_index = q.CandidatePrimitiveIndex();
        cs_rt.object_origin = q.CandidateObjectRayOrigin();
        cs_rt.object_direction = q.CandidateObjectRayDirection();
        cs_rt.object_to_world = q.CandidateObjectToWorld3x4();
        cs_rt.world_to_object = q.CandidateWorldToObject3x4();
        cs_rt_limit = q.CommittedStatus() == COMMITTED_NOTHING ? ray.TMax : q.CommittedRayT();
        cs_rt.t = cs_rt_limit;
        cs_rt_group = hit_offset + (user >> 24) + geometry_stride * cs_rt.geometry_index;
        cs_rt_reported = false;
        cs_rt_end = false;
        cs_rt_intersection(cs_rt_group, payload);
        if (cs_rt_reported)
        {
            q.CommitProceduralPrimitiveHit(cs_rt_report_t);
            cs_rt_committed_kind = cs_rt_report_kind;
        }
        if (cs_rt_end)
            q.Abort();
    }
    cs_rt_load_payload(payload);
    if (q.CommittedStatus() == COMMITTED_NOTHING)
    {
        cs_rt.t = ray.TMax;
        cs_rt_miss(miss_index, payload);
    }
    else if ((flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER) == 0)
    {
        uint user = q.CommittedInstanceID();
        cs_rt.t = q.CommittedRayT();
        cs_rt.instance_index = q.CommittedInstanceIndex();
        cs_rt.instance_id = user & 0xFFFFFFu;
        cs_rt.geometry_index = q.CommittedGeometryIndex();
        cs_rt.primitive_index = q.CommittedPrimitiveIndex();
        cs_rt.object_origin = q.CommittedObjectRayOrigin();
        cs_rt.object_direction = q.CommittedObjectRayDirection();
        cs_rt.object_to_world = q.CommittedObjectToWorld3x4();
        cs_rt.world_to_object = q.CommittedWorldToObject3x4();
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT)
        {
            cs_rt.barycentrics = q.CommittedTriangleBarycentrics();
            cs_rt.hit_kind = q.CommittedTriangleFrontFace() ? HIT_KIND_TRIANGLE_FRONT_FACE : HIT_KIND_TRIANGLE_BACK_FACE;
        }
        else
        {
            cs_rt.hit_kind = cs_rt_committed_kind;
        }
        cs_rt_closest_hit(hit_offset + (user >> 24) + geometry_stride * cs_rt.geometry_index, payload);
    }
    cs_rt = saved;
}

template<typename A>
bool cs_rt_ReportHit(float t, uint kind, A attributes)
{
    return cs_rt_report(t, kind, attributes);
}

template<typename C>
void cs_rt_CallShader(uint index, inout C parameter)
{
    cs_rt_callable(index, parameter);
}
// ---- end of the compushady prelude

"#;

/// The compute shader (HLSL) emulating the ray tracing pipeline described by `desc`.
pub fn emulation_hlsl(source: &str, desc: &RayTracerDescImpl<'_>) -> Result<String> {
    let raygen = signature(source, desc.raygen)?;
    if !raygen.is_empty() {
        return Err(Error::Value(format!("the ray generation shader '{}' takes no parameters", desc.raygen)));
    }
    let mut payloads: Vec<String> = Vec::new();
    let mut attributes: Vec<String> = Vec::new();
    let mut parameters: Vec<String> = Vec::new();

    let two = |name: &str, what: &str| -> Result<(String, String)> {
        let s = signature(source, name)?;
        if s.len() != 2 {
            return Err(Error::Value(format!("the {what} shader '{name}' must take (inout payload, attributes)")));
        }
        Ok((s[0].clone(), s[1].clone()))
    };

    // miss: (payload index, name)
    let mut misses = Vec::new();
    for (i, name) in desc.miss.iter().enumerate() {
        let s = signature(source, name)?;
        if s.len() != 1 {
            return Err(Error::Value(format!("the miss shader '{name}' must take (inout payload)")));
        }
        misses.push((i, type_index(&mut payloads, &s[0]), *name));
    }
    struct Group<'a> {
        closest: Option<(&'a str, usize, String)>,
        any: Option<(&'a str, usize, String)>,
        intersection: Option<&'a str>,
    }
    let mut groups = Vec::new();
    for g in desc.hit_groups {
        let closest = match g.closest_hit {
            Some(n) => {
                let (p, a) = two(n, "closest hit")?;
                Some((n, type_index(&mut payloads, &p), a))
            }
            None => None,
        };
        let any = match g.any_hit {
            Some(n) => {
                let (p, a) = two(n, "any hit")?;
                Some((n, type_index(&mut payloads, &p), a))
            }
            None => None,
        };
        if let Some(n) = g.intersection {
            if !signature(source, n)?.is_empty() {
                return Err(Error::Value(format!("the intersection shader '{n}' takes no parameters")));
            }
            for (_, _, a) in closest.iter().chain(any.iter()) {
                type_index(&mut attributes, a);
            }
        }
        groups.push(Group { closest, any, intersection: g.intersection });
    }
    let mut callables = Vec::new();
    for (i, name) in desc.callable.iter().enumerate() {
        let s = signature(source, name)?;
        if s.len() != 1 {
            return Err(Error::Value(format!("the callable shader '{name}' must take (inout parameter)")));
        }
        callables.push((i, type_index(&mut parameters, &s[0]), *name));
    }

    let mut epilogue = String::from("\n// ---- compushady: generated dispatch\n");
    let attribute_index = |a: &str| attributes.iter().position(|t| t == a);
    for (k, p) in payloads.iter().enumerate() {
        epilogue += &format!(
            "static {p} cs_rt_payload_{k};\nvoid cs_rt_store_payload({p} p) {{ cs_rt_payload_{k} = p; }}\nvoid cs_rt_load_payload(inout {p} p) {{ p = cs_rt_payload_{k}; }}\n"
        );
    }
    for (a, ty) in attributes.iter().enumerate() {
        epilogue += &format!("static {ty} cs_rt_attributes_{a};\n");
    }
    for (k, p) in payloads.iter().enumerate() {
        epilogue += &format!("void cs_rt_miss(uint index, inout {p} payload)\n{{\n    switch (index)\n    {{\n");
        for (i, pk, name) in &misses {
            if *pk == k {
                epilogue += &format!("    case {i}: {name}(payload); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
        epilogue += &format!("void cs_rt_closest_hit(uint group, inout {p} payload)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            let Some((name, pk, a)) = &g.closest else { continue };
            if *pk != k {
                continue;
            }
            match (g.intersection, attribute_index(a)) {
                (Some(_), Some(ai)) => epilogue += &format!("    case {i}: {name}(payload, cs_rt_attributes_{ai}); break;\n"),
                _ => {
                    epilogue += &format!("    case {i}: {{ cs_rt_TriangleAttributes a; a.barycentrics = cs_rt.barycentrics; {name}(payload, a); }} break;\n")
                }
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
        // Payload-typed only so that the call from the TraceRay template binds late.
        epilogue += &format!("void cs_rt_intersection(uint group, {p} payload)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            if let Some(name) = g.intersection {
                epilogue += &format!("    case {i}: {name}(); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
    }
    for (a, ty) in attributes.iter().enumerate() {
        epilogue += &format!("void cs_rt_any_hit(uint group, {ty} attributes)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            if g.intersection.is_none() {
                continue;
            }
            if let Some((name, pk, at)) = &g.any {
                if at == ty {
                    epilogue += &format!("    case {i}: {name}(cs_rt_payload_{pk}, attributes); break;\n");
                }
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
        epilogue += &format!(
            r#"bool cs_rt_report(float t, uint kind, {ty} attributes)
{{
    if (t < cs_rt.tmin || t > cs_rt_limit)
        return false;
    float previous = cs_rt.t;
    cs_rt.t = t;
    cs_rt.hit_kind = kind;
    cs_rt_action = 0;
    cs_rt_any_hit(cs_rt_group, attributes);
    if (cs_rt_action == 1)
    {{
        cs_rt.t = previous;
        return false;
    }}
    cs_rt_attributes_{a} = attributes;
    cs_rt_reported = true;
    cs_rt_report_t = t;
    cs_rt_report_kind = kind;
    cs_rt_limit = t;
    if (cs_rt_action == 2 || (cs_rt.flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0)
        cs_rt_end = true;
    return true;
}}
"#
        );
    }
    for (c, ty) in parameters.iter().enumerate() {
        epilogue += &format!("void cs_rt_callable(uint index, inout {ty} parameter)\n{{\n    switch (index)\n    {{\n");
        for (i, pc, name) in &callables {
            if *pc == c {
                epilogue += &format!("    case {i}: {name}(parameter); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
    }
    epilogue += &format!(
        r#"
[numthreads({}, {}, {})]
void {ENTRY}(uint3 id : SV_DispatchThreadID)
{{
    if (any(id >= cs_rt_dimensions))
        return;
    cs_rt.index = id;
    {}();
}}
"#,
        THREADS[0], THREADS[1], THREADS[2], desc.raygen
    );
    Ok(format!("{PRELUDE}#line 1\n{}\n{epilogue}", strip_shader_attributes(source)))
}

/// Compile the emulation of a ray tracing library (`profile`: its `lib_6_x`) to MSL.
#[cfg(all(feature = "dxc", feature = "spirv-cross"))]
pub fn compile_msl(source: &str, profile: &str, desc: &RayTracerDescImpl<'_>) -> Result<ShaderBlob> {
    let hlsl = emulation_hlsl(source, desc)?;
    // Inline ray queries need SM 6.5; keep a newer model the library asked for.
    let minor = profile.rsplit('_').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(5).max(5);
    let spirv = super::dxc::compile(&hlsl, ENTRY, &format!("cs_6_{minor}"), super::dxc::DxcOutput::SpirvInferredFormats, &[]).map_err(|e| match e {
        Error::Shader { message, .. } if message.contains("recursi") => Error::Unsupported(format!(
            "recursive TraceRay (a shader tracing rays with its own payload type) on Metal, where ray tracing pipelines are emulated: {message}"
        )),
        e => e,
    })?;
    let (msl, entry, workgroup_size) = super::spirv_cross_compile::to_msl_with(&spirv, true)?;
    Ok(ShaderBlob { binary_type: ShaderBinaryType::Msl, code: msl.into_bytes(), entry_point: Some(entry), workgroup_size })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn signatures() {
        let src = "struct P { float v; };\nvoid other(inout P p);\n[shader(\"miss\")] void miss(inout P payload) {}\nvoid hit(inout P p, in BuiltInTriangleIntersectionAttributes a) {}\nvoid gen() {}";
        assert_eq!(signature(src, "miss").unwrap(), vec!["P"]);
        assert_eq!(signature(src, "hit").unwrap(), vec!["P", "BuiltInTriangleIntersectionAttributes"]);
        assert!(signature(src, "gen").unwrap().is_empty());
        assert!(signature(src, "nope").is_err());
        assert!(!strip_shader_attributes(src).contains("shader("));
        assert!(strip_shader_attributes("float a[2]; [numthreads(1,1,1)]").contains("a[2]"));
    }
}
