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
//!   constant buffer at `b1023` that the backend fills per dispatch;
//! - the whole library is compiled, with the shaders the pipeline leaves out: types that only
//!   those use go to `OTHER_TYPES`.
//!
//! Triangles are opaque (as on D3D12/Vulkan), so any hit shaders run for procedural hits only.

use std::sync::Arc;

use crate::backend::RayTracerDescImpl;
use crate::shaders::{CompileOptions, IncludeMap, Optimization, SpirvEnv};
use crate::{Error, Result, ShaderBinaryType, ShaderBlob};

/// First line of the "MSL" blob of an HLSL ray tracing library: the HLSL source follows.
const LIBRARY_MARKER: &str = "// compushady: HLSL ray tracing library, emulated with inline ray queries: ";

/// Lines after the marker line that carry the library's compile options. They are written only
/// when the options differ from the defaults, so a default library blob is what it always was.
const OPTION_MARKER: &str = "// compushady option: ";

/// An HLSL ray tracing library as carried by its "MSL" blob.
pub struct LibrarySource {
    pub source: String,
    pub profile: String,
    pub options: CompileOptions,
}

/// Option values on one line: `%`, line breaks, tabs (the include separator) and `=` (the
/// define separator) are percent-escaped.
fn escape(s: &str) -> String {
    s.replace('%', "%25").replace('\n', "%0A").replace('\r', "%0D").replace('\t', "%09").replace('=', "%3D")
}

fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('%') {
        out.push_str(&rest[..i]);
        let decoded = match rest.get(i + 1..i + 3) {
            Some("25") => Some('%'),
            Some("0A") => Some('\n'),
            Some("0D") => Some('\r'),
            Some("09") => Some('\t'),
            Some("3D") => Some('='),
            _ => None,
        };
        match decoded {
            Some(c) => {
                out.push(c);
                rest = &rest[i + 3..];
            }
            None => {
                out.push('%');
                rest = &rest[i + 1..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// What `compile_hlsl_with` returns for a `lib_6_x` profile and MSL: the HLSL source itself
/// (also what the Python `hlsl.compile(..., target_type=SHADER_TARGET_TYPE_LIB)` hands over),
/// turned into a compute shader when the RayTracer is created. Non-default options follow the
/// marker line; an include resolver cannot travel, so the files the library includes are
/// recorded now by compiling it once to SPIR-V. So a library with includes runs DXC already at
/// this point, and its errors surface here. The probe compiles the bare library, not the
/// emulation program, so an `#include` behind an `#if` on a macro of the emulation prelude is
/// recorded as the bare library sees it. It also compiles it with the `lib_` profile, while the
/// emulation is compiled later as `cs_6_5` or newer: includes chosen by an `#if` on the stage or
/// the shader model (`__SHADER_TARGET_STAGE`, `__SHADER_TARGET_MINOR`) can differ between the two.
///
/// The emulation is HLSL 2021 code (templates), so an `hlsl_version` before 2021 is refused here.
pub fn library_blob(source: &str, profile: &str, options: &CompileOptions) -> Result<ShaderBlob> {
    check_hlsl_version(options)?;
    // Either would read back as something else.
    if profile.contains('\n') {
        return Err(Error::Value(format!("a ray tracing library profile has no line break: {profile:?}")));
    }
    if source.starts_with(OPTION_MARKER) {
        return Err(Error::Value(format!("a ray tracing library for Metal cannot start with \"{OPTION_MARKER}\"")));
    }
    let mut text = format!("{LIBRARY_MARKER}{profile}\n");
    if !options.is_default() {
        let mut lines = Vec::new();
        for (name, value) in &options.defines {
            lines.push(format!("D {}={}", escape(name), escape(value)));
        }
        if let Some(name) = &options.name {
            lines.push(format!("N {}", escape(name)));
        }
        if options.hlsl_version != 0 {
            lines.push(format!("V {}", options.hlsl_version));
        }
        if options.enable_16bit_types {
            lines.push("H".into());
        }
        if options.optimization != Optimization::O3 {
            lines.push(format!("O {}", options.optimization as u32));
        }
        if options.debug_info {
            lines.push("G".into());
        }
        if options.warnings_as_errors {
            lines.push("W".into());
        }
        if options.row_major {
            lines.push("R".into());
        }
        if let Some(env) = options.spirv_env {
            lines.push(format!(
                "E {}",
                match env {
                    SpirvEnv::Vulkan1_1 => 1,
                    SpirvEnv::Vulkan1_2 => 2,
                    SpirvEnv::Vulkan1_3 => 3,
                }
            ));
        }
        if options.includes.is_some() {
            let (_, files) = super::dxc::compile_recording(source, "", profile, super::dxc::DxcOutput::SpirvInferredFormats, &[], options)?;
            for (path, file) in files {
                lines.push(format!("I {}\t{}", escape(&path), escape(&file)));
            }
        }
        for line in lines {
            text.push_str(OPTION_MARKER);
            text.push_str(&line);
            text.push('\n');
        }
    }
    text.push_str(source);
    Ok(ShaderBlob { binary_type: ShaderBinaryType::Msl, code: text.into_bytes(), entry_point: None, workgroup_size: [0; 3] })
}

/// The emulation code compushady generates uses templates, which DXC refuses before HLSL 2021.
/// Raising the version silently would change what the library's own code means, so a library
/// asking for an older version is refused (the same library compiles on D3D12 and Vulkan).
fn check_hlsl_version(options: &CompileOptions) -> Result<()> {
    if (1..2021).contains(&options.hlsl_version) {
        return Err(Error::Unsupported(format!(
            "hlsl_version {} for a ray tracing library on Metal: its emulation with inline ray queries needs HLSL 2021 or later (hlsl_version 0, the DXC default, or 2021 and later)",
            options.hlsl_version
        )));
    }
    Ok(())
}

/// The library, profile and options of a `library_blob`; `None` for anything else, including a
/// malformed option line.
pub fn parse_library_blob(blob: &ShaderBlob) -> Option<LibrarySource> {
    let text = std::str::from_utf8(&blob.code).ok()?.strip_prefix(LIBRARY_MARKER)?;
    let (profile, mut rest) = text.split_once('\n')?;
    let mut options = CompileOptions::default();
    let mut files = Vec::new();
    while let Some(line) = rest.strip_prefix(OPTION_MARKER) {
        let (option, after) = line.split_once('\n').unwrap_or((line, ""));
        rest = after;
        let (kind, value) = option.split_once(' ').unwrap_or((option, ""));
        let flag = |set: &mut bool| value.is_empty().then(|| *set = true);
        match kind {
            "D" => {
                let (name, value) = value.split_once('=')?;
                options.defines.push((unescape(name), unescape(value)));
            }
            "N" => options.name = Some(unescape(value)),
            "V" => options.hlsl_version = value.parse().ok()?,
            "H" => flag(&mut options.enable_16bit_types)?,
            "O" => {
                options.optimization = match value {
                    "0" => Optimization::O0,
                    "1" => Optimization::O1,
                    "2" => Optimization::O2,
                    "3" => Optimization::O3,
                    _ => return None,
                }
            }
            "G" => flag(&mut options.debug_info)?,
            "W" => flag(&mut options.warnings_as_errors)?,
            "R" => flag(&mut options.row_major)?,
            "E" => {
                options.spirv_env = Some(match value {
                    "1" => SpirvEnv::Vulkan1_1,
                    "2" => SpirvEnv::Vulkan1_2,
                    "3" => SpirvEnv::Vulkan1_3,
                    _ => return None,
                })
            }
            "I" => {
                let (path, file) = value.split_once('\t')?;
                files.push((unescape(path), unescape(file)));
            }
            _ => return None,
        }
    }
    if !files.is_empty() {
        options.includes = Some(Arc::new(IncludeMap::new(files)));
    }
    Some(LibrarySource { source: rest.to_string(), profile: profile.to_string(), options })
}

/// The library a RayTracer on Metal emulates. A blob with the library marker whose option lines
/// can't be read is malformed (made by hand, or by another compushady version); anything else
/// isn't an HLSL library at all.
pub fn library_from_blob(blob: &ShaderBlob) -> Result<LibrarySource> {
    parse_library_blob(blob).ok_or_else(|| {
        if blob.code.starts_with(LIBRARY_MARKER.as_bytes()) {
            Error::Value("malformed ray tracing library blob: an option line after the library marker can't be read".into())
        } else {
            Error::Unsupported("ray tracing pipelines on Metal need an HLSL library (lib_6_x): they are emulated with inline ray queries".into())
        }
    })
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
// Shader Execution Reordering's hint: DXC allows it only in ray tracing stages, and reordering
// never changes a result, so here (one compute shader) it does nothing.
namespace dx { static void cs_rt_MaybeReorderThread(uint hint, uint bits) {} }
#define MaybeReorderThread cs_rt_MaybeReorderThread
#define HitObject cs_rt_HitObject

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
// How many rays were traced: the procedural attributes kept are the last one's.
static uint cs_rt_traced;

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

// Finds the ray's hit, running the any hit and intersection shaders: true with the hit in cs_rt
// and its hit group, false (a miss) with cs_rt.t at TMax.
template<typename P>
bool cs_rt_traverse(RaytracingAccelerationStructure scene, uint flags, uint mask, uint hit_offset, uint geometry_stride, RayDesc ray, inout P payload, out uint group)
{
    group = 0;
    ++cs_rt_traced;
    cs_rt.world_origin = ray.Origin;
    cs_rt.world_direction = ray.Direction;
    cs_rt.tmin = ray.TMin;
    cs_rt.flags = flags;
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(scene, flags & ~RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, mask, ray);
    cs_rt_store_payload(payload, 0u);
    while (q.Proceed())
    {
        uint user = q.CandidateInstanceID();
        cs_rt.instance_index = q.CandidateInstanceIndex();
        cs_rt.instance_id = user & 0xFFFFFFu;
        cs_rt.geometry_index = q.CandidateGeometryIndex();
        cs_rt.primitive_index = q.CandidatePrimitiveIndex();
        cs_rt.object_origin = q.CandidateObjectRayOrigin();
        cs_rt.object_direction = q.CandidateObjectRayDirection();
        cs_rt.object_to_world = q.CandidateObjectToWorld3x4();
        cs_rt.world_to_object = q.CandidateWorldToObject3x4();
        cs_rt_group = hit_offset + (user >> 24) + geometry_stride * cs_rt.geometry_index;
        if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
        {
            cs_rt_limit = q.CommittedStatus() == COMMITTED_NOTHING ? ray.TMax : q.CommittedRayT();
            cs_rt.t = cs_rt_limit;
            cs_rt_reported = false;
            cs_rt_end = false;
            cs_rt_intersection(cs_rt_group, payload, 0u);
            if (cs_rt_reported)
            {
                q.CommitProceduralPrimitiveHit(cs_rt_report_t);
                cs_rt_committed_kind = cs_rt_report_kind;
            }
            if (cs_rt_end)
                q.Abort();
        }
        else
        {
            // A non-opaque triangle: any-hit decides (a group without any-hit commits it).
            cs_rt.t = q.CandidateTriangleRayT();
            cs_rt.barycentrics = q.CandidateTriangleBarycentrics();
            cs_rt.hit_kind = q.CandidateTriangleFrontFace() ? HIT_KIND_TRIANGLE_FRONT_FACE : HIT_KIND_TRIANGLE_BACK_FACE;
            cs_rt_action = 0;
            cs_rt_triangle_any_hit(cs_rt_group, payload, 0u);
            if (cs_rt_action != 1)
            {
                q.CommitNonOpaqueTriangleHit();
                if (cs_rt_action == 2 || (flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0)
                    q.Abort();
            }
        }
    }
    cs_rt_load_payload(payload, 0u);
    if (q.CommittedStatus() == COMMITTED_NOTHING)
    {
        cs_rt.t = ray.TMax;
        return false;
    }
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
    group = hit_offset + (user >> 24) + geometry_stride * cs_rt.geometry_index;
    return true;
}

template<typename P>
void cs_rt_shade(bool hit, uint flags, uint group, uint miss_index, inout P payload)
{
    if (!hit)
        cs_rt_miss(miss_index, payload, 0u);
    else if ((flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER) == 0)
        cs_rt_closest_hit(group, payload, 0u);
}

template<typename P>
void cs_rt_TraceRay(RaytracingAccelerationStructure scene, uint flags, uint mask, uint hit_offset, uint geometry_stride, uint miss_index, RayDesc ray, inout P payload)
{
    cs_rt_State saved = cs_rt;
    uint group;
    bool hit = cs_rt_traverse(scene, flags, mask, hit_offset, geometry_stride, ray, payload, group);
    cs_rt_shade(hit, flags, group, miss_index, payload);
    cs_rt = saved;
}

// Shader Execution Reordering's hit objects: the hit is kept until Invoke runs its shader.
namespace dx {
struct cs_rt_HitObject
{
    RaytracingAccelerationStructure scene;
    RayDesc ray;
    uint flags, mask, offset, stride, miss, group, traced;
    bool hit, procedural;
    cs_rt_State state;

    // TraceRay is a macro here.
    template<typename P>
    static cs_rt_HitObject cs_rt_TraceRay(RaytracingAccelerationStructure scene, uint flags, uint mask, uint hit_offset, uint geometry_stride, uint miss_index, RayDesc ray, inout P payload)
    {
        cs_rt_HitObject h;
        h.scene = scene;
        h.ray = ray;
        h.flags = flags;
        h.mask = mask;
        h.offset = hit_offset;
        h.stride = geometry_stride;
        h.miss = miss_index;
        cs_rt_State saved = cs_rt;
        h.hit = cs_rt_traverse(scene, flags, mask, hit_offset, geometry_stride, ray, payload, h.group);
        h.traced = cs_rt_traced;
        h.procedural = h.hit && cs_rt.hit_kind != HIT_KIND_TRIANGLE_FRONT_FACE && cs_rt.hit_kind != HIT_KIND_TRIANGLE_BACK_FACE;
        h.state = cs_rt;
        cs_rt = saved;
        return h;
    }

    template<typename P>
    static void Invoke(cs_rt_HitObject h, inout P payload)
    {
        cs_rt_State saved = cs_rt;
        if (h.procedural && h.traced != cs_rt_traced)
        {
            // Another ray replaced its attributes: found again, leaving the payload alone.
            P copy = payload;
            uint group;
            cs_rt_traverse(h.scene, h.flags, h.mask, h.offset, h.stride, h.ray, copy, group);
        }
        cs_rt = h.state;
        cs_rt_shade(h.hit, h.flags, h.group, h.miss, payload);
        cs_rt = saved;
    }

    bool IsHit() { return hit; }
    bool IsMiss() { return !hit; }
    uint GetInstanceIndex() { return hit ? state.instance_index : 0; }
    uint GetInstanceID() { return hit ? state.instance_id : 0; }
    uint GetGeometryIndex() { return hit ? state.geometry_index : 0; }
    uint GetPrimitiveIndex() { return hit ? state.primitive_index : 0; }
    uint GetHitKind() { return hit ? state.hit_kind : 0; }
    float GetRayTCurrent() { return state.t; }
    uint GetRayFlags() { return flags; }
    float GetRayTMin() { return ray.TMin; }
    float3 GetWorldRayOrigin() { return ray.Origin; }
    float3 GetWorldRayDirection() { return ray.Direction; }
};
static void cs_rt_MaybeReorderThread(cs_rt_HitObject h) {}
static void cs_rt_MaybeReorderThread(cs_rt_HitObject h, uint hint, uint bits) {}
}

template<typename A>
bool cs_rt_ReportHit(float t, uint kind, A attributes)
{
    return cs_rt_report(t, kind, attributes, 0u);
}

template<typename C>
void cs_rt_CallShader(uint index, inout C parameter)
{
    cs_rt_callable(index, parameter, 0u);
}
// ---- end of the compushady prelude

"#;

/// The dispatch of types that no shader of the pipeline takes, where the overloads before it do
/// not fit (calls end in a uint, which fits those better than a float does). Shaders of the
/// library that the pipeline leaves out may use such types: DXC checks these calls and then
/// drops them with the shader. In a shader that runs they are a mistake: the atomic, which
/// nothing optimizes away, leaves [`OTHER_TYPE`] in the SPIR-V to tell.
const OTHER_TYPES: &str = r#"groupshared uint cs_rt_other;
void cs_rt_other_type() { InterlockedXor(cs_rt_other, 0x7c5a11edu); }
template<typename P> void cs_rt_store_payload(P p, float) { cs_rt_other_type(); }
template<typename P> void cs_rt_load_payload(inout P p, float) {}
template<typename P> void cs_rt_miss(uint index, inout P payload, float) {}
template<typename P> void cs_rt_closest_hit(uint group, inout P payload, float) {}
template<typename P> void cs_rt_intersection(uint group, P payload, float) {}
template<typename P> void cs_rt_triangle_any_hit(uint group, P payload, float) {}
template<typename C> void cs_rt_callable(uint index, inout C parameter, float) { cs_rt_other_type(); }
"#;
const OTHER_TYPE: u32 = 0x7c5a11ed;

/// What `ReportHit` calls: the hit is taken unless it is too far or `any_hit` ignores it.
fn report(parameters: &str, any_hit: &str, store: &str) -> String {
    format!(
        r#"bool cs_rt_report(float t, uint kind, {parameters})
{{
    if (t < cs_rt.tmin || t > cs_rt_limit)
        return false;
    float previous = cs_rt.t;
    cs_rt.t = t;
    cs_rt.hit_kind = kind;
    cs_rt_action = 0;
    {any_hit}
    if (cs_rt_action == 1)
    {{
        cs_rt.t = previous;
        return false;
    }}
    {store}
    cs_rt_reported = true;
    cs_rt_report_t = t;
    cs_rt_report_kind = kind;
    cs_rt_limit = t;
    if (cs_rt_action == 2 || (cs_rt.flags & RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH) != 0)
        cs_rt_end = true;
    return true;
}}
"#
    )
}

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
            "static {p} cs_rt_payload_{k};\nvoid cs_rt_store_payload({p} p, uint) {{ cs_rt_payload_{k} = p; }}\nvoid cs_rt_load_payload(inout {p} p, uint) {{ p = cs_rt_payload_{k}; }}\n"
        );
    }
    for (a, ty) in attributes.iter().enumerate() {
        epilogue += &format!("static {ty} cs_rt_attributes_{a};\n");
    }
    for (k, p) in payloads.iter().enumerate() {
        epilogue += &format!("void cs_rt_miss(uint index, inout {p} payload, uint)\n{{\n    switch (index)\n    {{\n");
        for (i, pk, name) in &misses {
            if *pk == k {
                epilogue += &format!("    case {i}: {name}(payload); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
        epilogue += &format!("void cs_rt_closest_hit(uint group, inout {p} payload, uint)\n{{\n    switch (group)\n    {{\n");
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
        epilogue += &format!("void cs_rt_intersection(uint group, {p} payload, uint)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            if let Some(name) = g.intersection {
                epilogue += &format!("    case {i}: {name}(); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
        // Payload-typed only so that the call from the TraceRay template binds late.
        epilogue += &format!("void cs_rt_triangle_any_hit(uint group, {p} payload, uint)\n{{\n    switch (group)\n    {{\n");
        for (i, g) in groups.iter().enumerate() {
            if g.intersection.is_some() {
                continue;
            }
            if let Some((name, pk, _)) = &g.any {
                if *pk == k {
                    epilogue += &format!("    case {i}: {{ cs_rt_TriangleAttributes a; a.barycentrics = cs_rt.barycentrics; {name}(cs_rt_payload_{pk}, a); }} break;\n");
                }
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
        epilogue += &report(&format!("{ty} attributes, uint"), "cs_rt_any_hit(cs_rt_group, attributes);", &format!("cs_rt_attributes_{a} = attributes;"));
    }
    for (c, ty) in parameters.iter().enumerate() {
        epilogue += &format!("void cs_rt_callable(uint index, inout {ty} parameter, uint)\n{{\n    switch (index)\n    {{\n");
        for (i, pc, name) in &callables {
            if *pc == c {
                epilogue += &format!("    case {i}: {name}(parameter); break;\n");
            }
        }
        epilogue += "    default: break;\n    }\n}\n";
    }
    epilogue += OTHER_TYPES;
    if groups.iter().any(|g| g.intersection.is_some() && g.closest.is_none() && g.any.is_none()) {
        // Nothing reads the attributes of these groups: any type will do.
        epilogue += &format!("template<typename A> {}", report("A attributes, float", "", ""));
    } else {
        epilogue += "template<typename A> bool cs_rt_report(float t, uint kind, A attributes, float) { cs_rt_other_type(); return false; }\n";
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
pub fn compile_msl(source: &str, profile: &str, options: &CompileOptions, desc: &RayTracerDescImpl<'_>) -> Result<ShaderBlob> {
    // A blob built by hand (C, Python) may still carry an older version.
    check_hlsl_version(options)?;
    let hlsl = emulation_hlsl(source, desc)?;
    // Inline ray queries need SM 6.5; keep a newer model the library asked for.
    let minor = profile.rsplit('_').next().and_then(|m| m.parse::<u32>().ok()).unwrap_or(5).max(5);
    let profile = format!("cs_6_{minor}");
    let (spirv, includes) = super::dxc::compile_recording(&hlsl, ENTRY, &profile, super::dxc::DxcOutput::SpirvInferredFormats, &[], options).map_err(|e| match e {
        Error::Shader { message, .. } if message.contains("recursi") => Error::Unsupported(format!(
            "recursive TraceRay (a shader tracing rays with its own payload type) on Metal, where ray tracing pipelines are emulated: {message}"
        )),
        e => e,
    })?;
    let words = spirv.chunks_exact(4).skip(5).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]));
    if words.clone().zip(words.skip(3)).any(|(op, value)| op == (4 << 16 | 43) && value == OTHER_TYPE) {
        return Err(Error::Value(
            "a shader of the ray tracing pipeline calls TraceRay, ReportHit or CallShader with a payload, attributes or parameter of a type that none of the pipeline's shaders takes".into(),
        ));
    }
    super::refuse_byte_address_int64(&hlsl, &includes, ENTRY, &profile, options)?;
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

    use crate::shaders::{CompileOptions, IncludeMap, IncludeResolver, Optimization, SpirvEnv};

    #[test]
    fn default_library_blobs_are_unchanged() {
        let blob = library_blob("void f() {}", "lib_6_3", &CompileOptions::default()).unwrap();
        assert_eq!(blob.code, format!("{LIBRARY_MARKER}lib_6_3\nvoid f() {{}}").into_bytes());
        let parsed = parse_library_blob(&blob).unwrap();
        assert_eq!((parsed.source.as_str(), parsed.profile.as_str()), ("void f() {}", "lib_6_3"));
        assert!(parsed.options.is_default());
    }

    #[test]
    fn library_options_round_trip() {
        let options = CompileOptions::default()
            .define("A", "x=1")
            .define("B", "")
            .define("C", "50%\nnext\tline")
            .name("rt/lib.hlsl")
            .hlsl_version(2021)
            .enable_16bit_types()
            .optimization(Optimization::O1)
            .debug_info()
            .warnings_as_errors()
            .row_major()
            .spirv_env(SpirvEnv::Vulkan1_3);
        let parsed = parse_library_blob(&library_blob("void f() {}\n", "lib_6_5", &options).unwrap()).unwrap();
        assert_eq!(parsed.source, "void f() {}\n");
        assert_eq!(parsed.profile, "lib_6_5");
        let o = parsed.options;
        assert_eq!(o.defines, options.defines);
        assert_eq!(o.name.as_deref(), Some("rt/lib.hlsl"));
        assert_eq!((o.hlsl_version, o.optimization, o.spirv_env), (2021, Optimization::O1, Some(SpirvEnv::Vulkan1_3)));
        assert!(o.enable_16bit_types && o.debug_info && o.warnings_as_errors && o.row_major && o.includes.is_none());

        // Every optimization level and SPIR-V target, not just the ones above.
        for optimization in [Optimization::O0, Optimization::O1, Optimization::O2, Optimization::O3] {
            let o = parse_library_blob(&library_blob("x", "lib_6_3", &CompileOptions::default().optimization(optimization)).unwrap()).unwrap().options;
            assert_eq!(o.optimization, optimization);
        }
        for env in [SpirvEnv::Vulkan1_1, SpirvEnv::Vulkan1_2, SpirvEnv::Vulkan1_3] {
            let o = parse_library_blob(&library_blob("x", "lib_6_3", &CompileOptions::default().spirv_env(env)).unwrap()).unwrap().options;
            assert_eq!(o.spirv_env, Some(env));
        }
    }

    // The emulation uses templates (HLSL 2021): an older version is refused when the library is
    // compiled, not later at prelude line numbers.
    #[test]
    fn library_hlsl_version_before_2021_is_refused() {
        for version in [2016, 2017, 2018] {
            match library_blob("void f() {}", "lib_6_3", &CompileOptions::default().hlsl_version(version)) {
                Err(Error::Unsupported(message)) => assert!(message.contains("HLSL 2021"), "{message}"),
                other => panic!("hlsl_version {version}: {:?}", other.map(|_| ())),
            }
        }
        for version in [0, 2021] {
            assert!(library_blob("void f() {}", "lib_6_3", &CompileOptions::default().hlsl_version(version)).is_ok());
        }
        // A blob built by hand that carries an older version is refused by the emulation too.
        let blob = ShaderBlob {
            binary_type: ShaderBinaryType::Msl,
            code: format!("{LIBRARY_MARKER}lib_6_3\n{OPTION_MARKER}V 2018\n{EMULATED_LIBRARY}").into_bytes(),
            entry_point: None,
            workgroup_size: [0; 3],
        };
        let library = parse_library_blob(&blob).unwrap();
        let hit_groups = emulated_hit_groups();
        assert!(matches!(compile_msl(&library.source, &library.profile, &library.options, &emulated_desc(&hit_groups)), Err(Error::Unsupported(_))));
    }

    // Every generated path: miss, triangle and procedural hit groups (intersection, any hit,
    // ReportHit), a callable shader, TraceRay, the reordering hint and hit objects.
    const EMULATED_LIBRARY: &str = r#"
RaytracingAccelerationStructure scene : register(t0);
RWStructuredBuffer<float> result : register(u0);
struct Payload { float value; };
struct Attributes { float x; };
struct Params { float value; };

[shader("raygeneration")]
void raygen()
{
    RayDesc ray;
    ray.Origin = float3(0, 5, 0);
    ray.Direction = float3(0, -1, 0);
    ray.TMin = 0;
    ray.TMax = 100;
    Payload payload;
    payload.value = 0;
    TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    dx::MaybeReorderThread(payload.value > 0 ? 1 : 0, 1);
    Params p;
    p.value = payload.value;
    CallShader(0, p);
    dx::HitObject hit = dx::HitObject::TraceRay(scene, RAY_FLAG_NONE, 0xff, 0, 1, 0, ray, payload);
    dx::MaybeReorderThread(hit);
    dx::MaybeReorderThread(hit, hit.GetInstanceIndex(), 1);
    dx::HitObject::Invoke(hit, payload);
    p.value += payload.value + (hit.IsHit() ? hit.GetInstanceID() + hit.GetGeometryIndex() + hit.GetPrimitiveIndex() + hit.GetHitKind() : hit.GetRayTCurrent());
    result[DispatchRaysIndex().x] = p.value;
}

[shader("miss")] void miss(inout Payload payload) { payload.value = -1; }
[shader("closesthit")] void triangle_hit(inout Payload payload, BuiltInTriangleIntersectionAttributes a) { payload.value = a.barycentrics.x; }
[shader("intersection")] void box_intersection() { Attributes a; a.x = 1; ReportHit(RayTMin(), 0, a); }
[shader("anyhit")] void box_any(inout Payload payload, Attributes a) { if (a.x > 2) IgnoreHit(); }
[shader("closesthit")] void box_hit(inout Payload payload, Attributes a) { payload.value = a.x; }
[shader("callable")] void scale(inout Params p) { p.value *= 2; }
"#;

    fn emulated_hit_groups() -> [crate::HitGroup<'static>; 2] {
        [crate::HitGroup::closest_hit("triangle_hit"), crate::HitGroup { closest_hit: Some("box_hit"), any_hit: Some("box_any"), intersection: Some("box_intersection") }]
    }

    fn emulated_desc<'a>(hit_groups: &'a [crate::HitGroup<'a>]) -> RayTracerDescImpl<'a> {
        RayTracerDescImpl {
            raygen: "raygen",
            miss: &["miss"],
            hit_groups,
            callable: &["scale"],
            callable_libraries: &[],
            max_payload_size: 4,
            max_attribute_size: 4,
            max_recursion: 1,
            bindings: crate::backend::ComputeDescImpl { cbv: &[], srv: &[], uav: &[], samplers: &[], registers: None, push_size: 0, bindless: 0, heap: None, dynamic_cbv: &[] },
        }
    }

    // warnings_as_errors reaches compushady's own prelude and generated dispatch code, which must
    // compile without a warning. This is the Metal compile (HLSL -> SPIR-V -> MSL), so it needs
    // no Metal device.
    #[test]
    fn emulation_compiles_with_warnings_as_errors() {
        if !crate::shaders::dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let hit_groups = emulated_hit_groups();
        let blob = compile_msl(EMULATED_LIBRARY, "lib_6_3", &CompileOptions::default().warnings_as_errors(), &emulated_desc(&hit_groups))
            .unwrap_or_else(|e| panic!("{e}: {e:?}"));
        assert_eq!(blob.entry_point.as_deref(), Some(ENTRY));
    }

    // Shaders of the library that the pipeline leaves out may use types that none of its shaders
    // takes. In a shader that runs that is an error, at every optimization level.
    #[test]
    fn shaders_left_out_may_use_other_types() {
        if !crate::shaders::dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let library = format!(
            "{EMULATED_LIBRARY}{}",
            r#"
struct Other { float value; };
[shader("raygeneration")] void other_payload() { RayDesc r = (RayDesc)0; Other o; o.value = 0; TraceRay(scene, 0, 255, 0, 1, 0, r, o); result[0] = o.value; }
[shader("raygeneration")] void other_hit_object() { RayDesc r = (RayDesc)0; Other o; o.value = 0; dx::HitObject::Invoke(dx::HitObject::TraceRay(scene, 0, 255, 0, 1, 0, r, o), o); result[0] = o.value; }
[shader("raygeneration")] void other_parameter() { Other o; o.value = 0; CallShader(0, o); result[0] = o.value; }
[shader("intersection")] void other_attributes() { Other o; o.value = 0; ReportHit(1, 0, o); }
"#
        );
        for optimization in [Optimization::O0, Optimization::O1, Optimization::O3] {
            let options = CompileOptions::default().warnings_as_errors().optimization(optimization);
            let compile = |raygen, intersection| {
                let mut hit_groups = emulated_hit_groups();
                hit_groups[1].intersection = intersection;
                // Without the intersection shader: triangles only.
                let used = if intersection.is_some() { 2 } else { 1 };
                compile_msl(&library, "lib_6_3", &options, &RayTracerDescImpl { raygen, ..emulated_desc(&hit_groups[..used]) })
            };
            compile("raygen", Some("box_intersection")).unwrap_or_else(|e| panic!("{optimization:?}: {e:?}"));
            compile("raygen", None).unwrap_or_else(|e| panic!("{optimization:?}, no intersection shader used: {e:?}"));
            for (raygen, intersection) in [("other_payload", "box_intersection"), ("other_hit_object", "box_intersection"), ("other_parameter", "box_intersection"), ("raygen", "other_attributes")] {
                match compile(raygen, Some(intersection)) {
                    Err(Error::Value(m)) => assert!(m.contains("none of the pipeline's shaders takes"), "{m}"),
                    other => panic!("{optimization:?}, {raygen}, {intersection}: {:?}", other.map(|_| ())),
                }
            }
        }
    }

    #[test]
    fn library_includes_are_recorded() {
        if !crate::shaders::dxc::available() {
            println!("skipped: no dxc");
            return;
        }
        let source = "#include \"params.hlsl\"\nRWStructuredBuffer<float> result : register(u0);\n[shader(\"raygeneration\")]\nvoid raygen() { Params p; p.value = 1; result[0] = p.value; }\n";
        let options = CompileOptions::default().includes(IncludeMap::new([("params.hlsl", "struct Params { float value; };\n"), ("unused.hlsl", "x")]));
        let parsed = parse_library_blob(&library_blob(source, "lib_6_3", &options).unwrap()).unwrap();
        let includes = parsed.options.includes.expect("the include files travel with the blob");
        assert_eq!(includes.resolve("params.hlsl").as_deref(), Some("struct Params { float value; };\n"));
        // Only what the library actually includes is recorded.
        assert_eq!(includes.resolve("unused.hlsl"), None);
    }

    // Blobs come back as bytes from C and Python callers: odd values survive, malformed option
    // lines are refused without a panic, and what can't be written unambiguously is an error.
    #[test]
    fn library_blob_edge_cases() {
        let options = CompileOptions::default().define("A B=C", "1 = 2\r\n%0A").name("dir with space/a=b\n.hlsl");
        let parsed = parse_library_blob(&library_blob("x", "lib_6_3", &options).unwrap()).unwrap();
        assert_eq!(parsed.options.defines, options.defines);
        assert_eq!(parsed.options.name, options.name);
        assert_eq!(parsed.source, "x");

        let blob = |text: &str| ShaderBlob { binary_type: ShaderBinaryType::Msl, code: text.as_bytes().to_vec(), entry_point: None, workgroup_size: [0; 3] };
        for line in ["Z", "D novalue", "V x", "O 7", "E 9", "H 1", "I notab", "D %ZZ=1"] {
            let parsed = parse_library_blob(&blob(&format!("{LIBRARY_MARKER}lib_6_3\n{OPTION_MARKER}{line}\nvoid f() {{}}")));
            if line == "D %ZZ=1" {
                // Not an escape compushady writes: kept as typed.
                assert_eq!(parsed.unwrap().options.defines, vec![("%ZZ".to_string(), "1".to_string())]);
            } else {
                assert!(parsed.is_none(), "{line:?} must be refused");
            }
        }
        assert!(parse_library_blob(&blob(&format!("{LIBRARY_MARKER}lib_6_3"))).is_none());
        // What the RayTracer reports: a malformed library blob, or no library at all.
        assert!(matches!(library_from_blob(&blob(&format!("{LIBRARY_MARKER}lib_6_3\n{OPTION_MARKER}Z\nx"))), Err(Error::Value(m)) if m.contains("malformed")));
        assert!(matches!(library_from_blob(&blob("kernel void f() {}")), Err(Error::Unsupported(m)) if m.contains("lib_6_x")));
        assert!(library_from_blob(&blob(&format!("{LIBRARY_MARKER}lib_6_3\nx"))).is_ok());
        assert!(parse_library_blob(&blob(&format!("{LIBRARY_MARKER}lib_6_3\n{OPTION_MARKER}G"))).unwrap().options.debug_info);

        // A source whose first line looks like an option line, or a profile with a line break,
        // would parse back differently.
        let tricky = format!("{OPTION_MARKER}G\nvoid f() {{}}");
        assert!(matches!(library_blob(&tricky, "lib_6_3", &CompileOptions::default()), Err(Error::Value(_))));
        assert!(matches!(library_blob(&tricky, "lib_6_3", &CompileOptions::default().row_major()), Err(Error::Value(_))));
        assert!(matches!(library_blob("x", "lib_6_3\nG", &CompileOptions::default()), Err(Error::Value(_))));
    }
}
