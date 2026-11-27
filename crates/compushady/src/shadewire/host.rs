//! The host side of a shadewire material: the `shadewire_host_*` functions its code calls, in HLSL or
//! WGSL, reading private (per invocation) state that the entry points of the bake and the rasterizer fill.
//!
//! State (prefix `sw_`): `position_*`, `normal_*`, `tangent_*`, `bitangent_*` in object and world space
//! (model space is object space), `uv` (every `texcoord_N`), `view_*`, `time`, `frame`, and the `model`
//! and `model_inv` matrices the space transforms use.

use ::shadewire::{Reflection, Type, Value};

use super::Language;
use crate::{Error, Result};

/// The type of `ty` in `lang`.
pub(crate) fn type_name(lang: Language, ty: Type) -> &'static str {
    match (lang, ty) {
        (Language::Hlsl, Type::Boolean) => "bool",
        (Language::Hlsl, Type::Integer) => "int",
        (Language::Hlsl, Type::Float) => "float",
        (Language::Hlsl, Type::Vector2) => "float2",
        (Language::Hlsl, Type::Vector3 | Type::Color3) => "float3",
        (Language::Hlsl, Type::Vector4 | Type::Color4) => "float4",
        (Language::Hlsl, Type::Matrix33) => "float3x3",
        (Language::Hlsl, Type::Matrix44) => "float4x4",
        (Language::Wgsl, Type::Boolean) => "bool",
        (Language::Wgsl, Type::Integer) => "i32",
        (Language::Wgsl, Type::Float) => "f32",
        (Language::Wgsl, Type::Vector2) => "vec2<f32>",
        (Language::Wgsl, Type::Vector3 | Type::Color3) => "vec3<f32>",
        (Language::Wgsl, Type::Vector4 | Type::Color4) => "vec4<f32>",
        (Language::Wgsl, Type::Matrix33) => "mat3x3<f32>",
        (Language::Wgsl, Type::Matrix44) => "mat4x4<f32>",
    }
}

fn vec_name(lang: Language, n: usize) -> String {
    match (lang, n) {
        (Language::Hlsl, 1) => "float".into(),
        (Language::Hlsl, n) => format!("float{n}"),
        (Language::Wgsl, 1) => "f32".into(),
        (Language::Wgsl, n) => format!("vec{n}<f32>"),
    }
}

fn float(f: f32) -> String {
    let s = format!("{f:?}");
    if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") { s } else { format!("{s}.0") }
}

/// A literal of `value` in `lang`.
pub(crate) fn literal(lang: Language, value: &Value) -> String {
    let floats = |v: &[f32]| v.iter().map(|f| float(*f)).collect::<Vec<_>>().join(", ");
    match value {
        Value::Boolean(b) => b.to_string(),
        Value::Integer(i) => i.to_string(),
        Value::Float(f) => float(*f),
        other => format!("{}({})", type_name(lang, other.ty()), floats(&other.floats())),
    }
}

/// `expr`, a float vector of `n` components (1 = scalar), as a `ty`: truncated, or extended with zeros
/// (and 1 for alpha / w).
pub(crate) fn cast(lang: Language, expr: &str, n: usize, ty: Type) -> Result<String> {
    let want = ty.component_count();
    let floats = match (n, want) {
        (n, w) if n == w => expr.to_string(),
        (1, w) => match lang {
            Language::Hlsl => format!("(({})({expr}))", vec_name(lang, w)),
            Language::Wgsl => format!("{}({expr})", vec_name(lang, w)),
        },
        (_, 1) => format!("({expr}).x"),
        (n, w) if w < n => format!("({expr}).{}", &"xyzw"[..w]),
        (n, w) => {
            let mut parts = vec![expr.to_string()];
            for i in n..w {
                parts.push(if i == 3 { "1.0".into() } else { "0.0".into() });
            }
            format!("{}({})", vec_name(lang, w), parts.join(", "))
        }
    };
    Ok(match ty {
        Type::Integer => match lang {
            Language::Hlsl => format!("int({floats})"),
            Language::Wgsl => format!("i32({floats})"),
        },
        Type::Boolean => format!("({floats} != 0.0)"),
        Type::Matrix33 | Type::Matrix44 => {
            return Err(Error::Unsupported(format!("a {} host value", ty.mtlx_name())));
        }
        _ => floats,
    })
}

/// `expr`, a value of `ty`, as a float4 color (`vec4<f32>` in WGSL): scalars are splatted, vector2 gets
/// z = 0, alpha is 1 unless the value has one.
pub(crate) fn to_float4(lang: Language, expr: &str, ty: Type) -> Result<String> {
    let f = match ty {
        Type::Boolean => format!("select(0.0, 1.0, {expr})"),
        Type::Integer => match lang {
            Language::Hlsl => format!("float({expr})"),
            Language::Wgsl => format!("f32({expr})"),
        },
        Type::Matrix33 | Type::Matrix44 => return Err(Error::Unsupported(format!("baking a {} field", ty.mtlx_name()))),
        _ => expr.to_string(),
    };
    let f = if ty == Type::Boolean && lang == Language::Hlsl { format!("({expr} ? 1.0 : 0.0)") } else { f };
    let n = match ty {
        Type::Boolean | Type::Integer => 1,
        other => other.component_count(),
    };
    Ok(match n {
        1 => format!("{}({}, 1.0)", vec_name(lang, 4), cast(lang, &f, 1, Type::Vector3)?),
        2 => format!("{}({f}, 0.0, 1.0)", vec_name(lang, 4)),
        3 => format!("{}({f}, 1.0)", vec_name(lang, 4)),
        _ => f,
    })
}

fn space(name: &str) -> Result<&'static str> {
    match name {
        "world" => Ok("world"),
        "object" | "model" => Ok("object"),
        other => Err(Error::Unsupported(format!("the {other} space"))),
    }
}

/// The state variable and its component count for a varying or derived read.
fn state_for(name: &str) -> Result<(String, usize)> {
    for (prefix, n) in [("position_", 3), ("normal_", 3), ("tangent_", 3), ("bitangent_", 3), ("view_direction_", 3)] {
        if let Some(s) = name.strip_prefix(prefix) {
            let var = prefix.trim_end_matches('_').replace("view_direction", "view");
            return Ok((format!("sw_{var}_{}", space(s)?), n));
        }
    }
    if name.starts_with("texcoord_") {
        return Ok(("sw_uv".into(), 2));
    }
    match name {
        "time" => Ok(("sw_time".into(), 1)),
        "frame" => Ok(("sw_frame".into(), 1)),
        other => Err(Error::Unsupported(format!("the shadewire host read '{other}'"))),
    }
}

/// The body of `transform_<kind>_<from>_to_<to>(v)`.
fn transform_body(lang: Language, name: &str) -> Result<String> {
    let rest = name.strip_prefix("transform_").ok_or_else(|| Error::Unsupported(format!("the host function '{name}'")))?;
    let (kind, spaces) = rest.split_once('_').ok_or_else(|| Error::Unsupported(format!("the host function '{name}'")))?;
    let (from, to) = spaces.split_once("_to_").ok_or_else(|| Error::Unsupported(format!("the host function '{name}'")))?;
    let (from, to) = (space(from)?, space(to)?);
    if from == to {
        return Ok("v".into());
    }
    // object -> world uses the model matrix, world -> object its inverse; normals the inverse transpose.
    let (m, m_inv) = if from == "object" { ("sw_model", "sw_model_inv") } else { ("sw_model_inv", "sw_model") };
    let w = if kind == "point" { "1.0" } else { "0.0" };
    Ok(match (lang, kind) {
        (Language::Hlsl, "normal") => format!("normalize(mul(float4(v, 0.0), {m_inv}).xyz)"),
        (Language::Hlsl, _) => format!("mul({m}, float4(v, {w})).xyz"),
        (Language::Wgsl, "normal") => format!("normalize((vec4<f32>(v, 0.0) * {m_inv}).xyz)"),
        (Language::Wgsl, _) => format!("({m} * vec4<f32>(v, {w})).xyz"),
    })
}

/// The state declarations and the `shadewire_host_*` definitions `reflection` asks for.
pub(crate) fn host_code(lang: Language, reflection: &Reflection) -> Result<String> {
    let context = &reflection.context;
    if !context.derivatives.is_empty() {
        return Err(Error::Unsupported("materials compiled with host_derivatives".into()));
    }
    let mut out = String::from("// compushady: shadewire host state and functions\n");
    let v3 = vec_name(lang, 3);
    let vars: Vec<(String, String)> = [
        "position_object", "position_world", "normal_object", "normal_world", "tangent_object", "tangent_world",
        "bitangent_object", "bitangent_world", "view_object", "view_world",
    ]
    .iter()
    .map(|n| (format!("sw_{n}"), v3.clone()))
    .chain([
        ("sw_uv".to_string(), vec_name(lang, 2)),
        ("sw_time".into(), vec_name(lang, 1)),
        ("sw_frame".into(), vec_name(lang, 1)),
    ])
    .collect();
    for (name, ty) in &vars {
        out.push_str(&match lang {
            Language::Hlsl => format!("static {ty} {name};\n"),
            Language::Wgsl => format!("var<private> {name}: {ty};\n"),
        });
    }
    out.push_str(match lang {
        Language::Hlsl => "static float4x4 sw_model;\nstatic float4x4 sw_model_inv;\n",
        Language::Wgsl => "var<private> sw_model: mat4x4<f32>;\nvar<private> sw_model_inv: mat4x4<f32>;\n",
    });

    let function = |name: &str, ty: Type, body: &str| match lang {
        Language::Hlsl => format!("{} {name}() {{ return {body}; }}\n", type_name(lang, ty)),
        Language::Wgsl => format!("fn {name}() -> {} {{ return {body}; }}\n", type_name(lang, ty)),
    };
    for entry in context.varyings.iter().chain(&context.derived).chain(&context.globals) {
        let name = format!("{}{}", ::shadewire::HOST_PREFIX, entry.name);
        let body = if entry.name.starts_with("geomcolor_") {
            // No vertex colors: white.
            cast(lang, "1.0", 1, entry.ty)?
        } else {
            let (var, n) = state_for(&entry.name)?;
            cast(lang, &var, n, entry.ty)?
        };
        out.push_str(&function(&name, entry.ty, &body));
    }
    for g in &context.geomprops {
        // No geometry properties: the authored default, else zero.
        let body = match &g.default {
            Some(v) => literal(lang, v),
            None => cast(lang, "0.0", 1, g.ty)?,
        };
        out.push_str(&function(&g.function, g.ty, &body));
    }
    for t in &context.transforms {
        let name = format!("{}{t}", ::shadewire::HOST_PREFIX);
        let body = transform_body(lang, t)?;
        out.push_str(&match lang {
            Language::Hlsl => format!("float3 {name}(float3 v) {{ return {body}; }}\n"),
            Language::Wgsl => format!("fn {name}(v: vec3<f32>) -> vec3<f32> {{ return {body}; }}\n"),
        });
    }
    Ok(out)
}

/// Statements (HLSL or WGSL) setting the whole state for a flat patch at `uv`: position (u, v, 0), normal
/// +Z, tangent +X, bitangent +Y, looking down -Z, identity transforms. `uv`, `time` and `frame` are
/// expressions.
pub(crate) fn flat_state(lang: Language, uv: &str, time: &str, frame: &str) -> String {
    let v3 = vec_name(lang, 3);
    let identity = match lang {
        Language::Hlsl => "float4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)",
        Language::Wgsl => "mat4x4<f32>(1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)",
    };
    let mut s = format!("sw_uv = {uv};\n");
    for space in ["object", "world"] {
        s.push_str(&format!("sw_position_{space} = {v3}(sw_uv, 0.0);\n"));
        s.push_str(&format!("sw_normal_{space} = {v3}(0.0, 0.0, 1.0);\n"));
        s.push_str(&format!("sw_tangent_{space} = {v3}(1.0, 0.0, 0.0);\n"));
        s.push_str(&format!("sw_bitangent_{space} = {v3}(0.0, 1.0, 0.0);\n"));
        s.push_str(&format!("sw_view_{space} = {v3}(0.0, 0.0, 1.0);\n"));
    }
    s.push_str(&format!("sw_time = {time};\nsw_frame = {frame};\nsw_model = {identity};\nsw_model_inv = {identity};\n"));
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn casts() {
        assert_eq!(cast(Language::Hlsl, "sw_uv", 2, Type::Vector3).unwrap(), "float3(sw_uv, 0.0)");
        assert_eq!(cast(Language::Wgsl, "sw_uv", 2, Type::Vector4).unwrap(), "vec4<f32>(sw_uv, 0.0, 1.0)");
        assert_eq!(cast(Language::Hlsl, "sw_n", 3, Type::Float).unwrap(), "(sw_n).x");
        assert_eq!(cast(Language::Hlsl, "1.0", 1, Type::Color3).unwrap(), "((float3)(1.0))");
        assert_eq!(cast(Language::Wgsl, "1.0", 1, Type::Color3).unwrap(), "vec3<f32>(1.0)");
        assert_eq!(literal(Language::Hlsl, &Value::Color3([1.0, 0.5, 0.0])), "float3(1.0, 0.5, 0.0)");
        assert_eq!(literal(Language::Wgsl, &Value::Float(2.0)), "2.0");
    }

    #[test]
    fn transforms() {
        assert_eq!(transform_body(Language::Hlsl, "transform_point_model_to_world").unwrap(), "mul(sw_model, float4(v, 1.0)).xyz");
        assert_eq!(transform_body(Language::Hlsl, "transform_vector_object_to_model").unwrap(), "v");
        assert_eq!(
            transform_body(Language::Hlsl, "transform_normal_world_to_object").unwrap(),
            "normalize(mul(float4(v, 0.0), sw_model).xyz)"
        );
    }
}
