//! The view index of multiview draws on Metal: Metal's vertex amplification.
//!
//! SPIRV-Cross translates `ViewIndex` (HLSL `SV_ViewID`, WGSL `@builtin(view_index)`) either as
//! a constant zero at the top of the entry point, or (its `multiview` option) from the instance
//! index of draws whose instance counts the backend multiplies by the views, which the draws
//! that read their counts from a buffer cannot be. Metal draws a primitive once per view by
//! itself (`setVertexAmplificationCount:viewMappings:`) and hands the view to the vertex and
//! fragment functions as `[[amplification_id]]`, which SPIRV-Cross never writes: `patch` turns
//! the constant zero into that input. Outside a multiview pass it reads zero, as before.
//!
//! With the view index SPIRV-Cross also gives the vertex function a `gl_Layer` output it never
//! writes. The slice of a view is the amplification's own (`renderTargetArrayIndexOffset`), and
//! Metal's validation refuses a function with that output in a pass that is not layered: the
//! output goes, unless the shader writes the slice itself.

use crate::{Error, Result};

/// What SPIRV-Cross declares in the entry point without its `multiview` option.
const ZERO: &str = "const uint gl_ViewIndex = 0;";
const INPUT: &str = "uint gl_ViewIndex [[amplification_id]]";
const LAYER: &str = "uint gl_Layer [[render_target_array_index]];";

/// The MSL of the vertex or fragment function `entry`, its view index (if it reads one) an
/// input of the function.
pub(crate) fn patch(msl: &str, entry: &str) -> Result<String> {
    if !msl.contains("gl_ViewIndex") {
        return Ok(msl.to_string());
    }
    let lost = |what: &str| Error::Backend(format!("the view index on Metal: {what} is not in SPIRV-Cross's MSL"));
    let zero = msl.find(ZERO).ok_or_else(|| lost("its declaration"))?;
    let zero_start = msl[..zero].rfind('\n').map_or(0, |i| i + 1);
    let zero_end = msl[zero..].find('\n').map_or(msl.len(), |i| zero + i + 1);
    // The entry point's signature is one line, its parameters up to the last parenthesis.
    let name = format!(" {entry}(");
    let mut at = 0;
    let signature = msl[..zero_start]
        .split_inclusive('\n')
        .find_map(|line| {
            let start = at;
            at += line.len();
            let open = line.find(&name).filter(|_| line.starts_with("vertex ") || line.starts_with("fragment "))? + name.len();
            let close = line.rfind(')').filter(|close| *close >= open)?;
            Some((start + open, start + close))
        })
        .ok_or_else(|| lost("the entry point"))?;
    let (open, close) = signature;
    let separator = if msl[open..close].trim().is_empty() { "" } else { ", " };
    let mut out = [&msl[..close], separator, INPUT, &msl[close..zero_start], &msl[zero_end..]].concat();
    // Only declared: nothing writes it.
    if let Some(layer) = out.find(LAYER).filter(|_| out.matches("gl_Layer").count() == 1) {
        let start = out[..layer].rfind('\n').map_or(0, |i| i + 1);
        let end = out[layer..].find('\n').map_or(out.len(), |i| layer + i + 1);
        out.replace_range(start..end, "");
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_view_becomes_an_input() {
        let msl = "struct vs_out\n{\n    float4 gl_Position [[position]];\n    uint gl_Layer [[render_target_array_index]];\n};\n\nvertex vs_out vs(constant type_Eyes& Eyes [[buffer(0)]], uint gl_VertexIndex [[vertex_id]])\n{\n    vs_out out = {};\n    const uint gl_ViewIndex = 0;\n    out.gl_Position = float4(Eyes.depth[gl_ViewIndex].x);\n    return out;\n}\n";
        let want = "struct vs_out\n{\n    float4 gl_Position [[position]];\n};\n\nvertex vs_out vs(constant type_Eyes& Eyes [[buffer(0)]], uint gl_VertexIndex [[vertex_id]], uint gl_ViewIndex [[amplification_id]])\n{\n    vs_out out = {};\n    out.gl_Position = float4(Eyes.depth[gl_ViewIndex].x);\n    return out;\n}\n";
        assert_eq!(patch(msl, "vs").unwrap(), want);
    }

    #[test]
    fn the_only_input() {
        let msl = "float4 ps(uint gl_ViewIndex)\n{\n    return float4(gl_ViewIndex);\n}\n\nfragment ps_out ps()\n{\n    const uint gl_ViewIndex = 0;\n    return ps(gl_ViewIndex);\n}\n";
        let want = "float4 ps(uint gl_ViewIndex)\n{\n    return float4(gl_ViewIndex);\n}\n\nfragment ps_out ps(uint gl_ViewIndex [[amplification_id]])\n{\n    return ps(gl_ViewIndex);\n}\n";
        assert_eq!(patch(msl, "ps").unwrap(), want);
    }

    #[test]
    fn a_written_slice_stays() {
        let msl = "struct vs_out\n{\n    uint gl_Layer [[render_target_array_index]];\n};\n\nvertex vs_out vs()\n{\n    vs_out out = {};\n    const uint gl_ViewIndex = 0;\n    out.gl_Layer = gl_ViewIndex;\n    return out;\n}\n";
        let want = "struct vs_out\n{\n    uint gl_Layer [[render_target_array_index]];\n};\n\nvertex vs_out vs(uint gl_ViewIndex [[amplification_id]])\n{\n    vs_out out = {};\n    out.gl_Layer = gl_ViewIndex;\n    return out;\n}\n";
        assert_eq!(patch(msl, "vs").unwrap(), want);
    }

    #[test]
    fn nothing_without_a_view() {
        let msl = "fragment ps_out ps()\n{\n    ps_out out = {};\n    return out;\n}\n";
        assert_eq!(patch(msl, "ps").unwrap(), msl);
    }

    #[test]
    fn an_unknown_shape_is_an_error() {
        assert!(patch("fragment ps_out ps()\n{\n    uint gl_ViewIndex = spvViewMask[0];\n}\n", "ps").is_err());
        assert!(patch("fragment ps_out other()\n{\n    const uint gl_ViewIndex = 0;\n}\n", "ps").is_err());
    }
}
