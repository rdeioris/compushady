//! Shader Execution Reordering's hint form, `dx::MaybeReorderThread(hint, bits)` (HLSL Shader
//! Model 6.9), in every ray tracing library.
//!
//! D3D12 with a `lib_6_9` (or later) target gets DXC's own intrinsic. Everywhere else DXC
//! cannot compile it (SPIR-V: "intrinsic function unimplemented"; DXIL below 6.9: "requires
//! shader model 6.9"), so the library is compiled with a prelude that renames the call to a
//! function of compushady's:
//! - SPIR-V: `OpReorderThreadWithHintEXT` (SPV_EXT_shader_invocation_reorder), which the
//!   Vulkan backend keeps, turns into its NV twin or removes, as the device allows
//!   ([`patch`]); SPIRV-Cross gets it removed.
//! - Metal's ray tracing pipelines (`shaders::rt_emulation`, one compute shader): its prelude
//!   makes the call do nothing, since DXC allows it only in ray tracing stages.
//! - DXIL below 6.9: an empty function. Reordering only changes which threads run together,
//!   never a result, so doing nothing is always correct. A D3D12 device that reorders (Shader
//!   Model 6.9 through the Agility SDK, `COMPUSHADY_D3D12_SDK`) compiles such a library as
//!   lib_6_9 instead ([`raised_profile`]), when the call is in the library's own source, with
//!   payload access qualifiers off as below 6.7.
//!
//! The hit object forms (`dx::HitObject`) are `hit_object`'s; [`patch`] does their SPIR-V too.

use crate::{Error, Result};

/// The name the call is renamed to (inside namespace `dx`).
pub(crate) const RENAMED: &str = "compushady_MaybeReorderThread";

/// HLSL text calling `MaybeReorderThread`.
pub(crate) fn uses_reorder(text: &str) -> bool {
    text.contains("MaybeReorderThread")
}

/// lib_6_9 for a ray tracing library `target` below it whose `text` calls
/// `MaybeReorderThread` or uses `dx::HitObject` (D3D12 devices that have them compile it so; see
/// `ShaderSource::reorder_dxil`).
pub(crate) fn raised_profile(target: &str, text: &str) -> Option<String> {
    (target.starts_with("lib_") && shader_model(target).is_some_and(|sm| sm < (6, 9)) && (uses_reorder(text) || super::hit_object::uses_hit_objects(text))).then(|| "lib_6_9".to_string())
}

/// Shader model of a DXC profile (`lib_6_9` -> (6, 9)).
pub(crate) fn shader_model(target: &str) -> Option<(u32, u32)> {
    let mut parts = target.rsplit('_');
    let minor = parts.next()?.parse().ok()?;
    let major = parts.next()?.parse().ok()?;
    Some((major, minor))
}

/// The prelude a ray tracing library needs for `dx::MaybeReorderThread(hint, bits)`, if any.
/// It ends with `#line 1`, so diagnostics keep the source's line numbers.
pub(crate) fn prelude(target: &str, spirv: bool) -> Option<String> {
    if !target.starts_with("lib_") {
        return None;
    }
    let declaration = if spirv {
        // OpReorderThreadWithHintEXT (5314), capability ShaderInvocationReorderEXT (5388).
        format!(
            "namespace dx {{ [[vk::ext_extension(\"SPV_EXT_shader_invocation_reorder\")]] [[vk::ext_capability(5388)]] \
             [[vk::ext_instruction(5314)]] void {RENAMED}(uint hint, uint bits); }}"
        )
    } else if shader_model(target).is_some_and(|sm| sm < (6, 9)) {
        format!("namespace dx {{ static void {RENAMED}(uint hint, uint bits) {{}} }}")
    } else {
        return None;
    };
    Some(format!("{declaration}\n#define MaybeReorderThread {RENAMED}\n#line 1\n"))
}

/// What a Vulkan device takes of `OpReorderThreadWithHintEXT`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reorder {
    /// VK_EXT_ray_tracing_invocation_reorder: as it is.
    Ext,
    /// Only VK_NV_ray_tracing_invocation_reorder: as `OpReorderThreadWithHintNV`.
    Nv,
    /// Neither: removed.
    None,
}

const OP_NAME: u32 = 5;
const OP_EXTENSION: u32 = 10;
const OP_ENTRY_POINT: u32 = 15;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT_FALSE: u32 = 42;
const OP_SPEC_CONSTANT_TRUE: u32 = 48;
const OP_VARIABLE: u32 = 59;
const OP_DECORATE: u32 = 71;
const DECORATION_SPEC_ID: u32 = 1;
const OP_UNDEF: u32 = 1;
const CAPABILITY_EXT: u32 = 5388;
const CAPABILITY_NV: u32 = 5383;
const OP_REORDER_HINT_EXT: u32 = 5314;
/// `OpTypeHitObjectEXT`.
pub(crate) const HIT_OBJECT_TYPE_EXT: u32 = 5313;
const EXTENSION_EXT: &str = "SPV_EXT_shader_invocation_reorder";
const EXTENSION_NV: &str = "SPV_NV_shader_invocation_reorder";

/// SPV_EXT_shader_invocation_reorder's instructions and the ones of SPV_NV_shader_invocation_reorder
/// that take the same operands and do the same.
const EXT_TO_NV: [(u32, u32); 23] = [
    (HIT_OBJECT_TYPE_EXT, 5281),
    (OP_REORDER_HINT_EXT, 5280),
    (5315, 5279), // OpReorderThreadWithHitObject
    (5316, 5260), // OpHitObjectTraceRay
    (5318, 5259), // OpHitObjectRecordEmpty
    (5319, 5264), // OpHitObjectExecuteShader
    (5322, 5267), // OpHitObjectGetHitKind
    (5323, 5268), // OpHitObjectGetPrimitiveIndex
    (5324, 5269), // OpHitObjectGetGeometryIndex
    (5325, 5270), // OpHitObjectGetInstanceId
    (5326, 5271), // OpHitObjectGetInstanceCustomIndex
    (5327, 5255), // OpHitObjectGetObjectRayOrigin
    (5328, 5254), // OpHitObjectGetObjectRayDirection
    (5329, 5272), // OpHitObjectGetWorldRayDirection
    (5330, 5273), // OpHitObjectGetWorldRayOrigin
    (5331, 5253), // OpHitObjectGetObjectToWorld
    (5332, 5252), // OpHitObjectGetWorldToObject
    (5333, 5274), // OpHitObjectGetRayTMax
    (5347, 5275), // OpHitObjectGetRayTMin
    (5348, 5258), // OpHitObjectGetShaderBindingTableRecordIndex
    (5350, 5276), // OpHitObjectIsEmpty
    (5351, 5277), // OpHitObjectIsHit
    (5352, 5278), // OpHitObjectIsMiss
];

/// An instruction of SPV_EXT_shader_invocation_reorder on hit objects (every one but the type
/// and the hint).
fn is_hit_object_op(op: u32) -> bool {
    matches!(op, 5304..=5312 | 5315..=5333 | 5347..=5352)
}

/// A SPIR-V literal string's words (nul terminated, padded to a word).
fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The instructions of a SPIR-V module, each with its first word; None (the last one) where it
/// is malformed.
pub(crate) fn instructions(words: &[u32]) -> impl Iterator<Item = Option<&[u32]>> {
    let mut rest = words.get(5..).unwrap_or(&[]);
    std::iter::from_fn(move || {
        let len = (*rest.first()? >> 16) as usize;
        if len == 0 || len > rest.len() {
            rest = &[];
            return Some(None);
        }
        let (instruction, after) = rest.split_at(len);
        rest = after;
        Some(Some(instruction))
    })
}

/// The module rewritten for a device that takes `to`, with or without hit objects, or None when
/// it needs no change (no reordering in it, or a device with the EXT extension).
///
/// Without hit objects, a library compiled from `dx::HitObject` (`hit_object`) is switched to its
/// other path. One that declares the instructions itself has none: `Error::Unsupported`.
pub(crate) fn patch(words: &[u32], to: Reorder, hit_objects: bool) -> Result<Option<Vec<u32>>> {
    let hit_objects = hit_objects && to != Reorder::None;
    if words.len() < 5 {
        return Ok(None);
    }
    // The hit objects, and what else goes with them: the type, its pointers and their variables.
    let mut hit_ids = Vec::new();
    let mut spec_ids = Vec::new();
    let mut native = None;
    let mut uses_extension = false;
    for instruction in instructions(words) {
        let Some(i) = instruction else { return Ok(None) };
        match (i[0] & 0xffff, i.len()) {
            (OP_CAPABILITY, 2) if i[1] == CAPABILITY_EXT => uses_extension = true,
            (OP_DECORATE, 4) if i[2] == DECORATION_SPEC_ID => spec_ids.push(i[1]),
            // The constant that chooses the path: the only one DXC leaves without a SpecId
            // (`hit_object::finish_spirv`).
            (OP_SPEC_CONSTANT_TRUE, 3) if !spec_ids.contains(&i[2]) => native = Some(i[2]),
            (HIT_OBJECT_TYPE_EXT, 2) => hit_ids.push(i[1]),
            (OP_TYPE_POINTER, 4) if hit_ids.contains(&i[3]) => hit_ids.push(i[1]),
            (OP_VARIABLE, 4..) if hit_ids.contains(&i[1]) => hit_ids.push(i[2]),
            _ => {}
        }
    }
    let has_hit_objects = !hit_ids.is_empty();
    if !uses_extension || (to == Reorder::Ext && (hit_objects || !has_hit_objects)) {
        return Ok(None);
    }
    if has_hit_objects && !hit_objects && native.is_none() {
        return Err(Error::Unsupported(
            "hit object instructions (SPV_EXT_shader_invocation_reorder) on this device (Capabilities::hit_objects): a library using HLSL's dx::HitObject instead also runs without them".into(),
        ));
    }
    let extension_ext = string_words(EXTENSION_EXT);
    let mut out = words[..5].to_vec();
    for i in instructions(words).flatten() {
        let op = i[0] & 0xffff;
        if !hit_objects && has_hit_objects {
            match op {
                OP_NAME | HIT_OBJECT_TYPE_EXT | OP_TYPE_POINTER if hit_ids.contains(&i[1]) => continue,
                OP_VARIABLE if hit_ids.contains(&i[2]) => continue,
                OP_ENTRY_POINT => {
                    // Execution model, function, name (nul terminated), then the interface.
                    let name = i[3..].iter().position(|w| w.to_le_bytes().contains(&0)).map_or(i.len(), |n| n + 4);
                    let mut kept = i[..name].to_vec();
                    kept.extend(i[name..].iter().filter(|id| !hit_ids.contains(id)));
                    kept[0] = ((kept.len() as u32) << 16) | op;
                    out.extend(kept);
                    continue;
                }
                OP_SPEC_CONSTANT_TRUE if native == Some(i[2]) => {
                    out.extend([(3 << 16) | OP_CONSTANT_FALSE, i[1], i[2]]);
                    continue;
                }
                // The queries' results go unused.
                _ if is_hit_object_op(op) => {
                    if matches!(op, 5320 | 5322..=5333 | 5347..=5352) {
                        out.extend([(3 << 16) | OP_UNDEF, i[1], i[2]]);
                    }
                    continue;
                }
                _ => {}
            }
        }
        match (op, to) {
            (_, Reorder::Ext) => out.extend_from_slice(i),
            (OP_CAPABILITY, _) if i.get(1) == Some(&CAPABILITY_EXT) => {
                if to == Reorder::Nv {
                    out.extend([i[0], CAPABILITY_NV]);
                }
            }
            (OP_EXTENSION, _) if i[1..] == extension_ext[..] => {
                if to == Reorder::Nv {
                    let name = string_words(EXTENSION_NV);
                    out.push(((name.len() as u32 + 1) << 16) | OP_EXTENSION);
                    out.extend(name);
                }
            }
            (OP_REORDER_HINT_EXT, Reorder::None) => {}
            (_, Reorder::Nv) if op == HIT_OBJECT_TYPE_EXT || op == OP_REORDER_HINT_EXT || is_hit_object_op(op) => {
                let Some((_, nv)) = EXT_TO_NV.iter().find(|(ext, _)| *ext == op) else {
                    return Err(Error::Unsupported(format!("SPIR-V instruction {op} of SPV_EXT_shader_invocation_reorder on a device with only VK_NV_ray_tracing_invocation_reorder")));
                };
                out.push((i[0] & 0xffff_0000) | nv);
                out.extend_from_slice(&i[1..]);
            }
            _ => out.extend_from_slice(i),
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::dxc::{self, DxcOutput};

    const OP_REORDER_HINT_NV: u32 = 5280;

    const RAYGEN: &str = r#"
RWStructuredBuffer<uint> output : register(u0);
[shader("raygeneration")]
void main()
{
    uint i = DispatchRaysIndex().x;
    dx::MaybeReorderThread(i & 7, 3);
    output[i] = i * 2;
}
"#;

    fn ops(words: &[u32]) -> Vec<u32> {
        let mut v = Vec::new();
        let mut offset = 5;
        while offset < words.len() {
            v.push(words[offset] & 0xffff);
            offset += (words[offset] >> 16) as usize;
        }
        v
    }

    fn words(code: &[u8]) -> Vec<u32> {
        code.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn prelude_only_where_needed() {
        assert!(prelude("cs_6_6", true).is_none());
        assert!(prelude("lib_6_9", false).is_none());
        assert!(prelude("lib_6_10", false).is_none());
        assert!(prelude("lib_6_6", false).unwrap().contains("static void"));
        assert!(prelude("lib_6_3", true).unwrap().contains("5314"));
    }

    #[test]
    fn spirv_has_the_ext_hint_and_patches_to_nv_or_nothing() {
        if !dxc::available() {
            return;
        }
        let code = words(&dxc::compile(RAYGEN, "", "lib_6_6", DxcOutput::Spirv, &[]).unwrap());
        assert!(ops(&code).contains(&OP_REORDER_HINT_EXT));
        assert!(patch(&code, Reorder::Ext, true).unwrap().is_none());
        let nv = patch(&code, Reorder::Nv, true).unwrap().unwrap();
        assert!(ops(&nv).contains(&OP_REORDER_HINT_NV) && !ops(&nv).contains(&OP_REORDER_HINT_EXT));
        assert!(nv.windows(2).any(|w| w == [(2 << 16) | OP_CAPABILITY, CAPABILITY_NV]));
        let none = patch(&code, Reorder::None, false).unwrap().unwrap();
        assert!(!ops(&none).contains(&OP_REORDER_HINT_EXT));
        assert!(!none.windows(2).any(|w| w == [(2 << 16) | OP_CAPABILITY, CAPABILITY_EXT]));
        assert_eq!(none.len(), code.len() - 2 - 3 - (1 + string_words(EXTENSION_EXT).len()));
        // A library without the call is left alone.
        let plain = words(&dxc::compile(&RAYGEN.replace("dx::MaybeReorderThread(i & 7, 3);", ""), "", "lib_6_6", DxcOutput::Spirv, &[]).unwrap());
        assert!(patch(&plain, Reorder::None, false).unwrap().is_none());
    }

    #[test]
    fn dxil_compiles_below_and_at_6_9() {
        if !dxc::available() {
            return;
        }
        dxc::compile(RAYGEN, "", "lib_6_6", DxcOutput::Dxil, &[]).unwrap();
        dxc::compile(RAYGEN, "", "lib_6_9", DxcOutput::Dxil, &[]).unwrap();
    }

    #[test]
    fn errors_keep_their_line() {
        if !dxc::available() {
            return;
        }
        let broken = format!("{RAYGEN}\nvoid broken() {{ undefined_thing(); }}\n");
        let line = broken.lines().position(|l| l.contains("undefined_thing")).unwrap() + 1;
        let message = dxc::compile(&broken, "", "lib_6_6", DxcOutput::Spirv, &[]).unwrap_err().to_string();
        assert!(message.contains(&format!(":{line}:")), "{message}");
    }
}
