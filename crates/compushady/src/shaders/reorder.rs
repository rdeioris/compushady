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
//! The hit object forms (`dx::HitObject`) are left to DXC: D3D12 Shader Model 6.9 only.

/// The name the call is renamed to (inside namespace `dx`).
const RENAMED: &str = "compushady_MaybeReorderThread";

/// HLSL text calling `MaybeReorderThread`.
pub(crate) fn uses_reorder(text: &str) -> bool {
    text.contains("MaybeReorderThread")
}

/// lib_6_9 for a ray tracing library `target` below it whose `text` calls
/// `MaybeReorderThread` (D3D12 devices that reorder compile it so; see
/// `ShaderSource::reorder_dxil`).
pub(crate) fn raised_profile(target: &str, text: &str) -> Option<String> {
    (target.starts_with("lib_") && shader_model(target).is_some_and(|sm| sm < (6, 9)) && uses_reorder(text)).then(|| "lib_6_9".to_string())
}

/// Shader model of a DXC profile (`lib_6_9` -> (6, 9)).
fn shader_model(target: &str) -> Option<(u32, u32)> {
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

const OP_EXTENSION: u32 = 10;
const OP_CAPABILITY: u32 = 17;
const CAPABILITY_EXT: u32 = 5388;
const CAPABILITY_NV: u32 = 5383;
const OP_REORDER_HINT_EXT: u32 = 5314;
const OP_REORDER_HINT_NV: u32 = 5280;
const EXTENSION_EXT: &str = "SPV_EXT_shader_invocation_reorder";
const EXTENSION_NV: &str = "SPV_NV_shader_invocation_reorder";

/// A SPIR-V literal string's words (nul terminated, padded to a word).
fn string_words(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The module rewritten for a device that takes `to`, or None when it needs no change (no
/// reordering in it, or a device with the EXT extension).
pub(crate) fn patch(words: &[u32], to: Reorder) -> Option<Vec<u32>> {
    if to == Reorder::Ext || words.len() < 5 {
        return None;
    }
    let extension_ext = string_words(EXTENSION_EXT);
    let mut out = words[..5].to_vec();
    let mut changed = false;
    let mut offset = 5;
    while offset < words.len() {
        let len = (words[offset] >> 16) as usize;
        if len == 0 || offset + len > words.len() {
            return None;
        }
        let op = words[offset] & 0xffff;
        let instruction = &words[offset..offset + len];
        offset += len;
        let replacement: Option<Vec<u32>> = match op {
            OP_CAPABILITY if len == 2 && instruction[1] == CAPABILITY_EXT => Some(if to == Reorder::Nv { vec![instruction[0], CAPABILITY_NV] } else { vec![] }),
            OP_EXTENSION if instruction[1..] == extension_ext[..] => Some(if to == Reorder::Nv {
                let name = string_words(EXTENSION_NV);
                let mut i = vec![((name.len() as u32 + 1) << 16) | OP_EXTENSION];
                i.extend(name);
                i
            } else {
                vec![]
            }),
            OP_REORDER_HINT_EXT if len == 3 => Some(if to == Reorder::Nv { vec![(3 << 16) | OP_REORDER_HINT_NV, instruction[1], instruction[2]] } else { vec![] }),
            _ => None,
        };
        match replacement {
            Some(r) => {
                out.extend(r);
                changed = true;
            }
            None => out.extend_from_slice(instruction),
        }
    }
    changed.then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::dxc::{self, DxcOutput};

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
        assert!(patch(&code, Reorder::Ext).is_none());
        let nv = patch(&code, Reorder::Nv).unwrap();
        assert!(ops(&nv).contains(&OP_REORDER_HINT_NV) && !ops(&nv).contains(&OP_REORDER_HINT_EXT));
        assert!(nv.windows(2).any(|w| w == [(2 << 16) | OP_CAPABILITY, CAPABILITY_NV]));
        let none = patch(&code, Reorder::None).unwrap();
        assert!(!ops(&none).contains(&OP_REORDER_HINT_EXT));
        assert!(!none.windows(2).any(|w| w == [(2 << 16) | OP_CAPABILITY, CAPABILITY_EXT]));
        assert_eq!(none.len(), code.len() - 2 - 3 - (1 + string_words(EXTENSION_EXT).len()));
        // A library without the call is left alone.
        let plain = words(&dxc::compile(&RAYGEN.replace("dx::MaybeReorderThread(i & 7, 3);", ""), "", "lib_6_6", DxcOutput::Spirv, &[]).unwrap());
        assert!(patch(&plain, Reorder::None).is_none());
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
