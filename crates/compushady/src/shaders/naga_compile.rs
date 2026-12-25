//! WGSL/GLSL front ends and SPIR-V/HLSL/MSL back ends through naga, with compushady's binding model.
//!
//! WGSL and GLSL resources keep whatever `@group/@binding` the author wrote; compushady assigns
//! them, in binding order, to the CBV/SRV/UAV/sampler slots passed to `Compute` (as the legacy
//! `compushady_naga` did): `var<uniform>` → CBV, read-only storage buffers and sampled textures →
//! SRV, writable storage buffers/textures → UAV, samplers → sampler.

use naga::back::spv;
use naga::valid::{Capabilities, ValidationFlags, Validator};
use naga::{AddressSpace, ImageClass, Module, ResourceBinding, ShaderStage, StorageAccess, TypeInner};

use crate::BindingClass;

use crate::shaders::{naga_diagnostic, shader_error};
use crate::Result;

pub fn parse_wgsl(source: &str) -> Result<Module> {
    if cfg!(target_arch = "wasm32") { cached_wgsl(source) } else { parse_wgsl_now(source) }
}

/// `source` parsed once: a pipeline parses each of its stages again and again (reflection,
/// layout, code), and a browser has one thread for it.
pub(crate) fn cached_wgsl(source: &str) -> Result<Module> {
    thread_local!(static KEPT: std::cell::RefCell<std::collections::VecDeque<(String, Module)>> = const { std::cell::RefCell::new(std::collections::VecDeque::new()) });
    if let Some(m) = KEPT.with_borrow(|k| k.iter().find(|(s, _)| s == source).map(|(_, m)| m.clone())) {
        return Ok(m);
    }
    let module = parse_wgsl_now(source)?;
    KEPT.with_borrow_mut(|k| {
        if k.len() >= 64 {
            k.pop_front();
        }
        k.push_back((source.to_string(), module.clone()));
    });
    Ok(module)
}

fn parse_wgsl_now(source: &str) -> Result<Module> {
    naga::front::wgsl::parse_str(source)
        .map_err(|e| shader_error(e.emit_to_string(source), vec![naga_diagnostic(e.message().to_string(), e.location(source))]))
}

pub fn parse_glsl(source: &str) -> Result<Module> {
    let mut frontend = naga::front::glsl::Frontend::default();
    frontend.parse(&naga::front::glsl::Options::from(ShaderStage::Compute), source).map_err(|e| {
        let diagnostics = e.errors.iter().map(|err| naga_diagnostic(err.kind.to_string(), err.location(source))).collect();
        shader_error(e.emit_to_string(source), diagnostics)
    })
}

pub fn parse_spirv(words: &[u8]) -> Result<Module> {
    naga::front::spv::parse_u8_slice(words, &naga::front::spv::Options::default()).map_err(|e| shader_error(format!("{e}"), Vec::new()))
}

/// Class of a global resource, `None` for non-resources.
pub fn binding_class(module: &Module, var: &naga::GlobalVariable) -> Option<BindingClass> {
    match var.space {
        AddressSpace::Uniform => Some(BindingClass::Cbv),
        AddressSpace::Storage { access } => Some(if access.contains(StorageAccess::STORE) { BindingClass::Uav } else { BindingClass::Srv }),
        AddressSpace::Handle => {
            let mut ty = &module.types[var.ty].inner;
            if let TypeInner::BindingArray { base, .. } = ty {
                ty = &module.types[*base].inner;
            }
            match ty {
                TypeInner::Sampler { .. } => Some(BindingClass::Sampler),
                TypeInner::Image { class: ImageClass::Storage { access, .. }, .. } => {
                    Some(if access.contains(StorageAccess::STORE) { BindingClass::Uav } else { BindingClass::Srv })
                }
                TypeInner::Image { .. } => Some(BindingClass::Srv),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Reassign every resource to `@group(0) @binding(base + index)` (index per class, in the
/// author's `(group, binding)` order).
pub fn remap_to_compushady(module: &mut Module) {
    let mut vars: Vec<_> = module
        .global_variables
        .iter()
        .filter_map(|(h, v)| Some((h, binding_class(module, v)?, v.binding.clone()?)))
        .collect();
    vars.sort_by_key(|(_, _, b)| (b.group, b.binding));
    let mut counters = [0u32; 4];
    for (handle, class, _) in vars {
        let slot = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => 3,
        };
        let binding = class.spirv_base() + counters[slot];
        counters[slot] += 1;
        module.global_variables.get_mut(handle).binding = Some(ResourceBinding { group: 0, binding });
    }
}

pub fn validate(module: &Module) -> Result<naga::valid::ModuleInfo> {
    Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(module)
        .map_err(|e| shader_error(format!("{:?}", e.into_inner()), Vec::new()))
}

/// The resources of `module` (remapped) that `entry_point` uses; every declared one when the
/// module does not validate or has no such entry point (compiling it reports why).
pub fn reflect_entry(module: &Module, entry_point: &str) -> crate::shaders::Reflection {
    let found = validate(module).ok().and_then(|info| {
        let ep = any_entry(module, entry_point).ok()?;
        let index = module.entry_points.iter().position(|e| std::ptr::eq(e, ep))?;
        Some((info, index))
    });
    match found {
        Some((info, index)) => {
            let uses = info.get_entry_point(index);
            crate::shaders::reflect::reflect_naga(module, Some(&|h| !uses[h].is_empty()))
        }
        None => crate::shaders::reflect::reflect_naga(module, None),
    }
}

/// Any entry point (compute, vertex or fragment) by name; `main` also selects a module's only one.
pub(crate) fn any_entry<'m>(module: &'m Module, entry_point: &str) -> Result<&'m naga::EntryPoint> {
    module
        .entry_points
        .iter()
        .find(|e| e.name == entry_point)
        .or_else(|| module.entry_points.iter().find(|_| entry_point == "main" && module.entry_points.len() == 1))
        .ok_or_else(|| shader_error(format!("entry point '{entry_point}' not found"), Vec::new()))
}

/// SPIR-V for a single entry point (compute, or vertex/fragment for a Rasterizer). Returns
/// `(spirv, entry name, workgroup size)`.
pub fn to_spirv(module: &Module, entry_point: &str) -> Result<(Vec<u8>, String, [u32; 3])> {
    to_spirv_with(module, entry_point, crate::shaders::WgslOptions::default())
}

/// [`to_spirv`] with `options` (naga's loop guard).
pub fn to_spirv_with(module: &Module, entry_point: &str, options: crate::shaders::WgslOptions) -> Result<(Vec<u8>, String, [u32; 3])> {
    let loop_bounding = options.loop_bounding;
    let info = validate(module)?;
    let ep = any_entry(module, entry_point)?;
    let options = spv::Options {
        lang_version: (1, 3),
        // No ADJUST_COORDINATE_SPACE: compushady's SPIR-V keeps D3D's (and WGSL's) y-up clip
        // space, the Vulkan backend flips the viewport instead.
        flags: spv::WriterFlags::empty(),
        force_loop_bounding: loop_bounding,
        ..Default::default()
    };
    let pipeline = spv::PipelineOptions { shader_stage: ep.stage, entry_point: ep.name.clone() };
    let words = spv::write_vec(module, &info, &options, Some(&pipeline)).map_err(|e| shader_error(format!("{e}"), Vec::new()))?;
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok((bytes, ep.name.clone(), ep.workgroup_size))
}

/// `source` with every `override` replaced by a value: the one in `overrides` (by name, or by
/// the decimal number of its `@id`), else its default. What is left has no overrides, so every
/// compile of it (SPIR-V, HLSL, MSL, WGSL) is the ordinary one.
pub fn resolve_overrides(source: &str, overrides: &[(&str, f64)]) -> Result<String> {
    let module = parse_wgsl(source)?;
    let info = validate(&module)?;
    for (name, _) in overrides {
        let id: Option<u16> = name.parse().ok();
        if !module.overrides.iter().any(|(_, o)| if o.id.is_some() { o.id == id } else { o.name.as_deref() == Some(*name) }) {
            return Err(shader_error(format!("the shader has no override `{name}` (an override with an @id is named by its number)"), Vec::new()));
        }
    }
    let constants: naga::back::PipelineConstants = overrides.iter().map(|(name, value)| (name.to_string(), *value)).collect();
    let (module, info) = naga::back::pipeline_constants::process_overrides(&module, &info, None, &constants).map_err(|e| shader_error(format!("{e}"), Vec::new()))?;
    naga::back::wgsl::write_string(&module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|e| shader_error(format!("{e}"), Vec::new()))
}

/// WGSL text for a module (used by the webgpu backend and for debugging).
pub fn to_wgsl(module: &Module) -> Result<String> {
    let info = validate(module)?;
    naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|e| shader_error(format!("{e}"), Vec::new()))
}

/// Whether a module has 64-bit atomics (`atomic<u64>` or `atomic<i64>`), which DXC compiles to
/// DXIL only at shader model 6.6.
fn uses_int64_atomics(module: &Module) -> bool {
    module.types.iter().any(|(_, ty)| matches!(ty.inner, TypeInner::Atomic(naga::Scalar { width: 8, .. })))
}

/// Whether a module reads `@builtin(view_index)` (HLSL `SV_ViewID`), which exists from shader
/// model 6.1: as an entry point argument or result, or a member of a struct (one of those).
fn uses_view_index(module: &Module) -> bool {
    let view = |b: &Option<naga::Binding>| matches!(b, Some(naga::Binding::BuiltIn(naga::BuiltIn::ViewIndex)));
    module.entry_points.iter().any(|e| e.function.arguments.iter().any(|a| view(&a.binding)) || e.function.result.as_ref().is_some_and(|r| view(&r.binding)))
        || module.types.iter().any(|(_, ty)| matches!(&ty.inner, TypeInner::Struct { members, .. } if members.iter().any(|m| view(&m.binding))))
}

/// The DXC profile of an entry point (`cs_6_0`, `vs_6_0` or `ps_6_0`; the 6.1 ones for modules
/// that read the view index, the 6.6 ones for modules with 64-bit atomics).
pub fn hlsl_profile(module: &Module, entry_point: &str) -> Result<&'static str> {
    let sm66 = uses_int64_atomics(module);
    let sm61 = uses_view_index(module);
    Ok(match any_entry(module, entry_point)?.stage {
        ShaderStage::Vertex if sm61 && !sm66 => "vs_6_1",
        ShaderStage::Fragment if sm61 && !sm66 => "ps_6_1",
        ShaderStage::Compute if sm61 && !sm66 => "cs_6_1",
        ShaderStage::Vertex if sm66 => "vs_6_6",
        ShaderStage::Fragment if sm66 => "ps_6_6",
        ShaderStage::Compute if sm66 => "cs_6_6",
        ShaderStage::Vertex => "vs_6_0",
        ShaderStage::Fragment => "ps_6_0",
        ShaderStage::Compute => "cs_6_0",
        other => return Err(shader_error(format!("{other:?} shaders are not supported"), Vec::new())),
    })
}

/// The HLSL register (`b#`) of the module's immediates, `None` without any: right after every
/// uniform the module declares, read by the pipeline's entry points or not. The D3D12 pipeline
/// puts the root constants there (`ShaderSource::push_register`).
pub fn immediates_register(module: &Module) -> Option<u32> {
    module.global_variables.iter().any(|(_, v)| v.space == AddressSpace::Immediate).then(|| module.global_variables.iter().filter(|(_, v)| v.space == AddressSpace::Uniform).count() as u32)
}

/// HLSL for an entry point (compute, vertex or fragment), resources at `register(b#/t#/u#/s#)` in space 0 following
/// compushady's slots. Returns `(hlsl, entry name in the HLSL, workgroup size)`.
pub fn to_hlsl(module: &Module, entry_point: &str) -> Result<(String, String, [u32; 3])> {
    to_hlsl_with(module, entry_point, crate::shaders::WgslOptions::default())
}

/// [`to_hlsl`] with `options` (naga's loop guard).
pub fn to_hlsl_with(module: &Module, entry_point: &str, options: crate::shaders::WgslOptions) -> Result<(String, String, [u32; 3])> {
    use naga::back::hlsl;
    let loop_bounding = options.loop_bounding;
    let info = validate(module)?;
    let ep = any_entry(module, entry_point)?;
    let mut binding_map = hlsl::BindingMap::default();
    for (_, var) in module.global_variables.iter() {
        if let Some(rb) = var.binding.clone() {
            let register = match rb.binding {
                b if b >= 3072 => b - 3072,
                b if b >= 2048 => b - 2048,
                b if b >= 1024 => b - 1024,
                b => b,
            };
            binding_map.insert(rb, hlsl::BindTarget { space: 0, register, ..Default::default() });
        }
    }
    let cbv_count = immediates_register(module).unwrap_or(0);
    let options = hlsl::Options {
        // naga writes the same text for 64-bit atomics at 6.0 and 6.6; the profile is what DXC
        // checks (`hlsl_profile`).
        shader_model: if uses_int64_atomics(module) {
            hlsl::ShaderModel::V6_6
        } else if uses_view_index(module) {
            hlsl::ShaderModel::V6_1
        } else {
            hlsl::ShaderModel::V6_0
        },
        binding_map,
        immediates_target: Some(hlsl::BindTarget { space: 0, register: cbv_count, ..Default::default() }),
        force_loop_bounding: loop_bounding,
        ..Default::default()
    };
    let pipeline = hlsl::PipelineOptions { entry_point: Some((ep.stage, ep.name.clone())) };
    let mut out = String::new();
    let reflection = hlsl::Writer::new(&mut out, &options, &pipeline)
        .write(module, &info, None)
        .map_err(|e| shader_error(format!("{e}"), Vec::new()))?;
    let name = reflection
        .entry_point_names
        .into_iter()
        .next()
        .ok_or_else(|| shader_error("no entry point written", Vec::new()))?
        .map_err(|e| shader_error(format!("{e}"), Vec::new()))?;
    Ok((wide_literals(&direct_samplers(&out)), name, ep.workgroup_size))
}

/// naga writes 64-bit integer literals with the suffixes `uL` and `L`, which DXC reads as 32-bit
/// (`4294967296uL` is 0). Write them as `ull` and `ll`, which DXC reads as 64-bit. Float literals
/// (`1.5L`, `1e20L`) are left alone: only a token of decimal digits takes the new suffix.
fn wide_literals(hlsl: &str) -> String {
    let bytes = hlsl.as_bytes();
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = String::with_capacity(hlsl.len());
    let (mut i, mut copied) = (0, 0);
    while i < bytes.len() {
        if !bytes[i].is_ascii_digit() || (i > 0 && (ident(bytes[i - 1]) || bytes[i - 1] == b'.')) {
            i += 1;
            continue;
        }
        let end = i + bytes[i..].iter().take_while(|b| b.is_ascii_digit()).count();
        let rest = &bytes[end..];
        let (suffix, new) = if rest.starts_with(b"uL") { (2, "ull") } else if rest.starts_with(b"L") { (1, "ll") } else { (0, "") };
        if suffix > 0 && rest.get(suffix).is_none_or(|&b| !ident(b) && b != b'.') {
            out.push_str(&hlsl[copied..end]);
            out.push_str(new);
            copied = end + suffix;
        }
        i = end + suffix;
    }
    out.push_str(&hlsl[copied..]);
    out
}

/// naga declares samplers as entries of a 2048-wide sampler heap indexed through a per-group
/// index buffer (naga's D3D12 model). compushady binds samplers at `register(s#)`, so turn
/// `static const SamplerState x = nagaSamplerHeap[nagaGroup0SamplerIndexArray[N]];` into
/// `SamplerState x : register(sN);` and drop the heap declarations.
fn direct_samplers(hlsl: &str) -> String {
    let mut out = String::with_capacity(hlsl.len());
    for line in hlsl.lines() {
        let trimmed = line.trim();
        if (trimmed.starts_with("SamplerState nagaSamplerHeap[")
            || trimmed.starts_with("SamplerComparisonState nagaComparisonSamplerHeap[")
            || (trimmed.starts_with("StructuredBuffer<uint> nagaGroup") && trimmed.contains("SamplerIndexArray")))
            && trimmed.ends_with(';')
        {
            continue;
        }
        if let Some(rewritten) = rewrite_sampler_alias(trimmed) {
            out.push_str(&rewritten);
        } else {
            out.push_str(line);
        }
        out.push('\n');
    }
    out
}

fn rewrite_sampler_alias(line: &str) -> Option<String> {
    let rest = line.strip_prefix("static const ")?;
    let (ty, rest) = rest.split_once(' ')?;
    if ty != "SamplerState" && ty != "SamplerComparisonState" {
        return None;
    }
    let (name, rest) = rest.split_once(" = ")?;
    let index = rest.split("SamplerIndexArray[").nth(1)?.split(']').next()?;
    index.parse::<u32>().ok()?;
    if !rest.starts_with("naga") || !rest.ends_with("]];") {
        return None;
    }
    Some(format!("{ty} {name} : register(s{index});"))
}

#[cfg(test)]
mod tests {
    use super::*;

    const STORAGE: &str = "@group(0) @binding(0) var<storage, read_write> slots: array<atomic<u64>>;
@compute @workgroup_size(1) fn main() { atomicMin(&slots[0], 1lu); }";
    const WORKGROUP: &str = "@group(0) @binding(0) var<storage, read_write> out: array<u64>;
var<workgroup> shared_min: atomic<i64>;
@compute @workgroup_size(1) fn main() { atomicMin(&shared_min, 1li); out[0] = u64(atomicLoad(&shared_min)); }";
    const PLAIN: &str = "@group(0) @binding(0) var<storage, read_write> out: array<atomic<u32>>;
@group(0) @binding(1) var<storage, read_write> wide: array<u64>;
@compute @workgroup_size(1) fn main() { atomicMin(&out[0], 1u); wide[0] = 1lu << 40u; }";

    #[test]
    fn int64_atomics_raise_the_profile_to_6_6() {
        for source in [STORAGE, WORKGROUP] {
            let module = parse_wgsl(source).unwrap();
            assert!(uses_int64_atomics(&module), "{source}");
            assert_eq!(hlsl_profile(&module, "main").unwrap(), "cs_6_6");
        }
        // 32-bit atomics and plain 64-bit integers stay at 6.0.
        let module = parse_wgsl(PLAIN).unwrap();
        assert!(!uses_int64_atomics(&module));
        assert_eq!(hlsl_profile(&module, "main").unwrap(), "cs_6_0");
    }

    #[test]
    fn wide_literals_are_64_bit_for_dxc() {
        assert_eq!(
            wide_literals("x = 4294967296uL + 1L - (-9223372036854775807L - 1L); y = 1.5L + 2.0e20L + 1e20L; uint64_t _e12 = 3uL; z = 7u + int(5);"),
            "x = 4294967296ull + 1ll - (-9223372036854775807ll - 1ll); y = 1.5L + 2.0e20L + 1e20L; uint64_t _e12 = 3ull; z = 7u + int(5);"
        );
        let (hlsl, _, _) = to_hlsl(&parse_wgsl(STORAGE.replace("1lu", "0x100000000lu").as_str()).unwrap(), "main").unwrap();
        assert!(hlsl.contains("4294967296ull") && !hlsl.contains("uL"), "{hlsl}");
    }

    #[test]
    fn int64_atomics_in_hlsl() {
        let (hlsl, _, _) = to_hlsl(&parse_wgsl(STORAGE).unwrap(), "main").unwrap();
        assert!(hlsl.contains("InterlockedMin64"), "{hlsl}");
    }
}
