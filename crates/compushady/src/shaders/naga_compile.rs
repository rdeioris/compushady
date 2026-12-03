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
fn any_entry<'m>(module: &'m Module, entry_point: &str) -> Result<&'m naga::EntryPoint> {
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
    let info = validate(module)?;
    let ep = any_entry(module, entry_point)?;
    let options = spv::Options {
        lang_version: (1, 3),
        // No ADJUST_COORDINATE_SPACE: compushady's SPIR-V keeps D3D's (and WGSL's) y-up clip
        // space, the Vulkan backend flips the viewport instead.
        flags: spv::WriterFlags::empty(),
        ..Default::default()
    };
    let pipeline = spv::PipelineOptions { shader_stage: ep.stage, entry_point: ep.name.clone() };
    let words = spv::write_vec(module, &info, &options, Some(&pipeline)).map_err(|e| shader_error(format!("{e}"), Vec::new()))?;
    let bytes = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    Ok((bytes, ep.name.clone(), ep.workgroup_size))
}

/// WGSL text for a module (used by the wgpu/WebGPU path and for debugging).
pub fn to_wgsl(module: &Module) -> Result<String> {
    let info = validate(module)?;
    naga::back::wgsl::write_string(module, &info, naga::back::wgsl::WriterFlags::empty()).map_err(|e| shader_error(format!("{e}"), Vec::new()))
}

/// The DXC profile of an entry point (`cs_6_0`, `vs_6_0` or `ps_6_0`).
pub fn hlsl_profile(module: &Module, entry_point: &str) -> Result<&'static str> {
    Ok(match any_entry(module, entry_point)?.stage {
        ShaderStage::Vertex => "vs_6_0",
        ShaderStage::Fragment => "ps_6_0",
        ShaderStage::Compute => "cs_6_0",
        other => return Err(shader_error(format!("{other:?} shaders are not supported"), Vec::new())),
    })
}

/// HLSL for an entry point (compute, vertex or fragment), resources at `register(b#/t#/u#/s#)` in space 0 following
/// compushady's slots. Returns `(hlsl, entry name in the HLSL, workgroup size)`.
pub fn to_hlsl(module: &Module, entry_point: &str) -> Result<(String, String, [u32; 3])> {
    use naga::back::hlsl;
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
    // Push constants: compushady's D3D12 root constants live right after the CBVs.
    let cbv_count = module.global_variables.iter().filter(|(_, v)| v.space == AddressSpace::Uniform).count() as u32;
    let options = hlsl::Options {
        shader_model: hlsl::ShaderModel::V6_0,
        binding_map,
        immediates_target: Some(hlsl::BindTarget { space: 0, register: cbv_count, ..Default::default() }),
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
    Ok((direct_samplers(&out), name, ep.workgroup_size))
}

/// naga declares samplers as entries of a 2048-wide sampler heap indexed through a per-group
/// index buffer (wgpu's D3D12 model). compushady binds samplers at `register(s#)`, so turn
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
