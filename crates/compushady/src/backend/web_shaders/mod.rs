//! Shaders for WebGPU, shared by the webgpu backend (browsers) and the wgpu backend: compushady's
//! SPIR-V or WGSL read into a naga module whose bindings follow compushady's binding model, ready
//! to be remapped to one bind group per class (0: CBV, 1: SRV, 2: UAV, 3: samplers).

pub(crate) mod packed_vectors;
pub(crate) mod texel_buffers;

use crate::backend::ComputeDescImpl;
use crate::types::*;
use crate::{Error, Result};

/// Map compushady's SPIR-V binding (set 0, base + index) to (class, index).
pub(crate) fn split_binding(binding: u32) -> (BindingClass, u32) {
    match binding {
        b if b >= 3072 => (BindingClass::Sampler, b - 3072),
        b if b >= 2048 => (BindingClass::Uav, b - 2048),
        b if b >= 1024 => (BindingClass::Srv, b - 1024),
        b => (BindingClass::Cbv, b),
    }
}

/// The bind group of a class.
pub(crate) fn group_of(class: BindingClass) -> usize {
    match class {
        BindingClass::Cbv => 0,
        BindingClass::Srv => 1,
        BindingClass::Uav => 2,
        BindingClass::Sampler => 3,
    }
}

/// naga cannot read storage images declared with an Unknown format (what DXC emits with
/// `-fspv-use-unknown-image-format`): give them a placeholder of the right scalar kind
/// (Rgba32f/ui/i); the backend then retypes them after the bound texture.
pub(crate) fn known_image_formats(code: &[u8]) -> Vec<u8> {
    let mut words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return code.to_vec();
    }
    // OpTypeInt (21): id -> signed; OpTypeFloat (22): id
    let mut ints = std::collections::HashMap::new();
    let mut floats = std::collections::HashSet::new();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if len == 0 || offset + len > words.len() {
            return code.to_vec();
        }
        match op {
            21 if len >= 4 => {
                ints.insert(words[offset + 1], words[offset + 3] != 0);
            }
            22 if len >= 3 => {
                floats.insert(words[offset + 1]);
            }
            // OpTypeImage: result, sampled type, dim, depth, arrayed, ms, sampled, format
            25 if len >= 9 && words[offset + 7] == 2 && words[offset + 8] == 0 => {
                let sampled_type = words[offset + 2];
                words[offset + 8] = match ints.get(&sampled_type) {
                    Some(true) => 21,  // Rgba32i
                    Some(false) => 30, // Rgba32ui
                    None if floats.contains(&sampled_type) => 1, // Rgba32f
                    None => 0,
                };
            }
            _ => {}
        }
        offset += len;
    }
    // naga splits the coordinates of arrayed images with a vector type of the coordinate's
    // scalar kind it expects to exist, but only creates the float one: declare the 2 and 3
    // component vectors of every 32-bit int (integer coordinates), naga dedups them.
    let mut arrayed = false;
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        arrayed |= op == 25 && len >= 9 && words[offset + 5] != 0;
        offset += len;
    }
    let mut bound = words[3];
    // Drop OpCapability StorageImageReadWithoutFormat (55) / WriteWithoutFormat (56): no longer used.
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if !(op == 17 && len == 2 && matches!(words[offset + 1], 55 | 56)) {
            out.extend_from_slice(&words[offset..offset + len]);
        }
        // OpTypeInt 32
        if arrayed && op == 21 && len >= 4 && words[offset + 2] == 32 {
            for size in [2, 3] {
                out.extend_from_slice(&[(4 << 16) | 23, bound, words[offset + 1], size]);
                bound += 1;
            }
        }
        offset += len;
    }
    out[3] = bound;
    out.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// DXC declares every `RWTexture` as read-write, but WebGPU only allows read-write storage for a
/// few formats (not `Bgra8Unorm`, for example, which most formats support write-only): retype a
/// storage image the module never loads from as write-only.
pub(crate) fn narrow_storage_access(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>) {
    use naga::StorageAccess;
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { class: naga::ImageClass::Storage { format, access }, .. } = module.types[ty].inner else { return };
    if !access.contains(StorageAccess::LOAD | StorageAccess::STORE) {
        return;
    }
    let functions = module.functions.iter().map(|(_, f)| f).chain(module.entry_points.iter().map(|e| &e.function));
    for function in functions {
        for (_, expression) in function.expressions.iter() {
            if let naga::Expression::ImageLoad { image, .. } = expression {
                match function.expressions[*image] {
                    naga::Expression::GlobalVariable(h) if h != handle => {}
                    // loaded here, or through a function argument (could be any image)
                    _ => return,
                }
            }
        }
    }
    retype_storage_image(module, handle, format, StorageAccess::STORE);
}

/// Give the storage image `handle` the format `format` and the access `access`.
pub(crate) fn retype_storage_image(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>, format: naga::StorageFormat, access: naga::StorageAccess) {
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { .. } } = module.types[ty].inner else { return };
    let mut new_ty = module.types[ty].clone();
    new_ty.inner = naga::TypeInner::Image { dim, arrayed, class: naga::ImageClass::Storage { format, access } };
    let span = module.types.get_span(ty);
    let new_handle = module.types.insert(new_ty, span);
    module.global_variables.get_mut(handle).ty = new_handle;
}

/// HLSL `RWTexture2D<float4>` compiles to SPIR-V with an unknown image format, which naga turns
/// into a guess. D3D12/Vulkan accept any compatible format, WebGPU wants an exact match: retype
/// the storage image `handle` after the format of the texture actually bound, `wanted` (same
/// scalar kind only).
pub(crate) fn adopt_storage_format(module: &mut naga::Module, handle: naga::Handle<naga::GlobalVariable>, wanted: naga::StorageFormat) {
    let ty = module.global_variables[handle].ty;
    let naga::TypeInner::Image { class: naga::ImageClass::Storage { format: current, access }, .. } = module.types[ty].inner else { return };
    let kind = |f: naga::StorageFormat| {
        let name = format!("{f:?}");
        if name.ends_with("Uint") { 1 } else if name.ends_with("Sint") { 2 } else { 0 }
    };
    if current == wanted || kind(current) != kind(wanted) {
        return;
    }
    retype_storage_image(module, handle, wanted, access);
}

/// Dual-source outputs from SPIR-V: only the second output carries `Index = 1`, which naga reads
/// as `@blend_src(1)`, while WGSL also wants `@blend_src(0)` on the first (location 0): add it.
pub(crate) fn pair_blend_src(module: &mut naga::Module) {
    let fixed: Vec<_> = module
        .types
        .iter()
        .filter_map(|(handle, ty)| {
            let naga::TypeInner::Struct { members, .. } = &ty.inner else { return None };
            let has = |src: Option<u32>| members.iter().any(|m| matches!(m.binding, Some(naga::Binding::Location { location: 0, blend_src, .. }) if blend_src == src));
            if !has(Some(1)) || !has(None) {
                return None;
            }
            let mut ty = ty.clone();
            if let naga::TypeInner::Struct { members, .. } = &mut ty.inner {
                for m in members {
                    if let Some(naga::Binding::Location { location: 0, blend_src: src @ None, .. }) = &mut m.binding {
                        *src = Some(0);
                    }
                }
            }
            Some((handle, ty))
        })
        .collect();
    for (handle, ty) in fixed {
        module.types.replace(handle, ty);
    }
}

/// Parse a SPIR-V or WGSL blob into a naga module, typed buffers rewritten after the formats of
/// the buffers in `desc`. `backend` names the backend in messages.
pub(crate) fn parse_module(shader: &ShaderBlob, desc: &ComputeDescImpl<'_>, backend: &str) -> Result<naga::Module> {
    // (checked first: naga cannot read the descriptor heap SPIR-V of bindless shaders)
    if desc.bindless > 0 {
        return Err(Error::Unsupported(format!("bindless pipelines on {backend}")));
    }
    match shader.binary_type {
        // compushady's SPIR-V follows D3D's y-up clip space (the Vulkan backend flips the
        // viewport), which is already WebGPU's: naga must not flip positions.
        ShaderBinaryType::Spirv => {
            let format_of = |binding: u32| {
                let (class, index) = split_binding(binding);
                let list = match class {
                    BindingClass::Srv => &desc.srv,
                    BindingClass::Uav => &desc.uav,
                    _ => return None,
                };
                list.get(index as usize).and_then(|r| r.as_ref()).and_then(|r| r.info().buffer).and_then(|b| b.format)
            };
            let code = packed_vectors::rewrite(&texel_buffers::rewrite(&shader.code, format_of)?);
            std::panic::catch_unwind(|| {
                let options = naga::front::spv::Options { adjust_coordinate_space: false, ..Default::default() };
                naga::front::spv::parse_u8_slice(&known_image_formats(&code), &options)
            })
            .map_err(|_| Error::Unsupported(format!("SPIR-V construct not understood by naga ({backend} backend)")))?
            .map_err(|e| Error::Value(format!("unable to parse SPIR-V for {backend}: {e}")))
        }
        ShaderBinaryType::Wgsl => {
            let text = std::str::from_utf8(&shader.code).map_err(|_| Error::Value("WGSL must be UTF-8".into()))?;
            naga::front::wgsl::parse_str(text).map_err(|e| Error::Value(e.emit_to_string(text)))
        }
        other => Err(Error::Value(format!("the {backend} backend expects SPIR-V or WGSL shaders, got {other:?}"))),
    }
}

/// The global variables an entry point of `module` uses, `None` when the module does not
/// validate (pipeline creation reports why).
pub(crate) fn used_globals(module: &naga::Module) -> Option<Vec<naga::Handle<naga::GlobalVariable>>> {
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(module).ok()?;
    let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
    Some(handles.into_iter().filter(|h| (0..module.entry_points.len()).any(|e| !info.get_entry_point(e)[*h].is_empty())).collect())
}
