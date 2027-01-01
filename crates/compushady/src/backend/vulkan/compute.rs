use std::any::Any;
use std::collections::{BTreeSet, HashMap};
use std::ffi::CString;
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;

use super::raytracing::VulkanAccelerationStructure;
use super::resource::{Kind, VulkanResource, aspect};
use super::{Logical, vkerr};
use crate::backend::{ComputeDescImpl, ComputeImpl, QueueIndex, RasterizerDescImpl, RasterizerImpl, RayTracerDescImpl, RayTracerImpl, ResourceImpl, SamplerImpl};
use crate::stamps::{Stamp, Stamps};
use crate::types::*;
use crate::types::SPIRV_RESOURCE_HEAP_BINDING;
use crate::{Error, Result};

pub struct VulkanSampler {
    logical: Arc<Logical>,
    pub(crate) sampler: vk::Sampler,
}

fn address(m: AddressMode) -> vk::SamplerAddressMode {
    match m {
        AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
        AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        AddressMode::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    }
}

fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Point => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

impl VulkanSampler {
    /// Every field of `desc` (spec §6). Anisotropy needs samplerAnisotropy, which device creation
    /// enables when the device has it: without it the sampler filters linearly, and with it the
    /// level is clamped to maxSamplerAnisotropy.
    pub fn new(logical: Arc<Logical>, desc: &SamplerDesc) -> Result<Self> {
        let anisotropy = desc.anisotropy > 1 && logical.features.sampler_anisotropy != 0;
        // A subsampled sampler has no LOD range.
        let (flags, lod) = if desc.subsampled { (vk::SamplerCreateFlags::SUBSAMPLED_EXT, (0.0, 0.0)) } else { (vk::SamplerCreateFlags::empty(), (desc.lod_min, if desc.lod_max == f32::MAX { vk::LOD_CLAMP_NONE } else { desc.lod_max })) };
        let info = vk::SamplerCreateInfo::default()
            .flags(flags)
            .address_mode_u(address(desc.address_mode_u))
            .address_mode_v(address(desc.address_mode_v))
            .address_mode_w(address(desc.address_mode_w))
            .min_filter(filter(desc.filter_min))
            .mag_filter(filter(desc.filter_mag))
            .mipmap_mode(if desc.filter_mip == Filter::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
            .anisotropy_enable(anisotropy)
            .max_anisotropy(if anisotropy { (desc.anisotropy as f32).min(logical.max_anisotropy) } else { 1.0 })
            .compare_enable(desc.compare.is_some())
            .compare_op(desc.compare.map_or(vk::CompareOp::NEVER, super::render_pass::compare_op))
            .min_lod(lod.0)
            .max_lod(lod.1)
            .border_color(match desc.border {
                BorderColor::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
                BorderColor::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
                BorderColor::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
            });
        let sampler = unsafe { logical.device.create_sampler(&info, None) }.map_err(|e| Error::Sampler(format!("unable to create vulkan Sampler: {e}")))?;
        Ok(Self { logical, sampler })
    }
}

impl Drop for VulkanSampler {
    fn drop(&mut self) {
        unsafe { self.logical.device.destroy_sampler(self.sampler, None) };
    }
}

impl SamplerImpl for VulkanSampler {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.sampler, label);
    }
}

/// Name of the first GLCompute `OpEntryPoint` of a SPIR-V module.
/// Names of every `OpEntryPoint` of a module.
pub fn spirv_entry_points(words: &[u32]) -> Vec<String> {
    let mut names = Vec::new();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return names;
    }
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        if opcode == 15 && size > 3 {
            let bytes: Vec<u8> = words[offset + 3..offset + size].iter().flat_map(|w| w.to_le_bytes()).collect();
            if let Some(end) = bytes.iter().position(|b| *b == 0) {
                names.push(String::from_utf8_lossy(&bytes[..end]).into_owned());
            }
        }
        offset += size;
    }
    names
}

/// Name of the first `OpEntryPoint` of an execution model (0 vertex, 4 fragment, 5 compute).
pub fn spirv_entry_point_of(words: &[u32], model: u32) -> Option<String> {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut offset = 5;
    while offset < words.len() {
        let word = words[offset];
        let (opcode, size) = (word & 0xffff, (word >> 16) as usize);
        if size == 0 {
            return None;
        }
        if opcode == 15 && offset + size <= words.len() && words[offset + 1] == model && size > 3 {
            let bytes: Vec<u8> = words[offset + 3..offset + size].iter().flat_map(|w| w.to_le_bytes()).collect();
            let end = bytes.iter().position(|b| *b == 0)?;
            return String::from_utf8(bytes[..end].to_vec()).ok();
        }
        offset += size;
    }
    None
}

/// SPIR-V `ImageFormat` of a Vulkan format (`None`: no SPIR-V name, e.g. BGRA: use Unknown).
fn spirv_image_format(f: vk::Format) -> Option<u32> {
    Some(match f {
        vk::Format::R32G32B32A32_SFLOAT => 1,
        vk::Format::R16G16B16A16_SFLOAT => 2,
        vk::Format::R32_SFLOAT => 3,
        vk::Format::R8G8B8A8_UNORM => 4,
        vk::Format::R8G8B8A8_SNORM => 5,
        vk::Format::R32G32_SFLOAT => 6,
        vk::Format::R16G16_SFLOAT => 7,
        vk::Format::R16_SFLOAT => 9,
        vk::Format::R16G16B16A16_UNORM => 10,
        vk::Format::A2B10G10R10_UNORM_PACK32 => 11,
        vk::Format::R16G16_UNORM => 12,
        vk::Format::R8G8_UNORM => 13,
        vk::Format::R16_UNORM => 14,
        vk::Format::R8_UNORM => 15,
        vk::Format::R16G16B16A16_SNORM => 16,
        vk::Format::R16G16_SNORM => 17,
        vk::Format::R8G8_SNORM => 18,
        vk::Format::R16_SNORM => 19,
        vk::Format::R8_SNORM => 20,
        vk::Format::R32G32B32A32_SINT => 21,
        vk::Format::R16G16B16A16_SINT => 22,
        vk::Format::R8G8B8A8_SINT => 23,
        vk::Format::R32_SINT => 24,
        vk::Format::R32G32_SINT => 25,
        vk::Format::R16G16_SINT => 26,
        vk::Format::R8G8_SINT => 27,
        vk::Format::R16_SINT => 28,
        vk::Format::R8_SINT => 29,
        vk::Format::R32G32B32A32_UINT => 30,
        vk::Format::R16G16B16A16_UINT => 31,
        vk::Format::R8G8B8A8_UINT => 32,
        vk::Format::R32_UINT => 33,
        vk::Format::A2B10G10R10_UINT_PACK32 => 34,
        vk::Format::R32G32_UINT => 35,
        vk::Format::R16G16_UINT => 36,
        vk::Format::R8G8_UINT => 37,
        vk::Format::R16_UINT => 38,
        vk::Format::R8_UINT => 39,
        _ => return None,
    })
}

/// Retype the storage image at `binding` (set 0) to the format of the bound view. Images whose
/// format has no SPIR-V name (BGRA) become Unknown, with the "without format" capabilities.
/// A variable that shares its image type with others gets a type of its own.
/// `None` when nothing changes (format already right, not a storage image, a shared image the
/// shader passes around as a value: that keeps the compiler's format).
pub fn patch_storage_format(words: &[u32], binding: u32, format: vk::Format, read_without_format: bool) -> Option<Vec<u32>> {
    let wanted = spirv_image_format(format).unwrap_or(0);
    let instructions = || {
        let mut offset = 5;
        std::iter::from_fn(move || {
            if offset >= words.len() {
                return None;
            }
            let len = (words[offset] >> 16) as usize;
            if len == 0 || offset + len > words.len() {
                return None;
            }
            let at = offset;
            offset += len;
            Some((at, words[at] & 0xffff, len))
        })
    };
    // OpDecorate %var Binding N (71: id, 33: Binding)
    let var = instructions().find(|&(at, op, len)| op == 71 && len >= 4 && words[at + 2] == 33 && words[at + 3] == binding).map(|(at, _, _)| words[at + 1])?;
    // OpVariable %ptr_type %var (59)
    let ptr_type = instructions().find(|&(at, op, len)| op == 59 && len >= 4 && words[at + 2] == var).map(|(at, _, _)| words[at + 1])?;
    // OpTypePointer %ptr storage %image (32)
    let image_type = instructions().find(|&(at, op, len)| op == 32 && len >= 4 && words[at + 1] == ptr_type).map(|(at, _, _)| words[at + 3])?;
    // OpTypeImage (25): result, sampled type, dim, depth, arrayed, ms, sampled (2 = storage), format
    let (image_at, _, image_len) = instructions().find(|&(at, op, len)| op == 25 && len >= 9 && words[at + 1] == image_type && words[at + 7] == 2)?;
    if words[image_at + 8] == wanted {
        return None;
    }
    // Retype the image in place only when no other variable uses it. Count the variables
    // (OpVariable, 59), not the pointer types: one pointer type serves every variable of the
    // type, and RWTexture2D<float> and RWTexture2D<float4> share one image type (its sampled type
    // is the scalar), so retyping it for one binding would retype the others.
    let pointers: Vec<u32> = instructions().filter(|&(at, op, len)| op == 32 && len >= 4 && words[at + 3] == image_type).map(|(at, _, _)| words[at + 1]).collect();
    let users = instructions().filter(|&(at, op, len)| op == 59 && len >= 4 && pointers.contains(&words[at + 1])).count();
    let mut retyped = words[image_at..image_at + image_len].to_vec();
    retyped[8] = wanted;
    // SPIR-V has no two equal image types: an existing one is used instead.
    let existing = instructions().any(|(at, op, len)| op == 25 && len == image_len && words[at + 2..at + len] == retyped[2..]);
    let mut out = if users == 1 && !existing {
        let mut out = words.to_vec();
        out[image_at + 8] = wanted;
        out
    } else {
        move_to_image_type(words, var, image_at, &retyped)?
    };
    let has = |cap: u32| instructions().any(|(at, op, len)| op == 17 && len == 2 && words[at + 1] == cap);
    // Only Rgba32f, Rgba16f, R32f, Rgba8, Rgba8Snorm, Rgba32i, Rgba16i, Rgba8i, R32i, Rgba32ui,
    // Rgba16ui, Rgba8ui and R32ui are core: every other format needs OpCapability (17)
    // StorageImageExtendedFormats (49), which the compiler declared only if the shader named one.
    if wanted != 0 && !matches!(wanted, 1..=5 | 21..=24 | 30..=33) && !has(49) {
        out.splice(5..5, [(2 << 16) | 17, 49]);
    }
    if wanted == 0 {
        // OpCapability (17) StorageImageReadWithoutFormat (55) / WriteWithoutFormat (56)
        let mut extra = Vec::new();
        for cap in [55u32, 56] {
            // Reading needs the device feature; without it the image is made NonReadable below.
            if !has(cap) && (cap == 56 || read_without_format) {
                extra.extend_from_slice(&[(2 << 16) | 17, cap]);
            }
        }
        out.splice(5..5, extra);
    }
    Some(out)
}

/// Give the storage image variable %`var`, now of the image type at `image_at`, the type `retyped`
/// (an OpTypeImage whose result id is replaced): the one the module has, or a new one. Its loads
/// follow. `None` when the image is used as a value of its old type elsewhere (as a function
/// argument, for example): those types would have to change too.
fn move_to_image_type(words: &[u32], var: u32, image_at: usize, retyped: &[u32]) -> Option<Vec<u32>> {
    // (offset, opcode, length)
    let mut instructions = Vec::new();
    let mut offset = 5;
    while offset < words.len() {
        let len = (words[offset] >> 16) as usize;
        if len == 0 || offset + len > words.len() {
            return None;
        }
        instructions.push((offset, words[offset] & 0xffff, len));
        offset += len;
    }
    // OpLoad (61): result type, result, pointer
    let loads: Vec<usize> = instructions.iter().filter(|&&(at, op, len)| op == 61 && len >= 4 && words[at + 3] == var).map(|&(at, _, _)| at).collect();
    let is_image = |id: &u32| *id == var || loads.iter().any(|&at| words[at + 2] == *id);
    // OpFunctionCall, OpStore, OpAccessChain, OpInBoundsAccessChain, OpCopyObject, OpSelect, OpPhi,
    // OpReturnValue, OpCopyLogical: their operands are ids.
    if instructions.iter().any(|&(at, op, len)| matches!(op, 57 | 62 | 65 | 66 | 83 | 169 | 245 | 254 | 400) && words[at + 1..at + len].iter().any(is_image)) {
        return None;
    }
    let (var_at, _, var_len) = *instructions.iter().find(|&&(at, op, len)| op == 59 && len >= 4 && words[at + 2] == var)?;
    let storage_class = words[var_at + 3];
    let mut bound = words[3];
    let mut new_id = || {
        bound += 1;
        bound - 1
    };
    // The image type, and where it is defined (a new one: right after the old one).
    let existing = instructions.iter().find(|&&(at, op, len)| op == 25 && len == retyped.len() && words[at + 2..at + len] == retyped[2..]);
    let (image, defined_at) = existing.map_or_else(|| (new_id(), image_at), |&(at, _, _)| (words[at + 1], at));
    // The pointer type (32: result, storage class, type), new right after the image type.
    let pointer = instructions.iter().find(|&&(at, op, len)| op == 32 && len == 4 && words[at + 2] == storage_class && words[at + 3] == image);
    let (pointer_id, pointer_at) = pointer.map_or_else(|| (new_id(), defined_at), |&(at, _, _)| (words[at + 1], at));
    let mut variable = words[var_at..var_at + var_len].to_vec();
    variable[1] = pointer_id;
    // Types come before their uses: the variable moves down when its new type is below it.
    let moves = pointer_at > var_at;

    let mut out = Vec::with_capacity(words.len() + retyped.len() + 4);
    out.extend_from_slice(&words[..5]);
    for &(at, _, len) in &instructions {
        if at == var_at {
            if !moves {
                out.extend_from_slice(&variable);
            }
            continue;
        }
        let start = out.len();
        out.extend_from_slice(&words[at..at + len]);
        if loads.contains(&at) {
            out[start + 1] = image;
        }
        if at == image_at && existing.is_none() {
            out.extend_from_slice(&[retyped[0], image]);
            out.extend_from_slice(&retyped[2..]);
        }
        if at == defined_at && pointer.is_none() {
            out.extend_from_slice(&[(4 << 16) | 32, pointer_id, storage_class, image]);
        }
        if at == pointer_at && moves {
            out.extend_from_slice(&variable);
        }
    }
    out[3] = bound;
    Some(out)
}

/// Move the variables of set 0 at `binding` to descriptor set `set` (their `OpDecorate
/// DescriptorSet`): dynamic constant buffers live in a set of their own. `None` when no variable
/// of set 0 has that binding.
pub fn patch_descriptor_set(words: &[u32], binding: u32, set: u32) -> Option<Vec<u32>> {
    let decorations = || {
        let mut offset = 5;
        std::iter::from_fn(move || {
            while offset < words.len() {
                let len = (words[offset] >> 16) as usize;
                if len == 0 || offset + len > words.len() {
                    return None;
                }
                let at = offset;
                offset += len;
                // OpDecorate (71) %id Decoration Value
                if words[at] & 0xffff == 71 && len == 4 {
                    return Some(at);
                }
            }
            None
        })
    };
    // Decorations 33: Binding, 34: DescriptorSet.
    let vars: Vec<u32> = decorations().filter(|&at| words[at + 2] == 33 && words[at + 3] == binding).map(|at| words[at + 1]).collect();
    let sets: Vec<usize> = decorations().filter(|&at| words[at + 2] == 34 && words[at + 3] == 0 && vars.contains(&words[at + 1])).collect();
    if sets.is_empty() {
        return None;
    }
    let mut out = words.to_vec();
    for at in sets {
        out[at + 3] = set;
    }
    Some(out)
}

/// Mark the storage image at `binding` NonReadable (needed for BGRA8 UAVs on drivers without
/// `shaderStorageImageReadWithoutFormat`, see legacy `vulkan_patch_spirv_unknown_uav`).
pub fn patch_non_readable(words: &[u32], binding: u32) -> Option<Vec<u32>> {
    let mut offset = 5;
    let mut target = None;
    while offset < words.len() {
        let size = (words[offset] >> 16) as usize;
        if size == 0 {
            return None;
        }
        if words[offset] & 0xffff == 71 && size > 3 && words[offset + 2] == 33 && words[offset + 3] == binding {
            target = Some((words[offset + 1], offset + size));
            break;
        }
        offset += size;
    }
    let (id, inject) = target?;
    let mut offset = 5;
    while offset < words.len() {
        let size = (words[offset] >> 16) as usize;
        if words[offset] & 0xffff == 71 && size > 2 && words[offset + 1] == id && words[offset + 2] == 25 {
            return None;
        }
        offset += size.max(1);
    }
    let mut out = Vec::with_capacity(words.len() + 3);
    out.extend_from_slice(&words[..inject]);
    out.extend_from_slice(&[(3 << 16) | 71, id, 25]);
    out.extend_from_slice(&words[inject..]);
    Some(out)
}

/// NVIDIA's compiler (driver 595.112.07, RTX PRO 4000 Blackwell) crashes in pipeline creation on
/// a module that reads both the object-space ray origin and the object-space ray direction of a
/// ray query (candidate or committed, from DXC or glslang); either one alone compiles. Each
/// `OpRayQueryGetIntersectionObjectRayDirectionKHR` becomes the world-to-object matrix of the same
/// intersection times the world ray direction: `c0 * d.x + c1 * d.y + c2 * d.z`, the object ray
/// direction by definition. `None` when the module does not read both.
pub fn patch_object_ray_direction(words: &[u32]) -> Option<Vec<u32>> {
    // OpRayQueryGetIntersectionObjectRayDirectionKHR / ...ObjectRayOriginKHR
    const DIRECTION: u32 = 6027;
    const ORIGIN: u32 = 6028;
    // OpRayQueryGetWorldRayDirectionKHR / OpRayQueryGetIntersectionWorldToObjectKHR
    const WORLD_DIRECTION: u32 = 6029;
    const WORLD_TO_OBJECT: u32 = 6032;
    const TYPE_VECTOR: u32 = 23;
    const TYPE_MATRIX: u32 = 24;
    const COMPOSITE_EXTRACT: u32 = 81;
    const F_ADD: u32 = 129;
    const VECTOR_TIMES_SCALAR: u32 = 142;
    if words.len() < 5 {
        return None;
    }
    let mut instructions = Vec::new();
    let mut offset = 5;
    while offset < words.len() {
        let len = (words[offset] >> 16) as usize;
        if len == 0 || offset + len > words.len() {
            return None;
        }
        instructions.push((offset, words[offset] & 0xffff, len));
        offset += len;
    }
    if !instructions.iter().any(|&(_, op, _)| op == ORIGIN) || !instructions.iter().any(|&(_, op, _)| op == DIRECTION) {
        return None;
    }
    // Instructions of opcode `op` long enough to hold a result type, result and one operand.
    let of = |op: u32| instructions.iter().copied().filter(move |&(_, o, len)| o == op && len >= 4);
    // The float3 result types of the direction reads, with their scalar and float4x3 types.
    let mut bound = words[3];
    let mut vectors: Vec<(u32, u32, u32, bool)> = Vec::new();
    for (at, _, len) in of(DIRECTION) {
        if len != 5 {
            return None;
        }
        let vector = words[at + 1];
        if vectors.iter().any(|v| v.0 == vector) {
            continue;
        }
        let (scalar, count) = of(TYPE_VECTOR).find(|&(at, _, _)| words[at + 1] == vector).map(|(at, _, _)| (words[at + 2], words[at + 3]))?;
        if count != 3 {
            return None;
        }
        match of(TYPE_MATRIX).find(|&(at, _, _)| words[at + 2] == vector && words[at + 3] == 4) {
            Some((at, _, _)) => vectors.push((vector, scalar, words[at + 1], false)),
            None => {
                vectors.push((vector, scalar, bound, true));
                bound += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(words.len() + 32 * instructions.len());
    out.extend_from_slice(&words[..5]);
    let emit = |out: &mut Vec<u32>, op: u32, operands: &[u32]| {
        out.push(((operands.len() as u32 + 1) << 16) | op);
        out.extend_from_slice(operands);
    };
    for &(at, op, len) in &instructions {
        if op == DIRECTION {
            let (vector, query, intersection, result) = (words[at + 1], words[at + 3], words[at + 4], words[at + 2]);
            let &(_, scalar, matrix, _) = vectors.iter().find(|v| v.0 == vector)?;
            let mut id = || {
                bound += 1;
                bound - 1
            };
            let (m, d) = (id(), id());
            emit(&mut out, WORLD_TO_OBJECT, &[matrix, m, query, intersection]);
            emit(&mut out, WORLD_DIRECTION, &[vector, d, query]);
            let mut terms = Vec::new();
            for k in 0..3 {
                let (column, component, term) = (id(), id(), id());
                emit(&mut out, COMPOSITE_EXTRACT, &[vector, column, m, k]);
                emit(&mut out, COMPOSITE_EXTRACT, &[scalar, component, d, k]);
                emit(&mut out, VECTOR_TIMES_SCALAR, &[vector, term, column, component]);
                terms.push(term);
            }
            let sum = id();
            emit(&mut out, F_ADD, &[vector, sum, terms[0], terms[1]]);
            emit(&mut out, F_ADD, &[vector, result, sum, terms[2]]);
            continue;
        }
        out.extend_from_slice(&words[at..at + len]);
        // A float4x3 type the module lacks follows its column type.
        if op == TYPE_VECTOR {
            if let Some(&(vector, _, matrix, true)) = vectors.iter().find(|v| v.0 == words[at + 1]) {
                emit(&mut out, TYPE_MATRIX, &[matrix, vector, 4]);
            }
        }
    }
    out[3] = bound;
    Some(out)
}

fn as_vk(r: &Arc<dyn ResourceImpl>) -> Result<&VulkanResource> {
    r.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))
}

pub(crate) fn descriptor_type(r: &VulkanResource, class: BindingClass) -> vk::DescriptorType {
    match (&r.kind, class) {
        (_, BindingClass::Cbv) => vk::DescriptorType::UNIFORM_BUFFER,
        (Kind::Buffer { view, .. }, BindingClass::Srv) if *view != vk::BufferView::null() => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        // Untyped SRV buffers are storage buffers in SPIR-V (StructuredBuffer/ByteAddressBuffer).
        (Kind::Buffer { .. }, BindingClass::Srv) => vk::DescriptorType::STORAGE_BUFFER,
        (Kind::Image { .. }, BindingClass::Srv) => vk::DescriptorType::SAMPLED_IMAGE,
        (Kind::Buffer { view, .. }, BindingClass::Uav) if *view != vk::BufferView::null() => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        (Kind::Buffer { .. }, BindingClass::Uav) => vk::DescriptorType::STORAGE_BUFFER,
        (Kind::Image { .. }, BindingClass::Uav) => vk::DescriptorType::STORAGE_IMAGE,
        (_, BindingClass::Sampler) => vk::DescriptorType::SAMPLER,
    }
}

/// The descriptor sets of one pipeline: the layout, the pools they come from (grown 16 sets at a
/// time) and the sets released by dropped binding versions.
pub(crate) struct SetPool {
    logical: Arc<Logical>,
    layout: vk::DescriptorSetLayout,
    /// Descriptors of one set, per type.
    sizes: Vec<vk::DescriptorPoolSize>,
    update_after_bind: bool,
    state: Mutex<SetPoolState>,
}

#[derive(Default)]
struct SetPoolState {
    /// Pools and how many sets each can still allocate.
    pools: Vec<(vk::DescriptorPool, u32)>,
    /// Released sets, reusable once every queue reached their timeline values.
    free: Vec<(vk::DescriptorSet, Stamp)>,
    /// Highest timeline value per queue of a released set (the pools outlive the work using
    /// them).
    last_use: Stamp,
}

impl SetPool {
    /// Takes ownership of `layout`.
    fn new(logical: Arc<Logical>, layout: vk::DescriptorSetLayout, sizes: Vec<vk::DescriptorPoolSize>, update_after_bind: bool) -> Self {
        Self { logical, layout, sizes, update_after_bind, state: Mutex::new(SetPoolState::default()) }
    }

    fn create_pool(&self, sets: u32) -> Result<vk::DescriptorPool> {
        let sizes: Vec<_> = self.sizes.iter().map(|s| vk::DescriptorPoolSize { ty: s.ty, descriptor_count: s.descriptor_count * sets }).collect();
        // The layouts' list (`bindless_layout`).
        let lists = vec![vk::MutableDescriptorTypeListEXT::default().descriptor_types(&self.logical.mutable_types); sizes.len()];
        let mut mutable = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let mut info = vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(&sizes);
        if self.update_after_bind {
            info = info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).push_next(&mut mutable);
        }
        unsafe { self.logical.device.create_descriptor_pool(&info, None) }.map_err(vkerr)
    }

    /// A set no GPU work uses: a released one, or a new one (the first pool holds one set, the
    /// next ones 16).
    fn acquire(&self) -> Result<vk::DescriptorSet> {
        let mut state = self.state.lock().unwrap();
        if let Some(i) = state.free.iter().position(|(_, stamp)| self.logical.stamp_done(stamp)) {
            return Ok(state.free.swap_remove(i).0);
        }
        if state.pools.last().is_none_or(|(_, left)| *left == 0) {
            let sets = if state.pools.is_empty() { 1 } else { 16 };
            let pool = self.create_pool(sets)?;
            state.pools.push((pool, sets));
        }
        let (pool, left) = state.pools.last_mut().unwrap();
        let layouts = [self.layout];
        let set = unsafe { self.logical.device.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(*pool).set_layouts(&layouts)) }
            .map_err(vkerr)?[0];
        *left -= 1;
        Ok(set)
    }

    fn release(&self, set: vk::DescriptorSet, last_use: Stamp) {
        let mut state = self.state.lock().unwrap();
        state.free.push((set, last_use));
        for (max, value) in state.last_use.iter_mut().zip(last_use) {
            *max = (*max).max(value);
        }
    }
}

impl Drop for SetPool {
    fn drop(&mut self) {
        let state = std::mem::take(&mut *self.state.lock().unwrap());
        // Its stamp on every queue.
        let _ = self.logical.wait_stamp(&state.last_use);
        unsafe {
            for (pool, _) in state.pools {
                self.logical.device.destroy_descriptor_pool(pool, None);
            }
            self.logical.device.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

/// What a command buffer has bound at one bind point (null handles: nothing known): the
/// pipeline, and the sets with the dynamic offsets of set 1.
#[derive(Default, Clone, Copy)]
pub(crate) struct BoundSlot {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
    dynamic: vk::DescriptorSet,
    offsets: [u32; MAX_DYNAMIC_CBV],
}

/// What a command buffer has bound at the compute, graphics and ray tracing bind points, so
/// that operations reusing a pipeline and binding version do not bind them again.
#[derive(Default)]
pub(crate) struct Bound([BoundSlot; 3]);

impl Bound {
    fn slot(&mut self, point: vk::PipelineBindPoint) -> &mut BoundSlot {
        match point {
            vk::PipelineBindPoint::COMPUTE => &mut self.0[0],
            vk::PipelineBindPoint::GRAPHICS => &mut self.0[1],
            _ => &mut self.0[2],
        }
    }
}

/// One version of a pipeline's bindings (spec §4.2): a descriptor set, frozen once a command
/// list recorded it. It goes back to its pool when the last holder drops it.
pub(crate) struct VulkanBindingVersion {
    pub set: vk::DescriptorSet,
    /// `None` for pipelines reading an application descriptor heap (its set is the heap's).
    pool: Option<Arc<SetPool>>,
    /// Set 1 of a pipeline with dynamic constant buffers, or of a heap pipeline with TLAS slots
    /// (null and `None` without).
    dynamic: vk::DescriptorSet,
    dynamic_pool: Option<Arc<SetPool>>,
    /// Timeline values (per queue) of the last submitted work using the set.
    last_use: Stamps,
}

impl VulkanBindingVersion {
    /// Work submitted on queue `queue` reading the set completes at its timeline value `value`.
    pub fn used_until(&self, queue: QueueIndex, value: u64) {
        self.last_use.stamp(queue, value);
    }
}

impl Drop for VulkanBindingVersion {
    fn drop(&mut self) {
        let last_use = self.last_use.get_mut();
        if let Some(pool) = &self.pool {
            pool.release(self.set, last_use);
        }
        if let Some(pool) = &self.dynamic_pool {
            pool.release(self.dynamic, last_use);
        }
    }
}

/// The current binding version and every (binding, array element) written into it, which a new
/// version copies.
struct Bindings {
    current: Arc<VulkanBindingVersion>,
    written: BTreeSet<(u32, u32)>,
    /// The bindings written in set 1 (dynamic constant buffers, or a heap pipeline's TLASes).
    dynamic_written: BTreeSet<u32>,
}

pub struct VulkanCompute {
    logical: Arc<Logical>,
    modules: Vec<vk::ShaderModule>,
    /// Descriptor sets of the pipeline (`None`: it reads an application descriptor heap).
    sets: Option<Arc<SetPool>>,
    bindings: Mutex<Bindings>,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push_size: u32,
    bindless: u32,
    /// The window of each dynamic constant buffer (CBV slots `0..len`, in set 1).
    dynamic_cbv: Vec<u32>,
    /// Set 1's pool (`None` without dynamic constant buffers or a heap pipeline's TLAS slots).
    dynamic_sets: Option<Arc<SetPool>>,
    /// Descriptor type per binding (non-bindless pipelines must keep types stable).
    types: Mutex<HashMap<u32, vk::DescriptorType>>,
    /// Stages that see descriptors and push constants.
    stages: vk::ShaderStageFlags,
    /// Render pass and targets of a graphics pipeline (Rasterizer).
    graphics: Option<Graphics>,
    bind_point: vk::PipelineBindPoint,
    /// Shader binding table of a ray tracing pipeline (RayTracer).
    sbt: Option<ShaderBindingTable>,
}

/// Every ray tracing stage (descriptors and push constants are visible to all of them).
const RT_STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags::from_raw(
    vk::ShaderStageFlags::RAYGEN_KHR.as_raw()
        | vk::ShaderStageFlags::MISS_KHR.as_raw()
        | vk::ShaderStageFlags::CLOSEST_HIT_KHR.as_raw()
        | vk::ShaderStageFlags::ANY_HIT_KHR.as_raw()
        | vk::ShaderStageFlags::INTERSECTION_KHR.as_raw()
        | vk::ShaderStageFlags::CALLABLE_KHR.as_raw(),
);

struct ShaderBindingTable {
    _buffer: super::raytracing::RawBuffer,
    raygen: vk::StridedDeviceAddressRegionKHR,
    miss: vk::StridedDeviceAddressRegionKHR,
    hit: vk::StridedDeviceAddressRegionKHR,
    callable: vk::StridedDeviceAddressRegionKHR,
}

unsafe impl Send for ShaderBindingTable {}
unsafe impl Sync for ShaderBindingTable {}

/// A baked target: its image, attachment format (the view's), the subresources it covers, its
/// view and the image's own format.
type Target = (vk::Image, vk::Format, vk::ImageSubresourceRange, vk::ImageView, vk::Format, vk::ImageLayout);

struct Graphics {
    /// Size of the baked targets (0 without).
    width: u32,
    height: u32,
    rtv: Vec<Target>,
    dsv: Option<Target>,
    /// Samples per pixel of the targets.
    samples: u32,
}

/// The set layout of a bindless pipeline: `bindless` CBV (uniform buffer), SRV and UAV (mutable)
/// slots, the ResourceDescriptorHeap array mirroring them and the samplers at `sampler_slots`;
/// every mutable binding takes the device's `types` (`Logical::mutable_types`).
/// Returns pBindings, sorted by binding number, and its pBindingFlags and
/// pMutableDescriptorTypeLists: one entry per binding, at the binding's pBindings index.
///
/// The spec reads the flags and the lists by pBindings index, and needs the flags count to be
/// bindingCount (VUID-VkDescriptorSetLayoutBindingFlagsCreateInfo-bindingCount-03002). RADV
/// (Mesa 26 included) reads both by sorted position instead: sorted input makes the two readings
/// agree (with the samplers, 3072+, after the heap, 4096, the heap got a sampler's empty list).
/// No list past bindingCount: validation layers from 1.4.335 read pBindings[i] for every list,
/// past the end of pBindings for the extra ones (the layout used to pass a list per binding
/// number, 4097 for 13 bindings, and 1.4.341 crashed now and then). Layers up to 1.4.328 (1.3.280
/// included) look the lists up by binding number when writing descriptors and report a false
/// VUID-VkWriteDescriptorSet-dstSet-04611, as for DescriptorHeap.
fn bindless_layout<'a>(
    bindless: u32,
    sampler_slots: &[u32],
    stage: vk::ShaderStageFlags,
    types: &'a [vk::DescriptorType],
) -> (Vec<vk::DescriptorSetLayoutBinding<'static>>, Vec<vk::DescriptorBindingFlags>, Vec<vk::MutableDescriptorTypeListEXT<'a>>) {
    let binding = |number: u32, count: u32, t: vk::DescriptorType| vk::DescriptorSetLayoutBinding::default().binding(number).descriptor_count(count).descriptor_type(t).stage_flags(stage);
    let partially = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
    let mut layout = Vec::new();
    for class in [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav] {
        let t = if class == BindingClass::Cbv { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::MUTABLE_EXT };
        for i in 0..bindless {
            layout.push((binding(class.spirv_base() + i, 1, t), partially));
        }
    }
    // SM 6.6 ResourceDescriptorHeap: one mutable array mirroring every slot.
    layout.push((binding(SPIRV_RESOURCE_HEAP_BINDING, bindless * 3, vk::DescriptorType::MUTABLE_EXT), partially));
    for i in sampler_slots {
        layout.push((binding(BindingClass::Sampler.spirv_base() + i, 1, vk::DescriptorType::SAMPLER), vk::DescriptorBindingFlags::empty()));
    }
    layout.sort_by_key(|(b, _)| b.binding);
    let lists = layout
        .iter()
        .map(|(b, _)| match b.descriptor_type {
            vk::DescriptorType::MUTABLE_EXT => vk::MutableDescriptorTypeListEXT::default().descriptor_types(types),
            _ => vk::MutableDescriptorTypeListEXT::default(),
        })
        .collect();
    let (bindings, flags) = layout.into_iter().unzip();
    (bindings, flags, lists)
}

impl VulkanCompute {
    pub fn new(logical: Arc<Logical>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        let pipeline_cache = logical.pipeline_cache;
        Self::build(logical, &[(shader, vk::ShaderStageFlags::COMPUTE)], desc, None, |d, layout, stages| {
            unsafe { d.create_compute_pipelines(pipeline_cache, &[vk::ComputePipelineCreateInfo::default().stage(stages[0]).layout(layout)], None) }
                .map(|p| p[0])
                .map_err(|(_, e)| Error::Value(format!("Unable to create Compute Pipeline: {e}")))
        })
    }

    /// A graphics pipeline: VS + PS (or task + mesh + PS), no vertex input, with the raster
    /// state of `desc.state`. Viewport, scissor and blend constant are dynamic (every pass sets
    /// them, see `render_pass::begin`); the viewport has a negative height, so clip space is
    /// y-up as in D3D (and the same HLSL works everywhere).
    ///
    /// With dynamic rendering the pipeline names its formats only. Without it, it is created
    /// against the device's cached render pass of its formats (`Logical::compatible_render_pass`).
    pub fn new_graphics(logical: Arc<Logical>, geometry: GraphicsStages<'_>, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let pipeline_cache = logical.pipeline_cache;
        let state = desc.state;
        let vk_format = |f: crate::Format| super::format::vk_format(f).ok_or_else(|| Error::Value(format!("{f:?} cannot be a render or depth target")));
        let color_formats: Vec<vk::Format> = state.rtv_formats.iter().map(|f| vk_format(*f)).collect::<Result<_>>()?;
        let depth_format = state.dsv_format.map(vk_format).transpose()?;
        for (format, blend) in color_formats.iter().zip(&state.blend) {
            let features = logical.format_features(*format);
            if aspect(*format) != vk::ImageAspectFlags::COLOR || !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT) {
                return Err(Error::Value(format!("{format:?} cannot be a render target")));
            }
            if !blend.is_disabled() && !features.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND) {
                return Err(Error::Value(format!("{format:?} render targets cannot blend")));
            }
        }
        // A clamp matters only with a bias: without one, depth bias stays disabled (below).
        let bias_enabled = state.depth.bias.constant != 0 || state.depth.bias.slope != 0.0;
        if bias_enabled && state.depth.bias.clamp != 0.0 && logical.features.depth_bias_clamp == 0 {
            return Err(Error::Unsupported("a depth bias clamp on this vulkan device (no depthBiasClamp)".into()));
        }
        if let Some(format) = depth_format {
            if !logical.format_features(format).contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT) {
                return Err(Error::Value(format!("{format:?} cannot be a depth target")));
            }
        }
        // Baked targets (empty for a pipeline with formats only).
        let target = |r: &Arc<dyn ResourceImpl>| -> Result<Target> {
            let r = as_vk(r)?;
            let (view, format) = r.attachment_view()?;
            let (image, image_format) = r.image().ok_or_else(|| Error::Value("render and depth targets must be textures".into()))?;
            Ok((image, format, r.target_range(), view, image_format, r.target_layout()))
        };
        let rtv: Vec<_> = desc.rtv.iter().map(target).collect::<Result<_>>()?;
        let dsv = desc.dsv.map(target).transpose()?;
        let (width, height) = desc.rtv.first().or(desc.dsv).map_or((0, 0), |t| (t.info().width(), t.info().height()));

        let dynamic = logical.dynamic_rendering.is_some();
        // Owned by the device's cache, so nothing to destroy with the pipeline.
        let render_pass = if dynamic { vk::RenderPass::null() } else { logical.compatible_render_pass(&color_formats, depth_format, state.samples, state.density_map, state.views.max(1))? };
        let graphics = Graphics { width, height, rtv, dsv, samples: state.samples };
        let (wireframe, ccw) = (desc.wireframe, desc.ccw);
        let stages: Vec<(&ShaderBlob, vk::ShaderStageFlags)> = match geometry {
            GraphicsStages::Vertex(vs) => vec![(vs, vk::ShaderStageFlags::VERTEX), (ps, vk::ShaderStageFlags::FRAGMENT)],
            GraphicsStages::Tessellated(vs, hull, domain) => vec![
                (vs, vk::ShaderStageFlags::VERTEX),
                (hull, vk::ShaderStageFlags::TESSELLATION_CONTROL),
                (domain, vk::ShaderStageFlags::TESSELLATION_EVALUATION),
                (ps, vk::ShaderStageFlags::FRAGMENT),
            ],
            GraphicsStages::Mesh(amplification, ms) => amplification
                .map(|a| (a, vk::ShaderStageFlags::TASK_EXT))
                .into_iter()
                .chain([(ms, vk::ShaderStageFlags::MESH_EXT), (ps, vk::ShaderStageFlags::FRAGMENT)])
                .collect(),
        };
        let mesh = matches!(geometry, GraphicsStages::Mesh(..));
        Self::build(logical.clone(), &stages, &desc.bindings, Some(graphics), |d, layout, stages| {
            use super::render_pass as rp;
            let vertex_bindings: Vec<vk::VertexInputBindingDescription> = state
                .vertex
                .iter()
                .enumerate()
                .map(|(i, s)| vk::VertexInputBindingDescription::default().binding(i as u32).stride(s.stride).input_rate(if s.per_instance { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX }))
                .collect();
            let vertex_attributes: Vec<vk::VertexInputAttributeDescription> = state
                .vertex
                .iter()
                .enumerate()
                .flat_map(|(i, s)| {
                    s.attributes.iter().map(move |a| vk::VertexInputAttributeDescription::default().location(a.location).binding(i as u32).format(super::format::attribute_format(a.format)).offset(a.offset))
                })
                .collect();
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&vertex_bindings).vertex_attribute_descriptions(&vertex_attributes);
            let patches = state.patch_control_points;
            let input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(if patches > 0 { vk::PrimitiveTopology::PATCH_LIST } else { rp::topology(state.topology) });
            let tessellation = vk::PipelineTessellationStateCreateInfo::default().patch_control_points(patches);
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
            let bias = state.depth.bias;
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .polygon_mode(if wireframe { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
                .cull_mode(rp::cull_mode(state.cull))
                .front_face(if ccw { vk::FrontFace::COUNTER_CLOCKWISE } else { vk::FrontFace::CLOCKWISE })
                .depth_bias_enable(bias_enabled)
                .depth_bias_constant_factor(bias.constant as f32)
                .depth_bias_slope_factor(bias.slope)
                .depth_bias_clamp(if bias_enabled { bias.clamp } else { 0.0 })
                .depth_clamp_enable(state.depth_clamp)
                .line_width(1.0);
            let mut conservative = vk::PipelineRasterizationConservativeStateCreateInfoEXT::default().conservative_rasterization_mode(vk::ConservativeRasterizationModeEXT::OVERESTIMATE);
            let raster = if state.conservative { raster.push_next(&mut conservative) } else { raster };
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::from_raw(state.samples.max(1))).alpha_to_coverage_enable(state.alpha_to_coverage);
            let has_depth = depth_format.is_some();
            let depth = vk::PipelineDepthStencilStateCreateInfo::default()
                .depth_test_enable(has_depth)
                .depth_write_enable(has_depth && state.depth.write)
                .depth_compare_op(rp::compare_op(state.depth.compare))
                .depth_bounds_test_enable(state.depth_bounds);
            let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = state
                .blend
                .iter()
                .map(|b| {
                    vk::PipelineColorBlendAttachmentState::default()
                        .blend_enable(!b.is_disabled())
                        .src_color_blend_factor(rp::blend_factor(b.color.src))
                        .dst_color_blend_factor(rp::blend_factor(b.color.dst))
                        .color_blend_op(rp::blend_op(b.color.op))
                        .src_alpha_blend_factor(rp::blend_factor(b.alpha.src))
                        .dst_alpha_blend_factor(rp::blend_factor(b.alpha.dst))
                        .alpha_blend_op(rp::blend_op(b.alpha.op))
                        .color_write_mask(rp::color_writes(b.write_mask))
                })
                .collect();
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
            let mut dynamic_states = vec![vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR, vk::DynamicState::BLEND_CONSTANTS];
            // Set by every pass when it opens (`render_pass::begin`) and by `Op::SetShadingRate`.
            if logical.shading_rate.is_some() {
                dynamic_states.push(vk::DynamicState::FRAGMENT_SHADING_RATE_KHR);
            }
            // On every pipeline, so that one without the test leaves the pass's range alone.
            if logical.features.depth_bounds != 0 {
                dynamic_states.push(vk::DynamicState::DEPTH_BOUNDS);
            }
            let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&color_formats)
                .depth_attachment_format(depth_format.unwrap_or(vk::Format::UNDEFINED))
                .stencil_attachment_format(depth_format.filter(|f| rp::has_stencil(*f)).unwrap_or(vk::Format::UNDEFINED))
                .view_mask(if state.views > 1 { (1 << state.views) - 1 } else { 0 });
            let mut info = vk::GraphicsPipelineCreateInfo::default().stages(stages);
            // Mesh pipelines have no vertex input or input assembly.
            if !mesh {
                info = info.vertex_input_state(&vertex_input).input_assembly_state(&input_assembly);
            }
            if patches > 0 {
                info = info.tessellation_state(&tessellation);
            }
            info = info
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic_state)
                .layout(layout);
            info = if dynamic { info.push_next(&mut rendering) } else { info.render_pass(render_pass).subpass(0) };
            // A pass with a shading rate image (dynamic rendering only) takes only such pipelines.
            let mut flags = vk::PipelineCreateFlags::empty();
            if dynamic && logical.shading_rate.as_ref().is_some_and(|(_, l)| l.image) {
                flags |= vk::PipelineCreateFlags::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_KHR;
            }
            // As is a pass with a density map.
            if dynamic && state.density_map {
                flags |= vk::PipelineCreateFlags::RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_EXT;
            }
            info = info.flags(flags);
            unsafe { d.create_graphics_pipelines(pipeline_cache, &[info], None) }
                .map(|p| p[0])
                .map_err(|(_, e)| Error::Value(format!("Unable to create Graphics Pipeline: {e}")))
        })
    }

    /// A ray tracing pipeline from a SPIR-V library (every entry point in one module, but for
    /// the callable shaders of `desc.callable_libraries`, each in its own).
    pub fn new_raytracing(logical: Arc<Logical>, library: &ShaderBlob, desc: &RayTracerDescImpl<'_>) -> Result<Self> {
        let pipeline_cache = logical.pipeline_cache;
        let rt = logical.rt_pipeline.clone().unwrap();
        let words: Vec<u32> = library.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let exported = spirv_entry_points(&words);
        let wanted = std::iter::once(desc.raygen)
            .chain(desc.miss.iter().copied())
            .chain(desc.hit_groups.iter().flat_map(|g| [g.closest_hit, g.any_hit, g.intersection].into_iter().flatten()))
            .chain(desc.callable.iter().copied());
        for name in wanted {
            if !exported.iter().any(|e| e == name) {
                return Err(Error::Value(format!("shader '{name}' not found in the library")));
            }
        }
        // The raygen entry point names the module's first stage; the closure adds the others.
        let raygen = ShaderBlob { entry_point: Some(desc.raygen.to_string()), ..library.clone() };
        // The other libraries' callables, each once, and the index of each table entry's.
        let mut others: Vec<(&Arc<ShaderBlob>, &str)> = Vec::new();
        let mut other_of = Vec::with_capacity(desc.callable_libraries.len());
        for (blob, name) in desc.callable_libraries {
            other_of.push(match others.iter().position(|(b, n)| Arc::ptr_eq(b, blob) && n == name) {
                Some(i) => i,
                None => {
                    let words: Vec<u32> = blob.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
                    if !spirv_entry_points(&words).iter().any(|e| e == name) {
                        return Err(Error::Value(format!("callable shader '{name}' not found in its library")));
                    }
                    others.push((blob, name));
                    others.len() - 1
                }
            });
        }
        let blobs: Vec<ShaderBlob> = others.iter().map(|(b, n)| ShaderBlob { entry_point: Some(n.to_string()), ..ShaderBlob::clone(b) }).collect();
        let shaders: Vec<_> = std::iter::once((&raygen, vk::ShaderStageFlags::RAYGEN_KHR)).chain(blobs.iter().map(|b| (b, vk::ShaderStageFlags::CALLABLE_KHR))).collect();
        let mut group_count = 0u32;
        let mut compute = Self::build(logical.clone(), &shaders, &desc.bindings, None, |_, layout, stage_infos| {
            let module = stage_infos[0].module;
            let mut names: Vec<CString> = Vec::new();
            let mut stages: Vec<(vk::ShaderStageFlags, usize)> = Vec::new();
            let mut add = |names: &mut Vec<CString>, stage: vk::ShaderStageFlags, name: &str| -> Result<u32> {
                names.push(CString::new(name).map_err(|_| Error::Value("invalid entry point".into()))?);
                stages.push((stage, names.len() - 1));
                Ok(stages.len() as u32 - 1)
            };
            let general = |shader: u32| {
                vk::RayTracingShaderGroupCreateInfoKHR::default()
                    .ty(vk::RayTracingShaderGroupTypeKHR::GENERAL)
                    .general_shader(shader)
                    .closest_hit_shader(vk::SHADER_UNUSED_KHR)
                    .any_hit_shader(vk::SHADER_UNUSED_KHR)
                    .intersection_shader(vk::SHADER_UNUSED_KHR)
            };
            let mut groups = vec![general(add(&mut names, vk::ShaderStageFlags::RAYGEN_KHR, desc.raygen)?)];
            for m in desc.miss {
                groups.push(general(add(&mut names, vk::ShaderStageFlags::MISS_KHR, m)?));
            }
            for g in desc.hit_groups {
                let mut opt = |stage, name: Option<&str>| -> Result<u32> { name.map_or(Ok(vk::SHADER_UNUSED_KHR), |n| add(&mut names, stage, n)) };
                let closest = opt(vk::ShaderStageFlags::CLOSEST_HIT_KHR, g.closest_hit)?;
                let any = opt(vk::ShaderStageFlags::ANY_HIT_KHR, g.any_hit)?;
                let intersection = opt(vk::ShaderStageFlags::INTERSECTION_KHR, g.intersection)?;
                groups.push(
                    vk::RayTracingShaderGroupCreateInfoKHR::default()
                        .ty(if g.intersection.is_some() {
                            vk::RayTracingShaderGroupTypeKHR::PROCEDURAL_HIT_GROUP
                        } else {
                            vk::RayTracingShaderGroupTypeKHR::TRIANGLES_HIT_GROUP
                        })
                        .general_shader(vk::SHADER_UNUSED_KHR)
                        .closest_hit_shader(closest)
                        .any_hit_shader(any)
                        .intersection_shader(intersection),
                );
            }
            for c in desc.callable {
                groups.push(general(add(&mut names, vk::ShaderStageFlags::CALLABLE_KHR, c)?));
            }
            let own = stages.len() as u32;
            groups.extend((0..others.len() as u32).map(|i| general(own + i)));
            let stage_infos: Vec<_> =
                stages.iter().map(|(s, n)| vk::PipelineShaderStageCreateInfo::default().stage(*s).module(module).name(&names[*n])).chain(stage_infos[1..].iter().copied()).collect();
            group_count = groups.len() as u32;
            // Traversal honours the opacity micromaps of the BLASes it meets.
            let flags = if logical.micromap.is_some() { vk::PipelineCreateFlags::RAY_TRACING_OPACITY_MICROMAP_EXT } else { vk::PipelineCreateFlags::empty() };
            // And cluster BLASes.
            let clusters = super::clusters::Switch::pipeline();
            let mut info = vk::RayTracingPipelineCreateInfoKHR::default()
                .flags(flags)
                .stages(&stage_infos)
                .groups(&groups)
                .max_pipeline_ray_recursion_depth(desc.max_recursion)
                .layout(layout);
            if logical.clusters.is_some() {
                info.p_next = std::ptr::from_ref(&clusters).cast();
            }
            unsafe { rt.create_ray_tracing_pipelines(vk::DeferredOperationKHR::null(), pipeline_cache, &[info], None) }
                .map(|p| p[0])
                .map_err(|(_, e)| Error::Value(format!("Unable to create Ray Tracing Pipeline: {e}")))
        })?;

        // Shader binding table: raygen | miss... | hit groups..., each region aligned to the
        // table base alignment, records to the handle alignment.
        let (handle_size, handle_alignment, base_alignment) = logical.rt_handle;
        let handles = unsafe { rt.get_ray_tracing_shader_group_handles(compute.pipeline, 0, group_count, (group_count * handle_size) as usize) }
            .map_err(|e| Error::Backend(format!("unable to get shader group handles: {e}")))?;
        let stride = (handle_size as u64).next_multiple_of(handle_alignment as u64);
        let base = base_alignment as u64;
        let raygen_size = stride.next_multiple_of(base);
        let miss_offset = raygen_size;
        let miss_size = stride * desc.miss.len() as u64;
        let hit_offset = miss_offset + miss_size.next_multiple_of(base);
        let hit_size = stride * desc.hit_groups.len() as u64;
        let callable_offset = hit_offset + hit_size.next_multiple_of(base);
        let callable_size = stride * (desc.callable.len() + other_of.len()) as u64;
        let buffer = super::raytracing::RawBuffer::new(&logical, callable_offset + callable_size, vk::BufferUsageFlags::SHADER_BINDING_TABLE_KHR, true)?;
        let mut offsets = vec![0u64];
        offsets.extend((0..desc.miss.len() as u64).map(|i| miss_offset + stride * i));
        offsets.extend((0..desc.hit_groups.len() as u64).map(|i| hit_offset + stride * i));
        offsets.extend((0..desc.callable.len() as u64).map(|i| callable_offset + stride * i));
        // (The groups' order; the other libraries' callables may be in the table several times.)
        let own = offsets.len();
        let mut records: Vec<(usize, u64)> = offsets.into_iter().enumerate().collect();
        records.extend(other_of.iter().enumerate().map(|(i, o)| (own + o, callable_offset + stride * (desc.callable.len() + i) as u64)));
        for (g, offset) in records {
            let h = &handles[g * handle_size as usize..][..handle_size as usize];
            unsafe { std::ptr::copy_nonoverlapping(h.as_ptr(), buffer.mapped.add(offset as usize), h.len()) };
        }
        let region = |offset: u64, stride: u64, size: u64| {
            if size == 0 {
                vk::StridedDeviceAddressRegionKHR::default()
            } else {
                vk::StridedDeviceAddressRegionKHR { device_address: buffer.address + offset, stride, size }
            }
        };
        compute.sbt = Some(ShaderBindingTable {
            raygen: region(0, raygen_size, raygen_size),
            miss: region(miss_offset, stride, miss_size),
            hit: region(hit_offset, stride, hit_size),
            callable: region(callable_offset, stride, callable_size),
            _buffer: buffer,
        });
        Ok(compute)
    }

    fn build(
        logical: Arc<Logical>,
        shaders: &[(&ShaderBlob, vk::ShaderStageFlags)],
        desc: &ComputeDescImpl<'_>,
        graphics: Option<Graphics>,
        pipeline: impl FnOnce(&ash::Device, vk::PipelineLayout, &[vk::PipelineShaderStageCreateInfo]) -> Result<vk::Pipeline>,
    ) -> Result<Self> {
        let mut sources = Vec::new();
        for (shader, stage) in shaders {
            if shader.binary_type != ShaderBinaryType::Spirv {
                return Err(Error::Value(format!("the vulkan backend expects SPIR-V shaders, got {:?}", shader.binary_type)));
            }
            if shader.code.len() % 4 != 0 {
                return Err(Error::Value("Invalid SPIR-V Shader (size not a multiple of 4)".into()));
            }
            let words: Vec<u32> = shader.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let model = match *stage {
                vk::ShaderStageFlags::VERTEX => 0,
                vk::ShaderStageFlags::FRAGMENT => 4,
                vk::ShaderStageFlags::RAYGEN_KHR => 5313,
                vk::ShaderStageFlags::TASK_EXT => 5364,
                vk::ShaderStageFlags::MESH_EXT => 5365,
                _ => 5,
            };
            let entry = match &shader.entry_point {
                Some(e) => e.clone(),
                None => spirv_entry_point_of(&words, model).ok_or_else(|| Error::Value(format!("Invalid SPIR-V Shader, expected a {stage:?} OpEntryPoint")))?,
            };
            sources.push((words, entry, *stage));
        }
        if desc.bindless > 0 && !logical.bindless {
            return Err(Error::Value("Bindless Compute pipeline is not supported (the device lacks VK_EXT_mutable_descriptor_type or VK_EXT_descriptor_indexing; MoltenVK has no mutable descriptors)".into()));
        }

        // By slot, holes (slots the shader does not have) left out: no descriptor.
        let cbv: Vec<(u32, &VulkanResource)> = desc.cbv.iter().enumerate().filter_map(|(i, r)| r.as_ref().map(|r| as_vk(r).map(|r| (i as u32, r)))).collect::<Result<_>>()?;
        // SRVs can also be TLASes (inline ray tracing): those take an acceleration structure
        // descriptor; `srv` keeps buffers/textures, `accels` the TLASes, both by SRV index.
        let mut srv: Vec<(u32, &VulkanResource)> = Vec::new();
        let mut accels: Vec<(u32, &VulkanAccelerationStructure)> = Vec::new();
        for (i, r) in desc.srv.iter().enumerate() {
            let Some(r) = r else { continue };
            match r.as_any().downcast_ref::<VulkanAccelerationStructure>() {
                Some(a) => accels.push((i as u32, a)),
                None => srv.push((i as u32, as_vk(r)?)),
            }
        }
        // Bindless TLASes are mutable descriptors: where the device takes them there.
        if desc.bindless > 0 && !accels.is_empty() && !logical.mutable_types.contains(&vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
            return Err(Error::Unsupported("acceleration structures in bindless pipelines on this vulkan device (not in its mutable descriptor types)".into()));
        }
        // Dynamic constant buffers (CBV slots `0..dynamic`) are UNIFORM_BUFFER_DYNAMIC
        // descriptors in a set of their own, set 1, bound with the operation's offsets: an
        // update-after-bind layout (bindless) cannot hold them (VUID-VkDescriptorSetLayoutCreateInfo-descriptorType-03001).
        // The shaders read them there (`patch_descriptor_set`). A bindless pipeline keeps their
        // slots in set 0 too, as plain uniform buffers, for `ResourceDescriptorHeap` (read at
        // offset 0, as on D3D12).
        let dynamic = desc.dynamic_cbv.len() as u32;
        if dynamic > 0 {
            if desc.heap.is_some() {
                return Err(Error::Unsupported("dynamic constant buffers on heap pipelines".into()));
            }
            if dynamic > logical.max_dynamic_uniform_buffers {
                return Err(Error::Unsupported(format!("{dynamic} dynamic constant buffers on this vulkan device (maxDescriptorSetUniformBuffersDynamic {})", logical.max_dynamic_uniform_buffers)));
            }
            if let Some((i, _)) = cbv.iter().find(|(i, r)| *i < dynamic && r.buffer().is_none()) {
                return Err(Error::Value(format!("dynamic constant buffer {i} is not a buffer")));
            }
        }
        let uav: Vec<(u32, &VulkanResource)> = desc.uav.iter().enumerate().filter_map(|(i, r)| r.as_ref().map(|r| as_vk(r).map(|r| (i as u32, r)))).collect::<Result<_>>()?;
        let samplers: Vec<(u32, &VulkanSampler)> = desc
            .samplers
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().map(|s| (i as u32, s)))
            .map(|(i, s)| s.as_any().downcast_ref::<VulkanSampler>().map(|s| (i, s)).ok_or_else(|| Error::Value("Expected a vulkan Sampler object".into())))
            .collect::<Result<_>>()?;

        let ray_tracing = shaders.iter().any(|(_, s)| *s == vk::ShaderStageFlags::RAYGEN_KHR);
        let mesh = shaders.iter().any(|(_, s)| *s == vk::ShaderStageFlags::MESH_EXT);
        let (stage, bind_point) = if mesh {
            // ALL_GRAPHICS covers vertex to fragment only.
            (vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT | vk::ShaderStageFlags::FRAGMENT, vk::PipelineBindPoint::GRAPHICS)
        } else if graphics.is_some() {
            (vk::ShaderStageFlags::ALL_GRAPHICS, vk::PipelineBindPoint::GRAPHICS)
        } else if ray_tracing {
            (RT_STAGES, vk::PipelineBindPoint::RAY_TRACING_KHR)
        } else {
            (vk::ShaderStageFlags::COMPUTE, vk::PipelineBindPoint::COMPUTE)
        };
        let mut bindings = Vec::new();
        let mut flags = Vec::new();
        let mut mutable_lists = Vec::new();
        let mut types = HashMap::new();

        if desc.bindless == 0 {
            let mut slots: Vec<(u32, vk::DescriptorType)> = Vec::new();
            // Dynamic constant buffers are in set 1 only.
            for (i, r) in cbv.iter().filter(|(i, _)| *i >= dynamic) {
                slots.push((BindingClass::Cbv.spirv_base() + i, descriptor_type(r, BindingClass::Cbv)));
            }
            for (i, r) in &srv {
                slots.push((BindingClass::Srv.spirv_base() + i, descriptor_type(r, BindingClass::Srv)));
            }
            for (i, _) in &accels {
                slots.push((BindingClass::Srv.spirv_base() + i, vk::DescriptorType::ACCELERATION_STRUCTURE_KHR));
            }
            for (i, r) in &uav {
                slots.push((BindingClass::Uav.spirv_base() + i, descriptor_type(r, BindingClass::Uav)));
            }
            for (binding, t) in slots {
                types.insert(binding, t);
                bindings.push(vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_count(1).descriptor_type(t).stage_flags(stage));
            }
            for (i, _) in &samplers {
                let binding = BindingClass::Sampler.spirv_base() + i;
                bindings.push(vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_count(1).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(stage));
            }
        } else {
            let sampler_slots: Vec<u32> = samplers.iter().map(|(i, _)| *i).collect();
            (bindings, flags, mutable_lists) = bindless_layout(desc.bindless, &sampler_slots, stage, &logical.mutable_types);
        }

        // Storage images take the format of the texture bound to them, whatever the compiler
        // inferred (old DXC: Rgba32f for RWTexture2D<float4>); drivers do not convert.
        // A heap pipeline's set 0 is the heap's: its TLAS slots (the core let only those through)
        // are in set 1, as dynamic constant buffers are elsewhere (a heap pipeline has none).
        let heap_tlas = desc.heap.is_some() && !accels.is_empty();
        for (words, _, _) in sources.iter_mut() {
            for i in 0..dynamic {
                if let Some(patched) = patch_descriptor_set(words, BindingClass::Cbv.spirv_base() + i, 1) {
                    *words = patched;
                }
            }
            if heap_tlas {
                for (i, _) in &accels {
                    if let Some(patched) = patch_descriptor_set(words, BindingClass::Srv.spirv_base() + i, 1) {
                        *words = patched;
                    }
                }
            }
            if desc.bindless == 0 {
                for (i, r) in &uav {
                    // Typed buffers (RWBuffer<T>) too: their texel buffer views have a format, and
                    // an unformatted write needs shaderStorageImageWriteWithoutFormat, which
                    // MoltenVK lacks (VUID-...-OpTypeImage-07029).
                    let format = match r.kind {
                        Kind::Image { format, .. } => Some(format),
                        Kind::Buffer { view, .. } if view != vk::BufferView::null() => r.info().buffer.as_ref().and_then(|b| b.format).and_then(super::format::vk_format),
                        Kind::Buffer { .. } => None,
                    };
                    if let Some(format) = format {
                        if let Some(patched) = patch_storage_format(words, BindingClass::Uav.spirv_base() + i, format, logical.features.shader_storage_image_read_without_format != 0) {
                            *words = patched;
                        }
                    }
                }
            }

        // BGRA8 storage images need NonReadable when the device cannot read unknown formats.
            if logical.features.shader_storage_image_read_without_format == 0 {
                for (i, r) in &uav {
                    if let Kind::Image { format, .. } = r.kind {
                        if format == vk::Format::B8G8R8A8_UNORM || format == vk::Format::B8G8R8A8_SRGB {
                            if let Some(patched) = patch_non_readable(words, BindingClass::Uav.spirv_base() + i) {
                                *words = patched;
                            }
                        }
                    }
                }
            }
        }

        if logical.nvidia {
            for (words, _, _) in sources.iter_mut() {
                if let Some(patched) = patch_object_ray_direction(words) {
                    *words = patched;
                }
            }
            // A pipeline's any hit shaders may be in another library than what traces.
            if logical.hit_objects && sources.iter().any(|(words, _, _)| crate::shaders::payload::traces_hit_objects(words)) {
                for (words, _, _) in sources.iter_mut() {
                    if let Some(patched) = crate::shaders::payload::without_unchanged_stores(words) {
                        *words = patched;
                    }
                }
            }
        }
        for (words, _, _) in sources.iter_mut() {
            if let Some(patched) = crate::shaders::reorder::patch(words, logical.reorder, logical.hit_objects)? {
                *words = patched;
            }
        }

        for (words, _, _) in &sources {
            crate::shaders::check_spirv_16bit_features(words.iter().copied(), logical.push_constant16, logical.input_output16, &logical.name)?;
            crate::shaders::check_spirv_memory_model(words.iter().copied(), logical.memory_model, &logical.name)?;
        }
        let d = &logical.device;
        let mut modules = Vec::new();
        for (words, _, _) in &sources {
            match unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None) } {
                Ok(m) => modules.push(m),
                Err(e) => {
                    for m in modules {
                        unsafe { d.destroy_shader_module(m, None) };
                    }
                    return Err(Error::Value(format!("Unable to create Shader Module: {e}")));
                }
            }
        }

        debug_assert!(desc.bindless == 0 || (flags.len() == bindings.len() && mutable_lists.len() == bindings.len()));
        let mut binding_flags = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&mutable_lists);
        let mut layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        if desc.bindless > 0 {
            layout_info = layout_info
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut binding_flags)
                .push_next(&mut mutable_info);
        }
        let set_layout = unsafe { d.create_descriptor_set_layout(&layout_info, None) }.map_err(vkerr)?;

        let mut counts: HashMap<vk::DescriptorType, u32> = HashMap::new();
        for b in &bindings {
            *counts.entry(b.descriptor_type).or_default() += b.descriptor_count;
        }
        let pool_sizes: Vec<_> = counts.iter().map(|(t, n)| vk::DescriptorPoolSize { ty: *t, descriptor_count: *n }).collect();

        // Set 1: the dynamic constant buffers, by binding number (the order of the offsets).
        let dynamic_sets = if dynamic > 0 {
            let dynamic_bindings: Vec<_> = (0..dynamic)
                .map(|i| vk::DescriptorSetLayoutBinding::default().binding(BindingClass::Cbv.spirv_base() + i).descriptor_count(1).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).stage_flags(stage))
                .collect();
            let dynamic_layout = match unsafe { d.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&dynamic_bindings), None) } {
                Ok(l) => l,
                Err(e) => {
                    unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
                    return Err(vkerr(e));
                }
            };
            Some(Arc::new(SetPool::new(logical.clone(), dynamic_layout, vec![vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC, descriptor_count: dynamic }], false)))
        } else {
            None
        };
        // A heap pipeline's TLAS slots: set 1 is the pipeline's own set (its layout holds them only).
        let dynamic_sets = if heap_tlas { Some(Arc::new(SetPool::new(logical.clone(), set_layout, pool_sizes.clone(), false))) } else { dynamic_sets };
        let dynamic_set = match &dynamic_sets {
            Some(pool) => pool.acquire()?,
            None => vk::DescriptorSet::null(),
        };

        // A pipeline reading an application DescriptorHeap uses the heap's set (as set 0) instead
        // of its own (empty) one.
        let (sets, current, mut set_layouts) = match desc.heap {
            Some(h) => {
                if !heap_tlas {
                    unsafe { d.destroy_descriptor_set_layout(set_layout, None) };
                }
                let h = h.as_any().downcast_ref::<super::heap::VulkanDescriptorHeap>().ok_or_else(|| Error::Value("Expected a vulkan DescriptorHeap".into()))?;
                (None, VulkanBindingVersion { set: h.set, pool: None, dynamic: dynamic_set, dynamic_pool: dynamic_sets.clone(), last_use: Stamps::default() }, vec![h.layout])
            }
            None => {
                let pool = Arc::new(SetPool::new(logical.clone(), set_layout, pool_sizes, desc.bindless > 0));
                let set = pool.acquire()?;
                (Some(pool.clone()), VulkanBindingVersion { set, pool: Some(pool), dynamic: dynamic_set, dynamic_pool: dynamic_sets.clone(), last_use: Stamps::default() }, vec![set_layout])
            }
        };
        if let Some(pool) = &dynamic_sets {
            set_layouts.push(pool.layout);
        }
        let ranges = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: desc.push_size }];
        let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if desc.push_size > 0 {
            pl_info = pl_info.push_constant_ranges(&ranges);
        }
        let layout = unsafe { d.create_pipeline_layout(&pl_info, None) }.map_err(vkerr)?;
        let names: Vec<CString> = sources.iter().map(|(_, e, _)| CString::new(e.as_str())).collect::<std::result::Result<_, _>>().map_err(|_| Error::Value("invalid entry point".into()))?;
        let stage_infos: Vec<_> =
            sources.iter().zip(&modules).zip(&names).map(|(((_, _, s), m), n)| vk::PipelineShaderStageCreateInfo::default().stage(*s).module(*m).name(n)).collect();
        let pipeline = pipeline(d, layout, &stage_infos);
        let pipeline = match pipeline {
            Ok(p) => p,
            Err(e) => {
                unsafe {
                    d.destroy_pipeline_layout(layout, None);
                    for m in modules {
                        d.destroy_shader_module(m, None);
                    }
                }
                return Err(e);
            }
        };

        let compute = Self {
            logical: logical.clone(),
            modules,
            sets,
            bindings: Mutex::new(Bindings { current: Arc::new(current), written: BTreeSet::new(), dynamic_written: BTreeSet::new() }),
            layout,
            pipeline,
            push_size: desc.push_size,
            bindless: desc.bindless,
            dynamic_cbv: desc.dynamic_cbv.to_vec(),
            dynamic_sets,
            types: Mutex::new(types),
            stages: stage,
            graphics,
            bind_point,
            sbt: None,
        };
        {
            let mut b = compute.bindings.lock().unwrap();
            for (i, r) in &cbv {
                compute.write_descriptor(&mut b, BindingClass::Cbv, *i, r)?;
            }
            for (i, r) in &srv {
                compute.write_descriptor(&mut b, BindingClass::Srv, *i, r)?;
            }
            for (i, a) in &accels {
                compute.write_accel(&mut b, *i, a)?;
            }
            for (i, r) in &uav {
                compute.write_descriptor(&mut b, BindingClass::Uav, *i, r)?;
            }
            for (i, s) in &samplers {
                let binding = BindingClass::Sampler.spirv_base() + i;
                let info = [vk::DescriptorImageInfo::default().sampler(s.sampler)];
                let write = vk::WriteDescriptorSet::default().dst_set(b.current.set).dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&info);
                unsafe { d.update_descriptor_sets(&[write], &[]) };
                b.written.insert((binding, 0));
            }
        }
        Ok(compute)
    }

    /// The bindings, ready to be written: when the current version is held by a command list or
    /// used by work in flight, a copy of it becomes the current one (copy on write).
    fn writable(&self) -> Result<MutexGuard<'_, Bindings>> {
        let mut b = self.bindings.lock().unwrap();
        let busy = Arc::strong_count(&b.current) > 1 || !b.current.last_use.done(|q| self.logical.completed(q));
        if busy && self.sets.is_none() {
            // A heap pipeline: set 0 is the heap's, set 1 its TLAS slots.
            let dynamic_pool = self.dynamic_sets.as_ref().ok_or_else(|| Error::Value("a pipeline reading a descriptor heap has no bindings to change".into()))?;
            let dynamic = dynamic_pool.acquire()?;
            let copies: Vec<_> = b
                .dynamic_written
                .iter()
                .map(|&binding| vk::CopyDescriptorSet::default().src_set(b.current.dynamic).src_binding(binding).dst_set(dynamic).dst_binding(binding).descriptor_count(1))
                .collect();
            if !copies.is_empty() {
                unsafe { self.logical.device.update_descriptor_sets(&[], &copies) };
            }
            b.current = Arc::new(VulkanBindingVersion { set: b.current.set, pool: None, dynamic, dynamic_pool: Some(dynamic_pool.clone()), last_use: Stamps::default() });
        } else if busy {
            let pool = self.sets.as_ref().ok_or_else(|| Error::Value("a pipeline reading a descriptor heap has no bindings to change".into()))?;
            let set = pool.acquire()?;
            let copies: Vec<_> = b
                .written
                .iter()
                .map(|&(binding, element)| {
                    vk::CopyDescriptorSet::default()
                        .src_set(b.current.set)
                        .src_binding(binding)
                        .src_array_element(element)
                        .dst_set(set)
                        .dst_binding(binding)
                        .dst_array_element(element)
                        .descriptor_count(1)
                })
                .collect();
            if !copies.is_empty() {
                unsafe { self.logical.device.update_descriptor_sets(&[], &copies) };
            }
            let dynamic = match &self.dynamic_sets {
                Some(dynamic_pool) => {
                    let dynamic = dynamic_pool.acquire()?;
                    let copies: Vec<_> = b
                        .dynamic_written
                        .iter()
                        .map(|&binding| vk::CopyDescriptorSet::default().src_set(b.current.dynamic).src_binding(binding).dst_set(dynamic).dst_binding(binding).descriptor_count(1))
                        .collect();
                    if !copies.is_empty() {
                        unsafe { self.logical.device.update_descriptor_sets(&[], &copies) };
                    }
                    dynamic
                }
                None => vk::DescriptorSet::null(),
            };
            b.current = Arc::new(VulkanBindingVersion { set, pool: Some(pool.clone()), dynamic, dynamic_pool: self.dynamic_sets.clone(), last_use: Stamps::default() });
        }
        Ok(b)
    }

    /// A TLAS at SRV `index` (bindless: a mutable descriptor, and its `ResourceDescriptorHeap`
    /// entry; `build` refused them where the device's mutable types lack them).
    fn write_accel(&self, b: &mut Bindings, index: u32, a: &VulkanAccelerationStructure) -> Result<()> {
        let binding = BindingClass::Srv.spirv_base() + index;
        if self.bindless == 0 {
            match self.types.lock().unwrap().get(&binding) {
                Some(&vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) => {}
                Some(_) => return Err(Error::Value(format!("incompatible resource for binding {binding}"))),
                None => return Err(Error::Value(format!("invalid binding index {index}"))),
            }
        } else if index >= self.bindless {
            return Err(Error::Value(format!("invalid bindless index {index} (max {})", self.bindless)));
        } else if !self.logical.mutable_types.contains(&vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
            return Err(Error::Unsupported("acceleration structures in bindless pipelines on this vulkan device (not in its mutable descriptor types)".into()));
        }
        let handles = [a.handle];
        let mut accel = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&handles);
        // A heap pipeline's TLAS slots are in set 1.
        let heap = self.sets.is_none();
        let mut write = vk::WriteDescriptorSet::default()
            .dst_set(if heap { b.current.dynamic } else { b.current.set })
            .dst_binding(binding)
            .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
            .push_next(&mut accel);
        write.descriptor_count = 1;
        unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
        if heap {
            b.dynamic_written.insert(binding);
        } else {
            b.written.insert((binding, 0));
        }
        if self.bindless > 0 {
            let element = self.bindless + index;
            let mut accel = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&handles);
            let mut heap = vk::WriteDescriptorSet::default()
                .dst_set(b.current.set)
                .dst_binding(SPIRV_RESOURCE_HEAP_BINDING)
                .dst_array_element(element)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut accel);
            heap.descriptor_count = 1;
            unsafe { self.logical.device.update_descriptor_sets(&[heap], &[]) };
            b.written.insert((SPIRV_RESOURCE_HEAP_BINDING, element));
        }
        Ok(())
    }

    fn write_descriptor(&self, b: &mut Bindings, class: BindingClass, index: u32, r: &VulkanResource) -> Result<()> {
        let binding = class.spirv_base() + index;
        let t = descriptor_type(r, class);
        if class == BindingClass::Cbv && (index as usize) < self.dynamic_cbv.len() {
            // Set 1, a window of the operation's offset (plus a view's).
            let buffer = r.buffer().ok_or_else(|| Error::Value(format!("dynamic constant buffer {index} is not a buffer")))?;
            let info = [vk::DescriptorBufferInfo { buffer, offset: r.buffer_offset(), range: self.dynamic_cbv[index as usize] as u64 }];
            let write = vk::WriteDescriptorSet::default().dst_set(b.current.dynamic).dst_binding(binding).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC).buffer_info(&info);
            unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
            b.dynamic_written.insert(binding);
            // Bindless: the slot (and its heap entry) shows the buffer too.
            if self.bindless == 0 {
                return Ok(());
            }
        }
        if self.bindless == 0 {
            match self.types.lock().unwrap().get(&binding) {
                Some(expected) if *expected == t => {}
                Some(_) => return Err(Error::Value(format!("incompatible resource for binding {binding}"))),
                None => return Err(Error::Value(format!("invalid binding index {index}"))),
            }
        } else if index >= self.bindless {
            return Err(Error::Value(format!("invalid bindless index {index} (max {})", self.bindless)));
        }
        let mut write = vk::WriteDescriptorSet::default().dst_set(b.current.set).dst_binding(binding).descriptor_type(t);
        let buffer_info;
        let image_info;
        let texel;
        match &r.kind {
            Kind::Buffer { view, buffer } if *view != vk::BufferView::null() && t != vk::DescriptorType::UNIFORM_BUFFER => {
                let _ = buffer;
                texel = [*view];
                write = write.texel_buffer_view(&texel);
            }
            Kind::Buffer { buffer, .. } => {
                buffer_info = [vk::DescriptorBufferInfo { buffer: *buffer, offset: r.buffer_offset(), range: r.descriptor_range(t) }];
                write = write.buffer_info(&buffer_info);
            }
            Kind::Image { view, .. } => {
                // storage images need a single mip level; SRVs see the whole chain
                let view = if t == vk::DescriptorType::STORAGE_IMAGE { r.single_level_view() } else { *view };
                image_info = [vk::DescriptorImageInfo::default().image_view(view).image_layout(vk::ImageLayout::GENERAL)];
                write = write.image_info(&image_info);
            }
        }
        unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
        b.written.insert((binding, 0));
        if self.bindless > 0 {
            let slot = match class {
                BindingClass::Cbv => 0,
                BindingClass::Srv => 1,
                BindingClass::Uav => 2,
                BindingClass::Sampler => return Ok(()),
            };
            let element = slot * self.bindless + index;
            let heap = write.dst_binding(SPIRV_RESOURCE_HEAP_BINDING).dst_array_element(element);
            unsafe { self.logical.device.update_descriptor_sets(&[heap], &[]) };
            b.written.insert((SPIRV_RESOURCE_HEAP_BINDING, element));
        }
        Ok(())
    }

    /// Bind the pipeline and the descriptor sets of binding version `v` (set 1 at the dynamic
    /// `offsets`, one per dynamic constant buffer: missing ones are 0), skipping what `bound`
    /// says the command buffer already has at this bind point.
    pub(crate) fn bind_into(&self, d: &ash::Device, cmd: vk::CommandBuffer, v: &VulkanBindingVersion, offsets: &[u32], bound: &mut Bound) {
        let point = self.bind_point;
        let slot = bound.slot(point);
        let n = self.dynamic_cbv.len();
        let mut dynamic_offsets = [0u32; MAX_DYNAMIC_CBV];
        for (o, given) in dynamic_offsets[..n].iter_mut().zip(offsets) {
            *o = *given;
        }
        unsafe {
            if slot.pipeline != self.pipeline {
                d.cmd_bind_pipeline(cmd, point, self.pipeline);
                slot.pipeline = self.pipeline;
            }
            // The same sets at other offsets bind again.
            if (slot.layout, slot.set, slot.dynamic, slot.offsets) != (self.layout, v.set, v.dynamic, dynamic_offsets) {
                if v.dynamic == vk::DescriptorSet::null() {
                    d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[v.set], &[]);
                } else {
                    d.cmd_bind_descriptor_sets(cmd, point, self.layout, 0, &[v.set, v.dynamic], &dynamic_offsets[..n]);
                }
                (slot.layout, slot.set, slot.dynamic, slot.offsets) = (self.layout, v.set, v.dynamic, dynamic_offsets);
            }
        }
    }

    /// Set the push constants (the pipeline and its set are bound by `bind_into`), then record
    /// the work with `f`.
    pub(crate) fn record_into(&self, d: &ash::Device, cmd: vk::CommandBuffer, push: &[u8], f: impl FnOnce(&ash::Device, vk::CommandBuffer)) {
        unsafe {
            if !push.is_empty() && self.push_size > 0 {
                d.cmd_push_constants(cmd, self.layout, self.stages, 0, push);
            }
        }
        f(d, cmd);
    }

    fn graphics(&self) -> Result<&Graphics> {
        self.graphics.as_ref().ok_or_else(|| Error::Value("not a graphics pipeline".into()))
    }

    pub(crate) fn record_dispatch(&self, d: &ash::Device, cmd: vk::CommandBuffer, [x, y, z]: [u32; 3], push: &[u8]) {
        self.record_into(d, cmd, push, |d, cmd| unsafe { d.cmd_dispatch(cmd, x, y, z) });
    }

    pub(crate) fn record_dispatch_indirect(&self, d: &ash::Device, cmd: vk::CommandBuffer, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        let buffer = buffer_of(args)?;
        self.record_into(d, cmd, push, |d, cmd| unsafe { d.cmd_dispatch_indirect(cmd, buffer, offset) });
        Ok(())
    }

    pub(crate) fn record_dispatch_rays(&self, d: &ash::Device, cmd: vk::CommandBuffer, [x, y, z]: [u32; 3], push: &[u8]) -> Result<()> {
        let sbt = self.sbt.as_ref().ok_or_else(|| Error::Value("not a ray tracing pipeline".into()))?;
        let rt = self.logical.rt_pipeline.as_ref().ok_or_else(|| Error::Unsupported("ray tracing pipelines on this vulkan device".into()))?;
        self.record_into(d, cmd, push, |_, cmd| unsafe { rt.cmd_trace_rays(cmd, &sbt.raygen, &sbt.miss, &sbt.hit, &sbt.callable, x, y, z) });
        Ok(())
    }

    /// `vkCmdTraceRaysIndirectKHR` over the pipeline's shader binding table, reading width,
    /// height and depth at `args`' device address plus `offset` (a multiple of 4, as Vulkan needs).
    pub(crate) fn record_dispatch_rays_indirect(&self, d: &ash::Device, cmd: vk::CommandBuffer, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        let sbt = self.sbt.as_ref().ok_or_else(|| Error::Value("not a ray tracing pipeline".into()))?;
        let rt = self.logical.rt_pipeline.as_ref().ok_or_else(|| Error::Unsupported("ray tracing pipelines on this vulkan device".into()))?;
        let r = args.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("indirect arguments must be in a vulkan Buffer".into()))?;
        let address = r.device_address()? + offset;
        self.record_into(d, cmd, push, |_, cmd| unsafe { rt.cmd_trace_rays_indirect(cmd, &sbt.raygen, &sbt.miss, &sbt.hit, &sbt.callable, address) });
        Ok(())
    }

    /// Record `f` in the pass the command list has open (`in_pass`), or else in a pass of its
    /// own on the pipeline's baked targets (loading and storing them; without dynamic
    /// rendering, on the cached render pass and framebuffer, see `render_pass::begin_fallback`).
    fn around(&self, cmd: vk::CommandBuffer, in_pass: bool, f: impl FnOnce()) -> Result<()> {
        if in_pass {
            f();
            return Ok(());
        }
        let g = self.graphics()?;
        if g.rtv.is_empty() && g.dsv.is_none() {
            return Err(Error::Value("this Rasterizer has target formats only: it draws inside a render pass".into()));
        }
        let load = |t: &Target| (t.3, t.1, vk::AttachmentLoadOp::LOAD, vk::AttachmentStoreOp::STORE, vk::ClearValue::default(), t.5);
        let stencil = g.dsv.as_ref().filter(|t| super::render_pass::has_stencil(t.1)).map(|_| vk::AttachmentLoadOp::LOAD);
        let targets = super::render_pass::PassTargets { views: 1, density: None, resolve: Vec::new(), depth_resolve: None, color: g.rtv.iter().map(load).collect(), depth: g.dsv.as_ref().map(load), stencil, width: g.width, height: g.height, samples: g.samples, shading_rate: None };
        super::render_pass::begin(&self.logical, cmd, &targets)?;
        f();
        super::render_pass::end(&self.logical, cmd);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_draw(&self, d: &ash::Device, cmd: vk::CommandBuffer, in_pass: bool, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        self.around(cmd, in_pass, || self.record_into(d, cmd, push, |d, cmd| unsafe { d.cmd_draw(cmd, vertices, instances, first_vertex, first_instance) }))
    }

    /// An indexed draw of the open pass (the command list bound the index buffer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_draw_indexed(&self, d: &ash::Device, cmd: vk::CommandBuffer, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) {
        self.record_into(d, cmd, push, |d, cmd| unsafe { d.cmd_draw_indexed(cmd, indices, instances, first_index, base_vertex, first_instance) });
    }

    /// The loader of indirect draw counts, when `count` asks for one.
    fn count_loader(&self, count: Option<(vk::Buffer, u64)>) -> Result<Option<ash::khr::draw_indirect_count::Device>> {
        match count {
            Some(_) => Ok(Some(
                self.logical
                    .draw_indirect_count
                    .clone()
                    .ok_or_else(|| Error::Unsupported("indirect draw counts (VK_KHR_draw_indirect_count) on this device".into()))?,
            )),
            None => Ok(None),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_draw_indirect(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        in_pass: bool,
        args: &dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&dyn ResourceImpl, u64)>,
        push: &[u8],
    ) -> Result<()> {
        let args = buffer_of(args)?;
        let count = count.map(|(c, o)| buffer_of(c).map(|c| (c, o))).transpose()?;
        let count_loader = self.count_loader(count)?;
        let multi = self.logical.features.multi_draw_indirect != 0;
        self.around(cmd, in_pass, || {
            self.record_into(d, cmd, push, |d, cmd| unsafe {
                match (count, &count_loader) {
                    (Some((count_buffer, count_offset)), Some(loader)) => loader.cmd_draw_indirect_count(cmd, args, offset, count_buffer, count_offset, draw_count, stride),
                    _ if multi || draw_count <= 1 => d.cmd_draw_indirect(cmd, args, offset, draw_count, stride),
                    // without multiDrawIndirect: one call per draw
                    _ => {
                        for i in 0..draw_count as u64 {
                            d.cmd_draw_indirect(cmd, args, offset + i * stride as u64, 1, stride);
                        }
                    }
                }
            })
        })
    }

    /// Indexed indirect draws of the open pass (the command list bound the index buffer).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_draw_indexed_indirect(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        args: &dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&dyn ResourceImpl, u64)>,
        push: &[u8],
    ) -> Result<()> {
        let args = buffer_of(args)?;
        let count = count.map(|(c, o)| buffer_of(c).map(|c| (c, o))).transpose()?;
        let count_loader = self.count_loader(count)?;
        let multi = self.logical.features.multi_draw_indirect != 0;
        self.record_into(d, cmd, push, |d, cmd| unsafe {
            match (count, &count_loader) {
                (Some((count_buffer, count_offset)), Some(loader)) => loader.cmd_draw_indexed_indirect_count(cmd, args, offset, count_buffer, count_offset, draw_count, stride),
                _ if multi || draw_count <= 1 => d.cmd_draw_indexed_indirect(cmd, args, offset, draw_count, stride),
                // without multiDrawIndirect: one call per draw
                _ => {
                    for i in 0..draw_count as u64 {
                        d.cmd_draw_indexed_indirect(cmd, args, offset + i * stride as u64, 1, stride);
                    }
                }
            }
        });
        Ok(())
    }

    pub(crate) fn record_dispatch_mesh(&self, d: &ash::Device, cmd: vk::CommandBuffer, in_pass: bool, [x, y, z]: [u32; 3], push: &[u8]) -> Result<()> {
        let (loader, _) = self.logical.mesh.as_ref().ok_or_else(|| Error::Unsupported("mesh shaders on this vulkan device".into()))?;
        self.around(cmd, in_pass, || self.record_into(d, cmd, push, |_, cmd| unsafe { loader.cmd_draw_mesh_tasks(cmd, x, y, z) }))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_dispatch_mesh_indirect(
        &self,
        d: &ash::Device,
        cmd: vk::CommandBuffer,
        in_pass: bool,
        args: &dyn ResourceImpl,
        offset: u64,
        draw_count: u32,
        stride: u32,
        count: Option<(&dyn ResourceImpl, u64)>,
        push: &[u8],
    ) -> Result<()> {
        let (loader, _) = self.logical.mesh.as_ref().ok_or_else(|| Error::Unsupported("mesh shaders on this vulkan device".into()))?;
        let args = buffer_of(args)?;
        let count = count.map(|(c, o)| buffer_of(c).map(|c| (c, o))).transpose()?;
        if count.is_some() && self.logical.draw_indirect_count.is_none() {
            return Err(Error::Unsupported("indirect mesh dispatch counts (VK_KHR_draw_indirect_count) on this device".into()));
        }
        let multi = self.logical.features.multi_draw_indirect != 0;
        self.around(cmd, in_pass, || {
            self.record_into(d, cmd, push, |_, cmd| unsafe {
                match count {
                    Some((count_buffer, count_offset)) => loader.cmd_draw_mesh_tasks_indirect_count(cmd, args, offset, count_buffer, count_offset, draw_count, stride),
                    None if multi || draw_count <= 1 => loader.cmd_draw_mesh_tasks_indirect(cmd, args, offset, draw_count, stride),
                    // without multiDrawIndirect: one call per dispatch
                    None => {
                        for i in 0..draw_count as u64 {
                            loader.cmd_draw_mesh_tasks_indirect(cmd, args, offset + i * stride as u64, 1, stride);
                        }
                    }
                }
            })
        })
    }

    /// Clear the render targets to `color` and the depth target to `depth`. The tracker sees
    /// attachment writes, as for draws.
    /// - A target in its image's format (and the depth target) is cleared by a transfer over the
    ///   mip and slices it shows (`target_range`; every layer of a whole array texture), wrapped in
    ///   barriers from and back to the attachment stages.
    /// - A view in another format (sRGB, UINT, ... of a mutable texture) is cleared by a load-op
    ///   clear of its attachment view: vkCmdClearColorImage reads the clear value in the image's
    ///   format, the attachment in the view's (sRGB encoding, integer values), as `Load::Clear` does.
    pub(crate) fn record_clear(&self, d: &ash::Device, cmd: vk::CommandBuffer, color: [f32; 4], depth: f32) -> Result<()> {
        let g = self.graphics()?;
        let (transfer, in_pass): (Vec<&Target>, Vec<&Target>) = g.rtv.iter().partition(|t| t.1 == t.4);
        let attachment_stages = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
            | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
        let attachment_access = vk::AccessFlags::COLOR_ATTACHMENT_READ
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
        // Each with its layout as a target: the clears take it in GENERAL.
        let images: Vec<(vk::Image, vk::ImageSubresourceRange, vk::ImageLayout)> = transfer.iter().copied().chain(g.dsv.as_ref()).map(|t| (t.0, t.2, t.5)).collect();
        let barriers = |src_access, dst_access, clearing: bool| -> Vec<vk::ImageMemoryBarrier<'static>> {
            images
                .iter()
                .map(|(image, range, layout)| {
                    let (old, new) = if clearing { (*layout, vk::ImageLayout::GENERAL) } else { (vk::ImageLayout::GENERAL, *layout) };
                    vk::ImageMemoryBarrier::default()
                        .src_access_mask(src_access)
                        .dst_access_mask(dst_access)
                        .old_layout(old)
                        .new_layout(new)
                        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                        .image(*image)
                        .subresource_range(*range)
                })
                .collect()
        };
        let empty = vk::DependencyFlags::empty();
        if !images.is_empty() {
            unsafe {
                let before = barriers(attachment_access, vk::AccessFlags::TRANSFER_WRITE, true);
                d.cmd_pipeline_barrier(cmd, attachment_stages, vk::PipelineStageFlags::TRANSFER, empty, &[], &[], &before);
                for (image, format, range, ..) in &transfer {
                    d.cmd_clear_color_image(cmd, *image, vk::ImageLayout::GENERAL, &super::render_pass::clear_color(*format, color), &[*range]);
                }
                if let Some((image, _, range, ..)) = g.dsv {
                    d.cmd_clear_depth_stencil_image(cmd, image, vk::ImageLayout::GENERAL, &vk::ClearDepthStencilValue { depth, stencil: 0 }, &[range]);
                }
                let after = barriers(vk::AccessFlags::TRANSFER_WRITE, attachment_access, false);
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, attachment_stages, empty, &[], &[], &after);
            }
        }
        if !in_pass.is_empty() {
            // An attachment write, as the tracker records it: no barrier of its own.
            let clear = |t: &&Target| (t.3, t.1, vk::AttachmentLoadOp::CLEAR, vk::AttachmentStoreOp::STORE, vk::ClearValue { color: super::render_pass::clear_color(t.1, color) }, t.5);
            let targets = super::render_pass::PassTargets { views: 1, density: None, resolve: Vec::new(), depth_resolve: None, color: in_pass.iter().map(clear).collect(), depth: None, stencil: None, width: g.width, height: g.height, samples: g.samples, shading_rate: None };
            super::render_pass::begin(&self.logical, cmd, &targets)?;
            super::render_pass::end(&self.logical, cmd);
        }
        Ok(())
    }
}

/// The buffer of an indirect argument (or count) resource.
fn buffer_of(r: &dyn ResourceImpl) -> Result<vk::Buffer> {
    r.as_any()
        .downcast_ref::<VulkanResource>()
        .and_then(|r| r.buffer())
        .ok_or_else(|| Error::Value("indirect arguments must be in a vulkan Buffer".into()))
}

impl Drop for VulkanCompute {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
            self.logical.wait_idle_all();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            for m in &self.modules {
                d.destroy_shader_module(*m, None);
            }
        }
    }
}

impl VulkanCompute {
    fn snapshot_bindings(&self) -> crate::backend::RecordedBindings {
        self.bindings.lock().unwrap().current.clone()
    }

    /// Write a binding into a version no command list or GPU work uses (no wait for the GPU).
    fn bind_resource(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if let Some(a) = resource.as_any().downcast_ref::<VulkanAccelerationStructure>() {
            if class != BindingClass::Srv {
                return Err(Error::Value("acceleration structures can only be bound as SRVs".into()));
            }
            let mut b = self.writable()?;
            return self.write_accel(&mut b, index, a);
        }
        let r = as_vk(resource)?;
        let mut b = self.writable()?;
        self.write_descriptor(&mut b, class, index, r)
    }
}

impl VulkanCompute {
    /// Name the pipeline, its layout and its shader binding table.
    fn name_all(&self, label: &str) {
        self.logical.name(self.pipeline, label);
        self.logical.name(self.layout, label);
        if let Some(sbt) = &self.sbt {
            self.logical.name(sbt._buffer.buffer, label);
        }
    }
}

impl ComputeImpl for VulkanCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bind_resource(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

impl RayTracerImpl for VulkanCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bind_resource(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

/// The geometry stages of a graphics pipeline.
#[derive(Clone, Copy)]
pub enum GraphicsStages<'a> {
    Vertex(&'a ShaderBlob),
    /// Optional task (amplification) shader and mesh shader.
    Mesh(Option<&'a ShaderBlob>, &'a ShaderBlob),
    /// Vertex, hull (tessellation control) and domain (tessellation evaluation) shaders.
    Tessellated(&'a ShaderBlob, &'a ShaderBlob, &'a ShaderBlob),
}

impl RasterizerImpl for VulkanCompute {
    fn snapshot(&self) -> crate::backend::RecordedBindings {
        self.snapshot_bindings()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bind_resource(class, index, resource)
    }
    fn set_label(&self, label: &str) {
        self.name_all(label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entry_point_from_minimal_module() {
        // header (5 words) + OpEntryPoint GLCompute %1 "main"
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 2, 0];
        let name = u32::from_le_bytes(*b"main");
        words.extend_from_slice(&[(5 << 16) | 15, 5, 1, name, 0]);
        assert_eq!(spirv_entry_point_of(&words, 5).as_deref(), Some("main"));
    }

    /// A storage image module: %ids 20.. are variables at bindings 0.., all of one image type
    /// (%2, Unknown format) through one pointer type (%3) when `shared`, else each its own
    /// (told apart by its arrayed operand: SPIR-V has no two equal image types).
    fn storage_images(count: u32, shared: bool) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 100, 0];
        // OpTypeFloat %1 32
        words.extend([(3 << 16) | 22, 1, 32]);
        let types = if shared { 1 } else { count };
        for t in 0..types {
            let (image, pointer) = (2 + 2 * t, 3 + 2 * t);
            // OpTypeImage %image %1 2D depth 0 arrayed t ms 0 sampled 2 (storage) format Unknown
            words.extend([(9 << 16) | 25, image, 1, 1, 0, t, 0, 2, 0]);
            // OpTypePointer %pointer UniformConstant %image
            words.extend([(4 << 16) | 32, pointer, 0, image]);
        }
        for v in 0..count {
            let pointer = if shared { 3 } else { 3 + 2 * v };
            // OpDecorate %v Binding v; OpVariable %pointer %v UniformConstant
            words.extend([(4 << 16) | 71, 20 + v, 33, v]);
            words.extend([(4 << 16) | 59, pointer, 20 + v, 0]);
        }
        for v in 0..count {
            // OpLoad %image %(40 + v) %(20 + v)
            words.extend([(4 << 16) | 61, if shared { 2 } else { 2 + 2 * v }, 40 + v, 20 + v]);
        }
        words
    }

    /// The format of the image type of variable %`var`.
    fn image_format_of(words: &[u32], var: u32) -> u32 {
        let mut at = 5;
        let mut found = (None, None);
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            if words[at] & 0xffff == 59 && words[at + 2] == var {
                found.0 = Some(words[at + 1]);
            }
            at += len;
        }
        at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            if words[at] & 0xffff == 32 && Some(words[at + 1]) == found.0 {
                found.1 = Some(words[at + 3]);
            }
            at += len;
        }
        at = 5;
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            if words[at] & 0xffff == 25 && Some(words[at + 1]) == found.1 {
                return words[at + 8];
            }
            at += len;
        }
        panic!("no image type for %{var}");
    }

    /// The words of every instruction of opcode `op`.
    fn all_of(words: &[u32], op: u32) -> Vec<&[u32]> {
        let mut at = 5;
        let mut found = Vec::new();
        while at < words.len() {
            let len = (words[at] >> 16) as usize;
            if words[at] & 0xffff == op {
                found.push(&words[at..at + len]);
            }
            at += len;
        }
        found
    }

    /// No two image types alike (SPIR-V forbids it), every type before its use, every load of the
    /// type of its variable, every id under the bound.
    fn check_storage_images(words: &[u32]) {
        let images = all_of(words, 25);
        for (i, a) in images.iter().enumerate() {
            assert!(a[1] < words[3]);
            assert!(images[..i].iter().all(|b| a[2..] != b[2..]), "two equal image types");
        }
        let position = |op: u32, id_at: usize, id: u32| {
            let mut at = 5;
            while at < words.len() {
                if words[at] & 0xffff == op && words[at + id_at] == id {
                    return at;
                }
                at += (words[at] >> 16) as usize;
            }
            panic!("%{id} is not defined");
        };
        for pointer in all_of(words, 32) {
            assert!(pointer[1] < words[3]);
            assert!(position(25, 1, pointer[3]) < position(32, 1, pointer[1]));
        }
        let image_of = |var: u32| {
            let pointer = words[position(59, 2, var) + 1];
            assert!(position(32, 1, pointer) < position(59, 2, var));
            words[position(32, 1, pointer) + 3]
        };
        for load in all_of(words, 61) {
            assert_eq!(load[1], image_of(load[3]));
        }
    }

    /// RWTexture2D<float> and RWTexture2D<float4> share one image type (and DXC one pointer
    /// type). Retyping it for one binding would declare the other R16f too (RADV then writes
    /// only red), and leaving it Unknown breaks devices without
    /// shaderStorageImageWriteWithoutFormat (V3D): every variable gets the type of its view.
    #[test]
    fn storage_format_patch_splits_shared_image_types() {
        let formats = |words: &[u32], count: u32| (0..count).map(|v| image_format_of(words, 20 + v)).collect::<Vec<_>>();
        let patch_all = |words: &[u32], views: &[vk::Format]| {
            let mut words = words.to_vec();
            for (binding, &format) in views.iter().enumerate() {
                if let Some(patched) = patch_storage_format(&words, binding as u32, format, true) {
                    words = patched;
                }
                check_storage_images(&words);
            }
            words
        };
        const R16: vk::Format = vk::Format::R16_SFLOAT;
        const RGBA16: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
        const RGBA8: vk::Format = vk::Format::R8G8B8A8_UNORM;
        const BGRA8: vk::Format = vk::Format::B8G8R8A8_UNORM;
        for shared in [true, false] {
            let two = storage_images(2, shared);
            let one = patch_storage_format(&two, 0, R16, true).unwrap();
            assert_eq!(formats(&one, 2), [9, 0], "the other binding keeps its format");
            assert_eq!(formats(&patch_all(&two, &[R16, RGBA16]), 2), [9, 2]);
            assert_eq!(formats(&patch_all(&two, &[RGBA16, RGBA16]), 2), [2, 2]);
            assert_eq!(formats(&patch_all(&two, &[RGBA8, BGRA8]), 2), [4, 0]);
            let four = storage_images(4, shared);
            assert_eq!(formats(&patch_all(&four, &[RGBA16, R16, RGBA16, RGBA8]), 4), [2, 9, 2, 4]);
        }
        assert_eq!(formats(&patch_all(&storage_images(1, true), &[RGBA8]), 1), [4]);
    }

    /// An image handed on as a value (a function argument) would need new types there too.
    #[test]
    fn storage_format_patch_leaves_shared_images_passed_to_functions() {
        let mut words = storage_images(2, true);
        // OpFunctionCall %type %result %function %loaded (the load of variable %20)
        words.extend([(5 << 16) | 57, 1, 70, 71, 40]);
        assert!(patch_storage_format(&words, 0, vk::Format::R16_SFLOAT, true).is_none());
        assert_eq!(image_format_of(&patch_storage_format(&words, 1, vk::Format::R16_SFLOAT, true).unwrap(), 21), 9);
    }

    /// Dynamic constant buffers move to set 1: only set 0's variables at that binding.
    #[test]
    fn descriptor_set_patch_moves_one_binding() {
        // OpDecorate (4 words): %10 set 0 binding 0, %11 set 0 binding 1, %12 set 2 binding 0.
        let decorate = |id: u32, decoration: u32, value: u32| [(4 << 16) | 71, id, decoration, value];
        let mut words = vec![0x0723_0203, 0x0001_0000, 0, 20, 0];
        for (id, set, binding) in [(10, 0, 0), (11, 0, 1), (12, 2, 0)] {
            words.extend(decorate(id, 34, set));
            words.extend(decorate(id, 33, binding));
        }
        let patched = patch_descriptor_set(&words, 0, 1).unwrap();
        let set = |w: &[u32], id: u32| w[5..].chunks(4).find(|d| d[1] == id && d[2] == 34).map(|d| d[3]);
        assert_eq!((set(&patched, 10), set(&patched, 11), set(&patched, 12)), (Some(1), Some(0), Some(2)));
        assert_eq!(set(&words, 10), Some(0));
        assert!(patch_descriptor_set(&words, 5, 1).is_none());
    }

    /// Object ray direction reads become world-to-object times world direction, only in modules
    /// that also read the object ray origin; the module keeps its other instructions.
    #[test]
    fn object_ray_direction_patch() {
        if !crate::shaders::dxc::available() {
            return;
        }
        let source = |body: &str| {
            format!(
                "RaytracingAccelerationStructure scene : register(t0);
                RWStructuredBuffer<float4> result : register(u0);
                [numthreads(1, 1, 1)]
                void main() {{
                    RayDesc ray = {{ float3(0, 10, 0), 0, float3(0, -1, 0), 100 }};
                    RayQuery<RAY_FLAG_NONE> q;
                    q.TraceRayInline(scene, RAY_FLAG_NONE, 0xff, ray);
                    float3 acc = 0;
                    while (q.Proceed()) acc += {body};
                    if (q.CommittedStatus() != COMMITTED_NOTHING) acc += q.CommittedObjectRayDirection();
                    result[0] = float4(acc, 0);
                }}"
            )
        };
        let words = |body: &str| {
            let blob = crate::shaders::compile_hlsl(&source(body), "main", "cs_6_5", ShaderBinaryType::Spirv).unwrap();
            blob.code.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u32>>()
        };
        let ops = |w: &[u32]| {
            let mut ops = Vec::new();
            let mut at = 5;
            while at < w.len() {
                ops.push(w[at] & 0xffff);
                at += (w[at] >> 16) as usize;
            }
            assert_eq!(at, w.len());
            ops
        };
        let count = |w: &[u32], op: u32| ops(w).iter().filter(|&&o| o == op).count();
        assert!(patch_object_ray_direction(&words("q.CandidateObjectRayDirection()")).is_none());
        let original = words("q.CandidateObjectRayOrigin() + q.CandidateObjectRayDirection()");
        let patched = patch_object_ray_direction(&original).unwrap();
        // Two direction reads (candidate, committed) become two matrix and world direction reads.
        assert_eq!((count(&original, 6027), count(&original, 6032), count(&original, 6029)), (2, 0, 0));
        assert_eq!((count(&patched, 6027), count(&patched, 6032), count(&patched, 6029), count(&patched, 6028)), (0, 2, 2, 1));
        // One float4x3 type added, and the bound covers the new ids.
        assert_eq!(count(&patched, 24), count(&original, 24) + 1);
        assert_eq!(patched[3], original[3] + 1 + 2 * 12);
        if let Ok(path) = std::env::var("COMPUSHADY_DUMP_PATCHED") {
            std::fs::write(path, patched.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }

    #[test]
    fn bindless_layout_has_one_list_and_flags_per_binding() {
        let partially = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        // The device's mutable types: the base six, or those and acceleration structures.
        let base = super::super::BASE_MUTABLE_TYPES.to_vec();
        let with_accel: Vec<_> = base.iter().copied().chain([vk::DescriptorType::ACCELERATION_STRUCTURE_KHR]).collect();
        let cases = [(1, vec![]), (4, vec![0]), (4, vec![0, 2, 5]), (16, vec![1, 3]), (340, vec![]), (341, vec![0, 1]), (1024, vec![7])];
        for ((bindless, samplers), mutable_types) in cases.iter().flat_map(|c| [(c.clone(), &base), (c.clone(), &with_accel)]) {
            let (bindings, flags, lists) = bindless_layout(bindless, &samplers, vk::ShaderStageFlags::COMPUTE, mutable_types);
            let case = format!("bindless {bindless}, samplers {samplers:?}, {} mutable types", mutable_types.len());
            assert_eq!(bindings.len(), 3 * bindless as usize + 1 + samplers.len(), "{case}");
            assert_eq!(flags.len(), bindings.len(), "{case}: pBindingFlags");
            assert_eq!(lists.len(), bindings.len(), "{case}: pMutableDescriptorTypeLists");
            assert!(bindings.windows(2).all(|w| w[0].binding < w[1].binding), "{case}: pBindings sorted and unique");
            for (k, ((b, f), l)) in bindings.iter().zip(&flags).zip(&lists).enumerate() {
                let types: &[vk::DescriptorType] = if l.descriptor_type_count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(l.p_descriptor_types, l.descriptor_type_count as usize) } };
                let (expected_types, expected_flags): (&[vk::DescriptorType], _) = match b.descriptor_type {
                    vk::DescriptorType::MUTABLE_EXT => (&mutable_types[..], partially),
                    vk::DescriptorType::UNIFORM_BUFFER => (&[], partially),
                    vk::DescriptorType::SAMPLER => (&[], vk::DescriptorBindingFlags::empty()),
                    t => panic!("{case}: pBindings[{k}] is {t:?}"),
                };
                assert_eq!(types, expected_types, "{case}: list {k} (binding {})", b.binding);
                assert_eq!(*f, expected_flags, "{case}: flags {k} (binding {})", b.binding);
                let class = match b.binding {
                    n if n == SPIRV_RESOURCE_HEAP_BINDING => {
                        assert_eq!((b.descriptor_type, b.descriptor_count), (vk::DescriptorType::MUTABLE_EXT, 3 * bindless), "{case}: heap");
                        continue;
                    }
                    n if n >= BindingClass::Sampler.spirv_base() => BindingClass::Sampler,
                    n if n >= BindingClass::Uav.spirv_base() => BindingClass::Uav,
                    n if n >= BindingClass::Srv.spirv_base() => BindingClass::Srv,
                    _ => BindingClass::Cbv,
                };
                let t = match class {
                    BindingClass::Cbv => vk::DescriptorType::UNIFORM_BUFFER,
                    BindingClass::Sampler => vk::DescriptorType::SAMPLER,
                    _ => vk::DescriptorType::MUTABLE_EXT,
                };
                assert_eq!((b.descriptor_type, b.descriptor_count), (t, 1), "{case}: binding {}", b.binding);
            }
            let numbers: Vec<u32> = bindings.iter().map(|b| b.binding).collect();
            for class in [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav] {
                assert!((0..bindless).all(|i| numbers.contains(&(class.spirv_base() + i))), "{case}: {class:?} slots");
            }
            assert!(samplers.iter().all(|i| numbers.contains(&(BindingClass::Sampler.spirv_base() + i))), "{case}: samplers");
        }
    }
}
