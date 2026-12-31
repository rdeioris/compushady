//! SPIR-V -> MSL / GLSL through SPIRV-Cross, with the legacy compushady Metal binding layout.
//!
//! Resources are sorted per class (CBV 0.., SRV 1024.., UAV 2048.., samplers 3072..) and get
//! sequential Metal indices in that order: buffers (uniform/storage) `[[buffer(n)]]`, images and
//! texel buffers `[[texture(n)]]`, samplers `[[sampler(n)]]`; push constants take the buffer index
//! after the last buffer. The Metal backend binds resources in the same order.
//! `ResourceDescriptorHeap` becomes a tier 2 argument buffer (see `use_resource_heap`).
//! `GetDimensions` of raw and structured buffers reads their sizes from a table at
//! `[[buffer(MSL_BUFFER_SIZES)]]`, which the Metal backend binds.

use spirv_cross2::compile::CompilableTarget;
use spirv_cross2::compile::msl::{BindTarget, MslVersion, ResourceBinding};
use spirv_cross2::reflect::{DecorationValue, ExecutionModeArguments, ResourceType};
use spirv_cross2::targets::{Glsl, Msl};
use spirv_cross2::{Compiler, Module, spirv};

use super::cache;
use crate::types::{SPIRV_RESOURCE_HEAP_BINDING, SPIRV_SAMPLER_HEAP_BINDING};
use crate::{Error, Result};

fn err(e: impl std::fmt::Display) -> Error {
    crate::shaders::shader_error(format!("SPIRV-Cross: {e}"), Vec::new())
}

/// `err` for `compile`: `GetDimensions` (OpArrayLength) of a buffer read through
/// `ResourceDescriptorHeap` needs SPIRV-Cross's `runtime_array_rich_descriptor` MSL option, which
/// its C API (spirv-cross-sys 0.7) does not expose: unsupported on Metal (plan
/// 2026-12-04-bindless-gaps, erratum E-M3).
fn compile_err(e: impl std::fmt::Display) -> Error {
    let message = e.to_string();
    if message.contains("rich descriptor") {
        return Error::Unsupported(format!("GetDimensions of buffers read through ResourceDescriptorHeap on Metal (SPIRV-Cross: {message})"));
    }
    err(message)
}

fn words(spirv: &[u8]) -> Result<Vec<u32>> {
    if spirv.len() % 4 != 0 {
        return Err(crate::shaders::shader_error("SPIR-V size is not a multiple of 4", Vec::new()));
    }
    Ok(spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Buffer,
    Texture,
    Sampler,
}

/// MSL source, its (cleansed) compute entry point name and threadgroup size.
pub fn to_msl(spirv: &[u8]) -> Result<(String, String, [u32; 3])> {
    to_msl_with(spirv, false)
}

/// `to_msl`; `raw_user_ids` keeps the hit group offset that Metal TLAS user IDs carry in their
/// top 8 bits (the emulated RayTracer reads it), otherwise a ray query's `InstanceID()` masks it
/// away (`msl_user_ids`).
///
/// SPIR-V with 64-bit atomics is refused (`Error::Unsupported` naming the capability): this
/// SPIRV-Cross can't translate them, and Metal has neither `Capabilities::int64_atomics` nor
/// `int64_atomics_shared`.
///
/// Answered from the shader cache (`shaders::cache`) when it has this conversion.
pub fn to_msl_with(spirv: &[u8], raw_user_ids: bool) -> Result<(String, String, [u32; 3])> {
    // Metal has no reordering: `dx::MaybeReorderThread` goes (see `shaders::reorder`).
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let stripped: Option<Vec<u8>> = super::reorder::patch(&words, super::reorder::Reorder::None, false)?.map(|w| w.iter().flat_map(|x| x.to_le_bytes()).collect());
    let spirv: &[u8] = stripped.as_deref().unwrap_or(spirv);
    let key = cache::key("spirv-cross msl", |k| {
        k.u32(raw_user_ids as u32).bytes(spirv);
    });
    let hit = cache::fetch(&key, |payload| {
        let mut entry = cache::Reader(payload);
        let found = (entry.str()?.to_string(), entry.str()?.to_string(), [entry.u32()?, entry.u32()?, entry.u32()?]);
        entry.end()?;
        Some(found)
    });
    if let Some(hit) = hit {
        return Ok(hit);
    }
    let (msl, entry, size) = msl_uncached(spirv, raw_user_ids)?;
    cache::store(&key, &cache::Writer::default().str(&msl).str(&entry).u32(size[0]).u32(size[1]).u32(size[2]).finish());
    Ok((msl, entry, size))
}

fn msl_uncached(spirv: &[u8], raw_user_ids: bool) -> Result<(String, String, [u32; 3])> {
    // Metal has 64-bit atomic min and max only (`msl_int64`); the device's own capability is
    // checked when its pipeline is created.
    let metal = crate::Capabilities { int64_atomics_min_max: true, ..Default::default() };
    crate::shaders::check_int64_need(crate::shaders::spirv_int64_atomics(spirv)?, &metal, "Metal")?;
    let mut words = words(spirv)?;
    let helpers = crate::shaders::msl_int64::rewrite(&mut words)?;
    crate::shaders::msl_user_ids::rewrite(&mut words, !raw_user_ids);
    crate::shaders::msl_private_reads::rewrite(&mut words);
    let mut compiler = Compiler::<Msl>::new(Module::from_words(&words)).map_err(err)?;
    let resources = compiler.shader_resources().map_err(err)?;
    let mut found: Vec<(u32, Kind)> = Vec::new();
    let mut heap = Vec::new();
    for (ty, kind) in [
        (ResourceType::UniformBuffer, Kind::Buffer),
        (ResourceType::StorageBuffer, Kind::Buffer),
        // Bound with setAccelerationStructure:atBufferIndex:.
        (ResourceType::AccelerationStructure, Kind::Buffer),
        (ResourceType::StorageImage, Kind::Texture),
        (ResourceType::SampledImage, Kind::Texture),
        (ResourceType::SeparateImage, Kind::Texture),
        (ResourceType::SeparateSamplers, Kind::Sampler),
    ] {
        for r in resources.resources_for_type(ty).map_err(err)? {
            if let Some(DecorationValue::Literal(binding)) = compiler.decoration(r.id, spirv::Decoration::Binding).map_err(err)? {
                if binding == SPIRV_SAMPLER_HEAP_BINDING {
                    return Err(crate::shaders::shader_error("SamplerDescriptorHeap is not supported on Metal", Vec::new()));
                }
                if binding == SPIRV_RESOURCE_HEAP_BINDING {
                    heap.push(r.id);
                } else {
                    found.push((binding, kind));
                }
            }
        }
    }
    let has_push = resources.resources_for_type(ResourceType::PushConstant).map_err(err)?.next().is_some();
    let ray_query = resources.resources_for_type(ResourceType::AccelerationStructure).map_err(err)?.next().is_some();
    found.sort_by_key(|(b, _)| *b);
    let entries: Vec<(String, spirv::ExecutionModel)> = compiler.entry_points().map_err(err)?.map(|e| (e.name.to_string(), e.execution_model)).collect();
    let (name, model) = [
        spirv::ExecutionModel::GLCompute,
        spirv::ExecutionModel::Vertex,
        spirv::ExecutionModel::Fragment,
        spirv::ExecutionModel::TaskEXT,
        spirv::ExecutionModel::MeshEXT,
    ]
    .iter()
    .find_map(|m| entries.iter().find(|(_, em)| em == m).cloned())
    .ok_or_else(|| crate::shaders::shader_error("no compute, vertex, pixel, amplification or mesh entry point in the SPIR-V", Vec::new()))?;
    if model != spirv::ExecutionModel::GLCompute {
        return graphics_msl(compiler, found, &heap, has_push, ray_query, &name, model, &helpers);
    }
    let bindless = use_resource_heap(&mut compiler, &heap, model)?;
    let (mut buffer, mut texture, mut sampler) = (0u32, 0u32, 0u32);
    let mut targets = Vec::new();
    // Per class (the sort keeps CBV < SRV < UAV < sampler), buffers and textures counted apart.
    // Heap shaders run in bindless pipelines, whose slots are not sequential: they take the
    // fixed slots of graphics shaders, which the backend binds the same way.
    if bindless
        && found.iter().any(|(b, _)| *b == crate::shaders::RT_DISPATCH_BINDING)
        && found.iter().any(|(b, _)| *b == crate::backend::MSL_HEAP_RT_DISPATCH)
    {
        return Err(crate::shaders::shader_error(
            format!("ray tracers reading ResourceDescriptorHeap on Metal take CBVs b0 to b{} (b{} holds the dispatch size)", crate::backend::MSL_HEAP_RT_DISPATCH - 1, crate::backend::MSL_HEAP_RT_DISPATCH),
            Vec::new(),
        ));
    }
    for (binding, kind) in found {
        if bindless {
            targets.push((binding, fixed_target(binding, kind, "compute shaders reading ResourceDescriptorHeap")?));
            continue;
        }
        let target = match kind {
            Kind::Buffer => {
                buffer += 1;
                BindTarget { buffer: buffer - 1, texture: 0, sampler: 0, count: None }
            }
            Kind::Texture => {
                texture += 1;
                BindTarget { buffer: 0, texture: texture - 1, sampler: 0, count: None }
            }
            Kind::Sampler => {
                sampler += 1;
                BindTarget { buffer: 0, texture: 0, sampler: sampler - 1, count: None }
            }
        };
        targets.push((binding, target));
    }
    for (binding, target) in &targets {
        compiler
            .add_resource_binding(spirv::ExecutionModel::GLCompute, ResourceBinding::Qualified { set: 0, binding: *binding }, target)
            .map_err(err)?;
    }
    if has_push {
        // Heap shaders run in bindless pipelines, where the classic slots are not sequential:
        // their push constants take a fixed buffer index.
        let buffer = if bindless { crate::backend::MSL_HEAP_PUSH_CONSTANTS } else { buffer };
        let target = BindTarget { buffer, texture: 0, sampler: 0, count: None };
        compiler.add_resource_binding(spirv::ExecutionModel::GLCompute, ResourceBinding::PushConstantBuffer, &target).map_err(err)?;
    }
    let workgroup = match compiler.execution_mode_arguments(spirv::ExecutionMode::LocalSize).map_err(err)? {
        Some(ExecutionModeArguments::LocalSize { x, y, z }) => [x, y, z],
        _ => [1, 1, 1],
    };
    let mut options = Msl::options();
    // intersection_query (inline ray tracing) needs MSL 2.4.
    options.version = if ray_query { MslVersion::new(2, 4, 0) } else { MslVersion::new(2, 3, 0) };
    // Typed buffers (Buffer<T>/RWBuffer<T>) as real Metal texture buffers.
    options.texture_buffer_native = true;
    options.buffer_size_buffer_index = crate::backend::MSL_BUFFER_SIZES;
    if bindless {
        heap_options(&mut options);
    }
    if !helpers.is_empty() {
        // 64-bit atomic min and max need MSL 3.1.
        options.version = MslVersion::new(3, 1, 0);
    }
    let msl = compiler.compile(&options).map_err(compile_err)?;
    // Classic shaders number their buffers (and the push constants after them) from 0: the
    // size table must come after them.
    if !bindless && msl.buffer_requirements().needs_buffer_size_buffer && buffer + has_push as u32 > crate::backend::MSL_BUFFER_SIZES {
        return Err(crate::shaders::shader_error(
            format!("GetDimensions of a buffer on Metal needs fewer than {} buffers (push constants included); this shader has {}", crate::backend::MSL_BUFFER_SIZES, buffer + has_push as u32),
            Vec::new(),
        ));
    }
    if !bindless && buffer + has_push as u32 > crate::backend::MSL_MAX_BUFFERS {
        return Err(crate::shaders::shader_error(
            format!("a compute shader on Metal takes at most {} buffers (push constants and acceleration structures included); this shader has {}", crate::backend::MSL_MAX_BUFFERS, buffer + has_push as u32),
            Vec::new(),
        ));
    }
    // The MSL name of the entry point is only known once compiled ("main" becomes "main0").
    let entry = msl
        .cleansed_entry_point_name(name.as_str(), spirv::ExecutionModel::GLCompute)
        .map_err(err)?
        .map(|s| s.to_string())
        .unwrap_or(name);
    let mut msl = crate::shaders::msl_int64::patch_msl(msl.as_ref(), &helpers)?;
    if bindless {
        msl = heap_accel_views(&msl);
    }
    Ok((msl, entry, workgroup))
}

/// Vertex/pixel (and object/mesh) shaders: fixed slots per class (`backend::msl_graphics`), so the
/// stages of a Rasterizer agree. Object and mesh shaders need MSL 3 and report their threadgroup
/// size (Metal takes it at draw time).
#[allow(clippy::too_many_arguments)]
fn graphics_msl(
    mut compiler: Compiler<Msl>,
    found: Vec<(u32, Kind)>,
    heap: &[spirv_cross2::handle::Handle<spirv_cross2::handle::VariableId>],
    has_push: bool,
    ray_query: bool,
    name: &str,
    model: spirv::ExecutionModel,
    helpers: &[crate::shaders::msl_int64::Helper],
) -> Result<(String, String, [u32; 3])> {
    use crate::backend::msl_graphics as slots;
    for (binding, kind) in found {
        let target = fixed_target(binding, kind, "graphics shaders")?;
        compiler.add_resource_binding(model, ResourceBinding::Qualified { set: 0, binding }, &target).map_err(err)?;
    }
    if has_push {
        let target = BindTarget { buffer: slots::PUSH_CONSTANTS, texture: 0, sampler: 0, count: None };
        compiler.add_resource_binding(model, ResourceBinding::PushConstantBuffer, &target).map_err(err)?;
    }
    let bindless = use_resource_heap(&mut compiler, heap, model)?;
    let mesh = matches!(model, spirv::ExecutionModel::TaskEXT | spirv::ExecutionModel::MeshEXT);
    let workgroup = if mesh {
        match compiler.execution_mode_arguments(spirv::ExecutionMode::LocalSize).map_err(err)? {
            Some(ExecutionModeArguments::LocalSize { x, y, z }) => [x, y, z],
            _ => [1, 1, 1],
        }
    } else {
        [0; 3]
    };
    let mut options = Msl::options();
    options.version = if mesh {
        MslVersion::new(3, 0, 0)
    } else if ray_query {
        MslVersion::new(2, 4, 0)
    } else {
        MslVersion::new(2, 3, 0)
    };
    options.texture_buffer_native = true;
    options.buffer_size_buffer_index = crate::backend::MSL_BUFFER_SIZES;
    if bindless {
        heap_options(&mut options);
    }
    if !helpers.is_empty() {
        // 64-bit atomic min and max need MSL 3.1.
        options.version = MslVersion::new(3, 1, 0);
    }
    let msl = compiler.compile(&options).map_err(compile_err)?;
    let entry = msl.cleansed_entry_point_name(name, model).map_err(err)?.map(|s| s.to_string()).unwrap_or_else(|| name.to_string());
    let mut msl = crate::shaders::msl_int64::patch_msl(msl.as_ref(), helpers)?;
    if bindless {
        msl = heap_accel_views(&msl);
    }
    // Multiview is vertex amplification on Metal (not with mesh shaders: theirs stays zero).
    if !mesh {
        msl = crate::shaders::msl_view_index::patch(&msl, &entry)?;
    }
    Ok((msl, entry, workgroup))
}

/// The fixed Metal slot of SPIR-V `binding` (`backend::msl_graphics`), for graphics shaders and
/// compute shaders reading the resource heap. `what` names them in errors.
fn fixed_target(binding: u32, kind: Kind, what: &str) -> Result<BindTarget> {
    use crate::backend::msl_graphics as slots;
    if binding == crate::shaders::RT_DISPATCH_BINDING && matches!(kind, Kind::Buffer) {
        return Ok(BindTarget { buffer: crate::backend::MSL_HEAP_RT_DISPATCH, texture: 0, sampler: 0, count: None });
    }
    let (class, slot) = match binding {
        b if b >= 3072 => (3, b - 3072),
        b if b >= 2048 => (2, b - 2048),
        b if b >= 1024 => (1, b - 1024),
        b => (0, b),
    };
    let too_many = |of: &str, max: u32| crate::shaders::shader_error(format!("{what} on Metal take at most {max} {of} (register {slot} used)"), Vec::new());
    Ok(match kind {
        Kind::Sampler => {
            if slot >= slots::SAMPLER_COUNT {
                return Err(too_many("samplers", slots::SAMPLER_COUNT));
            }
            BindTarget { buffer: 0, texture: 0, sampler: slot, count: None }
        }
        Kind::Buffer if class < 3 => {
            if slot >= slots::BUFFER_COUNT[class] {
                return Err(too_many("buffers of this class", slots::BUFFER_COUNT[class]));
            }
            BindTarget { buffer: slots::BUFFER_BASE[class] + slot, texture: 0, sampler: 0, count: None }
        }
        Kind::Texture if (1..3).contains(&class) => {
            if slot >= slots::TEXTURE_COUNT[class] {
                return Err(too_many("textures of this class", slots::TEXTURE_COUNT[class]));
            }
            BindTarget { buffer: 0, texture: slots::TEXTURE_BASE[class] + slot, sampler: 0, count: None }
        }
        _ => return Err(crate::shaders::shader_error(format!("unexpected resource at binding {binding}"), Vec::new())),
    })
}

/// SM 6.6 `ResourceDescriptorHeap`: DXC declares one runtime array per resource type, all at
/// binding `SPIRV_RESOURCE_HEAP_BINDING`. They move to descriptor set 1, which becomes a tier 2
/// argument buffer at `[[buffer(MSL_RESOURCE_HEAP_BUFFER)]]`; set 0 stays discrete (the classic
/// layout above). SPIRV-Cross lays a runtime descriptor array out as 8 byte entries (a texture's
/// `gpuResourceID`, a buffer's `gpuAddress`), so the aliasing arrays share one table.
fn use_resource_heap(
    compiler: &mut Compiler<Msl>,
    heap: &[spirv_cross2::handle::Handle<spirv_cross2::handle::VariableId>],
    model: spirv::ExecutionModel,
) -> Result<bool> {
    if heap.is_empty() {
        return Ok(false);
    }
    for id in heap {
        compiler.set_decoration(*id, spirv::Decoration::DescriptorSet, Some(DecorationValue::Literal(1))).map_err(err)?;
    }
    compiler.add_discrete_descriptor_set(0).map_err(err)?;
    // Runtime arrays live in device memory (the table can be large).
    compiler.set_argument_buffer_device_address_space(1, true).map_err(err)?;
    let target = BindTarget { buffer: crate::backend::MSL_RESOURCE_HEAP_BUFFER, texture: 0, sampler: 0, count: None };
    compiler.add_resource_binding(model, ResourceBinding::ArgumentBuffer(1), &target).map_err(err)?;
    Ok(true)
}

fn heap_options(options: &mut spirv_cross2::compile::msl::CompilerOptions) {
    options.argument_buffers = true;
    options.argument_buffers_tier = spirv_cross2::compile::msl::ArgumentBuffersTier::Tier2;
    // Aliasing descriptor arrays of different types (a buffer and a texture from the same heap)
    // needs MSL 3.
    options.version = MslVersion::new(3, 0, 0);
}

/// SPIRV-Cross views the resource heap's acceleration structures as
/// `reinterpret_cast<const device spvUnsafeArray<T, N>>(&table)`, a cast Metal refuses; every
/// other view of the heap is `reinterpret_cast<const device spvDescriptor<T>*>(&table)`, which
/// `spvDescriptorArray<T>` takes as well (8 byte entries: an acceleration structure's is its
/// `gpuResourceID`).
fn heap_accel_views(msl: &str) -> String {
    const HEAD: &str = "reinterpret_cast<const device spvUnsafeArray<";
    const TAIL: &str = ">>(&";
    let mut out = String::with_capacity(msl.len());
    let mut rest = msl;
    while let Some(pos) = rest.find(HEAD) {
        let after = &rest[pos + HEAD.len()..];
        let Some(end) = after.find(TAIL) else { break };
        // `T, N`: the element type ends at the last ", ".
        let Some(comma) = after[..end].rfind(", ") else { break };
        out.push_str(&rest[..pos]);
        out.push_str("reinterpret_cast<const device spvDescriptor<");
        out.push_str(&after[..comma]);
        out.push_str(">*>(&");
        rest = &after[end + TAIL.len()..];
    }
    out.push_str(rest);
    out
}

/// GLSL source (SPIRV-Cross defaults, as the legacy `dxc.compile(..., SHADER_BINARY_TYPE_GLSL)`).
/// Answered from the shader cache (`shaders::cache`) when it has this conversion.
pub fn to_glsl(spirv: &[u8]) -> Result<String> {
    let key = cache::key("spirv-cross glsl", |k| {
        k.bytes(spirv);
    });
    if let Some(hit) = cache::fetch(&key, |payload| String::from_utf8(payload.to_vec()).ok()) {
        return Ok(hit);
    }
    let words = words(spirv)?;
    let compiler = Compiler::<Glsl>::new(Module::from_words(&words)).map_err(err)?;
    let options = Glsl::options();
    let glsl = compiler.compile(&options).map_err(err)?.to_string();
    cache::store(&key, glsl.as_bytes());
    Ok(glsl)
}

#[cfg(test)]
mod tests {
    #[test]
    fn heap_accel_views_cast_to_descriptors() {
        let line = "spvDescriptorArray<raytracing::acceleration_structure<raytracing::instancing>> H {reinterpret_cast<const device spvUnsafeArray<raytracing::acceleration_structure<raytracing::instancing>, 1>>(&spvDescriptorSet1.H_1)};";
        let want = "spvDescriptorArray<raytracing::acceleration_structure<raytracing::instancing>> H {reinterpret_cast<const device spvDescriptor<raytracing::acceleration_structure<raytracing::instancing>>*>(&spvDescriptorSet1.H_1)};";
        assert_eq!(super::heap_accel_views(line), want);
        let other = "spvDescriptorArray<texture2d<float>> H_2 {reinterpret_cast<const device spvDescriptor<texture2d<float>>*>(&spvDescriptorSet1.H_1)};";
        assert_eq!(super::heap_accel_views(other), other);
    }
}
