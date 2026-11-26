use std::any::Any;
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::{Arc, Mutex};

use ash::vk;

use super::resource::{Kind, VulkanResource};
use super::{Logical, VulkanFence, vkerr};
use crate::backend::{ComputeDescImpl, ComputeImpl, FenceImpl, ResourceImpl, SamplerImpl};
use crate::types::*;
use crate::types::SPIRV_RESOURCE_HEAP_BINDING;
use crate::{Error, Result};

pub struct VulkanSampler {
    logical: Arc<Logical>,
    sampler: vk::Sampler,
}

fn address(m: AddressMode) -> vk::SamplerAddressMode {
    match m {
        AddressMode::Wrap => vk::SamplerAddressMode::REPEAT,
        AddressMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        AddressMode::Clamp => vk::SamplerAddressMode::CLAMP_TO_EDGE,
    }
}

fn filter(f: Filter) -> vk::Filter {
    match f {
        Filter::Point => vk::Filter::NEAREST,
        Filter::Linear => vk::Filter::LINEAR,
    }
}

impl VulkanSampler {
    pub fn new(logical: Arc<Logical>, desc: &SamplerDesc) -> Result<Self> {
        let info = vk::SamplerCreateInfo::default()
            .address_mode_u(address(desc.address_mode_u))
            .address_mode_v(address(desc.address_mode_v))
            .address_mode_w(address(desc.address_mode_w))
            .min_filter(filter(desc.filter_min))
            .mag_filter(filter(desc.filter_mag))
            .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
            .max_lod(vk::LOD_CLAMP_NONE);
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
}

/// Name of the first GLCompute `OpEntryPoint` of a SPIR-V module.
pub fn spirv_entry_point(words: &[u32]) -> Option<String> {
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
        if opcode == 15 && offset + size <= words.len() && words[offset + 1] == 5 && size > 3 {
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
/// `None` when nothing changes (format already right, not a storage image, shared type).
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
    // The image type must not be shared with another variable bound elsewhere.
    let users = instructions().filter(|&(at, op, len)| op == 32 && len >= 4 && words[at + 3] == image_type).count();
    if users != 1 {
        return None;
    }
    // OpTypeImage (25): result, sampled type, dim, depth, arrayed, ms, sampled (2 = storage), format
    let (image_at, _, _) = instructions().find(|&(at, op, len)| op == 25 && len >= 9 && words[at + 1] == image_type && words[at + 7] == 2)?;
    if words[image_at + 8] == wanted {
        return None;
    }
    let mut out = words.to_vec();
    out[image_at + 8] = wanted;
    if wanted == 0 {
        // OpCapability (17) StorageImageReadWithoutFormat (55) / WriteWithoutFormat (56)
        let has = |cap: u32| instructions().any(|(at, op, len)| op == 17 && len == 2 && words[at + 1] == cap);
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

fn as_vk(r: &Arc<dyn ResourceImpl>) -> Result<&VulkanResource> {
    r.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))
}

fn descriptor_type(r: &VulkanResource, class: BindingClass) -> vk::DescriptorType {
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

pub struct VulkanCompute {
    logical: Arc<Logical>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    push_size: u32,
    bindless: u32,
    /// Descriptor type per binding (non-bindless pipelines must keep types stable).
    types: Mutex<HashMap<u32, vk::DescriptorType>>,
}

/// Types a bindless SRV/UAV slot can hold. One union list is used for every slot: drivers and
/// validation layers disagree on whether the lists are indexed by `pBindings` position or by
/// binding number (the legacy backend padded them for the latter), the union satisfies both.
const MUTABLE_TYPES: [vk::DescriptorType; 6] = [
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::STORAGE_IMAGE,
];

impl VulkanCompute {
    pub fn new(logical: Arc<Logical>, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Self> {
        if shader.binary_type != ShaderBinaryType::Spirv {
            return Err(Error::Value(format!("the vulkan backend expects SPIR-V shaders, got {:?}", shader.binary_type)));
        }
        if desc.bindless > 0 && !logical.bindless {
            return Err(Error::Value("Bindless Compute pipeline is not supported".into()));
        }
        if shader.code.len() % 4 != 0 {
            return Err(Error::Value("Invalid SPIR-V Shader (size not a multiple of 4)".into()));
        }
        let mut words: Vec<u32> = shader.code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let entry = match &shader.entry_point {
            Some(e) => e.clone(),
            None => spirv_entry_point(&words).ok_or_else(|| Error::Value("Invalid SPIR-V Shader, expected a GLCompute OpEntryPoint".into()))?,
        };

        let cbv: Vec<&VulkanResource> = desc.cbv.iter().map(as_vk).collect::<Result<_>>()?;
        let srv: Vec<&VulkanResource> = desc.srv.iter().map(as_vk).collect::<Result<_>>()?;
        let uav: Vec<&VulkanResource> = desc.uav.iter().map(as_vk).collect::<Result<_>>()?;
        let samplers: Vec<&VulkanSampler> = desc
            .samplers
            .iter()
            .map(|s| s.as_any().downcast_ref::<VulkanSampler>().ok_or_else(|| Error::Value("Expected a vulkan Sampler object".into())))
            .collect::<Result<_>>()?;

        let stage = vk::ShaderStageFlags::COMPUTE;
        let mut bindings = Vec::new();
        let mut flags = Vec::new();
        let mut mutable_lists = Vec::new();
        let mut types = HashMap::new();

        if desc.bindless == 0 {
            for (class, list) in [(BindingClass::Cbv, &cbv), (BindingClass::Srv, &srv), (BindingClass::Uav, &uav)] {
                for (i, r) in list.iter().enumerate() {
                    let binding = class.spirv_base() + i as u32;
                    let t = descriptor_type(r, class);
                    types.insert(binding, t);
                    bindings.push(vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_count(1).descriptor_type(t).stage_flags(stage));
                }
            }
        } else {
            let partially = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
            for class in [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav] {
                for i in 0..desc.bindless {
                    let t = if class == BindingClass::Cbv { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::MUTABLE_EXT };
                    bindings.push(vk::DescriptorSetLayoutBinding::default().binding(class.spirv_base() + i).descriptor_count(1).descriptor_type(t).stage_flags(stage));
                    flags.push(partially);
                }
            }
            // SM 6.6 ResourceDescriptorHeap: one mutable array mirroring every slot.
            bindings.push(
                vk::DescriptorSetLayoutBinding::default()
                    .binding(SPIRV_RESOURCE_HEAP_BINDING)
                    .descriptor_count(desc.bindless * 3)
                    .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                    .stage_flags(stage),
            );
            flags.push(partially);
        }
        for (i, _) in samplers.iter().enumerate() {
            let binding = BindingClass::Sampler.spirv_base() + i as u32;
            bindings.push(vk::DescriptorSetLayoutBinding::default().binding(binding).descriptor_count(1).descriptor_type(vk::DescriptorType::SAMPLER).stage_flags(stage));
            if desc.bindless > 0 {
                flags.push(vk::DescriptorBindingFlags::empty());
            }
        }
        if desc.bindless > 0 {
            let highest = bindings.iter().map(|b| b.binding).max().unwrap_or(0) as usize;
            mutable_lists = vec![vk::MutableDescriptorTypeListEXT::default().descriptor_types(&MUTABLE_TYPES); highest.max(bindings.len()) + 1];
            // Non-mutable bindings need an empty list at their pBindings position, as long as
            // that position is not also the number of a mutable binding (bindless < 341).
            let mutable_numbers: std::collections::HashSet<u32> =
                bindings.iter().filter(|b| b.descriptor_type == vk::DescriptorType::MUTABLE_EXT).map(|b| b.binding).collect();
            for (k, b) in bindings.iter().enumerate() {
                if b.descriptor_type != vk::DescriptorType::MUTABLE_EXT && !mutable_numbers.contains(&(k as u32)) {
                    mutable_lists[k] = vk::MutableDescriptorTypeListEXT::default();
                }
            }
        }

        // Storage images take the format of the texture bound to them, whatever the compiler
        // inferred (old DXC: Rgba32f for RWTexture2D<float4>); drivers do not convert.
        if desc.bindless == 0 {
            for (i, r) in uav.iter().enumerate() {
                if let Kind::Image { format, .. } = r.kind {
                    if let Some(patched) = patch_storage_format(&words, BindingClass::Uav.spirv_base() + i as u32, format, logical.features.shader_storage_image_read_without_format != 0) {
                        words = patched;
                    }
                }
            }
        }

        // BGRA8 storage images need NonReadable when the device cannot read unknown formats.
        if logical.features.shader_storage_image_read_without_format == 0 {
            for (i, r) in uav.iter().enumerate() {
                if let Kind::Image { format, .. } = r.kind {
                    if format == vk::Format::B8G8R8A8_UNORM || format == vk::Format::B8G8R8A8_SRGB {
                        if let Some(patched) = patch_non_readable(&words, BindingClass::Uav.spirv_base() + i as u32) {
                            words = patched;
                        }
                    }
                }
            }
        }

        let d = &logical.device;
        let module = unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(|e| Error::Value(format!("Unable to create Shader Module: {e}")))?;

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
        let pool_lists = vec![vk::MutableDescriptorTypeListEXT::default().descriptor_types(&MUTABLE_TYPES); pool_sizes.len()];
        let mut pool_mutable = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&pool_lists);
        let mut pool_info = vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&pool_sizes);
        if desc.bindless > 0 {
            pool_info = pool_info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND).push_next(&mut pool_mutable);
        }
        let pool = unsafe { d.create_descriptor_pool(&pool_info, None) }.map_err(vkerr)?;
        let set_layouts = [set_layout];
        let set = unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&set_layouts)) }
            .map_err(vkerr)?[0];

        let ranges = [vk::PushConstantRange { stage_flags: stage, offset: 0, size: desc.push_size }];
        let mut pl_info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts);
        if desc.push_size > 0 {
            pl_info = pl_info.push_constant_ranges(&ranges);
        }
        let layout = unsafe { d.create_pipeline_layout(&pl_info, None) }.map_err(vkerr)?;
        let entry_c = CString::new(entry).map_err(|_| Error::Value("invalid entry point".into()))?;
        let stage_info = vk::PipelineShaderStageCreateInfo::default().stage(stage).module(module).name(&entry_c);
        let pipeline = unsafe { d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage_info).layout(layout)], None) }
            .map_err(|(_, e)| Error::Value(format!("Unable to create Compute Pipeline: {e}")))?[0];

        let compute = Self {
            logical: logical.clone(),
            module,
            set_layout,
            pool,
            set,
            layout,
            pipeline,
            push_size: desc.push_size,
            bindless: desc.bindless,
            types: Mutex::new(types),
        };
        for (class, list) in [(BindingClass::Cbv, &cbv), (BindingClass::Srv, &srv), (BindingClass::Uav, &uav)] {
            for (i, r) in list.iter().enumerate() {
                compute.write_descriptor(class, i as u32, r)?;
            }
        }
        for (i, s) in samplers.iter().enumerate() {
            let info = [vk::DescriptorImageInfo::default().sampler(s.sampler)];
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(BindingClass::Sampler.spirv_base() + i as u32)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .image_info(&info);
            unsafe { d.update_descriptor_sets(&[write], &[]) };
        }
        Ok(compute)
    }

    fn write_descriptor(&self, class: BindingClass, index: u32, r: &VulkanResource) -> Result<()> {
        let binding = class.spirv_base() + index;
        let t = descriptor_type(r, class);
        if self.bindless == 0 {
            match self.types.lock().unwrap().get(&binding) {
                Some(expected) if *expected == t => {}
                Some(_) => return Err(Error::Value(format!("incompatible resource for binding {binding}"))),
                None => return Err(Error::Value(format!("invalid binding index {index}"))),
            }
        } else if index >= self.bindless {
            return Err(Error::Value(format!("invalid bindless index {index} (max {})", self.bindless)));
        }
        let mut write = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(binding).descriptor_type(t);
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
                buffer_info = [vk::DescriptorBufferInfo { buffer: *buffer, offset: 0, range: r.info().size }];
                write = write.buffer_info(&buffer_info);
            }
            Kind::Image { view, .. } => {
                image_info = [vk::DescriptorImageInfo::default().image_view(*view).image_layout(vk::ImageLayout::GENERAL)];
                write = write.image_info(&image_info);
            }
        }
        unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
        if self.bindless > 0 {
            let slot = match class {
                BindingClass::Cbv => 0,
                BindingClass::Srv => 1,
                BindingClass::Uav => 2,
                BindingClass::Sampler => return Ok(()),
            };
            let heap = write.dst_binding(SPIRV_RESOURCE_HEAP_BINDING).dst_array_element(slot * self.bindless + index);
            unsafe { self.logical.device.update_descriptor_sets(&[heap], &[]) };
        }
        Ok(())
    }

    /// Record and submit; returns the timeline value of the work (see `Logical::submit_async`).
    fn record(&self, push: &[u8], f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<u64> {
        self.logical.submit_async(|d, cmd| unsafe {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            if !push.is_empty() && self.push_size > 0 {
                d.cmd_push_constants(cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, push);
            }
            f(d, cmd);
        })
    }
}

impl Drop for VulkanCompute {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            self.logical.wait_idle();
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_shader_module(self.module, None);
        }
    }
}

impl ComputeImpl for VulkanCompute {
    fn dispatch(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.dispatch_submit(x, y, z, push)?.wait()
    }

    fn dispatch_indirect(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<()> {
        self.dispatch_indirect_submit(args, offset, push)?.wait()
    }

    fn dispatch_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        let value = self.record(push, |d, cmd| unsafe { d.cmd_dispatch(cmd, x, y, z) })?;
        Ok(Arc::new(VulkanFence { logical: self.logical.clone(), value }))
    }

    fn dispatch_indirect_submit(&self, args: &dyn ResourceImpl, offset: u64, push: &[u8]) -> Result<Arc<dyn FenceImpl>> {
        let r = args.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))?;
        let buffer = r.buffer().ok_or_else(|| Error::Value("indirect arguments must be a Buffer".into()))?;
        let value = self.record(push, |d, cmd| unsafe { d.cmd_dispatch_indirect(cmd, buffer, offset) })?;
        Ok(Arc::new(VulkanFence { logical: self.logical.clone(), value }))
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let r = as_vk(resource)?;
        // Wait for in-flight work using the set before updating it.
        self.logical.wait_idle();
        self.write_descriptor(class, index, r)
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
        assert_eq!(spirv_entry_point(&words).as_deref(), Some("main"));
    }
}
