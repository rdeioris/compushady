//! Application descriptor heaps (`compushady::DescriptorHeap`) on Vulkan: one descriptor set,
//! shared by every pipeline created with the heap (bound as set 0), holding
//! - binding 4096 (`SPIRV_RESOURCE_HEAP_BINDING`): a MUTABLE_EXT array, HLSL `ResourceDescriptorHeap`
//!   (DXC `-fvk-bind-resource-heap 4096 0`);
//! - binding 4097 (`SPIRV_SAMPLER_HEAP_BINDING`): a SAMPLER array, HLSL `SamplerDescriptorHeap`
//!   (DXC `-fvk-bind-sampler-heap 4097 0`).
//!
//! Both are partially bound and update-after-bind, so entries can change while other entries
//! are in use. The bindings are listed in binding-number order: RADV reads the per-binding
//! mutable type lists and flags in that order (whatever the spec says).

use std::any::Any;
use std::sync::Arc;

use ash::vk;

use super::compute::{VulkanSampler, descriptor_type};
use super::raytracing::VulkanAccelerationStructure;
use super::resource::{Kind, VulkanResource};
use super::{Logical, vkerr};
use crate::backend::{DescriptorHeapImpl, ResourceImpl, SamplerImpl};
use crate::types::{BindingClass, SPIRV_RESOURCE_HEAP_BINDING, SPIRV_SAMPLER_HEAP_BINDING};
use crate::{Error, Result};

pub struct VulkanDescriptorHeap {
    logical: Arc<Logical>,
    pub(crate) layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub(crate) set: vk::DescriptorSet,
    resources: u32,
    samplers: u32,
}

impl VulkanDescriptorHeap {
    pub fn new(logical: Arc<Logical>, resources: u32, samplers: u32) -> Result<Self> {
        if !logical.bindless {
            return Err(Error::Unsupported("descriptor heaps (VK_EXT_mutable_descriptor_type + descriptor indexing) on this device".into()));
        }
        let d = &logical.device;
        let flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        let sampler_slots = samplers.max(1);
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(SPIRV_RESOURCE_HEAP_BINDING)
                .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
                .descriptor_count(resources)
                .stage_flags(vk::ShaderStageFlags::ALL),
            vk::DescriptorSetLayoutBinding::default()
                .binding(SPIRV_SAMPLER_HEAP_BINDING)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(sampler_slots)
                .stage_flags(vk::ShaderStageFlags::ALL),
        ];
        let binding_flags = [flags, flags];
        // One list per binding, by pBindings position (the spec; RADV reads them in binding-number
        // order, the same here). Not more entries than bindings: validation layer 1.4.341 reads
        // past pBindings for the extra ones and crashes. (Layer 1.3.280 looks the lists up by
        // binding number when writing descriptors and reports a false VUID-...-dstSet-04611.)
        let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&logical.mutable_types), vk::MutableDescriptorTypeListEXT::default()];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .bindings(&bindings)
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .push_next(&mut flags_info)
            .push_next(&mut mutable_info);
        let layout = unsafe { d.create_descriptor_set_layout(&layout_info, None) }.map_err(vkerr)?;

        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::MUTABLE_EXT, descriptor_count: resources },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: sampler_slots },
        ];
        let pool_lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&logical.mutable_types), vk::MutableDescriptorTypeListEXT::default()];
        let mut pool_mutable = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&pool_lists);
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&pool_sizes)
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .push_next(&mut pool_mutable);
        let pool = match unsafe { d.create_descriptor_pool(&pool_info, None) } {
            Ok(p) => p,
            Err(e) => {
                unsafe { d.destroy_descriptor_set_layout(layout, None) };
                return Err(vkerr(e));
            }
        };
        let layouts = [layout];
        let set = match unsafe { d.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)) } {
            Ok(s) => s[0],
            Err(e) => {
                unsafe {
                    d.destroy_descriptor_pool(pool, None);
                    d.destroy_descriptor_set_layout(layout, None);
                }
                return Err(vkerr(e));
            }
        };
        Ok(Self { logical, layout, pool, set, resources, samplers })
    }
}

impl Drop for VulkanDescriptorHeap {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            // Work on any queue may still use it (spec 2026-12-02-async-queues §4.4).
            self.logical.wait_idle_all();
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.layout, None);
        }
    }
}

impl DescriptorHeapImpl for VulkanDescriptorHeap {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn set_label(&self, label: &str) {
        self.logical.name(self.pool, label);
        self.logical.name(self.set, label);
    }

    fn write(&self, index: u32, class: BindingClass, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if index >= self.resources {
            return Err(Error::Value(format!("resource index {index} out of the heap ({} descriptors)", self.resources)));
        }
        if let Some(a) = resource.as_any().downcast_ref::<VulkanAccelerationStructure>() {
            // Where the device's mutable descriptors take them (`Logical::mutable_types`; the
            // core checked `heap_acceleration_structures`).
            if class != BindingClass::Srv || !self.logical.mutable_types.contains(&vk::DescriptorType::ACCELERATION_STRUCTURE_KHR) {
                return Err(Error::Unsupported("acceleration structures in this Vulkan DescriptorHeap (not in the device's mutable descriptor types)".into()));
            }
            let handles = [a.handle];
            let mut accel = vk::WriteDescriptorSetAccelerationStructureKHR::default().acceleration_structures(&handles);
            let mut write = vk::WriteDescriptorSet::default()
                .dst_set(self.set)
                .dst_binding(SPIRV_RESOURCE_HEAP_BINDING)
                .dst_array_element(index)
                .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                .push_next(&mut accel);
            write.descriptor_count = 1;
            unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
            return Ok(());
        }
        let r = resource.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Resource object".into()))?;
        let t = descriptor_type(r, class);
        let mut write = vk::WriteDescriptorSet::default().dst_set(self.set).dst_binding(SPIRV_RESOURCE_HEAP_BINDING).dst_array_element(index).descriptor_type(t);
        let buffer_info;
        let image_info;
        let texel;
        match &r.kind {
            Kind::Buffer { view, .. } if *view != vk::BufferView::null() && t != vk::DescriptorType::UNIFORM_BUFFER => {
                texel = [*view];
                write = write.texel_buffer_view(&texel);
            }
            Kind::Buffer { buffer, .. } => {
                buffer_info = [vk::DescriptorBufferInfo { buffer: *buffer, offset: r.buffer_offset(), range: r.descriptor_range(t) }];
                write = write.buffer_info(&buffer_info);
            }
            Kind::Image { view, .. } => {
                image_info = [vk::DescriptorImageInfo::default().image_view(*view).image_layout(vk::ImageLayout::GENERAL)];
                write = write.image_info(&image_info);
            }
        }
        unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }

    fn write_sampler(&self, index: u32, sampler: &Arc<dyn SamplerImpl>) -> Result<()> {
        if index >= self.samplers {
            return Err(Error::Value(format!("sampler index {index} out of the heap ({} descriptors)", self.samplers)));
        }
        let s = sampler.as_any().downcast_ref::<VulkanSampler>().ok_or_else(|| Error::Value("Expected a vulkan Sampler object".into()))?;
        let info = [vk::DescriptorImageInfo::default().sampler(s.sampler)];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.set)
            .dst_binding(SPIRV_SAMPLER_HEAP_BINDING)
            .dst_array_element(index)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info);
        unsafe { self.logical.device.update_descriptor_sets(&[write], &[]) };
        Ok(())
    }
}
