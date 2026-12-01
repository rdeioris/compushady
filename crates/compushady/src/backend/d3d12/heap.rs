//! Application descriptor heaps (`compushady::DescriptorHeap`): a shader-visible CBV/SRV/UAV heap
//! and a shader-visible sampler heap, set on every command list of the pipelines created with
//! them; root signatures use CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED and SAMPLER_HEAP_DIRECTLY_INDEXED,
//! so shaders index them with `ResourceDescriptorHeap[i]` / `SamplerDescriptorHeap[i]`.

use std::any::Any;
use std::sync::Arc;

use windows::Win32::Graphics::Direct3D12::*;

use super::compute::{D3d12Sampler, create_accel_view, create_view};
use super::raytracing::D3d12AccelerationStructure;
use super::resource::D3d12Resource;
use super::{Logical, hr, set_name};
use crate::backend::{DescriptorHeapImpl, ResourceImpl, SamplerImpl};
use crate::types::BindingClass;
use crate::{Error, Result};

/// D3D12 limit of shader-visible sampler descriptors.
pub const MAX_SAMPLERS: u32 = 2048;

pub struct D3d12DescriptorHeap {
    logical: Arc<Logical>,
    pub(crate) resources: ID3D12DescriptorHeap,
    pub(crate) samplers: ID3D12DescriptorHeap,
    resource_count: u32,
    sampler_count: u32,
}

unsafe impl Send for D3d12DescriptorHeap {}
unsafe impl Sync for D3d12DescriptorHeap {}

impl D3d12DescriptorHeap {
    pub fn new(logical: Arc<Logical>, resources: u32, samplers: u32) -> Result<Self> {
        if !logical.bindless {
            return Err(Error::Unsupported("descriptor heaps (Shader Model 6.6 and resource binding tier 3) on this device".into()));
        }
        if samplers > MAX_SAMPLERS {
            return Err(Error::Value(format!("at most {MAX_SAMPLERS} samplers in a D3D12 descriptor heap ({samplers} asked)")));
        }
        let create = |kind, count: u32, what: &str| -> Result<ID3D12DescriptorHeap> {
            unsafe {
                logical.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: count.max(1),
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
            }
            .map_err(hr(what))
        };
        let resources_heap = create(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, resources, "Unable to create the resource descriptor heap")?;
        // A sampler heap always exists (pipelines set both heaps).
        let samplers_heap = create(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, samplers, "Unable to create the sampler descriptor heap")?;
        Ok(Self { logical, resources: resources_heap, samplers: samplers_heap, resource_count: resources, sampler_count: samplers })
    }
}

impl DescriptorHeapImpl for D3d12DescriptorHeap {
    fn as_any(&self) -> &dyn Any {
        self
    }
    fn set_label(&self, label: &str) {
        set_name(&self.resources, label);
        set_name(&self.samplers, label);
    }

    fn write(&self, index: u32, class: BindingClass, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        if index >= self.resource_count {
            return Err(Error::Value(format!("resource index {index} out of the heap ({} descriptors)", self.resource_count)));
        }
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.resources.GetCPUDescriptorHandleForHeapStart() }.ptr + (index * self.logical.cbv_srv_uav_increment) as usize,
        };
        if let Some(accel) = resource.as_any().downcast_ref::<D3d12AccelerationStructure>() {
            if class != BindingClass::Srv {
                return Err(Error::Value("acceleration structures can only be added as SRVs".into()));
            }
            create_accel_view(&self.logical, accel, handle);
            return Ok(());
        }
        let r = resource.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Resource object".into()))?;
        if r.explicit_states && class != BindingClass::Cbv {
            // They need state transitions around every use, which heap pipelines cannot know.
            return Err(Error::Unsupported("sparse, depth and planar (NV12) textures in a DescriptorHeap".into()));
        }
        if !Arc::ptr_eq(&r.logical, &self.logical) {
            return Err(Error::Value("the resource belongs to another device".into()));
        }
        create_view(&self.logical, class, r, None, handle)
    }

    fn write_sampler(&self, index: u32, sampler: &Arc<dyn SamplerImpl>) -> Result<()> {
        if index >= self.sampler_count {
            return Err(Error::Value(format!("sampler index {index} out of the heap ({} descriptors)", self.sampler_count)));
        }
        let s = sampler.as_any().downcast_ref::<D3d12Sampler>().ok_or_else(|| Error::Value("Expected a d3d12 Sampler object".into()))?;
        let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: unsafe { self.samplers.GetCPUDescriptorHandleForHeapStart() }.ptr + (index * self.logical.sampler_increment) as usize,
        };
        unsafe { self.logical.device.CreateSampler(&s.desc, handle) };
        Ok(())
    }
}
