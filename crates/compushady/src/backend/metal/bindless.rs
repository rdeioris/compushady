//! SM 6.6 `ResourceDescriptorHeap` on Metal.
//!
//! `shaders::spirv_cross_compile` turns DXC's heap arrays into one tier 2 argument buffer at
//! `[[buffer(MSL_RESOURCE_HEAP_BUFFER)]]` whose entries are 8 bytes: a texture's `gpuResourceID`
//! or a buffer's `gpuAddress`. In a bindless pipeline with `n` slots per class, CBV `i` is entry
//! `i`, SRV `i` entry `n + i` and UAV `i` entry `2n + i` (as the D3D12 heap). A buffer view's
//! entry is its buffer's address plus the view offset (a typed view: its own texture buffer).
//! Dynamic constant buffers are read there at offset 0, as on D3D12 and Vulkan. A fresh table is
//! built for every recorded operation (from the bindings it recorded), and the resources it points
//! to are made resident with `useResource` and kept alive by the command list until its command
//! buffer completes (`useResource` does not retain them). An acceleration structure's entry is
//! its `gpuResourceID`; a TLAS's BLASes are only referenced from inside it, so they are made
//! resident too (`HeapTable::blases`, at encoding, where pending builds are known).

use std::ptr::NonNull;
use std::sync::Arc;

use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::Gpu;
use super::command_list::Residency;
use super::raytracing::MetalAccel;
use super::resource::MetalResource;
use crate::backend::ResourceImpl;
use crate::{Error, Result};

/// Whether generated MSL reads the resource heap (`spirv_cross_compile` names it set 1).
pub(crate) fn uses_heap(msl: &str) -> bool {
    msl.contains("spvDescriptorSet1")
}

/// Whether generated MSL reads buffer sizes (`GetDimensions` of a raw or structured buffer):
/// SPIRV-Cross's `spvBufferSizeConstants`, at `[[buffer(MSL_BUFFER_SIZES)]]`.
pub(crate) fn uses_buffer_sizes(msl: &str) -> bool {
    msl.contains("spvBufferSizeConstants")
}

/// The heap needs tier 2 argument buffers (Apple silicon, recent AMD/Intel Macs).
pub(crate) fn check_support(gpu: &Gpu) -> Result<()> {
    if gpu.device.argumentBuffersSupport() != MTLArgumentBuffersTier::Tier2 {
        return Err(Error::Unsupported("ResourceDescriptorHeap needs Metal tier 2 argument buffers".into()));
    }
    Ok(())
}

pub(crate) struct HeapTable {
    pub buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub used: Vec<Retained<ProtocolObject<dyn MTLResource>>>,
    /// The table's TLASes, whose BLASes `blases` makes resident.
    accels: Vec<Arc<dyn ResourceImpl>>,
}

impl HeapTable {
    pub fn new(gpu: &Gpu, slots: u32, resources: &[Vec<Option<Arc<dyn ResourceImpl>>>; 3]) -> Result<Self> {
        let n = slots as usize;
        let mut table = vec![0u64; 3 * n];
        let mut used: Vec<Retained<ProtocolObject<dyn MTLResource>>> = Vec::new();
        let mut accels = Vec::new();
        for (class, list) in resources.iter().enumerate() {
            for (i, slot) in list.iter().enumerate().take(n) {
                if let Some(a) = slot.as_ref().filter(|r| r.as_any().is::<MetalAccel>()) {
                    let accel = a.as_any().downcast_ref::<MetalAccel>().unwrap().accel();
                    // MTLResourceID is a single u64.
                    table[class * n + i] = unsafe { std::mem::transmute::<MTLResourceID, u64>(accel.gpuResourceID()) };
                    let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**accel);
                    used.push(r.retain());
                    accels.push(a.clone());
                    continue;
                }
                let Some(m) = slot.as_ref().and_then(|r| r.as_any().downcast_ref::<MetalResource>()) else { continue };
                let entry = &mut table[class * n + i];
                if let Some(t) = &m.texture {
                    // MTLResourceID is a single u64.
                    *entry = unsafe { std::mem::transmute::<MTLResourceID, u64>(t.gpuResourceID()) };
                    let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**t);
                    used.push(r.retain());
                } else if let Some(b) = &m.buffer {
                    // A buffer view's range starts at its offset.
                    *entry = b.gpuAddress() + m.buffer_offset();
                    let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**b);
                    used.push(r.retain());
                }
            }
        }
        let buffer = unsafe {
            gpu.device.newBufferWithBytes_length_options(
                NonNull::new(table.as_mut_ptr().cast()).unwrap(),
                (table.len() * 8).max(8),
                MTLResourceOptions::StorageModeShared,
            )
        }
        .ok_or_else(|| Error::Backend("unable to create the Metal resource heap table".into()))?;
        Ok(Self { buffer, used, accels })
    }

    /// The BLASes the table's TLASes reference (as of the builds recorded before), to make
    /// resident (read) beside `used`.
    pub fn blases(&self, residency: &Residency<'_>) -> Vec<Retained<ProtocolObject<dyn MTLResource>>> {
        let mut out = Vec::new();
        for a in &self.accels {
            for blas in a.as_any().downcast_ref::<MetalAccel>().unwrap().resident(residency) {
                let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&*blas);
                out.push(r.retain());
            }
        }
        out
    }
}
