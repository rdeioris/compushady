//! SM 6.6 `ResourceDescriptorHeap` on Metal.
//!
//! `shaders::spirv_cross_compile` turns DXC's heap arrays into one tier 2 argument buffer at
//! `[[buffer(MSL_RESOURCE_HEAP_BUFFER)]]` whose entries are 8 bytes: a texture's `gpuResourceID`
//! or a buffer's `gpuAddress`. In a bindless pipeline with `n` slots per class, CBV `i` is entry
//! `i`, SRV `i` entry `n + i` and UAV `i` entry `2n + i` (as the D3D12 heap). A fresh table is
//! built for every submission (bindings may change while earlier work is still running), and the
//! resources it points to are made resident with `useResource` and kept alive until the command
//! buffer completes (`useResource` does not retain them).

use std::ptr::NonNull;
use std::sync::Arc;

use block2::RcBlock;
use objc2::Message;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::*;

use super::Gpu;
use super::resource::MetalResource;
use crate::backend::ResourceImpl;
use crate::{Error, Result};

/// Whether generated MSL reads the resource heap (`spirv_cross_compile` names it set 1).
pub(crate) fn uses_heap(msl: &str) -> bool {
    msl.contains("spvDescriptorSet1")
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
}

impl HeapTable {
    pub fn new(gpu: &Gpu, slots: u32, resources: &[Vec<Option<Arc<dyn ResourceImpl>>>; 3]) -> Result<Self> {
        let n = slots as usize;
        let mut table = vec![0u64; 3 * n];
        let mut used: Vec<Retained<ProtocolObject<dyn MTLResource>>> = Vec::new();
        for (class, list) in resources.iter().enumerate() {
            for (i, slot) in list.iter().enumerate().take(n) {
                let Some(m) = slot.as_ref().and_then(|r| r.as_any().downcast_ref::<MetalResource>()) else { continue };
                let entry = &mut table[class * n + i];
                if let Some(t) = &m.texture {
                    // MTLResourceID is a single u64.
                    *entry = unsafe { std::mem::transmute::<MTLResourceID, u64>(t.gpuResourceID()) };
                    let r: &ProtocolObject<dyn MTLResource> = ProtocolObject::from_ref(&**t);
                    used.push(r.retain());
                } else if let Some(b) = &m.buffer {
                    *entry = b.gpuAddress();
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
        Ok(Self { buffer, used })
    }

    /// Keep the resources alive until `cb` completes.
    pub fn keep_alive(self, cb: &ProtocolObject<dyn MTLCommandBuffer>) {
        let keep = self.used;
        let block = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
            let _ = &keep;
        });
        unsafe { cb.addCompletedHandler(RcBlock::as_ptr(&block)) };
    }
}
