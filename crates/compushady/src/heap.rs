//! Descriptor heaps: modern bindless.
//!
//! A [`DescriptorHeap`] belongs to the application, not to a pipeline. Resources are registered
//! once and get a stable index (`heap.add_srv(&texture)` returns `u32`); every pipeline created
//! with the heap sees every entry, and shaders read them by index (HLSL Shader Model 6.6):
//!
//! ```hlsl
//! Texture2D albedo = ResourceDescriptorHeap[push.albedo];
//! SamplerState linear = SamplerDescriptorHeap[push.linear];
//! RWStructuredBuffer<float4> out = ResourceDescriptorHeap[NonUniformResourceIndex(instance.output)];
//! ```
//!
//! Indices live wherever the application wants them: push constants, constant buffers, GPU-written
//! instance or material data. There is one index space for resources (a CBV, an SRV or a UAV can
//! be at any index; the shader decides how it reads it) and one for samplers.
//!
//! Updates are safe with respect to queued GPU work: [`remove`](DescriptorHeap::remove) keeps the
//! resource and its index reserved until the work submitted with the heap so far has completed,
//! and only then reuses the index. [`set_srv`](DescriptorHeap::set_srv) & co. overwrite an index in
//! place, waiting for that work first: to swap a resource without stalling, add the new one and
//! remove the old one.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::backend::{DescriptorHeapImpl, FenceImpl, QueueIndex, ResourceImpl, SamplerImpl};
use crate::stamps::QUEUES;
use crate::{BindingClass, Device, Error, Resource, Result, Sampler};

/// Sizes of a [`DescriptorHeap`].
#[derive(Debug, Clone, Copy)]
pub struct DescriptorHeapDesc {
    /// Resource descriptors (CBVs, SRVs, UAVs, acceleration structures).
    pub resources: u32,
    /// Sampler descriptors (D3D12 allows at most 2048).
    pub samplers: u32,
}

impl Default for DescriptorHeapDesc {
    fn default() -> Self {
        Self { resources: 65536, samplers: 256 }
    }
}

#[allow(dead_code)] // only held to keep the objects alive
enum Held {
    Resource(Arc<dyn ResourceImpl>),
    Sampler(Arc<dyn SamplerImpl>),
}

/// The last work submitted with a pipeline using a heap, per physical queue (each covers every
/// earlier submission on its queue).
type Last = [Option<Arc<dyn FenceImpl>>; QUEUES];

fn all_done(last: &Last) -> bool {
    last.iter().flatten().all(|f| f.is_done())
}

#[derive(Default)]
struct Slots {
    next: u32,
    free: Vec<u32>,
    /// Removed indices, reusable once their fence has completed.
    pending: Vec<(u32, Last, Held)>,
    held: HashMap<u32, Held>,
}

impl Slots {
    fn reclaim(&mut self) {
        let (done, still): (Vec<_>, Vec<_>) = self.pending.drain(..).partition(|(_, last, _)| all_done(last));
        self.pending = still;
        // dropping `Held` here releases the resources
        self.free.extend(done.into_iter().map(|(i, _, _)| i));
    }

    fn allocate(&mut self, capacity: u32, what: &str) -> Result<u32> {
        self.reclaim();
        if let Some(i) = self.free.pop() {
            return Ok(i);
        }
        if self.next >= capacity {
            return Err(Error::Value(format!("the DescriptorHeap is full ({capacity} {what} descriptors; removed ones are reused once the GPU is done with them)")));
        }
        self.next += 1;
        Ok(self.next - 1)
    }
}

#[derive(Default)]
struct State {
    resources: Slots,
    samplers: Slots,
    /// The last work submitted with a pipeline using this heap, per physical queue.
    last: Last,
}

/// An application-owned descriptor heap shared by pipelines (see the module docs).
#[derive(Clone)]
pub struct DescriptorHeap {
    pub(crate) inner: Arc<dyn DescriptorHeapImpl>,
    state: Arc<Mutex<State>>,
    desc: DescriptorHeapDesc,
    /// The device's lost state: writes fail once it is lost.
    lost: Arc<crate::lost::Lost>,
}

impl Device {
    /// A descriptor heap for bindless pipelines (D3D12 and Vulkan; Shader Model 6.6 HLSL).
    pub fn create_descriptor_heap(&self, desc: DescriptorHeapDesc) -> Result<DescriptorHeap> {
        self.alive()?;
        if desc.resources == 0 {
            return Err(Error::Value("a DescriptorHeap needs at least one resource descriptor".into()));
        }
        let inner = self.observe(self.inner.create_descriptor_heap(desc.resources, desc.samplers))?;
        Ok(DescriptorHeap { inner, state: Arc::default(), desc, lost: self.lost.clone() })
    }
}

impl DescriptorHeap {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    pub fn desc(&self) -> DescriptorHeapDesc {
        self.desc
    }

    fn add(&self, class: BindingClass, r: &Resource) -> Result<u32> {
        self.lost.check()?;
        check_entry(class, r)?;
        let mut state = self.state.lock().unwrap();
        let index = state.resources.allocate(self.desc.resources, "resource")?;
        if let Err(e) = self.inner.write(index, class, r.backend_impl()) {
            state.resources.free.push(index);
            return Err(e);
        }
        state.resources.held.insert(index, Held::Resource(r.backend_impl().clone()));
        Ok(index)
    }

    /// Register `r` as a constant buffer: its index for `ResourceDescriptorHeap[index]`.
    pub fn add_cbv(&self, r: &Resource) -> Result<u32> {
        self.add(BindingClass::Cbv, r)
    }
    /// Register `r` for reading (texture, buffer or TLAS).
    pub fn add_srv(&self, r: &Resource) -> Result<u32> {
        self.add(BindingClass::Srv, r)
    }
    /// Register `r` for reading and writing.
    pub fn add_uav(&self, r: &Resource) -> Result<u32> {
        self.add(BindingClass::Uav, r)
    }

    /// Register a sampler: its index for `SamplerDescriptorHeap[index]`.
    pub fn add_sampler(&self, s: &Sampler) -> Result<u32> {
        self.lost.check()?;
        let mut state = self.state.lock().unwrap();
        let index = state.samplers.allocate(self.desc.samplers, "sampler")?;
        if let Err(e) = self.inner.write_sampler(index, &s.inner) {
            state.samplers.free.push(index);
            return Err(e);
        }
        state.samplers.held.insert(index, Held::Sampler(s.inner.clone()));
        Ok(index)
    }

    /// Wait for the GPU work submitted so far with this heap (before an in-place overwrite).
    fn quiesce(&self) -> Result<()> {
        let last = self.state.lock().unwrap().last.clone();
        for f in last.iter().flatten() {
            if !f.is_done() {
                self.lost.observe(f.wait())?;
            }
        }
        Ok(())
    }

    fn set(&self, index: u32, class: BindingClass, r: &Resource) -> Result<()> {
        self.lost.check()?;
        check_entry(class, r)?;
        if !self.state.lock().unwrap().resources.held.contains_key(&index) {
            return Err(Error::Value(format!("resource index {index} is not in use in this DescriptorHeap")));
        }
        self.quiesce()?;
        self.inner.write(index, class, r.backend_impl())?;
        self.state.lock().unwrap().resources.held.insert(index, Held::Resource(r.backend_impl().clone()));
        Ok(())
    }

    /// Replace the resource at `index` (waits for queued work using the heap first).
    pub fn set_cbv(&self, index: u32, r: &Resource) -> Result<()> {
        self.set(index, BindingClass::Cbv, r)
    }
    pub fn set_srv(&self, index: u32, r: &Resource) -> Result<()> {
        self.set(index, BindingClass::Srv, r)
    }
    pub fn set_uav(&self, index: u32, r: &Resource) -> Result<()> {
        self.set(index, BindingClass::Uav, r)
    }

    /// Replace the sampler at `index` (waits for queued work using the heap first).
    pub fn set_sampler(&self, index: u32, s: &Sampler) -> Result<()> {
        self.lost.check()?;
        if !self.state.lock().unwrap().samplers.held.contains_key(&index) {
            return Err(Error::Value(format!("sampler index {index} is not in use in this DescriptorHeap")));
        }
        self.quiesce()?;
        self.inner.write_sampler(index, &s.inner)?;
        self.state.lock().unwrap().samplers.held.insert(index, Held::Sampler(s.inner.clone()));
        Ok(())
    }

    /// Release resource `index`: it (and the resource) stay reserved until the work queued so
    /// far with the heap has completed, then the index is reused by later `add_*` calls.
    pub fn remove(&self, index: u32) -> Result<()> {
        self.lost.check()?;
        let mut state = self.state.lock().unwrap();
        let held = state.resources.held.remove(&index).ok_or_else(|| Error::Value(format!("resource index {index} is not in use")))?;
        let last = state.last.clone();
        state.resources.pending.push((index, last, held));
        Ok(())
    }

    /// Release sampler `index` (deferred like [`remove`](Self::remove)).
    pub fn remove_sampler(&self, index: u32) -> Result<()> {
        self.lost.check()?;
        let mut state = self.state.lock().unwrap();
        let held = state.samplers.held.remove(&index).ok_or_else(|| Error::Value(format!("sampler index {index} is not in use")))?;
        let last = state.last.clone();
        state.samplers.pending.push((index, last, held));
        Ok(())
    }

    /// Resource and sampler indices in use (removed ones still pending excluded).
    pub fn len(&self) -> (usize, usize) {
        let state = self.state.lock().unwrap();
        (state.resources.held.len(), state.samplers.held.len())
    }

    /// Record work submitted on physical queue `queue` with a pipeline using this heap. Called
    /// under the device state lock, so fences are stored in submission order.
    pub(crate) fn track(&self, queue: QueueIndex, fence: &Arc<dyn FenceImpl>) {
        self.state.lock().unwrap().last[queue] = Some(fence.clone());
    }
}

/// What a heap entry of `class` may hold: what `class` binds (`check_bindable`), and an
/// acceleration structure only with `Capabilities::heap_acceleration_structures`.
fn check_entry(class: BindingClass, r: &Resource) -> Result<()> {
    crate::view::check_bindable(class, r)?;
    if r.inner.is_acceleration_structure() && !r.device.capabilities().heap_acceleration_structures {
        return Err(Error::Unsupported(format!("acceleration structures in descriptor heaps on this {} device", r.device.backend().name())));
    }
    Ok(())
}

/// A bindless pipeline's slots are in its bindless table: an acceleration structure there needs
/// `Capabilities::heap_acceleration_structures`, as in a heap (Metal would leave the slot empty).
pub(crate) fn check_bindless_slots(bindless: u32, srv: &[&Resource]) -> Result<()> {
    match srv.iter().find(|r| r.inner.is_acceleration_structure()) {
        Some(r) if bindless > 0 && !r.device.capabilities().heap_acceleration_structures => {
            Err(Error::Unsupported(format!("acceleration structures in bindless pipelines on this {} device", r.device.backend().name())))
        }
        _ => Ok(()),
    }
}

/// Pipelines reading a heap get nothing from slots but TLASes in SRV slots (for devices whose
/// heaps cannot hold acceleration structures, `Capabilities::heap_acceleration_structures`
/// false), and have no dynamic constant buffers (`dynamic_cbv`: they are slots; plan
/// 2026-12-04-bindless-gaps Q2). `slot_items` counts every slot item but `srv`'s.
pub(crate) fn check_heap_pipeline(heap: Option<&DescriptorHeap>, slot_items: usize, srv: &[&Resource], bindless: u32, dynamic_cbv: usize) -> Result<()> {
    if heap.is_some() && dynamic_cbv > 0 {
        return Err(Error::Unsupported("dynamic constant buffers on heap pipelines".into()));
    }
    if heap.is_some() && (slot_items > 0 || bindless > 0 || srv.iter().any(|r| !r.inner.is_acceleration_structure())) {
        return Err(Error::Value(
            "a pipeline using a DescriptorHeap reads every resource from it but TLASes in srv: leave cbv/uav/samplers, named and bindless empty, and srv to acceleration structures (pass indices in push constants or buffers)".into(),
        ));
    }
    Ok(())
}
