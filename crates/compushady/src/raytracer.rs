//! Ray tracing pipelines (the `RayTracer` of the legacy `raytracer` branch): a shader library
//! with a ray generation shader, miss shaders and hit groups, launched over a grid of rays with
//! `dispatch_rays`. Rays are traced with `TraceRay` against a [`Tlas`](crate::Tlas) bound as an
//! SRV, as for inline ray queries.
//!
//! The shader binding table is built for you: one record per shader, in the order of the
//! description. `TraceRay`'s `MissShaderIndex` picks among `miss`, and its
//! `RayContributionToHitGroupIndex` (plus `MultiplierForGeometryContributionToHitGroupIndex` x
//! geometry index, plus the instance's [`TlasInstance::hit_group`](crate::TlasInstance))
//! picks among `hit_groups`, and `CallShader`'s index picks among `callable`.

use std::sync::Arc;

use crate::bindings::{BindingTable, Bindings, Snapshot};
use crate::backend::{self, RayTracerImpl, SamplerImpl};
use crate::fence::{Fence, GpuFuture};
use crate::shaders::ShaderSource;
use crate::{BindingClass, Device, Error, Resource, Result, Sampler};

/// Size of the arguments of one indirect ray dispatch: 3 x u32 (width, height, depth), the
/// layout of `VkTraceRaysIndirectCommandKHR` and the tail of `D3D12_DISPATCH_RAYS_DESC`.
pub const DISPATCH_RAYS_ARGS_SIZE: u32 = 12;

/// Shaders run when a ray hits an instance, at least one. `intersection` makes it a procedural
/// (AABB) hit group; alone it is enough for rays that only ask whether something is there.
#[derive(Default, Clone, Copy, Debug)]
pub struct HitGroup<'a> {
    pub closest_hit: Option<&'a str>,
    pub any_hit: Option<&'a str>,
    pub intersection: Option<&'a str>,
}

impl<'a> HitGroup<'a> {
    /// A triangle hit group with only a closest hit shader.
    pub fn closest_hit(name: &'a str) -> Self {
        Self { closest_hit: Some(name), ..Default::default() }
    }
}

/// Entry points, limits and resources of a [`RayTracer`].
#[derive(Clone, Copy)]
pub struct RayTracerDesc<'a> {
    /// Read every resource and sampler from this heap instead of slots (see `ComputeDesc::heap`).
    pub heap: Option<&'a crate::DescriptorHeap>,
    /// The `[shader("raygeneration")]` entry point.
    pub raygen: &'a str,
    /// `[shader("miss")]` entry points (`MissShaderIndex` of `TraceRay`).
    pub miss: &'a [&'a str],
    /// Hit groups (`RayContributionToHitGroupIndex` of `TraceRay`).
    pub hit_groups: &'a [HitGroup<'a>],
    /// `[shader("callable")]` entry points (the index of `CallShader`).
    pub callable: &'a [&'a str],
    /// Callable shaders of other libraries, `(library, entry point)`: `CallShader`'s indices after
    /// `callable`'s. Each library is a shader module of its own, so many of them (one per
    /// material) compile apart, and at the same time, and none grows with the others. The same
    /// library and entry point given again takes an index, not another copy. They read the
    /// pipeline's resources at the same registers and take its push constants. Vulkan only.
    pub callable_libraries: &'a [(&'a dyn ShaderSource, &'a str)],
    /// Largest ray payload or callable parameter, in bytes.
    pub max_payload_size: u32,
    /// Largest hit attributes, in bytes (8: triangle barycentrics).
    pub max_attribute_size: u32,
    /// How deep `TraceRay` may nest (1: only the ray generation shader traces).
    pub max_recursion: u32,
    pub cbv: &'a [&'a Resource],
    pub srv: &'a [&'a Resource],
    pub uav: &'a [&'a Resource],
    pub samplers: &'a [&'a Sampler],
    /// Resources by name (`register` or variable names in the shader), instead of `cbv`/`srv`/`uav`.
    /// Every resource the shader reads must be named; a slot left empty by one the compiler
    /// dropped (declared but unused) needs nothing.
    pub named: &'a [(&'a str, &'a Resource)],
    /// Samplers by name, instead of `samplers`.
    pub named_samplers: &'a [(&'a str, &'a Sampler)],
    pub push_size: u32,
    /// Bindless slots per class, as [`ComputeDesc::bindless`](crate::ComputeDesc::bindless):
    /// with `n` > 0 every stage of the library also reads CBV `i`, SRV `i` and UAV `i` from
    /// `ResourceDescriptorHeap[i]`, `[n + i]` and `[2n + i]` (HLSL Shader Model 6.6, a
    /// `lib_6_6` library), and slots past the initial lists are bound with `bind_*`. Needs
    /// `Capabilities::bindless`, and `heap_acceleration_structures` for a TLAS in `srv`.
    pub bindless: u32,
    /// Dynamic constant buffers: the window size of CBV slots `0..dynamic_cbv.len()`, which
    /// take an offset per dispatch (see [`ComputeDesc::dynamic_cbv`](crate::ComputeDesc::dynamic_cbv)).
    pub dynamic_cbv: &'a [u32],
}

impl Default for RayTracerDesc<'_> {
    fn default() -> Self {
        Self {
            heap: None,
            raygen: "raygen",
            miss: &[],
            hit_groups: &[],
            callable: &[],
            callable_libraries: &[],
            max_payload_size: 16,
            max_attribute_size: 8,
            max_recursion: 1,
            cbv: &[],
            srv: &[],
            uav: &[],
            samplers: &[],
            named: &[],
            named_samplers: &[],
            push_size: 0,
            bindless: 0,
            dynamic_cbv: &[],
        }
    }
}

/// A ray tracing pipeline with its shader binding table and bound resources.
pub struct RayTracer {
    pub(crate) inner: Arc<dyn RayTracerImpl>,
    push_size: u32,
    pub(crate) bindings: Bindings,
    pub(crate) _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<crate::Names>>,
    pub(crate) heap: Option<crate::DescriptorHeap>,
    /// The window sizes of its dynamic constant buffers (`RayTracerDesc::dynamic_cbv`).
    pub(crate) dynamic_cbv: Vec<u32>,
    pub(crate) device: Device,
}

impl Device {
    /// A ray tracing pipeline from a shader library (HLSL `lib_6_3` or later; a
    /// [`Shader`](crate::Shader) compiled for this device, or a precompiled blob).
    pub fn create_raytracer(&self, library: &impl ShaderSource, desc: RayTracerDesc<'_>) -> Result<RayTracer> {
        self.alive()?;
        if !self.capabilities().raytracing_pipeline {
            return Err(Error::Unsupported(format!("ray tracing pipelines on {}", self.info().name)));
        }
        if desc.raygen.is_empty() {
            return Err(Error::Value("a RayTracer needs a ray generation shader".into()));
        }
        if desc.push_size % 4 != 0 {
            return Err(Error::Value(format!("Invalid push size ({}) must be a multiple of 4", desc.push_size)));
        }
        if desc.max_recursion == 0 || desc.max_recursion > 31 {
            return Err(Error::Value(format!("max_recursion must be between 1 and 31 ({} given)", desc.max_recursion)));
        }
        for g in desc.hit_groups {
            if g.closest_hit.is_none() && g.any_hit.is_none() && g.intersection.is_none() {
                return Err(Error::Value("an empty hit group".into()));
            }
        }
        if !desc.callable_libraries.is_empty() && self.backend() != crate::BackendKind::Vulkan {
            return Err(Error::Unsupported(format!("callable shaders of other libraries on {:?}", self.backend())));
        }
        crate::heap::check_heap_pipeline(desc.heap, desc.cbv.len() + desc.uav.len() + desc.samplers.len() + desc.named.len() + desc.named_samplers.len(), desc.srv, desc.bindless, desc.dynamic_cbv.len())?;
        if desc.bindless > 0 && !self.capabilities().bindless {
            return Err(Error::Unsupported(format!("bindless ray tracing pipelines on {}", self.info().name)));
        }
        crate::heap::check_bindless_slots(desc.bindless, desc.srv)?;
        let lists = crate::binding_lists(|| library.reflection(), || library.declared_reflection(), desc.cbv, desc.srv, desc.uav, desc.samplers, desc.named, desc.named_samplers)?;
        if desc.bindless > 0 {
            for (name, n) in [("CBVs", lists.cbv.len()), ("SRVs", lists.srv.len()), ("UAVs", lists.uav.len())] {
                if n > desc.bindless as usize {
                    return Err(Error::Value(format!("Invalid number of initial {name} ({n}) for bindless RayTracer (max: {})", desc.bindless)));
                }
            }
        }
        // D3D12 libraries number their registers as DXIL does: holes cannot be placed.
        if self.shader_binary_type() == crate::ShaderBinaryType::Dxil {
            lists.refuse_holes("ray tracing libraries are not matched by name")?;
        }
        // A library's reflection is every export's. By slot only where it is the pipeline's own
        // SPIR-V (Vulkan): on Metal it would compile the library once more.
        let mut stages = vec![library as &dyn ShaderSource];
        stages.extend(desc.callable_libraries.iter().map(|(l, _)| *l));
        lists.check_reads(self, &stages, desc.bindless > 0 || desc.heap.is_some(), self.shader_binary_type() == crate::ShaderBinaryType::Spirv)?;
        crate::check_dynamic_cbv(self, desc.dynamic_cbv, &lists.cbv, &[library as &dyn ShaderSource], desc.bindless > 0)?;
        let (cbv, srv, uav, samplers) = lists.backend_lists();
        // (A library given several times is made once: the backend tells repeats by their blob.)
        let mut callable_libraries: Vec<(Arc<crate::ShaderBlob>, &str)> = Vec::with_capacity(desc.callable_libraries.len());
        for (i, (l, name)) in desc.callable_libraries.iter().enumerate() {
            let same = desc.callable_libraries[..i].iter().position(|(o, _)| std::ptr::addr_eq(*o, *l));
            let blob = match same {
                Some(o) => callable_libraries[o].0.clone(),
                None => self.pipeline_blob(*l)?,
            };
            callable_libraries.push((blob, name));
        }
        let desc_impl = backend::RayTracerDescImpl {
            raygen: desc.raygen,
            miss: desc.miss,
            hit_groups: desc.hit_groups,
            callable: desc.callable,
            callable_libraries: &callable_libraries,
            max_payload_size: desc.max_payload_size,
            max_attribute_size: desc.max_attribute_size,
            max_recursion: desc.max_recursion,
            bindings: backend::ComputeDescImpl { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, registers: None, push_size: desc.push_size, bindless: desc.bindless, heap: desc.heap.map(|h| &h.inner), dynamic_cbv: desc.dynamic_cbv },
        };
        let library = if self.shader_binary_type() == crate::ShaderBinaryType::Msl {
            // Metal: no ray tracing stages in MSL from SPIR-V; the library becomes a compute
            // shader tracing with inline ray queries.
            Self::emulated_library(library, &desc_impl)?
        } else if self.backend() == crate::BackendKind::D3D12
            && (self.capabilities().shader_execution_reordering && !library.uses_hit_objects() || self.capabilities().hit_objects && library.uses_hit_objects())
            && let Some(raised) = library.reorder_dxil()
        {
            // Shader Model 6.9: the reordering hint and the hit objects reach the driver.
            self.pipeline_blob(&*raised?)?
        } else {
            self.pipeline_blob(library)?
        };
        if desc.hit_groups.iter().any(|g| g.any_hit.is_some() || g.intersection.is_some()) && crate::shaders::hit_object::needs_plain_hits(&library, self.capabilities().hit_objects) {
            return Err(Error::Unsupported(
                "dx::HitObject's queries (IsHit, GetInstanceIndex...) with any hit or intersection shaders on this device (Capabilities::hit_objects): without hit objects, or in DXIL compiled below lib_6_9, a ray query answers them, and it runs neither".into(),
            ));
        }
        let inner = self.observe(self.inner.create_raytracer(&library, &desc_impl))?;
        let bindings = BindingTable::new(&cbv, &srv, &uav);
        Ok(RayTracer { inner, push_size: desc.push_size, bindings: Bindings::new(bindings), _samplers: samplers.into_iter().flatten().collect(), reflection: lists.reflection, heap: desc.heap.cloned(), dynamic_cbv: desc.dynamic_cbv.to_vec(), device: self.clone() })
    }
}

impl Device {
    #[cfg(all(feature = "dxc", feature = "spirv-cross"))]
    fn emulated_library(library: &impl ShaderSource, desc: &backend::RayTracerDescImpl<'_>) -> Result<Arc<crate::ShaderBlob>> {
        let blob = library.blob_for(crate::ShaderBinaryType::Msl)?;
        let library = crate::shaders::rt_emulation::library_from_blob(&blob)?;
        Ok(Arc::new(crate::shaders::rt_emulation::compile_msl(&library.source, &library.profile, &library.options, desc)?))
    }

    #[cfg(not(all(feature = "dxc", feature = "spirv-cross")))]
    fn emulated_library(_library: &impl ShaderSource, _desc: &backend::RayTracerDescImpl<'_>) -> Result<Arc<crate::ShaderBlob>> {
        Err(Error::Unsupported("ray tracing pipelines on Metal need the dxc and spirv-cross features".into()))
    }
}

impl RayTracer {
    /// Name the object for capture tools and validation messages (spec §4).
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    pub(crate) fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!("Invalid push buffer size ({}): must be a multiple of 4 and no more than {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    /// The bindings as they are now: frozen in the backend, and as seen by the tracker.
    pub(crate) fn snapshot(&self) -> Snapshot {
        self.bindings.snapshot(|| self.inner.snapshot())
    }

    /// Launch `x * y * z` rays (one ray generation invocation each) and wait.
    pub fn dispatch_rays(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        Device::finish(self.dispatch_rays_submit(x, y, z, push)?)
    }

    /// Queue `dispatch_rays` without waiting.
    pub fn dispatch_rays_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_rays(self, x, y, z, push))
    }

    /// `dispatch_rays` as a future.
    pub fn dispatch_rays_async(&self, x: u32, y: u32, z: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_rays_submit(x, y, z, push))
    }

    /// `dispatch_rays_indirect`'s checks (spec 2026-12-02 §6 rules 4 to 9): the push constants,
    /// then the argument buffer (shared with `dispatch_indirect`), which also cannot be sparse
    /// (Vulkan takes its device address).
    pub(crate) fn check_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        self.check_push(push)?;
        crate::check_indirect_args(args, offset, DISPATCH_RAYS_ARGS_SIZE as u64, "dispatch_rays_indirect")?;
        if args.info().buffer.is_some_and(|b| b.sparse) {
            return Err(Error::Value("dispatch_rays_indirect: the arguments cannot be in a sparse buffer".into()));
        }
        Ok(())
    }

    /// Like `dispatch_rays`, with width, height and depth read ([`DISPATCH_RAYS_ARGS_SIZE`]
    /// bytes, 3 x u32) from `args` at `offset` when the GPU runs it, then wait. `args` is a
    /// Default or Upload buffer, not sparse; `offset` is a multiple of 4. A size of 0 launches
    /// nothing. Sizes past the device's limits (2^30 rays on D3D12, Vulkan's
    /// `maxRayDispatchInvocationCount` and per-dimension limits) are the caller's to avoid: the
    /// GPU writes them, and compushady neither checks nor clamps them. Metal's emulation has no
    /// such limit; stay within 2^30 rays for portable code.
    pub fn dispatch_rays_indirect(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<()> {
        Device::finish(self.dispatch_rays_indirect_submit(args, offset, push)?)
    }

    /// Queue `dispatch_rays_indirect` without waiting.
    pub fn dispatch_rays_indirect_submit(&self, args: &Resource, offset: u64, push: &[u8]) -> Result<Fence> {
        self.device.one_shot(|l| l.dispatch_rays_indirect(self, args, offset, push))
    }

    /// `dispatch_rays_indirect` as a future.
    pub fn dispatch_rays_indirect_async(&self, args: &Resource, offset: u64, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_rays_indirect_submit(args, offset, push))
    }

    pub fn bind_cbv(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Cbv, index, r)
    }
    pub fn bind_srv(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Srv, index, r)
    }
    pub fn bind_uav(&self, index: u32, r: &Resource) -> Result<()> {
        self.bind(BindingClass::Uav, index, r)
    }

    /// Rebind the resource called `name` (pipelines created with named bindings).
    pub fn bind_named(&self, name: &str, r: &Resource) -> Result<()> {
        let Some((class, slot)) = crate::named_slot(&self.reflection, name)? else { return Ok(()) };
        self.bind(class, slot, r)
    }

    fn bind(&self, class: BindingClass, index: u32, r: &Resource) -> Result<()> {
        self.device.alive()?;
        crate::view::check_bindable(class, r)?;
        // A heap pipeline's slots are its TLAS SRVs (`ComputeDesc::heap`).
        if self.heap.is_some() && !(class == BindingClass::Srv && r.inner.is_acceleration_structure()) {
            return Err(Error::Value("a pipeline using a DescriptorHeap has no slots to bind but TLAS SRVs: put the resource in the heap".into()));
        }
        self.bindings.bind(class, index, r.backend_impl(), || self.inner.bind(class, index, r.backend_impl()))
    }
}
