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

use std::sync::{Arc, Mutex};

use crate::bindings::BindingTable;
use crate::backend::{self, RayTracerImpl, SamplerImpl};
use crate::fence::{Fence, GpuFuture};
use crate::shaders::ShaderSource;
use crate::{BindingClass, Device, Error, Resource, Result, Sampler};

/// Shaders run when a ray hits an instance: at least a closest hit or an any hit shader;
/// `intersection` makes it a procedural (AABB) hit group.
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
    pub named: &'a [(&'a str, &'a Resource)],
    /// Samplers by name, instead of `samplers`.
    pub named_samplers: &'a [(&'a str, &'a Sampler)],
    pub push_size: u32,
}

impl Default for RayTracerDesc<'_> {
    fn default() -> Self {
        Self {
            heap: None,
            raygen: "raygen",
            miss: &[],
            hit_groups: &[],
            callable: &[],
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
        }
    }
}

/// A ray tracing pipeline with its shader binding table and bound resources.
pub struct RayTracer {
    pub(crate) inner: Arc<dyn RayTracerImpl>,
    push_size: u32,
    bindings: Mutex<BindingTable>,
    pub(crate) _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<crate::shaders::Reflection>>,
    pub(crate) heap: Option<crate::DescriptorHeap>,
    pub(crate) device: Device,
}

impl Device {
    /// A ray tracing pipeline from a shader library (HLSL `lib_6_3` or later; a
    /// [`Shader`](crate::Shader) compiled for this device, or a precompiled blob).
    pub fn create_raytracer(&self, library: &impl ShaderSource, desc: RayTracerDesc<'_>) -> Result<RayTracer> {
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
        crate::heap::check_heap_pipeline(desc.heap, desc.cbv.len() + desc.srv.len() + desc.uav.len() + desc.samplers.len() + desc.named.len() + desc.named_samplers.len(), 0)?;
        let lists = crate::binding_lists(|| library.reflection(), desc.cbv, desc.srv, desc.uav, desc.samplers, desc.named, desc.named_samplers)?;
        let desc = RayTracerDesc { cbv: &lists.cbv, srv: &lists.srv, uav: &lists.uav, samplers: &lists.samplers, ..desc };
        let cbv: Vec<_> = desc.cbv.iter().map(|r| r.backend_impl().clone()).collect();
        let srv: Vec<_> = desc.srv.iter().map(|r| r.backend_impl().clone()).collect();
        let uav: Vec<_> = desc.uav.iter().map(|r| r.backend_impl().clone()).collect();
        let samplers: Vec<_> = desc.samplers.iter().map(|s| s.inner.clone()).collect();
        let desc_impl = backend::RayTracerDescImpl {
            raygen: desc.raygen,
            miss: desc.miss,
            hit_groups: desc.hit_groups,
            callable: desc.callable,
            max_payload_size: desc.max_payload_size,
            max_attribute_size: desc.max_attribute_size,
            max_recursion: desc.max_recursion,
            bindings: backend::ComputeDescImpl { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size: desc.push_size, bindless: 0, heap: desc.heap.map(|h| &h.inner) },
        };
        let library = if self.shader_binary_type() == crate::ShaderBinaryType::Msl {
            // Metal: no ray tracing stages in MSL from SPIR-V; the library becomes a compute
            // shader tracing with inline ray queries.
            Self::emulated_library(library, &desc_impl)?
        } else {
            library.blob_for(self.shader_binary_type())?
        };
        let inner = self.inner.create_raytracer(&library, &desc_impl)?;
        let bindings = BindingTable::new(&cbv, &srv, &uav);
        Ok(RayTracer { inner, push_size: desc.push_size, bindings: Mutex::new(bindings), _samplers: samplers, reflection: lists.reflection, heap: desc.heap.cloned(), device: self.clone() })
    }
}

impl Device {
    #[cfg(all(feature = "dxc", feature = "spirv-cross"))]
    fn emulated_library(library: &impl ShaderSource, desc: &backend::RayTracerDescImpl<'_>) -> Result<Arc<crate::ShaderBlob>> {
        let blob = library.blob_for(crate::ShaderBinaryType::Msl)?;
        let (source, profile) = crate::shaders::rt_emulation::parse_library_blob(&blob).ok_or_else(|| {
            Error::Unsupported("ray tracing pipelines on Metal need an HLSL library (lib_6_x): they are emulated with inline ray queries".into())
        })?;
        Ok(Arc::new(crate::shaders::rt_emulation::compile_msl(source, profile, desc)?))
    }

    #[cfg(not(all(feature = "dxc", feature = "spirv-cross")))]
    fn emulated_library(_library: &impl ShaderSource, _desc: &backend::RayTracerDescImpl<'_>) -> Result<Arc<crate::ShaderBlob>> {
        Err(Error::Unsupported("ray tracing pipelines on Metal need the dxc and spirv-cross features".into()))
    }
}

impl RayTracer {
    fn track(&self, fence: &Arc<dyn crate::backend::FenceImpl>) {
        if let Some(h) = &self.heap {
            h.track(fence);
        }
    }

    fn keep(&self) -> Vec<Arc<dyn std::any::Any + Send + Sync>> {
        let mut v: Vec<Arc<dyn std::any::Any + Send + Sync>> = vec![Arc::new(self.inner.clone())];
        v.extend(self.bindings.lock().unwrap().iter().map(|(_, _, r)| Arc::new(r.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        v.extend(self._samplers.iter().map(|s| Arc::new(s.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        v
    }

    pub(crate) fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!("Invalid push buffer size ({}): must be a multiple of 4 and no more than {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    /// The bindings as they are now: frozen in the backend, and as seen by the tracker.
    pub(crate) fn snapshot(&self) -> (backend::RecordedBindings, BindingTable) {
        let table = self.bindings.lock().unwrap();
        (self.inner.snapshot(), table.clone())
    }

    /// Launch `x * y * z` rays (one ray generation invocation each) and wait.
    pub fn dispatch_rays(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        self.dispatch_rays_submit(x, y, z, push)?.wait()
    }

    /// Queue `dispatch_rays` without waiting.
    pub fn dispatch_rays_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.dispatch_rays(self, x, y, z, push))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        self.check_push(push)?;
        let fence = self.inner.dispatch_rays_submit(x, y, z, push)?;
        self.track(&fence);
        Ok(Fence::new(fence, self.keep()))
    }

    /// `dispatch_rays` as a future.
    pub fn dispatch_rays_async(&self, x: u32, y: u32, z: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_rays_submit(x, y, z, push))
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
        let (class, slot) = crate::named_slot(&self.reflection, name)?;
        self.bind(class, slot, r)
    }

    fn bind(&self, class: BindingClass, index: u32, r: &Resource) -> Result<()> {
        // Under the table lock, so that a snapshot sees the backend and the table agree.
        let mut table = self.bindings.lock().unwrap();
        self.inner.bind(class, index, r.backend_impl())?;
        table.set(class, index, r.backend_impl().clone());
        Ok(())
    }
}
