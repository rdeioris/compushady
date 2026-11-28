//! Graphics pipelines: a vertex and a pixel shader drawing triangles into render targets
//! (the `rasterizer2` API of the legacy module).
//!
//! There is no vertex input layout: vertex shaders fetch what they need from SRVs by
//! `SV_VertexID` / `SV_InstanceID` (or generate it), as compute shaders do. Triangles are a
//! list, back faces are culled (clockwise is front unless `ccw`), the viewport is the size of
//! the render targets.
//!
//! `SV_VertexID` and `SV_InstanceID` follow each API: on D3D12 they do not include a draw's first
//! vertex/instance, on Vulkan, Metal and WebGPU they do. Shaders that rely on them should draw
//! from vertex and instance 0 (or pass the offsets themselves, in push constants).

use std::sync::{Arc, Mutex};

use crate::bindings::BindingTable;
use crate::backend::{self, RasterizerImpl, ResourceImpl, SamplerImpl};
use crate::fence::{Fence, GpuFuture};
use crate::shaders::ShaderSource;
use crate::{BindingClass, Device, Error, Resource, Result, Sampler, Texture};

/// Targets, resources and state of a [`Rasterizer`].
#[derive(Default, Clone, Copy)]
pub struct RasterizerDesc<'a> {
    /// Read every resource and sampler from this heap instead of slots (see `ComputeDesc::heap`).
    pub heap: Option<&'a crate::DescriptorHeap>,
    /// Render targets (`SV_Target0..`), 2D textures of the same size (up to 8).
    pub rtv: &'a [&'a Texture],
    /// Optional depth target (a `D32_FLOAT` texture): depth testing (less) and writing.
    pub dsv: Option<&'a Texture>,
    pub cbv: &'a [&'a Resource],
    pub srv: &'a [&'a Resource],
    pub uav: &'a [&'a Resource],
    pub samplers: &'a [&'a Sampler],
    /// Resources by name (`register` or variable names in the shader), instead of `cbv`/`srv`/`uav`.
    pub named: &'a [(&'a str, &'a Resource)],
    /// Samplers by name, instead of `samplers`.
    pub named_samplers: &'a [(&'a str, &'a Sampler)],
    pub push_size: u32,
    /// Bindless slots per class (0: classic binding). Shaders index `ResourceDescriptorHeap`
    /// (SM 6.6): CBV `i` is element `i`, SRV `i` is `bindless + i`, UAV `i` is
    /// `2 * bindless + i`; `cbv`/`srv`/`uav` fill the first slots, `bind_*` the others.
    /// D3D12 and Vulkan only.
    pub bindless: u32,
    /// Draw triangle edges only.
    pub wireframe: bool,
    /// Counter-clockwise triangles are front facing.
    pub ccw: bool,
}

/// Wait for a synchronous call. Browsers cannot block: there the work is only queued (the queue
/// runs it in order before any later readback), as synchronous compute dispatches do.
fn finish(fence: Fence) -> Result<()> {
    if cfg!(target_arch = "wasm32") { Ok(()) } else { fence.wait() }
}

/// Size of the arguments of one indirect draw: 4 x u32 (vertex count, instance count, first
/// vertex, first instance), the layout of `D3D12_DRAW_ARGUMENTS`, `VkDrawIndirectCommand`,
/// `MTLDrawPrimitivesIndirectArguments` and WebGPU's `drawIndirect`.
pub const DRAW_INDIRECT_ARGS_SIZE: u32 = 16;

/// Draws whose arguments live in a GPU buffer (written by a compute shader, typically).
#[derive(Clone, Copy)]
pub struct DrawIndirect<'a> {
    /// Buffer of draw arguments ([`DRAW_INDIRECT_ARGS_SIZE`] bytes each).
    pub args: &'a Resource,
    /// Byte offset of the first draw (multiple of 4).
    pub offset: u64,
    /// Number of draws (the maximum when `count` is set).
    pub draw_count: u32,
    /// Bytes from one draw's arguments to the next (at least 16, multiple of 4).
    pub stride: u32,
    /// A u32 in a buffer (and its byte offset) holding the number of draws, so the GPU can
    /// decide it too. D3D12 and Vulkan (`VK_KHR_draw_indirect_count`) only.
    pub count: Option<(&'a Resource, u64)>,
}

impl<'a> DrawIndirect<'a> {
    /// One draw whose arguments are at `offset` in `args`.
    pub fn new(args: &'a Resource, offset: u64) -> Self {
        Self { args, offset, draw_count: 1, stride: DRAW_INDIRECT_ARGS_SIZE, count: None }
    }

    /// `draw_count` draws, `stride` bytes apart.
    pub fn multi(args: &'a Resource, offset: u64, draw_count: u32, stride: u32) -> Self {
        Self { args, offset, draw_count, stride, count: None }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        validate_indirect(self.args, self.offset, self.draw_count, self.stride, self.count, DRAW_INDIRECT_ARGS_SIZE)
    }
}

fn validate_indirect(args: &Resource, offset: u64, draw_count: u32, stride: u32, count: Option<(&Resource, u64)>, size: u32) -> Result<()> {
    if !args.info().is_buffer() {
        return Err(Error::Value("indirect arguments must be in a Buffer".into()));
    }
    if offset % 4 != 0 || stride < size || stride % 4 != 0 {
        return Err(Error::Value(format!("invalid indirect offset ({offset}) or stride ({stride}): multiples of 4, stride at least {size}")));
    }
    if draw_count > 0 {
        let end = offset + stride as u64 * (draw_count as u64 - 1) + size as u64;
        if end > args.size() {
            return Err(Error::Value(format!("{draw_count} indirect draws from offset {offset} need {end} bytes, the buffer has {}", args.size())));
        }
    }
    if let Some((count, offset)) = count {
        if !count.info().is_buffer() || offset % 4 != 0 || offset + 4 > count.size() {
            return Err(Error::Value("invalid draw count buffer or offset".into()));
        }
    }
    Ok(())
}

/// Size of the arguments of one indirect mesh dispatch: 3 x u32 (thread group counts x, y, z),
/// the layout of `D3D12_DISPATCH_MESH_ARGUMENTS`, `VkDrawMeshTasksIndirectCommandEXT` and
/// `MTLDispatchThreadgroupsIndirectArguments` (and of `Compute::dispatch_indirect`).
pub const DISPATCH_MESH_ARGS_SIZE: u32 = 12;

/// Mesh dispatches whose thread group counts live in a GPU buffer.
#[derive(Clone, Copy)]
pub struct DispatchMeshIndirect<'a> {
    /// Buffer of arguments ([`DISPATCH_MESH_ARGS_SIZE`] bytes each).
    pub args: &'a Resource,
    /// Byte offset of the first dispatch (multiple of 4).
    pub offset: u64,
    /// Number of dispatches (the maximum when `count` is set).
    pub draw_count: u32,
    /// Bytes from one dispatch's arguments to the next (at least 12, multiple of 4).
    pub stride: u32,
    /// A u32 in a buffer (and its byte offset) holding the number of dispatches. D3D12 and Vulkan
    /// only ([`MeshShaderLimits::indirect_count`](crate::MeshShaderLimits::indirect_count)).
    pub count: Option<(&'a Resource, u64)>,
}

impl<'a> DispatchMeshIndirect<'a> {
    /// One dispatch whose arguments are at `offset` in `args`.
    pub fn new(args: &'a Resource, offset: u64) -> Self {
        Self { args, offset, draw_count: 1, stride: DISPATCH_MESH_ARGS_SIZE, count: None }
    }

    /// `draw_count` dispatches, `stride` bytes apart.
    pub fn multi(args: &'a Resource, offset: u64, draw_count: u32, stride: u32) -> Self {
        Self { args, offset, draw_count, stride, count: None }
    }
}

/// A graphics pipeline with its targets and bound resources.
pub struct Rasterizer {
    pub(crate) inner: Arc<dyn RasterizerImpl>,
    push_size: u32,
    /// Bindless slots per class (0: classic binding).
    pub(crate) bindless: u32,
    bindings: Mutex<BindingTable>,
    /// Render targets, then the depth target if `depth` (kept alive, tracked by command lists).
    targets: Vec<Arc<dyn ResourceImpl>>,
    depth: bool,
    pub(crate) _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<crate::shaders::Reflection>>,
    /// Mesh pipelines: the device's limits.
    mesh: Option<crate::MeshShaderLimits>,
    pub(crate) heap: Option<crate::DescriptorHeap>,
    pub(crate) device: Device,
}

impl Device {
    /// A graphics pipeline from a vertex and a pixel shader ([`Shader`](crate::Shader)s, compiled
    /// for this device, or precompiled blobs).
    pub fn create_rasterizer(&self, vs: &impl ShaderSource, ps: &impl ShaderSource, desc: RasterizerDesc<'_>) -> Result<Rasterizer> {
        if !self.capabilities().rasterizer {
            return Err(Error::Unsupported(format!("graphics pipelines (Rasterizer) on the {} backend", self.backend().name())));
        }
        self.build_rasterizer(&[vs, ps], desc, false, |blobs, d| self.inner.create_rasterizer(&blobs[0], &blobs[1], d))
    }

    /// A mesh pipeline: an optional amplification (task) shader, a mesh shader and a pixel shader
    /// (HLSL `as_6_5`, `ms_6_5`, `ps_6_x`; `as_6_6`/`ms_6_6` for bindless). Targets, bindings and
    /// state are those of [`create_rasterizer`](Self::create_rasterizer); draw with
    /// [`Rasterizer::dispatch_mesh`]. D3D12, Vulkan (`VK_EXT_mesh_shader`) and Metal 3 only
    /// ([`Capabilities::mesh_shader`](crate::Capabilities::mesh_shader)).
    pub fn create_mesh_rasterizer(
        &self,
        amplification: Option<&dyn ShaderSource>,
        ms: &dyn ShaderSource,
        ps: &dyn ShaderSource,
        desc: RasterizerDesc<'_>,
    ) -> Result<Rasterizer> {
        if !self.capabilities().mesh_shader {
            return Err(Error::Unsupported(format!("mesh shaders on the {} backend (or this device)", self.backend().name())));
        }
        let mut stages: Vec<&dyn ShaderSource> = amplification.into_iter().collect();
        stages.push(ms);
        stages.push(ps);
        let has_amplification = amplification.is_some();
        self.build_rasterizer(&stages, desc, true, |blobs, d| {
            if has_amplification {
                self.inner.create_mesh_rasterizer(Some(&blobs[0]), &blobs[1], &blobs[2], d)
            } else {
                self.inner.create_mesh_rasterizer(None, &blobs[0], &blobs[1], d)
            }
        })
    }

    /// Mesh pipeline limits, `None` without mesh shaders.
    pub fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        self.inner.mesh_shader_limits()
    }

    fn build_rasterizer(
        &self,
        stages: &[&dyn ShaderSource],
        desc: RasterizerDesc<'_>,
        mesh: bool,
        create: impl FnOnce(&[Arc<crate::ShaderBlob>], &backend::RasterizerDescImpl<'_>) -> Result<Arc<dyn RasterizerImpl>>,
    ) -> Result<Rasterizer> {
        if desc.rtv.is_empty() && desc.dsv.is_none() {
            return Err(Error::Value("a Rasterizer needs at least one render target or a depth target".into()));
        }
        if desc.rtv.len() > 8 {
            return Err(Error::Value(format!("at most 8 render targets ({} given)", desc.rtv.len())));
        }
        if desc.bindless > 0 {
            if !self.capabilities().bindless || !matches!(self.backend(), crate::BackendKind::D3D12 | crate::BackendKind::Vulkan | crate::BackendKind::Metal) {
                return Err(Error::Unsupported(format!("bindless graphics pipelines on the {} backend", self.backend().name())));
            }
            for (name, n) in [("CBVs", desc.cbv.len()), ("SRVs", desc.srv.len()), ("UAVs", desc.uav.len())] {
                if n > desc.bindless as usize {
                    return Err(Error::Value(format!("{n} initial {name} for a bindless Rasterizer of {} slots", desc.bindless)));
                }
            }
        }
        if desc.push_size % 4 != 0 {
            return Err(Error::Value(format!("Invalid push size ({}) must be a multiple of 4", desc.push_size)));
        }
        let size = |t: &Texture| (t.info().width(), t.info().height());
        let mut targets: Vec<&Texture> = desc.rtv.to_vec();
        targets.extend(desc.dsv);
        for t in &targets {
            if t.info().texture.is_none() {
                return Err(Error::Value("render and depth targets must be textures".into()));
            }
        }
        if targets.iter().any(|t| size(t) != size(targets[0])) {
            return Err(Error::Value("render and depth targets must have the same size".into()));
        }
        if let Some(d) = desc.dsv {
            if !d.info().texture.is_some_and(|t| t.format.is_depth()) {
                return Err(Error::Value("the depth target needs a depth format (D32_FLOAT)".into()));
            }
        }
        crate::heap::check_heap_pipeline(desc.heap, desc.cbv.len() + desc.srv.len() + desc.uav.len() + desc.samplers.len() + desc.named.len() + desc.named_samplers.len(), desc.bindless)?;
        // Names are looked up in every stage.
        let lists = crate::binding_lists(
            || {
                let mut merged = (*stages[0].reflection()?).clone();
                for s in &stages[1..] {
                    merged = merged.merge(&*s.reflection()?)?;
                }
                Ok(Arc::new(merged))
            },
            desc.cbv,
            desc.srv,
            desc.uav,
            desc.samplers,
            desc.named,
            desc.named_samplers,
        )?;
        let desc = RasterizerDesc { cbv: &lists.cbv, srv: &lists.srv, uav: &lists.uav, samplers: &lists.samplers, ..desc };
        let blobs = stages.iter().map(|s| s.blob_for(self.shader_binary_type())).collect::<Result<Vec<_>>>()?;
        let rtv: Vec<_> = desc.rtv.iter().map(|r| r.backend_impl().clone()).collect();
        let dsv = desc.dsv.map(|r| r.backend_impl().clone());
        let cbv: Vec<_> = desc.cbv.iter().map(|r| r.backend_impl().clone()).collect();
        let srv: Vec<_> = desc.srv.iter().map(|r| r.backend_impl().clone()).collect();
        let uav: Vec<_> = desc.uav.iter().map(|r| r.backend_impl().clone()).collect();
        let samplers: Vec<_> = desc.samplers.iter().map(|s| s.inner.clone()).collect();
        let inner = create(
            &blobs,
            &backend::RasterizerDescImpl {
                rtv: &rtv,
                dsv: dsv.as_ref(),
                bindings: backend::ComputeDescImpl { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size: desc.push_size, bindless: desc.bindless, heap: desc.heap.map(|h| &h.inner) },
                wireframe: desc.wireframe,
                ccw: desc.ccw,
            },
        )?;
        let bindings = BindingTable::new(&cbv, &srv, &uav);
        let depth = dsv.is_some();
        let mut targets = rtv;
        targets.extend(dsv);
        Ok(Rasterizer {
            inner,
            push_size: desc.push_size,
            bindless: desc.bindless,
            bindings: Mutex::new(bindings),
            targets,
            depth,
            _samplers: samplers,
            reflection: lists.reflection,
            mesh: mesh.then(|| self.inner.mesh_shader_limits()).flatten(),
            heap: desc.heap.cloned(),
            device: self.clone(),
        })
    }
}

impl Rasterizer {
    fn track(&self, fence: &Arc<dyn crate::backend::FenceImpl>) {
        if let Some(h) = &self.heap {
            h.track(fence);
        }
    }

    /// Render targets and the depth target.
    pub(crate) fn targets(&self) -> (&[Arc<dyn ResourceImpl>], Option<&Arc<dyn ResourceImpl>>) {
        if self.depth {
            let (rtv, dsv) = self.targets.split_at(self.targets.len() - 1);
            (rtv, dsv.first())
        } else {
            (&self.targets, None)
        }
    }

    /// The bindings as they are now: frozen in the backend, and as seen by the tracker.
    pub(crate) fn snapshot(&self) -> (backend::RecordedBindings, BindingTable) {
        let table = self.bindings.lock().unwrap();
        (self.inner.snapshot(), table.clone())
    }

    pub(crate) fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!("Invalid push buffer size ({}): must be a multiple of 4 and no more than {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    pub(crate) fn check_vertex(&self) -> Result<()> {
        if self.mesh.is_some() {
            return Err(Error::Value("this Rasterizer has a mesh shader: draw with dispatch_mesh".into()));
        }
        Ok(())
    }

    fn mesh_limits(&self) -> Result<&crate::MeshShaderLimits> {
        self.mesh.as_ref().ok_or_else(|| Error::Value("this Rasterizer has a vertex shader: draw with draw".into()))
    }

    /// Created by [`Device::create_mesh_rasterizer`].
    pub fn is_mesh(&self) -> bool {
        self.mesh.is_some()
    }

    /// Run an `x * y * z` grid of amplification thread groups (or of mesh thread groups, without
    /// an amplification shader) and wait (in browsers: queue only).
    pub fn dispatch_mesh(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        finish(self.dispatch_mesh_submit(x, y, z, push)?)
    }

    /// Validate a mesh dispatch (one-shot and command list).
    pub(crate) fn check_mesh(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<()> {
        let limits = self.mesh_limits()?;
        self.check_push(push)?;
        let d = limits.max_groups_per_dimension;
        if x > d[0] || y > d[1] || z > d[2] || x as u64 * y as u64 * z as u64 > limits.max_groups_total as u64 {
            return Err(Error::Value(format!(
                "mesh dispatch of {x} x {y} x {z} thread groups: at most {} x {} x {} and {} in total",
                d[0], d[1], d[2], limits.max_groups_total
            )));
        }
        Ok(())
    }

    /// Validate indirect mesh dispatches (one-shot and command list).
    pub(crate) fn check_mesh_indirect(&self, indirect: &DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        let limits = self.mesh_limits()?;
        self.check_push(push)?;
        validate_indirect(indirect.args, indirect.offset, indirect.draw_count, indirect.stride, indirect.count, DISPATCH_MESH_ARGS_SIZE)?;
        if indirect.count.is_some() && !limits.indirect_count {
            return Err(Error::Unsupported("indirect mesh dispatch counts on this device".into()));
        }
        Ok(())
    }

    /// Validate indirect draws (one-shot and command list).
    pub(crate) fn check_draw_indirect(&self, indirect: &DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        self.check_vertex()?;
        self.check_push(push)?;
        indirect.validate()
    }

    /// Queue a mesh dispatch without waiting.
    pub fn dispatch_mesh_submit(&self, x: u32, y: u32, z: u32, push: &[u8]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.dispatch_mesh(self, x, y, z, push))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        self.check_mesh(x, y, z, push)?;
        let fence = self.inner.dispatch_mesh_submit(x, y, z, push)?;
        Ok(Fence::new(fence, self.keep()))
    }

    /// `dispatch_mesh` as a future.
    pub fn dispatch_mesh_async(&self, x: u32, y: u32, z: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_mesh_submit(x, y, z, push))
    }

    /// Mesh dispatches with thread group counts from a GPU buffer, then wait (in browsers: queue only).
    pub fn dispatch_mesh_indirect(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<()> {
        finish(self.dispatch_mesh_indirect_submit(indirect, push)?)
    }

    /// Queue indirect mesh dispatches without waiting.
    pub fn dispatch_mesh_indirect_submit(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.dispatch_mesh_indirect(self, indirect, push))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        self.check_mesh_indirect(&indirect, push)?;
        let fence = self.inner.dispatch_mesh_indirect_submit(
            indirect.args.backend_impl().as_ref(),
            indirect.offset,
            indirect.draw_count,
            indirect.stride,
            indirect.count.map(|(c, o)| (c.backend_impl().as_ref(), o)),
            push,
        )?;
        let mut keep = self.keep();
        keep.push(Arc::new(indirect.args.backend_impl().clone()));
        if let Some((c, _)) = indirect.count {
            keep.push(Arc::new(c.backend_impl().clone()));
        }
        Ok(Fence::new(fence, keep))
    }

    /// `dispatch_mesh_indirect` as a future.
    pub fn dispatch_mesh_indirect_async(&self, indirect: DispatchMeshIndirect<'_>, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.dispatch_mesh_indirect_submit(indirect, push))
    }

    fn keep(&self) -> Vec<Arc<dyn std::any::Any + Send + Sync>> {
        let mut v: Vec<Arc<dyn std::any::Any + Send + Sync>> = vec![Arc::new(self.inner.clone())];
        v.extend(self.targets.iter().map(|r| Arc::new(r.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        v.extend(self.bindings.lock().unwrap().iter().map(|(_, _, r)| Arc::new(r.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        v.extend(self._samplers.iter().map(|s| Arc::new(s.clone()) as Arc<dyn std::any::Any + Send + Sync>));
        v
    }

    /// Draw `vertex_count` vertices (a triangle list) `instance_count` times and wait (in browsers:
    /// queue only).
    pub fn draw(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<()> {
        finish(self.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push)?)
    }

    /// Queue a draw without waiting.
    pub fn draw_submit(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.draw(self, vertex_count, instance_count, first_vertex, first_instance, push))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        self.check_vertex()?;
        self.check_push(push)?;
        let fence = self.inner.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push)?;
        self.track(&fence);
        Ok(Fence::new(fence, self.keep()))
    }

    /// `draw` as a future.
    pub fn draw_async(&self, vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push))
    }

    /// Draw with arguments from a GPU buffer and wait (in browsers: queue only).
    pub fn draw_indirect(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<()> {
        finish(self.draw_indirect_submit(indirect, push)?)
    }

    /// Queue an indirect draw without waiting.
    pub fn draw_indirect_submit(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.draw_indirect(self, indirect, push))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        self.check_draw_indirect(&indirect, push)?;
        let fence = self.inner.draw_indirect_submit(
            indirect.args.backend_impl().as_ref(),
            indirect.offset,
            indirect.draw_count,
            indirect.stride,
            indirect.count.map(|(c, o)| (c.backend_impl().as_ref(), o)),
            push,
        )?;
        self.track(&fence);
        let mut keep = self.keep();
        keep.push(Arc::new(indirect.args.backend_impl().clone()));
        if let Some((c, _)) = indirect.count {
            keep.push(Arc::new(c.backend_impl().clone()));
        }
        Ok(Fence::new(fence, keep))
    }

    /// `draw_indirect` as a future.
    pub fn draw_indirect_async(&self, indirect: DrawIndirect<'_>, push: &[u8]) -> GpuFuture {
        GpuFuture::from_result(self.draw_indirect_submit(indirect, push))
    }

    /// Clear the render targets to `color` and the depth target to 1.0, then wait.
    pub fn clear(&self, color: [f32; 4]) -> Result<()> {
        finish(self.clear_submit(color)?)
    }

    /// Queue a clear without waiting.
    pub fn clear_submit(&self, color: [f32; 4]) -> Result<Fence> {
        if let Some(fence) = self.device.one_shot(|l| l.clear(self, color))? {
            return Ok(fence);
        }
        // Legacy path (backends without command lists), removed in Task 9.
        let fence = self.inner.clear_submit(color, 1.0)?;
        self.track(&fence);
        Ok(Fence::new(fence, self.keep()))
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
