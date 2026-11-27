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

use crate::backend::{self, RasterizerImpl, ResourceImpl, SamplerImpl};
use crate::fence::{Fence, GpuFuture};
use crate::shaders::ShaderSource;
use crate::{BindingClass, Device, Error, Resource, Result, Sampler, Texture};

/// Targets, resources and state of a [`Rasterizer`].
#[derive(Default, Clone, Copy)]
pub struct RasterizerDesc<'a> {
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

    fn validate(&self) -> Result<()> {
        if !self.args.info().is_buffer() {
            return Err(Error::Value("indirect draw arguments must be in a Buffer".into()));
        }
        if self.offset % 4 != 0 || self.stride < DRAW_INDIRECT_ARGS_SIZE || self.stride % 4 != 0 {
            return Err(Error::Value(format!("invalid indirect offset ({}) or stride ({}): multiples of 4, stride at least 16", self.offset, self.stride)));
        }
        if self.draw_count > 0 {
            let end = self.offset + self.stride as u64 * (self.draw_count as u64 - 1) + DRAW_INDIRECT_ARGS_SIZE as u64;
            if end > self.args.size() {
                return Err(Error::Value(format!("{} indirect draws from offset {} need {end} bytes, the buffer has {}", self.draw_count, self.offset, self.args.size())));
            }
        }
        if let Some((count, offset)) = self.count {
            if !count.info().is_buffer() || offset % 4 != 0 || offset + 4 > count.size() {
                return Err(Error::Value("invalid draw count buffer or offset".into()));
            }
        }
        Ok(())
    }
}

/// A graphics pipeline with its targets and bound resources.
pub struct Rasterizer {
    inner: Arc<dyn RasterizerImpl>,
    push_size: u32,
    keep_alive: Mutex<Vec<Arc<dyn ResourceImpl>>>,
    _samplers: Vec<Arc<dyn SamplerImpl>>,
    reflection: Option<Arc<crate::shaders::Reflection>>,
}

impl Device {
    /// A graphics pipeline from a vertex and a pixel shader ([`Shader`](crate::Shader)s, compiled
    /// for this device, or precompiled blobs).
    pub fn create_rasterizer(&self, vs: &impl ShaderSource, ps: &impl ShaderSource, desc: RasterizerDesc<'_>) -> Result<Rasterizer> {
        if !self.capabilities().rasterizer {
            return Err(Error::Unsupported(format!("graphics pipelines (Rasterizer) on the {} backend", self.backend().name())));
        }
        if desc.rtv.is_empty() && desc.dsv.is_none() {
            return Err(Error::Value("a Rasterizer needs at least one render target or a depth target".into()));
        }
        if desc.rtv.len() > 8 {
            return Err(Error::Value(format!("at most 8 render targets ({} given)", desc.rtv.len())));
        }
        if desc.bindless > 0 {
            if !self.capabilities().bindless || !matches!(self.backend(), crate::BackendKind::D3D12 | crate::BackendKind::Vulkan) {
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
        // Names are looked up in both stages.
        let lists = crate::binding_lists(
            || Ok(Arc::new(vs.reflection()?.merge(&*ps.reflection()?)?)),
            desc.cbv,
            desc.srv,
            desc.uav,
            desc.samplers,
            desc.named,
            desc.named_samplers,
        )?;
        let desc = RasterizerDesc { cbv: &lists.cbv, srv: &lists.srv, uav: &lists.uav, samplers: &lists.samplers, ..desc };
        let vs = vs.blob_for(self.shader_binary_type())?;
        let ps = ps.blob_for(self.shader_binary_type())?;
        let rtv: Vec<_> = desc.rtv.iter().map(|r| r.backend_impl().clone()).collect();
        let dsv = desc.dsv.map(|r| r.backend_impl().clone());
        let cbv: Vec<_> = desc.cbv.iter().map(|r| r.backend_impl().clone()).collect();
        let srv: Vec<_> = desc.srv.iter().map(|r| r.backend_impl().clone()).collect();
        let uav: Vec<_> = desc.uav.iter().map(|r| r.backend_impl().clone()).collect();
        let samplers: Vec<_> = desc.samplers.iter().map(|s| s.inner.clone()).collect();
        let inner = self.inner.create_rasterizer(
            &vs,
            &ps,
            &backend::RasterizerDescImpl {
                rtv: &rtv,
                dsv: dsv.as_ref(),
                bindings: backend::ComputeDescImpl { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, push_size: desc.push_size, bindless: desc.bindless },
                wireframe: desc.wireframe,
                ccw: desc.ccw,
            },
        )?;
        let mut keep = rtv;
        keep.extend(dsv);
        keep.extend(cbv);
        keep.extend(srv);
        keep.extend(uav);
        Ok(Rasterizer { inner, push_size: desc.push_size, keep_alive: Mutex::new(keep), _samplers: samplers, reflection: lists.reflection })
    }
}

impl Rasterizer {
    fn check_push(&self, push: &[u8]) -> Result<()> {
        if push.len() as u32 > self.push_size || push.len() % 4 != 0 {
            return Err(Error::Value(format!("Invalid push buffer size ({}): must be a multiple of 4 and no more than {}", push.len(), self.push_size)));
        }
        Ok(())
    }

    fn keep(&self) -> Vec<Arc<dyn std::any::Any + Send + Sync>> {
        let mut v: Vec<Arc<dyn std::any::Any + Send + Sync>> = vec![Arc::new(self.inner.clone())];
        v.extend(self.keep_alive.lock().unwrap().iter().map(|r| Arc::new(r.clone()) as Arc<dyn std::any::Any + Send + Sync>));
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
        self.check_push(push)?;
        let fence = self.inner.draw_submit(vertex_count, instance_count, first_vertex, first_instance, push)?;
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
        self.check_push(push)?;
        indirect.validate()?;
        let fence = self.inner.draw_indirect_submit(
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
        let fence = self.inner.clear_submit(color, 1.0)?;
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
        self.inner.bind(class, index, r.backend_impl())?;
        self.keep_alive.lock().unwrap().push(r.backend_impl().clone());
        Ok(())
    }
}
