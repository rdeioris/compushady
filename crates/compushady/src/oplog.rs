//! The operation log of a reusable command list (spec
//! docs/superpowers/specs/2026-12-02-reusable-command-lists-design.md §5.1): every recording call
//! of the list, with owned copies of its arguments and the bindings snapshot it recorded, so that
//! the list can be recorded again into a fresh one-shot list (`replay`) through the same code.

use std::ops::Range;
use std::sync::Arc;

use crate::backend::{ComputeImpl, RasterizerImpl, RayTracerImpl, SamplerImpl};
use crate::bindings::Snapshot;
use crate::raster_state::RasterState;
use crate::{
    Blas, BlasGeometry, Buffer, BuildMode, Cluster, ClusterIndexFormat, ClusterInput, ClusterRefs, Clusters, CommandList, Compute, CopyRegion, DepthTarget, DescriptorHeap, DispatchMeshIndirect, DrawIndirect, HeapAccess, IndexFormat, InstanceFlags, Load, Rasterizer, RayTracer, Rect,
    RenderPassDesc, Resource, Result, Texture, TimestampQueries, Tlas, TlasInstance, TlasInstances, Viewport,
};

/// An owned [`ClusterRefs`].
pub(crate) enum LoggedRefs {
    Slots(Vec<u32>),
    Addresses { buffer: Buffer, offset: u64, count: u32 },
}

/// What recording reads of a pipeline, borrowed from the pipeline or from a log entry.
pub(crate) struct PipeRef<'a, T: ?Sized> {
    pub inner: &'a Arc<T>,
    pub samplers: &'a [Arc<dyn SamplerImpl>],
    pub heap: Option<&'a DescriptorHeap>,
    /// Bindless slots per class (0: classic binding; always 0 for ray tracing pipelines).
    pub bindless: u32,
    /// The window sizes of its dynamic constant buffers (empty: none).
    pub dynamic_cbv: &'a [u32],
}

impl<T: ?Sized> Clone for PipeRef<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: ?Sized> Copy for PipeRef<'_, T> {}

impl<T: ?Sized> PipeRef<'_, T> {
    /// The pipeline reaches resources the tracker cannot see (a heap or bindless slots).
    pub fn untracked(&self) -> bool {
        self.heap.is_some() || self.bindless > 0
    }
}

/// `PipeRef`, owned by a log entry.
pub(crate) struct Pipe<T: ?Sized> {
    inner: Arc<T>,
    samplers: Vec<Arc<dyn SamplerImpl>>,
    heap: Option<DescriptorHeap>,
    bindless: u32,
    dynamic_cbv: Vec<u32>,
}

impl<T: ?Sized> Pipe<T> {
    fn of(p: PipeRef<'_, T>) -> Self {
        Self { inner: p.inner.clone(), samplers: p.samplers.to_vec(), heap: p.heap.cloned(), bindless: p.bindless, dynamic_cbv: p.dynamic_cbv.to_vec() }
    }

    fn as_ref(&self) -> PipeRef<'_, T> {
        PipeRef { inner: &self.inner, samplers: &self.samplers, heap: self.heap.as_ref(), bindless: self.bindless, dynamic_cbv: &self.dynamic_cbv }
    }
}

/// What recording reads of a graphics pipeline: `PipeRef`, its formats and its baked targets.
#[derive(Clone, Copy)]
pub(crate) struct RasterRef<'a> {
    pub pipe: PipeRef<'a, dyn RasterizerImpl>,
    pub state: &'a RasterState,
    pub targets: &'a [Texture],
    pub depth_target: Option<&'a Texture>,
}

impl RasterRef<'_> {
    /// The pipeline has no baked targets (only formats): it draws only inside a render pass.
    pub fn formats_only(&self) -> bool {
        self.targets.is_empty() && self.depth_target.is_none()
    }
}

/// `RasterRef`, owned by a log entry.
pub(crate) struct LoggedRaster {
    pipe: Pipe<dyn RasterizerImpl>,
    state: Arc<RasterState>,
    targets: Vec<Texture>,
    depth_target: Option<Texture>,
}

impl LoggedRaster {
    fn as_ref(&self) -> RasterRef<'_> {
        RasterRef { pipe: self.pipe.as_ref(), state: &self.state, targets: &self.targets, depth_target: self.depth_target.as_ref() }
    }
}

impl Compute {
    pub(crate) fn pipe_ref(&self) -> PipeRef<'_, dyn ComputeImpl> {
        PipeRef { inner: &self.inner, samplers: &self._samplers, heap: self.heap.as_ref(), bindless: self.bindless, dynamic_cbv: &self.dynamic_cbv }
    }
}

impl RayTracer {
    pub(crate) fn pipe_ref(&self) -> PipeRef<'_, dyn RayTracerImpl> {
        PipeRef { inner: &self.inner, samplers: &self._samplers, heap: self.heap.as_ref(), bindless: 0, dynamic_cbv: &self.dynamic_cbv }
    }
}

impl Rasterizer {
    pub(crate) fn raster_ref(&self) -> RasterRef<'_> {
        RasterRef {
            pipe: PipeRef { inner: &self.inner, samplers: &self._samplers, heap: self.heap.as_ref(), bindless: self.bindless, dynamic_cbv: &self.dynamic_cbv },
            state: &self.state,
            targets: &self.targets,
            depth_target: self.depth_target.as_ref(),
        }
    }

    fn logged(&self) -> LoggedRaster {
        let r = self.raster_ref();
        LoggedRaster { pipe: Pipe::of(r.pipe), state: self.state.clone(), targets: self.targets.clone(), depth_target: self.depth_target.clone() }
    }
}

/// Indirect arguments, owned: the arguments buffer, its offset, the draw count, the stride and
/// the optional count buffer with its offset.
pub(crate) struct LoggedIndirect {
    args: Resource,
    offset: u64,
    draw_count: u32,
    stride: u32,
    count: Option<(Resource, u64)>,
}

impl LoggedIndirect {
    pub fn draw(i: &DrawIndirect<'_>) -> Self {
        Self { args: i.args.clone(), offset: i.offset, draw_count: i.draw_count, stride: i.stride, count: i.count.map(|(c, o)| (c.clone(), o)) }
    }

    pub fn mesh(i: &DispatchMeshIndirect<'_>) -> Self {
        Self { args: i.args.clone(), offset: i.offset, draw_count: i.draw_count, stride: i.stride, count: i.count.map(|(c, o)| (c.clone(), o)) }
    }

    fn as_draw(&self) -> DrawIndirect<'_> {
        DrawIndirect { args: &self.args, offset: self.offset, draw_count: self.draw_count, stride: self.stride, count: self.count.as_ref().map(|(c, o)| (c, *o)) }
    }

    fn as_mesh(&self) -> DispatchMeshIndirect<'_> {
        DispatchMeshIndirect { args: &self.args, offset: self.offset, draw_count: self.draw_count, stride: self.stride, count: self.count.as_ref().map(|(c, o)| (c, *o)) }
    }
}

/// `BlasGeometry`, owned.
pub(crate) enum LoggedGeometry {
    Triangles { vertices: Buffer, vertex_offset: u64, vertex_stride: u32, vertex_count: u32, indices: Option<Buffer>, index_offset: u64, index_count: u32 },
    Aabbs { aabbs: Buffer, offset: u64, stride: u32, count: u32 },
}

impl LoggedGeometry {
    fn of(g: &BlasGeometry<'_>) -> Self {
        match *g {
            BlasGeometry::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count } => {
                Self::Triangles { vertices: vertices.clone(), vertex_offset, vertex_stride, vertex_count, indices: indices.cloned(), index_offset, index_count }
            }
            BlasGeometry::Aabbs { aabbs, offset, stride, count } => Self::Aabbs { aabbs: aabbs.clone(), offset, stride, count },
        }
    }

    fn as_geometry(&self) -> BlasGeometry<'_> {
        match self {
            Self::Triangles { vertices, vertex_offset, vertex_stride, vertex_count, indices, index_offset, index_count } => BlasGeometry::Triangles {
                vertices,
                vertex_offset: *vertex_offset,
                vertex_stride: *vertex_stride,
                vertex_count: *vertex_count,
                indices: indices.as_ref(),
                index_offset: *index_offset,
                index_count: *index_count,
            },
            Self::Aabbs { aabbs, offset, stride, count } => BlasGeometry::Aabbs { aabbs, offset: *offset, stride: *stride, count: *count },
        }
    }
}

/// `TlasInstance`, owned (it holds its BLAS).
pub(crate) struct LoggedInstance {
    blas: Blas,
    transform: [[f32; 4]; 3],
    id: u32,
    mask: u8,
    hit_group: u32,
    flags: InstanceFlags,
}

/// A render pass description, owned.
pub(crate) struct LoggedPass {
    color: Vec<(Texture, Load<[f32; 4]>, bool, Option<Texture>)>,
    depth: Option<(Texture, Load<f32>, bool, Load<u8>, Option<Texture>)>,
}

impl LoggedPass {
    pub fn of(desc: &RenderPassDesc<'_>) -> Self {
        Self {
            color: desc.color.iter().map(|c| (c.view.clone(), c.load, c.store, c.resolve.cloned())).collect(),
            depth: desc.depth.map(|d| (d.view.clone(), d.load, d.store, d.stencil, d.resolve.cloned())),
        }
    }
}

/// One recording call of a reusable list, with what it recorded (spec §5.1, plan Q10). Each entry
/// is pushed once the call succeeded: a refused call records nothing, and neither does the log.
pub(crate) enum LoggedOp {
    Dispatch { pipe: Pipe<dyn ComputeImpl>, snap: Snapshot, groups: [u32; 3], push: Vec<u8> },
    DispatchIndirect { pipe: Pipe<dyn ComputeImpl>, snap: Snapshot, args: Resource, offset: u64, push: Vec<u8> },
    DispatchRays { pipe: Pipe<dyn RayTracerImpl>, snap: Snapshot, size: [u32; 3], push: Vec<u8> },
    DispatchRaysIndirect { pipe: Pipe<dyn RayTracerImpl>, snap: Snapshot, args: Resource, offset: u64, push: Vec<u8> },
    Draw { raster: LoggedRaster, snap: Snapshot, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: Vec<u8> },
    DrawIndirect { raster: LoggedRaster, snap: Snapshot, indirect: LoggedIndirect, push: Vec<u8> },
    DrawIndexed { raster: LoggedRaster, snap: Snapshot, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: Vec<u8> },
    DrawIndexedIndirect { raster: LoggedRaster, snap: Snapshot, indirect: LoggedIndirect, push: Vec<u8> },
    DispatchMesh { raster: LoggedRaster, snap: Snapshot, groups: [u32; 3], push: Vec<u8> },
    DispatchMeshIndirect { raster: LoggedRaster, snap: Snapshot, indirect: LoggedIndirect, push: Vec<u8> },
    /// `arrays`: the baked-targets pass of a one-shot `Rasterizer` call (`begin_render_baked`).
    BeginRender { pass: LoggedPass, arrays: bool },
    EndRender,
    SetViewport(Viewport),
    SetScissor(Rect),
    SetBlendConstant([f32; 4]),
    SetDepthBounds(f32, f32),
    BeginQuery { queries: crate::Queries, index: u32 },
    EndQuery { queries: crate::Queries, index: u32 },
    ResolveQueries { queries: crate::Queries, range: Range<u32>, buffer: Buffer, offset: u64 },
    SetShadingRate(crate::ShadingRate),
    SetShadingRateImage(Texture),
    SetDensityMap(Texture),
    SetIndexBuffer { buffer: Buffer, offset: u64, format: IndexFormat },
    SetVertexBuffer { slot: u32, buffer: Buffer, offset: u64 },
    Clear { raster: LoggedRaster, color: [f32; 4] },
    Copy { src: Resource, dst: Resource, region: CopyRegion },
    Resolve { src: Resource, dst: Resource },
    BuildBlas { blas: Blas, geometry: Vec<LoggedGeometry>, mode: BuildMode },
    BuildClusters { set: Clusters, first: u32, vertices: Buffer, vertex: (u64, u32), indices: Buffer, index: (u64, ClusterIndexFormat), clusters: Vec<Cluster> },
    BuildClusterBlas { blas: Blas, refs: LoggedRefs },
    BuildMicromap { micromap: crate::Micromap, data: Buffer, data_offset: u64, triangles: Buffer, triangles_offset: u64 },
    BuildTlas { tlas: Tlas, instances: Vec<LoggedInstance>, mode: BuildMode },
    /// The instances object, not what it holds: a replay builds from what it holds then.
    BuildTlasFrom { tlas: Tlas, instances: TlasInstances, mode: BuildMode },
    WriteTlasTransforms { instances: TlasInstances, src: Buffer, offset: u64, first: u32, count: u32 },
    Barrier(Vec<Resource>),
    /// Heap access declarations (`heap_accesses`, `set_heap_accesses`, `clear_heap_accesses`):
    /// a replay declares the same before the same operations.
    HeapAccesses(Vec<(Resource, HeapAccess)>),
    SetHeapAccesses(Vec<(Resource, HeapAccess)>),
    ClearHeapAccesses,
    /// `set_dynamic_offsets`: a replay sets the same before the same operations.
    SetDynamicOffsets(Vec<u32>),
    /// Group events keep the number they were recorded with: a replay reports the same events.
    PushGroup { seq: u32, name: String },
    PopGroup { seq: u32 },
    Marker { seq: u32, name: String },
    WriteTimestamp { queries: TimestampQueries, index: u32 },
    ResolveTimestamps { queries: TimestampQueries, range: Range<u32>, buffer: Buffer, offset: u64 },
}

impl LoggedOp {
    pub fn dispatch(c: &Compute, snap: Snapshot, groups: [u32; 3], push: &[u8]) -> Self {
        Self::Dispatch { pipe: Pipe::of(c.pipe_ref()), snap, groups, push: push.to_vec() }
    }

    pub fn dispatch_indirect(c: &Compute, snap: Snapshot, args: &Resource, offset: u64, push: &[u8]) -> Self {
        Self::DispatchIndirect { pipe: Pipe::of(c.pipe_ref()), snap, args: args.clone(), offset, push: push.to_vec() }
    }

    pub fn dispatch_rays(rt: &RayTracer, snap: Snapshot, size: [u32; 3], push: &[u8]) -> Self {
        Self::DispatchRays { pipe: Pipe::of(rt.pipe_ref()), snap, size, push: push.to_vec() }
    }

    pub fn dispatch_rays_indirect(rt: &RayTracer, snap: Snapshot, args: &Resource, offset: u64, push: &[u8]) -> Self {
        Self::DispatchRaysIndirect { pipe: Pipe::of(rt.pipe_ref()), snap, args: args.clone(), offset, push: push.to_vec() }
    }

    pub fn draw(r: &Rasterizer, snap: Snapshot, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: &[u8]) -> Self {
        Self::Draw { raster: r.logged(), snap, vertices, instances, first_vertex, first_instance, push: push.to_vec() }
    }

    pub fn draw_indirect(r: &Rasterizer, snap: Snapshot, indirect: &DrawIndirect<'_>, push: &[u8]) -> Self {
        Self::DrawIndirect { raster: r.logged(), snap, indirect: LoggedIndirect::draw(indirect), push: push.to_vec() }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw_indexed(r: &Rasterizer, snap: Snapshot, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: &[u8]) -> Self {
        Self::DrawIndexed { raster: r.logged(), snap, indices, instances, first_index, base_vertex, first_instance, push: push.to_vec() }
    }

    pub fn draw_indexed_indirect(r: &Rasterizer, snap: Snapshot, indirect: &DrawIndirect<'_>, push: &[u8]) -> Self {
        Self::DrawIndexedIndirect { raster: r.logged(), snap, indirect: LoggedIndirect::draw(indirect), push: push.to_vec() }
    }

    pub fn dispatch_mesh(r: &Rasterizer, snap: Snapshot, groups: [u32; 3], push: &[u8]) -> Self {
        Self::DispatchMesh { raster: r.logged(), snap, groups, push: push.to_vec() }
    }

    pub fn dispatch_mesh_indirect(r: &Rasterizer, snap: Snapshot, indirect: &DispatchMeshIndirect<'_>, push: &[u8]) -> Self {
        Self::DispatchMeshIndirect { raster: r.logged(), snap, indirect: LoggedIndirect::mesh(indirect), push: push.to_vec() }
    }

    pub fn clear(r: &Rasterizer, color: [f32; 4]) -> Self {
        Self::Clear { raster: r.logged(), color }
    }

    pub fn build_clusters(set: &Clusters, first: u32, input: &ClusterInput<'_>, clusters: &[Cluster]) -> Self {
        Self::BuildClusters {
            set: set.clone(),
            first,
            vertices: input.vertices.clone(),
            vertex: (input.vertex_offset, input.vertex_stride),
            indices: input.indices.clone(),
            index: (input.index_offset, input.index_format),
            clusters: clusters.to_vec(),
        }
    }

    pub fn build_cluster_blas(blas: &Blas, refs: ClusterRefs<'_>) -> Self {
        let refs = match refs {
            ClusterRefs::Slots(slots) => LoggedRefs::Slots(slots.to_vec()),
            ClusterRefs::Addresses { buffer, offset, count } => LoggedRefs::Addresses { buffer: buffer.clone(), offset, count },
        };
        Self::BuildClusterBlas { blas: blas.clone(), refs }
    }

    pub fn build_blas(blas: &Blas, geometry: &[BlasGeometry<'_>], mode: BuildMode) -> Self {
        Self::BuildBlas { blas: blas.clone(), geometry: geometry.iter().map(LoggedGeometry::of).collect(), mode }
    }

    pub fn build_tlas(tlas: &Tlas, instances: &[TlasInstance<'_>], mode: BuildMode) -> Self {
        let instances = instances.iter().map(|i| LoggedInstance { blas: i.blas.clone(), transform: i.transform, id: i.id, mask: i.mask, hit_group: i.hit_group, flags: i.flags }).collect();
        Self::BuildTlas { tlas: tlas.clone(), instances, mode }
    }
}

/// The snapshot source of a logged entry: the recorded snapshot, whatever the pipeline holds now.
fn given(snap: &Snapshot) -> impl Fn() -> Snapshot + '_ {
    || snap.clone()
}

fn borrowed_accesses(uses: &[(Resource, HeapAccess)]) -> Vec<(&Resource, HeapAccess)> {
    uses.iter().map(|(r, a)| (r, *a)).collect()
}

/// Record `log` again into `list` (a fresh one-shot list) through the same code that recorded it
/// (spec §5.1). Validation that depends only on the arguments ran when the entries were logged;
/// what depends on the device (update checks, timestamp slots written since) runs again.
pub(crate) fn replay(list: &mut CommandList, log: &[LoggedOp]) -> Result<()> {
    for op in log {
        match op {
            LoggedOp::Dispatch { pipe, snap, groups, push } => list.dispatch_with(pipe.as_ref(), snap.stamp, &given(snap), *groups, push)?,
            LoggedOp::DispatchIndirect { pipe, snap, args, offset, push } => list.dispatch_indirect_with(pipe.as_ref(), snap.stamp, &given(snap), args, *offset, push)?,
            LoggedOp::DispatchRays { pipe, snap, size, push } => list.dispatch_rays_with(pipe.as_ref(), snap.stamp, &given(snap), *size, push)?,
            LoggedOp::DispatchRaysIndirect { pipe, snap, args, offset, push } => list.dispatch_rays_indirect_with(pipe.as_ref(), snap.stamp, &given(snap), args, *offset, push)?,
            LoggedOp::Draw { raster, snap, vertices, instances, first_vertex, first_instance, push } => {
                list.draw_with(raster.as_ref(), snap.stamp, &given(snap), *vertices, *instances, *first_vertex, *first_instance, push)?
            }
            LoggedOp::DrawIndirect { raster, snap, indirect, push } => list.draw_indirect_with(raster.as_ref(), snap.stamp, &given(snap), indirect.as_draw(), push)?,
            LoggedOp::DrawIndexed { raster, snap, indices, instances, first_index, base_vertex, first_instance, push } => {
                list.draw_indexed_with(raster.as_ref(), snap.stamp, &given(snap), *indices, *instances, *first_index, *base_vertex, *first_instance, push)?
            }
            LoggedOp::DrawIndexedIndirect { raster, snap, indirect, push } => list.draw_indexed_indirect_with(raster.as_ref(), snap.stamp, &given(snap), indirect.as_draw(), push)?,
            LoggedOp::DispatchMesh { raster, snap, groups, push } => list.dispatch_mesh_with(raster.as_ref(), snap.stamp, &given(snap), *groups, push)?,
            LoggedOp::DispatchMeshIndirect { raster, snap, indirect, push } => list.dispatch_mesh_indirect_with(raster.as_ref(), snap.stamp, &given(snap), indirect.as_mesh(), push)?,
            LoggedOp::BeginRender { pass, arrays } => {
                let color: Vec<crate::ColorTarget<'_>> = pass.color.iter().map(|(view, load, store, resolve)| crate::ColorTarget { view, load: *load, store: *store, resolve: resolve.as_ref() }).collect();
                let depth = pass.depth.as_ref().map(|(view, load, store, stencil, resolve)| DepthTarget { view, load: *load, store: *store, stencil: *stencil, resolve: resolve.as_ref() });
                list.begin_render_on(&RenderPassDesc { color: &color, depth }, *arrays)?
            }
            LoggedOp::EndRender => list.end_render()?,
            LoggedOp::SetViewport(v) => list.set_viewport(*v)?,
            LoggedOp::SetScissor(r) => list.set_scissor(*r)?,
            LoggedOp::SetBlendConstant(c) => list.set_blend_constant(*c)?,
            LoggedOp::SetDepthBounds(min, max) => list.set_depth_bounds(*min, *max)?,
            LoggedOp::BeginQuery { queries, index } => list.begin_query(queries, *index)?,
            LoggedOp::EndQuery { queries, index } => list.end_query(queries, *index)?,
            LoggedOp::ResolveQueries { queries, range, buffer, offset } => list.resolve_queries(queries, range.clone(), buffer, *offset)?,
            LoggedOp::SetShadingRate(r) => list.set_shading_rate(*r)?,
            LoggedOp::SetShadingRateImage(image) => list.set_shading_rate_image(image)?,
            LoggedOp::SetDensityMap(map) => list.set_density_map(map)?,
            LoggedOp::SetIndexBuffer { buffer, offset, format } => list.set_index_buffer(buffer, *offset, *format)?,
            LoggedOp::SetVertexBuffer { slot, buffer, offset } => list.set_vertex_buffer(*slot, buffer, *offset)?,
            LoggedOp::Clear { raster, color } => list.clear_with(raster.as_ref(), *color)?,
            LoggedOp::Copy { src, dst, region } => list.copy(src, dst, region)?,
            LoggedOp::Resolve { src, dst } => list.resolve(src, dst)?,
            LoggedOp::BuildBlas { blas, geometry, mode } => {
                let geometry: Vec<BlasGeometry<'_>> = geometry.iter().map(LoggedGeometry::as_geometry).collect();
                list.build_blas(blas, &geometry, *mode)?
            }
            LoggedOp::BuildClusters { set, first, vertices, vertex, indices, index, clusters } => {
                let input = ClusterInput { vertices, vertex_offset: vertex.0, vertex_stride: vertex.1, indices, index_offset: index.0, index_format: index.1 };
                list.build_clusters(set, *first, &input, clusters)?
            }
            LoggedOp::BuildClusterBlas { blas, refs } => {
                let refs = match refs {
                    LoggedRefs::Slots(slots) => ClusterRefs::Slots(slots),
                    LoggedRefs::Addresses { buffer, offset, count } => ClusterRefs::Addresses { buffer, offset: *offset, count: *count },
                };
                list.build_cluster_blas(blas, refs)?
            }
            LoggedOp::BuildMicromap { micromap, data, data_offset, triangles, triangles_offset } => list.build_micromap(micromap, data, *data_offset, triangles, *triangles_offset)?,
            LoggedOp::BuildTlas { tlas, instances, mode } => {
                let instances: Vec<TlasInstance<'_>> =
                    instances.iter().map(|i| TlasInstance { blas: &i.blas, transform: i.transform, id: i.id, mask: i.mask, hit_group: i.hit_group, flags: i.flags }).collect();
                list.build_tlas(tlas, &instances, *mode)?
            }
            LoggedOp::BuildTlasFrom { tlas, instances, mode } => list.build_tlas_from(tlas, instances, *mode)?,
            LoggedOp::WriteTlasTransforms { instances, src, offset, first, count } => list.write_tlas_transforms(instances, src, *offset, *first, *count)?,
            LoggedOp::Barrier(resources) => {
                let resources: Vec<&Resource> = resources.iter().collect();
                list.barrier(&resources)?
            }
            LoggedOp::HeapAccesses(uses) => list.heap_accesses(&borrowed_accesses(uses))?,
            LoggedOp::SetHeapAccesses(uses) => list.set_heap_accesses(&borrowed_accesses(uses))?,
            LoggedOp::ClearHeapAccesses => list.clear_heap_accesses(),
            LoggedOp::SetDynamicOffsets(offsets) => list.set_dynamic_offsets(offsets)?,
            LoggedOp::PushGroup { seq, name } => list.push_group_with(*seq, name),
            LoggedOp::PopGroup { seq } => list.pop_group_with(*seq)?,
            LoggedOp::Marker { seq, name } => list.marker_with(*seq, name),
            LoggedOp::WriteTimestamp { queries, index } => list.write_timestamp(queries, *index)?,
            LoggedOp::ResolveTimestamps { queries, range, buffer, offset } => list.resolve_timestamps(queries, range.clone(), buffer, *offset)?,
        }
    }
    Ok(())
}
