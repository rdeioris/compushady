//! Render passes of command lists (spec docs/superpowers/specs/2026-11-28-render-passes-design.md §3.2, §4).

use std::sync::Arc;

use crate::backend::{Op, RasterizerImpl, RecordedBindings, ResourceImpl};
use crate::tracker::{KeyMap, ResourceKey, Sub, Use};
use crate::{Error, Format, Result, Texture};

/// Size of the arguments of one indexed indirect draw: 5 x u32 (index count, instance count,
/// first index, base vertex (i32), first instance), the layout of `D3D12_DRAW_INDEXED_ARGUMENTS`,
/// `VkDrawIndexedIndirectCommand`, `MTLDrawIndexedPrimitivesIndirectArguments` and WebGPU's
/// `drawIndexedIndirect`.
pub const DRAW_INDEXED_INDIRECT_ARGS_SIZE: u32 = 20;

/// What a render pass does with a target's contents when it begins.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Load<T> {
    /// Keep them.
    Load,
    /// Replace them with this value.
    Clear(T),
    /// They are undefined (the pass overwrites them). WebGPU clears to zero.
    DontCare,
}

/// A colour target of a render pass (`SV_Target0..` in order).
#[derive(Clone, Copy)]
pub struct ColorTarget<'a> {
    /// A 2D texture, or a view of one mip and one slice of one. Every target of a pass has the
    /// same sample count ([`TextureDesc::samples`](crate::TextureDesc::samples)).
    pub view: &'a Texture,
    pub load: Load<[f32; 4]>,
    /// Keep what the pass drew (otherwise the contents are undefined after it).
    pub store: bool,
    /// Resolve the pass's samples into this texture as the pass ends: a texture of one sample
    /// with the target's format, size and slices (the rules of
    /// [`Resource::resolve_to`](crate::Resource::resolve_to)). With `store: false` a tiler
    /// (Mali, Adreno, Apple) never writes the samples to memory: it averages them in tile
    /// memory. Backends that cannot resolve in the pass store the target and resolve after it.
    /// An integer target resolves to each pixel's sample zero, where
    /// [`Device::resolves_integer_in_pass`](crate::Device::resolves_integer_in_pass).
    pub resolve: Option<&'a Texture>,
}

impl<'a> ColorTarget<'a> {
    /// A colour target with no resolve.
    pub fn new(view: &'a Texture, load: Load<[f32; 4]>, store: bool) -> Self {
        Self { view, load, store, resolve: None }
    }
}

/// The depth target of a render pass.
#[derive(Clone, Copy)]
pub struct DepthTarget<'a> {
    /// A 2D texture with a depth format, or a view of one mip and one slice of one.
    pub view: &'a Texture,
    pub load: Load<f32>,
    pub store: bool,
    /// `Clear(v)` clears the stencil plane and `Load` keeps it; `DontCare` (default with `new`)
    /// leaves it undefined. Any value other than `DontCare` needs a depth-stencil format (spec
    /// §10.1). Stencil is always stored.
    pub stencil: Load<u8>,
    /// Resolve the depth into this texture as the pass ends: each pixel's sample zero (the
    /// depth there, not an average), into a one-sample texture of the target's format, size
    /// and slices. Only where [`Device::resolves_depth_in_pass`](crate::Device::resolves_depth_in_pass);
    /// the stencil is not resolved. With `store: false` a tiler never writes the samples.
    pub resolve: Option<&'a Texture>,
}

impl<'a> DepthTarget<'a> {
    /// A depth target that leaves the stencil plane undefined (`stencil: Load::DontCare`) and
    /// resolves nothing.
    pub fn new(view: &'a Texture, load: Load<f32>, store: bool) -> Self {
        Self { view, load, store, stencil: Load::DontCare, resolve: None }
    }
}

/// The targets of [`CommandList::begin_render`](crate::CommandList::begin_render): up to 8
/// colour targets and an optional depth target, all of the same size.
#[derive(Clone, Copy, Default)]
pub struct RenderPassDesc<'a> {
    pub color: &'a [ColorTarget<'a>],
    pub depth: Option<DepthTarget<'a>>,
}

/// A viewport in pixels, with its depth range (within 0..=1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

/// A scissor rectangle in pixels (inside the targets).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// The format of a vertex attribute ([`VertexAttribute`]): what the shader's input reads from
/// the vertex buffer. Floats, normalized and float16 formats arrive as `f32` vectors (a missing
/// `y`, `z` is 0 and `w` is 1); the integer formats as `u32`/`i32` vectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttributeFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Float16x2,
    Float16x4,
    Snorm16x2,
    Snorm16x4,
    Unorm16x2,
    Unorm16x4,
    Snorm8x4,
    Unorm8x4,
    Uint8x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
    Sint32,
    Sint32x2,
    Sint32x3,
    Sint32x4,
}

impl AttributeFormat {
    /// Bytes of one attribute.
    pub fn size(self) -> u32 {
        use AttributeFormat as F;
        match self {
            F::Float16x2 | F::Snorm16x2 | F::Unorm16x2 | F::Snorm8x4 | F::Unorm8x4 | F::Uint8x4 | F::Float32 | F::Uint32 | F::Sint32 => 4,
            F::Float32x2 | F::Float16x4 | F::Snorm16x4 | F::Unorm16x4 | F::Uint32x2 | F::Sint32x2 => 8,
            F::Float32x3 | F::Uint32x3 | F::Sint32x3 => 12,
            F::Float32x4 | F::Uint32x4 | F::Sint32x4 => 16,
        }
    }
}

/// One input of a vertex shader (`@location(location)` in WGSL, `layout(location = ...)` in
/// SPIR-V), read at `offset` bytes into each vertex (or instance) of its buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: AttributeFormat,
    pub offset: u32,
}

/// A vertex buffer slot of a [`RasterizerDesc`](crate::RasterizerDesc): `stride` bytes from one
/// vertex to the next (or one instance to the next, `per_instance`), and the attributes read from
/// it. The buffer itself is bound in a render pass with
/// [`CommandList::set_vertex_buffer`](crate::CommandList::set_vertex_buffer). Fed by the GPU's
/// own vertex fetch, which on tilers (Mali, Adreno, PowerVR) is much cheaper than reading the
/// vertices from a storage buffer in the shader.
#[derive(Clone, Copy, Debug, Default)]
pub struct VertexBufferLayout<'a> {
    pub stride: u32,
    pub per_instance: bool,
    pub attributes: &'a [VertexAttribute],
}

/// A [`VertexBufferLayout`] the pipeline keeps.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct VertexSlot {
    pub stride: u32,
    pub per_instance: bool,
    pub attributes: Vec<VertexAttribute>,
}

/// The type of the indices of an index buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IndexFormat {
    U16,
    U32,
}

impl IndexFormat {
    /// Bytes per index.
    pub fn size(self) -> u64 {
        match self {
            Self::U16 => 2,
            Self::U32 => 4,
        }
    }
}

/// The dynamic constant-buffer offsets of one operation (`CommandList::set_dynamic_offsets`),
/// by value: up to `MAX_DYNAMIC_CBV`, so a draw buffered in a pass keeps its own without an
/// allocation.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub(crate) struct DynamicOffsets {
    len: u8,
    values: [u32; crate::MAX_DYNAMIC_CBV],
}

impl DynamicOffsets {
    /// `offsets` (at most `MAX_DYNAMIC_CBV`, checked by `set_dynamic_offsets`).
    pub fn new(offsets: &[u32]) -> Self {
        let mut values = [0; crate::MAX_DYNAMIC_CBV];
        values[..offsets.len()].copy_from_slice(offsets);
        Self { len: offsets.len() as u8, values }
    }

    pub fn as_slice(&self) -> &[u32] {
        &self.values[..self.len as usize]
    }
}

/// A command of an open pass, owned: it is buffered until `end_render`, but for a backend that
/// takes passes directly (`OpenPass::direct`).
pub(crate) enum PassCommand {
    SetViewport(Viewport),
    SetScissor(Rect),
    SetBlendConstant([f32; 4]),
    SetDepthBounds(f32, f32),
    BeginQuery { queries: Arc<dyn crate::backend::QueriesImpl>, index: u32 },
    EndQuery { queries: Arc<dyn crate::backend::QueriesImpl>, index: u32, views: u32 },
    SetShadingRate(crate::ShadingRate),
    SetIndexBuffer { buffer: Arc<dyn ResourceImpl>, offset: u64, format: IndexFormat },
    SetVertexBuffer { slot: u32, buffer: Arc<dyn ResourceImpl>, offset: u64 },
    Draw { pipeline: u32, bindings: u32, offsets: DynamicOffsets, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32, push: Vec<u8> },
    DrawIndirect { pipeline: u32, bindings: u32, offsets: DynamicOffsets, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
    DrawIndexed { pipeline: u32, bindings: u32, offsets: DynamicOffsets, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32, push: Vec<u8> },
    DrawIndexedIndirect { pipeline: u32, bindings: u32, offsets: DynamicOffsets, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
    DispatchMesh { pipeline: u32, bindings: u32, offsets: DynamicOffsets, groups: [u32; 3], push: Vec<u8> },
    DispatchMeshIndirect { pipeline: u32, bindings: u32, offsets: DynamicOffsets, args: Arc<dyn ResourceImpl>, offset: u64, draw_count: u32, stride: u32, count: Option<(Arc<dyn ResourceImpl>, u64)>, push: Vec<u8> },
    /// A debug group event, with its device-wide number.
    Group { seq: u32, event: crate::groups::GroupEvent },
}

impl PassCommand {
    /// The command as the backend records it.
    /// `pass` holds the pipelines and binding versions the command's indices name.
    pub fn op<'a>(&'a self, pass: &'a OpenPass) -> Op<'a> {
        match self {
            Self::SetViewport(v) => Op::SetViewport(*v),
            Self::SetScissor(r) => Op::SetScissor(*r),
            Self::SetBlendConstant(c) => Op::SetBlendConstant(*c),
            Self::SetDepthBounds(min, max) => Op::SetDepthBounds(*min, *max),
            Self::BeginQuery { queries, index } => Op::BeginQuery { queries: &**queries, index: *index },
            Self::EndQuery { queries, index, views } => Op::EndQuery { queries: &**queries, index: *index, views: *views },
            Self::SetShadingRate(r) => Op::SetShadingRate(*r),
            Self::SetIndexBuffer { buffer, offset, format } => Op::SetIndexBuffer { buffer: &**buffer, offset: *offset, format: *format },
            Self::SetVertexBuffer { slot, buffer, offset } => Op::SetVertexBuffer { slot: *slot, buffer: &**buffer, offset: *offset },
            Self::Draw { pipeline, bindings, offsets, vertices, instances, first_vertex, first_instance, push } => {
                Op::Draw { pipeline: pass.pipeline(*pipeline), bindings: pass.bindings(*bindings), offsets: offsets.as_slice(), vertices: *vertices, instances: *instances, first_vertex: *first_vertex, first_instance: *first_instance, push }
            }
            Self::DrawIndirect { pipeline, bindings, offsets, args, offset, draw_count, stride, count: c, push } => {
                Op::DrawIndirect { pipeline: pass.pipeline(*pipeline), bindings: pass.bindings(*bindings), offsets: offsets.as_slice(), args: &**args, offset: *offset, draw_count: *draw_count, stride: *stride, count: count(c), push }
            }
            Self::DrawIndexed { pipeline, bindings, offsets, indices, instances, first_index, base_vertex, first_instance, push } => Op::DrawIndexed {
                pipeline: pass.pipeline(*pipeline),
                bindings: pass.bindings(*bindings),
                offsets: offsets.as_slice(),
                indices: *indices,
                instances: *instances,
                first_index: *first_index,
                base_vertex: *base_vertex,
                first_instance: *first_instance,
                push,
            },
            Self::DrawIndexedIndirect { pipeline, bindings, offsets, args, offset, draw_count, stride, count: c, push } => {
                Op::DrawIndexedIndirect { pipeline: pass.pipeline(*pipeline), bindings: pass.bindings(*bindings), offsets: offsets.as_slice(), args: &**args, offset: *offset, draw_count: *draw_count, stride: *stride, count: count(c), push }
            }
            Self::DispatchMesh { pipeline, bindings, offsets, groups, push } => Op::DispatchMesh { pipeline: pass.pipeline(*pipeline), bindings: pass.bindings(*bindings), offsets: offsets.as_slice(), groups: *groups, push },
            Self::DispatchMeshIndirect { pipeline, bindings, offsets, args, offset, draw_count, stride, count: c, push } => {
                Op::DispatchMeshIndirect { pipeline: pass.pipeline(*pipeline), bindings: pass.bindings(*bindings), offsets: offsets.as_slice(), args: &**args, offset: *offset, draw_count: *draw_count, stride: *stride, count: count(c), push }
            }
            Self::Group { .. } => unreachable!("flush_pass sends groups to debug_group"),
        }
    }
}

fn count(c: &Option<(Arc<dyn ResourceImpl>, u64)>) -> Option<(&dyn ResourceImpl, u64)> {
    c.as_ref().map(|(r, o)| (&**r, *o))
}

/// A pass between `begin_render` and `end_render`: its targets, the commands recorded so far
/// and the merged uses of all of them (spec §4: their barriers all go before the pass).
pub(crate) struct OpenPass {
    /// (view, load, store, resolve in the pass) of each colour target.
    pub color: Vec<(Arc<dyn ResourceImpl>, Load<[f32; 4]>, bool, Option<Arc<dyn ResourceImpl>>)>,
    /// The resolves a backend does not do in the pass: (target, destination), recorded as
    /// resolves after it ends (their targets stored).
    pub resolves_after: Vec<(Texture, Texture)>,
    /// (view, load, store, stencil load, resolve in the pass) of the depth target.
    pub depth: Option<(Arc<dyn ResourceImpl>, Load<f32>, bool, Load<u8>, Option<Arc<dyn ResourceImpl>>)>,
    /// Colour formats in order, and the depth format.
    pub formats: (Vec<Format>, Option<Format>),
    pub size: (u32, u32),
    /// Samples per pixel of the targets.
    pub samples: u32,
    /// The views of the pass: the slices of its targets (1: no multiview).
    pub views: u32,
    /// The index buffer bound by `set_index_buffer`: (format, offset, buffer size).
    pub index: Option<(IndexFormat, u64, u64)>,
    /// The vertex buffers bound by `set_vertex_buffer`, by slot: (offset, buffer size).
    pub vertex: Vec<Option<(u64, u64)>>,
    /// A draw reaches resources the tracker cannot see (a heap or bindless slots) without a
    /// declaration (`CommandList::heap_accesses`).
    pub untracked: bool,
    /// A draw on a heap or bindless pipeline has a declaration: its declared uses are among
    /// the pass's, so they get their barriers before the pass begins.
    pub declared: bool,
    /// The shading rate image of the pass (`CommandList::set_shading_rate_image`).
    pub shading_rate_image: Option<Arc<dyn ResourceImpl>>,
    /// The density map of the pass (`CommandList::set_density_map`).
    pub density_map: Option<Arc<dyn ResourceImpl>>,
    /// `CommandList::set_shading_rate` was called in the pass.
    pub shading_rate_set: bool,
    /// A draw or mesh dispatch was recorded in the pass.
    pub drawn: bool,
    /// The queries open now: (set, index, kind).
    pub queries_open: Vec<(usize, u32, crate::QueryKind)>,
    /// Every query begun in the pass: (set, index).
    pub queries_begun: Vec<(usize, u32)>,
    pub commands: Vec<PassCommand>,
    /// The commands went to the backend as they were made
    /// (`CommandListImpl::direct_passes`): `commands` stays empty.
    pub direct: bool,
    /// The pipeline (its address) and bindings stamp of the last draw, when a draw repeating
    /// them has nothing more to check or to keep: no storage writes, no acceleration
    /// structures, nothing untracked, no dynamic offsets.
    pub repeats: Option<(usize, u64)>,
    /// The distinct pipelines and binding versions of the commands, which name them by index:
    /// a draw repeating the last ones copies no `Arc` (the list holds them all anyway).
    pipelines: Vec<Arc<dyn RasterizerImpl>>,
    binding_versions: Vec<RecordedBindings>,
    uses: Vec<Use>,
    /// The entries of `uses` of each resource: the first and the last, chained by `next_use`
    /// (`NO_USE` ends a chain). A pass over hundreds of parts, each with buffers of its own,
    /// has as many entries, looked up at every buffer set.
    by_key: KeyMap<ResourceKey, (u32, u32)>,
    next_use: Vec<u32>,
    /// The last command's uses, once merged: a draw repeating them, reads only, changes
    /// nothing in `uses` (reads merge into themselves), so it is not scanned again.
    last: Vec<Use>,
}

/// The end of a chain of `OpenPass::next_use`.
const NO_USE: u32 = u32::MAX;

impl OpenPass {
    pub fn new(
        color: Vec<(Arc<dyn ResourceImpl>, Load<[f32; 4]>, bool, Option<Arc<dyn ResourceImpl>>)>,
        depth: Option<(Arc<dyn ResourceImpl>, Load<f32>, bool, Load<u8>, Option<Arc<dyn ResourceImpl>>)>,
        formats: (Vec<Format>, Option<Format>),
        size: (u32, u32),
        target_uses: Vec<Use>,
    ) -> Self {
        let mut pass = Self { color, resolves_after: Vec::new(), depth, formats, size, samples: 1, views: 1, index: None, vertex: Vec::new(), untracked: false, declared: false, shading_rate_image: None, density_map: None, shading_rate_set: false, drawn: false, queries_open: Vec::new(), queries_begun: Vec::new(), commands: Vec::new(), direct: false, repeats: None, pipelines: Vec::new(), binding_versions: Vec::new(), uses: Vec::new(), by_key: Default::default(), next_use: Vec::new(), last: Vec::new() };
        for u in target_uses {
            pass.push_use(u);
        }
        pass
    }

    fn push_use(&mut self, u: Use) {
        let i = self.uses.len() as u32;
        match self.by_key.get_mut(&u.key) {
            Some((_, last)) => {
                self.next_use[*last as usize] = i;
                *last = i;
            }
            None => {
                self.by_key.insert(u.key, (i, i));
            }
        }
        self.uses.push(u);
        self.next_use.push(NO_USE);
    }

    /// The first entry of `uses` of resource `key` that `is` accepts.
    fn find_use(&self, key: ResourceKey, is: impl Fn(&Use) -> bool) -> Option<usize> {
        let mut at = self.by_key.get(&key)?.0;
        while at != NO_USE {
            if is(&self.uses[at as usize]) {
                return Some(at as usize);
            }
            at = self.next_use[at as usize];
        }
        None
    }

    /// The index of `p` among the pass's pipelines, added if it is not the last one.
    pub fn intern_pipeline(&mut self, p: &Arc<dyn RasterizerImpl>) -> u32 {
        if !self.pipelines.last().is_some_and(|l| Arc::ptr_eq(l, p)) {
            self.pipelines.push(p.clone());
        }
        (self.pipelines.len() - 1) as u32
    }

    /// The index of `b` among the pass's binding versions, added if it is not the last one.
    pub fn intern_bindings(&mut self, b: &RecordedBindings) -> u32 {
        if !self.binding_versions.last().is_some_and(|l| Arc::as_ptr(l) as *const () == Arc::as_ptr(b) as *const ()) {
            self.binding_versions.push(b.clone());
        }
        (self.binding_versions.len() - 1) as u32
    }

    /// The last pipeline and binding version interned.
    pub fn last_interned(&self) -> (u32, u32) {
        ((self.pipelines.len() - 1) as u32, (self.binding_versions.len() - 1) as u32)
    }

    pub fn pipeline(&self, i: u32) -> &Arc<dyn RasterizerImpl> {
        &self.pipelines[i as usize]
    }

    pub fn bindings(&self, i: u32) -> &RecordedBindings {
        &self.binding_versions[i as usize]
    }

    /// Merge one command's uses into the pass. A use that would need a barrier against an
    /// earlier use in the pass (a write on either side: a storage write, or a read of one of
    /// the pass's targets) cannot be honoured inside a pass: `Error::Value`. Reads merge their
    /// kinds and stages, as the reads of one operation do (`Access::merge_reads`): the whole
    /// pass reaches the tracker as one operation. Everything is checked before anything is
    /// merged, so a refused command leaves the pass unchanged.
    pub fn add_uses(&mut self, uses: &[Use]) -> Result<()> {
        let same = |a: &Use, b: &Use| a.key == b.key && a.sub == b.sub && a.subs == b.subs && a.state == b.state;
        if !uses.is_empty() && uses.len() == self.last.len() && uses.iter().zip(&self.last).all(|(a, b)| same(a, b) && !a.state.access.writes()) {
            return Ok(());
        }
        self.merge_uses(uses)?;
        self.last.clear();
        self.last.extend_from_slice(uses);
        Ok(())
    }

    /// `add_uses` for a buffer set between the draws: `last` stays the last draw's, still merged
    /// (nothing leaves `uses`), so a draw changing only its buffers is not scanned again.
    pub fn add_buffer_use(&mut self, u: Use) -> Result<()> {
        self.merge_uses(std::slice::from_ref(&u))
    }

    fn merge_uses(&mut self, uses: &[Use]) -> Result<()> {
        for u in uses {
            if let Some(e) = self.find_use(u.key, |e| overlaps(e.sub, u.sub) && (e.state.access.writes() || u.state.access.writes())) {
                let e = &self.uses[e];
                return Err(Error::Value(format!(
                    "a resource used as {:?} earlier in this render pass is used as {:?}: that needs a barrier, which cannot be recorded inside a pass (end the pass first)",
                    e.state.access, u.state.access
                )));
            }
        }
        for u in uses {
            match self.find_use(u.key, |e| e.sub == u.sub) {
                Some(i) => {
                    let e = &mut self.uses[i];
                    e.state.access = e.state.access.merge_reads(u.state.access);
                    e.state.stages = e.state.stages.union(u.state.stages);
                }
                None => self.push_use(u.clone()),
            }
        }
        Ok(())
    }

    pub fn uses(&self) -> &[Use] {
        &self.uses
    }
}

/// Two subresources of one resource overlap (a whole resource overlaps each of its subresources).
/// Every pair is spelled out, with no catch-all: a new `Sub` kind must decide here.
pub(crate) fn overlaps(a: Sub, b: Sub) -> bool {
    match (a, b) {
        (Sub::Sub(x), Sub::Sub(y)) => x == y,
        (Sub::Whole, Sub::Whole) | (Sub::Whole, Sub::Sub(_)) | (Sub::Sub(_), Sub::Whole) => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tracker::{Access, ResourceKey, Stages, State};

    fn u(key: ResourceKey, access: Access) -> Use {
        Use { key, sub: Sub::Whole, subs: 1, state: State::new(access, Stages::GRAPHICS) }
    }

    fn pass() -> OpenPass {
        OpenPass::new(Vec::new(), None, (vec![Format::R8G8B8A8_UNORM], None), (16, 16), vec![u(100, Access::ColorTarget)])
    }

    #[test]
    fn reads_merge() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::ShaderRead)]).unwrap();
        p.add_uses(&[u(1, Access::ShaderRead), u(2, Access::Index)]).unwrap();
        assert_eq!(p.uses().len(), 3);
    }

    #[test]
    fn reads_of_different_kinds_merge_into_one_use() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::ShaderRead)]).unwrap();
        p.add_uses(&[u(1, Access::ShaderRead.merge_reads(Access::Constant))]).unwrap();
        let mut index = u(1, Access::Index);
        index.state.stages = Stages::INDEX;
        p.add_uses(&[index]).unwrap();
        assert_eq!(p.uses().len(), 2);
        let merged = p.uses()[1].state;
        assert_eq!(merged.access.kinds().collect::<Vec<_>>(), [Access::ShaderRead, Access::Constant, Access::Index]);
        assert_eq!(merged.stages, Stages::GRAPHICS.union(Stages::INDEX));
    }

    #[test]
    fn storage_twice_is_refused() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(matches!(p.add_uses(&[u(1, Access::Storage)]), Err(Error::Value(_))));
    }

    #[test]
    fn read_after_storage_is_refused() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(matches!(p.add_uses(&[u(1, Access::ShaderRead)]), Err(Error::Value(_))));
    }

    #[test]
    fn storage_after_read_is_refused() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::ShaderRead)]).unwrap();
        assert!(matches!(p.add_uses(&[u(1, Access::Storage)]), Err(Error::Value(_))));
    }

    #[test]
    fn sampling_a_target_of_the_pass_is_refused() {
        let mut p = pass();
        assert!(matches!(p.add_uses(&[u(100, Access::ShaderRead)]), Err(Error::Value(_))));
    }

    #[test]
    fn a_refused_command_changes_nothing() {
        let mut p = pass();
        p.add_uses(&[u(1, Access::Storage)]).unwrap();
        assert!(p.add_uses(&[u(2, Access::ShaderRead), u(1, Access::ShaderRead)]).is_err());
        assert_eq!(p.uses().len(), 2);
    }

    #[test]
    fn a_buffer_set_between_draws_merges_and_still_conflicts() {
        let mut p = pass();
        let draw = [u(1, Access::ShaderRead), u(2, Access::Constant)];
        p.add_uses(&draw).unwrap();
        for key in 1000..1400 {
            p.add_buffer_use(u(key, Access::Vertex)).unwrap();
            p.add_buffer_use(u(key, Access::Index)).unwrap();
            p.add_uses(&draw).unwrap();
        }
        // The target, the draw's two, and one per buffer, in the order they came.
        assert_eq!(p.uses().iter().map(|u| u.key).collect::<Vec<_>>(), [100, 1, 2].into_iter().chain(1000..1400).collect::<Vec<_>>());
        assert_eq!(p.uses()[3].state.access.kinds().collect::<Vec<_>>().len(), 2);
        // A buffer read by a draw joins its kinds; a written one, or a target, is refused.
        p.add_buffer_use(u(1, Access::Vertex)).unwrap();
        assert_eq!(p.uses()[1].state.access.kinds().count(), 2);
        p.add_uses(&[u(500, Access::Storage)]).unwrap();
        assert!(p.add_buffer_use(u(500, Access::Vertex)).is_err());
        assert!(p.add_buffer_use(u(100, Access::Vertex)).is_err());
        assert!(p.add_uses(&[u(1399, Access::Storage)]).is_err());
    }

    #[test]
    fn different_mips_do_not_conflict() {
        let mut p = pass();
        let mut a = u(1, Access::Storage);
        a.sub = Sub::Sub(0);
        let mut b = u(1, Access::ShaderRead);
        b.sub = Sub::Sub(1);
        p.add_uses(&[a]).unwrap();
        p.add_uses(&[b]).unwrap();
        // The whole texture overlaps the written mip.
        assert!(p.add_uses(&[u(1, Access::ShaderRead)]).is_err());
    }

    #[test]
    fn index_format_sizes() {
        assert_eq!((IndexFormat::U16.size(), IndexFormat::U32.size()), (2, 4));
    }
}
