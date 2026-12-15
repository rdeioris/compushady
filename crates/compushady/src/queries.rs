//! Occlusion and pipeline statistics queries: counters of what the draws between
//! `CommandList::begin_query` and `end_query` did, resolved into buffers.

use std::sync::Arc;

use crate::backend::QueriesImpl;
use crate::timestamps::Written;
use crate::{Device, Error, Result};

/// What a set of queries counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryKind {
    /// The samples of the draws that passed the depth and stencil tests: one little-endian
    /// u64 a query. 0 means nothing of the draws was visible. Where the device does not count
    /// precisely (Vulkan without `occlusionQueryPrecise`) any value other than 0 means "some".
    Occlusion,
    /// What the pipeline ran for the draws: a [`PipelineStatistics`] a query.
    PipelineStatistics,
}

impl QueryKind {
    /// Bytes one query resolves to.
    pub const fn result_size(self) -> u64 {
        match self {
            QueryKind::Occlusion => 8,
            QueryKind::PipelineStatistics => PipelineStatistics::SIZE,
        }
    }
}

/// The result of one [`QueryKind::PipelineStatistics`] query: eleven little-endian u64 counters
/// in this order (the layout of `D3D12_QUERY_DATA_PIPELINE_STATISTICS`, and of Vulkan's
/// statistics with every counter on). Counts are the device's own: implementations differ in
/// how many times they run a shader for the same draw.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineStatistics {
    pub input_vertices: u64,
    pub input_primitives: u64,
    pub vertex_invocations: u64,
    pub geometry_invocations: u64,
    pub geometry_primitives: u64,
    /// Primitives that reached clipping, and those it produced.
    pub clip_invocations: u64,
    pub clip_primitives: u64,
    pub pixel_invocations: u64,
    /// Hull (tessellation control) shader patches.
    pub hull_invocations: u64,
    /// Domain (tessellation evaluation) shader invocations.
    pub domain_invocations: u64,
    pub compute_invocations: u64,
}

impl PipelineStatistics {
    pub const SIZE: u64 = 88;

    /// The statistics in the first [`SIZE`](Self::SIZE) bytes of `bytes` (`None`: too few).
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let bytes = bytes.get(..Self::SIZE as usize)?;
        let mut w = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().expect("8 bytes")));
        let mut next = || w.next().expect("11 words");
        Some(Self {
            input_vertices: next(),
            input_primitives: next(),
            vertex_invocations: next(),
            geometry_invocations: next(),
            geometry_primitives: next(),
            clip_invocations: next(),
            clip_primitives: next(),
            pixel_invocations: next(),
            hull_invocations: next(),
            domain_invocations: next(),
            compute_invocations: next(),
        })
    }
}

/// `count()` queries of one kind ([`Device::create_queries`]).
///
/// A query counts the draws between [`CommandList::begin_query`](crate::CommandList::begin_query)
/// and [`end_query`](crate::CommandList::end_query) in one render pass, and
/// [`CommandList::resolve_queries`](crate::CommandList::resolve_queries) writes results into a
/// buffer. A resolve reads queries written earlier in its own list or by a list already
/// submitted. Main command lists only.
#[derive(Clone)]
pub struct Queries {
    pub(crate) inner: Arc<dyn QueriesImpl>,
    kind: QueryKind,
    count: u32,
    pub(crate) device: Device,
    /// The queries a submitted list wrote.
    pub(crate) written: Arc<Written>,
}

impl Queries {
    pub fn kind(&self) -> QueryKind {
        self.kind
    }

    pub fn count(&self) -> u32 {
        self.count
    }

    /// Name the object for capture tools and validation messages.
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }
}

impl Device {
    /// `count` queries of `kind`. `Error::Unsupported` without
    /// [`Capabilities::occlusion_queries`](crate::Capabilities::occlusion_queries) or
    /// [`Capabilities::pipeline_statistics`](crate::Capabilities::pipeline_statistics).
    pub fn create_queries(&self, kind: QueryKind, count: u32) -> Result<Queries> {
        self.alive()?;
        let caps = self.capabilities();
        let supported = match kind {
            QueryKind::Occlusion => caps.occlusion_queries,
            QueryKind::PipelineStatistics => caps.pipeline_statistics,
        };
        if !supported {
            return Err(Error::Unsupported(format!("{kind:?} queries on this {} device", self.backend().name())));
        }
        if count == 0 {
            return Err(Error::Value("a set of queries needs at least one".into()));
        }
        let inner = self.observe(self.inner.create_queries(kind, count))?;
        Ok(Queries { inner, kind, count, device: self.clone(), written: Written::new(self, count) })
    }
}
