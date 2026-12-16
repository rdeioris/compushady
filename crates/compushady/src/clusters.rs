//! Cluster acceleration structures (`VK_NV_cluster_acceleration_structure`): triangles are built
//! once in small clusters, and a BLAS is then built from any selection of them, at a small part
//! of the cost of a BLAS of triangles. Made for geometry streamed or with levels of detail
//! chosen per cluster.
//!
//! [`Clusters`] is a set of slots, each with room for the largest cluster of the set, so the
//! address of a cluster is known before it is built ([`Clusters::address`]), to the CPU and to
//! shaders. [`CommandList::build_clusters`] builds clusters into slots;
//! [`Device::create_cluster_blas`] makes a [`Blas`] for clusters of one set, and
//! [`CommandList::build_cluster_blas`] builds it from slots, or from addresses a shader wrote.
//! That BLAS goes in TLASes like any other, and rays see nothing new: `PrimitiveIndex` counts
//! the triangles of the cluster, and `GeometryIndex` is [`Cluster::geometry`].
//!
//! Vulkan on the NVIDIA GPUs that have the extension (`Capabilities::cluster_acceleration`);
//! `Error::Unsupported` elsewhere.
//!
//! [`CommandList::build_clusters`]: crate::CommandList::build_clusters
//! [`CommandList::build_cluster_blas`]: crate::CommandList::build_cluster_blas
use std::sync::{Arc, Mutex};

use crate::backend::ResourceImpl;
use crate::{Blas, Buffer, BuildPreference, Device, Error, GeometryFlags, Result, TrackGuard, VertexFormat};

/// What one cluster can hold on a device ([`Device::cluster_limits`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClusterLimits {
    pub max_vertices: u32,
    pub max_triangles: u32,
    /// The largest [`Cluster::geometry`].
    pub max_geometry: u32,
}

/// The slots of a [`Clusters`] set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClustersDesc {
    /// Slots.
    pub count: u32,
    /// The most vertices and triangles a cluster of the set has: every slot has room for them.
    pub max_vertices: u32,
    pub max_triangles: u32,
    /// The largest [`Cluster::geometry`] of the set.
    pub max_geometry: u32,
    pub vertex_format: VertexFormat,
    pub prefer: BuildPreference,
}

/// Width of cluster indices: they count from the cluster's first vertex, so a byte is enough
/// for any cluster of 256 vertices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClusterIndexFormat {
    #[default]
    U8,
    U16,
    U32,
}

impl ClusterIndexFormat {
    /// Bytes of one index.
    pub fn size(self) -> u32 {
        match self {
            ClusterIndexFormat::U8 => 1,
            ClusterIndexFormat::U16 => 2,
            ClusterIndexFormat::U32 => 4,
        }
    }
}

/// The triangles of one cluster in the buffers of a [`ClusterInput`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cluster {
    /// The cluster ID shaders read (`ClusterIDNV` in SPIR-V); not the slot.
    pub id: u32,
    pub first_vertex: u32,
    pub vertex_count: u32,
    /// The first index of the cluster, in indices. An index counts from `first_vertex`.
    pub first_index: u32,
    pub triangle_count: u32,
    /// `GeometryIndex()` of its triangles, which also selects their hit group.
    pub geometry: u32,
    pub flags: GeometryFlags,
}

/// The buffers clusters are built from.
#[derive(Clone, Copy)]
pub struct ClusterInput<'a> {
    pub vertices: &'a Buffer,
    pub vertex_offset: u64,
    pub vertex_stride: u32,
    pub indices: &'a Buffer,
    pub index_offset: u64,
    pub index_format: ClusterIndexFormat,
}

/// The clusters of a BLAS build.
#[derive(Clone, Copy)]
pub enum ClusterRefs<'a> {
    /// Slots of the BLAS's set, each built earlier in the list or before it.
    Slots(&'a [u32]),
    /// `count` 64-bit addresses ([`Clusters::address`]) from `offset` bytes (a multiple of 8),
    /// read when the GPU runs the build. Nothing checks them: each must be a built cluster of
    /// the BLAS's set.
    Addresses { buffer: &'a Buffer, offset: u64, count: u32 },
}

/// A set of cluster slots. [`Device::create_clusters`] creates it, with nothing built.
#[derive(Clone)]
pub struct Clusters {
    pub(crate) inner: Arc<dyn ResourceImpl>,
    pub(crate) device: Device,
    pub(crate) desc: ClustersDesc,
    /// Device address of slot 0, and bytes from one slot to the next.
    place: (u64, u64),
    /// The slots a list has recorded a build of.
    built: Arc<Mutex<Vec<bool>>>,
    _tracked: Arc<TrackGuard>,
}

impl Clusters {
    /// Name the object for capture tools and validation messages.
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    pub fn desc(&self) -> &ClustersDesc {
        &self.desc
    }

    /// The GPU address of slot `slot`: `address(0) + slot * slot_size()`. What
    /// [`ClusterRefs::Addresses`] holds.
    pub fn address(&self, slot: u32) -> u64 {
        self.place.0 + slot as u64 * self.place.1
    }

    /// Bytes of one slot.
    pub fn slot_size(&self) -> u64 {
        self.place.1
    }

    /// Bytes of GPU memory of the set.
    pub fn size(&self) -> u64 {
        self.inner.info().size
    }

    pub(crate) fn mark_built(&self, first: u32, count: usize) {
        let mut built = self.built.lock().unwrap_or_else(|e| e.into_inner());
        built[first as usize..first as usize + count].fill(true);
    }

    pub(crate) fn check_slots(&self, slots: &[u32]) -> Result<()> {
        let built = self.built.lock().unwrap_or_else(|e| e.into_inner());
        for s in slots {
            match built.get(*s as usize) {
                None => return Err(Error::Value(format!("cluster slot {s}: the set has {}", built.len()))),
                Some(false) => return Err(Error::Value(format!("cluster slot {s} was never built"))),
                Some(true) => {}
            }
        }
        Ok(())
    }
}

/// The checks of a set's description against the device's limits.
pub(crate) fn check_desc(desc: &ClustersDesc, limits: &ClusterLimits) -> Result<()> {
    if desc.count == 0 || desc.max_vertices < 3 || desc.max_triangles == 0 {
        return Err(Error::Value("a cluster set needs a slot, three vertices and a triangle".into()));
    }
    for (what, n, max) in [
        ("vertices", desc.max_vertices, limits.max_vertices),
        ("triangles", desc.max_triangles, limits.max_triangles),
        ("as the largest geometry index", desc.max_geometry, limits.max_geometry),
    ] {
        if n > max {
            return Err(Error::Value(format!("clusters of {n} {what}: this device allows {max}")));
        }
    }
    Ok(())
}

/// The checks of `clusters` built into slots `first..`: `vertex` is the vertices' offset and
/// stride, `index` the indices' offset and format, `sizes` the bytes of both buffers.
pub(crate) fn check_clusters(desc: &ClustersDesc, first: u32, clusters: &[Cluster], vertex: (u64, u32), index: (u64, ClusterIndexFormat), sizes: (u64, u64)) -> Result<()> {
    if clusters.is_empty() {
        return Err(Error::Value("no clusters to build".into()));
    }
    if first as u64 + clusters.len() as u64 > desc.count as u64 {
        return Err(Error::Value(format!("cluster slots {first}..{}: the set has {}", first as u64 + clusters.len() as u64, desc.count)));
    }
    let component = desc.vertex_format.component_size();
    let position = match desc.vertex_format {
        VertexFormat::F32x3 => 12u64,
        VertexFormat::F16x4 | VertexFormat::Snorm16x4 => 8,
    };
    let (vertex_offset, stride) = vertex;
    if vertex_offset % component as u64 != 0 || stride % component != 0 || (stride as u64) < position || stride > u16::MAX as u32 {
        return Err(Error::Value(format!("cluster vertices: offset {vertex_offset} and stride {stride} must be multiples of {component}, the stride from {position} to {}", u16::MAX)));
    }
    let width = index.1.size() as u64;
    if index.0 % width != 0 {
        return Err(Error::Value(format!("cluster index offset {} is not a multiple of {width}", index.0)));
    }
    let past = |offset: u64, bytes: u64, size: u64| offset.checked_add(bytes).is_none_or(|end| end > size);
    for (i, c) in clusters.iter().enumerate() {
        if c.vertex_count < 3 || c.vertex_count > desc.max_vertices || c.triangle_count == 0 || c.triangle_count > desc.max_triangles {
            return Err(Error::Value(format!(
                "cluster {i}: {} vertices and {} triangles, the set takes 3 to {} and 1 to {}",
                c.vertex_count, c.triangle_count, desc.max_vertices, desc.max_triangles
            )));
        }
        if c.geometry > desc.max_geometry {
            return Err(Error::Value(format!("cluster {i}: geometry {}, the set takes up to {}", c.geometry, desc.max_geometry)));
        }
        let vertices = (c.first_vertex as u64 + c.vertex_count as u64 - 1) * stride as u64 + position;
        if past(vertex_offset, vertices, sizes.0) {
            return Err(Error::Value(format!("cluster {i}: its vertices end past the buffer's {} bytes", sizes.0)));
        }
        if past(index.0, (c.first_index as u64 + 3 * c.triangle_count as u64) * width, sizes.1) {
            return Err(Error::Value(format!("cluster {i}: its indices end past the buffer's {} bytes", sizes.1)));
        }
    }
    Ok(())
}

impl Device {
    /// What a cluster can hold; `None` without `Capabilities::cluster_acceleration`.
    pub fn cluster_limits(&self) -> Option<ClusterLimits> {
        self.inner.cluster_limits()
    }

    fn needs_clusters(&self) -> Result<ClusterLimits> {
        self.alive()?;
        self.cluster_limits().ok_or_else(|| Error::Unsupported("cluster acceleration structures on this device".into()))
    }

    /// A set of `desc.count` cluster slots, none built.
    pub fn create_clusters(&self, desc: &ClustersDesc) -> Result<Clusters> {
        check_desc(desc, &self.needs_clusters()?)?;
        let (inner, address, slot_size) = self.observe(self.inner.create_clusters(desc))?;
        let tracked = self.track(&inner);
        let built = Arc::new(Mutex::new(vec![false; desc.count as usize]));
        Ok(Clusters { inner, device: self.clone(), desc: *desc, place: (address, slot_size), built, _tracked: tracked })
    }

    /// An unbuilt BLAS of at most `max_clusters` clusters of `clusters`, which it keeps alive.
    /// [`CommandList::build_cluster_blas`](crate::CommandList::build_cluster_blas) builds it, any
    /// number of times. Once a slot it uses is built again, the BLAS must be too.
    pub fn create_cluster_blas(&self, clusters: &Clusters, max_clusters: u32) -> Result<Blas> {
        self.needs_clusters()?;
        if !self.same(&clusters.device) {
            return Err(Error::Value("the clusters are of another device".into()));
        }
        if max_clusters == 0 {
            return Err(Error::Value("a cluster BLAS needs room for at least one cluster".into()));
        }
        let inner = self.observe(self.inner.create_cluster_blas(&clusters.inner, max_clusters))?;
        Ok(Blas::of_clusters(self, inner, clusters, max_clusters))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESC: ClustersDesc = ClustersDesc { count: 4, max_vertices: 8, max_triangles: 4, max_geometry: 2, vertex_format: VertexFormat::F32x3, prefer: BuildPreference::FastTrace };
    const LIMITS: ClusterLimits = ClusterLimits { max_vertices: 256, max_triangles: 256, max_geometry: 10 };
    const C: Cluster = Cluster { id: 0, first_vertex: 0, vertex_count: 3, first_index: 0, triangle_count: 1, geometry: 0, flags: GeometryFlags { opaque: true, no_duplicate_any_hit: false } };

    #[test]
    fn descriptions_stay_within_the_limits() {
        check_desc(&DESC, &LIMITS).unwrap();
        for bad in [
            ClustersDesc { count: 0, ..DESC },
            ClustersDesc { max_vertices: 2, ..DESC },
            ClustersDesc { max_triangles: 0, ..DESC },
            ClustersDesc { max_vertices: 257, ..DESC },
            ClustersDesc { max_triangles: 257, ..DESC },
            ClustersDesc { max_geometry: 11, ..DESC },
        ] {
            assert!(matches!(check_desc(&bad, &LIMITS), Err(Error::Value(_))), "{bad:?}");
        }
    }

    #[test]
    fn clusters_stay_within_the_set_and_the_buffers() {
        let check = |first, c: &[Cluster], vertex, index, sizes| check_clusters(&DESC, first, c, vertex, index, sizes);
        let u8s = (0, ClusterIndexFormat::U8);
        check(0, &[C], (0, 12), u8s, (36, 3)).unwrap();
        check(3, &[C], (0, 12), u8s, (36, 3)).unwrap();
        let bad = [
            check(0, &[], (0, 12), u8s, (36, 3)),
            check(4, &[C], (0, 12), u8s, (36, 3)),
            check(3, &[C, C], (0, 12), u8s, (36, 3)),
            check(0, &[C], (2, 12), u8s, (64, 3)),
            check(0, &[C], (0, 8), u8s, (64, 3)),
            check(0, &[C], (0, 12), (1, ClusterIndexFormat::U16), (36, 64)),
            check(0, &[C], (0, 12), u8s, (35, 3)),
            check(0, &[C], (0, 12), u8s, (36, 2)),
            check(0, &[C], (u64::MAX - 3, 12), u8s, (36, 3)),
            check(0, &[Cluster { vertex_count: 9, ..C }], (0, 12), u8s, (1024, 64)),
            check(0, &[Cluster { vertex_count: 2, ..C }], (0, 12), u8s, (1024, 64)),
            check(0, &[Cluster { triangle_count: 5, ..C }], (0, 12), u8s, (1024, 64)),
            check(0, &[Cluster { geometry: 3, ..C }], (0, 12), u8s, (1024, 64)),
            check(0, &[Cluster { first_vertex: u32::MAX, ..C }], (0, 12), u8s, (1024, 64)),
            check(0, &[Cluster { first_index: u32::MAX, ..C }], (0, 12), u8s, (1024, 64)),
        ];
        for (i, r) in bad.iter().enumerate() {
            assert!(matches!(r, Err(Error::Value(_))), "case {i}: {r:?}");
        }
    }
}
