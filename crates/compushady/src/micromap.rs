//! Opacity micromaps (`VK_EXT_opacity_micromap`, D3D12 opacity micromap arrays of DXR 1.2):
//! per-triangle opacity masks that let ray traversal skip any-hit shaders over the fully opaque
//! and fully transparent parts of alpha-tested triangles.
//!
//! A [`Micromap`] is created for its usage (how many triangles at which subdivision level and
//! format) and built on the GPU by [`CommandList::build_micromap`] from two buffers: the packed
//! opacity bits, and one 8-byte [`VkMicromapTriangleEXT`] record per micromap triangle
//! (`u32` byte offset into the data, `u16` subdivision level, `u16` format). A BLAS made with
//! [`Device::create_blas_with_micromaps`] links one micromap to a triangle geometry through an
//! index buffer (one index per triangle, or a special index), and every build of the BLAS uses
//! it. Ray tracing pipelines and ray queries then honour it with no shader change.
//!
//! Vulkan and D3D12 (ray tracing tier 1.2) take the same records, data, special indices and
//! micro-triangle order ([`micro_triangle`]): D3D12's `D3D12_RAYTRACING_OPACITY_MICROMAP_DESC`
//! is the Vulkan record. D3D12 subdivides up to level 12. On D3D12, ray queries in shaders
//! older than Shader Model 6.9 honour micromaps through a pipeline flag that runtimes older than
//! the flag refuse; those runtimes (the 10.0.26100 inbox one) honour micromaps without it.
//! The other backends refuse (`Capabilities::opacity_micromap`).
//!
//! [`VkMicromapTriangleEXT`]: https://registry.khronos.org/vulkan/specs/latest/man/html/VkMicromapTriangleEXT.html
//! [`CommandList::build_micromap`]: crate::CommandList::build_micromap
use std::sync::Arc;

use crate::accel::check_blas_desc;
use crate::backend::{BlasMicromapImpl, ResourceImpl};
use crate::{Blas, BlasDesc, Buffer, Device, Error, GeometryDesc, IndexFormat, Result, TrackGuard};

/// Bits per micro-triangle: 1 (opaque or transparent) or 2 (adds "unknown" states that still
/// run the any-hit shader).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MicromapFormat {
    TwoState,
    FourState,
}

impl MicromapFormat {
    /// The value of the `format` field of a triangle record.
    pub fn raw(self) -> u16 {
        match self {
            MicromapFormat::TwoState => 1,
            MicromapFormat::FourState => 2,
        }
    }
}

/// `count` micromap triangles subdivided `subdivision_level` times (4^level micro-triangles
/// each) in `format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MicromapUsage {
    pub count: u32,
    pub subdivision_level: u32,
    pub format: MicromapFormat,
}

/// Bytes of one triangle record of [`CommandList::build_micromap`](crate::CommandList::build_micromap).
pub const MICROMAP_TRIANGLE_SIZE: u64 = 8;
/// Alignment of the data and triangle records of a build.
pub const MICROMAP_BUILD_ALIGNMENT: u64 = 256;

/// Special values of a BLAS's micromap indices (as `u32`; the low 16 bits for `U16` indices):
/// the whole triangle is transparent (no hit), opaque (no any-hit shader), or unknown (any-hit
/// shader) treated as transparent or opaque when the ray forces two-state.
pub const MICROMAP_FULLY_TRANSPARENT: u32 = -1i32 as u32;
pub const MICROMAP_FULLY_OPAQUE: u32 = -2i32 as u32;
pub const MICROMAP_FULLY_UNKNOWN_TRANSPARENT: u32 = -3i32 as u32;
pub const MICROMAP_FULLY_UNKNOWN_OPAQUE: u32 = -4i32 as u32;

/// The barycentrics (u, v; the weights of the triangle's second and third vertices) of the
/// corners of micro-triangle `index` of a triangle subdivided `level` times, in the micromap's
/// bird-curve order: micro-triangle `index` is bit `index` of two-state data, bits `2 * index`
/// and `2 * index + 1` of four-state data. The Vulkan specification's reference code.
pub fn micro_triangle(index: u32, level: u32) -> [[f32; 2]; 3] {
    if level == 0 {
        return [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
    }
    fn even_bits(mut x: u32) -> u32 {
        x &= 0x5555_5555;
        x = (x | (x >> 1)) & 0x3333_3333;
        x = (x | (x >> 2)) & 0x0f0f_0f0f;
        x = (x | (x >> 4)) & 0x00ff_00ff;
        (x | (x >> 8)) & 0x0000_ffff
    }
    fn prefix_xor(mut x: u32) -> u32 {
        x ^= (x >> 1) & 0x7fff_7fff;
        x ^= (x >> 2) & 0x3fff_3fff;
        x ^= (x >> 4) & 0x0fff_0fff;
        x ^= (x >> 8) & 0x00ff_00ff;
        x
    }
    let b0 = even_bits(index);
    let b1 = even_bits(index >> 1);
    let fx = prefix_xor(b0);
    let fy = prefix_xor(b0 & !b1);
    let t = fy ^ b1;
    let mask = (1u32 << level) - 1;
    let mut iu = ((fx & !t) | (b0 & !t) | (!b0 & !fx & t)) & mask;
    let mut iv = (fy ^ b0) & mask;
    let iw = ((!fx & !t) | (b0 & !t) | (!b0 & fx & t)) & mask;
    let upright = ((iu & 1) ^ (iv & 1) ^ (iw & 1)) != 0;
    if !upright {
        iu += 1;
        iv += 1;
    }
    let scale = 1.0 / (1u32 << level) as f32;
    let (u, v) = (iu as f32 * scale, iv as f32 * scale);
    let d = if upright { scale } else { -scale };
    [[u, v], [u + d, v], [u, v + d]]
}

/// An opacity micromap. [`Device::create_micromap`] creates it unbuilt;
/// [`CommandList::build_micromap`](crate::CommandList::build_micromap) builds it.
#[derive(Clone)]
pub struct Micromap {
    pub(crate) inner: Arc<dyn ResourceImpl>,
    pub(crate) device: Device,
    usage: Arc<[MicromapUsage]>,
    _tracked: Arc<TrackGuard>,
}

impl Micromap {
    /// Name the object for capture tools and validation messages.
    pub fn set_label(&self, label: &str) {
        self.inner.set_label(label)
    }

    /// The usage it was created for.
    pub fn usage(&self) -> &[MicromapUsage] {
        &self.usage
    }

    /// Triangle records a build reads.
    pub fn triangles(&self) -> u64 {
        self.usage.iter().map(|u| u.count as u64).sum()
    }

    /// Bytes of GPU memory the built micromap takes.
    pub fn size(&self) -> u64 {
        self.inner.info().size
    }
}

/// The micromap of one triangle geometry of a BLAS: triangle `t` of the geometry uses micromap
/// triangle `indices[t] + base_triangle`, or a special value (`MICROMAP_FULLY_*`). The indices
/// are read at every build of the BLAS.
#[derive(Clone, Copy)]
pub struct BlasMicromap<'a> {
    pub micromap: &'a Micromap,
    pub indices: &'a Buffer,
    pub index_offset: u64,
    pub index_format: IndexFormat,
    pub base_triangle: u32,
}

/// What a BLAS keeps of a [`BlasMicromap`]: both are read by its builds.
#[derive(Clone)]
pub(crate) struct MicromapLink {
    pub micromap: Micromap,
    pub indices: Buffer,
}

impl Device {
    /// An unbuilt opacity micromap with room for `usage`.
    pub fn create_micromap(&self, usage: &[MicromapUsage]) -> Result<Micromap> {
        self.alive()?;
        if !self.capabilities().opacity_micromap {
            return Err(Error::Unsupported("opacity micromaps on this device".into()));
        }
        if usage.is_empty() || usage.iter().all(|u| u.count == 0) {
            return Err(Error::Value("a micromap needs at least one triangle".into()));
        }
        let inner = self.observe(self.inner.create_micromap(usage))?;
        let tracked = self.track(&inner);
        Ok(Micromap { inner, device: self.clone(), usage: usage.into(), _tracked: tracked })
    }

    /// As [`create_blas_with`](Device::create_blas_with), with one optional micromap per
    /// geometry (triangle geometries only), used by every build of the BLAS. The BLAS keeps the
    /// micromaps and their index buffers alive.
    pub fn create_blas_with_micromaps(&self, desc: &BlasDesc<'_>, micromaps: &[Option<BlasMicromap<'_>>]) -> Result<Blas> {
        self.alive()?;
        check_blas_desc(desc.geometry)?;
        if desc.flags.compact && desc.flags.allow_update {
            return Err(Error::Value("a BLAS to compact allows no updates".into()));
        }
        if !self.capabilities().opacity_micromap {
            return Err(Error::Unsupported("opacity micromaps on this device".into()));
        }
        if micromaps.len() != desc.geometry.len() {
            return Err(Error::Value(format!("{} micromaps for {} geometries", micromaps.len(), desc.geometry.len())));
        }
        let mut links = Vec::with_capacity(micromaps.len());
        let mut impls = Vec::with_capacity(micromaps.len());
        for (k, (m, g)) in micromaps.iter().zip(desc.geometry).enumerate() {
            let Some(m) = m else {
                links.push(None);
                impls.push(None);
                continue;
            };
            if !matches!(g, GeometryDesc::Triangles { .. }) {
                return Err(Error::Value(format!("geometry {k}: micromaps apply to triangles only")));
            }
            if !self.same(&m.micromap.device) || !self.same(&m.indices.device) {
                return Err(Error::Value(format!("geometry {k}: the micromap and its indices must come from this device")));
            }
            crate::not_a_build_input(m.indices, "micromap indices")?;
            if !m.indices.info().is_buffer() || m.indices.inner.is_acceleration_structure() {
                return Err(Error::Value(format!("geometry {k}: micromap indices must be a Buffer")));
            }
            let width = match m.index_format {
                IndexFormat::U16 => 2,
                IndexFormat::U32 => 4,
            };
            if m.index_offset % width != 0 || m.index_offset >= m.indices.size() {
                return Err(Error::Value(format!("geometry {k}: micromap index offset {} out of the buffer or not a multiple of {width}", m.index_offset)));
            }
            links.push(Some(MicromapLink { micromap: m.micromap.clone(), indices: m.indices.clone() }));
            impls.push(Some(BlasMicromapImpl {
                micromap: &m.micromap.inner,
                usage: &m.micromap.usage,
                indices: m.indices.inner.as_ref(),
                index_offset: m.index_offset,
                index_format: m.index_format,
                base_triangle: m.base_triangle,
            }));
        }
        let inner = self.observe(self.inner.create_blas_with_micromaps(desc, &impls))?;
        Ok(Blas::new(self, inner, desc, links.into()))
    }
}
