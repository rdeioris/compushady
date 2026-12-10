//! What a compiled shader declares: its stage and entry point, thread-group size, resources
//! (with array counts) and push constants (with their members), see [`ShaderReflection`].
//!
//! SPIR-V is read directly, DXIL through DXC's reflection of its container, WGSL and GLSL
//! sources from naga's module. MSL, GLSL, WGSL and DXBC blobs are not reflected.

use std::collections::HashMap;

use crate::{BindingClass, Error, Result, ShaderBinaryType, ShaderBlob};

/// The stage a shader is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    Vertex,
    Hull,
    Domain,
    Geometry,
    Pixel,
    Compute,
    Amplification,
    Mesh,
    /// A library of entry points (ray tracing shaders).
    Library,
}

impl ShaderStage {
    /// "vertex", "hull", "domain", "geometry", "pixel", "compute", "amplification", "mesh" or
    /// "library".
    pub fn name(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Hull => "hull",
            Self::Domain => "domain",
            Self::Geometry => "geometry",
            Self::Pixel => "pixel",
            Self::Compute => "compute",
            Self::Amplification => "amplification",
            Self::Mesh => "mesh",
            Self::Library => "library",
        }
    }
}

/// One resource a shader reads: `name` as written in the source (`u0` when the blob carries no
/// names, as naga's SPIR-V), at `slot` of `class` (CBV `b#`, SRV `t#`, UAV `u#`, sampler `s#`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderResource {
    pub name: String,
    pub class: BindingClass,
    pub slot: u32,
    /// Elements of a resource array, 1 for a single resource, 0 for an unbounded array.
    pub count: u32,
}

/// The scalar a push-constant member is made of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScalarKind {
    Float,
    Int,
    Uint,
    /// Stored as a 32-bit integer.
    Bool,
}

/// How a scalar, vector, matrix or array of scalars or vectors lies in memory: `vectors`
/// vectors of `components` scalars of `scalar_size` bytes, `stride` bytes apart. A scalar is
/// one vector of one component; a matrix has one vector per column as stored (HLSL's default
/// and WGSL store columns).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemberLayout {
    pub scalar: ScalarKind,
    pub scalar_size: u32,
    pub components: u32,
    pub vectors: u32,
    /// Bytes from one vector to the next, 0 when there is only one.
    pub stride: u32,
}

/// One member of the push-constant block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstantMember {
    pub name: String,
    /// Bytes from the start of the block.
    pub offset: u32,
    pub size: u32,
    /// The type in HLSL's words whatever the source language: `float`, `uint3`, `float4x4`,
    /// `int[8]`, a struct by its name.
    pub ty: String,
    /// `None` for structs, arrays of matrices or structs, and nested arrays.
    pub layout: Option<MemberLayout>,
}

/// The push-constant block of a shader.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushConstants {
    pub name: String,
    /// Bytes, a multiple of 4: the `push_size` a pipeline needs to give all of it.
    pub size: u32,
    pub members: Vec<PushConstantMember>,
}

impl PushConstants {
    pub fn member(&self, name: &str) -> Option<&PushConstantMember> {
        self.members.iter().find(|m| m.name == name)
    }

    /// The block (`size` bytes, zeroed) with the bytes of each `(name, bytes)` at its member's
    /// offset. A name the block does not have, or more bytes than its member takes, is
    /// `Error::Value`; fewer bytes leave the rest of the member zeroed.
    pub fn pack(&self, values: &[(&str, &[u8])]) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.size as usize];
        for (name, bytes) in values {
            let m = self.member(name).ok_or_else(|| {
                let known: Vec<&str> = self.members.iter().map(|m| m.name.as_str()).collect();
                Error::Value(format!("the push constants have no member called '{name}' (members: {})", known.join(", ")))
            })?;
            if bytes.len() > m.size as usize {
                return Err(Error::Value(format!("{} bytes for push constant '{name}' ({}), which takes {}", bytes.len(), m.ty, m.size)));
            }
            out[m.offset as usize..m.offset as usize + bytes.len()].copy_from_slice(bytes);
        }
        Ok(out)
    }
}

/// What a compiled shader declares. From [`Shader::shader_reflection`](super::Shader::shader_reflection)
/// (any source) or [`ShaderBlob::shader_reflection`] (SPIR-V and DXIL blobs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderReflection {
    pub stage: ShaderStage,
    /// `None` for libraries, and for DXIL blobs that were not given one.
    pub entry_point: Option<String>,
    /// `numthreads` / `@workgroup_size` of compute, amplification and mesh shaders.
    pub thread_group_size: Option<[u32; 3]>,
    /// The resources the shader reads, by class and slot.
    pub resources: Vec<ShaderResource>,
    /// `None` when the shader has none, and always for a DXIL blob: DXIL keeps the push
    /// constants as one more constant buffer (listed in `resources`), nothing says which.
    pub push_constants: Option<PushConstants>,
}

impl ShaderReflection {
    /// The resource called `name`.
    pub fn resource(&self, name: &str) -> Option<&ShaderResource> {
        self.resources.iter().find(|r| r.name == name)
    }

    /// How many slots of `class` a pipeline must be given: one past the highest slot read.
    pub fn slots(&self, class: BindingClass) -> u32 {
        self.resources.iter().filter(|r| r.class == class).map(|r| r.slot + 1).max().unwrap_or(0)
    }

    /// Bytes of push constants the shader declares (0: none, or not known).
    pub fn push_size(&self) -> u32 {
        self.push_constants.as_ref().map_or(0, |p| p.size)
    }
}

impl ShaderBlob {
    /// What the blob declares. SPIR-V gives everything; DXIL (needs DXC at run time) gives the
    /// stage, thread-group size and resources at their registers, without push constants (see
    /// [`ShaderReflection::push_constants`]) and not for libraries. MSL, GLSL, WGSL and DXBC
    /// blobs are `Error::Unsupported`: reflect the [`Shader`](super::Shader) they come from.
    pub fn shader_reflection(&self) -> Result<ShaderReflection> {
        match self.binary_type {
            ShaderBinaryType::Spirv => reflect_spirv_info(&self.code, self.entry_point.as_deref()),
            ShaderBinaryType::Dxil => reflect_dxil_info(self),
            other => Err(Error::Unsupported(format!("reflection of a {other:?} blob: only SPIR-V and DXIL blobs are reflected (or a Shader made from source)"))),
        }
    }
}

fn round4(size: u32) -> u32 {
    size.div_ceil(4) * 4
}

fn scalar_name(kind: ScalarKind, size: u32) -> String {
    match (kind, size) {
        (ScalarKind::Bool, _) => "bool".into(),
        (ScalarKind::Float, 4) => "float".into(),
        (ScalarKind::Float, 8) => "double".into(),
        (ScalarKind::Float, s) => format!("float{}_t", s * 8),
        (ScalarKind::Int, 4) => "int".into(),
        (ScalarKind::Uint, 4) => "uint".into(),
        (ScalarKind::Int, s) => format!("int{}_t", s * 8),
        (ScalarKind::Uint, s) => format!("uint{}_t", s * 8),
    }
}

/// A type inside the push constants: its name, size and layout.
struct Described {
    ty: String,
    size: u32,
    layout: Option<MemberLayout>,
}

impl Described {
    fn scalar(kind: ScalarKind, size: u32) -> Self {
        Self { ty: scalar_name(kind, size), size, layout: Some(MemberLayout { scalar: kind, scalar_size: size, components: 1, vectors: 1, stride: 0 }) }
    }

    fn opaque(ty: String, size: u32) -> Self {
        Self { ty, size, layout: None }
    }

    /// `n` of `self` (a scalar) side by side.
    fn vector(self, n: u32) -> Self {
        match self.layout {
            Some(l) if l.components == 1 && l.vectors == 1 => Self { ty: format!("{}{n}", self.ty), size: l.scalar_size * n, layout: Some(MemberLayout { components: n, ..l }) },
            _ => Self::opaque(format!("{}{n}", self.ty), self.size * n),
        }
    }

    /// `count` of `self` every `stride` bytes; `padded` when the last element takes a whole
    /// stride too.
    fn array(self, count: u32, stride: u32, padded: bool) -> Self {
        let stride = if stride == 0 { self.size } else { stride };
        let size = if count == 0 {
            0
        } else if padded {
            count * stride
        } else {
            (count - 1) * stride + self.size
        };
        let layout = self.layout.filter(|l| l.vectors == 1).map(|l| MemberLayout { vectors: count, stride: if count > 1 { stride } else { 0 }, ..l });
        Self { ty: format!("{}[{count}]", self.ty), size, layout }
    }
}

// ---------------------------------------------------------------- SPIR-V

#[derive(Default)]
struct SpirvModule {
    /// (execution model, function id, name)
    entries: Vec<(u32, u32, String)>,
    local_size: HashMap<u32, [u32; 3]>,
    local_size_id: HashMap<u32, [u32; 3]>,
    names: HashMap<u32, String>,
    member_names: HashMap<(u32, u32), String>,
    /// (id, decoration) -> first operand (0 without one)
    decorations: HashMap<(u32, u32), u32>,
    /// (type, member, decoration) -> first operand
    member_decorations: HashMap<(u32, u32, u32), u32>,
    types: HashMap<u32, SpirvType>,
    constants: HashMap<u32, u32>,
    /// id -> (pointer type, storage class)
    variables: Vec<(u32, u32, u32)>,
}

enum SpirvType {
    Bool,
    Int(u32, bool),
    Float(u32),
    Vector(u32, u32),
    Matrix(u32, u32),
    Array(u32, u32),
    RuntimeArray,
    Struct(Vec<u32>),
    Pointer(u32),
}

fn spirv_string(words: &[u32]) -> (String, usize) {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
    (String::from_utf8_lossy(&bytes[..end]).into_owned(), (end / 4 + 1).min(words.len()))
}

const DECORATION_ROW_MAJOR: u32 = 4;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_MATRIX_STRIDE: u32 = 7;
const DECORATION_BINDING: u32 = 33;
const DECORATION_DESCRIPTOR_SET: u32 = 34;
const DECORATION_OFFSET: u32 = 35;

fn scan_spirv(code: &[u8]) -> Result<SpirvModule> {
    if code.len() % 4 != 0 || code.len() < 20 {
        return Err(Error::Value("invalid SPIR-V".into()));
    }
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words[0] != 0x0723_0203 {
        return Err(Error::Value("invalid SPIR-V (bad magic)".into()));
    }
    let mut m = SpirvModule::default();
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        let op = &words[offset..offset + size];
        offset += size;
        match opcode {
            // OpFunction: everything read here is declared before the functions.
            54 => break,
            5 if size > 2 => {
                m.names.insert(op[1], spirv_string(&op[2..]).0);
            }
            6 if size > 3 => {
                m.member_names.insert((op[1], op[2]), spirv_string(&op[3..]).0);
            }
            15 if size > 3 => m.entries.push((op[1], op[2], spirv_string(&op[3..]).0)),
            // OpExecutionMode LocalSize, OpExecutionModeId LocalSizeId
            16 if size > 5 && op[2] == 17 => {
                m.local_size.insert(op[1], [op[3], op[4], op[5]]);
            }
            331 if size > 5 && op[2] == 38 => {
                m.local_size_id.insert(op[1], [op[3], op[4], op[5]]);
            }
            71 if size > 2 => {
                m.decorations.insert((op[1], op[2]), op.get(3).copied().unwrap_or(0));
            }
            72 if size > 3 => {
                m.member_decorations.insert((op[1], op[2], op[3]), op.get(4).copied().unwrap_or(0));
            }
            20 if size > 1 => {
                m.types.insert(op[1], SpirvType::Bool);
            }
            21 if size > 3 => {
                m.types.insert(op[1], SpirvType::Int(op[2], op[3] != 0));
            }
            22 if size > 2 => {
                m.types.insert(op[1], SpirvType::Float(op[2]));
            }
            23 if size > 3 => {
                m.types.insert(op[1], SpirvType::Vector(op[2], op[3]));
            }
            24 if size > 3 => {
                m.types.insert(op[1], SpirvType::Matrix(op[2], op[3]));
            }
            28 if size > 3 => {
                m.types.insert(op[1], SpirvType::Array(op[2], op[3]));
            }
            29 if size > 2 => {
                m.types.insert(op[1], SpirvType::RuntimeArray);
            }
            30 if size > 1 => {
                m.types.insert(op[1], SpirvType::Struct(op[2..].to_vec()));
            }
            32 if size > 3 => {
                m.types.insert(op[1], SpirvType::Pointer(op[3]));
            }
            // OpConstant and OpSpecConstant (its default)
            43 | 50 if size > 3 => {
                m.constants.insert(op[2], op[3]);
            }
            59 if size > 3 => m.variables.push((op[2], op[1], op[3])),
            _ => {}
        }
    }
    Ok(m)
}

impl SpirvModule {
    fn pointee(&self, pointer: u32) -> Option<u32> {
        match self.types.get(&pointer) {
            Some(SpirvType::Pointer(p)) => Some(*p),
            _ => None,
        }
    }

    /// A type of the push constants; `member` is where a matrix (possibly in arrays) takes its
    /// stride and order from.
    fn describe(&self, ty: u32, member: Option<(u32, u32)>, depth: u32) -> Described {
        let unknown = || Described::opaque("unknown".into(), 0);
        if depth > 16 {
            return unknown();
        }
        match self.types.get(&ty) {
            Some(SpirvType::Bool) => Described::scalar(ScalarKind::Bool, 4),
            Some(SpirvType::Int(width, signed)) => Described::scalar(if *signed { ScalarKind::Int } else { ScalarKind::Uint }, width / 8),
            Some(SpirvType::Float(width)) => Described::scalar(ScalarKind::Float, width / 8),
            Some(SpirvType::Vector(component, n)) => self.describe(*component, None, depth + 1).vector(*n),
            Some(SpirvType::Matrix(column, columns)) => {
                let vector = self.describe(*column, None, depth + 1);
                let Some(l) = vector.layout else { return unknown() };
                let decoration = |d: u32| member.and_then(|(s, i)| self.member_decorations.get(&(s, i, d)).copied());
                let scalar = scalar_name(l.scalar, l.scalar_size);
                // DXC writes HLSL's `floatRxC` as R vectors of C and says RowMajor: C vectors
                // of R in memory.
                let (vectors, components) = if decoration(DECORATION_ROW_MAJOR).is_some() { (l.components, *columns) } else { (*columns, l.components) };
                let stride = decoration(DECORATION_MATRIX_STRIDE).unwrap_or(components * l.scalar_size);
                Described {
                    ty: format!("{scalar}{columns}x{}", l.components),
                    size: (vectors - 1) * stride + components * l.scalar_size,
                    layout: Some(MemberLayout { components, vectors, stride: if vectors > 1 { stride } else { 0 }, ..l }),
                }
            }
            Some(SpirvType::Array(element, length)) => {
                let count = self.constants.get(length).copied().unwrap_or(0);
                let stride = self.decorations.get(&(ty, DECORATION_ARRAY_STRIDE)).copied().unwrap_or(0);
                self.describe(*element, member, depth + 1).array(count, stride, false)
            }
            Some(SpirvType::Struct(members)) => {
                let size = members.iter().enumerate().map(|(i, t)| self.member_offset(ty, i as u32) + self.describe(*t, Some((ty, i as u32)), depth + 1).size).max().unwrap_or(0);
                Described::opaque(self.names.get(&ty).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| "struct".into()), size)
            }
            _ => unknown(),
        }
    }

    fn member_offset(&self, ty: u32, member: u32) -> u32 {
        self.member_decorations.get(&(ty, member, DECORATION_OFFSET)).copied().unwrap_or(0)
    }

    fn push_constants(&self) -> Option<PushConstants> {
        // Storage class PushConstant
        let (id, pointer, _) = self.variables.iter().find(|(_, _, storage)| *storage == 9)?;
        let ty = self.pointee(*pointer)?;
        let Some(SpirvType::Struct(types)) = self.types.get(&ty) else { return None };
        let members: Vec<PushConstantMember> = types
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let i = i as u32;
                let d = self.describe(*t, Some((ty, i)), 0);
                let name = self.member_names.get(&(ty, i)).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| format!("member{i}"));
                PushConstantMember { name, offset: self.member_offset(ty, i), size: d.size, ty: d.ty, layout: d.layout }
            })
            .collect();
        let size = round4(members.iter().map(|m| m.offset + m.size).max().unwrap_or(0));
        let name = [id, &ty].into_iter().filter_map(|i| self.names.get(i)).find(|n| !n.is_empty()).cloned().unwrap_or_else(|| "push".into());
        Some(PushConstants { name, size, members })
    }

    /// Elements of the resource at `binding` of set 0.
    fn count(&self, binding: u32) -> u32 {
        let decoration = |id: u32, d: u32| self.decorations.get(&(id, d)).copied();
        let ty = self
            .variables
            .iter()
            .find(|(id, _, _)| decoration(*id, DECORATION_BINDING) == Some(binding) && decoration(*id, DECORATION_DESCRIPTOR_SET).unwrap_or(0) == 0)
            .and_then(|(_, pointer, _)| self.pointee(*pointer));
        match ty.and_then(|t| self.types.get(&t)) {
            Some(SpirvType::Array(_, length)) => self.constants.get(length).copied().unwrap_or(0),
            Some(SpirvType::RuntimeArray) => 0,
            _ => 1,
        }
    }
}

fn spirv_stage(model: u32) -> ShaderStage {
    match model {
        0 => ShaderStage::Vertex,
        1 => ShaderStage::Hull,
        2 => ShaderStage::Domain,
        3 => ShaderStage::Geometry,
        4 => ShaderStage::Pixel,
        5 => ShaderStage::Compute,
        // TaskNV, TaskEXT
        5267 | 5364 => ShaderStage::Amplification,
        // MeshNV, MeshEXT
        5268 | 5365 => ShaderStage::Mesh,
        _ => ShaderStage::Library,
    }
}

/// What SPIR-V in compushady's binding model declares; `entry_point` picks one of several entry
/// points (without it, a module with more than one is a library). The resources are those its
/// functions use.
pub(crate) fn reflect_spirv_info(code: &[u8], entry_point: Option<&str>) -> Result<ShaderReflection> {
    let m = scan_spirv(code)?;
    let entry = match entry_point.and_then(|name| m.entries.iter().find(|e| e.2 == name)) {
        Some(e) => Some(e),
        None if m.entries.len() == 1 => m.entries.first(),
        None => None,
    };
    let stage = entry.map_or(ShaderStage::Library, |e| spirv_stage(e.0));
    let entry = entry.filter(|_| stage != ShaderStage::Library);
    let thread_group_size = entry.and_then(|(_, id, _)| {
        let constant = |ids: &[u32; 3]| [0, 1, 2].map(|i| m.constants.get(&ids[i]).copied().unwrap_or(1));
        m.local_size.get(id).copied().or_else(|| m.local_size_id.get(id).map(constant))
    });
    let used = super::reflect::reflect_spirv_slots_used(code)?;
    let resources = used.bindings.into_iter().map(|b| ShaderResource { count: m.count(b.class.spirv_base() + b.slot), name: b.name, class: b.class, slot: b.slot }).collect();
    Ok(ShaderReflection { stage, entry_point: entry.map(|e| e.2.clone()), thread_group_size, resources, push_constants: m.push_constants() })
}

// ---------------------------------------------------------------- DXIL

/// The program kind of a DXIL container (its DXIL part's program version).
pub(crate) fn dxil_stage(code: &[u8]) -> Option<ShaderStage> {
    let u32_at = |o: usize| code.get(o..o + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    if code.get(0..4) != Some(b"DXBC") {
        return None;
    }
    let parts = (u32_at(28)? as usize).min(code.len().saturating_sub(32) / 4);
    let version = (0..parts).filter_map(|p| u32_at(32 + p * 4)).find_map(|o| {
        let o = o as usize;
        if code.get(o..o + 4) != Some(b"DXIL") {
            return None;
        }
        u32_at(o + 8)
    })?;
    Some(match version >> 16 {
        0 => ShaderStage::Pixel,
        1 => ShaderStage::Vertex,
        2 => ShaderStage::Geometry,
        3 => ShaderStage::Hull,
        4 => ShaderStage::Domain,
        5 => ShaderStage::Compute,
        13 => ShaderStage::Mesh,
        14 => ShaderStage::Amplification,
        _ => ShaderStage::Library,
    })
}

fn reflect_dxil_info(blob: &ShaderBlob) -> Result<ShaderReflection> {
    let stage = dxil_stage(&blob.code).ok_or_else(|| Error::Value("invalid DXIL (no DXIL part in the container)".into()))?;
    if stage == ShaderStage::Library {
        return Err(Error::Unsupported("reflection of a DXIL library: reflect the Shader it comes from".into()));
    }
    #[cfg(feature = "dxc")]
    {
        let (resources, threads) = super::dxc::dxil_reflection(&blob.code)?;
        let mut resources: Vec<ShaderResource> = resources.into_iter().filter(|r| r.space == 0).map(|r| ShaderResource { name: r.name, class: r.class, slot: r.register, count: r.count }).collect();
        resources.sort_by_key(|r| (r.class as u32, r.slot));
        let grouped = matches!(stage, ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification);
        Ok(ShaderReflection { stage, entry_point: blob.entry_point.clone(), thread_group_size: grouped.then_some(threads).filter(|t| t.iter().all(|v| *v > 0)), resources, push_constants: None })
    }
    #[cfg(not(feature = "dxc"))]
    Err(Error::Unsupported("reflection of a DXIL blob needs DXC (the dxc feature)".into()))
}

// ---------------------------------------------------------------- naga (WGSL, GLSL)

#[cfg(feature = "naga")]
fn describe_naga(module: &naga::Module, ty: naga::Handle<naga::Type>, depth: u32) -> Described {
    use naga::TypeInner;
    let scalar = |s: naga::Scalar| {
        let kind = match s.kind {
            naga::ScalarKind::Sint | naga::ScalarKind::AbstractInt => ScalarKind::Int,
            naga::ScalarKind::Uint => ScalarKind::Uint,
            naga::ScalarKind::Bool => ScalarKind::Bool,
            naga::ScalarKind::Float | naga::ScalarKind::AbstractFloat => ScalarKind::Float,
        };
        Described::scalar(kind, if kind == ScalarKind::Bool { 4 } else { s.width as u32 })
    };
    let ty = &module.types[ty];
    let size = ty.inner.try_size(module.to_ctx()).unwrap_or(0);
    match ty.inner {
        TypeInner::Scalar(s) | TypeInner::Atomic(s) => scalar(s),
        TypeInner::Vector { size, scalar: s } => scalar(s).vector(size as u32),
        TypeInner::Matrix { columns, rows, scalar: s } => {
            let (columns, rows) = (columns as u32, rows as u32);
            let d = scalar(s);
            let l = d.layout.unwrap();
            let stride = size / columns;
            Described { ty: format!("{}{rows}x{columns}", d.ty), size, layout: Some(MemberLayout { components: rows, vectors: columns, stride: if columns > 1 { stride } else { 0 }, ..l }) }
        }
        TypeInner::Array { base, size: naga::ArraySize::Constant(n), stride } if depth < 16 => describe_naga(module, base, depth + 1).array(n.get(), stride, true),
        _ => Described::opaque(ty.name.clone().unwrap_or_else(|| "struct".into()), size),
    }
}

/// What `entry_point` of a naga module (already remapped to compushady's slots) declares.
#[cfg(feature = "naga")]
pub(crate) fn reflect_naga_info(module: &naga::Module, entry_point: &str) -> Result<ShaderReflection> {
    use naga::{AddressSpace, TypeInner};
    let ep = super::naga_compile::any_entry(module, entry_point)?;
    let stage = match ep.stage {
        naga::ShaderStage::Vertex => ShaderStage::Vertex,
        naga::ShaderStage::Fragment => ShaderStage::Pixel,
        naga::ShaderStage::Compute => ShaderStage::Compute,
        other => match format!("{other:?}").as_str() {
            "Task" => ShaderStage::Amplification,
            "Mesh" => ShaderStage::Mesh,
            _ => ShaderStage::Library,
        },
    };
    let count = |class: BindingClass, slot: u32| {
        let var = module.global_variables.iter().map(|(_, v)| v).find(|v| v.binding.as_ref().is_some_and(|b| b.group == 0 && b.binding == class.spirv_base() + slot));
        match var.map(|v| &module.types[v.ty].inner) {
            Some(TypeInner::BindingArray { size: naga::ArraySize::Constant(n), .. }) => n.get(),
            Some(TypeInner::BindingArray { .. }) => 0,
            _ => 1,
        }
    };
    let used = super::naga_compile::reflect_entry(module, entry_point);
    let resources = used.bindings.into_iter().map(|b| ShaderResource { count: count(b.class, b.slot), name: b.name, class: b.class, slot: b.slot }).collect();
    let push_constants = module.global_variables.iter().map(|(_, v)| v).find(|v| v.space == AddressSpace::Immediate).map(|var| {
        let name = var.name.clone().unwrap_or_else(|| "push".into());
        let members = match &module.types[var.ty].inner {
            TypeInner::Struct { members, .. } => members
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let d = describe_naga(module, m.ty, 0);
                    PushConstantMember { name: m.name.clone().unwrap_or_else(|| format!("member{i}")), offset: m.offset, size: d.size, ty: d.ty, layout: d.layout }
                })
                .collect(),
            _ => {
                let d = describe_naga(module, var.ty, 0);
                vec![PushConstantMember { name: name.clone(), offset: 0, size: d.size, ty: d.ty, layout: d.layout }]
            }
        };
        let size = round4(module.types[var.ty].inner.try_size(module.to_ctx()).unwrap_or(0));
        PushConstants { name, size, members }
    });
    let grouped = matches!(stage, ShaderStage::Compute | ShaderStage::Mesh | ShaderStage::Amplification);
    Ok(ShaderReflection { stage, entry_point: Some(ep.name.clone()), thread_group_size: grouped.then_some(ep.workgroup_size), resources, push_constants })
}

/// The resources of DXIL stages read at registers nothing is bound to, for pipelines binding
/// slot `n` at register `n`. With push constants one constant buffer of each stage is them.
#[cfg_attr(not(feature = "dxc"), allow(dead_code))]
pub(crate) fn unbound_registers(stages: &[Vec<(String, BindingClass, u32)>], bound: [&[bool]; 4], push_size: u32) -> Vec<String> {
    let index = |c: BindingClass| match c {
        BindingClass::Cbv => 0,
        BindingClass::Srv => 1,
        BindingClass::Uav => 2,
        BindingClass::Sampler => 3,
    };
    let mut items: Vec<(String, Vec<usize>)> = Vec::new();
    for (stage, resources) in stages.iter().enumerate() {
        let mut missing: Vec<&(String, BindingClass, u32)> = resources.iter().filter(|(_, class, register)| !bound[index(*class)].get(*register as usize).copied().unwrap_or(false)).collect();
        if push_size > 0 {
            // The push constants: the unbound constant buffer at the highest register.
            if let Some(i) = (0..missing.len()).filter(|i| missing[*i].1 == BindingClass::Cbv).max_by_key(|i| missing[*i].2) {
                missing.remove(i);
            }
        }
        for (name, class, register) in missing {
            let item = format!("{}{register} ('{name}'", super::reflect::class_letter(*class));
            match items.iter_mut().find(|(i, _)| *i == item) {
                Some((_, stages)) => stages.push(stage),
                None => items.push((item, vec![stage])),
            }
        }
    }
    let many = stages.len() > 1;
    items
        .into_iter()
        .map(|(item, stages)| match (many, stages.as_slice()) {
            (false, _) => format!("{item})"),
            (true, [s]) => format!("{item}, stage {s})"),
            (true, list) => format!("{item}, stages {})", list.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(" and ")),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn member(name: &str, offset: u32, size: u32) -> PushConstantMember {
        PushConstantMember { name: name.into(), offset, size, ty: "float".into(), layout: None }
    }

    #[test]
    fn pack_places_members_and_refuses_bad_ones() {
        let push = PushConstants { name: "p".into(), size: 12, members: vec![member("a", 0, 4), member("b", 8, 4)] };
        assert_eq!(push.pack(&[("b", &[1, 2, 3, 4]), ("a", &[9])]).unwrap(), [9, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4]);
        assert!(matches!(push.pack(&[("c", &[0])]), Err(Error::Value(m)) if m.contains("'c'") && m.contains("a, b")));
        assert!(matches!(push.pack(&[("a", &[0; 5])]), Err(Error::Value(m)) if m.contains("5 bytes")));
    }

    #[test]
    fn unbound_registers_spare_the_push_constants() {
        let stage = vec![("params".to_string(), BindingClass::Cbv, 0), ("push".to_string(), BindingClass::Cbv, 1), ("out".to_string(), BindingClass::Uav, 0)];
        let stages = [stage];
        assert!(unbound_registers(&stages, [&[true], &[], &[true], &[]], 4).is_empty());
        assert_eq!(unbound_registers(&stages, [&[true], &[], &[true], &[]], 0), ["b1 ('push')"]);
        assert_eq!(unbound_registers(&stages, [&[], &[], &[], &[]], 4), ["b0 ('params')", "u0 ('out')"]);
    }

    #[test]
    fn stage_of_a_dxil_container() {
        let mut code = vec![0u8; 32];
        code[0..4].copy_from_slice(b"DXBC");
        code[28..32].copy_from_slice(&1u32.to_le_bytes());
        code.extend_from_slice(&36u32.to_le_bytes());
        code.extend_from_slice(b"DXIL");
        code.extend_from_slice(&8u32.to_le_bytes());
        code.extend_from_slice(&((5u32 << 16) | 0x60).to_le_bytes());
        code.extend_from_slice(&[0; 4]);
        assert_eq!(dxil_stage(&code), Some(ShaderStage::Compute));
        assert_eq!(dxil_stage(b"nope"), None);
    }
}
