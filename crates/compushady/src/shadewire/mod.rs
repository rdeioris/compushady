//! [Shadewire](https://github.com/rdeioris/shadewire) materials on compushady devices.
//!
//! Shadewire compiles material graphs (MaterialX, Blender, Unreal, MDL) into a shader library (HLSL, WGSL,
//! GLSL, MSL) defining `shadewire_eval_surface()`, plus a [`Reflection`] saying what the host must bind
//! (the uniform block and its offsets, the textures and their samplers) and which `shadewire_host_*`
//! functions (geometry, time, space transforms) it must define.
//!
//! A [`Material`] takes that output for a device: it builds the uniform buffer from the reflected offsets
//! and defaults ([`Material::set_param`] changes a value), creates a sampler per texture from its address
//! and filter modes, binds a placeholder until a texture is set, and wraps the library with host code into
//!
//! - a compute **bake** ([`Material::bake`]) writing surface fields (the base color by default) into
//!   textures over the unit uv square, from HLSL (D3D12, Vulkan, Metal through SPIRV-Cross) or WGSL (every
//!   backend);
//! - a **raster** pass ([`Material::create_rasterizer`]), HLSL only: a vertex shader reading
//!   [`Vertex`]es from a structured buffer and a pixel shader lighting the material's surface with a
//!   simple preview model (one directional light and an ambient term).
//!
//! ```no_run
//! # fn run(compiled: ::shadewire::shader::Compiled) -> compushady::Result<()> {
//! use compushady::shadewire::{BakeDesc, Language, Material};
//! use compushady::*;
//! let device = Device::best(BackendKind::platform_default())?;
//! // `compiled` comes from shadewire_hlsl::compile (or shadewire_wgsl::compile with Language::Wgsl),
//! // with CompileOptions { implicit_derivatives: false, .. } so it also runs in a compute shader.
//! let mut material = Material::from_compiled(&device, Language::Hlsl, &compiled)?;
//! material.set_param("tint", [1.0, 0.2, 0.2])?;
//! let bake = material.bake(&BakeDesc::new(512, 512))?;
//! bake.run(0.0)?;
//! let pixels = bake.read_srgb8(0)?;
//! # Ok(()) }
//! ```
//!
//! Notes: textures must be bound as raw (UNORM, not `_SRGB`) views, the generated code decodes them;
//! constant address modes are clamped (compushady samplers have no border color); materials compiled with
//! `host_derivatives` and closure-tree (`surface`) materials are not supported by the host templates.

mod bake;
mod host;
mod raster;

use ::shadewire::{AddressMode as SwAddress, FilterMode as SwFilter};
pub use ::shadewire::{Reflection, Type, Value};

pub use bake::{Bake, BakeDesc};
pub use raster::{MaterialRasterizer, RasterDesc, RasterUniforms, Vertex, create_vertex_buffer};

use crate::{
    AddressMode, Buffer, BufferDesc, CopyRegion, Device, Error, Filter, Format, HeapType, Result, Sampler, SamplerDesc,
    Texture, TextureDesc,
};

/// The language of a shadewire library.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    /// `shadewire_hlsl::compile`: DXC compiles it (D3D12, Vulkan; Metal through SPIRV-Cross).
    Hlsl,
    /// `shadewire_wgsl::compile`: naga compiles it (every backend; compute only).
    Wgsl,
}

/// A value for [`Material::set_param`]: a shadewire [`Value`] or a plain Rust value, interpreted with the
/// uniform's type (`[f32; 3]` is a color3 or a vector3, `f32` is splatted onto vectors).
pub trait IntoValue {
    fn into_value(self, ty: Type) -> Option<Value>;
}

impl IntoValue for Value {
    fn into_value(self, ty: Type) -> Option<Value> {
        let same = |a: Type, b: Type| a == b || a.component_count() == b.component_count() && is_float(a) && is_float(b);
        same(self.ty(), ty).then(|| Value::from_floats(ty, &self.floats()))
    }
}

fn is_float(ty: Type) -> bool {
    !matches!(ty, Type::Boolean | Type::Integer)
}

impl IntoValue for f32 {
    fn into_value(self, ty: Type) -> Option<Value> {
        match ty {
            Type::Boolean => Some(Value::Boolean(self != 0.0)),
            Type::Integer => Some(Value::Integer(self as i32)),
            Type::Matrix33 | Type::Matrix44 => None,
            ty => Some(Value::from_floats(ty, &vec![self; ty.component_count()])),
        }
    }
}

impl IntoValue for i32 {
    fn into_value(self, ty: Type) -> Option<Value> {
        match ty {
            Type::Integer => Some(Value::Integer(self)),
            Type::Boolean => Some(Value::Boolean(self != 0)),
            _ => None,
        }
    }
}

impl IntoValue for bool {
    fn into_value(self, ty: Type) -> Option<Value> {
        (ty == Type::Boolean).then_some(Value::Boolean(self))
    }
}

impl<const N: usize> IntoValue for [f32; N] {
    fn into_value(self, ty: Type) -> Option<Value> {
        (is_float(ty) && ty.component_count() == N).then(|| Value::from_floats(ty, &self))
    }
}

/// A shadewire material on a device: its code (registers moved to compushady's slots), the uniform
/// buffer, and a texture and sampler per reflected texture.
pub struct Material {
    device: Device,
    language: Language,
    code: String,
    reflection: Reflection,
    data: Vec<u8>,
    /// The uniform block in GPU memory and its staging buffer (none without uniforms).
    uniforms: Option<(Buffer, Buffer)>,
    textures: Vec<Texture>,
    samplers: Vec<Sampler>,
}

impl Material {
    /// A material from a shadewire back end's `code` and `reflection` (`Compiled::code`,
    /// `Compiled::reflection`).
    pub fn from_output(device: &Device, language: Language, code: &str, reflection: &Reflection) -> Result<Material> {
        let code = match language {
            Language::Hlsl => remap_hlsl_registers(code, reflection)?,
            // naga assigns WGSL resources to compushady's slots in (group, binding) order: the uniform
            // block is CBV 0, texture i SRV i, its sampler sampler i.
            Language::Wgsl => code.to_string(),
        };
        let mut data = vec![0u8; reflection.uniform_block_size as usize];
        for u in &reflection.uniforms {
            write_value(&mut data, u.offset as usize, &u.default)?;
        }
        let uniforms = if data.is_empty() {
            None
        } else {
            // D3D12 constant buffer views are 256 bytes granular.
            let size = (data.len() as u64).div_ceil(256) * 256;
            let gpu = device.create_buffer(BufferDesc { size, ..Default::default() })?;
            let staging = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() })?;
            Some((gpu, staging))
        };
        let mut textures = Vec::new();
        let mut samplers = Vec::new();
        for t in &reflection.textures {
            textures.push(texture_rgba8(device, 1, 1, &[255, 255, 255, 255])?);
            let address = |a: SwAddress| match a {
                SwAddress::Periodic => AddressMode::Wrap,
                SwAddress::Mirror => AddressMode::Mirror,
                SwAddress::Clamp | SwAddress::Constant => AddressMode::Clamp,
            };
            let filter = match t.filter {
                SwFilter::Closest => Filter::Point,
                SwFilter::Linear | SwFilter::Cubic => Filter::Linear,
            };
            samplers.push(device.create_sampler(SamplerDesc {
                address_mode_u: address(t.address[0]),
                address_mode_v: address(t.address[1]),
                address_mode_w: AddressMode::Wrap,
                filter_min: filter,
                filter_mag: filter,
            })?);
        }
        let material =
            Material { device: device.clone(), language, code, reflection: reflection.clone(), data, uniforms, textures, samplers };
        material.flush()?;
        Ok(material)
    }

    /// A material from a back end's [`Compiled`](::shadewire::shader::Compiled).
    pub fn from_compiled(device: &Device, language: Language, compiled: &::shadewire::shader::Compiled) -> Result<Material> {
        Self::from_output(device, language, &compiled.code, &compiled.reflection)
    }

    pub fn device(&self) -> &Device {
        &self.device
    }
    pub fn language(&self) -> Language {
        self.language
    }
    /// The library as bound by compushady (HLSL registers renumbered to `b0`, `t#`, `s#` in space 0).
    pub fn code(&self) -> &str {
        &self.code
    }
    pub fn reflection(&self) -> &Reflection {
        &self.reflection
    }

    /// The uniform called `name`, or the uniform a surface parameter called `name` passes straight through.
    fn uniform(&self, name: &str) -> Result<&::shadewire::reflection::UniformReflection> {
        let by_param = self.reflection.params.get(name).and_then(|p| p.uniform.as_deref());
        self.reflection
            .uniforms
            .iter()
            .find(|u| u.name == name)
            .or_else(|| by_param.and_then(|n| self.reflection.uniforms.iter().find(|u| u.name == n)))
            .ok_or_else(|| Error::Value(format!("the material has no uniform '{name}'")))
    }

    /// Set a uniform (by uniform name, or by the name of a surface parameter that is a uniform) and upload
    /// the block.
    pub fn set_param(&mut self, name: &str, value: impl IntoValue) -> Result<()> {
        let u = self.uniform(name)?;
        let ty = u.ty;
        let offset = u.offset as usize;
        let value =
            value.into_value(ty).ok_or_else(|| Error::Value(format!("'{name}' is a {}: wrong value type", ty.mtlx_name())))?;
        write_value(&mut self.data, offset, &value)?;
        self.flush()
    }

    /// The current value of a uniform.
    pub fn param(&self, name: &str) -> Result<Value> {
        let u = self.uniform(name)?;
        read_value(&self.data, u.offset as usize, u.ty)
    }

    /// The uniform names, in block order.
    pub fn param_names(&self) -> Vec<&str> {
        self.reflection.uniforms.iter().map(|u| u.name.as_str()).collect()
    }

    /// The uniform block as uploaded.
    pub fn uniform_data(&self) -> &[u8] {
        &self.data
    }

    fn flush(&self) -> Result<()> {
        if let Some((gpu, staging)) = &self.uniforms {
            staging.upload(&self.data, 0)?;
            staging.copy_to(gpu, &CopyRegion::default())?;
        }
        Ok(())
    }

    /// The index of the texture read from `file` (as reflected: the authored file name).
    pub fn texture_index(&self, file: &str) -> Option<usize> {
        self.reflection.textures.iter().position(|t| t.file == file)
    }

    /// Bind `texture` (a raw, non-sRGB view: the material decodes its colorspace) as texture `index`.
    /// Pipelines created afterwards see it.
    pub fn set_texture(&mut self, index: usize, texture: &Texture) -> Result<()> {
        let count = self.textures.len();
        let slot = self.textures.get_mut(index).ok_or_else(|| Error::Value(format!("texture {index} of {count}")))?;
        *slot = texture.clone();
        Ok(())
    }

    /// Create an RGBA8 texture from tightly packed rows (top row first) and bind it as texture `index`.
    pub fn set_texture_rgba8(&mut self, index: usize, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
        if rgba.len() != (width * height * 4) as usize {
            return Err(Error::Value(format!("{width}x{height} RGBA8 needs {} bytes, not {}", width * height * 4, rgba.len())));
        }
        let texture = texture_rgba8(&self.device, width, height, rgba)?;
        self.set_texture(index, &texture)
    }

    /// The bound textures, in SRV order.
    pub fn textures(&self) -> &[Texture] {
        &self.textures
    }
    /// The samplers, in sampler order (one per texture).
    pub fn samplers(&self) -> &[Sampler] {
        &self.samplers
    }
    /// The uniform buffer (CBV 0), if the material has uniforms.
    pub fn uniform_buffer(&self) -> Option<&Buffer> {
        self.uniforms.as_ref().map(|(gpu, _)| gpu)
    }

    /// The material's CBVs, SRVs and samplers, ready for a pipeline (the host's own come after them).
    fn bindings(&self) -> (Vec<&Buffer>, Vec<&Texture>, Vec<&Sampler>) {
        (self.uniform_buffer().into_iter().collect(), self.textures.iter().collect(), self.samplers.iter().collect())
    }

    /// The model's struct in the generated code (`StandardSurface` for `standard_surface`).
    fn struct_name(&self) -> String {
        ::shadewire::model_struct_name(&self.reflection.model)
    }

    /// The type of the surface field `name`.
    fn field_type(&self, name: &str) -> Result<Type> {
        self.reflection.params.get(name).map(|p| p.ty).ok_or_else(|| {
            let names: Vec<&str> = self.reflection.params.keys().map(|s| s.as_str()).collect();
            Error::Value(format!("the {} surface has no field '{name}' (it has {})", self.reflection.model, names.join(", ")))
        })
    }

    /// The field holding the material's color: `base_color` (or the model's name for it), `emission_color`
    /// for unlit materials.
    pub fn color_field(&self) -> Option<&str> {
        ["base_color", "diffuseColor", "baseColor", "emission_color", "color"]
            .into_iter()
            .find(|f| self.reflection.params.contains_key(*f))
    }
}

/// Write `value` at `offset` with the WGSL uniform layout shadewire reflects (booleans and integers as
/// 4 bytes, matrices as columns of vec4 for matrix33).
fn write_value(data: &mut [u8], offset: usize, value: &Value) -> Result<()> {
    let mut bytes = Vec::new();
    match value {
        Value::Boolean(b) => bytes.extend((*b as u32).to_le_bytes()),
        Value::Integer(i) => bytes.extend(i.to_le_bytes()),
        Value::Matrix33(m) => {
            for c in m.chunks(3) {
                bytes.extend(c.iter().chain(&[0.0]).flat_map(|f| f.to_le_bytes()));
            }
        }
        other => bytes.extend(other.floats().iter().flat_map(|f| f.to_le_bytes())),
    }
    let end = offset + bytes.len();
    if end > data.len() {
        return Err(Error::Value(format!("uniform at {offset}..{end} is outside the {} bytes block", data.len())));
    }
    data[offset..end].copy_from_slice(&bytes);
    Ok(())
}

fn read_value(data: &[u8], offset: usize, ty: Type) -> Result<Value> {
    let word = |i: usize| -> Result<[u8; 4]> {
        data.get(offset + i * 4..offset + i * 4 + 4)
            .map(|b| [b[0], b[1], b[2], b[3]])
            .ok_or_else(|| Error::Value("uniform outside the block".into()))
    };
    Ok(match ty {
        Type::Boolean => Value::Boolean(u32::from_le_bytes(word(0)?) != 0),
        Type::Integer => Value::Integer(i32::from_le_bytes(word(0)?)),
        Type::Matrix33 => {
            let mut f = Vec::new();
            for c in 0..3 {
                for r in 0..3 {
                    f.push(f32::from_le_bytes(word(c * 4 + r)?));
                }
            }
            Value::from_floats(ty, &f)
        }
        ty => {
            let f: Result<Vec<f32>> = (0..ty.component_count()).map(|i| Ok(f32::from_le_bytes(word(i)?))).collect();
            Value::from_floats(ty, &f?)
        }
    })
}

/// A default-heap RGBA8 texture holding `rgba` (tightly packed, top row first).
fn texture_rgba8(device: &Device, width: u32, height: u32, rgba: &[u8]) -> Result<Texture> {
    let texture = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
    let staging = device.create_buffer(BufferDesc { size: texture.size(), heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload2d(rgba, texture.row_pitch(), width, height, 4)?;
    staging.copy_to(&texture, &CopyRegion::default())?;
    Ok(texture)
}

/// Move shadewire's `register(b|t|s<binding>, space<group>)` declarations to compushady's slots: the
/// uniform block at `b0`, texture i at `t<i>`, its sampler at `s<i>`, all in space 0.
fn remap_hlsl_registers(code: &str, reflection: &Reflection) -> Result<String> {
    let group = reflection.group;
    let mut moves: Vec<(String, String)> = Vec::new();
    if let Some(b) = reflection.uniform_binding {
        moves.push((format!("register(b{b}, space{group})"), "register(b0, space0)".into()));
    }
    for (i, t) in reflection.textures.iter().enumerate() {
        moves.push((format!("register(t{}, space{group})", t.binding), format!("register(t{i}, space0)")));
        moves.push((format!("register(s{}, space{group})", t.sampler_binding), format!("register(s{i}, space0)")));
    }
    // Through placeholders, so a target can never be matched again as a source.
    let mut out = code.to_string();
    for (i, (from, _)) in moves.iter().enumerate() {
        if !out.contains(from.as_str()) {
            return Err(Error::Value(format!("the HLSL does not match its reflection: no '{from}'")));
        }
        out = out.replace(from.as_str(), &format!("register(@compushady{i}@)"));
    }
    for (i, (_, to)) in moves.iter().enumerate() {
        out = out.replace(&format!("register(@compushady{i}@)"), to);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_round_trip_through_the_block() {
        let mut data = vec![0u8; 64];
        write_value(&mut data, 0, &Value::Color3([1.0, 0.5, 0.25])).unwrap();
        write_value(&mut data, 12, &Value::Float(2.0)).unwrap();
        write_value(&mut data, 16, &Value::Boolean(true)).unwrap();
        assert_eq!(read_value(&data, 0, Type::Color3).unwrap(), Value::Color3([1.0, 0.5, 0.25]));
        assert_eq!(read_value(&data, 12, Type::Float).unwrap(), Value::Float(2.0));
        assert_eq!(read_value(&data, 16, Type::Boolean).unwrap(), Value::Boolean(true));
        assert!(write_value(&mut data, 60, &Value::Vector2([0.0; 2])).is_err());
    }

    #[test]
    fn into_value_uses_the_uniform_type() {
        assert_eq!([1.0, 2.0, 3.0].into_value(Type::Color3), Some(Value::Color3([1.0, 2.0, 3.0])));
        assert_eq!(0.5.into_value(Type::Vector2), Some(Value::Vector2([0.5, 0.5])));
        assert_eq!([1.0, 2.0].into_value(Type::Color3), None);
        assert_eq!(Value::Vector3([1.0, 2.0, 3.0]).into_value(Type::Color3), Some(Value::Color3([1.0, 2.0, 3.0])));
        assert_eq!(true.into_value(Type::Float), None);
    }
}
