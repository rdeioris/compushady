//! Baking a material into textures with a compute shader: one thread per texel, the material evaluated at
//! the texel's uv over the unit square (v up: the top row is v = 1), on a flat patch (normal +Z).

use super::host::{self, flat_state, to_float4};
use super::{Language, Material};
use crate::{
    Buffer, BufferDesc, Compute, ComputeDesc, CopyRegion, Error, Format, HeapType, Result, Shader, Texture, TextureDesc,
    shaders,
};

/// What [`Material::bake`] writes.
#[derive(Debug, Clone)]
pub struct BakeDesc {
    pub width: u32,
    pub height: u32,
    /// The surface fields to bake, one texture each; empty bakes [`Material::color_field`].
    pub fields: Vec<String>,
    /// `R32G32B32A32_FLOAT` (the default), `R16G16B16A16_FLOAT` or `R8G8B8A8_UNORM`. Values are linear
    /// (the material's working colorspace); see [`Bake::read_srgb8`] for display.
    pub format: Format,
}

impl BakeDesc {
    /// The color field at `width` x `height`, as 32-bit floats.
    pub fn new(width: u32, height: u32) -> BakeDesc {
        BakeDesc { width, height, fields: Vec::new(), format: Format::R32G32B32A32_FLOAT }
    }
    pub fn fields(mut self, fields: &[&str]) -> BakeDesc {
        self.fields = fields.iter().map(|f| f.to_string()).collect();
        self
    }
    pub fn format(mut self, format: Format) -> BakeDesc {
        self.format = format;
        self
    }
}

/// A material baked into textures: [`Bake::run`] (re)evaluates it, the `read` methods fetch the texels.
pub struct Bake {
    device: crate::Device,
    compute: Compute,
    targets: Vec<Texture>,
    fields: Vec<String>,
    host: Buffer,
    staging: Buffer,
    width: u32,
    height: u32,
    format: Format,
}

const GROUP: u32 = 8;

fn storage_format(format: Format) -> Result<&'static str> {
    match format {
        Format::R32G32B32A32_FLOAT => Ok("rgba32float"),
        Format::R16G16B16A16_FLOAT => Ok("rgba16float"),
        Format::R8G8B8A8_UNORM => Ok("rgba8unorm"),
        other => Err(Error::Value(format!("cannot bake into {other:?}: use R32G32B32A32_FLOAT, R16G16B16A16_FLOAT or R8G8B8A8_UNORM"))),
    }
}

impl Material {
    fn bake_fields(&self, desc: &BakeDesc) -> Result<Vec<String>> {
        if desc.fields.is_empty() {
            let field = self.color_field().ok_or_else(|| {
                Error::Value(format!("the {} surface has no color field: name the fields to bake", self.reflection.model))
            })?;
            Ok(vec![field.to_string()])
        } else {
            Ok(desc.fields.clone())
        }
    }

    /// The compute shader [`Material::bake`] runs: the material, the host functions and `main`, writing
    /// `fields` into UAVs 0.. (`format` matters to WGSL only).
    pub fn bake_source(&self, fields: &[String], format: Format) -> Result<String> {
        if self.reflection.approximations.iter().any(|a| a.contains("fragment stage only")) {
            return Err(Error::Unsupported(
                "baking a material with screen-space derivatives (it runs in a fragment stage only)".into(),
            ));
        }
        if self.reflection.closure.is_some() {
            return Err(Error::Unsupported("baking a closure-tree (surface) material: compile it to a named model".into()));
        }
        let lang = self.language;
        let mut src = self.code.clone();
        src.push('\n');
        src.push_str(&host::host_code(lang, &self.reflection)?);
        let mut stores = String::new();
        for (i, field) in fields.iter().enumerate() {
            let ty = self.field_type(field)?;
            let value = to_float4(lang, &format!("s.{field}"), ty)?;
            stores.push_str(&match lang {
                Language::Hlsl => format!("    sw_out{i}[id.xy] = {value};\n"),
                Language::Wgsl => format!("    textureStore(sw_out{i}, vec2<i32>(id.xy), {value});\n"),
            });
        }
        let ncbv = self.uniform_buffer().is_some() as u32;
        match lang {
            Language::Hlsl => {
                src.push_str(&format!(
                    "struct SwBakeHost {{ float time; float frame; uint width; uint height; }};\n\
                     ConstantBuffer<SwBakeHost> sw_bake : register(b{ncbv});\n"
                ));
                for i in 0..fields.len() {
                    src.push_str(&format!("RWTexture2D<float4> sw_out{i} : register(u{i});\n"));
                }
                let state = flat_state(lang, "float2((id.x + 0.5) / sw_bake.width, 1.0 - (id.y + 0.5) / sw_bake.height)", "sw_bake.time", "sw_bake.frame");
                src.push_str(&format!(
                    "[numthreads({GROUP}, {GROUP}, 1)]\nvoid main(uint3 id : SV_DispatchThreadID) {{\n    \
                     if (id.x >= sw_bake.width || id.y >= sw_bake.height) {{ return; }}\n{}    {} s = shadewire_eval_surface();\n{stores}}}\n",
                    indent(&state),
                    self.struct_name()
                ));
            }
            Language::Wgsl => {
                // After the material's group, so its resources keep the first slots of each class.
                let group = self.reflection.group + 1;
                let storage = storage_format(format)?;
                src.push_str(&format!(
                    "struct SwBakeHost {{ time: f32, frame: f32, width: u32, height: u32 }}\n\
                     @group({group}) @binding(0) var<uniform> sw_bake: SwBakeHost;\n"
                ));
                for i in 0..fields.len() {
                    src.push_str(&format!(
                        "@group({group}) @binding({}) var sw_out{i}: texture_storage_2d<{storage}, write>;\n",
                        i + 1
                    ));
                }
                let state = flat_state(
                    lang,
                    "vec2<f32>((f32(id.x) + 0.5) / f32(sw_bake.width), 1.0 - (f32(id.y) + 0.5) / f32(sw_bake.height))",
                    "sw_bake.time",
                    "sw_bake.frame",
                );
                src.push_str(&format!(
                    "@compute @workgroup_size({GROUP}, {GROUP}, 1)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {{\n    \
                     if (id.x >= sw_bake.width || id.y >= sw_bake.height) {{ return; }}\n{}    let s = shadewire_eval_surface();\n{stores}}}\n",
                    indent(&state)
                ));
            }
        }
        Ok(src)
    }

    /// The compute [`Shader`] of [`Material::bake_source`].
    pub fn bake_shader(&self, fields: &[String], format: Format) -> Result<Shader> {
        let src = self.bake_source(fields, format)?;
        Ok(match self.language {
            Language::Hlsl => shaders::hlsl(src, "main", "cs_6_0"),
            Language::Wgsl => shaders::wgsl(src, "main"),
        })
    }

    /// A compute pipeline baking the material into `desc.fields.len()` textures (the color field when
    /// empty), with the material's current uniform buffer and textures. Call [`Bake::run`] to fill them.
    pub fn bake(&self, desc: &BakeDesc) -> Result<Bake> {
        storage_format(desc.format)?;
        let fields = self.bake_fields(desc)?;
        let shader = self.bake_shader(&fields, desc.format)?;
        let device = &self.device;
        let targets: Vec<Texture> = fields
            .iter()
            .map(|_| device.create_texture(TextureDesc::d2(desc.width, desc.height, desc.format)))
            .collect::<Result<_>>()?;
        let host = device.create_buffer(BufferDesc { size: 256, ..Default::default() })?;
        let staging = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() })?;
        let (mut cbv, srv, samplers) = self.bindings();
        cbv.push(&host);
        let uav: Vec<&Texture> = targets.iter().collect();
        let compute = device.create_compute(&shader, ComputeDesc { cbv: &cbv, srv: &srv, uav: &uav, samplers: &samplers, ..Default::default() })?;
        Ok(Bake { device: device.clone(), compute, targets, fields, host, staging, width: desc.width, height: desc.height, format: desc.format })
    }
}

fn indent(s: &str) -> String {
    s.lines().map(|l| format!("    {l}\n")).collect()
}

impl Bake {
    /// Evaluate the material into the targets at `time` (`shadewire_host_time`; frame is `time * 60`).
    pub fn run(&self, time: f32) -> Result<()> {
        let mut data = Vec::with_capacity(16);
        data.extend(time.to_le_bytes());
        data.extend((time * 60.0).floor().to_le_bytes());
        data.extend(self.width.to_le_bytes());
        data.extend(self.height.to_le_bytes());
        self.staging.upload(&data, 0)?;
        self.staging.copy_to(&self.host, &CopyRegion::default())?;
        self.compute.dispatch(self.width.div_ceil(GROUP), self.height.div_ceil(GROUP), 1, &[])
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn fields(&self) -> &[String] {
        &self.fields
    }
    /// The texture holding field `index`.
    pub fn target(&self, index: usize) -> &Texture {
        &self.targets[index]
    }
    pub fn compute(&self) -> &Compute {
        &self.compute
    }

    /// Field `index` as RGBA floats, row-major, top row first.
    pub fn read(&self, index: usize) -> Result<Vec<[f32; 4]>> {
        let target = self.targets.get(index).ok_or_else(|| Error::Value(format!("no baked field {index}")))?;
        let readback = self.device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
        target.copy_to(&readback, &CopyRegion::default())?;
        let bpp = self.format.pixel_size().unwrap_or(16);
        let bytes = readback.readback2d(target.row_pitch(), self.width, self.height, bpp)?;
        Ok(bytes
            .chunks_exact(bpp as usize)
            .map(|p| {
                let mut out = [0.0f32; 4];
                for (c, o) in out.iter_mut().enumerate() {
                    *o = match self.format {
                        Format::R32G32B32A32_FLOAT => f32::from_le_bytes([p[c * 4], p[c * 4 + 1], p[c * 4 + 2], p[c * 4 + 3]]),
                        Format::R16G16B16A16_FLOAT => half_to_f32(u16::from_le_bytes([p[c * 2], p[c * 2 + 1]])),
                        _ => p[c] as f32 / 255.0,
                    };
                }
                out
            })
            .collect())
    }

    /// Field `index` as 8-bit sRGB-encoded RGBA (for an image file), row-major, top row first.
    pub fn read_srgb8(&self, index: usize) -> Result<Vec<u8>> {
        let encode = |c: f32| {
            let c = c.clamp(0.0, 1.0);
            let s = if c <= 0.0031308 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            (s * 255.0 + 0.5) as u8
        };
        Ok(self
            .read(index)?
            .iter()
            .flat_map(|p| [encode(p[0]), encode(p[1]), encode(p[2]), (p[3].clamp(0.0, 1.0) * 255.0 + 0.5) as u8])
            .collect())
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as f32;
    sign * match exp {
        0 => mant * 2f32.powi(-24),
        31 => {
            if mant == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        e => (1.0 + mant / 1024.0) * 2f32.powi(e - 15),
    }
}
