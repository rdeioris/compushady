//! Drawing a material with a [`Rasterizer`]: a vertex shader fetching [`Vertex`]es from a structured
//! buffer (SRV after the material's textures) and transforming them with [`RasterUniforms`] (CBV after the
//! material's uniform block), and a pixel shader evaluating the material and lighting its surface with a
//! preview model: Lambert diffuse and a normalized Blinn-Phong highlight from one directional light, an
//! ambient term and the emission. HLSL only (DXC: D3D12 and Vulkan).

use super::host::{self, cast};
use super::{Language, Material};
use crate::{
    Buffer, BufferDesc, CopyRegion, Device, Error, HeapType, Rasterizer, RasterizerDesc, Result, Shader, Texture, shaders,
};
use ::shadewire::Type;

/// A vertex of [`Material::create_rasterizer`]'s structured buffer (48 bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 3],
    pub uv: [f32; 2],
    pub _pad: f32,
}

impl Vertex {
    pub const STRIDE: u32 = 48;

    fn bytes(&self) -> impl Iterator<Item = u8> + '_ {
        self.position.iter().chain(&self.normal).chain(&self.tangent).chain(&self.uv).chain([&self._pad]).flat_map(|f| f.to_le_bytes())
    }
}

/// A default-heap structured buffer of `vertices` (a triangle list) for [`RasterDesc::vertices`].
pub fn create_vertex_buffer(device: &Device, vertices: &[Vertex]) -> Result<Buffer> {
    if vertices.is_empty() {
        return Err(Error::Value("no vertices".into()));
    }
    let data: Vec<u8> = vertices.iter().flat_map(|v| v.bytes().collect::<Vec<_>>()).collect();
    let size = data.len() as u64;
    let buffer = device.create_buffer(BufferDesc { size, stride: Vertex::STRIDE, ..Default::default() })?;
    let staging = device.create_buffer(BufferDesc { size, heap_type: HeapType::Upload, ..Default::default() })?;
    staging.upload(&data, 0)?;
    staging.copy_to(&buffer, &CopyRegion::default())?;
    Ok(buffer)
}

/// The per-draw values of the raster pass. Matrices are row-major and transform column vectors
/// (`clip = view_proj * world`, `world = model * object`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RasterUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub model: [[f32; 4]; 4],
    /// The inverse of `model` (space transforms and normals).
    pub model_inv: [[f32; 4]; 4],
    pub camera_position: [f32; 3],
    pub time: f32,
    /// Direction towards the light (world space).
    pub light_direction: [f32; 3],
    pub frame: f32,
    pub light_color: [f32; 3],
    pub ambient: f32,
}

const IDENTITY: [[f32; 4]; 4] = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

impl Default for RasterUniforms {
    fn default() -> RasterUniforms {
        RasterUniforms {
            view_proj: IDENTITY,
            model: IDENTITY,
            model_inv: IDENTITY,
            camera_position: [0.0, 0.0, 3.0],
            time: 0.0,
            light_direction: [0.577, 0.577, 0.577],
            frame: 0.0,
            light_color: [1.0, 1.0, 1.0],
            ambient: 0.15,
        }
    }
}

impl RasterUniforms {
    fn bytes(&self) -> Vec<u8> {
        let mut f: Vec<f32> = Vec::with_capacity(60);
        for m in [&self.view_proj, &self.model, &self.model_inv] {
            f.extend(m.iter().flatten());
        }
        f.extend(self.camera_position);
        f.push(self.time);
        f.extend(self.light_direction);
        f.push(self.frame);
        f.extend(self.light_color);
        f.push(self.ambient);
        f.iter().flat_map(|x| x.to_le_bytes()).collect()
    }
}

/// Targets and geometry of [`Material::create_rasterizer`].
#[derive(Clone, Copy)]
pub struct RasterDesc<'a> {
    /// The color target (any float or UNORM RGBA format).
    pub target: &'a Texture,
    /// Optional `D32_FLOAT` depth target.
    pub depth: Option<&'a Texture>,
    /// [`create_vertex_buffer`]'s buffer.
    pub vertices: &'a Buffer,
    /// Encode the linear result as sRGB (for an 8-bit UNORM target shown as is).
    pub encode_srgb: bool,
    /// Counter-clockwise triangles are front facing.
    pub ccw: bool,
}

/// A material's raster pass with its per-draw uniforms.
pub struct MaterialRasterizer {
    rasterizer: Rasterizer,
    host: Buffer,
    staging: Buffer,
}

impl MaterialRasterizer {
    pub fn set_uniforms(&self, uniforms: &RasterUniforms) -> Result<()> {
        self.staging.upload(&uniforms.bytes(), 0)?;
        self.staging.copy_to(&self.host, &CopyRegion::default())
    }
    /// Clear the color target to `color` and the depth target to 1.
    pub fn clear(&self, color: [f32; 4]) -> Result<()> {
        self.rasterizer.clear(color)
    }
    /// Draw `vertex_count` vertices (a triangle list) and wait.
    pub fn draw(&self, vertex_count: u32) -> Result<()> {
        self.rasterizer.draw(vertex_count, 1, 0, 0, &[])
    }
    pub fn rasterizer(&self) -> &Rasterizer {
        &self.rasterizer
    }
}

impl Material {
    fn field_expr(&self, names: &[&str], ty: Type, fallback: &str) -> Result<String> {
        for name in names {
            if let Some(p) = self.reflection.params.get(*name) {
                let n = match p.ty {
                    Type::Float => 1,
                    Type::Vector2 => 2,
                    Type::Vector3 | Type::Color3 => 3,
                    Type::Vector4 | Type::Color4 => 4,
                    _ => continue,
                };
                return cast(Language::Hlsl, &format!("s.{name}"), n, ty);
            }
        }
        Ok(fallback.to_string())
    }

    /// The pixel shader's shading: `color` (float3, linear) from the surface `s`.
    fn shading(&self) -> Result<String> {
        let f = |names: &[&str], ty: Type, fallback: &str| self.field_expr(names, ty, fallback);
        if self.reflection.model == "surface_unlit" {
            return Ok(format!("    float3 color = {};\n", f(&["emission_color"], Type::Color3, "float3(1.0, 1.0, 1.0)")?));
        }
        let base = f(&["base_color", "diffuseColor", "baseColor"], Type::Color3, "float3(0.8, 0.8, 0.8)")?;
        let weight = f(&["base", "base_weight"], Type::Float, "1.0")?;
        let metal = f(&["metalness", "base_metalness", "metallic"], Type::Float, "0.0")?;
        let rough = f(&["specular_roughness", "roughness"], Type::Float, "0.5")?;
        let normal = f(&["normal", "geometry_normal"], Type::Vector3, "sw_normal_world")?;
        // standard_surface: emission * emission_color; open_pbr_surface: luminance in nits (1000 = 1).
        let emission = if self.reflection.params.contains_key("emission_luminance") {
            format!("{} * ({} / 1000.0)", f(&["emission_color"], Type::Color3, "0.0")?, f(&["emission_luminance"], Type::Float, "0.0")?)
        } else if self.reflection.params.contains_key("emissive") || self.reflection.params.contains_key("emissiveColor") {
            f(&["emissive", "emissiveColor"], Type::Color3, "0.0")?
        } else {
            format!("{} * {}", f(&["emission_color"], Type::Color3, "0.0")?, f(&["emission"], Type::Float, "0.0")?)
        };
        Ok(format!(
            "    float3 base = {base} * {weight};\n\
             \x20   float metal = saturate({metal});\n\
             \x20   float rough = clamp({rough}, 0.04, 1.0);\n\
             \x20   float3 N = normalize({normal});\n\
             \x20   float3 V = normalize(sw_raster.camera_time.xyz - sw_position_world);\n\
             \x20   float3 L = normalize(sw_raster.light_frame.xyz);\n\
             \x20   float3 H = normalize(L + V);\n\
             \x20   float ndl = saturate(dot(N, L));\n\
             \x20   float a2 = rough * rough * rough * rough;\n\
             \x20   float shininess = max(2.0 / a2 - 2.0, 1.0);\n\
             \x20   float spec = pow(saturate(dot(N, H)), shininess) * (shininess + 8.0) / 25.1327;\n\
             \x20   float3 f0 = lerp((float3)0.04, base, metal);\n\
             \x20   float3 light = sw_raster.light_ambient.xyz;\n\
             \x20   float3 color = base * (1.0 - metal) * (sw_raster.light_ambient.w + ndl * light) + f0 * spec * ndl * light\n\
             \x20       + f0 * sw_raster.light_ambient.w * metal + {emission};\n"
        ))
    }

    /// The HLSL of the raster pass: the material, the host functions, `vs` and `ps`.
    pub fn raster_source(&self, encode_srgb: bool) -> Result<String> {
        if self.language != Language::Hlsl {
            return Err(Error::Unsupported("rasterizing a WGSL material (compile it with shadewire_hlsl)".into()));
        }
        if self.reflection.closure.is_some() {
            return Err(Error::Unsupported("drawing a closure-tree (surface) material: compile it to a named model".into()));
        }
        let ncbv = self.uniform_buffer().is_some() as u32;
        let ntex = self.textures.len();
        let mut src = self.code.clone();
        src.push('\n');
        src.push_str(&host::host_code(Language::Hlsl, &self.reflection)?);
        let encode = if encode_srgb {
            "    color = saturate(color);\n    color = lerp(color * 12.92, 1.055 * pow(color, 1.0 / 2.4) - 0.055, step(0.0031308, color));\n"
        } else {
            ""
        };
        src.push_str(&format!(
            r#"
struct SwRasterHost {{
    row_major float4x4 view_proj;
    row_major float4x4 model;
    row_major float4x4 model_inv;
    float4 camera_time;
    float4 light_frame;
    float4 light_ambient;
}};
ConstantBuffer<SwRasterHost> sw_raster : register(b{ncbv});
struct SwVertex {{ float3 position; float3 normal; float3 tangent; float2 uv; float pad; }};
StructuredBuffer<SwVertex> sw_vertices : register(t{ntex});

struct SwVaryings {{
    float4 position : SV_Position;
    float3 position_world : TEXCOORD0;
    float3 position_object : TEXCOORD1;
    float3 normal_world : TEXCOORD2;
    float3 normal_object : TEXCOORD3;
    float3 tangent_world : TEXCOORD4;
    float3 tangent_object : TEXCOORD5;
    float2 uv : TEXCOORD6;
}};

SwVaryings vs(uint id : SV_VertexID) {{
    SwVertex v = sw_vertices[id];
    SwVaryings o;
    float4 world = mul(sw_raster.model, float4(v.position, 1.0));
    o.position = mul(sw_raster.view_proj, world);
    o.position_world = world.xyz;
    o.position_object = v.position;
    o.normal_world = mul(float4(v.normal, 0.0), sw_raster.model_inv).xyz;
    o.normal_object = v.normal;
    o.tangent_world = mul(sw_raster.model, float4(v.tangent, 0.0)).xyz;
    o.tangent_object = v.tangent;
    o.uv = v.uv;
    return o;
}}

float4 ps(SwVaryings i) : SV_Target {{
    sw_uv = i.uv;
    sw_position_world = i.position_world;
    sw_position_object = i.position_object;
    sw_normal_world = normalize(i.normal_world);
    sw_normal_object = normalize(i.normal_object);
    sw_tangent_world = normalize(i.tangent_world);
    sw_tangent_object = normalize(i.tangent_object);
    sw_bitangent_world = cross(sw_normal_world, sw_tangent_world);
    sw_bitangent_object = cross(sw_normal_object, sw_tangent_object);
    sw_view_world = normalize(sw_raster.camera_time.xyz - i.position_world);
    sw_view_object = normalize(mul(sw_raster.model_inv, float4(sw_view_world, 0.0)).xyz);
    sw_time = sw_raster.camera_time.w;
    sw_frame = sw_raster.light_frame.w;
    sw_model = sw_raster.model;
    sw_model_inv = sw_raster.model_inv;
    {struct_name} s = shadewire_eval_surface();
{shading}{encode}    return float4(color, 1.0);
}}
"#,
            struct_name = self.struct_name(),
            shading = self.shading()?,
        ));
        Ok(src)
    }

    /// The vertex and pixel [`Shader`]s of [`Material::raster_source`].
    pub fn raster_shaders(&self, encode_srgb: bool) -> Result<(Shader, Shader)> {
        let src = self.raster_source(encode_srgb)?;
        Ok((shaders::hlsl(src.clone(), "vs", "vs_6_0"), shaders::hlsl(src, "ps", "ps_6_0")))
    }

    /// A raster pass drawing the material over `desc.vertices` into `desc.target`, with the material's
    /// current uniform buffer and textures.
    pub fn create_rasterizer(&self, desc: &RasterDesc<'_>) -> Result<MaterialRasterizer> {
        let (vs, ps) = self.raster_shaders(desc.encode_srgb)?;
        let device = &self.device;
        let host = device.create_buffer(BufferDesc { size: 256, ..Default::default() })?;
        let staging = device.create_buffer(BufferDesc { size: 256, heap_type: HeapType::Upload, ..Default::default() })?;
        let (mut cbv, mut srv, samplers) = self.bindings();
        cbv.push(&host);
        srv.push(desc.vertices);
        let rasterizer = device.create_rasterizer(
            &vs,
            &ps,
            RasterizerDesc { rtv: &[desc.target], dsv: desc.depth, cbv: &cbv, srv: &srv, samplers: &samplers, ccw: desc.ccw, ..Default::default() },
        )?;
        let r = MaterialRasterizer { rasterizer, host, staging };
        r.set_uniforms(&RasterUniforms::default())?;
        Ok(r)
    }
}
