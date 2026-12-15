//! Mip generation: each mip of a 2D texture drawn from the one above it, through render passes
//! of the public API (one fullscreen triangle a mip and slice, a linear sampler).

use crate::{AddressMode, ColorTarget, CommandList, CullMode, Error, Filter, GpuFuture, Load, RasterizerDesc, RenderPassDesc, Resource, Result, SamplerDesc, Shader, TextureDimension, ViewDesc};

#[cfg(feature = "naga")]
const SOURCE: &str = r#"
@group(0) @binding(1024) var t: texture_2d<f32>;
@group(0) @binding(3072) var s: sampler;
struct V { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> }
@vertex fn vs(@builtin(vertex_index) i: u32) -> V {
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    return V(vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0), uv);
}
@fragment fn ps(v: V) -> @location(0) vec4<f32> {
    return textureSampleLevel(t, s, v.uv, 0.0);
}
"#;

#[cfg(all(not(feature = "naga"), feature = "dxc"))]
const SOURCE: &str = r#"
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
struct V { float4 position : SV_Position; float2 uv : TEXCOORD0; };
V vs(uint i : SV_VertexID) {
    V v;
    v.uv = float2((i << 1) & 2, i & 2);
    v.position = float4(v.uv.x * 2.0 - 1.0, 1.0 - v.uv.y * 2.0, 0.0, 1.0);
    return v;
}
float4 ps(V v) : SV_Target0 { return t.SampleLevel(s, v.uv, 0.0); }
"#;

#[cfg(feature = "naga")]
fn stages() -> Result<(Shader, Shader)> {
    Ok((crate::shaders::wgsl(SOURCE, "vs"), crate::shaders::wgsl(SOURCE, "ps")))
}

#[cfg(all(not(feature = "naga"), feature = "dxc"))]
fn stages() -> Result<(Shader, Shader)> {
    Ok((crate::shaders::hlsl(SOURCE, "vs", "vs_6_0"), crate::shaders::hlsl(SOURCE, "ps", "ps_6_0")))
}

#[cfg(not(any(feature = "naga", feature = "dxc")))]
fn stages() -> Result<(Shader, Shader)> {
    Err(Error::Unsupported("generate_mips needs a shader compiler: the naga or dxc feature".into()))
}

/// Record the passes that fill mips `1..` of `texture` (see `CommandList::generate_mips`).
pub(crate) fn record(list: &mut CommandList, texture: &Resource) -> Result<()> {
    let t = texture.info().texture.ok_or_else(|| Error::Value("generate_mips takes a texture".into()))?;
    if texture.inner.is_view() {
        return Err(Error::Value("generate_mips takes the texture, not a view of it".into()));
    }
    if t.dimension != TextureDimension::D2 || t.samples > 1 {
        return Err(Error::Value("generate_mips takes 2D textures of one sample (arrays and cubes slice by slice)".into()));
    }
    if t.format.is_depth() || t.format.is_integer() || t.format.is_compressed() {
        return Err(Error::Value(format!("generate_mips of {}: depth, integer and compressed formats have no filtered mips", t.format.name().unwrap_or("?"))));
    }
    if t.mips <= 1 {
        return Ok(());
    }
    let device = &texture.device;
    let (vs, ps) = stages()?;
    let sampler = device.create_sampler(SamplerDesc {
        address_mode_u: AddressMode::Clamp,
        address_mode_v: AddressMode::Clamp,
        address_mode_w: AddressMode::Clamp,
        filter_min: Filter::Linear,
        filter_mag: Filter::Linear,
        ..Default::default()
    })?;
    let level = |mip: u32, slice: u32| texture.view(&ViewDesc { mips: mip..mip + 1, slices: slice..slice + 1, ..ViewDesc::new() });
    let first = level(0, 0)?;
    let pipeline = device.create_rasterizer(&vs, &ps, RasterizerDesc { rtv_formats: &[t.format], srv: &[&first], samplers: &[&sampler], cull: CullMode::None, ..Default::default() })?;
    for slice in 0..t.slices.max(1) {
        for mip in 1..t.mips {
            let (src, dst) = (level(mip - 1, slice)?, level(mip, slice)?);
            // Each draw records the bindings of its moment.
            pipeline.bind_srv(0, &src)?;
            list.begin_render(&RenderPassDesc { color: &[ColorTarget::new(&dst, Load::DontCare, true)], depth: None })?;
            list.draw(&pipeline, 3, 1, 0, 0, &[])?;
            list.end_render()?;
        }
    }
    Ok(())
}

impl Resource {
    /// Fill every mip of this texture below the first from the one above it, then wait: each
    /// texel the linear average of the texels it covers (a box filter for even sizes).
    ///
    /// For 2D textures of one sample, slice by slice (the faces of a cube are not filtered
    /// across their edges), in a format the device can draw into and filter: depth, integer
    /// and compressed formats are `Error::Value`. A texture of one mip is left as it is. sRGB
    /// formats are averaged in linear light.
    pub fn generate_mips(&self) -> Result<()> {
        crate::Device::finish(self.generate_mips_submit()?)
    }

    /// Queue [`generate_mips`](Self::generate_mips) without waiting.
    pub fn generate_mips_submit(&self) -> Result<crate::Fence> {
        self.device.one_shot(|l| l.generate_mips(self))
    }

    /// `generate_mips` as a future.
    pub fn generate_mips_async(&self) -> GpuFuture {
        GpuFuture::from_result(self.generate_mips_submit())
    }
}
