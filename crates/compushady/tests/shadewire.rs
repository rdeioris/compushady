//! Shadewire materials baked and drawn on every device, against shadewire's own CPU interpreter.
#![cfg(feature = "shadewire")]

use ::shadewire::interpret::{ContextSource, TextureSource, eval_surface};
use ::shadewire::shader::{CompileOptions, Compiled};
use ::shadewire::{ContextRead, NodeKind, Space, TextureDesc as SwTextureDesc, TransformKind, Value};
use compushady::shadewire::{BakeDesc, Language, Material, RasterDesc, RasterUniforms, Vertex, create_vertex_buffer};
use compushady::*;
use shadewire_mtlx::{Resolver, to_ir};
use shadewire_nodes::IrOptions;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

fn languages() -> Vec<Language> {
    if shaders::dxc::available() { vec![Language::Hlsl, Language::Wgsl] } else { vec![Language::Wgsl] }
}

fn fixture(name: &str) -> String {
    std::fs::read_to_string(format!("{}/tests/shadewire/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn compile(text: &str, language: Language) -> Compiled {
    let ir = to_ir(text, None, None, &IrOptions::default(), &Resolver::default()).unwrap();
    let options = CompileOptions { implicit_derivatives: false, ..CompileOptions::default() };
    match language {
        Language::Hlsl => shadewire_hlsl::compile(&ir.dag, &ir.source, &options).unwrap(),
        Language::Wgsl => shadewire_wgsl::compile(&ir.dag, &ir.source, &options).unwrap(),
    }
}

/// The host state of the bake (and of the raster test's flat quad): a flat patch at uv.
struct Flat([f32; 2]);

impl ContextSource for Flat {
    fn read(&mut self, read: &ContextRead) -> Value {
        let [u, v] = self.0;
        match read {
            ContextRead::TexCoord { .. } => Value::Vector2([u, v]),
            ContextRead::Position(_) => Value::Vector3([u, v, 0.0]),
            ContextRead::Normal(_) => Value::Vector3([0.0, 0.0, 1.0]),
            ContextRead::Tangent(_) => Value::Vector3([1.0, 0.0, 0.0]),
            ContextRead::Bitangent(_) => Value::Vector3([0.0, 1.0, 0.0]),
            other => Value::zero(other.ty()),
        }
    }
    fn transform(&mut self, _: TransformKind, _: Space, _: Space, v: [f32; 3]) -> [f32; 3] {
        v
    }
}

/// An RGBA8 image (top row first) sampled with the closest filter, clamped.
struct Image {
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

impl TextureSource for Image {
    fn sample(&self, _: &SwTextureDesc, uv: [f32; 2]) -> Option<[f32; 4]> {
        let x = ((uv[0] * self.width as f32).floor() as i64).clamp(0, self.width as i64 - 1) as u32;
        let y = (((1.0 - uv[1]) * self.height as f32).floor() as i64).clamp(0, self.height as i64 - 1) as u32;
        let p = &self.rgba[((y * self.width + x) * 4) as usize..][..4];
        Some([p[0] as f32 / 255.0, p[1] as f32 / 255.0, p[2] as f32 / 255.0, p[3] as f32 / 255.0])
    }
}

/// The uv of texel (x, y) in the bake: texel centers, v up.
fn uv(x: u32, y: u32, w: u32, h: u32) -> [f32; 2] {
    [(x as f32 + 0.5) / w as f32, 1.0 - (y as f32 + 0.5) / h as f32]
}

/// Compare `texels` (field `field` over w x h) with the interpreter; returns the largest error.
fn max_error(compiled: &Compiled, textures: &dyn TextureSource, field: &str, texels: &[[f32; 4]], w: u32, h: u32) -> f32 {
    let mut worst = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            let surface = eval_surface(&compiled.dag, &mut Flat(uv(x, y, w, h)), textures);
            let ours = surface.iter().find(|(n, _)| n == field).unwrap().1.floats();
            let gpu = texels[(y * w + x) as usize];
            for (c, o) in ours.iter().enumerate() {
                let e = (o - gpu[c]).abs();
                assert!(!e.is_nan(), "{field} at ({x}, {y}): cpu {ours:?} gpu {gpu:?}");
                worst = worst.max(e);
            }
        }
    }
    worst
}

#[test]
fn bakes_match_the_interpreter() {
    for device in devices() {
        for language in languages() {
            for (name, fields) in [
                ("checkerboard.mtlx", vec!["base_color"]),
                ("noise2d.mtlx", vec!["base_color", "specular_roughness"]),
                ("fractal3d.mtlx", vec!["base_color", "specular_roughness"]),
            ] {
                let compiled = compile(&fixture(name), language);
                let material = Material::from_compiled(&device, language, &compiled).unwrap();
                let (w, h) = (32, 24);
                let bake = match material.bake(&BakeDesc::new(w, h).fields(&fields)) {
                    Err(Error::Unsupported(e)) => {
                        eprintln!("{:?} {language:?}: {e}, skipping", device.backend());
                        continue;
                    }
                    other => other.unwrap(),
                };
                bake.run(0.0).unwrap();
                for (i, field) in fields.iter().enumerate() {
                    let error = max_error(&compiled, &::shadewire::interpret::NoTextures, field, &bake.read(i).unwrap(), w, h);
                    assert!(error < 2e-3, "{:?} {language:?} {name} {field}: max error {error}", device.backend());
                }
            }
        }
    }
}

/// A tint uniform over a closest-filtered sRGB image.
const TINTED_IMAGE: &str = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <nodegraph name="g">
    <input name="tint" type="color3" value="1, 0.5, 0.5" />
    <input name="gain" type="float" value="1" />
    <texcoord name="uv" type="vector2" />
    <image name="img" type="color3">
      <input name="file" type="filename" value="a.png" colorspace="srgb_texture" />
      <input name="texcoord" type="vector2" nodename="uv" />
      <input name="filtertype" type="string" value="closest" />
      <input name="uaddressmode" type="string" value="clamp" />
      <input name="vaddressmode" type="string" value="clamp" />
    </image>
    <multiply name="tinted" type="color3"><input name="in1" type="color3" nodename="img" /><input name="in2" type="color3" interfacename="tint" /></multiply>
    <multiply name="out_color" type="color3"><input name="in1" type="color3" nodename="tinted" /><input name="in2" type="float" interfacename="gain" /></multiply>
    <output name="out" type="color3" nodename="out_color" />
  </nodegraph>
  <standard_surface name="s" type="surfaceshader">
    <input name="base_color" type="color3" nodegraph="g" output="out" />
  </standard_surface>
  <surfacematerial name="m" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>"#;

#[test]
fn params_and_textures() {
    let image = Image {
        width: 4,
        height: 3,
        rgba: (0..12u32).flat_map(|i| [(i * 20) as u8, (255 - i * 20) as u8, (i * 7 % 256) as u8, 255]).collect(),
    };
    for device in devices() {
        for language in languages() {
            let mut compiled = compile(TINTED_IMAGE, language);
            let mut material = Material::from_compiled(&device, language, &compiled).unwrap();
            assert_eq!(material.param("tint").unwrap(), Value::Color3([1.0, 0.5, 0.5]));
            assert_eq!(material.reflection().textures.len(), 1);
            let index = material.texture_index("a.png").unwrap();
            material.set_texture_rgba8(index, image.width, image.height, &image.rgba).unwrap();
            material.set_param("tint", [0.25, 1.0, 0.5]).unwrap();
            material.set_param("gain", 2.0).unwrap();
            assert!(material.set_param("tint", 1).is_err());
            assert!(material.set_param("nope", 1.0).is_err());
            // The interpreter reads uniforms' values from the DAG.
            for node in &mut compiled.dag.nodes {
                if let NodeKind::Uniform { name, value } = &mut node.kind {
                    match name.as_str() {
                        "tint" => *value = Value::Color3([0.25, 1.0, 0.5]),
                        "gain" => *value = Value::Float(2.0),
                        _ => {}
                    }
                }
            }
            let (w, h) = (8, 6);
            let bake = match material.bake(&BakeDesc::new(w, h)) {
                Err(Error::Unsupported(e)) => {
                    eprintln!("{:?} {language:?}: {e}, skipping", device.backend());
                    continue;
                }
                other => other.unwrap(),
            };
            bake.run(0.0).unwrap();
            let error = max_error(&compiled, &image, "base_color", &bake.read(0).unwrap(), w, h);
            assert!(error < 2e-3, "{:?} {language:?}: max error {error}", device.backend());
        }
    }
}

const UNLIT_NOISE: &str = r#"<?xml version="1.0"?>
<materialx version="1.39">
  <nodegraph name="NG">
    <input name="scale" type="float" value="6" />
    <texcoord name="uv" type="vector2" />
    <multiply name="tc" type="vector2"><input name="in1" type="vector2" nodename="uv" /><input name="in2" type="float" interfacename="scale" /></multiply>
    <noise2d name="color" type="color3"><input name="texcoord" type="vector2" nodename="tc" /><input name="amplitude" type="vector3" value="0.5, 0.5, 0.5" /><input name="pivot" type="float" value="0.5" /></noise2d>
    <output name="out" type="color3" nodename="color" />
  </nodegraph>
  <surface_unlit name="s" type="surfaceshader">
    <input name="emission_color" type="color3" nodegraph="NG" output="out" />
  </surface_unlit>
  <surfacematerial name="m" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="s" />
  </surfacematerial>
</materialx>"#;

#[test]
fn raster_matches_the_interpreter() {
    if !shaders::dxc::available() {
        return;
    }
    // A quad over the whole target: uv = (x, y) * 0.5 + 0.5, normal +Z.
    let corner = |x: f32, y: f32| Vertex {
        position: [x, y, 0.0],
        normal: [0.0, 0.0, 1.0],
        tangent: [1.0, 0.0, 0.0],
        uv: [x * 0.5 + 0.5, y * 0.5 + 0.5],
        _pad: 0.0,
    };
    let quad = [corner(-1.0, -1.0), corner(1.0, -1.0), corner(1.0, 1.0), corner(-1.0, -1.0), corner(1.0, 1.0), corner(-1.0, 1.0)];
    let compiled = compile(UNLIT_NOISE, Language::Hlsl);
    for device in devices() {
        if !device.capabilities().rasterizer || device.backend() == BackendKind::Wgpu {
            continue;
        }
        let (w, h) = (32, 32);
        let target = device.create_texture(TextureDesc::d2(w, h, Format::R32G32B32A32_FLOAT)).unwrap();
        let vertices = create_vertex_buffer(&device, &quad).unwrap();
        let mut material = Material::from_compiled(&device, Language::Hlsl, &compiled).unwrap();
        material.set_param("scale", 6.0).unwrap();
        let raster = material
            .create_rasterizer(&RasterDesc { target: &target, depth: None, vertices: &vertices, encode_srgb: false, ccw: true })
            .unwrap();
        raster.set_uniforms(&RasterUniforms::default()).unwrap();
        raster.clear([1.0, 0.0, 1.0, 1.0]).unwrap();
        raster.draw(6).unwrap();
        let rb = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        target.copy_to(&rb, &CopyRegion::default()).unwrap();
        let bytes = rb.readback2d(target.row_pitch(), w, h, 16).unwrap();
        let texels: Vec<[f32; 4]> = bytes
            .chunks_exact(16)
            .map(|p| std::array::from_fn(|c| f32::from_le_bytes([p[c * 4], p[c * 4 + 1], p[c * 4 + 2], p[c * 4 + 3]])))
            .collect();
        let error = max_error(&compiled, &::shadewire::interpret::NoTextures, "emission_color", &texels, w, h);
        // Interpolated uvs are not exactly the texel centers.
        assert!(error < 1e-2, "{:?}: max error {error}", device.backend());
    }
}

#[test]
fn wgsl_is_not_rasterized() {
    let compiled = compile(UNLIT_NOISE, Language::Wgsl);
    if let Some(device) = devices().into_iter().next() {
        let material = Material::from_compiled(&device, Language::Wgsl, &compiled).unwrap();
        assert!(matches!(material.raster_source(false), Err(Error::Unsupported(_))));
        assert!(material.bake_source(&["emission_color".into()], Format::R8G8B8A8_UNORM).unwrap().contains("rgba8unorm"));
    }
}
