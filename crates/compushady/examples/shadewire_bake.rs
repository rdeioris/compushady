//! A MaterialX material compiled by shadewire, baked into an image with a compute shader and drawn on a
//! sphere with the Rasterizer.
//!
//! `cargo run -p compushady --features shadewire --example shadewire_bake -- [file.mtlx] [d3d12|vulkan|metal|wgpu] [--wgsl]`
//!
//! Writes `shadewire_bake.png` (the base color over the unit uv square), `shadewire_bake_param.png` (the
//! same after `set_param` on the first color uniform) and, with HLSL on a backend with a rasterizer,
//! `shadewire_sphere.png`. The default material is MaterialX's `standard_surface_marble_solid.mtlx`.
//! HLSL needs DXC (`COMPUSHADY_DXC_PATH`); `--wgsl` uses shadewire's WGSL back end and naga (bake only).

use compushady::shadewire::{BakeDesc, Language, Material, RasterDesc, RasterUniforms, Value, Vertex, create_vertex_buffer};
use compushady::*;
use ::shadewire::shader::CompileOptions;
use shadewire_mtlx::{Resolver, to_ir};
use shadewire_nodes::IrOptions;

type AnyResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn save_png(path: &str, width: u32, height: u32, rgba: &[u8]) -> AnyResult<()> {
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut encoder = png::Encoder::new(file, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(rgba)?;
    println!("saved {path}");
    Ok(())
}

/// A unit UV sphere, counter-clockwise seen from outside.
fn sphere(rings: u32, segments: u32) -> Vec<Vertex> {
    use std::f32::consts::PI;
    let at = |i: u32, j: u32| {
        let (u, v) = (j as f32 / segments as f32, i as f32 / rings as f32);
        let (phi, theta) = (u * 2.0 * PI, v * PI);
        let n = [theta.sin() * phi.cos(), theta.cos(), -theta.sin() * phi.sin()];
        Vertex { position: n, normal: n, tangent: [-phi.sin(), 0.0, -phi.cos()], uv: [u, 1.0 - v], _pad: 0.0 }
    };
    let mut out = Vec::new();
    for i in 0..rings {
        for j in 0..segments {
            let (a, b, c, d) = (at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1));
            out.extend([a, b, c, a, c, d]);
        }
    }
    out
}

fn mul(a: &[[f32; 4]; 4], b: &[[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut m = [[0.0; 4]; 4];
    for (r, row) in m.iter_mut().enumerate() {
        for (c, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[r][k] * b[k][c]).sum();
        }
    }
    m
}

fn rotation_y(angle: f32) -> [[f32; 4]; 4] {
    let (s, c) = angle.sin_cos();
    [[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]]
}

fn main() -> AnyResult<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let wgsl = args.iter().any(|a| a == "--wgsl");
    let path = args
        .iter()
        .find(|a| a.ends_with(".mtlx"))
        .cloned()
        .unwrap_or_else(|| concat!(env!("CARGO_MANIFEST_DIR"), "/examples/shadewire/standard_surface_marble_solid.mtlx").into());
    let backend = args.iter().find_map(|a| BackendKind::from_name(a)).unwrap_or_else(BackendKind::platform_default);

    // MaterialX -> shadewire IR -> a shader library + reflection. No implicit derivatives, so the same
    // code runs in the compute bake and in the pixel shader.
    let text = std::fs::read_to_string(&path)?;
    let ir = to_ir(&text, Some(&path), None, &IrOptions::default(), &Resolver::default())?;
    let options = CompileOptions { implicit_derivatives: false, ..CompileOptions::default() };
    let (language, compiled) = if wgsl {
        (Language::Wgsl, shadewire_wgsl::compile(&ir.dag, &ir.source, &options)?)
    } else {
        (Language::Hlsl, shadewire_hlsl::compile(&ir.dag, &ir.source, &options)?)
    };
    println!("{path}: {} ({language:?}), uniforms: {:?}", compiled.reflection.model, compiled.reflection.uniforms.iter().map(|u| &u.name).collect::<Vec<_>>());

    let device = Device::pick_best(Device::discover(backend)?)?;
    println!("{:?} on {}", device.backend(), device.info().name);
    let mut material = Material::from_compiled(&device, language, &compiled)?;

    let (width, height) = (512, 512);
    let start = std::time::Instant::now();
    let bake = material.bake(&BakeDesc::new(width, height))?;
    bake.run(0.0)?;
    println!("baked {} in {:?}", bake.fields()[0], start.elapsed());
    save_png("shadewire_bake.png", width, height, &bake.read_srgb8(0)?)?;

    // Change the first color uniform (the marble's light color becomes red) and bake again.
    let color = compiled.reflection.uniforms.iter().find(|u| matches!(u.default, Value::Color3(_))).map(|u| u.name.clone());
    if let Some(name) = &color {
        println!("{name}: {:?} -> [0.8, 0.1, 0.05]", material.param(name)?);
        material.set_param(name, [0.8, 0.1, 0.05])?;
        let bake = material.bake(&BakeDesc::new(width, height))?;
        bake.run(0.0)?;
        save_png("shadewire_bake_param.png", width, height, &bake.read_srgb8(0)?)?;
    }

    if language == Language::Hlsl && device.capabilities().rasterizer {
        let target = device.create_texture(TextureDesc::d2(width, height, Format::R8G8B8A8_UNORM))?;
        let depth = device.create_texture(TextureDesc::d2(width, height, Format::D32_FLOAT))?;
        let vertices = sphere(64, 128);
        let vertex_buffer = create_vertex_buffer(&device, &vertices)?;
        let raster = material.create_rasterizer(&RasterDesc {
            target: &target,
            depth: Some(&depth),
            vertices: &vertex_buffer,
            encode_srgb: true,
            ccw: true,
        })?;
        // A camera at z = 2.6 looking at the origin (right handed, depth 0..1), the sphere turned a bit.
        let (near, far, f) = (0.1f32, 10.0f32, 1.0 / (22.5f32.to_radians()).tan());
        let proj = [[f, 0.0, 0.0, 0.0], [0.0, f, 0.0, 0.0], [0.0, 0.0, far / (near - far), near * far / (near - far)], [0.0, 0.0, -1.0, 0.0]];
        let view = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, -2.6], [0.0, 0.0, 0.0, 1.0]];
        let angle = 0.6f32;
        raster.set_uniforms(&RasterUniforms {
            view_proj: mul(&proj, &view),
            model: rotation_y(angle),
            model_inv: rotation_y(-angle),
            camera_position: [0.0, 0.0, 2.6],
            light_direction: [0.5, 0.6, 0.62],
            ..RasterUniforms::default()
        })?;
        raster.clear([0.02, 0.02, 0.03, 1.0])?;
        raster.draw(vertices.len() as u32)?;
        let readback = device.create_buffer(BufferDesc { size: target.size(), heap_type: HeapType::Readback, ..Default::default() })?;
        target.copy_to(&readback, &CopyRegion::default())?;
        save_png("shadewire_sphere.png", width, height, &readback.readback2d(target.row_pitch(), width, height, 4)?)?;
    }
    for m in device.debug_messages() {
        eprintln!("{m}");
    }
    Ok(())
}
