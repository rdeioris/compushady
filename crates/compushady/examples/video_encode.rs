//! Hardware H.264 encoding: a compute shader draws an animated pattern straight into the Y and
//! UV planes of an NV12 texture, and a `VideoEncoder` turns each frame into an Annex B stream.
//!
//!     cargo run -p compushady --example video_encode -- [--backend NAME] [--frames N] [--size WxH] [--out FILE.h264] [--bitrate BITS] [--idr-at N]
//!
//! Play or check the result with `ffplay FILE.h264` / `ffprobe FILE.h264`. Vulkan (Vulkan
//! Video, the default backend here), D3D12 (D3D12 Video Encode, Windows 11) or Metal
//! (VideoToolbox); needs DXC
//! (`python scripts/fetch_dxc.py`, or COMPUSHADY_DXC_PATH). `--idr-at N` requests an IDR frame
//! at frame N (`VideoEncoder::request_idr`).

use std::io::Write;
use std::time::Instant;

use compushady::*;

const SHADER: &str = r#"
RWTexture2D<float> luma : register(u0);
RWTexture2D<float2> chroma : register(u1);
struct Params { float time; uint width; uint height; uint pad; };
[[vk::push_constant]] ConstantBuffer<Params> params : register(b0);

float3 pattern(float2 p)
{
    float2 uv = p / float2(params.width, params.height);
    float t = params.time;
    float3 c = 0.5 + 0.5 * cos(t + uv.xyx * 6.0 + float3(0, 2, 4));
    // A moving white bar and a checkerboard, so motion and detail both show.
    float bar = abs(frac(uv.x - t * 0.1) - 0.5) < 0.01 ? 1.0 : 0.0;
    float check = ((uint(p.x) / 32 + uint(p.y) / 32) & 1) ? 0.15 : 0.0;
    return saturate(c * 0.85 + check + bar);
}

// BT.709 limited range.
float y_of(float3 c) { return (16.0 + 219.0 * dot(c, float3(0.2126, 0.7152, 0.0722))) / 255.0; }

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint2 q = id.xy; // one chroma sample, four luma samples
    if (q.x * 2 >= params.width || q.y * 2 >= params.height)
        return;
    float3 sum = 0;
    for (uint k = 0; k < 4; k++)
    {
        uint2 p = q * 2 + uint2(k & 1, k >> 1);
        float3 c = pattern(float2(p) + 0.5);
        luma[p] = y_of(c);
        sum += c;
    }
    float3 c = sum / 4;
    float y = dot(c, float3(0.2126, 0.7152, 0.0722));
    float cb = (c.b - y) / 1.8556;
    float cr = (c.r - y) / 1.5748;
    chroma[q] = (128.0 + 224.0 * float2(cb, cr)) / 255.0;
}
"#;

fn main() -> Result<()> {
    let (mut frames, mut w, mut h, mut out, mut bitrate) = (120u32, 1920u32, 1080u32, String::from("video_encode.h264"), 8_000_000u64);
    let (mut backend, mut idr_at) = (BackendKind::Vulkan, None);
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--frames" => frames = it.next().and_then(|v| v.parse().ok()).expect("--frames N"),
            "--size" => {
                let s = it.next().expect("--size WxH");
                let (a, b) = s.split_once('x').expect("--size WxH");
                (w, h) = (a.parse().expect("width"), b.parse().expect("height"));
            }
            "--out" => out = it.next().expect("--out FILE"),
            "--bitrate" => bitrate = it.next().and_then(|v| v.parse().ok()).expect("--bitrate BITS"),
            "--backend" => backend = it.next().and_then(|v| BackendKind::from_name(&v)).expect("--backend vulkan|d3d12|metal|wgpu"),
            "--idr-at" => idr_at = Some(it.next().and_then(|v| v.parse::<u32>().ok()).expect("--idr-at N")),
            other => panic!("unknown argument {other}"),
        }
    }
    let device = Device::pick_best(Device::discover_with(backend, BackendOptions { video: true, ..Default::default() })?)?;
    println!("{} ({:?})", device.info().name, device.backend());
    let picture = device.create_texture(TextureDesc::d2(w, h, Format::NV12))?;
    let luma = picture.view(&ViewDesc::new().with_plane(Plane::Y))?;
    let chroma = picture.view(&ViewDesc::new().with_plane(Plane::Uv))?;
    let draw = device.create_compute(&shaders::hlsl(SHADER, "main", "cs_6_0"), ComputeDesc { uav: &[&luma, &chroma], push_size: 16, ..Default::default() })?;
    let encoder = device.create_video_encoder(VideoEncoderDesc { width: w, height: h, fps: 30, bitrate, gop: 30, ..Default::default() })?;
    let mut file = std::fs::File::create(&out).map_err(|e| Error::Value(e.to_string()))?;
    let (mut bytes, mut encode_ms) = (0usize, Vec::new());
    for f in 0..frames {
        let params: Vec<u8> = [(f as f32 / 30.0).to_bits(), w, h, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        draw.dispatch((w / 2).div_ceil(8), (h / 2).div_ceil(8), 1, &params)?;
        if idr_at == Some(f) {
            encoder.request_idr();
        }
        let t = Instant::now();
        let data = encoder.encode(&picture).map_err(|e| Error::Value(format!("frame {f}: {e}")))?;
        encode_ms.push(t.elapsed().as_secs_f64() * 1e3);
        bytes += data.len();
        file.write_all(&data).map_err(|e| Error::Value(e.to_string()))?;
    }
    encode_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{frames} frames of {w}x{h} into {out}: {:.1} KiB per frame ({:.2} Mbit/s at 30 fps), encode {:.2} ms median, {:.2} ms max",
        bytes as f64 / frames as f64 / 1024.0,
        bytes as f64 * 8.0 * 30.0 / frames as f64 / 1e6,
        encode_ms[encode_ms.len() / 2],
        encode_ms[encode_ms.len() - 1]
    );
    Ok(())
}
