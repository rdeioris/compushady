//! Block-compressed, packed and planar formats: decode of known blocks, block copies, NV12
//! (spec docs/superpowers/specs/2026-11-28-formats-views-samplers-design.md §8.2–8.4, §8.7).
mod debug_common;
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    let debug = std::env::var("COMPUSHADY_TEST_DEBUG").is_ok_and(|v| v == "1");
    BackendKind::available()
        .into_iter()
        .filter(|b| only.is_none_or(|o| o == *b))
        .filter_map(|b| if debug { Device::pick_best(Device::discover_with(b, BackendOptions { debug: true, ..Default::default() }).ok()?).ok() } else { Device::best(b).ok() })
        .collect()
}

fn value<T>(r: Result<T>) -> bool {
    matches!(r, Err(Error::Value(_)))
}

/// Fails on validation reports since the last call (VUIDs, hazards, D3D12 errors), with the
/// filters of tests/render_pass.rs validation_is_clean. Silent without COMPUSHADY_TEST_DEBUG=1.
fn clean(device: &Device) {
    let simultaneous_uav = |m: &str| m.contains("Incompatible texture barrier layout") && m.contains("Binding Type In Descriptor: UAV") && m.contains("Layout: D3D12_BARRIER_LAYOUT_COMMON");
    let hazard = |m: &str| !simultaneous_uav(m) && (m.contains("SYNC-HAZARD") || m.starts_with("D3D12 ERROR") || m.starts_with("D3D12 CORRUPTION") || m.contains("ResourceBarrier") || m.contains("RESOURCE_BARRIER"));
    // Reports of older validation layers known to be false (debug_common::old_layer_false).
    let known_false = |m: &str| debug_common::old_layer_false(m);
    let reports: Vec<String> = device.debug_messages().into_iter().filter(|m| (hazard(m) || m.contains("VUID-")) && !known_false(m)).collect();
    assert!(reports.is_empty(), "{:?} validation reports:\n{reports:#?}", device.backend());
}

/// The device lacks `format` for `what`: print why and return true.
fn lacks(device: &Device, format: Format, what: impl Fn(FormatCaps) -> bool) -> bool {
    let caps = device.format_caps(format);
    if what(caps) {
        return false;
    }
    println!("skipped: {:?}: {} ({caps:?})", device.backend(), format.name().unwrap());
    true
}

/// Without DXC the shader tests cannot run: say so for every device and return true.
fn no_dxc() -> bool {
    if shaders::dxc::available() {
        return false;
    }
    for device in devices() {
        println!("skipped: {:?}: no dxc", device.backend());
        clean(&device);
    }
    true
}

/// Upload `data` (rows of blocks, tightly packed) into mip `mip` (and `plane`) of `t`.
fn upload(device: &Device, t: &Texture, mip: u32, plane: Plane, data: &[u8]) {
    let l = t.plane_layout(mip, plane).unwrap();
    let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    up.upload2d(data, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
    up.copy_to(t, &CopyRegion { dst_mip: mip, dst_plane: plane, ..Default::default() }).unwrap();
}

/// Mip `mip` (and `plane`) of `t` as rows of blocks, tightly packed.
fn download(device: &Device, t: &Texture, mip: u32, plane: Plane) -> Vec<u8> {
    let l = t.plane_layout(mip, plane).unwrap();
    let rb = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_mip: mip, src_plane: plane, ..Default::default() }).unwrap();
    rb.readback2d(l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap()
}

fn floats(device: &Device, b: &Buffer, n: usize) -> Vec<f32> {
    let rb = device.create_buffer(BufferDesc { size: b.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    b.copy_to(&rb, &CopyRegion::default()).unwrap();
    rb.readback(4 * n as u64, 0).unwrap().chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// `out[0] = t.Load(texel (0, 0) of mip 0)`.
const LOAD: &str = r#"
Texture2D<float4> t : register(t0);
RWStructuredBuffer<float4> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = t.Load(int3(0, 0, 0));
}
"#;

fn load(device: &Device, view: &Texture) -> [f32; 4] {
    let out = device.create_buffer(BufferDesc { size: 16, stride: 16, ..Default::default() }).unwrap();
    device.create_compute(&shaders::hlsl(LOAD, "main", "cs_6_0"), ComputeDesc { srv: &[view], uav: &[&out], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
    floats(device, &out, 4).try_into().unwrap()
}

/// Bit fields `(first bit, bit count, value)` of a 128-bit block, little endian.
fn pack_bits(fields: &[(u32, u32, u64)]) -> Vec<u8> {
    let mut v: u128 = 0;
    for &(at, n, x) in fields {
        v |= ((x as u128) & ((1u128 << n) - 1)) << at;
    }
    v.to_le_bytes().to_vec()
}

/// An ASTC void-extent block (the format's solid colour): `low` and `high` 64-bit halves.
fn astc(low: u64, high: u64) -> Vec<u8> {
    [low.to_le_bytes(), high.to_le_bytes()].concat()
}

/// What a decoded texel must be: bytes (round(x · 255)) or floats, `None` for an unchecked channel.
#[derive(Clone, Copy)]
enum Want {
    Unorm([Option<u8>; 4]),
    Float([Option<f32>; 4]),
}

fn known_blocks() -> Vec<(Format, Vec<u8>, Want)> {
    let ldr = astc(0xFFFF_FFFF_FFFF_FDFC, 0xFFFF_FFFF_0000_FFFF); // (1, 0, 1, 1)
    let hdr = astc(0xFFFF_FFFF_FFFF_FFFC, 0x3C00_3800_0000_4000); // (2.0, 0, 0.5, 1.0) as halves
    let magenta = Want::Unorm([Some(255), Some(0), Some(255), Some(255)]);
    let hdr_want = Want::Float([Some(2.0), Some(0.0), Some(0.5), Some(1.0)]);
    vec![
        // colour0 == colour1 == yellow (R5 31, G6 63, B5 0), indices 0
        (Format::BC1_UNORM, vec![0xE0, 0xFF, 0xE0, 0xFF, 0, 0, 0, 0], Want::Unorm([Some(255), Some(255), Some(0), Some(255)])),
        // red endpoints 255 and 255
        (Format::BC4_UNORM, vec![0xFF, 0xFF, 0, 0, 0, 0, 0, 0], Want::Unorm([Some(255), None, None, None])),
        // red 255, green 0
        (Format::BC5_UNORM, vec![0xFF, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], Want::Unorm([Some(255), Some(0), None, None])),
        // mode 6, every endpoint 127 with p-bits 1: white
        (Format::BC7_UNORM, [vec![0xC0], vec![0xFF; 7], vec![0x01], vec![0; 7]].concat(), Want::Unorm([Some(255); 4])),
        // mode 11 (bits 00011), 10-bit endpoints R 495, G 0, B 495 (both), indices 0: half 1.0, 0, 1.0
        (
            Format::BC6H_UF16,
            pack_bits(&[(0, 5, 0b00011), (5, 10, 495), (15, 10, 0), (25, 10, 495), (35, 10, 495), (45, 10, 0), (55, 10, 495)]),
            Want::Float([Some(1.0), Some(0.0), Some(1.0), None]),
        ),
        // individual mode, base (8, 4, 12) · 17 = (136, 68, 204), table 0, index 0: +2
        (Format::ETC2_R8G8B8_UNORM, vec![0x88, 0x44, 0xCC, 0x00, 0, 0, 0, 0], Want::Unorm([Some(138), Some(70), Some(206), Some(255)])),
        // base 255, multiplier 1, table 0, every index 7 (+14): clamps to 2047, 1.0
        (Format::EAC_R11_UNORM, vec![0xFF, 0x10, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF], Want::Float([Some(1.0), None, None, None])),
        (Format::ASTC_4X4_UNORM, ldr.clone(), magenta),
        (Format::ASTC_6X6_UNORM, ldr.clone(), magenta),
        (Format::ASTC_12X12_UNORM, ldr, magenta),
        (Format::ASTC_4X4_HDR, hdr.clone(), hdr_want),
        (Format::ASTC_6X6_HDR, hdr.clone(), hdr_want),
        (Format::ASTC_12X12_HDR, hdr, hdr_want),
    ]
}

#[test]
fn decode_known_blocks() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        for (format, block, want) in known_blocks() {
            if lacks(&device, format, |c| c.sampled && c.copy) {
                continue;
            }
            let (bw, bh) = format.block_extent();
            let t = device.create_texture(TextureDesc::d2(bw, bh, format)).unwrap();
            upload(&device, &t, 0, Plane::All, &block);
            let got = load(&device, &t);
            match want {
                Want::Unorm(w) => {
                    for (c, w) in w.iter().enumerate() {
                        if let Some(w) = w {
                            assert_eq!((got[c] * 255.0).round() as u8, *w, "{b:?} {format:?} channel {c}: {got:?}");
                        }
                    }
                }
                Want::Float(w) => {
                    for (c, w) in w.iter().enumerate() {
                        if let Some(w) = w {
                            assert!((got[c] - w).abs() < 1e-6, "{b:?} {format:?} channel {c}: {got:?}");
                        }
                    }
                }
            }
        }
        clean(&device);
    }
}

/// Every compressed format the device supports, mip 0 and a tail mip (spec §8.3, ruling R4).
/// Also checks the size rule of the Global Constraints: for these formats `size()` is the
/// layout of mip 0, so a buffer of `size()` bytes holds any plane of mip 0.
#[test]
fn compressed_round_trips() {
    for device in devices() {
        let b = device.backend();
        let mut covered = 0;
        for &format in Format::ALL.iter().filter(|f| f.is_compressed()) {
            let caps = device.format_caps(format);
            if !caps.copy {
                continue; // reported once below, not once per format
            }
            covered += 1;
            let (bw, bh) = format.block_extent();
            let t = device.create_texture(TextureDesc::d2(4 * bw, 4 * bh, format).with_mips(0)).unwrap();
            assert_eq!(t.size(), t.plane_layout(0, Plane::All).unwrap().size, "{b:?} {format:?}: size() is the mip 0 layout");
            // mip 0 and a tail mip smaller than a block in at least one direction
            for mip in [0, t.mips() - 2] {
                let l = t.plane_layout(mip, Plane::All).unwrap();
                let data: Vec<u8> = (0..l.blocks_wide * l.blocks_high * l.block_size).map(|i| (i * 37 + mip) as u8).collect();
                upload(&device, &t, mip, Plane::All, &data);
                assert_eq!(download(&device, &t, mip, Plane::All), data, "{b:?} {format:?} mip {mip}");
            }
        }
        let total = Format::ALL.iter().filter(|f| f.is_compressed()).count();
        if covered < total {
            println!("skipped: {b:?}: {} of {total} compressed formats lack copy support", total - covered);
        }
        // the size rule for every new format the device creates (copy caps or not): size() is
        // the first plane's mip 0 layout, and every plane's mip 0 fits in it
        let new = |f: &&Format| f.pixel_size().is_none() || !f.planes().is_empty() || matches!(**f, Format::R9G9B9E5_SHAREDEXP | Format::R11G11B10_FLOAT);
        for &format in Format::ALL.iter().filter(new) {
            let (bw, bh) = format.block_extent();
            let t = match device.create_texture(TextureDesc::d2(4 * bw.max(2), 4 * bh.max(2), format)) {
                Ok(t) => t,
                Err(Error::Unsupported(_)) => continue,
                Err(e) => panic!("{b:?} {format:?}: {e}"),
            };
            let planes: Vec<Plane> = if format.planes().is_empty() { vec![Plane::All] } else { format.planes().iter().map(|p| p.plane).collect() };
            assert_eq!(t.size(), t.plane_layout(0, planes[0]).unwrap().size, "{b:?} {format:?}");
            assert!(planes.iter().all(|p| t.plane_layout(0, *p).unwrap().size <= t.size()), "{b:?} {format:?}");
        }
        clean(&device);
    }
}

#[test]
fn partial_and_misaligned_copies() {
    for device in devices() {
        let b = device.backend();
        let format = Format::BC1_UNORM;
        if lacks(&device, format, |c| c.copy) {
            clean(&device);
            continue;
        }
        let src = device.create_texture(TextureDesc::d2(16, 16, format)).unwrap();
        let dst = device.create_texture(TextureDesc::d2(16, 16, format)).unwrap();
        let data: Vec<u8> = (0..16 * 8).map(|i| i as u8).collect();
        upload(&device, &src, 0, Plane::All, &data);
        upload(&device, &dst, 0, Plane::All, &[0; 16 * 8]);
        // blocks (1, 1) and (2, 1) of src into blocks (0, 2) and (1, 2) of dst
        src.copy_to(&dst, &CopyRegion { src_x: 4, src_y: 4, width: 8, height: 4, dst_x: 0, dst_y: 8, ..Default::default() }).unwrap();
        let got = download(&device, &dst, 0, Plane::All);
        let block = |d: &[u8], x: usize, y: usize| d[(y * 4 + x) * 8..][..8].to_vec();
        assert_eq!(block(&got, 0, 2), block(&data, 1, 1), "{b:?}");
        assert_eq!(block(&got, 1, 2), block(&data, 2, 1), "{b:?}");
        assert_eq!(block(&got, 0, 0), vec![0; 8], "{b:?}: outside the region");
        // misaligned origins, sizes and buffer offsets
        assert!(value(src.copy_to(&dst, &CopyRegion { src_x: 2, width: 4, height: 4, ..Default::default() })), "{b:?}");
        assert!(value(src.copy_to(&dst, &CopyRegion { width: 6, height: 4, ..Default::default() })), "{b:?}");
        let up = device.create_buffer(BufferDesc { size: 4096, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        assert!(value(up.copy_to(&dst, &CopyRegion { size: src.size(), src_offset: 4, ..Default::default() })), "{b:?}");
        clean(&device);
    }
}

/// Texture-to-texture copies of the tail mips of a block-compressed texture (2x2 and 1x1
/// texels, smaller than the block): each copies its whole block.
#[test]
fn tail_mip_texture_copies() {
    for device in devices() {
        let b = device.backend();
        let Some(format) = [Format::BC7_UNORM, Format::BC1_UNORM].into_iter().find(|f| device.format_caps(*f).copy) else {
            lacks(&device, Format::BC1_UNORM, |c| c.copy);
            clean(&device);
            continue;
        };
        let src = device.create_texture(TextureDesc::d2(16, 16, format).with_mips(5)).unwrap();
        let dst = device.create_texture(TextureDesc::d2(16, 16, format).with_mips(5)).unwrap();
        for mip in [3, 4] {
            let l = src.plane_layout(mip, Plane::All).unwrap();
            let data: Vec<u8> = (0..l.blocks_wide * l.blocks_high * l.block_size).map(|i| (i * 13 + mip * 7 + 1) as u8).collect();
            upload(&device, &src, mip, Plane::All, &data);
            upload(&device, &dst, mip, Plane::All, &vec![0; data.len()]);
            src.copy_to(&dst, &CopyRegion { src_mip: mip, dst_mip: mip, ..Default::default() }).unwrap();
            assert_eq!(download(&device, &dst, mip, Plane::All), data, "{b:?} {format:?} mip {mip}");
        }
        clean(&device);
    }
}

#[test]
fn packed_floats() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        let b = device.backend();
        // (1, 0.5, 0.25) in each packing: exact in both, so exact after decoding
        let words = [
            (Format::R9G9B9E5_SHAREDEXP, 256u32 | (128 << 9) | (64 << 18) | (16 << 27)),
            (Format::R11G11B10_FLOAT, 0x3C0u32 | (0x380 << 11) | (0x1A0 << 22)),
        ];
        for (format, word) in words {
            if lacks(&device, format, |c| c.sampled && c.copy) {
                continue;
            }
            let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
            let data: Vec<u8> = (0..16).flat_map(|_| word.to_le_bytes()).collect();
            upload(&device, &t, 0, Plane::All, &data);
            let got = load(&device, &t);
            assert_eq!(&got[..3], &[1.0, 0.5, 0.25], "{b:?} {format:?}");
        }
        clean(&device);
    }
}

/// Writes Y = 0.4 and UV = (0.2, 0.8) through storage views of the planes (102, 51 and 204
/// after the UNORM conversion: no rounding ties).
const NV12_WRITE: &str = r#"
RWTexture2D<float> y : register(u0);
RWTexture2D<float2> uv : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    y[id.xy] = 0.4;
    if (id.x < 4 && id.y < 4) uv[id.xy] = float2(0.2, 0.8);
}
"#;

/// Writes values P010 holds exactly: Y = 600, UV = (100, 900), of 10 bits in the high ones.
const P010_WRITE: &str = r#"
RWTexture2D<float> y : register(u0);
RWTexture2D<float2> uv : register(u1);
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    y[id.xy] = 600 * 64 / 65535.0;
    if (id.x < 4 && id.y < 4) uv[id.xy] = float2(100, 900) * 64 / 65535.0;
}
"#;

/// `out[0] = Y at (0, 0)`, `out[1..3] = UV at (0, 0)`.
const NV12_READ: &str = r#"
Texture2D<float> y : register(t0);
Texture2D<float2> uv : register(t1);
RWStructuredBuffer<float> out_ : register(u0);
[numthreads(1, 1, 1)]
void main()
{
    out_[0] = y.Load(int3(0, 0, 0));
    float2 c = uv.Load(int3(0, 0, 0));
    out_[1] = c.x;
    out_[2] = c.y;
}
"#;

#[test]
fn nv12() {
    for device in devices() {
        let b = device.backend();
        // creation rules hold everywhere
        assert!(value(device.create_texture(TextureDesc::d2(7, 8, Format::NV12))), "{b:?}: odd width");
        assert!(value(device.create_texture(TextureDesc::d2(8, 8, Format::NV12).with_mips(2))), "{b:?}: mips");
        if lacks(&device, Format::NV12, |c| c.sampled && c.copy) {
            clean(&device);
            continue;
        }
        if !shaders::dxc::available() {
            println!("skipped: {b:?}: no dxc");
            clean(&device);
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap();
        let (y, uv) = (t.view(&ViewDesc::new().with_plane(Plane::Y)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Uv)).unwrap());
        assert_eq!((uv.info().width(), uv.info().height()), (4, 4), "{b:?}");
        // per-plane upload, then sampling
        upload(&device, &t, 0, Plane::Y, &[200; 64]);
        upload(&device, &t, 0, Plane::Uv, &[10, 20].repeat(16));
        let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
        let read = device.create_compute(&shaders::hlsl(NV12_READ, "main", "cs_6_0"), ComputeDesc { srv: &[&y, &uv], uav: &[&out], ..Default::default() }).unwrap();
        read.dispatch(1, 1, 1, &[]).unwrap();
        let r: Vec<u8> = floats(&device, &out, 3).iter().map(|f| (f * 255.0).round() as u8).collect();
        assert_eq!(r, vec![200, 10, 20], "{b:?}: sampled planes");
        // storage writes, then per-plane readback
        if device.format_caps(Format::NV12).storage {
            device.create_compute(&shaders::hlsl(NV12_WRITE, "main", "cs_6_0"), ComputeDesc { uav: &[&y, &uv], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
            assert!(download(&device, &t, 0, Plane::Y).iter().all(|v| *v == 102), "{b:?}: Y");
            assert_eq!(download(&device, &t, 0, Plane::Uv), [51, 204].repeat(16), "{b:?}: UV");
        } else {
            println!("skipped: {b:?}: NV12 storage");
        }
        clean(&device);
    }
}

fn bytes16(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// As `nv12` and `nv12_plane_texture_copies`, with planes of 16 bits.
#[test]
fn p010() {
    for device in devices() {
        let b = device.backend();
        assert!(value(device.create_texture(TextureDesc::d2(7, 8, Format::P010))), "{b:?}: odd width");
        if lacks(&device, Format::P010, |c| c.sampled && c.copy) {
            clean(&device);
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(8, 8, Format::P010)).unwrap();
        let (y, uv): (Vec<u16>, Vec<u16>) = ((0..64).map(|v| (v * 16 + 3) << 6).collect(), (0..32).map(|v| (v * 32 + 1) << 6).collect());
        upload(&device, &t, 0, Plane::Y, &bytes16(&y));
        upload(&device, &t, 0, Plane::Uv, &bytes16(&uv));
        let r16 = device.create_texture(TextureDesc::d2(8, 8, Format::R16_UNORM)).unwrap();
        let rg16 = device.create_texture(TextureDesc::d2(4, 4, Format::R16G16_UNORM)).unwrap();
        t.copy_to(&r16, &CopyRegion { src_plane: Plane::Y, ..Default::default() }).unwrap();
        t.copy_to(&rg16, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(download(&device, &r16, 0, Plane::All), bytes16(&y), "{b:?}: Y into R16_UNORM");
        assert_eq!(download(&device, &rg16, 0, Plane::All), bytes16(&uv), "{b:?}: UV into R16G16_UNORM");
        let r8 = device.create_texture(TextureDesc::d2(8, 8, Format::R8_UNORM)).unwrap();
        assert!(t.copy_to(&r8, &CopyRegion { src_plane: Plane::Y, ..Default::default() }).is_err(), "{b:?}: Y into R8_UNORM");
        if shaders::dxc::available() {
            let (vy, vuv) = (t.view(&ViewDesc::new().with_plane(Plane::Y)).unwrap(), t.view(&ViewDesc::new().with_plane(Plane::Uv)).unwrap());
            let out = device.create_buffer(BufferDesc { size: 12, stride: 4, ..Default::default() }).unwrap();
            let read = device.create_compute(&shaders::hlsl(NV12_READ, "main", "cs_6_0"), ComputeDesc { srv: &[&vy, &vuv], uav: &[&out], ..Default::default() }).unwrap();
            read.dispatch(1, 1, 1, &[]).unwrap();
            let r: Vec<u16> = floats(&device, &out, 3).iter().map(|f| (f * 65535.0).round() as u16).collect();
            assert_eq!(r, [y[0], uv[0], uv[1]], "{b:?}: sampled planes");
            if device.format_caps(Format::P010).storage {
                device.create_compute(&shaders::hlsl(P010_WRITE, "main", "cs_6_0"), ComputeDesc { uav: &[&vy, &vuv], ..Default::default() }).unwrap().dispatch(1, 1, 1, &[]).unwrap();
                assert_eq!(download(&device, &t, 0, Plane::Y), bytes16(&[600 << 6; 64]), "{b:?}: written Y");
                assert_eq!(download(&device, &t, 0, Plane::Uv), bytes16(&[100 << 6, 900 << 6].repeat(16)), "{b:?}: written UV");
            } else {
                println!("skipped: {b:?}: P010 storage");
            }
        }
        clean(&device);
    }
}

/// NV12 planes copy to and from single-plane textures of their formats (Y↔R8_UNORM,
/// UV↔R8G8_UNORM), read back through buffers.
#[test]
fn nv12_plane_texture_copies() {
    for device in devices() {
        let b = device.backend();
        if lacks(&device, Format::NV12, |c| c.copy) || lacks(&device, Format::R8_UNORM, |c| c.copy) || lacks(&device, Format::R8G8_UNORM, |c| c.copy) {
            clean(&device);
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(8, 8, Format::NV12)).unwrap();
        let r8 = device.create_texture(TextureDesc::d2(8, 8, Format::R8_UNORM)).unwrap();
        let rg8 = device.create_texture(TextureDesc::d2(4, 4, Format::R8G8_UNORM)).unwrap();
        let y: Vec<u8> = (0..64).collect();
        let uv: Vec<u8> = (100..132).collect();
        upload(&device, &t, 0, Plane::Y, &y);
        upload(&device, &t, 0, Plane::Uv, &uv);
        // planes out
        t.copy_to(&r8, &CopyRegion { src_plane: Plane::Y, ..Default::default() }).unwrap();
        t.copy_to(&rg8, &CopyRegion { src_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(download(&device, &r8, 0, Plane::All), y, "{b:?}: Y into R8_UNORM");
        assert_eq!(download(&device, &rg8, 0, Plane::All), uv, "{b:?}: UV into R8G8_UNORM");
        // planes in
        let y2: Vec<u8> = (0..64).map(|v| 255 - v).collect();
        let uv2: Vec<u8> = (0..32).map(|v| 3 * v).collect();
        upload(&device, &r8, 0, Plane::All, &y2);
        upload(&device, &rg8, 0, Plane::All, &uv2);
        r8.copy_to(&t, &CopyRegion { dst_plane: Plane::Y, ..Default::default() }).unwrap();
        rg8.copy_to(&t, &CopyRegion { dst_plane: Plane::Uv, ..Default::default() }).unwrap();
        assert_eq!(download(&device, &t, 0, Plane::Y), y2, "{b:?}: R8_UNORM into Y");
        assert_eq!(download(&device, &t, 0, Plane::Uv), uv2, "{b:?}: R8G8_UNORM into UV");
        clean(&device);
    }
}

/// An NV12 texture placed in a heap (Metal: two textures in the heap) round-trips both planes.
#[test]
fn nv12_in_a_heap() {
    for device in devices() {
        let b = device.backend();
        if !device.capabilities().heaps {
            println!("skipped: {b:?}: no heaps");
            clean(&device);
            continue;
        }
        if lacks(&device, Format::NV12, |c| c.copy) {
            clean(&device);
            continue;
        }
        const ALIGN: u64 = 1 << 16;
        let heap = device.create_heap(HeapType::Default, 8 * ALIGN).unwrap();
        let t = match device.create_texture_placed(TextureDesc::d2(64, 32, Format::NV12), Some((&heap, ALIGN))) {
            Ok(t) => t,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {b:?}: {m}");
                clean(&device);
                continue;
            }
            Err(e) => panic!("{b:?}: {e}"),
        };
        assert!(ALIGN + t.heap_size() <= 8 * ALIGN, "{b:?}: heap size {}", t.heap_size());
        let y: Vec<u8> = (0..64 * 32).map(|v| (v * 7) as u8).collect();
        let uv: Vec<u8> = (0..32 * 16 * 2).map(|v| (v * 3 + 1) as u8).collect();
        upload(&device, &t, 0, Plane::Y, &y);
        upload(&device, &t, 0, Plane::Uv, &uv);
        assert_eq!(download(&device, &t, 0, Plane::Y), y, "{b:?}: placed Y");
        assert_eq!(download(&device, &t, 0, Plane::Uv), uv, "{b:?}: placed UV");
        clean(&device);
    }
}

/// A texture-to-texture copy of a depth plane is refused before tracking where the backend
/// cannot do it (Metal: `Unsupported`), and the list stays usable: a valid copy on the same
/// list then submits and lands.
#[test]
fn refused_plane_copy_keeps_the_list() {
    for device in devices() {
        let b = device.backend();
        let Some(format) = [Format::D32_FLOAT_S8X24_UINT, Format::D24_UNORM_S8_UINT].into_iter().find(|f| device.format_caps(*f).copy) else {
            println!("skipped: {b:?}: no copyable depth-stencil format");
            clean(&device);
            continue;
        };
        let src = device.create_texture(TextureDesc::d2(8, 8, format)).unwrap();
        let dst = device.create_texture(TextureDesc::d2(8, 8, format)).unwrap();
        let data: Vec<u8> = (0..64).collect();
        let up = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&data, 0).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 64, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        let mut list = device.create_command_list().unwrap();
        match list.copy(&src, &dst, &CopyRegion { src_plane: Plane::Depth, dst_plane: Plane::Depth, ..Default::default() }) {
            Ok(()) | Err(Error::Unsupported(_)) => {}
            Err(e) => panic!("{b:?}: {format:?}: {e}"),
        }
        list.copy(&up, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(rb.readback(64, 0).unwrap(), data, "{b:?}: the copy after the refused one");
        clean(&device);
    }
}

/// A compressed texture of partial blocks at mip 0 (ETC2 and ASTC have no size rule in the core):
/// wgpu refuses it (wgpu-core would, and browsers would make an invalid texture); the native
/// backends may accept it.
#[test]
fn partial_block_compressed_texture() {
    for device in devices() {
        let b = device.backend();
        let Some(format) = [Format::ETC2_R8G8B8_UNORM, Format::ASTC_4X4_UNORM].into_iter().find(|f| device.format_caps(*f) != FormatCaps::default()) else {
            println!("skipped: {b:?}: no ETC2 or ASTC format");
            clean(&device);
            continue;
        };
        match device.create_texture(TextureDesc::d2(6, 6, format)) {
            Err(Error::Unsupported(_)) => {}
            Ok(_) if b != BackendKind::Wgpu => {}
            Ok(_) => panic!("{b:?}: a 6x6 {format:?} texture was accepted"),
            Err(e) => panic!("{b:?}: {format:?}: {e}"),
        }
        clean(&device);
    }
}

/// Uploads into each plane of D32_FLOAT_S8X24_UINT, read back. wgpu refuses the depth plane
/// (WebGPU only copies Depth32Float into buffers) before tracking.
#[test]
fn depth_stencil_plane_uploads() {
    for device in devices() {
        let b = device.backend();
        let format = Format::D32_FLOAT_S8X24_UINT;
        if lacks(&device, format, |c| c.copy) {
            clean(&device);
            continue;
        }
        let t = device.create_texture(TextureDesc::d2(4, 4, format)).unwrap();
        let stencil: Vec<u8> = (0..16).map(|i| i * 13 + 1).collect();
        upload(&device, &t, 0, Plane::Stencil, &stencil);
        assert_eq!(download(&device, &t, 0, Plane::Stencil), stencil, "{b:?}: stencil plane");
        let depth: Vec<u8> = (0..16).flat_map(|i| (i as f32 / 16.0).to_le_bytes()).collect();
        let l = t.plane_layout(0, Plane::Depth).unwrap();
        let up = device.create_buffer(BufferDesc { size: l.size, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload2d(&depth, l.row_pitch, l.blocks_wide, l.blocks_high, l.block_size).unwrap();
        match up.copy_to(&t, &CopyRegion { dst_plane: Plane::Depth, ..Default::default() }) {
            Ok(()) => {
                assert_ne!(b, BackendKind::Wgpu, "wgpu must refuse the depth-plane upload");
                assert_eq!(download(&device, &t, 0, Plane::Depth), depth, "{b:?}: depth plane");
            }
            Err(Error::Unsupported(m)) => println!("skipped: {b:?}: {m}"),
            Err(e) => panic!("{b:?}: {e}"),
        }
        clean(&device);
    }
}

/// Buffer offsets of depth and stencil copies are multiples of 4 (Vulkan and WebGPU), checked
/// by the core on every backend.
#[test]
fn depth_buffer_offsets() {
    for device in devices() {
        let b = device.backend();
        let t = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
        let rb = device.create_buffer(BufferDesc { size: t.size() + 1024, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        assert!(value(t.copy_to(&rb, &CopyRegion { dst_offset: 2, ..Default::default() })), "{b:?}");
        if !lacks(&device, Format::D32_FLOAT, |c| c.copy) {
            match t.copy_to(&rb, &CopyRegion { dst_offset: 4, ..Default::default() }) {
                Ok(()) => {}
                // D3D12 devices without unrestricted buffer-texture copies place footprints at
                // multiples of 512: the core refuses the rest
                Err(Error::Unsupported(m)) if b == BackendKind::D3D12 => {
                    println!("{b:?}: offset 4 refused ({m}), copying at 512");
                    t.copy_to(&rb, &CopyRegion { dst_offset: 512, ..Default::default() }).unwrap();
                }
                Err(e) => panic!("{b:?}: {e}"),
            }
        }
        clean(&device);
    }
}

/// Depth and stencil formats copy between textures of the same format only: refused by the
/// core before tracking, so the list stays usable.
#[test]
fn mixed_depth_copies_are_refused() {
    for device in devices() {
        let b = device.backend();
        let r32 = device.create_texture(TextureDesc::d2(4, 4, Format::R32_FLOAT)).unwrap();
        let d32 = device.create_texture(TextureDesc::d2(4, 4, Format::D32_FLOAT)).unwrap();
        assert!(value(r32.copy_to(&d32, &CopyRegion::default())), "{b:?}");
        assert!(value(d32.copy_to(&r32, &CopyRegion::default())), "{b:?}");
        let Ok(mut list) = device.create_command_list() else {
            clean(&device);
            continue;
        };
        assert!(value(list.copy(&r32, &d32, &CopyRegion::default())), "{b:?}");
        let data: Vec<u8> = (0..16).collect();
        let up = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Upload, ..Default::default() }).unwrap();
        up.upload(&data, 0).unwrap();
        let rb = device.create_buffer(BufferDesc { size: 16, heap_type: HeapType::Readback, ..Default::default() }).unwrap();
        list.copy(&up, &rb, &CopyRegion::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        assert_eq!(rb.readback(16, 0).unwrap(), data, "{b:?}: the copy after the refused one");
        clean(&device);
    }
}

/// Typed UAV buffers written with no `[[vk::image_format]]`: Vulkan gives their storage texel
/// buffers the format of the bound buffer (as it does for storage images), so devices without
/// `shaderStorageImageWriteWithoutFormat` (MoltenVK) write them cleanly too
/// (VUID-...-OpTypeImage-07029 before).
const TYPED_WRITES: &str = r#"
RWBuffer<uint> a : register(u0);
RWBuffer<float4> b : register(u1);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    a[id.x] = id.x * 3;
    b[id.x] = float4(id.x, 1, 2, 3);
}
"#;

#[test]
fn typed_uav_buffers_without_format() {
    if no_dxc() {
        return;
    }
    for device in devices() {
        if lacks(&device, Format::R32_UINT, |c| c.storage) || lacks(&device, Format::R32G32B32A32_FLOAT, |c| c.storage) {
            clean(&device);
            continue;
        }
        let a = device.create_buffer(BufferDesc { size: 16, format: Some(Format::R32_UINT), ..Default::default() }).unwrap();
        let b = device.create_buffer(BufferDesc { size: 64, format: Some(Format::R32G32B32A32_FLOAT), ..Default::default() }).unwrap();
        let c = match device.create_compute(&shaders::hlsl(TYPED_WRITES, "main", "cs_6_0"), ComputeDesc { uav: &[&a, &b], ..Default::default() }) {
            Err(Error::Unsupported(e)) => {
                println!("skipped: {:?}: {e}", device.backend());
                clean(&device);
                continue;
            }
            c => c.unwrap(),
        };
        c.dispatch(1, 1, 1, &[]).unwrap();
        let ints: Vec<u32> = floats(&device, &a, 4).iter().map(|f| f.to_bits()).collect();
        assert_eq!(ints, [0, 3, 6, 9], "{:?}", device.backend());
        let fs = floats(&device, &b, 16);
        assert_eq!(fs, [0.0, 1.0, 2.0, 3.0, 1.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 3.0, 1.0, 2.0, 3.0], "{:?}", device.backend());
        clean(&device);
    }
}
