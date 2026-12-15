//! Mip generation (`Resource::generate_mips`, `CommandList::generate_mips`).

use compushady::*;

mod debug_common;

fn devices() -> Vec<Device> {
    debug_common::devices()
}

const RGBA: Format = Format::R8G8B8A8_UNORM;

/// Mip `mip` of slice `slice` of an RGBA8 texture, row by row.
fn level(device: &Device, t: &Texture, mip: u32, slice: u32) -> Vec<[u8; 4]> {
    let (w, h) = ((t.info().width() >> mip).max(1), (t.info().height() >> mip).max(1));
    let rb = device.create_buffer(BufferDesc { size: t.size(), heap_type: HeapType::Readback, ..Default::default() }).unwrap();
    t.copy_to(&rb, &CopyRegion { src_slice: slice, src_mip: mip, ..Default::default() }).unwrap();
    rb.readback2d(t.mip_row_pitch(mip), w, h, 4).unwrap()[..(w * h * 4) as usize].chunks(4).map(|c| c.try_into().unwrap()).collect()
}

/// Fill mip 0 of `slice` with `pixel(x, y)`.
fn fill(device: &Device, t: &Texture, slice: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) {
    let (w, h) = (t.info().width(), t.info().height());
    let up = device.create_buffer(BufferDesc { size: t.mip_size(0), heap_type: HeapType::Upload, ..Default::default() }).unwrap();
    let data: Vec<u8> = (0..h).flat_map(|y| (0..w).map(move |x| (x, y))).flat_map(|(x, y)| pixel(x, y)).collect();
    up.upload2d(&data, t.mip_row_pitch(0), w, h, 4).unwrap();
    up.copy_to(t, &CopyRegion { dst_slice: slice, ..Default::default() }).unwrap();
}

fn near(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(&b).all(|(x, y)| x.abs_diff(*y) <= 1)
}

/// Four quadrants of four colours: mip 1 keeps them, the last mip is their average, and the
/// image is not flipped on the way down.
#[test]
fn mips_average_the_mip_above() {
    let quadrant = |x: u32, y: u32, half: u32| match (x < half, y < half) {
        (true, true) => [255, 0, 0, 255],
        (false, true) => [0, 255, 0, 255],
        (true, false) => [0, 0, 255, 255],
        (false, false) => [255, 255, 255, 255],
    };
    for device in devices() {
        let backend = device.backend();
        let t = device.create_texture(TextureDesc { mips: 4, slices: 2, ..TextureDesc::d2(8, 8, RGBA) }).unwrap();
        fill(&device, &t, 0, |x, y| quadrant(x, y, 4));
        fill(&device, &t, 1, |_, _| [10, 20, 30, 255]);
        t.generate_mips().unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        for (mip, size) in [(1u32, 4u32), (2, 2)] {
            let got = level(&device, &t, mip, 0);
            for (i, p) in got.iter().enumerate() {
                let (x, y) = (i as u32 % size, i as u32 / size);
                assert!(near(*p, quadrant(x, y, size / 2)), "{backend:?}: mip {mip} ({x}, {y}) is {p:?}");
            }
        }
        let last = level(&device, &t, 3, 0);
        assert!(near(last[0], [128, 128, 128, 255]), "{backend:?}: the 1x1 mip is {:?}", last[0]);
        for mip in 1..4 {
            assert!(level(&device, &t, mip, 1).iter().all(|p| near(*p, [10, 20, 30, 255])), "{backend:?}: slice 1 mip {mip}");
        }
        debug_common::clean(&device);
    }
}

/// On a list, after a draw into the first mip, in one submit; and what it refuses.
#[test]
fn mips_on_a_command_list_and_refusals() {
    for device in devices() {
        let backend = device.backend();
        let t = device.create_texture(TextureDesc { mips: 3, ..TextureDesc::d2(4, 4, RGBA) }).unwrap();
        fill(&device, &t, 0, |x, _| if x < 2 { [200, 0, 0, 255] } else { [0, 200, 0, 255] });
        let mut list = device.create_command_list().unwrap();
        list.generate_mips(&t).unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        device.submit(list).unwrap().wait().unwrap();
        let one = level(&device, &t, 1, 0);
        assert!(near(one[0], [200, 0, 0, 255]) && near(one[1], [0, 200, 0, 255]), "{backend:?}: {one:?}");
        assert!(near(level(&device, &t, 2, 0)[0], [100, 100, 0, 255]), "{backend:?}");

        let value = |r: Result<()>| matches!(r, Err(Error::Value(_)));
        let single = device.create_texture(TextureDesc::d2(4, 4, RGBA)).unwrap();
        single.generate_mips().unwrap();
        let depth = device.create_texture(TextureDesc { mips: 2, ..TextureDesc::d2(4, 4, Format::D32_FLOAT) }).unwrap();
        assert!(value(depth.generate_mips()), "{backend:?}: depth");
        let integer = device.create_texture(TextureDesc { mips: 2, ..TextureDesc::d2(4, 4, Format::R8G8B8A8_UINT) }).unwrap();
        assert!(value(integer.generate_mips()), "{backend:?}: integer");
        let view = t.view(&ViewDesc { mips: 0..2, ..ViewDesc::new() }).unwrap();
        assert!(value(view.generate_mips()), "{backend:?}: a view");
        let buffer = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        assert!(value(buffer.generate_mips()), "{backend:?}: a buffer");
        debug_common::clean(&device);
    }
}
