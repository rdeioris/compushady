//! The GPU painter against the CPU reference renderer, document by document.
#![cfg(feature = "html-reference")]

mod html_common;

use std::time::Duration;

use compushady::html::{DrawDesc, HtmlDesc, HtmlView};
use compushady::{BackendKind, Device};
use html_common::{clean, devices, read, target};

const BASE: &str = "<style>html,body{margin:0;background:#101820}div{position:absolute}</style>";
const SIZE: (u32, u32) = (256, 192);
/// The page background of `BASE`, opaque #101820.
const BACKGROUND: [u8; 4] = [0x10, 0x18, 0x20, 0xff];
/// Every document paints at least this many pixels other than the background in the
/// reference, so a document whose CSS both painters ignore cannot pass.
const PAINTED: usize = 500;

struct Difference {
    max: u8,
    mean: f64,
    /// Pixels where a channel differs by more than 32.
    far: usize,
    worst: (u32, u32),
}

fn difference(a: &[u8], b: &[u8], width: u32) -> Difference {
    let (mut max, mut sum, mut far, mut worst) = (0u8, 0u64, 0usize, (0, 0));
    for (i, (pa, pb)) in a.chunks(4).zip(b.chunks(4)).enumerate() {
        let d = pa
            .iter()
            .zip(pb)
            .map(|(x, y)| x.abs_diff(*y))
            .max()
            .unwrap();
        sum += d as u64;
        if d > 32 {
            far += 1;
        }
        if d > max {
            max = d;
            worst = (i as u32 % width, i as u32 / width);
        }
    }
    Difference {
        max,
        mean: sum as f64 / (a.len() / 4) as f64,
        far,
        worst,
    }
}

/// Draws `body` with both painters. `max` bounds any channel of any pixel, `mean` the average
/// difference, `far` the number of pixels allowed to be more than 32 away (edge pixels).
fn compare(name: &str, body: &str, scale: f32, max: u8, mean: f64, far: usize) {
    compare_with(name, body, scale, max, (mean, mean, |_| false), far, &[]);
}

/// Qualcomm's vendor id (the Adreno 650 of the Quest 2).
const QUALCOMM: u32 = 0x5143;

/// D3D12's software adapter (WARP).
fn warp(device: &Device) -> bool {
    device.backend() == BackendKind::D3D12 && !device.info().is_hardware
}

/// Devices that round the premultiplied colour of the pixel shader to 8 bits before they blend,
/// where others blend the float: translucent colours land a level off (see `rectangles`). WARP
/// and the Adreno 650 (Quest 2, Vulkan).
fn rounds_before_blending(device: &Device) -> bool {
    warp(device) || device.info().vendor_id == QUALCOMM
}

/// `compare` with another `mean` for the devices `raised` picks.
#[allow(clippy::too_many_arguments)]
fn compare_raised(
    name: &str,
    body: &str,
    scale: f32,
    max: u8,
    mean: f64,
    raised_mean: f64,
    raised: fn(&Device) -> bool,
    far: usize,
) {
    compare_with(name, body, scale, max, (mean, raised_mean, raised), far, &[]);
}

/// `compare` for a document with resources (name and bytes), added before it is loaded.
#[allow(clippy::too_many_arguments)]
fn compare_with(
    name: &str,
    body: &str,
    scale: f32,
    max: u8,
    (mean, raised_mean, raised): (f64, f64, fn(&Device) -> bool),
    far: usize,
    resources: &[(&str, &[u8])],
) {
    for device in devices() {
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: SIZE.0,
                height: SIZE.1,
                scale,
                ..Default::default()
            },
        )
        .unwrap();
        for (resource, bytes) in resources {
            view.add_resource(resource, bytes.to_vec());
        }
        view.load_html(&format!("{BASE}{body}"));
        assert!(view.update(Duration::ZERO));
        let mean = if raised(&device) { raised_mean } else { mean };
        check(&device, &mut view, name, SIZE, BACKGROUND, max, mean, far);
    }
}

/// Draws the loaded and updated `view` and the reference, and compares them. `background` is
/// what the page paints nowhere (an opaque colour, or `[0; 4]` for a transparent page).
/// Returns the two images.
#[allow(clippy::too_many_arguments)]
fn check(
    device: &Device,
    view: &mut HtmlView,
    name: &str,
    size: (u32, u32),
    background: [u8; 4],
    max: u8,
    mean: f64,
    far: usize,
) -> (Vec<u8>, Vec<u8>) {
    let backend = device.backend();
    let reference = view.render_reference();
    let texture = target(device, size.0, size.1);
    view.render_to(
        &texture,
        DrawDesc {
            clear: Some([0.0; 4]),
            ..Default::default()
        },
    )
    .unwrap();
    let gpu = read(device, &texture);
    assert_eq!(
        gpu.len(),
        reference.len(),
        "{backend:?} {name}: image sizes"
    );
    let painted = reference.chunks(4).filter(|p| *p != background).count();
    assert!(
        painted >= PAINTED,
        "{backend:?} {name}: the reference paints only {painted} pixels"
    );
    let d = difference(&gpu, &reference, size.0);
    println!(
        "fidelity: {backend:?} {name}: max {} mean {:.3} far {} worst at {:?}",
        d.max, d.mean, d.far, d.worst
    );
    let at = ((d.worst.1 * size.0 + d.worst.0) * 4) as usize;
    println!(
        "fidelity: {backend:?} {name}: worst pixel gpu {:?} reference {:?}",
        &gpu[at..at + 4],
        &reference[at..at + 4]
    );
    clean(device);
    assert!(
        d.max <= max && d.mean <= mean && d.far <= far,
        "{backend:?} {name}: max {} (allowed {max}), mean {:.3} (allowed {mean}), far {} (allowed {far}), worst at {:?}",
        d.max,
        d.mean,
        d.far,
        d.worst
    );
    (gpu, reference)
}

const CHECKER: &[u8] = include_bytes!("fixtures/html/checker.png");
/// 41 x 41: a first and a last row and column of their own colours, so a tile seam that reads
/// the wrong edge shows.
const TILE41: &[u8] = include_bytes!("fixtures/html/tile41.png");

// Measured on Vulkan and wgpu (Linux), Metal, Vulkan and wgpu (Mac): max 12, mean 0.140 (0.139
// on the Mac), far 0. The worst pixel is (143, 90): gpu [54, 69, 83] against reference
// [45, 58, 71], in the top left corner (radius 16) of the rounded `contain` box, so rounded
// corner anti-aliasing and not an image pixel. The 41 x 41 tiles (bottom row, nearest and
// bilinear) cross seams at multiples of 41 texels; before `wrap` corrected its inexact
// division they read the last row for the first at y = 176 (max 191, far 346 on Linux).
#[test]
fn images() {
    compare_with(
        "images",
        "<img src='checker.png' style='position:absolute;left:10px;top:10px;width:8px;height:8px'>\
         <img src='checker.png' style='position:absolute;left:30px;top:10px;width:80px;height:60px'>\
         <img src='checker.png' style='position:absolute;left:130px;top:10px;width:80px;height:60px;image-rendering:pixelated'>\
         <div style='left:10px;top:90px;width:100px;height:60px;background:#203040 url(checker.png)'></div>\
         <div style='left:130px;top:90px;width:100px;height:60px;border-radius:16px;background:url(checker.png) center/contain no-repeat #405060'></div>\
         <div style='left:10px;top:155px;width:113px;height:32px;background:url(tile41.png) 0 -20px;image-rendering:pixelated'></div>\
         <div style='left:133px;top:155px;width:113px;height:32px;background:url(tile41.png) 0 -20px'></div>",
        1.0,
        15,
        (0.17, 0.17, |_| false),
        0,
        &[("checker.png", CHECKER), ("tile41.png", TILE41)],
    );
}

// The yellow bars are thinner than a pixel ([20.3, 20.7], [30.25, 30.75], [40.8, 41.2] and
// y [100.3, 100.7]) and two boxes have no width (at x = 50.5, and `scaleX(0)`), which draws
// nothing. Measured on Vulkan and wgpu (Linux), Metal, Vulkan and wgpu (Mac): max 1, mean
// 0.005, far 0. Before plain rectangles were covered by area, the bars inside one pixel drew
// 0.7 and 0.75 for 0.4 and 0.5, and the boxes without width a line of half coverage at
// x = 50.5 and 60.5 (max 119, mean 0.540, far 300 on Linux).
// D3D12 (WARP): max 1, mean 0.057, far 0. WARP rounds the premultiplied colour to 8 bits before
// it blends: the 60% blue over the background is 0.6 * 64 + 0.4 * 16 = 44.8 red, 45 elsewhere,
// but 38.4 -> 38, + 6.4 = 44.4 -> 44 on WARP (2610 pixels); the bars of coverage 0.4, 0.5 and
// 0.2 are a level off the same way (300 pixels). The images differ from Vulkan's (Linux) by
// those 2910 pixels only, each by one level.
// The Adreno 650 (Quest 2, Vulkan) rounds the same way: its image is WARP's, byte for byte.
#[test]
fn rectangles() {
    compare_raised(
        "rectangles",
        "<div style='left:10px;top:10px;width:100px;height:60px;background:#e04040'></div>\
         <div style='left:60.5px;top:40.25px;width:80.5px;height:50.5px;background:rgba(64,160,255,0.6)'></div>\
         <div style='left:150px;top:100px;width:90.75px;height:70.75px;background:#40c060'></div>\
         <div style='left:20px;top:100px;width:10px;height:60px;background:#ffd040;transform-origin:0 0;transform:translateX(0.3px) scaleX(0.04)'></div>\
         <div style='left:30px;top:100px;width:10px;height:60px;background:#ffd040;transform-origin:0 0;transform:translateX(0.25px) scaleX(0.05)'></div>\
         <div style='left:40px;top:100px;width:10px;height:60px;background:#ffd040;transform-origin:0 0;transform:translateX(0.8px) scaleX(0.04)'></div>\
         <div style='left:50px;top:100px;width:0;height:60px;background:#ffd040;transform:translateX(0.5px)'></div>\
         <div style='left:60px;top:100px;width:10px;height:60px;background:#ffd040;transform-origin:0 0;transform:translateX(0.5px) scaleX(0)'></div>\
         <div style='left:80px;top:100px;width:60px;height:10px;background:#ffd040;transform-origin:0 0;transform:translateY(0.3px) scaleY(0.04)'></div>",
        1.0,
        2,
        0.01,
        0.06,
        rounds_before_blending,
        0,
    );
}

// Round corners, round border rings and round clips are drawn by signed distance to the true
// circle; the reference flattens the same arcs to a polygon whose corners are on the circle and
// whose edges are up to 0.25 px inside it (vello_cpu's `flatten::TOL`). Edge pixels of every arc
// differ by up to about a fifth of a pixel of coverage, 35 to 55 levels, which `far` counts. The
// shapes are not displaced: straight edges and interiors agree to a level or two.

#[test]
fn rounded_rectangles() {
    // Measured: max 39, mean 0.269, far 20 (each one an arc edge pixel). Of the mean, about 0.1
    // is the 70% white: the reference blends in 8 bits and lands one level above (184 vs 183).
    // D3D12 (WARP): max 38, mean 0.360, far 20. WARP rounds the white's 178.5 to 178 before it
    // blends (see `rectangles`): green 178 + 7.2 = 185 where the others have 185.7 -> 186, two
    // levels under the reference's 187 on about 4900 pixels. The Adreno 650 (Quest 2) also
    // rounds first but takes 179 (184, 186, 189): mean 0.270, so the raise is WARP's only.
    compare_raised(
        "rounded",
        "<div style='left:10px;top:10px;width:100px;height:60px;background:#e04040;border-radius:12px'></div>\
         <div style='left:130px;top:10px;width:100px;height:60px;background:#40c060;border-radius:30px 4px 20px 0'></div>\
         <div style='left:10px;top:90px;width:80px;height:80px;background:rgba(255,255,255,0.7);border-radius:40px'></div>",
        1.0,
        40,
        0.3,
        0.37,
        warp,
        24,
    );
}

#[test]
fn borders() {
    // Measured: max 49, mean 0.091, far 64, all on the four arcs of the 14px ring (outer and
    // inner edge).
    compare(
        "borders",
        "<div style='left:10px;top:10px;width:100px;height:60px;border:4px solid #ffd040'></div>\
         <div style='left:130px;top:10px;width:90px;height:60px;border:3px solid #40c0ff;border-radius:14px'></div>\
         <div style='left:10px;top:100px;width:100px;height:50px;border-bottom:2px solid #fff;border-left:6px solid #e04040'></div>\
         <div style='left:130px;top:100px;width:90px;height:50px;border:5px solid;border-color:#e04040 #40c060 #40c0ff #ffd040'></div>",
        1.0,
        52,
        0.25,
        72,
    );
}

#[test]
fn clips() {
    // Measured: max 52, mean 0.056, far 40, all on the arcs of the 24px rounded clip.
    compare(
        "clips",
        "<div style='left:10px;top:10px;width:100px;height:80px;overflow:hidden'>\
           <div style='left:-20px;top:-20px;width:90px;height:90px;background:#e04040'></div>\
           <div style='left:50px;top:40px;width:120px;height:120px;background:#40c060'></div></div>\
         <div style='left:130px;top:10px;width:100px;height:100px;overflow:hidden;border-radius:24px;background:#203040'>\
           <div style='left:-10px;top:-10px;width:70px;height:70px;background:#40c0ff'></div>\
           <div style='left:50px;top:50px;width:80px;height:80px;background:#ffd040'></div></div>",
        1.0,
        56,
        0.15,
        48,
    );
}

#[test]
fn paths() {
    // The CSS triangle, an ellipse and dashes: none is a rectangle or a round-cornered box.
    // Each dashed side is clipped to its corner trapezoid; here the dashes are on two opposite
    // sides only, so those clips are rectangles (`nested_and_path_clips` has the full border).
    compare(
        "paths",
        "<div style='left:20px;top:20px;width:0;height:0;border-left:50px solid transparent;border-right:50px solid transparent;border-bottom:80px solid #e04040'></div>\
         <div style='left:140px;top:30px;width:100px;height:50px;background:#40c0ff;border-radius:50%'></div>\
         <div style='left:20px;top:120px;width:200px;height:40px;border-top:3px dashed #ffd040;border-bottom:3px dashed #ffd040'></div>\
         <div style='left:232px;top:100px;width:12px;height:80px;border-left:3px dashed #40c060;border-right:3px dashed #40c060'></div>",
        1.0,
        48,
        0.3,
        0,
    );
}

#[test]
fn nested_and_path_clips() {
    // Measured: max 47, mean 0.059 (Linux) / 0.057 (macOS), far 16, on Vulkan, wgpu and Metal.
    compare(
        "nested clips",
        "<div style='left:10px;top:10px;width:100px;height:100px;overflow:hidden;border-radius:24px;background:#203040'>\
           <div style='left:10px;top:30px;width:120px;height:60px;overflow:hidden;border-radius:16px'>\
             <div style='left:0;top:0;width:120px;height:60px;background:#40c0ff'></div></div></div>\
         <div style='left:130px;top:10px;width:100px;height:80px;background:#e04040;clip-path:polygon(50% 0, 100% 100%, 0 100%)'></div>\
         <div style='left:150px;top:110px;width:60px;height:60px;overflow:hidden;transform:rotate(30deg)'>\
           <div style='left:-20px;top:-20px;width:120px;height:120px;background:#40c060'></div></div>\
         <div style='left:10px;top:125px;width:110px;height:50px;border:4px dashed #ffd040'></div>",
        1.0,
        48,
        0.07,
        18,
    );
}

#[test]
fn text() {
    // Measured: max 2, mean 0.060 (Linux) / 0.048 (macOS), far 0: rounding only.
    compare(
        "text",
        "<div style='left:8px;top:8px;color:#fff;font-size:32px'>Speed 312 km/h</div>\
         <div style='left:8px;top:60px;color:#40c0ff;font-size:14px'>The quick brown fox jumps over the lazy dog 0123456789</div>\
         <div style='left:8px;top:90px;color:#ffd040;font-size:11px;font-weight:bold'>ALT 10400 ft / HDG 271 / FUEL 62%</div>\
         <div style='left:8px;top:120px;color:#e04040;font-size:48px;font-style:italic'>Agy</div>",
        1.0,
        8,
        0.1,
        0,
    );
}

#[test]
fn scale_two() {
    // Measured: max 54, mean 0.072, far 20, all on the arcs of the 12 px (6 CSS px) corners.
    compare(
        "scale2",
        "<div style='left:5px;top:5px;width:50px;height:30px;background:#e04040;border-radius:6px;border:2px solid #fff'></div>\
         <div style='left:5px;top:45px;color:#fff;font-size:16px'>Scale 2.0</div>",
        2.0,
        60,
        0.1,
        24,
    );
}

#[test]
fn gradients() {
    // Measured: max 42, far 16 on every backend, all on the arcs of the 20 px corners (without
    // them: max 2, far 0, the repeats' hard edges included); mean 0.371 on the Linux machine,
    // 0.344 on the Mac. Worst pixel (138, 133), a corner arc.
    compare(
        "gradients",
        "<div style='left:10px;top:10px;width:110px;height:40px;background:linear-gradient(90deg,#2fd36b,#e8d44a,#e2533a)'></div>\
         <div style='left:130px;top:10px;width:110px;height:40px;background:linear-gradient(30deg,rgba(255,0,0,0.8),transparent 70%,#40c0ff)'></div>\
         <div style='left:10px;top:60px;width:110px;height:60px;background:radial-gradient(circle at 30% 40%,#fff,#e04040 50%,#203040)'></div>\
         <div style='left:130px;top:60px;width:110px;height:60px;background:conic-gradient(from 45deg,#e04040,#40c060,#40c0ff,#e04040)'></div>\
         <div style='left:10px;top:130px;width:110px;height:50px;background:repeating-linear-gradient(90deg,#ffd040 0,#ffd040 10px,#203040 20px)'></div>\
         <div style='left:130px;top:130px;width:110px;height:50px;border-radius:20px;background:linear-gradient(180deg,#fff,#203040)'></div>",
        1.0,
        44,
        0.4,
        18,
    );
}

#[test]
fn shadows() {
    // Measured: max 49, far 72 on every backend and both machines, mean 0.339 on Linux, 0.340 on
    // the Mac. Every pixel more than 8 off lies within 14 px of a box corner (the arcs of the
    // radius 8, 10 and the ring); the blurred edges and the sharp shadow edges agree to 8. The
    // cause is the reference's flattening of arcs to chords (tolerance 0.25 px, see above), as
    // in the other documents' corners; the shader evaluates the exact circle. Worst pixel
    // (147, 114), the corner arc of the inset shadow.
    compare(
        "shadows",
        "<div style='left:20px;top:20px;width:80px;height:50px;background:#e8e8e8;border-radius:8px;box-shadow:0 4px 12px rgba(0,0,0,0.8)'></div>\
         <div style='left:140px;top:20px;width:80px;height:50px;background:rgba(64,192,255,0.4);box-shadow:6px 6px 10px 2px #ffd040'></div>\
         <div style='left:20px;top:110px;width:80px;height:50px;background:#40c060;border-radius:12px;box-shadow:inset 0 0 14px #000'></div>\
         <div style='left:140px;top:110px;width:80px;height:50px;background:#203040;border-radius:10px;box-shadow:0 0 0 4px #e04040, inset 3px 3px 0 #fff'></div>",
        1.0,
        52,
        0.36,
        76,
    );
}

#[test]
fn opacity() {
    // Measured: max 2, far 0 on every backend, mean 0.255 on Linux, 0.249 on the Mac. The
    // reference rounds group composites up by one: (135, 15), #203040 at 0.7 over #101820, is
    // 27.2, 40.8, 54.4 exactly; the reference has 28, 42, 55. The groups cover half the page.
    compare(
        "opacity",
        "<div style='left:10px;top:10px;width:110px;height:70px;opacity:0.5'>\
           <div style='left:0;top:0;width:70px;height:70px;background:#e04040'></div>\
           <div style='left:40px;top:20px;width:70px;height:50px;background:#40c0ff'></div></div>\
         <div style='left:130px;top:10px;width:110px;height:70px;opacity:0.7;background:#203040'>\
           <div style='left:10px;top:10px;width:90px;height:50px;opacity:0.5;background:#ffd040;color:#fff'>Nested</div></div>\
         <div style='left:10px;top:100px;width:230px;height:40px;opacity:0.8;color:#fff;font-size:24px'>Altitude 10400</div>",
        1.0,
        3,
        0.27,
        0,
    );
}

/// `count` opaque 8 x 8 boxes from `first` on, 25 to a row, each its own colour: one fill
/// instance each. Mirrored by the headless `the_growth_document_crosses_256_instances`.
fn boxes(first: usize, count: usize) -> String {
    (first..first + count)
        .map(|i| {
            let (x, y) = (4 + (i % 25) * 10, 4 + (i / 25) * 10);
            let (r, g, b) = ((i * 37) % 256, (i * 91) % 256, (i * 53 + 64) % 256);
            format!(
                "<div style='left:{x}px;top:{y}px;width:8px;height:8px;background:rgb({r},{g},{b})'></div>"
            )
        })
        .collect()
}

/// Four frames drawn into the caller's own command lists, each submitted and waited for and
/// compared with the reference. The first has 200 boxes and four glyphs, under the 256
/// instances the view starts with; the third adds 150 boxes, so the instance buffer grows
/// while the staging ring is in use; every frame changes the text, so every draw repaints
/// and the ring wraps. Before the last `update`, a draw of the changed but not laid out page
/// draws the previous frame again.
#[test]
fn repaints_into_caller_lists_and_growth() {
    for device in devices() {
        let backend = device.backend();
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: SIZE.0,
                height: SIZE.1,
                ..Default::default()
            },
        )
        .unwrap();
        view.load_html(&format!(
            "{BASE}<div style='left:0;top:0;width:256px;height:150px'>{}</div>\
             <div id=more style='left:0;top:0;width:256px;height:150px'></div>\
             <div id=v style='left:8px;top:150px;color:#fff;font-size:24px'>0000</div>",
            boxes(0, 200)
        ));
        let texture = target(&device, SIZE.0, SIZE.1);
        let value = view.query("#v").unwrap().unwrap();
        let more = view.query("#more").unwrap().unwrap();
        let draw = |view: &mut HtmlView| {
            let mut list = device.create_command_list().unwrap();
            view.draw(
                &mut list,
                &texture,
                DrawDesc {
                    clear: Some([0.0; 4]),
                    ..Default::default()
                },
            )
            .unwrap();
            device.submit(list).unwrap().wait().unwrap();
            read(&device, &texture)
        };
        let mut previous = Vec::new();
        for (frame, text) in ["0000", "1234", "5678", "9012"].into_iter().enumerate() {
            if frame > 0 {
                view.set_text(value, text).unwrap();
            }
            if frame == 2 {
                view.set_inner_html(more, &boxes(200, 150)).unwrap();
            }
            if frame == 3 {
                let stale = draw(&mut view);
                let d = difference(&stale, &previous, SIZE.0);
                assert_eq!(
                    (d.max, d.far),
                    (0, 0),
                    "{backend:?}: a page not laid out is not painted again"
                );
            }
            assert!(view.update(Duration::from_millis(16 * frame as u64)));
            let gpu = draw(&mut view);
            let reference = view.render_reference();
            let d = difference(&gpu, &reference, SIZE.0);
            println!(
                "fidelity: {backend:?} frame {frame} ({text}): max {} mean {:.3} far {} worst at {:?}",
                d.max, d.mean, d.far, d.worst
            );
            // Opaque boxes on whole pixels and text, as the `text` document: rounding only.
            assert!(
                d.max <= 8 && d.mean <= 0.1 && d.far == 0,
                "{backend:?} frame {frame}: max {}, mean {:.3}, far {}, worst at {:?}",
                d.max,
                d.mean,
                d.far,
                d.worst
            );
            previous = gpu;
        }
        clean(&device);
    }
}

/// The HUD fixture as the other tests fill it: 24 telemetry rows and a speed.
fn hud(device: &Device) -> HtmlView {
    let mut view = HtmlView::new(
        device,
        HtmlDesc {
            width: 1920,
            height: 1080,
            ..Default::default()
        },
    )
    .unwrap();
    view.load_html(include_str!("fixtures/html/hud.html"));
    view.update(Duration::ZERO);
    let rows = view.query("#rows").unwrap().unwrap();
    let html: String = (0..24)
        .map(|i| {
            format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")
        })
        .collect();
    view.set_inner_html(rows, &html).unwrap();
    let speed = view.query("#speed").unwrap().unwrap();
    view.set_text(speed, "312").unwrap();
    assert!(view.update(Duration::from_millis(16)));
    view
}

// The page is transparent, so the premultiplied RGBA are compared as they are. Measured on
// Vulkan and wgpu (Linux) and Metal, Vulkan and wgpu (Mac), the same on the three backends of
// a machine: max 54, far 372 (Linux) / 332 (Mac), mean 0.257 (Linux) / 0.036 (Mac). Worst
// pixel (935, 509): gpu [61, 130, 81, 130] against reference [36, 76, 48, 76].
//
// Every pixel more than 32 off is on an arc: the four corners (radius 12) of each of the five
// panels, the left ends of the bars (radius 7) and the crosshair's ring (outer radius 42).
// The text has none. The worst pixel is on the ring: its centre is 41.93 px from the circle's
// centre, 0.07 px inside the outer edge, so the exact coverage is about 0.57 of 230 (130, as
// drawn); the reference has 0.33, an edge 0.24 px further in, as the chords of its 0.25 px
// flattening put it.
//
// The mean on Linux comes from the panels, not from arcs. The panel's premultiplied colour,
// rgba(10, 30, 20, 0.55), is exactly 5.5, 16.5, 11, 140.25: the Linux GPU resolves the .5
// ties down (5, 16, 11, 140 at the bare panel pixel (30, 30)), the Mac and the reference up
// (6, 17, 11, 140), so the panels' pixels are one level lower on Linux. Hence a mean bound
// for each machine.
#[test]
fn the_hud() {
    let mean = if cfg!(target_os = "macos") { 0.05 } else { 0.27 };
    for device in devices() {
        let mut view = hud(&device);
        let (gpu, reference) =
            check(&device, &mut view, "hud", (1920, 1080), [0; 4], 56, mean, 400);
        let at = (30 * 1920 + 30) * 4;
        println!(
            "fidelity: {:?} hud: bare panel pixel (30, 30) gpu {:?} reference {:?}",
            device.backend(),
            &gpu[at..at + 4],
            &reference[at..at + 4]
        );
        timings(&device, &mut view);
    }
}

/// Time of a redraw without a change, and of one with a new speed: `update`, and `render_to`,
/// which includes the submission and the wait for the GPU. Printed, not asserted.
fn timings(device: &Device, view: &mut HtmlView) {
    let texture = target(device, 1920, 1080);
    let speed = view.query("#speed").unwrap().unwrap();
    let mut now = Duration::from_millis(16);
    for changed in [false, true] {
        let (mut update, mut draw) = (Duration::ZERO, Duration::ZERO);
        for i in 0..20 {
            if changed {
                view.set_text(speed, &format!("{}", 300 + i)).unwrap();
            }
            now += Duration::from_millis(16);
            let start = std::time::Instant::now();
            view.update(now);
            update += start.elapsed();
            let start = std::time::Instant::now();
            view.render_to(&texture, DrawDesc::default()).unwrap();
            draw += start.elapsed();
        }
        println!(
            "hud {:?}: changed {changed}: update {:?}, draw and wait {:?}",
            device.backend(),
            update / 20,
            draw / 20
        );
    }
}
