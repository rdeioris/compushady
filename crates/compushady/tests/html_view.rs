mod html_common;

use std::time::Duration;

use compushady::{ColorTarget, Format, Load, RenderPassDesc};
use compushady::html::{DrawDesc, HtmlDesc, HtmlView};
use html_common::{clean, devices, half, near, pixel, read, read_bytes, target, target_format};

const BASE: &str = "<style>html,body{margin:0}div{position:absolute}</style>";

fn view(device: &compushady::Device, width: u32, height: u32, html: &str) -> HtmlView {
    let mut view = HtmlView::new(
        device,
        HtmlDesc {
            width,
            height,
            ..Default::default()
        },
    )
    .unwrap();
    view.load_html(html);
    assert!(view.update(Duration::ZERO));
    view
}

#[test]
fn a_box_is_drawn_where_css_puts_it() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(
            &device,
            64,
            64,
            &format!(
                "{BASE}<div style='left:8px;top:16px;width:32px;height:24px;background:#f00'></div>"
            ),
        );
        let texture = target(&device, 64, 64);
        view.render_to(
            &texture,
            DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        let data = read(&device, &texture);
        assert_eq!(
            pixel(&data, 64, 20, 28),
            [255, 0, 0, 255],
            "{backend:?} inside"
        );
        assert_eq!(
            pixel(&data, 64, 8, 16),
            [255, 0, 0, 255],
            "{backend:?} first pixel"
        );
        assert_eq!(
            pixel(&data, 64, 39, 39),
            [255, 0, 0, 255],
            "{backend:?} last pixel"
        );
        assert_eq!(
            pixel(&data, 64, 7, 16),
            [0, 0, 0, 0],
            "{backend:?} left of it"
        );
        assert_eq!(
            pixel(&data, 64, 40, 39),
            [0, 0, 0, 0],
            "{backend:?} right of it"
        );
        assert_eq!(
            pixel(&data, 64, 20, 40),
            [0, 0, 0, 0],
            "{backend:?} below it"
        );
        clean(&device);
    }
}

#[test]
fn the_page_is_blended_over_what_the_target_holds() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(
            &device,
            32,
            32,
            &format!(
                "{BASE}<div style='left:0;top:0;width:16px;height:32px;background:rgba(255,0,0,0.5)'></div>"
            ),
        );
        let texture = target(&device, 32, 32);
        // The application's own frame: opaque blue.
        let mut list = device.create_command_list().unwrap();
        list.begin_render(&RenderPassDesc {
            color: &[ColorTarget {
                view: &texture,
                load: Load::Clear([0.0, 0.0, 1.0, 1.0]),
                store: true,
                resolve: None,
            }],
            depth: None,
        })
        .unwrap();
        list.end_render().unwrap();
        view.draw(&mut list, &texture, DrawDesc::default()).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        let data = read(&device, &texture);
        assert!(
            near(pixel(&data, 32, 8, 16), [128, 0, 128, 255], 2),
            "{backend:?} blended: {:?}",
            pixel(&data, 32, 8, 16)
        );
        assert_eq!(
            pixel(&data, 32, 24, 16),
            [0, 0, 255, 255],
            "{backend:?} untouched"
        );
        clean(&device);
    }
}

#[test]
fn the_offset_moves_the_page_on_the_target() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(
            &device,
            16,
            16,
            &format!(
                "{BASE}<div style='left:0;top:0;width:16px;height:16px;background:#0f0'></div>"
            ),
        );
        let texture = target(&device, 64, 64);
        view.render_to(
            &texture,
            DrawDesc {
                x: 40,
                y: 8,
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        let data = read(&device, &texture);
        assert_eq!(pixel(&data, 64, 48, 16), [0, 255, 0, 255], "{backend:?}");
        assert_eq!(pixel(&data, 64, 39, 16), [0, 0, 0, 0], "{backend:?}");
        assert_eq!(pixel(&data, 64, 56, 16), [0, 0, 0, 0], "{backend:?}");
        assert_eq!(
            pixel(&data, 64, 48, 24),
            [0, 0, 0, 0],
            "{backend:?} clipped to the page"
        );
        clean(&device);
    }
}

#[test]
fn text_is_drawn_and_a_change_repaints() {
    for device in devices() {
        let backend = device.backend();
        let mut view = view(
            &device,
            128,
            48,
            &format!("{BASE}<div id=v style='left:4px;top:4px;color:#fff;font-size:32px'>88</div>"),
        );
        let texture = target(&device, 128, 48);
        let lit = |data: &[u8]| data.chunks(4).filter(|p| p[3] > 128).count();
        view.render_to(
            &texture,
            DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        let first = lit(&read(&device, &texture));
        assert!(first > 150, "{backend:?}: text covers pixels ({first})");

        // The same frame again: nothing staged, the same picture.
        view.render_to(
            &texture,
            DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(
            lit(&read(&device, &texture)),
            first,
            "{backend:?}: redraw without change"
        );

        let node = view.query("#v").unwrap().unwrap();
        view.set_text(node, "1").unwrap();
        assert!(view.update(Duration::from_millis(16)));
        view.render_to(
            &texture,
            DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        let second = lit(&read(&device, &texture));
        assert!(
            second > 20 && second < first,
            "{backend:?}: \"1\" covers less than \"88\" ({second} vs {first})"
        );
        clean(&device);
    }
}

#[test]
fn markers_look_the_same_with_and_without_own_fonts() {
    let html = "<style>html,body,ul{margin:0}ul{padding-left:32px}body{color:#fff;font-size:24px}</style>\
<ul><li>&nbsp;<li style='list-style:circle'>&nbsp;<li style='list-style:square'>&nbsp;</ul>\
<details><summary></summary></details><details open><summary></summary></details>";
    for device in devices() {
        let backend = device.backend();
        let texture = target(&device, 64, 192);
        let mut draw = |own_font: bool| {
            let mut view = view(&device, 64, 192, "");
            if own_font {
                // Not a font: that no family comes from it is fine here.
                view.add_font(Vec::new());
            }
            view.load_html(html);
            assert!(view.update(Duration::ZERO));
            view.render_to(
                &texture,
                DrawDesc {
                    clear: Some([0.0; 4]),
                    ..Default::default()
                },
            )
            .unwrap();
            read(&device, &texture)
        };
        let expected = draw(false);
        let lit = expected.chunks(4).filter(|p| p[3] > 128).count();
        assert!(lit > 100, "{backend:?}: markers cover pixels ({lit})");
        assert!(draw(true) == expected, "{backend:?}: other markers");
        clean(&device);
    }
}

#[test]
fn many_glyphs_grow_the_atlas() {
    for device in devices() {
        let backend = device.backend();
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: 512,
                height: 256,
                atlas_size: 64,
                ..Default::default()
            },
        )
        .unwrap();
        view.load_html(&format!(
            "{BASE}<div style='left:0;top:0;width:512px;color:#fff;font-size:40px'>ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz</div>"
        ));
        assert!(view.update(Duration::ZERO));
        let texture = target(&device, 512, 256);
        view.render_to(
            &texture,
            DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            },
        )
        .unwrap();
        let lit = read(&device, &texture)
            .chunks(4)
            .filter(|p| p[3] > 128)
            .count();
        assert!(
            lit > 3000,
            "{backend:?}: all the text is there after the atlas grew ({lit})"
        );
        clean(&device);
    }
}

/// The linear-output tests draw this: a 16 x 16 box of `rgba(255,128,0,0.5)` on the left half
/// of a 32 x 16 page, over a target cleared to `CLEAR`.
const TRANSLUCENT: &str = "<style>html,body{margin:0}div{position:absolute}</style>\
    <div style='left:0;top:0;width:16px;height:16px;background:rgba(255,128,0,0.5)'></div>";
/// Linear values for sRGB and float targets, raw values for UNORM ones.
const CLEAR: [f32; 4] = [0.0, 0.0, 0.25, 1.0];

/// sRGB encoded to linear, as IEC 61966-2-1 defines it.
fn to_linear(c: f64) -> f64 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear to sRGB encoded.
fn to_srgb(l: f64) -> f64 {
    if l <= 0.0031308 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    }
}

/// What a linear target holds inside the box, from first principles: the CSS colour made
/// linear, times the white scale, composited source over with alpha 0.5 on `CLEAR`, in
/// linear space.
fn first_principles(white: f64) -> [f64; 4] {
    let (a, clear) = (0.5, CLEAR.map(|c| c as f64));
    let colour = [to_linear(1.0), to_linear(128.0 / 255.0), to_linear(0.0)].map(|c| c * white);
    [
        a * colour[0] + (1.0 - a) * clear[0],
        a * colour[1] + (1.0 - a) * clear[1],
        a * colour[2] + (1.0 - a) * clear[2],
        a + (1.0 - a) * clear[3],
    ]
}

/// The same by the page shader's own steps: the instance colour is premultiplied sRGB; the
/// shader divides by alpha, makes it linear, multiplies by the white scale and alpha again;
/// the blend state is `One, OneMinusSrcAlpha` on colour and alpha.
fn shader_formula(white: f64) -> [f64; 4] {
    let a = 0.5;
    let premultiplied = [a * 1.0, a * 128.0 / 255.0, 0.0, a];
    let mut out = [0.0; 4];
    for c in 0..3 {
        let source = to_linear(premultiplied[c] / a) * white * a;
        out[c] = source + CLEAR[c] as f64 * (1.0 - a);
    }
    out[3] = a + CLEAR[3] as f64 * (1.0 - a);
    out
}

fn linear_view(device: &compushady::Device) -> HtmlView {
    view(device, 32, 16, TRANSLUCENT)
}

fn linear_draw(white_scale: f32) -> DrawDesc {
    DrawDesc {
        clear: Some(CLEAR),
        white_scale,
        ..Default::default()
    }
}

#[test]
fn the_linear_expectations_agree() {
    // By hand: 128/255 is 0.21586 linear; the clear's blue is 0.25.
    let by_hand = [[0.5, 0.10793, 0.125, 1.0], [1.0, 0.21586, 0.125, 1.0]];
    for (white, hand) in [(1.0, by_hand[0]), (2.0, by_hand[1])] {
        let (a, b) = (first_principles(white), shader_formula(white));
        for c in 0..4 {
            assert!((a[c] - b[c]).abs() < 1e-9, "white {white}: {a:?} {b:?}");
            assert!((a[c] - hand[c]).abs() < 1e-4, "white {white}: {a:?} {hand:?}");
        }
    }
    // Encoded for an 8-bit sRGB target: 187.5, 92.4, 99.1 and 255 (white 1); 255, 128.0,
    // 99.1 and 255 (white 2); the clear alone is 137.0 blue.
    assert_eq!((to_srgb(0.5) * 255.0).round(), 188.0);
    assert_eq!((to_srgb(first_principles(2.0)[1]) * 255.0).round(), 128.0);
    assert_eq!((to_srgb(0.25) * 255.0).round(), 137.0);
}

#[test]
fn srgb_targets_blend_in_linear_space() {
    for device in devices() {
        let backend = device.backend();
        let mut view = linear_view(&device);
        let Some(texture) = target_format(&device, 32, 16, Format::R8G8B8A8_UNORM_SRGB) else {
            continue;
        };
        for white in [1.0, 2.0] {
            view.render_to(&texture, linear_draw(white)).unwrap();
            let data = read(&device, &texture);
            let expected = first_principles(white as f64)
                .map(|v| (to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8);
            let inside = pixel(&data, 32, 8, 8);
            println!(
                "{backend:?} R8G8B8A8_UNORM_SRGB white {white}: {inside:?}, expected {expected:?}"
            );
            assert!(
                near(inside, expected, 2),
                "{backend:?} white {white}: {inside:?} expected {expected:?}"
            );
            assert!(
                near(pixel(&data, 32, 24, 8), [0, 0, 137, 255], 1),
                "{backend:?} white {white}: the clear outside the box: {:?}",
                pixel(&data, 32, 24, 8)
            );
        }
        clean(&device);
    }
}

#[test]
fn float_targets_take_linear_values_times_the_white_scale() {
    for device in devices() {
        let backend = device.backend();
        let mut view = linear_view(&device);
        let Some(texture) = target_format(&device, 32, 16, Format::R16G16B16A16_FLOAT) else {
            continue;
        };
        let at = |data: &[u8], x: usize, y: usize| {
            let i = (y * 32 + x) * 8;
            [0, 1, 2, 3].map(|c| half([data[i + 2 * c], data[i + 2 * c + 1]]))
        };
        for white in [1.0, 2.0] {
            view.render_to(&texture, linear_draw(white)).unwrap();
            let data = read_bytes(&device, &texture, 8);
            let expected = first_principles(white as f64).map(|v| v as f32);
            let inside = at(&data, 8, 8);
            println!(
                "{backend:?} R16G16B16A16_FLOAT white {white}: {inside:?}, expected {expected:?}"
            );
            // Half floats keep 11 significant bits: 0.05% of the value, plus the blend's rounding.
            assert!(
                inside
                    .iter()
                    .zip(expected)
                    .all(|(v, e)| (v - e).abs() <= 0.002 + e.abs() * 0.002),
                "{backend:?} white {white}: {inside:?} expected {expected:?}"
            );
            assert_eq!(at(&data, 24, 8), CLEAR, "{backend:?} white {white}: outside");
        }
        clean(&device);
    }
}

#[test]
fn bgra_targets_get_their_channel_order() {
    for device in devices() {
        let backend = device.backend();
        let mut view = linear_view(&device);
        let Some(texture) = target_format(&device, 32, 16, Format::B8G8R8A8_UNORM) else {
            continue;
        };
        // A UNORM target blends the encoded values: red 0.5, green 0.251, blue 0.25 x 0.5,
        // alpha 1; in memory blue, green, red, alpha. The white scale is ignored.
        view.render_to(&texture, linear_draw(2.0)).unwrap();
        let data = read(&device, &texture);
        let inside = pixel(&data, 32, 8, 8);
        println!("{backend:?} B8G8R8A8_UNORM: {inside:?}");
        assert!(near(inside, [32, 64, 128, 255], 1), "{backend:?}: {inside:?}");
        assert_eq!(pixel(&data, 32, 24, 8), [64, 0, 0, 255], "{backend:?}: outside");
        clean(&device);
    }
}

#[test]
fn images_stay_in_the_atlas_and_survive_invalidate() {
    for device in devices() {
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: 64,
                height: 64,
                ..Default::default()
            },
        )
        .unwrap();
        view.add_resource(
            "checker.png",
            include_bytes!("fixtures/html/checker.png").to_vec(),
        );
        view.load_html(
            "<body style='margin:0'><img src='checker.png' style='position:absolute;left:8px;top:8px;width:48px;height:48px;image-rendering:pixelated'></body>",
        );
        view.update(Duration::ZERO);
        let mut shots = Vec::new();
        for round in 0..3 {
            if round == 2 {
                view.invalidate();
            }
            let texture = target(&device, 64, 64);
            let desc = DrawDesc {
                clear: Some([0.0; 4]),
                ..Default::default()
            };
            view.render_to(&texture, desc).unwrap();
            shots.push(read(&device, &texture));
        }
        // Image pixel (2, 0) is opaque [255, 64, 32]; it covers page pixels 20..26, 8..14.
        assert!(near(pixel(&shots[0], 64, 22, 10), [255, 64, 32, 255], 1));
        assert_eq!(shots[0], shots[1], "a redraw");
        // Alone this proves little about the re-upload: the atlas texture is not cleared, so the
        // old pixels are still there. `a_lost_list_forgets_its_masks` in view.rs proves that the
        // image is uploaded again.
        assert_eq!(shots[0], shots[2], "painted again");
        clean(&device);
    }
}

/// One repaint, three targets: the second and third draws reuse the groups. White at 0.5 over
/// black is 128 encoded; blended linearly it is 0.5, which sRGB stores as 188; on the float
/// target it is 0.5 x 2. After `invalidate` the groups are drawn again.
#[test]
fn groups_are_kept_between_repaints_on_every_kind_of_target() {
    for device in devices() {
        let mut view = HtmlView::new(
            &device,
            HtmlDesc {
                width: 64,
                height: 32,
                ..Default::default()
            },
        )
        .unwrap();
        view.load_html(
            "<style>body{margin:0}div{position:absolute}</style>\
             <div style='left:0;top:0;width:64px;height:32px;opacity:0.5'>\
             <div style='left:0;top:0;width:40px;height:32px;background:#fff'></div>\
             <div style='left:24px;top:0;width:40px;height:32px;background:#fff'></div></div>",
        );
        view.update(Duration::ZERO);
        let clear = Some([0.0, 0.0, 0.0, 1.0]);
        for (format, expected) in [
            (Format::R8G8B8A8_UNORM, 128u8),
            (Format::R8G8B8A8_UNORM_SRGB, 188),
        ] {
            let Some(texture) = target_format(&device, 64, 32, format) else {
                continue;
            };
            let desc = DrawDesc {
                clear,
                ..Default::default()
            };
            view.render_to(&texture, desc).unwrap();
            let image = read(&device, &texture);
            for x in [10, 32, 54] {
                let p = pixel(&image, 64, x, 16);
                assert!(
                    near(p, [expected, expected, expected, 255], 1),
                    "{:?} {format:?}: {p:?}",
                    device.backend()
                );
            }
        }
        if let Some(texture) = target_format(&device, 64, 32, Format::R16G16B16A16_FLOAT) {
            let desc = DrawDesc {
                clear,
                white_scale: 2.0,
                ..Default::default()
            };
            view.render_to(&texture, desc).unwrap();
            let bytes = read_bytes(&device, &texture, 8);
            for x in [10usize, 32, 54] {
                let at = (16 * 64 + x) * 8;
                let red = half([bytes[at], bytes[at + 1]]);
                assert!((red - 1.0).abs() < 0.01, "{red}");
            }
        }
        view.invalidate();
        let texture = target(&device, 64, 32);
        let desc = DrawDesc {
            clear,
            ..Default::default()
        };
        view.render_to(&texture, desc).unwrap();
        let image = read(&device, &texture);
        let p = pixel(&image, 64, 32, 16);
        assert!(near(p, [128, 128, 128, 255], 1), "{:?} invalidated: {p:?}", device.backend());
        clean(&device);
    }
}
