mod html_common;

use std::time::Duration;

use compushady::{ColorTarget, Load, RenderPassDesc};
use compushady::html::{DrawDesc, HtmlDesc, HtmlView};
use html_common::{clean, devices, near, pixel, read, target};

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
