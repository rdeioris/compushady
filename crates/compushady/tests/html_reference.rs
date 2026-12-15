#![cfg(feature = "html-reference")]

use std::time::Duration;

use compushady::html::{Page, PageDesc};

fn pixel(buffer: &[u8], width: u32, x: u32, y: u32) -> [u8; 4] {
    let i = ((y * width + x) * 4) as usize;
    [buffer[i], buffer[i + 1], buffer[i + 2], buffer[i + 3]]
}

fn near(a: [u8; 4], b: [u8; 4]) -> bool {
    a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 2)
}

#[test]
fn solid_and_translucent_boxes() {
    let mut page = Page::new(PageDesc {
        width: 400,
        height: 300,
        scale: 1.0,
    });
    page.load_html("<html><body style='margin:0;background:transparent'>\
<div style='position:absolute;left:10px;top:10px;width:100px;height:50px;background:#ff0000'></div>\
<div style='position:absolute;left:200px;top:10px;width:100px;height:50px;background:rgba(0,0,255,0.5)'></div>\
</body></html>");
    page.update(Duration::ZERO);
    let buffer = page.render_reference();
    assert_eq!(buffer.len(), 400 * 300 * 4);
    assert_eq!(pixel(&buffer, 400, 60, 35), [255, 0, 0, 255]);
    assert!(
        near(pixel(&buffer, 400, 250, 35), [0, 0, 128, 128]),
        "premultiplied half blue, got {:?}",
        pixel(&buffer, 400, 250, 35)
    );
    assert_eq!(
        pixel(&buffer, 400, 350, 250),
        [0, 0, 0, 0],
        "the page background is transparent"
    );
}

#[test]
fn scale_draws_more_pixels() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 2.0,
    });
    page.load_html("<html><body style='margin:0;background:transparent'><div style='position:absolute;left:10px;top:10px;width:100px;height:50px;background:#00ff00'></div></body></html>");
    page.update(Duration::ZERO);
    let buffer = page.render_reference();
    assert_eq!(
        pixel(&buffer, 800, 210, 110),
        [0, 255, 0, 255],
        "CSS (105,55) is inside the box"
    );
    assert_eq!(
        pixel(&buffer, 800, 230, 110),
        [0, 0, 0, 0],
        "CSS (115,55) is outside it"
    );
}

#[test]
fn the_hud_renders() {
    let mut page = Page::new(PageDesc {
        width: 1920,
        height: 1080,
        scale: 1.0,
    });
    page.load_html(include_str!("fixtures/html/hud.html"));
    page.update(Duration::ZERO);
    let rows = page.query("#rows").unwrap().unwrap();
    let html: String = (0..24)
        .map(|i| {
            format!("<div class='row'><span>SENSOR {i:02}</span><span id='t{i}'>0.000</span></div>")
        })
        .collect();
    page.set_inner_html(rows, &html).unwrap();
    let speed = page.query("#speed").unwrap().unwrap();
    page.set_text(speed, "312").unwrap();
    assert!(page.update(Duration::from_millis(16)));
    let buffer = page.render_reference();
    let covered = buffer.chunks_exact(4).filter(|p| p[3] != 0).count() as f64 / (1920.0 * 1080.0);
    assert!(
        (0.15..0.35).contains(&covered),
        "panels cover about a quarter of the view, got {covered:.2}"
    );
    assert_eq!(
        pixel(&buffer, 1920, 960, 300),
        [0, 0, 0, 0],
        "the middle of the view is clear"
    );
}

const RED_SVG: &[u8] = b"<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'><rect width='10' height='10' fill='#ff0000'/></svg>";

/// A CSS background image is fetched while the first `update` resolves styles. It must be
/// drawn as of that same `update`, and the next one has nothing new to report.
fn background_image_lands_in_the_first_update(page: &mut Page, url: &str) {
    page.load_html(&format!("<html><body style='margin:0;background:transparent'>\
<div style='position:absolute;left:0;top:0;width:50px;height:50px;background-image:url(\"{url}\")'></div></body></html>"));
    assert!(page.update(Duration::ZERO));
    let buffer = page.render_reference();
    assert_eq!(
        pixel(&buffer, 100, 5, 5),
        [255, 0, 0, 255],
        "the image is drawn after the first update"
    );
    assert!(
        !page.update(Duration::from_millis(16)),
        "nothing changed since"
    );
    assert!(!page.update(Duration::from_millis(32)));
}

#[test]
fn a_registered_background_image_is_drawn_by_the_first_update() {
    let mut page = Page::new(PageDesc {
        width: 100,
        height: 100,
        scale: 1.0,
    });
    page.add_resource("red.svg", RED_SVG.to_vec());
    background_image_lands_in_the_first_update(&mut page, "red.svg");
}

#[test]
fn a_data_url_background_image_is_drawn_by_the_first_update() {
    let mut page = Page::new(PageDesc {
        width: 100,
        height: 100,
        scale: 1.0,
    });
    let svg = std::str::from_utf8(RED_SVG)
        .unwrap()
        .replace('#', "%23")
        .replace('<', "%3C")
        .replace('>', "%3E")
        .replace('\'', "%27")
        .replace(' ', "%20");
    background_image_lands_in_the_first_update(&mut page, &format!("data:image/svg+xml,{svg}"));
}
