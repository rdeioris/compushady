use std::time::Duration;

use compushady::html::{Error, Page, PageDesc};

const HTML: &str = "<html><body style='margin:0'>\
<div id='a' class='x'>one</div>\
<div id='b' style='position:absolute;left:10px;top:20px;width:100px;height:30px'></div>\
<p class='row'>r1</p><p class='row'>r2</p>\
</body></html>";

fn page(scale: f32) -> Page {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale,
    });
    page.load_html(HTML);
    page.update(Duration::ZERO);
    page
}

#[test]
fn queries_and_reads() {
    let page = page(1.0);
    let a = page.query("#a").unwrap().expect("#a exists");
    assert_eq!(page.text(a).unwrap(), "one");
    assert_eq!(page.attribute(a, "class").unwrap().as_deref(), Some("x"));
    assert_eq!(page.attribute(a, "title").unwrap(), None);
    assert!(page.query("#missing").unwrap().is_none());
    assert_eq!(page.query_all(".row").unwrap().len(), 2);
}

#[test]
fn bad_selector_is_an_error() {
    let page = page(1.0);
    assert!(matches!(page.query("#["), Err(Error::Selector(_))));
}

#[test]
fn bounds_are_in_view_pixels() {
    let b1 = {
        let p = page(1.0);
        p.bounds(p.query("#b").unwrap().unwrap()).unwrap().unwrap()
    };
    assert_eq!(b1, [10.0, 20.0, 100.0, 30.0]);
    let mut p2 = Page::new(PageDesc {
        width: 1600,
        height: 1200,
        scale: 2.0,
    });
    p2.load_html(HTML);
    p2.update(Duration::ZERO);
    let b2 = p2
        .bounds(p2.query("#b").unwrap().unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(b2, [20.0, 40.0, 200.0, 60.0]);
}

#[test]
fn update_reports_changes_once() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(HTML);
    assert!(page.update(Duration::ZERO), "a new document is a change");
    assert!(
        !page.update(Duration::from_millis(16)),
        "nothing changed since"
    );
}

#[test]
fn handles_of_a_replaced_document_are_stale() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.load_html(HTML);
    assert!(matches!(page.text(a), Err(Error::StaleNode)));
}

#[test]
fn set_text_replaces_the_content() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "two").unwrap();
    assert!(page.update(Duration::from_millis(16)));
    assert_eq!(page.text(a).unwrap(), "two");
    assert!(!page.update(Duration::from_millis(32)));
}

#[test]
fn set_text_on_an_element_with_children() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_inner_html(a, "<b>x</b><i>y</i>").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.text(a).unwrap(), "xy");
    assert!(page.query("#a b").unwrap().is_some());
    page.set_text(a, "plain").unwrap();
    page.update(Duration::from_millis(32));
    assert_eq!(page.text(a).unwrap(), "plain");
    assert!(page.query("#a b").unwrap().is_none());
}

#[test]
fn set_style_changes_layout() {
    let mut page = page(1.0);
    let b = page.query("#b").unwrap().unwrap();
    page.set_style(b, "width", "250px").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.bounds(b).unwrap().unwrap()[2], 250.0);
}

#[test]
fn attributes_can_be_set_and_removed() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.set_attribute(a, "class", "warn").unwrap();
    page.update(Duration::from_millis(16));
    assert_eq!(page.attribute(a, "class").unwrap().as_deref(), Some("warn"));
    assert!(page.query(".warn").unwrap().is_some());
    page.remove_attribute(a, "class").unwrap();
    page.update(Duration::from_millis(32));
    assert_eq!(page.attribute(a, "class").unwrap(), None);
}

#[test]
fn mutating_a_stale_handle_fails() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.load_html(HTML);
    assert!(matches!(page.set_text(a, "x"), Err(Error::StaleNode)));
}

#[test]
fn resize_relayouts() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html("<html><body style='margin:0'><div id='half' style='width:50%;height:10px'></div></body></html>");
    page.update(Duration::ZERO);
    let half = page.query("#half").unwrap().unwrap();
    assert_eq!(page.bounds(half).unwrap().unwrap()[2], 400.0);
    page.resize(1000, 600, 1.0);
    assert!(page.update(Duration::from_millis(16)));
    assert_eq!(page.bounds(half).unwrap().unwrap()[2], 500.0);
    assert_eq!(
        page.desc(),
        PageDesc {
            width: 1000,
            height: 600,
            scale: 1.0
        }
    );
    page.resize(1000, 600, 2.0);
    page.update(Duration::from_millis(32));
    assert_eq!(
        page.bounds(half).unwrap().unwrap()[2],
        500.0,
        "half of 1000 view pixels at any scale"
    );
}

/// `page()` with nothing left to report.
fn settled() -> Page {
    let mut page = page(1.0);
    assert!(
        !page.update(Duration::from_millis(1)),
        "nothing changed since the load"
    );
    page
}

#[test]
fn set_text_with_a_different_text_is_a_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "two").unwrap();
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn set_text_replacing_children_is_a_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.set_inner_html(a, "<b>x</b><i>y</i>").unwrap();
    page.update(Duration::from_millis(16));
    page.set_text(a, "plain").unwrap();
    assert!(page.update(Duration::from_millis(32)));
}

#[test]
fn set_text_with_the_same_text_is_no_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "one").unwrap();
    assert!(
        !page.update(Duration::from_millis(16)),
        "the text is what it was"
    );
}

#[test]
fn set_attribute_with_a_different_value_is_a_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.set_attribute(a, "class", "warn").unwrap();
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn set_style_with_a_different_value_is_a_change() {
    let mut page = settled();
    let b = page.query("#b").unwrap().unwrap();
    page.set_style(b, "width", "250px").unwrap();
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn set_inner_html_is_a_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.set_inner_html(a, "<b>bold</b>").unwrap();
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn remove_attribute_is_a_change() {
    let mut page = settled();
    let a = page.query("#a").unwrap().unwrap();
    page.remove_attribute(a, "class").unwrap();
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn a_scale_that_is_not_finite_and_positive_becomes_one() {
    for scale in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let mut page = Page::new(PageDesc {
            width: 800,
            height: 600,
            scale,
        });
        assert_eq!(page.desc().scale, 1.0, "new with {scale}");
        page.load_html(HTML);
        page.update(Duration::ZERO);
        page.resize(800, 600, 2.0);
        page.update(Duration::from_millis(16));
        page.resize(400, 300, scale);
        assert_eq!(page.desc().scale, 1.0, "resize with {scale}");
        page.update(Duration::from_millis(32));
        assert_eq!(
            page.bounds(page.query("#b").unwrap().unwrap())
                .unwrap()
                .unwrap(),
            [10.0, 20.0, 100.0, 30.0]
        );
    }
}

#[test]
fn time_never_goes_backwards() {
    let mut page = page(1.0);
    page.update(Duration::from_secs(1));
    assert!(
        !page.update(Duration::ZERO),
        "an earlier time is the same frame time"
    );
}

#[test]
fn node_handles_can_be_hashed() {
    let page = page(1.0);
    let rows: std::collections::HashSet<_> = page.query_all(".row").unwrap().into_iter().collect();
    assert_eq!(rows.len(), 2);
}

fn width_of(page: &Page, selector: &str) -> f32 {
    page.bounds(page.query(selector).unwrap().unwrap())
        .unwrap()
        .unwrap()[2]
}

#[test]
fn the_frame_a_keyframe_animation_ends_on_is_a_change() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html(
        "<html><head><style>@keyframes grow { from { width: 10px } to { width: 100px } }\
#a { position: absolute; height: 10px; width: 50px; animation: grow 1s linear }</style></head>\
<body><div id='a'></div></body></html>",
    );
    page.update(Duration::ZERO);
    assert!(page.update(Duration::from_millis(990)));
    assert!(
        width_of(&page, "#a") > 90.0,
        "animating, got {}",
        width_of(&page, "#a")
    );
    assert!(
        page.update(Duration::from_millis(2000)),
        "the animation ended: back to the base width"
    );
    assert_eq!(width_of(&page, "#a"), 50.0);
    assert!(
        !page.update(Duration::from_millis(2016)),
        "nothing changed since"
    );
}

#[test]
fn the_frame_a_transition_ends_on_is_a_change() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html(
        "<html><body><div id='b' style='position:absolute;height:10px;width:10px;transition:width 1s linear'></div></body></html>",
    );
    page.update(Duration::ZERO);
    let b = page.query("#b").unwrap().unwrap();
    page.set_style(b, "width", "100px").unwrap();
    assert!(page.update(Duration::from_millis(16)));
    assert!(page.update(Duration::from_millis(1000)));
    assert!(
        width_of(&page, "#b") < 100.0,
        "transitioning, got {}",
        width_of(&page, "#b")
    );
    assert!(
        page.update(Duration::from_millis(2000)),
        "the transition ended at the final width"
    );
    assert_eq!(width_of(&page, "#b"), 100.0);
    assert!(
        !page.update(Duration::from_millis(2016)),
        "nothing changed since"
    );
}

#[test]
fn revision_counts_the_updates_that_changed_something() {
    let mut page = Page::new(PageDesc {
        width: 200,
        height: 100,
        scale: 1.0,
    });
    assert_eq!(page.revision(), 0);
    page.load_html("<p id=a>one</p>");
    assert!(page.update(Duration::ZERO));
    assert_eq!(page.revision(), 1);
    assert!(!page.update(Duration::from_millis(16)));
    assert_eq!(page.revision(), 1);
    let a = page.query("#a").unwrap().unwrap();
    page.set_text(a, "two").unwrap();
    assert!(page.update(Duration::from_millis(32)));
    assert_eq!(page.revision(), 2);
}
