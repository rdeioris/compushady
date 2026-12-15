use std::time::Duration;

use compushady_html::{Error, Page, PageDesc};

const HTML: &str = "<html><body style='margin:0'>\
<div id='a' class='x'>one</div>\
<div id='b' style='position:absolute;left:10px;top:20px;width:100px;height:30px'></div>\
<p class='row'>r1</p><p class='row'>r2</p>\
</body></html>";

fn page(scale: f32) -> Page {
    let mut page = Page::new(PageDesc { width: 800, height: 600, scale });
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
    let b1 = { let p = page(1.0); p.bounds(p.query("#b").unwrap().unwrap()).unwrap().unwrap() };
    assert_eq!(b1, [10.0, 20.0, 100.0, 30.0]);
    let mut p2 = Page::new(PageDesc { width: 1600, height: 1200, scale: 2.0 });
    p2.load_html(HTML);
    p2.update(Duration::ZERO);
    let b2 = p2.bounds(p2.query("#b").unwrap().unwrap()).unwrap().unwrap();
    assert_eq!(b2, [20.0, 40.0, 200.0, 60.0]);
}

#[test]
fn update_reports_changes_once() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(HTML);
    assert!(page.update(Duration::ZERO), "a new document is a change");
    assert!(!page.update(Duration::from_millis(16)), "nothing changed since");
}

#[test]
fn handles_of_a_replaced_document_are_stale() {
    let mut page = page(1.0);
    let a = page.query("#a").unwrap().unwrap();
    page.load_html(HTML);
    assert!(matches!(page.text(a), Err(Error::StaleNode)));
}
