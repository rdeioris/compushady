use std::time::Duration;

use compushady_html::{Page, PageDesc};

fn width_of_a(page: &mut Page) -> f32 {
    page.update(Duration::ZERO);
    let a = page.query("#a").unwrap().unwrap();
    page.bounds(a).unwrap().unwrap()[2]
}

const LINKED: &str = "<html><head><link rel='stylesheet' href='hud.css'></head>\
<body style='margin:0'><div id='a' style='position:absolute;height:10px'></div></body></html>";

#[test]
fn registered_bytes_are_served() {
    let mut page = Page::new(PageDesc::default());
    page.add_resource("hud.css", b"#a { width: 123px }".to_vec());
    page.load_html(LINKED);
    assert_eq!(width_of_a(&mut page), 123.0);
}

#[test]
fn a_missing_resource_does_not_break_the_page() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(LINKED);
    page.update(Duration::ZERO);
    assert!(page.query("#a").unwrap().is_some());
}

#[test]
fn files_come_from_the_base_directory_only() {
    let root = std::env::temp_dir().join(format!("compushady-html-test-{}", std::process::id()));
    let dir = root.join("ui");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hud.css"), "#a { width: 77px }").unwrap();
    std::fs::write(root.join("secret.css"), "#a { width: 999px }").unwrap();

    let mut page = Page::new(PageDesc::default());
    page.set_base_dir(&dir).unwrap();
    page.load_html(LINKED);
    assert_eq!(width_of_a(&mut page), 77.0);

    page.load_html(&LINKED.replace("hud.css", "../secret.css"));
    assert_ne!(width_of_a(&mut page), 999.0, "files outside the base directory are refused");

    std::fs::remove_dir_all(&root).unwrap();
}

#[test]
fn data_urls_are_served() {
    let mut page = Page::new(PageDesc::default());
    page.load_html(&LINKED.replace("hud.css", "data:text/css,%23a%7Bwidth%3A55px%7D"));
    assert_eq!(width_of_a(&mut page), 55.0);
}

#[test]
fn a_missing_base_directory_is_an_error() {
    let mut page = Page::new(PageDesc::default());
    assert!(page.set_base_dir("Z:/no/such/dir/compushady-html").is_err());
}
