use std::time::Duration;

use compushady::html::{Page, PageDesc};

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

/// A directory under the system temp directory, removed when dropped (also when a test fails).
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The width of `#a` when no stylesheet applies: an empty absolutely positioned box.
const UNSTYLED: f32 = 0.0;

#[test]
fn files_come_from_the_base_directory_only() {
    let root =
        TempDir(std::env::temp_dir().join(format!("compushady-html-test-{}", std::process::id())));
    let dir = root.0.join("ui");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("hud.css"), "#a { width: 77px }").unwrap();
    std::fs::write(dir.join("imports-hud.css"), "@import 'hud.css';").unwrap();
    std::fs::write(dir.join("imports-secret.css"), "@import '../secret.css';").unwrap();
    std::fs::write(root.0.join("secret.css"), "#a { width: 999px }").unwrap();

    let mut page = Page::new(PageDesc::default());
    page.set_base_dir(&dir).unwrap();
    page.load_html(LINKED);
    assert_eq!(width_of_a(&mut page), 77.0);
    page.load_html(&LINKED.replace("hud.css", "imports-hud.css"));
    assert_eq!(
        width_of_a(&mut page),
        77.0,
        "an import inside the base directory is served"
    );

    page.load_html("<html><body style='margin:0'><div id='a' style='position:absolute;height:10px'></div></body></html>");
    assert_eq!(width_of_a(&mut page), UNSTYLED);

    let secret = url::Url::from_file_path(root.0.join("secret.css")).unwrap();
    for href in [
        "../secret.css",
        "%2e%2e/secret.css",
        "..%2Fsecret.css",
        secret.as_str(),
        "imports-secret.css",
    ] {
        page.load_html(&LINKED.replace("hud.css", href));
        assert_eq!(
            width_of_a(&mut page),
            UNSTYLED,
            "{href}: files outside the base directory are refused"
        );
    }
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
