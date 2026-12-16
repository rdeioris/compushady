use std::time::Duration;

use compushady::html::{Code, HtmlEvent, Key, Modifiers, NamedKey, Page, PageDesc, PointerButton};

const HTML: &str = "<html><body style='margin:0'>\
<button id='go' style='position:absolute;left:10px;top:10px;width:100px;height:40px'><span>Go</span></button>\
<a id='link' href='https://example.com/x' style='position:absolute;left:10px;top:100px;width:100px;height:20px;display:block'>link</a>\
<input type='checkbox' id='chk' style='position:absolute;left:10px;top:200px;width:20px;height:20px;margin:0'>\
</body></html>";

fn page(scale: f32) -> Page {
    let mut page = Page::new(PageDesc {
        width: (800.0 * scale) as u32,
        height: (600.0 * scale) as u32,
        scale,
    });
    page.load_html(HTML);
    page.update(Duration::ZERO);
    page.poll_events();
    page
}

fn click(page: &mut Page, x: f32, y: f32) -> Vec<HtmlEvent> {
    page.pointer_move(x, y);
    page.pointer_down(x, y, PointerButton::Main);
    page.pointer_up(x, y, PointerButton::Main);
    page.poll_events()
}

fn clicked_ids(events: &[HtmlEvent]) -> Vec<Option<&str>> {
    events
        .iter()
        .filter_map(|e| match e {
            HtmlEvent::Click { id, .. } => Some(id.as_deref()),
            _ => None,
        })
        .collect()
}

#[test]
fn clicking_a_button_reports_its_id() {
    let mut page = page(1.0);
    let events = click(&mut page, 30.0, 30.0);
    assert_eq!(
        clicked_ids(&events),
        [Some("go")],
        "the span inside the button resolves to the button's id"
    );
}

#[test]
fn clicking_nothing_reports_no_id() {
    let mut page = page(1.0);
    let events = click(&mut page, 500.0, 500.0);
    assert_eq!(clicked_ids(&events), [None]);
}

#[test]
fn coordinates_are_view_pixels() {
    let mut page = page(2.0);
    assert_eq!(clicked_ids(&click(&mut page, 60.0, 60.0)), [Some("go")]);
    assert_eq!(
        clicked_ids(&click(&mut page, 300.0, 60.0)),
        [None],
        "x=300 is 150 CSS px: right of the button"
    );
}

#[test]
fn a_link_reports_navigation_and_loads_nothing() {
    let mut page = page(1.0);
    let events = click(&mut page, 20.0, 105.0);
    assert!(
        events.contains(&HtmlEvent::Navigate {
            url: "https://example.com/x".into(),
            method: "GET".into()
        }),
        "{events:?}"
    );
    assert!(
        page.query("#go").unwrap().is_some(),
        "the document is still there"
    );
}

#[test]
fn a_checkbox_reports_its_new_value() {
    let mut page = page(1.0);
    let events = click(&mut page, 15.0, 205.0);
    let values: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id, value, .. } => Some((id.as_deref(), value.as_str())),
            _ => None,
        })
        .collect();
    assert_eq!(values, [(Some("chk"), "true")]);
}

#[test]
fn events_are_drained_by_poll() {
    let mut page = page(1.0);
    click(&mut page, 30.0, 30.0);
    assert!(page.poll_events().is_empty());
}

#[test]
fn input_marks_the_page_changed() {
    let mut page = page(1.0);
    assert!(!page.update(Duration::from_millis(16)));
    page.pointer_move(30.0, 30.0);
    assert!(page.update(Duration::from_millis(32)));
}

#[test]
fn typing_into_a_focused_field_reports_its_value() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html("<html><body style='margin:0'><input id='name' type='text' style='position:absolute;left:10px;top:10px;width:200px;height:30px'></body></html>");
    page.update(Duration::ZERO);
    click(&mut page, 50.0, 25.0);
    page.text_input("a");
    page.text_input("b");
    let values: Vec<_> = page
        .poll_events()
        .into_iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id, value, .. } => Some((id, value)),
            _ => None,
        })
        .collect();
    assert_eq!(
        values,
        [
            (Some("name".to_string()), "a".to_string()),
            (Some("name".to_string()), "ab".to_string())
        ]
    );
}

#[test]
fn the_wheel_scrolls_what_is_under_the_pointer() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html("<html><body style='margin:0'><div style='position:absolute;left:0;top:0;width:200px;height:100px;overflow:auto'>\
<div id='inner' style='height:1000px'></div></div></body></html>");
    page.update(Duration::ZERO);
    let inner = page.query("#inner").unwrap().unwrap();
    let before = page.bounds(inner).unwrap().unwrap()[1];
    page.pointer_move(50.0, 50.0);
    page.wheel(50.0, 50.0, 0.0, -120.0);
    page.update(Duration::from_millis(16));
    let scrolled = page.bounds(inner).unwrap().unwrap()[1];
    page.wheel(50.0, 50.0, 0.0, 120.0);
    page.update(Duration::from_millis(32));
    let back = page.bounds(inner).unwrap().unwrap()[1];
    assert_ne!(
        before, scrolled,
        "a negative wheel delta scrolls the content"
    );
    assert_eq!(before, back, "the opposite delta scrolls it back");
}

#[test]
fn the_wheel_moves_the_pointer_to_its_own_position() {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html("<html><body style='margin:0'><div style='position:absolute;left:0;top:0;width:200px;height:100px;overflow:auto'>\
<div id='inner' style='height:1000px'></div></div></body></html>");
    page.update(Duration::ZERO);
    let inner = page.query("#inner").unwrap().unwrap();
    let before = page.bounds(inner).unwrap().unwrap()[1];
    page.pointer_move(500.0, 500.0);
    page.wheel(50.0, 50.0, 0.0, -120.0);
    page.update(Duration::from_millis(16));
    let after = page.bounds(inner).unwrap().unwrap()[1];
    assert_ne!(
        before, after,
        "the wheel scrolls what is at its own position, not what was hovered"
    );
}

const STATES: &str = "<html><head><style>\
#hover:hover { background: red } #press:active { background: blue } input:focus { outline: 2px solid green }\
</style></head><body style='margin:0'>\
<div id='hover' style='position:absolute;left:0;top:0;width:100px;height:50px'></div>\
<button id='press' style='position:absolute;left:0;top:100px;width:100px;height:50px'></button>\
<input id='field' type='text' style='position:absolute;left:0;top:200px;width:200px;height:30px'>\
<div style='position:absolute;left:0;top:300px;width:200px;height:100px;overflow:auto'><div style='height:1000px'></div></div>\
</body></html>";

/// A page with the pointer at `(x, y)` and nothing left to report.
fn settled_at(x: f32, y: f32) -> Page {
    let mut page = Page::new(PageDesc {
        width: 800,
        height: 600,
        scale: 1.0,
    });
    page.load_html(STATES);
    page.update(Duration::ZERO);
    page.pointer_move(x, y);
    page.update(Duration::from_millis(1));
    page.update(Duration::from_millis(2));
    assert!(
        !page.update(Duration::from_millis(3)),
        "nothing changed since"
    );
    page
}

#[test]
fn hovering_a_hover_styled_element_is_a_change() {
    let mut page = settled_at(500.0, 500.0);
    page.pointer_move(50.0, 25.0);
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn a_pointer_move_that_changes_no_hover_is_no_change() {
    let mut page = settled_at(50.0, 25.0);
    page.pointer_move(60.0, 30.0);
    assert!(
        !page.update(Duration::from_millis(16)),
        "still over the same element"
    );
}

#[test]
fn pressing_an_active_styled_button_is_a_change() {
    let mut page = settled_at(50.0, 125.0);
    page.pointer_down(50.0, 125.0, PointerButton::Main);
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn pressing_an_active_styled_button_again_is_a_change() {
    let mut page = settled_at(50.0, 125.0);
    page.pointer_down(50.0, 125.0, PointerButton::Main);
    page.pointer_up(50.0, 125.0, PointerButton::Main);
    page.update(Duration::from_millis(16));
    page.update(Duration::from_millis(17));
    page.poll_events();
    assert!(
        !page.update(Duration::from_millis(18)),
        "the button has the focus already"
    );
    page.pointer_down(50.0, 125.0, PointerButton::Main);
    assert!(page.update(Duration::from_millis(32)));
}

#[test]
fn releasing_an_active_styled_button_is_a_change() {
    let mut page = settled_at(50.0, 125.0);
    page.pointer_down(50.0, 125.0, PointerButton::Main);
    page.update(Duration::from_millis(16));
    page.update(Duration::from_millis(17));
    page.poll_events();
    assert!(!page.update(Duration::from_millis(18)));
    page.pointer_up(50.0, 125.0, PointerButton::Main);
    assert!(page.update(Duration::from_millis(32)));
}

#[test]
fn focusing_a_field_by_click_is_a_change() {
    let mut page = settled_at(50.0, 215.0);
    page.pointer_down(50.0, 215.0, PointerButton::Main);
    page.pointer_up(50.0, 215.0, PointerButton::Main);
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn typing_into_a_focused_field_is_a_change() {
    let mut page = settled_at(50.0, 215.0);
    page.pointer_down(50.0, 215.0, PointerButton::Main);
    page.pointer_up(50.0, 215.0, PointerButton::Main);
    page.update(Duration::from_millis(16));
    page.update(Duration::from_millis(17));
    assert!(!page.update(Duration::from_millis(18)));
    page.text_input("a");
    assert!(page.update(Duration::from_millis(32)));
}

#[test]
fn wheel_scrolling_is_a_change() {
    let mut page = settled_at(50.0, 350.0);
    page.wheel(50.0, 350.0, 0.0, -120.0);
    assert!(page.update(Duration::from_millis(16)));
}

#[test]
fn loading_a_document_drops_the_events_of_the_old_one() {
    let mut page = page(1.0);
    page.pointer_move(30.0, 30.0);
    page.pointer_down(30.0, 30.0, PointerButton::Main);
    page.pointer_up(30.0, 30.0, PointerButton::Main);
    page.load_html(HTML);
    page.update(Duration::ZERO);
    let events = page.poll_events();
    assert!(clicked_ids(&events).is_empty(), "{events:?}");
}

#[test]
fn loading_a_document_keeps_a_cursor_change_not_polled_yet() {
    let mut page = page(1.0);
    page.pointer_move(20.0, 105.0);
    page.load_html(HTML);
    let events = page.poll_events();
    assert_eq!(
        events,
        [HtmlEvent::Cursor(Some(
            compushady::html::CursorIcon::Pointer
        ))],
        "over the link"
    );
}

#[test]
fn tab_moves_the_focus_and_backspace_edits() {
    let mut page = Page::new(PageDesc::default());
    page.load_html("<input id=a value='one'><input id=b value='two'>");
    page.update(Duration::ZERO);
    let press = |page: &mut Page, key: NamedKey, code: Code| {
        page.key(Key::Named(key), code, true, Modifiers::empty());
        page.key(Key::Named(key), code, false, Modifiers::empty());
    };
    press(&mut page, NamedKey::Tab, Code::Tab);
    page.text_input("x");
    let ids: Vec<_> = page
        .poll_events()
        .into_iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id, .. } => id,
            _ => None,
        })
        .collect();
    assert_eq!(ids, ["a"]);
    press(&mut page, NamedKey::Tab, Code::Tab);
    press(&mut page, NamedKey::Backspace, Code::Backspace);
    // Focus does not move the caret: it is still at the start of "two", where Backspace
    // deletes nothing (an Input event comes all the same).
    let values: Vec<_> = page
        .poll_events()
        .into_iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id: Some(id), value, .. } if id == "b" => Some(value),
            _ => None,
        })
        .collect();
    assert_eq!(values, ["two"]);
}

#[test]
fn backspace_deletes_the_character_typed_before_it() {
    let mut page = Page::new(PageDesc::default());
    page.load_html("<input id=a value='one'>");
    page.update(Duration::ZERO);
    page.key(Key::Named(NamedKey::Tab), Code::Tab, true, Modifiers::empty());
    page.key(Key::Named(NamedKey::Tab), Code::Tab, false, Modifiers::empty());
    // The caret is at the start of "one": "x" goes before it, Backspace takes it away.
    page.text_input("x");
    page.key(Key::Named(NamedKey::Backspace), Code::Backspace, true, Modifiers::empty());
    page.key(Key::Named(NamedKey::Backspace), Code::Backspace, false, Modifiers::empty());
    let values: Vec<_> = page
        .poll_events()
        .into_iter()
        .filter_map(|e| match e {
            HtmlEvent::Input { id: Some(id), value, .. } if id == "a" => Some(value),
            _ => None,
        })
        .collect();
    assert_eq!(values, ["xone", "one"]);
}
