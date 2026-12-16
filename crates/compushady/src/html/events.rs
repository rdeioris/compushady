//! Input goes in as pointer, wheel and key calls; what the page did with it comes out of
//! `Page::poll_events`. Blitz does the hit testing, hover, focus and default actions.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use blitz_dom::{Document, EventDriver, EventHandler, LocalName, NodeId};
use blitz_traits::events::{
    BlitzKeyEvent, BlitzPointerEvent, BlitzPointerId, BlitzWheelDelta, BlitzWheelEvent, DomEvent,
    DomEventData, EventState, KeyState, MouseEventButton, MouseEventButtons, PointerCoords,
    UiEvent, UiEventData,
};
use blitz_traits::navigation::{NavigationOptions, NavigationProvider};
use blitz_traits::shell::ShellProvider;
use cursor_icon::CursorIcon;
use keyboard_types::{Code, Key, Location, Modifiers, NamedKey};

use crate::html::{NodeHandle, Page};

/// Something the page did in response to input.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum HtmlEvent {
    /// A click. `id` is the `id` attribute of the clicked element or of its nearest ancestor
    /// that has one.
    Click {
        node: NodeHandle,
        id: Option<String>,
    },
    /// A form control changed: the text of a text field, `"true"`/`"false"` for a checkbox.
    Input {
        node: NodeHandle,
        id: Option<String>,
        value: String,
    },
    /// A link was clicked or a form submitted. The page loads nothing: the host decides.
    Navigate { url: String, method: String },
    /// The pointer should look like this now (`None`: hidden).
    Cursor(Option<CursorIcon>),
}

/// The events not polled yet. Also what Blitz calls for navigation, cursor changes and
/// redraw requests.
pub(crate) struct EventQueue {
    events: Mutex<Vec<HtmlEvent>>,
    cursor: Mutex<Option<CursorIcon>>,
    /// Blitz asked for a redraw: something it did changed what the page looks like.
    redraw: AtomicBool,
}

impl EventQueue {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self {
            events: Mutex::new(Vec::new()),
            cursor: Mutex::new(Some(CursorIcon::Default)),
            redraw: AtomicBool::new(false),
        })
    }

    fn push(&self, event: HtmlEvent) {
        self.events.lock().unwrap().push(event);
    }

    fn drain(&self) -> Vec<HtmlEvent> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }

    /// Drop the events of a replaced document. Cursor changes stay: the cursor memo says the
    /// host was told, and the pointer still looks that way until the new document says otherwise.
    pub(crate) fn clear_document_events(&self) {
        self.events
            .lock()
            .unwrap()
            .retain(|e| matches!(e, HtmlEvent::Cursor(_)));
    }

    /// Whether a redraw was requested since the last `take_redraw`.
    pub(crate) fn redraw_requested(&self) -> bool {
        self.redraw.load(Ordering::Acquire)
    }

    /// Whether a redraw was requested, clearing the request.
    pub(crate) fn take_redraw(&self) -> bool {
        self.redraw.swap(false, Ordering::AcqRel)
    }
}

impl NavigationProvider for EventQueue {
    fn navigate_to(&self, options: NavigationOptions) {
        self.push(HtmlEvent::Navigate {
            url: options.url.to_string(),
            method: options.method.to_string(),
        });
    }
}

impl ShellProvider for EventQueue {
    fn request_redraw(&self) {
        self.redraw.store(true, Ordering::Release);
    }

    fn set_cursor(&self, icon: Option<CursorIcon>) {
        let mut last = self.cursor.lock().unwrap();
        if *last != icon {
            *last = icon;
            self.push(HtmlEvent::Cursor(icon));
        }
    }
}

/// Sees every DOM event Blitz dispatches, before its default action.
struct Collector<'a> {
    queue: &'a EventQueue,
    generation: u32,
}

impl EventHandler for Collector<'_> {
    fn handle_event(
        &mut self,
        chain: &[NodeId],
        event: &mut DomEvent,
        doc: &mut dyn Document,
        _state: &mut EventState,
    ) {
        let node = NodeHandle {
            id: event.target,
            generation: self.generation,
        };
        let id = || {
            let doc = doc.inner();
            // The chain is the target followed by its ancestors.
            chain.iter().find_map(|n| {
                doc.get_node(*n)?
                    .attr(LocalName::from("id"))
                    .map(str::to_string)
            })
        };
        match &event.data {
            DomEventData::Click(_) => self.queue.push(HtmlEvent::Click { node, id: id() }),
            DomEventData::Input(input) => self.queue.push(HtmlEvent::Input {
                node,
                id: id(),
                value: input.value.clone(),
            }),
            _ => {}
        }
    }
}

fn button_flag(button: MouseEventButton) -> MouseEventButtons {
    match button {
        MouseEventButton::Main => MouseEventButtons::Primary,
        MouseEventButton::Auxiliary => MouseEventButtons::Auxiliary,
        MouseEventButton::Secondary => MouseEventButtons::Secondary,
        MouseEventButton::Fourth => MouseEventButtons::Fourth,
        MouseEventButton::Fifth => MouseEventButtons::Fifth,
    }
}

impl Page {
    /// View pixels to the CSS pixels Blitz works in.
    pub(crate) fn coords(&self, x: f32, y: f32) -> PointerCoords {
        let (x, y) = (x / self.desc.scale, y / self.desc.scale);
        PointerCoords {
            page_x: x,
            page_y: y,
            screen_x: x,
            screen_y: y,
            client_x: x,
            client_y: y,
        }
    }

    fn pointer(&self, x: f32, y: f32, button: MouseEventButton) -> BlitzPointerEvent {
        BlitzPointerEvent {
            id: BlitzPointerId::MOUSE,
            is_primary: true,
            coords: self.coords(x, y),
            button,
            buttons: self.buttons,
            mods: Default::default(),
            details: Default::default(),
            element: Default::default(),
            active_pointers: Default::default(),
        }
    }

    /// Run one input event through Blitz, and then the events it queued for itself (a click
    /// is queued by the pointer release). Blitz asks for a redraw when hover, focus, scrolling
    /// or a text field change what the page looks like; `update` reports that.
    pub(crate) fn dispatch(&mut self, data: UiEventData) {
        let handler = Collector {
            queue: &self.queue,
            generation: self.generation,
        };
        let mut driver = EventDriver::new(&mut self.doc, handler);
        driver.handle_ui_event(UiEvent::new(data, self.now));
        driver.flush_pending_events();
    }

    /// Dispatch the events the document queued for itself.
    pub(crate) fn flush_events(&mut self) {
        let handler = Collector {
            queue: &self.queue,
            generation: self.generation,
        };
        EventDriver::new(&mut self.doc, handler).flush_pending_events();
    }

    pub fn pointer_move(&mut self, x: f32, y: f32) {
        let event = self.pointer(x, y, MouseEventButton::Main);
        self.dispatch(UiEventData::PointerMove(event));
    }

    pub fn pointer_down(&mut self, x: f32, y: f32, button: MouseEventButton) {
        self.buttons |= button_flag(button);
        let event = self.pointer(x, y, button);
        self.dispatch(UiEventData::PointerDown(event));
        // Blitz sets `:active` without asking for a redraw.
        self.dirty = true;
    }

    pub fn pointer_up(&mut self, x: f32, y: f32, button: MouseEventButton) {
        self.buttons &= !button_flag(button);
        let event = self.pointer(x, y, button);
        self.dispatch(UiEventData::PointerUp(event));
        // Blitz clears `:active` without asking for a redraw.
        self.dirty = true;
    }

    /// What happened since the last call, oldest first.
    pub fn poll_events(&mut self) -> Vec<HtmlEvent> {
        self.queue.drain()
    }
}

impl Page {
    /// A wheel or trackpad scroll at a position, by `dx`, `dy` view pixels.
    ///
    /// The pointer is moved to `(x, y)` first (the buttons held stay as they are), because
    /// Blitz scrolls what is hovered: the wheel acts on what is at that position.
    ///
    /// The sign is the wheel convention of winit, SDL and GLFW, the opposite of the web's
    /// `deltaY`: a positive `dy` scrolls toward the top of the page, a negative `dy` scrolls
    /// down. Likewise a positive `dx` scrolls toward the left edge, a negative one to the right.
    pub fn wheel(&mut self, x: f32, y: f32, dx: f32, dy: f32) {
        self.pointer_move(x, y);
        let s = self.desc.scale as f64;
        let event = BlitzWheelEvent {
            delta: BlitzWheelDelta::Pixels(dx as f64 / s, dy as f64 / s),
            phase: Default::default(),
            source: Default::default(),
            coords: self.coords(x, y),
            buttons: self.buttons,
            mods: Default::default(),
            element: Default::default(),
        };
        self.dispatch(UiEventData::Wheel(event));
    }

    fn key_event(
        key: Key,
        code: Code,
        pressed: bool,
        modifiers: Modifiers,
        text: Option<&str>,
    ) -> BlitzKeyEvent {
        BlitzKeyEvent {
            key,
            code,
            modifiers,
            location: Location::Standard,
            is_auto_repeating: false,
            is_composing: false,
            state: if pressed {
                KeyState::Pressed
            } else {
                KeyState::Released
            },
            text: text.map(Into::into),
        }
    }

    /// A key press or release, for the focused element (Tab, Enter, arrows, shortcuts).
    /// Printable characters go through [`Page::text_input`].
    pub fn key(&mut self, key: Key, code: Code, pressed: bool, modifiers: Modifiers) {
        let backspace = pressed && key == Key::Named(NamedKey::Backspace);
        let event = Self::key_event(key, code, pressed, modifiers, None);
        self.dispatch(if pressed {
            UiEventData::KeyDown(event)
        } else {
            UiEventData::KeyUp(event)
        });
        // Blitz leaves Backspace to the command macOS sends with it.
        if cfg!(target_os = "macos") && backspace {
            if let Some(command) = backspace_command(modifiers) {
                self.dispatch(UiEventData::AppleStandardKeybinding(command.into()));
            }
        }
        // Not shown to ask for a redraw for everything a key can do, so always a change.
        self.dirty = true;
    }

    /// Typed text, for the focused element.
    pub fn text_input(&mut self, text: &str) {
        let key = Key::Character(text.into());
        let down = Self::key_event(
            key.clone(),
            Code::Unidentified,
            true,
            Modifiers::empty(),
            Some(text),
        );
        self.dispatch(UiEventData::KeyDown(down));
        let up = Self::key_event(key, Code::Unidentified, false, Modifiers::empty(), None);
        self.dispatch(UiEventData::KeyUp(up));
    }
}

/// The command macOS sends with a pressed Backspace (Shift changes nothing); `None` for other
/// modifiers.
fn backspace_command(modifiers: Modifiers) -> Option<&'static str> {
    let modifiers = modifiers - Modifiers::SHIFT;
    if modifiers.is_empty() {
        Some("deleteBackward:")
    } else if modifiers == Modifiers::ALT {
        Some("deleteWordBackward:")
    } else if modifiers == Modifiers::META {
        Some("deleteToBeginningOfLine:")
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backspace_takes_the_command_of_macos() {
        assert_eq!(backspace_command(Modifiers::empty()), Some("deleteBackward:"));
        assert_eq!(backspace_command(Modifiers::SHIFT), Some("deleteBackward:"));
        assert_eq!(backspace_command(Modifiers::ALT), Some("deleteWordBackward:"));
        assert_eq!(backspace_command(Modifiers::ALT | Modifiers::SHIFT), Some("deleteWordBackward:"));
        assert_eq!(backspace_command(Modifiers::META), Some("deleteToBeginningOfLine:"));
        assert_eq!(backspace_command(Modifiers::CONTROL), None);
        assert_eq!(backspace_command(Modifiers::ALT | Modifiers::META), None);
    }
}
