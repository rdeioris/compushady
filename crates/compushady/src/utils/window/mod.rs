//! Windows with swapchains and batched input over winit: one `App` per process.

mod app;
mod event;
mod input;
mod keys;

pub use app::{App, CursorGrab, CursorIcon, Theme, Waker, Window, WindowDesc};
pub use event::{Event, EventKind, Touch, TouchPhase, WindowId};
pub use input::{Input, InputState};
pub use keys::{Key, MouseButton};
