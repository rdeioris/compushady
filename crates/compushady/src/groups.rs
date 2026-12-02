//! Debug groups and markers of a command list (spec 2026-11-28-timestamps-debugging-design §5):
//! the nesting rules, and the names kept for device-lost reports.

use crate::{Error, Result};

/// Bytes kept of each group or marker name.
pub(crate) const MAX_GROUP_NAME: usize = 64;

/// `name` cut to at most `MAX_GROUP_NAME` bytes, at a character boundary.
pub(crate) fn stored_name(name: &str) -> String {
    let mut end = name.len().min(MAX_GROUP_NAME);
    while !name.is_char_boundary(end) {
        end -= 1;
    }
    name[..end].to_string()
}

/// A group event as recorded (in a pass, it waits for `end_render`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GroupEvent {
    Push(String),
    Pop,
    Marker(String),
}

/// The groups of one list: its events with their device-wide numbers (for device-lost
/// reports, with breadcrumbs only), the open stack, and the depth at which the open render pass
/// started.
pub(crate) struct GroupLog {
    /// Keep `events` (breadcrumbs on): without, names are not copied.
    keep_events: bool,
    events: Vec<(u32, GroupEvent)>,
    open: Vec<String>,
    pass_floor: Option<usize>,
}

impl GroupLog {
    pub(crate) fn new(keep_events: bool) -> Self {
        Self { keep_events, events: Vec::new(), open: Vec::new(), pass_floor: None }
    }

    /// `name` is already a `stored_name`.
    pub(crate) fn push(&mut self, seq: u32, name: String) {
        if self.keep_events {
            self.events.push((seq, GroupEvent::Push(name.clone())));
        }
        self.open.push(name);
    }

    /// Close the innermost group. `next_seq` gives the event its number, and is called only
    /// when the pop is allowed: a refused pop takes no number and records nothing.
    pub(crate) fn pop(&mut self, next_seq: impl FnOnce() -> u32) -> Result<u32> {
        if self.open.len() <= self.pass_floor.unwrap_or(0) {
            return Err(Error::Value(if self.pass_floor.is_some() && !self.open.is_empty() {
                "pop_group inside a render pass of a group opened outside it".into()
            } else {
                "pop_group with no open debug group".into()
            }));
        }
        self.open.pop();
        let seq = next_seq();
        if self.keep_events {
            self.events.push((seq, GroupEvent::Pop));
        }
        Ok(seq)
    }

    /// `name` in full: the stored name is cut here (only when events are kept).
    pub(crate) fn marker(&mut self, seq: u32, name: &str) {
        if self.keep_events {
            self.events.push((seq, GroupEvent::Marker(stored_name(name))));
        }
    }

    pub(crate) fn enter_pass(&mut self) {
        self.pass_floor = Some(self.open.len());
    }

    /// End of the pass: every group it opened is closed.
    pub(crate) fn leave_pass(&mut self) -> Result<()> {
        let floor = self.pass_floor.unwrap_or(0);
        if self.open.len() > floor {
            return Err(Error::Value(format!("end_render with debug groups opened in the pass still open: {}", self.open[floor..].join(" > "))));
        }
        self.pass_floor = None;
        Ok(())
    }

    /// At submit (or `finish`, `what`): groups don't span lists.
    pub(crate) fn check_closed(&self, what: &str) -> Result<()> {
        if self.open.is_empty() {
            return Ok(());
        }
        Err(Error::Value(format!("{what} of a command list with open debug groups: {}", self.open.join(" > "))))
    }

    /// The events, in recording order (kept for reports once the list is submitted; empty
    /// without breadcrumbs).
    pub(crate) fn into_events(self) -> Vec<(u32, GroupEvent)> {
        self.events
    }
}

/// The open groups after every event numbered up to `seq` (outermost first).
pub(crate) fn stack_at(events: &[(u32, GroupEvent)], seq: u32) -> Vec<String> {
    let mut stack = Vec::new();
    for (_, e) in events.iter().take_while(|(s, _)| *s <= seq) {
        match e {
            GroupEvent::Push(n) => stack.push(n.clone()),
            GroupEvent::Pop => {
                stack.pop();
            }
            GroupEvent::Marker(_) => {}
        }
    }
    stack
}

/// The last group popped, or marker passed, up to `seq` (Q11).
pub(crate) fn completed_at(events: &[(u32, GroupEvent)], seq: u32) -> Option<String> {
    let mut stack: Vec<&str> = Vec::new();
    let mut last = None;
    for (_, e) in events.iter().take_while(|(s, _)| *s <= seq) {
        match e {
            GroupEvent::Push(n) => stack.push(n),
            GroupEvent::Pop => last = stack.pop().map(str::to_string),
            GroupEvent::Marker(n) => last = Some(n.clone()),
        }
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> GroupLog {
        let mut g = GroupLog::new(true);
        g.push(1, "frame".into());
        g.push(2, "shadows".into());
        g.marker(3, "cascade 0 done");
        g.pop(|| 4).unwrap();
        g.push(5, "lighting".into());
        g
    }

    #[test]
    fn names_are_kept_up_to_64_bytes_at_a_char_boundary() {
        assert_eq!(stored_name("short"), "short");
        let long = "é".repeat(40); // 80 bytes, byte 64 on a boundary
        let s = stored_name(&long);
        assert!(s.len() <= MAX_GROUP_NAME && long.starts_with(&s) && s.len() == 64);
        // Byte 64 falls inside an "é": the cut backs off to 63.
        let straddling = format!("a{}", "é".repeat(40));
        let s = stored_name(&straddling);
        assert!(straddling.starts_with(&s) && s.len() == 63, "{}", s.len());
    }

    #[test]
    fn groups_nest_and_must_close() {
        let mut g = frame();
        let e = g.check_closed("submit").unwrap_err();
        assert!(e.to_string().contains("frame > lighting"), "{e}");
        g.pop(|| 6).unwrap();
        g.pop(|| 7).unwrap();
        g.check_closed("submit").unwrap();
        assert!(g.pop(|| panic!("a refused pop takes no number")).is_err());
    }

    #[test]
    fn a_pass_closes_what_it_opens() {
        let mut g = GroupLog::new(true);
        g.push(1, "frame".into());
        g.enter_pass();
        assert!(g.pop(|| 2).is_err(), "a group opened outside the pass");
        g.push(3, "draws".into());
        assert!(g.leave_pass().unwrap_err().to_string().contains("draws"));
        g.pop(|| 4).unwrap();
        g.leave_pass().unwrap();
        g.pop(|| 5).unwrap();
        // The refused pop recorded nothing.
        assert_eq!(g.into_events().iter().map(|(s, _)| *s).collect::<Vec<_>>(), [1, 3, 4, 5]);
    }

    #[test]
    fn without_breadcrumbs_no_event_is_kept() {
        let mut g = GroupLog::new(false);
        g.push(1, "frame".into());
        g.marker(2, "m");
        g.pop(|| 3).unwrap();
        g.check_closed("submit").unwrap();
        assert!(g.into_events().is_empty());
    }

    #[test]
    fn replay_gives_the_stack_and_the_last_completed() {
        let events = frame().into_events();
        assert_eq!(stack_at(&events, 0), Vec::<String>::new());
        assert_eq!(stack_at(&events, 2), ["frame", "shadows"]);
        assert_eq!(stack_at(&events, 5), ["frame", "lighting"]);
        assert_eq!(completed_at(&events, 2), None);
        assert_eq!(completed_at(&events, 3).as_deref(), Some("cascade 0 done"));
        assert_eq!(completed_at(&events, 4).as_deref(), Some("shadows"));
    }
}
