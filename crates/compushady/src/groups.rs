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

/// The groups of one list: the open stack, and the depth at which the open render pass started.
#[derive(Default)]
pub(crate) struct GroupLog {
    open: Vec<String>,
    pass_floor: Option<usize>,
}

impl GroupLog {
    /// `name` is already a `stored_name`.
    pub(crate) fn push(&mut self, name: String) {
        self.open.push(name);
    }

    pub(crate) fn pop(&mut self) -> Result<()> {
        if self.open.len() <= self.pass_floor.unwrap_or(0) {
            return Err(Error::Value(if self.pass_floor.is_some() && !self.open.is_empty() {
                "pop_group inside a render pass of a group opened outside it".into()
            } else {
                "pop_group with no open debug group".into()
            }));
        }
        self.open.pop();
        Ok(())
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

    /// At submit: groups don't span lists.
    pub(crate) fn check_closed(&self) -> Result<()> {
        if self.open.is_empty() {
            return Ok(());
        }
        Err(Error::Value(format!("submit of a command list with open debug groups: {}", self.open.join(" > "))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> GroupLog {
        let mut g = GroupLog::default();
        g.push("frame".into());
        g.push("shadows".into());
        g.pop().unwrap();
        g.push("lighting".into());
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
        let e = g.check_closed().unwrap_err();
        assert!(e.to_string().contains("frame > lighting"), "{e}");
        g.pop().unwrap();
        g.pop().unwrap();
        g.check_closed().unwrap();
        assert!(g.pop().is_err());
    }

    #[test]
    fn a_pass_closes_what_it_opens() {
        let mut g = GroupLog::default();
        g.push("frame".into());
        g.enter_pass();
        assert!(g.pop().is_err(), "a group opened outside the pass");
        g.push("draws".into());
        assert!(g.leave_pass().unwrap_err().to_string().contains("draws"));
        g.pop().unwrap();
        g.leave_pass().unwrap();
        g.pop().unwrap();
    }
}
