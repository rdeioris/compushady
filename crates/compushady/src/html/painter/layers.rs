//! The CPU side of one layer atlas: where the opacity groups of a repaint are drawn.

use super::atlas::Shelves;

pub(crate) struct LayerAtlas {
    shelves: Shelves,
    /// A group did not fit and a larger atlas may take it.
    pub(crate) overflow: bool,
    /// The atlas is as large as the device takes: a group that does not fit is not isolated.
    pub(crate) full: bool,
}

impl LayerAtlas {
    pub(crate) fn new() -> Self {
        Self {
            shelves: Shelves::new(1),
            overflow: false,
            full: false,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        self.shelves.size()
    }

    /// Forgets every place: the groups are drawn again at every repaint.
    pub(crate) fn begin_build(&mut self) {
        self.reset(self.size());
    }

    pub(crate) fn reset(&mut self, size: u32) {
        self.shelves.reset(size);
        self.overflow = false;
    }

    pub(crate) fn alloc(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        let place = self.shelves.alloc(width, height);
        if place.is_none() {
            self.overflow |= !self.full;
        }
        place
    }
}
