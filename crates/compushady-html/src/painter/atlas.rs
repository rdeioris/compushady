//! Shelf allocator for the mask atlas: rows of rectangles, never freed one by one.

struct Shelf {
    y: u32,
    height: u32,
    x: u32,
}

#[allow(dead_code)] // used from Task 5
/// Rectangles packed in rows inside a `size` x `size` square.
pub(crate) struct Shelves {
    size: u32,
    shelves: Vec<Shelf>,
    next_y: u32,
}

#[allow(dead_code)] // used from Task 5
impl Shelves {
    pub(crate) fn new(size: u32) -> Self {
        Self {
            size,
            shelves: Vec::new(),
            next_y: 0,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        self.size
    }

    /// Forgets every rectangle and takes a new size.
    pub(crate) fn reset(&mut self, size: u32) {
        self.size = size;
        self.shelves.clear();
        self.next_y = 0;
    }

    /// The top left corner of a free `width` x `height` rectangle, or `None` when it does not fit.
    pub(crate) fn alloc(&mut self, width: u32, height: u32) -> Option<(u32, u32)> {
        if width == 0 || height == 0 || width > self.size || height > self.size {
            return None;
        }
        // A shelf at most a quarter taller than needed, so small glyphs do not waste tall rows.
        for shelf in &mut self.shelves {
            if shelf.height >= height
                && shelf.height <= height + height / 4
                && shelf.x + width <= self.size
            {
                let x = shelf.x;
                shelf.x += width;
                return Some((x, shelf.y));
            }
        }
        if self.next_y + height > self.size {
            return None;
        }
        let y = self.next_y;
        self.next_y += height;
        self.shelves.push(Shelf {
            y,
            height,
            x: width,
        });
        Some((0, y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rectangles_do_not_overlap_and_stay_inside() {
        let mut shelves = Shelves::new(64);
        let mut taken: Vec<(u32, u32, u32, u32)> = Vec::new();
        for (w, h) in [
            (10, 10),
            (20, 10),
            (30, 11),
            (10, 20),
            (40, 12),
            (64, 5),
            (5, 5),
        ] {
            let (x, y) = shelves.alloc(w, h).unwrap();
            assert!(x + w <= 64 && y + h <= 64);
            for (ox, oy, ow, oh) in &taken {
                assert!(
                    x + w <= *ox || ox + ow <= x || y + h <= *oy || oy + oh <= y,
                    "overlap"
                );
            }
            taken.push((x, y, w, h));
        }
    }

    #[test]
    fn a_full_atlas_says_no_and_reset_empties_it() {
        let mut shelves = Shelves::new(32);
        assert!(shelves.alloc(32, 20).is_some());
        assert!(shelves.alloc(32, 20).is_none());
        assert!(shelves.alloc(33, 1).is_none());
        assert!(shelves.alloc(0, 4).is_none());
        shelves.reset(64);
        assert_eq!(shelves.size(), 64);
        assert!(shelves.alloc(32, 20).is_some());
        assert!(shelves.alloc(32, 20).is_some());
    }
}
