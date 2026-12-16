//! The CPU side of the image atlas: which images are in it, and the pixels of the new ones.

use std::collections::HashMap;

use peniko::{ImageAlphaType, ImageData, ImageFormat};

use super::atlas::Shelves;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ImageEntry {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

pub(crate) struct ImageUpload {
    pub entry: ImageEntry,
    /// Premultiplied RGBA8, tight rows.
    pub pixels: Vec<u8>,
}

pub(crate) struct ImageCache {
    shelves: Shelves,
    /// By the id of the pixels (unique in the process), the size, the format and the alpha
    /// type; with the frame that last used the image.
    map: HashMap<(u64, u32, u32, u8, u8), (ImageEntry, u32)>,
    /// Advanced by `begin_frame`.
    frame: u32,
    /// The largest side of an image: the largest atlas.
    max_size: u32,
    /// Images added since `begin_frame`.
    pub(crate) uploads: Vec<ImageUpload>,
    /// An image did not fit and a larger atlas may take it.
    pub(crate) overflow: bool,
    /// The atlas is as large as the device takes and was just emptied: what does not fit is
    /// not drawn.
    pub(crate) full: bool,
    /// An image was refused for being wider or taller than `max_size`.
    pub(crate) huge: bool,
}

impl ImageCache {
    pub(crate) fn new(max_size: u32) -> Self {
        Self {
            shelves: Shelves::new(1),
            map: HashMap::new(),
            frame: 0,
            max_size,
            uploads: Vec::new(),
            overflow: false,
            full: false,
            huge: false,
        }
    }

    pub(crate) fn size(&self) -> u32 {
        self.shelves.size()
    }

    pub(crate) fn begin_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
        self.uploads.clear();
        self.overflow = false;
        self.full = false;
        self.huge = false;
    }

    /// Whether the atlas holds an image that this repaint has not used (yet).
    pub(crate) fn has_stale(&self) -> bool {
        self.map.values().any(|(_, frame)| *frame != self.frame)
    }

    /// Forgets every image: those still used are uploaded again.
    pub(crate) fn reset(&mut self, size: u32) {
        self.shelves.reset(size);
        self.map.clear();
        self.uploads.clear();
        self.overflow = false;
    }

    pub(crate) fn get_or_insert(&mut self, image: &ImageData) -> Option<ImageEntry> {
        let key = (
            image.data.id(),
            image.width,
            image.height,
            image.format as u8,
            image.alpha_type as u8,
        );
        if let Some((entry, frame)) = self.map.get_mut(&key) {
            *frame = self.frame;
            return Some(*entry);
        }
        if image.width > self.max_size || image.height > self.max_size {
            self.huge = true;
            return None;
        }
        let bytes = image.format.size_in_bytes(image.width, image.height)?;
        let source = image.data.data().get(..bytes)?;
        if source.is_empty() {
            return None;
        }
        let Some((x, y)) = self.shelves.alloc(image.width, image.height) else {
            self.overflow = !self.full;
            return None;
        };
        let mut pixels = source.to_vec();
        for p in pixels.chunks_exact_mut(4) {
            if image.format == ImageFormat::Bgra8 {
                p.swap(0, 2);
            }
            if image.alpha_type == ImageAlphaType::Alpha {
                let a = p[3] as u32;
                for c in &mut p[..3] {
                    *c = ((*c as u32 * a + 127) / 255) as u8;
                }
            }
        }
        let entry = ImageEntry {
            x,
            y,
            width: image.width,
            height: image.height,
        };
        self.map.insert(key, (entry, self.frame));
        self.uploads.push(ImageUpload { entry, pixels });
        Some(entry)
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use peniko::Blob;

    use super::*;

    fn image(width: u32, height: u32, pixel: [u8; 4]) -> ImageData {
        ImageData {
            data: Blob::new(Arc::new(pixel.repeat((width * height) as usize))),
            format: ImageFormat::Rgba8,
            alpha_type: ImageAlphaType::Alpha,
            width,
            height,
        }
    }

    #[test]
    fn an_image_is_uploaded_once_premultiplied() {
        let mut cache = ImageCache::new(64);
        cache.reset(64);
        let i = image(2, 2, [100, 150, 200, 128]);
        let entry = cache.get_or_insert(&i).unwrap();
        assert_eq!(cache.get_or_insert(&i), Some(entry));
        assert_eq!(cache.uploads.len(), 1);
        assert_eq!(&cache.uploads[0].pixels[..4], &[50, 75, 100, 128]);
        cache.begin_frame();
        assert_eq!(cache.get_or_insert(&i), Some(entry));
        assert!(cache.uploads.is_empty(), "it is in the atlas already");
    }

    #[test]
    fn an_image_that_does_not_fit_overflows_until_the_atlas_is_full_size() {
        let mut cache = ImageCache::new(64);
        let i = image(40, 40, [255; 4]);
        assert!(cache.get_or_insert(&i).is_none() && cache.overflow);
        cache.reset(32);
        cache.full = true;
        assert!(cache.get_or_insert(&i).is_none());
        assert!(!cache.overflow, "growing will not help");
    }

    #[test]
    fn two_images_and_a_reset_in_one_frame() {
        let mut cache = ImageCache::new(64);
        cache.reset(64);
        let (a, b) = (image(8, 8, [1, 2, 3, 255]), image(8, 8, [4, 5, 6, 255]));
        let (ea, eb) = (cache.get_or_insert(&a).unwrap(), cache.get_or_insert(&b).unwrap());
        assert_ne!((ea.x, ea.y), (eb.x, eb.y));
        assert_eq!(cache.uploads.len(), 2);
        // The atlas grew: both are placed and uploaded again, once.
        cache.reset(128);
        assert!(cache.uploads.is_empty());
        cache.get_or_insert(&a).unwrap();
        cache.get_or_insert(&a).unwrap();
        cache.get_or_insert(&b).unwrap();
        assert_eq!(cache.uploads.len(), 2);
    }

    #[test]
    fn short_data_is_refused() {
        let mut cache = ImageCache::new(64);
        cache.reset(64);
        let mut i = image(4, 4, [255; 4]);
        i.height = 5;
        assert!(cache.get_or_insert(&i).is_none() && !cache.overflow);
    }
}
