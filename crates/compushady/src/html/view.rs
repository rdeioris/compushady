//! `HtmlView`: a `Page` and the GPU painter that draws it into compushady textures.

use std::ops::{Deref, DerefMut};

use crate::{CommandList, Device, Texture};

use crate::html::painter::gpu::Gpu;
use crate::html::painter::images::ImageCache;
use crate::html::painter::{Caches, Scene, Warned, scene};
use crate::html::{Page, PageDesc, Result};

/// What an `HtmlView` is made with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtmlDesc {
    /// Size of the page in view pixels.
    pub width: u32,
    pub height: u32,
    /// View pixels per CSS pixel.
    pub scale: f32,
    /// First side of the square mask atlas, in pixels (at most what the device takes). It
    /// grows when one frame needs more.
    pub atlas_size: u32,
}

impl Default for HtmlDesc {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            scale: 1.0,
            atlas_size: 1024,
        }
    }
}

/// Where and how one `draw` puts the page on its target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawDesc {
    /// Where the page's top left corner goes on the target, in pixels.
    pub x: i32,
    pub y: i32,
    /// Clear the target to this colour first; `None` draws over what is there.
    pub clear: Option<[f32; 4]>,
    /// Multiplier of the linear colour on `R16G16B16A16_FLOAT` and sRGB targets: the paper
    /// white of an HDR target (2.0 puts CSS white at twice the target's 1.0). Plain UNORM
    /// targets ignore it. A value that is not finite, or is negative, is taken as 1.0.
    pub white_scale: f32,
}

impl Default for DrawDesc {
    fn default() -> Self {
        Self {
            x: 0,
            y: 0,
            clear: None,
            white_scale: 1.0,
        }
    }
}

/// `white_scale`, or 1.0 when it is not finite or is negative.
fn sane_white_scale(white_scale: f32) -> f32 {
    if white_scale.is_finite() && white_scale >= 0.0 {
        white_scale
    } else {
        1.0
    }
}

/// The mask and image caches, and how much of the last repaint has reached a command list.
/// Kept apart from the GPU so the bookkeeping is tested without a device.
struct Pending {
    caches: Caches,
    /// Instance and segment floats staged by the last repaint and not recorded yet.
    staged: Option<(usize, usize)>,
    /// Masks were added to the cache since the last repaint that was recorded: they may never
    /// reach the atlas (the repaint failed, or its `draw` or submission did).
    uncommitted: bool,
    /// The page revision the instances were built from.
    painted: Option<u64>,
    /// How many instances the next `record` draws.
    count: u32,
}

impl Pending {
    fn new(atlas_size: u32, max_size: u32) -> Self {
        Self {
            caches: Caches::new(atlas_size, max_size),
            staged: None,
            uncommitted: false,
            painted: None,
            count: 0,
        }
    }

    /// Whether a `draw` paints the page again: it changed since the last repaint, as of an
    /// `update` (`revision`), and has no change that is not laid out yet (`laid_out`). A page
    /// that was changed since its last `update` is not painted (its layout is out of date):
    /// the draw records what was last painted, as if `update` had returned false.
    fn needs_repaint(&self, revision: u64, laid_out: bool) -> bool {
        // Nothing is laid out before the first update that reported a change.
        revision != 0 && laid_out && self.painted != Some(revision)
    }

    /// A repaint of `revision` staged `count` instances.
    fn repainted(&mut self, revision: u64, count: u32) {
        self.painted = Some(revision);
        self.count = count;
    }

    /// Forgets every mask and image; the mask atlas is cleared at the next mask pass, and the
    /// images are uploaded again.
    fn forget_atlases(&mut self) {
        let size = self.caches.masks.size();
        self.caches.masks.reset(size);
        let size = self.caches.images.size();
        self.caches.images.reset(size);
    }

    /// Before a repaint builds the scene. Masks of an earlier repaint that was never recorded
    /// are in the cache but maybe not in the atlas: they are all made again.
    fn begin_repaint(&mut self) {
        if self.uncommitted {
            self.forget_atlases();
        }
        self.uncommitted = true;
        self.staged = None;
    }

    /// A repaint stopped with an error: the masks it added will not be drawn, and neither is
    /// anything else until a repaint succeeds.
    fn repaint_failed(&mut self) {
        self.forget_atlases();
        self.staged = None;
        self.count = 0;
    }

    /// What the next `record` copies, and whether it clears the atlas.
    fn to_record(&self) -> (Option<(usize, usize)>, bool) {
        (self.staged, self.caches.masks.fresh)
    }

    /// `record` put the copies and the mask pass in a command list.
    fn recorded(&mut self) {
        self.staged = None;
        self.caches.masks.fresh = false;
        self.uncommitted = false;
    }

    /// A list that `recorded` was about failed to submit or to finish: it may or may not have
    /// run, so its copies and mask draws cannot simply be recorded again (the atlas adds, and
    /// would count them twice). Every mask and image is forgotten; the caller paints the page
    /// again.
    fn list_lost(&mut self) {
        self.forget_atlases();
        self.staged = None;
        self.uncommitted = false;
    }

    /// `HtmlView::invalidate`: a list may have been lost. Every mask and image is forgotten and
    /// the page is painted again at the next draw that may paint it; until then nothing is
    /// drawn (the instance buffer may not hold what the lost list was to copy into it).
    fn invalidate(&mut self) {
        self.list_lost();
        self.painted = None;
        self.count = 0;
    }
}

/// A page drawn by the GPU. It derefs to [`Page`] for the document, input and events.
///
/// This version leaves some CSS out (blend modes, `plus-lighter` included, are blended
/// normally, `mask` and `background-clip: text` leave the content unmasked, filters are not
/// applied, an image that does not fit the largest atlas is not drawn and an opacity group that
/// does not fit fades its parts one by one, paths and glyphs wider or taller than 4096 pixels
/// are not drawn, stroked text is filled, synthetic bold is regular, and some SVG features are
/// left out); each kind is logged once with `log::warn!`.
/// The [module documentation](crate::html) has the details, and the colour behaviour of
/// each target format.
pub struct HtmlView {
    page: Page,
    gpu: Gpu,
    pending: Pending,
    warned: Warned,
    scene: Scene,
}

impl HtmlView {
    /// A view with an empty page. Fails when the device cannot run the painter.
    pub fn new(device: &Device, desc: HtmlDesc) -> Result<Self> {
        let page = Page::new(PageDesc {
            width: desc.width,
            height: desc.height,
            scale: desc.scale,
        });
        let gpu = Gpu::new(device, desc.atlas_size)?;
        Ok(Self {
            page,
            pending: Pending::new(gpu.atlas_size(), gpu.max_texture_size()),
            gpu,
            warned: Warned::default(),
            scene: Scene::default(),
        })
    }

    /// Paints the page again; makes the atlas empty or larger when the masks do not fit.
    fn repaint(&mut self) -> Result<()> {
        self.pending.begin_repaint();
        let result = self.paint_and_upload();
        if result.is_err() {
            // Nothing staged: draw nothing until a repaint succeeds.
            self.pending.repaint_failed();
            self.scene.clear();
        }
        result
    }

    fn paint_and_upload(&mut self) -> Result<()> {
        let max = self.gpu.max_texture_size();
        let caches = &mut self.pending.caches;
        caches.masks.begin_frame();
        caches.images.begin_frame();
        for layers in &mut caches.layers {
            layers.full = false;
        }
        let mut masks_reset = false;
        let mut count;
        loop {
            self.scene.clear();
            scene::build(&mut self.page, caches, &mut self.warned, &mut self.scene);
            count = self.scene.count();
            let layers_overflow = caches.layers.iter().any(|layers| layers.overflow);
            if !caches.masks.overflow && !caches.images.overflow && !layers_overflow {
                break;
            }
            if caches.masks.overflow {
                let old = caches.masks.size();
                let Some(size) = next_size(old, max, masks_reset) else {
                    return Err(crate::Error::Value(
                        "the page needs more glyph and path masks than the largest atlas holds"
                            .into(),
                    )
                    .into());
                };
                if size != old {
                    self.gpu.resize_atlas(size)?;
                }
                caches.masks.reset(size);
                masks_reset = true;
            }
            if caches.images.overflow {
                let old = caches.images.size();
                match image_plan(&caches.images, max) {
                    Some(size) => {
                        if size != old {
                            self.gpu.resize_images(size)?;
                        }
                        caches.images.reset(size);
                    }
                    None => caches.images.full = true,
                }
            }
            // `build` empties the layer atlases itself: one that overflows grows.
            for k in 0..2 {
                if caches.layers[k].overflow {
                    match next_size(caches.layers[k].size(), max, true) {
                        Some(size) => {
                            self.gpu.resize_layers(k, size)?;
                            caches.layers[k].reset(size);
                        }
                        None => caches.layers[k].full = true,
                    }
                }
            }
        }
        self.gpu
            .upload(&self.scene, &caches.masks.segments, &caches.images.uploads)?;
        let data = self.scene.instances.len() + self.scene.records.len();
        self.pending.staged = Some((data, caches.masks.segments.len()));
        self.pending.repainted(self.page.revision(), count);
        Ok(())
    }

    /// Records the page into `list`, over `target`. Call `update` before; `list` must not be
    /// inside a render pass. With nothing changed since the last call this records the same
    /// draws again: no painting on the CPU, no buffer writes.
    ///
    /// A `draw` after an `update` that returned true paints the page again. A page changed
    /// since its last `update` (`load_html`, `resize`, a DOM mutation, input) is not painted,
    /// since its layout is out of date: the draw records what was last painted (nothing before
    /// the first paint), as if `update` had returned false.
    ///
    /// `target` is a 2D render target in `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, one of their sRGB
    /// variants, or `R16G16B16A16_FLOAT`. The page is blended over it with premultiplied alpha.
    /// On plain UNORM targets colours are blended as they are encoded (sRGB), as a browser
    /// does; on sRGB and float targets the shader writes linear colours (times
    /// [`DrawDesc::white_scale`]) and the blending is linear, so translucent colours and
    /// anti-aliased edges come out differently from a browser's. Some CSS is not drawn by this
    /// version: see the [module documentation](crate::html).
    ///
    /// Submit `list`, and the lists of earlier draws, in the order they were drawn. A draw that
    /// repaints (the page changed since the last draw) writes one of three staging buffers
    /// that its list copies from on the GPU, so at most three repainting lists may be pending:
    /// before a draw that repaints, the list of the draw that repainted three repaints earlier
    /// must have finished on the GPU (wait for its submission). Draws without a change write
    /// nothing and do not count. [`render_to`](Self::render_to) waits, so it needs no care.
    ///
    /// When `draw` returns an error, discard `list`: it may hold part of the frame. The next
    /// draw records the whole frame again. When a list that `draw` recorded into is dropped
    /// without being submitted, or its submission fails, call [`invalidate`](Self::invalidate)
    /// before the next draw: the list carried the masks and buffer copies of its repaint.
    pub fn draw(&mut self, list: &mut CommandList, target: &Texture, desc: DrawDesc) -> Result<()> {
        let laid_out = !self.page.has_pending_changes();
        if self.pending.needs_repaint(self.page.revision(), laid_out) {
            self.repaint()?;
        }
        let (staged, clear_atlas) = self.pending.to_record();
        let surfaces = if self.pending.count > 0 {
            &self.scene.surfaces[..]
        } else {
            &[]
        };
        self.gpu.record(
            list,
            target,
            [desc.x, desc.y],
            desc.clear,
            sane_white_scale(desc.white_scale),
            surfaces,
            staged,
            clear_atlas,
        )?;
        self.pending.recorded();
        Ok(())
    }

    /// Forgets every glyph and path mask and every image, and paints the page again at the next
    /// draw (the images are uploaded again). For a caller whose command list recorded by
    /// [`draw`](Self::draw) was dropped or failed to submit (or to finish): what that list was
    /// to put in the mask atlas, the image atlas and the instance buffer may be missing. If the
    /// page has changes not laid out yet, draws record nothing until the `update` that lays them
    /// out.
    pub fn invalidate(&mut self) {
        self.pending.invalidate();
        self.scene.clear();
    }

    /// Draws into `target` now: its own command list, submitted and waited for. When the
    /// submission or the wait fails, the view is invalidated (see
    /// [`invalidate`](Self::invalidate)).
    pub fn render_to(&mut self, target: &Texture, desc: DrawDesc) -> Result<()> {
        let device = self.gpu.device().clone();
        let mut list = device.create_command_list()?;
        self.draw(&mut list, target, desc)?;
        let done = match device.submit(list) {
            Ok(submission) => submission.wait(),
            Err(e) => Err(e),
        };
        if done.is_err() {
            // The next draw paints the page and its masks again.
            self.invalidate();
        }
        Ok(done?)
    }
}

/// The size an atlas is emptied to when something did not fit: the same once (what is in it
/// may be stale), then twice as large; `None` when it is as large as it gets.
fn next_size(size: u32, max: u32, was_reset: bool) -> Option<u32> {
    if !was_reset && size > 1 {
        Some(size)
    } else if size >= max {
        None
    } else {
        Some(size.saturating_mul(2).max(256).min(max))
    }
}

/// What an image that did not fit asks of the atlas: `Some(size)` to empty it at that size
/// (the same while it holds images this repaint did not use, else larger), `None` when it is as
/// large as it gets and holds nothing to drop: what does not fit is not drawn, and what fitted
/// stays.
fn image_plan(images: &ImageCache, max: u32) -> Option<u32> {
    next_size(images.size(), max, !images.has_stale())
}

impl Deref for HtmlView {
    type Target = Page;

    fn deref(&self) -> &Page {
        &self.page
    }
}

impl DerefMut for HtmlView {
    fn deref_mut(&mut self) -> &mut Page {
        &mut self.page
    }
}

#[cfg(test)]
mod tests {
    use kurbo::Shape;

    use super::*;
    use crate::html::painter::masks::{self, Key};

    /// What a repaint does to the cache: adds one mask, and stages it.
    fn paint_one_mask(pending: &mut Pending) -> Key {
        let polygons = masks::polygons(&kurbo::Rect::new(0.0, 0.0, 10.0, 10.0).to_path(0.1));
        let bounds = masks::bounds(&polygons).unwrap();
        let key = Key::Path {
            hash: 7,
            width: 12,
            height: 12,
            even_odd: false,
        };
        pending.begin_repaint();
        pending.caches.masks.begin_frame();
        pending
            .caches
            .masks
            .insert(key.clone(), &polygons, bounds, [0, 0])
            .unwrap();
        pending.staged = Some((32, pending.caches.masks.segments.len()));
        key
    }

    #[test]
    fn a_recorded_repaint_keeps_its_masks() {
        let mut pending = Pending::new(64, 1024);
        let key = paint_one_mask(&mut pending);
        let (staged, clear) = pending.to_record();
        assert!(
            staged.is_some() && clear,
            "the first record copies and clears the atlas"
        );
        pending.recorded();
        assert_eq!(
            pending.to_record(),
            (None, false),
            "a redraw copies nothing"
        );
        pending.begin_repaint();
        assert!(
            pending.caches.masks.get(&key).is_some(),
            "the atlas has the mask: kept"
        );
        assert!(!pending.caches.masks.fresh);
    }

    #[test]
    fn a_repaint_that_was_never_recorded_makes_every_mask_again() {
        let mut pending = Pending::new(64, 1024);
        pending.recorded();
        // Its draw failed (or the caller never recorded it): the next repaint starts over.
        let key = paint_one_mask(&mut pending);
        pending.begin_repaint();
        assert!(pending.caches.masks.get(&key).is_none());
        assert!(
            pending.caches.masks.fresh,
            "the atlas is cleared at the next mask pass"
        );
        assert_eq!(pending.staged, None);
    }

    #[test]
    fn a_failed_repaint_forgets_its_masks() {
        let mut pending = Pending::new(64, 1024);
        pending.recorded();
        // The masks went into the cache, then the upload (or an atlas resize) failed.
        let key = paint_one_mask(&mut pending);
        pending.repaint_failed();
        assert!(pending.caches.masks.get(&key).is_none());
        assert_eq!(pending.to_record(), (None, true));
    }

    #[test]
    fn a_lost_list_forgets_its_masks() {
        let mut pending = Pending::new(64, 1024);
        let key = paint_one_mask(&mut pending);
        pending.recorded();
        let pixels = peniko::ImageData {
            data: peniko::Blob::new(std::sync::Arc::new(vec![255u8; 16])),
            format: peniko::ImageFormat::Rgba8,
            alpha_type: peniko::ImageAlphaType::Alpha,
            width: 2,
            height: 2,
        };
        pending.caches.images.reset(64);
        pending.caches.images.get_or_insert(&pixels).unwrap();
        pending.caches.images.begin_frame();
        // The submission failed: it may or may not have run.
        pending.list_lost();
        assert!(pending.caches.masks.get(&key).is_none());
        assert_eq!(pending.to_record(), (None, true));
        pending.caches.images.get_or_insert(&pixels).unwrap();
        assert_eq!(pending.caches.images.uploads.len(), 1, "uploaded again");
        // The repaint that follows does not throw away what it makes itself.
        let key = paint_one_mask(&mut pending);
        assert!(pending.caches.masks.get(&key).is_some());
    }

    #[test]
    fn invalidate_forgets_the_masks_and_paints_again() {
        let mut pending = Pending::new(64, 1024);
        let key = paint_one_mask(&mut pending);
        pending.repainted(1, 3);
        pending.recorded();
        assert!(!pending.needs_repaint(1, true));
        // The caller dropped the list `draw` recorded into.
        pending.invalidate();
        assert!(pending.caches.masks.get(&key).is_none());
        assert_eq!(pending.to_record(), (None, true), "the atlas is cleared");
        assert_eq!(pending.count, 0, "the instance buffer may be stale: draw nothing");
        assert!(pending.needs_repaint(1, true), "the same revision is painted again");
        assert!(
            !pending.needs_repaint(1, false),
            "but not while the page has changes not laid out"
        );
    }

    #[test]
    fn a_page_with_changes_not_laid_out_is_not_repainted() {
        let mut pending = Pending::new(64, 1024);
        assert!(!pending.needs_repaint(0, true), "nothing laid out yet");
        assert!(pending.needs_repaint(1, true));
        assert!(!pending.needs_repaint(1, false));
        pending.repainted(1, 5);
        assert!(!pending.needs_repaint(1, true));
        // `update` returned true, then the page was changed again before the draw.
        assert!(!pending.needs_repaint(2, false));
        assert_eq!(pending.count, 5, "what was last painted is drawn");
        assert!(pending.needs_repaint(2, true));
    }

    #[test]
    fn a_failed_repaint_draws_nothing() {
        let mut pending = Pending::new(64, 1024);
        pending.repainted(1, 5);
        pending.recorded();
        pending.begin_repaint();
        pending.repaint_failed();
        assert_eq!(pending.count, 0);
        assert!(pending.needs_repaint(2, true));
    }

    #[test]
    fn atlases_start_over_before_they_grow() {
        assert_eq!(next_size(1024, 8192, false), Some(1024));
        assert_eq!(next_size(1024, 8192, true), Some(2048));
        assert_eq!(next_size(1, 8192, false), Some(256), "nothing to start over");
        assert_eq!(next_size(8192, 8192, true), None);
    }

    /// What a repaint does to the image cache: the loop of `paint_and_upload`, for `pages`.
    fn repaint_images(cache: &mut ImageCache, max: u32, page: &[&peniko::ImageData]) {
        cache.begin_frame();
        loop {
            for image in page {
                cache.get_or_insert(image);
            }
            if !cache.overflow {
                break;
            }
            match image_plan(cache, max) {
                Some(size) => cache.reset(size),
                None => cache.full = true,
            }
        }
    }

    fn square(side: u32, value: u8) -> peniko::ImageData {
        peniko::ImageData {
            data: peniko::Blob::new(std::sync::Arc::new(vec![value; (side * side * 4) as usize])),
            format: peniko::ImageFormat::Rgba8,
            alpha_type: peniko::ImageAlphaType::Alpha,
            width: side,
            height: side,
        }
    }

    #[test]
    fn an_image_over_the_maximum_is_refused_and_the_others_stay() {
        let mut cache = ImageCache::new(64);
        let (small, huge) = (square(8, 1), square(65, 2));
        repaint_images(&mut cache, 64, &[&small, &huge]);
        assert_eq!(cache.uploads.len(), 1);
        assert!(cache.huge && !cache.overflow);
        let size = cache.size();
        repaint_images(&mut cache, 64, &[&small, &huge]);
        assert_eq!((cache.size(), cache.uploads.len()), (size, 0), "nothing again");
    }

    #[test]
    fn a_working_set_larger_than_the_atlas_is_uploaded_once() {
        let mut cache = ImageCache::new(64);
        let images: Vec<_> = (0..3).map(|i| square(40, i)).collect();
        let page: Vec<_> = images.iter().collect();
        repaint_images(&mut cache, 64, &page);
        assert_eq!((cache.size(), cache.uploads.len()), (64, 1), "one fits");
        let entry = cache.get_or_insert(&images[0]).unwrap();
        repaint_images(&mut cache, 64, &page);
        assert_eq!(cache.size(), 64);
        assert!(cache.uploads.is_empty(), "the second repaint uploads nothing");
        assert_eq!(cache.get_or_insert(&images[0]), Some(entry), "and keeps its entry");
    }

    #[test]
    fn the_images_of_an_earlier_page_are_dropped_when_the_atlas_is_full() {
        let mut cache = ImageCache::new(64);
        let old: Vec<_> = (0..2).map(|i| square(40, i)).collect();
        repaint_images(&mut cache, 64, &[&old[0]]);
        let new = square(40, 9);
        repaint_images(&mut cache, 64, &[&new]);
        assert!(cache.get_or_insert(&new).is_some());
        assert_eq!(cache.uploads.len(), 1, "the new image fits");
        assert!(!cache.full);
    }

    #[test]
    fn white_scale_falls_back_to_one() {
        assert_eq!(DrawDesc::default().white_scale, 1.0);
        assert_eq!(sane_white_scale(2.5), 2.5);
        assert_eq!(sane_white_scale(0.0), 0.0);
        for bad in [-1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(sane_white_scale(bad), 1.0, "{bad}");
        }
    }
}
