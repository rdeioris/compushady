//! `HtmlView`: a `Page` and the GPU painter that draws it into compushady textures.

use std::ops::{Deref, DerefMut};

use crate::{CommandList, Device, Texture};

use crate::html::painter::gpu::Gpu;
use crate::html::painter::masks::MaskCache;
use crate::html::painter::{Warned, scene};
use crate::html::{Page, PageDesc, Result};

/// What an `HtmlView` is made with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HtmlDesc {
    /// Size of the page in view pixels.
    pub width: u32,
    pub height: u32,
    /// View pixels per CSS pixel.
    pub scale: f32,
    /// Multiplier of the linear colour on `R16G16B16A16_FLOAT` and sRGB targets (HDR white).
    pub white_scale: f32,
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
            white_scale: 1.0,
            atlas_size: 1024,
        }
    }
}

/// Where and how one `draw` puts the page on its target.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawDesc {
    /// Where the page's top left corner goes on the target, in pixels.
    pub x: i32,
    pub y: i32,
    /// Clear the target to this colour first; `None` draws over what is there.
    pub clear: Option<[f32; 4]>,
}

/// The mask cache, and how much of the last repaint has reached a command list. Kept apart
/// from the GPU so the bookkeeping is tested without a device.
struct Pending {
    masks: MaskCache,
    /// Instance and segment floats staged by the last repaint and not recorded yet.
    staged: Option<(usize, usize)>,
    /// Masks were added to the cache since the last repaint that was recorded: they may never
    /// reach the atlas (the repaint failed, or its `draw` or submission did).
    uncommitted: bool,
}

impl Pending {
    fn new(atlas_size: u32) -> Self {
        Self {
            masks: MaskCache::new(atlas_size),
            staged: None,
            uncommitted: false,
        }
    }

    /// Forgets every mask; the atlas is cleared at the next mask pass.
    fn forget_masks(&mut self) {
        let size = self.masks.size();
        self.masks.reset(size);
    }

    /// Before a repaint builds the scene. Masks of an earlier repaint that was never recorded
    /// are in the cache but maybe not in the atlas: they are all made again.
    fn begin_repaint(&mut self) {
        if self.uncommitted {
            self.forget_masks();
        }
        self.uncommitted = true;
        self.staged = None;
    }

    /// A repaint stopped with an error: the masks it added will not be drawn.
    fn repaint_failed(&mut self) {
        self.forget_masks();
        self.staged = None;
    }

    /// What the next `record` copies, and whether it clears the atlas.
    fn to_record(&self) -> (Option<(usize, usize)>, bool) {
        (self.staged, self.masks.fresh)
    }

    /// `record` put the copies and the mask pass in a command list.
    fn recorded(&mut self) {
        self.staged = None;
        self.masks.fresh = false;
        self.uncommitted = false;
    }

    /// A list that `recorded` was about failed to submit or to finish: it may or may not have
    /// run, so its copies and mask draws cannot simply be recorded again (the atlas adds, and
    /// would count them twice). Every mask is forgotten; the caller paints the page again.
    fn list_lost(&mut self) {
        self.forget_masks();
        self.staged = None;
        self.uncommitted = false;
    }
}

/// A page drawn by the GPU. It derefs to [`Page`] for the document, input and events.
pub struct HtmlView {
    page: Page,
    gpu: Gpu,
    pending: Pending,
    warned: Warned,
    instances: Vec<f32>,
    count: u32,
    /// The page revision the instances were built from.
    painted: Option<u64>,
}

impl HtmlView {
    /// A view with an empty page. Fails when the device cannot run the painter.
    pub fn new(device: &Device, desc: HtmlDesc) -> Result<Self> {
        let page = Page::new(PageDesc {
            width: desc.width,
            height: desc.height,
            scale: desc.scale,
        });
        let gpu = Gpu::new(device, desc.atlas_size, desc.white_scale)?;
        Ok(Self {
            page,
            pending: Pending::new(gpu.atlas_size()),
            gpu,
            warned: Warned::default(),
            instances: Vec::new(),
            count: 0,
            painted: None,
        })
    }

    /// Paints the page again; makes the atlas empty or larger when the masks do not fit.
    fn repaint(&mut self) -> Result<()> {
        self.pending.begin_repaint();
        let result = self.paint_and_upload();
        if result.is_err() {
            // Nothing staged: draw nothing until a repaint succeeds.
            self.pending.repaint_failed();
            self.instances.clear();
            self.count = 0;
        }
        result
    }

    fn paint_and_upload(&mut self) -> Result<()> {
        let masks = &mut self.pending.masks;
        let mut just_reset = false;
        loop {
            masks.begin_frame();
            self.instances.clear();
            self.count = scene::build(&mut self.page, masks, &mut self.warned, &mut self.instances);
            if !masks.overflow {
                break;
            }
            // First make room by forgetting old masks; if an empty atlas is still too small,
            // grow it, up to the largest the device takes.
            let mut size = masks.size();
            if just_reset {
                let max = self.gpu.max_atlas_size();
                if size >= max {
                    return Err(crate::Error::Value(
                        "the page needs more glyph and path masks than the largest atlas holds"
                            .into(),
                    )
                    .into());
                }
                size = size.saturating_mul(2).min(max);
                self.gpu.resize_atlas(size)?;
            }
            masks.reset(size);
            just_reset = true;
        }
        self.gpu.upload(&self.instances, &masks.segments)?;
        self.pending.staged = Some((self.instances.len(), masks.segments.len()));
        self.painted = Some(self.page.revision());
        Ok(())
    }

    /// Records the page into `list`, over `target`. Call `update` before; `list` must not be
    /// inside a render pass. With nothing changed since the last call this records the same
    /// draws again: no painting on the CPU, no buffer writes.
    ///
    /// `target` is a 2D render target in `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, one of their sRGB
    /// variants, or `R16G16B16A16_FLOAT`. The page is blended over it with premultiplied alpha.
    ///
    /// Submit `list`, and the lists of earlier draws, in the order they were drawn. A draw that
    /// repaints (the page changed since the last draw) writes one of three staging buffers
    /// that its list copies from on the GPU, so at most three repainting lists may be pending:
    /// before a draw that repaints, the list of the draw that repainted three repaints earlier
    /// must have finished on the GPU (wait for its submission). Draws without a change write
    /// nothing and do not count. [`render_to`](Self::render_to) waits, so it needs no care.
    pub fn draw(&mut self, list: &mut CommandList, target: &Texture, desc: DrawDesc) -> Result<()> {
        // Nothing is laid out before the first update that reported a change.
        if self.page.revision() != 0 && self.painted != Some(self.page.revision()) {
            self.repaint()?;
        }
        let (staged, clear_atlas) = self.pending.to_record();
        self.gpu.record(
            list,
            target,
            [desc.x, desc.y],
            desc.clear,
            self.count,
            staged,
            clear_atlas,
        )?;
        self.pending.recorded();
        Ok(())
    }

    /// Draws into `target` now: its own command list, submitted and waited for.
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
            self.pending.list_lost();
            self.painted = None;
        }
        Ok(done?)
    }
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
        pending.masks.begin_frame();
        pending
            .masks
            .insert(key.clone(), &polygons, bounds, [0, 0])
            .unwrap();
        pending.staged = Some((36, pending.masks.segments.len()));
        key
    }

    #[test]
    fn a_recorded_repaint_keeps_its_masks() {
        let mut pending = Pending::new(64);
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
            pending.masks.get(&key).is_some(),
            "the atlas has the mask: kept"
        );
        assert!(!pending.masks.fresh);
    }

    #[test]
    fn a_repaint_that_was_never_recorded_makes_every_mask_again() {
        let mut pending = Pending::new(64);
        pending.recorded();
        // Its draw failed (or the caller never recorded it): the next repaint starts over.
        let key = paint_one_mask(&mut pending);
        pending.begin_repaint();
        assert!(pending.masks.get(&key).is_none());
        assert!(
            pending.masks.fresh,
            "the atlas is cleared at the next mask pass"
        );
        assert_eq!(pending.staged, None);
    }

    #[test]
    fn a_failed_repaint_forgets_its_masks() {
        let mut pending = Pending::new(64);
        pending.recorded();
        // The masks went into the cache, then the upload (or an atlas resize) failed.
        let key = paint_one_mask(&mut pending);
        pending.repaint_failed();
        assert!(pending.masks.get(&key).is_none());
        assert_eq!(pending.to_record(), (None, true));
    }

    #[test]
    fn a_lost_list_forgets_its_masks() {
        let mut pending = Pending::new(64);
        let key = paint_one_mask(&mut pending);
        pending.recorded();
        // The submission failed: it may or may not have run.
        pending.list_lost();
        assert!(pending.masks.get(&key).is_none());
        assert_eq!(pending.to_record(), (None, true));
        // The repaint that follows does not throw away what it makes itself.
        let key = paint_one_mask(&mut pending);
        assert!(pending.masks.get(&key).is_some());
    }
}
