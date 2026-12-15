//! `HtmlView`: a `Page` and the GPU painter that draws it into compushady textures.

use std::ops::{Deref, DerefMut};

use compushady::{CommandList, Device, Texture};

use crate::painter::gpu::Gpu;
use crate::painter::masks::MaskCache;
use crate::painter::{Warned, scene};
use crate::{Page, PageDesc, Result};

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

/// A page drawn by the GPU. It derefs to [`Page`] for the document, input and events.
pub struct HtmlView {
    page: Page,
    gpu: Gpu,
    masks: MaskCache,
    warned: Warned,
    instances: Vec<f32>,
    count: u32,
    /// The page revision the instances were built from.
    painted: Option<u64>,
    /// Instance and segment floats staged by the last repaint and not copied to the GPU yet.
    staged: Option<(usize, usize)>,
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
            masks: MaskCache::new(gpu.atlas_size()),
            gpu,
            warned: Warned::default(),
            instances: Vec::new(),
            count: 0,
            painted: None,
            staged: None,
        })
    }

    /// Paints the page again; makes the atlas empty or larger when the masks do not fit.
    fn repaint(&mut self) -> Result<()> {
        // A repaint whose segments never reached a command list (its `draw` failed): its masks
        // are in the cache but not in the atlas, so make every mask again.
        if self.staged.is_some() {
            let size = self.masks.size();
            self.masks.reset(size);
        }
        let mut just_reset = false;
        loop {
            self.masks.begin_frame();
            self.instances.clear();
            self.count = scene::build(
                &mut self.page,
                &mut self.masks,
                &mut self.warned,
                &mut self.instances,
            );
            if !self.masks.overflow {
                break;
            }
            // First make room by forgetting old masks; if an empty atlas is still too small,
            // grow it, up to the largest the device takes.
            let mut size = self.masks.size();
            if just_reset {
                let max = self.gpu.max_atlas_size();
                if size >= max {
                    // Nothing was staged: the instances refer to masks that are not there.
                    self.instances.clear();
                    self.count = 0;
                    self.masks.reset(size);
                    return Err(compushady::Error::Value(
                        "the page needs more glyph and path masks than the largest atlas holds"
                            .into(),
                    )
                    .into());
                }
                size = size.saturating_mul(2).min(max);
                self.gpu.resize_atlas(size)?;
            }
            self.masks.reset(size);
            just_reset = true;
        }
        self.gpu.upload(&self.instances, &self.masks.segments)?;
        self.staged = Some((self.instances.len(), self.masks.segments.len()));
        self.painted = Some(self.page.revision());
        Ok(())
    }

    /// Records the page into `list`, over `target`. Call `update` before; `list` must not be
    /// inside a render pass. With nothing changed since the last call this records the same
    /// draws again: no painting on the CPU, no buffer writes.
    ///
    /// `target` is a 2D render target in `R8G8B8A8_UNORM`, `B8G8R8A8_UNORM`, one of their sRGB
    /// variants, or `R16G16B16A16_FLOAT`. The page is blended over it with premultiplied alpha.
    pub fn draw(&mut self, list: &mut CommandList, target: &Texture, desc: DrawDesc) -> Result<()> {
        // Nothing is laid out before the first update that reported a change.
        if self.page.revision() != 0 && self.painted != Some(self.page.revision()) {
            self.repaint()?;
        }
        self.gpu.record(
            list,
            target,
            [desc.x, desc.y],
            desc.clear,
            self.count,
            self.staged,
            self.masks.fresh,
        )?;
        // Recorded: the copies and the atlas clear are in `list` now.
        self.staged = None;
        self.masks.fresh = false;
        Ok(())
    }

    /// Draws into `target` now: its own command list, submitted and waited for.
    pub fn render_to(&mut self, target: &Texture, desc: DrawDesc) -> Result<()> {
        let device = self.gpu.device().clone();
        let mut list = device.create_command_list()?;
        self.draw(&mut list, target, desc)?;
        device.submit(list)?.wait()?;
        Ok(())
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
