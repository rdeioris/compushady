//! The page drawn on the CPU by vello_cpu: what tests compare the GPU painter against.

use anyrender::ImageRenderer;
use anyrender_vello_cpu::VelloCpuImageRenderer;

use crate::html::Page;

impl Page {
    /// The page as of the last `update`: `width * height * 4` bytes of RGBA8 with
    /// premultiplied alpha, rows top to bottom.
    pub fn render_reference(&mut self) -> Vec<u8> {
        let (width, height) = (self.desc.width, self.desc.height);
        let mut buffer = vec![0u8; width as usize * height as usize * 4];
        let mut renderer = VelloCpuImageRenderer::new(width, height);
        renderer.render(|scene| self.paint(scene), &mut buffer);
        buffer
    }
}
