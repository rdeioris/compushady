//! CAMetalLayer swapchain (port of the legacy `metal_Swapchain`): `present` blits a texture
//! into the next drawable. The window handle can be an `NSView` (a layer is attached to it) or,
//! as the legacy Python module passed it, a `CAMetalLayer` itself.

use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{msg_send, ClassType};
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::RawWindowHandle;

use super::resource::MetalResource;
use super::{Gpu, mtl_format};
use crate::backend::{ResourceImpl, SwapchainImpl};
use crate::types::SwapchainDesc;
use crate::{Error, Format, Result};

pub struct MetalSwapchain {
    gpu: Arc<Gpu>,
    layer: Retained<CAMetalLayer>,
    format: MTLPixelFormat,
    lock: Mutex<()>,
    convert: Mutex<Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    /// `COMPUSHADY_METAL_SHOT`: a copy of the last presented drawable (testing aid).
    shot: Mutex<Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u32, u32)>>,
}

unsafe impl Send for MetalSwapchain {}
unsafe impl Sync for MetalSwapchain {}

/// The CAMetalLayer pixel format for a wanted format: the format itself when a layer can display
/// it, else BGRA8 (sRGB-ness kept); `present` then converts with a draw.
fn layer_format(f: Format) -> MTLPixelFormat {
    match f {
        Format::B8G8R8A8_UNORM | Format::B8G8R8A8_UNORM_SRGB | Format::R16G16B16A16_FLOAT | Format::R10G10B10A2_UNORM => mtl_format(f).unwrap(),
        Format::R8G8B8A8_UNORM_SRGB => MTLPixelFormat::BGRA8Unorm_sRGB,
        _ => MTLPixelFormat::BGRA8Unorm,
    }
}

/// Copies a float-readable texture into a drawable of another format (a blit cannot convert).
const CONVERT_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;
struct Out { float4 position [[position]]; };
vertex Out compushady_vs(uint id [[vertex_id]]) {
    float2 uv = float2((id << 1) & 2, id & 2);
    Out o;
    o.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return o;
}
fragment float4 compushady_fs(Out in [[stage_in]], texture2d<float, access::read> src [[texture(0)]], constant uint2& offset [[buffer(0)]]) {
    uint2 p = uint2(in.position.xy) - offset;
    return src.read(p);
}
"#;

impl MetalSwapchain {
    pub unsafe fn new(gpu: Arc<Gpu>, window: RawWindowHandle, desc: &SwapchainDesc) -> Result<Self> {
        let format = layer_format(desc.format);
        let ptr = match window {
            RawWindowHandle::AppKit(h) => h.ns_view.as_ptr(),
            RawWindowHandle::UiKit(h) => h.ui_view.as_ptr(),
            _ => return Err(Error::Unsupported("the metal backend presents to AppKit/UIKit views or CAMetalLayers".into())),
        };
        let object: &AnyObject = unsafe { &*(ptr as *const AnyObject) };
        let is_layer: bool = unsafe { msg_send![object, isKindOfClass: CAMetalLayer::class()] };
        let layer: Retained<CAMetalLayer> = if is_layer {
            // The legacy flow: a CAMetalLayer made by the host.
            unsafe { Retained::retain(ptr as *mut CAMetalLayer) }.ok_or_else(|| Error::Value("invalid CAMetalLayer".into()))?
        } else {
            // An NSView/UIView: back it with a new CAMetalLayer.
            let layer = CAMetalLayer::new();
            unsafe {
                let _: () = msg_send![object, setWantsLayer: true];
                let _: () = msg_send![object, setLayer: &*layer];
                let scale: f64 = {
                    let window: *mut AnyObject = msg_send![object, window];
                    if window.is_null() { 1.0 } else { msg_send![&*window, backingScaleFactor] }
                };
                layer.setContentsScale(scale);
            }
            layer
        };
        layer.setDevice(Some(&gpu.device));
        layer.setPixelFormat(format);
        layer.setFramebufferOnly(false);
        if desc.width > 0 && desc.height > 0 {
            layer.setDrawableSize(objc2_foundation::NSSize { width: desc.width as f64, height: desc.height as f64 });
        } else {
            let bounds = layer.bounds();
            let scale = layer.contentsScale();
            if bounds.size.width > 0.0 {
                layer.setDrawableSize(objc2_foundation::NSSize { width: bounds.size.width * scale, height: bounds.size.height * scale });
            }
        }
        layer.setMaximumDrawableCount(desc.num_buffers.clamp(2, 3) as usize);
        Ok(Self { gpu, layer, format, lock: Mutex::new(()), convert: Mutex::new(None), shot: Mutex::new(None) })
    }
}

impl MetalSwapchain {
    fn convert_pipeline(&self) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
        let mut cached = self.convert.lock().unwrap();
        if let Some(p) = cached.as_ref() {
            return Ok(p.clone());
        }
        let library = self
            .gpu
            .device
            .newLibraryWithSource_options_error(&objc2_foundation::NSString::from_str(CONVERT_MSL), None)
            .map_err(|e| Error::Backend(format!("swapchain conversion shader: {}", e.localizedDescription())))?;
        let vs = library.newFunctionWithName(&objc2_foundation::NSString::from_str("compushady_vs"));
        let fs = library.newFunctionWithName(&objc2_foundation::NSString::from_str("compushady_fs"));
        let desc = MTLRenderPipelineDescriptor::new();
        desc.setVertexFunction(vs.as_deref());
        desc.setFragmentFunction(fs.as_deref());
        unsafe { desc.colorAttachments().objectAtIndexedSubscript(0) }.setPixelFormat(self.format);
        let pipeline = self
            .gpu
            .device
            .newRenderPipelineStateWithDescriptor_error(&desc)
            .map_err(|e| Error::Backend(format!("swapchain conversion pipeline: {}", e.localizedDescription())))?;
        *cached = Some(pipeline.clone());
        Ok(pipeline)
    }
}

impl SwapchainImpl for MetalSwapchain {
    fn size(&self) -> (u32, u32) {
        let s = self.layer.drawableSize();
        (s.width as u32, s.height as u32)
    }

    fn present(&self, texture: &dyn ResourceImpl, x: u32, y: u32) -> Result<()> {
        let src = texture.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Texture object".into()))?;
        let (Some(t), Some(src_texture)) = (src.info().texture, src.texture.as_ref()) else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let same_format = mtl_format(t.format) == Some(self.format);
        let convert = if same_format {
            None
        } else {
            let name = t.format.name().unwrap_or("?");
            if name.ends_with("UINT") || name.ends_with("SINT") || t.format.is_depth() {
                return Err(Error::Value(format!("texture format {name} cannot be presented (integer/depth)")));
            }
            Some(self.convert_pipeline()?)
        };
        let _guard = self.lock.lock().unwrap();
        let drawable: Retained<ProtocolObject<dyn CAMetalDrawable>> =
            self.layer.nextDrawable().ok_or_else(|| Error::Backend("no drawable available".into()))?;
        let target = drawable.texture();
        let (w, h) = (target.width() as u32, target.height() as u32);
        let x = x.min(w.saturating_sub(1));
        let y = y.min(h.saturating_sub(1));
        let width = t.width.min(w - x);
        let height = t.height.min(h - y);
        self.gpu.submit(|cb| {
            if let Some(pipeline) = &convert {
                let pass = MTLRenderPassDescriptor::new();
                let attachment = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
                attachment.setTexture(Some(&target));
                attachment.setLoadAction(MTLLoadAction::Load);
                attachment.setStoreAction(MTLStoreAction::Store);
                let enc = cb.renderCommandEncoderWithDescriptor(&pass).ok_or_else(|| Error::Backend("unable to create a Metal render encoder".into()))?;
                // After the command lists' work on heap-placed (untracked) textures.
                enc.waitForFence_beforeStages(&self.gpu.queues[crate::stamps::MAIN].fence, MTLRenderStages::Fragment);
                enc.setRenderPipelineState(pipeline);
                enc.setViewport(MTLViewport { originX: x as f64, originY: y as f64, width: width as f64, height: height as f64, znear: 0.0, zfar: 1.0 });
                let offset = [x, y];
                unsafe {
                    enc.setFragmentTexture_atIndex(Some(src_texture), 0);
                    enc.setFragmentBytes_length_atIndex(std::ptr::NonNull::new(offset.as_ptr() as *mut _).unwrap(), 8, 0);
                    enc.drawPrimitives_vertexStart_vertexCount(MTLPrimitiveType::Triangle, 0, 3);
                }
                // Later list work on the texture waits for this read.
                enc.updateFence_afterStages(&self.gpu.queues[crate::stamps::MAIN].fence, MTLRenderStages::Fragment);
                enc.endEncoding();
            } else {
                let blit = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
                // After the command lists' work on heap-placed (untracked) textures.
                blit.waitForFence(&self.gpu.queues[crate::stamps::MAIN].fence);
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        src_texture,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: width as usize, height: height as usize, depth: 1 },
                        &target,
                        0,
                        0,
                        MTLOrigin { x: x as usize, y: y as usize, z: 0 },
                    );
                }
                // Later list work on the texture waits for this read.
                blit.updateFence(&self.gpu.queues[crate::stamps::MAIN].fence);
                blit.endEncoding();
            }
            if std::env::var_os("COMPUSHADY_METAL_SHOT").is_some() && self.format == MTLPixelFormat::BGRA8Unorm {
                let (w, h) = (target.width(), target.height());
                let mut shot = self.shot.lock().unwrap();
                if shot.as_ref().is_none_or(|(_, sw, sh)| (*sw as usize, *sh as usize) != (w, h)) {
                    *shot = self.gpu.device.newBufferWithLength_options(w * h * 4, MTLResourceOptions::StorageModeShared).map(|b| (b, w as u32, h as u32));
                }
                if let Some((buffer, _, _)) = shot.as_ref() {
                    let blit = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
                    unsafe {
                        blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toBuffer_destinationOffset_destinationBytesPerRow_destinationBytesPerImage(
                            &target,
                            0,
                            0,
                            MTLOrigin { x: 0, y: 0, z: 0 },
                            MTLSize { width: w, height: h, depth: 1 },
                            buffer,
                            0,
                            w * 4,
                            w * h * 4,
                        );
                    }
                    blit.endEncoding();
                }
            }
            cb.presentDrawable(ProtocolObject::from_ref(&*drawable));
            Ok(())
        })
    }
}

/// A CAMetalLayer backing `window_or_view` (an NSWindow: its content view; or an NSView),
/// returned retained (+1) for the caller. NULL when the object is neither.
///
/// # Safety
/// `window_or_view` must be a live NSWindow or NSView, used on the main thread.
pub unsafe fn create_metal_layer(window_or_view: *mut std::ffi::c_void) -> *mut std::ffi::c_void {
    if window_or_view.is_null() {
        return std::ptr::null_mut();
    }
    let object: &AnyObject = unsafe { &*(window_or_view as *const AnyObject) };
    let view: *mut AnyObject = if unsafe { msg_send![object, respondsToSelector: objc2::sel!(contentView)] } {
        unsafe { msg_send![object, contentView] }
    } else {
        window_or_view as *mut AnyObject
    };
    if view.is_null() {
        return std::ptr::null_mut();
    }
    let layer = CAMetalLayer::new();
    unsafe {
        // As the legacy module: the layer covers the view at scale 1, so the drawable has the
        // window's size in points (what legacy programs size their textures to).
        let frame: objc2_foundation::NSRect = msg_send![&*view, frame];
        layer.setFrame(frame);
        let _: () = msg_send![&*view, setWantsLayer: true];
        let _: () = msg_send![&*view, setLayer: &*layer];
    }
    layer.setDrawableSize(layer.bounds().size);
    Retained::into_raw(layer) as *mut std::ffi::c_void
}

impl Drop for MetalSwapchain {
    fn drop(&mut self) {
        let (Ok(path), Some((buffer, w, h))) = (std::env::var("COMPUSHADY_METAL_SHOT"), self.shot.get_mut().unwrap().take()) else { return };
        let (w, h) = (w as usize, h as usize);
        let bgra = unsafe { std::slice::from_raw_parts(buffer.contents().as_ptr() as *const u8, w * h * 4) };
        let mut out = format!("P6\n{w} {h}\n255\n").into_bytes();
        for px in bgra.chunks_exact(4) {
            out.extend_from_slice(&[px[2], px[1], px[0]]);
        }
        if let Err(e) = std::fs::write(&path, out) {
            log::warn!("compushady: unable to save {path}: {e}");
        }
    }
}
