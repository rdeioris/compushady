//! CAMetalLayer swapchain (port of the legacy `metal_Swapchain`): `present` blits a texture
//! into the next drawable; `acquire` gives the next drawable's texture, which
//! `present_acquired` presents. The window handle can be an `NSView` (a layer is attached to it) or,
//! as the legacy Python module passed it, a `CAMetalLayer` itself.

use std::ptr::NonNull;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2::{msg_send, ClassType};
use objc2_metal::*;
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use raw_window_handle::RawWindowHandle;

use super::resource::MetalResource;
use super::{Gpu, mtl_format};
use crate::backend::{AcquiredImage, ResourceImpl, SwapchainImpl, unlisted_pair};
use crate::types::{ColorSpace, DisplayInfo, HdrMetadata, PresentMode, SwapchainDesc};
use crate::{Error, Format, Result};

pub struct MetalSwapchain {
    gpu: Arc<Gpu>,
    layer: Retained<CAMetalLayer>,
    format: MTLPixelFormat,
    /// The compushady name of the layer's format.
    named: Format,
    color_space: ColorSpace,
    present_mode: PresentMode,
    /// The NSView or CAMetalLayer the swapchain was made on (not retained: the caller keeps
    /// it alive), to find its screen.
    target: *mut AnyObject,
    appkit: bool,
    lock: Mutex<()>,
    convert: Mutex<Option<Retained<ProtocolObject<dyn MTLRenderPipelineState>>>>,
    /// `COMPUSHADY_METAL_SHOT`: a copy of the last presented drawable (testing aid).
    shot: Mutex<Option<(Retained<ProtocolObject<dyn MTLBuffer>>, u32, u32)>>,
    drawables: Mutex<Drawables>,
    /// With a frame latency.
    pacing: Option<(u64, Arc<Pacing>)>,
}

/// Counts the frames presented and those the display is done with.
#[derive(Default)]
struct Pacing {
    /// The number of the last frame presented, and of the last one shown (or dropped).
    frames: Mutex<(u64, u64)>,
    shown: Condvar,
}

impl Pacing {
    /// Number the drawable about to be presented, and hear of it when it has been shown. By
    /// number: a frame Metal never reports is settled by the next one it does.
    fn presenting(self: &Arc<Self>, drawable: &ProtocolObject<dyn CAMetalDrawable>) {
        let number = {
            let mut f = self.frames.lock().unwrap_or_else(|e| e.into_inner());
            f.0 += 1;
            f.0
        };
        let pacing = self.clone();
        let block = RcBlock::new(move |_: NonNull<ProtocolObject<dyn MTLDrawable>>| {
            let mut f = pacing.frames.lock().unwrap_or_else(|e| e.into_inner());
            f.1 = f.1.max(number);
            pacing.shown.notify_all();
        });
        // SAFETY: a valid block, which Metal copies.
        unsafe { drawable.addPresentedHandler(RcBlock::as_ptr(&block)) };
    }

    /// Wait until fewer than `latency` frames are on their way.
    fn wait(&self, latency: u64, timeout: Duration) -> bool {
        let end = Instant::now().checked_add(timeout);
        let mut f = self.frames.lock().unwrap_or_else(|e| e.into_inner());
        while f.0 - f.1 >= latency {
            let left = end.map_or(Duration::from_secs(3600), |end| end.saturating_duration_since(Instant::now()));
            if left.is_zero() {
                return false;
            }
            f = self.shown.wait_timeout(f, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        true
    }
}

/// Drawables tell when they were shown (`-[MTLDrawable addPresentedHandler:]`).
pub fn frame_pacing() -> bool {
    objc2::available!(macos = 10.15.4, ios = 10.3, tvos = 10.2, visionos = 1.0)
}

/// What `acquire` gave.
#[derive(Default)]
struct Drawables {
    /// The drawable acquired, until `present_acquired`.
    acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    /// The textures given for the layer's drawables (by their MTLTexture), while someone
    /// holds them: the layer hands the same few textures out again.
    textures: Vec<(usize, Weak<MetalResource>)>,
    /// Counts the changes of the drawable size.
    generation: u64,
    size: (u32, u32),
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

fn target_of(window: RawWindowHandle) -> Result<(*mut AnyObject, bool)> {
    match window {
        RawWindowHandle::AppKit(h) => Ok((h.ns_view.as_ptr() as *mut AnyObject, true)),
        RawWindowHandle::UiKit(h) => Ok((h.ui_view.as_ptr() as *mut AnyObject, false)),
        _ => Err(Error::Unsupported("the metal backend presents to AppKit/UIKit views or CAMetalLayers".into())),
    }
}

/// (potential, current) extended dynamic range of the screen showing an NSView, or of the main
/// screen for a bare CAMetalLayer or a view without a window: how many times brighter than SDR
/// white the screen can go, and goes now. `None` off macOS.
#[cfg(target_os = "macos")]
unsafe fn headroom(target: *mut AnyObject, appkit: bool) -> Option<(f64, f64)> {
    if !appkit || target.is_null() {
        return None;
    }
    unsafe {
        let object: &AnyObject = &*target;
        let mut screen: *mut AnyObject = std::ptr::null_mut();
        if msg_send![object, respondsToSelector: objc2::sel!(window)] {
            let window: *mut AnyObject = msg_send![object, window];
            if !window.is_null() {
                screen = msg_send![&*window, screen];
            }
        }
        if screen.is_null() {
            let class = objc2::runtime::AnyClass::get(c"NSScreen")?;
            screen = msg_send![class, mainScreen];
        }
        if screen.is_null() {
            return None;
        }
        let potential: f64 = msg_send![&*screen, maximumPotentialExtendedDynamicRangeColorComponentValue];
        let current: f64 = msg_send![&*screen, maximumExtendedDynamicRangeColorComponentValue];
        Some((potential, current))
    }
}

#[cfg(not(target_os = "macos"))]
unsafe fn headroom(_target: *mut AnyObject, _appkit: bool) -> Option<(f64, f64)> {
    None
}

/// The layer formats in sRGB; the HDR pairs when the screen has extended dynamic range.
pub unsafe fn surface_formats(window: RawWindowHandle) -> Result<Vec<(Format, ColorSpace)>> {
    let (target, appkit) = target_of(window)?;
    let mut pairs = vec![(Format::B8G8R8A8_UNORM, ColorSpace::Srgb), (Format::B8G8R8A8_UNORM_SRGB, ColorSpace::Srgb), (Format::R10G10B10A2_UNORM, ColorSpace::Srgb)];
    if unsafe { headroom(target, appkit) }.is_some_and(|(potential, _)| potential > 1.0) {
        pairs.extend([(Format::R16G16B16A16_FLOAT, ColorSpace::ScRgbLinear), (Format::R10G10B10A2_UNORM, ColorSpace::Hdr10Pq), (Format::R16G16B16A16_FLOAT, ColorSpace::Hdr10Pq)]);
    }
    Ok(pairs)
}

/// A CAMetalLayer waits for the display unless `displaySyncEnabled` is off, which only macOS
/// has; there is no mailbox.
pub fn surface_present_modes() -> Vec<PresentMode> {
    if cfg!(target_os = "macos") { vec![PresentMode::Vsync, PresentMode::Immediate] } else { vec![PresentMode::Vsync] }
}

/// The layer shows its values in `space`.
fn set_color_space(layer: &CAMetalLayer, space: ColorSpace) -> Result<()> {
    use objc2_core_graphics::{CGColorSpace, kCGColorSpaceExtendedLinearSRGB, kCGColorSpaceITUR_2100_PQ, kCGColorSpaceSRGB};
    let name = unsafe {
        match space {
            ColorSpace::Srgb => kCGColorSpaceSRGB,
            ColorSpace::ScRgbLinear => kCGColorSpaceExtendedLinearSRGB,
            ColorSpace::Hdr10Pq => kCGColorSpaceITUR_2100_PQ,
        }
    };
    let cg = CGColorSpace::with_name(Some(name)).ok_or_else(|| Error::Backend(format!("no {} CGColorSpace", space.name())))?;
    #[allow(unused_unsafe)]
    unsafe {
        layer.setColorspace(Some(&cg));
        #[cfg(target_os = "macos")]
        layer.setWantsExtendedDynamicRangeContent(space.is_hdr());
    }
    Ok(())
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
        let (target, appkit) = target_of(window)?;
        let ptr = target as *mut std::ffi::c_void;
        if let Some(space) = desc.color_space {
            if !unsafe { surface_formats(window)? }.contains(&(desc.format, space)) {
                return Err(unlisted_pair(desc.format, space));
            }
        }
        if !surface_present_modes().contains(&desc.present_mode) {
            return Err(crate::backend::unlisted_mode(desc.present_mode));
        }
        // What the layer holds, when it is not the format asked for.
        let named = if mtl_format(desc.format) == Some(format) {
            desc.format
        } else if format == MTLPixelFormat::BGRA8Unorm_sRGB {
            Format::B8G8R8A8_UNORM_SRGB
        } else {
            Format::B8G8R8A8_UNORM
        };
        let object: &AnyObject = unsafe { &*(ptr as *const AnyObject) };
        let is_layer: bool = unsafe { msg_send![object, isKindOfClass: CAMetalLayer::class()] };
        let layer: Retained<CAMetalLayer> = if is_layer {
            // The legacy flow: a CAMetalLayer made by the host.
            unsafe { Retained::retain(ptr as *mut CAMetalLayer) }.ok_or_else(|| Error::Value("invalid CAMetalLayer".into()))?
        } else if !appkit {
            // A UIView: its own layer, which its class makes a CAMetalLayer (`layerClass`). A
            // UIView has no `setWantsLayer:`/`setLayer:` (AppKit's), and its layer is the view's
            // to size and scale: the host sets `contentsScale` from its screen.
            let layer: *mut AnyObject = unsafe { msg_send![object, layer] };
            let is_metal: bool = !layer.is_null() && unsafe { msg_send![&*layer, isKindOfClass: CAMetalLayer::class()] };
            if !is_metal {
                return Err(Error::Value("a UIView's layer must be a CAMetalLayer (override layerClass)".into()));
            }
            unsafe { Retained::retain(layer as *mut CAMetalLayer) }.ok_or_else(|| Error::Value("invalid CAMetalLayer".into()))?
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
        // Without a colour space the layer is left as it is, as before.
        if let Some(space) = desc.color_space {
            set_color_space(&layer, space)?;
        }
        let color_space = desc.color_space.unwrap_or_default();
        // With vsync the layer is left as it is (synced, unless the host made it otherwise).
        #[cfg(target_os = "macos")]
        if desc.present_mode == PresentMode::Immediate {
            let _: () = unsafe { msg_send![&*layer, setDisplaySyncEnabled: false] };
        }
        Ok(Self { gpu, layer, format, named, color_space, present_mode: desc.present_mode, target, appkit, lock: Mutex::new(()), convert: Mutex::new(None), shot: Mutex::new(None), drawables: Mutex::default(), pacing: desc.frame_latency.map(|n| (n as u64, Arc::default())) })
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
    fn format(&self) -> Format {
        self.named
    }

    fn color_space(&self) -> ColorSpace {
        self.color_space
    }

    fn present_mode(&self) -> PresentMode {
        self.present_mode
    }

    fn display_info(&self) -> DisplayInfo {
        // macOS reports headroom over SDR white, not nits.
        match unsafe { headroom(self.target, self.appkit) } {
            Some((potential, current)) => DisplayInfo { hdr: potential > 1.0, edr_headroom: Some(current as f32), ..Default::default() },
            None => DisplayInfo::default(),
        }
    }

    #[cfg(target_os = "macos")]
    fn set_hdr_metadata(&self, m: &HdrMetadata) -> Result<()> {
        if self.color_space != ColorSpace::Hdr10Pq {
            // scRGB values are linear already: the system needs no description of them.
            return Ok(());
        }
        // The HEVC SEI payloads: mastering display colour volume (G, B, R, white in 1/50000,
        // luminances in 1/10000 nit) and content light level (nits), big endian.
        let mut display = Vec::with_capacity(24);
        for xy in [m.green, m.blue, m.red, m.white] {
            for v in xy {
                display.extend_from_slice(&((v * 50000.0) as u16).to_be_bytes());
            }
        }
        display.extend_from_slice(&((m.max_mastering_luminance * 10000.0) as u32).to_be_bytes());
        display.extend_from_slice(&((m.min_mastering_luminance * 10000.0) as u32).to_be_bytes());
        let mut content = Vec::with_capacity(4);
        content.extend_from_slice(&(m.max_content_light_level as u16).to_be_bytes());
        content.extend_from_slice(&(m.max_frame_average_light_level as u16).to_be_bytes());
        let (display, content) = (objc2_foundation::NSData::with_bytes(&display), objc2_foundation::NSData::with_bytes(&content));
        #[allow(unused_unsafe)]
        unsafe {
            // 100 nits: the luminance PQ content takes SDR white for
            let metadata = objc2_quartz_core::CAEDRMetadata::HDR10MetadataWithDisplayInfo_contentInfo_opticalOutputScale(Some(&display), Some(&content), 100.0);
            self.layer.setEDRMetadata(Some(&metadata));
        }
        Ok(())
    }

    fn size(&self) -> (u32, u32) {
        let s = self.layer.drawableSize();
        (s.width as u32, s.height as u32)
    }

    /// A CAMetalLayer's drawables keep the size they were given (only an MTKView's layer
    /// follows its view): the next drawable has the window's new size.
    fn set_size(&self, width: u32, height: u32) {
        if width > 0 && height > 0 && self.size() != (width, height) {
            self.layer.setDrawableSize(objc2_foundation::NSSize { width: width as f64, height: height as f64 });
        }
    }

    fn wait_frame(&self, timeout: Duration) -> Result<bool> {
        match &self.pacing {
            Some((latency, p)) => Ok(p.wait(*latency, timeout)),
            None => Err(Error::Value("the swapchain was created without SwapchainDesc::frame_latency".into())),
        }
    }

    fn acquire(&self) -> Result<AcquiredImage> {
        let mut d = self.drawables.lock().unwrap();
        let drawable: Retained<ProtocolObject<dyn CAMetalDrawable>> =
            self.layer.nextDrawable().ok_or_else(|| Error::Backend("no drawable available".into()))?;
        let texture = drawable.texture();
        let size = (texture.width() as u32, texture.height() as u32);
        if size != d.size {
            d.size = size;
            d.generation += 1;
            d.textures.clear();
        }
        d.textures.retain(|(_, t)| t.strong_count() > 0);
        let key = Retained::as_ptr(&texture) as *const _ as *const u8 as usize;
        let desc = crate::TextureDesc::d2(size.0, size.1, self.named);
        let image = match d.textures.iter().find(|(k, _)| *k == key).and_then(|(_, t)| t.upgrade()) {
            Some(t) => t,
            None => {
                let t = Arc::new(MetalResource::wrap_drawable(self.gpu.clone(), texture, &desc));
                d.textures.push((key, Arc::downgrade(&t)));
                t
            }
        };
        let index = d.textures.iter().position(|(k, _)| *k == key).unwrap_or(0) as u32;
        d.acquired = Some(drawable);
        Ok(AcquiredImage { index, generation: d.generation, image, desc })
    }

    fn present_acquired(&self) -> Result<()> {
        let drawable = self.drawables.lock().unwrap().acquired.take().ok_or_else(|| Error::Value("no drawable is acquired".into()))?;
        // A command buffer of its own, after the lists that drew it on the same queue.
        self.gpu.submit(|cb| {
            if let Some((_, p)) = &self.pacing {
                p.presenting(&drawable);
            }
            cb.presentDrawable(ProtocolObject::from_ref(&*drawable));
            Ok(())
        })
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
            if let Some((_, p)) = &self.pacing {
                p.presenting(&drawable);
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
