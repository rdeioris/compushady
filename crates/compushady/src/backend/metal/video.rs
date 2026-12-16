//! H.264 encoding through VideoToolbox (a hardware `VTCompressionSession`).
//!
//! Metal has no video encoder, and compushady's NV12 texture is two textures (Y as R8Unorm, UV
//! as RG8Unorm). Each picture is blitted, on the main queue after the work so far (as the
//! swapchain's present), into the two planes of an IOSurface-backed 4:2:0 pixel buffer the
//! encoder owns (Metal textures of its planes from a `CVMetalTextureCache`), then encoded.
//! `VTCompressionSessionCompleteFrames` makes VideoToolbox emit the frame before `encode`
//! returns (6 ms a 1080p frame on an M2 Pro). Its output is AVCC (length-prefixed NAL units, SPS and PPS in the format
//! description), rewritten as Annex B.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_core_foundation::{CFBoolean, CFDictionary, CFNumber, CFRetained, CFString, CFType};
use objc2_core_media::*;
use objc2_core_video::*;
use objc2_metal::*;
use objc2_video_toolbox::*;

use super::Gpu;
use super::resource::MetalResource;
use crate::backend::{ResourceImpl, VideoEncoderImpl};
use crate::{Error, Plane, Result, VideoCodec, VideoEncoderDesc};

/// What the output callback hands to `encode`: the frame's sample, or the failure.
type Slot = Mutex<Option<std::result::Result<CFRetained<CMSampleBuffer>, i32>>>;

/// VideoToolbox's output callback: keeps the frame's sample for `encode`.
unsafe extern "C-unwind" fn output(refcon: *mut c_void, _frame: *mut c_void, status: i32, _flags: VTEncodeInfoFlags, sample: *mut CMSampleBuffer) {
    // SAFETY: `refcon` is the encoder's `Slot`, which outlives the session.
    let slot = unsafe { &*(refcon as *const Slot) };
    let result = match NonNull::new(sample) {
        Some(s) if status == 0 => Ok(unsafe { CFRetained::retain(s) }),
        _ => Err(if status != 0 { status } else { 1 }),
    };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
}

/// A pixel buffer plane as a Metal texture (the CoreVideo wrapper keeps it valid).
type PlaneTexture = (CFRetained<CVMetalTexture>, Retained<ProtocolObject<dyn MTLTexture>>);

pub(super) fn vt_error(what: &str, status: i32) -> Error {
    Error::Backend(format!("{what} (VideoToolbox status {status})"))
}

pub struct MetalVideoEncoder {
    gpu: Arc<Gpu>,
    desc: VideoEncoderDesc,
    session: CFRetained<VTCompressionSession>,
    /// The picture VideoToolbox reads, and Metal textures of its two planes.
    pixels: CFRetained<CVPixelBuffer>,
    _cache: CFRetained<CVMetalTextureCache>,
    _planes: [CFRetained<CVMetalTexture>; 2],
    y: Retained<ProtocolObject<dyn MTLTexture>>,
    uv: Retained<ProtocolObject<dyn MTLTexture>>,
    /// Boxed: its address is the callback's refcon.
    slot: Box<Slot>,
    /// Frames submitted (the next presentation time, in frames).
    frames: Mutex<i64>,
}

// VideoToolbox sessions and CoreVideo buffers are thread safe for use from one thread at a
// time; `encode` is serialized by `frames`.
unsafe impl Send for MetalVideoEncoder {}
unsafe impl Sync for MetalVideoEncoder {}

fn set(session: &VTCompressionSession, key: &CFString, value: &CFType) -> i32 {
    unsafe { VTSessionSetProperty(session.as_ref(), key, Some(value)) }
}

impl MetalVideoEncoder {
    pub fn new(gpu: Arc<Gpu>, desc: &VideoEncoderDesc) -> Result<Self> {
        let VideoCodec::H264 = desc.codec;
        let (w, h) = (desc.width, desc.height);
        unsafe {
            // The hardware encoder or nothing: a software fallback would not keep up.
            let spec = CFDictionary::<CFString, CFType>::from_slices(&[kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder], &[CFBoolean::new(true).as_ref()]);
            let slot: Box<Slot> = Box::new(Mutex::new(None));
            let mut session: *mut VTCompressionSession = std::ptr::null_mut();
            let status = VTCompressionSession::create(
                None,
                w as i32,
                h as i32,
                kCMVideoCodecType_H264,
                Some(spec.as_opaque()),
                None,
                None,
                Some(output),
                &*slot as *const Slot as *mut c_void,
                NonNull::from(&mut session),
            );
            let session = match NonNull::new(session) {
                Some(s) if status == 0 => CFRetained::from_raw(s),
                _ => return Err(Error::Unsupported(format!("a {w}x{h} hardware H.264 encoder (VideoToolbox status {status})"))),
            };
            let invalidate = |e: Error| {
                session.invalidate();
                e
            };
            let bitrate = CFNumber::new_i64(desc.bitrate.min(i64::MAX as u64) as i64);
            let gop = CFNumber::new_i32(desc.gop.min(i32::MAX as u32) as i32);
            let fps = CFNumber::new_i32(desc.fps.min(i32::MAX as u32) as i32);
            let properties: [(&CFString, &CFType, bool); 6] = [
                // Not "real time": that mode paces the encoder (11.5 ms a 1080p frame on an M2 Pro,
                // 6.2 ms without), and `complete_frames` already gets each frame out at once.
                (kVTCompressionPropertyKey_RealTime, CFBoolean::new(false).as_ref(), false),
                // One picture in, one access unit out.
                (kVTCompressionPropertyKey_AllowFrameReordering, CFBoolean::new(false).as_ref(), true),
                (kVTCompressionPropertyKey_ProfileLevel, kVTProfileLevel_H264_High_AutoLevel.as_ref(), true),
                (kVTCompressionPropertyKey_AverageBitRate, bitrate.as_ref(), true),
                // The core places IDR frames (`encode`'s `idr`); VideoToolbox's own cadence matches.
                (kVTCompressionPropertyKey_MaxKeyFrameInterval, gop.as_ref(), false),
                (kVTCompressionPropertyKey_ExpectedFrameRate, fps.as_ref(), false),
            ];
            for (key, value, required) in properties {
                let status = set(&session, key, value);
                if status != 0 && required {
                    return Err(invalidate(vt_error(&format!("unable to set {key}"), status)));
                }
            }
            // Peaks up to twice the average over a second (as Vulkan's VBR). The average is a
            // ceiling more than a target: easy content gets fewer bits.
            let peak_bytes = CFNumber::new_i64((desc.bitrate.saturating_mul(2) / 8).min(i64::MAX as u64) as i64);
            let limits = objc2_core_foundation::CFArray::<CFNumber>::from_retained_objects(&[peak_bytes, CFNumber::new_f64(1.0)]);
            let _ = set(&session, kVTCompressionPropertyKey_DataRateLimits, limits.as_ref());
            let status = session.prepare_to_encode_frames();
            if status != 0 {
                return Err(invalidate(vt_error("unable to prepare the H.264 encoder", status)));
            }

            // The picture: IOSurface-backed NV12 (video range) Metal can write.
            let empty = CFDictionary::<CFString, CFType>::from_slices(&[], &[]);
            let attrs = CFDictionary::<CFString, CFType>::from_slices(&[kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey], &[empty.as_ref(), CFBoolean::new(true).as_ref()]);
            let mut pixels: *mut CVPixelBuffer = std::ptr::null_mut();
            let status = CVPixelBufferCreate(None, w as usize, h as usize, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, Some(attrs.as_opaque()), NonNull::from(&mut pixels));
            let pixels = match NonNull::new(pixels) {
                Some(p) if status == 0 => CFRetained::from_raw(p),
                _ => return Err(invalidate(vt_error("unable to create the encoder's pixel buffer", status))),
            };
            let mut cache: *mut CVMetalTextureCache = std::ptr::null_mut();
            let status = CVMetalTextureCache::create(None, None, &gpu.device, None, NonNull::from(&mut cache));
            let cache = match NonNull::new(cache) {
                Some(c) if status == 0 => CFRetained::from_raw(c),
                _ => return Err(invalidate(vt_error("unable to create a Metal texture cache", status))),
            };
            let plane = |index: usize, format: MTLPixelFormat, pw: u32, ph: u32| -> Result<PlaneTexture> {
                let mut t: *mut CVMetalTexture = std::ptr::null_mut();
                let status = CVMetalTextureCache::create_texture_from_image(None, &cache, &pixels, None, format, pw as usize, ph as usize, index, NonNull::from(&mut t));
                let t = match NonNull::new(t) {
                    Some(t) if status == 0 => CFRetained::from_raw(t),
                    _ => return Err(vt_error("unable to wrap the encoder's pixel buffer for Metal", status)),
                };
                let texture = CVMetalTextureGetTexture(&t).ok_or_else(|| Error::Backend("unable to wrap the encoder's pixel buffer for Metal".into()))?;
                Ok((t, texture))
            };
            let (y_ref, y) = plane(0, MTLPixelFormat::R8Unorm, w, h).map_err(invalidate)?;
            let (uv_ref, uv) = plane(1, MTLPixelFormat::RG8Unorm, w / 2, h / 2).map_err(invalidate)?;
            Ok(Self { gpu, desc: *desc, session, pixels, _cache: cache, _planes: [y_ref, uv_ref], y, uv, slot, frames: Mutex::new(0) })
        }
    }

    /// Copy the NV12 texture's planes into the pixel buffer, after the work so far.
    fn copy_in(&self, src: &MetalResource) -> Result<()> {
        let (sy, suv) = (src.plane_texture(Plane::Y), src.plane_texture(Plane::Uv));
        let (Some(sy), Some(suv)) = (sy, suv) else {
            return Err(Error::Value("Expected an NV12 Texture".into()));
        };
        let (w, h) = (self.desc.width as usize, self.desc.height as usize);
        self.gpu.submit(|cb| {
            let blit = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
            // After the command lists' work on heap-placed (untracked) textures.
            blit.waitForFence(&self.gpu.queues[crate::stamps::MAIN].fence);
            for (s, d, pw, ph) in [(sy, &self.y, w, h), (suv, &self.uv, w / 2, h / 2)] {
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        s,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                        MTLSize { width: pw, height: ph, depth: 1 },
                        d,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                    );
                }
            }
            // Later list work on the texture waits for this read.
            blit.updateFence(&self.gpu.queues[crate::stamps::MAIN].fence);
            blit.endEncoding();
            Ok(())
        })
    }
}

/// `sample` as Annex B: the SPS and PPS first on key frames, a start code before each NAL unit.
/// Returns the stream and whether the frame is a key frame.
unsafe fn annex_b(sample: &CMSampleBuffer) -> Result<(Vec<u8>, bool)> {
    let bad = |what: &str| Error::Backend(format!("unexpected VideoToolbox output: {what}"));
    unsafe {
        // A key frame has no NotSync attachment (or a false one).
        let key = match sample.sample_attachments_array(false) {
            Some(a) if a.count() > 0 => {
                let d = a.value_at_index(0) as *const CFDictionary;
                d.is_null() || {
                    let v = (*d).value(kCMSampleAttachmentKey_NotSync as *const CFString as *const c_void) as *const CFBoolean;
                    v.is_null() || !(*v).as_bool()
                }
            }
            _ => true,
        };
        let format = sample.format_description().ok_or_else(|| bad("no format description"))?;
        let mut count = 0usize;
        let mut length_size: i32 = 0;
        let status = CMVideoFormatDescriptionGetH264ParameterSetAtIndex(&format, 0, std::ptr::null_mut(), std::ptr::null_mut(), &mut count, &mut length_size);
        if status != 0 || !(1..=4).contains(&length_size) {
            return Err(bad("no H.264 parameter sets"));
        }
        let mut out = Vec::new();
        if key {
            for i in 0..count {
                let (mut p, mut n) = (std::ptr::null::<u8>(), 0usize);
                if CMVideoFormatDescriptionGetH264ParameterSetAtIndex(&format, i, &mut p, &mut n, std::ptr::null_mut(), std::ptr::null_mut()) != 0 || p.is_null() {
                    return Err(bad("an unreadable parameter set"));
                }
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(std::slice::from_raw_parts(p, n));
            }
        }
        let data = sample.data_buffer().ok_or_else(|| bad("no data"))?;
        let mut avcc = vec![0u8; data.data_length()];
        if data.copy_data_bytes(0, avcc.len(), NonNull::new(avcc.as_mut_ptr() as *mut c_void).unwrap()) != 0 {
            return Err(bad("unreadable data"));
        }
        let ls = length_size as usize;
        let mut i = 0;
        while i + ls <= avcc.len() {
            let n = avcc[i..i + ls].iter().fold(0usize, |v, b| (v << 8) | *b as usize);
            i += ls;
            if i + n > avcc.len() {
                return Err(bad("a NAL unit past the sample"));
            }
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&avcc[i..i + n]);
            i += n;
        }
        Ok((out, key))
    }
}

impl VideoEncoderImpl for MetalVideoEncoder {
    fn encode(&self, picture: &dyn ResourceImpl, idr: bool) -> Result<Vec<u8>> {
        let src = picture.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Texture object".into()))?;
        let mut frames = self.frames.lock().unwrap();
        self.copy_in(src)?;
        let fps = self.desc.fps.min(i32::MAX as u32) as i32;
        let pts = unsafe { CMTime::new(*frames, fps) };
        let force = CFDictionary::<CFString, CFType>::from_slices(&[unsafe { kVTEncodeFrameOptionKey_ForceKeyFrame }], &[CFBoolean::new(true).as_ref()]);
        *self.slot.lock().unwrap() = None;
        unsafe {
            let status = self.session.encode_frame(&self.pixels, pts, CMTime::new(1, fps), if idr { Some(force.as_opaque()) } else { None }, std::ptr::null_mut(), std::ptr::null_mut());
            if status != 0 {
                return Err(vt_error("unable to encode the video frame", status));
            }
            let status = self.session.complete_frames(pts);
            if status != 0 {
                return Err(vt_error("unable to complete the video frame", status));
            }
        }
        *frames += 1;
        let sample = match self.slot.lock().unwrap().take() {
            Some(Ok(s)) => s,
            Some(Err(status)) => return Err(vt_error("the video frame failed to encode", status)),
            None => return Err(Error::Backend("VideoToolbox dropped the video frame".into())),
        };
        let (out, key) = unsafe { annex_b(&sample)? };
        if idr && !key {
            return Err(Error::Backend("VideoToolbox did not encode the requested key frame".into()));
        }
        Ok(out)
    }
}

impl Drop for MetalVideoEncoder {
    fn drop(&mut self) {
        unsafe {
            let _ = self.session.complete_frames(kCMTimeInvalid);
            self.session.invalidate();
        }
    }
}
