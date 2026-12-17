//! H.264 and H.265 decoding through VideoToolbox (a hardware `VTDecompressionSession`).
//!
//! VideoToolbox keeps the references itself: it takes the parameter sets as a format description
//! and each picture's slices as length-prefixed NAL units, and gives an IOSurface-backed
//! 4:2:0 pixel buffer before `decode_frame` returns (no asynchronous or temporal processing is
//! asked for). The main queue copies its two planes into the caller's texture, which is two
//! textures here (as the encoder's).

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
use super::video::vt_error;
use crate::backend::{ResourceImpl, VideoDecoderImpl};
use crate::video_stream::{Picture, Stream, Unit};
use crate::{Error, Plane, Result, VideoCodec, VideoDecoderDesc};

/// What the output callback hands to `decode`: the picture, or the failure.
type Slot = Mutex<Option<std::result::Result<CFRetained<CVImageBuffer>, i32>>>;

/// VideoToolbox's output callback: keeps the picture for `decode`.
unsafe extern "C-unwind" fn output(refcon: *mut c_void, _frame: *mut c_void, status: i32, _flags: VTDecodeInfoFlags, image: *mut CVImageBuffer, _pts: CMTime, _duration: CMTime) {
    // SAFETY: `refcon` is the decoder's `Slot`, which outlives the session.
    let slot = unsafe { &*(refcon as *const Slot) };
    let result = match NonNull::new(image) {
        Some(i) if status == 0 => Ok(unsafe { CFRetained::retain(i) }),
        _ => Err(if status != 0 { status } else { 1 }),
    };
    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(result);
}

/// The session and the parameter sets it was made for.
struct Session {
    session: CFRetained<VTDecompressionSession>,
    format: CFRetained<CMFormatDescription>,
    /// The stream's version and the SPS.
    holds: (u64, u32),
    full_range: bool,
}

impl Drop for Session {
    fn drop(&mut self) {
        unsafe { self.session.invalidate() };
    }
}

pub struct MetalVideoDecoder {
    gpu: Arc<Gpu>,
    desc: VideoDecoderDesc,
    cache: CFRetained<CVMetalTextureCache>,
    /// Made with the first picture: VideoToolbox wants the stream's parameter sets.
    session: Mutex<Option<Session>>,
    /// Boxed: its address is the callback's refcon. After the session, which uses it.
    slot: Box<Slot>,
}

// VideoToolbox sessions and CoreVideo caches are thread safe for use from one thread at a time;
// `decode` is serialized by `session`.
unsafe impl Send for MetalVideoDecoder {}
unsafe impl Sync for MetalVideoDecoder {}

impl MetalVideoDecoder {
    pub fn new(gpu: Arc<Gpu>, desc: &VideoDecoderDesc) -> Result<Self> {
        unsafe {
            // AV1 needs an M3 and a sample description of another kind.
            let supported = match desc.codec {
                VideoCodec::H264 => VTIsHardwareDecodeSupported(kCMVideoCodecType_H264),
                VideoCodec::H265 => VTIsHardwareDecodeSupported(kCMVideoCodecType_HEVC),
                VideoCodec::Av1 => false,
            };
            if !supported {
                return Err(Error::Unsupported(format!("hardware {:?} decoding on this device (VideoToolbox)", desc.codec)));
            }
            let mut cache: *mut CVMetalTextureCache = std::ptr::null_mut();
            let status = CVMetalTextureCache::create(None, None, &gpu.device, None, NonNull::from(&mut cache));
            let cache = match NonNull::new(cache) {
                Some(c) if status == 0 => CFRetained::from_raw(c),
                _ => return Err(vt_error("unable to create a Metal texture cache", status)),
            };
            Ok(Self { gpu, desc: *desc, cache, session: Mutex::new(None), slot: Box::new(Mutex::new(None)) })
        }
    }

    /// The format description of the picture's SPS with every PPS of it (and H.265's VPS).
    unsafe fn format(stream: &Stream, p: &Picture) -> Result<CFRetained<CMFormatDescription>> {
        let mixed = || Error::Backend("a picture of another codec".into());
        let sets: Vec<&[u8]> = match (stream, p) {
            (Stream::H264(stream), Picture::H264(p)) => std::iter::once(&p.sps.nal[..]).chain(stream.pictures_of(p.sps.id).map(|s| &s.nal[..])).collect(),
            (Stream::H265(stream), Picture::H265(p)) => {
                let vps = stream.vps(p.sps.vps).ok_or_else(|| Error::Value("H.265 stream: no VPS".into()))?;
                [vps, &p.sps.nal].into_iter().chain(stream.pictures_of(p.sps.id).map(|s| &s.nal[..])).collect()
            }
            _ => return Err(mixed()),
        };
        let mut pointers: Vec<NonNull<u8>> = sets.iter().map(|s| NonNull::from(&s[0])).collect();
        let mut sizes: Vec<usize> = sets.iter().map(|s| s.len()).collect();
        let mut format: *const CMFormatDescription = std::ptr::null();
        unsafe {
            let (pointers, sizes) = (NonNull::new_unchecked(pointers.as_mut_ptr()), NonNull::new_unchecked(sizes.as_mut_ptr()));
            let status = match p {
                Picture::H265(_) => CMVideoFormatDescriptionCreateFromHEVCParameterSets(None, sets.len(), pointers, sizes, 4, None, NonNull::from(&mut format)),
                _ => CMVideoFormatDescriptionCreateFromH264ParameterSets(None, sets.len(), pointers, sizes, 4, NonNull::from(&mut format)),
            };
            match NonNull::new(format as *mut CMFormatDescription) {
                Some(f) if status == 0 => Ok(CFRetained::from_raw(f)),
                _ => Err(vt_error("unable to read the video's parameter sets", status)),
            }
        }
    }

    /// The session for `p`, kept where it takes the picture's parameter sets.
    unsafe fn prepare(&self, current: &mut Option<Session>, stream: &Stream, p: &Picture) -> Result<()> {
        let (id, full_range) = match p {
            Picture::H264(p) => (p.sps.id, p.sps.full_range),
            Picture::H265(p) => (p.sps.id, p.sps.full_range),
            Picture::Av1(_) => (0, false),
        };
        let holds = (stream.version(), id);
        if current.as_ref().is_some_and(|s| s.holds == holds) {
            return Ok(());
        }
        unsafe {
            let format = Self::format(stream, p)?;
            if let Some(s) = current.as_mut()
                && s.full_range == full_range
                && s.session.can_accept_format_description(&format)
            {
                (s.format, s.holds) = (format, holds);
                return Ok(());
            }
            *current = None;
            // The hardware decoder or nothing.
            let spec = CFDictionary::<CFString, CFType>::from_slices(&[kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder], &[CFBoolean::new(true).as_ref()]);
            // NV12 or P010 Metal can read, of the stream's own range: any other converts the samples.
            let kind = match (self.desc.bits, full_range) {
                (10, true) => kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                (10, false) => kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                (_, true) => kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                (_, false) => kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            };
            let kind = CFNumber::new_i32(kind as i32);
            let empty = CFDictionary::<CFString, CFType>::from_slices(&[], &[]);
            let attributes = CFDictionary::<CFString, CFType>::from_slices(
                &[kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferIOSurfacePropertiesKey, kCVPixelBufferMetalCompatibilityKey],
                &[kind.as_ref(), empty.as_ref(), CFBoolean::new(true).as_ref()],
            );
            let callback = VTDecompressionOutputCallbackRecord { decompressionOutputCallback: Some(output), decompressionOutputRefCon: &*self.slot as *const Slot as *mut c_void };
            let mut session: *mut VTDecompressionSession = std::ptr::null_mut();
            let status = VTDecompressionSession::create(None, &format, Some(spec.as_opaque()), Some(attributes.as_opaque()), &callback, NonNull::from(&mut session));
            let session = match NonNull::new(session) {
                Some(s) if status == 0 => CFRetained::from_raw(s),
                _ => return Err(Error::Unsupported(format!("a {}x{} hardware {:?} decoder (VideoToolbox status {status})", self.desc.width, self.desc.height, self.desc.codec))),
            };
            *current = Some(Session { session, format, holds, full_range });
        }
        Ok(())
    }

    /// The picture's slices as VideoToolbox takes them.
    unsafe fn sample(format: &CMFormatDescription, p: &Picture) -> Result<CFRetained<CMSampleBuffer>> {
        let (data, slices) = match p {
            Picture::H264(p) => (&p.data, &p.slices),
            Picture::H265(p) => (&p.data, &p.slices),
            Picture::Av1(_) => return Err(Error::Unsupported("AV1 decoding (VideoToolbox)".into())),
        };
        // Each start code (3 bytes) makes room for a length (4 bytes).
        let mut avcc = Vec::with_capacity(data.len() + slices.len());
        let ends = slices[1..].iter().copied().chain([data.len() as u32]);
        for (start, end) in slices.iter().zip(ends) {
            let nal = &data[*start as usize + 3..end as usize];
            avcc.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            avcc.extend_from_slice(nal);
        }
        unsafe {
            let mut block: *mut CMBlockBuffer = std::ptr::null_mut();
            // Memory of its own, allocated at once.
            let status = CMBlockBuffer::create_with_memory_block(
                None,
                std::ptr::null_mut(),
                avcc.len(),
                None,
                std::ptr::null(),
                0,
                avcc.len(),
                kCMBlockBufferAssureMemoryNowFlag,
                NonNull::from(&mut block),
            );
            let block = match NonNull::new(block) {
                Some(b) if status == 0 => CFRetained::from_raw(b),
                _ => return Err(vt_error("unable to create the video sample", status)),
            };
            let status = CMBlockBuffer::replace_data_bytes(NonNull::new_unchecked(avcc.as_mut_ptr() as *mut c_void), &block, 0, avcc.len());
            if status != 0 {
                return Err(vt_error("unable to fill the video sample", status));
            }
            let size = avcc.len();
            let mut sample: *mut CMSampleBuffer = std::ptr::null_mut();
            let status = CMSampleBuffer::create_ready(None, Some(&block), Some(format), 1, 0, std::ptr::null(), 1, &size, NonNull::from(&mut sample));
            match NonNull::new(sample) {
                Some(s) if status == 0 => Ok(CFRetained::from_raw(s)),
                _ => Err(vt_error("unable to create the video sample", status)),
            }
        }
    }

    /// Copy the part of `pixels` shown into the texture's planes and wait for it.
    unsafe fn copy_out(&self, unit: &Unit, pixels: &CVPixelBuffer, dst: &MetalResource) -> Result<()> {
        let (dy, duv) = (dst.plane_texture(Plane::Y), dst.plane_texture(Plane::Uv));
        let (Some(dy), Some(duv)) = (dy, duv) else {
            return Err(Error::Value("Expected an NV12 or P010 Texture".into()));
        };
        let (w, h) = (self.desc.width as usize, self.desc.height as usize);
        let (pw, ph) = (CVPixelBufferGetWidth(pixels), CVPixelBufferGetHeight(pixels));
        // VideoToolbox crops the picture itself, or gives all of the coded one.
        let (x, y) = if (pw, ph) == (w, h) { (0, 0) } else { (unit.origin.0 as usize, unit.origin.1 as usize) };
        if pw < x + w || ph < y + h {
            return Err(Error::Backend(format!("VideoToolbox gave a picture of {pw}x{ph} for one of {w}x{h}")));
        }
        let plane = |index: usize, plane: Plane| -> Result<(CFRetained<CVMetalTexture>, Retained<ProtocolObject<dyn MTLTexture>>)> {
            let mut t: *mut CVMetalTexture = std::ptr::null_mut();
            let half = index + 1;
            let format = super::mtl_plane_format(self.desc.format(), plane).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
            let status = unsafe { CVMetalTextureCache::create_texture_from_image(None, &self.cache, pixels, None, format, pw.div_ceil(half), ph.div_ceil(half), index, NonNull::from(&mut t)) };
            let t = match NonNull::new(t) {
                Some(t) if status == 0 => unsafe { CFRetained::from_raw(t) },
                _ => return Err(vt_error("unable to wrap the decoded picture for Metal", status)),
            };
            let texture = CVMetalTextureGetTexture(&t).ok_or_else(|| Error::Backend("unable to wrap the decoded picture for Metal".into()))?;
            Ok((t, texture))
        };
        let (_y, sy) = plane(0, Plane::Y)?;
        let (_uv, suv) = plane(1, Plane::Uv)?;
        let copied = self.gpu.submit(|cb| {
            let blit = cb.blitCommandEncoder().ok_or_else(|| Error::Backend("unable to create a Metal blit encoder".into()))?;
            // After the command lists' work on heap-placed (untracked) textures.
            blit.waitForFence(&self.gpu.queues[crate::stamps::MAIN].fence);
            for (s, d, half) in [(&sy, dy, 1), (&suv, duv, 2)] {
                unsafe {
                    blit.copyFromTexture_sourceSlice_sourceLevel_sourceOrigin_sourceSize_toTexture_destinationSlice_destinationLevel_destinationOrigin(
                        s,
                        0,
                        0,
                        MTLOrigin { x: x / half, y: y / half, z: 0 },
                        MTLSize { width: w / half, height: h / half, depth: 1 },
                        d,
                        0,
                        0,
                        MTLOrigin { x: 0, y: 0, z: 0 },
                    );
                }
            }
            // Later list work on the texture waits for this write.
            blit.updateFence(&self.gpu.queues[crate::stamps::MAIN].fence);
            blit.endEncoding();
            Ok(())
        });
        drop((_y, _uv, sy, suv));
        self.cache.flush(0);
        copied
    }
}

impl VideoDecoderImpl for MetalVideoDecoder {
    fn decode(&self, stream: &Stream, unit: &Unit, target: &dyn ResourceImpl) -> Result<()> {
        let dst = target.as_any().downcast_ref::<MetalResource>().ok_or_else(|| Error::Value("Expected a metal Texture object".into()))?;
        // One picture an access unit, for these codecs.
        let [p] = &unit.pictures[..] else { return Err(Error::Backend("not one picture".into())) };
        let mut current = self.session.lock().unwrap();
        unsafe {
            self.prepare(&mut current, stream, p)?;
            let Some(s) = current.as_ref() else { return Err(Error::Backend("no VideoToolbox session".into())) };
            let sample = Self::sample(&s.format, p)?;
            *self.slot.lock().unwrap_or_else(|e| e.into_inner()) = None;
            let status = s.session.decode_frame(&sample, VTDecodeFrameFlags::empty(), std::ptr::null_mut(), std::ptr::null_mut());
            if status != 0 {
                return Err(vt_error("unable to decode the video picture", status));
            }
            let pixels = match self.slot.lock().unwrap_or_else(|e| e.into_inner()).take() {
                Some(Ok(i)) => i,
                Some(Err(status)) => return Err(vt_error("the video picture failed to decode", status)),
                None => return Err(Error::Backend("VideoToolbox dropped the video picture".into())),
            };
            self.copy_out(unit, &pixels, dst)
        }
    }
}
