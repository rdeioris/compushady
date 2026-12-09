//! H.264 encoding through D3D12 Video Encode (`ID3D12VideoDevice3`, Windows 11).
//!
//! An encoder has its own VIDEO_ENCODE queue, fence and command list. Each picture (the NV12
//! texture itself, no copy) is encoded after the main queue's work so far (a GPU wait on the
//! main fence): an IDR frame, or a P frame referencing the previous frame. Two reconstructed
//! pictures alternate as the DPB. The bitstream and the resolved metadata live in CPU-readable
//! custom-heap buffers, read once the encoder's fence signals. D3D12 writes only the slices: the
//! SPS and PPS come from `crate::h264` and must agree with the encoder's configuration (CABAC,
//! 8x8 transform, POC type 2, frame_num bits).

use std::mem::{ManuallyDrop, size_of};
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Media::MediaFoundation::*;
use windows::core::Interface;

use super::resource::{D3d12Resource, weak};
use super::{Logical, hr};
use crate::backend::{ResourceImpl, VideoEncoderImpl};
use crate::stamps::MAIN;
use crate::{Error, Result, VideoCodec, VideoEncoderDesc};

const CODEC: D3D12_VIDEO_ENCODER_CODEC = D3D12_VIDEO_ENCODER_CODEC_H264;
const LOG2_MAX_FRAME_NUM: u32 = 16;
/// The resolved metadata buffer: the output metadata and one subregion (the whole frame).
const RESOLVED_SIZE: u64 = 4096;

/// The `level_idc` of a D3D12 H.264 level.
fn level_idc(l: D3D12_VIDEO_ENCODER_LEVELS_H264) -> u8 {
    const IDC: [u8; 20] = [10, 9, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
    IDC.get(l.0 as usize).copied().unwrap_or(51)
}

/// Unsupported, naming what.
fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("{what} (D3D12 video encode)"))
}

/// A `CheckFeatureSupport` of the video device into `data`.
unsafe fn check<T>(video: &ID3D12VideoDevice3, feature: D3D12_FEATURE_VIDEO, data: &mut T) -> bool {
    unsafe { video.CheckFeatureSupport(feature, data as *mut T as *mut _, size_of::<T>() as u32) }.is_ok()
}

/// A buffer of `size` bytes in system memory the CPU reads back through a cached mapping
/// (`WRITE_BACK`, `L0`), in COMMON: unlike a readback heap, the encoder may write it.
fn readable_buffer(logical: &Logical, size: u64) -> Result<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_CUSTOM, CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, MemoryPoolPreference: D3D12_MEMORY_POOL_L0, ..Default::default() };
    let mut r: Option<ID3D12Resource> = None;
    unsafe { logical.device.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut r) }.map_err(hr("Unable to create a video bitstream buffer"))?;
    r.ok_or_else(|| Error::Backend("Unable to create a video bitstream buffer".into()))
}

fn transition(resource: &ID3D12Resource, sub: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER { pResource: weak(resource), Subresource: sub, StateBefore: before, StateAfter: after }),
        },
    }
}

struct Frame {
    /// The next frame's frame_num.
    frame_num: u32,
    idr_pic_id: u32,
    /// The DPB slot the next frame reconstructs into.
    slot: usize,
    /// The previous frame's frame_num, when it can be referenced.
    reference: Option<u32>,
}

pub struct D3d12VideoEncoder {
    logical: Arc<Logical>,
    desc: VideoEncoderDesc,
    encoder: ID3D12VideoEncoder,
    heap: ID3D12VideoEncoderHeap,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    allocator: ID3D12CommandAllocator,
    list: ID3D12VideoEncodeCommandList2,
    /// The reconstructed pictures: two textures, or one texture of two slices (`dpb_array`).
    dpb: Vec<ID3D12Resource>,
    dpb_array: bool,
    bitstream: ID3D12Resource,
    bitstream_size: u64,
    metadata: ID3D12Resource,
    resolved: ID3D12Resource,
    rate_mode: D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE,
    rate_flags: D3D12_VIDEO_ENCODER_RATE_CONTROL_FLAGS,
    cbr: D3D12_VIDEO_ENCODER_RATE_CONTROL_CBR,
    vbr: D3D12_VIDEO_ENCODER_RATE_CONTROL_VBR,
    gop: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_H264,
    /// SPS and PPS, Annex B.
    headers: Vec<u8>,
    /// Fence value of the last submission; under the lock, the frame state.
    frame: Mutex<(u64, Frame)>,
}

// COM objects are free threaded; recording and submission are serialized by `frame`.
unsafe impl Send for D3d12VideoEncoder {}
unsafe impl Sync for D3d12VideoEncoder {}

/// A profile descriptor pointing at `profile` (read, or written by a support query).
fn profile_desc(profile: *const D3D12_VIDEO_ENCODER_PROFILE_H264) -> D3D12_VIDEO_ENCODER_PROFILE_DESC {
    D3D12_VIDEO_ENCODER_PROFILE_DESC { DataSize: size_of::<D3D12_VIDEO_ENCODER_PROFILE_H264>() as u32, Anonymous: D3D12_VIDEO_ENCODER_PROFILE_DESC_0 { pH264Profile: profile as *mut _ } }
}

impl D3d12VideoEncoder {
    fn rate_control(&self) -> D3D12_VIDEO_ENCODER_RATE_CONTROL {
        let params = if self.rate_mode == D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_VBR {
            D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS { DataSize: size_of_val(&self.vbr) as u32, Anonymous: D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS_0 { pConfiguration_VBR: &self.vbr } }
        } else {
            D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS { DataSize: size_of_val(&self.cbr) as u32, Anonymous: D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS_0 { pConfiguration_CBR: &self.cbr } }
        };
        D3D12_VIDEO_ENCODER_RATE_CONTROL { Mode: self.rate_mode, Flags: self.rate_flags, ConfigParams: params, TargetFrameRate: DXGI_RATIONAL { Numerator: self.desc.fps, Denominator: 1 } }
    }

    pub fn new(logical: Arc<Logical>, desc: &VideoEncoderDesc) -> Result<Self> {
        let VideoCodec::H264 = desc.codec;
        // E_NOINTERFACE before Windows 11, and (NVIDIA 610) once another D3D12CreateDevice
        // shared this device after it was created, as wgpu's on the same adapter does.
        let video: ID3D12VideoDevice3 = logical.device.cast().map_err(|e| unsupported(&format!("video encoding on this device (needs Windows 11): {e}")))?;
        let device4: ID3D12Device4 = logical.device.cast().map_err(|_| unsupported("ID3D12Device4"))?;
        let profile = D3D12_VIDEO_ENCODER_PROFILE_H264_HIGH;
        let profile_desc = profile_desc(&profile);
        let (w, h) = (desc.width, desc.height);
        unsafe {
            let mut codec = D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC { Codec: CODEC, ..Default::default() };
            if !check(&video, D3D12_FEATURE_VIDEO_ENCODER_CODEC, &mut codec) || !codec.IsSupported.as_bool() {
                return Err(unsupported("H.264 encoding"));
            }
            let mut input = D3D12_FEATURE_DATA_VIDEO_ENCODER_INPUT_FORMAT { Codec: CODEC, Profile: profile_desc, Format: DXGI_FORMAT_NV12, ..Default::default() };
            if !check(&video, D3D12_FEATURE_VIDEO_ENCODER_INPUT_FORMAT, &mut input) || !input.IsSupported.as_bool() {
                return Err(unsupported("H.264 High profile encoding of NV12"));
            }
            // The size limits (the full support query below does not check the minimum).
            let mut res = D3D12_FEATURE_DATA_VIDEO_ENCODER_OUTPUT_RESOLUTION { Codec: CODEC, ..Default::default() };
            if check(&video, D3D12_FEATURE_VIDEO_ENCODER_OUTPUT_RESOLUTION, &mut res) && res.IsSupported.as_bool() {
                let (min, max) = (res.MinResolutionSupported, res.MaxResolutionSupported);
                let (mw, mh) = (res.ResolutionWidthMultipleRequirement.max(1), res.ResolutionHeightMultipleRequirement.max(1));
                if w < min.Width || h < min.Height || w > max.Width || h > max.Height || w % mw != 0 || h % mh != 0 {
                    return Err(Error::Unsupported(format!(
                        "a {w}x{h} video ({}x{} to {}x{}, multiples of {mw}x{mh}, on this device)",
                        min.Width, min.Height, max.Width, max.Height
                    )));
                }
            }
            let mut picture = D3D12_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_H264::default();
            let mut pcs = D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT {
                Codec: CODEC,
                Profile: profile_desc,
                PictureSupport: D3D12_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT { DataSize: size_of_val(&picture) as u32, Anonymous: D3D12_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT_0 { pH264Support: &mut picture } },
                ..Default::default()
            };
            if !check(&video, D3D12_FEATURE_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT, &mut pcs) || !pcs.IsSupported.as_bool() || picture.MaxL0ReferencesForP < 1 || picture.MaxDPBCapacity < 1 {
                return Err(unsupported("P frames (one reference)"));
            }
            let mut h264_support = D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264::default();
            let mut cs = D3D12_FEATURE_DATA_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT {
                Codec: CODEC,
                Profile: profile_desc,
                CodecSupportLimits: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT { DataSize: size_of_val(&h264_support) as u32, Anonymous: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_0 { pH264Support: &mut h264_support } },
                ..Default::default()
            };
            let supported = check(&video, D3D12_FEATURE_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT, &mut cs) && cs.IsSupported.as_bool();
            let has = |f: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264_FLAGS| supported && (h264_support.SupportFlags.0 & f.0) != 0;
            let mut flags = D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_NONE;
            if has(D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264_FLAG_CABAC_ENCODING_SUPPORT) {
                flags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_ENABLE_CABAC_ENCODING;
            }
            if has(D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_SUPPORT_H264_FLAG_ADAPTIVE_8x8_TRANSFORM_ENCODING_SUPPORT) {
                flags |= D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_USE_ADAPTIVE_8x8_TRANSFORM;
            }
            let config = D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264 {
                ConfigurationFlags: flags,
                DirectModeConfig: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_DIRECT_MODES_DISABLED,
                DisableDeblockingFilterConfig: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_SLICES_DEBLOCKING_MODE_0_ALL_LUMA_CHROMA_SLICE_BLOCK_EDGES_ALWAYS_FILTERED,
            };
            let mut rate = D3D12_FEATURE_DATA_VIDEO_ENCODER_RATE_CONTROL_MODE { Codec: CODEC, RateControlMode: D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_VBR, ..Default::default() };
            let vbr = check(&video, D3D12_FEATURE_VIDEO_ENCODER_RATE_CONTROL_MODE, &mut rate) && rate.IsSupported.as_bool();
            let rate_mode = if vbr { D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_VBR } else { D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_CBR };
            // IDR frames are ours to place (GOP boundaries and `request_idr`): an open GOP of
            // P frames as far as the encoder knows.
            let gop = D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_H264 {
                GOPLength: 0,
                PPicturePeriod: 1,
                pic_order_cnt_type: 2,
                log2_max_frame_num_minus4: (LOG2_MAX_FRAME_NUM - 4) as u8,
                log2_max_pic_order_cnt_lsb_minus4: 0,
            };
            let bitrate = desc.bitrate;
            // About a second of video in the VBV buffer, half full at the start (as Vulkan).
            let cbr = D3D12_VIDEO_ENCODER_RATE_CONTROL_CBR { TargetBitRate: bitrate, VBVCapacity: bitrate, InitialVBVFullness: bitrate / 2, ..Default::default() };
            let vbr = D3D12_VIDEO_ENCODER_RATE_CONTROL_VBR { TargetAvgBitRate: bitrate, PeakBitRate: bitrate.saturating_mul(2), VBVCapacity: bitrate, InitialVBVFullness: bitrate / 2, ..Default::default() };

            let mut enc = PartialEncoder { desc: *desc, config, gop, rate_mode, cbr, vbr, rate_flags: D3D12_VIDEO_ENCODER_RATE_CONTROL_FLAG_NONE };
            // The whole configuration, with VBV sizes where the encoder takes them.
            let (mut support, mut level) = enc.support(&video, &profile)?;
            if support.0 & D3D12_VIDEO_ENCODER_SUPPORT_FLAG_RATE_CONTROL_VBV_SIZE_CONFIG_AVAILABLE.0 != 0 {
                enc.rate_flags = D3D12_VIDEO_ENCODER_RATE_CONTROL_FLAG_ENABLE_VBV_SIZES;
                (support, level) = enc.support(&video, &profile)?;
            }
            let dpb_array = support.0 & D3D12_VIDEO_ENCODER_SUPPORT_FLAG_RECONSTRUCTED_FRAMES_REQUIRE_TEXTURE_ARRAYS.0 != 0;

            let resolution = [D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC { Width: w, Height: h }];
            let mut req = D3D12_FEATURE_DATA_VIDEO_ENCODER_RESOURCE_REQUIREMENTS { Codec: CODEC, Profile: profile_desc, InputFormat: DXGI_FORMAT_NV12, PictureTargetResolution: resolution[0], ..Default::default() };
            if !check(&video, D3D12_FEATURE_VIDEO_ENCODER_RESOURCE_REQUIREMENTS, &mut req) || !req.IsSupported.as_bool() {
                return Err(unsupported("the encoder's resource requirements"));
            }

            let mut config_copy = config;
            let encoder: ID3D12VideoEncoder = video
                .CreateVideoEncoder(&D3D12_VIDEO_ENCODER_DESC {
                    NodeMask: 0,
                    Flags: D3D12_VIDEO_ENCODER_FLAG_NONE,
                    EncodeCodec: CODEC,
                    EncodeProfile: profile_desc,
                    InputFormat: DXGI_FORMAT_NV12,
                    CodecConfiguration: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION { DataSize: size_of_val(&config) as u32, Anonymous: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_0 { pH264Config: &mut config_copy } },
                    MaxMotionEstimationPrecision: D3D12_VIDEO_ENCODER_MOTION_ESTIMATION_PRECISION_MODE_MAXIMUM,
                })
                .map_err(hr("Unable to create the video encoder"))?;
            let mut level_copy = level;
            let heap: ID3D12VideoEncoderHeap = video
                .CreateVideoEncoderHeap(&D3D12_VIDEO_ENCODER_HEAP_DESC {
                    NodeMask: 0,
                    Flags: D3D12_VIDEO_ENCODER_HEAP_FLAG_NONE,
                    EncodeCodec: CODEC,
                    EncodeProfile: profile_desc,
                    EncodeLevel: D3D12_VIDEO_ENCODER_LEVEL_SETTING { DataSize: size_of_val(&level) as u32, Anonymous: D3D12_VIDEO_ENCODER_LEVEL_SETTING_0 { pH264LevelSetting: &mut level_copy } },
                    ResolutionsListCount: 1,
                    pResolutionList: resolution.as_ptr(),
                })
                .map_err(hr("Unable to create the video encoder heap"))?;

            let d = &logical.device;
            let queue: ID3D12CommandQueue = d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE, ..Default::default() }).map_err(hr("Unable to create the video encode queue"))?;
            let fence: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(hr("Unable to create Fence"))?;
            let allocator: ID3D12CommandAllocator = d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE).map_err(hr("Unable to create Command Allocator"))?;
            let list: ID3D12VideoEncodeCommandList2 = device4.CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE, D3D12_COMMAND_LIST_FLAG_NONE).map_err(hr("Unable to create the video encode command list"))?;
            super::set_name(&queue, "compushady video encode queue");

            // The DPB: NV12 only the encoder uses.
            let texture = |slices: u16| -> Result<ID3D12Resource> {
                let tdesc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: slices,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_NV12,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE,
                    ..Default::default()
                };
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                d.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).map_err(hr("Unable to create the video reference pictures"))?;
                r.ok_or_else(|| Error::Backend("Unable to create the video reference pictures".into()))
            };
            let dpb = if dpb_array { vec![texture(2)?] } else { vec![texture(1)?, texture(1)?] };

            // Room for an uncompressed frame.
            let align = req.CompressedBitstreamBufferAccessAlignment.max(1) as u64;
            let bitstream_size = (w as u64 * h as u64 * 3 / 2 + 65536).next_multiple_of(align);
            let bitstream = readable_buffer(&logical, bitstream_size)?;
            let metadata = super::raytracing::buffer(&logical, (req.MaxEncoderOutputMetadataBufferSize as u64).max(256), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON)?;
            let resolved = readable_buffer(&logical, RESOLVED_SIZE)?;

            let headers = crate::h264::parameter_sets(&crate::h264::Params {
                width: w,
                height: h,
                level_idc: level_idc(level),
                log2_max_frame_num: LOG2_MAX_FRAME_NUM,
                fps: desc.fps,
                cabac: flags.0 & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_ENABLE_CABAC_ENCODING.0 != 0,
                transform_8x8: flags.0 & D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264_FLAG_USE_ADAPTIVE_8x8_TRANSFORM.0 != 0,
            });
            Ok(Self {
                logical: logical.clone(),
                desc: *desc,
                encoder,
                heap,
                queue,
                fence,
                allocator,
                list,
                dpb,
                dpb_array,
                bitstream,
                bitstream_size,
                metadata,
                resolved,
                rate_mode,
                rate_flags: enc.rate_flags,
                cbr,
                vbr,
                gop,
                headers,
                frame: Mutex::new((0, Frame { frame_num: 0, idr_pic_id: 0, slot: 0, reference: None })),
            })
        }
    }

    /// The DPB slot `slot`'s texture and subresource (NV12: plane 0's subresource; the
    /// encoder addresses the picture by its first plane).
    fn dpb_slot(&self, slot: usize) -> (&ID3D12Resource, u32) {
        if self.dpb_array { (&self.dpb[0], slot as u32) } else { (&self.dpb[slot], 0) }
    }

    /// Transitions of every plane of `sub` (NV12 has two: subresource `sub` and `sub + slices`).
    fn planes(resource: &ID3D12Resource, sub: u32, slices: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> [D3D12_RESOURCE_BARRIER; 2] {
        [transition(resource, sub, before, after), transition(resource, sub + slices, before, after)]
    }

    /// Wait for the encoder's fence to reach `value`.
    fn wait(&self, value: u64) -> Result<()> {
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, HANDLE::default()).map_err(|e| self.logical.or_lost(hr("unable to wait for the video encode")(e)))?;
            }
        }
        match self.logical.removed() {
            Some(reason) => Err(Error::DeviceLost { reason, report: None }),
            None => Ok(()),
        }
    }
}

/// What the support query checks before the encoder exists.
struct PartialEncoder {
    config: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_H264,
    desc: VideoEncoderDesc,
    gop: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_H264,
    rate_mode: D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE,
    cbr: D3D12_VIDEO_ENCODER_RATE_CONTROL_CBR,
    vbr: D3D12_VIDEO_ENCODER_RATE_CONTROL_VBR,
    rate_flags: D3D12_VIDEO_ENCODER_RATE_CONTROL_FLAGS,
}

impl PartialEncoder {
    /// The full configuration's support flags and the suggested level, or why it is refused.
    unsafe fn support(&self, video: &ID3D12VideoDevice3, profile: &D3D12_VIDEO_ENCODER_PROFILE_H264) -> Result<(D3D12_VIDEO_ENCODER_SUPPORT_FLAGS, D3D12_VIDEO_ENCODER_LEVELS_H264)> {
        let mut config = self.config;
        let mut gop = self.gop;
        let params = if self.rate_mode == D3D12_VIDEO_ENCODER_RATE_CONTROL_MODE_VBR {
            D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS { DataSize: size_of_val(&self.vbr) as u32, Anonymous: D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS_0 { pConfiguration_VBR: &self.vbr } }
        } else {
            D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS { DataSize: size_of_val(&self.cbr) as u32, Anonymous: D3D12_VIDEO_ENCODER_RATE_CONTROL_CONFIGURATION_PARAMS_0 { pConfiguration_CBR: &self.cbr } }
        };
        let resolution = [D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC { Width: self.desc.width, Height: self.desc.height }];
        let mut limits = [D3D12_FEATURE_DATA_VIDEO_ENCODER_RESOLUTION_SUPPORT_LIMITS::default()];
        let mut suggested_profile = *profile;
        let mut level = D3D12_VIDEO_ENCODER_LEVELS_H264_1;
        let mut s = D3D12_FEATURE_DATA_VIDEO_ENCODER_SUPPORT {
            Codec: CODEC,
            InputFormat: DXGI_FORMAT_NV12,
            CodecConfiguration: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION { DataSize: size_of_val(&config) as u32, Anonymous: D3D12_VIDEO_ENCODER_CODEC_CONFIGURATION_0 { pH264Config: &mut config } },
            CodecGopSequence: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE { DataSize: size_of_val(&gop) as u32, Anonymous: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_0 { pH264GroupOfPictures: &mut gop } },
            RateControl: D3D12_VIDEO_ENCODER_RATE_CONTROL { Mode: self.rate_mode, Flags: self.rate_flags, ConfigParams: params, TargetFrameRate: DXGI_RATIONAL { Numerator: self.desc.fps, Denominator: 1 } },
            IntraRefresh: D3D12_VIDEO_ENCODER_INTRA_REFRESH_MODE_NONE,
            SubregionFrameEncoding: D3D12_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_FULL_FRAME,
            ResolutionsListCount: 1,
            pResolutionList: resolution.as_ptr(),
            SuggestedProfile: profile_desc(&raw mut suggested_profile),
            SuggestedLevel: D3D12_VIDEO_ENCODER_LEVEL_SETTING { DataSize: size_of_val(&level) as u32, Anonymous: D3D12_VIDEO_ENCODER_LEVEL_SETTING_0 { pH264LevelSetting: &mut level } },
            pResolutionDependentSupport: limits.as_mut_ptr(),
            ..Default::default()
        };
        if !unsafe { check(video, D3D12_FEATURE_VIDEO_ENCODER_SUPPORT, &mut s) } || s.SupportFlags.0 & D3D12_VIDEO_ENCODER_SUPPORT_FLAG_GENERAL_SUPPORT_OK.0 == 0 {
            return Err(Error::Unsupported(format!(
                "this H.264 encoder configuration ({}x{}, {} fps, {} bit/s; validation flags {:#x}) (D3D12 video encode)",
                self.desc.width, self.desc.height, self.desc.fps, self.desc.bitrate, s.ValidationFlags.0
            )));
        }
        Ok((s.SupportFlags, level))
    }
}

impl VideoEncoderImpl for D3d12VideoEncoder {
    fn encode(&self, picture: &dyn ResourceImpl, idr: bool) -> Result<Vec<u8>> {
        let src = picture.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Texture object".into()))?;
        let mut guard = self.frame.lock().unwrap();
        let (last_value, frame) = &mut *guard;
        self.wait(*last_value)?;

        let idr = idr || frame.reference.is_none();
        if idr {
            frame.frame_num = 0;
        }
        let slot = frame.slot;
        let profile = D3D12_VIDEO_ENCODER_PROFILE_H264_HIGH;
        let profile_desc = profile_desc(&profile);
        let resolution = D3D12_VIDEO_ENCODER_PICTURE_RESOLUTION_DESC { Width: self.desc.width, Height: self.desc.height };

        // The previous frame as the one reference of a P frame.
        let prev = if idr { None } else { frame.reference };
        let (ref_tex, ref_sub) = self.dpb_slot(1 - slot);
        let mut ref_textures = [Some(ref_tex.clone())];
        let mut ref_subs = [ref_sub];
        let mut descriptors = [D3D12_VIDEO_ENCODER_REFERENCE_PICTURE_DESCRIPTOR_H264 {
            ReconstructedPictureResourceIndex: 0,
            PictureOrderCountNumber: 2 * prev.unwrap_or(0),
            FrameDecodingOrderNumber: prev.unwrap_or(0),
            ..Default::default()
        }];
        let mut l0 = [0u32];
        let refs = prev.is_some() as u32;
        let mut pic = D3D12_VIDEO_ENCODER_PICTURE_CONTROL_CODEC_DATA_H264 {
            FrameType: if idr { D3D12_VIDEO_ENCODER_FRAME_TYPE_H264_IDR_FRAME } else { D3D12_VIDEO_ENCODER_FRAME_TYPE_H264_P_FRAME },
            idr_pic_id: frame.idr_pic_id,
            PictureOrderCountNumber: 2 * frame.frame_num,
            FrameDecodingOrderNumber: frame.frame_num,
            List0ReferenceFramesCount: refs,
            pList0ReferenceFrames: if refs > 0 { l0.as_mut_ptr() } else { std::ptr::null_mut() },
            ReferenceFramesReconPictureDescriptorsCount: refs,
            pReferenceFramesReconPictureDescriptors: if refs > 0 { descriptors.as_mut_ptr() } else { std::ptr::null_mut() },
            ..Default::default()
        };
        let mut gop = self.gop;
        let (recon, recon_sub) = self.dpb_slot(slot);
        let input = D3D12_VIDEO_ENCODER_ENCODEFRAME_INPUT_ARGUMENTS {
            SequenceControlDesc: D3D12_VIDEO_ENCODER_SEQUENCE_CONTROL_DESC {
                Flags: D3D12_VIDEO_ENCODER_SEQUENCE_CONTROL_FLAG_NONE,
                IntraRefreshConfig: D3D12_VIDEO_ENCODER_INTRA_REFRESH { Mode: D3D12_VIDEO_ENCODER_INTRA_REFRESH_MODE_NONE, IntraRefreshDuration: 0 },
                RateControl: self.rate_control(),
                PictureTargetResolution: resolution,
                SelectedLayoutMode: D3D12_VIDEO_ENCODER_FRAME_SUBREGION_LAYOUT_MODE_FULL_FRAME,
                FrameSubregionsLayoutData: D3D12_VIDEO_ENCODER_PICTURE_CONTROL_SUBREGIONS_LAYOUT_DATA::default(),
                CodecGopSequence: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE { DataSize: size_of_val(&gop) as u32, Anonymous: D3D12_VIDEO_ENCODER_SEQUENCE_GOP_STRUCTURE_0 { pH264GroupOfPictures: &mut gop } },
            },
            PictureControlDesc: D3D12_VIDEO_ENCODER_PICTURE_CONTROL_DESC {
                IntraRefreshFrameIndex: 0,
                Flags: D3D12_VIDEO_ENCODER_PICTURE_CONTROL_FLAG_USED_AS_REFERENCE_PICTURE,
                PictureControlCodecData: D3D12_VIDEO_ENCODER_PICTURE_CONTROL_CODEC_DATA { DataSize: size_of_val(&pic) as u32, Anonymous: D3D12_VIDEO_ENCODER_PICTURE_CONTROL_CODEC_DATA_0 { pH264PicData: &mut pic } },
                ReferenceFrames: if refs > 0 {
                    D3D12_VIDEO_ENCODE_REFERENCE_FRAMES { NumTexture2Ds: 1, ppTexture2Ds: ref_textures.as_mut_ptr(), pSubresources: ref_subs.as_mut_ptr() }
                } else {
                    D3D12_VIDEO_ENCODE_REFERENCE_FRAMES::default()
                },
            },
            pInputFrame: weak(&src.resource),
            InputFrameSubresource: 0,
            CurrentFrameBitstreamMetadataSize: 0,
        };
        let output = D3D12_VIDEO_ENCODER_ENCODEFRAME_OUTPUT_ARGUMENTS {
            Bitstream: D3D12_VIDEO_ENCODER_COMPRESSED_BITSTREAM { pBuffer: weak(&self.bitstream), FrameStartOffset: 0 },
            ReconstructedPicture: D3D12_VIDEO_ENCODER_RECONSTRUCTED_PICTURE { pReconstructedPicture: weak(recon), ReconstructedPictureSubresource: recon_sub },
            EncoderOutputMetadata: D3D12_VIDEO_ENCODER_ENCODE_OPERATION_METADATA_BUFFER { pBuffer: weak(&self.metadata), Offset: 0 },
        };
        let resolve_in = D3D12_VIDEO_ENCODER_RESOLVE_METADATA_INPUT_ARGUMENTS {
            EncoderCodec: CODEC,
            EncoderProfile: profile_desc,
            EncoderInputFormat: DXGI_FORMAT_NV12,
            EncodedPictureEffectiveResolution: resolution,
            HWLayoutMetadata: D3D12_VIDEO_ENCODER_ENCODE_OPERATION_METADATA_BUFFER { pBuffer: weak(&self.metadata), Offset: 0 },
        };
        let resolve_out = D3D12_VIDEO_ENCODER_RESOLVE_METADATA_OUTPUT_ARGUMENTS {
            ResolvedLayoutMetadata: D3D12_VIDEO_ENCODER_ENCODE_OPERATION_METADATA_BUFFER { pBuffer: weak(&self.resolved), Offset: 0 },
        };

        let slices = if self.dpb_array { 2 } else { 1 };
        let (c, r, w) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_VIDEO_ENCODE_READ, D3D12_RESOURCE_STATE_VIDEO_ENCODE_WRITE);
        let mut before: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let mut after: Vec<D3D12_RESOURCE_BARRIER> = Vec::new();
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        // The core settled every subresource of the picture to COMMON.
        before.push(transition(&src.resource, all, c, r));
        after.push(transition(&src.resource, all, r, c));
        before.extend(Self::planes(recon, recon_sub, slices, c, w));
        after.extend(Self::planes(recon, recon_sub, slices, w, c));
        if refs > 0 {
            before.extend(Self::planes(ref_tex, ref_sub, slices, c, r));
            after.extend(Self::planes(ref_tex, ref_sub, slices, r, c));
        }
        before.push(transition(&self.bitstream, all, c, w));
        after.push(transition(&self.bitstream, all, w, c));
        before.push(transition(&self.metadata, all, c, w));
        let metadata_read = [transition(&self.metadata, all, w, r), transition(&self.resolved, all, c, w)];
        after.push(transition(&self.metadata, all, r, c));
        after.push(transition(&self.resolved, all, w, c));

        // After the main queue's work so far (the core's settle of the picture included).
        let main = self.logical.main();
        let value = self.logical.signal(MAIN)?;
        let l = &self.list;
        {
            // This copy's own queue, but one rule for every queue call (D4).
            let _q = self.logical.queue_lock.hold();
            unsafe { self.queue.Wait(&main.fence, value) }.map_err(hr("unable to wait for the main queue"))?;
        }
        let recorded = unsafe {
            self.allocator.Reset().map_err(hr("unable to reset the video Command Allocator"))?;
            l.Reset(&self.allocator).map_err(hr("unable to reset the video Command List"))?;
            l.ResourceBarrier(&before);
            l.EncodeFrame(&self.encoder, &self.heap, &input, &output);
            l.ResourceBarrier(&metadata_read);
            l.ResolveEncoderOutputMetadata(&resolve_in, &resolve_out);
            l.ResourceBarrier(&after);
            l.Close().map_err(hr("unable to close the video Command List"))
        };
        // The barriers borrowed their resources (`weak`): nothing to release.
        let _ = (before, after, metadata_read, ref_textures);
        recorded.map_err(|e| self.logical.or_lost(e))?;
        *last_value += 1;
        unsafe {
            let _q = self.logical.queue_lock.hold();
            self.queue.ExecuteCommandLists(&[Some(self.list.cast().unwrap())]);
            self.queue.Signal(&self.fence, *last_value).map_err(|e| self.logical.or_lost(hr("unable to signal Fence")(e)))?;
        }
        self.wait(*last_value)?;

        // The resolved metadata, then the slices it describes.
        let mut out = Vec::new();
        unsafe {
            let mut p = std::ptr::null_mut();
            self.resolved.Map(0, None, Some(&mut p)).map_err(hr("unable to map the video metadata"))?;
            let meta = std::ptr::read_unaligned(p as *const D3D12_VIDEO_ENCODER_OUTPUT_METADATA);
            let subregions = std::slice::from_raw_parts(
                (p as *const u8).add(size_of::<D3D12_VIDEO_ENCODER_OUTPUT_METADATA>()) as *const D3D12_VIDEO_ENCODER_FRAME_SUBREGION_METADATA,
                (meta.WrittenSubregionsCount as usize).min((RESOLVED_SIZE as usize - size_of::<D3D12_VIDEO_ENCODER_OUTPUT_METADATA>()) / size_of::<D3D12_VIDEO_ENCODER_FRAME_SUBREGION_METADATA>()),
            )
            .to_vec();
            self.resolved.Unmap(0, None);
            if meta.EncodeErrorFlags != 0 {
                return Err(Error::Backend(format!("video encode failed (error flags {:#x})", meta.EncodeErrorFlags)));
            }
            if meta.EncodedBitstreamWrittenBytesCount > self.bitstream_size {
                return Err(Error::Backend("video encode wrote past its bitstream buffer".into()));
            }
            self.bitstream.Map(0, None, Some(&mut p)).map_err(hr("unable to map the video bitstream"))?;
            let bytes = std::slice::from_raw_parts(p as *const u8, meta.EncodedBitstreamWrittenBytesCount as usize);
            if idr {
                out.extend_from_slice(&self.headers);
            }
            // Each slice at its start offset past the previous ones (drivers may pad).
            let mut at = 0u64;
            for s in &subregions {
                let (start, end) = (at + s.bStartOffset, at + s.bSize);
                if end > bytes.len() as u64 || start > end {
                    self.bitstream.Unmap(0, None);
                    return Err(Error::Backend("video encode metadata out of its bitstream".into()));
                }
                out.extend_from_slice(&bytes[start as usize..end as usize]);
                at = end;
            }
            if subregions.is_empty() {
                out.extend_from_slice(bytes);
            }
            self.bitstream.Unmap(0, None);
        }

        frame.reference = Some(frame.frame_num);
        frame.slot = 1 - slot;
        frame.frame_num = (frame.frame_num + 1) % (1 << LOG2_MAX_FRAME_NUM);
        if idr {
            frame.idr_pic_id = (frame.idr_pic_id + 1) % 65536;
        }
        Ok(out)
    }
}

impl Drop for D3d12VideoEncoder {
    fn drop(&mut self) {
        let value = self.frame.get_mut().map(|f| f.0).unwrap_or(0);
        let _ = self.wait(value);
    }
}
