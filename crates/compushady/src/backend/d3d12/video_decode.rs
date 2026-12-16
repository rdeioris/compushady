//! H.264 decoding through D3D12 Video Decode (`ID3D12VideoDevice`).
//!
//! A decoder has its own VIDEO_DECODE queue, fence and command list. Each picture decodes into a
//! slice of one texture array (what every decode tier takes), which is also where the next
//! pictures read it from; the main queue then copies the part shown into the caller's texture.
//! Where references need allocations of their own (`REFERENCE_ONLY_ALLOCATIONS_REQUIRED`), the
//! decoder writes a second texture to copy from. D3D12 takes the parameters as DXVA structures
//! and parses the slice headers itself: the rest is in `crate::h264_decode`.

use std::mem::size_of;
use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Media::MediaFoundation::*;
use windows::core::Interface;

use super::resource::{D3d12Resource, weak};
use super::video::{readable_buffer, transition};
use super::{Logical, hr};
use crate::backend::{ResourceImpl, VideoDecoderImpl};
use crate::h264_decode::{FLAT, Picture, Stream};
use crate::stamps::MAIN;
use crate::{Error, Result, VideoCodec, VideoDecoderDesc};

// dxva.h's structures, packed as there.

/// Bits 0 to 6: a surface; bit 7: a flag.
type PicEntry = u8;
const NO_PICTURE: PicEntry = 0xff;

#[repr(C, packed)]
struct PicParams {
    width_in_mbs_minus1: u16,
    height_in_mbs_minus1: u16,
    curr_pic: PicEntry,
    num_ref_frames: u8,
    bit_fields: u16,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    reserved16: u16,
    status_report_feedback_number: u32,
    ref_frame_list: [PicEntry; 16],
    curr_field_order_cnt: [i32; 2],
    field_order_cnt_list: [[i32; 2]; 16],
    pic_init_qs_minus26: i8,
    chroma_qp_index_offset: i8,
    second_chroma_qp_index_offset: i8,
    continuation_flag: u8,
    pic_init_qp_minus26: i8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    reserved8_a: u8,
    frame_num_list: [u16; 16],
    used_for_reference_flags: u32,
    non_existing_frame_flags: u16,
    frame_num: u16,
    log2_max_frame_num_minus4: u8,
    pic_order_cnt_type: u8,
    log2_max_pic_order_cnt_lsb_minus4: u8,
    delta_pic_order_always_zero_flag: u8,
    direct_8x8_inference_flag: u8,
    entropy_coding_mode_flag: u8,
    pic_order_present_flag: u8,
    num_slice_groups_minus1: u8,
    slice_group_map_type: u8,
    deblocking_filter_control_present_flag: u8,
    redundant_pic_cnt_present_flag: u8,
    reserved8_b: u8,
    slice_group_change_rate_minus1: u16,
    slice_group_map: [u8; 810],
}

#[repr(C, packed)]
struct Qmatrix {
    l4x4: [[u8; 16]; 6],
    l8x8: [[u8; 64]; 2],
}

#[repr(C, packed)]
struct SliceShort {
    location: u32,
    bytes: u32,
    bad_chopping: u16,
}

fn pic_params(p: &Picture, feedback: u32) -> PicParams {
    let (sps, pps) = (&p.sps, &p.pps);
    let mut out: PicParams = unsafe { std::mem::zeroed() };
    out.width_in_mbs_minus1 = (sps.width_mbs - 1) as u16;
    out.height_in_mbs_minus1 = (sps.height_mbs - 1) as u16;
    out.curr_pic = p.slot as u8;
    out.num_ref_frames = sps.max_num_ref_frames as u8;
    // field_pic, mbaff, residual colour transform and SP slices stay 0.
    out.bit_fields = 1 << 4 // chroma_format_idc, 2 bits
        | (p.is_reference as u16) << 6
        | (pps.constrained_intra_pred as u16) << 7
        | (pps.weighted_pred as u16) << 8
        | (pps.weighted_bipred as u16) << 9 // 2 bits
        | 1 << 11 // MbsConsecutiveFlag
        | 1 << 12 // frame_mbs_only_flag
        | (pps.transform_8x8 as u16) << 13
        | ((sps.level_idc >= 31) as u16) << 14 // MinLumaBipredSize8x8Flag
        | (p.intra as u16) << 15;
    // What drivers of these profiles expect here (as FFmpeg).
    out.reserved16 = 3;
    out.status_report_feedback_number = feedback;
    out.ref_frame_list = [NO_PICTURE; 16];
    out.curr_field_order_cnt = p.poc;
    let mut orders = [[0; 2]; 16];
    let mut numbers = [0; 16];
    let mut used = 0u32;
    for (i, r) in p.references.iter().enumerate() {
        out.ref_frame_list[i] = r.slot.unwrap_or(0x7f) as u8 | (r.long_term.is_some() as u8) << 7;
        orders[i] = r.poc;
        numbers[i] = r.long_term.unwrap_or(r.frame_num) as u16;
        used |= 3 << (2 * i);
    }
    out.field_order_cnt_list = orders;
    out.frame_num_list = numbers;
    out.used_for_reference_flags = used;
    out.pic_init_qs_minus26 = pps.init_qs as i8;
    out.chroma_qp_index_offset = pps.chroma_qp_offset as i8;
    out.second_chroma_qp_index_offset = pps.second_chroma_qp_offset as i8;
    out.continuation_flag = 1;
    out.pic_init_qp_minus26 = pps.init_qp as i8;
    out.num_ref_idx_l0_active_minus1 = pps.default_refs[0] as u8;
    out.num_ref_idx_l1_active_minus1 = pps.default_refs[1] as u8;
    out.frame_num = p.frame_num as u16;
    out.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
    out.pic_order_cnt_type = sps.poc_type as u8;
    out.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
    out.delta_pic_order_always_zero_flag = sps.delta_pic_order_always_zero as u8;
    out.direct_8x8_inference_flag = sps.direct_8x8_inference as u8;
    out.entropy_coding_mode_flag = pps.cabac as u8;
    out.pic_order_present_flag = pps.bottom_field_pic_order_in_frame as u8;
    out.deblocking_filter_control_present_flag = pps.deblocking_control as u8;
    out.redundant_pic_cnt_present_flag = pps.redundant_pic_cnt as u8;
    out
}

struct Frame {
    /// Fence value of the last submission.
    value: u64,
    /// An upload buffer and its size.
    bitstream: ID3D12Resource,
    bitstream_size: u64,
}

pub struct D3d12VideoDecoder {
    logical: Arc<Logical>,
    desc: VideoDecoderDesc,
    coded: (u32, u32),
    decoder: ID3D12VideoDecoder,
    heap: ID3D12VideoDecoderHeap,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    allocator: ID3D12CommandAllocator,
    list: ID3D12VideoDecodeCommandList,
    slots: u32,
    /// A slice for each slot.
    dpb: ID3D12Resource,
    /// Where pictures come out when `dpb` holds references only.
    output: Option<ID3D12Resource>,
    queries: ID3D12QueryHeap,
    statistics: ID3D12Resource,
    frame: Mutex<Frame>,
}

// COM objects are free threaded; recording and submission are serialized by `frame`.
unsafe impl Send for D3d12VideoDecoder {}
unsafe impl Sync for D3d12VideoDecoder {}

const CONFIGURATION: D3D12_VIDEO_DECODE_CONFIGURATION = D3D12_VIDEO_DECODE_CONFIGURATION {
    DecodeProfile: D3D12_VIDEO_DECODE_PROFILE_H264,
    BitstreamEncryption: D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE,
    InterlaceType: D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE,
};

fn upload_buffer(logical: &Logical, size: u64) -> Result<ID3D12Resource> {
    super::raytracing::buffer(logical, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)
}

impl D3d12VideoDecoder {
    pub fn new(logical: Arc<Logical>, desc: &VideoDecoderDesc) -> Result<Self> {
        let VideoCodec::H264 = desc.codec;
        let video: ID3D12VideoDevice = match super::video_device(&logical.device) {
            Ok(v) => v.cast(),
            Err(_) => logical.device.cast(),
        }
        .map_err(|e| Error::Unsupported(format!("video decoding on this device: {e}")))?;
        let device4: ID3D12Device4 = logical.device.cast().map_err(|_| Error::Unsupported("ID3D12Device4".into()))?;
        let (w, mut h) = (desc.width.next_multiple_of(16), desc.height.next_multiple_of(16));
        unsafe {
            let mut support = D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT {
                Configuration: CONFIGURATION,
                Width: w,
                Height: h,
                DecodeFormat: DXGI_FORMAT_NV12,
                FrameRate: DXGI_RATIONAL { Numerator: 30, Denominator: 1 },
                ..Default::default()
            };
            let asked = video.CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_SUPPORT, &mut support as *mut _ as *mut _, size_of_val(&support) as u32);
            if asked.is_err() || !support.SupportFlags.contains(D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED) || support.DecodeTier == D3D12_VIDEO_DECODE_TIER_NOT_SUPPORTED {
                return Err(Error::Unsupported(format!("H.264 decoding of {}x{} on this device (D3D12 video decode)", desc.width, desc.height)));
            }
            let flags = support.ConfigurationFlags;
            if flags.contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_HEIGHT_ALIGNMENT_MULTIPLE_32_REQUIRED) {
                h = h.next_multiple_of(32);
            }
            let reference_only = flags.contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED);
            let slots = desc.max_references + 1;

            let decoder: ID3D12VideoDecoder = video.CreateVideoDecoder(&D3D12_VIDEO_DECODER_DESC { NodeMask: 0, Configuration: CONFIGURATION }).map_err(hr("Unable to create the video decoder"))?;
            let heap: ID3D12VideoDecoderHeap = video
                .CreateVideoDecoderHeap(&D3D12_VIDEO_DECODER_HEAP_DESC {
                    NodeMask: 0,
                    Configuration: CONFIGURATION,
                    DecodeWidth: w,
                    DecodeHeight: h,
                    Format: DXGI_FORMAT_NV12,
                    MaxDecodePictureBufferCount: slots,
                    ..Default::default()
                })
                .map_err(hr("Unable to create the video decoder heap"))?;

            let d = &logical.device;
            let queue: ID3D12CommandQueue = d.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE, ..Default::default() }).map_err(hr("Unable to create the video decode queue"))?;
            let fence: ID3D12Fence = d.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(hr("Unable to create Fence"))?;
            let allocator: ID3D12CommandAllocator = d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE).map_err(hr("Unable to create Command Allocator"))?;
            let list: ID3D12VideoDecodeCommandList = device4.CreateCommandList1(0, D3D12_COMMAND_LIST_TYPE_VIDEO_DECODE, D3D12_COMMAND_LIST_FLAG_NONE).map_err(hr("Unable to create the video decode command list"))?;
            super::set_name(&queue, "compushady video decode queue");

            let texture = |slices: u32, flags: D3D12_RESOURCE_FLAGS| -> Result<ID3D12Resource> {
                let tdesc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: w as u64,
                    Height: h,
                    DepthOrArraySize: slices as u16,
                    MipLevels: 1,
                    Format: DXGI_FORMAT_NV12,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
                    Flags: flags,
                    ..Default::default()
                };
                let props = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                let mut r: Option<ID3D12Resource> = None;
                d.CreateCommittedResource(&props, D3D12_HEAP_FLAG_NONE, &tdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut r).map_err(hr("Unable to create the video pictures"))?;
                r.ok_or_else(|| Error::Backend("Unable to create the video pictures".into()))
            };
            let (dpb, output) = if reference_only {
                (texture(slots, D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)?, Some(texture(1, D3D12_RESOURCE_FLAG_NONE)?))
            } else {
                (texture(slots, D3D12_RESOURCE_FLAG_NONE)?, None)
            };

            let mut queries: Option<ID3D12QueryHeap> = None;
            d.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_VIDEO_DECODE_STATISTICS, Count: 1, NodeMask: 0 }, &mut queries).map_err(hr("Unable to create the video decode query"))?;
            let queries = queries.ok_or_else(|| Error::Backend("Unable to create the video decode query".into()))?;
            let statistics = readable_buffer(&logical, 256)?;
            // Grown when a picture needs more.
            let bitstream_size = (w as u64 * h as u64 / 2).max(65536);
            let bitstream = upload_buffer(&logical, bitstream_size)?;
            Ok(Self {
                logical: logical.clone(),
                desc: *desc,
                coded: (w, h),
                decoder,
                heap,
                queue,
                fence,
                allocator,
                list,
                slots,
                dpb,
                output,
                queries,
                statistics,
                frame: Mutex::new(Frame { value: 0, bitstream, bitstream_size }),
            })
        }
    }

    /// Transitions of both planes of slot `slot`.
    fn slot_planes(&self, slot: u32, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> [D3D12_RESOURCE_BARRIER; 2] {
        [transition(&self.dpb, slot, before, after), transition(&self.dpb, slot + self.slots, before, after)]
    }

    fn wait(&self, value: u64) -> Result<()> {
        unsafe {
            if self.fence.GetCompletedValue() < value {
                self.fence.SetEventOnCompletion(value, HANDLE::default()).map_err(|e| self.logical.or_lost(hr("unable to wait for the video decode")(e)))?;
            }
        }
        match self.logical.removed() {
            Some(reason) => Err(Error::DeviceLost { reason, report: None }),
            None => Ok(()),
        }
    }
}

impl VideoDecoderImpl for D3d12VideoDecoder {
    fn decode(&self, _stream: &Stream, p: &Picture, target: &dyn ResourceImpl) -> Result<()> {
        let dst = target.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Texture object".into()))?;
        let (cw, ch) = p.sps.coded_size();
        if cw > self.coded.0 || ch > self.coded.1 {
            return Err(Error::Unsupported(format!("a video of {cw}x{ch} cropped to {}x{}", self.desc.width, self.desc.height)));
        }
        let mut guard = self.frame.lock().unwrap();
        let frame = &mut *guard;
        self.wait(frame.value)?;

        let size = p.data.len() as u64;
        if size > frame.bitstream_size {
            let larger = size.next_multiple_of(65536);
            frame.bitstream = upload_buffer(&self.logical, larger)?;
            frame.bitstream_size = larger;
        }
        unsafe {
            let mut at = std::ptr::null_mut();
            frame.bitstream.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut at)).map_err(hr("unable to map the video bitstream"))?;
            std::ptr::copy_nonoverlapping(p.data.as_ptr(), at as *mut u8, p.data.len());
            frame.bitstream.Unmap(0, None);
        }

        let mut params = pic_params(p, frame.value as u32 + 1);
        let lists = p.pps.scaling.or(p.sps.scaling).unwrap_or(FLAT);
        let mut matrix = Qmatrix { l4x4: lists.l4x4, l8x8: lists.l8x8 };
        let ends = p.slices[1..].iter().copied().chain([p.data.len() as u32]);
        let mut slices: Vec<SliceShort> = p.slices.iter().zip(ends).map(|(at, end)| SliceShort { location: *at, bytes: end - at, bad_chopping: 0 }).collect();
        let argument = |kind, data: *mut std::ffi::c_void, size: usize| D3D12_VIDEO_DECODE_FRAME_ARGUMENT { Type: kind, Size: size as u32, pData: data };

        // Surfaces are indexed by slot; null where this picture refers to none.
        let named = |slot: u32| slot == p.slot as u32 || p.references.iter().any(|r| r.slot == Some(slot as usize));
        let mut textures: Vec<Option<ID3D12Resource>> = (0..self.slots).map(|s| named(s).then(|| self.dpb.clone())).collect();
        let mut subresources: Vec<u32> = (0..self.slots).collect();
        let mut heaps: Vec<Option<ID3D12VideoDecoderHeap>> = (0..self.slots).map(|s| named(s).then(|| self.heap.clone())).collect();
        let mut input = D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS {
            NumFrameArguments: 3,
            ReferenceFrames: D3D12_VIDEO_DECODE_REFERENCE_FRAMES {
                NumTexture2Ds: self.slots,
                ppTexture2Ds: textures.as_mut_ptr(),
                pSubresources: subresources.as_mut_ptr(),
                ppHeaps: heaps.as_mut_ptr(),
            },
            CompressedBitstream: D3D12_VIDEO_DECODE_COMPRESSED_BITSTREAM { pBuffer: weak(&frame.bitstream), Offset: 0, Size: size },
            // Borrowed, as `weak` does for resources.
            pHeap: unsafe { std::mem::transmute_copy(&self.heap) },
            ..Default::default()
        };
        input.FrameArguments[0] = argument(D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS, &raw mut params as *mut _, size_of::<PicParams>());
        input.FrameArguments[1] = argument(D3D12_VIDEO_DECODE_ARGUMENT_TYPE_INVERSE_QUANTIZATION_MATRIX, &raw mut matrix as *mut _, size_of::<Qmatrix>());
        input.FrameArguments[2] = argument(D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL, slices.as_mut_ptr() as *mut _, size_of::<SliceShort>() * slices.len());

        let slot = p.slot as u32;
        let space = DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709;
        let output = match &self.output {
            // The picture apart from the reference, the colours untouched.
            Some(out) => D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS {
                pOutputTexture2D: weak(out),
                OutputSubresource: 0,
                ConversionArguments: D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS { Enable: true.into(), pReferenceTexture2D: weak(&self.dpb), ReferenceSubresource: slot, OutputColorSpace: space, DecodeColorSpace: space },
            },
            None => D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS { pOutputTexture2D: weak(&self.dpb), OutputSubresource: slot, ConversionArguments: Default::default() },
        };

        let (c, r, w) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_VIDEO_DECODE_READ, D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE);
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        let mut before: Vec<D3D12_RESOURCE_BARRIER> = self.slot_planes(slot, c, w).into();
        let mut after: Vec<D3D12_RESOURCE_BARRIER> = self.slot_planes(slot, w, c).into();
        for s in p.references.iter().filter_map(|r| r.slot) {
            before.extend(self.slot_planes(s as u32, c, r));
            after.extend(self.slot_planes(s as u32, r, c));
        }
        if let Some(out) = &self.output {
            before.push(transition(out, all, c, w));
            after.push(transition(out, all, w, c));
        }

        let l = &self.list;
        let recorded = unsafe {
            self.allocator.Reset().map_err(hr("unable to reset the video Command Allocator"))?;
            l.Reset(&self.allocator).map_err(hr("unable to reset the video Command List"))?;
            l.ResourceBarrier(&before);
            l.DecodeFrame(&self.decoder, &output, &input);
            // As a timestamp, this query only ends.
            l.EndQuery(&self.queries, D3D12_QUERY_TYPE_VIDEO_DECODE_STATISTICS, 0);
            l.ResourceBarrier(&after);
            l.ResourceBarrier(&[transition(&self.statistics, all, c, D3D12_RESOURCE_STATE_COPY_DEST)]);
            l.ResolveQueryData(&self.queries, D3D12_QUERY_TYPE_VIDEO_DECODE_STATISTICS, 0, 1, &self.statistics, 0);
            l.ResourceBarrier(&[transition(&self.statistics, all, D3D12_RESOURCE_STATE_COPY_DEST, c)]);
            l.Close().map_err(hr("unable to close the video Command List"))
        };
        drop((before, after, textures, heaps));
        recorded.map_err(|e| self.logical.or_lost(e))?;
        let value = frame.value + 1;
        unsafe {
            let _q = self.logical.queue_lock.hold();
            self.queue.ExecuteCommandLists(&[Some(l.cast().unwrap())]);
            self.queue.Signal(&self.fence, value).map_err(|e| self.logical.or_lost(hr("unable to signal Fence")(e)))?;
            // The copy, on the main queue, after the decode.
            self.logical.main().queue.Wait(&self.fence, value).map_err(|e| self.logical.or_lost(hr("unable to wait for the video decode")(e)))?;
        }
        frame.value = value;

        // The slot goes back to COMMON whatever comes next.
        let (src, src_sub, planes) = match &self.output {
            Some(out) => (out, 0, 1),
            None => (&self.dpb, slot, self.slots),
        };
        let copied = self.logical.submit_async(|l| {
            let [left, _, top, _] = p.sps.crop;
            let (copy, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            let subs = [src_sub, src_sub + planes];
            unsafe {
                l.ResourceBarrier(&[transition(src, subs[0], c, copy), transition(src, subs[1], c, copy), transition(&dst.resource, all, c, dest)]);
                for (plane, half) in [(0u32, 1), (1, 2)] {
                    let place = |resource: &ID3D12Resource, sub| D3D12_TEXTURE_COPY_LOCATION {
                        pResource: weak(resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: sub },
                    };
                    let (x, y) = (left / half, top / half);
                    let region = D3D12_BOX { left: x, top: y, front: 0, right: x + self.desc.width / half, bottom: y + self.desc.height / half, back: 1 };
                    l.CopyTextureRegion(&place(&dst.resource, plane), 0, 0, 0, &place(src, subs[plane as usize]), Some(&region));
                }
                l.ResourceBarrier(&[transition(src, subs[0], copy, c), transition(src, subs[1], copy, c), transition(&dst.resource, all, dest, c)]);
            }
            Ok(())
        })?;
        self.logical.wait_for(MAIN, copied)?;
        self.wait(value)?;

        let status = unsafe {
            let mut at = std::ptr::null_mut();
            self.statistics.Map(0, None, Some(&mut at)).map_err(hr("unable to map the video decode status"))?;
            let s = std::ptr::read_unaligned(at as *const D3D12_QUERY_DATA_VIDEO_DECODE_STATISTICS);
            self.statistics.Unmap(0, None);
            s.Status as i32
        };
        // CONTINUE: a damaged picture, concealed.
        match D3D12_VIDEO_DECODE_STATUS(status) {
            D3D12_VIDEO_DECODE_STATUS_OK | D3D12_VIDEO_DECODE_STATUS_CONTINUE | D3D12_VIDEO_DECODE_STATUS_RATE_EXCEEDED => Ok(()),
            _ => Err(Error::Backend(format!("the video picture failed to decode (D3D12 status {status})"))),
        }
    }
}

impl Drop for D3d12VideoDecoder {
    fn drop(&mut self) {
        let value = self.frame.get_mut().map(|f| f.value).unwrap_or(0);
        let _ = self.wait(value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxva_layouts() {
        assert_eq!(size_of::<PicParams>(), 1040);
        assert_eq!(std::mem::offset_of!(PicParams, ref_frame_list), 16);
        assert_eq!(std::mem::offset_of!(PicParams, frame_num_list), 176);
        assert_eq!(std::mem::offset_of!(PicParams, slice_group_map), 230);
        assert_eq!((size_of::<Qmatrix>(), size_of::<SliceShort>()), (224, 10));
    }
}
