//! H.264, H.265 and AV1 decoding through Vulkan Video (VK_KHR_video_decode_queue and the
//! extension of each codec).
//!
//! Pictures decode on the device's video decode queue into the layers of one image, the decoded
//! picture buffer; the main queue then copies the part shown into the
//! caller's texture. Where the device writes its output apart from the references
//! (`DPB_AND_OUTPUT_DISTINCT`), it is a second image that is copied. Vulkan takes the parameter
//! sets (for AV1, the frame headers too) and the state of the references as structures and parses
//! the slice headers itself: the rest is in `crate::video_stream` and the parsers it names.

use std::ffi::{CStr, c_void};
use std::ptr;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::native as std_video;

use super::format::vk_format;
use super::resource::{Kind, VulkanResource};
use super::video::{align, allocate, at, image_barrier};
use super::{Logical, lost_or};
use crate::backend::{HeapType, ResourceImpl, VideoDecoderImpl};
use crate::h264_decode::{Pps, ScalingLists, Sps};
use crate::video_stream::{Picture, Stream, Unit};
use crate::{av1_decode, h264_decode, h265_decode};
use crate::{Error, Result, VideoCodec, VideoDecoderDesc};

/// The device's video decode queue.
pub(crate) struct DecodeQueue {
    pub queue: vk::Queue,
    pub family: u32,
    /// Guards the queue (external synchronization); the encoder's where they share it.
    pub lock: Arc<Mutex<()>>,
    /// The family tells how operations went.
    pub status: bool,
    /// What it decodes, of the codecs whose extension is enabled.
    pub codecs: vk::VideoCodecOperationFlagsKHR,
    pub instance_fns: ash::khr::video_queue::Instance,
    pub fns: ash::khr::video_queue::Device,
    pub decode_fns: ash::khr::video_decode_queue::Device,
}

/// The device extensions video decoding needs (synchronization2 too below Vulkan 1.3), with one
/// or more of [`CODECS`].
pub(crate) const EXTENSIONS: [&CStr; 2] = [ash::khr::video_queue::NAME, ash::khr::video_decode_queue::NAME];

/// The extension of each codec, and its operation.
pub(crate) const CODECS: [(&CStr, vk::VideoCodecOperationFlagsKHR); 3] = [
    (ash::khr::video_decode_h264::NAME, vk::VideoCodecOperationFlagsKHR::DECODE_H264),
    (ash::khr::video_decode_h265::NAME, vk::VideoCodecOperationFlagsKHR::DECODE_H265),
    (ash::khr::video_decode_av1::NAME, vk::VideoCodecOperationFlagsKHR::DECODE_AV1),
];

/// The queue family for the device's decoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeFamily {
    pub index: u32,
    /// It answers result status queries.
    pub status: bool,
    pub codecs: vk::VideoCodecOperationFlagsKHR,
}

/// The family that decodes the most codecs of `codecs`.
pub(crate) unsafe fn decode_family(i: &ash::Instance, physical: vk::PhysicalDevice, codecs: vk::VideoCodecOperationFlagsKHR) -> Option<DecodeFamily> {
    unsafe {
        let n = i.get_physical_device_queue_family_properties2_len(physical);
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); n];
        let mut status = vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); n];
        let mut props: Vec<vk::QueueFamilyProperties2> = video.iter_mut().zip(&mut status).map(|(v, s)| vk::QueueFamilyProperties2::default().push_next(v).push_next(s)).collect();
        i.get_physical_device_queue_family_properties2(physical, &mut props);
        let flags: Vec<vk::QueueFlags> = props.iter().map(|p| p.queue_family_properties.queue_flags).collect();
        drop(props);
        (0..n)
            .filter(|&f| flags[f].contains(vk::QueueFlags::VIDEO_DECODE_KHR))
            .map(|f| DecodeFamily { index: f as u32, status: status[f].query_result_status_support != 0, codecs: video[f].video_codec_operations & codecs })
            .filter(|f| !f.codecs.is_empty())
            .max_by_key(|f| (f.codecs.as_raw().count_ones(), std::cmp::Reverse(f.index)))
    }
}

/// The codecs' parts of a video profile, for one of them to be chained into it.
struct Profiles {
    codec: VideoCodec,
    depth: vk::VideoComponentBitDepthFlagsKHR,
    h264: vk::VideoDecodeH264ProfileInfoKHR<'static>,
    h265: vk::VideoDecodeH265ProfileInfoKHR<'static>,
    av1: vk::VideoDecodeAV1ProfileInfoKHR<'static>,
}

impl Profiles {
    fn new(codec: VideoCodec, bits: u32) -> Self {
        Self {
            codec,
            depth: if bits == 10 { vk::VideoComponentBitDepthFlagsKHR::TYPE_10 } else { vk::VideoComponentBitDepthFlagsKHR::TYPE_8 },
            h264: vk::VideoDecodeH264ProfileInfoKHR::default()
                .std_profile_idc(std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH)
                .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE),
            h265: vk::VideoDecodeH265ProfileInfoKHR::default().std_profile_idc(profile_265(bits)),
            av1: vk::VideoDecodeAV1ProfileInfoKHR::default().std_profile(std_video::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN).film_grain_support(false),
        }
    }

    /// The codec's profile of 4:2:0 pictures.
    fn get(&mut self) -> vk::VideoProfileInfoKHR<'_> {
        let profile = vk::VideoProfileInfoKHR::default()
            .video_codec_operation(operation(self.codec))
            .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
            .luma_bit_depth(self.depth)
            .chroma_bit_depth(self.depth);
        match self.codec {
            VideoCodec::H264 => profile.push_next(&mut self.h264),
            VideoCodec::H265 => profile.push_next(&mut self.h265),
            VideoCodec::Av1 => profile.push_next(&mut self.av1),
        }
    }
}

fn profile_265(bits: u32) -> std_video::StdVideoH265ProfileIdc {
    if bits == 10 { std_video::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN_10 } else { std_video::StdVideoH265ProfileIdc_STD_VIDEO_H265_PROFILE_IDC_MAIN }
}

fn operation(codec: VideoCodec) -> vk::VideoCodecOperationFlagsKHR {
    match codec {
        VideoCodec::H264 => vk::VideoCodecOperationFlagsKHR::DECODE_H264,
        VideoCodec::H265 => vk::VideoCodecOperationFlagsKHR::DECODE_H265,
        VideoCodec::Av1 => vk::VideoCodecOperationFlagsKHR::DECODE_AV1,
    }
}

/// The position of `level_idc` among the levels, which is how Vulkan names them.
fn level(level_idc: u8) -> std_video::StdVideoH264LevelIdc {
    const LEVELS: [u8; 19] = [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
    LEVELS.iter().position(|l| *l >= level_idc).unwrap_or(LEVELS.len() - 1) as std_video::StdVideoH264LevelIdc
}

fn scaling(lists: &ScalingLists) -> std_video::StdVideoH264ScalingLists {
    // The six 4x4 lists, the intra and inter luma 8x8 ones.
    let mut out = std_video::StdVideoH264ScalingLists { scaling_list_present_mask: 0xff, use_default_scaling_matrix_mask: 0, ScalingList4x4: lists.l4x4, ScalingList8x8: [[16; 64]; 6] };
    out.ScalingList8x8[..2].copy_from_slice(&lists.l8x8);
    out
}

/// `sps` for Vulkan, pointing into it and at `lists`.
fn std_sps(sps: &Sps, lists: &Option<std_video::StdVideoH264ScalingLists>, max_level: std_video::StdVideoH264LevelIdc) -> std_video::StdVideoH264SequenceParameterSet {
    let mut s: std_video::StdVideoH264SequenceParameterSet = unsafe { std::mem::zeroed() };
    let bit = |n: u32| (sps.constraints >> (7 - n) & 1) as u32;
    s.flags.set_constraint_set0_flag(bit(0));
    s.flags.set_constraint_set1_flag(bit(1));
    s.flags.set_constraint_set2_flag(bit(2));
    s.flags.set_constraint_set3_flag(bit(3));
    s.flags.set_constraint_set4_flag(bit(4));
    s.flags.set_constraint_set5_flag(bit(5));
    s.flags.set_frame_mbs_only_flag(1);
    s.flags.set_direct_8x8_inference_flag(sps.direct_8x8_inference as u32);
    s.flags.set_delta_pic_order_always_zero_flag(sps.delta_pic_order_always_zero as u32);
    s.flags.set_gaps_in_frame_num_value_allowed_flag(sps.gaps_in_frame_num_allowed as u32);
    s.profile_idc = match sps.profile_idc {
        66 => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE,
        77 => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
        _ => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
    };
    s.level_idc = level(sps.level_idc).min(max_level);
    s.chroma_format_idc = std_video::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    s.seq_parameter_set_id = sps.id as u8;
    s.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
    s.pic_order_cnt_type = sps.poc_type as std_video::StdVideoH264PocType;
    s.offset_for_non_ref_pic = sps.offset_for_non_ref_pic;
    s.offset_for_top_to_bottom_field = sps.offset_for_top_to_bottom_field;
    s.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
    s.num_ref_frames_in_pic_order_cnt_cycle = sps.offset_for_ref_frame.len() as u8;
    s.max_num_ref_frames = sps.max_num_ref_frames as u8;
    s.pic_width_in_mbs_minus1 = sps.width_mbs - 1;
    s.pic_height_in_map_units_minus1 = sps.height_mbs - 1;
    if sps.crop != [0; 4] {
        // In chroma samples (2 luma samples for 4:2:0).
        s.flags.set_frame_cropping_flag(1);
        [s.frame_crop_left_offset, s.frame_crop_right_offset, s.frame_crop_top_offset, s.frame_crop_bottom_offset] = sps.crop.map(|c| c / 2);
    }
    if !sps.offset_for_ref_frame.is_empty() {
        s.pOffsetForRefFrame = sps.offset_for_ref_frame.as_ptr();
    }
    if let Some(l) = lists {
        s.flags.set_seq_scaling_matrix_present_flag(1);
        s.pScalingLists = l;
    }
    s
}

fn std_pps(pps: &Pps, lists: &Option<std_video::StdVideoH264ScalingLists>) -> std_video::StdVideoH264PictureParameterSet {
    let mut p: std_video::StdVideoH264PictureParameterSet = unsafe { std::mem::zeroed() };
    p.flags.set_transform_8x8_mode_flag(pps.transform_8x8 as u32);
    p.flags.set_redundant_pic_cnt_present_flag(pps.redundant_pic_cnt as u32);
    p.flags.set_constrained_intra_pred_flag(pps.constrained_intra_pred as u32);
    p.flags.set_deblocking_filter_control_present_flag(pps.deblocking_control as u32);
    p.flags.set_weighted_pred_flag(pps.weighted_pred as u32);
    p.flags.set_bottom_field_pic_order_in_frame_present_flag(pps.bottom_field_pic_order_in_frame as u32);
    p.flags.set_entropy_coding_mode_flag(pps.cabac as u32);
    p.seq_parameter_set_id = pps.sps as u8;
    p.pic_parameter_set_id = pps.id as u8;
    p.num_ref_idx_l0_default_active_minus1 = pps.default_refs[0] as u8;
    p.num_ref_idx_l1_default_active_minus1 = pps.default_refs[1] as u8;
    p.weighted_bipred_idc = pps.weighted_bipred as std_video::StdVideoH264WeightedBipredIdc;
    p.pic_init_qp_minus26 = pps.init_qp as i8;
    p.pic_init_qs_minus26 = pps.init_qs as i8;
    p.chroma_qp_index_offset = pps.chroma_qp_offset as i8;
    p.second_chroma_qp_index_offset = pps.second_chroma_qp_offset as i8;
    if let Some(l) = lists {
        p.flags.set_pic_scaling_matrix_present_flag(1);
        p.pScalingLists = l;
    }
    p
}

/// The position of `level_idc` (30 times the level) among the levels.
fn level_265(level_idc: u8) -> std_video::StdVideoH265LevelIdc {
    const LEVELS: [u8; 13] = [30, 60, 63, 90, 93, 120, 123, 150, 153, 156, 180, 183, 186];
    LEVELS.iter().position(|l| *l >= level_idc).unwrap_or(LEVELS.len() - 1) as std_video::StdVideoH265LevelIdc
}

fn scaling_265(l: &h265_decode::ScalingLists) -> std_video::StdVideoH265ScalingLists {
    std_video::StdVideoH265ScalingLists { ScalingList4x4: l.l4x4, ScalingList8x8: l.l8x8, ScalingList16x16: l.l16x16, ScalingList32x32: l.l32x32, ScalingListDCCoef16x16: l.dc16, ScalingListDCCoef32x32: l.dc32 }
}

/// What the parameter sets of an H.265 SPS point at.
struct Sps265 {
    level: std_video::StdVideoH265ProfileTierLevel,
    buffering: std_video::StdVideoH265DecPicBufMgr,
    scaling: Option<std_video::StdVideoH265ScalingLists>,
    sets: Vec<std_video::StdVideoH265ShortTermRefPicSet>,
    long_term: std_video::StdVideoH265LongTermRefPicsSps,
}

impl Sps265 {
    fn new(sps: &h265_decode::Sps, max_level: u32) -> Self {
        // SAFETY: plain C structures, valid as zeros.
        let mut out = unsafe {
            Self { level: std::mem::zeroed(), buffering: std::mem::zeroed(), scaling: sps.scaling.as_ref().map(scaling_265), sets: Vec::new(), long_term: std::mem::zeroed() }
        };
        out.level.flags.set_general_tier_flag(sps.high_tier as u32);
        out.level.flags.set_general_progressive_source_flag(sps.source_flags >> 3 & 1);
        out.level.flags.set_general_interlaced_source_flag(sps.source_flags >> 2 & 1);
        out.level.flags.set_general_non_packed_constraint_flag(sps.source_flags >> 1 & 1);
        out.level.flags.set_general_frame_only_constraint_flag(sps.source_flags & 1);
        out.level.general_profile_idc = profile_265(sps.bits);
        out.level.general_level_idc = (level_265(sps.level_idc) as u32).min(max_level) as std_video::StdVideoH265LevelIdc;
        for (i, [references, reorder, latency]) in sps.buffering.into_iter().enumerate() {
            out.buffering.max_dec_pic_buffering_minus1[i] = references as u8;
            out.buffering.max_num_reorder_pics[i] = reorder as u8;
            out.buffering.max_latency_increase_plus1[i] = latency;
        }
        for set in &sps.short_term_sets {
            // As coded without prediction: the sets are the same.
            let mut s: std_video::StdVideoH265ShortTermRefPicSet = unsafe { std::mem::zeroed() };
            (s.num_negative_pics, s.num_positive_pics) = (set.before.len() as u8, set.after.len() as u8);
            for (list, steps, used) in [(&set.before, &mut s.delta_poc_s0_minus1, &mut s.used_by_curr_pic_s0_flag), (&set.after, &mut s.delta_poc_s1_minus1, &mut s.used_by_curr_pic_s1_flag)] {
                let mut last = 0;
                for (i, (at, u)) in list.iter().enumerate() {
                    steps[i] = ((at - last).abs() - 1) as u16;
                    last = *at;
                    *used |= (*u as u16) << i;
                }
            }
            out.sets.push(s);
        }
        for (i, (lsb, used)) in sps.long_term.iter().enumerate() {
            out.long_term.lt_ref_pic_poc_lsb_sps[i] = *lsb;
            out.long_term.used_by_curr_pic_lt_sps_flag |= (*used as u32) << i;
        }
        out
    }

    /// The VPS Vulkan wants, from what the SPS repeats of it.
    fn vps(&self, sps: &h265_decode::Sps) -> std_video::StdVideoH265VideoParameterSet {
        let mut v: std_video::StdVideoH265VideoParameterSet = unsafe { std::mem::zeroed() };
        v.flags.set_vps_temporal_id_nesting_flag(sps.temporal_id_nesting as u32);
        v.flags.set_vps_sub_layer_ordering_info_present_flag(1);
        v.vps_video_parameter_set_id = sps.vps as u8;
        v.vps_max_sub_layers_minus1 = (sps.max_sub_layers - 1) as u8;
        v.pDecPicBufMgr = &self.buffering;
        v.pProfileTierLevel = &self.level;
        v
    }

    fn sps(&self, sps: &h265_decode::Sps) -> std_video::StdVideoH265SequenceParameterSet {
        let mut s: std_video::StdVideoH265SequenceParameterSet = unsafe { std::mem::zeroed() };
        s.flags.set_sps_temporal_id_nesting_flag(sps.temporal_id_nesting as u32);
        s.flags.set_sps_sub_layer_ordering_info_present_flag(1);
        s.flags.set_amp_enabled_flag(sps.amp as u32);
        s.flags.set_sample_adaptive_offset_enabled_flag(sps.sao as u32);
        s.flags.set_long_term_ref_pics_present_flag(sps.long_term_present as u32);
        s.flags.set_sps_temporal_mvp_enabled_flag(sps.temporal_mvp as u32);
        s.flags.set_strong_intra_smoothing_enabled_flag(sps.strong_intra_smoothing as u32);
        s.chroma_format_idc = std_video::StdVideoH265ChromaFormatIdc_STD_VIDEO_H265_CHROMA_FORMAT_IDC_420;
        (s.pic_width_in_luma_samples, s.pic_height_in_luma_samples) = (sps.width, sps.height);
        s.sps_video_parameter_set_id = sps.vps as u8;
        s.sps_max_sub_layers_minus1 = (sps.max_sub_layers - 1) as u8;
        s.sps_seq_parameter_set_id = sps.id as u8;
        (s.bit_depth_luma_minus8, s.bit_depth_chroma_minus8) = ((sps.bits - 8) as u8, (sps.bits - 8) as u8);
        s.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
        s.log2_min_luma_coding_block_size_minus3 = (sps.log2_min_cb - 3) as u8;
        s.log2_diff_max_min_luma_coding_block_size = sps.log2_diff_cb as u8;
        s.log2_min_luma_transform_block_size_minus2 = (sps.log2_min_tb - 2) as u8;
        s.log2_diff_max_min_luma_transform_block_size = sps.log2_diff_tb as u8;
        s.max_transform_hierarchy_depth_inter = sps.transform_depth_inter as u8;
        s.max_transform_hierarchy_depth_intra = sps.transform_depth_intra as u8;
        s.num_short_term_ref_pic_sets = self.sets.len() as u8;
        s.num_long_term_ref_pics_sps = sps.long_term.len() as u8;
        if let Some(pcm) = &sps.pcm {
            s.flags.set_pcm_enabled_flag(1);
            s.flags.set_pcm_loop_filter_disabled_flag(pcm.loop_filter_disabled as u32);
            s.pcm_sample_bit_depth_luma_minus1 = (pcm.luma_bits - 1) as u8;
            s.pcm_sample_bit_depth_chroma_minus1 = (pcm.chroma_bits - 1) as u8;
            s.log2_min_pcm_luma_coding_block_size_minus3 = (pcm.log2_min - 3) as u8;
            s.log2_diff_max_min_pcm_luma_coding_block_size = pcm.log2_diff as u8;
        }
        if sps.crop != [0; 4] {
            s.flags.set_conformance_window_flag(1);
            [s.conf_win_left_offset, s.conf_win_right_offset, s.conf_win_top_offset, s.conf_win_bottom_offset] = sps.crop.map(|c| c / 2);
        }
        if let Some(l) = &self.scaling {
            s.flags.set_scaling_list_enabled_flag(1);
            s.flags.set_sps_scaling_list_data_present_flag(1);
            s.pScalingLists = l;
        }
        s.pProfileTierLevel = &self.level;
        s.pDecPicBufMgr = &self.buffering;
        if !self.sets.is_empty() {
            s.pShortTermRefPicSet = self.sets.as_ptr();
        }
        if !sps.long_term.is_empty() {
            s.pLongTermRefPicsSps = &self.long_term;
        }
        s
    }
}

fn std_pps_265(pps: &h265_decode::Pps, sps: &h265_decode::Sps, lists: &Option<std_video::StdVideoH265ScalingLists>) -> std_video::StdVideoH265PictureParameterSet {
    let mut p: std_video::StdVideoH265PictureParameterSet = unsafe { std::mem::zeroed() };
    p.flags.set_dependent_slice_segments_enabled_flag(pps.dependent_slice_segments as u32);
    p.flags.set_output_flag_present_flag(pps.output_flag_present as u32);
    p.flags.set_sign_data_hiding_enabled_flag(pps.sign_data_hiding as u32);
    p.flags.set_cabac_init_present_flag(pps.cabac_init_present as u32);
    p.flags.set_constrained_intra_pred_flag(pps.constrained_intra_pred as u32);
    p.flags.set_transform_skip_enabled_flag(pps.transform_skip as u32);
    p.flags.set_cu_qp_delta_enabled_flag(pps.cu_qp_delta_depth.is_some() as u32);
    p.flags.set_pps_slice_chroma_qp_offsets_present_flag(pps.slice_chroma_qp_offsets as u32);
    p.flags.set_weighted_pred_flag(pps.weighted_pred as u32);
    p.flags.set_weighted_bipred_flag(pps.weighted_bipred as u32);
    p.flags.set_transquant_bypass_enabled_flag(pps.transquant_bypass as u32);
    p.flags.set_entropy_coding_sync_enabled_flag(pps.entropy_coding_sync as u32);
    p.flags.set_pps_loop_filter_across_slices_enabled_flag(pps.loop_filter_across_slices as u32);
    p.flags.set_deblocking_filter_control_present_flag(pps.deblocking_control as u32);
    p.flags.set_deblocking_filter_override_enabled_flag(pps.deblocking_override as u32);
    p.flags.set_pps_deblocking_filter_disabled_flag(pps.deblocking_disabled as u32);
    p.flags.set_lists_modification_present_flag(pps.lists_modification as u32);
    p.flags.set_slice_segment_header_extension_present_flag(pps.slice_header_extension as u32);
    p.pps_pic_parameter_set_id = pps.id as u8;
    p.pps_seq_parameter_set_id = pps.sps as u8;
    p.sps_video_parameter_set_id = sps.vps as u8;
    p.num_extra_slice_header_bits = pps.extra_slice_header_bits as u8;
    p.num_ref_idx_l0_default_active_minus1 = pps.default_refs[0] as u8;
    p.num_ref_idx_l1_default_active_minus1 = pps.default_refs[1] as u8;
    p.init_qp_minus26 = pps.init_qp as i8;
    p.diff_cu_qp_delta_depth = pps.cu_qp_delta_depth.unwrap_or(0) as u8;
    (p.pps_cb_qp_offset, p.pps_cr_qp_offset) = (pps.cb_qp_offset as i8, pps.cr_qp_offset as i8);
    (p.pps_beta_offset_div2, p.pps_tc_offset_div2) = (pps.beta_offset_div2 as i8, pps.tc_offset_div2 as i8);
    p.log2_parallel_merge_level_minus2 = pps.parallel_merge as u8;
    // Without tiles these two are 1.
    p.flags.set_uniform_spacing_flag(pps.tiles.as_ref().is_none_or(|t| t.uniform) as u32);
    p.flags.set_loop_filter_across_tiles_enabled_flag(pps.tiles.as_ref().is_none_or(|t| t.loop_filter_across) as u32);
    if let Some(t) = &pps.tiles {
        p.flags.set_tiles_enabled_flag(1);
        (p.num_tile_columns_minus1, p.num_tile_rows_minus1) = ((t.columns - 1) as u8, (t.rows - 1) as u8);
        p.column_width_minus1[..t.widths_minus1.len()].copy_from_slice(&t.widths_minus1);
        p.row_height_minus1[..t.heights_minus1.len()].copy_from_slice(&t.heights_minus1);
    }
    if let Some(l) = lists {
        p.flags.set_pps_scaling_list_data_present_flag(1);
        p.pScalingLists = l;
    }
    p
}

/// `s` for Vulkan, pointing at `color`.
fn std_sequence(s: &av1_decode::Sequence, color: &std_video::StdVideoAV1ColorConfig) -> std_video::StdVideoAV1SequenceHeader {
    let mut h: std_video::StdVideoAV1SequenceHeader = unsafe { std::mem::zeroed() };
    h.flags.set_still_picture(s.still_picture as u32);
    h.flags.set_reduced_still_picture_header(s.reduced_still_picture as u32);
    h.flags.set_use_128x128_superblock(s.superblocks_128 as u32);
    h.flags.set_enable_filter_intra(s.filter_intra as u32);
    h.flags.set_enable_intra_edge_filter(s.intra_edge_filter as u32);
    h.flags.set_enable_interintra_compound(s.interintra_compound as u32);
    h.flags.set_enable_masked_compound(s.masked_compound as u32);
    h.flags.set_enable_warped_motion(s.warped_motion as u32);
    h.flags.set_enable_dual_filter(s.dual_filter as u32);
    h.flags.set_enable_order_hint(s.order_hint as u32);
    h.flags.set_enable_jnt_comp(s.jnt_comp as u32);
    h.flags.set_enable_ref_frame_mvs(s.ref_frame_mvs as u32);
    h.flags.set_frame_id_numbers_present_flag(s.frame_ids as u32);
    h.flags.set_enable_superres(s.superres as u32);
    h.flags.set_enable_cdef(s.cdef as u32);
    h.flags.set_enable_restoration(s.restoration as u32);
    h.flags.set_film_grain_params_present(s.film_grain as u32);
    h.seq_profile = std_video::StdVideoAV1Profile_STD_VIDEO_AV1_PROFILE_MAIN;
    (h.frame_width_bits_minus_1, h.frame_height_bits_minus_1) = ((s.frame_width_bits - 1) as u8, (s.frame_height_bits - 1) as u8);
    (h.max_frame_width_minus_1, h.max_frame_height_minus_1) = ((s.width - 1) as u16, (s.height - 1) as u16);
    h.delta_frame_id_length_minus_2 = s.delta_frame_id_length as u8;
    h.additional_frame_id_length_minus_1 = s.additional_frame_id_length as u8;
    h.order_hint_bits_minus_1 = s.order_hint_bits.saturating_sub(1) as u8;
    h.seq_force_integer_mv = s.force_integer_mv;
    h.seq_force_screen_content_tools = s.force_screen_content_tools;
    h.pColorConfig = color;
    h
}

fn std_color(s: &av1_decode::Sequence) -> std_video::StdVideoAV1ColorConfig {
    let mut c: std_video::StdVideoAV1ColorConfig = unsafe { std::mem::zeroed() };
    c.flags.set_color_range(s.full_range as u32);
    c.flags.set_separate_uv_delta_q(s.separate_uv_delta_q as u32);
    c.flags.set_color_description_present_flag(s.color_described as u32);
    (c.BitDepth, c.subsampling_x, c.subsampling_y) = (s.bits as u8, 1, 1);
    c.color_primaries = s.color[0] as std_video::StdVideoAV1ColorPrimaries;
    c.transfer_characteristics = s.color[1] as std_video::StdVideoAV1TransferCharacteristics;
    c.matrix_coefficients = s.color[2] as std_video::StdVideoAV1MatrixCoefficients;
    c.chroma_sample_position = s.chroma_sample_position as std_video::StdVideoAV1ChromaSamplePosition;
    c
}

fn std_reference_av1(f: &av1_decode::Frame) -> std_video::StdVideoDecodeAV1ReferenceInfo {
    let mut r: std_video::StdVideoDecodeAV1ReferenceInfo = unsafe { std::mem::zeroed() };
    r.flags.set_disable_frame_end_update_cdf(f.disable_frame_end_update_cdf as u32);
    r.flags.set_segmentation_enabled(f.segmentation.enabled as u32);
    r.frame_type = f.frame_type;
    r.RefFrameSignBias = f.sign_bias;
    r.OrderHint = f.order_hint as u8;
    r.SavedOrderHints = f.order_hints;
    r
}

/// A picture to decode, in Vulkan's structures. The pointers are the codec's, chained.
struct Coded<'a> {
    slot: usize,
    size: (u32, u32),
    bytes: usize,
    /// Each reference's slot and `VkVideoDecode*DpbSlotInfoKHR`.
    references: &'a [(usize, *const c_void)],
    /// The picture's own.
    setup: *const c_void,
    /// `VkVideoDecode*PictureInfoKHR`
    picture: *const c_void,
}

struct Sequence {
    header: std_video::StdVideoAV1SequenceHeader,
    /// What the header points at.
    color: std_video::StdVideoAV1ColorConfig,
}

impl Sequence {
    fn new(s: &av1_decode::Sequence) -> Box<Self> {
        let color = std_color(s);
        let mut out = Box::new(Self { header: std_sequence(s, &color), color });
        out.header.pColorConfig = &out.color;
        out
    }
}

struct Frame {
    /// The session was reset, and the images left UNDEFINED.
    started: bool,
    params: vk::VideoSessionParametersKHR,
    /// What `params` holds: the stream's version and the SPS.
    holds: Option<(u64, u32)>,
    /// The AV1 sequence header `params` was made of: NVIDIA's driver (621.47) goes on reading it
    /// where it is, so it lives as long as they do.
    sequence: Option<Box<Sequence>>,
    bitstream: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_size: u64,
    bitstream_map: *mut u8,
}

pub struct VulkanVideoDecoder {
    logical: Arc<Logical>,
    desc: VideoDecoderDesc,
    coded: vk::Extent2D,
    session: vk::VideoSessionKHR,
    memory: Vec<vk::DeviceMemory>,
    slots: u32,
    /// The device's, as the codec numbers them.
    max_level: u32,
    /// Of the bitstream's offset and size.
    alignment: u64,
    /// A layer for each slot.
    dpb: vk::Image,
    dpb_view: vk::ImageView,
    /// The pictures decoded, where they are not the slots (null where they are): a layer, or one
    /// for each slot where a later unit can show them.
    output: vk::Image,
    output_layers: u32,
    output_view: vk::ImageView,
    /// Null where the family answers no result status queries.
    query_pool: vk::QueryPool,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_cmd: vk::CommandBuffer,
    /// Of the decode, then of the copy.
    fence: vk::Fence,
    frame: Mutex<Frame>,
}

// Raw Vulkan handles are plain integers and the mapping is the decoder's own; recording and
// submission are serialized by `frame`.
unsafe impl Send for VulkanVideoDecoder {}
unsafe impl Sync for VulkanVideoDecoder {}

fn video(logical: &Logical, codec: VideoCodec) -> Result<&DecodeQueue> {
    logical.video_decode.as_ref().filter(|v| v.codecs.contains(operation(codec))).ok_or_else(|| {
        Error::Unsupported(format!(
            "{codec:?} decoding on this device (open it with BackendOptions::video or COMPUSHADY_VIDEO=1; needs VK_KHR_video_decode_{} and a queue that decodes it)",
            format!("{codec:?}").to_lowercase()
        ))
    })
}

impl VulkanVideoDecoder {
    pub fn new(logical: Arc<Logical>, desc: &VideoDecoderDesc) -> Result<Self> {
        let vq = video(&logical, desc.codec)?;
        let d = &logical.device;
        let format = vk_format(desc.format()).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let mut profiles = Profiles::new(desc.codec, desc.bits);
        let profiles = [profiles.get()];
        let mut caps_h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut caps_h265 = vk::VideoDecodeH265CapabilitiesKHR::default();
        let mut caps_av1 = vk::VideoDecodeAV1CapabilitiesKHR::default();
        let mut caps_decode = vk::VideoDecodeCapabilitiesKHR::default();
        let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut caps_decode);
        caps = match desc.codec {
            VideoCodec::H264 => caps.push_next(&mut caps_h264),
            VideoCodec::H265 => caps.push_next(&mut caps_h265),
            VideoCodec::Av1 => caps.push_next(&mut caps_av1),
        };
        unsafe { (vq.instance_fns.fp().get_physical_device_video_capabilities_khr)(logical.physical, &profiles[0], &mut caps) }
            .result()
            .map_err(|e| Error::Unsupported(format!("{:?} {}-bit 4:2:0 decoding: {e}", desc.codec, desc.bits)))?;
        let (granularity, min, max) = (caps.picture_access_granularity, caps.min_coded_extent, caps.max_coded_extent);
        let alignment = caps.min_bitstream_buffer_offset_alignment.max(caps.min_bitstream_buffer_size_alignment).max(1);
        let (max_slots, mut max_refs, header_version) = (caps.max_dpb_slots, caps.max_active_reference_pictures, caps.std_header_version);
        let _ = caps;
        // Whole blocks of the codec's largest size, which a stream's pictures can be made of.
        let block = if desc.codec == VideoCodec::H265 { 64 } else { 16 };
        let whole = |size: u32, max: u32| size.next_multiple_of(block).min(max.max(size));
        let coded = vk::Extent2D { width: whole(desc.width, max.width), height: whole(desc.height, max.height) };
        if coded.width < min.width || coded.height < min.height || coded.width > max.width || coded.height > max.height {
            return Err(Error::Unsupported(format!("a {}x{} video ({}x{} to {}x{} on this device)", desc.width, desc.height, min.width, min.height, max.width, max.height)));
        }
        // An AV1 picture uses 7 of the 8 frames its stream keeps.
        let active = if desc.codec == VideoCodec::Av1 { max_refs.min(vk::MAX_VIDEO_AV1_REFERENCES_PER_FRAME_KHR as u32) } else { desc.max_references };
        if desc.codec == VideoCodec::Av1 {
            max_refs = desc.max_references;
        }
        let slots = desc.max_references + 1;
        if slots > max_slots || desc.max_references > max_refs {
            return Err(Error::Unsupported(format!("{} reference pictures ({} on this device)", desc.max_references, max_refs.min(max_slots.saturating_sub(1)))));
        }
        let coincide = caps_decode.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        let max_level = match desc.codec {
            VideoCodec::H264 => caps_h264.max_level_idc as u32,
            VideoCodec::H265 => caps_h265.max_level_idc as u32,
            VideoCodec::Av1 => caps_av1.max_level as u32,
        };
        // AV1 can show a picture later than it decodes it.
        let output_layers = if desc.codec == VideoCodec::Av1 { slots } else { 1 };

        // The pictures: copied from, with what the decoder does with them.
        let (dst, reference, copied) = (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR, vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR, vk::ImageUsageFlags::TRANSFER_SRC);
        let dpb_usage = if coincide { dst | reference | copied } else { reference };
        for usage in if coincide { vec![dpb_usage] } else { vec![dpb_usage, dst | copied] } {
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let info = vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(usage).push_next(&mut list);
            let get = vq.instance_fns.fp().get_physical_device_video_format_properties_khr;
            let mut n = 0u32;
            let no = |e: vk::Result| Error::Unsupported(format!("decoded pictures used as {usage:?}: {e}"));
            unsafe { get(logical.physical, &info, &mut n, ptr::null_mut()) }.result().map_err(no)?;
            let mut formats = vec![vk::VideoFormatPropertiesKHR::default(); n as usize];
            unsafe { get(logical.physical, &info, &mut n, formats.as_mut_ptr()) }.result().map_err(no)?;
            if !formats.iter().any(|f| f.format == format && f.image_tiling == vk::ImageTiling::OPTIMAL) {
                return Err(Error::Unsupported(format!("{} pictures for {usage:?}", desc.format().name().unwrap_or("?"))));
            }
        }

        let mut dec = Self {
            logical: logical.clone(),
            desc: *desc,
            coded,
            session: vk::VideoSessionKHR::null(),
            memory: Vec::new(),
            slots,
            max_level,
            alignment,
            dpb: vk::Image::null(),
            dpb_view: vk::ImageView::null(),
            output: vk::Image::null(),
            output_layers,
            output_view: vk::ImageView::null(),
            query_pool: vk::QueryPool::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            copy_pool: vk::CommandPool::null(),
            copy_cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            frame: Mutex::new(Frame {
                started: false,
                params: vk::VideoSessionParametersKHR::null(),
                holds: None,
                sequence: None,
                bitstream: vk::Buffer::null(),
                bitstream_memory: vk::DeviceMemory::null(),
                bitstream_size: 0,
                bitstream_map: ptr::null_mut(),
            }),
        };
        // From here on Drop releases what was made.
        unsafe {
            let info = vk::VideoSessionCreateInfoKHR::default()
                .queue_family_index(vq.family)
                .video_profile(&profiles[0])
                .picture_format(format)
                .max_coded_extent(coded)
                .reference_picture_format(format)
                .max_dpb_slots(slots)
                .max_active_reference_pictures(active)
                .std_header_version(&header_version);
            (vq.fns.fp().create_video_session_khr)(d.handle(), &info, ptr::null(), &mut dec.session).result().map_err(at("create_video_session_khr"))?;
            let get = vq.fns.fp().get_video_session_memory_requirements_khr;
            let mut n = 0u32;
            get(d.handle(), dec.session, &mut n, ptr::null_mut()).result().map_err(at("get_video_session_memory_requirements_khr"))?;
            let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); n as usize];
            get(d.handle(), dec.session, &mut n, reqs.as_mut_ptr()).result().map_err(at("get_video_session_memory_requirements_khr"))?;
            let mut binds = Vec::new();
            for r in &reqs {
                let m = allocate(&logical, r.memory_requirements, HeapType::Default)?;
                dec.memory.push(m);
                binds.push(vk::BindVideoSessionMemoryInfoKHR::default().memory_bind_index(r.memory_bind_index).memory(m).memory_offset(0).memory_size(r.memory_requirements.size));
            }
            if !binds.is_empty() {
                (vq.fns.fp().bind_video_session_memory_khr)(d.handle(), dec.session, binds.len() as u32, binds.as_ptr()).result().map_err(at("bind_video_session_memory_khr"))?;
            }

            let families = [logical.main().family, vq.family];
            let image = |usage: vk::ImageUsageFlags, layers| -> Result<vk::Image> {
                let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
                let mut info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: coded.width.next_multiple_of(granularity.width.max(1)), height: coded.height.next_multiple_of(granularity.height.max(1)), depth: 1 })
                    .mip_levels(1)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut list);
                if usage.contains(copied) {
                    info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
                }
                d.create_image(&info, None).map_err(at("create_image"))
            };
            dec.dpb = image(dpb_usage, slots)?;
            if !coincide {
                dec.output = image(dst | copied, output_layers)?;
            }
            for i in [dec.dpb, dec.output] {
                if i != vk::Image::null() {
                    let m = allocate(&logical, d.get_image_memory_requirements(i), HeapType::Default)?;
                    dec.memory.push(m);
                    d.bind_image_memory(i, m, 0).map_err(at("bind_image_memory"))?;
                }
            }
            let view = |image, view_type, layers| {
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers);
                d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(format).subresource_range(range), None).map_err(at("create_image_view"))
            };
            dec.dpb_view = view(dec.dpb, vk::ImageViewType::TYPE_2D_ARRAY, slots)?;
            if !coincide {
                dec.output_view = view(dec.output, vk::ImageViewType::TYPE_2D_ARRAY, output_layers)?;
            }

            if vq.status {
                let mut qprofiles = Profiles::new(desc.codec, desc.bits);
                let mut qprofile = qprofiles.get();
                let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::RESULT_STATUS_ONLY_KHR).query_count(1).push_next(&mut qprofile);
                dec.query_pool = d.create_query_pool(&info, None).map_err(at("create_query_pool"))?;
            }
            let pool = |family| d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(at("create_command_pool"));
            let buffer = |pool| d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map(|b| b[0]).map_err(at("allocate_command_buffers"));
            dec.pool = pool(vq.family)?;
            dec.cmd = buffer(dec.pool)?;
            dec.copy_pool = pool(families[0])?;
            dec.copy_cmd = buffer(dec.copy_pool)?;
            dec.fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(at("create_fence"))?;
            // Grown when a picture needs more.
            let first = (coded.width as u64 * coded.height as u64 / 2).max(65536);
            dec.grow(&mut dec.frame.lock().unwrap(), first)?;
        }
        Ok(dec)
    }

    /// A bitstream buffer of `size` bytes or more (nothing in flight uses the old one).
    unsafe fn grow(&self, frame: &mut Frame, size: u64) -> Result<()> {
        let d = &self.logical.device;
        let size = align(size.next_multiple_of(65536), self.alignment);
        let mut profiles = Profiles::new(self.desc.codec, self.desc.bits);
        let profiles = [profiles.get()];
        let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR).push_next(&mut list);
        unsafe {
            self.release_bitstream(frame);
            frame.bitstream = d.create_buffer(&info, None).map_err(at("create_buffer"))?;
            frame.bitstream_memory = allocate(&self.logical, d.get_buffer_memory_requirements(frame.bitstream), HeapType::Upload)?;
            d.bind_buffer_memory(frame.bitstream, frame.bitstream_memory, 0).map_err(at("bind_buffer_memory"))?;
            frame.bitstream_map = d.map_memory(frame.bitstream_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(at("map_memory"))? as *mut u8;
        }
        frame.bitstream_size = size;
        Ok(())
    }

    unsafe fn release_bitstream(&self, frame: &mut Frame) {
        unsafe { self.logical.device.destroy_buffer(std::mem::take(&mut frame.bitstream), None) };
        let memory = std::mem::take(&mut frame.bitstream_memory);
        if memory != vk::DeviceMemory::null() {
            unsafe { self.logical.free_memory(memory) };
        }
        (frame.bitstream_size, frame.bitstream_map) = (0, ptr::null_mut());
    }

    /// The session parameters of `p`: its SPS with every PPS of it, or its sequence header.
    unsafe fn parameters(&self, vq: &DecodeQueue, frame: &mut Frame, stream: &Stream, p: &Picture) -> Result<()> {
        let id = match p {
            Picture::H264(p) => p.sps.id,
            Picture::H265(p) => p.sps.id,
            Picture::Av1(_) => 0,
        };
        let holds = Some((stream.version(), id));
        if frame.holds == holds {
            return Ok(());
        }
        let create = |next: *const c_void| {
            let mut info = vk::VideoSessionParametersCreateInfoKHR::default().video_session(self.session);
            info.p_next = next;
            let mut params = vk::VideoSessionParametersKHR::null();
            unsafe { (vq.fns.fp().create_video_session_parameters_khr)(self.logical.device.handle(), &info, ptr::null(), &mut params) }.result().map_err(at("create_video_session_parameters_khr"))?;
            Ok(params)
        };
        let mut sequence = None;
        let params = match (stream, p) {
            (Stream::H264(stream), Picture::H264(p)) => {
                let sps_lists = p.sps.scaling.as_ref().map(scaling);
                let spss = [std_sps(&p.sps, &sps_lists, self.max_level as std_video::StdVideoH264LevelIdc)];
                let pps: Vec<&Pps> = stream.pictures_of(p.sps.id).collect();
                let lists: Vec<Option<std_video::StdVideoH264ScalingLists>> = pps.iter().map(|p| p.scaling.as_ref().map(scaling)).collect();
                let ppss: Vec<_> = pps.iter().zip(&lists).map(|(p, l)| std_pps(p, l)).collect();
                let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default().std_sp_ss(&spss).std_pp_ss(&ppss);
                let info = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default().max_std_sps_count(1).max_std_pps_count(ppss.len() as u32).parameters_add_info(&add);
                create(&raw const info as *const c_void)
            }
            (Stream::H265(stream), Picture::H265(p)) => {
                let parts = Sps265::new(&p.sps, self.max_level);
                let (vpss, spss) = ([parts.vps(&p.sps)], [parts.sps(&p.sps)]);
                let pps: Vec<_> = stream.pictures_of(p.sps.id).collect();
                let lists: Vec<_> = pps.iter().map(|p| p.scaling.as_ref().map(scaling_265)).collect();
                let ppss: Vec<_> = pps.iter().zip(&lists).map(|(pps, l)| std_pps_265(pps, &p.sps, l)).collect();
                let add = vk::VideoDecodeH265SessionParametersAddInfoKHR::default().std_vp_ss(&vpss).std_sp_ss(&spss).std_pp_ss(&ppss);
                let info = vk::VideoDecodeH265SessionParametersCreateInfoKHR::default().max_std_vps_count(1).max_std_sps_count(1).max_std_pps_count(ppss.len() as u32).parameters_add_info(&add);
                create(&raw const info as *const c_void)
            }
            (_, Picture::Av1(p)) => {
                let kept = sequence.insert(Sequence::new(&p.sequence));
                let info = vk::VideoDecodeAV1SessionParametersCreateInfoKHR::default().std_sequence_header(&kept.header);
                create(&raw const info as *const c_void)
            }
            _ => Err(Error::Backend("a picture of another codec".into())),
        }?;
        if frame.params != vk::VideoSessionParametersKHR::null() {
            // Nothing in flight uses them.
            unsafe { (vq.fns.fp().destroy_video_session_parameters_khr)(self.logical.device.handle(), frame.params, ptr::null()) };
        }
        (frame.params, frame.holds, frame.sequence) = (params, holds, sequence);
        Ok(())
    }

    /// Record the decode of `p`, whose data is in the bitstream buffer.
    unsafe fn record_decode(&self, vq: &DecodeQueue, frame: &Frame, p: &Picture) -> Result<()> {
        match p {
            Picture::H264(p) => unsafe { self.record_h264(vq, frame, p) },
            Picture::H265(p) => unsafe { self.record_h265(vq, frame, p) },
            Picture::Av1(p) => unsafe { self.record_av1(vq, frame, p) },
        }
    }

    unsafe fn record_h264(&self, vq: &DecodeQueue, frame: &Frame, p: &h264_decode::Picture) -> Result<()> {
        let info = |number: u32, long_term: bool, poc| {
            let mut r: std_video::StdVideoDecodeH264ReferenceInfo = unsafe { std::mem::zeroed() };
            r.flags.set_used_for_long_term_reference(long_term as u32);
            r.FrameNum = number as u16;
            r.PicOrderCnt = poc;
            r
        };
        let decoded: Vec<_> = p.references.iter().filter_map(|r| r.slot.map(|s| (s, r))).collect();
        let infos: Vec<_> = decoded.iter().map(|(_, r)| info(r.long_term.unwrap_or(r.frame_num), r.long_term.is_some(), r.poc)).collect();
        let slots: Vec<_> = infos.iter().map(|i| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(i)).collect();
        let references: Vec<_> = decoded.iter().zip(&slots).map(|((s, _), i)| (*s, i as *const _ as *const c_void)).collect();
        let setup = info(p.frame_num, false, p.poc);
        let setup = vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&setup);

        let mut picture: std_video::StdVideoDecodeH264PictureInfo = unsafe { std::mem::zeroed() };
        picture.flags.set_is_intra(p.intra as u32);
        picture.flags.set_IdrPicFlag(p.idr as u32);
        picture.flags.set_is_reference(p.is_reference as u32);
        picture.seq_parameter_set_id = p.sps.id as u8;
        picture.pic_parameter_set_id = p.pps.id as u8;
        picture.frame_num = p.frame_num as u16;
        picture.idr_pic_id = p.idr_pic_id as u16;
        picture.PicOrderCnt = p.poc;
        let picture = vk::VideoDecodeH264PictureInfoKHR::default().std_picture_info(&picture).slice_offsets(&p.slices);
        let coded = Coded { slot: p.slot, size: p.sps.coded_size(), bytes: p.data.len(), references: &references, setup: &raw const setup as _, picture: &raw const picture as _ };
        unsafe { self.record(vq, frame, &coded) }
    }

    unsafe fn record_h265(&self, vq: &DecodeQueue, frame: &Frame, p: &h265_decode::Picture) -> Result<()> {
        let info = |long_term: bool, poc| {
            let mut r: std_video::StdVideoDecodeH265ReferenceInfo = unsafe { std::mem::zeroed() };
            r.flags.set_used_for_long_term_reference(long_term as u32);
            r.PicOrderCntVal = poc;
            r
        };
        let infos: Vec<_> = p.references.iter().map(|r| info(r.long_term, r.poc)).collect();
        let slots: Vec<_> = infos.iter().map(|i| vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(i)).collect();
        let references: Vec<_> = p.references.iter().zip(&slots).map(|(r, i)| (r.slot, i as *const _ as *const c_void)).collect();
        let setup = info(false, p.poc);
        let setup = vk::VideoDecodeH265DpbSlotInfoKHR::default().std_reference_info(&setup);

        let mut picture: std_video::StdVideoDecodeH265PictureInfo = unsafe { std::mem::zeroed() };
        picture.flags.set_IrapPicFlag(p.irap as u32);
        picture.flags.set_IdrPicFlag(p.idr as u32);
        picture.flags.set_IsReference(1);
        picture.flags.set_short_term_ref_pic_set_sps_flag(p.set_in_sps as u32);
        picture.sps_video_parameter_set_id = p.sps.vps as u8;
        picture.pps_seq_parameter_set_id = p.sps.id as u8;
        picture.pps_pic_parameter_set_id = p.pps.id as u8;
        picture.NumDeltaPocsOfRefRpsIdx = p.set_reference_len;
        picture.PicOrderCntVal = p.poc;
        picture.NumBitsForSTRefPicSetInSlice = p.set_bits as u16;
        for (to, from) in [(&mut picture.RefPicSetStCurrBefore, &p.before), (&mut picture.RefPicSetStCurrAfter, &p.after), (&mut picture.RefPicSetLtCurr, &p.long_term)] {
            // STD_VIDEO_H265_NO_REFERENCE_PICTURE where there is none.
            *to = std::array::from_fn(|i| from.get(i).map_or(0xff, |s| *s as u8));
        }
        let picture = vk::VideoDecodeH265PictureInfoKHR::default().std_picture_info(&picture).slice_segment_offsets(&p.slices);
        let coded = Coded { slot: p.slot, size: p.sps.coded_size(), bytes: p.data.len(), references: &references, setup: &raw const setup as _, picture: &raw const picture as _ };
        unsafe { self.record(vq, frame, &coded) }
    }

    unsafe fn record_av1(&self, vq: &DecodeQueue, frame: &Frame, p: &av1_decode::Picture) -> Result<()> {
        let f = &p.header;
        let used: Vec<(usize, &av1_decode::Frame)> = p.used().into_iter().filter_map(|s| p.map.iter().flatten().find(|r| r.slot == s).map(|r| (s, &r.header))).collect();
        let infos: Vec<_> = used.iter().map(|(_, h)| std_reference_av1(h)).collect();
        let slots: Vec<_> = infos.iter().map(|i| vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(i)).collect();
        let references: Vec<_> = used.iter().zip(&slots).map(|((s, _), i)| (*s, i as *const _ as *const c_void)).collect();
        let setup = std_reference_av1(f);
        let setup = vk::VideoDecodeAV1DpbSlotInfoKHR::default().std_reference_info(&setup);

        // SAFETY: plain C structures, valid as zeros.
        let mut tiles: std_video::StdVideoAV1TileInfo = unsafe { std::mem::zeroed() };
        tiles.flags.set_uniform_tile_spacing_flag(f.tiles.uniform as u32);
        (tiles.TileCols, tiles.TileRows) = ((f.tiles.columns.len() - 1) as u8, (f.tiles.rows.len() - 1) as u8);
        tiles.context_update_tile_id = f.tiles.context_update_id;
        tiles.tile_size_bytes_minus_1 = f.tiles.size_bytes_minus1;
        // Starts in units of 4 samples, the end being the picture's; sizes in superblocks.
        let in_mi = |size: u32| (size.next_multiple_of(8) / 4) as u16;
        let shift = if p.sequence.superblocks_128 { 5 } else { 4 };
        let starts = |at: &[u16], end: u32| at.iter().map(|v| (v << shift).min(in_mi(end))).collect::<Vec<u16>>();
        let sizes = |at: &[u16]| at.windows(2).map(|w| w[1] - w[0] - 1).collect::<Vec<u16>>();
        let (column_starts, row_starts) = (starts(&f.tiles.columns, f.width), starts(&f.tiles.rows, f.height));
        let (widths, heights) = (sizes(&f.tiles.columns), sizes(&f.tiles.rows));
        (tiles.pMiColStarts, tiles.pMiRowStarts) = (column_starts.as_ptr(), row_starts.as_ptr());
        (tiles.pWidthInSbsMinus1, tiles.pHeightInSbsMinus1) = (widths.as_ptr(), heights.as_ptr());

        let q = &f.quantization;
        let mut quantization: std_video::StdVideoAV1Quantization = unsafe { std::mem::zeroed() };
        quantization.flags.set_using_qmatrix(q.matrices.is_some() as u32);
        quantization.flags.set_diff_uv_delta(q.diff_uv_delta as u32);
        quantization.base_q_idx = q.base;
        quantization.DeltaQYDc = q.y_dc;
        (quantization.DeltaQUDc, quantization.DeltaQUAc) = (q.u_dc, q.u_ac);
        (quantization.DeltaQVDc, quantization.DeltaQVAc) = (q.v_dc, q.v_ac);
        [quantization.qm_y, quantization.qm_u, quantization.qm_v] = q.matrices.unwrap_or_default();
        let segmentation = std_video::StdVideoAV1Segmentation { FeatureEnabled: f.segmentation.features, FeatureData: f.segmentation.data };
        let l = &f.loop_filter;
        let mut loop_filter: std_video::StdVideoAV1LoopFilter = unsafe { std::mem::zeroed() };
        loop_filter.flags.set_loop_filter_delta_enabled(l.delta_enabled as u32);
        loop_filter.flags.set_loop_filter_delta_update(l.delta_update as u32);
        loop_filter.loop_filter_level = l.level;
        loop_filter.loop_filter_sharpness = l.sharpness;
        (loop_filter.update_ref_delta, loop_filter.update_mode_delta) = (l.updated_refs, l.updated_modes);
        (loop_filter.loop_filter_ref_deltas, loop_filter.loop_filter_mode_deltas) = (l.ref_deltas, l.mode_deltas);
        let cdef = std_video::StdVideoAV1CDEF {
            cdef_damping_minus_3: f.cdef.damping_minus3,
            cdef_bits: f.cdef.bits,
            cdef_y_pri_strength: f.cdef.y.map(|s| s.0),
            cdef_y_sec_strength: f.cdef.y.map(|s| s.1),
            cdef_uv_pri_strength: f.cdef.uv.map(|s| s.0),
            cdef_uv_sec_strength: f.cdef.uv.map(|s| s.1),
        };
        let restoration = std_video::StdVideoAV1LoopRestoration {
            FrameRestorationType: f.restoration.map(|t| t as std_video::StdVideoAV1FrameRestorationType),
            // 1, 2 and 3 for units of 64, 128 and 256.
            LoopRestorationSize: f.restoration_log2.map(|s| s as u16 - 5),
        };
        let motion = std_video::StdVideoAV1GlobalMotion { GmType: f.motion.map(|m| m.kind), gm_params: f.motion.map(|m| m.params) };

        let mut picture: std_video::StdVideoDecodeAV1PictureInfo = unsafe { std::mem::zeroed() };
        let flags = &mut picture.flags;
        flags.set_error_resilient_mode(f.error_resilient as u32);
        flags.set_disable_cdf_update(f.disable_cdf_update as u32);
        flags.set_use_superres(f.use_superres as u32);
        flags.set_render_and_frame_size_different(f.render_size_differs as u32);
        flags.set_allow_screen_content_tools(f.screen_content_tools as u32);
        flags.set_is_filter_switchable((f.interpolation == 4) as u32);
        flags.set_force_integer_mv(f.force_integer_mv as u32);
        flags.set_frame_size_override_flag(f.size_override as u32);
        flags.set_buffer_removal_time_present_flag(f.buffer_removal_time_present as u32);
        flags.set_allow_intrabc(f.intrabc as u32);
        flags.set_frame_refs_short_signaling(f.short_signaling as u32);
        flags.set_allow_high_precision_mv(f.high_precision_mv as u32);
        flags.set_is_motion_mode_switchable(f.motion_mode_switchable as u32);
        flags.set_use_ref_frame_mvs(f.use_ref_frame_mvs as u32);
        flags.set_disable_frame_end_update_cdf(f.disable_frame_end_update_cdf as u32);
        flags.set_allow_warped_motion(f.warped_motion as u32);
        flags.set_reduced_tx_set(f.reduced_tx_set as u32);
        flags.set_reference_select(f.reference_select as u32);
        flags.set_skip_mode_present(f.skip_mode as u32);
        flags.set_delta_q_present(f.delta_q_present as u32);
        flags.set_delta_lf_present(f.delta_lf_present as u32);
        flags.set_delta_lf_multi(f.delta_lf_multi as u32);
        flags.set_segmentation_enabled(f.segmentation.enabled as u32);
        flags.set_segmentation_update_map(f.segmentation.update_map as u32);
        flags.set_segmentation_temporal_update(f.segmentation.temporal_update as u32);
        flags.set_segmentation_update_data(f.segmentation.update_data as u32);
        flags.set_UsesLr((f.restoration != [0; 3]) as u32);
        flags.set_usesChromaLr((f.restoration[1] != 0 || f.restoration[2] != 0) as u32);
        picture.frame_type = f.frame_type as std_video::StdVideoAV1FrameType;
        picture.current_frame_id = f.id;
        picture.OrderHint = f.order_hint as u8;
        picture.primary_ref_frame = f.primary;
        picture.refresh_frame_flags = f.refresh;
        picture.interpolation_filter = f.interpolation as std_video::StdVideoAV1InterpolationFilter;
        picture.TxMode = f.tx_mode as std_video::StdVideoAV1TxMode;
        (picture.delta_q_res, picture.delta_lf_res) = (f.delta_q_res, f.delta_lf_res);
        picture.SkipModeFrame = f.skip_mode_frames;
        // coded_denom
        picture.coded_denom = if f.use_superres { f.superres_denom - 9 } else { 0 };
        picture.OrderHints = f.order_hints;
        picture.expectedFrameId = f.expected_ids;
        picture.pTileInfo = &tiles;
        picture.pQuantization = &quantization;
        picture.pSegmentation = &segmentation;
        picture.pLoopFilter = &loop_filter;
        picture.pCDEF = &cdef;
        picture.pLoopRestoration = &restoration;
        picture.pGlobalMotion = &motion;

        let names = if f.intra() { [-1; 7] } else { f.references.map(|i| p.map[i as usize].as_ref().map_or(-1, |r| r.slot as i32)) };
        let (offsets, sizes): (Vec<u32>, Vec<u32>) = p.tiles.iter().map(|t| (t.offset, t.size)).unzip();
        let picture = vk::VideoDecodeAV1PictureInfoKHR::default().std_picture_info(&picture).reference_name_slot_indices(names).frame_header_offset(0).tile_offsets(&offsets).tile_sizes(&sizes);
        let coded = Coded { slot: p.slot, size: (f.upscaled_width, f.height), bytes: p.data.len(), references: &references, setup: &raw const setup as _, picture: &raw const picture as _ };
        unsafe { self.record(vq, frame, &coded) }
    }

    /// The layer of `output` a slot's picture is in.
    fn output_layer(&self, slot: usize) -> u32 {
        slot as u32 % self.output_layers
    }

    /// Record the decode of a picture whose data is in the bitstream buffer.
    unsafe fn record(&self, vq: &DecodeQueue, frame: &Frame, p: &Coded) -> Result<()> {
        let d = &self.logical.device;
        let extent = vk::Extent2D { width: p.size.0, height: p.size.1 };
        let resource = |slot: usize| vk::VideoPictureResourceInfoKHR::default().coded_extent(extent).base_array_layer(slot as u32).image_view_binding(self.dpb_view);

        // The references, each in its slot.
        let resources: Vec<_> = p.references.iter().map(|(s, _)| resource(*s)).collect();
        let reference = |slot: i32, resource, next| {
            let mut s = vk::VideoReferenceSlotInfoKHR::default().slot_index(slot).picture_resource(resource);
            s.p_next = next;
            s
        };
        let references: Vec<_> = p.references.iter().zip(&resources).map(|((s, next), r)| reference(*s as i32, r, *next)).collect();
        // The picture's own slot: not yet one for the coding scope.
        let setup_resource = resource(p.slot);
        let setup = reference(p.slot as i32, &setup_resource, p.setup);
        let mut bound = references.clone();
        bound.push(reference(-1, &setup_resource, ptr::null()));

        let coincide = self.output == vk::Image::null();
        let dst = if coincide { setup_resource } else { vk::VideoPictureResourceInfoKHR::default().coded_extent(extent).base_array_layer(self.output_layer(p.slot)).image_view_binding(self.output_view) };
        let mut decode = vk::VideoDecodeInfoKHR::default()
            .src_buffer(frame.bitstream)
            .src_buffer_offset(0)
            .src_buffer_range(align(p.bytes as u64, self.alignment))
            .dst_picture_resource(dst)
            .setup_reference_slot(&setup)
            .reference_slots(&references);
        decode.p_next = p.picture;

        let (fns, cmd) = (vq.fns.fp(), self.cmd);
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            let dpb_layout = vk::ImageLayout::VIDEO_DECODE_DPB_KHR;
            // The references' writes are seen by this picture; the images leave UNDEFINED once.
            let from = if frame.started { dpb_layout } else { vk::ImageLayout::UNDEFINED };
            let mut barriers = vec![image_barrier(self.dpb, from, dpb_layout, self.slots)];
            if !coincide {
                let layout = vk::ImageLayout::VIDEO_DECODE_DST_KHR;
                barriers.push(image_barrier(self.output, if frame.started { layout } else { vk::ImageLayout::UNDEFINED }, layout, self.output_layers));
            }
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &barriers);
            let queried = self.query_pool != vk::QueryPool::null();
            if queried {
                d.cmd_reset_query_pool(cmd, self.query_pool, 0, 1);
            }
            let begin = vk::VideoBeginCodingInfoKHR::default().video_session(self.session).video_session_parameters(frame.params).reference_slots(&bound);
            (fns.cmd_begin_video_coding_khr)(cmd, &begin);
            if !frame.started {
                (fns.cmd_control_video_coding_khr)(cmd, &vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET));
            }
            if queried {
                d.cmd_begin_query(cmd, self.query_pool, 0, vk::QueryControlFlags::empty());
            }
            (vq.decode_fns.fp().cmd_decode_video_khr)(cmd, &decode);
            if queried {
                d.cmd_end_query(cmd, self.query_pool, 0);
            }
            (fns.cmd_end_video_coding_khr)(cmd, &vk::VideoEndCodingInfoKHR::default());
            d.end_command_buffer(cmd).map_err(at("end_command_buffer (decode)"))
        }
    }

    /// Decode `p` and wait for it.
    unsafe fn run(&self, vq: &DecodeQueue, frame: &mut Frame, stream: &Stream, p: &Picture) -> Result<()> {
        let (cw, ch) = p.coded_size();
        if cw > self.coded.width || ch > self.coded.height {
            return Err(Error::Unsupported(format!("a video of {cw}x{ch} cropped to {}x{}", self.desc.width, self.desc.height)));
        }
        let (d, data) = (&self.logical.device, p.data());
        let size = align(data.len() as u64, self.alignment);
        unsafe {
            if size > frame.bitstream_size {
                self.grow(frame, size)?;
            }
            // The data, then zeros to the alignment.
            ptr::copy_nonoverlapping(data.as_ptr(), frame.bitstream_map, data.len());
            ptr::write_bytes(frame.bitstream_map.add(data.len()), 0, size as usize - data.len());
            self.parameters(vq, frame, stream, p)?;
            self.record_decode(vq, frame, p)?;
            {
                let _queue = vq.lock.lock().unwrap();
                let _q = self.logical.queue_lock_for(vq.queue);
                d.queue_submit(vq.queue, &[vk::SubmitInfo::default().command_buffers(&[self.cmd])], self.fence).map_err(lost_or("unable to submit the video decode"))?;
            }
            frame.started = true;
            d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(lost_or("unable to decode the video picture"))?;
            d.reset_fences(&[self.fence]).map_err(at("reset_fences"))?;
            if self.query_pool != vk::QueryPool::null() {
                let mut status = [0i32; 1];
                d.get_query_pool_results(self.query_pool, 0, &mut status, vk::QueryResultFlags::WAIT | vk::QueryResultFlags::WITH_STATUS_KHR).map_err(at("get_query_pool_results"))?;
                if status[0] <= 0 {
                    return Err(Error::Backend(format!("the video picture failed to decode (status {})", status[0])));
                }
            }
        }
        Ok(())
    }

    /// Record the copy of the part of `unit`'s picture that is shown into `target`, on the main
    /// queue.
    unsafe fn record_copy(&self, unit: &Unit, target: vk::Image) -> Result<()> {
        let (d, cmd) = (&self.logical.device, self.copy_cmd);
        let (source, layer, layout) =
            if self.output == vk::Image::null() { (self.dpb, unit.show as u32, vk::ImageLayout::VIDEO_DECODE_DPB_KHR) } else { (self.output, self.output_layer(unit.show), vk::ImageLayout::VIDEO_DECODE_DST_KHR) };
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            super::full_barrier(d, cmd);
            let turn = |from, to| {
                let mut b = image_barrier(source, from, to, 1);
                b.subresource_range.base_array_layer = layer;
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            };
            turn(layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let (left, top) = unit.origin;
            let plane = |aspect, half: u32| {
                let layers = |layer| vk::ImageSubresourceLayers::default().aspect_mask(aspect).base_array_layer(layer).layer_count(1);
                vk::ImageCopy::default()
                    .src_subresource(layers(layer))
                    .src_offset(vk::Offset3D { x: (left / half) as i32, y: (top / half) as i32, z: 0 })
                    .dst_subresource(layers(0))
                    .extent(vk::Extent3D { width: self.desc.width / half, height: self.desc.height / half, depth: 1 })
            };
            let regions = [plane(vk::ImageAspectFlags::PLANE_0, 1), plane(vk::ImageAspectFlags::PLANE_1, 2)];
            d.cmd_copy_image(cmd, source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, target, vk::ImageLayout::GENERAL, &regions);
            turn(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layout);
            super::full_barrier(d, cmd);
            d.end_command_buffer(cmd).map_err(at("end_command_buffer (copy)"))
        }
    }
}

impl VideoDecoderImpl for VulkanVideoDecoder {
    fn decode(&self, stream: &Stream, unit: &Unit, target: &dyn ResourceImpl) -> Result<()> {
        let dst = target.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: target, .. } = dst.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let vq = video(&self.logical, self.desc.codec)?;
        let d = &self.logical.device;
        let mut guard = self.frame.lock().unwrap();
        let frame = &mut *guard;
        unsafe {
            for p in &unit.pictures {
                self.run(vq, frame, stream, p)?;
            }
            self.record_copy(unit, target)?;
            let main = self.logical.main();
            {
                let _queue = main.cmd.lock().unwrap();
                let _q = self.logical.queue_lock_for(main.queue);
                d.queue_submit(main.queue, &[vk::SubmitInfo::default().command_buffers(&[self.copy_cmd])], self.fence).map_err(lost_or("unable to copy the video picture"))?;
            }
            d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(lost_or("unable to copy the video picture"))?;
            d.reset_fences(&[self.fence]).map_err(at("reset_fences"))
        }
    }
}

impl Drop for VulkanVideoDecoder {
    fn drop(&mut self) {
        let logical = self.logical.clone();
        let d = &logical.device;
        unsafe {
            let mut frame = self.frame.lock().unwrap_or_else(|e| e.into_inner());
            // Every decode is waited for: only one that failed can be in flight.
            if let Some(vq) = logical.video_decode.as_ref() {
                let _queue = vq.lock.lock().unwrap();
                let _q = logical.queue_lock_for(vq.queue);
                logical.queue_idle(vq.queue);
                let fns = vq.fns.fp();
                if frame.params != vk::VideoSessionParametersKHR::null() {
                    (fns.destroy_video_session_parameters_khr)(d.handle(), frame.params, ptr::null());
                }
                if self.session != vk::VideoSessionKHR::null() {
                    (fns.destroy_video_session_khr)(d.handle(), self.session, ptr::null());
                }
            }
            self.release_bitstream(&mut frame);
            d.destroy_fence(self.fence, None);
            d.destroy_command_pool(self.copy_pool, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.query_pool, None);
            d.destroy_image_view(self.dpb_view, None);
            d.destroy_image_view(self.output_view, None);
            d.destroy_image(self.dpb, None);
            d.destroy_image(self.output, None);
            for m in &self.memory {
                logical.free_memory(*m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_by_their_place() {
        assert_eq!(level(10), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0);
        assert_eq!(level(41), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_1);
        assert_eq!(level(52), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2);
        // 1b, and what no level names.
        assert_eq!(level(9), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0);
        assert_eq!(level(255), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_2);
        assert_eq!(level_265(30), std_video::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_1_0);
        assert_eq!(level_265(123), std_video::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_4_1);
        assert_eq!(level_265(186), std_video::StdVideoH265LevelIdc_STD_VIDEO_H265_LEVEL_IDC_6_2);
    }
}
