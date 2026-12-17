//! H.264, H.265 and AV1 decoding through D3D12 Video Decode (`ID3D12VideoDevice`).
//!
//! A decoder has its own VIDEO_DECODE queue, fence and command list. Each picture decodes into a
//! slice of one texture array (what every decode tier takes), which is also where the next
//! pictures read it from; the main queue then copies the part shown into the caller's texture.
//! Where references need allocations of their own (`REFERENCE_ONLY_ALLOCATIONS_REQUIRED`), the
//! decoder writes a second texture to copy from. D3D12 takes the parameters as DXVA structures
//! and parses the slice headers itself (not AV1's frame headers): the rest is in
//! `crate::video_stream` and the parsers it names.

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
use crate::h264_decode::FLAT;
use crate::stamps::MAIN;
use crate::video_stream::{Picture, Stream, Unit};
use crate::{av1_decode, h264_decode, h265_decode};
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

/// DXVA_PicParams_HEVC
#[repr(C, packed)]
struct PicParams265 {
    width_in_min_cbs: u16,
    height_in_min_cbs: u16,
    format: u16,
    curr_pic: PicEntry,
    max_dec_pic_buffering_minus1: u8,
    log2_min_cb_minus3: u8,
    log2_diff_cb: u8,
    log2_min_tb_minus2: u8,
    log2_diff_tb: u8,
    transform_depth_inter: u8,
    transform_depth_intra: u8,
    num_short_term_sets: u8,
    num_long_term: u8,
    num_ref_idx_l0_active_minus1: u8,
    num_ref_idx_l1_active_minus1: u8,
    init_qp_minus26: i8,
    set_reference_len: u8,
    set_bits: u16,
    reserved2: u16,
    tools: u32,
    settings: u32,
    cb_qp_offset: i8,
    cr_qp_offset: i8,
    num_tile_columns_minus1: u8,
    num_tile_rows_minus1: u8,
    column_width_minus1: [u16; 19],
    row_height_minus1: [u16; 21],
    diff_cu_qp_delta_depth: u8,
    beta_offset_div2: i8,
    tc_offset_div2: i8,
    log2_parallel_merge_minus2: u8,
    poc: i32,
    ref_pic_list: [PicEntry; 15],
    reserved5: u8,
    poc_list: [i32; 15],
    before: [u8; 8],
    after: [u8; 8],
    long_term: [u8; 8],
    reserved6: [u16; 2],
    status_report_feedback_number: u32,
}

/// DXVA_Qmatrix_HEVC
#[repr(C, packed)]
struct Qmatrix265 {
    l4x4: [[u8; 16]; 6],
    l8x8: [[u8; 64]; 6],
    l16x16: [[u8; 64]; 6],
    l32x32: [[u8; 64]; 2],
    dc16: [u8; 6],
    dc32: [u8; 2],
}

fn pic_params_265(p: &h265_decode::Picture, feedback: u32) -> PicParams265 {
    let (sps, pps) = (&p.sps, &p.pps);
    let mut out: PicParams265 = unsafe { std::mem::zeroed() };
    // The flags from bit 0 on: each value with its number of bits.
    let pack = |fields: &[(u32, u32)]| fields.iter().fold((0u32, 0u32), |(v, at), (value, bits)| (v | value << at, at + bits)).0;
    out.width_in_min_cbs = (sps.width >> sps.log2_min_cb) as u16;
    out.height_in_min_cbs = (sps.height >> sps.log2_min_cb) as u16;
    out.format = pack(&[(1, 2), (0, 1), (sps.bits - 8, 3), (sps.bits - 8, 3), (sps.log2_max_poc_lsb - 4, 4)]) as u16;
    out.curr_pic = p.slot as u8;
    out.max_dec_pic_buffering_minus1 = sps.highest()[0] as u8;
    out.log2_min_cb_minus3 = (sps.log2_min_cb - 3) as u8;
    out.log2_diff_cb = sps.log2_diff_cb as u8;
    out.log2_min_tb_minus2 = (sps.log2_min_tb - 2) as u8;
    out.log2_diff_tb = sps.log2_diff_tb as u8;
    out.transform_depth_inter = sps.transform_depth_inter as u8;
    out.transform_depth_intra = sps.transform_depth_intra as u8;
    out.num_short_term_sets = sps.short_term_sets.len() as u8;
    out.num_long_term = sps.long_term.len() as u8;
    out.num_ref_idx_l0_active_minus1 = pps.default_refs[0] as u8;
    out.num_ref_idx_l1_active_minus1 = pps.default_refs[1] as u8;
    out.init_qp_minus26 = pps.init_qp as i8;
    out.set_reference_len = p.set_reference_len;
    out.set_bits = p.set_bits as u16;
    let pcm = sps.pcm.unwrap_or(h265_decode::Pcm { luma_bits: 1, chroma_bits: 1, log2_min: 3, log2_diff: 0, loop_filter_disabled: false });
    out.tools = pack(&[
        (sps.scaling.is_some() as u32, 1),
        (sps.amp as u32, 1),
        (sps.sao as u32, 1),
        (sps.pcm.is_some() as u32, 1),
        (pcm.luma_bits - 1, 4),
        (pcm.chroma_bits - 1, 4),
        (pcm.log2_min - 3, 2),
        (pcm.log2_diff, 2),
        (pcm.loop_filter_disabled as u32, 1),
        (sps.long_term_present as u32, 1),
        (sps.temporal_mvp as u32, 1),
        (sps.strong_intra_smoothing as u32, 1),
        (pps.dependent_slice_segments as u32, 1),
        (pps.output_flag_present as u32, 1),
        (pps.extra_slice_header_bits, 3),
        (pps.sign_data_hiding as u32, 1),
        (pps.cabac_init_present as u32, 1),
    ]);
    let tiles = pps.tiles.as_ref();
    out.settings = pack(&[
        (pps.constrained_intra_pred as u32, 1),
        (pps.transform_skip as u32, 1),
        (pps.cu_qp_delta_depth.is_some() as u32, 1),
        (pps.slice_chroma_qp_offsets as u32, 1),
        (pps.weighted_pred as u32, 1),
        (pps.weighted_bipred as u32, 1),
        (pps.transquant_bypass as u32, 1),
        (tiles.is_some() as u32, 1),
        (pps.entropy_coding_sync as u32, 1),
        (tiles.is_some_and(|t| t.uniform) as u32, 1),
        (tiles.is_some_and(|t| t.loop_filter_across) as u32, 1),
        (pps.loop_filter_across_slices as u32, 1),
        (pps.deblocking_override as u32, 1),
        (pps.deblocking_disabled as u32, 1),
        (pps.lists_modification as u32, 1),
        (pps.slice_header_extension as u32, 1),
        (p.irap as u32, 1),
        (p.idr as u32, 1),
        (p.irap as u32, 1), // IntraPicFlag
    ]);
    (out.cb_qp_offset, out.cr_qp_offset) = (pps.cb_qp_offset as i8, pps.cr_qp_offset as i8);
    if let Some(t) = tiles {
        (out.num_tile_columns_minus1, out.num_tile_rows_minus1) = ((t.columns - 1) as u8, (t.rows - 1) as u8);
        out.column_width_minus1 = std::array::from_fn(|i| t.widths_minus1.get(i).copied().unwrap_or(0));
        out.row_height_minus1 = std::array::from_fn(|i| t.heights_minus1.get(i).copied().unwrap_or(0));
    }
    out.diff_cu_qp_delta_depth = pps.cu_qp_delta_depth.unwrap_or(0) as u8;
    (out.beta_offset_div2, out.tc_offset_div2) = (pps.beta_offset_div2 as i8, pps.tc_offset_div2 as i8);
    out.log2_parallel_merge_minus2 = pps.parallel_merge as u8;
    out.poc = p.poc;
    out.ref_pic_list = std::array::from_fn(|i| p.references.get(i).map_or(NO_PICTURE, |r| r.slot as u8 | (r.long_term as u8) << 7));
    out.poc_list = std::array::from_fn(|i| p.references.get(i).map_or(0, |r| r.poc));
    // Places in `ref_pic_list`.
    let places = |slots: &[usize]| std::array::from_fn(|i| slots.get(i).and_then(|s| p.references.iter().position(|r| r.slot == *s)).map_or(NO_PICTURE, |at| at as u8));
    (out.before, out.after, out.long_term) = (places(&p.before), places(&p.after), places(&p.long_term));
    out.status_report_feedback_number = feedback;
    out
}

/// DXVA_PicEntry_AV1
#[repr(C, packed)]
#[derive(Clone, Copy)]
struct ReferenceAv1 {
    width: u32,
    height: u32,
    motion: [i32; 6],
    /// Bit 0: blocks cannot be warped by it; bits 1 and 2: its type.
    motion_flags: u8,
    index: u8,
    reserved: u16,
}

/// DXVA_PicParams_AV1; its inner structures are in line.
#[repr(C, packed)]
struct PicParamsAv1 {
    width: u32,
    height: u32,
    max_width: u32,
    max_height: u32,
    curr_pic: u8,
    superres_denom: u8,
    bit_depth: u8,
    profile: u8,
    tile_columns: u8,
    tile_rows: u8,
    context_update_id: u16,
    tile_widths: [u16; 64],
    tile_heights: [u16; 64],
    coding: u32,
    format: u8,
    primary_ref_frame: u8,
    order_hint: u8,
    order_hint_bits: u8,
    references: [ReferenceAv1; 7],
    map: [u8; 8],
    filter_level: [u8; 4],
    sharpness: u8,
    loop_filter_flags: u8,
    ref_deltas: [i8; 8],
    mode_deltas: [i8; 2],
    delta_lf_res: u8,
    restoration_type: [u8; 3],
    restoration_log2: [u16; 3],
    reserved_loop_filter: u16,
    quantization_flags: u8,
    base_qindex: u8,
    y_dc: i8,
    u_dc: i8,
    v_dc: i8,
    u_ac: i8,
    v_ac: i8,
    matrices: [u8; 3],
    reserved_quantization: u16,
    cdef_flags: u8,
    /// The primary strength in 6 bits, the secondary one in 2.
    cdef_y: [u8; 8],
    cdef_uv: [u8; 8],
    interpolation: u8,
    segmentation_flags: u8,
    reserved_segmentation: [u8; 3],
    features: [u8; 8],
    feature_data: [[i16; 8]; 8],
    film_grain: FilmGrainAv1,
    reserved: u32,
    status_report_feedback_number: u32,
}

/// All zeros: none is applied.
#[repr(C, packed)]
struct FilmGrainAv1 {
    flags: u16,
    seed: u16,
    y_points: [[u8; 2]; 14],
    num_y_points: u8,
    cb_points: [[u8; 2]; 10],
    num_cb_points: u8,
    cr_points: [[u8; 2]; 10],
    num_cr_points: u8,
    ar_coeffs_y: [u8; 24],
    ar_coeffs_cb: [u8; 25],
    ar_coeffs_cr: [u8; 25],
    mults: [u8; 4],
    reserved: u8,
    offsets: [i16; 2],
}

/// DXVA_Tile_AV1
#[repr(C, packed)]
struct TileAv1 {
    offset: u32,
    bytes: u32,
    row: u16,
    column: u16,
    reserved16: u16,
    anchor_frame: u8,
    reserved8: u8,
}

fn pic_params_av1(p: &av1_decode::Picture, feedback: u32) -> PicParamsAv1 {
    let (s, f) = (&p.sequence, &p.header);
    let mut out: PicParamsAv1 = unsafe { std::mem::zeroed() };
    let flags = |bits: &[u32]| bits.iter().enumerate().fold(0u32, |v, (i, b)| v | b << i);
    (out.width, out.height) = (f.upscaled_width, f.height);
    (out.max_width, out.max_height) = (s.width, s.height);
    out.curr_pic = p.slot as u8;
    out.superres_denom = f.superres_denom;
    out.bit_depth = s.bits as u8;
    let sizes = |at: &[u16]| std::array::from_fn(|i| if i + 1 < at.len() { at[i + 1] - at[i] } else { 0 });
    (out.tile_columns, out.tile_rows) = ((f.tiles.columns.len() - 1) as u8, (f.tiles.rows.len() - 1) as u8);
    out.context_update_id = f.tiles.context_update_id;
    (out.tile_widths, out.tile_heights) = (sizes(&f.tiles.columns), sizes(&f.tiles.rows));
    out.coding = flags(&[
        s.superblocks_128 as u32,
        s.intra_edge_filter as u32,
        s.interintra_compound as u32,
        s.masked_compound as u32,
        f.warped_motion as u32,
        s.dual_filter as u32,
        s.jnt_comp as u32,
        f.screen_content_tools as u32,
        f.force_integer_mv as u32,
        s.cdef as u32,
        s.restoration as u32,
        0, // film_grain
        f.intrabc as u32,
        f.high_precision_mv as u32,
        f.motion_mode_switchable as u32,
        s.filter_intra as u32,
        f.disable_frame_end_update_cdf as u32,
        f.disable_cdf_update as u32,
        f.reference_select as u32,
        f.skip_mode as u32,
        f.reduced_tx_set as u32,
        f.use_superres as u32,
        f.tx_mode as u32 & 1,
        f.tx_mode as u32 >> 1,
        f.use_ref_frame_mvs as u32,
        s.ref_frame_mvs as u32,
        1, // reference_frame_update
    ]);
    // Then subsampling in both directions.
    out.format = f.frame_type | (f.show as u8) << 2 | (f.showable as u8) << 3 | 3 << 4;
    out.primary_ref_frame = f.primary;
    out.order_hint = f.order_hint as u8;
    out.order_hint_bits = s.order_hint_bits as u8;
    out.references = std::array::from_fn(|i| {
        let motion = &f.motion[i + 1];
        let mut r = ReferenceAv1 { width: 0, height: 0, motion: motion.params, motion_flags: !motion.can_warp() as u8 | motion.kind << 1, index: NO_PICTURE, reserved: 0 };
        if let Some(k) = p.map[f.references[i] as usize].as_ref().filter(|_| !f.intra()) {
            // As coded, not as super-resolution leaves it: NVIDIA's driver does not decode
            // otherwise.
            (r.width, r.height, r.index) = (k.header.width, k.header.height, f.references[i]);
        }
        r
    });
    out.map = std::array::from_fn(|i| p.map[i].as_ref().map_or(NO_PICTURE, |r| r.slot as u8));
    let l = &f.loop_filter;
    (out.filter_level, out.sharpness) = (l.level, l.sharpness);
    out.loop_filter_flags = flags(&[l.delta_enabled as u32, l.delta_update as u32, f.delta_lf_multi as u32, f.delta_lf_present as u32]) as u8;
    (out.ref_deltas, out.mode_deltas, out.delta_lf_res) = (l.ref_deltas, l.mode_deltas, f.delta_lf_res);
    (out.restoration_type, out.restoration_log2) = (f.restoration, f.restoration_log2.map(|v| v as u16));
    let q = &f.quantization;
    out.quantization_flags = f.delta_q_present as u8 | f.delta_q_res << 1;
    out.base_qindex = q.base;
    (out.y_dc, out.u_dc, out.v_dc, out.u_ac, out.v_ac) = (q.y_dc, q.u_dc, q.v_dc, q.u_ac, q.v_ac);
    out.matrices = q.matrices.unwrap_or([0xff; 3]);
    out.cdef_flags = f.cdef.damping_minus3 | f.cdef.bits << 2;
    (out.cdef_y, out.cdef_uv) = (f.cdef.y.map(|(a, b)| a | b << 6), f.cdef.uv.map(|(a, b)| a | b << 6));
    out.interpolation = f.interpolation;
    let g = &f.segmentation;
    out.segmentation_flags = flags(&[g.enabled as u32, g.update_map as u32, g.update_data as u32, g.temporal_update as u32]) as u8;
    (out.features, out.feature_data) = (g.features, g.data);
    out.status_report_feedback_number = feedback;
    out
}

/// What a picture's frame arguments point at.
enum Arguments {
    H264(PicParams, Qmatrix, Vec<SliceShort>),
    H265(PicParams265, Option<Qmatrix265>, Vec<SliceShort>),
    Av1(PicParamsAv1, Vec<TileAv1>),
}

impl Arguments {
    fn new(p: &Picture, feedback: u32) -> Self {
        let short = |starts: &[u32], len: usize| {
            let ends = starts[1..].iter().copied().chain([len as u32]);
            starts.iter().zip(ends).map(|(at, end)| SliceShort { location: *at, bytes: end - at, bad_chopping: 0 }).collect()
        };
        match p {
            Picture::H264(p) => {
                let lists = p.pps.scaling.or(p.sps.scaling).unwrap_or(FLAT);
                Arguments::H264(pic_params(p, feedback), Qmatrix { l4x4: lists.l4x4, l8x8: lists.l8x8 }, short(&p.slices, p.data.len()))
            }
            Picture::H265(p) => {
                let lists = p.sps.scaling.as_ref().map(|s| p.pps.scaling.as_ref().unwrap_or(s));
                let matrix = lists.map(|l| Qmatrix265 { l4x4: l.l4x4, l8x8: l.l8x8, l16x16: l.l16x16, l32x32: l.l32x32, dc16: l.dc16, dc32: l.dc32 });
                Arguments::H265(pic_params_265(p, feedback), matrix, short(&p.slices, p.data.len()))
            }
            Picture::Av1(p) => {
                let tiles = p.tiles.iter().map(|t| TileAv1 { offset: t.offset, bytes: t.size, row: t.row, column: t.column, reserved16: 0, anchor_frame: 0xff, reserved8: 0 });
                Arguments::Av1(pic_params_av1(p, feedback), tiles.collect())
            }
        }
    }

    /// Point `input` at them.
    fn set(&mut self, input: &mut D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS) {
        fn one<T>(v: &mut T) -> (*mut std::ffi::c_void, usize) {
            (v as *mut T as *mut _, size_of::<T>())
        }
        fn all<T>(v: &mut [T]) -> (*mut std::ffi::c_void, usize) {
            (v.as_mut_ptr() as *mut _, size_of_val(v))
        }
        let (params, matrix, slices) = match self {
            Arguments::H264(p, m, s) => (one(p), Some(one(m)), all(s)),
            Arguments::H265(p, m, s) => (one(p), m.as_mut().map(one), all(s)),
            Arguments::Av1(p, t) => (one(p), None, all(t)),
        };
        let list = [(D3D12_VIDEO_DECODE_ARGUMENT_TYPE_PICTURE_PARAMETERS, Some(params)), (D3D12_VIDEO_DECODE_ARGUMENT_TYPE_INVERSE_QUANTIZATION_MATRIX, matrix), (D3D12_VIDEO_DECODE_ARGUMENT_TYPE_SLICE_CONTROL, Some(slices))];
        input.NumFrameArguments = 0;
        for (kind, data) in list {
            if let Some((data, size)) = data {
                input.FrameArguments[input.NumFrameArguments as usize] = D3D12_VIDEO_DECODE_FRAME_ARGUMENT { Type: kind, Size: size as u32, pData: data };
                input.NumFrameArguments += 1;
            }
        }
    }
}

fn pic_params(p: &h264_decode::Picture, feedback: u32) -> PicParams {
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
    /// Where pictures come out when `dpb` holds references only: a slice, or one for each slot
    /// where a later unit can show them.
    output: Option<ID3D12Resource>,
    output_slices: u32,
    queries: ID3D12QueryHeap,
    statistics: ID3D12Resource,
    frame: Mutex<Frame>,
}

// COM objects are free threaded; recording and submission are serialized by `frame`.
unsafe impl Send for D3d12VideoDecoder {}
unsafe impl Sync for D3d12VideoDecoder {}

fn configuration(desc: &VideoDecoderDesc) -> D3D12_VIDEO_DECODE_CONFIGURATION {
    D3D12_VIDEO_DECODE_CONFIGURATION {
        DecodeProfile: match desc.codec {
            VideoCodec::H264 => D3D12_VIDEO_DECODE_PROFILE_H264,
            VideoCodec::H265 if desc.bits == 10 => D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN10,
            VideoCodec::H265 => D3D12_VIDEO_DECODE_PROFILE_HEVC_MAIN,
            VideoCodec::Av1 => D3D12_VIDEO_DECODE_PROFILE_AV1_PROFILE0,
        },
        BitstreamEncryption: D3D12_BITSTREAM_ENCRYPTION_TYPE_NONE,
        InterlaceType: D3D12_VIDEO_FRAME_CODED_INTERLACE_TYPE_NONE,
    }
}

fn upload_buffer(logical: &Logical, size: u64) -> Result<ID3D12Resource> {
    super::raytracing::buffer(logical, size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ)
}

impl D3d12VideoDecoder {
    pub fn new(logical: Arc<Logical>, desc: &VideoDecoderDesc) -> Result<Self> {
        let configuration = configuration(desc);
        let format = super::dxgi_format(desc.format()).ok_or_else(|| Error::Value("invalid pixel format".into()))?;
        let video: ID3D12VideoDevice = match super::video_device(&logical.device) {
            Ok(v) => v.cast(),
            Err(_) => logical.device.cast(),
        }
        .map_err(|e| Error::Unsupported(format!("video decoding on this device: {e}")))?;
        let device4: ID3D12Device4 = logical.device.cast().map_err(|_| Error::Unsupported("ID3D12Device4".into()))?;
        // Whole blocks of the codec's largest size, which a stream's pictures can be made of.
        let block = if desc.codec == VideoCodec::H265 { 64 } else { 16 };
        let (w, mut h) = (desc.width.next_multiple_of(block), desc.height.next_multiple_of(block));
        unsafe {
            let mut support = D3D12_FEATURE_DATA_VIDEO_DECODE_SUPPORT {
                Configuration: configuration,
                Width: w,
                Height: h,
                DecodeFormat: format,
                FrameRate: DXGI_RATIONAL { Numerator: 30, Denominator: 1 },
                ..Default::default()
            };
            let asked = video.CheckFeatureSupport(D3D12_FEATURE_VIDEO_DECODE_SUPPORT, &mut support as *mut _ as *mut _, size_of_val(&support) as u32);
            if asked.is_err() || !support.SupportFlags.contains(D3D12_VIDEO_DECODE_SUPPORT_FLAG_SUPPORTED) || support.DecodeTier == D3D12_VIDEO_DECODE_TIER_NOT_SUPPORTED {
                return Err(Error::Unsupported(format!("{:?} {}-bit decoding of {}x{} on this device (D3D12 video decode)", desc.codec, desc.bits, desc.width, desc.height)));
            }
            let flags = support.ConfigurationFlags;
            if flags.contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_HEIGHT_ALIGNMENT_MULTIPLE_32_REQUIRED) {
                h = h.next_multiple_of(32);
            }
            let reference_only = flags.contains(D3D12_VIDEO_DECODE_CONFIGURATION_FLAG_REFERENCE_ONLY_ALLOCATIONS_REQUIRED);
            let slots = desc.max_references + 1;
            // AV1 can show a picture later than it decodes it.
            let output_slices = if desc.codec == VideoCodec::Av1 { slots } else { 1 };

            let decoder: ID3D12VideoDecoder = video.CreateVideoDecoder(&D3D12_VIDEO_DECODER_DESC { NodeMask: 0, Configuration: configuration }).map_err(hr("Unable to create the video decoder"))?;
            let heap: ID3D12VideoDecoderHeap = video
                .CreateVideoDecoderHeap(&D3D12_VIDEO_DECODER_HEAP_DESC {
                    NodeMask: 0,
                    Configuration: configuration,
                    DecodeWidth: w,
                    DecodeHeight: h,
                    Format: format,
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
                    Format: format,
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
                (texture(slots, D3D12_RESOURCE_FLAG_VIDEO_DECODE_REFERENCE_ONLY | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)?, Some(texture(output_slices, D3D12_RESOURCE_FLAG_NONE)?))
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
                output_slices,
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

impl D3d12VideoDecoder {
    /// The slice of `output` a slot's picture is in.
    fn output_slice(&self, slot: usize) -> u32 {
        slot as u32 % self.output_slices
    }

    /// The subresources of its two planes.
    fn output_planes(&self, slot: usize) -> [u32; 2] {
        let s = self.output_slice(slot);
        [s, s + self.output_slices]
    }

    /// Decode `p` into its slot and wait for it.
    fn run(&self, frame: &mut Frame, p: &Picture) -> Result<()> {
        let (cw, ch) = p.coded_size();
        if cw > self.coded.0 || ch > self.coded.1 {
            return Err(Error::Unsupported(format!("a video of {cw}x{ch} cropped to {}x{}", self.desc.width, self.desc.height)));
        }
        let size = p.data().len() as u64;
        if size > frame.bitstream_size {
            let larger = size.next_multiple_of(65536);
            frame.bitstream = upload_buffer(&self.logical, larger)?;
            frame.bitstream_size = larger;
        }
        unsafe {
            let mut at = std::ptr::null_mut();
            frame.bitstream.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut at)).map_err(hr("unable to map the video bitstream"))?;
            std::ptr::copy_nonoverlapping(p.data().as_ptr(), at as *mut u8, p.data().len());
            frame.bitstream.Unmap(0, None);
        }

        let mut arguments = Arguments::new(p, frame.value as u32 + 1);
        // Surfaces are indexed by slot; null where this picture refers to none.
        let references = p.references();
        let named = |slot: u32| slot == p.slot() as u32 || references.contains(&(slot as usize));
        let mut textures: Vec<Option<ID3D12Resource>> = (0..self.slots).map(|s| named(s).then(|| self.dpb.clone())).collect();
        let mut subresources: Vec<u32> = (0..self.slots).collect();
        let mut heaps: Vec<Option<ID3D12VideoDecoderHeap>> = (0..self.slots).map(|s| named(s).then(|| self.heap.clone())).collect();
        let mut input = D3D12_VIDEO_DECODE_INPUT_STREAM_ARGUMENTS {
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
        arguments.set(&mut input);

        let slot = p.slot() as u32;
        let space = DXGI_COLOR_SPACE_YCBCR_STUDIO_G22_LEFT_P709;
        let output = match &self.output {
            // The picture apart from the reference, the colours untouched.
            Some(out) => D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS {
                pOutputTexture2D: weak(out),
                OutputSubresource: self.output_slice(p.slot()),
                ConversionArguments: D3D12_VIDEO_DECODE_CONVERSION_ARGUMENTS { Enable: true.into(), pReferenceTexture2D: weak(&self.dpb), ReferenceSubresource: slot, OutputColorSpace: space, DecodeColorSpace: space },
            },
            None => D3D12_VIDEO_DECODE_OUTPUT_STREAM_ARGUMENTS { pOutputTexture2D: weak(&self.dpb), OutputSubresource: slot, ConversionArguments: Default::default() },
        };

        let (c, r, w) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_VIDEO_DECODE_READ, D3D12_RESOURCE_STATE_VIDEO_DECODE_WRITE);
        let all = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
        let mut before: Vec<D3D12_RESOURCE_BARRIER> = self.slot_planes(slot, c, w).into();
        let mut after: Vec<D3D12_RESOURCE_BARRIER> = self.slot_planes(slot, w, c).into();
        for s in references {
            before.extend(self.slot_planes(s as u32, c, r));
            after.extend(self.slot_planes(s as u32, r, c));
        }
        if let Some(out) = &self.output {
            for sub in self.output_planes(p.slot()) {
                before.push(transition(out, sub, c, w));
                after.push(transition(out, sub, w, c));
            }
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
        }
        frame.value = value;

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

impl VideoDecoderImpl for D3d12VideoDecoder {
    fn decode(&self, _stream: &Stream, unit: &Unit, target: &dyn ResourceImpl) -> Result<()> {
        let dst = target.as_any().downcast_ref::<D3d12Resource>().ok_or_else(|| Error::Value("Expected a d3d12 Texture object".into()))?;
        let mut guard = self.frame.lock().unwrap();
        let frame = &mut *guard;
        self.wait(frame.value)?;
        for p in &unit.pictures {
            self.run(frame, p)?;
        }
        // The slot goes back to COMMON whatever comes next.
        let (src, src_sub, planes) = match &self.output {
            Some(out) => (out, self.output_slice(unit.show), self.output_slices),
            None => (&self.dpb, unit.show as u32, self.slots),
        };
        let copied = self.logical.submit_async(|l| {
            let (left, top) = unit.origin;
            let (c, all) = (D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES);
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
        self.logical.wait_for(MAIN, copied)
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
        assert_eq!((size_of::<PicParams265>(), size_of::<Qmatrix265>()), (232, 1000));
        assert_eq!(std::mem::offset_of!(PicParams265, tools), 24);
        assert_eq!(std::mem::offset_of!(PicParams265, poc), 120);
        assert_eq!((size_of::<ReferenceAv1>(), size_of::<TileAv1>()), (36, 16));
        assert_eq!(std::mem::offset_of!(PicParamsAv1, coding), 280);
        assert_eq!(std::mem::offset_of!(PicParamsAv1, references), 288);
    }
}
