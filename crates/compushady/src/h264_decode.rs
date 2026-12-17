//! The host's side of H.264 decoding, shared by every backend whose API decodes pictures but not
//! streams (Vulkan Video, D3D12 Video Decode): parameter sets, slice headers, picture order
//! counts and the marking of reference pictures (ITU-T H.264 7.3, 8.2.1, 8.2.4.1 and 8.2.5).
//!
//! Progressive 8-bit 4:2:0 streams of one slice group: what decoders of the High profile take,
//! without interlacing. Pictures come out as they are decoded, so no reference is ever waited
//! for by the output: the decoded picture buffer here holds references only.
use std::collections::BTreeMap;

use crate::{Error, Result, VideoInfo};

pub(crate) const MAX_REFERENCES: usize = 16;

fn bad(what: &str) -> Error {
    Error::Value(format!("H.264 stream: {what}"))
}

/// What [`Reader`] finds wrong, in a stream of either codec.
fn wrong(what: &str) -> Error {
    Error::Value(format!("video stream: {what}"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("H.264 streams with {what}"))
}

/// The NAL units of an Annex B byte stream, start codes and trailing zeros removed.
pub(crate) fn nal_units(data: &[u8]) -> Vec<&[u8]> {
    let mut units: Vec<&[u8]> = Vec::new();
    let mut start = None;
    let mut push = |from: Option<usize>, to: usize| {
        if let Some(s) = from {
            let unit = &data[s..to];
            let end = unit.iter().rposition(|b| *b != 0).map_or(0, |p| p + 1);
            if end > 0 {
                units.push(&unit[..end]);
            }
        }
    };
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i..i + 3] == [0, 0, 1] {
            push(start, i);
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    push(start, data.len());
    units
}

/// The access units (one coded picture each, with what precedes it) of an Annex B stream.
pub(crate) fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut start = None;
    let mut has_picture = false;
    let base = data.as_ptr() as usize;
    for nal in nal_units(data) {
        // From the start code: three bytes, or four with the zero before them.
        let mut at = nal.as_ptr() as usize - base - 3;
        if at > 0 && data[at - 1] == 0 {
            at -= 1;
        }
        let kind = nal[0] & 31;
        // first_mb_in_slice 0 is a single set bit: the slice starts a picture.
        let slice = matches!(kind, 1 | 2 | 5);
        let first = slice && nal.get(1).is_some_and(|b| b & 0x80 != 0);
        if has_picture && (first || matches!(kind, 6..=9 | 14..=18)) {
            units.push(&data[start.unwrap_or(0)..at]);
            start = None;
            has_picture = false;
        }
        start.get_or_insert(at);
        has_picture |= slice;
    }
    if has_picture {
        units.push(&data[start.unwrap_or(0)..]);
    }
    units
}

/// Reads an RBSP (of H.264 or H.265): emulation prevention removed, MSB first.
pub(crate) struct Reader {
    bytes: Vec<u8>,
    at: usize,
}

impl Reader {
    /// The payload of a NAL unit, after its header of `header` bytes.
    pub(crate) fn new(nal: &[u8], header: usize) -> Self {
        let mut bytes = Vec::with_capacity(nal.len());
        let mut zeros = 0;
        for &b in nal.iter().skip(header) {
            if zeros >= 2 && b == 3 {
                zeros = 0;
                continue;
            }
            bytes.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        Self { bytes, at: 0 }
    }

    /// Bits read so far.
    pub(crate) fn at(&self) -> usize {
        self.at
    }

    pub(crate) fn skip(&mut self, bits: usize) -> Result<()> {
        self.at += bits;
        if self.at > self.bytes.len() * 8 { Err(wrong("it ends inside a header")) } else { Ok(()) }
    }

    pub(crate) fn bit(&mut self) -> Result<bool> {
        let byte = *self.bytes.get(self.at / 8).ok_or_else(|| wrong("it ends inside a header"))?;
        let bit = byte >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(bit != 0)
    }

    pub(crate) fn u(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = v << 1 | self.bit()? as u32;
        }
        Ok(v)
    }

    pub(crate) fn ue(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros > 31 {
                return Err(wrong("an impossible number"));
            }
        }
        Ok(((1u64 << zeros) - 1 + self.u(zeros)? as u64) as u32)
    }

    /// ue(v) of at most `max`.
    pub(crate) fn ue_to(&mut self, max: u32, what: &str) -> Result<u32> {
        let v = self.ue()?;
        if v > max { Err(wrong(&format!("{what} of {v}"))) } else { Ok(v) }
    }

    /// se(v) from `min` to `max`.
    pub(crate) fn se_in(&mut self, min: i32, max: i32, what: &str) -> Result<i32> {
        let v = self.se()?;
        if (min..=max).contains(&v) { Ok(v) } else { Err(wrong(&format!("{what} value of {v}"))) }
    }

    pub(crate) fn se(&mut self) -> Result<i32> {
        let k = self.ue()? as i64;
        Ok(if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) } as i32)
    }

    /// more_rbsp_data: anything before the stop bit, the last one set.
    fn more(&self) -> bool {
        let Some(last) = self.bytes.iter().rposition(|b| *b != 0) else { return false };
        self.at < last * 8 + 7 - self.bytes[last].trailing_zeros() as usize
    }
}

/// Scaling lists in the order they are coded (zigzag): six 4x4 ones, then the intra and inter
/// luma 8x8 ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScalingLists {
    pub l4x4: [[u8; 16]; 6],
    pub l8x8: [[u8; 64]; 2],
}

pub(crate) const FLAT: ScalingLists = ScalingLists { l4x4: [[16; 16]; 6], l8x8: [[16; 64]; 2] };

// Tables 7-3 and 7-4.
#[rustfmt::skip]
const DEFAULT: ScalingLists = {
    const INTRA4: [u8; 16] = [6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42];
    const INTER4: [u8; 16] = [10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34];
    ScalingLists {
        l4x4: [INTRA4, INTRA4, INTRA4, INTER4, INTER4, INTER4],
        l8x8: [
            [
                6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23,
                23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
                27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
                31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
            ],
            [
                9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21,
                21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24,
                24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
                27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
            ],
        ],
    }
};

/// scaling_list(): `Ok(false)` when the default list is to be used.
fn scaling_list(r: &mut Reader, list: &mut [u8]) -> Result<bool> {
    let (mut last, mut next) = (8i32, 8i32);
    for (j, v) in list.iter_mut().enumerate() {
        if next != 0 {
            next = (last + r.se()? + 256).rem_euclid(256);
            if j == 0 && next == 0 {
                return Ok(false);
            }
        }
        last = if next == 0 { last } else { next };
        *v = last as u8;
    }
    Ok(true)
}

/// The lists of an SPS or PPS. A list that is absent falls back: the first of each kind to
/// `fallback`'s, the others to the one before them.
fn scaling_lists(r: &mut Reader, n8x8: usize, fallback: &ScalingLists) -> Result<ScalingLists> {
    let mut out = *fallback;
    for i in 0..6 {
        if !r.bit()? {
            out.l4x4[i] = if i % 3 == 0 { fallback.l4x4[i] } else { out.l4x4[i - 1] };
        } else if !scaling_list(r, &mut out.l4x4[i])? {
            out.l4x4[i] = DEFAULT.l4x4[i];
        }
    }
    for i in 0..n8x8 {
        if !r.bit()? {
            out.l8x8[i] = fallback.l8x8[i];
        } else if !scaling_list(r, &mut out.l8x8[i])? {
            out.l8x8[i] = DEFAULT.l8x8[i];
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    /// The NAL unit itself, for decoders that read it.
    pub nal: Vec<u8>,
    pub id: u32,
    pub profile_idc: u8,
    pub constraints: u8,
    pub level_idc: u8,
    /// `None`: flat lists.
    pub scaling: Option<ScalingLists>,
    pub log2_max_frame_num: u32,
    pub poc_type: u32,
    pub log2_max_poc_lsb: u32,
    pub delta_pic_order_always_zero: bool,
    pub offset_for_non_ref_pic: i32,
    pub offset_for_top_to_bottom_field: i32,
    pub offset_for_ref_frame: Vec<i32>,
    pub max_num_ref_frames: u32,
    pub gaps_in_frame_num_allowed: bool,
    /// Size in macroblocks.
    pub width_mbs: u32,
    pub height_mbs: u32,
    pub direct_8x8_inference: bool,
    /// Left, right, top and bottom, in luma samples.
    pub crop: [u32; 4],
    /// Pictures that can precede one in decoding order and follow it in output order.
    pub max_reorder: u32,
    /// Luma of 0 to 255 and not 16 to 235.
    pub full_range: bool,
}

impl Sps {
    pub fn coded_size(&self) -> (u32, u32) {
        (self.width_mbs * 16, self.height_mbs * 16)
    }

    pub fn info(&self) -> VideoInfo {
        let (w, h) = self.coded_size();
        VideoInfo {
            width: w - self.crop[0] - self.crop[1],
            height: h - self.crop[2] - self.crop[3],
            max_references: self.max_num_ref_frames.max(1),
            max_reorder: self.max_reorder,
            full_range: self.full_range,
            bits: 8,
        }
    }

    fn parse(nal: &[u8]) -> Result<Self> {
        let r = &mut Reader::new(nal, 1);
        let (profile_idc, constraints, level_idc) = (r.u(8)? as u8, r.u(8)? as u8, r.u(8)? as u8);
        let id = r.ue_to(31, "an SPS id")?;
        let mut scaling = None;
        if matches!(profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
            if r.ue_to(3, "a chroma format")? != 1 {
                return Err(unsupported("chroma other than 4:2:0"));
            }
            if r.ue()? != 0 || r.ue()? != 0 {
                return Err(unsupported("more than 8 bits a sample"));
            }
            if r.bit()? {
                return Err(unsupported("lossless macroblocks"));
            }
            if r.bit()? {
                scaling = Some(scaling_lists(r, 2, &DEFAULT)?);
            }
        }
        let log2_max_frame_num = r.ue_to(12, "log2_max_frame_num_minus4")? + 4;
        let poc_type = r.ue_to(2, "a picture order count type")?;
        let mut s = Sps {
            nal: nal.to_vec(),
            id,
            profile_idc,
            constraints,
            level_idc,
            scaling,
            log2_max_frame_num,
            poc_type,
            log2_max_poc_lsb: 4,
            delta_pic_order_always_zero: false,
            offset_for_non_ref_pic: 0,
            offset_for_top_to_bottom_field: 0,
            offset_for_ref_frame: Vec::new(),
            max_num_ref_frames: 0,
            gaps_in_frame_num_allowed: false,
            width_mbs: 0,
            height_mbs: 0,
            direct_8x8_inference: false,
            crop: [0; 4],
            max_reorder: 0,
            full_range: false,
        };
        if poc_type == 0 {
            s.log2_max_poc_lsb = r.ue_to(12, "log2_max_pic_order_cnt_lsb_minus4")? + 4;
        } else if poc_type == 1 {
            s.delta_pic_order_always_zero = r.bit()?;
            s.offset_for_non_ref_pic = r.se()?;
            s.offset_for_top_to_bottom_field = r.se()?;
            for _ in 0..r.ue_to(255, "a cycle of reference frames")? {
                s.offset_for_ref_frame.push(r.se()?);
            }
        }
        s.max_num_ref_frames = r.ue_to(MAX_REFERENCES as u32, "max_num_ref_frames")?;
        s.gaps_in_frame_num_allowed = r.bit()?;
        s.width_mbs = r.ue_to(1023, "a width in macroblocks")? + 1;
        s.height_mbs = r.ue_to(1023, "a height in macroblocks")? + 1;
        if !r.bit()? {
            return Err(unsupported("interlacing"));
        }
        s.direct_8x8_inference = r.bit()?;
        if r.bit()? {
            for c in &mut s.crop {
                *c = r.ue_to(16384, "a crop")? * 2;
            }
            let (w, h) = s.coded_size();
            if s.crop[0] + s.crop[1] >= w || s.crop[2] + s.crop[3] >= h {
                return Err(bad("nothing left by its crop"));
            }
        }
        // Without the VUI's word for it, as many pictures as the level's buffer holds (Table A-1).
        let max_dpb_mbs = match level_idc {
            0..=10 => 396,
            11 if constraints & 0x10 != 0 => 396,
            11 => 900,
            12..=20 => 2376,
            21 => 4752,
            22..=30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320,
        };
        s.max_reorder = if poc_type == 2 { 0 } else { (max_dpb_mbs / (s.width_mbs * s.height_mbs)).min(MAX_REFERENCES as u32) };
        if r.bit()? {
            // A broken VUI does not keep its stream from decoding.
            if let Ok(Some(n)) = vui(r, &mut s.full_range) {
                s.max_reorder = n.min(MAX_REFERENCES as u32);
            }
        }
        Ok(s)
    }
}

/// max_num_reorder_frames of vui_parameters(), when it is there, and video_full_range_flag.
fn vui(r: &mut Reader, full_range: &mut bool) -> Result<Option<u32>> {
    if r.bit()? && r.u(8)? == 255 {
        r.u(32)?; // sar_width, sar_height
    }
    if r.bit()? {
        r.bit()?; // overscan_appropriate_flag
    }
    if r.bit()? {
        r.u(3)?; // video_format
        *full_range = r.bit()?;
        if r.bit()? {
            r.u(24)?; // colour description
        }
    }
    if r.bit()? {
        (r.ue()?, r.ue()?); // chroma sample locations
    }
    if r.bit()? {
        (r.u(32)?, r.u(32)?, r.bit()?); // timing
    }
    let hrd = [hrd_parameters(r)?, hrd_parameters(r)?];
    if hrd[0] || hrd[1] {
        r.bit()?; // low_delay_hrd_flag
    }
    r.bit()?; // pic_struct_present_flag
    if !r.bit()? {
        return Ok(None);
    }
    r.bit()?; // motion_vectors_over_pic_boundaries_flag
    for _ in 0..4 {
        r.ue()?;
    }
    Ok(Some(r.ue()?))
}

fn hrd_parameters(r: &mut Reader) -> Result<bool> {
    if !r.bit()? {
        return Ok(false);
    }
    let n = r.ue_to(31, "cpb_cnt_minus1")? + 1;
    r.u(8)?; // scales
    for _ in 0..n {
        (r.ue()?, r.ue()?, r.bit()?);
    }
    r.u(20)?; // lengths
    Ok(true)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    /// The NAL unit itself, for decoders that read it.
    pub nal: Vec<u8>,
    pub id: u32,
    pub sps: u32,
    pub cabac: bool,
    pub bottom_field_pic_order_in_frame: bool,
    /// num_ref_idx_l0/l1_default_active_minus1
    pub default_refs: [u32; 2],
    pub weighted_pred: bool,
    pub weighted_bipred: u32,
    /// pic_init_qp_minus26, pic_init_qs_minus26
    pub init_qp: i32,
    pub init_qs: i32,
    pub chroma_qp_offset: i32,
    pub second_chroma_qp_offset: i32,
    pub deblocking_control: bool,
    pub constrained_intra_pred: bool,
    pub redundant_pic_cnt: bool,
    pub transform_8x8: bool,
    /// The PPS's own lists, fallbacks resolved; `None`: the SPS's.
    pub scaling: Option<ScalingLists>,
}

impl Pps {
    fn parse(nal: &[u8], spss: &BTreeMap<u32, Sps>) -> Result<Self> {
        let r = &mut Reader::new(nal, 1);
        let id = r.ue_to(255, "a PPS id")?;
        let sps = r.ue_to(31, "an SPS id")?;
        let cabac = r.bit()?;
        let bottom_field_pic_order_in_frame = r.bit()?;
        if r.ue()? != 0 {
            return Err(unsupported("slice groups"));
        }
        let mut p = Pps {
            nal: nal.to_vec(),
            id,
            sps,
            cabac,
            bottom_field_pic_order_in_frame,
            default_refs: [r.ue_to(31, "a reference count")?, r.ue_to(31, "a reference count")?],
            weighted_pred: r.bit()?,
            weighted_bipred: r.u(2)?,
            init_qp: r.se()?,
            init_qs: r.se()?,
            chroma_qp_offset: r.se()?,
            second_chroma_qp_offset: 0,
            deblocking_control: r.bit()?,
            constrained_intra_pred: r.bit()?,
            redundant_pic_cnt: r.bit()?,
            transform_8x8: false,
            scaling: None,
        };
        p.second_chroma_qp_offset = p.chroma_qp_offset;
        if r.more() {
            p.transform_8x8 = r.bit()?;
            if r.bit()? {
                // Fall-back rule B with the SPS's lists, rule A (the default ones) without.
                let fallback = spss.get(&sps).and_then(|s| s.scaling).unwrap_or(DEFAULT);
                p.scaling = Some(scaling_lists(r, if p.transform_8x8 { 2 } else { 0 }, &fallback)?);
            }
            p.second_chroma_qp_offset = r.se()?;
        }
        Ok(p)
    }
}

/// A memory management control operation (Table 7-9), for frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mmco {
    /// difference_of_pic_nums_minus1
    ShortUnused(u32),
    LongUnused(u32),
    ShortToLong(u32, u32),
    MaxLong(u32),
    Clear,
    CurrentLong(u32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Marking {
    /// The IDR picture: whether it is a long-term reference.
    Idr(bool),
    Sliding,
    Adaptive(Vec<Mmco>),
}

#[derive(Debug, Clone)]
struct Slice {
    pps: u32,
    intra: bool,
    frame_num: u32,
    idr_pic_id: u32,
    poc_lsb: i32,
    delta_poc_bottom: i32,
    delta_poc: [i32; 2],
    redundant: bool,
    marking: Marking,
}

impl Slice {
    fn parse(nal: &[u8], spss: &BTreeMap<u32, Sps>, ppss: &BTreeMap<u32, Pps>) -> Result<Self> {
        let (ref_idc, idr) = (nal[0] >> 5 & 3, nal[0] & 31 == 5);
        // Only the header is read: no need to unescape a whole slice.
        let r = &mut Reader::new(&nal[..nal.len().min(2048)], 1);
        r.ue()?; // first_mb_in_slice
        let kind = r.ue_to(9, "a slice type")? % 5;
        if kind > 2 {
            return Err(unsupported("switching slices"));
        }
        let (p_slice, b_slice) = (kind == 0, kind == 1);
        let pps_id = r.ue_to(255, "a PPS id")?;
        let pps = ppss.get(&pps_id).ok_or_else(|| bad("a picture before its parameter sets (start at a key frame)"))?;
        let sps = spss.get(&pps.sps).ok_or_else(|| bad("a picture before its parameter sets (start at a key frame)"))?;
        let mut s = Slice {
            pps: pps_id,
            intra: kind == 2,
            frame_num: r.u(sps.log2_max_frame_num)?,
            idr_pic_id: 0,
            poc_lsb: 0,
            delta_poc_bottom: 0,
            delta_poc: [0; 2],
            redundant: false,
            marking: Marking::Sliding,
        };
        if idr {
            s.idr_pic_id = r.ue_to(65535, "an IDR picture id")?;
        }
        if sps.poc_type == 0 {
            s.poc_lsb = r.u(sps.log2_max_poc_lsb)? as i32;
            if pps.bottom_field_pic_order_in_frame {
                s.delta_poc_bottom = r.se()?;
            }
        } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
            s.delta_poc[0] = r.se()?;
            if pps.bottom_field_pic_order_in_frame {
                s.delta_poc[1] = r.se()?;
            }
        }
        if pps.redundant_pic_cnt {
            s.redundant = r.ue()? != 0;
        }
        if ref_idc == 0 {
            return Ok(s);
        }
        // What lies between here and the marking.
        if b_slice {
            r.bit()?; // direct_spatial_mv_pred_flag
        }
        let mut refs = pps.default_refs;
        if (p_slice || b_slice) && r.bit()? {
            refs[0] = r.ue_to(31, "a reference count")?;
            if b_slice {
                refs[1] = r.ue_to(31, "a reference count")?;
            }
        }
        let lists = if b_slice { 2 } else { p_slice as usize };
        for _ in 0..lists {
            if r.bit()? {
                while r.ue_to(3, "a reference list modification")? != 3 {
                    r.ue()?;
                }
            }
        }
        if (pps.weighted_pred && p_slice) || (pps.weighted_bipred == 1 && b_slice) {
            (r.ue()?, r.ue()?); // denominators
            for n in &refs[..lists] {
                for _ in 0..=*n {
                    if r.bit()? {
                        (r.se()?, r.se()?);
                    }
                    if r.bit()? {
                        (r.se()?, r.se()?, r.se()?, r.se()?);
                    }
                }
            }
        }
        s.marking = if idr {
            r.bit()?; // no_output_of_prior_pics_flag
            Marking::Idr(r.bit()?)
        } else if !r.bit()? {
            Marking::Sliding
        } else {
            let mut ops = Vec::new();
            loop {
                ops.push(match r.ue_to(6, "a memory management operation")? {
                    0 => break,
                    1 => Mmco::ShortUnused(r.ue()?),
                    2 => Mmco::LongUnused(r.ue()?),
                    3 => Mmco::ShortToLong(r.ue()?, r.ue()?),
                    4 => Mmco::MaxLong(r.ue()?),
                    5 => Mmco::Clear,
                    _ => Mmco::CurrentLong(r.ue()?),
                });
                if ops.len() > 64 {
                    return Err(bad("an endless reference marking"));
                }
            }
            Marking::Adaptive(ops)
        };
        Ok(s)
    }
}

/// A reference picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reference {
    /// The slot it was decoded into; `None` for a frame the stream skipped.
    pub slot: Option<usize>,
    pub frame_num: u32,
    /// Its LongTermFrameIdx, for a long-term reference.
    pub long_term: Option<u32>,
    /// Picture order counts of the top and the bottom field.
    pub poc: [i32; 2],
}

/// A picture for the hardware to decode.
#[derive(Debug)]
pub struct Picture {
    pub sps: Sps,
    pub pps: Pps,
    /// Its slices, each a NAL unit after a three-byte start code, and where they start.
    pub data: Vec<u8>,
    pub slices: Vec<u32>,
    pub idr: bool,
    pub intra: bool,
    pub is_reference: bool,
    pub frame_num: u32,
    pub idr_pic_id: u32,
    pub poc: [i32; 2],
    /// Where to decode it: no reference is there.
    pub slot: usize,
    /// What it may refer to, all decoded.
    pub references: Vec<Reference>,
    /// Grows from a picture to the next one shown, over the whole stream.
    pub order: i64,
    /// The decoder's state once the picture is decoded.
    after: State,
}

/// What a picture leaves to the next ones.
#[derive(Debug, Clone, Default)]
struct State {
    references: Vec<Reference>,
    started: bool,
    /// Pictures that reset the order counts so far.
    epoch: i64,
    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: u32,
    prev_ref_frame_num: u32,
    prev_frame_num_offset: i64,
}

/// A stream's decoding state.
#[derive(Debug, Default)]
pub struct Stream {
    spss: BTreeMap<u32, Sps>,
    ppss: BTreeMap<u32, Pps>,
    /// Counts the changes of the parameter sets.
    version: u64,
    state: State,
}

impl Stream {
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Every picture parameter set of the SPS `sps`.
    pub fn pictures_of(&self, sps: u32) -> impl Iterator<Item = &Pps> {
        self.ppss.values().filter(move |p| p.sps == sps)
    }

    /// Read the parameter sets of an access unit and describe its picture. The stream moves on
    /// only with [`Stream::decoded`].
    pub fn picture(&mut self, access_unit: &[u8]) -> Result<Picture> {
        let mut slices: Vec<(&[u8], Slice)> = Vec::new();
        for nal in nal_units(access_unit) {
            match nal[0] & 31 {
                7 => {
                    let sps = Sps::parse(nal)?;
                    if self.spss.get(&sps.id) != Some(&sps) {
                        self.spss.insert(sps.id, sps);
                        self.version += 1;
                    }
                }
                8 => {
                    let pps = Pps::parse(nal, &self.spss)?;
                    if self.ppss.get(&pps.id) != Some(&pps) {
                        self.ppss.insert(pps.id, pps);
                        self.version += 1;
                    }
                }
                1 | 5 => {
                    let slice = Slice::parse(nal, &self.spss, &self.ppss)?;
                    if !slice.redundant {
                        slices.push((nal, slice));
                    }
                }
                2..=4 => return Err(unsupported("data partitioning")),
                _ => {}
            }
        }
        let Some((nal, slice)) = slices.first().cloned() else { return Err(bad("no picture in this access unit")) };
        if slices.iter().any(|(n, s)| s.pps != slice.pps || s.frame_num != slice.frame_num || s.poc_lsb != slice.poc_lsb || (n[0] & 31 == 5) != (nal[0] & 31 == 5)) {
            // Two pictures given at once, or a picture whose slices use several PPSs.
            return Err(bad("the slices of one access unit must be of one picture and one PPS"));
        }
        let pps = self.ppss[&slice.pps].clone();
        let sps = self.spss[&pps.sps].clone();
        let (idr, is_reference) = (nal[0] & 31 == 5, nal[0] >> 5 & 3 != 0);
        let intra = slices.iter().all(|(_, s)| s.intra);
        let mut now = self.state.clone();
        if idr {
            now = State { epoch: now.epoch + 1, ..Default::default() };
        } else if !now.started {
            if !intra {
                return Err(bad("it must start at a key frame"));
            }
            // An intra picture of a stream joined between IDR pictures.
            now.prev_ref_frame_num = slice.frame_num;
            now.prev_frame_num = slice.frame_num;
        }
        now.started = true;

        let max_frame_num = 1u32 << sps.log2_max_frame_num;
        if !idr && slice.frame_num != now.prev_ref_frame_num && slice.frame_num != (now.prev_ref_frame_num + 1) % max_frame_num {
            // Frames the stream skipped, or lost: each takes its place among the references.
            let mut missing = (now.prev_ref_frame_num + 1) % max_frame_num;
            let gap = (slice.frame_num + max_frame_num - missing) % max_frame_num;
            // Only the last ones can still be referenced.
            let skip = gap.saturating_sub(MAX_REFERENCES as u32);
            missing = (missing + skip) % max_frame_num;
            while missing != slice.frame_num {
                slide(&mut now.references, &sps, missing);
                now.references.push(Reference { slot: None, frame_num: missing, long_term: None, poc: [0; 2] });
                if missing < now.prev_frame_num {
                    now.prev_frame_num_offset += max_frame_num as i64;
                }
                now.prev_frame_num = missing;
                missing = (missing + 1) % max_frame_num;
            }
        }

        let poc = order_counts(&mut now, &sps, &slice, idr, is_reference);
        let references: Vec<Reference> = now.references.iter().filter(|r| r.slot.is_some()).copied().collect();
        if references.is_empty() && !intra {
            return Err(bad("every reference of this picture is lost (go on from a key frame)"));
        }
        let slot = (0..=MAX_REFERENCES).find(|s| references.iter().all(|r| r.slot != Some(*s))).ok_or_else(|| bad("more than 16 references"))?;

        let mut order = (now.epoch << 32) + poc[0].min(poc[1]) as i64;
        if is_reference {
            let mut this = Reference { slot: Some(slot), frame_num: slice.frame_num, long_term: None, poc };
            let cleared = mark(&mut now.references, &mut this, &sps, &slice.marking);
            if cleared {
                // As an IDR picture for what follows (8.2.1).
                let base = poc[0].min(poc[1]);
                this.poc = [poc[0] - base, poc[1] - base];
                this.frame_num = 0;
                now.epoch += 1;
                order = now.epoch << 32;
                (now.prev_poc_msb, now.prev_poc_lsb) = (0, this.poc[0]);
                (now.prev_frame_num, now.prev_frame_num_offset) = (0, 0);
            }
            now.prev_ref_frame_num = this.frame_num;
            now.references.push(this);
        }

        let mut data = Vec::with_capacity(slices.iter().map(|(n, _)| n.len() + 3).sum());
        let mut offsets = Vec::with_capacity(slices.len());
        for (nal, _) in &slices {
            offsets.push(data.len() as u32);
            data.extend_from_slice(&[0, 0, 1]);
            data.extend_from_slice(nal);
        }
        Ok(Picture { sps, pps, data, slices: offsets, idr, intra, is_reference, frame_num: slice.frame_num, idr_pic_id: slice.idr_pic_id, poc, slot, references, order, after: now })
    }

    /// `picture` was decoded: the next one follows it.
    pub fn decoded(&mut self, picture: Picture) {
        self.state = picture.after;
    }
}

/// Picture order counts of the top and bottom fields of a frame (8.2.1).
fn order_counts(now: &mut State, sps: &Sps, slice: &Slice, idr: bool, is_reference: bool) -> [i32; 2] {
    if sps.poc_type == 0 {
        let max = 1i32 << sps.log2_max_poc_lsb;
        let (lsb, prev) = (slice.poc_lsb, now.prev_poc_lsb);
        let msb = if lsb < prev && prev - lsb >= max / 2 {
            now.prev_poc_msb.wrapping_add(max)
        } else if lsb > prev && lsb - prev > max / 2 {
            now.prev_poc_msb.wrapping_sub(max)
        } else {
            now.prev_poc_msb
        };
        if is_reference {
            (now.prev_poc_msb, now.prev_poc_lsb) = (msb, lsb);
        }
        let top = msb.wrapping_add(lsb);
        return [top, top.wrapping_add(slice.delta_poc_bottom)];
    }
    if !idr && now.prev_frame_num > slice.frame_num {
        now.prev_frame_num_offset += 1i64 << sps.log2_max_frame_num;
    }
    now.prev_frame_num = slice.frame_num;
    let mut frames = now.prev_frame_num_offset + slice.frame_num as i64;
    if sps.poc_type == 2 {
        let poc = (2 * frames - !is_reference as i64) as i32;
        return [poc, poc];
    }
    let cycle = sps.offset_for_ref_frame.len() as i64;
    if cycle == 0 {
        frames = 0;
    }
    if !is_reference && frames > 0 {
        frames -= 1;
    }
    let mut expected = 0i64;
    if frames > 0 {
        let (cycles, in_cycle) = ((frames - 1) / cycle, (frames - 1) % cycle);
        let sum = |n: usize| sps.offset_for_ref_frame[..n].iter().map(|o| *o as i64).sum::<i64>();
        expected = cycles * sum(cycle as usize) + sum(in_cycle as usize + 1);
    }
    if !is_reference {
        expected += sps.offset_for_non_ref_pic as i64;
    }
    let top = expected + slice.delta_poc[0] as i64;
    [top as i32, (top + sps.offset_for_top_to_bottom_field as i64 + slice.delta_poc[1] as i64) as i32]
}

/// FrameNumWrap: a short-term reference's frame_num seen from `current`.
fn wrapped(r: &Reference, current: u32, sps: &Sps) -> i64 {
    r.frame_num as i64 - if r.frame_num > current { 1i64 << sps.log2_max_frame_num } else { 0 }
}

/// Sliding window marking (8.2.5.3): room for one more reference.
fn slide(references: &mut Vec<Reference>, sps: &Sps, current: u32) {
    while references.len() >= sps.max_num_ref_frames.max(1) as usize {
        let oldest = references.iter().enumerate().filter(|(_, r)| r.long_term.is_none()).min_by_key(|(_, r)| wrapped(r, current, sps)).map(|(i, _)| i);
        // Only long-term references left: the stream is wrong, drop the first.
        references.remove(oldest.unwrap_or(0));
    }
}

/// Mark the references after decoding `this`, a reference itself (8.2.5). Whether everything
/// was cleared (memory_management_control_operation 5).
fn mark(references: &mut Vec<Reference>, this: &mut Reference, sps: &Sps, marking: &Marking) -> bool {
    let ops = match marking {
        Marking::Idr(long) => {
            references.clear();
            this.long_term = long.then_some(0);
            return false;
        }
        Marking::Sliding => {
            slide(references, sps, this.frame_num);
            return false;
        }
        Marking::Adaptive(ops) => ops,
    };
    let current = this.frame_num;
    let mut cleared = false;
    // The short-term reference difference_of_pic_nums_minus1 names.
    let short = |references: &[Reference], difference: u32| {
        let number = current as i64 - (difference as i64 + 1);
        references.iter().position(|r| r.long_term.is_none() && wrapped(r, current, sps) == number)
    };
    for op in ops {
        match *op {
            Mmco::ShortUnused(d) => {
                if let Some(i) = short(references, d) {
                    references.remove(i);
                }
            }
            Mmco::LongUnused(index) => references.retain(|r| r.long_term != Some(index)),
            Mmco::ShortToLong(d, index) => {
                references.retain(|r| r.long_term != Some(index));
                if let Some(i) = short(references, d) {
                    references[i].long_term = Some(index);
                }
            }
            Mmco::MaxLong(end) => references.retain(|r| r.long_term.is_none_or(|i| i < end)),
            Mmco::Clear => {
                references.clear();
                cleared = true;
            }
            Mmco::CurrentLong(index) => {
                references.retain(|r| r.long_term != Some(index));
                this.long_term = Some(index);
            }
        }
    }
    // A stream that leaves no room is wrong: make some, the slots are counted on it.
    slide(references, sps, current);
    cleared
}

/// What the first SPS of `data` says.
pub(crate) fn stream_info(data: &[u8]) -> Result<VideoInfo> {
    let sps = nal_units(data).into_iter().find(|n| n[0] & 31 == 7).ok_or_else(|| bad("no SPS"))?;
    Ok(Sps::parse(sps)?.info())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sps(refs: u32) -> Sps {
        let p = crate::h264::Params { width: 320, height: 180, level_idc: 41, log2_max_frame_num: 4, fps: 30, cabac: true, transform_8x8: true };
        let headers = crate::h264::parameter_sets(&p);
        let mut s = Sps::parse(nal_units(&headers)[0]).unwrap();
        s.max_num_ref_frames = refs;
        s
    }

    fn short(frame_num: u32) -> Reference {
        Reference { slot: Some(frame_num as usize), frame_num, long_term: None, poc: [0; 2] }
    }

    fn numbers(references: &[Reference]) -> Vec<(u32, Option<u32>)> {
        references.iter().map(|r| (r.frame_num, r.long_term)).collect()
    }

    #[test]
    fn the_encoders_own_parameter_sets() {
        let p = crate::h264::Params { width: 1918, height: 1078, level_idc: 41, log2_max_frame_num: 16, fps: 30, cabac: true, transform_8x8: true };
        let headers = crate::h264::parameter_sets(&p);
        assert_eq!(stream_info(&headers).unwrap(), VideoInfo { width: 1918, height: 1078, max_references: 1, max_reorder: 0, full_range: false, bits: 8 });
        let units = nal_units(&headers);
        let s = Sps::parse(units[0]).unwrap();
        assert_eq!((s.profile_idc, s.level_idc, s.log2_max_frame_num, s.poc_type), (100, 41, 16, 2));
        assert_eq!((s.coded_size(), s.crop), ((1920, 1088), [0, 2, 0, 10]));
        let pps = Pps::parse(units[1], &BTreeMap::from([(0, s)])).unwrap();
        assert!(pps.cabac && pps.transform_8x8 && pps.deblocking_control && pps.scaling.is_none());
        assert!(matches!(stream_info(&[1, 2, 3]), Err(Error::Value(_))));
        // Cut anywhere, a header is an error and not a panic.
        for n in 1..units[0].len() {
            let _ = Sps::parse(&units[0][..n]);
        }
    }

    #[test]
    fn access_units_start_at_headers_and_first_slices() {
        let nal = |b: &[u8]| [&[0, 0, 0, 1], b].concat();
        let idr = [nal(&[0x67, 1]), nal(&[0x68, 1]), nal(&[0x65, 0x80, 1]), nal(&[0x65, 0x40, 1])].concat();
        let p = nal(&[0x41, 0x80, 1]);
        let sei_p = [nal(&[0x06, 5]), nal(&[0x41, 0x80, 2])].concat();
        let stream = [idr.clone(), p.clone(), sei_p.clone()].concat();
        assert_eq!(access_units(&stream), [&idr[..], &p[..], &sei_p[..]]);
        assert!(access_units(&nal(&[0x67, 1])).is_empty());
    }

    #[test]
    fn the_window_slides_over_wrapped_frame_numbers() {
        let s = sps(3);
        let mut r = vec![short(14), short(15), short(0)];
        let mut this = short(1);
        mark(&mut r, &mut this, &s, &Marking::Sliding);
        assert_eq!(numbers(&r), [(15, None), (0, None)]);
        // Long-term references stay.
        let mut r = vec![Reference { long_term: Some(0), ..short(3) }, short(4), short(5)];
        mark(&mut r, &mut short(6), &s, &Marking::Sliding);
        assert_eq!(numbers(&r), [(3, Some(0)), (5, None)]);
    }

    #[test]
    fn memory_management_operations() {
        let s = sps(4);
        let start = || vec![short(5), short(6), short(7)];
        let run = |ops: &[Mmco], frame_num| {
            let (mut r, mut this) = (start(), short(frame_num));
            let cleared = mark(&mut r, &mut this, &s, &Marking::Adaptive(ops.to_vec()));
            (numbers(&r), this.long_term, cleared)
        };
        // PicNum 8 - (1 + 1) = 6
        assert_eq!(run(&[Mmco::ShortUnused(1)], 8), (vec![(5, None), (7, None)], None, false));
        assert_eq!(run(&[Mmco::ShortToLong(0, 2), Mmco::CurrentLong(1)], 8), (vec![(5, None), (6, None), (7, Some(2))], Some(1), false));
        assert_eq!(run(&[Mmco::ShortToLong(0, 2), Mmco::MaxLong(2)], 8), (vec![(5, None), (6, None)], None, false));
        assert_eq!(run(&[Mmco::ShortToLong(0, 2), Mmco::ShortToLong(1, 2)], 8), (vec![(5, None), (6, Some(2))], None, false));
        assert_eq!(run(&[Mmco::ShortToLong(0, 2), Mmco::LongUnused(2)], 8), (vec![(5, None), (6, None)], None, false));
        assert_eq!(run(&[Mmco::Clear], 8), (vec![], None, true));
    }

    #[test]
    fn order_counts_wrap() {
        let mut s = sps(1);
        (s.poc_type, s.log2_max_poc_lsb) = (0, 4);
        let slice = |poc_lsb, frame_num| Slice { pps: 0, intra: true, frame_num, idr_pic_id: 0, poc_lsb, delta_poc_bottom: 0, delta_poc: [0; 2], redundant: false, marking: Marking::Sliding };
        let mut now = State::default();
        // Decoding order of a stream with B pictures, over the 4 bits of the count.
        let got: Vec<i32> = [0, 6, 2, 4, 12, 8, 10, 2, 14, 0].iter().map(|lsb| order_counts(&mut now, &s, &slice(*lsb, 0), false, matches!(lsb, 0 | 6 | 12))[0]).collect();
        assert_eq!(got, [0, 6, 2, 4, 12, 8, 10, 18, 14, 16]);
        // Type 2: twice the frame number, unwrapped.
        s.poc_type = 2;
        let mut now = State::default();
        let got: Vec<i32> = [(0, true), (1, true), (15, true), (0, true), (1, false)].iter().map(|(n, r)| order_counts(&mut now, &s, &slice(0, *n), false, *r)[0]).collect();
        assert_eq!(got, [0, 2, 30, 32, 33]);
        // Type 1: a cycle of two reference frames, with a non-reference one between.
        (s.poc_type, s.offset_for_ref_frame, s.offset_for_non_ref_pic) = (1, vec![4, 2], -2);
        let mut now = State::default();
        let got: Vec<i32> = [(0, true), (1, true), (2, false), (2, true)].iter().map(|(n, r)| order_counts(&mut now, &s, &slice(0, *n), false, *r)[0]).collect();
        assert_eq!(got, [0, 4, 2, 6]);
    }

    #[test]
    fn scaling_lists_fall_back() {
        // An all-absent matrix: the fallback's lists.
        let mut r = Reader { bytes: vec![0; 4], at: 0 };
        assert_eq!(scaling_lists(&mut r, 2, &DEFAULT).unwrap(), DEFAULT);
        let mut r = Reader { bytes: vec![0; 4], at: 0 };
        assert_eq!(scaling_lists(&mut r, 2, &FLAT).unwrap(), FLAT);
        // The first list coded as "every value 8": delta 0, then next 0 (delta -8) keeps it.
        let mut list = [0u8; 16];
        let mut r = Reader { bytes: vec![0b1000_0100, 0b0100_0000], at: 0 }; // se 0, se -8
        assert!(scaling_list(&mut r, &mut list).unwrap());
        assert_eq!(list, [8; 16]);
    }
}
