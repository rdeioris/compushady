//! The host's side of H.265 decoding, as `h264_decode` for H.264: parameter sets, slice segment
//! headers, picture order counts and reference picture sets (ITU-T H.265 7.3, 8.3.1 and 8.3.2).
//!
//! 8-bit and 10-bit 4:2:0 streams of one layer: what decoders of the Main and Main 10 profiles
//! take. Pictures come out
//! as they are decoded, so the decoded picture buffer here holds references only.
use std::collections::BTreeMap;

use crate::h264_decode::{Reader, nal_units};
use crate::{Error, Result, VideoInfo};

/// A picture refers to at most 15 others (a buffer of 16 with the current one).
pub(crate) const MAX_REFERENCES: usize = 15;

fn bad(what: &str) -> Error {
    Error::Value(format!("H.265 stream: {what}"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("H.265 streams with {what}"))
}

/// nal_unit_type, nuh_layer_id and TemporalId.
fn header(nal: &[u8]) -> Option<(u8, u8, u8)> {
    let (a, b) = (*nal.first()?, *nal.get(1)?);
    Some((a >> 1 & 63, (a & 1) << 5 | b >> 3, (b & 7).saturating_sub(1)))
}

fn is_slice(kind: u8) -> bool {
    matches!(kind, 0..=9 | 16..=21)
}

/// first_slice_segment_in_pic_flag
fn is_first(nal: &[u8]) -> bool {
    nal.get(2).is_some_and(|b| b & 0x80 != 0)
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
        let Some((kind, layer, _)) = header(nal) else { continue };
        let slice = is_slice(kind) && layer == 0;
        if has_picture && layer == 0 && ((slice && is_first(nal)) || matches!(kind, 32..=35 | 39 | 41..=44 | 48..=55)) {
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

/// Scaling lists in the order they are coded (up-right diagonal), references resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalingLists {
    pub l4x4: [[u8; 16]; 6],
    pub l8x8: [[u8; 64]; 6],
    pub l16x16: [[u8; 64]; 6],
    pub l32x32: [[u8; 64]; 2],
    pub dc16: [u8; 6],
    pub dc32: [u8; 2],
}

// Table 7-6.
#[rustfmt::skip]
const INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18,
    17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24, 22, 22, 24,
    24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31,
    29, 36, 41, 44, 41, 36, 47, 54, 54, 47, 65, 70, 65, 88, 88, 115,
];
#[rustfmt::skip]
const INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18,
    18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24, 24, 24, 24,
    24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28,
    28, 33, 33, 33, 33, 33, 41, 41, 41, 41, 54, 54, 54, 71, 71, 91,
];

impl Default for ScalingLists {
    fn default() -> Self {
        let l = [INTRA, INTRA, INTRA, INTER, INTER, INTER];
        Self { l4x4: [[16; 16]; 6], l8x8: l, l16x16: l, l32x32: [INTRA, INTER], dc16: [16; 6], dc32: [16; 2] }
    }
}

impl ScalingLists {
    /// List `i` of size `4 << size`, and its DC coefficient.
    fn get(&self, size: usize, i: usize) -> ([u8; 64], u8) {
        match size {
            0 => {
                let mut l = [16; 64];
                l[..16].copy_from_slice(&self.l4x4[i]);
                (l, 16)
            }
            1 => (self.l8x8[i], 16),
            2 => (self.l16x16[i], self.dc16[i]),
            _ => (self.l32x32[i], self.dc32[i]),
        }
    }

    /// scaling_list_data()
    fn parse(r: &mut Reader) -> Result<Self> {
        let defaults = Self::default();
        let mut out = Self::default();
        for size in 0..4 {
            // The 32x32 lists are of matrixId 0 and 3: one for intra and one for inter luma.
            for i in 0..if size == 3 { 2 } else { 6 } {
                let (list, dc) = if !r.bit()? {
                    // Copied: the default list, or one before this (in steps of 3 for 32x32).
                    let delta = r.ue()? as usize;
                    let delta = if size == 3 { delta.div_ceil(3) } else { delta };
                    if delta > i {
                        return Err(bad("a scaling list copied from one that is not there"));
                    }
                    if delta == 0 { defaults.get(size, i) } else { out.get(size, i - delta) }
                } else {
                    let (mut list, mut next) = ([16u8; 64], 8i32);
                    if size > 1 {
                        next = r.se_in(-7, 247, "a scaling list")? + 8;
                    }
                    let dc = if size > 1 { next as u8 } else { 16 };
                    for v in &mut list[..if size == 0 { 16 } else { 64 }] {
                        next = (next + r.se_in(-128, 127, "a scaling list")? + 256) % 256;
                        *v = next as u8;
                    }
                    (list, dc)
                };
                match size {
                    0 => out.l4x4[i].copy_from_slice(&list[..16]),
                    1 => out.l8x8[i] = list,
                    2 => (out.l16x16[i], out.dc16[i]) = (list, dc),
                    _ => (out.l32x32[i], out.dc32[i]) = (list, dc),
                }
            }
        }
        Ok(out)
    }
}

/// A short-term reference picture set, its prediction from another one resolved: the distance in
/// order counts of each picture, nearest first, and whether the current picture uses it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ShortTermSet {
    pub before: Vec<(i32, bool)>,
    pub after: Vec<(i32, bool)>,
}

impl ShortTermSet {
    pub fn len(&self) -> usize {
        self.before.len() + self.after.len()
    }

    /// st_ref_pic_set(): the one after `sets`, of the SPS or (`own`) of a slice. Also NumDeltaPocs
    /// of the set it is predicted from.
    fn parse(r: &mut Reader, own: bool, sets: &[ShortTermSet]) -> Result<(Self, u8)> {
        let mut out = Self::default();
        let mut from_len = 0;
        if !sets.is_empty() && r.bit()? {
            let back = if own { r.ue_to(sets.len() as u32 - 1, "a reference set")? as usize + 1 } else { 1 };
            let negative = r.bit()?;
            let delta = r.ue_to(0x7fff, "a reference set distance")? as i32 + 1;
            let delta = if negative { -delta } else { delta };
            let from = &sets[sets.len() - back];
            from_len = from.len() as u8;
            // The other set's pictures as it numbers them, then the other picture itself.
            for d in from.before.iter().chain(&from.after).map(|p| p.0).chain([0]) {
                let used = r.bit()?;
                if used || r.bit()? {
                    let at = d + delta;
                    match at {
                        0 => {}
                        ..0 => out.before.push((at, used)),
                        _ => out.after.push((at, used)),
                    }
                }
            }
            out.before.sort_by_key(|p| -p.0);
            out.after.sort_by_key(|p| p.0);
        } else {
            let counts = [r.ue_to(16, "a reference set")?, r.ue_to(16, "a reference set")?];
            for (list, n, sign) in [(&mut out.before, counts[0], -1), (&mut out.after, counts[1], 1)] {
                let mut at = 0;
                for _ in 0..n {
                    at += sign * (r.ue_to(0x7fff, "a reference set distance")? as i32 + 1);
                    list.push((at, r.bit()?));
                }
            }
        }
        if out.len() > 16 {
            return Err(bad("too many references in a set"));
        }
        Ok((out, from_len))
    }
}

/// Pulse code modulated blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pcm {
    pub luma_bits: u32,
    pub chroma_bits: u32,
    pub log2_min: u32,
    pub log2_diff: u32,
    pub loop_filter_disabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sps {
    /// The NAL unit itself, for decoders that read it.
    pub nal: Vec<u8>,
    pub id: u32,
    pub vps: u32,
    pub max_sub_layers: u32,
    pub temporal_id_nesting: bool,
    pub high_tier: bool,
    /// general_progressive_source, interlaced_source, non_packed and frame_only, 8 to 1.
    pub source_flags: u32,
    pub level_idc: u8,
    /// Of the coded pictures, in luma samples.
    pub width: u32,
    pub height: u32,
    /// Left, right, top and bottom, in luma samples.
    pub crop: [u32; 4],
    pub log2_max_poc_lsb: u32,
    /// max_dec_pic_buffering_minus1, max_num_reorder_pics and max_latency_increase_plus1 of each
    /// sub-layer.
    pub buffering: [[u32; 3]; 7],
    pub log2_min_cb: u32,
    pub log2_diff_cb: u32,
    pub log2_min_tb: u32,
    pub log2_diff_tb: u32,
    pub transform_depth_inter: u32,
    pub transform_depth_intra: u32,
    /// `None`: flat.
    pub scaling: Option<ScalingLists>,
    pub amp: bool,
    pub sao: bool,
    pub pcm: Option<Pcm>,
    pub short_term_sets: Vec<ShortTermSet>,
    pub long_term_present: bool,
    /// Low bits of the order count, and whether the current picture uses it.
    pub long_term: Vec<(u32, bool)>,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    /// Luma of 0 to 255 and not 16 to 235.
    pub full_range: bool,
    /// Of a sample, luma and chroma: 8 or 10.
    pub bits: u32,
}

impl Sps {
    pub fn coded_size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// `buffering` of the highest sub-layer: the whole stream.
    pub fn highest(&self) -> [u32; 3] {
        self.buffering[self.max_sub_layers as usize - 1]
    }

    pub fn info(&self) -> VideoInfo {
        let [references, reorder, _] = self.highest();
        VideoInfo {
            width: self.width - self.crop[0] - self.crop[1],
            height: self.height - self.crop[2] - self.crop[3],
            max_references: references.max(1),
            max_reorder: reorder,
            full_range: self.full_range,
            bits: self.bits,
        }
    }

    fn parse(nal: &[u8]) -> Result<Self> {
        let r = &mut Reader::new(nal, 2);
        let vps = r.u(4)?;
        let max_sub_layers = r.u(3)? + 1;
        if max_sub_layers > 7 {
            return Err(bad("eight sub-layers"));
        }
        let temporal_id_nesting = r.bit()?;
        // profile_tier_level()
        r.u(2)?;
        let high_tier = r.bit()?;
        let profile = r.u(5)?;
        let compatible = r.u(32)?;
        // Main, Main 10 and Main Still Picture.
        if !(1..=3).contains(&profile) && !(1..=3).any(|p| compatible >> (31 - p) & 1 != 0) {
            return Err(unsupported("a profile other than Main"));
        }
        let source_flags = r.u(4)?;
        r.skip(44)?;
        let level_idc = r.u(8)? as u8;
        let mut present = Vec::new();
        for _ in 1..max_sub_layers {
            present.push((r.bit()?, r.bit()?));
        }
        if max_sub_layers > 1 {
            r.skip(2 * (9 - max_sub_layers as usize))?;
        }
        for (profile, level) in present {
            r.skip(if profile { 88 } else { 0 } + if level { 8 } else { 0 })?;
        }
        let id = r.ue_to(15, "an SPS id")?;
        if r.ue_to(3, "a chroma format")? != 1 {
            return Err(unsupported("chroma other than 4:2:0"));
        }
        let (width, height) = (r.ue_to(16384, "a width")?, r.ue_to(16384, "a height")?);
        let mut crop = [0; 4];
        if r.bit()? {
            for c in &mut crop {
                *c = r.ue_to(16384, "a crop")? * 2;
            }
        }
        if crop[0] + crop[1] >= width || crop[2] + crop[3] >= height {
            return Err(bad("nothing left by its crop"));
        }
        let bits = match (r.ue()?, r.ue()?) {
            (0, 0) => 8,
            (2, 2) => 10,
            _ => return Err(unsupported("samples of other than 8 or 10 bits")),
        };
        let log2_max_poc_lsb = r.ue_to(12, "log2_max_pic_order_cnt_lsb_minus4")? + 4;
        let mut buffering = [[0; 3]; 7];
        let last = max_sub_layers as usize - 1;
        let first = if r.bit()? { 0 } else { last };
        for b in &mut buffering[first..=last] {
            *b = [r.ue_to(15, "a picture buffer size")?, r.ue_to(15, "a picture reordering")?, r.ue()?];
        }
        let given = buffering[first];
        buffering[..first].fill(given);
        let log2_min_cb = r.ue_to(3, "a coding block size")? + 3;
        let log2_diff_cb = r.ue_to(3, "a coding block size")?;
        let log2_min_tb = r.ue_to(3, "a transform block size")? + 2;
        let log2_diff_tb = r.ue_to(3, "a transform block size")?;
        if log2_min_cb + log2_diff_cb > 6 || width % (1 << log2_min_cb) != 0 || height % (1 << log2_min_cb) != 0 {
            return Err(bad("a size that is not of whole coding blocks"));
        }
        let (transform_depth_inter, transform_depth_intra) = (r.ue_to(4, "a transform depth")?, r.ue_to(4, "a transform depth")?);
        let mut scaling = None;
        if r.bit()? {
            scaling = Some(if r.bit()? { ScalingLists::parse(r)? } else { ScalingLists::default() });
        }
        let (amp, sao) = (r.bit()?, r.bit()?);
        let mut pcm = None;
        if r.bit()? {
            pcm = Some(Pcm {
                luma_bits: r.u(4)? + 1,
                chroma_bits: r.u(4)? + 1,
                log2_min: r.ue_to(2, "a PCM block size")? + 3,
                log2_diff: r.ue_to(2, "a PCM block size")?,
                loop_filter_disabled: r.bit()?,
            });
        }
        let mut short_term_sets = Vec::new();
        for _ in 0..r.ue_to(64, "a number of reference sets")? {
            let set = ShortTermSet::parse(r, false, &short_term_sets)?.0;
            short_term_sets.push(set);
        }
        let long_term_present = r.bit()?;
        let mut long_term = Vec::new();
        if long_term_present {
            for _ in 0..r.ue_to(32, "a number of long-term references")? {
                long_term.push((r.u(log2_max_poc_lsb)?, r.bit()?));
            }
        }
        let (temporal_mvp, strong_intra_smoothing) = (r.bit()?, r.bit()?);
        // A broken VUI does not keep its stream from decoding.
        let full_range = r.bit()? && full_range(r).unwrap_or(false);
        Ok(Sps {
            nal: nal.to_vec(),
            id,
            vps,
            max_sub_layers,
            temporal_id_nesting,
            high_tier,
            source_flags,
            level_idc,
            width,
            height,
            crop,
            log2_max_poc_lsb,
            buffering,
            log2_min_cb,
            log2_diff_cb,
            log2_min_tb,
            log2_diff_tb,
            transform_depth_inter,
            transform_depth_intra,
            scaling,
            amp,
            sao,
            pcm,
            short_term_sets,
            long_term_present,
            long_term,
            temporal_mvp,
            strong_intra_smoothing,
            full_range,
            bits,
        })
    }
}

/// video_full_range_flag of vui_parameters().
fn full_range(r: &mut Reader) -> Result<bool> {
    if r.bit()? && r.u(8)? == 255 {
        r.u(32)?; // sar_width, sar_height
    }
    if r.bit()? {
        r.bit()?; // overscan_appropriate_flag
    }
    if !r.bit()? {
        return Ok(false);
    }
    r.u(3)?; // video_format
    r.bit()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tiles {
    pub uniform: bool,
    pub columns: u32,
    pub rows: u32,
    /// The sizes in coding tree blocks, less 1, of every column and row but the last; empty
    /// where uniform.
    pub widths_minus1: Vec<u16>,
    pub heights_minus1: Vec<u16>,
    pub loop_filter_across: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pps {
    /// The NAL unit itself, for decoders that read it.
    pub nal: Vec<u8>,
    pub id: u32,
    pub sps: u32,
    pub dependent_slice_segments: bool,
    pub output_flag_present: bool,
    pub extra_slice_header_bits: u32,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    /// num_ref_idx_l0/l1_default_active_minus1
    pub default_refs: [u32; 2],
    /// init_qp_minus26
    pub init_qp: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip: bool,
    /// diff_cu_qp_delta_depth, with cu_qp_delta_enabled_flag.
    pub cu_qp_delta_depth: Option<u32>,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass: bool,
    pub entropy_coding_sync: bool,
    pub tiles: Option<Tiles>,
    pub loop_filter_across_slices: bool,
    pub deblocking_control: bool,
    pub deblocking_override: bool,
    pub deblocking_disabled: bool,
    pub beta_offset_div2: i32,
    pub tc_offset_div2: i32,
    /// `None`: the SPS's.
    pub scaling: Option<ScalingLists>,
    pub lists_modification: bool,
    /// log2_parallel_merge_level_minus2
    pub parallel_merge: u32,
    pub slice_header_extension: bool,
}

impl Pps {
    fn parse(nal: &[u8]) -> Result<Self> {
        let r = &mut Reader::new(nal, 2);
        let mut p = Pps {
            nal: nal.to_vec(),
            id: r.ue_to(63, "a PPS id")?,
            sps: r.ue_to(15, "an SPS id")?,
            dependent_slice_segments: r.bit()?,
            output_flag_present: r.bit()?,
            extra_slice_header_bits: r.u(3)?,
            sign_data_hiding: r.bit()?,
            cabac_init_present: r.bit()?,
            default_refs: [r.ue_to(14, "a reference count")?, r.ue_to(14, "a reference count")?],
            init_qp: r.se()?,
            constrained_intra_pred: r.bit()?,
            transform_skip: r.bit()?,
            cu_qp_delta_depth: if r.bit()? { Some(r.ue_to(3, "a QP delta depth")?) } else { None },
            cb_qp_offset: r.se()?,
            cr_qp_offset: r.se()?,
            slice_chroma_qp_offsets: r.bit()?,
            weighted_pred: r.bit()?,
            weighted_bipred: r.bit()?,
            transquant_bypass: r.bit()?,
            entropy_coding_sync: false,
            tiles: None,
            loop_filter_across_slices: false,
            deblocking_control: false,
            deblocking_override: false,
            deblocking_disabled: false,
            beta_offset_div2: 0,
            tc_offset_div2: 0,
            scaling: None,
            lists_modification: false,
            parallel_merge: 0,
            slice_header_extension: false,
        };
        let tiles = r.bit()?;
        p.entropy_coding_sync = r.bit()?;
        if tiles {
            let (columns, rows) = (r.ue_to(19, "a number of tile columns")? + 1, r.ue_to(21, "a number of tile rows")? + 1);
            let mut t = Tiles { uniform: r.bit()?, columns, rows, widths_minus1: Vec::new(), heights_minus1: Vec::new(), loop_filter_across: true };
            if !t.uniform {
                for _ in 1..columns {
                    t.widths_minus1.push(r.ue_to(2047, "a tile width")? as u16);
                }
                for _ in 1..rows {
                    t.heights_minus1.push(r.ue_to(2047, "a tile height")? as u16);
                }
            }
            t.loop_filter_across = r.bit()?;
            p.tiles = Some(t);
        }
        p.loop_filter_across_slices = r.bit()?;
        p.deblocking_control = r.bit()?;
        if p.deblocking_control {
            p.deblocking_override = r.bit()?;
            p.deblocking_disabled = r.bit()?;
            if !p.deblocking_disabled {
                (p.beta_offset_div2, p.tc_offset_div2) = (r.se()?, r.se()?);
            }
        }
        if r.bit()? {
            p.scaling = Some(ScalingLists::parse(r)?);
        }
        p.lists_modification = r.bit()?;
        p.parallel_merge = r.ue_to(4, "a merge level")?;
        p.slice_header_extension = r.bit()?;
        // Range, multilayer, 3D and screen content extensions.
        if r.bit()? && r.u(4)? != 0 {
            return Err(unsupported("extensions of the Main profile"));
        }
        Ok(p)
    }
}

/// What the first slice segment's header says; every one of the picture says the same.
#[derive(Debug, Clone)]
struct Slice {
    pps: u32,
    poc_lsb: u32,
    set: ShortTermSet,
    /// short_term_ref_pic_set_sps_flag
    set_in_sps: bool,
    /// Bits of the slice's own set, and NumDeltaPocs of the one it is predicted from.
    set_bits: u32,
    set_reference_len: u8,
    long_term: Vec<LongTerm>,
}

#[derive(Debug, Clone, Copy)]
struct LongTerm {
    /// The low bits of its order count.
    lsb: u32,
    used: bool,
    /// DeltaPocMsbCycleLt: how far its high bits are from the current picture's.
    msb_cycle: Option<u32>,
}

/// Ceil(Log2(n))
fn bits_for(n: u32) -> u32 {
    n.saturating_sub(1).checked_ilog2().map_or(0, |b| b + 1)
}

impl Slice {
    fn parse(nal: &[u8], kind: u8, spss: &BTreeMap<u32, Sps>, ppss: &BTreeMap<u32, Pps>) -> Result<Self> {
        // Only the header's start is read: no need to unescape a whole slice.
        let r = &mut Reader::new(&nal[..nal.len().min(1024)], 2);
        r.bit()?; // first_slice_segment_in_pic_flag
        if (16..=23).contains(&kind) {
            r.bit()?; // no_output_of_prior_pics_flag
        }
        let missing = || bad("a picture before its parameter sets (start at a key frame)");
        let pps_id = r.ue_to(63, "a PPS id")?;
        let pps = ppss.get(&pps_id).ok_or_else(missing)?;
        let sps = spss.get(&pps.sps).ok_or_else(missing)?;
        r.u(pps.extra_slice_header_bits)?;
        r.ue_to(2, "a slice type")?;
        if pps.output_flag_present && !r.bit()? {
            return Err(unsupported("pictures that are not shown"));
        }
        let mut s = Slice { pps: pps_id, poc_lsb: 0, set: ShortTermSet::default(), set_in_sps: false, set_bits: 0, set_reference_len: 0, long_term: Vec::new() };
        if matches!(kind, 19 | 20) {
            return Ok(s);
        }
        s.poc_lsb = r.u(sps.log2_max_poc_lsb)?;
        s.set_in_sps = r.bit()?;
        if s.set_in_sps {
            let i = r.u(bits_for(sps.short_term_sets.len() as u32))? as usize;
            s.set = sps.short_term_sets.get(i).cloned().ok_or_else(|| bad("a reference set that is not there"))?;
        } else {
            let from = r.at();
            (s.set, s.set_reference_len) = ShortTermSet::parse(r, true, &sps.short_term_sets)?;
            s.set_bits = (r.at() - from) as u32;
        }
        if sps.long_term_present {
            let listed = sps.long_term.len() as u32;
            let from_sps = if listed > 0 { r.ue_to(32, "a number of long-term references")? } else { 0 };
            let n = from_sps + r.ue_to(32, "a number of long-term references")?;
            let mut cycle = 0u32;
            for i in 0..n {
                let (lsb, used) = if i < from_sps {
                    let at = r.u(bits_for(listed))? as usize;
                    *sps.long_term.get(at).ok_or_else(|| bad("a long-term reference that is not there"))?
                } else {
                    (r.u(sps.log2_max_poc_lsb)?, r.bit()?)
                };
                let whole = r.bit()?;
                let this = if whole { r.ue()? } else { 0 };
                // Coded as the difference to the one before, in each of the two groups.
                cycle = if i == 0 || i == from_sps { this } else { cycle.wrapping_add(this) };
                s.long_term.push(LongTerm { lsb, used, msb_cycle: whole.then_some(cycle) });
            }
        }
        Ok(s)
    }
}

/// A reference picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reference {
    pub slot: usize,
    /// Its picture order count.
    pub poc: i32,
    pub long_term: bool,
}

/// A picture for the hardware to decode.
#[derive(Debug)]
pub struct Picture {
    pub sps: Sps,
    pub pps: Pps,
    /// Its slice segments, each a NAL unit after a three-byte start code, and where they start.
    pub data: Vec<u8>,
    pub slices: Vec<u32>,
    /// An intra picture decoding can start at, and whether it is an IDR one.
    pub irap: bool,
    pub idr: bool,
    pub poc: i32,
    /// Where to decode it: no reference is there.
    pub slot: usize,
    /// Everything kept for it or for the pictures after it, all decoded.
    pub references: Vec<Reference>,
    /// The slots of those it may use: shown before it, after it, and long-term ones.
    pub before: Vec<usize>,
    pub after: Vec<usize>,
    pub long_term: Vec<usize>,
    /// Its short-term set is one of the SPS's; else the bits it takes in the slice header and
    /// the length of the set it is predicted from.
    pub set_in_sps: bool,
    pub set_bits: u32,
    pub set_reference_len: u8,
    /// Grows from a picture to the next one shown, over the whole stream.
    pub order: i64,
    /// The decoder's state once the picture is decoded.
    next: State,
}

/// What a picture leaves to the next ones.
#[derive(Debug, Clone, Default)]
struct State {
    references: Vec<Reference>,
    /// `false` before the first picture and after the end of a sequence.
    started: bool,
    /// Pictures that started a sequence so far.
    epoch: i64,
    /// The order count the next ones are counted from.
    prev_poc: i32,
    /// The last key frame started its sequence: what leads it can refer to pictures before it,
    /// which are not there.
    cut: bool,
}

/// A stream's decoding state.
#[derive(Debug, Default)]
pub struct Stream {
    /// The NAL units.
    vpss: BTreeMap<u32, Vec<u8>>,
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

    /// The NAL unit of a VPS.
    pub fn vps(&self, id: u32) -> Option<&[u8]> {
        self.vpss.get(&id).map(|v| &v[..])
    }

    /// Read the parameter sets of an access unit and describe its picture. The stream moves on
    /// only with [`Stream::decoded`].
    pub fn picture(&mut self, access_unit: &[u8]) -> Result<Picture> {
        let mut slices: Vec<&[u8]> = Vec::new();
        let mut first: Option<(u8, u8, Slice)> = None;
        let mut ended = false;
        for nal in nal_units(access_unit) {
            let Some((kind, 0, temporal)) = header(nal) else { continue };
            match kind {
                32 if nal.len() > 2 => {
                    let id = (nal[2] >> 4) as u32;
                    if self.vps(id) != Some(nal) {
                        self.vpss.insert(id, nal.to_vec());
                        self.version += 1;
                    }
                }
                33 => {
                    let sps = Sps::parse(nal)?;
                    if self.spss.get(&sps.id) != Some(&sps) {
                        self.spss.insert(sps.id, sps);
                        self.version += 1;
                    }
                }
                34 => {
                    let pps = Pps::parse(nal)?;
                    if self.ppss.get(&pps.id) != Some(&pps) {
                        self.ppss.insert(pps.id, pps);
                        self.version += 1;
                    }
                }
                36 | 37 => ended = true,
                k if is_slice(k) => {
                    if is_first(nal) {
                        if first.is_some() {
                            return Err(bad("several pictures in one access unit"));
                        }
                        first = Some((k, temporal, Slice::parse(nal, k, &self.spss, &self.ppss)?));
                    } else if first.as_ref().is_none_or(|f| f.0 != k) {
                        return Err(bad("a picture without its first slice"));
                    }
                    slices.push(nal);
                }
                _ => {}
            }
        }
        let Some((kind, temporal, slice)) = first else { return Err(bad("no picture in this access unit")) };
        let pps = self.ppss[&slice.pps].clone();
        let sps = self.spss[&pps.sps].clone();
        let (irap, idr, rasl) = (kind >= 16, matches!(kind, 19 | 20), matches!(kind, 8 | 9));
        let mut now = self.state.clone();
        // NoRaslOutputFlag: IDR and BLA pictures, and the first one.
        let starts = irap && (kind <= 20 || !now.started);
        if starts {
            now = State { epoch: now.epoch + 1, cut: true, ..Default::default() };
        } else if irap {
            now.cut = false;
        } else if !now.started {
            return Err(bad("it must start at a key frame"));
        } else if rasl && now.cut {
            return Err(bad("this picture leads the key frame decoding started at, and refers to what was before it (skip it)"));
        }

        // 8.3.1
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let lsb = slice.poc_lsb as i32;
        let poc = if starts {
            lsb
        } else {
            let prev_lsb = now.prev_poc & (max_lsb - 1);
            let prev_msb = now.prev_poc.wrapping_sub(prev_lsb);
            let msb = if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb.wrapping_add(max_lsb)
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb.wrapping_sub(max_lsb)
            } else {
                prev_msb
            };
            msb.wrapping_add(lsb)
        };
        // Not from leading pictures, nor from those no other of their sub-layer refers to.
        if temporal == 0 && !matches!(kind, 6..=9) && !(kind < 16 && kind % 2 == 0) {
            now.prev_poc = poc;
        }

        let sets = reference_sets(&now.references, &slice, poc, max_lsb)?;
        if sets.kept.len() > sps.info().max_references as usize {
            return Err(bad("more references than its headers say"));
        }
        let slot = (0..=MAX_REFERENCES).find(|s| sets.kept.iter().all(|r| r.slot != *s)).ok_or_else(|| bad("more than 15 references"))?;
        now.references = sets.kept.clone();
        now.references.push(Reference { slot, poc, long_term: false });
        now.started = !ended;
        let order = (now.epoch << 32) + poc as i64;

        let mut data = Vec::with_capacity(slices.iter().map(|n| n.len() + 3).sum());
        let mut offsets = Vec::with_capacity(slices.len());
        for nal in &slices {
            offsets.push(data.len() as u32);
            data.extend_from_slice(&[0, 0, 1]);
            data.extend_from_slice(nal);
        }
        Ok(Picture {
            sps,
            pps,
            data,
            slices: offsets,
            irap,
            idr,
            poc,
            slot,
            references: sets.kept,
            before: sets.before,
            after: sets.after,
            long_term: sets.long_term,
            set_in_sps: slice.set_in_sps,
            set_bits: slice.set_bits,
            set_reference_len: slice.set_reference_len,
            order,
            next: now,
        })
    }

    /// `picture` was decoded: the next one follows it.
    pub fn decoded(&mut self, picture: Picture) {
        self.state = picture.next;
    }
}

#[derive(Debug, Default)]
struct Sets {
    /// The references that stay: a picture in no set is not one any more.
    kept: Vec<Reference>,
    before: Vec<usize>,
    after: Vec<usize>,
    long_term: Vec<usize>,
}

/// The reference picture set of a picture (8.3.2).
fn reference_sets(references: &[Reference], slice: &Slice, poc: i32, max_lsb: i32) -> Result<Sets> {
    let lost = || bad("a reference of this picture is lost (go on from a key frame)");
    let mut out = Sets::default();
    for l in &slice.long_term {
        let found = references.iter().find(|r| match l.msb_cycle {
            Some(cycle) => {
                let high = (poc & !(max_lsb - 1)).wrapping_sub((cycle as i32).wrapping_mul(max_lsb));
                r.poc == high.wrapping_add(l.lsb as i32)
            }
            None => r.poc & (max_lsb - 1) == l.lsb as i32,
        });
        match found {
            Some(r) => {
                if l.used {
                    out.long_term.push(r.slot);
                }
                if out.kept.iter().all(|k| k.slot != r.slot) {
                    out.kept.push(Reference { long_term: true, ..*r });
                }
            }
            None if l.used => return Err(lost()),
            None => {}
        }
    }
    for (set, slots) in [(&slice.set.before, &mut out.before), (&slice.set.after, &mut out.after)] {
        for (distance, used) in set {
            let at = poc.wrapping_add(*distance);
            let found = references.iter().find(|r| !r.long_term && r.poc == at && out.kept.iter().all(|k| k.slot != r.slot));
            match found {
                Some(r) => {
                    if *used {
                        slots.push(r.slot);
                    }
                    out.kept.push(*r);
                }
                None if *used => return Err(lost()),
                None => {}
            }
        }
    }
    if out.before.len().max(out.after.len()).max(out.long_term.len()) > 8 {
        return Err(bad("a picture that uses more than 8 references of a kind"));
    }
    Ok(out)
}

/// What the first SPS of `data` says.
pub(crate) fn stream_info(data: &[u8]) -> Result<VideoInfo> {
    let sps = nal_units(data).into_iter().find(|n| header(n).is_some_and(|h| h.0 == 33 && h.1 == 0)).ok_or_else(|| bad("no SPS"))?;
    Ok(Sps::parse(sps)?.info())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reader(bits: &str) -> Reader {
        let mut bytes = vec![0u8; 2]; // the NAL unit's header
        let bits: Vec<u8> = bits.bytes().filter(|b| *b != b' ').map(|b| b - b'0').collect();
        bytes.extend(bits.chunks(8).map(|c| c.iter().chain(&[1; 8]).take(8).fold(0u8, |a, b| a << 1 | b)));
        bytes.push(0xff);
        Reader::new(&bytes, 2)
    }

    #[test]
    fn reference_sets_are_predicted() {
        // 2 before (-1 used, -3 not) and 1 after (+2 used).
        let (a, _) = ShortTermSet::parse(&mut reader("011 010 1 1 010 0 010 1"), false, &[]).unwrap();
        assert_eq!(a, ShortTermSet { before: vec![(-1, true), (-3, false)], after: vec![(2, true)] });
        // A slice's, from it (one back, -1 away): -1 used, -3 dropped, +2 used, the picture
        // itself used.
        let mut r = reader("1 1 1 1 1 00 1 1");
        let (b, n) = ShortTermSet::parse(&mut r, true, &[a.clone()]).unwrap();
        assert_eq!((n, r.at()), (3, 9));
        assert_eq!(b, ShortTermSet { before: vec![(-1, true), (-2, true)], after: vec![(1, true)] });
        // The same in an SPS, which does not code how far back.
        assert_eq!(ShortTermSet::parse(&mut reader("1 1 1 1 00 1 1"), false, &[a]).unwrap().0, b);
    }

    #[test]
    fn sets_keep_and_drop_references() {
        let r = |slot, poc, long_term| Reference { slot, poc, long_term };
        let refs = [r(0, 16, false), r(1, 24, false), r(2, 20, false), r(3, 2, true), r(4, 18, false)];
        let mut slice = Slice {
            pps: 0,
            poc_lsb: 6,
            set: ShortTermSet { before: vec![(-2, true), (-6, false)], after: vec![(2, true)] },
            set_in_sps: false,
            set_bits: 0,
            set_reference_len: 0,
            long_term: vec![LongTerm { lsb: 2, used: true, msb_cycle: Some(1) }],
        };
        let s = reference_sets(&refs, &slice, 22, 16).unwrap();
        assert_eq!((s.before, s.after, s.long_term), (vec![2], vec![1], vec![3]));
        assert_eq!(s.kept.iter().map(|k| k.poc).collect::<Vec<_>>(), [2, 20, 16, 24]);
        // One it does not use may be missing, one it uses may not.
        slice.set.before[1].0 = -7;
        assert_eq!(reference_sets(&refs, &slice, 22, 16).unwrap().kept.len(), 3);
        slice.set.before[0].0 = -3;
        assert!(matches!(reference_sets(&refs, &slice, 22, 16), Err(Error::Value(_))));
    }

    #[test]
    fn index_bits() {
        assert_eq!([0, 1, 2, 3, 4, 5, 64].map(bits_for), [0, 0, 1, 2, 2, 3, 6]);
    }

    #[test]
    fn cut_headers_are_errors_and_not_panics() {
        let stream = include_bytes!("../tests/fixtures/video/b_pyramid.h265");
        for nal in nal_units(&stream[..400]) {
            for n in 2..nal.len() {
                let _ = (Sps::parse(&nal[..n]), Pps::parse(&nal[..n]));
            }
        }
    }
}
