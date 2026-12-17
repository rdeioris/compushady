//! The host's side of AV1 decoding, as `h264_decode` for H.264: the sequence header, the frame
//! headers and the state of the eight reference frames (AV1 Bitstream & Decoding Process
//! Specification 5.5, 5.9, 5.11.1, 7.8, 7.11.3.6 and 7.20).
//!
//! 8-bit 4:2:0 streams of one layer: what decoders of profile 0 take. An access unit is a
//! temporal unit: it shows one picture and can decode several, the hidden ones being references
//! for later. Film grain is not added to the pictures: it is no part of decoding them.
use crate::{Error, Result, VideoInfo};

/// The frames a stream keeps.
pub(crate) const MAX_REFERENCES: usize = 8;
/// primary_ref_frame of a frame that starts from the defaults.
pub(crate) const NO_PRIMARY: u8 = 7;

pub(crate) const KEY_FRAME: u8 = 0;
pub(crate) const INTER_FRAME: u8 = 1;
const INTRA_ONLY_FRAME: u8 = 2;
const SWITCH_FRAME: u8 = 3;

fn bad(what: &str) -> Error {
    Error::Value(format!("AV1 stream: {what}"))
}

fn unsupported(what: &str) -> Error {
    Error::Unsupported(format!("AV1 streams with {what}"))
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn bit(&mut self) -> Result<bool> {
        let byte = *self.bytes.get(self.at / 8).ok_or_else(|| bad("it ends inside a header"))?;
        let bit = byte >> (7 - self.at % 8) & 1;
        self.at += 1;
        Ok(bit != 0)
    }

    fn f(&mut self, n: u32) -> Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = v << 1 | self.bit()? as u32;
        }
        Ok(v)
    }

    fn byte(&mut self) -> Result<u8> {
        Ok(self.f(8)? as u8)
    }

    /// Signed, of `n` bits.
    fn su(&mut self, n: u32) -> Result<i32> {
        let v = self.f(n)? as i32;
        Ok(if v & 1 << (n - 1) != 0 { v - (1 << n) } else { v })
    }

    /// One of `n` values, the first ones with a bit less.
    fn ns(&mut self, n: u32) -> Result<u32> {
        let w = n.checked_ilog2().map_or(0, |b| b + 1);
        if w == 0 {
            return Ok(0);
        }
        let m = (1u32 << w) - n;
        let v = self.f(w - 1)?;
        if v < m { Ok(v) } else { Ok((v << 1) - m + self.f(1)?) }
    }

    fn uvlc(&mut self) -> Result<u32> {
        let mut zeros = 0;
        while !self.bit()? {
            zeros += 1;
            if zeros >= 32 {
                return Ok(u32::MAX);
            }
        }
        Ok(((1u64 << zeros) - 1 + self.f(zeros)? as u64) as u32)
    }

    /// read_delta_q()
    fn delta_q(&mut self) -> Result<i8> {
        Ok(if self.bit()? { self.su(7)? as i8 } else { 0 })
    }

    fn align(&mut self) {
        self.at = self.at.next_multiple_of(8);
    }
}

/// An open bitstream unit.
struct Obu<'a> {
    kind: u8,
    /// temporal_id and spatial_id, where it has them.
    layers: Option<(u8, u8)>,
    /// Where it starts, its header included.
    start: usize,
    payload: &'a [u8],
    /// Where `payload` starts and the unit ends.
    from: usize,
    end: usize,
}

const SEQUENCE_HEADER: u8 = 1;
const TEMPORAL_DELIMITER: u8 = 2;
const FRAME_HEADER: u8 = 3;
const TILE_GROUP: u8 = 4;
const FRAME: u8 = 6;

/// The units of `data`, and whether they end where it does.
fn obus(data: &[u8]) -> (Vec<Obu<'_>>, bool) {
    let mut out = Vec::new();
    let mut at = 0;
    while at < data.len() {
        let start = at;
        let header = data[at];
        at += 1;
        if header & 0x80 != 0 {
            return (out, false);
        }
        let mut layers = None;
        if header & 4 != 0 {
            let Some(b) = data.get(at) else { return (out, false) };
            layers = Some((b >> 5, b >> 3 & 3));
            at += 1;
        }
        let mut size = data.len() - at.min(data.len());
        if header & 2 != 0 {
            // leb128
            let mut v = 0u64;
            let mut i = 0;
            loop {
                let Some(b) = data.get(at) else { return (out, false) };
                at += 1;
                v |= ((b & 0x7f) as u64) << (7 * i);
                i += 1;
                if b & 0x80 == 0 {
                    break;
                }
                if i == 8 {
                    return (out, false);
                }
            }
            if v > (data.len() - at) as u64 {
                return (out, false);
            }
            size = v as usize;
        }
        let end = at + size;
        out.push(Obu { kind: header >> 3 & 15, layers, start, payload: &data[at..end], from: at, end });
        at = end;
    }
    (out, true)
}

/// The temporal units of a stream (its low overhead format, as in .obu files): each starts at a
/// temporal delimiter.
pub(crate) fn access_units(data: &[u8]) -> Vec<&[u8]> {
    let (list, _) = obus(data);
    let mut units = Vec::new();
    let mut start = 0;
    let mut has_frame = false;
    let mut end = 0;
    for o in &list {
        if o.kind == TEMPORAL_DELIMITER {
            if has_frame {
                units.push(&data[start..o.start]);
            }
            (start, has_frame) = (o.start, false);
        }
        has_frame |= matches!(o.kind, FRAME_HEADER | FRAME);
        end = o.end;
    }
    if has_frame {
        units.push(&data[start..end]);
    }
    units
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Sequence {
    pub still_picture: bool,
    pub reduced_still_picture: bool,
    pub level_idx: u8,
    /// Tools the decoder is told of, and their values.
    pub frame_width_bits: u32,
    pub frame_height_bits: u32,
    pub width: u32,
    pub height: u32,
    pub frame_ids: bool,
    /// delta_frame_id_length_minus_2 and additional_frame_id_length_minus_1
    pub delta_frame_id_length: u32,
    pub additional_frame_id_length: u32,
    pub superblocks_128: bool,
    pub filter_intra: bool,
    pub intra_edge_filter: bool,
    pub interintra_compound: bool,
    pub masked_compound: bool,
    pub warped_motion: bool,
    pub dual_filter: bool,
    pub order_hint: bool,
    pub jnt_comp: bool,
    pub ref_frame_mvs: bool,
    /// 0, 1, or 2: each frame says.
    pub force_screen_content_tools: u8,
    pub force_integer_mv: u8,
    /// 0 without `order_hint`.
    pub order_hint_bits: u32,
    pub superres: bool,
    pub cdef: bool,
    pub restoration: bool,
    pub film_grain: bool,
    /// Luma of 0 to 255 and not 16 to 235.
    pub full_range: bool,
    /// Of a sample: 8 or 10.
    pub bits: u32,
    /// color_primaries, transfer_characteristics and matrix_coefficients, 2 where not said.
    pub color: [u8; 3],
    pub color_described: bool,
    pub chroma_sample_position: u8,
    pub separate_uv_delta_q: bool,
    /// The bits of a presentation time in frame headers, where they have one.
    frame_presentation_time_bits: Option<u32>,
    /// The bits of buffer_removal_time; for each operating point, its layers and whether it has
    /// a decoder model.
    buffer_removal_time_bits: u32,
    has_decoder_model: bool,
    operating_points: Vec<(u32, bool)>,
}

impl Sequence {
    pub fn info(&self) -> VideoInfo {
        // Each temporal unit shows one picture, in order.
        VideoInfo { width: self.width, height: self.height, max_references: MAX_REFERENCES as u32, max_reorder: 0, full_range: self.full_range, bits: self.bits }
    }

    fn parse(payload: &[u8]) -> Result<Self> {
        let r = &mut Reader { bytes: payload, at: 0 };
        if r.f(3)? != 0 {
            return Err(unsupported("a profile other than 0"));
        }
        let mut s = Sequence { still_picture: r.bit()?, reduced_still_picture: r.bit()?, ..Default::default() };
        if s.reduced_still_picture {
            s.level_idx = r.f(5)? as u8;
            s.operating_points.push((0, false));
        } else {
            let mut delay_bits = 0;
            if r.bit()? {
                (r.f(32)?, r.f(32)?);
                let equal = r.bit()?;
                if equal {
                    r.uvlc()?;
                }
                s.has_decoder_model = r.bit()?;
                if s.has_decoder_model {
                    delay_bits = r.f(5)? + 1;
                    r.f(32)?;
                    s.buffer_removal_time_bits = r.f(5)? + 1;
                    let bits = r.f(5)? + 1;
                    s.frame_presentation_time_bits = (!equal).then_some(bits);
                }
            }
            let display_delay = r.bit()?;
            for i in 0..=r.f(5)? {
                let layers = r.f(12)?;
                let level = r.f(5)? as u8;
                if level > 7 {
                    r.bit()?; // seq_tier
                }
                if i == 0 {
                    s.level_idx = level;
                }
                let model = s.has_decoder_model && r.bit()?;
                if model {
                    (r.f(delay_bits)?, r.f(delay_bits)?, r.bit()?);
                }
                if display_delay && r.bit()? {
                    r.f(4)?;
                }
                s.operating_points.push((layers, model));
            }
        }
        (s.frame_width_bits, s.frame_height_bits) = (r.f(4)? + 1, r.f(4)? + 1);
        (s.width, s.height) = (r.f(s.frame_width_bits)? + 1, r.f(s.frame_height_bits)? + 1);
        if !s.reduced_still_picture {
            s.frame_ids = r.bit()?;
            if s.frame_ids {
                (s.delta_frame_id_length, s.additional_frame_id_length) = (r.f(4)?, r.f(3)?);
            }
        }
        (s.superblocks_128, s.filter_intra, s.intra_edge_filter) = (r.bit()?, r.bit()?, r.bit()?);
        (s.force_screen_content_tools, s.force_integer_mv) = (2, 2);
        if !s.reduced_still_picture {
            (s.interintra_compound, s.masked_compound, s.warped_motion, s.dual_filter) = (r.bit()?, r.bit()?, r.bit()?, r.bit()?);
            s.order_hint = r.bit()?;
            if s.order_hint {
                (s.jnt_comp, s.ref_frame_mvs) = (r.bit()?, r.bit()?);
            }
            if !r.bit()? {
                s.force_screen_content_tools = r.bit()? as u8;
            }
            if s.force_screen_content_tools > 0 && !r.bit()? {
                s.force_integer_mv = r.bit()? as u8;
            }
            if s.order_hint {
                s.order_hint_bits = r.f(3)? + 1;
            }
        }
        (s.superres, s.cdef, s.restoration) = (r.bit()?, r.bit()?, r.bit()?);
        // color_config()
        s.bits = if r.bit()? { 10 } else { 8 };
        if r.bit()? {
            return Err(unsupported("no chroma"));
        }
        s.color = [2; 3];
        s.color_described = r.bit()?;
        if s.color_described {
            s.color = [r.byte()?, r.byte()?, r.byte()?];
        }
        if s.color == [1, 13, 0] {
            return Err(unsupported("chroma other than 4:2:0"));
        }
        s.full_range = r.bit()?;
        s.chroma_sample_position = r.f(2)? as u8;
        s.separate_uv_delta_q = r.bit()?;
        s.film_grain = r.bit()?;
        Ok(s)
    }

    /// get_relative_dist()
    fn distance(&self, a: u32, b: u32) -> i32 {
        if !self.order_hint {
            return 0;
        }
        let m = 1i32 << (self.order_hint_bits - 1);
        let diff = a as i32 - b as i32;
        (diff & (m - 1)) - (diff & m)
    }
}

/// tile_info()
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Tiles {
    pub uniform: bool,
    /// Where each column and row starts, in superblocks, and where the last one ends.
    pub columns: Vec<u16>,
    pub rows: Vec<u16>,
    pub context_update_id: u16,
    /// tile_size_bytes_minus_1
    pub size_bytes_minus1: u8,
    /// TileColsLog2 + TileRowsLog2
    log2: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Quantization {
    pub base: u8,
    pub y_dc: i8,
    pub u_dc: i8,
    pub u_ac: i8,
    pub v_dc: i8,
    pub v_ac: i8,
    pub diff_uv_delta: bool,
    /// qm_y, qm_u and qm_v.
    pub matrices: Option<[u8; 3]>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub update_data: bool,
    /// A bit a feature, of each segment.
    pub features: [u8; 8],
    pub data: [[i16; 8]; 8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopFilter {
    pub level: [u8; 4],
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub delta_update: bool,
    /// The deltas this frame gives, a bit each.
    pub updated_refs: u8,
    pub updated_modes: u8,
    pub ref_deltas: [i8; 8],
    pub mode_deltas: [i8; 2],
}

impl Default for LoopFilter {
    fn default() -> Self {
        Self { level: [0; 4], sharpness: 0, delta_enabled: false, delta_update: false, updated_refs: 0, updated_modes: 0, ref_deltas: [1, 0, 0, 0, -1, 0, -1, -1], mode_deltas: [0; 2] }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Cdef {
    pub damping_minus3: u8,
    pub bits: u8,
    /// Strengths as they are coded: the primary and the secondary one, of luma and of chroma.
    pub y: [(u8, u8); 8],
    pub uv: [(u8, u8); 8],
}

/// The motion of a whole frame from a reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Motion {
    /// 0 identity, 1 translation, 2 rotation and zoom, 3 affine.
    pub kind: u8,
    pub params: [i32; 6],
}

impl Default for Motion {
    fn default() -> Self {
        Self { kind: 0, params: [0, 0, 1 << 16, 0, 0, 1 << 16] }
    }
}

impl Motion {
    /// warpValid: whether blocks can be warped by it (7.11.3.6).
    pub fn can_warp(&self) -> bool {
        let m = self.params.map(|p| p as i64);
        if m[2] <= 0 {
            return false;
        }
        let round = |v: i64, bits: u32| if v < 0 { -((-v + (1 << bits >> 1)) >> bits) } else { (v + (1 << bits >> 1)) >> bits };
        // resolve_divisor(); Div_Lut is the reciprocal of 1 + i / 256, rounded.
        let n = m[2].ilog2();
        let e = m[2] - (1 << n);
        let f = if n > 8 { round(e, n - 8) } else { e << (8 - n) };
        let (shift, factor) = (n + 14, ((1i64 << 22) + (256 + f) / 2) / (256 + f));
        let clamp = |v: i64| v.clamp(-32768, 32767);
        let alpha = clamp(m[2] - (1 << 16));
        let beta = clamp(m[3]);
        let gamma = clamp(round((m[4] << 16) * factor, shift));
        let delta = clamp(m[5] - round(m[3] * m[4] * factor, shift) - (1 << 16));
        let [alpha, beta, gamma, delta] = [alpha, beta, gamma, delta].map(|v| (round(v, 6) << 6).abs());
        4 * alpha + 7 * beta < 1 << 16 && 4 * gamma + 4 * delta < 1 << 16
    }
}

/// A frame header, as the hardware needs it.
#[derive(Debug, Clone, Default)]
pub struct Frame {
    pub frame_type: u8,
    pub show: bool,
    pub showable: bool,
    pub error_resilient: bool,
    pub disable_cdf_update: bool,
    pub screen_content_tools: bool,
    pub force_integer_mv: bool,
    pub id: u32,
    pub size_override: bool,
    pub order_hint: u32,
    pub primary: u8,
    pub buffer_removal_time_present: bool,
    pub refresh: u8,
    /// FrameWidth and UpscaledWidth; they differ with superres.
    pub width: u32,
    pub upscaled_width: u32,
    pub height: u32,
    pub render_size_differs: bool,
    /// SuperresDenom: 8 without.
    pub superres_denom: u8,
    pub use_superres: bool,
    pub intrabc: bool,
    pub short_signaling: bool,
    /// ref_frame_idx: which of the eight frames LAST_FRAME to ALTREF_FRAME are.
    pub references: [u8; 7],
    pub expected_ids: [u32; 8],
    pub high_precision_mv: bool,
    /// 4: switchable.
    pub interpolation: u8,
    pub motion_mode_switchable: bool,
    pub use_ref_frame_mvs: bool,
    /// By reference name (INTRA_FRAME is 0).
    pub order_hints: [u8; 8],
    /// A bit each: shown after this frame.
    pub sign_bias: u8,
    pub disable_frame_end_update_cdf: bool,
    pub tiles: Tiles,
    pub quantization: Quantization,
    pub segmentation: Segmentation,
    pub delta_q_present: bool,
    pub delta_q_res: u8,
    pub delta_lf_present: bool,
    pub delta_lf_res: u8,
    pub delta_lf_multi: bool,
    pub loop_filter: LoopFilter,
    pub cdef: Cdef,
    /// FrameRestorationType and the log2 of LoopRestorationSize, by plane.
    pub restoration: [u8; 3],
    pub restoration_log2: [u8; 3],
    /// TxMode: 0 only 4x4, 1 largest, 2 select.
    pub tx_mode: u8,
    pub reference_select: bool,
    pub skip_mode: bool,
    pub skip_mode_frames: [u8; 2],
    pub warped_motion: bool,
    pub reduced_tx_set: bool,
    /// By reference name.
    pub motion: [Motion; 8],
}

impl Frame {
    pub fn intra(&self) -> bool {
        matches!(self.frame_type, KEY_FRAME | INTRA_ONLY_FRAME)
    }
}

/// One of the eight frames kept: where it is, and what later frames take from its header.
#[derive(Debug, Clone)]
pub struct Reference {
    pub slot: usize,
    pub header: Frame,
}

/// A tile's data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tile {
    pub offset: u32,
    pub size: u32,
    pub column: u16,
    pub row: u16,
}

/// A frame for the hardware to decode.
#[derive(Debug)]
pub struct Picture {
    pub sequence: Sequence,
    pub header: Frame,
    /// Its units, from the one with the frame header to its last tile group.
    pub data: Vec<u8>,
    pub tiles: Vec<Tile>,
    /// Where to decode it: no reference is there.
    pub slot: usize,
    /// The eight frames kept before it.
    pub map: [Option<Reference>; 8],
}

impl Picture {
    /// The slots it may read, each once.
    pub fn used(&self) -> Vec<usize> {
        let mut out = Vec::new();
        if !self.header.intra() {
            for i in self.header.references {
                if let Some(r) = &self.map[i as usize]
                    && !out.contains(&r.slot)
                {
                    out.push(r.slot);
                }
            }
        }
        out
    }
}

/// What a temporal unit decodes and shows.
#[derive(Debug)]
pub struct Unit {
    pub pictures: Vec<Picture>,
    /// The slot of the picture shown.
    pub show: usize,
    pub key: bool,
    pub order: i64,
    pub info: VideoInfo,
    next: State,
}

#[derive(Debug, Clone, Default)]
struct State {
    map: [Option<Reference>; 8],
    shown: i64,
}

/// A stream's decoding state.
#[derive(Debug, Default)]
pub struct Stream {
    sequence: Option<Sequence>,
    /// Counts the changes of the sequence header.
    version: u64,
    state: State,
}

impl Stream {
    pub fn version(&self) -> u64 {
        self.version
    }

    /// Read a temporal unit and describe its frames. The stream moves on only with
    /// [`Stream::decoded`].
    pub fn unit(&mut self, data: &[u8]) -> Result<Unit> {
        let (list, whole) = obus(data);
        if !whole {
            return Err(bad("a unit that is cut or is not one (the low overhead format is expected)"));
        }
        let mut now = self.state.clone();
        let mut pictures: Vec<Picture> = Vec::new();
        // The frame whose tiles are being read: where its units start, and the tiles so far.
        let mut open: Option<(Frame, usize, Vec<Tile>)> = None;
        let mut shown: Option<(usize, bool)> = None;
        let show = |shown: &mut Option<(usize, bool)>, slot, key| match shown.replace((slot, key)) {
            None => Ok(()),
            Some(_) => Err(bad("several pictures in one temporal unit")),
        };
        for o in &list {
            if let (Some((temporal, spatial)), Some(s)) = (o.layers, &self.sequence)
                && !matches!(o.kind, SEQUENCE_HEADER | TEMPORAL_DELIMITER)
            {
                // The first operating point: every layer there is.
                let layers = s.operating_points[0].0;
                if layers >> 8 > 1 {
                    return Err(unsupported("spatial layers"));
                }
                if layers != 0 && (layers >> temporal & 1 == 0 || layers >> (spatial + 8) & 1 == 0) {
                    continue;
                }
            }
            let mut tiles_at = 0;
            match o.kind {
                SEQUENCE_HEADER => {
                    let s = Sequence::parse(o.payload)?;
                    if self.sequence.as_ref() != Some(&s) {
                        self.sequence = Some(s);
                        self.version += 1;
                    }
                    continue;
                }
                FRAME_HEADER | FRAME => {
                    if open.is_some() {
                        // A frame header again, before the last tiles.
                        continue;
                    }
                    let s = self.sequence.as_ref().ok_or_else(|| bad("a picture before its sequence header (start at a key frame)"))?;
                    let r = &mut Reader { bytes: o.payload, at: 0 };
                    match frame_header(r, s, &mut now.map, o.layers)? {
                        Header::Existing(i) => {
                            let kept = now.map[i].clone().ok_or_else(|| bad("the picture to show is lost (go on from a key frame)"))?;
                            let key = kept.header.frame_type == KEY_FRAME;
                            show(&mut shown, kept.slot, key)?;
                            if key {
                                // It starts the stream again (7.21).
                                now.map.fill(Some(kept));
                            }
                            continue;
                        }
                        Header::New(f) => open = Some((*f, o.start, Vec::new())),
                    }
                    if o.kind == FRAME_HEADER {
                        continue;
                    }
                    r.align();
                    tiles_at = r.at / 8;
                }
                TILE_GROUP if open.is_some() => {}
                _ => continue,
            }
            let Some((f, start, tiles)) = &mut open else { continue };
            tile_group(o, tiles_at, *start, &f.tiles, tiles)?;
            let (columns, rows) = (f.tiles.columns.len() - 1, f.tiles.rows.len() - 1);
            if tiles.len() < columns * rows {
                continue;
            }
            let Some((header, start, tiles)) = open.take() else { continue };
            let sequence = self.sequence.clone().unwrap_or_default();
            if (header.upscaled_width, header.height) != (sequence.width, sequence.height) {
                return Err(bad("a picture of another size than its sequence's"));
            }
            // Nor the one this unit shows, which is yet to be copied.
            let slot = (0..=MAX_REFERENCES)
                .find(|s| now.map.iter().flatten().all(|r| r.slot != *s) && shown.is_none_or(|v| v.0 != *s))
                .ok_or_else(|| bad("more than 8 references"))?;
            let picture = Picture { sequence, data: data[start..o.end].to_vec(), tiles, slot, map: now.map.clone(), header };
            let header = &picture.header;
            if header.show {
                show(&mut shown, slot, header.frame_type == KEY_FRAME)?;
            }
            for (i, r) in now.map.iter_mut().enumerate() {
                if header.refresh >> i & 1 != 0 {
                    *r = Some(Reference { slot, header: header.clone() });
                }
            }
            pictures.push(picture);
        }
        if open.is_some() {
            return Err(bad("a picture without all of its tiles"));
        }
        let Some((show, key)) = shown else { return Err(bad("no picture shown in this temporal unit")) };
        now.shown += 1;
        let info = self.sequence.as_ref().map(|s| s.info()).ok_or_else(|| bad("no sequence header"))?;
        Ok(Unit { pictures, show, key, order: now.shown, info, next: now })
    }

    /// `unit` was decoded: the next one follows it.
    pub fn decoded(&mut self, unit: Unit) {
        self.state = unit.next;
    }
}

/// tile_group_obu(): the tiles of a unit whose tile group starts at byte `at`; their offsets are
/// from `start`.
fn tile_group(o: &Obu, at: usize, start: usize, info: &Tiles, tiles: &mut Vec<Tile>) -> Result<()> {
    let r = &mut Reader { bytes: o.payload, at: at * 8 };
    let columns = info.columns.len() - 1;
    let count = columns * (info.rows.len() - 1);
    let (mut first, mut last) = (0, count - 1);
    if count > 1 && r.bit()? {
        (first, last) = (r.f(info.log2)? as usize, r.f(info.log2)? as usize);
    }
    r.align();
    if first != tiles.len() || last < first || last >= count {
        return Err(bad("tiles out of order"));
    }
    let mut at = r.at / 8;
    for n in first..=last {
        let left = o.payload.len().saturating_sub(at);
        let size = if n == last {
            left
        } else {
            let bytes = info.size_bytes_minus1 as usize + 1;
            let size = o.payload.get(at..at + bytes).ok_or_else(|| bad("a tile that is cut"))?;
            at += bytes;
            size.iter().rev().fold(0usize, |v, b| v << 8 | *b as usize) + 1
        };
        if size == 0 || at + size > o.payload.len() {
            return Err(bad("a tile that is cut"));
        }
        tiles.push(Tile { offset: (o.from + at - start) as u32, size: size as u32, column: (n % columns) as u16, row: (n / columns) as u16 });
        at += size;
    }
    Ok(())
}

enum Header {
    /// show_existing_frame: one of the eight.
    Existing(usize),
    New(Box<Frame>),
}

/// uncompressed_header(), and what it derives. Frames a key frame or a lost one makes unusable
/// leave `map`.
fn frame_header(r: &mut Reader, s: &Sequence, map: &mut [Option<Reference>; 8], layers: Option<(u8, u8)>) -> Result<Header> {
    let id_bits = if s.frame_ids { s.additional_frame_id_length + s.delta_frame_id_length + 3 } else { 0 };
    let mut f = Frame { show: true, superres_denom: 8, primary: NO_PRIMARY, ..Default::default() };
    if s.reduced_still_picture {
        f.error_resilient = true;
    } else {
        if r.bit()? {
            let i = r.f(3)? as usize;
            if let Some(bits) = s.frame_presentation_time_bits {
                r.f(bits)?;
            }
            r.f(id_bits)?;
            return Ok(Header::Existing(i));
        }
        f.frame_type = r.f(2)? as u8;
        f.show = r.bit()?;
        if f.show {
            if let Some(bits) = s.frame_presentation_time_bits {
                r.f(bits)?;
            }
            f.showable = f.frame_type != KEY_FRAME;
        } else {
            f.showable = r.bit()?;
        }
        f.error_resilient = f.frame_type == SWITCH_FRAME || (f.frame_type == KEY_FRAME && f.show) || r.bit()?;
    }
    let intra = f.intra();
    let starts = f.frame_type == KEY_FRAME && f.show;
    if starts {
        map.fill(None);
    } else if !intra && map.iter().all(|m| m.is_none()) {
        return Err(bad("it must start at a key frame"));
    }
    f.disable_cdf_update = r.bit()?;
    f.screen_content_tools = if s.force_screen_content_tools == 2 { r.bit()? } else { s.force_screen_content_tools == 1 };
    if f.screen_content_tools {
        f.force_integer_mv = if s.force_integer_mv == 2 { r.bit()? } else { s.force_integer_mv == 1 };
    }
    f.force_integer_mv |= intra;
    f.id = r.f(id_bits)?;
    f.size_override = f.frame_type == SWITCH_FRAME || (!s.reduced_still_picture && r.bit()?);
    f.order_hint = r.f(s.order_hint_bits)?;
    if !intra && !f.error_resilient {
        f.primary = r.f(3)? as u8;
    }
    if s.has_decoder_model {
        f.buffer_removal_time_present = r.bit()?;
        if f.buffer_removal_time_present {
            let (temporal, spatial) = layers.unwrap_or((0, 0));
            for (point, model) in &s.operating_points {
                if *model && (*point == 0 || (point >> temporal & 1 != 0 && point >> (spatial + 8) & 1 != 0)) {
                    r.f(s.buffer_removal_time_bits)?;
                }
            }
        }
    }
    f.refresh = if f.frame_type == SWITCH_FRAME || starts { 0xff } else { r.byte()? };
    if (!intra || f.refresh != 0xff) && f.error_resilient && s.order_hint {
        for m in map.iter_mut() {
            let hint = r.f(s.order_hint_bits)?;
            if m.as_ref().is_some_and(|m| m.header.order_hint != hint) {
                *m = None;
            }
        }
    }
    let lost = || bad("a reference of this picture is lost (go on from a key frame)");
    if intra {
        frame_size(r, s, &mut f)?;
        render_size(r, &mut f)?;
        f.intrabc = f.screen_content_tools && f.upscaled_width == f.width && r.bit()?;
    } else {
        f.short_signaling = s.order_hint && r.bit()?;
        if f.short_signaling {
            let (last, gold) = (r.f(3)? as u8, r.f(3)? as u8);
            let mut hints = [0; 8];
            for (h, m) in hints.iter_mut().zip(map.iter()) {
                *h = m.as_ref().ok_or_else(lost)?.header.order_hint;
            }
            f.references = short_references(s, f.order_hint, &hints, last, gold);
        }
        for i in 0..7 {
            if !f.short_signaling {
                f.references[i] = r.f(3)? as u8;
            }
            if s.frame_ids {
                let delta = r.f(s.delta_frame_id_length + 2)? + 1;
                f.expected_ids[i + 1] = (f.id + (1 << id_bits) - delta) % (1 << id_bits);
            }
        }
        let mut found = false;
        if f.size_override && !f.error_resilient {
            for i in f.references {
                if r.bit()? {
                    let from = &map[i as usize].as_ref().ok_or_else(lost)?.header;
                    (f.upscaled_width, f.width, f.height, f.render_size_differs) = (from.upscaled_width, from.upscaled_width, from.height, from.render_size_differs);
                    superres(r, s, &mut f)?;
                    found = true;
                    break;
                }
            }
        }
        if !found {
            frame_size(r, s, &mut f)?;
            render_size(r, &mut f)?;
        }
        f.high_precision_mv = !f.force_integer_mv && r.bit()?;
        f.interpolation = if r.bit()? { 4 } else { r.f(2)? as u8 };
        f.motion_mode_switchable = r.bit()?;
        f.use_ref_frame_mvs = !f.error_resilient && s.ref_frame_mvs && r.bit()?;
        for (i, at) in f.references.into_iter().enumerate() {
            let from = &map[at as usize].as_ref().ok_or_else(lost)?.header;
            if (from.upscaled_width, from.height) != (f.upscaled_width, f.height) {
                return Err(unsupported("references of another size"));
            }
            f.order_hints[i + 1] = from.order_hint as u8;
            if s.distance(from.order_hint, f.order_hint) > 0 {
                f.sign_bias |= 1 << (i + 1);
            }
        }
    }
    f.disable_frame_end_update_cdf = s.reduced_still_picture || f.disable_cdf_update || r.bit()?;
    let previous = match f.primary {
        NO_PRIMARY => None,
        p => Some(&map[f.references[p as usize] as usize].as_ref().ok_or_else(lost)?.header),
    };
    f.tiles = tile_info(r, s, &f)?;
    f.quantization = quantization(r, s)?;
    f.segmentation = segmentation(r, previous)?;
    if f.quantization.base > 0 {
        f.delta_q_present = r.bit()?;
        if f.delta_q_present {
            f.delta_q_res = r.f(2)? as u8;
            if !f.intrabc {
                f.delta_lf_present = r.bit()?;
                if f.delta_lf_present {
                    (f.delta_lf_res, f.delta_lf_multi) = (r.f(2)? as u8, r.bit()?);
                }
            }
        }
    }
    let q = &f.quantization;
    let lossless = (0..8).all(|i| {
        let altered = f.segmentation.enabled && f.segmentation.features[i] & 1 != 0;
        let index = (q.base as i32 + if altered { f.segmentation.data[i][0] as i32 } else { 0 }).clamp(0, 255);
        index == 0 && [q.y_dc, q.u_dc, q.u_ac, q.v_dc, q.v_ac] == [0; 5]
    });

    if let Some(p) = previous {
        (f.loop_filter.ref_deltas, f.loop_filter.mode_deltas) = (p.loop_filter.ref_deltas, p.loop_filter.mode_deltas);
    }
    if lossless || f.intrabc {
        f.loop_filter = LoopFilter::default();
    } else {
        loop_filter(r, &mut f.loop_filter)?;
    }
    if !lossless && !f.intrabc && s.cdef {
        (f.cdef.damping_minus3, f.cdef.bits) = (r.f(2)? as u8, r.f(2)? as u8);
        for i in 0..1 << f.cdef.bits {
            f.cdef.y[i] = (r.f(4)? as u8, r.f(2)? as u8);
            f.cdef.uv[i] = (r.f(4)? as u8, r.f(2)? as u8);
        }
    }
    f.restoration_log2 = [8; 3];
    if !(lossless && f.width == f.upscaled_width) && !f.intrabc && s.restoration {
        for t in &mut f.restoration {
            // Coded as none, switchable, Wiener, self guided.
            *t = [0, 3, 1, 2][r.f(2)? as usize];
        }
        if f.restoration != [0; 3] {
            let mut shift = r.bit()? as u8;
            if s.superblocks_128 {
                shift += 1;
            } else if shift != 0 {
                shift += r.bit()? as u8;
            }
            let chroma = f.restoration[1..] != [0; 2] && r.bit()?;
            f.restoration_log2 = [6 + shift, 6 + shift - chroma as u8, 6 + shift - chroma as u8];
        }
    }
    f.tx_mode = if lossless { 0 } else { 1 + r.bit()? as u8 };
    f.reference_select = !intra && r.bit()?;
    if let Some(frames) = skip_mode_frames(s, &f) {
        f.skip_mode_frames = frames;
        f.skip_mode = r.bit()?;
    }
    f.warped_motion = !intra && !f.error_resilient && s.warped_motion && r.bit()?;
    f.reduced_tx_set = r.bit()?;
    if !intra {
        for i in 1..8 {
            let from = previous.map_or(Motion::default(), |p| p.motion[i]);
            f.motion[i] = global_motion(r, &from, f.high_precision_mv)?;
        }
    }
    if s.film_grain && (f.show || f.showable) {
        film_grain(r, &f)?;
    }
    Ok(Header::New(Box::new(f)))
}

fn frame_size(r: &mut Reader, s: &Sequence, f: &mut Frame) -> Result<()> {
    (f.upscaled_width, f.height) = if f.size_override { (r.f(s.frame_width_bits)? + 1, r.f(s.frame_height_bits)? + 1) } else { (s.width, s.height) };
    superres(r, s, f)
}

/// superres_params()
fn superres(r: &mut Reader, s: &Sequence, f: &mut Frame) -> Result<()> {
    f.use_superres = s.superres && r.bit()?;
    f.superres_denom = if f.use_superres { r.f(3)? as u8 + 9 } else { 8 };
    let denom = f.superres_denom as u32;
    f.width = (f.upscaled_width * 8 + denom / 2) / denom;
    Ok(())
}

fn render_size(r: &mut Reader, f: &mut Frame) -> Result<()> {
    f.render_size_differs = r.bit()?;
    if f.render_size_differs {
        r.f(32)?;
    }
    Ok(())
}

/// set_frame_refs() (7.8): the references from two of them and the order hints of the eight.
fn short_references(s: &Sequence, order_hint: u32, hints: &[u32; 8], last: u8, gold: u8) -> [u8; 7] {
    let mut out = [None; 7];
    (out[0], out[3]) = (Some(last), Some(gold));
    let mut used = [false; 8];
    (used[last as usize], used[gold as usize]) = (true, true);
    // Distances from the current frame: later ones are positive.
    let shifted = hints.map(|h| s.distance(h, order_hint));
    let latest = |used: &[bool; 8]| (0..8).filter(|i| !used[*i] && shifted[*i] >= 0).max_by_key(|i| (shifted[*i], *i));
    let earliest = |used: &[bool; 8]| (0..8).filter(|i| !used[*i] && shifted[*i] >= 0).min_by_key(|i| (shifted[*i], *i));
    let before = |used: &[bool; 8]| (0..8).filter(|i| !used[*i] && shifted[*i] < 0).max_by_key(|i| (shifted[*i], *i));
    let mut take = |name: usize, found: Option<usize>, used: &mut [bool; 8]| {
        if let Some(i) = found {
            out[name] = Some(i as u8);
            used[i] = true;
        }
    };
    // ALTREF, BWDREF, ALTREF2, then the ones left: LAST2, LAST3, BWDREF, ALTREF2, ALTREF.
    take(6, latest(&used), &mut used);
    take(4, earliest(&used), &mut used);
    take(5, earliest(&used), &mut used);
    for name in [1, 2, 4, 5, 6] {
        let open = match name {
            1 | 2 => true,
            n => out[n].is_none(),
        };
        if open && let Some(i) = before(&used) {
            out[name] = Some(i as u8);
            used[i] = true;
        }
    }
    // Any left: the earliest of all.
    let first = (0..8).min_by_key(|i| (shifted[*i], *i)).unwrap_or(0) as u8;
    out.map(|o| o.unwrap_or(first))
}

/// The smallest k with `size << k` of `target` or more.
fn tile_log2(size: u32, target: u32) -> u32 {
    (0..32).find(|k| (size as u64) << k >= target as u64).unwrap_or(0)
}

fn tile_info(r: &mut Reader, s: &Sequence, f: &Frame) -> Result<Tiles> {
    let sb = if s.superblocks_128 { 128 } else { 64 };
    // In units of 4 samples, a multiple of 8 of them first (compute_image_size()).
    let in_sbs = |size: u32| size.next_multiple_of(8).div_ceil(sb);
    let (columns, rows) = (in_sbs(f.width), in_sbs(f.height));
    let max_width = 4096 / sb;
    let max_area = 4096 * 2304 / (sb * sb);
    let min_log2_columns = tile_log2(max_width, columns);
    let min_log2 = min_log2_columns.max(tile_log2(max_area, columns * rows));
    let mut t = Tiles { uniform: r.bit()?, ..Default::default() };
    let logs = if t.uniform {
        let mut split = |total: u32, min: u32| -> Result<(Vec<u16>, u32)> {
            let (mut log2, max) = (min, tile_log2(1, total.min(64)));
            while log2 < max && r.bit()? {
                log2 += 1;
            }
            let step = (total + (1 << log2) - 1) >> log2;
            Ok(((0..total).step_by(step as usize).chain([total]).map(|v| v as u16).collect(), log2))
        };
        let (c, log2_columns) = split(columns, min_log2_columns)?;
        let (w, log2_rows) = split(rows, min_log2.saturating_sub(log2_columns))?;
        (t.columns, t.rows) = (c, w);
        log2_columns + log2_rows
    } else {
        let mut split = |total: u32, largest: u32| -> Result<(Vec<u16>, u32)> {
            let (mut at, mut out, mut widest) = (0, vec![0], 0);
            while at < total {
                let size = r.ns((total - at).min(largest))? + 1;
                (at, widest) = (at + size, widest.max(size));
                out.push(at as u16);
            }
            if out.len() > 65 {
                return Err(bad("more than 64 tiles in a direction"));
            }
            Ok((out, widest))
        };
        let (c, widest) = split(columns, max_width)?;
        let area = if min_log2 > 0 { (rows * columns) >> (min_log2 + 1) } else { rows * columns };
        let (w, _) = split(rows, (area / widest).max(1))?;
        (t.columns, t.rows) = (c, w);
        tile_log2(1, t.columns.len() as u32 - 1) + tile_log2(1, t.rows.len() as u32 - 1)
    };
    t.log2 = logs;
    if logs > 0 {
        t.context_update_id = r.f(logs)? as u16;
        t.size_bytes_minus1 = r.f(2)? as u8;
    }
    Ok(t)
}

fn quantization(r: &mut Reader, s: &Sequence) -> Result<Quantization> {
    let mut q = Quantization { base: r.byte()?, y_dc: r.delta_q()?, ..Default::default() };
    q.diff_uv_delta = s.separate_uv_delta_q && r.bit()?;
    (q.u_dc, q.u_ac) = (r.delta_q()?, r.delta_q()?);
    (q.v_dc, q.v_ac) = if q.diff_uv_delta { (r.delta_q()?, r.delta_q()?) } else { (q.u_dc, q.u_ac) };
    if r.bit()? {
        let (y, u) = (r.f(4)? as u8, r.f(4)? as u8);
        let v = if s.separate_uv_delta_q { r.f(4)? as u8 } else { u };
        q.matrices = Some([y, u, v]);
    }
    Ok(q)
}

fn segmentation(r: &mut Reader, previous: Option<&Frame>) -> Result<Segmentation> {
    if !r.bit()? {
        return Ok(Segmentation::default());
    }
    let mut s = Segmentation { enabled: true, update_map: true, update_data: true, ..Default::default() };
    if let Some(p) = previous {
        s.update_map = r.bit()?;
        s.temporal_update = s.update_map && r.bit()?;
        s.update_data = r.bit()?;
        if !s.update_data {
            (s.features, s.data) = (p.segmentation.features, p.segmentation.data);
            return Ok(s);
        }
    }
    // Bits, largest value, and whether it is signed.
    const FEATURES: [(u32, i32, bool); 8] = [(8, 255, true), (6, 63, true), (6, 63, true), (6, 63, true), (6, 63, true), (3, 7, false), (0, 0, false), (0, 0, false)];
    for (mask, data) in s.features.iter_mut().zip(&mut s.data) {
        for (j, (bits, max, signed)) in FEATURES.into_iter().enumerate() {
            if r.bit()? {
                *mask |= 1 << j;
                data[j] = if signed { r.su(1 + bits)?.clamp(-max, max) } else { (r.f(bits)? as i32).min(max) } as i16;
            }
        }
    }
    Ok(s)
}

/// loop_filter_params(), over the deltas of the frame before.
fn loop_filter(r: &mut Reader, l: &mut LoopFilter) -> Result<()> {
    (l.level[0], l.level[1]) = (r.f(6)? as u8, r.f(6)? as u8);
    if l.level[0] != 0 || l.level[1] != 0 {
        (l.level[2], l.level[3]) = (r.f(6)? as u8, r.f(6)? as u8);
    }
    l.sharpness = r.f(3)? as u8;
    l.delta_enabled = r.bit()?;
    l.delta_update = l.delta_enabled && r.bit()?;
    if l.delta_update {
        for (i, d) in l.ref_deltas.iter_mut().enumerate() {
            if r.bit()? {
                *d = r.su(7)? as i8;
                l.updated_refs |= 1 << i;
            }
        }
        for (i, d) in l.mode_deltas.iter_mut().enumerate() {
            if r.bit()? {
                *d = r.su(7)? as i8;
                l.updated_modes |= 1 << i;
            }
        }
    }
    Ok(())
}

/// SkipModeFrame, where the frame can use the skip mode (skip_mode_params()).
fn skip_mode_frames(s: &Sequence, f: &Frame) -> Option<[u8; 2]> {
    if f.intra() || !f.reference_select || !s.order_hint {
        return None;
    }
    let (mut forward, mut backward): (Option<(u8, u32)>, Option<(u8, u32)>) = (None, None);
    let hints = (1..8u8).map(|i| (i, f.order_hints[i as usize] as u32));
    for (i, hint) in hints.clone() {
        let d = s.distance(hint, f.order_hint);
        if d < 0 && forward.is_none_or(|b| s.distance(hint, b.1) > 0) {
            forward = Some((i, hint));
        } else if d > 0 && backward.is_none_or(|b| s.distance(hint, b.1) < 0) {
            backward = Some((i, hint));
        }
    }
    let forward = forward?;
    let second = backward.or_else(|| {
        let mut second: Option<(u8, u32)> = None;
        for (i, hint) in hints {
            if s.distance(hint, forward.1) < 0 && second.is_none_or(|b| s.distance(hint, b.1) > 0) {
                second = Some((i, hint));
            }
        }
        second
    })?;
    Some([forward.0.min(second.0), forward.0.max(second.0)])
}

fn global_motion(r: &mut Reader, from: &Motion, high_precision: bool) -> Result<Motion> {
    let mut m = Motion::default();
    if !r.bit()? {
        return Ok(m);
    }
    m.kind = if r.bit()? {
        2
    } else if r.bit()? {
        1
    } else {
        3
    };
    let mut read = |i: usize| -> Result<i32> {
        let (abs_bits, precision) = match (i < 2, m.kind) {
            (true, 1) => (9 - !high_precision as u32, 3 - !high_precision as u32),
            (true, _) => (12, 6),
            (false, _) => (12, 15),
        };
        let shift = 16 - precision;
        let (round, sub) = if i % 3 == 2 { (1 << 16, 1 << precision) } else { (0, 0) };
        let most = 1i32 << abs_bits;
        let reference = (from.params[i] >> shift) - sub;
        // decode_signed_subexp_with_ref(-most, most + 1, reference)
        Ok((subexp(r, 2 * most + 1, reference + most)? - most) * (1 << shift) + round)
    };
    let mut p = m.params;
    if m.kind >= 2 {
        (p[2], p[3]) = (read(2)?, read(3)?);
        (p[4], p[5]) = if m.kind == 3 { (read(4)?, read(5)?) } else { (-p[3], p[2]) };
    }
    (p[0], p[1]) = (read(0)?, read(1)?);
    m.params = p;
    Ok(m)
}

/// decode_unsigned_subexp_with_ref()
fn subexp(r: &mut Reader, most: i32, reference: i32) -> Result<i32> {
    // decode_subexp()
    let (mut i, mut base) = (0, 0);
    let v = loop {
        let bits = if i > 0 { 2 + i } else { 3 };
        let step = 1 << bits;
        if most <= base + 3 * step {
            break r.ns((most - base) as u32)? as i32 + base;
        }
        if !r.bit()? {
            break r.f(bits as u32)? as i32 + base;
        }
        i += 1;
        base += step;
    };
    // inverse_recenter()
    let recenter = |reference: i32, v: i32| {
        if v > 2 * reference {
            v
        } else if v & 1 != 0 {
            reference - (v + 1) / 2
        } else {
            reference + v / 2
        }
    };
    Ok(if 2 * reference <= most { recenter(reference, v) } else { most - 1 - recenter(most - 1 - reference, v) })
}

/// film_grain_params(): read for what follows it.
fn film_grain(r: &mut Reader, f: &Frame) -> Result<()> {
    if !r.bit()? {
        return Ok(());
    }
    r.f(16)?; // grain_seed
    if f.frame_type == INTER_FRAME && !r.bit()? {
        r.f(3)?; // film_grain_params_ref_idx
        return Ok(());
    }
    let points = |r: &mut Reader| -> Result<u32> {
        let n = r.f(4)?;
        for _ in 0..n {
            r.f(16)?;
        }
        Ok(n)
    };
    let y = points(r)?;
    let from_luma = r.bit()?;
    let (cb, cr) = if from_luma || y == 0 { (0, 0) } else { (points(r)?, points(r)?) };
    r.f(2)?; // grain_scaling_minus_8
    let lag = r.f(2)?;
    let luma = 2 * lag * (lag + 1);
    let chroma = luma + (y > 0) as u32;
    for (present, n) in [(y > 0, luma), (from_luma || cb > 0, chroma), (from_luma || cr > 0, chroma)] {
        for _ in 0..if present { n } else { 0 } {
            r.byte()?;
        }
    }
    r.f(4)?; // ar_coeff_shift_minus_6, grain_scale_shift
    for n in [cb, cr] {
        if n > 0 {
            r.f(25)?; // mult, luma_mult, offset
        }
    }
    r.f(2)?; // overlap_flag, clip_to_restricted_range
    Ok(())
}

/// What the first sequence header of `data` says.
pub(crate) fn stream_info(data: &[u8]) -> Result<VideoInfo> {
    let (list, _) = obus(data);
    let header = list.iter().find(|o| o.kind == SEQUENCE_HEADER).ok_or_else(|| bad("no sequence header"))?;
    Ok(Sequence::parse(header.payload)?.info())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequence() -> Sequence {
        Sequence { order_hint: true, order_hint_bits: 7, width: 320, height: 180, ..Default::default() }
    }

    #[test]
    fn numbers() {
        let mut r = Reader { bytes: &[0b1011_0110, 0b0100_1000], at: 0 };
        assert_eq!(r.su(4).unwrap(), -5);
        // ns(5): w 3, m 3; 01 is 1, 11 then 0 is 3, 10 then... continues.
        let mut r = Reader { bytes: &[0b0111_0111], at: 0 };
        assert_eq!((r.ns(5).unwrap(), r.ns(5).unwrap(), r.ns(5).unwrap()), (1, 3, 4));
        assert_eq!(r.at, 8);
        assert_eq!((tile_log2(1, 1), tile_log2(1, 5), tile_log2(64, 65)), (0, 3, 1));
        let s = sequence();
        assert_eq!((s.distance(3, 126), s.distance(126, 3), s.distance(5, 5)), (5, -5, 0));
    }

    #[test]
    fn short_signaling_orders_the_references() {
        // Frames 10 to 17 in their places, the current one is 14: 14 + 1, + 2 and + 3 are ahead.
        let r = short_references(&sequence(), 14, &[10, 11, 12, 13, 8, 15, 16, 17], 3, 0);
        // LAST, LAST2, LAST3, GOLDEN, BWDREF (nearest ahead), ALTREF2, ALTREF (furthest).
        assert_eq!(r, [3, 2, 1, 0, 5, 6, 7]);
        // None ahead: the last ones take what is left, then the earliest.
        let r = short_references(&sequence(), 20, &[10, 11, 12, 13, 14, 15, 16, 17], 7, 3);
        assert_eq!(r, [7, 6, 5, 3, 4, 2, 1]);
    }

    #[test]
    fn skip_mode_takes_the_nearest() {
        let mut f = Frame { frame_type: INTER_FRAME, reference_select: true, order_hint: 14, order_hints: [0, 13, 12, 11, 10, 15, 16, 17], ..Default::default() };
        assert_eq!(skip_mode_frames(&sequence(), &f), Some([1, 5]));
        f.order_hints = [0, 11, 13, 12, 10, 10, 10, 10];
        assert_eq!(skip_mode_frames(&sequence(), &f), Some([2, 3]));
        f.order_hints = [0, 14, 14, 14, 14, 14, 14, 14];
        assert_eq!(skip_mode_frames(&sequence(), &f), None);
    }

    #[test]
    fn motion_that_warps() {
        assert!(Motion::default().can_warp());
        let m = |params| Motion { kind: 3, params };
        assert!(m([0, 0, (1 << 16) + 2000, 500, -500, (1 << 16) + 2000]).can_warp());
        assert!(!m([0, 0, 0, 0, 0, 1 << 16]).can_warp());
        assert!(!m([0, 0, (1 << 16) + 20000, 0, 0, 1 << 16]).can_warp());
        assert!(!m([0, 0, 1 << 16, 0, 20000, 1 << 16]).can_warp());
    }

    #[test]
    fn temporal_units_start_at_delimiters() {
        let stream = [0x12, 0x00, 0x0a, 0x01, 0xff, 0x32, 0x02, 1, 2, 0x12, 0x00, 0x32, 0x01, 3];
        assert_eq!(access_units(&stream), [&stream[..9], &stream[9..]]);
        assert!(access_units(&stream[..5]).is_empty());
        // Cut inside a unit.
        assert!(!obus(&stream[..8]).1);
    }

    #[test]
    fn cut_streams_are_errors_and_not_panics() {
        let stream = include_bytes!("../tests/fixtures/video/hidden.obu");
        let units = access_units(stream);
        for n in 0..units[0].len().min(400) {
            let _ = Stream::default().unit(&units[0][..n]);
        }
        // Headers with any bit of their start flipped.
        for bit in 0..600 {
            let mut s = Stream::default();
            for unit in &units[..3] {
                let mut unit = unit.to_vec();
                if let Some(b) = unit.get_mut(bit / 8) {
                    *b ^= 1 << (bit % 8);
                }
                if let Ok(u) = s.unit(&unit) {
                    s.decoded(u);
                }
            }
        }
    }
}
