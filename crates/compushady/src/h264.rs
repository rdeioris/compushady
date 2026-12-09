//! H.264 parameter sets written by hand, for backends whose encoders leave them to the host
//! (D3D12 Video Encode writes only the slices).

/// An RBSP bit writer (big-endian, MSB first).
#[derive(Default)]
struct Bits {
    bytes: Vec<u8>,
    /// Bits used in the last byte (0: the last byte is full, or there is none).
    used: u8,
}

impl Bits {
    fn bit(&mut self, b: bool) {
        if self.used == 0 {
            self.bytes.push(0);
        }
        if b {
            *self.bytes.last_mut().unwrap() |= 0x80 >> self.used;
        }
        self.used = (self.used + 1) % 8;
    }
    /// u(n)
    fn u(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.bit((v >> i) & 1 == 1);
        }
    }
    /// ue(v)
    fn ue(&mut self, v: u32) {
        let x = v as u64 + 1;
        let len = 64 - x.leading_zeros();
        self.u(len - 1, 0);
        for i in (0..len).rev() {
            self.bit((x >> i) & 1 == 1);
        }
    }
    /// se(v)
    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { (-2 * v) as u32 });
    }
    /// rbsp_trailing_bits
    fn trailing(mut self) -> Vec<u8> {
        self.bit(true);
        while self.used != 0 {
            self.bit(false);
        }
        self.bytes
    }
}

/// A NAL unit (`nal_ref_idc` 3) of `rbsp`, with a 4-byte start code and emulation prevention.
fn nal(out: &mut Vec<u8>, nal_unit_type: u8, rbsp: &[u8]) {
    out.extend_from_slice(&[0, 0, 0, 1, 0x60 | nal_unit_type]);
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        out.push(b);
        zeros = if b == 0 { zeros + 1 } else { 0 };
    }
}

/// What the SPS and PPS say: they must match what the encoder assumes when it writes the
/// slice headers.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Params {
    pub width: u32,
    pub height: u32,
    /// level_idc (e.g. 41 for 4.1).
    pub level_idc: u8,
    pub log2_max_frame_num: u32,
    pub fps: u32,
    pub cabac: bool,
    pub transform_8x8: bool,
}

/// SPS and PPS (High profile, 4:2:0, frames only, POC type 2, one reference frame), Annex B.
pub(crate) fn parameter_sets(p: &Params) -> Vec<u8> {
    let (mbs_w, mbs_h) = (p.width.div_ceil(16), p.height.div_ceil(16));
    let mut s = Bits::default();
    s.u(8, 100); // profile_idc: High
    s.u(8, 0); // constraint_set flags, reserved_zero_2bits
    s.u(8, p.level_idc as u32);
    s.ue(0); // seq_parameter_set_id
    s.ue(1); // chroma_format_idc: 4:2:0
    s.ue(0); // bit_depth_luma_minus8
    s.ue(0); // bit_depth_chroma_minus8
    s.bit(false); // qpprime_y_zero_transform_bypass_flag
    s.bit(false); // seq_scaling_matrix_present_flag
    s.ue(p.log2_max_frame_num - 4);
    s.ue(2); // pic_order_cnt_type
    s.ue(1); // max_num_ref_frames
    s.bit(false); // gaps_in_frame_num_value_allowed_flag
    s.ue(mbs_w - 1);
    s.ue(mbs_h - 1); // pic_height_in_map_units_minus1
    s.bit(true); // frame_mbs_only_flag
    s.bit(true); // direct_8x8_inference_flag
    let (crop_r, crop_b) = ((mbs_w * 16 - p.width) / 2, (mbs_h * 16 - p.height) / 2);
    s.bit(crop_r != 0 || crop_b != 0); // frame_cropping_flag
    if crop_r != 0 || crop_b != 0 {
        // In chroma samples (2 luma samples for 4:2:0).
        s.ue(0);
        s.ue(crop_r);
        s.ue(0);
        s.ue(crop_b);
    }
    s.bit(true); // vui_parameters_present_flag
    s.bit(false); // aspect_ratio_info_present_flag
    s.bit(false); // overscan_info_present_flag
    s.bit(false); // video_signal_type_present_flag
    s.bit(false); // chroma_loc_info_present_flag
    s.bit(true); // timing_info_present_flag
    s.u(32, 1); // num_units_in_tick
    s.u(32, 2 * p.fps); // time_scale (two ticks a frame)
    s.bit(true); // fixed_frame_rate_flag
    s.bit(false); // nal_hrd_parameters_present_flag
    s.bit(false); // vcl_hrd_parameters_present_flag
    s.bit(false); // pic_struct_present_flag
    // Decoders output each frame as it comes: no reordering.
    s.bit(true); // bitstream_restriction_flag
    s.bit(true); // motion_vectors_over_pic_boundaries_flag
    s.ue(2); // max_bytes_per_pic_denom
    s.ue(1); // max_bits_per_mb_denom
    s.ue(16); // log2_max_mv_length_horizontal
    s.ue(16); // log2_max_mv_length_vertical
    s.ue(0); // max_num_reorder_frames
    s.ue(1); // max_dec_frame_buffering
    let sps = s.trailing();

    let mut s = Bits::default();
    s.ue(0); // pic_parameter_set_id
    s.ue(0); // seq_parameter_set_id
    s.bit(p.cabac); // entropy_coding_mode_flag
    s.bit(false); // bottom_field_pic_order_in_frame_present_flag
    s.ue(0); // num_slice_groups_minus1
    s.ue(0); // num_ref_idx_l0_default_active_minus1
    s.ue(0); // num_ref_idx_l1_default_active_minus1
    s.bit(false); // weighted_pred_flag
    s.u(2, 0); // weighted_bipred_idc
    s.se(0); // pic_init_qp_minus26
    s.se(0); // pic_init_qs_minus26
    s.se(0); // chroma_qp_index_offset
    s.bit(true); // deblocking_filter_control_present_flag
    s.bit(false); // constrained_intra_pred_flag
    s.bit(false); // redundant_pic_cnt_present_flag
    s.bit(p.transform_8x8); // transform_8x8_mode_flag
    s.bit(false); // pic_scaling_matrix_present_flag
    s.se(0); // second_chroma_qp_index_offset
    let pps = s.trailing();

    let mut out = Vec::with_capacity(sps.len() + pps.len() + 16);
    nal(&mut out, 7, &sps);
    nal(&mut out, 8, &pps);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reads back what `Bits` wrote.
    struct Reader<'a> {
        bytes: &'a [u8],
        pos: usize,
    }
    impl Reader<'_> {
        fn bit(&mut self) -> u32 {
            let b = (self.bytes[self.pos / 8] >> (7 - self.pos % 8)) & 1;
            self.pos += 1;
            b as u32
        }
        fn u(&mut self, n: u32) -> u32 {
            (0..n).fold(0, |v, _| (v << 1) | self.bit())
        }
        fn ue(&mut self) -> u32 {
            let mut zeros = 0;
            while self.bit() == 0 {
                zeros += 1;
            }
            ((1u64 << zeros) - 1 + self.u(zeros) as u64) as u32
        }
        fn se(&mut self) -> i32 {
            let k = self.ue();
            if k % 2 == 1 { k.div_ceil(2) as i32 } else { -((k / 2) as i32) }
        }
    }

    #[test]
    fn exp_golomb_round_trip() {
        let mut b = Bits::default();
        let values = [0u32, 1, 2, 3, 7, 8, 254, 255, 256, 65535, 1 << 20];
        for &v in &values {
            b.ue(v);
        }
        for v in [-5i32, -1, 0, 1, 5, 1000, -1000] {
            b.se(v);
        }
        b.u(32, 0xdead_beef);
        let bytes = b.trailing();
        let mut r = Reader { bytes: &bytes, pos: 0 };
        for &v in &values {
            assert_eq!(r.ue(), v);
        }
        for v in [-5i32, -1, 0, 1, 5, 1000, -1000] {
            assert_eq!(r.se(), v);
        }
        assert_eq!(r.u(32), 0xdead_beef);
        assert_eq!(r.bit(), 1, "rbsp_stop_one_bit");
        assert_eq!(r.pos.div_ceil(8), bytes.len());
    }

    #[test]
    fn emulation_prevention() {
        let mut out = Vec::new();
        nal(&mut out, 7, &[0, 0, 1, 0, 0, 0, 0, 0, 3, 0, 0]);
        assert_eq!(out, [0, 0, 0, 1, 0x67, 0, 0, 3, 1, 0, 0, 3, 0, 0, 3, 0, 3, 0, 0]);
    }

    #[test]
    fn sps_fields() {
        let p = Params { width: 1918, height: 1078, level_idc: 41, log2_max_frame_num: 16, fps: 30, cabac: true, transform_8x8: true };
        let out = parameter_sets(&p);
        assert_eq!(&out[..5], &[0, 0, 0, 1, 0x67]);
        let pps_at = out.windows(5).position(|w| w == [0, 0, 0, 1, 0x68]).unwrap();
        // Undo emulation prevention (num_units_in_tick 1 needs it).
        let (mut sps, mut zeros) = (Vec::new(), 0);
        for &b in &out[5..pps_at] {
            if zeros >= 2 && b == 3 {
                zeros = 0;
                continue;
            }
            sps.push(b);
            zeros = if b == 0 { zeros + 1 } else { 0 };
        }
        assert!(sps.len() < pps_at - 5);
        let mut r = Reader { bytes: &sps, pos: 0 };
        assert_eq!((r.u(8), r.u(8), r.u(8)), (100, 0, 41));
        assert_eq!((r.ue(), r.ue(), r.ue(), r.ue()), (0, 1, 0, 0));
        assert_eq!((r.bit(), r.bit()), (0, 0));
        assert_eq!(r.ue(), 12); // log2_max_frame_num_minus4
        assert_eq!((r.ue(), r.ue(), r.bit()), (2, 1, 0));
        assert_eq!((r.ue(), r.ue()), (119, 67)); // 120x68 macroblocks
        assert_eq!((r.bit(), r.bit(), r.bit()), (1, 1, 1));
        assert_eq!((r.ue(), r.ue(), r.ue(), r.ue()), (0, 1, 0, 5)); // (1920-1918)/2, (1088-1078)/2
        assert_eq!(r.bit(), 1); // VUI
        assert_eq!((r.bit(), r.bit(), r.bit(), r.bit(), r.bit()), (0, 0, 0, 0, 1));
        assert_eq!((r.u(32), r.u(32), r.bit()), (1, 60, 1));
    }
}
