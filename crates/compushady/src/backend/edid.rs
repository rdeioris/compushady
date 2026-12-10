//! What a display's EDID says about HDR: the HDR static metadata and colorimetry data blocks
//! of its CTA-861 extensions. Used by the KMS swapchain (the connector's `EDID` property) and
//! by Vulkan swapchains on Linux (`/sys/class/drm`), where no window system call describes
//! the display.

use crate::types::DisplayInfo;

/// The HDR capabilities a display declares.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EdidHdr {
    /// Takes the SMPTE ST 2084 (PQ) transfer function: HDR10.
    pub pq: bool,
    /// Takes BT.2020 RGB colorimetry.
    pub bt2020_rgb: bool,
    /// "Desired content" luminances, in nits; `None` when the display leaves them out.
    pub max_luminance: Option<f32>,
    pub max_frame_average_luminance: Option<f32>,
    pub min_luminance: Option<f32>,
}

impl EdidHdr {
    /// The luminances as a `DisplayInfo`; `hdr` is the caller's to say.
    pub fn display_info(&self, hdr: bool) -> DisplayInfo {
        DisplayInfo {
            hdr,
            max_luminance: self.max_luminance,
            max_full_frame_luminance: self.max_frame_average_luminance,
            min_luminance: self.min_luminance,
            sdr_white: None,
            edr_headroom: None,
        }
    }
}

const CTA_EXTENSION: u8 = 0x02;
const EXTENDED_TAG: u8 = 7;
const EXTENDED_COLORIMETRY: u8 = 5;
const EXTENDED_HDR_STATIC_METADATA: u8 = 6;

/// `None` when `edid` is not an EDID; a display without HDR blocks is the default (nothing
/// declared).
pub fn parse(edid: &[u8]) -> Option<EdidHdr> {
    if edid.len() < 128 || edid[..8] != [0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00] {
        return None;
    }
    let mut out = EdidHdr::default();
    for block in edid.chunks_exact(128).skip(1).filter(|b| b[0] == CTA_EXTENSION && b[1] >= 3) {
        // Data blocks run from byte 4 to where the detailed timings start.
        let end = (block[2] as usize).min(127);
        let mut at = 4;
        while at < end {
            let (tag, len) = (block[at] >> 5, (block[at] & 0x1F) as usize);
            let Some(payload) = block.get(at + 1..at + 1 + len).filter(|_| at + 1 + len <= end) else { break };
            at += 1 + len;
            if tag != EXTENDED_TAG || payload.is_empty() {
                continue;
            }
            match payload[0] {
                EXTENDED_COLORIMETRY if payload.len() >= 2 => out.bt2020_rgb |= payload[1] & 0x80 != 0,
                EXTENDED_HDR_STATIC_METADATA if payload.len() >= 3 => {
                    out.pq |= payload[1] & 0x04 != 0;
                    // 0: not given
                    let coded = |i: usize| payload.get(i).copied().filter(|v| *v != 0);
                    let nits = |v: u8| 50.0 * 2f32.powf(v as f32 / 32.0);
                    out.max_luminance = coded(3).map(nits).or(out.max_luminance);
                    out.max_frame_average_luminance = coded(4).map(nits).or(out.max_frame_average_luminance);
                    // a fraction of the maximum
                    if let (Some(max), Some(v)) = (out.max_luminance, coded(5)) {
                        out.min_luminance = Some(max * (v as f32 / 255.0).powi(2) / 100.0);
                    }
                }
                _ => {}
            }
        }
    }
    Some(out)
}

/// The EDID of the only connected display, from sysfs (readable by anyone, whoever drives the
/// display). `None` with no display, with several (nothing says which one a window is on) or
/// when the display has no readable EDID.
#[cfg(target_os = "linux")]
pub fn sole_display() -> Option<EdidHdr> {
    let mut connected = std::fs::read_dir("/sys/class/drm").ok()?.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| {
        std::fs::read_to_string(p.join("status")).is_ok_and(|s| s.trim() == "connected")
    });
    let (only, more) = (connected.next()?, connected.next());
    if more.is_some() {
        return None;
    }
    parse(&std::fs::read(only.join("edid")).ok()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A base block and one CTA-861.3 extension holding `blocks`.
    fn edid(blocks: &[&[u8]]) -> Vec<u8> {
        let mut out = vec![0u8; 256];
        out[..8].copy_from_slice(&[0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
        out[126] = 1;
        out[128] = CTA_EXTENSION;
        out[129] = 3;
        let mut at = 132;
        for b in blocks {
            out[at..at + b.len()].copy_from_slice(b);
            at += b.len();
        }
        out[130] = (at - 128) as u8;
        out
    }

    #[test]
    fn hdr_blocks() {
        // a video block to skip, colorimetry with BT.2020 RGB, HDR static metadata: SDR + PQ,
        // type 1, max 96 (400 nits), average 64 (200 nits), min 128
        let e = edid(&[&[0x41, 0x10], &[0xE3, 0x05, 0xC0, 0x00], &[0xE6, 0x06, 0x05, 0x01, 96, 64, 128]]);
        let hdr = parse(&e).unwrap();
        assert!(hdr.pq && hdr.bt2020_rgb);
        assert_eq!(hdr.max_luminance, Some(400.0));
        assert_eq!(hdr.max_frame_average_luminance, Some(200.0));
        let min = hdr.min_luminance.unwrap();
        assert!((min - 400.0 * (128.0f32 / 255.0).powi(2) / 100.0).abs() < 1e-4, "{min}");
        let info = hdr.display_info(true);
        assert!(info.hdr && info.max_luminance == Some(400.0) && info.max_full_frame_luminance == Some(200.0) && info.sdr_white.is_none());
    }

    #[test]
    fn short_and_missing_blocks() {
        // the three-byte form: transfer functions only (HLG and SDR, no PQ)
        let hdr = parse(&edid(&[&[0xE3, 0x06, 0x09, 0x01]])).unwrap();
        assert_eq!(hdr, EdidHdr::default());
        // PQ without luminances
        let hdr = parse(&edid(&[&[0xE3, 0x06, 0x04, 0x01]])).unwrap();
        assert!(hdr.pq && !hdr.bt2020_rgb && hdr.max_luminance.is_none() && hdr.min_luminance.is_none());
        // an SDR display, and a base block alone
        assert_eq!(parse(&edid(&[])), Some(EdidHdr::default()));
        assert_eq!(parse(&edid(&[])[..128]), Some(EdidHdr::default()));
    }

    #[test]
    fn not_an_edid() {
        assert_eq!(parse(&[]), None);
        assert_eq!(parse(&[0u8; 256]), None);
        // a block that claims more bytes than the extension has ends the walk
        let mut e = edid(&[&[0xE6, 0x06, 0x05, 0x01, 96, 64, 128]]);
        e[130] = 135 - 128;
        assert_eq!(parse(&e), Some(EdidHdr::default()));
    }
}
