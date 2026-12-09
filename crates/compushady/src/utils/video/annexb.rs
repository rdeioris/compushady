/// The NAL units of an Annex B byte stream, start codes removed. A NAL unit never ends with a
/// zero byte, so trailing zeros (the next 4-byte start code's first byte) are dropped.
pub(crate) fn nal_units(data: &[u8]) -> Vec<&[u8]> {
    let mut units = Vec::new();
    let mut start = None;
    let mut i = 0;
    while i + 2 < data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            if let Some(s) = start {
                units.push(trim(&data[s..i]));
            }
            i += 3;
            start = Some(i);
        } else {
            i += 1;
        }
    }
    if let Some(s) = start {
        units.push(trim(&data[s.min(data.len())..]));
    }
    units.retain(|u| !u.is_empty());
    units
}

fn trim(unit: &[u8]) -> &[u8] {
    let end = unit.iter().rposition(|b| *b != 0).map_or(0, |p| p + 1);
    &unit[..end]
}

/// `nal_unit_type` (7 SPS, 8 PPS, 9 AUD, 5 IDR slice, 1 non-IDR slice).
pub(crate) fn nal_type(unit: &[u8]) -> u8 {
    unit[0] & 0x1f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_on_3_and_4_byte_start_codes() {
        let s = [0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 1, 0x65, 4, 5, 0, 0];
        assert_eq!(nal_units(&s), vec![&[0x67, 1, 2][..], &[0x68, 3][..], &[0x65, 4, 5][..]]);
        assert_eq!(nal_type(&[0x65, 4]), 5);
        assert!(nal_units(&[1, 2, 3]).is_empty());
    }
}
