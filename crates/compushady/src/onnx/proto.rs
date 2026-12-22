//! The protobuf wire format, and the ONNX messages we read (onnx.proto3 field numbers).

use crate::{Error, Result};

fn malformed(what: &str) -> Error {
    Error::Value(format!("malformed ONNX file: {what}"))
}

pub(crate) enum Field<'a> {
    Varint(u64),
    Fixed64(u64),
    Bytes(&'a [u8]),
    Fixed32(u32),
}

/// The fields of one message, in file order.
pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    fn varint(&mut self) -> Result<u64> {
        let mut value = 0u64;
        for shift in (0..64).step_by(7) {
            let byte = *self
                .data
                .get(self.pos)
                .ok_or_else(|| malformed("truncated varint"))?;
            self.pos += 1;
            value |= u64::from(byte & 0x7F) << shift;
            if byte & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(malformed("varint longer than 10 bytes"))
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .filter(|end| *end <= self.data.len())
            .ok_or_else(|| malformed("truncated field"))?;
        let bytes = &self.data[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    /// The next field number and value; `None` at the end of the message.
    pub(crate) fn next(&mut self) -> Result<Option<(u32, Field<'a>)>> {
        if self.pos >= self.data.len() {
            return Ok(None);
        }
        let key = self.varint()?;
        let number = (key >> 3) as u32;
        let field = match key & 7 {
            0 => Field::Varint(self.varint()?),
            1 => Field::Fixed64(u64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            2 => {
                let len = usize::try_from(self.varint()?).map_err(|_| malformed("field length"))?;
                Field::Bytes(self.take(len)?)
            }
            5 => Field::Fixed32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            other => return Err(malformed(&format!("wire type {other}"))),
        };
        Ok(Some((number, field)))
    }
}

/// The values of a packed repeated varint field.
pub(crate) fn varints(data: &[u8]) -> Result<Vec<u64>> {
    let mut reader = Reader::new(data);
    let mut values = Vec::new();
    while reader.pos < data.len() {
        values.push(reader.varint()?);
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_every_wire_type() {
        // field 1 varint 300, field 2 bytes "hi", field 3 fixed32 1.5f32, field 4 fixed64 7
        let mut data = vec![0x08, 0xAC, 0x02, 0x12, 0x02, b'h', b'i', 0x1D];
        data.extend_from_slice(&1.5f32.to_le_bytes());
        data.push(0x21);
        data.extend_from_slice(&7u64.to_le_bytes());
        let mut reader = Reader::new(&data);
        assert!(matches!(
            reader.next().unwrap(),
            Some((1, Field::Varint(300)))
        ));
        assert!(matches!(
            reader.next().unwrap(),
            Some((2, Field::Bytes(b"hi")))
        ));
        assert!(
            matches!(reader.next().unwrap(), Some((3, Field::Fixed32(bits))) if f32::from_bits(bits) == 1.5)
        );
        assert!(matches!(
            reader.next().unwrap(),
            Some((4, Field::Fixed64(7)))
        ));
        assert!(reader.next().unwrap().is_none());
    }

    #[test]
    fn truncated_input_is_an_error() {
        assert!(Reader::new(&[0x12, 0x05, b'h']).next().is_err());
        assert!(Reader::new(&[0x08, 0x80]).next().is_err());
    }

    #[test]
    fn a_length_beyond_the_input_is_an_error() {
        assert!(
            Reader::new(&[0x12, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F])
                .next()
                .is_err()
        );
    }

    #[test]
    fn packed_varints() {
        assert_eq!(varints(&[0x01, 0xAC, 0x02, 0x00]).unwrap(), vec![1, 300, 0]);
    }
}
