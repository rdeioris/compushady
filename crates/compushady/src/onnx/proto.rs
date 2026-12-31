//! The protobuf wire format, and the ONNX messages we read (onnx.proto3 field numbers).

use std::borrow::Cow;
use std::collections::HashMap;

use super::ElementType;
use super::value::{Array, element_size};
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

fn text(bytes: &[u8]) -> Result<&str> {
    std::str::from_utf8(bytes).map_err(|_| malformed("a name is not UTF-8"))
}

/// A repeated integer field arrives packed (one `Bytes`) or as one varint per element.
fn push_ints(into: &mut Vec<i64>, field: Field) -> Result<()> {
    match field {
        Field::Varint(v) => into.push(v as i64),
        Field::Bytes(b) => into.extend(varints(b)?.into_iter().map(|v| v as i64)),
        _ => return Err(malformed("an integer field has the wrong wire type")),
    }
    Ok(())
}

fn push_floats(into: &mut Vec<f32>, field: Field) -> Result<()> {
    match field {
        Field::Fixed32(bits) => into.push(f32::from_bits(bits)),
        Field::Bytes(b) if b.len() % 4 == 0 => {
            into.extend(b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)))
        }
        _ => return Err(malformed("a float field has the wrong wire type")),
    }
    Ok(())
}

pub(crate) const FLOAT: i32 = 1;
pub(crate) const INT32: i32 = 6;
pub(crate) const INT64: i32 = 7;
pub(crate) const BOOL: i32 = 9;
pub(crate) const UINT32: i32 = 12;
pub(crate) const UINT64: i32 = 13;

#[derive(Default)]
pub(crate) struct TensorProto<'a> {
    pub name: &'a str,
    pub dims: Vec<i64>,
    pub data_type: i32,
    raw: &'a [u8],
    floats: Vec<f32>,
    int32s: Vec<i64>,
    int64s: Vec<i64>,
    /// Of uint32 and uint64, the bits of each.
    uint64s: Vec<i64>,
    doubles: Vec<f64>,
    strings: Vec<&'a [u8]>,
    pub external: bool,
}

impl<'a> TensorProto<'a> {
    /// An array as a tensor of a file; `None` for one of strings.
    pub(crate) fn of(name: &'a str, array: &'a Array) -> Option<TensorProto<'a>> {
        Some(TensorProto {
            name,
            dims: array.shape().iter().map(|d| *d as i64).collect(),
            data_type: array.element_type().to_onnx(),
            raw: array.bytes()?,
            ..Default::default()
        })
    }
}

impl TensorProto<'_> {
    /// About the bytes of its [`array`](Self::array), and never fewer.
    pub(crate) fn stored(&self) -> usize {
        let strings: usize = self
            .strings
            .iter()
            .map(|s| size_of::<String>() + s.len())
            .sum();
        let words = self.int32s.len() + self.int64s.len() + self.uint64s.len() + self.doubles.len();
        self.raw.len() + self.floats.len() * 4 + words * 8 + strings
    }

    /// The number of elements; a negative or overflowing dimension is an error, not a wrapped size.
    fn count(&self) -> Result<usize> {
        let mut count = 1usize;
        for d in &self.dims {
            let d = usize::try_from(*d).map_err(|_| malformed("a tensor dimension is negative"))?;
            count = count
                .checked_mul(d)
                .ok_or_else(|| malformed("a tensor is too large"))?;
        }
        Ok(count)
    }

    /// The tensor as it is, of any type but those of less than a byte.
    pub(crate) fn array(&self) -> Result<Array> {
        if self.external {
            return Err(Error::Unsupported(format!(
                "ONNX tensor {:?}: weights in external data files",
                self.name
            )));
        }
        let shape: Vec<usize> = (self.dims.iter())
            .map(|d| usize::try_from(*d).map_err(|_| malformed("a tensor dimension is negative")))
            .collect::<Result<_>>()?;
        let element_type = ElementType::from_onnx(self.data_type);
        // Those of 2 and 4 bits are packed in both storages, those of 6 in raw_data alone.
        let packed = matches!(element_type, ElementType::Other(21 | 22 | 23 | 25..=28));
        if packed || (element_type != ElementType::String && element_size(element_type).is_none()) {
            return Err(Error::Unsupported(format!(
                "ONNX tensor {:?}: element type {element_type}",
                self.name
            )));
        }
        // Each Vec of elements is made as long as it gets: the memory of a run is counted by it.
        if element_type == ElementType::String {
            let mut strings = Vec::with_capacity(self.strings.len());
            for s in &self.strings {
                strings.push(text(s)?.to_string());
            }
            return Array::from_strings(&shape, strings);
        }
        if !self.raw.is_empty() {
            return Array::from_bytes(element_type, &shape, self.raw.to_vec());
        }
        // A field holds the types that fit it, each number by its low bytes.
        fn low(values: &[i64], size: usize) -> Vec<u8> {
            let mut bytes = Vec::with_capacity(values.len() * size);
            bytes.extend(
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes().into_iter().take(size)),
            );
            bytes
        }
        let size = element_size(element_type).unwrap_or(1);
        let bytes = match element_type {
            ElementType::Float32 | ElementType::Other(14) => {
                let floats = self.floats.iter().map(|v| v.to_le_bytes());
                floats.collect::<Vec<_>>().into_flattened()
            }
            ElementType::Float64 | ElementType::Other(15) => {
                let doubles = self.doubles.iter().map(|v| v.to_le_bytes());
                doubles.collect::<Vec<_>>().into_flattened()
            }
            ElementType::Int64 => low(&self.int64s, size),
            ElementType::Uint32 | ElementType::Uint64 => low(&self.uint64s, size),
            _ => low(&self.int32s, size),
        };
        Array::from_bytes(element_type, &shape, bytes)
    }

    pub(crate) fn f32s(&self) -> Result<Vec<f32>> {
        if self.data_type != FLOAT {
            return Err(Error::Value(format!(
                "ONNX tensor {:?} is not 32-bit float (data type {})",
                self.name, self.data_type
            )));
        }
        let values = if self.raw.is_empty() {
            self.floats.clone()
        } else {
            self.raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        };
        if values.len() != self.count()? {
            return Err(malformed(&format!(
                "tensor {:?} holds {} values for shape {:?}",
                self.name,
                values.len(),
                self.dims
            )));
        }
        Ok(values)
    }

    pub(crate) fn bools(&self) -> Result<Vec<bool>> {
        if self.data_type != BOOL {
            return Err(Error::Value(format!(
                "ONNX tensor {:?} is not a boolean tensor (data type {})",
                self.name, self.data_type
            )));
        }
        // One byte per element, or one int32_data entry.
        let values: Vec<bool> = if self.raw.is_empty() {
            self.int32s.iter().map(|v| *v != 0).collect()
        } else {
            self.raw.iter().map(|v| *v != 0).collect()
        };
        if values.len() != self.count()? {
            return Err(malformed(&format!(
                "tensor {:?} holds {} values for shape {:?}",
                self.name,
                values.len(),
                self.dims
            )));
        }
        Ok(values)
    }

    pub(crate) fn i64s(&self) -> Result<Vec<i64>> {
        let values: Vec<i64> = match (self.data_type, self.raw.is_empty()) {
            (INT64, true) => self.int64s.clone(),
            (INT64, false) => self
                .raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect(),
            (INT32, true) => self.int32s.clone(),
            (INT32, false) => self
                .raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i64::from(i32::from_le_bytes(*c)))
                .collect(),
            _ => {
                return Err(Error::Value(format!(
                    "ONNX tensor {:?} is not an integer tensor (data type {})",
                    self.name, self.data_type
                )));
            }
        };
        if values.len() != self.count()? {
            return Err(malformed(&format!(
                "tensor {:?} holds {} values for shape {:?}",
                self.name,
                values.len(),
                self.dims
            )));
        }
        Ok(values)
    }

    pub(crate) fn u64s(&self) -> Result<Vec<u64>> {
        let values: Vec<u64> = match (self.data_type, self.raw.is_empty()) {
            (UINT32 | UINT64, true) => self.uint64s.iter().map(|v| *v as u64).collect(),
            (UINT64, false) => self
                .raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| u64::from_le_bytes(*c))
                .collect(),
            (UINT32, false) => self
                .raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u64::from(u32::from_le_bytes(*c)))
                .collect(),
            _ => {
                return Err(Error::Value(format!(
                    "ONNX tensor {:?} is not an unsigned integer tensor (data type {})",
                    self.name, self.data_type
                )));
            }
        };
        if values.len() != self.count()? {
            return Err(malformed(&format!(
                "tensor {:?} holds {} values for shape {:?}",
                self.name,
                values.len(),
                self.dims
            )));
        }
        Ok(values)
    }
}

pub(crate) fn parse_tensor(data: &[u8]) -> Result<TensorProto<'_>> {
    let mut t = TensorProto::default();
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, f) => push_ints(&mut t.dims, f)?,
            (2, Field::Varint(v)) => t.data_type = v as i32,
            (4, f) => push_floats(&mut t.floats, f)?,
            (5, f) => push_ints(&mut t.int32s, f)?,
            (6, Field::Bytes(b)) => t.strings.push(b),
            (7, f) => push_ints(&mut t.int64s, f)?,
            (10, Field::Fixed64(bits)) => t.doubles.push(f64::from_bits(bits)),
            (10, Field::Bytes(b)) if b.len() % 8 == 0 => t
                .doubles
                .extend(b.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c))),
            (8, Field::Bytes(b)) => t.name = text(b)?,
            (9, Field::Bytes(b)) => t.raw = b,
            (11, f) => push_ints(&mut t.uint64s, f)?,
            (13, _) => t.external = true,
            (14, Field::Varint(1)) => t.external = true,
            _ => {}
        }
    }
    Ok(t)
}

/// The types of an attribute (AttributeProto.AttributeType) that we read.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(i32)]
pub(crate) enum AttributeType {
    Float = 1,
    Int = 2,
    String = 3,
    Tensor = 4,
    Graph = 5,
    Floats = 6,
    Ints = 7,
}

#[derive(Default)]
pub(crate) struct AttributeProto<'a> {
    pub name: &'a str,
    /// An `AttributeType` or another number; 0 when the file (IR version 1) does not give it.
    pub kind: i32,
    pub f: f32,
    pub i: i64,
    pub t: Option<TensorProto<'a>>,
    pub g: Option<Box<GraphProto<'a>>>,
    pub floats: Vec<f32>,
    pub ints: Vec<i64>,
    pub s: &'a [u8],
    /// In a function: the attribute of the call that this one is, if the name is not empty.
    pub reference: &'a str,
}

/// The most graphs that are attributes of nodes in one another. What reads and runs them calls
/// itself for each.
pub(crate) const MOST_GRAPHS: usize = 64;

pub(crate) fn too_many_graphs() -> Error {
    Error::Unsupported(format!(
        "ONNX graphs inside of one another more than {MOST_GRAPHS} deep"
    ))
}

/// `depth`: how many graphs that are attributes the node is in.
fn parse_attribute(data: &[u8], depth: usize) -> Result<AttributeProto<'_>> {
    let mut a = AttributeProto::default();
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(b)) => a.name = text(b)?,
            (2, Field::Fixed32(bits)) => a.f = f32::from_bits(bits),
            (3, Field::Varint(v)) => a.i = v as i64,
            (4, Field::Bytes(b)) => a.s = b,
            (5, Field::Bytes(b)) => a.t = Some(parse_tensor(b)?),
            (6, Field::Bytes(_)) if depth == MOST_GRAPHS => return Err(too_many_graphs()),
            (6, Field::Bytes(b)) => a.g = Some(Box::new(parse_graph(b, depth + 1)?)),
            (7, f) => push_floats(&mut a.floats, f)?,
            (8, f) => push_ints(&mut a.ints, f)?,
            (20, Field::Varint(v)) => a.kind = v as i32,
            (21, Field::Bytes(b)) => a.reference = text(b)?,
            _ => {}
        }
    }
    Ok(a)
}

#[derive(Default)]
pub(crate) struct NodeProto<'a> {
    pub inputs: Vec<&'a str>,
    pub outputs: Vec<&'a str>,
    /// ONNX lets a node have none: it is then `<operator>:<first output>`, so that errors and
    /// labels name something.
    pub name: Cow<'a, str>,
    pub op_type: &'a str,
    pub domain: &'a str,
    /// Which of the functions of this name and domain it calls.
    pub overload: &'a str,
    pub attributes: Vec<AttributeProto<'a>>,
}

/// The domain, the name and the overload of a function.
pub(crate) type FunctionId<'a> = (&'a str, &'a str, &'a str);

fn function_id<'a>(domain: &'a str, name: &'a str, overload: &'a str) -> FunctionId<'a> {
    let domain = if is_default(domain) { "" } else { domain };
    (domain, name, overload)
}

impl<'a> NodeProto<'a> {
    /// The function that it calls, if the model has that one.
    pub(crate) fn calls(&self) -> FunctionId<'a> {
        function_id(self.domain, self.op_type, self.overload)
    }
}

fn parse_node(data: &[u8], depth: usize) -> Result<NodeProto<'_>> {
    let mut n = NodeProto::default();
    // Too many graphs. The name and the operator of the node can come after them.
    let mut refused = None;
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(b)) => n.inputs.push(text(b)?),
            (2, Field::Bytes(b)) => n.outputs.push(text(b)?),
            (3, Field::Bytes(b)) => n.name = text(b)?.into(),
            (4, Field::Bytes(b)) => n.op_type = text(b)?,
            (5, Field::Bytes(b)) if refused.is_none() => match parse_attribute(b, depth) {
                Ok(attribute) => n.attributes.push(attribute),
                Err(error @ Error::Unsupported(_)) => refused = Some(error),
                Err(error) => return Err(error),
            },
            (7, Field::Bytes(b)) => n.domain = text(b)?,
            (8, Field::Bytes(b)) => n.overload = text(b)?,
            _ => {}
        }
    }
    if n.name.is_empty() {
        let output = n.outputs.iter().find(|name| !name.is_empty());
        n.name = format!("{}:{}", n.op_type, output.unwrap_or(&"")).into();
    }
    match refused {
        Some(error) => Err(super::runner::at_node(error, &n.name, n.op_type)),
        None => Ok(n),
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum DimProto<'a> {
    Value(i64),
    Param(&'a str),
    Unknown,
}

#[derive(Default)]
pub(crate) struct ValueInfoProto<'a> {
    pub name: &'a str,
    pub elem_type: i32,
    /// `None` when the file gives no shape: not even the rank is known, unlike a scalar's.
    pub dims: Option<Vec<DimProto<'a>>>,
}

/// The message at `path` (nested field numbers) inside `data`, if present.
fn nested<'a>(mut data: &'a [u8], path: &[u32]) -> Result<Option<&'a [u8]>> {
    'path: for wanted in path {
        let mut reader = Reader::new(data);
        while let Some((number, field)) = reader.next()? {
            if let (true, Field::Bytes(b)) = (number == *wanted, field) {
                data = b;
                continue 'path;
            }
        }
        return Ok(None);
    }
    Ok(Some(data))
}

fn parse_value_info(data: &[u8]) -> Result<ValueInfoProto<'_>> {
    let mut v = ValueInfoProto::default();
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(b)) => v.name = text(b)?,
            // TypeProto.tensor_type = 1
            (2, Field::Bytes(ty)) => {
                let Some(tensor) = nested(ty, &[1])? else {
                    continue;
                };
                let mut tensor_reader = Reader::new(tensor);
                while let Some((number, field)) = tensor_reader.next()? {
                    match (number, field) {
                        (1, Field::Varint(e)) => v.elem_type = e as i32,
                        // TensorShapeProto.dim = 1
                        (2, Field::Bytes(shape)) => {
                            let dims = v.dims.insert(Vec::new());
                            let mut shape_reader = Reader::new(shape);
                            while let Some((1, Field::Bytes(dim))) = shape_reader.next()? {
                                let mut d = DimProto::Unknown;
                                let mut dim_reader = Reader::new(dim);
                                while let Some((number, field)) = dim_reader.next()? {
                                    match (number, field) {
                                        (1, Field::Varint(value)) => {
                                            d = DimProto::Value(value as i64)
                                        }
                                        (2, Field::Bytes(param)) => {
                                            d = DimProto::Param(text(param)?)
                                        }
                                        _ => {}
                                    }
                                }
                                dims.push(d);
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    Ok(v)
}

#[derive(Default)]
pub(crate) struct GraphProto<'a> {
    pub nodes: Vec<NodeProto<'a>>,
    pub initializers: Vec<TensorProto<'a>>,
    pub inputs: Vec<ValueInfoProto<'a>>,
    pub outputs: Vec<ValueInfoProto<'a>>,
    /// It has sparse initializers, which we do not read.
    pub sparse: bool,
}

fn parse_graph(data: &[u8], depth: usize) -> Result<GraphProto<'_>> {
    let mut g = GraphProto::default();
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(b)) => g.nodes.push(parse_node(b, depth)?),
            (5, Field::Bytes(b)) => g.initializers.push(parse_tensor(b)?),
            (11, Field::Bytes(b)) => g.inputs.push(parse_value_info(b)?),
            (12, Field::Bytes(b)) => g.outputs.push(parse_value_info(b)?),
            (15, Field::Bytes(_)) => g.sparse = true,
            _ => {}
        }
    }
    Ok(g)
}

/// An operator that the file itself defines, by nodes.
#[derive(Default)]
pub(crate) struct FunctionProto<'a> {
    pub name: &'a str,
    pub domain: &'a str,
    pub overload: &'a str,
    pub inputs: Vec<&'a str>,
    pub outputs: Vec<&'a str>,
    /// The names of the attributes without a default.
    pub attributes: Vec<&'a str>,
    /// The other attributes.
    pub defaults: Vec<AttributeProto<'a>>,
    pub nodes: Vec<NodeProto<'a>>,
    /// The version of the default operator set, if it gives one.
    pub opset: Option<i64>,
}

impl<'a> FunctionProto<'a> {
    pub(crate) fn id(&self) -> FunctionId<'a> {
        function_id(self.domain, self.name, self.overload)
    }
}

fn parse_function(data: &[u8]) -> Result<FunctionProto<'_>> {
    let mut f = FunctionProto::default();
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(b)) => f.name = text(b)?,
            (4, Field::Bytes(b)) => f.inputs.push(text(b)?),
            (5, Field::Bytes(b)) => f.outputs.push(text(b)?),
            (6, Field::Bytes(b)) => f.attributes.push(text(b)?),
            (7, Field::Bytes(b)) => f.nodes.push(parse_node(b, 0)?),
            (9, Field::Bytes(b)) => {
                let (domain, version) = parse_opset(b)?;
                if is_default(domain) {
                    f.opset = Some(version);
                }
            }
            (10, Field::Bytes(b)) => f.domain = text(b)?,
            (11, Field::Bytes(b)) => f.defaults.push(parse_attribute(b, 0)?),
            (13, Field::Bytes(b)) => f.overload = text(b)?,
            _ => {}
        }
    }
    Ok(f)
}

/// A domain and its version.
fn parse_opset(data: &[u8]) -> Result<(&str, i64)> {
    let (mut domain, mut version) = ("", 0);
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (1, Field::Bytes(d)) => domain = text(d)?,
            (2, Field::Varint(v)) => version = v as i64,
            _ => {}
        }
    }
    Ok((domain, version))
}

pub(crate) struct ModelProto<'a> {
    /// The version of the default (`""` or `ai.onnx`) operator set.
    pub opset: i64,
    /// The versions of the other operator domains, the first one given of each.
    pub domains: HashMap<&'a str, i64>,
    /// Inputs of booleans are taken, as buffers of the floats 1 and 0. No file says so.
    pub masks: bool,
    pub functions: Vec<FunctionProto<'a>>,
    pub graph: GraphProto<'a>,
}

impl ModelProto<'_> {
    /// The operator of a node, with its domain before it unless that is the default one and its
    /// overload after it if it has one, and the version of its operator set (0 when the file does
    /// not give it).
    pub(crate) fn operator(&self, node: &NodeProto) -> (String, i64) {
        let overload = match node.overload {
            "" => String::new(),
            overload => format!(":{overload}"),
        };
        if is_default(node.domain) {
            return (format!("{}{overload}", node.op_type), self.opset);
        }
        let version = self.domains.get(node.domain);
        (
            format!("{}.{}{overload}", node.domain, node.op_type),
            version.copied().unwrap_or(0),
        )
    }
}

/// ONNX's own operators have two names for their domain.
pub(crate) fn is_default(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

pub(crate) fn parse_model(data: &[u8]) -> Result<ModelProto<'_>> {
    let mut opset = 0;
    let mut domains = HashMap::new();
    let mut functions = Vec::new();
    let mut graph = None;
    let mut reader = Reader::new(data);
    while let Some((number, field)) = reader.next()? {
        match (number, field) {
            (7, Field::Bytes(b)) => graph = Some(parse_graph(b, 0)?),
            (8, Field::Bytes(b)) => {
                let (domain, version) = parse_opset(b)?;
                if is_default(domain) {
                    opset = version;
                } else {
                    domains.entry(domain).or_insert(version);
                }
            }
            (25, Field::Bytes(b)) => functions.push(parse_function(b)?),
            _ => {}
        }
    }
    let graph = graph.ok_or_else(|| malformed("no graph"))?;
    if opset == 0 {
        return Err(malformed("no version of the default operator set"));
    }
    Ok(ModelProto {
        opset,
        domains,
        masks: false,
        functions,
        graph,
    })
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

    use crate::onnx::testing::{Attr, ModelBuilder};

    #[test]
    fn parses_a_model() {
        let mut b = ModelBuilder::new(12);
        b.input("x", &[-1, 3, 4, 4]).output("y", &[-1, 2, 4, 4]);
        b.floats("w", &[2, 3, 1, 1], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        b.ints("shape", &[2], &[1, -1]);
        b.node(
            "Conv",
            &["x", "w"],
            &["y"],
            &[
                Attr::Ints("pads", &[0, 0, 0, 0]),
                Attr::Int("group", 1),
                Attr::Float("alpha", 0.5),
                Attr::Str("auto_pad", "NOTSET"),
            ],
        );
        let bytes = b.build();
        let model = parse_model(&bytes).unwrap();
        assert_eq!(model.opset, 12);
        let graph = &model.graph;
        assert_eq!(graph.inputs[0].name, "x");
        assert!(matches!(
            graph.inputs[0].dims.as_deref(),
            Some([
                DimProto::Param("N"),
                DimProto::Value(3),
                DimProto::Value(4),
                DimProto::Value(4)
            ])
        ));
        assert_eq!(graph.outputs[0].name, "y");
        let w = &graph.initializers[0];
        assert_eq!(
            (w.name, &w.dims[..], w.data_type),
            ("w", &[2i64, 3, 1, 1][..], 1)
        );
        assert_eq!(w.f32s().unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(graph.initializers[1].i64s().unwrap(), vec![1, -1]);
        let node = &graph.nodes[0];
        assert_eq!(
            (
                node.op_type,
                &*node.name,
                &node.inputs[..],
                &node.outputs[..]
            ),
            ("Conv", "Conv_y", &["x", "w"][..], &["y"][..])
        );
        assert_eq!(node.attributes[0].ints, vec![0, 0, 0, 0]);
        assert_eq!(node.attributes[1].i, 1);
        assert_eq!(node.attributes[2].f, 0.5);
        assert_eq!(node.attributes[3].s, b"NOTSET");
    }

    #[test]
    fn typed_tensor_fields() {
        // TensorProto with float_data (field 4, packed) instead of raw_data.
        let mut t = vec![0x08, 0x02, 0x10, 0x01, 0x22, 0x08];
        t.extend_from_slice(&1.0f32.to_le_bytes());
        t.extend_from_slice(&2.0f32.to_le_bytes());
        assert_eq!(parse_tensor(&t).unwrap().f32s().unwrap(), vec![1.0, 2.0]);
    }

    #[test]
    fn typed_fields_take_no_more_than_their_elements() {
        let tensor = |data_type| TensorProto {
            dims: vec![1000],
            data_type,
            floats: vec![0.0; 1000],
            doubles: vec![0.0; 1000],
            int32s: vec![0; 1000],
            int64s: vec![0; 1000],
            uint64s: vec![0; 1000],
            strings: vec![b"a"; 1000],
            ..Default::default()
        };
        // float, double, float16, int64, uint32 and string.
        for data_type in [1, 11, 10, 7, 12, 8] {
            let made = tensor(data_type).array().unwrap();
            assert!(made.spare() < 8, "{data_type}: {}", made.spare());
        }
    }

    #[test]
    fn typed_booleans() {
        // dims [2], data_type BOOL, int32_data (field 5, packed).
        let t = [0x08, 0x02, 0x10, 0x09, 0x2A, 0x02, 0x00, 0x01];
        assert_eq!(parse_tensor(&t).unwrap().bools().unwrap(), [false, true]);
        // One value short of the shape.
        let t = [0x08, 0x02, 0x10, 0x09, 0x2A, 0x01, 0x00];
        assert!(parse_tensor(&t).unwrap().bools().is_err());
    }

    #[test]
    fn typed_unsigned_integers() {
        // dims [2], data_type UINT32 or UINT64, uint64_data (field 11, packed).
        for data_type in [12, 13] {
            let t = [0x08, 0x02, 0x10, data_type, 0x5A, 0x03, 0x05, 0x80, 0x01];
            assert_eq!(parse_tensor(&t).unwrap().u64s().unwrap(), [5, 128]);
            assert!(parse_tensor(&t).unwrap().i64s().is_err());
            // One value short of the shape.
            let t = [0x08, 0x02, 0x10, data_type, 0x5A, 0x01, 0x05];
            assert!(parse_tensor(&t).unwrap().u64s().is_err());
        }
    }

    #[test]
    fn floats_of_6_bits_are_unsupported() {
        for data_type in [27, 28] {
            // dims [2], int32_data: one element in each entry, unlike in raw_data.
            let t = [0x08, 0x02, 0x10, data_type, 0x2A, 0x02, 0x21, 0x3F];
            let error = parse_tensor(&t).unwrap().array().unwrap_err();
            assert!(matches!(error, Error::Unsupported(_)), "{error}");
        }
    }

    #[test]
    fn a_negative_dimension_is_an_error() {
        let mut b = ModelBuilder::new(12);
        b.floats("w", &[-1], &[]);
        let bytes = b.build();
        let model = parse_model(&bytes).unwrap();
        assert!(model.graph.initializers[0].f32s().is_err());
    }

    #[test]
    fn the_version_of_a_domain_is_the_first_one_given() {
        let mut b = crate::onnx::testing::ModelBuilder::new(13);
        b.domain_version("a", 2).domain_version("b", 3);
        b.domain_version("a", 4);
        b.node_in("a", "Q", &[], &["y"], &[]);
        b.node_in("c", "Q", &[], &["z"], &[]);
        let bytes = b.build();
        let model = parse_model(&bytes).unwrap();
        let operators: Vec<_> = (model.graph.nodes.iter())
            .map(|node| model.operator(node))
            .collect();
        assert_eq!(operators, [("a.Q".to_string(), 2), ("c.Q".to_string(), 0)]);
    }
}
