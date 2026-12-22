//! Writes small ONNX files for tests. Not part of the API.

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn int_field(out: &mut Vec<u8>, number: u32, value: i64) {
    varint(out, u64::from(number) << 3);
    varint(out, value as u64);
}

fn bytes_field(out: &mut Vec<u8>, number: u32, bytes: &[u8]) {
    varint(out, u64::from(number) << 3 | 2);
    varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

pub enum Attr<'a> {
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
    Float(&'a str, f32),
    Str(&'a str, &'a str),
}

/// `dims`: a negative number is a free dimension named `N`.
fn value_info(name: &str, dims: &[i64]) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in dims {
        let mut d = Vec::new();
        if *dim < 0 {
            bytes_field(&mut d, 2, b"N");
        } else {
            int_field(&mut d, 1, *dim);
        }
        bytes_field(&mut shape, 1, &d);
    }
    let mut tensor = Vec::new();
    int_field(&mut tensor, 1, 1); // elem_type FLOAT
    bytes_field(&mut tensor, 2, &shape);
    let mut ty = Vec::new();
    bytes_field(&mut ty, 1, &tensor);
    let mut info = Vec::new();
    bytes_field(&mut info, 1, name.as_bytes());
    bytes_field(&mut info, 2, &ty);
    info
}

fn tensor(name: &str, dims: &[i64], data_type: i64, raw: &[u8]) -> Vec<u8> {
    let mut t = Vec::new();
    for dim in dims {
        int_field(&mut t, 1, *dim);
    }
    int_field(&mut t, 2, data_type);
    bytes_field(&mut t, 8, name.as_bytes());
    bytes_field(&mut t, 9, raw);
    t
}

pub struct ModelBuilder {
    opset: i64,
    graph: Vec<u8>,
}

impl ModelBuilder {
    pub fn new(opset: i64) -> Self {
        ModelBuilder {
            opset,
            graph: Vec::new(),
        }
    }

    pub fn input(&mut self, name: &str, dims: &[i64]) -> &mut Self {
        bytes_field(&mut self.graph, 11, &value_info(name, dims));
        self
    }

    pub fn output(&mut self, name: &str, dims: &[i64]) -> &mut Self {
        bytes_field(&mut self.graph, 12, &value_info(name, dims));
        self
    }

    pub fn floats(&mut self, name: &str, dims: &[i64], data: &[f32]) -> &mut Self {
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes_field(&mut self.graph, 5, &tensor(name, dims, 1, &raw));
        self
    }

    pub fn ints(&mut self, name: &str, dims: &[i64], data: &[i64]) -> &mut Self {
        let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        bytes_field(&mut self.graph, 5, &tensor(name, dims, 7, &raw));
        self
    }

    /// Data type BOOL: one byte per element.
    pub fn bools(&mut self, name: &str, dims: &[i64], data: &[bool]) -> &mut Self {
        let raw: Vec<u8> = data.iter().map(|v| u8::from(*v)).collect();
        bytes_field(&mut self.graph, 5, &tensor(name, dims, 9, &raw));
        self
    }

    pub fn node(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Attr],
    ) -> &mut Self {
        let mut node = Vec::new();
        for input in inputs {
            bytes_field(&mut node, 1, input.as_bytes());
        }
        for output in outputs {
            bytes_field(&mut node, 2, output.as_bytes());
        }
        bytes_field(&mut node, 3, format!("{op}_{}", outputs[0]).as_bytes());
        bytes_field(&mut node, 4, op.as_bytes());
        for attr in attrs {
            let mut a = Vec::new();
            match attr {
                Attr::Int(name, value) => {
                    bytes_field(&mut a, 1, name.as_bytes());
                    int_field(&mut a, 3, *value);
                }
                Attr::Ints(name, values) => {
                    bytes_field(&mut a, 1, name.as_bytes());
                    for value in *values {
                        int_field(&mut a, 8, *value);
                    }
                }
                Attr::Str(name, value) => {
                    bytes_field(&mut a, 1, name.as_bytes());
                    bytes_field(&mut a, 4, value.as_bytes());
                }
                Attr::Float(name, value) => {
                    bytes_field(&mut a, 1, name.as_bytes());
                    varint(&mut a, 2 << 3 | 5);
                    a.extend_from_slice(&value.to_le_bytes());
                }
            }
            bytes_field(&mut node, 5, &a);
        }
        bytes_field(&mut self.graph, 1, &node);
        self
    }

    pub fn build(&self) -> Vec<u8> {
        let mut opset = Vec::new();
        int_field(&mut opset, 2, self.opset);
        let mut model = Vec::new();
        int_field(&mut model, 1, 8); // ir_version
        bytes_field(&mut model, 7, &self.graph);
        bytes_field(&mut model, 8, &opset);
        model
    }
}
