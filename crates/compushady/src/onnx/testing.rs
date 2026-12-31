//! Writes small ONNX files for tests. Not part of the API.

fn varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push(value as u8 | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

fn take(from: &mut &[u8]) -> u64 {
    let mut value = 0;
    for shift in (0..).step_by(7) {
        let byte = from[0];
        *from = &from[1..];
        value |= u64::from(byte & 0x7f) << shift;
        if byte < 0x80 {
            break;
        }
    }
    value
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
    /// In a function: the attribute (the first) that is the one of the call (the second), and its
    /// type.
    Of(&'a str, &'a str, i64),
    Int(&'a str, i64),
    Ints(&'a str, &'a [i64]),
    Float(&'a str, f32),
    Floats(&'a str, &'a [f32]),
    Str(&'a str, &'a str),
    /// A string attribute that need not be UTF-8.
    Bytes(&'a str, &'a [u8]),
    /// A tensor, as `dims`, element type and bytes.
    Tensor(&'a str, &'a [i64], i64, &'a [u8]),
    /// A graph: the nodes, constants and outputs of this model, whose operator set is not used.
    Graph(&'a str, &'a ModelBuilder),
    /// Another one, with the attribute's type (AttributeProto.type) in the file: exporters write
    /// it, the variants above do not.
    Typed(i64, &'a Attr<'a>),
}

fn attribute(attr: &Attr) -> Vec<u8> {
    let mut a = Vec::new();
    match attr {
        Attr::Of(name, of, kind) => {
            bytes_field(&mut a, 1, name.as_bytes());
            int_field(&mut a, 20, *kind);
            bytes_field(&mut a, 21, of.as_bytes());
        }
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
        Attr::Bytes(name, value) => {
            bytes_field(&mut a, 1, name.as_bytes());
            bytes_field(&mut a, 4, value);
        }
        Attr::Tensor(name, dims, data_type, raw) => {
            bytes_field(&mut a, 1, name.as_bytes());
            bytes_field(&mut a, 5, &tensor("", dims, *data_type, raw));
        }
        Attr::Graph(name, model) => {
            bytes_field(&mut a, 1, name.as_bytes());
            bytes_field(&mut a, 6, &model.graph);
        }
        Attr::Float(name, value) => {
            bytes_field(&mut a, 1, name.as_bytes());
            varint(&mut a, 2 << 3 | 5);
            a.extend_from_slice(&value.to_le_bytes());
        }
        Attr::Floats(name, values) => {
            bytes_field(&mut a, 1, name.as_bytes());
            for value in *values {
                varint(&mut a, 7 << 3 | 5);
                a.extend_from_slice(&value.to_le_bytes());
            }
        }
        Attr::Typed(kind, attr) => {
            a = attribute(attr);
            int_field(&mut a, 20, *kind);
        }
    }
    a
}

/// `dims`: a negative number is a free dimension named `N`; `None` leaves the shape out.
fn value_info(name: &str, elem_type: i64, dims: Option<&[i64]>) -> Vec<u8> {
    value_info_with(name, elem_type, dims, "N")
}

fn value_info_with(name: &str, elem_type: i64, dims: Option<&[i64]>, free: &str) -> Vec<u8> {
    let mut shape = Vec::new();
    for dim in dims.unwrap_or_default() {
        let mut d = Vec::new();
        if *dim < 0 {
            bytes_field(&mut d, 2, free.as_bytes());
        } else {
            int_field(&mut d, 1, *dim);
        }
        bytes_field(&mut shape, 1, &d);
    }
    let mut tensor = Vec::new();
    int_field(&mut tensor, 1, elem_type);
    if dims.is_some() {
        bytes_field(&mut tensor, 2, &shape);
    }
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

fn node_of(
    name: &str,
    domain: &str,
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    attrs: &[Attr],
) -> Vec<u8> {
    let mut node = Vec::new();
    for input in inputs {
        bytes_field(&mut node, 1, input.as_bytes());
    }
    for output in outputs {
        bytes_field(&mut node, 2, output.as_bytes());
    }
    if !name.is_empty() {
        bytes_field(&mut node, 3, name.as_bytes());
    }
    bytes_field(&mut node, 4, op.as_bytes());
    if !domain.is_empty() {
        bytes_field(&mut node, 7, domain.as_bytes());
    }
    for attr in attrs {
        bytes_field(&mut node, 5, &attribute(attr));
    }
    node
}

pub struct ModelBuilder {
    opset: i64,
    /// OperatorSetIdProto messages of the other domains.
    domains: Vec<Vec<u8>>,
    graph: Vec<u8>,
    /// FunctionProto messages.
    functions: Vec<Vec<u8>>,
}

impl ModelBuilder {
    pub fn new(opset: i64) -> Self {
        ModelBuilder {
            opset,
            domains: Vec::new(),
            graph: Vec::new(),
            functions: Vec::new(),
        }
    }

    /// The version of another operator domain.
    pub fn domain_version(&mut self, domain: &str, version: i64) -> &mut Self {
        let mut opset = Vec::new();
        bytes_field(&mut opset, 1, domain.as_bytes());
        int_field(&mut opset, 2, version);
        self.domains.push(opset);
        self
    }

    /// A function of the model: the nodes and the operator set of `body`, 0 for none.
    pub fn function(
        &mut self,
        domain: &str,
        name: &str,
        inputs: &[&str],
        outputs: &[&str],
        defaults: &[Attr],
        body: &ModelBuilder,
    ) -> &mut Self {
        let mut f = Vec::new();
        bytes_field(&mut f, 1, name.as_bytes());
        inputs
            .iter()
            .for_each(|i| bytes_field(&mut f, 4, i.as_bytes()));
        outputs
            .iter()
            .for_each(|o| bytes_field(&mut f, 5, o.as_bytes()));
        // The nodes are field 1 of a graph and 7 of a function.
        let mut rest = &body.graph[..];
        while !rest.is_empty() {
            let field = take(&mut rest) >> 3;
            let length = take(&mut rest) as usize;
            if field == 1 {
                bytes_field(&mut f, 7, &rest[..length]);
            }
            rest = &rest[length..];
        }
        if body.opset != 0 {
            let mut opset = Vec::new();
            int_field(&mut opset, 2, body.opset);
            bytes_field(&mut f, 9, &opset);
        }
        bytes_field(&mut f, 10, domain.as_bytes());
        for default in defaults {
            bytes_field(&mut f, 11, &attribute(default));
        }
        self.functions.push(f);
        self
    }

    /// Gives the last function an attribute without a default.
    pub fn function_attribute(&mut self, name: &str) -> &mut Self {
        let last = self.functions.last_mut().expect("a function");
        bytes_field(last, 6, name.as_bytes());
        self
    }

    /// Makes the last function one of several of its name.
    pub fn overload(&mut self, overload: &str) -> &mut Self {
        let last = self.functions.last_mut().expect("a function");
        bytes_field(last, 13, overload.as_bytes());
        self
    }

    /// A node that calls one of several functions of a name.
    pub fn call(
        &mut self,
        domain: &str,
        function: &str,
        overload: &str,
        inputs: &[&str],
        outputs: &[&str],
    ) -> &mut Self {
        let name = format!("{function}_{}", outputs.first().unwrap_or(&""));
        let mut node = node_of(&name, domain, function, inputs, outputs, &[]);
        bytes_field(&mut node, 8, overload.as_bytes());
        bytes_field(&mut self.graph, 1, &node);
        self
    }

    pub fn input(&mut self, name: &str, dims: &[i64]) -> &mut Self {
        self.input_of(name, 1, Some(dims))
    }

    /// An input of an ONNX element type (1 is float), with no shape in the file for `None`.
    pub fn input_of(&mut self, name: &str, elem_type: i64, dims: Option<&[i64]>) -> &mut Self {
        bytes_field(&mut self.graph, 11, &value_info(name, elem_type, dims));
        self
    }

    pub fn output(&mut self, name: &str, dims: &[i64]) -> &mut Self {
        self.output_of(name, 1, Some(dims))
    }

    /// The counterpart of `input_of`.
    pub fn output_of(&mut self, name: &str, elem_type: i64, dims: Option<&[i64]>) -> &mut Self {
        bytes_field(&mut self.graph, 12, &value_info(name, elem_type, dims));
        self
    }

    /// An output of one dimension that is free and has this name.
    pub fn output_of_size(&mut self, name: &str, elem_type: i64, size: &str) -> &mut Self {
        let info = value_info_with(name, elem_type, Some(&[-1]), size);
        bytes_field(&mut self.graph, 12, &info);
        self
    }

    /// An initializer of any ONNX element type, from its bytes.
    pub fn raw(&mut self, name: &str, dims: &[i64], data_type: i64, raw: &[u8]) -> &mut Self {
        bytes_field(&mut self.graph, 5, &tensor(name, dims, data_type, raw));
        self
    }

    /// A Constant node holding a tensor of any ONNX element type.
    pub fn constant(&mut self, name: &str, dims: &[i64], data_type: i64, raw: &[u8]) -> &mut Self {
        let mut attr = Vec::new();
        bytes_field(&mut attr, 1, b"value");
        bytes_field(&mut attr, 5, &tensor("", dims, data_type, raw));
        let mut node = Vec::new();
        bytes_field(&mut node, 2, name.as_bytes());
        bytes_field(&mut node, 3, format!("Constant_{name}").as_bytes());
        bytes_field(&mut node, 4, b"Constant");
        bytes_field(&mut node, 5, &attr);
        bytes_field(&mut self.graph, 1, &node);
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

    /// A sparse initializer, empty: only that there is one.
    pub fn sparse_initializer(&mut self) -> &mut Self {
        bytes_field(&mut self.graph, 15, &[]);
        self
    }

    pub fn node(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Attr],
    ) -> &mut Self {
        self.node_in("", op, inputs, outputs, attrs)
    }

    /// A node without a name, which ONNX allows.
    pub fn unnamed(
        &mut self,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Attr],
    ) -> &mut Self {
        self.node_named("", "", op, inputs, outputs, attrs)
    }

    /// A node of another operator domain than ONNX's own (then without `domain_version`, its
    /// version is not in the file).
    pub fn node_in(
        &mut self,
        domain: &str,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Attr],
    ) -> &mut Self {
        let name = format!("{op}_{}", outputs.first().unwrap_or(&""));
        self.node_named(&name, domain, op, inputs, outputs, attrs)
    }

    fn node_named(
        &mut self,
        name: &str,
        domain: &str,
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attrs: &[Attr],
    ) -> &mut Self {
        let node = node_of(name, domain, op, inputs, outputs, attrs);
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
        for domain in &self.domains {
            bytes_field(&mut model, 8, domain);
        }
        for function in &self.functions {
            bytes_field(&mut model, 25, function);
        }
        model
    }
}
