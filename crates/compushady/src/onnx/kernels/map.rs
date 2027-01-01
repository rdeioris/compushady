//! One value per thread, each buffer read and written through a view: the elementwise operators
//! with broadcasting, the copies of Concat and those of views (Transpose, Slice, Split, Expand,
//! Gather).

use super::{Kernel, Operand, activation, constants, scalar, storage_of};
use crate::onnx::graph::{Arithmetic, Comparison, Element, Graph, Node, Op, Unary, ValueId};
use crate::onnx::view::{View, collapse};

/// Values a row of the dispatch: one dimension holds at most 65535 groups.
pub(crate) const ROW: usize = 65536;

/// The groups of a dispatch of `count` threads in rows of `ROW`.
pub(crate) fn groups(count: usize) -> [u32; 3] {
    [
        count.div_ceil(64).min(ROW / 64) as u32,
        count.div_ceil(ROW) as u32,
        1,
    ]
}

/// The coordinates `c0`, `c1`, .. of thread `i` in an iteration of these sizes, last fastest.
pub(crate) fn coordinates(dims: &[usize]) -> String {
    let mut out = String::new();
    for (axis, size) in dims.iter().enumerate() {
        // A size of 0 gives no threads (the session refuses the dispatch), but must not divide
        // by zero here.
        let inner = dims[axis + 1..].iter().product::<usize>().max(1);
        let mut expression = "i".to_string();
        if inner != 1 {
            expression += &format!(" / {inner}u");
        }
        // The first one cannot pass its size.
        if axis != 0 {
            expression = if inner == 1 {
                format!("i % {size}u")
            } else {
                format!("({expression}) % {size}u")
            };
        }
        out += &format!("    let c{axis} = {expression};\n");
    }
    out
}

/// The index `view` gives at the coordinates above. In u32 with wrap-around, as WGSL defines:
/// a negative stride is its two's complement, and the sum comes out right.
pub(crate) fn address(view: &View) -> String {
    let mut terms: Vec<String> = Vec::new();
    for (axis, stride) in view.strides.iter().enumerate() {
        match stride {
            0 => {}
            1 => terms.push(format!("c{axis}")),
            _ => terms.push(format!("c{axis} * {}u", *stride as u32)),
        }
    }
    if view.offset != 0 {
        terms.push(format!("{}u", view.offset as u32));
    }
    if terms.is_empty() {
        return "0u".to_string();
    }
    terms.join(" + ")
}

pub(crate) struct Map<'a> {
    /// It knows what the buffers hold.
    pub graph: &'a Graph,
    pub label: String,
    /// The sizes of the iteration: one thread each.
    pub dims: &'a [usize],
    /// Read as `a`, `b`, .. in `expression`.
    pub reads: Vec<(ValueId, View)>,
    pub functions: &'a str,
    pub expression: &'a str,
    pub act: &'a [Unary],
    pub write: (ValueId, View),
}

pub(crate) fn map(map: Map) -> Kernel {
    let count: usize = map.dims.iter().product();
    let mut views: Vec<View> = map.reads.iter().map(|(_, view)| view.clone()).collect();
    views.push(map.write.1);
    let dims = collapse(map.dims, &mut views);
    let reads = map.reads.iter().enumerate();
    let names: Vec<String> = reads
        .map(|(index, (id, _))| format!("r{index}: array<{}>", scalar(map.graph, *id)))
        .collect();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut values = String::new();
    for (name, (index, view)) in ["a", "b", "c"]
        .iter()
        .zip(views.iter().take(map.reads.len()).enumerate())
    {
        values += &format!("    let {name} = r{index}[{}];\n", address(view));
    }
    let source = format!(
        "{header}{decl}{functions}
@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.y * ROW + id.x;
    if (id.x >= ROW || i >= N) {{ return; }}
{coordinates}{values}    var acc = {expression};
{act}    y[{target}] = acc;
}}
",
        header = constants(&[("N", count), ("ROW", ROW)], &[]),
        decl = storage_of(&names, "y", scalar(map.graph, map.write.0)),
        functions = map.functions,
        coordinates = coordinates(&dims),
        expression = map.expression,
        act = activation("acc", "f32", map.act),
        target = address(&views[map.reads.len()]),
    );
    Kernel {
        label: map.label,
        source,
        reads: map
            .reads
            .iter()
            .map(|(id, _)| Operand::Value(*id))
            .collect(),
        write: map.write.0,
        groups: groups(count),
    }
}

/// WGSL's `pow` is only defined for a base above zero.
const POWER: &str = "fn power(a: f32, b: f32) -> f32 {
    if (b == 0.0) { return 1.0; }
    if (a == 0.0 && b > 0.0) { return 0.0; }
    if (a >= 0.0 || b != floor(b)) { return pow(a, b); }
    let size = pow(-a, b);
    // Every float from 2^24 on is even.
    if (abs(b) < 16777216.0 && (i32(b) & 1) != 0) { return -size; }
    return size;
}
";

/// By way of the division, which WGSL defines for every two integers; Vulkan leaves the remainder of
/// negative ones open.
const REMAINDER: &str = "fn remainder(a: i32, b: i32) -> i32 { return a - a / b * b; }
";

/// C's `fmod`, worked out on the bits: WGSL's `%` is `a - b * trunc(a / b)`, which rounds the
/// quotient and is far off when it is large. The mantissa of `a` is reduced by that of `b` eight
/// bits of the difference of their exponents at a time, as both stay below 2^24. Where there is no
/// remainder to give (a zero `b`, an `a` that is not finite, a NaN), `%` makes the NaN. Seen by
/// their bits, as a compiler may take no float for infinite.
const FLOAT_REMAINDER: &str = "fn remainder(a: f32, b: f32) -> f32 {
    let x = bitcast<u32>(a) & 0x7fffffffu;
    let y = bitcast<u32>(b) & 0x7fffffffu;
    if (y == 0u || x >= 0x7f800000u || y > 0x7f800000u) { return a % b; }
    if (x < y) { return a; }
    let sign = bitcast<u32>(a) & 0x80000000u;
    let ex = max(x >> 23u, 1u);
    let ey = max(y >> 23u, 1u);
    var mx = (x & 0x7fffffu) | (u32((x >> 23u) != 0u) << 23u);
    let my = (y & 0x7fffffu) | (u32((y >> 23u) != 0u) << 23u);
    mx %= my;
    for (var d = ex - ey; d > 0u; d -= min(d, 8u)) {
        mx = (mx << min(d, 8u)) % my;
    }
    if (mx == 0u) { return bitcast<f32>(sign); }
    let s = min(countLeadingZeros(mx) - 8u, ey - 1u);
    return bitcast<f32>(sign | ((mx << s) + ((ey - s - 1u) << 23u)));
}
";

/// `remainder`, with the sign of `b`.
fn modulo(scalar: &str, remainder: &str) -> String {
    format!(
        "{remainder}fn modulo(a: {scalar}, b: {scalar}) -> {scalar} {{
    let rest = remainder(a, b);
    if (rest != 0 && (rest < 0) != (b < 0)) {{ return rest + b; }}
    return rest;
}}
"
    )
}

pub(crate) fn binary(graph: &Graph, node: &Node) -> Kernel {
    let Op::Binary { op, act } = &node.op else {
        unreachable!()
    };
    let output = node.outputs[0];
    let shape = graph.shape(output);
    let remainder = match graph.element(output) {
        Some(Element::I32) => REMAINDER,
        _ => FLOAT_REMAINDER,
    };
    let modulo = modulo(scalar(graph, output), remainder);
    let (name, functions, expression) = match op {
        Arithmetic::Add => ("Add", "", "a + b"),
        Arithmetic::Sub => ("Sub", "", "a - b"),
        Arithmetic::Mul => ("Mul", "", "a * b"),
        Arithmetic::Div => ("Div", "", "a / b"),
        Arithmetic::Pow => ("Pow", POWER, "power(a, b)"),
        Arithmetic::Max => ("Max", "", "max(a, b)"),
        Arithmetic::Min => ("Min", "", "min(a, b)"),
        Arithmetic::Mod => ("Mod", &modulo[..], "modulo(a, b)"),
        Arithmetic::Fmod => ("Mod", remainder, "remainder(a, b)"),
        // A 0 of no type: a session has PRelu of integers too.
        Arithmetic::Slope => ("PRelu", "", "select(a, a * b, a < 0)"),
    };
    map(Map {
        graph,
        label: format!("{name} ({})", node.name),
        dims: shape,
        reads: node
            .inputs
            .iter()
            .map(|id| (*id, View::broadcast(graph.shape(*id), shape)))
            .collect(),
        functions,
        expression,
        act,
        write: (output, View::of(shape)),
    })
}

pub(crate) fn choice(graph: &Graph, node: &Node) -> Kernel {
    let output = node.outputs[0];
    let shape = graph.shape(output);
    map(Map {
        graph,
        label: format!("Where ({})", node.name),
        dims: shape,
        reads: node
            .inputs
            .iter()
            .map(|id| (*id, View::broadcast(graph.shape(*id), shape)))
            .collect(),
        functions: "",
        expression: "select(c, b, a != 0.0)",
        act: &[],
        write: (output, View::of(shape)),
    })
}

/// Booleans are written as the floats 1 and 0, and read as such.
pub(crate) fn compare(graph: &Graph, node: &Node, comparison: Comparison) -> Kernel {
    let output = node.outputs[0];
    let shape = graph.shape(output);
    let expression = match comparison {
        Comparison::Equal => "f32(a == b)",
        Comparison::Less => "f32(a < b)",
        Comparison::LessOrEqual => "f32(a <= b)",
        Comparison::Greater => "f32(a > b)",
        Comparison::GreaterOrEqual => "f32(a >= b)",
        Comparison::And => "a * b",
        Comparison::Or => "max(a, b)",
        Comparison::Xor => "abs(a - b)",
    };
    map(Map {
        graph,
        label: format!("{comparison:?} ({})", node.name),
        dims: shape,
        reads: node
            .inputs
            .iter()
            .map(|id| (*id, View::broadcast(graph.shape(*id), shape)))
            .collect(),
        functions: "",
        expression,
        act: &[],
        write: (output, View::of(shape)),
    })
}

pub(crate) fn not(graph: &Graph, node: &Node) -> Kernel {
    let shape = graph.shape(node.outputs[0]);
    map(Map {
        graph,
        label: format!("Not ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], View::of(shape))],
        functions: "",
        expression: "1.0 - a",
        act: &[],
        write: (node.outputs[0], View::of(shape)),
    })
}

pub(crate) fn unary(graph: &Graph, node: &Node) -> Kernel {
    let Op::Unary(act) = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.outputs[0]);
    map(Map {
        graph,
        label: format!("Unary ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], View::of(shape))],
        functions: "",
        expression: "a",
        act,
        write: (node.outputs[0], View::of(shape)),
    })
}

pub(crate) fn view(graph: &Graph, node: &Node) -> Kernel {
    let Op::View(view) = &node.op else {
        unreachable!()
    };
    let shape = graph.shape(node.outputs[0]);
    map(Map {
        graph,
        label: format!("Copy ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], view.clone())],
        functions: "",
        expression: "a",
        act: &[],
        write: (node.outputs[0], View::of(shape)),
    })
}

/// A float to an integer drops its fraction; one that is out of range becomes the nearest end of
/// the range that a float holds (at most 2147483520), and a NaN gives no particular value.
pub(crate) fn convert(graph: &Graph, node: &Node) -> Kernel {
    let shape = graph.shape(node.outputs[0]);
    let expression = match graph.element(node.outputs[0]) {
        // Of the bits of a float: a GPU may take a subnormal number for 0.
        Some(Element::Mask) if graph.element(node.inputs[0]) == Some(Element::F32) => {
            "f32((bitcast<u32>(a) & 0x7fffffffu) != 0u)".to_string()
        }
        Some(Element::Mask) => "f32(a != 0)".to_string(),
        _ => format!("{}(a)", scalar(graph, node.outputs[0])),
    };
    map(Map {
        graph,
        label: format!("Cast ({})", node.name),
        dims: shape,
        reads: vec![(node.inputs[0], View::of(shape))],
        functions: "",
        expression: &expression,
        act: &[],
        write: (node.outputs[0], View::of(shape)),
    })
}

/// One copy per input that has elements, each into its own part of the output.
pub(crate) fn concat(graph: &Graph, node: &Node, axis: usize) -> Vec<Kernel> {
    let output = node.outputs[0];
    let mut target = View::of(graph.shape(output));
    let mut kernels = Vec::new();
    for (part, input) in node.inputs.iter().enumerate() {
        let shape = graph.shape(*input);
        if shape.contains(&0) {
            continue;
        }
        kernels.push(map(Map {
            graph,
            label: format!("Concat part {part} ({})", node.name),
            dims: shape,
            reads: vec![(*input, View::of(shape))],
            functions: "",
            expression: "a",
            act: &[],
            write: (output, target.clone()),
        }));
        target.offset += shape[axis] as i64 * target.strides[axis];
    }
    kernels
}
