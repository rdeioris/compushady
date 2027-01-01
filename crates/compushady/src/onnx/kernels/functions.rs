//! Functions of one number that WGSL lacks, or whose precision it leaves to the driver: Vulkan asks
//! for no more of a sine than 1/2048, and for none of a large angle. In Cephes' forms and constants
//! for f32, lowest power first. Nothing here relies on the order of sums that cancel, as a
//! compiler may change it: the angles are reduced in integers.

use super::{ERF_FAR, ERF_NEAR, literal};
use crate::onnx::graph::{Function, Unary};

/// Each is written before those that call it.
const PARTS: [(&str, &str); 8] = [
    ("high", HIGH),
    ("quarter", QUARTER),
    ("sine_near", SINE_NEAR),
    ("cosine_near", COSINE_NEAR),
    ("asin_near", ASIN_NEAR),
    ("log1p_of", LOG1P),
    ("atan_of", ATAN),
    ("expm1_of", EXPM1),
];

/// The upper half of a product.
const HIGH: &str = "fn high(a: u32, b: u32) -> u32 {
    let al = a & 0xffffu;
    let ah = a >> 16u;
    let bl = b & 0xffffu;
    let bh = b >> 16u;
    let low = al * bl;
    let middle = ah * bl + (low >> 16u);
    let other = al * bh + (middle & 0xffffu);
    return ah * bh + (middle >> 16u) + (other >> 16u);
}
";

/// The nearest multiple of pi/2 to `x`, modulo 4, and what is left, at most pi/4 from 0. By Payne
/// and Hanek: the mantissa times the 96 bits of 2/pi that matter at this exponent.
const QUARTER: &str = "struct Quarter { count: u32, rest: f32 }
fn quarter(x: f32) -> Quarter {
    if (abs(x) <= 0.7853981) { return Quarter(0u, x); }
    let bits = bitcast<u32>(x);
    let mantissa = (bits & 0x7fffffu) | 0x800000u;
    let skip = ((bits >> 23u) & 255u) - 120u;
    // A zero, then 2/pi. The last word read is the 8th: infinity and NaN have the largest
    // exponent, 255, so `skip` is at most 135 and `at + 3` at most 7.
    var table = array<u32, 8>(0u, 0xa2f9836eu, 0x4e441529u, 0xfc2757d1u, 0xf534ddc0u, 0xdb629599u, 0x3c439041u, 0xfe5163abu);
    let at = skip / 32u;
    let by = skip % 32u;
    // In two steps: a shift by 32 is none.
    let a = (table[at] << by) | ((table[at + 1u] >> 1u) >> (31u - by));
    let b = (table[at + 1u] << by) | ((table[at + 2u] >> 1u) >> (31u - by));
    let c = (table[at + 2u] << by) | ((table[at + 3u] >> 1u) >> (31u - by));
    let low = mantissa * b + high(mantissa, c);
    let carry = select(0u, 1u, low < mantissa * b);
    let top = mantissa * a + high(mantissa, b) + carry;
    var count = top >> 30u;
    var first = (top << 2u) | (low >> 30u);
    var second = low << 2u;
    var sign = 1.5707964;
    if (first >= 0x80000000u) {
        count += 1u;
        first = ~first;
        second = ~second;
        sign = -sign;
    }
    let rest = sign * (f32(first) * 2.3283064e-10 + f32(second) * 5.421011e-20);
    if (x < 0.0) { return Quarter((4u - count) & 3u, -rest); }
    return Quarter(count & 3u, rest);
}
";

const SINE_NEAR: &str = "fn sine_near(x: f32) -> f32 {
    let s = x * x;
    return x + x * s * (-0.16666655 + s * (0.008332161 + s * -0.00019515296));
}
";

const COSINE_NEAR: &str = "fn cosine_near(x: f32) -> f32 {
    let s = x * x;
    return 1.0 - s * (0.5 - s * (0.041666646 + s * (-0.0013887316 + s * 0.000024433157)));
}
";

/// Up to 0.5.
const ASIN_NEAR: &str = "fn asin_near(x: f32) -> f32 {
    let s = x * x;
    return x + x * s * (0.16666752 + s * (0.074953 + s * (0.045470025 + s * (0.02418131 + s * 0.0421632))));
}
";

/// `log1p_of`.
pub(super) const LOG1P: &str = "fn log1p_of(x: f32) -> f32 {
    if (x < -0.29289323 || x > 0.41421357) { return log(1.0 + x); }
    let s = x * x;
    let p = 0.33333332 + x * (-0.24999994 + x * (0.20000714 + x * (-0.16668057 + x * (0.14249323 + x * (-0.12420141 + x * (0.116769984 + x * (-0.11514611 + x * 0.07037684)))))));
    return x - s * (0.5 - x * p);
}
";

const ATAN: &str = "fn atan_of(x: f32) -> f32 {
    let a = abs(x);
    var base = 0.0;
    var t = a;
    if (a > 2.4142137) {
        base = 1.5707964;
        t = -1.0 / a;
    } else if (a > 0.41421357) {
        base = 0.7853982;
        t = (a - 1.0) / (a + 1.0);
    }
    let s = t * t;
    let y = base + (t + t * s * (-0.3333295 + s * (0.19977711 + s * (-0.13877685 + s * 0.080537446))));
    return select(y, -y, x < 0.0);
}
";

const EXPM1: &str = "fn expm1_of(x: f32) -> f32 {
    if (abs(x) > 0.5) { return exp(x) - 1.0; }
    return x * (1.0 + x * (0.5 + x * (0.16666667 + x * (0.041666668 + x * (0.008333334 + x * (0.0013888889 + x * 0.0001984127))))));
}
";

impl Function {
    fn name(self) -> &'static str {
        match self {
            Function::Sin => "sin_of",
            Function::Cos => "cos_of",
            Function::Tan => "tan_of",
            Function::Asin => "asin_of",
            Function::Acos => "acos_of",
            Function::Atan => "atan_of",
            Function::Sinh => "sinh_of",
            Function::Cosh => "cosh_of",
            Function::Asinh => "asinh_of",
            Function::Acosh => "acosh_of",
            Function::Atanh => "atanh_of",
            Function::Expm1 => "expm1_of",
            Function::Log1p => "log1p_of",
            Function::Gelu => "gelu_of",
            Function::Mish => "mish_of",
        }
    }

    /// The parts that it calls, or is, and the rest of it.
    fn source(self) -> (&'static [&'static str], String) {
        let text = match self {
            Function::Sin => {
                "    let q = quarter(x);
    let y = select(sine_near(q.rest), cosine_near(q.rest), (q.count & 1u) != 0u);
    return select(y, -y, (q.count & 2u) != 0u);
"
            }
            Function::Cos => {
                "    let q = quarter(x);
    let y = select(cosine_near(q.rest), sine_near(q.rest), (q.count & 1u) != 0u);
    return select(y, -y, ((q.count + 1u) & 2u) != 0u);
"
            }
            Function::Tan => {
                "    let q = quarter(x);
    let s = q.rest * q.rest;
    let y = q.rest + q.rest * s * (0.33333156 + s * (0.13338799 + s * (0.05341128 + s * (0.02443013 + s * (0.0031199223 + s * 0.009385402)))));
    if ((q.count & 1u) != 0u) { return -1.0 / y; }
    return y;
"
            }
            Function::Asin => {
                "    let a = abs(x);
    if (a <= 0.5) { return asin_near(x); }
    return sign(x) * (1.5707964 - 2.0 * asin_near(sqrt(0.5 * (1.0 - a))));
"
            }
            Function::Acos => {
                "    if (abs(x) <= 0.5) { return 1.5707964 - asin_near(x); }
    let y = 2.0 * asin_near(sqrt(0.5 * (1.0 - abs(x))));
    return select(y, 3.1415927 - y, x < 0.0);
"
            }
            // Half of it twice: exp alone is infinite before the result is.
            Function::Sinh => {
                "    let a = abs(x);
    if (a < 1.0) {
        let s = x * x;
        return x + x * s * (0.16666667 + s * (0.008333334 + s * (0.0001984127 + s * 0.0000027557319)));
    }
    let half = exp(0.5 * a);
    return sign(x) * (0.5 * half * half - 0.5 * exp(-a));
"
            }
            Function::Cosh => {
                "    let half = exp(0.5 * abs(x));
    return 0.5 * half * half + 0.5 * exp(-abs(x));
"
            }
            // The square of a large one does not fit.
            Function::Asinh => {
                "    let a = abs(x);
    if (a > 10000.0) { return sign(x) * (log(a) + 0.6931472); }
    return sign(x) * log1p_of(a + a * a / (1.0 + sqrt(1.0 + a * a)));
"
            }
            Function::Acosh => {
                "    if (x > 10000.0) { return log(x) + 0.6931472; }
    let t = x - 1.0;
    return log1p_of(t + sqrt(t * (t + 2.0)));
"
            }
            Function::Atanh => {
                "    let a = abs(x);
    return sign(x) * 0.5 * log1p_of(2.0 * a / (1.0 - a));
"
            }
            // Below 0 by the complement of erf, as 1 + erf cancels there.
            Function::Gelu => {
                let horner = |terms: &[f32], x: &str| {
                    let mut terms = terms.iter().rev();
                    let last = terms.next().map_or(String::new(), |c| literal("f32", *c));
                    terms.fold(last, |sum, c| {
                        format!("({sum} * {x} + {})", literal("f32", *c))
                    })
                };
                return (
                    &[],
                    format!(
                        "    let t = x * 0.70710677;
    let s = t * t;
    if (s < 1.0) {{ return 0.5 * x * (1.0 + t * {}); }}
    let a = min(abs(t), 4.0);
    let tail = select(exp({}), 0.0, abs(t) > 4.0);
    return 0.5 * x * select(2.0 - tail, tail, x < 0.0);
",
                        horner(&ERF_NEAR, "s"),
                        horner(&ERF_FAR, "a")
                    ),
                );
            }
            // tanh(log(1 + e)) is ((1 + e)^2 - 1) / ((1 + e)^2 + 1).
            Function::Mish => {
                "    let e = exp(min(x, 20.0));
    let s = e * (e + 2.0);
    return x * (s / (s + 2.0));
"
            }
            Function::Atan => "",
            Function::Expm1 => "",
            Function::Log1p => "",
        };
        let parts: &[&str] = match self {
            Function::Sin | Function::Cos => &["high", "quarter", "sine_near", "cosine_near"],
            Function::Tan => &["high", "quarter"],
            Function::Asin | Function::Acos => &["asin_near"],
            Function::Asinh | Function::Acosh | Function::Atanh | Function::Log1p => &["log1p_of"],
            Function::Atan => &["atan_of"],
            Function::Expm1 => &["expm1_of"],
            Function::Sinh | Function::Cosh | Function::Gelu | Function::Mish => &[],
        };
        (parts, text.to_string())
    }
}

/// The call of `function` on `v`, for each number of a vector.
pub(super) fn call(function: Function, v: &str, ty: &str) -> String {
    let name = function.name();
    if ty == "f32" {
        return format!("{name}({v})");
    }
    let calls = ["x", "y", "z", "w"].map(|part| format!("{name}({v}.{part})"));
    format!("{ty}({})", calls.join(", "))
}

/// What the steps `act` call, each once.
pub(super) fn functions(act: &[Unary]) -> String {
    let mut used: Vec<Function> = Vec::new();
    for step in act {
        if let Unary::Function(function) = step
            && !used.contains(function)
        {
            used.push(*function);
        }
    }
    let sources: Vec<_> = used.iter().map(|f| (f.name(), f.source())).collect();
    let mut out = String::new();
    for (name, source) in PARTS {
        if sources.iter().any(|(_, (parts, _))| parts.contains(&name)) {
            out += source;
        }
    }
    for (name, (_, text)) in sources.iter().filter(|(_, (_, text))| !text.is_empty()) {
        out += &format!("fn {name}(x: f32) -> f32 {{\n{text}}}\n");
    }
    out
}
