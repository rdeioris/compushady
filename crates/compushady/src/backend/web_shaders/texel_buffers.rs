//! Typed buffers (`Buffer<T>` / `RWBuffer<T>`) on WebGPU (the webgpu backend).
//!
//! WebGPU has no texel buffers and naga does not read SPIR-V `SampledBuffer`/`ImageBuffer`
//! images. Before naga sees the module, every buffer image is turned into a storage buffer of
//! `uint` words and its fetches, reads, writes and size queries into word loads and stores that
//! decode the texels by hand, after the format of the buffer actually bound (compushady buffers
//! carry their format).

use std::collections::HashMap;

use crate::{Error, Format, Result};

// opcodes
const OP_NAME: u32 = 5;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;
const OP_MEMORY_MODEL: u32 = 14;
const OP_CAPABILITY: u32 = 17;
const OP_TYPE_INT: u32 = 21;
const OP_TYPE_FLOAT: u32 = 22;
const OP_TYPE_VECTOR: u32 = 23;
const OP_TYPE_IMAGE: u32 = 25;
const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
const OP_TYPE_STRUCT: u32 = 30;
const OP_TYPE_POINTER: u32 = 32;
const OP_CONSTANT: u32 = 43;
const OP_FUNCTION: u32 = 54;
const OP_VARIABLE: u32 = 59;
const OP_LOAD: u32 = 61;
const OP_STORE: u32 = 62;
const OP_ACCESS_CHAIN: u32 = 65;
const OP_ARRAY_LENGTH: u32 = 68;
const OP_DECORATE: u32 = 71;
const OP_MEMBER_DECORATE: u32 = 72;
const OP_COMPOSITE_CONSTRUCT: u32 = 80;
const OP_COMPOSITE_EXTRACT: u32 = 81;
const OP_IMAGE_FETCH: u32 = 95;
const OP_IMAGE_READ: u32 = 98;
const OP_IMAGE_WRITE: u32 = 99;
const OP_IMAGE_QUERY_SIZE: u32 = 104;
const OP_CONVERT_S_TO_F: u32 = 111;
const OP_CONVERT_U_TO_F: u32 = 112;
const OP_BITCAST: u32 = 124;
const OP_IADD: u32 = 128;
const OP_IMUL: u32 = 132;
const OP_FMUL: u32 = 133;
const OP_UDIV: u32 = 134;
const OP_SHIFT_RIGHT_LOGICAL: u32 = 194;
const OP_SHIFT_RIGHT_ARITHMETIC: u32 = 195;
const OP_SHIFT_LEFT_LOGICAL: u32 = 196;
const OP_BITWISE_OR: u32 = 197;
const OP_BITWISE_AND: u32 = 199;
const OP_CONVERT_F_TO_U: u32 = 109;
const OP_CONVERT_F_TO_S: u32 = 110;

const CAP_SAMPLED_BUFFER: u32 = 46;
const CAP_IMAGE_BUFFER: u32 = 47;
const DEC_BLOCK: u32 = 2;
const DEC_ARRAY_STRIDE: u32 = 6;
const DEC_NON_WRITABLE: u32 = 24;
const DEC_BINDING: u32 = 33;
const DEC_OFFSET: u32 = 35;
const STORAGE_UNIFORM_CONSTANT: u32 = 0;
const STORAGE_STORAGE_BUFFER: u32 = 12;
const DIM_BUFFER: u32 = 5;
const GLSL_ROUND_EVEN: u32 = 2;
const GLSL_FMAX: u32 = 40;
const GLSL_FCLAMP: u32 = 43;
const GLSL_PACK_HALF_2X16: u32 = 58;
const GLSL_UNPACK_HALF_2X16: u32 = 62;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Num {
    Float,
    Uint,
    Sint,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Float32,
    Half,
    Uint,
    Sint,
    Unorm,
    Snorm,
}

/// How texels of `format` are laid out: (bit offset, width) of each channel in memory order,
/// the encoding, and which memory channel each of r, g, b, a reads (`None`: 0, or 1 for alpha).
struct Layout {
    size: u32,
    channels: Vec<(u32, u32)>,
    encoding: Encoding,
    swizzle: [Option<usize>; 4],
}

fn layout(format: Format) -> Option<Layout> {
    use Encoding::*;
    let (count, width, encoding) = match format {
        Format::R32G32B32A32_FLOAT => (4, 32, Float32),
        Format::R32G32B32A32_UINT => (4, 32, Uint),
        Format::R32G32B32A32_SINT => (4, 32, Sint),
        Format::R32G32B32_FLOAT => (3, 32, Float32),
        Format::R32G32B32_UINT => (3, 32, Uint),
        Format::R32G32B32_SINT => (3, 32, Sint),
        Format::R16G16B16A16_FLOAT => (4, 16, Half),
        Format::R16G16B16A16_UNORM => (4, 16, Unorm),
        Format::R16G16B16A16_UINT => (4, 16, Uint),
        Format::R16G16B16A16_SNORM => (4, 16, Snorm),
        Format::R16G16B16A16_SINT => (4, 16, Sint),
        Format::R32G32_FLOAT => (2, 32, Float32),
        Format::R32G32_UINT => (2, 32, Uint),
        Format::R32G32_SINT => (2, 32, Sint),
        Format::R8G8B8A8_UNORM | Format::R8G8B8A8_UNORM_SRGB | Format::B8G8R8A8_UNORM | Format::B8G8R8A8_UNORM_SRGB => (4, 8, Unorm),
        Format::R8G8B8A8_UINT => (4, 8, Uint),
        Format::R8G8B8A8_SNORM => (4, 8, Snorm),
        Format::R8G8B8A8_SINT => (4, 8, Sint),
        Format::R16G16_FLOAT => (2, 16, Half),
        Format::R16G16_UNORM => (2, 16, Unorm),
        Format::R16G16_UINT => (2, 16, Uint),
        Format::R16G16_SNORM => (2, 16, Snorm),
        Format::R16G16_SINT => (2, 16, Sint),
        Format::R32_FLOAT | Format::D32_FLOAT => (1, 32, Float32),
        Format::R32_UINT => (1, 32, Uint),
        Format::R32_SINT => (1, 32, Sint),
        Format::R8G8_UNORM => (2, 8, Unorm),
        Format::R8G8_UINT => (2, 8, Uint),
        Format::R8G8_SNORM => (2, 8, Snorm),
        Format::R8G8_SINT => (2, 8, Sint),
        Format::R16_FLOAT => (1, 16, Half),
        Format::R16_UNORM => (1, 16, Unorm),
        Format::R16_UINT => (1, 16, Uint),
        Format::R16_SNORM => (1, 16, Snorm),
        Format::R16_SINT => (1, 16, Sint),
        Format::R8_UNORM => (1, 8, Unorm),
        Format::R8_UINT => (1, 8, Uint),
        Format::R8_SNORM => (1, 8, Snorm),
        Format::R8_SINT => (1, 8, Sint),
        Format::R10G10B10A2_UNORM | Format::R10G10B10A2_UINT => {
            let encoding = if format == Format::R10G10B10A2_UNORM { Unorm } else { Uint };
            return Some(Layout { size: 4, channels: vec![(0, 10), (10, 10), (20, 10), (30, 2)], encoding, swizzle: [Some(0), Some(1), Some(2), Some(3)] });
        }
        _ => return None,
    };
    let channels: Vec<(u32, u32)> = (0..count).map(|c| (c * width, width)).collect();
    let mut swizzle = [None; 4];
    for (c, s) in swizzle.iter_mut().enumerate().take(count as usize) {
        *s = Some(c);
    }
    if matches!(format, Format::B8G8R8A8_UNORM | Format::B8G8R8A8_UNORM_SRGB) {
        swizzle = [Some(2), Some(1), Some(0), Some(3)];
    }
    Some(Layout { size: count * width / 8, channels, encoding, swizzle })
}

struct BufferVar {
    layout: Layout,
    /// the element type of the shader's `Buffer<T>` (and of the 4-vectors it fetches)
    component: u32,
    num: Num,
}

struct Rewriter {
    bound: u32,
    uint: u32,
    int: u32,
    float: u32,
    v2float: u32,
    glsl: u32,
    ptr_uint: u32,
    constants: HashMap<(u32, u32), u32>,
    /// declarations created on the fly (constants), emitted before the functions
    decls: Vec<u32>,
}

impl Rewriter {
    fn id(&mut self) -> u32 {
        self.bound += 1;
        self.bound - 1
    }

    fn constant(&mut self, ty: u32, bits: u32) -> u32 {
        if let Some(id) = self.constants.get(&(ty, bits)) {
            return *id;
        }
        let id = self.id();
        push(&mut self.decls, OP_CONSTANT, &[ty, id, bits]);
        self.constants.insert((ty, bits), id);
        id
    }

    fn u(&mut self, value: u32) -> u32 {
        let uint = self.uint;
        self.constant(uint, value)
    }

    fn f(&mut self, value: f32) -> u32 {
        let float = self.float;
        self.constant(float, value.to_bits())
    }

    fn op(&mut self, out: &mut Vec<u32>, op: u32, ty: u32, operands: &[u32]) -> u32 {
        let id = self.id();
        let mut words = vec![ty, id];
        words.extend_from_slice(operands);
        push(out, op, &words);
        id
    }

    /// The word at `index` of the buffer `var`.
    fn load_word(&mut self, out: &mut Vec<u32>, var: u32, index: u32) -> u32 {
        let zero = self.u(0);
        let (ptr_uint, uint) = (self.ptr_uint, self.uint);
        let ptr = self.op(out, OP_ACCESS_CHAIN, ptr_uint, &[var, zero, index]);
        self.op(out, OP_LOAD, uint, &[ptr])
    }

    /// Sign extend the low `width` bits of `raw` (uint) to an int.
    fn sign_extend(&mut self, out: &mut Vec<u32>, raw: u32, width: u32) -> u32 {
        let shift = self.u(32 - width);
        let (uint, int) = (self.uint, self.int);
        let up = self.op(out, OP_SHIFT_LEFT_LOGICAL, uint, &[raw, shift]);
        let signed = self.op(out, OP_BITCAST, int, &[up]);
        self.op(out, OP_SHIFT_RIGHT_ARITHMETIC, int, &[signed, shift])
    }

    /// Decode channel `channel` of the element `element` (uint) into its natural type.
    fn channel(&mut self, out: &mut Vec<u32>, var: u32, layout: &Layout, element: u32, channel: usize) -> (u32, Num) {
        let (offset, width) = layout.channels[channel];
        let (uint, float) = (self.uint, self.float);
        let raw = if width == 32 {
            let words = self.u(layout.size / 4);
            let base = self.op(out, OP_IMUL, uint, &[element, words]);
            let at = self.u(offset / 32);
            let index = self.op(out, OP_IADD, uint, &[base, at]);
            self.load_word(out, var, index)
        } else {
            let bits = self.u(layout.size * 8);
            let base = self.op(out, OP_IMUL, uint, &[element, bits]);
            let at = self.u(offset);
            let bit = self.op(out, OP_IADD, uint, &[base, at]);
            let five = self.u(5);
            let index = self.op(out, OP_SHIFT_RIGHT_LOGICAL, uint, &[bit, five]);
            let thirty_one = self.u(31);
            let shift = self.op(out, OP_BITWISE_AND, uint, &[bit, thirty_one]);
            let word = self.load_word(out, var, index);
            let shifted = self.op(out, OP_SHIFT_RIGHT_LOGICAL, uint, &[word, shift]);
            let mask = self.u(((1u64 << width) - 1) as u32);
            self.op(out, OP_BITWISE_AND, uint, &[shifted, mask])
        };
        let max = ((1u64 << (width - 1)) - 1) as f32;
        match layout.encoding {
            Encoding::Uint => (raw, Num::Uint),
            Encoding::Float32 => (self.op(out, OP_BITCAST, float, &[raw]), Num::Float),
            Encoding::Sint => (self.sign_extend(out, raw, width), Num::Sint),
            Encoding::Unorm => {
                let value = self.op(out, OP_CONVERT_U_TO_F, float, &[raw]);
                let scale = self.f(1.0 / ((1u64 << width) - 1) as f32);
                (self.op(out, OP_FMUL, float, &[value, scale]), Num::Float)
            }
            Encoding::Snorm => {
                let signed = self.sign_extend(out, raw, width);
                let value = self.op(out, OP_CONVERT_S_TO_F, float, &[signed]);
                let scale = self.f(1.0 / max);
                let scaled = self.op(out, OP_FMUL, float, &[value, scale]);
                let minus_one = self.f(-1.0);
                let glsl = self.glsl;
                (self.op(out, OP_EXT_INST, float, &[glsl, GLSL_FMAX, scaled, minus_one]), Num::Float)
            }
            Encoding::Half => {
                let (glsl, v2float) = (self.glsl, self.v2float);
                let pair = self.op(out, OP_EXT_INST, v2float, &[glsl, GLSL_UNPACK_HALF_2X16, raw]);
                (self.op(out, OP_COMPOSITE_EXTRACT, float, &[pair, 0]), Num::Float)
            }
        }
    }

    /// Encode `value` (a 32-bit `num`) as channel `channel` of `layout`, shifted into place in its word.
    fn encode(&mut self, out: &mut Vec<u32>, layout: &Layout, channel: usize, value: u32, num: Num) -> u32 {
        let (offset, width) = layout.channels[channel];
        let (uint, int, float, glsl) = (self.uint, self.int, self.float, self.glsl);
        let as_float = |r: &mut Self, out: &mut Vec<u32>| if num == Num::Float { value } else { r.op(out, OP_BITCAST, float, &[value]) };
        let bits = match layout.encoding {
            Encoding::Float32 | Encoding::Uint | Encoding::Sint => {
                if num == Num::Uint { value } else { self.op(out, OP_BITCAST, uint, &[value]) }
            }
            Encoding::Unorm => {
                let v = as_float(self, out);
                let (zero, one) = (self.f(0.0), self.f(1.0));
                let clamped = self.op(out, OP_EXT_INST, float, &[glsl, GLSL_FCLAMP, v, zero, one]);
                let scale = self.f(((1u64 << width) - 1) as f32);
                let scaled = self.op(out, OP_FMUL, float, &[clamped, scale]);
                let rounded = self.op(out, OP_EXT_INST, float, &[glsl, GLSL_ROUND_EVEN, scaled]);
                self.op(out, OP_CONVERT_F_TO_U, uint, &[rounded])
            }
            Encoding::Snorm => {
                let v = as_float(self, out);
                let (minus_one, one) = (self.f(-1.0), self.f(1.0));
                let clamped = self.op(out, OP_EXT_INST, float, &[glsl, GLSL_FCLAMP, v, minus_one, one]);
                let scale = self.f(((1u64 << (width - 1)) - 1) as f32);
                let scaled = self.op(out, OP_FMUL, float, &[clamped, scale]);
                let rounded = self.op(out, OP_EXT_INST, float, &[glsl, GLSL_ROUND_EVEN, scaled]);
                let signed = self.op(out, OP_CONVERT_F_TO_S, int, &[rounded]);
                self.op(out, OP_BITCAST, uint, &[signed])
            }
            Encoding::Half => {
                let v = as_float(self, out);
                let zero = self.f(0.0);
                let v2float = self.v2float;
                let pair = self.op(out, OP_COMPOSITE_CONSTRUCT, v2float, &[v, zero]);
                self.op(out, OP_EXT_INST, uint, &[glsl, GLSL_PACK_HALF_2X16, pair])
            }
        };
        if width == 32 {
            return bits;
        }
        let mask = self.u(((1u64 << width) - 1) as u32);
        let masked = self.op(out, OP_BITWISE_AND, uint, &[bits, mask]);
        if offset % 32 == 0 {
            return masked;
        }
        let shift = self.u(offset % 32);
        self.op(out, OP_SHIFT_LEFT_LOGICAL, uint, &[masked, shift])
    }

    /// Write `texel` (`components` values of type `component`) at `coordinate` of `var`. Every
    /// word of the texel is written whole: formats with texels smaller than a word would need
    /// atomics (other texels share the word) and are not supported.
    #[allow(clippy::too_many_arguments)]
    fn write(&mut self, out: &mut Vec<u32>, var: u32, layout: &Layout, coordinate: u32, texel: u32, component: u32, components: u32, num: Num) -> Result<()> {
        if layout.size % 4 != 0 {
            return Err(Error::Unsupported(format!(
                "writing a typed buffer with {}-byte texels on WebGPU (texels must fill whole 32-bit words)",
                layout.size
            )));
        }
        let (uint, ptr_uint) = (self.uint, self.ptr_uint);
        let zero = self.u(0);
        let element = self.op(out, OP_IADD, uint, &[coordinate, zero]);
        let count = self.u(layout.size / 4);
        let base = self.op(out, OP_IMUL, uint, &[element, count]);
        let mut words: Vec<Option<u32>> = vec![None; layout.size as usize / 4];
        for (i, source) in layout.swizzle.iter().enumerate() {
            let Some(channel) = source else { continue };
            // a component the texel does not have writes 0 (D3D leaves it undefined)
            let value = if (i as u32) < components {
                if components == 1 { texel } else { self.op(out, OP_COMPOSITE_EXTRACT, component, &[texel, i as u32]) }
            } else {
                self.constant(component, 0)
            };
            let bits = self.encode(out, layout, *channel, value, num);
            let word = (layout.channels[*channel].0 / 32) as usize;
            words[word] = Some(match words[word] {
                Some(previous) => self.op(out, OP_BITWISE_OR, uint, &[previous, bits]),
                None => bits,
            });
        }
        for (w, bits) in words.into_iter().enumerate() {
            let bits = bits.unwrap_or(zero);
            let at = self.u(w as u32);
            let index = self.op(out, OP_IADD, uint, &[base, at]);
            let ptr = self.op(out, OP_ACCESS_CHAIN, ptr_uint, &[var, zero, index]);
            push(out, OP_STORE, &[ptr, bits]);
        }
        Ok(())
    }

    /// A fetch/read of `coordinate` from `var`: a 4-vector of type `result`.
    fn fetch(&mut self, out: &mut Vec<u32>, var: u32, buffer: &BufferVar, result_type: u32, result: u32, coordinate: u32) {
        let zero = self.u(0);
        let uint = self.uint;
        let element = self.op(out, OP_IADD, uint, &[coordinate, zero]);
        let mut components = Vec::with_capacity(4);
        for (i, source) in buffer.layout.swizzle.iter().enumerate() {
            let value = match source {
                Some(channel) => {
                    let (value, num) = self.channel(out, var, &buffer.layout, element, *channel);
                    if num == buffer.num {
                        value
                    } else {
                        self.op(out, OP_BITCAST, buffer.component, &[value])
                    }
                }
                None => {
                    let one = if buffer.num == Num::Float { 1.0f32.to_bits() } else { 1 };
                    self.constant(buffer.component, if i == 3 { one } else { 0 })
                }
            };
            components.push(value);
        }
        let mut words = vec![result_type, result];
        words.extend_from_slice(&components);
        push(out, OP_COMPOSITE_CONSTRUCT, &words);
    }
}

/// Opcodes of the form `result type, result id, ...` (the ones a texel can come from).
fn has_result_type(op: u32) -> bool {
    matches!(op, 1 | 12 | 41..=46 | 50..=52 | 57 | 61 | 79..=83 | 95..=107 | 109..=205 | 245)
}

fn push(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    out.push(((operands.len() as u32 + 1) << 16) | op);
    out.extend_from_slice(operands);
}

/// Rewrite the buffer images of `code` (SPIR-V words); `format_of` gives the format of the
/// buffer bound at a compushady binding number (1024 + SRV index, 2048 + UAV index).
/// Modules without buffer images are returned unchanged.
pub(crate) fn rewrite(code: &[u8], format_of: impl Fn(u32) -> Option<Format>) -> Result<Vec<u8>> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return Ok(code.to_vec());
    }
    let mut instructions = Vec::new();
    let mut offset = 5;
    while offset < words.len() {
        let (op, len) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if len == 0 || offset + len > words.len() {
            return Ok(code.to_vec());
        }
        instructions.push((op, &words[offset..offset + len]));
        offset += len;
    }

    // types, buffer image variables and their bindings
    let mut ints = HashMap::new(); // id -> signed
    let mut floats = HashMap::new(); // id -> width
    let mut vectors = HashMap::new(); // id -> (component, count)
    let mut buffer_images = HashMap::new(); // image type -> (sampled type, storage?)
    let mut pointers = HashMap::new(); // pointer type -> image type
    let mut bindings = HashMap::new();
    let mut glsl = None;
    let mut vars = Vec::new();
    let mut value_types = HashMap::new(); // value id -> type
    for (op, w) in &instructions {
        if has_result_type(*op) && w.len() >= 3 {
            value_types.insert(w[2], w[1]);
        }
        match *op {
            OP_TYPE_INT if w[2] == 32 => {
                ints.insert(w[1], w[3] != 0);
            }
            OP_TYPE_FLOAT => {
                floats.insert(w[1], w[2]);
            }
            OP_TYPE_VECTOR => {
                vectors.insert(w[1], (w[2], w[3]));
            }
            OP_TYPE_IMAGE if w[3] == DIM_BUFFER => {
                buffer_images.insert(w[1], (w[2], w[7] == 2));
            }
            OP_TYPE_POINTER if w[2] == STORAGE_UNIFORM_CONSTANT && buffer_images.contains_key(&w[3]) => {
                pointers.insert(w[1], w[3]);
            }
            OP_VARIABLE if pointers.contains_key(&w[1]) => vars.push((w[2], pointers[&w[1]])),
            OP_DECORATE if w[2] == DEC_BINDING => {
                bindings.insert(w[1], w[3]);
            }
            OP_EXT_INST_IMPORT if w[2..].iter().flat_map(|x| x.to_le_bytes()).take_while(|b| *b != 0).eq(*b"GLSL.std.450") => glsl = Some(w[1]),
            _ => {}
        }
    }
    if vars.is_empty() {
        return Ok(code.to_vec());
    }
    let find = |signed: bool| ints.iter().find(|(_, s)| **s == signed).map(|(id, _)| *id);
    let float = floats.iter().find(|(_, w)| **w == 32).map(|(id, _)| *id);

    let mut r = Rewriter { bound: words[3], uint: 0, int: 0, float: 0, v2float: 0, glsl: 0, ptr_uint: 0, constants: HashMap::new(), decls: Vec::new() };
    // declarations emitted before the functions (types first: the constants use them)
    let mut types = Vec::new();
    r.uint = find(false).unwrap_or_else(|| {
        let id = r.id();
        push(&mut types, OP_TYPE_INT, &[id, 32, 0]);
        id
    });
    r.int = find(true).unwrap_or_else(|| {
        let id = r.id();
        push(&mut types, OP_TYPE_INT, &[id, 32, 1]);
        id
    });
    r.float = float.unwrap_or_else(|| {
        let id = r.id();
        push(&mut types, OP_TYPE_FLOAT, &[id, 32]);
        id
    });
    r.v2float = vectors.iter().find(|(_, (c, n))| *c == r.float && *n == 2).map(|(id, _)| *id).unwrap_or_else(|| {
        let id = r.id();
        push(&mut types, OP_TYPE_VECTOR, &[id, r.float, 2]);
        id
    });
    let new_glsl = glsl.is_none();
    r.glsl = glsl.unwrap_or_else(|| r.id());
    let array = r.id();
    let (block_ro, block_rw) = (r.id(), r.id());
    let (ptr_ro, ptr_rw) = (r.id(), r.id());
    r.ptr_uint = r.id();
    push(&mut types, OP_TYPE_RUNTIME_ARRAY, &[array, r.uint]);
    push(&mut types, OP_TYPE_STRUCT, &[block_ro, array]);
    push(&mut types, OP_TYPE_STRUCT, &[block_rw, array]);
    push(&mut types, OP_TYPE_POINTER, &[ptr_ro, STORAGE_STORAGE_BUFFER, block_ro]);
    push(&mut types, OP_TYPE_POINTER, &[ptr_rw, STORAGE_STORAGE_BUFFER, block_rw]);
    push(&mut types, OP_TYPE_POINTER, &[r.ptr_uint, STORAGE_STORAGE_BUFFER, r.uint]);

    let mut decorations = Vec::new();
    push(&mut decorations, OP_DECORATE, &[array, DEC_ARRAY_STRIDE, 4]);
    for block in [block_ro, block_rw] {
        push(&mut decorations, OP_DECORATE, &[block, DEC_BLOCK]);
        push(&mut decorations, OP_MEMBER_DECORATE, &[block, 0, DEC_OFFSET, 0]);
    }
    push(&mut decorations, OP_MEMBER_DECORATE, &[block_ro, 0, DEC_NON_WRITABLE]);

    let mut buffers = HashMap::new();
    let mut variables = Vec::new();
    for (var, image) in &vars {
        let (sampled, storage) = buffer_images[image];
        let binding = *bindings.get(var).ok_or_else(|| Error::Unsupported("typed buffer without a binding on WebGPU".into()))?;
        let slot = if binding >= 2048 { format!("u{}", binding - 2048) } else { format!("t{}", binding.saturating_sub(1024)) };
        let format = format_of(binding).ok_or_else(|| Error::Value(format!("typed buffer {slot} needs a Buffer with a format on WebGPU")))?;
        let layout = layout(format).ok_or_else(|| Error::Unsupported(format!("typed buffer format {format:?} ({slot}) on WebGPU")))?;
        let num = match (ints.get(&sampled), floats.contains_key(&sampled)) {
            (Some(true), _) => Num::Sint,
            (Some(false), _) => Num::Uint,
            (None, true) => Num::Float,
            _ => return Err(Error::Unsupported(format!("typed buffer element type ({slot}) on WebGPU"))),
        };
        let read_only = !storage;
        push(&mut variables, OP_VARIABLE, &[if read_only { ptr_ro } else { ptr_rw }, *var, STORAGE_STORAGE_BUFFER]);
        if read_only {
            push(&mut decorations, OP_DECORATE, &[*var, DEC_NON_WRITABLE]);
        }
        buffers.insert(*var, BufferVar { layout, component: sampled, num });
    }

    // the function bodies
    let first_function = instructions.iter().position(|(op, _)| *op == OP_FUNCTION).unwrap_or(instructions.len());
    let mut loaded = HashMap::new(); // loaded image id -> variable
    let mut body = Vec::new();
    for (op, w) in &instructions[first_function..] {
        match *op {
            OP_LOAD if buffers.contains_key(&w[3]) => {
                loaded.insert(w[2], w[3]);
            }
            OP_IMAGE_FETCH | OP_IMAGE_READ if loaded.contains_key(&w[3]) => {
                let var = loaded[&w[3]];
                r.fetch(&mut body, var, &buffers[&var], w[1], w[2], w[4]);
            }
            OP_IMAGE_WRITE if loaded.contains_key(&w[1]) => {
                let var = loaded[&w[1]];
                let (coordinate, texel) = (w[2], w[3]);
                // the texel is a scalar or a vector of the buffer's element type
                let texel_type = value_types.get(&texel).copied().unwrap_or(0);
                let (component, components) = vectors.get(&texel_type).copied().unwrap_or((texel_type, 1));
                let num = match (ints.get(&component), floats.contains_key(&component)) {
                    (Some(true), _) => Num::Sint,
                    (Some(false), _) => Num::Uint,
                    (None, true) => Num::Float,
                    _ => buffers[&var].num,
                };
                r.write(&mut body, var, &buffers[&var].layout, coordinate, texel, component, components, num)?;
            }
            OP_IMAGE_QUERY_SIZE if loaded.contains_key(&w[3]) => {
                let var = loaded[&w[3]];
                let size = buffers[&var].layout.size;
                let uint = r.uint;
                let words = r.op(&mut body, OP_ARRAY_LENGTH, uint, &[var, 0]);
                let four = r.u(4);
                let bytes = r.op(&mut body, OP_IMUL, uint, &[words, four]);
                let size = r.u(size);
                if w[1] == uint {
                    push(&mut body, OP_UDIV, &[uint, w[2], bytes, size]);
                } else {
                    let count = r.op(&mut body, OP_UDIV, uint, &[bytes, size]);
                    push(&mut body, OP_BITCAST, &[w[1], w[2], count]);
                }
            }
            _ => body.extend_from_slice(w),
        }
    }

    // assemble: header, preamble (minus the buffer capabilities, plus GLSL.std.450),
    // decorations, types (minus the old variables), new declarations, functions
    let mut out = words[..5].to_vec();
    let first_type = instructions.iter().position(|(op, _)| (19..=39).contains(op)).unwrap_or(first_function);
    for (i, (op, w)) in instructions[..first_function].iter().enumerate() {
        if i == first_type {
            out.extend_from_slice(&decorations);
        }
        match *op {
            OP_CAPABILITY if matches!(w[1], CAP_SAMPLED_BUFFER | CAP_IMAGE_BUFFER) => {}
            OP_MEMORY_MODEL if new_glsl => {
                let mut name = b"GLSL.std.450\0\0\0\0".to_vec();
                name.truncate(16);
                let mut operands = vec![r.glsl];
                operands.extend(name.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])));
                push(&mut out, OP_EXT_INST_IMPORT, &operands);
                out.extend_from_slice(w);
            }
            OP_VARIABLE if buffers.contains_key(&w[2]) => {}
            // the buffer images are gone: naga does not read their types either
            OP_TYPE_IMAGE if buffer_images.contains_key(&w[1]) => {}
            OP_TYPE_POINTER if pointers.contains_key(&w[1]) => {}
            OP_NAME if loaded.contains_key(&w[1]) => {}
            _ => out.extend_from_slice(w),
        }
    }
    out.extend_from_slice(&types);
    out.extend_from_slice(&r.decls);
    out.extend_from_slice(&variables);
    out.extend_from_slice(&body);
    out[3] = r.bound;
    Ok(out.iter().flat_map(|w| w.to_le_bytes()).collect())
}
