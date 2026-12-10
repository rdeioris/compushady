//! Push constants (immediates) that HLSL cannot lay out, for naga modules written as HLSL:
//! by wgpu over DX12, and by compushady for WGSL and GLSL shaders on D3D12.
//!
//! The immediates of a module become an HLSL constant buffer, and HLSL packs those by its own
//! rules whatever the offsets of the module: every array element and every nested struct
//! starts a new 16-byte row, and a vector never crosses one. A `uint values[2]` that the
//! shader (and Vulkan, and Metal) reads at offsets 0 and 4 would be read at 0 and 16.
//!
//! Scalars are the one thing HLSL places anywhere, so the block becomes a struct of its
//! scalars, each at its offset, and every entry point starts by composing the block the
//! shader declared from them into a private variable, which the shader reads in place of the
//! immediates.

use naga::{AddressSpace, Expression, GlobalVariable, Handle, Module, Scalar, Span, Statement, StructMember, Type, TypeInner};

/// What a value of a type is composed of, down to its scalars.
enum Shape {
    Scalar(Scalar),
    /// A vector, matrix, array or struct: its type and its parts with their offsets in it.
    Composite(Handle<Type>, Vec<(u32, Shape)>),
}

fn shape(module: &mut Module, ty: Handle<Type>) -> Option<Shape> {
    Some(match module.types[ty].inner.clone() {
        TypeInner::Scalar(scalar) => Shape::Scalar(scalar),
        TypeInner::Vector { size, scalar } => Shape::Composite(ty, (0..size as u32).map(|i| (i * scalar.width as u32, Shape::Scalar(scalar))).collect()),
        TypeInner::Matrix { columns, rows, scalar } => {
            // naga's own layout: columns one after the other, aligned as vectors are
            let stride = scalar.width as u32 * if rows == naga::VectorSize::Bi { 2 } else { 4 };
            let column = module.types.insert(Type { name: None, inner: TypeInner::Vector { size: rows, scalar } }, Span::UNDEFINED);
            let mut parts = Vec::new();
            for c in 0..columns as u32 {
                parts.push((c * stride, shape(module, column)?));
            }
            Shape::Composite(ty, parts)
        }
        TypeInner::Array { base, size: naga::ArraySize::Constant(count), stride } => {
            let mut parts = Vec::new();
            for i in 0..count.get() {
                parts.push((i * stride, shape(module, base)?));
            }
            Shape::Composite(ty, parts)
        }
        TypeInner::Struct { members, .. } => {
            let mut parts = Vec::new();
            for member in members {
                parts.push((member.offset, shape(module, member.ty)?));
            }
            Shape::Composite(ty, parts)
        }
        _ => return None,
    })
}

/// HLSL would place a member of this type at `offset` somewhere else, or its parts.
fn misplaced(module: &Module, ty: Handle<Type>, offset: u32) -> bool {
    match module.types[ty].inner {
        TypeInner::Vector { size, scalar } => offset / 16 != (offset + size as u32 * scalar.width as u32 - 1) / 16,
        TypeInner::Array { .. } | TypeInner::Struct { .. } => true,
        _ => false,
    }
}

/// The scalars of `shape` at `offset`, in order, as members of the new block.
fn scalars(module: &mut Module, shape: &Shape, offset: u32, out: &mut Vec<StructMember>) {
    match shape {
        Shape::Scalar(scalar) => {
            let ty = module.types.insert(Type { name: None, inner: TypeInner::Scalar(*scalar) }, Span::UNDEFINED);
            out.push(StructMember { name: Some(format!("at{offset}")), ty, binding: None, offset });
        }
        Shape::Composite(_, parts) => parts.iter().for_each(|(at, part)| scalars(module, part, offset + at, out)),
    }
}

/// Expressions that load `shape` from the scalars of the block `global`, the next one being
/// member `next`.
fn compose(expressions: &mut naga::Arena<Expression>, global: Handle<Expression>, shape: &Shape, next: &mut u32) -> Handle<Expression> {
    match shape {
        Shape::Scalar(_) => {
            let pointer = expressions.append(Expression::AccessIndex { base: global, index: *next }, Span::UNDEFINED);
            *next += 1;
            expressions.append(Expression::Load { pointer }, Span::UNDEFINED)
        }
        Shape::Composite(ty, parts) => {
            let components = parts.iter().map(|(_, part)| compose(expressions, global, part, next)).collect();
            expressions.append(Expression::Compose { ty: *ty, components }, Span::UNDEFINED)
        }
    }
}

/// Rewrite the immediates of `module`: `always`, or only when HLSL would not read them where
/// the module does (blocks of plain scalars, vectors and matrices are then left alone).
pub(crate) fn rewrite(module: &mut Module, always: bool) {
    let Some((handle, block)) = module.global_variables.iter().find(|(_, g)| g.space == AddressSpace::Immediate).map(|(h, g)| (h, g.ty)) else { return };
    let TypeInner::Struct { members, span } = module.types[block].inner.clone() else { return };
    if !always && !members.iter().any(|m| misplaced(module, m.ty, m.offset)) {
        return;
    }
    let Some(shape) = shape(module, block) else { return };
    let mut flat = Vec::new();
    scalars(module, &shape, 0, &mut flat);
    // HLSL has no scalar narrower than its 4-byte rows to keep in place
    if flat.is_empty() || flat.iter().any(|m| !matches!(module.types[m.ty].inner, TypeInner::Scalar(s) if s.width >= 4)) || flat.windows(2).any(|w| w[0].offset >= w[1].offset) {
        return;
    }
    let scalars = module.types.insert(Type { name: Some("compushady_immediates".into()), inner: TypeInner::Struct { members: flat, span } }, Span::UNDEFINED);
    let template = module.global_variables[handle].clone();
    let copy = module.global_variables.append(GlobalVariable { name: Some("compushady_immediates_copy".into()), space: AddressSpace::Private, binding: None, init: None, ..template }, Span::UNDEFINED);
    module.global_variables.get_mut(handle).ty = scalars;

    let redirect = |expressions: &mut naga::Arena<Expression>| {
        for (_, e) in expressions.iter_mut() {
            if matches!(e, Expression::GlobalVariable(g) if *g == handle) {
                *e = Expression::GlobalVariable(copy);
            }
        }
    };
    for (_, function) in module.functions.iter_mut() {
        redirect(&mut function.expressions);
    }
    for entry in module.entry_points.iter_mut() {
        let function = &mut entry.function;
        redirect(&mut function.expressions);
        // Globals need no emitting: the range starts after them.
        let source = function.expressions.append(Expression::GlobalVariable(handle), Span::UNDEFINED);
        let pointer = function.expressions.append(Expression::GlobalVariable(copy), Span::UNDEFINED);
        let value = compose(&mut function.expressions, source, &shape, &mut 0);
        let first = function.expressions.range_from(pointer.index() + 1);
        let mut body = naga::Block::new();
        body.push(Statement::Emit(first), Span::UNDEFINED);
        body.push(Statement::Store { pointer, value }, Span::UNDEFINED);
        body.extend_block(std::mem::take(&mut function.body));
        function.body = body;
    }
}
