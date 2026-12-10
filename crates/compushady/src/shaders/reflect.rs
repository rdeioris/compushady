//! Shader reflection: the name, class and slot of every resource a shader uses, so pipelines
//! can be given resources by name (as CompushadyUnreal does) instead of by slot.

use std::collections::BTreeMap;

use crate::{BindingClass, Error, Resource, Result, Sampler};

/// One resource of a shader: `name` as written in the source, bound at `slot` of `class`
/// (CBV `b#`, SRV `t#`, UAV `u#`, sampler `s#`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderBinding {
    pub name: String,
    pub class: BindingClass,
    pub slot: u32,
}

/// The resources of a shader (or of several stages of a pipeline).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reflection {
    pub bindings: Vec<ShaderBinding>,
}

/// Resources (and samplers) by slot with the holes left by dropped resources as `None`.
pub(crate) struct ResolvedSlots<'a> {
    pub cbv: Vec<Option<&'a Resource>>,
    pub srv: Vec<Option<&'a Resource>>,
    pub uav: Vec<Option<&'a Resource>>,
    pub samplers: Vec<Option<&'a Sampler>>,
}

/// Resources (and samplers) by slot, from named bindings ([`Reflection::resolve`]).
#[derive(Default)]
pub struct ResolvedBindings<'a> {
    pub cbv: Vec<&'a Resource>,
    pub srv: Vec<&'a Resource>,
    pub uav: Vec<&'a Resource>,
    pub samplers: Vec<&'a Sampler>,
}

pub(crate) fn class_letter(class: BindingClass) -> char {
    match class {
        BindingClass::Cbv => 'b',
        BindingClass::Srv => 't',
        BindingClass::Uav => 'u',
        BindingClass::Sampler => 's',
    }
}

fn class_of_binding(binding: u32) -> Option<(BindingClass, u32)> {
    [BindingClass::Sampler, BindingClass::Uav, BindingClass::Srv, BindingClass::Cbv]
        .into_iter()
        .find(|c| binding >= c.spirv_base())
        .filter(|c| binding - c.spirv_base() < 1024)
        .map(|c| (c, binding - c.spirv_base()))
}

impl ResolvedSlots<'_> {
    fn has(&self, class: BindingClass, slot: u32) -> bool {
        let slot = slot as usize;
        match class {
            BindingClass::Cbv => self.cbv.get(slot).is_some_and(Option::is_some),
            BindingClass::Srv => self.srv.get(slot).is_some_and(Option::is_some),
            BindingClass::Uav => self.uav.get(slot).is_some_and(Option::is_some),
            BindingClass::Sampler => self.samplers.get(slot).is_some_and(Option::is_some),
        }
    }
}

/// A resource of the shader nothing is bound to, for [`unbound_error`]: `t1 ('name')`, with the
/// stages reading it when known (`t1 ('name', stage 1)`).
pub(crate) fn unbound_item(b: &ShaderBinding, stages: &[usize]) -> String {
    let stages = match stages {
        [] => String::new(),
        [s] => format!(", stage {s}"),
        many => format!(", stages {}", many.iter().map(|s| s.to_string()).collect::<Vec<_>>().join(" and ")),
    };
    format!("{}{} ('{}'{stages})", class_letter(b.class), b.slot, b.name)
}

/// The error for resources the shader reads and nothing is bound to, on every backend.
pub(crate) fn unbound_error(items: &[String]) -> Error {
    let (it, is) = if items.len() == 1 { ("it", "is") } else { ("them", "are") };
    Error::Value(format!("no resource for {}: the shader reads {it} but none {is} bound", items.join(", ")))
}

impl Reflection {
    /// The binding called `name`.
    pub fn get(&self, name: &str) -> Option<&ShaderBinding> {
        self.bindings.iter().find(|b| b.name == name)
    }

    /// The resources of two stages together (a vertex and a pixel shader): a name used by both
    /// must be the same binding.
    pub fn merge(&self, other: &Reflection) -> Result<Reflection> {
        let mut out = self.clone();
        for b in &other.bindings {
            match out.get(&b.name) {
                Some(existing) if existing != b => {
                    return Err(Error::Value(format!(
                        "'{}' is {}{} in one stage and {}{} in another",
                        b.name,
                        class_letter(existing.class),
                        existing.slot,
                        class_letter(b.class),
                        b.slot
                    )));
                }
                Some(_) => {}
                None => out.bindings.push(b.clone()),
            }
        }
        Ok(out)
    }

    /// Resources and samplers ordered by slot from `(name, resource)` and `(name, sampler)`
    /// pairs. Every name must be a resource of the shader (of the right kind), and every
    /// resource of the shader must be named, wherever its slot is. A slot no resource of the shader
    /// has (the compiler dropped an unused one, leaving a hole) cannot be given here: pipelines
    /// take such holes ([`ComputeDesc::named`](crate::ComputeDesc::named)), these lists cannot.
    pub fn resolve<'a>(&self, resources: &[(&str, &'a Resource)], samplers: &[(&str, &'a Sampler)]) -> Result<ResolvedBindings<'a>> {
        let slots = self.resolve_slots(resources, samplers)?;
        let missing: Vec<String> = self.bindings.iter().filter(|b| !slots.has(b.class, b.slot)).map(|b| unbound_item(b, &[])).collect();
        if !missing.is_empty() {
            return Err(unbound_error(&missing));
        }
        let holes = |letter: char, n: Vec<bool>| n.into_iter().enumerate().filter(|(_, bound)| !bound).map(move |(s, _)| format!("{letter}{s}"));
        let bound = |l: &[Option<&Resource>]| l.iter().map(Option::is_some).collect::<Vec<_>>();
        let holes: Vec<String> = holes('b', bound(&slots.cbv))
            .chain(holes('t', bound(&slots.srv)))
            .chain(holes('u', bound(&slots.uav)))
            .chain(holes('s', slots.samplers.iter().map(Option::is_some).collect()))
            .collect();
        if !holes.is_empty() {
            return Err(Error::Value(format!("holes at {}: no resource of the shader is there (unused ones are removed by the compiler), and these lists cannot leave one", holes.join(", "))));
        }
        Ok(ResolvedBindings {
            cbv: slots.cbv.into_iter().flatten().collect(),
            srv: slots.srv.into_iter().flatten().collect(),
            uav: slots.uav.into_iter().flatten().collect(),
            samplers: slots.samplers.into_iter().flatten().collect(),
        })
    }

    /// The named resources by slot, a slot below the highest bound one that no name took
    /// `None` (a hole, or a resource of the shader left unbound: pipelines check the stages
    /// for those, [`resolve`](Self::resolve) the whole reflection).
    pub(crate) fn resolve_slots<'a>(&self, resources: &[(&str, &'a Resource)], samplers: &[(&str, &'a Sampler)]) -> Result<ResolvedSlots<'a>> {
        let lookup = |name: &str| {
            self.get(name).ok_or_else(|| {
                let known: Vec<&str> = self.bindings.iter().map(|b| b.name.as_str()).collect();
                Error::Value(format!("the shader has no resource called '{name}' (unused resources are removed by the compiler; known: {})", known.join(", ")))
            })
        };
        let mut slots: [BTreeMap<u32, (&str, usize)>; 4] = Default::default();
        let index = |c: BindingClass| match c {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => 3,
        };
        for (i, (name, _)) in resources.iter().enumerate() {
            let b = lookup(name)?;
            if b.class == BindingClass::Sampler {
                return Err(Error::Value(format!("'{name}' is a sampler (s{}): pass a Sampler", b.slot)));
            }
            if slots[index(b.class)].insert(b.slot, (name, i)).is_some() {
                return Err(Error::Value(format!("'{name}' is bound twice")));
            }
        }
        for (i, (name, _)) in samplers.iter().enumerate() {
            let b = lookup(name)?;
            if b.class != BindingClass::Sampler {
                return Err(Error::Value(format!("'{name}' is {}{}, not a sampler", class_letter(b.class), b.slot)));
            }
            if slots[3].insert(b.slot, (name, i)).is_some() {
                return Err(Error::Value(format!("'{name}' is bound twice")));
            }
        }
        let list = |map: &BTreeMap<u32, (&str, usize)>| -> Vec<Option<usize>> {
            let len = map.keys().next_back().map_or(0, |last| last + 1);
            (0..len).map(|s| map.get(&s).map(|&(_, i)| i)).collect()
        };
        let pick = |m: &BTreeMap<u32, (&str, usize)>| list(m).into_iter().map(|i| i.map(|i| resources[i].1)).collect();
        Ok(ResolvedSlots {
            cbv: pick(&slots[0]),
            srv: pick(&slots[1]),
            uav: pick(&slots[2]),
            samplers: list(&slots[3]).into_iter().map(|i| i.map(|i| samplers[i].1)).collect(),
        })
    }

    /// Slot of `name` in `class` (for rebinding by name).
    pub fn slot(&self, name: &str, class_hint: Option<BindingClass>) -> Result<(BindingClass, u32)> {
        let b = self.get(name).ok_or_else(|| Error::Value(format!("the shader has no resource called '{name}'")))?;
        if let Some(c) = class_hint {
            if c != b.class {
                return Err(Error::Value(format!("'{name}' is {}{}", class_letter(b.class), b.slot)));
            }
        }
        Ok((b.class, b.slot))
    }
}

/// Declared view: reflect SPIR-V in compushady's binding model (set 0, CBV 0+, SRV 1024+, UAV
/// 2048+, samplers 3072+), every binding that has a debug name, used or only declared.
pub fn reflect_spirv(code: &[u8]) -> Result<Reflection> {
    reflect_spirv_with(code, false)
}

/// Used view: as [`reflect_spirv`], but only the bindings the module's functions use: a variable only
/// declared (an unused resource kept by an unoptimized compile, or by glslang) is left out, as
/// an optimizing compile would drop it, and its slot is a hole. What pipelines check.
pub fn reflect_spirv_used(code: &[u8]) -> Result<Reflection> {
    reflect_spirv_with(code, true)
}

/// The words of an instruction inside a function that may be ids (a global variable among
/// them): every operand but the literals of the instructions that have some.
fn id_operands(opcode: u32, op: &[u32]) -> &[u32] {
    let upto = |n: usize| &op[1..op.len().min(n)];
    match opcode {
        // OpLine (file id, line, column): the file is a string; OpNoLine has nothing.
        8 | 317 => &[],
        // OpExtInst: type, result, set, instruction number (literal), operands.
        12 if op.len() > 4 => &op[5..],
        // OpLoad: type, result, pointer, memory operands.
        61 => upto(4),
        // OpStore and OpCopyMemory: two pointers, memory operands.
        62 | 63 => upto(3),
        // OpCopyMemorySized: two pointers and a size, memory operands.
        64 => upto(4),
        // OpArrayLength: type, result, structure pointer, member (literal).
        68 => upto(4),
        // OpVectorShuffle: type, result, two vectors, components (literals).
        79 => upto(5),
        // OpCompositeExtract: type, result, composite, indices (literals).
        81 => upto(4),
        // OpCompositeInsert: type, result, object, composite, indices (literals).
        82 => upto(5),
        // Image instructions take loaded images, never a variable; their operand masks are
        // literals.
        87..=99 | 305..=315 => &[],
        // OpLoopMerge (merge, continue, control...), OpSelectionMerge (merge, control):
        // blocks, not variables.
        246 | 247 => &[],
        // OpBranchConditional: condition, two blocks, weights (literals).
        250 => upto(2),
        // OpSwitch: selector, default, (literal, block) pairs.
        251 => upto(2),
        // Group operations with a GroupOperation (literal) after the scope.
        342 | 349..=364 if op.len() > 4 => &op[5..],
        _ => &op[1..],
    }
}

/// The global variables the entry points of SPIR-V 1.4+ list (every one they use), or `None`
/// before 1.4, where only inputs and outputs are listed.
fn entry_point_interfaces(words: &[u32]) -> Option<std::collections::HashSet<u32>> {
    if words[1] < 0x0001_0400 {
        return None;
    }
    let mut out = std::collections::HashSet::new();
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        let op = &words[offset..offset + size];
        // OpEntryPoint: model, function, name (a nul-terminated string), interface ids.
        if opcode == 15 && size > 3 {
            let name_words = op[3..].iter().position(|w| w.to_le_bytes().contains(&0)).map_or(op.len(), |i| i + 1);
            out.extend(op.iter().skip(3 + name_words));
        }
        offset += size;
    }
    Some(out)
}

/// What a resource takes in Metal compute MSL: a buffer index, a texture index or a sampler
/// index (SPIRV-Cross numbers each kind on its own).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MslKind {
    Buffer,
    Texture,
    Sampler,
}

/// A slot the compute MSL numbers: its binding (an unnamed one is called by its slot) and kind.
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct MslSlot {
    pub binding: ShaderBinding,
    pub kind: MslKind,
}

/// Every binding SPIR-V declares in set 0, named or not, with its Metal kind: what SPIRV-Cross
/// numbers when it makes compute MSL.
pub(crate) fn spirv_msl_slots(code: &[u8]) -> Result<Vec<MslSlot>> {
    let declared = reflect_spirv_inner(code, false, true)?;
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // Variables by id (pointer type, storage class), pointers (pointee), arrays (element), and
    // the image and sampler types (anything else, acceleration structures too, takes a buffer).
    let (mut vars, mut pointers, mut arrays) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
    let (mut bindings, mut images, mut samplers) = (BTreeMap::new(), Vec::new(), Vec::new());
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        let op = &words[offset..offset + size];
        match opcode {
            59 if size > 3 => {
                vars.insert(op[2], (op[1], op[3]));
            }
            32 if size > 3 => {
                pointers.insert(op[1], op[3]);
            }
            28 | 29 if size > 2 => {
                arrays.insert(op[1], op[2]);
            }
            25 | 27 if size > 1 => images.push(op[1]),
            26 if size > 1 => samplers.push(op[1]),
            71 if size > 3 && op[2] == 33 => {
                bindings.insert(op[3], op[1]);
            }
            _ => {}
        }
        offset += size;
    }
    let kind = |b: &ShaderBinding| -> MslKind {
        if b.class == BindingClass::Sampler {
            return MslKind::Sampler;
        }
        let Some(&(pointer, storage)) = bindings.get(&(b.class.spirv_base() + b.slot)).and_then(|id| vars.get(id)) else { return MslKind::Buffer };
        // Uniform and StorageBuffer: buffers. UniformConstant: by the type behind arrays.
        if storage != 0 {
            return MslKind::Buffer;
        }
        let mut ty = pointers.get(&pointer).copied().unwrap_or(0);
        while let Some(&element) = arrays.get(&ty) {
            ty = element;
        }
        if images.contains(&ty) {
            MslKind::Texture
        } else if samplers.contains(&ty) {
            MslKind::Sampler
        } else {
            MslKind::Buffer
        }
    };
    Ok(declared.bindings.into_iter().map(|b| MslSlot { kind: kind(&b), binding: b }).collect())
}

/// Every binding SPIR-V declares in set 0, named or not (an unnamed one is called by its slot,
/// `b0`): which slots a blob without debug names (naga's SPIR-V in the browser) has.
pub(crate) fn reflect_spirv_slots(code: &[u8]) -> Result<Reflection> {
    reflect_spirv_inner(code, false, true)
}

/// The bindings of set 0 the module's functions use, named or not (an unnamed one is called by
/// its slot): what a pipeline binding by slot must be given.
pub(crate) fn reflect_spirv_slots_used(code: &[u8]) -> Result<Reflection> {
    reflect_spirv_inner(code, true, true)
}

fn reflect_spirv_with(code: &[u8], used_only: bool) -> Result<Reflection> {
    reflect_spirv_inner(code, used_only, false)
}

fn reflect_spirv_inner(code: &[u8], used_only: bool, unnamed: bool) -> Result<Reflection> {
    if code.len() % 4 != 0 || code.len() < 20 {
        return Err(Error::Value("invalid SPIR-V".into()));
    }
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words[0] != 0x0723_0203 {
        return Err(Error::Value("invalid SPIR-V (bad magic)".into()));
    }
    let mut names: BTreeMap<u32, String> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut sets: BTreeMap<u32, u32> = BTreeMap::new();
    // Every id an instruction inside a function refers to (SPIR-V before 1.4).
    let mut referenced: std::collections::HashSet<u32> = std::collections::HashSet::new();
    let mut in_functions = false;
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        let op = &words[offset..offset + size];
        // OpFunction: the functions start here, after every global declaration.
        in_functions |= opcode == 54;
        if in_functions {
            referenced.extend(id_operands(opcode, op));
        }
        match opcode {
            // OpName %id "name"
            5 if size > 2 => {
                let bytes: Vec<u8> = op[2..].iter().flat_map(|w| w.to_le_bytes()).collect();
                let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                names.insert(op[1], String::from_utf8_lossy(&bytes[..end]).into_owned());
            }
            // OpDecorate %id Binding n / DescriptorSet n
            71 if size > 3 && op[2] == 33 => {
                bindings.insert(op[1], op[3]);
            }
            71 if size > 3 && op[2] == 34 => {
                sets.insert(op[1], op[3]);
            }
            _ => {}
        }
        offset += size;
    }
    let referenced = entry_point_interfaces(&words).unwrap_or(referenced);
    let mut out = Reflection::default();
    for (id, binding) in bindings {
        if sets.get(&id).copied().unwrap_or(0) != 0 || (used_only && !referenced.contains(&id)) {
            continue;
        }
        let Some((class, slot)) = class_of_binding(binding) else { continue };
        let name = match names.get(&id).filter(|n| !n.is_empty()) {
            Some(name) => name.clone(),
            None if unnamed => format!("{}{slot}", class_letter(class)),
            None => continue,
        };
        out.bindings.push(ShaderBinding { name, class, slot });
    }
    out.bindings.sort_by_key(|b| (b.class as u32, b.slot));
    Ok(out)
}

/// The name of the push constants of SPIR-V (its `PushConstant` variable), when it has them.
#[cfg(feature = "dxc")]
pub(crate) fn spirv_push_constant(code: &[u8]) -> Option<String> {
    let words: Vec<u32> = code.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return None;
    }
    let mut names: BTreeMap<u32, String> = BTreeMap::new();
    let mut push = None;
    let mut offset = 5;
    while offset < words.len() {
        let (opcode, size) = (words[offset] & 0xffff, (words[offset] >> 16) as usize);
        if size == 0 || offset + size > words.len() {
            break;
        }
        let op = &words[offset..offset + size];
        match opcode {
            // OpName %id "name"
            5 if size > 2 => {
                let bytes: Vec<u8> = op[2..].iter().flat_map(|w| w.to_le_bytes()).collect();
                let end = bytes.iter().position(|b| *b == 0).unwrap_or(bytes.len());
                names.insert(op[1], String::from_utf8_lossy(&bytes[..end]).into_owned());
            }
            // OpVariable %type %id PushConstant
            59 if size > 3 && op[3] == 9 => push = Some(op[2]),
            _ => {}
        }
        offset += size;
    }
    push.and_then(|id| names.remove(&id))
}

/// Reflect a naga module already remapped to compushady's model: every resource it declares,
/// or with `used` only those it says an entry point uses.
#[cfg(feature = "naga")]
pub(crate) fn reflect_naga(module: &naga::Module, used: Option<&dyn Fn(naga::Handle<naga::GlobalVariable>) -> bool>) -> Reflection {
    let mut out = Reflection::default();
    for (handle, var) in module.global_variables.iter() {
        if used.is_some_and(|used| !used(handle)) {
            continue;
        }
        let (Some(name), Some(binding)) = (&var.name, &var.binding) else { continue };
        if binding.group != 0 {
            continue;
        }
        if let Some((class, slot)) = class_of_binding(binding.binding) {
            out.bindings.push(ShaderBinding { name: name.clone(), class, slot });
        }
    }
    out.bindings.sort_by_key(|b| (b.class as u32, b.slot));
    out
}
