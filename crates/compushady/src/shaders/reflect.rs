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

fn class_letter(class: BindingClass) -> char {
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
    /// pairs. Every name must be a resource of the shader (of the right kind), and every slot
    /// up to the highest one bound in a class must be named. A slot no resource of the shader
    /// has (the compiler dropped an unused one, leaving a hole) cannot be given here: pipelines
    /// take such holes ([`ComputeDesc::named`](crate::ComputeDesc::named)), these lists cannot.
    pub fn resolve<'a>(&self, resources: &[(&str, &'a Resource)], samplers: &[(&str, &'a Sampler)]) -> Result<ResolvedBindings<'a>> {
        let slots = self.resolve_slots(resources, samplers)?;
        let holes = |letter: char, n: Vec<bool>| n.into_iter().enumerate().filter(|(_, bound)| !bound).map(move |(s, _)| format!("{letter}{s}"));
        let bound = |l: &[Option<&Resource>]| l.iter().map(Option::is_some).collect::<Vec<_>>();
        let holes: Vec<String> = holes('b', bound(&slots.cbv))
            .chain(holes('t', bound(&slots.srv)))
            .chain(holes('u', bound(&slots.uav)))
            .chain(holes('s', slots.samplers.iter().map(Option::is_some).collect()))
            .collect();
        if !holes.is_empty() {
            return Err(Error::Value(format!("no resource for {} (no resource of the shader is there: unused ones are removed by the compiler)", holes.join(", "))));
        }
        Ok(ResolvedBindings {
            cbv: slots.cbv.into_iter().flatten().collect(),
            srv: slots.srv.into_iter().flatten().collect(),
            uav: slots.uav.into_iter().flatten().collect(),
            samplers: slots.samplers.into_iter().flatten().collect(),
        })
    }

    /// As [`resolve`](Self::resolve), but a slot below the highest bound one that no resource
    /// of the shader has (a hole left by a resource the compiler dropped) is `None`. A slot a
    /// resource of the shader has must still be named.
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
        // Every slot up to the highest bound one that a resource of the shader has needs that
        // resource (pipelines bind them in order); the others are holes.
        for (class, map) in [BindingClass::Cbv, BindingClass::Srv, BindingClass::Uav, BindingClass::Sampler].into_iter().zip(&slots) {
            if let Some((&last, _)) = map.iter().next_back() {
                let missing: Vec<String> = (0..=last)
                    .filter(|s| !map.contains_key(s))
                    .filter_map(|s| self.bindings.iter().find(|b| b.class == class && b.slot == s).map(|b| format!("{}{s} ('{}')", class_letter(class), b.name)))
                    .collect();
                if !missing.is_empty() {
                    return Err(Error::Value(format!("no resource for {}", missing.join(", "))));
                }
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

/// Reflect SPIR-V in compushady's binding model (set 0, CBV 0+, SRV 1024+, UAV 2048+,
/// samplers 3072+): the bindings that have a debug name.
pub fn reflect_spirv(code: &[u8]) -> Result<Reflection> {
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
    let mut out = Reflection::default();
    for (id, binding) in bindings {
        if sets.get(&id).copied().unwrap_or(0) != 0 {
            continue;
        }
        let (Some(name), Some((class, slot))) = (names.get(&id), class_of_binding(binding)) else { continue };
        if name.is_empty() {
            continue;
        }
        out.bindings.push(ShaderBinding { name: name.clone(), class, slot });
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

/// Reflect a naga module already remapped to compushady's model.
#[cfg(feature = "naga")]
pub(crate) fn reflect_naga(module: &naga::Module) -> Reflection {
    let mut out = Reflection::default();
    for (_, var) in module.global_variables.iter() {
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
