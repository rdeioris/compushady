//! D3D12: which compushady slot each DXIL register of each stage reads.
//!
//! HLSL without explicit registers is compiled twice: to SPIR-V, whose bindings (compushady's
//! slots, what named bindings resolve to) count every declared resource in declaration order,
//! and to DXIL, which numbers the registers of each stage over the resources that stage reads
//! only. A stage reading a resource after one it does not read, or a push constant without the
//! CBVs before it, reads another register than its slot. The names, in both reflections, tell
//! which slot each register is.

use std::sync::Arc;

use crate::backend::StageRegisters;
use crate::shaders::ShaderSource;
#[cfg(feature = "dxc")]
use crate::{BindingClass, Error};
use crate::{Result, ShaderBlob};


/// The slots each stage reads, for the D3D12 pipeline of `stages` compiled to `blobs` (DXIL)
/// with `bound` slots per class (CBV, SRV, UAV, sampler; `false` for a hole) and `push_size`
/// bytes of push constants.
#[cfg_attr(not(feature = "dxc"), allow(unused_variables))]
pub(crate) fn stage_registers(stages: &[&dyn ShaderSource], blobs: &[Arc<ShaderBlob>], bound: [&[bool]; 4], push_size: u32) -> Result<Registers> {
    // naga writes every resource at the register of its slot: holes stay holes.
    if stages.iter().all(|s| s.registers_are_slots()) {
        #[cfg(feature = "dxc")]
        check_bound(blobs, bound, push_size)?;
        // The immediates are after every uniform of each stage's module, which the pipeline
        // need not bind all of (a uniform of another entry point): the root constants go
        // where the stages read them.
        let cbvs = bound[0].len() as u32;
        let push: Vec<Option<u32>> = stages.iter().map(|s| s.push_register()).collect();
        if push_size == 0 || push.iter().all(|p| p.is_none_or(|r| r == cbvs)) {
            return Ok(Registers::SlotIsRegister);
        }
        if let Some(r) = push.iter().flatten().find(|r| bound[0].get(**r as usize).copied().unwrap_or(false)) {
            return Err(crate::Error::Value(format!("a constant buffer is bound at slot {r}, where the shader reads its push constants (b{r}): it declares only {r} uniforms")));
        }
        let classes = [crate::BindingClass::Cbv, crate::BindingClass::Srv, crate::BindingClass::Uav, crate::BindingClass::Sampler];
        let slots: Vec<_> = classes.iter().zip(bound).flat_map(|(c, b)| b.iter().enumerate().filter(|(_, bound)| **bound).map(|(i, _)| (*c, i as u32, i as u32))).collect();
        return Ok(Registers::PerStage(push.into_iter().map(|push| StageRegisters { slots: slots.clone(), push }).collect()));
    }
    #[cfg(feature = "dxc")]
    {
        let class_index = |c: BindingClass| match c {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => 2,
            BindingClass::Sampler => 3,
        };
        let mut reflected = Vec::new();
        for blob in blobs {
            if blob.binary_type != crate::ShaderBinaryType::Dxil {
                return Ok(Registers::Unknown("the shader is not DXIL"));
            }
            let Ok(resources) = crate::shaders::dxc::dxil_resources(&blob.code) else { return Ok(Registers::Unknown("DXC cannot reflect the DXIL")) };
            let resources: Vec<_> = resources.into_iter().filter(|r| r.space == 0).collect();
            if resources.iter().any(|r| r.count != 1) {
                return Ok(Registers::Unknown("the shader has resource arrays"));
            }
            reflected.push(resources);
        }
        // Each stage reads every slot of every class: register n is slot n. This assumes DXIL
        // gives implicit registers in the order SPIR-V gives bindings (declaration order, around
        // the explicit ones) when both see the same resources, which DXC does for HLSL; anything
        // else (counter buffers, a resource read by name only in SPIR-V) changes the counts and
        // takes the name matching below. Not with push constants and CBVs: the push constants
        // are a CBV in DXIL, which one is not known here.
        let reads_all = reflected.iter().all(|resources| {
            if push_size > 0 && resources.iter().any(|r| r.class == BindingClass::Cbv) {
                return false;
            }
            (0..4).all(|c| {
                let mut registers: Vec<u32> = resources.iter().filter(|r| class_index(r.class) == c).map(|r| r.register).collect();
                registers.sort_unstable();
                registers.len() == bound[c].len() && registers.iter().enumerate().all(|(i, r)| *r == i as u32)
            })
        });
        if reads_all {
            return Ok(Registers::SlotIsRegister);
        }
        let mut out = Vec::new();
        // Slots read and not bound, each once with the stages reading it.
        let mut unbound: Vec<(crate::shaders::ShaderBinding, Vec<usize>)> = Vec::new();
        for (stage, (source, resources)) in stages.iter().zip(&reflected).enumerate() {
            let Some(Ok(spirv)) = source.hlsl_spirv() else {
                // Slot n is bound at register n, whatever the stages read.
                check_bound(blobs, bound, push_size)?;
                return Ok(Registers::Unknown("the shader is not HLSL source compiling to SPIR-V too"));
            };
            // Declared bindings too: DXIL may keep a resource SPIR-V only declares (unoptimized).
            let reflection = crate::shaders::reflect_spirv(&spirv.code)?;
            let push = crate::shaders::spirv_push_constant(&spirv.code);
            let mut registers = StageRegisters::default();
            for r in resources {
                if r.class == BindingClass::Cbv && push.as_deref() == Some(r.name.as_str()) {
                    registers.push = Some(r.register);
                    continue;
                }
                let at = format!("{}{} ('{}')", crate::shaders::class_letter(r.class), r.register, r.name);
                let b = reflection.get(&r.name).filter(|b| b.class == r.class).ok_or_else(|| {
                    Error::Value(format!("stage {stage} reads {at} in its DXIL, which its SPIR-V does not have: compushady cannot tell which slot that is on D3D12"))
                })?;
                if !bound[class_index(b.class)].get(b.slot as usize).copied().unwrap_or(false) {
                    match unbound.iter_mut().find(|(m, _)| *m == *b) {
                        Some((_, stages)) => stages.push(stage),
                        None => unbound.push((b.clone(), vec![stage])),
                    }
                    continue;
                }
                registers.slots.push((b.class, r.register, b.slot));
            }
            out.push(registers);
        }
        if !unbound.is_empty() {
            let items: Vec<String> = unbound.iter().map(|(b, stages)| crate::shaders::unbound_item(b, stages)).collect();
            return Err(crate::shaders::unbound_error(&items));
        }
        Ok(Registers::PerStage(out))
    }
    #[cfg(not(feature = "dxc"))]
    Ok(Registers::Unknown("compushady was built without DXC"))
}

/// Pipelines binding slot `n` at register `n`: every register a DXIL stage reads must have
/// its slot bound, or the pipeline is refused naming each one. Stages DXC cannot reflect are
/// not checked.
#[cfg(feature = "dxc")]
fn check_bound(blobs: &[Arc<ShaderBlob>], bound: [&[bool]; 4], push_size: u32) -> Result<()> {
    let mut stages = Vec::new();
    for blob in blobs {
        let resources = match blob.binary_type {
            crate::ShaderBinaryType::Dxil => crate::shaders::dxc::dxil_resources(&blob.code).unwrap_or_default(),
            _ => Vec::new(),
        };
        stages.push(resources.into_iter().filter(|r| r.space == 0).map(|r| (r.name, r.class, r.register)).collect::<Vec<_>>());
    }
    let items = crate::shaders::unbound_registers(&stages, bound, push_size);
    if items.is_empty() { Ok(()) } else { Err(crate::shaders::unbound_error(&items)) }
}

/// Where the stages of a D3D12 pipeline read their slots.
#[cfg_attr(not(feature = "dxc"), allow(dead_code))]
pub(crate) enum Registers {
    /// Register `n` is slot `n` in every stage.
    SlotIsRegister,
    /// Per stage, from the names.
    PerStage(Vec<StageRegisters>),
    /// Not known (why): the pipeline binds slot `n` at register `n`, right only when each
    /// stage reads a prefix of every class, and refuses holes.
    Unknown(&'static str),
}
