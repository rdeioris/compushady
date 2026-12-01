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
use crate::{BindingClass, Error, Result, ShaderBlob};

fn letter(class: BindingClass) -> char {
    match class {
        BindingClass::Cbv => 'b',
        BindingClass::Srv => 't',
        BindingClass::Uav => 'u',
        BindingClass::Sampler => 's',
    }
}

/// The slots each stage reads, for the D3D12 pipeline of `stages` compiled to `blobs` (DXIL)
/// with `bound` slots per class (CBV, SRV, UAV, sampler; `false` for a hole) and `push_size`
/// bytes of push constants. `None` when
/// register `n` is slot `n` for every stage (each stage reads every slot of every class), or
/// when the registers cannot be known (not HLSL, resource arrays, no DXC): the pipeline then
/// binds slot `n` at register `n`, as it always did.
#[cfg_attr(not(feature = "dxc"), allow(unused_variables))]
pub(crate) fn stage_registers(stages: &[&dyn ShaderSource], blobs: &[Arc<ShaderBlob>], bound: [&[bool]; 4], push_size: u32) -> Result<Option<Vec<StageRegisters>>> {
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
                return Ok(None);
            }
            let Ok(resources) = crate::shaders::dxc::dxil_resources(&blob.code) else { return Ok(None) };
            let resources: Vec<_> = resources.into_iter().filter(|r| r.space == 0).collect();
            if resources.iter().any(|r| r.count != 1) {
                return Ok(None);
            }
            reflected.push(resources);
        }
        // Each stage reads every slot of every class: register n is slot n. Not with push
        // constants and CBVs: the push constants are a CBV in DXIL, which one is not known here.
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
            return Ok(None);
        }
        let mut out = Vec::new();
        for (stage, (source, resources)) in stages.iter().zip(&reflected).enumerate() {
            let Some(Ok(spirv)) = source.hlsl_spirv() else { return Ok(None) };
            let reflection = crate::shaders::reflect_spirv(&spirv.code)?;
            let push = crate::shaders::spirv_push_constant(&spirv.code);
            let mut registers = StageRegisters::default();
            for r in resources {
                if r.class == BindingClass::Cbv && push.as_deref() == Some(r.name.as_str()) {
                    registers.push = Some(r.register);
                    continue;
                }
                let at = format!("{}{} ('{}')", letter(r.class), r.register, r.name);
                let b = reflection.get(&r.name).filter(|b| b.class == r.class).ok_or_else(|| {
                    Error::Value(format!("stage {stage} reads {at} in its DXIL, which its SPIR-V does not have: compushady cannot tell which slot that is on D3D12"))
                })?;
                if !bound[class_index(b.class)].get(b.slot as usize).copied().unwrap_or(false) {
                    return Err(Error::Value(format!("stage {stage} reads {}{} ('{}') but no resource is bound there", letter(b.class), b.slot, b.name)));
                }
                registers.slots.push((b.class, r.register, b.slot));
            }
            out.push(registers);
        }
        Ok(Some(out))
    }
    #[cfg(not(feature = "dxc"))]
    Ok(None)
}
