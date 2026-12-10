//! Many buffers in one classic compute pipeline: `srvs` StructuredBuffers and `uavs`
//! RWStructuredBuffers, every one used, UAV `i` written `srv[i % srvs][0] + i` (plus the push
//! constant when there is one). Metal numbers a classic pipeline's buffers over its 31 buffer
//! indices, push constants included: up to 31 must all be bound, more must be refused, never
//! dropped. Other backends must run every case they create.
mod debug_common;

use compushady::*;
use debug_common::*;

fn source(srvs: usize, uavs: usize, push: bool) -> String {
    let mut s = String::new();
    for i in 0..srvs {
        s += &format!("StructuredBuffer<uint> s{i} : register(t{i});\n");
    }
    for i in 0..uavs {
        s += &format!("RWStructuredBuffer<uint> u{i} : register(u{i});\n");
    }
    let add = if push {
        s += "struct Push { uint add; };\n[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);\n";
        " + push.add"
    } else {
        ""
    };
    s += "[numthreads(1, 1, 1)]\nvoid main()\n{\n";
    for i in 0..uavs {
        s += &format!("    u{i}[0] = s{}[0] + {i}{add};\n", i % srvs);
    }
    s + "}\n"
}

#[test]
fn every_buffer_is_bound_or_the_pipeline_refused() {
    if !shaders::dxc::available() {
        println!("skipped: DXC not available");
        return;
    }
    // (srvs, uavs, push constants): buffer indices taken on Metal = srvs + uavs + push.
    let cases = [(6, 23, false), (6, 24, false), (6, 25, false), (1, 30, false), (1, 29, true), (1, 31, false), (1, 30, true), (6, 28, false)];
    for device in devices() {
        let metal = device.backend() == BackendKind::Metal;
        for (srvs, uavs, push) in cases {
            let count = srvs + uavs + push as usize;
            let what = format!("{:?}: {srvs} srv + {uavs} uav{} ({count} buffers)", device.backend(), if push { " + push constants" } else { "" });
            let s: Vec<Buffer> = (0..srvs).map(|i| gpu_buffer(&device, &bytes(&[1000 * (i as u32 + 1)]), 4)).collect();
            let u: Vec<Buffer> = (0..uavs).map(|_| gpu_buffer(&device, &bytes(&[u32::MAX]), 4)).collect();
            let srv: Vec<&Resource> = s.iter().map(|b| -> &Resource { b }).collect();
            let uav: Vec<&Resource> = u.iter().map(|b| -> &Resource { b }).collect();
            let desc = ComputeDesc { srv: &srv, uav: &uav, push_size: if push { 4 } else { 0 }, ..Default::default() };
            let compute = match device.create_compute(&shaders::hlsl(source(srvs, uavs, push), "main", "cs_6_0"), desc) {
                Ok(c) => {
                    assert!(!metal || count <= 31, "{what}: created, past Metal's 31 buffer indices");
                    c
                }
                Err(e) => {
                    assert!(!metal || count > 31, "{what}: refused: {e}");
                    println!("{what}: refused: {e}");
                    continue;
                }
            };
            let add = if push { 7u32 } else { 0 };
            let bytes = add.to_le_bytes();
            compute.dispatch(1, 1, 1, if push { &bytes[..] } else { &[] }).unwrap();
            for (i, b) in u.iter().enumerate() {
                let got = u32::from_le_bytes(words_of(&device, b)[0]);
                assert_eq!(got, 1000 * (i % srvs + 1) as u32 + i as u32 + add, "{what}: uav {i}");
            }
        }
    }
}
