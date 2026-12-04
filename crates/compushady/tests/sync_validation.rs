//! `COMPUSHADY_TEST_DEBUG=1` turns on Vulkan synchronization validation, so the `SYNC-HAZARD`
//! checks of the other tests check something: within a queue, and across queues (where the
//! `queues` tests rely on it to prove the core's semaphore waits). In their own binary: the
//! hazards they provoke cannot reach another test's `clean`.
mod debug_common;

use compushady::*;
use debug_common::*;

#[test]
fn debug_devices_report_vulkan_sync_hazards() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        if !device.debug_sync_validation() {
            println!("skipped: {:?} (no validation layer with VK_EXT_validation_features, or COMPUSHADY_SYNC_VALIDATION=0)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.debug_sync_hazard(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("SYNC-HAZARD-WRITE-AFTER-WRITE")), "{messages:#?}");
    }
}

/// Two queues writing one buffer with no semaphore between them: the layer must report it, or
/// the `queues` tests' clean runs prove nothing about the waits the core inserts.
#[test]
fn debug_devices_report_vulkan_cross_queue_hazards() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        if !device.debug_sync_validation() || !device.capabilities().async_compute {
            println!("skipped: {:?} (needs synchronization validation and a separate compute queue)", device.backend());
            continue;
        }
        let b = device.create_buffer(BufferDesc { size: 64, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        device.debug_cross_queue_hazard(&b).unwrap();
        let messages = device.debug_messages();
        assert!(messages.iter().any(|m| m.contains("SYNC-HAZARD-WRITE-RACING-WRITE")), "{messages:#?}");
    }
}

/// Heap mode: `dst[i] = src[i] + 1`, both from `ResourceDescriptorHeap`.
const HEAP_PING_PONG: &str = r#"
struct Push { uint src; uint dst; };
[[vk::push_constant]] ConstantBuffer<Push> push : register(b0);
[numthreads(16, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    RWStructuredBuffer<uint> src = ResourceDescriptorHeap[push.src];
    RWStructuredBuffer<uint> dst = ResourceDescriptorHeap[push.dst];
    dst[id.x] = src[id.x] + 1;
}
"#;

/// Declared heap operations get the core's precise barriers instead of full ones (plan
/// 2026-12-04-bindless-gaps Task 7): 16 alternating heap dispatches over two buffers reached only
/// through the heap, declared, report no hazard and add up right.
///
/// The layer is no oracle for the declarations themselves: it does not track accesses through
/// partially bound, update-after-bind descriptors (every heap and bindless slot). The same list
/// with empty declarations (nothing orders the dispatches) reports no hazard either (layer
/// 1.4.363), so the results are the check, as on D3D12 (plan erratum E41).
#[test]
fn declared_heap_ops_have_no_hazards() {
    for device in devices() {
        if device.backend() != BackendKind::Vulkan || std::env::var("COMPUSHADY_TEST_DEBUG").as_deref() != Ok("1") {
            println!("skipped: {:?} (Vulkan with COMPUSHADY_TEST_DEBUG=1 only)", device.backend());
            continue;
        }
        if !device.debug_sync_validation() || !shaders::dxc::available() {
            println!("skipped: {:?} (needs synchronization validation and DXC)", device.backend());
            continue;
        }
        let heap = match device.create_descriptor_heap(DescriptorHeapDesc { resources: 2, samplers: 0 }) {
            Ok(h) => h,
            Err(Error::Unsupported(m)) => {
                println!("skipped: {:?}: {m}", device.backend());
                continue;
            }
            Err(e) => panic!("{e}"),
        };
        let initial: Vec<u32> = (0..16).map(|i| i * 100).collect();
        let (a, b) = (gpu_buffer(&device, &bytes(&initial), 4), gpu_buffer(&device, &bytes(&[0u32; 16]), 4));
        let (ia, ib) = (heap.add_uav(&a).unwrap(), heap.add_uav(&b).unwrap());
        let c = device.create_compute(&shaders::hlsl(HEAP_PING_PONG, "main", "cs_6_6"), ComputeDesc { heap: Some(&heap), push_size: 8, ..Default::default() }).unwrap();
        let _ = device.debug_messages();
        let mut list = device.create_command_list().unwrap();
        list.set_heap_accesses(&[(&a, HeapAccess::ReadWrite), (&b, HeapAccess::ReadWrite)]).unwrap();
        for k in 0..16u32 {
            let (src, dst) = if k % 2 == 0 { (ia, ib) } else { (ib, ia) };
            list.dispatch(&c, 1, 1, 1, &bytes(&[src, dst])).unwrap();
        }
        device.submit(list).unwrap().wait().unwrap();
        let got: Vec<u32> = words_of(&device, &a).into_iter().map(u32::from_le_bytes).collect();
        assert_eq!(got, initial.iter().map(|v| v + 16).collect::<Vec<u32>>());
        clean(&device);
    }
}
