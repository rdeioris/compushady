//! Device::limits: every limit is set, and a renderer's floor is met.
use compushady::*;

fn devices() -> Vec<Device> {
    let only = std::env::var("COMPUSHADY_TEST_BACKEND").ok().and_then(|b| BackendKind::from_name(&b));
    BackendKind::available().into_iter().filter(|b| only.is_none_or(|o| o == *b)).filter_map(|b| Device::best(b).ok()).collect()
}

#[test]
fn limits_are_set() {
    for device in devices() {
        let l = device.limits();
        println!("{:?} {}: {l:#?}", device.backend(), device.info().name);
        let name = format!("{:?}", device.backend());
        let u32s = [
            l.max_texture_2d,
            l.max_texture_array_layers,
            l.max_color_targets,
            l.max_color_target_bytes_per_sample,
            l.max_compute_workgroup_size_x,
            l.max_compute_workgroups_per_dimension,
            l.max_srv_per_stage,
            l.max_uav_per_stage,
            l.max_samplers_per_stage,
            l.max_texel_buffer_elements,
            l.max_constant_buffer_range,
        ];
        assert!(u32s.iter().all(|v| *v > 0), "{name}: a limit is zero: {l:?}");
        assert!(l.max_buffer_size > 0 && l.max_structured_buffer_range > 0, "{name}: a limit is zero: {l:?}");
        assert!(l.max_color_targets >= 8, "{name}: {l:?}");
        assert!(l.max_texture_2d >= 8192, "{name}: {l:?}");
        assert!(l.max_structured_buffer_range <= l.max_buffer_size, "{name}: {l:?}");
        // HLSL addresses buffer views with 32-bit byte offsets on every backend.
        assert!(l.max_structured_buffer_range <= u32::MAX as u64, "{name}: {l:?}");
        assert!(l.max_constant_buffer_range >= 65536, "{name}: {l:?}");
        assert!(l.min_buffer_view_offset_alignment >= 16 && l.min_buffer_view_offset_alignment.is_power_of_two(), "{name}: {l:?}");
        assert_eq!(l, device.limits(), "{name}: limits are stable");
    }
}
