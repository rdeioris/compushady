//! Spec §7 test 7: builds past the list scratch cap reuse regions after a barrier.
mod accel_common;

use accel_common::*;
use compushady::*;

#[test]
fn builds_past_the_scratch_cap() {
    const COUNT: u32 = 10;
    for device in rt_devices() {
        let (v, i) = batch_buffers(&device, COUNT);
        let blases: Vec<Blas> = (0..COUNT).map(|_| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap()).collect();
        let size = blases[0].scratch_size(BuildMode::Build);
        assert!(size > 0, "{:?}: scratch size", device.backend());
        // The only test of this binary: nothing else reads the environment meanwhile.
        unsafe { std::env::set_var("COMPUSHADY_SCRATCH_CAP", (2 * size).to_string()) };
        let tlas = device.create_tlas(COUNT).unwrap();
        let tlas_size = tlas.scratch_size(BuildMode::Build);
        let mut list = device.create_command_list().unwrap();
        for (k, b) in blases.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let held_blases = list.scratch_bytes();
        let wrap_barriers = list.barrier_count();
        // 10 builds with room for 2 regions: the scratch was reused, so reuse barriers were recorded.
        assert!(wrap_barriers >= 1, "{:?}: no reuse barrier recorded ({wrap_barriers})", device.backend());
        let instances: Vec<TlasInstance> = blases.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        let held = list.scratch_bytes();
        unsafe { std::env::remove_var("COMPUSHADY_SCRATCH_CAP") };
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        // The cap plus one build: the largest one (BLAS or TLAS), rounded up to the scratch
        // alignment (at most 256 on every backend here).
        let largest = size.max(tlas_size).next_multiple_of(256);
        assert!(held <= 2 * size + largest, "{:?}: {held} bytes of scratch, cap {}", device.backend(), 2 * size);
        // Without reuse the BLAS builds alone hold COUNT regions (the TLAS scratch, however
        // large, is not compared with them).
        assert!(held_blases < COUNT as u64 * size, "{:?}: {held_blases} bytes for {COUNT} BLAS builds: no region was reused", device.backend());
        clean(&device);
    }
}
