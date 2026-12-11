//! More acceleration structures than a driver allows memory allocations: NVIDIA's Windows
//! driver allows 4096 (`maxMemoryAllocationCount`), and a scene has a BLAS per model.
mod accel_common;

use accel_common::*;
use compushady::*;

#[test]
fn more_blases_than_memory_allocations() {
    // Over Windows NVIDIA's 4096; elsewhere Vulkan gets a cap of 1024 so the test means the
    // same (the only test of this binary: nothing else reads the environment meanwhile).
    const COUNT: u32 = 5000;
    if std::env::var_os("COMPUSHADY_VULKAN_MAX_ALLOCATIONS").is_none() {
        unsafe { std::env::set_var("COMPUSHADY_VULKAN_MAX_ALLOCATIONS", "1024") };
    }
    for device in rt_devices() {
        let (v, i) = batch_buffers(&device, COUNT);
        let blases: Vec<Blas> = (0..COUNT).map(|k| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap_or_else(|e| panic!("{:?}: BLAS {k}: {e}", device.backend()))).collect();
        let tlas = device.create_tlas(COUNT).unwrap();
        let mut list = device.create_command_list().unwrap();
        for (k, b) in blases.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let instances: Vec<TlasInstance> = blases.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        // Freed and made again: the memory of the first set goes back and is reused.
        drop(blases);
        let again: Vec<Blas> = (0..COUNT).map(|_| device.create_blas_with(&BlasDesc { geometry: &[BATCH_DESC], flags: AccelFlags::default() }).unwrap()).collect();
        let mut list = device.create_command_list().unwrap();
        for (k, b) in again.iter().enumerate() {
            list.build_blas(b, &[batch_geometry(&v, &i, k as u32)], BuildMode::Build).unwrap();
        }
        let instances: Vec<TlasInstance> = again.iter().enumerate().map(|(k, b)| TlasInstance::new(b, TlasInstance::IDENTITY, 1000 + k as u32)).collect();
        list.build_tlas(&tlas, &instances, BuildMode::Build).unwrap();
        device.submit(list).unwrap().wait().unwrap();
        check_batch(&device, &tlas, COUNT);
        println!("{:?}: {COUNT} BLASes, twice", device.backend());
        clean(&device);
    }
}
