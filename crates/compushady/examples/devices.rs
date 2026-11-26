//! List the GPUs every compiled backend sees.
use compushady::*;

fn main() {
    for backend in BackendKind::available() {
        match Device::discover(backend) {
            Ok(devices) => {
                for (i, d) in devices.iter().enumerate() {
                    let info = d.info();
                    println!("[{}] #{i} {} (vendor {:#x}, discrete: {}, {} MB)", backend.name(), info.name, info.vendor_id, info.is_discrete, info.dedicated_video_memory >> 20);
                    match d.create_buffer(BufferDesc { size: 4, ..Default::default() }) {
                        Ok(_) => println!("    ok"),
                        Err(e) => println!("    error: {e}"),
                    }
                }
            }
            Err(e) => println!("[{}] {e}", backend.name()),
        }
    }
}
