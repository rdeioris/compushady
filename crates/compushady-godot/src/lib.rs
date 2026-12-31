//! compushady for Godot 4: ONNX models on Godot's own RenderingDevice, or on the CPU.
//!
//! - `model.rs`: OnnxModel, and the loader that makes `load("res://model.onnx")` work.
//! - `tensor.rs`: OnnxTensor and OnnxImage, what goes in and out.
//! - `session.rs`: OnnxSession, the runs a frame at a time.
//! - `gpu.rs`: a `compushady::onnx::Plan` on the RenderingDevice.

mod gpu;
mod model;
mod session;
mod tensor;

use godot::init::InitStage;
use godot::prelude::*;

struct CompushadyExtension;

#[gdextension]
unsafe impl ExtensionLibrary for CompushadyExtension {
    fn on_stage_init(stage: InitStage) {
        if stage == InitStage::Scene {
            keep_loaded();
            model::register();
        }
    }

    fn on_stage_deinit(stage: InitStage) {
        if stage == InitStage::Scene {
            model::unregister();
        }
    }
}

/// Keeps this library in memory until the process ends: a run on the CPU cannot be stopped, and
/// its thread may still be in this code when Godot unloads it.
fn keep_loaded() {
    #[cfg(windows)]
    unsafe {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleExW(flags: u32, address: *const u8, module: *mut isize) -> i32;
        }
        const PIN: u32 = 1;
        const FROM_ADDRESS: u32 = 4;
        let mut module = 0;
        GetModuleHandleExW(PIN | FROM_ADDRESS, keep_loaded as *const u8, &mut module);
    }
    #[cfg(unix)]
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(keep_loaded as *const libc::c_void, &mut info) != 0 {
            libc::dlopen(
                info.dli_fname,
                libc::RTLD_LAZY | libc::RTLD_NOLOAD | libc::RTLD_NODELETE,
            );
        }
    }
}
