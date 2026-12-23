//! Shader code in the memory of AMD cards without resizable BAR (Linux, RADV).
//!
//! The CPU reaches only a small window (256 MiB) of such a card's memory, and RADV writes the
//! compiled shaders through it. Ordinary buffers land in the window too: once it is full, new
//! shader code stays in system RAM and the GPU fetches it over PCIe, for as long as the shader
//! lives. With `RADV_PERFTEST=dmashaders` RADV copies the code to the card with the GPU instead.
//! There is no Vulkan or driconf way to ask for it, and RADV reads the variable only in
//! vkCreateInstance, so it is set around that call.

use std::ffi::OsString;
use std::path::Path;

const VAR: &str = "RADV_PERFTEST";
const OPTION: &str = "dmashaders";

/// Whether an amdgpu card listed in `drm` (/sys/class/drm) has a CPU window smaller than its
/// memory. Only the amdgpu driver has these files.
fn small_window(drm: &Path) -> bool {
    let Ok(cards) = std::fs::read_dir(drm) else {
        return false;
    };
    cards.flatten().any(|card| {
        let bytes = |name: &str| -> Option<u64> { std::fs::read_to_string(card.path().join("device").join(name)).ok()?.trim().parse().ok() };
        matches!((bytes("mem_info_vis_vram_total"), bytes("mem_info_vram_total")), (Some(window), Some(total)) if window < total)
    })
}

/// `current` with the option added; None when it is there already.
fn with_option(current: &str) -> Option<String> {
    if current.split(',').any(|o| o.trim() == OPTION) {
        None
    } else if current.is_empty() {
        Some(OPTION.into())
    } else {
        Some(format!("{current},{OPTION}"))
    }
}

/// Puts `RADV_PERFTEST` back as it was when dropped.
pub(super) struct Restore(Option<OsString>);

impl Drop for Restore {
    fn drop(&mut self) {
        // SAFETY: as in `shaders_in_vram`.
        unsafe {
            match &self.0 {
                Some(old) => std::env::set_var(VAR, old),
                None => std::env::remove_var(VAR),
            }
        }
    }
}

/// Ask RADV for shader code in card memory, if a card here needs it: keep the result until
/// vkCreateInstance has returned. `COMPUSHADY_RADV_DMASHADERS=0` leaves the variable alone.
///
/// # Safety
/// No other thread may read or write the environment outside `std::env` until the result is
/// dropped.
pub(super) unsafe fn shaders_in_vram() -> Option<Restore> {
    if std::env::var("COMPUSHADY_RADV_DMASHADERS").as_deref() == Ok("0") || !small_window(Path::new("/sys/class/drm")) {
        return None;
    }
    let old = std::env::var_os(VAR);
    // A value that is not UTF-8 is left alone.
    let new = with_option(old.as_deref().map_or(Some(""), |v| v.to_str())?)?;
    unsafe { std::env::set_var(VAR, new) };
    Some(Restore(old))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_options_already_there() {
        assert_eq!(with_option("").as_deref(), Some("dmashaders"));
        assert_eq!(with_option("sam,nircache").as_deref(), Some("sam,nircache,dmashaders"));
        assert_eq!(with_option("nodmashaders2").as_deref(), Some("nodmashaders2,dmashaders"));
        assert_eq!(with_option("dmashaders"), None);
        assert_eq!(with_option("sam, dmashaders"), None);
    }

    #[test]
    fn only_a_small_window_counts() {
        let drm = std::env::temp_dir().join(format!("compushady-radv-unit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&drm);
        assert!(!small_window(&drm), "no such directory");
        let card = |name: &str, files: &[(&str, &str)]| {
            let device = drm.join(name).join("device");
            std::fs::create_dir_all(&device).unwrap();
            for (file, text) in files {
                std::fs::write(device.join(file), text).unwrap();
            }
        };
        card("card0", &[("vendor", "0x10de\n")]);
        assert!(!small_window(&drm), "another driver");
        card("card1", &[("mem_info_vis_vram_total", "8573157376\n"), ("mem_info_vram_total", "8573157376\n")]);
        assert!(!small_window(&drm), "resizable BAR");
        card("card2", &[("mem_info_vis_vram_total", "?\n"), ("mem_info_vram_total", "8573157376\n")]);
        assert!(!small_window(&drm), "not a number");
        card("card3", &[("mem_info_vis_vram_total", "268435456\n"), ("mem_info_vram_total", "8573157376\n")]);
        assert!(small_window(&drm));
        std::fs::remove_dir_all(&drm).unwrap();
    }
}
