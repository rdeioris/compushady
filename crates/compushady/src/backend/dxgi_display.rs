//! What Windows knows about the monitor a window is on (DXGI and the display configuration
//! API), for `Swapchain::display_info` and `Device::surface_formats` on D3D12 and on Vulkan.

use windows::Win32::Devices::Display::*;
use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Dxgi::Common::DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::Graphics::Gdi::{MONITOR_DEFAULTTONEAREST, MonitorFromWindow};
use windows::core::Interface;

use crate::types::DisplayInfo;

/// The DXGI description of the output showing most of `hwnd`. A new factory on every call: a
/// factory keeps the outputs it saw when it was created, and HDR is switched on and off (and
/// windows moved) while a program runs.
fn output_of(hwnd: HWND) -> Option<DXGI_OUTPUT_DESC1> {
    let monitor = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }.ok()?;
    for a in 0.. {
        let Ok(adapter) = (unsafe { factory.EnumAdapters1(a) }) else { break };
        for o in 0.. {
            let Ok(output) = (unsafe { adapter.EnumOutputs(o) }) else { break };
            let Ok(desc) = output.cast::<IDXGIOutput6>().and_then(|o6| unsafe { o6.GetDesc1() }) else { continue };
            if desc.Monitor == monitor {
                return Some(desc);
            }
        }
    }
    None
}

/// Nits of SDR white on the monitor with this GDI device name ("SDR content brightness").
fn sdr_white(device_name: &[u16; 32]) -> Option<f32> {
    let (mut paths_len, mut modes_len) = (0u32, 0u32);
    unsafe { GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, &mut modes_len) }.ok().ok()?;
    let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); paths_len as usize];
    let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); modes_len as usize];
    unsafe { QueryDisplayConfig(QDC_ONLY_ACTIVE_PATHS, &mut paths_len, paths.as_mut_ptr(), &mut modes_len, modes.as_mut_ptr(), None) }.ok().ok()?;
    for path in &paths[..(paths_len as usize).min(paths.len())] {
        let mut source = DISPLAYCONFIG_SOURCE_DEVICE_NAME::default();
        source.header = DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
            size: size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
            adapterId: path.sourceInfo.adapterId,
            id: path.sourceInfo.id,
        };
        if unsafe { DisplayConfigGetDeviceInfo(&mut source.header) } != 0 || source.viewGdiDeviceName != *device_name {
            continue;
        }
        let mut white: DISPLAYCONFIG_SDR_WHITE_LEVEL = unsafe { std::mem::zeroed() };
        white.header = DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SDR_WHITE_LEVEL,
            size: size_of::<DISPLAYCONFIG_SDR_WHITE_LEVEL>() as u32,
            adapterId: path.targetInfo.adapterId,
            id: path.targetInfo.id,
        };
        if unsafe { DisplayConfigGetDeviceInfo(&mut white.header) } != 0 {
            return None;
        }
        // thousandths of 80 nits
        return Some(white.SDRWhiteLevel as f32 * 80.0 / 1000.0);
    }
    None
}

/// The display a Win32 window is on now; the default (nothing known, not HDR) when Windows
/// does not say.
pub fn display_info(hwnd: isize) -> DisplayInfo {
    let Some(desc) = output_of(HWND(hwnd as *mut _)) else { return DisplayInfo::default() };
    DisplayInfo {
        hdr: desc.ColorSpace == DXGI_COLOR_SPACE_RGB_FULL_G2084_NONE_P2020,
        max_luminance: Some(desc.MaxLuminance),
        max_full_frame_luminance: Some(desc.MaxFullFrameLuminance),
        min_luminance: Some(desc.MinLuminance),
        sdr_white: sdr_white(&desc.DeviceName),
        edr_headroom: None,
    }
}
