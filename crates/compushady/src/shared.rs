//! Sharing the memory of a buffer or texture with another API (CUDA, another Vulkan or D3D12
//! device, another process) through an OS handle. The struct is the C ABI: `compushady-capi`
//! and the Python module mirror it field for field.
//!
//! Not [`crate::NativeResource`]: that one shares the API object itself between two copies of
//! compushady on one device. This one shares the allocation; every importer makes its own
//! buffer or image over it.

use crate::{Error, Result};

/// The layout version of [`SharedMemory`].
pub const SHARED_VERSION: u32 = 1;

/// `handle` is a POSIX file descriptor of a Vulkan allocation
/// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`, CUDA's `OpaqueFd`). The handle type values
/// are those of `VkExternalMemoryHandleTypeFlagBits`.
pub const SHARED_HANDLE_OPAQUE_FD: u32 = 0x1;
/// `handle` is an NT handle of a Vulkan allocation
/// (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT`, CUDA's `OpaqueWin32`).
pub const SHARED_HANDLE_OPAQUE_WIN32: u32 = 0x2;
/// `handle` is an NT handle of a committed `ID3D12Resource` (`ID3D12Device::CreateSharedHandle`;
/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D12_RESOURCE_BIT`, CUDA's `D3D12Resource`).
pub const SHARED_HANDLE_D3D12_RESOURCE: u32 = 0x40;
/// `handle` is an NT handle of a D3D11 texture created with
/// `D3D11_RESOURCE_MISC_SHARED_NTHANDLE` (`IDXGIResource1::CreateSharedHandle`;
/// `VK_EXTERNAL_MEMORY_HANDLE_TYPE_D3D11_TEXTURE_BIT`). Imported, never exported: D3D12 opens
/// it as an `ID3D12Resource`, Vulkan where the driver imports D3D11 textures.
pub const SHARED_HANDLE_D3D11_TEXTURE: u32 = 0x8;
/// `handle` is an `IOSurfaceRef` (macOS, iOS) holding a 2D texture, in this process (another
/// process passes IOSurfaces as Mach ports or through XPC, then makes the reference with
/// `IOSurfaceLookupFromMachPort`). A compushady value, not a Vulkan one. Imported, never exported
/// (Metal; [`SharedMemory::close`] releases the reference).
pub const SHARED_HANDLE_IOSURFACE: u32 = 0x1000_0000;

/// The layout version of [`SharedFence`].
pub const SHARED_FENCE_VERSION: u32 = 1;

/// [`SharedFence::handle_type`]: a POSIX file descriptor of a Vulkan timeline semaphore
/// (`VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT`; the values are those of
/// `VkExternalSemaphoreHandleTypeFlagBits`).
pub const SHARED_FENCE_OPAQUE_FD: u32 = 0x1;
/// An NT handle of a Vulkan timeline semaphore (`..._OPAQUE_WIN32_BIT`).
pub const SHARED_FENCE_OPAQUE_WIN32: u32 = 0x2;
/// An NT handle of an `ID3D12Fence` created `D3D12_FENCE_FLAG_SHARED`, or of an `ID3D11Fence`
/// created `D3D11_FENCE_FLAG_SHARED` (`ID3D11Fence::CreateSharedHandle`): the same handle type
/// (`..._D3D12_FENCE_BIT`, alias `..._D3D11_FENCE_BIT`).
pub const SHARED_FENCE_D3D12_FENCE: u32 = 0x8;
/// An `id<MTLSharedEvent>` (Metal), in this process: the object itself, one reference that
/// [`SharedFence::close`] releases (another process gets an `MTLSharedEventHandle` through XPC
/// and opens it with `newSharedEventWithHandle:`). MoltenVK imports it with
/// `VK_EXT_metal_objects`. A compushady value, not a Vulkan one.
pub const SHARED_FENCE_METAL_EVENT: u32 = 0x2000_0000;

/// A 64-bit timeline fence as an OS handle, for another device or API to wait for and signal
/// ([`crate::SharedTimeline::export_shared`], [`crate::Device::import_fence`]). The C ABI, as
/// [`SharedMemory`]. Every export returns a new handle, the caller's to close
/// ([`SharedFence::close`]) once imported, except a file descriptor an import took over.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedFence {
    pub version: u32,
    /// One of the `SHARED_FENCE_*` constants.
    pub handle_type: u32,
    /// A Windows `HANDLE` or a file descriptor.
    pub handle: u64,
}

impl SharedFence {
    /// Close the handle (`CloseHandle` or `close`). Not after giving a file descriptor to an
    /// import that took it over.
    ///
    /// # Safety
    /// The handle is open and nothing else will use or close it.
    pub unsafe fn close(&self) -> Result<()> {
        // The fence handle types have the values of the memory ones that are Windows handles
        // (0x2, 0x8) or file descriptors (0x1).
        close_handle(self.handle_type, self.handle)
    }
}

/// The version check of a fence import.
pub(crate) fn check_shared_fence(shared: &SharedFence) -> Result<()> {
    if shared.version != SHARED_FENCE_VERSION {
        return Err(Error::Unsupported(format!("shared fence version {} (this copy has version {SHARED_FENCE_VERSION})", shared.version)));
    }
    Ok(())
}

/// The memory of a buffer or texture created `shared`, as another API imports it
/// ([`crate::Resource::export_shared`]).
///
/// The handle is the caller's: every export returns a new one, to be closed with
/// [`SharedMemory::close`] once every import is made (an import keeps the memory alive by
/// itself), except a file descriptor given to an importer that takes it over (Vulkan and CUDA
/// do). The memory lives as long as the resource or any import of it.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedMemory {
    pub version: u32,
    /// One of the `SHARED_HANDLE_*` constants.
    pub handle_type: u32,
    /// A Windows `HANDLE` or a file descriptor.
    pub handle: u64,
    /// Bytes of the whole allocation: what an importer gives as the allocation size.
    pub size: u64,
    /// Where the resource starts in the allocation (0: shared resources own their allocation).
    pub offset: u64,
    /// 1: the allocation holds this resource alone (Vulkan dedicated allocation, D3D12 committed
    /// resource): importers say so (`VkMemoryDedicatedAllocateInfo`, CUDA's
    /// `CUDA_EXTERNAL_MEMORY_DEDICATED`). Always 1 today.
    pub dedicated: u32,
    /// Vulkan: the memory type index of the allocation, which a Vulkan importer on the same
    /// physical device repeats; `u32::MAX` elsewhere.
    pub memory_type: u32,
    /// 0 for a buffer; 1, 2 or 3: the dimension of a texture, described by the fields below
    /// (all 0 for a buffer).
    pub dimension: u32,
    /// The texture's [`crate::Format`] (DXGI numbering).
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub slices: u32,
    pub mips: u32,
    /// 1: the texture was created with `mutable_format` (D3D12 typeless, Vulkan MUTABLE_FORMAT).
    pub mutable_format: u32,
    /// Bytes of the resource as compushady sees it: a buffer's size (the allocation may be
    /// bigger), a texture's `Resource::size`.
    pub resource_size: u64,
}

impl SharedMemory {
    /// Close the handle (`CloseHandle` or `close`). Not after giving a file descriptor to an
    /// importer that took it over.
    ///
    /// # Safety
    /// The handle is open and nothing else will use or close it.
    pub unsafe fn close(&self) -> Result<()> {
        close_handle(self.handle_type, self.handle)
    }
}

#[cfg(windows)]
pub(crate) fn close_handle(handle_type: u32, handle: u64) -> Result<()> {
    unsafe extern "system" {
        fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    }
    match handle_type {
        SHARED_HANDLE_OPAQUE_WIN32 | SHARED_HANDLE_D3D12_RESOURCE | SHARED_HANDLE_D3D11_TEXTURE => {
            if unsafe { CloseHandle(handle as usize as *mut std::ffi::c_void) } == 0 {
                return Err(Error::Backend(format!("unable to close the shared handle: {}", std::io::Error::last_os_error())));
            }
            Ok(())
        }
        t => Err(Error::Value(format!("shared handle type {t:#x} is not a Windows handle"))),
    }
}

/// A second handle of the object `handle` names, closed on its own.
#[cfg(windows)]
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub(crate) fn duplicate_handle(handle: u64) -> Result<u64> {
    use std::ffi::c_void;
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn DuplicateHandle(source_process: *mut c_void, source: *mut c_void, target_process: *mut c_void, target: *mut *mut c_void, access: u32, inherit: i32, options: u32) -> i32;
    }
    const DUPLICATE_SAME_ACCESS: u32 = 2;
    let mut out = std::ptr::null_mut();
    let process = unsafe { GetCurrentProcess() };
    if unsafe { DuplicateHandle(process, handle as usize as *mut c_void, process, &mut out, 0, 0, DUPLICATE_SAME_ACCESS) } == 0 {
        return Err(Error::Backend(format!("unable to duplicate the shared handle: {}", std::io::Error::last_os_error())));
    }
    Ok(out as usize as u64)
}

#[cfg(unix)]
fn close_handle(handle_type: u32, handle: u64) -> Result<()> {
    use std::os::fd::FromRawFd;
    match handle_type {
        SHARED_HANDLE_OPAQUE_FD => {
            drop(unsafe { std::os::fd::OwnedFd::from_raw_fd(handle as i32) });
            Ok(())
        }
        // A reference of a Core Foundation or Objective-C object (CFRelease releases both).
        #[cfg(target_vendor = "apple")]
        SHARED_HANDLE_IOSURFACE | SHARED_FENCE_METAL_EVENT => {
            unsafe extern "C" {
                fn CFRelease(cf: *const std::ffi::c_void);
            }
            if handle == 0 {
                return Err(Error::Value("a null shared handle".into()));
            }
            unsafe { CFRelease(handle as usize as *const std::ffi::c_void) };
            Ok(())
        }
        t => Err(Error::Value(format!("shared handle type {t:#x} is not a file descriptor"))),
    }
}

#[cfg(not(any(windows, unix)))]
fn close_handle(handle_type: u32, _handle: u64) -> Result<()> {
    Err(Error::Unsupported(format!("shared handles (type {handle_type:#x}) on this platform")))
}

/// The version and handle checks of an import.
pub(crate) fn check_shared(shared: &SharedMemory) -> Result<()> {
    if shared.version != SHARED_VERSION {
        return Err(Error::Unsupported(format!("shared memory version {} (this copy has version {SHARED_VERSION})", shared.version)));
    }
    if shared.size == 0 {
        return Err(Error::Value("the shared memory has no size".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_is_the_abi() {
        use std::mem::{offset_of, size_of};
        // Naturally aligned with no padding on every target: 8 + 3 * 8 + 10 * 4 + 8.
        assert_eq!(size_of::<SharedMemory>(), 80);
        assert_eq!((offset_of!(SharedMemory, version), offset_of!(SharedMemory, handle_type), offset_of!(SharedMemory, handle)), (0, 4, 8));
        assert_eq!((offset_of!(SharedMemory, size), offset_of!(SharedMemory, offset), offset_of!(SharedMemory, dedicated)), (16, 24, 32));
        assert_eq!((offset_of!(SharedMemory, memory_type), offset_of!(SharedMemory, dimension), offset_of!(SharedMemory, format)), (36, 40, 44));
        assert_eq!((offset_of!(SharedMemory, width), offset_of!(SharedMemory, mips), offset_of!(SharedMemory, mutable_format)), (48, 64, 68));
        assert_eq!(offset_of!(SharedMemory, resource_size), 72);
    }

    #[test]
    fn fence_layout_is_the_abi() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<SharedFence>(), 16);
        assert_eq!((offset_of!(SharedFence, version), offset_of!(SharedFence, handle_type), offset_of!(SharedFence, handle)), (0, 4, 8));
        assert!(matches!(check_shared_fence(&SharedFence { version: 2, ..Default::default() }), Err(Error::Unsupported(_))));
    }

    #[test]
    fn imports_check_the_version() {
        let s = SharedMemory { version: SHARED_VERSION + 1, size: 16, ..Default::default() };
        assert!(matches!(check_shared(&s), Err(Error::Unsupported(_))));
        let s = SharedMemory { version: SHARED_VERSION, ..Default::default() };
        assert!(matches!(check_shared(&s), Err(Error::Value(_))));
    }
}
