//! Buffers several devices share (spec docs/superpowers/specs/2026-12-22-cross-device-design.md):
//! one block of system RAM that every device imports.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr::NonNull;
use std::sync::Arc;

use crate::{Buffer, BufferDesc, Device, Error, HeapType, Result};

/// Zeroed, page-aligned RAM. Every buffer over it holds it: the last one frees it.
pub struct HostBlock {
    ptr: NonNull<u8>,
    layout: Layout,
}

// SAFETY: plain memory; what is in it is synchronised by the program, as mapped buffers are.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl HostBlock {
    /// `size` bytes, a multiple of `alignment` (a power of two).
    pub(crate) fn new(size: u64, alignment: u64) -> Result<Arc<Self>> {
        let too_big = || Error::Buffer(format!("{size} bytes of shared system memory (alignment {alignment})"));
        let layout = usize::try_from(size).ok().zip(usize::try_from(alignment).ok()).and_then(|(s, a)| Layout::from_size_align(s, a).ok()).ok_or_else(too_big)?;
        if layout.size() == 0 {
            return Err(too_big());
        }
        // SAFETY: the size is not zero.
        let ptr = NonNull::new(unsafe { alloc_zeroed(layout) }).ok_or_else(|| Error::Buffer(format!("out of system memory ({size} bytes)")))?;
        Ok(Arc::new(Self { ptr, layout }))
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn size(&self) -> u64 {
        self.layout.size() as u64
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout.
        unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// `e`, naming the device it is about.
fn on(device: &Device, e: Error) -> Error {
    let name = &device.info().name;
    match e {
        Error::Buffer(m) => Error::Buffer(format!("{name}: {m}")),
        Error::Backend(m) => Error::Backend(format!("{name}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{name}: {m}")),
        e => e,
    }
}

impl Device {
    /// One block of system RAM as a buffer of each of `devices`, in their order: what one GPU
    /// writes, the others and the CPU read, with no copy. The devices may be of different
    /// vendors, each with [`Capabilities::cross_device_buffers`](crate::Capabilities::cross_device_buffers).
    ///
    /// Each is an ordinary buffer (SRV, UAV, CBV, copies, views, indirect arguments), except that
    /// acceleration structures are not built from it, and that `map`, `upload` and `readback`
    /// work on it as on a Readback buffer: wait for the GPU's work first.
    ///
    /// compushady tracks each device alone and cannot see that the buffers are the same memory.
    /// Before a device reads what another wrote, or writes what another still reads or writes, its
    /// queue must wait for that work's fence ([`Queue::wait`](crate::Queue::wait)). Without it the
    /// data may be old or wrong.
    ///
    /// Every GPU access crosses the PCIe bus. Copy the data to a buffer of the device's own for
    /// shaders that read it many times.
    pub fn create_cross_device_buffer(devices: &[&Device], desc: &BufferDesc) -> Result<Vec<Buffer>> {
        if devices.len() < 2 {
            return Err(Error::Value("a cross-device buffer needs at least two devices".into()));
        }
        if devices.iter().enumerate().any(|(i, d)| devices[..i].iter().any(|o| Arc::ptr_eq(&o.lost, &d.lost))) {
            return Err(Error::Value("a cross-device buffer lists a device twice".into()));
        }
        if desc.heap_type != HeapType::Default || desc.sparse || desc.shared {
            return Err(Error::Value("a cross-device buffer is HeapType::Default, not sparse and not shared".into()));
        }
        let (mut size, mut alignment) = (0, 1);
        for d in devices {
            d.alive()?;
            d.check_buffer_desc(desc)?;
            if !d.capabilities().cross_device_buffers {
                return Err(on(d, Error::Unsupported(format!("cross-device buffers on this {} device (Capabilities::cross_device_buffers)", d.backend().name()))));
            }
            let (s, a) = d.observe(d.inner.host_buffer_layout(desc)).map_err(|e| on(d, e))?;
            (size, alignment) = (size.max(s), alignment.max(a));
        }
        let size = size.checked_next_multiple_of(alignment).ok_or_else(|| Error::Buffer("a cross-device buffer too big for memory".into()))?;
        let block = HostBlock::new(size, alignment)?;
        devices.iter().map(|d| Ok(d.new_resource(d.observe(d.inner.create_host_buffer(&block, desc)).map_err(|e| on(d, e))?, None))).collect()
    }
}

#[cfg(test)]
mod tests {
    use crate::fake::fake;
    use crate::{BufferDesc, CopyRegion, Device, Error, HeapType};

    fn desc(size: u64) -> BufferDesc {
        BufferDesc { size, stride: 4, ..Default::default() }
    }

    #[test]
    fn one_memory_in_the_order_given() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        la.lock().unwrap().host_layout = Some((100, 16));
        lb.lock().unwrap().host_layout = Some((300, 4096)); // a driver that wants more bytes
        let buffers = Device::create_cross_device_buffer(&[&a, &b], &desc(100)).unwrap();
        assert_eq!(buffers.len(), 2);
        buffers[0].upload(&[1, 2, 3, 4], 8).unwrap();
        assert_eq!(buffers[1].readback(4, 8).unwrap(), [1, 2, 3, 4]);
        let (x, y) = (buffers[0].map().unwrap(), buffers[1].map().unwrap());
        assert_eq!(x.as_ptr(), y.as_ptr());
        assert_eq!(x.as_ptr() as usize % 4096, 0);
        assert_eq!(buffers[1].readback(4, 0).unwrap(), [0; 4], "the block is zeroed");
        assert_eq!(buffers[0].info().heap_type, HeapType::Default);
        // Each buffer is its own device's.
        let up = b.create_buffer(desc(100)).unwrap();
        assert!(buffers[1].copy_to(&up, &CopyRegion::default()).is_ok());
        assert!(buffers[0].copy_to(&up, &CopyRegion::default()).is_err());
        drop((x, buffers));
        assert_eq!(unsafe { *y.as_ptr().add(8) }, 1, "the last buffer keeps the block");
    }

    #[test]
    fn refusals() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        for log in [&la, &lb] {
            log.lock().unwrap().host_layout = Some((256, 4096));
        }
        let make = |devices: &[&Device], desc: BufferDesc| Device::create_cross_device_buffer(devices, &desc);
        assert!(matches!(make(&[&a], desc(256)), Err(Error::Value(_))));
        assert!(matches!(make(&[&a, &a.clone()], desc(256)), Err(Error::Value(_))));
        for bad in [BufferDesc { heap_type: HeapType::Upload, ..desc(256) }, BufferDesc { sparse: true, ..desc(256) }, BufferDesc { shared: true, ..desc(256) }] {
            assert!(matches!(make(&[&a, &b], bad), Err(Error::Value(_))), "{bad:?}");
        }
        assert!(matches!(make(&[&a, &b], desc(0)), Err(Error::Buffer(_))));
        lb.lock().unwrap().fail_host = true;
        assert!(matches!(make(&[&a, &b], desc(256)), Err(Error::Buffer(_))));
        assert_eq!(la.lock().unwrap().host_buffers, 0, "the first device's buffer is released");
        lb.lock().unwrap().host_layout = None;
        assert!(matches!(make(&[&a, &b], desc(256)), Err(Error::Unsupported(_))));
    }

    #[test]
    fn not_exported_to_another_copy() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        for log in [&la, &lb] {
            log.lock().unwrap().host_layout = Some((256, 4096));
        }
        let buffers = Device::create_cross_device_buffer(&[&a, &b], &desc(256)).unwrap();
        assert!(matches!(buffers[0].export_native(), Err(Error::Unsupported(_))));
        assert!(a.create_buffer(desc(256)).unwrap().export_native().is_ok());
    }

    #[test]
    fn not_a_build_input() {
        let ((a, la), (b, lb)) = (fake(None), fake(None));
        for log in [&la, &lb] {
            log.lock().unwrap().host_layout = Some((256, 4096));
        }
        let buffers = Device::create_cross_device_buffer(&[&a, &b], &desc(256)).unwrap();
        assert!(matches!(crate::not_a_build_input(&buffers[0], "build_blas"), Err(Error::Unsupported(_))));
        assert!(crate::not_a_build_input(&a.create_buffer(desc(256)).unwrap(), "build_blas").is_ok());
    }
}
