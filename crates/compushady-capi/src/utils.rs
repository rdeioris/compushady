//! compushady::utils over the C ABI: image files, MP4 muxing, windows and input.

use super::*;
use cs::utils::image::{self as img, Encoding, ExrCompression, ImageDesc, Sample, TextureEncoding, TextureFile, TextureFileDesc, TiffCompression};
use cs::utils::video::Mp4Writer;

#[repr(C)]
pub struct CompushadyImageDesc {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    /// 0 U8, 1 U16, 2 U32, 3 F16, 4 F32.
    pub sample: u32,
    /// 0 = tightly packed.
    pub row_pitch: u32,
}

#[repr(C)]
pub struct CompushadyImageEncoding {
    /// 0 from the file extension, 1 PNG, 2 JPEG, 3 TIFF, 4 OpenEXR, 5 Radiance HDR.
    pub kind: u32,
    /// JPEG, 1..=100.
    pub quality: u32,
    /// TIFF: 0 Deflate, 1 none, 2 LZW. OpenEXR: 0 ZIP, 1 none, 2 RLE, 3 ZIPS.
    pub compression: u32,
}

unsafe fn image_desc(d: *const CompushadyImageDesc) -> Result<ImageDesc, i32> {
    let d = unsafe { d.as_ref() }.ok_or_else(|| value_error("NULL image desc".into()))?;
    let sample = Sample::from_u32(d.sample).ok_or_else(|| value_error(format!("unknown sample type {}", d.sample)))?;
    Ok(ImageDesc { width: d.width, height: d.height, channels: d.channels, sample, row_pitch: (d.row_pitch != 0).then_some(d.row_pitch) })
}

unsafe fn encoding(e: *const CompushadyImageEncoding) -> Result<Option<Encoding>, i32> {
    let Some(e) = (unsafe { e.as_ref() }) else { return Ok(None) };
    Ok(match e.kind {
        0 => None,
        1 => Some(Encoding::Png),
        2 => Some(Encoding::Jpeg { quality: u8::try_from(e.quality).map_err(|_| value_error(format!("JPEG quality {} out of range", e.quality)))? }),
        3 => Some(Encoding::Tiff {
            compression: match e.compression {
                0 => TiffCompression::Deflate,
                1 => TiffCompression::None,
                2 => TiffCompression::Lzw,
                c => return Err(value_error(format!("unknown TIFF compression {c}"))),
            },
        }),
        4 => Some(Encoding::Exr {
            compression: match e.compression {
                0 => ExrCompression::Zip,
                1 => ExrCompression::None,
                2 => ExrCompression::Rle,
                3 => ExrCompression::Zips,
                c => return Err(value_error(format!("unknown EXR compression {c}"))),
            },
        }),
        5 => Some(Encoding::Hdr),
        k => return Err(value_error(format!("unknown image encoding {k}"))),
    })
}

/// Save `size` bytes at `data` described by `desc`; `encoding` NULL = from the extension.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_save_image(path: *const c_char, data: *const u8, size: usize, desc: *const CompushadyImageDesc, encoding_: *const CompushadyImageEncoding) -> i32 {
    guard(|| {
        let (path, desc, enc) = unsafe { (str_arg(path)?, image_desc(desc)?, encoding(encoding_)?) };
        if data.is_null() && size != 0 {
            return Err(value_error("NULL image data".into()));
        }
        img::save_image(path, unsafe { bytes_arg(data, size) }, &desc, enc).check()
    })
}

/// Mip 0 / slice 0 of a 2D texture as an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_save_texture(path: *const c_char, texture: *const CompushadyResource, encoding_: *const CompushadyImageEncoding) -> i32 {
    guard(|| {
        let (path, t, enc) = unsafe { (str_arg(path)?, obj(texture)?, encoding(encoding_)?) };
        img::save_texture(path, &t.0, enc).check()
    })
}

/// An image stored in a buffer at `offset`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_save_buffer_image(path: *const c_char, buffer: *const CompushadyResource, offset: u64, desc: *const CompushadyImageDesc, encoding_: *const CompushadyImageEncoding) -> i32 {
    guard(|| {
        let (path, b, desc, enc) = unsafe { (str_arg(path)?, obj(buffer)?, image_desc(desc)?, encoding(encoding_)?) };
        img::save_buffer_image(path, &b.0, offset, &desc, enc).check()
    })
}

/// Raw bytes of a buffer, or of mip 0 / slice 0 of a texture (every plane, in order).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_save_binary(path: *const c_char, resource: *const CompushadyResource) -> i32 {
    guard(|| {
        let (path, r) = unsafe { (str_arg(path)?, obj(resource)?) };
        img::save_binary(path, &r.0).check()
    })
}

/// Decode a PNG, JPEG or TIFF: `*desc_out` (row_pitch 0) and tightly packed pixels in
/// `*data`/`*size` (free with `compushady_bytes_free`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_load_image(path: *const c_char, desc_out: *mut CompushadyImageDesc, data: *mut *mut u8, size: *mut usize) -> i32 {
    guard(|| {
        let path = unsafe { str_arg(path)? };
        let out_desc = unsafe { desc_out.as_mut() }.ok_or_else(|| value_error("NULL image desc output".into()))?;
        if data.is_null() || size.is_null() {
            return Err(value_error("NULL output pointer".into()));
        }
        let (desc, pixels) = img::load_image(path).check()?;
        *out_desc = CompushadyImageDesc { width: desc.width, height: desc.height, channels: desc.channels, sample: desc.sample as u32, row_pitch: 0 };
        unsafe { owned_bytes(pixels, data, size) }
    })
}

/// Load an image into a new 2D texture (`format` 0 picks it from the image), or a DDS or KTX2
/// into the whole texture it holds (`compushady_resource_texture_desc` says what was made).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_load_texture(device: *const CompushadyDevice, path: *const c_char, format: u32, texture: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let (d, path) = unsafe { (obj(device)?, str_arg(path)?) };
        let t = img::load_texture(&d.0, path, (format != 0).then_some(cs::Format(format))).check()?;
        unsafe { out(texture, CompushadyResource(t)) }
    })
}

/// What a DDS or KTX2 file holds. `dimension` is 1, 2 or 3; `layers` counts array layers (6 per
/// cube when `cube` is not 0: the faces +X, -X, +Y, -Y, +Z, -Z).
#[repr(C)]
pub struct CompushadyTextureFileDesc {
    pub dimension: u32,
    pub format: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub layers: u32,
    pub mips: u32,
    pub cube: u32,
}

/// A decoded DDS or KTX2: free it with `compushady_utils_texture_file_free`.
pub struct CompushadyTextureFile(TextureFile);

/// 0 from the file extension, 1 DDS, 2 KTX2.
fn texture_encoding(kind: u32) -> Result<Option<TextureEncoding>, i32> {
    match kind {
        0 => Ok(None),
        1 => Ok(Some(TextureEncoding::Dds)),
        2 => Ok(Some(TextureEncoding::Ktx2)),
        k => Err(value_error(format!("unknown texture file encoding {k}"))),
    }
}

/// Read a DDS or KTX2 file (recognised by its content).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_load(path: *const c_char, file: *mut *mut CompushadyTextureFile) -> i32 {
    guard(|| {
        let path = unsafe { str_arg(path)? };
        if file.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        unsafe { out(file, CompushadyTextureFile(img::load_texture_file(path).check()?)) }
    })
}

/// Decode a DDS or KTX2 held in memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_decode(data: *const u8, size: usize, file: *mut *mut CompushadyTextureFile) -> i32 {
    guard(|| {
        if file.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        unsafe { out(file, CompushadyTextureFile(img::decode_texture_file(bytes_arg(data, size)).check()?)) }
    })
}

/// A texture file of zeroes, to fill through `compushady_utils_texture_file_subresource`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_new(desc: *const CompushadyTextureFileDesc, file: *mut *mut CompushadyTextureFile) -> i32 {
    guard(|| {
        let d = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL texture file description".into()))?;
        let dimension = match d.dimension {
            1 => cs::TextureDimension::D1,
            2 => cs::TextureDimension::D2,
            3 => cs::TextureDimension::D3,
            v => return Err(value_error(format!("invalid texture dimension {v}"))),
        };
        let desc = TextureFileDesc { dimension, format: cs::Format(d.format), width: d.width, height: d.height, depth: d.depth, layers: d.layers, mips: d.mips, cube: d.cube != 0 };
        if file.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        unsafe { out(file, CompushadyTextureFile(TextureFile::new(desc).check()?)) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_desc(file: *const CompushadyTextureFile, desc: *mut CompushadyTextureFileDesc) -> i32 {
    guard(|| {
        let f = unsafe { obj(file)? };
        let desc = unsafe { desc.as_mut() }.ok_or_else(|| value_error("NULL texture file description".into()))?;
        let d = f.0.desc();
        *desc = CompushadyTextureFileDesc {
            dimension: match d.dimension {
                cs::TextureDimension::D1 => 1,
                cs::TextureDimension::D2 => 2,
                cs::TextureDimension::D3 => 3,
            },
            format: d.format.0,
            width: d.width,
            height: d.height,
            depth: d.depth,
            layers: d.layers,
            mips: d.mips,
            cube: d.cube as u32,
        };
        Ok(())
    })
}

/// One layer of one mip: rows (block rows for compressed formats) tightly packed, every depth
/// slice of a 3D mip one after the other. The pointer is into the file, valid until it is
/// freed, and may be written through.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_subresource(file: *mut CompushadyTextureFile, mip: u32, layer: u32, data: *mut *mut u8, size: *mut usize) -> i32 {
    guard(|| {
        let f = unsafe { obj_mut(file)? };
        if data.is_null() || size.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let d = *f.0.desc();
        if mip >= d.mips || layer >= d.layers {
            return Err(value_error(format!("mip {mip}, layer {layer}: the file has {} mips and {} layers", d.mips, d.layers)));
        }
        let texels = f.0.subresource_mut(mip, layer);
        unsafe {
            *data = texels.as_mut_ptr();
            *size = texels.len();
        }
        Ok(())
    })
}

/// Write the file; `encoding` 0 picks DDS or KTX2 from the extension, 1 is DDS, 2 KTX2.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_save(file: *const CompushadyTextureFile, path: *const c_char, encoding_: u32) -> i32 {
    guard(|| {
        let (f, path) = unsafe { (obj(file)?, str_arg(path)?) };
        img::save_texture_file(path, &f.0, texture_encoding(encoding_)?).check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_texture_file_free(file: *mut CompushadyTextureFile) {
    unsafe { free(file) }
}

/// A new texture holding every mip and layer of `file`; `format` 0 is the file's, else it or
/// its sRGB / UNORM twin.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_load_texture_from(device: *const CompushadyDevice, file: *const CompushadyTextureFile, format: u32, texture: *mut *mut CompushadyResource) -> i32 {
    guard(|| {
        let (d, f) = unsafe { (obj(device)?, obj(file)?) };
        if texture.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let t = img::load_texture_from(&d.0, &f.0, (format != 0).then_some(cs::Format(format))).check()?;
        unsafe { out(texture, CompushadyResource(t)) }
    })
}

/// Save every mip and slice of a texture as DDS (`encoding` 1) or KTX2 (2), or by the
/// extension (0); `cube` not 0 marks the slices as cube faces.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_save_texture_as(path: *const c_char, texture: *const CompushadyResource, encoding_: u32, cube: u32) -> i32 {
    guard(|| {
        let (path, t) = unsafe { (str_arg(path)?, obj(texture)?) };
        let enc = match texture_encoding(encoding_)? {
            Some(e) => e,
            None => TextureEncoding::from_path(std::path::Path::new(path)).ok_or_else(|| value_error(format!("{path}: unknown texture file extension (use .dds or .ktx2)")))?,
        };
        img::save_texture_as(path, &t.0, enc, cube != 0).check()
    })
}

pub struct CompushadyMp4Writer(Option<Mp4Writer<std::io::BufWriter<std::fs::File>>>);

fn writer(w: &mut CompushadyMp4Writer) -> Result<&mut Mp4Writer<std::io::BufWriter<std::fs::File>>, i32> {
    w.0.as_mut().ok_or_else(|| value_error("the MP4 writer is finished".into()))
}

/// An MP4 file of H.264 access units (`compushady_video_encoder_encode` output).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_mp4_create(path: *const c_char, width: u32, height: u32, fps: u32, writer_: *mut *mut CompushadyMp4Writer) -> i32 {
    guard(|| {
        let path = unsafe { str_arg(path)? };
        if writer_.is_null() {
            return Err(value_error("unexpected NULL output pointer".into()));
        }
        let desc = cs::VideoEncoderDesc { width, height, fps, ..Default::default() };
        let w = Mp4Writer::create(path, &desc).check()?;
        unsafe { out(writer_, CompushadyMp4Writer(Some(w))) }
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_mp4_write_frame(writer_: *mut CompushadyMp4Writer, data: *const u8, size: usize) -> i32 {
    guard(|| {
        if data.is_null() && size != 0 {
            return Err(value_error("NULL frame data".into()));
        }
        writer(unsafe { obj_mut(writer_)? })?.write_frame(unsafe { bytes_arg(data, size) }).check()
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_mp4_frames(writer_: *mut CompushadyMp4Writer, frames: *mut u64) -> i32 {
    guard(|| {
        let n = unsafe { obj_mut(writer_)? }.0.as_ref().map_or(0, |w| w.frames());
        unsafe { frames.as_mut() }.map(|f| *f = n).ok_or_else(|| value_error("NULL frames output".into()))
    })
}

/// Write the index; the file plays only after this. Later writes fail.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_mp4_finish(writer_: *mut CompushadyMp4Writer) -> i32 {
    guard(|| {
        let w = unsafe { obj_mut(writer_)? }.0.take().ok_or_else(|| value_error("the MP4 writer is finished".into()))?;
        w.finish().check().map(drop)
    })
}

/// Frees the writer, finishing it first (errors lost) if `compushady_utils_mp4_finish` was not called.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn compushady_utils_mp4_destroy(writer_: *mut CompushadyMp4Writer) {
    unsafe { free(writer_) }
}

#[cfg(not(target_os = "android"))]
mod window_api {
    use super::*;
    use cs::utils::window::{App, CursorGrab, CursorIcon, Event, InputState, Theme, Touch, Waker, Window, WindowDesc, WindowId};
    use std::ffi::CString;
    use std::sync::OnceLock;
    use std::time::Duration;

    pub struct CompushadyApp {
        /// None once `compushady_utils_app_run` has taken it.
        app: Option<App>,
        /// The App `run` owns, while its frame callback runs.
        active: *mut App,
        text: CString,
    }

    impl CompushadyApp {
        fn app(&mut self) -> Result<&mut App, i32> {
            if !self.active.is_null() {
                // SAFETY: set only for the duration of a frame callback, by `run`, which owns it.
                return Ok(unsafe { &mut *self.active });
            }
            self.app.as_mut().ok_or_else(|| value_error("the app has run: only compushady_utils_app_destroy is left".into()))
        }
    }

    /// The frame callback of `compushady_utils_app_run`: 0 to continue, anything else stops the
    /// loop and `run` returns it.
    pub type CompushadyFrameCallback = unsafe extern "C" fn(app: *mut CompushadyApp, user_data: *mut c_void) -> i32;

    #[repr(C)]
    pub struct CompushadyWindowDesc {
        /// NULL = "compushady".
        pub title: *const c_char,
        pub width: u32,
        pub height: u32,
        pub resizable: u32,
        pub visible: u32,
        pub format: u32,
        pub num_buffers: u32,
        pub close_on_request: u32,
        /// As `compushady_device_create_swapchain2`: 0 not given, 1 sRGB, 2 scRGB, 3 HDR10.
        pub color_space: u32,
    }

    fn window(app: &mut CompushadyApp, id: u64) -> Result<&Window, i32> {
        app.app()?.window(WindowId(id)).ok_or_else(|| value_error(format!("no window {id}")))
    }

    fn window_mut(app: &mut CompushadyApp, id: u64) -> Result<&mut Window, i32> {
        app.app()?.window_mut(WindowId(id)).ok_or_else(|| value_error(format!("no window {id}")))
    }

    fn key_names() -> &'static [(u32, CString)] {
        static NAMES: OnceLock<Vec<(u32, CString)>> = OnceLock::new();
        NAMES.get_or_init(|| cs::utils::window::Key::ALL.iter().map(|k| (k.0, CString::new(k.name().unwrap()).unwrap())).collect())
    }

    /// The `index`-th named key: its name (static) and `*value`; NULL past the last one.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_key_name(index: u32, value: *mut u32) -> *const c_char {
        match key_names().get(index as usize) {
            Some((v, name)) => {
                if let Some(out) = unsafe { value.as_mut() } {
                    *out = *v;
                }
                name.as_ptr()
            }
            None => ptr::null(),
        }
    }

    /// The event loop: one per process. Every `compushady_utils_app_*` and `compushady_utils_window_*`
    /// call, `compushady_utils_app_destroy` included, must be made on the thread that created the app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_create(app: *mut *mut CompushadyApp) -> i32 {
        guard(|| {
            if app.is_null() {
                return Err(value_error("unexpected NULL output pointer".into()));
            }
            let a = App::new().check()?;
            unsafe { out(app, CompushadyApp { app: Some(a), active: ptr::null_mut(), text: CString::default() }) }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_destroy(app: *mut CompushadyApp) {
        unsafe { free(app) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_create_window(app: *mut CompushadyApp, device: *const CompushadyDevice, desc: *const CompushadyWindowDesc, id: *mut u64) -> i32 {
        unsafe { compushady_utils_app_create_window2(app, device, desc, 0, id) }
    }

    /// `compushady_utils_app_create_window` with the present mode of the window's swapchain,
    /// as `compushady_device_create_swapchain3`: 0 vsync, 1 immediate, 2 mailbox.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_create_window2(app: *mut CompushadyApp, device: *const CompushadyDevice, desc: *const CompushadyWindowDesc, present_mode: u32, id: *mut u64) -> i32 {
        unsafe { compushady_utils_app_create_window3(app, device, desc, present_mode, 0, id) }
    }

    /// `compushady_utils_app_create_window2` with the frame latency of the window's swapchain,
    /// as `compushady_device_create_swapchain4` (0: no pacing).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_create_window3(app: *mut CompushadyApp, device: *const CompushadyDevice, desc: *const CompushadyWindowDesc, present_mode: u32, frame_latency: u32, id: *mut u64) -> i32 {
        guard(|| {
            let (a, d) = unsafe { (obj_mut(app)?, obj(device)?) };
            if id.is_null() {
                return Err(value_error("NULL output pointer".into()));
            }
            let c = unsafe { desc.as_ref() }.ok_or_else(|| value_error("NULL window desc".into()))?;
            let title = if c.title.is_null() { "compushady".to_string() } else { unsafe { str_arg(c.title)? }.to_string() };
            let desc = WindowDesc { title, width: c.width, height: c.height, resizable: c.resizable != 0, visible: c.visible != 0, format: cs::Format(c.format), num_buffers: c.num_buffers, close_on_request: c.close_on_request != 0, color_space: crate::color_space_arg(c.color_space)?, present_mode: crate::present_mode_arg(present_mode)?, theme: None, frame_latency: (frame_latency != 0).then_some(frame_latency) };
            let w = a.app()?.create_window(&d.0, &desc).check()?;
            unsafe { put(id, w.0) }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_poll(app: *mut CompushadyApp, running: *mut u32) -> i32 {
        guard(|| {
            let r = unsafe { obj_mut(app)? }.app()?.poll().check()?;
            unsafe { put(running, r as u32) }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_wait(app: *mut CompushadyApp, timeout_ms: i64, running: *mut u32) -> i32 {
        guard(|| {
            let timeout = (timeout_ms >= 0).then(|| Duration::from_millis(timeout_ms as u64));
            let r = unsafe { obj_mut(app)? }.app()?.wait(timeout).check()?;
            unsafe { put(running, r as u32) }
        })
    }

    /// Drive the app with its own loop: `frame(app, user_data)` runs once per frame (where a
    /// poll loop would run one iteration), and keeps running while a window is dragged or
    /// resized, which blocks `poll` and `wait`. Inside it use this same `app` pointer with every
    /// other call (`poll`, `wait` and `run` excluded). Returns when `exit` is called or every
    /// window created is closed (0), when a frame fails (its error), or when `frame` returns
    /// non-zero (that value). The app is used up: afterwards only `compushady_utils_app_destroy`.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_run(app: *mut CompushadyApp, frame: Option<CompushadyFrameCallback>, user_data: *mut c_void) -> i32 {
        guard(|| {
            let frame = frame.ok_or_else(|| value_error("NULL frame callback".into()))?;
            let a = unsafe { obj_mut(app)? };
            if !a.active.is_null() {
                return Err(value_error("the app is already running".into()));
            }
            let owned = a.app.take().ok_or_else(|| value_error("the app has already run".into()))?;
            // From here the handle is only reached through the raw pointer: the callback gets it
            // too and makes its own calls on it.
            let handle = app;
            let code = std::rc::Rc::new(std::cell::Cell::new(0));
            let stop = code.clone();
            let result = owned.run(move |live| {
                unsafe { (*handle).active = live as *mut App };
                let c = unsafe { frame(handle, user_data) };
                unsafe { (*handle).active = ptr::null_mut() };
                if c == 0 {
                    Ok(())
                } else {
                    stop.set(c);
                    Err(cs::Error::Value(format!("the frame callback returned {c}")))
                }
            });
            match code.get() {
                0 => result.check(),
                c => Err(set_error(c, format!("the frame callback returned {c}"))),
            }
        })
    }

    /// This frame's events (32-byte records), valid until the next poll, wait or create_window call on this app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_events(app: *mut CompushadyApp, events: *mut *const Event, count: *mut usize) -> i32 {
        guard(|| {
            let e = unsafe { obj_mut(app)? }.app()?.events();
            if events.is_null() || count.is_null() {
                return Err(value_error("NULL output pointer".into()));
            }
            unsafe {
                put(events, e.as_ptr())?;
                put(count, e.len())
            }
        })
    }

    /// A handle that wakes the app's loop from any thread (`App::waker`): free it with
    /// `compushady_utils_waker_free`. Unlike the other calls, the waker's own calls may be made
    /// on any thread, also after the app is destroyed.
    pub struct CompushadyWaker(Waker);

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_waker(app: *mut CompushadyApp, waker: *mut *mut CompushadyWaker) -> i32 {
        guard(|| {
            if waker.is_null() {
                return Err(value_error("unexpected NULL output pointer".into()));
            }
            let a = unsafe { obj_mut(app)? }.app()?;
            unsafe { out(waker, CompushadyWaker(a.waker())) }
        })
    }

    /// Wake the loop: a blocked `compushady_utils_app_wait` returns, `compushady_utils_app_run`
    /// runs a frame, with a WAKE event (15). `*delivered` (may be NULL) is 0 once the app is gone.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_waker_wake(waker: *const CompushadyWaker, delivered: *mut u32) -> i32 {
        guard(|| {
            let w = unsafe { obj(waker)? };
            let ok = w.0.wake();
            if let Some(d) = unsafe { delivered.as_mut() } {
                *d = ok as u32;
            }
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_waker_free(waker: *mut CompushadyWaker) {
        unsafe { free(waker) }
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_exit(app: *mut CompushadyApp) -> i32 {
        guard(|| {
            unsafe { obj_mut(app)? }.app()?.exit();
            Ok(())
        })
    }

    /// `*open` = 0 for closed and unknown windows.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_is_open(app: *mut CompushadyApp, id: u64, open: *mut u32) -> i32 {
        guard(|| {
            let o = unsafe { obj_mut(app)? }.app()?.window(WindowId(id)).is_some_and(|w| w.is_open());
            unsafe { put(open, o as u32) }
        })
    }

    fn swapchain(app: &mut CompushadyApp, id: u64) -> Result<&cs::Swapchain, i32> {
        window(app, id)?.swapchain().ok_or_else(|| value_error(format!("window {id} has no swapchain now")))
    }

    /// As `compushady_device_surface_formats`, for a window of the app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_surface_formats(app: *mut CompushadyApp, id: u64, formats: *mut crate::CompushadySurfaceFormat, capacity: usize, count: *mut usize) -> i32 {
        guard(|| {
            let pairs = window(unsafe { obj_mut(app)? }, id)?.surface_formats().check()?;
            let count = unsafe { count.as_mut() }.ok_or_else(|| value_error("NULL output pointer".into()))?;
            *count = pairs.len();
            if !formats.is_null() {
                for (i, (format, space)) in pairs.iter().take(capacity).enumerate() {
                    unsafe { *formats.add(i) = crate::CompushadySurfaceFormat { format: format.0, color_space: crate::color_space_code(*space) } };
                }
            }
            Ok(())
        })
    }

    /// As `compushady_device_surface_present_modes`, for a window of the app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_surface_present_modes(app: *mut CompushadyApp, id: u64, modes: *mut u32, capacity: usize, count: *mut usize) -> i32 {
        guard(|| {
            let listed = window(unsafe { obj_mut(app)? }, id)?.surface_present_modes().check()?;
            unsafe { crate::put_present_modes(&listed, modes, capacity, count) }
        })
    }

    /// As `compushady_swapchain_present_mode`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_present_mode(app: *mut CompushadyApp, id: u64, present_mode: *mut u32) -> i32 {
        guard(|| {
            let s = swapchain(unsafe { obj_mut(app)? }, id)?;
            let mode = unsafe { present_mode.as_mut() }.ok_or_else(|| value_error("NULL output pointer".into()))?;
            *mode = crate::present_mode_code(s.present_mode());
            Ok(())
        })
    }

    /// As `compushady_swapchain_wait_frame`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_wait_frame(app: *mut CompushadyApp, id: u64, timeout_ns: u64, ready: *mut u32) -> i32 {
        guard(|| {
            let s = swapchain(unsafe { obj_mut(app)? }, id)?;
            let ready = unsafe { ready.as_mut() }.ok_or_else(|| value_error("NULL output pointer".into()))?;
            *ready = s.wait_frame(std::time::Duration::from_nanos(timeout_ns)).check()? as u32;
            Ok(())
        })
    }

    /// As `compushady_swapchain_format`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_swapchain_format(app: *mut CompushadyApp, id: u64, format: *mut u32, color_space: *mut u32) -> i32 {
        guard(|| {
            let s = swapchain(unsafe { obj_mut(app)? }, id)?;
            unsafe {
                if let Some(f) = format.as_mut() {
                    *f = s.format().0;
                }
                if let Some(c) = color_space.as_mut() {
                    *c = crate::color_space_code(s.color_space());
                }
            }
            Ok(())
        })
    }

    /// As `compushady_swapchain_display_info`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_display_info(app: *mut CompushadyApp, id: u64, info: *mut crate::CompushadyDisplayInfo) -> i32 {
        guard(|| {
            let s = swapchain(unsafe { obj_mut(app)? }, id)?;
            let info = unsafe { info.as_mut() }.ok_or_else(|| value_error("NULL output pointer".into()))?;
            *info = crate::display_info_c(s.display_info());
            Ok(())
        })
    }

    /// As `compushady_swapchain_set_hdr_metadata`, for the window's swapchain (to be set
    /// again when the swapchain is rebuilt, as after a resize).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_hdr_metadata(app: *mut CompushadyApp, id: u64, metadata: *const crate::CompushadyHdrMetadata) -> i32 {
        guard(|| {
            let s = swapchain(unsafe { obj_mut(app)? }, id)?;
            let m = unsafe { metadata.as_ref() }.ok_or_else(|| value_error("NULL HDR metadata".into()))?;
            s.set_hdr_metadata(&crate::hdr_metadata_rust(m)).check()
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_size(app: *mut CompushadyApp, id: u64, width: *mut u32, height: *mut u32) -> i32 {
        guard(|| {
            let (w, h) = window(unsafe { obj_mut(app)? }, id)?.size();
            if width.is_null() || height.is_null() {
                return Err(value_error("NULL output pointer".into()));
            }
            unsafe {
                put(width, w)?;
                put(height, h)
            }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_scale_factor(app: *mut CompushadyApp, id: u64, scale: *mut f64) -> i32 {
        guard(|| {
            let s = window(unsafe { obj_mut(app)? }, id)?.scale_factor();
            unsafe { put(scale, s) }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_close(app: *mut CompushadyApp, id: u64) -> i32 {
        guard(|| {
            window_mut(unsafe { obj_mut(app)? }, id)?.close();
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_title(app: *mut CompushadyApp, id: u64, title: *const c_char) -> i32 {
        guard(|| {
            let t = unsafe { str_arg(title)? };
            window(unsafe { obj_mut(app)? }, id)?.set_title(t);
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_fullscreen(app: *mut CompushadyApp, id: u64, on: u32) -> i32 {
        guard(|| {
            window(unsafe { obj_mut(app)? }, id)?.set_fullscreen(on != 0);
            Ok(())
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_cursor_visible(app: *mut CompushadyApp, id: u64, on: u32) -> i32 {
        guard(|| {
            window(unsafe { obj_mut(app)? }, id)?.set_cursor_visible(on != 0);
            Ok(())
        })
    }

    /// `mode` 0 none, 1 confined, 2 locked.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_cursor_grab(app: *mut CompushadyApp, id: u64, mode: u32) -> i32 {
        guard(|| {
            let grab = match mode {
                0 => CursorGrab::None,
                1 => CursorGrab::Confined,
                2 => CursorGrab::Locked,
                m => return Err(value_error(format!("unknown cursor grab mode {m}"))),
            };
            window(unsafe { obj_mut(app)? }, id)?.set_cursor_grab(grab).check()
        })
    }

    /// The cursor's shape over the window, by its CSS name ("default", "pointer", "text",
    /// "move", "crosshair", "wait", "not-allowed", "ew-resize", "nwse-resize"...: winit's
    /// `CursorIcon`).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_cursor(app: *mut CompushadyApp, id: u64, name: *const c_char) -> i32 {
        guard(|| {
            let n = unsafe { str_arg(name)? };
            let icon: CursorIcon = n.parse().map_err(|_| value_error(format!("unknown cursor {n:?}")))?;
            window(unsafe { obj_mut(app)? }, id)?.set_cursor(icon);
            Ok(())
        })
    }

    /// The window's icon from `width` x `height` RGBA8 pixels (`width * height * 4` bytes); NULL
    /// `rgba` restores the default.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_icon(app: *mut CompushadyApp, id: u64, rgba: *const u8, width: u32, height: u32) -> i32 {
        guard(|| {
            let w = window(unsafe { obj_mut(app)? }, id)?;
            let icon = (!rgba.is_null()).then(|| unsafe { slice::from_raw_parts(rgba, width as usize * height as usize * 4) });
            w.set_icon(icon.map(|p| (p, width, height))).check()
        })
    }

    /// `theme` 0 follows the system, 1 light, 2 dark (Windows: a dark title bar).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_theme(app: *mut CompushadyApp, id: u64, theme: u32) -> i32 {
        guard(|| {
            let t = match theme {
                0 => None,
                1 => Some(Theme::Light),
                2 => Some(Theme::Dark),
                t => return Err(value_error(format!("unknown theme {t}"))),
            };
            window(unsafe { obj_mut(app)? }, id)?.set_theme(t);
            Ok(())
        })
    }

    /// The window's theme now: 0 unknown, 1 light, 2 dark.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_theme(app: *mut CompushadyApp, id: u64, theme: *mut u32) -> i32 {
        guard(|| {
            let t = match window(unsafe { obj_mut(app)? }, id)?.theme() {
                None => 0,
                Some(Theme::Light) => 1,
                Some(Theme::Dark) => 2,
            };
            unsafe { put(theme, t) }
        })
    }

    /// The clipboard's text (UTF-8, valid until the next call on this app), or NULL with
    /// `*has_text` 0 when it holds none.
    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_clipboard_text(app: *mut CompushadyApp, text: *mut *const c_char, has_text: *mut u32) -> i32 {
        guard(|| {
            if text.is_null() || has_text.is_null() {
                return Err(value_error("NULL output pointer".into()));
            }
            let a = unsafe { obj_mut(app)? };
            match a.app()?.clipboard_text().check()? {
                Some(t) => {
                    a.text = c_string(&t);
                    unsafe {
                        put(has_text, 1)?;
                        put(text, a.text.as_ptr())
                    }
                }
                None => unsafe {
                    put(has_text, 0)?;
                    put(text, ptr::null())
                },
            }
        })
    }

    #[cfg(any(windows, target_os = "macos", target_os = "linux", target_os = "freebsd"))]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_app_set_clipboard_text(app: *mut CompushadyApp, text: *const c_char) -> i32 {
        guard(|| {
            let t = unsafe { str_arg(text)? };
            unsafe { obj_mut(app)? }.app()?.set_clipboard_text(t).check()
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_input(app: *mut CompushadyApp, id: u64, state: *mut InputState) -> i32 {
        guard(|| {
            let s = window(unsafe { obj_mut(app)? }, id)?.input().state();
            unsafe { put(state, s) }
        })
    }

    /// Text typed this frame (UTF-8), valid until the next call on this app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_text(app: *mut CompushadyApp, id: u64, text: *mut *const c_char) -> i32 {
        guard(|| {
            let a = unsafe { obj_mut(app)? };
            let t = c_string(window(a, id)?.input().text());
            a.text = t;
            unsafe { put(text, a.text.as_ptr()) }
        })
    }

    /// Active touches, valid until the next poll, wait or create_window call on this app.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_touches(app: *mut CompushadyApp, id: u64, touches: *mut *const Touch, count: *mut usize) -> i32 {
        guard(|| {
            let t = window(unsafe { obj_mut(app)? }, id)?.input().touches();
            if touches.is_null() || count.is_null() {
                return Err(value_error("NULL output pointer".into()));
            }
            unsafe {
                put(touches, t.as_ptr())?;
                put(count, t.len())
            }
        })
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_present(app: *mut CompushadyApp, id: u64, texture: *const CompushadyResource, x: u32, y: u32) -> i32 {
        guard(|| {
            let t = unsafe { obj(texture)? };
            window(unsafe { obj_mut(app)? }, id)?.present(&t.0, x, y).check()
        })
    }

    /// As `compushady_swapchain_acquire`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_acquire(app: *mut CompushadyApp, id: u64, texture: *mut *mut CompushadyResource) -> i32 {
        guard(|| {
            let t = swapchain(unsafe { obj_mut(app)? }, id)?.acquire().check()?;
            unsafe { crate::out(texture, CompushadyResource(t)) }
        })
    }

    /// As `compushady_swapchain_present_acquired`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_present_acquired(app: *mut CompushadyApp, id: u64) -> i32 {
        guard(|| swapchain(unsafe { obj_mut(app)? }, id)?.present_acquired().check())
    }

    /// As `compushady_swapchain_out_of_date`, for the window's swapchain.
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_out_of_date(app: *mut CompushadyApp, id: u64, out_of_date: *mut u32) -> i32 {
        guard(|| {
            let v = swapchain(unsafe { obj_mut(app)? }, id)?.out_of_date() as u32;
            if let Some(o) = unsafe { out_of_date.as_mut() } {
                *o = v;
            }
            Ok(())
        })
    }

    /// Ask for a client area of `width` x `height` physical pixels (`Window::set_size`).
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn compushady_utils_window_set_size(app: *mut CompushadyApp, id: u64, width: u32, height: u32) -> i32 {
        guard(|| {
            window(unsafe { obj_mut(app)? }, id)?.set_size(width, height);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};

    fn tmp(name: &str) -> CString {
        CString::new(std::env::temp_dir().join(format!("cs-capi-utils-{}-{name}", std::process::id())).to_str().unwrap()).unwrap()
    }

    #[test]
    fn images_round_trip() {
        let path = tmp("five.tiff");
        let data: Vec<u8> = (0..4 * 3 * 5 * 4).map(|i| i as u8).collect();
        let desc = CompushadyImageDesc { width: 4, height: 3, channels: 5, sample: 4, row_pitch: 0 };
        assert_eq!(unsafe { compushady_utils_save_image(path.as_ptr(), data.as_ptr(), data.len(), &desc, ptr::null()) }, COMPUSHADY_OK);
        let mut back = CompushadyImageDesc { width: 0, height: 0, channels: 0, sample: 0, row_pitch: 9 };
        let (mut p, mut n) = (ptr::null_mut(), 0usize);
        assert_eq!(unsafe { compushady_utils_load_image(path.as_ptr(), &mut back, &mut p, &mut n) }, COMPUSHADY_OK);
        assert_eq!((back.width, back.height, back.channels, back.sample, back.row_pitch), (4, 3, 5, 4, 0));
        assert_eq!(unsafe { std::slice::from_raw_parts(p, n) }, &data[..]);
        unsafe { compushady_bytes_free(p, n) };
        std::fs::remove_file(path.to_str().unwrap()).unwrap();
    }

    #[test]
    fn missing_files_are_io_errors() {
        let (mut p, mut n) = (ptr::null_mut(), 0usize);
        let mut d = CompushadyImageDesc { width: 0, height: 0, channels: 0, sample: 0, row_pitch: 0 };
        assert_eq!(unsafe { compushady_utils_load_image(tmp("missing.png").as_ptr(), &mut d, &mut p, &mut n) }, COMPUSHADY_ERROR_IO);
        let bad = CompushadyImageEncoding { kind: 9, quality: 0, compression: 0 };
        let desc = CompushadyImageDesc { width: 1, height: 1, channels: 1, sample: 0, row_pitch: 0 };
        assert_eq!(unsafe { compushady_utils_save_image(tmp("x.png").as_ptr(), [0u8].as_ptr(), 1, &desc, &bad) }, COMPUSHADY_ERROR_VALUE);
    }

    #[test]
    fn texture_files() {
        let desc = CompushadyTextureFileDesc { dimension: 2, format: cs::Format::BC1_UNORM.0, width: 8, height: 8, depth: 1, layers: 6, mips: 2, cube: 1 };
        let mut file = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_texture_file_new(&desc, &mut file) }, COMPUSHADY_OK);
        let (mut p, mut n) = (ptr::null_mut(), 0usize);
        assert_eq!(unsafe { compushady_utils_texture_file_subresource(file, 1, 5, &mut p, &mut n) }, COMPUSHADY_OK);
        assert_eq!(n, 8);
        unsafe { slice::from_raw_parts_mut(p, n) }.copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(unsafe { compushady_utils_texture_file_subresource(file, 2, 0, &mut p, &mut n) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_texture_file_subresource(file, 0, 6, &mut p, &mut n) }, COMPUSHADY_ERROR_VALUE);
        for (name, encoding) in [("a.dds", 0), ("a.ktx2", 0), ("b.bin", 1), ("c.bin", 2)] {
            let path = tmp(name);
            assert_eq!(unsafe { compushady_utils_texture_file_save(file, path.as_ptr(), encoding) }, COMPUSHADY_OK);
            let mut back = ptr::null_mut();
            assert_eq!(unsafe { compushady_utils_texture_file_load(path.as_ptr(), &mut back) }, COMPUSHADY_OK);
            let mut d = CompushadyTextureFileDesc { dimension: 0, format: 0, width: 0, height: 0, depth: 0, layers: 0, mips: 0, cube: 0 };
            assert_eq!(unsafe { compushady_utils_texture_file_desc(back, &mut d) }, COMPUSHADY_OK);
            assert_eq!((d.dimension, d.format, d.width, d.height, d.depth, d.layers, d.mips, d.cube), (2, desc.format, 8, 8, 1, 6, 2, 1));
            assert_eq!(unsafe { compushady_utils_texture_file_subresource(back, 1, 5, &mut p, &mut n) }, COMPUSHADY_OK);
            assert_eq!(unsafe { slice::from_raw_parts(p, n) }, [1, 2, 3, 4, 5, 6, 7, 8]);
            unsafe { compushady_utils_texture_file_free(back) };
            let bytes = std::fs::read(path.to_str().unwrap()).unwrap();
            let mut decoded = ptr::null_mut();
            assert_eq!(unsafe { compushady_utils_texture_file_decode(bytes.as_ptr(), bytes.len(), &mut decoded) }, COMPUSHADY_OK);
            unsafe { compushady_utils_texture_file_free(decoded) };
            assert_eq!(unsafe { compushady_utils_texture_file_decode(bytes.as_ptr(), 20, &mut decoded) }, COMPUSHADY_ERROR_VALUE);
            std::fs::remove_file(path.to_str().unwrap()).unwrap();
        }
        assert_eq!(unsafe { compushady_utils_texture_file_save(file, tmp("x.png").as_ptr(), 0) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_texture_file_save(file, tmp("x.dds").as_ptr(), 3) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_texture_file_free(file) };
        let bad = CompushadyTextureFileDesc { layers: 5, ..desc };
        let mut none = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_texture_file_new(&bad, &mut none) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_texture_file_new(&CompushadyTextureFileDesc { dimension: 4, ..desc }, &mut none) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_texture_file_load(tmp("missing.dds").as_ptr(), &mut none) }, COMPUSHADY_ERROR_IO);
        assert_eq!(unsafe { compushady_utils_texture_file_load(ptr::null(), &mut none) }, COMPUSHADY_ERROR_VALUE);
        assert!(none.is_null());
        unsafe { compushady_utils_texture_file_free(ptr::null_mut()) };
        assert_eq!(unsafe { compushady_utils_load_texture_from(ptr::null(), ptr::null(), 0, &mut ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_texture_as(tmp("x.dds").as_ptr(), ptr::null(), 0, 0) }, COMPUSHADY_ERROR_VALUE);
    }

    #[test]
    fn mp4() {
        let path = tmp("a.mp4");
        let mut w = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_mp4_create(path.as_ptr(), 64, 64, 30, &mut w) }, COMPUSHADY_OK);
        let au = [0, 0, 0, 1, 0x67, 0x64, 0, 0x1f, 0xac, 0, 0, 0, 1, 0x68, 0xeb, 0, 0, 0, 1, 0x65, 0x88, 0x84];
        assert_eq!(unsafe { compushady_utils_mp4_write_frame(w, au.as_ptr(), au.len()) }, COMPUSHADY_OK);
        let mut frames = 0u64;
        assert_eq!(unsafe { compushady_utils_mp4_frames(w, &mut frames) }, COMPUSHADY_OK);
        assert_eq!(frames, 1);
        assert_eq!(unsafe { compushady_utils_mp4_finish(w) }, COMPUSHADY_OK);
        assert_eq!(unsafe { compushady_utils_mp4_write_frame(w, au.as_ptr(), au.len()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_mp4_destroy(w) };
        let file = std::fs::read(path.to_str().unwrap()).unwrap();
        assert_eq!(&file[4..8], b"ftyp");
        std::fs::remove_file(path.to_str().unwrap()).unwrap();
    }

    #[cfg(not(target_os = "android"))]
    #[test]
    fn key_names() {
        use super::window_api::compushady_utils_key_name;
        let mut value = 0u32;
        let first = unsafe { compushady_utils_key_name(0, &mut value) };
        assert_eq!((unsafe { CStr::from_ptr(first) }.to_str().unwrap(), value), ("A", 4));
        assert!(unsafe { compushady_utils_key_name(10_000, &mut value) }.is_null());
    }

    #[test]
    fn bad_arguments_are_errors() {
        let desc = CompushadyImageDesc { width: 1, height: 1, channels: 1, sample: 0, row_pitch: 0 };
        let p = tmp("bad.png");
        assert_eq!(unsafe { compushady_utils_save_image(ptr::null(), [0u8].as_ptr(), 1, &desc, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_image(p.as_ptr(), [0u8].as_ptr(), 1, ptr::null(), ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_image(p.as_ptr(), ptr::null(), 1, &desc, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_texture(p.as_ptr(), ptr::null(), ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_load_image(p.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_mp4_create(p.as_ptr(), 64, 64, 30, ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_mp4_write_frame(ptr::null_mut(), ptr::null(), 0) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_mp4_frames(ptr::null_mut(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_mp4_finish(ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        unsafe { compushady_utils_mp4_destroy(ptr::null_mut()) };
        let mut d = CompushadyImageDesc { width: 0, height: 0, channels: 0, sample: 0, row_pitch: 0 };
        assert_eq!(unsafe { compushady_utils_load_image(p.as_ptr(), &mut d, ptr::null_mut(), ptr::null_mut()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_buffer_image(ptr::null(), ptr::null(), 0, &desc, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_buffer_image(p.as_ptr(), ptr::null(), 0, &desc, ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_binary(ptr::null(), ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_save_binary(p.as_ptr(), ptr::null()) }, COMPUSHADY_ERROR_VALUE);
        let mut t = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_load_texture(ptr::null(), p.as_ptr(), 0, &mut t) }, COMPUSHADY_ERROR_VALUE);
        assert_eq!(unsafe { compushady_utils_load_texture(ptr::null(), ptr::null(), 0, &mut t) }, COMPUSHADY_ERROR_VALUE);
        assert!(t.is_null());
        let mut w = ptr::null_mut();
        assert_eq!(unsafe { compushady_utils_mp4_create(ptr::null(), 64, 64, 30, &mut w) }, COMPUSHADY_ERROR_VALUE);
        assert!(w.is_null());
        assert!(!std::path::Path::new(p.to_str().unwrap()).exists(), "a NULL output must not create the file");
    }
}
