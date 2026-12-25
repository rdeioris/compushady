//! Command lists on WebGL2: each operation becomes a closure, run in order at submit (so a
//! list sees uploads written after it was recorded, as on the other backends) and again at
//! every submission of a reusable list. GL runs in order: no barriers, and a submission is done
//! once its calls are issued.

use std::any::Any;
use std::sync::Arc;

use wasm_bindgen::JsValue;
use web_sys::WebGl2RenderingContext as Gl;

use super::pipeline::{attribute, BindingVersion, Bound, WebGl2Rasterizer};
use super::{as_gl, element_twin, gpu_wrote, sub_data, read_buffer, Attachment, Class, Fbo, Gpu, ResRef};
use crate::backend::{BarrierImpl, CommandListImpl, FenceImpl, Op, RasterizerImpl, RecordedBindings, RecordedImpl, RenderPassImpl, SignaledFence, Wait};
use crate::copy::ResolvedCopy;
use crate::render_pass::{IndexFormat, Load};
use crate::{Error, Result};

/// A colour target of a render pass.
struct Color {
    target: ResRef,
    load: Load<[f32; 4]>,
    store: bool,
    resolve: Option<ResRef>,
}

/// A depth target of a render pass.
struct Depth {
    target: ResRef,
    load: Load<f32>,
    store: bool,
    stencil: Load<u8>,
}

/// What the commands of one submission share.
struct Exec<'g> {
    gpu: &'g Gpu,
    /// The open render pass's framebuffer.
    pass: Option<Fbo<'g>>,
    bound: Bound,
    index: Option<(ResRef, u64, IndexFormat)>,
    vertex: Vec<Option<(ResRef, u64)>>,
    /// The vertex attribute arrays enabled by the last draw.
    enabled: u32,
}

type Cmd = Box<dyn Fn(&mut Exec) -> Result<()>>;

pub(crate) struct WebGl2CommandList {
    gpu: Arc<Gpu>,
    cmds: Vec<Cmd>,
    /// The targets of the render pass being recorded.
    pass: Option<Arc<(Vec<Color>, Option<Depth>)>>,
}

single_threaded!(WebGl2CommandList);

impl WebGl2CommandList {
    pub fn new(gpu: Arc<Gpu>) -> Self {
        Self { gpu, cmds: Vec::new(), pass: None }
    }

    fn push(&mut self, cmd: impl Fn(&mut Exec) -> Result<()> + 'static) {
        self.cmds.push(Box::new(cmd));
    }
}

/// Run `cmds` on `gpu`, leaving GL as every command expects it.
fn run(gpu: &Gpu, cmds: &[Cmd]) -> Result<Arc<dyn FenceImpl>> {
    gpu.check_lost()?;
    let mut exec = Exec { gpu, pass: None, bound: Bound::default(), index: None, vertex: Vec::new(), enabled: 0 };
    let mut result = Ok(());
    for c in cmds {
        result = c(&mut exec);
        if result.is_err() {
            break;
        }
    }
    let gl = &gpu.gl;
    exec.pass = None;
    for i in 0..32 {
        if exec.enabled & (1 << i) != 0 {
            gl.disable_vertex_attrib_array(i);
        }
    }
    gl.bind_buffer(Gl::ARRAY_BUFFER, None);
    gl.bind_buffer(Gl::ELEMENT_ARRAY_BUFFER, None);
    gl.use_program(None);
    gpu.collect_errors("a command list");
    result.map(|()| Arc::new(SignaledFence) as Arc<dyn FenceImpl>)
}

struct Recorded {
    gpu: Arc<Gpu>,
    cmds: Vec<Cmd>,
}

single_threaded!(Recorded);

impl RecordedImpl for Recorded {
    fn submit(&self, _fixups: &[BarrierImpl<'_>], _full: bool, _waits: &[Wait]) -> Result<Arc<dyn FenceImpl>> {
        run(&self.gpu, &self.cmds)
    }
}

fn rasterizer(p: &Arc<dyn RasterizerImpl>) -> Result<&WebGl2Rasterizer> {
    (p.as_ref() as &dyn Any).downcast_ref::<WebGl2Rasterizer>().ok_or_else(|| Error::Value("Expected a WebGL2 Rasterizer".into()))
}

fn version(bindings: &RecordedBindings) -> Result<Arc<BindingVersion>> {
    bindings.clone().downcast::<BindingVersion>().map_err(|_| Error::Value("Expected WebGL2 bindings".into()))
}

fn res(r: &dyn crate::backend::ResourceImpl) -> Result<ResRef> {
    Ok(as_gl(r)?.r.clone())
}

/// Clear the attachments of the bound draw framebuffer: `colors[i]` for colour target `i`,
/// `depth` for the depth (and stencil) target. Clears ignore the pipeline's masks and scissor.
fn clear(gl: &Gl, colors: &[(Class, Option<[f32; 4]>)], depth: Option<(Class, Option<f32>, Option<u8>)>) {
    gl.disable(Gl::SCISSOR_TEST);
    gl.color_mask(true, true, true, true);
    gl.depth_mask(true);
    gl.stencil_mask(0xff);
    for (i, (class, c)) in colors.iter().enumerate() {
        let Some(c) = c else { continue };
        match class {
            Class::Uint => gl.clear_bufferuiv_with_u32_array(Gl::COLOR, i as i32, &c.map(|x| x as u32)),
            Class::Sint => gl.clear_bufferiv_with_i32_array(Gl::COLOR, i as i32, &c.map(|x| x as i32)),
            _ => gl.clear_bufferfv_with_f32_array(Gl::COLOR, i as i32, c),
        }
    }
    match depth {
        Some((Class::DepthStencil, d, s)) if d.is_some() || s.is_some() => match (d, s) {
            (Some(d), Some(s)) => gl.clear_bufferfi(Gl::DEPTH_STENCIL, 0, d, s as i32),
            (Some(d), None) => gl.clear_bufferfv_with_f32_array(Gl::DEPTH, 0, &[d]),
            (None, Some(s)) => gl.clear_bufferiv_with_i32_array(Gl::STENCIL, 0, &[s as i32]),
            _ => {}
        },
        Some((_, Some(d), _)) => gl.clear_bufferfv_with_f32_array(Gl::DEPTH, 0, &[d]),
        _ => {}
    }
}

/// A framebuffer drawing into `colors` and `depth`, with its size.
fn target_fbo<'g>(gpu: &'g Gpu, colors: &[Option<ResRef>], depth: Option<&ResRef>) -> Result<(Fbo<'g>, u32, u32)> {
    let colors: Vec<Option<Attachment<'_>>> = colors.iter().map(|c| c.as_ref().map(ResRef::attachment).transpose()).collect::<Result<_>>()?;
    let depth = depth.map(ResRef::attachment).transpose()?;
    let (w, h) = colors.iter().flatten().chain(depth.iter()).next().map(Attachment::extent).unwrap_or((1, 1));
    let fbo = Fbo::new(gpu, Gl::DRAW_FRAMEBUFFER, &colors, depth)?;
    Ok((fbo, w, h))
}

fn class_of(r: &ResRef) -> Result<Class> {
    Ok(r.texture()?.fmt.class)
}

/// Bind the vertex buffers of `r`'s slots, for instances from `first_instance` (GL draws from
/// instance zero: the per-instance attributes start further on).
fn bind_vertex(exec: &mut Exec, r: &WebGl2Rasterizer, first_instance: u32) -> Result<()> {
    let gl = &exec.gpu.gl;
    let mut enabled = 0u32;
    for (slot, layout) in r.vertex_slots().iter().enumerate() {
        if layout.attributes.is_empty() {
            continue;
        }
        let (buffer, offset) = exec.vertex.get(slot).and_then(|v| v.as_ref()).ok_or_else(|| Error::Value(format!("no vertex buffer in slot {slot}")))?;
        let b = buffer.buffer()?;
        let start = buffer.offset + offset + if layout.per_instance { first_instance as u64 * layout.stride as u64 } else { 0 };
        let mut selected = false;
        for a in &layout.attributes {
            enabled |= 1 << a.location;
            let at = start + a.offset as u64;
            let key = Some((b.serial, at, a.format, layout.stride, layout.per_instance));
            if exec.bound.attributes[a.location as usize] == key {
                continue;
            }
            exec.bound.attributes[a.location as usize] = key;
            if !std::mem::replace(&mut selected, true) {
                gl.bind_buffer(Gl::ARRAY_BUFFER, Some(&b.buffer));
            }
            let (size, ty, normalized, integer) = attribute(a.format);
            let at = at as f64;
            if integer {
                gl.vertex_attrib_i_pointer_with_f64(a.location, size, ty, layout.stride as i32, at);
            } else {
                gl.vertex_attrib_pointer_with_f64(a.location, size, ty, normalized, layout.stride as i32, at);
            }
            gl.vertex_attrib_divisor(a.location, layout.per_instance as u32);
        }
    }
    for i in 0..32 {
        let bit = 1 << i;
        if enabled & bit != 0 && exec.enabled & bit == 0 {
            gl.enable_vertex_attrib_array(i);
        } else if enabled & bit == 0 && exec.enabled & bit != 0 {
            gl.disable_vertex_attrib_array(i);
        }
    }
    exec.enabled = enabled;
    Ok(())
}

/// Run `draw` with `pipeline` set up: in the open render pass, or into the pipeline's baked
/// targets.
fn draw(exec: &mut Exec, pipeline: &Arc<dyn RasterizerImpl>, bindings: &BindingVersion, offsets: &[u32], push: &[u8], first_instance: u32, draw: impl FnOnce(&Gl, u32) -> Result<()>) -> Result<()> {
    let r = rasterizer(pipeline)?;
    let gpu = exec.gpu;
    let baked = match exec.pass {
        Some(_) => None,
        None => {
            let (colors, depth) = r.targets(0)?;
            let (fbo, w, h) = target_fbo(gpu, &colors, depth.as_ref())?;
            let gl = &gpu.gl;
            gl.viewport(0, 0, w as i32, h as i32);
            gl.depth_range(0.0, 1.0);
            gl.disable(Gl::SCISSOR_TEST);
            Some(fbo)
        }
    };
    r.apply(&mut exec.bound, bindings, offsets, push, first_instance)?;
    bind_vertex(exec, r, first_instance)?;
    let result = draw(&gpu.gl, r.mode());
    drop(baked);
    result
}

/// `len` bytes of `r` at `offset` (indirect arguments).
fn read_args(gpu: &Gpu, r: &ResRef, offset: u64, len: usize) -> Result<Vec<u32>> {
    let mut bytes = vec![0u8; len];
    read_buffer(gpu, r.buffer()?, r.offset + offset, &mut bytes);
    Ok(bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
}

fn index_type(f: IndexFormat) -> (u32, u64) {
    match f {
        IndexFormat::U16 => (Gl::UNSIGNED_SHORT, 2),
        IndexFormat::U32 => (Gl::UNSIGNED_INT, 4),
    }
}

fn draw_indexed(exec: &mut Exec, mode: u32, indices: u32, instances: u32, first_index: u32) -> Result<()> {
    let gl = &exec.gpu.gl;
    let (buffer, offset, format) = exec.index.as_ref().ok_or_else(|| Error::Value("draw_indexed without an index buffer".into()))?;
    let b = buffer.buffer()?;
    // A twin is brought up to date at each draw, which binds buffers of its own.
    let serial = b.index.then_some(b.serial);
    if serial.is_none() || exec.bound.element != serial {
        gl.bind_buffer(Gl::ELEMENT_ARRAY_BUFFER, Some(&element_twin(exec.gpu, b)?));
        exec.bound.element = serial;
    }
    let (ty, size) = index_type(*format);
    gl.draw_elements_instanced_with_f64(mode, indices as i32, ty, (buffer.offset + offset + first_index as u64 * size) as f64, instances as i32);
    Ok(())
}

fn no_count<T>(count: Option<T>) -> Result<()> {
    match count {
        Some(_) => Err(Error::Unsupported("indirect draw counts on WebGL2".into())),
        None => Ok(()),
    }
}

fn begin_render(exec: &mut Exec, colors: &[Color], depth: Option<&Depth>, width: u32, height: u32) -> Result<()> {
    if exec.pass.is_some() {
        return Err(Error::Value("a render pass is already open".into()));
    }
    let gpu = exec.gpu;
    let targets: Vec<Option<ResRef>> = colors.iter().map(|c| Some(c.target.clone())).collect();
    let (fbo, _, _) = target_fbo(gpu, &targets, depth.map(|d| &d.target))?;
    // DontCare clears to zero.
    let load = |l: &Load<[f32; 4]>| match l {
        Load::Load => None,
        Load::Clear(c) => Some(*c),
        Load::DontCare => Some([0.0; 4]),
    };
    let color_clears = colors.iter().map(|c| Ok((class_of(&c.target)?, load(&c.load)))).collect::<Result<Vec<_>>>()?;
    let depth_clear = match depth {
        Some(d) => Some((
            class_of(&d.target)?,
            match &d.load {
                Load::Load => None,
                Load::Clear(z) => Some(*z),
                Load::DontCare => Some(0.0),
            },
            match &d.stencil {
                Load::Load => None,
                Load::Clear(s) => Some(*s),
                Load::DontCare => Some(0),
            },
        )),
        None => None,
    };
    let gl = &gpu.gl;
    clear(gl, &color_clears, depth_clear);
    gl.viewport(0, 0, width as i32, height as i32);
    gl.depth_range(0.0, 1.0);
    gl.scissor(0, 0, width as i32, height as i32);
    gl.enable(Gl::SCISSOR_TEST);
    gl.blend_color(0.0, 0.0, 0.0, 0.0);
    exec.pass = Some(fbo);
    exec.bound = Bound::default();
    exec.index = None;
    Ok(())
}

/// Close the open render pass: resolve what has a resolve target, and tell GL which targets
/// nothing reads any more.
fn end_render(exec: &mut Exec, colors: &[Color], depth: Option<&Depth>) -> Result<()> {
    let fbo = exec.pass.take().ok_or_else(|| Error::Value("end_render without a render pass".into()))?;
    exec.index = None;
    exec.bound = Bound::default();
    let gpu = exec.gpu;
    let gl = &gpu.gl;
    let invalidate = |target: u32, points: &[u32]| {
        if points.is_empty() {
            return Ok(());
        }
        let list: js_sys::Array = points.iter().map(|p| JsValue::from(*p)).collect();
        gl.invalidate_framebuffer(target, &list).map_err(super::js_err)
    };
    let mut done: Vec<u32> = colors.iter().enumerate().filter(|(_, c)| !c.store && c.resolve.is_none()).map(|(i, _)| Gl::COLOR_ATTACHMENT0 + i as u32).collect();
    if let Some(d) = depth.filter(|d| !d.store) {
        done.push(d.target.attachment()?.point(0));
    }
    invalidate(Gl::DRAW_FRAMEBUFFER, &done)?;
    drop(fbo);
    for c in colors {
        let Some(to) = &c.resolve else { continue };
        let _read = resolve(gpu, &c.target, to)?;
        if !c.store {
            invalidate(Gl::READ_FRAMEBUFFER, &[Gl::COLOR_ATTACHMENT0])?;
        }
    }
    Ok(())
}

/// Average the samples of `src` into `dst`: the framebuffer it is read through, still bound.
fn resolve<'g>(gpu: &'g Gpu, src: &ResRef, dst: &ResRef) -> Result<Fbo<'g>> {
    let (a, b) = (src.attachment()?, dst.attachment()?);
    let depth = a.texture.fmt.is_depth();
    let mask = if depth { Gl::DEPTH_BUFFER_BIT } else { Gl::COLOR_BUFFER_BIT };
    let (ca, cb) = ([Some(a)], [Some(b)]);
    let read = Fbo::new(gpu, Gl::READ_FRAMEBUFFER, if depth { &[] } else { &ca }, depth.then_some(a))?;
    let _draw = Fbo::new(gpu, Gl::DRAW_FRAMEBUFFER, if depth { &[] } else { &cb }, depth.then_some(b))?;
    let gl = &gpu.gl;
    gl.disable(Gl::SCISSOR_TEST);
    gl.color_mask(true, true, true, true);
    gl.depth_mask(true);
    let (w, h) = a.extent();
    gl.blit_framebuffer(0, 0, w as i32, h as i32, 0, 0, w as i32, h as i32, mask, Gl::NEAREST);
    Ok(read)
}

/// A copy, run at submit.
fn copy(gpu: &Gpu, src: &ResRef, dst: &ResRef, copy: &ResolvedCopy) -> Result<()> {
    let gl = &gpu.gl;
    match *copy {
        ResolvedCopy::BufferToBuffer { size, src_offset, dst_offset } => {
            let (s, d) = (src.buffer()?, dst.buffer()?);
            if s.index != d.index {
                // WebGL keeps index buffers apart from the others: from the CPU's copy only.
                let (Some(shadow), true) = (&s.upload, d.index) else {
                    return Err(Error::Unsupported("copies between a BufferDesc::index_only buffer and another on WebGL2, but from a HEAP_UPLOAD one".into()));
                };
                let start = (src.offset + src_offset) as usize;
                sub_data(gpu, d, dst.offset + dst_offset, &shadow.lock().unwrap()[start..start + size as usize]);
                return Ok(());
            }
            gl.bind_buffer(Gl::COPY_READ_BUFFER, Some(&s.buffer));
            gl.bind_buffer(Gl::COPY_WRITE_BUFFER, Some(&d.buffer));
            gl.copy_buffer_sub_data_with_f64_and_f64_and_f64(Gl::COPY_READ_BUFFER, Gl::COPY_WRITE_BUFFER, (src.offset + src_offset) as f64, (dst.offset + dst_offset) as f64, size as f64);
            gl.bind_buffer(Gl::COPY_READ_BUFFER, None);
            gl.bind_buffer(Gl::COPY_WRITE_BUFFER, None);
            gpu_wrote(gpu, d, dst.offset + dst_offset, size);
        }
        ResolvedCopy::BufferToTexture { src_offset, dst_slice, dst_mip, dst_plane } => {
            let (b, t) = (src.buffer()?, dst.texture()?);
            let texture = t.texture.as_ref().ok_or_else(|| Error::Unsupported("copies into multisampled textures on WebGL2".into()))?;
            let mip = dst.mips.start + dst_mip;
            let layout = crate::layout::plane_layout(&t.desc, mip, dst_plane, super::ROW_ALIGN)?;
            let [_, _, depth] = t.desc.mip_extent(mip);
            gl.bind_buffer(Gl::PIXEL_UNPACK_BUFFER, Some(&b.buffer));
            gl.pixel_storei(Gl::UNPACK_ROW_LENGTH, (layout.row_pitch / t.fmt.bytes) as i32);
            gl.pixel_storei(Gl::UNPACK_IMAGE_HEIGHT, layout.blocks_high as i32);
            gl.bind_texture(t.target, Some(texture));
            let (w, h, at) = (layout.width as i32, layout.height as i32, (src.offset + src_offset) as f64);
            let (fmt, ty) = (t.fmt.transfer, t.fmt.ty);
            let result = match t.target {
                Gl::TEXTURE_2D => gl.tex_sub_image_2d_with_i32_and_i32_and_u32_and_type_and_f64(t.target, mip as i32, 0, 0, w, h, fmt, ty, at),
                Gl::TEXTURE_3D => gl.tex_sub_image_3d_with_f64(t.target, mip as i32, 0, 0, 0, w, h, depth as i32, fmt, ty, at),
                _ => gl.tex_sub_image_3d_with_f64(t.target, mip as i32, 0, 0, (dst.slices.start + dst_slice) as i32, w, h, 1, fmt, ty, at),
            };
            gl.bind_texture(t.target, None);
            gl.pixel_storei(Gl::UNPACK_ROW_LENGTH, 0);
            gl.pixel_storei(Gl::UNPACK_IMAGE_HEIGHT, 0);
            gl.bind_buffer(Gl::PIXEL_UNPACK_BUFFER, None);
            result.map_err(super::js_err)?;
        }
        ResolvedCopy::TextureToBuffer { dst_offset, src_slice, src_mip, src_plane } => {
            let (t, b) = (src.texture()?, dst.buffer()?);
            let mip = src.mips.start + src_mip;
            let layout = crate::layout::plane_layout(&t.desc, mip, src_plane, super::ROW_ALIGN)?;
            let (read_format, read_type, pixel) = t.fmt.read_transfer().ok_or_else(|| Error::Unsupported("reading depth or stencil back on WebGL2".into()))?;
            let direct = read_format == t.fmt.transfer && read_type == t.fmt.ty && pixel == t.fmt.bytes;
            let [w, h, depth] = t.desc.mip_extent(mip);
            let (layers, first) = if t.target == Gl::TEXTURE_3D { (depth, 0) } else { (1, src.slices.start + src_slice) };
            let image = layout.row_pitch as u64 * layout.blocks_high as u64;
            for z in 0..layers {
                let a = Attachment { texture: t, mip, layer: first + z };
                let _fbo = Fbo::new(gpu, Gl::READ_FRAMEBUFFER, &[Some(a)], None)?;
                let at = dst.offset + dst_offset + z as u64 * image;
                if direct {
                    gl.bind_buffer(Gl::PIXEL_PACK_BUFFER, Some(&b.buffer));
                    gl.pixel_storei(Gl::PACK_ROW_LENGTH, (layout.row_pitch / t.fmt.bytes) as i32);
                    let result = gl.read_pixels_with_f64(0, 0, w as i32, h as i32, read_format, read_type, at as f64);
                    gl.pixel_storei(Gl::PACK_ROW_LENGTH, 0);
                    gl.bind_buffer(Gl::PIXEL_PACK_BUFFER, None);
                    result.map_err(super::js_err)?;
                } else {
                    // Read in the layout readPixels takes, repack on the CPU.
                    // readPixels wants the typed array of its type.
                    let count = w * h * pixel / if pixel == 16 { 4 } else { 1 };
                    let view: js_sys::Object = match read_type {
                        Gl::FLOAT => js_sys::Float32Array::new_with_length(count).into(),
                        Gl::UNSIGNED_INT => js_sys::Uint32Array::new_with_length(count).into(),
                        Gl::INT => js_sys::Int32Array::new_with_length(count).into(),
                        Gl::UNSIGNED_INT_2_10_10_10_REV => js_sys::Uint32Array::new_with_length(w * h).into(),
                        _ => js_sys::Uint8Array::new_with_length(count).into(),
                    };
                    gl.read_pixels_with_opt_array_buffer_view(0, 0, w as i32, h as i32, read_format, read_type, Some(&view)).map_err(super::js_err)?;
                    let buffer = js_sys::Reflect::get(&view, &"buffer".into()).map_err(super::js_err)?;
                    let pixels = js_sys::Uint8Array::new(&buffer).to_vec();
                    let mut out = vec![0u8; image as usize];
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            let p = (y * w as usize + x) * pixel as usize;
                            let o = y * layout.row_pitch as usize + x * t.fmt.bytes as usize;
                            t.fmt.pack(&pixels[p..p + pixel as usize], &mut out[o..o + t.fmt.bytes as usize]);
                        }
                    }
                    let len = (image as usize).min((b.size - at) as usize);
                    gl.bind_buffer(Gl::COPY_WRITE_BUFFER, Some(&b.buffer));
                    gl.buffer_sub_data_with_f64_and_u8_array(Gl::COPY_WRITE_BUFFER, at as f64, &out[..len]);
                    gl.bind_buffer(Gl::COPY_WRITE_BUFFER, None);
                }
            }
            gpu_wrote(gpu, b, dst.offset + dst_offset, (image * layers as u64).min(b.size - dst.offset - dst_offset));
        }
        ResolvedCopy::TextureToTexture { src: from, dst: to, extent, src_slice, dst_slice, src_mip, dst_mip, .. } => {
            let (s, d) = (src.texture()?, dst.texture()?);
            if s.fmt.is_integer() != d.fmt.is_integer() || s.fmt.class == super::Class::Uint && d.fmt.class == super::Class::Sint || s.fmt.class == super::Class::Sint && d.fmt.class == super::Class::Uint {
                return Err(Error::Unsupported("copies between integer and other formats on WebGL2".into()));
            }
            let mask = match s.fmt.class {
                Class::Depth => Gl::DEPTH_BUFFER_BIT,
                Class::DepthStencil => Gl::DEPTH_BUFFER_BIT | Gl::STENCIL_BUFFER_BIT,
                _ => Gl::COLOR_BUFFER_BIT,
            };
            let (sm, dm) = (src.mips.start + src_mip, dst.mips.start + dst_mip);
            for z in 0..extent[2] {
                let layer = |r: &ResRef, t: &super::GlTexture, slice: u32, origin: u32| if t.target == Gl::TEXTURE_3D { origin + z } else { r.slices.start + slice + z };
                let a = Attachment { texture: s, mip: sm, layer: layer(src, s, src_slice, from[2]) };
                let b = Attachment { texture: d, mip: dm, layer: layer(dst, d, dst_slice, to[2]) };
                let depth = mask != Gl::COLOR_BUFFER_BIT;
                let (ca, cb) = ([Some(a)], [Some(b)]);
                    let _read = Fbo::new(gpu, Gl::READ_FRAMEBUFFER, if depth { &[] } else { &ca }, depth.then_some(a))?;
                let _draw = Fbo::new(gpu, Gl::DRAW_FRAMEBUFFER, if depth { &[] } else { &cb }, depth.then_some(b))?;
                gl.disable(Gl::SCISSOR_TEST);
                gl.color_mask(true, true, true, true);
                gl.depth_mask(true);
                gl.stencil_mask(0xff);
                let (sx, sy, dx, dy, w, h) = (from[0] as i32, from[1] as i32, to[0] as i32, to[1] as i32, extent[0] as i32, extent[1] as i32);
                gl.blit_framebuffer(sx, sy, sx + w, sy + h, dx, dy, dx + w, dy + h, mask, Gl::NEAREST);
            }
        }
    }
    Ok(())
}

impl CommandListImpl for WebGl2CommandList {
    fn barriers(&mut self, _barriers: &[BarrierImpl<'_>]) -> Result<()> {
        Ok(())
    }

    fn full_barrier(&mut self) -> Result<()> {
        Ok(())
    }

    fn record(&mut self, op: Op<'_>) -> Result<()> {
        match op {
            Op::Draw { pipeline, bindings, vertices, instances, first_vertex, first_instance, push, offsets } => {
                rasterizer(pipeline)?;
                let (p, b, o, push) = (pipeline.clone(), version(bindings)?, offsets.to_vec(), push.to_vec());
                self.push(move |e| draw(e, &p, &b, &o, &push, first_instance, |gl, mode| {
                    gl.draw_arrays_instanced(mode, first_vertex as i32, vertices as i32, instances as i32);
                    Ok(())
                }));
            }
            Op::DrawIndexed { pipeline, bindings, indices, instances, first_index, base_vertex, first_instance, push, offsets } => {
                if base_vertex != 0 {
                    return Err(Error::Unsupported("base_vertex on WebGL2".into()));
                }
                rasterizer(pipeline)?;
                let (p, b, o, push) = (pipeline.clone(), version(bindings)?, offsets.to_vec(), push.to_vec());
                self.push(move |e| {
                    if e.pass.is_none() {
                        return Err(Error::Value("draw_indexed outside a render pass".into()));
                    }
                    let r = rasterizer(&p)?;
                    r.apply(&mut e.bound, &b, &o, &push, first_instance)?;
                    bind_vertex(e, r, first_instance)?;
                    draw_indexed(e, r.mode(), indices, instances, first_index)
                });
            }
            Op::DrawIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                no_count(count)?;
                rasterizer(pipeline)?;
                let (p, b, o, push, args) = (pipeline.clone(), version(bindings)?, offsets.to_vec(), push.to_vec(), res(args)?);
                self.push(move |e| {
                    let gpu = e.gpu;
                    for i in 0..draw_count as u64 {
                        let a = read_args(gpu, &args, offset + i * stride as u64, 16)?;
                        draw(e, &p, &b, &o, &push, a[3], |gl, mode| {
                            gl.draw_arrays_instanced(mode, a[2] as i32, a[0] as i32, a[1] as i32);
                            Ok(())
                        })?;
                    }
                    Ok(())
                });
            }
            Op::DrawIndexedIndirect { pipeline, bindings, args, offset, draw_count, stride, count, push, offsets } => {
                no_count(count)?;
                rasterizer(pipeline)?;
                let (p, b, o, push, args) = (pipeline.clone(), version(bindings)?, offsets.to_vec(), push.to_vec(), res(args)?);
                self.push(move |e| {
                    if e.pass.is_none() {
                        return Err(Error::Value("draw_indexed_indirect outside a render pass".into()));
                    }
                    let r = rasterizer(&p)?;
                    for i in 0..draw_count as u64 {
                        let a = read_args(e.gpu, &args, offset + i * stride as u64, 20)?;
                        if a[3] != 0 {
                            return Err(Error::Unsupported("indirect draws with a base vertex on WebGL2".into()));
                        }
                        r.apply(&mut e.bound, &b, &o, &push, a[4])?;
                        bind_vertex(e, r, a[4])?;
                        draw_indexed(e, r.mode(), a[0], a[1], a[2])?;
                    }
                    Ok(())
                });
            }
            Op::BeginRender { pass } => {
                let RenderPassImpl { color, depth, width, height, .. } = pass;
                let colors = color
                    .iter()
                    .map(|c| Ok(Color { target: res(c.view.as_ref())?, load: c.load, store: c.store, resolve: c.resolve.map(|r| res(r.as_ref())).transpose()? }))
                    .collect::<Result<Vec<_>>>()?;
                let depth = depth.as_ref().map(|d| Ok::<_, Error>(Depth { target: res(d.view.as_ref())?, load: d.load, store: d.store, stencil: d.stencil })).transpose()?;
                let (width, height) = (*width, *height);
                let pass = Arc::new((colors, depth));
                self.pass = Some(pass.clone());
                self.push(move |e| begin_render(e, &pass.0, pass.1.as_ref(), width, height));
            }
            Op::EndRender => {
                let pass = self.pass.take().ok_or_else(|| Error::Value("end_render without a render pass".into()))?;
                self.push(move |e| end_render(e, &pass.0, pass.1.as_ref()));
            }
            Op::SetViewport(vp) => self.push(move |e| {
                let gl = &e.gpu.gl;
                gl.viewport(vp.x as i32, vp.y as i32, vp.width as i32, vp.height as i32);
                gl.depth_range(vp.min_depth, vp.max_depth);
                Ok(())
            }),
            Op::SetScissor(s) => self.push(move |e| {
                e.gpu.gl.scissor(s.x as i32, s.y as i32, s.width as i32, s.height as i32);
                Ok(())
            }),
            Op::SetBlendConstant([r, g, b, a]) => self.push(move |e| {
                e.gpu.gl.blend_color(r, g, b, a);
                Ok(())
            }),
            Op::SetIndexBuffer { buffer, offset, format } => {
                let buffer = res(buffer)?;
                buffer.buffer()?;
                self.push(move |e| {
                    e.index = Some((buffer.clone(), offset, format));
                    Ok(())
                });
            }
            Op::SetVertexBuffer { slot, buffer, offset } => {
                let buffer = res(buffer)?;
                buffer.buffer()?;
                self.push(move |e| {
                    let slot = slot as usize;
                    if e.vertex.len() <= slot {
                        e.vertex.resize(slot + 1, None);
                    }
                    e.vertex[slot] = Some((buffer.clone(), offset));
                    Ok(())
                });
            }
            Op::Clear { pipeline, color, depth } => {
                rasterizer(pipeline)?;
                let p = pipeline.clone();
                self.push(move |e| {
                    if e.pass.is_some() {
                        return Err(Error::Value("clear inside a render pass".into()));
                    }
                    let r = rasterizer(&p)?;
                    e.bound = Bound::default();
                    for layer in 0..r.layers() {
                        let (colors, d) = r.targets(layer)?;
                        let (_fbo, _, _) = target_fbo(e.gpu, &colors, d.as_ref())?;
                        let color_clears = colors.iter().map(|c| Ok(match c {
                            Some(c) => (class_of(c)?, Some(color)),
                            None => (Class::Unorm, None),
                        })).collect::<Result<Vec<_>>>()?;
                        let depth_clear = d.as_ref().map(|d| Ok::<_, Error>((class_of(d)?, Some(depth), Some(0)))).transpose()?;
                        clear(&e.gpu.gl, &color_clears, depth_clear);
                    }
                    Ok(())
                });
            }
            Op::Copy { src, dst, copy: c } => {
                let (s, d, c) = (res(src)?, res(dst)?, *c);
                self.push(move |e| {
                    if e.pass.is_some() {
                        return Err(Error::Value("copies cannot run inside a render pass".into()));
                    }
                    e.bound = Bound::default();
                    copy(e.gpu, &s, &d, &c)
                });
            }
            Op::Resolve { src, dst } => {
                let (s, d) = (res(src)?, res(dst)?);
                self.push(move |e| {
                    e.bound = Bound::default();
                    resolve(e.gpu, &s, &d).map(drop)
                });
            }
            Op::Dispatch { .. } | Op::DispatchIndirect { .. } => return Err(Error::Unsupported("compute on WebGL2".into())),
            Op::SetShadingRate(_) => return Err(Error::Unsupported("variable rate shading on WebGL2".into())),
            Op::SetDepthBounds(..) => return Err(Error::Unsupported("the depth bounds test on WebGL2".into())),
            Op::ResetQuery { .. } | Op::BeginQuery { .. } | Op::EndQuery { .. } | Op::ResolveQueries { .. } => return Err(Error::Unsupported("queries on the webgl2 backend".into())),
            Op::DispatchMesh { .. } | Op::DispatchMeshIndirect { .. } => return Err(Error::Unsupported("mesh shaders on WebGL2".into())),
            Op::DispatchRays { .. } | Op::DispatchRaysIndirect { .. } | Op::BuildTlas { .. } | Op::BuildTlasFrom { .. } | Op::WriteTlasTransforms { .. } | Op::BuildBlas { .. } | Op::BuildMicromap { .. } | Op::BuildClusters { .. } | Op::BuildClusterBlas { .. } => {
                return Err(Error::Unsupported("ray tracing on WebGL2".into()));
            }
            // Never issued: WebGL zero-fills new textures itself.
            Op::InitTexture { .. } => return Err(Error::Unsupported("texture initialisation in a WebGL2 command list".into())),
        }
        Ok(())
    }

    fn submit(self: Box<Self>, _fixups: &[BarrierImpl<'_>], _full: bool, _waits: &[Wait]) -> Result<Arc<dyn FenceImpl>> {
        run(&self.gpu, &self.cmds)
    }

    fn finish(self: Box<Self>) -> Result<Option<Box<dyn RecordedImpl>>> {
        Ok(Some(Box::new(Recorded { gpu: self.gpu, cmds: self.cmds })))
    }
}
