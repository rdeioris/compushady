//! Programs on WebGL2: each stage goes from naga to GLSL ES 3.00; uniform blocks bind by name
//! (`uniformBlockBinding`) to the binding point of their CBV index, combined texture/sampler
//! uniforms get one texture unit each, and push constants are plain uniforms.

use std::cell::Cell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

use web_sys::{WebGl2RenderingContext as Gl, WebGlProgram, WebGlShader, WebGlUniformLocation};

use super::super::web_shaders::{group_of, split_binding, used_globals};
use super::{as_gl, compare_function, format_name, gl_format, Gpu, Object, ResRef, WebGl2Sampler};
use crate::backend::{RasterizerDescImpl, RasterizerImpl, RecordedBindings, ResourceImpl, SamplerImpl};
use crate::raster_state::{BlendComponent, BlendFactor, BlendOp, BlendState, CullMode, Topology};
use crate::render_pass::{AttributeFormat, VertexSlot};
use crate::shaders::LaidOutWgsl;
use crate::types::*;
use crate::{Error, Result};

/// A texture unit of the program: the SRV it samples and the sampler it samples it with.
struct TextureUnit {
    unit: u32,
    srv: u32,
    sampler: Option<u32>,
}

/// A push constant leaf: where it is in the push bytes and how to set it.
struct Immediate {
    location: WebGlUniformLocation,
    ty: naga::back::glsl::GlslUniformType,
    offset: u32,
}

pub(super) struct Program {
    serial: u64,
    gl: Gl,
    program: WebGlProgram,
    /// The CBV indices the program reads (each bound at its own binding point).
    cbv: Vec<u32>,
    textures: Vec<TextureUnit>,
    immediates: Vec<Immediate>,
    /// `naga_vs_first_instance`, which the vertex shader adds to `gl_InstanceID`, and its value.
    first_instance: Option<WebGlUniformLocation>,
    first: Cell<u32>,
}

type Slots = HashMap<naga::Handle<naga::GlobalVariable>, (BindingClass, u32)>;

/// One stage's GLSL, what naga says about its names, and the slot of each of its resources.
struct Stage {
    source: String,
    reflection: naga::back::glsl::ReflectionInfo,
    slots: Slots,
}

/// What WebGL2 has no resource of `class` in `space` for.
fn check_class(class: BindingClass, space: naga::AddressSpace) -> Result<()> {
    if class == BindingClass::Uav {
        return Err(Error::Unsupported("UAVs on WebGL2 (no storage buffers or images)".into()));
    }
    if let naga::AddressSpace::Storage { .. } = space {
        return Err(Error::Unsupported("structured and byte address buffers on WebGL2 (no storage buffers): use constant buffers or textures".into()));
    }
    Ok(())
}

fn translate(shader: &ShaderBlob, desc: &crate::backend::ComputeDescImpl<'_>, stage: naga::ShaderStage) -> Result<Stage> {
    let mut module = super::super::web_shaders::parse_module(shader, desc, "webgl2")?;
    let used = used_globals(&module);
    let mut slots = Slots::new();
    let handles: Vec<_> = module.global_variables.iter().map(|(h, _)| h).collect();
    for h in handles {
        let Some(binding) = module.global_variables[h].binding else { continue };
        let (class, index) = split_binding(binding.binding);
        if used.as_ref().is_none_or(|u| u.contains(&h)) {
            check_class(class, module.global_variables[h].space)?;
        }
        slots.insert(h, (class, index));
        module.global_variables.get_mut(h).binding = Some(naga::ResourceBinding { group: group_of(class) as u32, binding: index });
    }
    let entry = module
        .entry_points
        .iter()
        .find(|e| e.stage == stage && shader.entry_point.as_deref().is_none_or(|n| n == e.name))
        .or_else(|| module.entry_points.iter().find(|e| e.stage == stage))
        .map(|e| e.name.clone())
        .ok_or_else(|| Error::Value(format!("the shader has no {stage:?} entry point")))?;
    validate(&module, "")?;
    write_glsl(&module, stage, entry, slots)
}

fn validate(module: &naga::Module, source: &str) -> Result<naga::valid::ModuleInfo> {
    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(module)
        .map_err(|e| Error::Value(format!("invalid shader: {}", e.emit_to_string(source))))
}

/// A stage of WGSL given with its layout: the source is read once for every pipeline of it.
fn translate_laid_out(gpu: &Gpu, wgsl: &LaidOutWgsl, stage: naga::ShaderStage) -> Result<Stage> {
    let read = gpu.modules.borrow().get(&wgsl.source).cloned();
    let read = match read {
        Some(read) => read,
        None => {
            let module = naga::front::wgsl::parse_str(&wgsl.source).map_err(|e| Error::Value(format!("invalid WGSL: {}", e.emit_to_string(&wgsl.source))))?;
            let info = validate(&module, &wgsl.source)?;
            let read = Arc::new((module, info));
            gpu.modules.borrow_mut().insert(wgsl.source.clone(), read.clone());
            read
        }
    };
    let (module, info) = &*read;
    let index = module
        .entry_points
        .iter()
        .position(|e| e.stage == stage && e.name == wgsl.entry_point)
        .ok_or_else(|| Error::Value(format!("the shader has no {stage:?} entry point {}", wgsl.entry_point)))?;
    let used = info.get_entry_point(index);
    let mut slots = Slots::new();
    for (h, global) in module.global_variables.iter() {
        let Some(at) = global.binding.filter(|_| !used[h].is_empty()) else { continue };
        let (binding, slot) = wgsl
            .layout
            .slots()
            .find(|(b, _)| (b.group, b.binding) == (at.group, at.binding))
            .ok_or_else(|| Error::Value(format!("{} reads @group({}) @binding({}), which its layout does not have", wgsl.entry_point, at.group, at.binding)))?;
        check_class(binding.ty.class(), global.space)?;
        slots.insert(h, (binding.ty.class(), slot));
    }
    write_glsl(module, stage, wgsl.entry_point.clone(), slots)
}

/// The GLSL of one entry point of a valid `module`.
fn write_glsl(module: &naga::Module, stage: naga::ShaderStage, entry: String, slots: Slots) -> Result<Stage> {
    use naga::back::glsl;
    // Only what this entry point reaches: naga writes the other functions of the module too, and
    // the browser compiles all of it for every program.
    let mut trimmed = module.clone();
    trimmed.entry_points.retain(|e| e.stage == stage && e.name == entry);
    naga::compact::compact(&mut trimmed, naga::compact::KeepUnused::No);
    let info = validate(&trimmed, "")?;
    // The trimmed module numbers its globals anew: a resource keeps the slot of its binding.
    let at: HashMap<_, _> = slots.iter().filter_map(|(h, slot)| Some((module.global_variables[*h].binding?, *slot))).collect();
    let slots = trimmed.global_variables.iter().filter_map(|(h, global)| Some((h, *at.get(&global.binding?)?))).collect();
    let (module, info) = (&trimmed, &info);
    let options = glsl::Options {
        version: glsl::Version::Embedded { version: 300, is_webgl: true },
        writer_flags: glsl::WriterFlags::ADJUST_COORDINATE_SPACE | glsl::WriterFlags::FORCE_POINT_SIZE,
        binding_map: Default::default(),
        zero_initialize_workgroup_memory: false,
    };
    let pipeline = glsl::PipelineOptions { shader_stage: stage, entry_point: entry, multiview: None };
    let mut source = String::new();
    let reflection = glsl::Writer::new(&mut source, module, info, &options, &pipeline, naga::proc::BoundsCheckPolicies::default())
        .and_then(|mut w| w.write())
        .map_err(|e| Error::Unsupported(format!("shader not expressible in GLSL ES 3.00 (WebGL2): {e}")))?;
    Ok(Stage { source, reflection, slots })
}

/// Whether it compiled is asked only once the program does not link: the question waits for the
/// compiler, which otherwise works on both stages at once.
fn compile(gl: &Gl, kind: u32, source: &str) -> Result<WebGlShader> {
    let shader = gl.create_shader(kind).ok_or_else(|| Error::Backend("unable to create a shader".into()))?;
    gl.shader_source(&shader, source);
    gl.compile_shader(&shader);
    Ok(shader)
}

/// What tells two programs apart: the GLSL of their stages and where its names are bound.
fn program_key(stages: &[Stage; 2], push_size: u32) -> String {
    use std::fmt::Write;
    let mut key = format!("{push_size}");
    for s in stages {
        let slot = |h: &naga::Handle<naga::GlobalVariable>| s.slots.get(h).map(|b| b.1);
        let mut names: Vec<_> = s.reflection.uniforms.iter().map(|(h, name)| (name, slot(h), None)).collect();
        names.extend(s.reflection.texture_mapping.iter().map(|(name, m)| (name, slot(&m.texture), m.sampler.as_ref().and_then(slot))));
        names.sort();
        let _ = write!(key, "\n{names:?}\n{}", s.source);
    }
    key
}

impl Drop for Program {
    fn drop(&mut self) {
        self.gl.delete_program(Some(&self.program));
    }
}

impl Program {
    /// The program of `stages`: a live pipeline's, or a new one.
    fn get(gpu: &Gpu, stages: [Stage; 2], desc: &crate::backend::ComputeDescImpl<'_>) -> Result<Arc<Self>> {
        let key = program_key(&stages, desc.push_size);
        if let Some(program) = gpu.programs.borrow().get(&key).and_then(Weak::upgrade) {
            return Ok(program);
        }
        let program = Arc::new(Self::new(gpu, stages, desc)?);
        let mut programs = gpu.programs.borrow_mut();
        programs.retain(|_, p| p.strong_count() > 0);
        programs.insert(key, Arc::downgrade(&program));
        Ok(program)
    }

    fn new(gpu: &Gpu, stages: [Stage; 2], desc: &crate::backend::ComputeDescImpl<'_>) -> Result<Self> {
        let gl = &gpu.gl;
        let [vs, fs] = &stages;
        let (v, f) = (compile(gl, Gl::VERTEX_SHADER, &vs.source)?, compile(gl, Gl::FRAGMENT_SHADER, &fs.source)?);
        let program = gl.create_program().ok_or_else(|| Error::Backend("unable to create a program".into()))?;
        gl.attach_shader(&program, &v);
        gl.attach_shader(&program, &f);
        gl.link_program(&program);
        if !gl.get_program_parameter(&program, Gl::LINK_STATUS).as_bool().unwrap_or(false) {
            let log = gl.get_program_info_log(&program).unwrap_or_default();
            let refused = [(&v, vs), (&f, fs)].into_iter().find(|(s, _)| !gl.get_shader_parameter(s, Gl::COMPILE_STATUS).as_bool().unwrap_or(false));
            let error = match refused {
                Some((s, stage)) => format!("WebGL2 refused the GLSL of a shader: {}\n{}", gl.get_shader_info_log(s).unwrap_or_default(), stage.source),
                None => format!("WebGL2 refused to link the program: {log}"),
            };
            gl.delete_shader(Some(&v));
            gl.delete_shader(Some(&f));
            gl.delete_program(Some(&program));
            return Err(Error::Value(error));
        }
        gl.delete_shader(Some(&v));
        gl.delete_shader(Some(&f));
        let mut this = Program { serial: super::serial(), gl: gl.clone(), program, cbv: Vec::new(), textures: Vec::new(), immediates: Vec::new(), first_instance: None, first: Cell::new(0) };
        this.first_instance = gl.get_uniform_location(&this.program, naga::back::glsl::FIRST_INSTANCE_BINDING);
        gl.use_program(Some(&this.program));
        let result = this.reflect(gpu, &stages, desc);
        gl.use_program(None);
        result.map(|()| this)
    }

    fn reflect(&mut self, gpu: &Gpu, stages: &[Stage], desc: &crate::backend::ComputeDescImpl<'_>) -> Result<()> {
        let gl = &gpu.gl;
        for s in stages {
            for (h, name) in &s.reflection.uniforms {
                let Some(&(BindingClass::Cbv, slot)) = s.slots.get(h) else { continue };
                if slot >= gpu.max.uniform_bindings {
                    return Err(Error::Unsupported(format!("constant buffer {} on WebGL2 (at most {} binding points)", slot, gpu.max.uniform_bindings)));
                }
                let index = gl.get_uniform_block_index(&self.program, name);
                if index == Gl::INVALID_INDEX {
                    continue;
                }
                gl.uniform_block_binding(&self.program, index, slot);
                if !self.cbv.contains(&slot) {
                    self.cbv.push(slot);
                }
            }
            let mut names: Vec<_> = s.reflection.texture_mapping.iter().collect();
            names.sort_by(|a, b| a.0.cmp(b.0));
            for (name, mapping) in names {
                let Some(location) = gl.get_uniform_location(&self.program, name) else { continue };
                let srv = s.slots.get(&mapping.texture).map(|b| b.1).ok_or_else(|| Error::Value(format!("texture {name} has no binding")))?;
                let sampler = mapping.sampler.and_then(|h| s.slots.get(&h)).map(|b| b.1);
                let unit = self.textures.len() as u32;
                if unit >= gpu.max.combined_texture_units {
                    return Err(Error::Unsupported(format!("more than {} texture/sampler pairs on WebGL2", gpu.max.combined_texture_units)));
                }
                gl.uniform1i(Some(&location), unit as i32);
                self.textures.push(TextureUnit { unit, srv, sampler });
            }
            for item in &s.reflection.immediates_items {
                if item.offset >= desc.push_size {
                    continue;
                }
                if let Some(location) = gl.get_uniform_location(&self.program, &item.access_path) {
                    self.immediates.push(Immediate { location, ty: item.ty, offset: item.offset });
                }
            }
        }
        Ok(())
    }

    /// Set the push constants from `push`.
    fn push(&self, gl: &Gl, push: &[u8]) {
        use naga::back::glsl::{GlslScalarKind as K, GlslUniformType as T};
        for i in &self.immediates {
            let size = i.ty.size() as usize;
            let mut bytes = vec![0u8; size];
            let start = (i.offset as usize).min(push.len());
            let end = (i.offset as usize + size).min(push.len());
            bytes[..end - start].copy_from_slice(&push[start..end]);
            let words = |n: usize| bytes.chunks_exact(4).take(n).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect::<Vec<u32>>();
            let floats = |w: Vec<u32>| w.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
            let ints = |w: Vec<u32>| w.into_iter().map(|x| x as i32).collect::<Vec<i32>>();
            let loc = Some(&i.location);
            let (n, kind) = match i.ty {
                T::Scalar(s) => (1, s.kind),
                T::Vector { size, scalar } => (size as usize, scalar.kind),
                T::Matrix { columns, rows, .. } => {
                    // Columns are padded to 2 or 4 floats in the push bytes, packed for GL.
                    let (c, r, stride) = (columns as usize, rows as usize, rows.alignment() as usize);
                    let all = floats(words(c * stride));
                    let m: Vec<f32> = (0..c).flat_map(|col| all[col * stride..col * stride + r].to_vec()).collect();
                    match (c, r) {
                        (2, 2) => gl.uniform_matrix2fv_with_f32_array(loc, false, &m),
                        (3, 3) => gl.uniform_matrix3fv_with_f32_array(loc, false, &m),
                        (4, 4) => gl.uniform_matrix4fv_with_f32_array(loc, false, &m),
                        (2, 3) => gl.uniform_matrix2x3fv_with_f32_array(loc, false, &m),
                        (2, 4) => gl.uniform_matrix2x4fv_with_f32_array(loc, false, &m),
                        (3, 2) => gl.uniform_matrix3x2fv_with_f32_array(loc, false, &m),
                        (3, 4) => gl.uniform_matrix3x4fv_with_f32_array(loc, false, &m),
                        (4, 2) => gl.uniform_matrix4x2fv_with_f32_array(loc, false, &m),
                        _ => gl.uniform_matrix4x3fv_with_f32_array(loc, false, &m),
                    }
                    continue;
                }
            };
            let w = words(n);
            match (kind, n) {
                (K::Float, 1) => gl.uniform1fv_with_f32_array(loc, &floats(w)),
                (K::Float, 2) => gl.uniform2fv_with_f32_array(loc, &floats(w)),
                (K::Float, 3) => gl.uniform3fv_with_f32_array(loc, &floats(w)),
                (K::Float, _) => gl.uniform4fv_with_f32_array(loc, &floats(w)),
                (K::Sint, 1) => gl.uniform1iv_with_i32_array(loc, &ints(w)),
                (K::Sint, 2) => gl.uniform2iv_with_i32_array(loc, &ints(w)),
                (K::Sint, 3) => gl.uniform3iv_with_i32_array(loc, &ints(w)),
                (K::Sint, _) => gl.uniform4iv_with_i32_array(loc, &ints(w)),
                (K::Uint, 1) => gl.uniform1uiv_with_u32_array(loc, &w),
                (K::Uint, 2) => gl.uniform2uiv_with_u32_array(loc, &w),
                (K::Uint, 3) => gl.uniform3uiv_with_u32_array(loc, &w),
                (K::Uint, _) => gl.uniform4uiv_with_u32_array(loc, &w),
            }
        }
    }
}

/// A frozen set of bindings of a pipeline.
pub(crate) struct BindingVersion {
    cbv: Vec<Option<Arc<dyn ResourceImpl>>>,
    srv: Vec<Option<Arc<dyn ResourceImpl>>>,
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
}

struct Bindings {
    resources: Mutex<[Vec<Option<Arc<dyn ResourceImpl>>>; 2]>,
    samplers: Vec<Option<Arc<dyn SamplerImpl>>>,
    current: Mutex<Option<Arc<BindingVersion>>>,
    dynamic_cbv: Vec<u32>,
}

impl Bindings {
    fn snapshot(&self) -> Arc<BindingVersion> {
        let mut current = self.current.lock().unwrap();
        if let Some(v) = current.as_ref() {
            return v.clone();
        }
        let r = self.resources.lock().unwrap();
        let v = Arc::new(BindingVersion { cbv: r[0].clone(), srv: r[1].clone(), samplers: self.samplers.clone() });
        *current = Some(v.clone());
        v
    }

    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        let slot = match class {
            BindingClass::Cbv => 0,
            BindingClass::Srv => 1,
            BindingClass::Uav => return Err(Error::Unsupported("UAVs on WebGL2".into())),
            BindingClass::Sampler => return Err(Error::Value("samplers cannot be rebound".into())),
        };
        as_gl(resource.as_ref())?;
        let mut resources = self.resources.lock().unwrap();
        let list = &mut resources[slot];
        if index as usize >= list.len() {
            list.resize(index as usize + 1, None);
        }
        list[index as usize] = Some(resource.clone());
        drop(resources);
        *self.current.lock().unwrap() = None;
        Ok(())
    }
}

/// The fixed-function state of a pipeline, as GL enums.
#[derive(Clone, Copy, PartialEq)]
struct Fixed {
    cull: Option<u32>,
    front_face: u32,
    depth: Option<(u32, bool)>,
    bias: Option<(f32, f32)>,
    /// Blend (equal for every target): `None` when disabled.
    blend: Option<[u32; 6]>,
    write_mask: [bool; 4],
    alpha_to_coverage: bool,
}

struct State {
    mode: u32,
    fixed: Fixed,
    vertex: Vec<VertexSlot>,
}

/// What the commands of a submission left set in GL (`None`: not known), so that a draw issues
/// only what differs from the draw before it.
#[derive(Default)]
pub(super) struct Bound {
    program: Option<u64>,
    fixed: Option<Fixed>,
    /// Serial, offset and size at each uniform binding point.
    cbv: Vec<Option<(u64, u64, u64)>>,
    /// The serials of the texture and sampler (0: none) of each unit.
    units: Vec<Option<(u64, u64)>>,
    /// The buffer's serial, the offset, the format, the stride and the divisor of each vertex
    /// attribute.
    pub(super) attributes: [Option<(u64, u64, AttributeFormat, u32, bool)>; 32],
    /// The serial of the index buffer.
    pub(super) element: Option<u64>,
}

/// `list[i] = value`: whether that changed it.
fn changed<T: PartialEq + Clone>(list: &mut Vec<Option<T>>, i: usize, value: T) -> bool {
    if list.len() <= i {
        list.resize(i + 1, None);
    }
    if list[i].as_ref() == Some(&value) {
        return false;
    }
    list[i] = Some(value);
    true
}

pub struct WebGl2Rasterizer {
    gpu: Arc<Gpu>,
    program: Arc<Program>,
    bindings: Bindings,
    state: State,
    /// The targets of draws outside a render pass.
    rtv: Vec<Arc<dyn ResourceImpl>>,
    dsv: Option<Arc<dyn ResourceImpl>>,
}

single_threaded!(WebGl2Rasterizer, BindingVersion, Bindings);

fn blend_factor(f: BlendFactor) -> Result<u32> {
    Ok(match f {
        BlendFactor::Zero => Gl::ZERO,
        BlendFactor::One => Gl::ONE,
        BlendFactor::Src => Gl::SRC_COLOR,
        BlendFactor::OneMinusSrc => Gl::ONE_MINUS_SRC_COLOR,
        BlendFactor::SrcAlpha => Gl::SRC_ALPHA,
        BlendFactor::OneMinusSrcAlpha => Gl::ONE_MINUS_SRC_ALPHA,
        BlendFactor::Dst => Gl::DST_COLOR,
        BlendFactor::OneMinusDst => Gl::ONE_MINUS_DST_COLOR,
        BlendFactor::DstAlpha => Gl::DST_ALPHA,
        BlendFactor::OneMinusDstAlpha => Gl::ONE_MINUS_DST_ALPHA,
        BlendFactor::SrcAlphaSaturated => Gl::SRC_ALPHA_SATURATE,
        BlendFactor::Constant => Gl::CONSTANT_COLOR,
        BlendFactor::OneMinusConstant => Gl::ONE_MINUS_CONSTANT_COLOR,
        _ => return Err(Error::Unsupported("dual-source blending on WebGL2".into())),
    })
}

fn blend_op(c: &BlendComponent) -> u32 {
    match c.op {
        BlendOp::Add => Gl::FUNC_ADD,
        BlendOp::Subtract => Gl::FUNC_SUBTRACT,
        BlendOp::ReverseSubtract => Gl::FUNC_REVERSE_SUBTRACT,
        BlendOp::Min => Gl::MIN,
        BlendOp::Max => Gl::MAX,
    }
}

fn blend(b: &BlendState) -> Result<Option<[u32; 6]>> {
    if b.is_disabled() {
        return Ok(None);
    }
    Ok(Some([blend_factor(b.color.src)?, blend_factor(b.color.dst)?, blend_factor(b.alpha.src)?, blend_factor(b.alpha.dst)?, blend_op(&b.color), blend_op(&b.alpha)]))
}

impl WebGl2Rasterizer {
    pub(super) fn new(gpu: Arc<Gpu>, vs: &ShaderBlob, ps: &ShaderBlob, desc: &RasterizerDescImpl<'_>) -> Result<Self> {
        let s = desc.state;
        if desc.wireframe {
            return Err(Error::Unsupported("wireframe rasterization on WebGL2".into()));
        }
        if s.conservative || s.depth_clamp || s.depth_bounds || s.views > 1 {
            return Err(Error::Unsupported("conservative rasterization, depth clamping, depth bounds and multiview on WebGL2".into()));
        }
        if desc.bindings.bindless > 0 {
            return Err(Error::Unsupported("bindless pipelines on WebGL2".into()));
        }
        if desc.bindings.uav.iter().any(Option::is_some) {
            return Err(Error::Unsupported("UAVs on WebGL2".into()));
        }
        if s.rtv_formats.len() as u32 > gpu.max.draw_buffers {
            return Err(Error::Unsupported(format!("{} colour targets on this WebGL2 device (at most {})", s.rtv_formats.len(), gpu.max.draw_buffers)));
        }
        for f in &s.rtv_formats {
            let g = gl_format(*f).filter(|g| g.renderable(&gpu.ext) && !g.is_depth()).ok_or_else(|| Error::Value(format!("{} cannot be a render target on WebGL2", format_name(*f))))?;
            if !s.blend.iter().all(|b| b.is_disabled()) && !g.blendable(&gpu.ext) {
                return Err(Error::Value(format!("{} render targets cannot blend on WebGL2", format_name(*f))));
            }
        }
        // ES 3.0 has one blend state and one write mask for every target.
        if s.blend.windows(2).any(|w| w[0] != w[1]) {
            return Err(Error::Unsupported("different blend states or write masks per target on WebGL2".into()));
        }
        let first = s.blend.first().copied().unwrap_or_default();
        let bias = &s.depth.bias;
        if bias.clamp != 0.0 {
            return Err(Error::Unsupported("depth bias clamping on WebGL2".into()));
        }
        let mode = match s.topology {
            Topology::TriangleList => Gl::TRIANGLES,
            Topology::TriangleStrip => Gl::TRIANGLE_STRIP,
            Topology::LineList => Gl::LINES,
            Topology::LineStrip => Gl::LINE_STRIP,
            Topology::PointList => Gl::POINTS,
        };
        for slot in &s.vertex {
            for a in &slot.attributes {
                if a.location >= gpu.max.vertex_attribs {
                    return Err(Error::Unsupported(format!("vertex attribute location {} on this WebGL2 device (at most {})", a.location, gpu.max.vertex_attribs)));
                }
            }
        }
        let w = first.write_mask.0;
        let fixed = Fixed {
            cull: match s.cull {
                CullMode::None => None,
                CullMode::Front => Some(Gl::FRONT),
                CullMode::Back => Some(Gl::BACK),
            },
            // The Y flip in the vertex shader turns windings over.
            front_face: if desc.ccw { Gl::CW } else { Gl::CCW },
            depth: s.dsv_format.map(|_| (compare_function(s.depth.compare), s.depth.write)),
            bias: (!bias.is_zero()).then_some((bias.slope, bias.constant as f32)),
            blend: blend(&first)?,
            write_mask: [w & 1 != 0, w & 2 != 0, w & 4 != 0, w & 8 != 0],
            alpha_to_coverage: s.alpha_to_coverage,
        };
        let state = State { mode, fixed, vertex: s.vertex.clone() };
        for r in desc.rtv.iter().chain(desc.dsv) {
            as_gl(r.as_ref())?.r.texture()?;
        }
        let (vstage, fstage) = match desc.laid_out {
            Some((v, p)) => (translate_laid_out(&gpu, v, naga::ShaderStage::Vertex)?, translate_laid_out(&gpu, p, naga::ShaderStage::Fragment)?),
            None => (translate(vs, &desc.bindings, naga::ShaderStage::Vertex)?, translate(ps, &desc.bindings, naga::ShaderStage::Fragment)?),
        };
        let program = Program::get(&gpu, [vstage, fstage], &desc.bindings)?;
        let r = &desc.bindings;
        let bindings = Bindings {
            resources: Mutex::new([r.cbv.to_vec(), r.srv.to_vec()]),
            samplers: r.samplers.to_vec(),
            current: Mutex::new(None),
            dynamic_cbv: r.dynamic_cbv.to_vec(),
        };
        Ok(Self { gpu, program, bindings, state, rtv: desc.rtv.to_vec(), dsv: desc.dsv.cloned() })
    }

    pub(super) fn mode(&self) -> u32 {
        self.state.mode
    }

    pub(super) fn vertex_slots(&self) -> &[VertexSlot] {
        &self.state.vertex
    }

    /// The baked targets at array layer `layer` (`None` for targets with fewer layers).
    pub(super) fn targets(&self, layer: u32) -> Result<(Vec<Option<ResRef>>, Option<ResRef>)> {
        let at = |r: &Arc<dyn ResourceImpl>| -> Result<Option<ResRef>> {
            let mut r = as_gl(r.as_ref())?.r.clone();
            let layers = r.slices.len() as u32;
            if layer >= layers.max(1) {
                return Ok(None);
            }
            r.slices = r.slices.start + layer..r.slices.start + layer + 1;
            Ok(Some(r))
        };
        let colors = self.rtv.iter().map(at).collect::<Result<_>>()?;
        let depth = self.dsv.as_ref().map(at).transpose()?.flatten();
        Ok((colors, depth))
    }

    /// The most layers of the baked targets.
    pub(super) fn layers(&self) -> u32 {
        self.rtv.iter().chain(self.dsv.as_ref()).filter_map(|r| as_gl(r.as_ref()).ok()).map(|r| r.r.slices.len() as u32).max().unwrap_or(0)
    }

    fn set_fixed(&self, gl: &Gl) {
        let s = &self.state.fixed;
        match s.cull {
            Some(face) => {
                gl.enable(Gl::CULL_FACE);
                gl.cull_face(face);
            }
            None => gl.disable(Gl::CULL_FACE),
        }
        gl.front_face(s.front_face);
        match s.depth {
            Some((func, write)) => {
                gl.enable(Gl::DEPTH_TEST);
                gl.depth_func(func);
                gl.depth_mask(write);
            }
            None => gl.disable(Gl::DEPTH_TEST),
        }
        match s.bias {
            Some((slope, constant)) => {
                gl.enable(Gl::POLYGON_OFFSET_FILL);
                gl.polygon_offset(slope, constant);
            }
            None => gl.disable(Gl::POLYGON_OFFSET_FILL),
        }
        match s.blend {
            Some([cs, cd, as_, ad, cop, aop]) => {
                gl.enable(Gl::BLEND);
                gl.blend_func_separate(cs, cd, as_, ad);
                gl.blend_equation_separate(cop, aop);
            }
            None => gl.disable(Gl::BLEND),
        }
        let [r, g, b, a] = s.write_mask;
        gl.color_mask(r, g, b, a);
        if s.alpha_to_coverage {
            gl.enable(Gl::SAMPLE_ALPHA_TO_COVERAGE);
        } else {
            gl.disable(Gl::SAMPLE_ALPHA_TO_COVERAGE);
        }
    }

    /// Set the program, the fixed-function state and the bindings for a draw whose instances
    /// start at `first_instance`.
    pub(super) fn apply(&self, bound: &mut Bound, version: &BindingVersion, offsets: &[u32], push: &[u8], first_instance: u32) -> Result<()> {
        let gpu = &*self.gpu;
        let gl = &gpu.gl;
        if bound.program != Some(self.program.serial) {
            gl.use_program(Some(&self.program.program));
            bound.program = Some(self.program.serial);
        }
        if let Some(location) = &self.program.first_instance {
            if self.program.first.replace(first_instance) != first_instance {
                gl.uniform1ui(Some(location), first_instance);
            }
        }
        if bound.fixed != Some(self.state.fixed) {
            self.set_fixed(gl);
            bound.fixed = Some(self.state.fixed);
        }

        for &i in &self.program.cbv {
            let r = version
                .cbv
                .get(i as usize)
                .and_then(|r| r.as_ref())
                .ok_or_else(|| Error::Value(format!("shader expects CBV {i} but it was not supplied")))?;
            let r = &as_gl(r.as_ref())?.r;
            let b = r.buffer()?;
            let (offset, size) = match self.bindings.dynamic_cbv.get(i as usize) {
                Some(&window) => (r.offset + offsets.get(i as usize).copied().unwrap_or(0) as u64, window as u64),
                None => (r.offset, r.size.min(gpu.max.uniform_block_size as u64)),
            };
            if changed(&mut bound.cbv, i as usize, (b.serial, offset, size)) {
                gl.bind_buffer_range_with_f64_and_f64(Gl::UNIFORM_BUFFER, i, Some(&b.buffer), offset as f64, size as f64);
            }
        }
        for t in &self.program.textures {
            let r = version
                .srv
                .get(t.srv as usize)
                .and_then(|r| r.as_ref())
                .ok_or_else(|| Error::Value(format!("shader expects SRV {} but it was not supplied", t.srv)))?;
            let r = &as_gl(r.as_ref())?.r;
            let tex = match &r.inner.object {
                Object::Texture(tex) => tex,
                Object::Buffer(_) => return Err(Error::Unsupported("buffer SRVs on WebGL2 (no storage or texel buffers)".into())),
            };
            let Some(texture) = &tex.texture else { return Err(Error::Unsupported("sampling multisampled textures on WebGL2".into())) };
            if tex.target != Gl::TEXTURE_3D && r.slices.len() as u32 != tex.desc.slices.max(1) {
                return Err(Error::Unsupported("SRVs of some slices of a texture array on WebGL2 (no texture views)".into()));
            }
            let sampler = match t.sampler {
                Some(i) => {
                    let s = version.samplers.get(i as usize).and_then(|s| s.as_ref()).ok_or_else(|| Error::Value(format!("shader expects sampler {i} but it was not supplied")))?;
                    Some(s.as_any().downcast_ref::<WebGl2Sampler>().ok_or_else(|| Error::Value("Expected a WebGL2 Sampler".into()))?)
                }
                None => None,
            };
            let levels = (r.mips.start, r.mips.end - 1);
            let rebind = changed(&mut bound.units, t.unit as usize, (tex.serial, sampler.map_or(0, |s| s.serial)));
            if rebind || tex.levels.get() != levels {
                gl.active_texture(Gl::TEXTURE0 + t.unit);
                gl.bind_texture(tex.target, Some(texture));
                gl.bind_sampler(t.unit, sampler.map(|s| &s.sampler));
                if tex.levels.replace(levels) != levels {
                    gl.tex_parameteri(tex.target, Gl::TEXTURE_BASE_LEVEL, levels.0 as i32);
                    gl.tex_parameteri(tex.target, Gl::TEXTURE_MAX_LEVEL, levels.1 as i32);
                }
            }
        }
        self.program.push(gl, push);
        Ok(())
    }
}

/// GL's description of a vertex attribute: components, type, normalized, integer.
pub(super) fn attribute(f: AttributeFormat) -> (i32, u32, bool, bool) {
    use AttributeFormat as F;
    match f {
        F::Float32 => (1, Gl::FLOAT, false, false),
        F::Float32x2 => (2, Gl::FLOAT, false, false),
        F::Float32x3 => (3, Gl::FLOAT, false, false),
        F::Float32x4 => (4, Gl::FLOAT, false, false),
        F::Float16x2 => (2, Gl::HALF_FLOAT, false, false),
        F::Float16x4 => (4, Gl::HALF_FLOAT, false, false),
        F::Snorm16x2 => (2, Gl::SHORT, true, false),
        F::Snorm16x4 => (4, Gl::SHORT, true, false),
        F::Unorm16x2 => (2, Gl::UNSIGNED_SHORT, true, false),
        F::Unorm16x4 => (4, Gl::UNSIGNED_SHORT, true, false),
        F::Snorm8x4 => (4, Gl::BYTE, true, false),
        F::Unorm8x4 => (4, Gl::UNSIGNED_BYTE, true, false),
        F::Uint8x4 => (4, Gl::UNSIGNED_BYTE, false, true),
        F::Uint32 => (1, Gl::UNSIGNED_INT, false, true),
        F::Uint32x2 => (2, Gl::UNSIGNED_INT, false, true),
        F::Uint32x3 => (3, Gl::UNSIGNED_INT, false, true),
        F::Uint32x4 => (4, Gl::UNSIGNED_INT, false, true),
        F::Sint32 => (1, Gl::INT, false, true),
        F::Sint32x2 => (2, Gl::INT, false, true),
        F::Sint32x3 => (3, Gl::INT, false, true),
        F::Sint32x4 => (4, Gl::INT, false, true),
    }
}

impl RasterizerImpl for WebGl2Rasterizer {
    fn snapshot(&self) -> RecordedBindings {
        self.bindings.snapshot()
    }
    fn bind(&self, class: BindingClass, index: u32, resource: &Arc<dyn ResourceImpl>) -> Result<()> {
        self.bindings.bind(class, index, resource)
    }
}

