//! Vulkan backend (ash). Port of the legacy `vulkan.cpp`, same binding model:
//! one descriptor set, CBVs at binding 0.., SRVs at 1024.., UAVs at 2048.., samplers at 3072..
//! GPU work is recorded in command lists (`command_list.rs`); only the swapchain and KMS
//! present paths keep submissions of their own.

mod clusters;
mod command_list;
mod compute;
mod cross;
mod format;
mod heap;
#[cfg(target_os = "linux")]
mod radv;
mod raytracing;
mod render_pass;
mod suballoc;
#[cfg(all(feature = "kms", target_os = "linux"))]
mod kms;
mod resource;
mod swapchain;
mod timeline;
mod video;
mod video_decode;

use std::collections::HashMap;
use std::ffi::{CStr, c_void};
use std::sync::{Arc, Mutex, OnceLock};

use ash::vk;

use super::{BackendKind, BackendOptions, ComputeDescImpl, ComputeImpl, DeviceImpl, HeapImpl, QueueIndex, ResourceImpl, SamplerImpl};
use crate::stamps::{MAIN, Stamp};
use crate::types::*;
use crate::lost::note;
use crate::{Error, Format, QueueLock, Result};

pub(crate) use resource::{VulkanHeap, VulkanResource};

pub(crate) struct Instance {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    debug: bool,
    /// Synchronization validation is on (debug instances with the validation layer and
    /// VK_EXT_validation_features, unless `COMPUSHADY_SYNC_VALIDATION=0`).
    pub sync_validation: bool,
    /// VK_KHR_surface and at least one platform surface extension are enabled.
    pub surfaces: bool,
    /// VK_EXT_debug_utils is enabled (whenever the loader offers it): objects get names.
    pub debug_utils: bool,
}

static DEBUG_MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());
static INSTANCE: OnceLock<std::result::Result<Arc<Instance>, String>> = OnceLock::new();

unsafe extern "system" fn debug_callback(
    _severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _types: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    _user: *mut c_void,
) -> vk::Bool32 {
    unsafe {
        if !data.is_null() && !(*data).p_message.is_null() {
            let mut msg = CStr::from_ptr((*data).p_message).to_string_lossy().into_owned();
            // Recent validation layers keep the message id (e.g. SYNC-HAZARD-WRITE-AFTER-READ)
            // out of the text.
            if !(*data).p_message_id_name.is_null() {
                let id = CStr::from_ptr((*data).p_message_id_name).to_string_lossy();
                if !msg.contains(&*id) {
                    msg = format!("[ {id} ] {msg}");
                }
            }
            // The names of the objects and the command buffer labels the layer passes (Q13).
            let names = |count: u32, objects: *const vk::DebugUtilsObjectNameInfoEXT<'_>| -> Vec<String> {
                if objects.is_null() {
                    return Vec::new();
                }
                std::slice::from_raw_parts(objects, count as usize).iter().filter(|o| !o.p_object_name.is_null()).map(|o| CStr::from_ptr(o.p_object_name).to_string_lossy().into_owned()).collect()
            };
            let objects: Vec<String> = names((*data).object_count, (*data).p_objects).into_iter().filter(|n| !msg.contains(n.as_str())).collect();
            if !objects.is_empty() {
                msg = format!("{msg} [objects: {}]", objects.join(", "));
            }
            if (*data).cmd_buf_label_count > 0 && !(*data).p_cmd_buf_labels.is_null() {
                let labels: Vec<String> = std::slice::from_raw_parts((*data).p_cmd_buf_labels, (*data).cmd_buf_label_count as usize).iter().filter(|l| !l.p_label_name.is_null()).map(|l| CStr::from_ptr(l.p_label_name).to_string_lossy().into_owned()).collect();
                // The layer lists the innermost label first.
                msg = format!("{msg} [groups: {}]", labels.into_iter().rev().collect::<Vec<_>>().join(" > "));
            }
            DEBUG_MESSAGES.lock().unwrap().push(msg);
        }
    }
    vk::FALSE
}

fn instance(options: BackendOptions) -> Result<Arc<Instance>> {
    INSTANCE
        .get_or_init(|| unsafe { create_instance(options.debug) }.map(Arc::new))
        .clone()
        .map_err(Error::Backend)
}

/// Load the Vulkan loader. On Apple platforms the default search path no longer includes
/// `/usr/local/lib` (or Homebrew), so the usual install locations and MoltenVK are tried too.
unsafe fn load_entry() -> std::result::Result<ash::Entry, String> {
    let first = match unsafe { ash::Entry::load() } {
        Ok(entry) => return Ok(entry),
        Err(e) => e.to_string(),
    };
    let mut candidates: Vec<std::path::PathBuf> = Vec::new();
    if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
        let sdk = std::path::PathBuf::from(sdk);
        candidates.push(sdk.join("lib").join("libvulkan.dylib"));
        candidates.push(sdk.join("lib").join("libvulkan.so.1"));
    }
    if cfg!(target_vendor = "apple") {
        for dir in ["/usr/local/lib", "/opt/homebrew/lib"] {
            candidates.push(std::path::Path::new(dir).join("libvulkan.dylib"));
            candidates.push(std::path::Path::new(dir).join("libvulkan.1.dylib"));
        }
        for dir in ["/usr/local/lib", "/opt/homebrew/lib"] {
            candidates.push(std::path::Path::new(dir).join("libMoltenVK.dylib"));
        }
    }
    for path in candidates.iter().filter(|p| p.is_file()) {
        if let Ok(entry) = unsafe { ash::Entry::load_from(path) } {
            return Ok(entry);
        }
    }
    Err(format!("unable to load the Vulkan loader: {first}"))
}

unsafe fn create_instance(debug: bool) -> std::result::Result<Instance, String> {
    unsafe {
        let entry = load_entry()?;
        let available_layers = entry.enumerate_instance_layer_properties().unwrap_or_default();
        let validation = c"VK_LAYER_KHRONOS_validation";
        let mut layers = Vec::new();
        let mut extensions = Vec::new();
        let mut sync_validation = false;
        let mut shader_accesses = false;
        if debug && available_layers.iter().any(|l| l.layer_name_as_c_str() == Ok(validation)) {
            layers.push(validation.as_ptr());
            // Synchronization validation (missing or insufficient barriers) is off in the layer by
            // default, and the layer's environment variables don't turn it on everywhere (SDK
            // 1.3.280 on Windows ignores VK_LAYER_ENABLES): ask for it in code, on top of the
            // layer's defaults. COMPUSHADY_SYNC_VALIDATION=0 leaves it off.
            let layer_ext = entry.enumerate_instance_extension_properties(Some(validation)).unwrap_or_default();
            let layer_has = |name: &CStr| layer_ext.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
            if std::env::var("COMPUSHADY_SYNC_VALIDATION").as_deref() != Ok("0") && layer_has(ash::ext::validation_features::NAME) {
                extensions.push(ash::ext::validation_features::NAME.as_ptr());
                sync_validation = true;
                // Recent layers (1.4.x) skip the accesses shaders make through descriptors unless
                // syncval_shader_accesses_heuristic is set, and compushady's barriers are mostly
                // about those. Older layers check them anyway and ignore the setting.
                if layer_has(ash::ext::layer_settings::NAME) {
                    extensions.push(ash::ext::layer_settings::NAME.as_ptr());
                    shader_accesses = true;
                }
            }
        }
        let available_ext = entry.enumerate_instance_extension_properties(None).unwrap_or_default();
        let has = |name: &CStr| available_ext.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
        // Object names work without validation too (capture tools read them).
        let debug_utils = has(ash::ext::debug_utils::NAME);
        if debug_utils {
            extensions.push(ash::ext::debug_utils::NAME.as_ptr());
        }
        let mut flags = vk::InstanceCreateFlags::empty();
        if has(ash::khr::portability_enumeration::NAME) {
            extensions.push(ash::khr::portability_enumeration::NAME.as_ptr());
            flags |= vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR;
        }
        for name in [ash::khr::get_physical_device_properties2::NAME, ash::ext::swapchain_colorspace::NAME] {
            if has(name) {
                extensions.push(name.as_ptr());
            }
        }
        // Every window system surface the loader offers (as the legacy backend did), so any
        // window can be used later without recreating the instance.
        let mut surfaces = false;
        if has(ash::khr::surface::NAME) {
            for name in [
                ash::khr::win32_surface::NAME,
                ash::khr::android_surface::NAME,
                ash::khr::xlib_surface::NAME,
                ash::khr::xcb_surface::NAME,
                ash::khr::wayland_surface::NAME,
                ash::ext::metal_surface::NAME,
            ] {
                if has(name) {
                    extensions.push(name.as_ptr());
                    surfaces = true;
                }
            }
            if surfaces {
                extensions.push(ash::khr::surface::NAME.as_ptr());
            }
        }
        let app = vk::ApplicationInfo::default()
            .application_name(c"compushady")
            .engine_name(c"compushady")
            .api_version(vk::API_VERSION_1_2);
        let enables = [vk::ValidationFeatureEnableEXT::SYNCHRONIZATION_VALIDATION];
        let mut features = vk::ValidationFeaturesEXT::default().enabled_validation_features(&enables);
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_layer_names(&layers)
            .enabled_extension_names(&extensions)
            .flags(flags);
        if sync_validation {
            info = info.push_next(&mut features);
        }
        let on: vk::Bool32 = vk::TRUE;
        let settings = [vk::LayerSettingEXT {
            p_layer_name: validation.as_ptr(),
            p_setting_name: c"syncval_shader_accesses_heuristic".as_ptr(),
            ty: vk::LayerSettingTypeEXT::BOOL32,
            value_count: 1,
            p_values: (&on as *const vk::Bool32).cast(),
            ..Default::default()
        }];
        let mut layer_settings = vk::LayerSettingsCreateInfoEXT::default().settings(&settings);
        if shader_accesses {
            info = info.push_next(&mut layer_settings);
        }
        // RADV reads its options in this call only: the variable is put back right after.
        #[cfg(target_os = "linux")]
        let radv = radv::shaders_in_vram();
        let instance = entry.create_instance(&info, None).map_err(|e| format!("unable to create vulkan instance: {e}"))?;
        #[cfg(target_os = "linux")]
        drop(radv);
        if debug && debug_utils {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING | vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(debug_callback));
            // Failure only means no messages are collected.
            let _ = loader.create_debug_utils_messenger(&info, None);
        }
        Ok(Instance { entry, instance, debug, sync_validation, surfaces, debug_utils })
    }
}

/// A device of another copy of the crate (spec 2026-12-08-native-adopt §3.1).
///
/// # Safety
/// `native` comes from `Device::export_native` of a live Vulkan device.
pub(crate) unsafe fn adopt(native: &crate::NativeDevice) -> Result<Arc<dyn DeviceImpl>> {
    use vk::Handle;
    unsafe {
        let lock = QueueLock::adopted(native.queue_lock)?;
        if native.handles[..4].contains(&0) || native.handles[4] == u64::MAX {
            return Err(Error::Value("the native Vulkan device has null handles or no main queue".into()));
        }
        // The exporter's loader entry point: both copies call the same driver.
        let gipa: vk::PFN_vkGetInstanceProcAddr = std::mem::transmute(native.handles[3] as usize);
        let entry = ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: gipa });
        let instance = ash::Instance::load(entry.static_fn(), vk::Instance::from_raw(native.handles[0]));
        let physical = vk::PhysicalDevice::from_raw(native.handles[1]);
        // What the exporter created the device with, never re-derived here (D6).
        let mut chosen = Chosen::from_bits(native.features);
        chosen.video_family = QueuePlan::decode(native.handles[7]).map(|(f, last)| (f, last.saturating_add(1))).filter(|_| chosen.video);
        chosen.video = chosen.video_family.is_some();
        let instance = Arc::new(Instance::foreign(entry, instance, &chosen));
        let device = ash::Device::load(instance.instance.fp_v1_0(), vk::Device::from_raw(native.handles[2]));
        let plan = QueuePlan::from_native(&native.handles[4..7]);
        let mut d = VulkanDevice::with_plan(instance, physical, false, chosen.video, plan);
        d.adopted = true;
        let logical = {
            let _driver = crate::backend::driver_lock();
            d.finish_logical(device, chosen, false, lock)
        }
        .map_err(Error::Backend)?;
        let _ = d.logical.set(Ok(Arc::new(logical)));
        Ok(Arc::new(d))
    }
}

impl Instance {
    /// The instance of a device adopted from another copy of the crate. Never destroyed here
    /// (`Instance` has no `Drop`): the exporter owns it. Validation messages go to the
    /// exporter's messenger, so this one reports none.
    fn foreign(entry: ash::Entry, instance: ash::Instance, chosen: &Chosen) -> Self {
        Instance { entry, instance, debug: false, sync_validation: false, surfaces: chosen.surfaces, debug_utils: chosen.debug_utils }
    }
}

pub fn discover(options: BackendOptions) -> Result<Vec<Arc<dyn DeviceImpl>>> {
    let instance = instance(options)?;
    let mut physical = unsafe { instance.instance.enumerate_physical_devices() }
        .map_err(|e| Error::Backend(format!("unable to enumerate vulkan devices: {e}")))?;
    // One adapter only, picked before anything else is asked of the others.
    match options.adapter {
        None => {}
        Some(super::AdapterSelector::Index(i)) => physical = physical.get(i as usize).copied().into_iter().collect(),
        Some(super::AdapterSelector::Luid(l)) => physical.retain(|&pd| {
            let api = unsafe { instance.instance.get_physical_device_properties(pd) }.api_version;
            let luid = unsafe { device_luid(&instance.instance, pd, api) };
            luid == Some(l)
        }),
    }
    Ok(physical
        .into_iter()
        .map(|pd| Arc::new(VulkanDevice::new(instance.clone(), pd, options.breadcrumbs, options.video, options.pipeline_cache)) as Arc<dyn DeviceImpl>)
        .collect())
}

/// A queue's submissions in flight. Values are its timeline's: they never need a cross-queue
/// check (spec 2026-12-02-async-queues §4.4).
#[derive(Default)]
struct Inflight {
    value: u64,
    /// Timeline value of the last asynchronous sparse binding: sparse bindings are not ordered
    /// with queue submissions, so the next submission waits for it (main queue only: sparse
    /// bindings run there).
    sparse_wait: Option<u64>,
    pending: Vec<(u64, vk::CommandBuffer)>,
    free: Vec<vk::CommandBuffer>,
    /// Command list pools in flight (with the timeline value that frees them) and free ones.
    lists_pending: Vec<(u64, ListPool)>,
    lists_free: Vec<ListPool>,
    /// Buffers a dropped fence still needed: destroyed once their timeline value is reached.
    graveyard: Vec<(u64, raytracing::RawHandles)>,
    /// Command pools of dropped recorded lists: destroyed once their last submission's
    /// timeline value is reached (the graveyard holds buffers only).
    pools_dead: Vec<(u64, vk::CommandPool)>,
    /// Shared-fence waits not known to be satisfied: (timeline value of the waiting batch, the
    /// fence's semaphore, the value it waits for). Work from that batch on may wait for a CPU
    /// signal that comes only after a destructor returns: `wait_idle_all` stops before it.
    external: Vec<(u64, vk::Semaphore, u64)>,
    /// Semaphores of waits across devices, destroyed once their batch is done.
    retired: Vec<cross::Retired>,
}

/// The command pool of one command list, with its command buffer and the one of the barriers
/// prepended at submit. Each list has a pool of its own: recording into a command buffer needs
/// its pool externally synchronized, and lists are recorded on several threads at once.
pub(crate) struct ListPool {
    pool: vk::CommandPool,
    pub cmd: vk::CommandBuffer,
    prefix: vk::CommandBuffer,
}

/// One physical queue (spec 2026-12-02-async-queues §4.1) with its fence, timeline and what is
/// tied to its timeline: the submissions in flight and the scratch chunk pool.
pub(crate) struct Queue {
    pub queue: vk::Queue,
    pub family: u32,
    /// The pipeline stages the family supports (spec 2026-12-02-async-queues §6.2: from its
    /// queue flags, Vulkan has no query), which barriers on this queue are masked to.
    pub stages: vk::PipelineStageFlags,
    /// Lists on the queue write timestamps: the device has them, and the family is not
    /// transfer-only and has `timestampValidBits` (spec 2026-12-02-async-queues §5, §6.2).
    pub timestamps: bool,
    /// The family's command pool of synchronous paths and recorded-list prefixes.
    pool: vk::CommandPool,
    /// The command buffer of synchronous paths (from `pool`); its mutex also guards `pool` and
    /// the queue (external synchronization), so every submission to the queue takes it. Lock
    /// order (spec §4.9): the core's device state, then a queue's mutex, then `inflight`.
    pub cmd: Mutex<vk::CommandBuffer>,
    /// The fence of synchronous submissions (devices without timeline semaphores).
    pub fence: vk::Fence,
    /// Timeline semaphore of asynchronous submissions (`None`: device without timeline
    /// semaphores, everything is synchronous).
    timeline: Option<vk::Semaphore>,
    /// Asynchronous submissions: last signaled value, command buffers in flight and free ones.
    inflight: Mutex<Inflight>,
    /// Free acceleration structure scratch chunks, with the timeline value of their last list.
    scratch_pool: Mutex<crate::scratch::Pool<raytracing::ScratchChunk, u64>>,
    /// The relay thread of other devices' waits for this queue's fences (`cross.rs`).
    relay: Mutex<Option<cross::Relay>>,
    /// A command buffer holding one full barrier, from `pool`, submitted any number of times
    /// (`cross.rs`).
    barrier: OnceLock<vk::CommandBuffer>,
}

thread_local! {
    /// The queue (its address) whose mutex this thread holds across a recorded body and its
    /// settle tail (`VulkanDevice::hold_queue`): `Queue::lock_cmd` leaves it to that hold.
    static HELD_QUEUE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl Queue {
    /// The queue's mutex (external synchronization), unless this thread already holds it for
    /// `VulkanDevice::hold_queue`.
    fn lock_cmd(&self) -> Option<std::sync::MutexGuard<'_, vk::CommandBuffer>> {
        let held = HELD_QUEUE.get();
        if held == self as *const Queue as usize {
            return None;
        }
        // Under a hold only its own queue is submitted to (`hold_queue`): another queue's mutex
        // taken under the queue lock would invert their order (review I-1).
        debug_assert!(held == 0, "a queue's mutex taken while another queue is held across a recorded body and its tail");
        Some(self.cmd.lock().unwrap())
    }

    /// The timeline's value (`u64::MAX` without timeline semaphores: everything is synchronous;
    /// 0 when the query fails, a lost device).
    fn completed(&self, device: &ash::Device) -> u64 {
        match self.timeline {
            Some(t) => unsafe { device.get_semaphore_counter_value(t) }.unwrap_or(0),
            None => u64::MAX,
        }
    }
}

/// One queue family as the queue selection sees it (spec 2026-12-02-async-queues §6.2).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FamilyInfo {
    pub flags: vk::QueueFlags,
    pub count: u32,
    /// `minImageTransferGranularity`.
    pub granularity: (u32, u32, u32),
}

impl FamilyInfo {
    fn of(p: &vk::QueueFamilyProperties) -> Self {
        let g = p.min_image_transfer_granularity;
        Self { flags: p.queue_flags, count: p.queue_count, granularity: (g.width, g.height, g.depth) }
    }

    /// TRANSFER without GRAPHICS, COMPUTE or a video or optical-flow capability (NVIDIA's video
    /// and optical-flow families also carry TRANSFER).
    fn transfer_only(&self) -> bool {
        use vk::QueueFlags as F;
        self.flags.contains(F::TRANSFER) && !self.flags.intersects(F::GRAPHICS | F::COMPUTE | F::VIDEO_DECODE_KHR | F::VIDEO_ENCODE_KHR | F::OPTICAL_FLOW_NV)
    }

    /// The pipeline stages a queue of the family supports, from its flags (spec §6.2): every
    /// family has TOP_OF_PIPE, BOTTOM_OF_PIPE, HOST, ALL_COMMANDS and TRANSFER; COMPUTE adds
    /// DRAW_INDIRECT, COMPUTE_SHADER, the acceleration structure builds and ray tracing shaders;
    /// GRAPHICS adds the graphics stages.
    fn stages(&self) -> vk::PipelineStageFlags {
        use vk::PipelineStageFlags as S;
        let mut s = S::TOP_OF_PIPE | S::BOTTOM_OF_PIPE | S::HOST | S::ALL_COMMANDS | S::TRANSFER;
        if self.flags.contains(vk::QueueFlags::COMPUTE) {
            s |= S::DRAW_INDIRECT | S::COMPUTE_SHADER | S::ACCELERATION_STRUCTURE_BUILD_KHR | S::RAY_TRACING_SHADER_KHR;
        }
        if self.flags.contains(vk::QueueFlags::GRAPHICS) {
            s |= S::DRAW_INDIRECT
                | S::VERTEX_INPUT
                | S::VERTEX_SHADER
                | S::TESSELLATION_CONTROL_SHADER
                | S::TESSELLATION_EVALUATION_SHADER
                | S::GEOMETRY_SHADER
                | S::FRAGMENT_SHADER
                | S::EARLY_FRAGMENT_TESTS
                | S::LATE_FRAGMENT_TESTS
                | S::COLOR_ATTACHMENT_OUTPUT
                | S::ALL_GRAPHICS
                | S::TASK_SHADER_EXT
                | S::MESH_SHADER_EXT;
        }
        s
    }
}

/// The device's physical queues (spec 2026-12-02-async-queues §4.1, §6.2): (family, index in
/// the family) of each, main first, and the physical queue of each extra kind (`MAIN`: it
/// aliases the main queue).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct QueuePlan {
    pub queues: Vec<(u32, u32)>,
    pub compute: QueueIndex,
    pub copy: QueueIndex,
}

impl QueuePlan {
    /// The main queue alone (no timeline semaphores, or no family yet).
    fn main_only(main: u32) -> Self {
        Self { queues: vec![(main, 0)], compute: MAIN, copy: MAIN }
    }

    /// A queue as `NativeDevice::handles` carries it (D5): `family | index << 32`, `u64::MAX`
    /// for none of its own.
    fn encode(q: Option<(u32, u32)>) -> u64 {
        q.map_or(u64::MAX, |(f, i)| f as u64 | (i as u64) << 32)
    }

    fn decode(v: u64) -> Option<(u32, u32)> {
        (v != u64::MAX).then_some((v as u32, (v >> 32) as u32))
    }

    /// The exported main, compute and copy queues (`encode`).
    fn to_native(&self) -> [u64; 3] {
        let own = |i: QueueIndex| (i != MAIN).then(|| self.queues[i]);
        [Self::encode(Some(self.queues[MAIN])), Self::encode(own(self.compute)), Self::encode(own(self.copy))]
    }

    /// The plan of an exporter, from its `to_native`: a kind without a queue of its own
    /// aliases main, and a copy queue that is the compute one stays it.
    fn from_native(h: &[u64]) -> Self {
        let mut plan = Self::main_only(Self::decode(h[0]).map_or(0, |(f, _)| f));
        plan.queues[MAIN] = Self::decode(h[0]).unwrap_or((0, 0));
        for (kind, v) in [(0, h[1]), (1, h[2])] {
            let Some(q) = Self::decode(v) else { continue };
            let index = match plan.queues.iter().position(|x| *x == q) {
                Some(i) => i,
                None => {
                    plan.queues.push(q);
                    plan.queues.len() - 1
                }
            };
            if kind == 0 {
                plan.compute = index;
            } else {
                plan.copy = index;
            }
        }
        plan
    }

    /// The distinct families in use, in physical queue order.
    pub fn families(&self) -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for (f, _) in &self.queues {
            if !out.contains(f) {
                out.push(*f);
            }
        }
        out
    }
}

/// The main family: the first with GRAPHICS and COMPUTE, else the first with COMPUTE.
fn main_family(families: &[vk::QueueFamilyProperties]) -> Option<u32> {
    families
        .iter()
        .position(|f| f.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
        .or_else(|| families.iter().position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE)))
        .map(|f| f as u32)
}

/// Spec 2026-12-02-async-queues §6.2 (with Task 1's amendment A6). The main queue is queue 0 of
/// `main`. Compute takes a compute-only family, else a second queue of the main family, else a
/// queue of another family with COMPUTE (MoltenVK's other graphics families), else aliases
/// main. Copy takes a transfer-only family with a (1,1,1) `minImageTransferGranularity`, else
/// another queue of the compute family, else another queue of the main family, else a queue of
/// a family with GRAPHICS or COMPUTE not yet in use, else the compute queue itself, else
/// aliases main. Without timeline semaphores both alias.
pub(crate) fn plan_queues(families: &[FamilyInfo], main: u32, timeline: bool) -> QueuePlan {
    use vk::QueueFlags as F;
    let mut plan = QueuePlan::main_only(main);
    if !timeline {
        return plan;
    }
    let all = || (0..families.len() as u32).filter(|&f| families[f as usize].count > 0);
    let info = |f: u32| &families[f as usize];
    // The next free queue of family `f`.
    let next = |plan: &QueuePlan, f: u32| {
        let used = plan.queues.iter().filter(|q| q.0 == f).count() as u32;
        (used < info(f).count).then_some((f, used))
    };
    let compute = all()
        .find(|&f| info(f).flags.contains(F::COMPUTE) && !info(f).flags.contains(F::GRAPHICS))
        .map(|f| (f, 0))
        .or_else(|| next(&plan, main))
        .or_else(|| all().find(|&f| f != main && info(f).flags.contains(F::COMPUTE)).map(|f| (f, 0)));
    if let Some(q) = compute {
        plan.queues.push(q);
        plan.compute = plan.queues.len() - 1;
    }
    let in_use = |plan: &QueuePlan, f: u32| plan.queues.iter().any(|q| q.0 == f);
    let copy = all()
        .find(|&f| info(f).transfer_only() && info(f).granularity == (1, 1, 1))
        .map(|f| (f, 0))
        .or_else(|| compute.and_then(|(f, _)| next(&plan, f)))
        .or_else(|| next(&plan, main))
        .or_else(|| all().find(|&f| info(f).flags.intersects(F::GRAPHICS | F::COMPUTE) && !in_use(&plan, f)).map(|f| (f, 0)));
    match copy {
        Some(q) => {
            plan.queues.push(q);
            plan.copy = plan.queues.len() - 1;
        }
        // The compute queue itself (MAIN when compute aliases too).
        None => plan.copy = plan.compute,
    }
    plan
}

/// Timeline semaphores (Vulkan 1.2 core, the feature on).
unsafe fn timeline_supported(i: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    unsafe {
        let api = i.get_physical_device_properties(physical).api_version;
        (vk::api_version_major(api) > 1 || vk::api_version_minor(api) >= 2) && {
            let mut t = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut t);
            i.get_physical_device_features2(physical, &mut f2);
            t.timeline_semaphore != 0
        }
    }
}

/// An extra queue as the core sees it (spec 2026-12-02-async-queues §4.1).
struct VulkanQueue {
    index: QueueIndex,
}

impl super::QueueImpl for VulkanQueue {
    fn index(&self) -> QueueIndex {
        self.index
    }
}

/// Buffers and images (their create-info builders) shared by the queue families in
/// `concurrent`: `CONCURRENT` across them with more than one family in use, else `EXCLUSIVE`
/// (spec 2026-12-02-async-queues §6.2: no ownership transfers).
pub(crate) trait Sharing<'a>: Sized {
    fn with_sharing(self, mode: vk::SharingMode, families: &'a [u32]) -> Self;
}

impl<'a> Sharing<'a> for vk::BufferCreateInfo<'a> {
    fn with_sharing(self, mode: vk::SharingMode, families: &'a [u32]) -> Self {
        self.sharing_mode(mode).queue_family_indices(families)
    }
}

impl<'a> Sharing<'a> for vk::ImageCreateInfo<'a> {
    fn with_sharing(self, mode: vk::SharingMode, families: &'a [u32]) -> Self {
        self.sharing_mode(mode).queue_family_indices(families)
    }
}

pub(crate) fn sharing<'a, T: Sharing<'a>>(info: T, concurrent: &'a [u32]) -> T {
    if concurrent.len() > 1 { info.with_sharing(vk::SharingMode::CONCURRENT, concurrent) } else { info.with_sharing(vk::SharingMode::EXCLUSIVE, &[]) }
}

/// Lazily created logical device (as in the legacy backend: enumerating does not open devices).
pub(crate) struct Logical {
    pub device: ash::Device,
    pub instance: Arc<Instance>,
    pub physical: vk::PhysicalDevice,
    /// The physical queues, by index (spec 2026-12-02-async-queues §4.1): main, then the
    /// compute and copy queues that exist (`VulkanDevice::plan`).
    queues: Vec<Queue>,
    /// With more than one family in use: the families, which buffers and images are shared
    /// across (`CONCURRENT`, spec §6.2). Empty with one family.
    concurrent: Vec<u32>,
    /// Copy lists can write and resolve timestamps (spec §3.3, §6.2): the copy queue has its own
    /// physical queue on a family with GRAPHICS or COMPUTE and timestamp bits.
    pub copy_timestamps: bool,
    pub queue_sparse: bool,
    pub mem_props: vk::PhysicalDeviceMemoryProperties,
    pub features: vk::PhysicalDeviceFeatures,
    /// ASTC HDR textures (VK_EXT_texture_compression_astc_hdr, enabled when the device has it).
    pub astc_hdr: bool,
    /// The sampler Y′CbCr conversion feature (Vulkan 1.1), which NV12 images need.
    pub ycbcr: bool,
    /// The views of a multiview pass (`maxMultiviewViewCount`; 0 without the feature).
    pub max_views: u32,
    /// Image views may change the component count or bit sizes of their image's format (false
    /// on portability devices without imageViewFormatReinterpretation).
    pub view_reinterpretation: bool,
    #[allow(dead_code)] // read by the sampler task
    pub max_anisotropy: f32,
    /// `maxStorageBufferRange`, `maxUniformBufferRange`, `maxTexelBufferElements`: storage and
    /// uniform descriptors show at most these bytes, and typed buffers past the texel count get
    /// no buffer view (the core refuses their SRVs and UAVs).
    pub max_storage_buffer_range: u64,
    pub max_uniform_buffer_range: u64,
    pub max_texel_buffer_elements: u64,
    pub bindless: bool,
    /// The types a mutable descriptor (bindless SRV/UAV slot, `ResourceDescriptorHeap` entry)
    /// can hold: the six buffer and image types, plus ACCELERATION_STRUCTURE_KHR where the
    /// device takes it there (`mutable_types`). Layouts and pools use this one list.
    pub mutable_types: Vec<vk::DescriptorType>,
    /// `maxDescriptorSetUniformBuffersDynamic`: most dynamic constant buffers of a pipeline.
    pub max_dynamic_uniform_buffers: u32,
    pub swapchain: bool,
    /// Display buffers can be imported as DMA-BUFs (KMS presentation).
    #[allow(dead_code)]
    pub dmabuf_import: bool,
    /// `shared` resources: VK_KHR_external_memory with the platform's handle extension.
    pub external_memory: bool,
    /// Shared fences: timeline semaphores with VK_KHR_external_semaphore_win32 or _fd.
    pub external_semaphore: bool,
    /// What binary semaphores do as SYNC_FD (`cross.rs`).
    #[cfg(unix)]
    pub sync_fd: vk::ExternalSemaphoreFeatureFlags,
    /// `export_native` was called: another copy may submit to the queues.
    pub exported: std::sync::atomic::AtomicBool,
    /// The relay jobs that use this device, when adopted (`cross.rs`).
    jobs: Arc<cross::Jobs>,
    /// minImportedHostPointerAlignment; 0 without VK_EXT_external_memory_host.
    pub host_import_alignment: u64,
    /// Inline ray tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query): buffers get
    /// device addresses and the acceleration structure entry points are loaded.
    pub raytracing: bool,
    pub accel: Option<ash::khr::acceleration_structure::Device>,
    /// Ray tracing pipelines (VK_KHR_ray_tracing_pipeline), with the shader group handle
    /// (size, alignment, table base alignment).
    pub rt_pipeline: Option<ash::khr::ray_tracing_pipeline::Device>,
    pub rt_handle: (u32, u32, u32),
    /// Opacity micromaps (VK_EXT_opacity_micromap), with the deepest subdivision levels of the
    /// two-state and four-state formats (off with `COMPUSHADY_VULKAN_NO_MICROMAP=1`).
    pub micromap: Option<(ash::ext::opacity_micromap::Device, u32, u32)>,
    /// Cluster acceleration structures (VK_NV_cluster_acceleration_structure).
    pub clusters: Option<clusters::ClusterApi>,
    /// Indirect draws with a GPU draw count (VK_KHR_draw_indirect_count).
    pub draw_indirect_count: Option<ash::khr::draw_indirect_count::Device>,
    pub scratch_alignment: u64,
    /// Mesh and task shaders (VK_EXT_mesh_shader) and their limits.
    pub mesh: Option<(ash::ext::mesh_shader::Device, crate::MeshShaderLimits)>,
    /// Variable rate shading (VK_KHR_fragment_shading_rate with pipelineFragmentShadingRate):
    /// every graphics pipeline takes its rate as dynamic state. Images
    /// (attachmentFragmentShadingRate) only with dynamic rendering.
    pub shading_rate: Option<(ash::khr::fragment_shading_rate::Device, crate::ShadingRateLimits)>,
    /// Fragment density maps (VK_EXT_fragment_density_map): the attachment of a render pass,
    /// with or without dynamic rendering.
    pub density_map: Option<crate::DensityMapLimits>,
    /// VK_KHR_present_wait (with VK_KHR_present_id): swapchains with a frame latency.
    pub present_wait: Option<ash::khr::present_wait::Device>,
    /// VK_EXT_conservative_rasterization.
    pub conservative_raster: bool,
    /// Render passes without render pass objects (VK_KHR_dynamic_rendering; off with
    /// `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1`, and where `render_pass_objects_are_faster`).
    pub dynamic_rendering: Option<ash::khr::dynamic_rendering::Device>,
    /// 16-bit shader types (`enable_16bit_types`): shaderInt16, shaderFloat16,
    /// storageBuffer16BitAccess and uniformAndStorageBuffer16BitAccess, all enabled.
    pub shader_16bit: bool,
    /// storagePushConstant16 and storageInputOutput16, enabled where the device has them (with
    /// `shader_16bit`): SPIR-V declaring StoragePushConstant16 or StorageInputOutput16 is refused
    /// without them (`shaders::check_spirv_16bit_features`).
    pub push_constant16: bool,
    pub input_output16: bool,
    /// vulkanMemoryModel and vulkanMemoryModelDeviceScope, both enabled: SPIR-V declaring
    /// VulkanMemoryModel is refused without them (`shaders::check_spirv_memory_model`). True on
    /// adopted devices too: what their creator enabled is not known.
    pub memory_model: bool,
    /// Timestamps on the queue (timestampComputeAndGraphics and timestampValidBits > 0, not on
    /// portability implementations).
    pub timestamps: bool,
    /// A portability implementation (VK_KHR_portability_subset, as MoltenVK).
    pub portability: bool,
    /// 64-bit atomics on storage buffers (shaderInt64 and shaderBufferInt64Atomics, enabled), and
    /// on group-shared memory too (shaderSharedInt64Atomics). Never on portability devices.
    pub int64_atomics: bool,
    pub int64_atomics_shared: bool,
    /// The video encode queue (H.264), with `BackendOptions::video`, where the device has one
    /// in a family of its own.
    pub(crate) video: Option<video::VideoQueue>,
    /// The video decode queue (H.264), with `BackendOptions::video`; not on adopted devices.
    pub(crate) video_decode: Option<video_decode::DecodeQueue>,
    /// The device's name (VkPhysicalDeviceProperties::deviceName), for error messages.
    pub name: String,
    /// An NVIDIA device: shaders get `compute::patch_object_ray_direction`, and
    /// any hit shaders `shaders::payload::without_unchanged_stores`.
    pub nvidia: bool,
    /// What shaders' SPV_EXT_shader_invocation_reorder becomes (`shaders::reorder::patch`).
    pub(crate) reorder: crate::shaders::reorder::Reorder,
    /// The device really reorders (its reordering hint is not NONE).
    pub(crate) reorders: bool,
    /// `dx::HitObject` uses the device's hit objects (`reorder` is not None; off with
    /// `COMPUSHADY_NO_HIT_OBJECTS=1`, tests).
    pub(crate) hit_objects: bool,
    /// Without dynamic rendering: render passes (they live as long as the device) and
    /// framebuffers (until one of their views is destroyed, see `forget_view`).
    pub(crate) render_passes: Mutex<HashMap<render_pass::RenderPassKey, vk::RenderPass>>,
    pub(crate) framebuffers: Mutex<HashMap<render_pass::FramebufferKey, vk::Framebuffer>>,
    /// Object names (VK_EXT_debug_utils, when the instance has it).
    pub debug_utils: Option<ash::ext::debug_utils::Device>,
    /// Breadcrumbs (`BackendOptions::breadcrumbs`, where the driver has an extension for them).
    pub markers: Option<Markers>,
    /// VK_EXT_device_fault (with breadcrumbs, where the driver has it).
    pub fault: Option<ash::ext::device_fault::Device>,
    /// Held by every `name` call: vkSetDebugUtilsObjectNameEXT needs the named handle
    /// externally synchronized, and labels may be set from several threads (review M-8).
    name_lock: Mutex<()>,
    /// The instance has the validation layer (`BackendOptions::debug`).
    validation: bool,
    /// A command list was labelled: recycled lists get their names cleared (programs that
    /// never label pay nothing).
    pub(crate) names_used: std::sync::atomic::AtomicBool,
    /// This copy created the device and destroys it; false on a device adopted from another
    /// copy of the crate (spec 2026-12-08-native-adopt), which owns it.
    pub owned: bool,
    /// `BackendOptions::pipeline_cache`: what every pipeline is created with (null without the
    /// option), and the file it is saved to with what it started from.
    pub pipeline_cache: vk::PipelineCache,
    /// `write_tlas_transforms`' pass, made by the first (`Logical::transforms_pass`).
    transforms_pass: Mutex<Option<(vk::PipelineLayout, vk::Pipeline)>>,
    /// Its file, and what that holds: as loaded, then as last written.
    pipeline_cache_file: Option<(std::path::PathBuf, Mutex<CacheContents>)>,
    /// Held around every queue call (spec §4.1, D2, D3): this device's own, or the exporter's.
    /// Taken through `queue_lock_for`, which holds only the called queue's mutex of our own lock.
    pub queue_lock: QueueLock,
    /// What the device was created with (exported as `NativeDevice::features`).
    pub chosen: Chosen,
    /// `VkDeviceMemory` objects this copy allocated and has not freed (`allocate_memory`).
    allocations: std::sync::atomic::AtomicU32,
    /// `maxMemoryAllocationCount`, lowered by `COMPUSHADY_VULKAN_MAX_ALLOCATIONS` (tests):
    /// allocations past it fail here, with a message, instead of in the driver.
    pub max_allocations: u32,
    /// The memory blocks of acceleration structure, micromap, scratch, TLAS instance and
    /// shader binding table buffers (`raytracing::RawBuffer`).
    pub(crate) buffer_blocks: Mutex<suballoc::Suballocator<BlockMemory>>,
    /// The blocks of the BLASes to be compacted (`AccelFlags::compact`), before they are.
    pub(crate) compact_blocks: Mutex<suballoc::Suballocator<BlockMemory>>,
}

/// A block of `Logical::buffer_blocks`: its memory and, for host-visible types, its mapping.
#[derive(Clone, Copy)]
pub(crate) struct BlockMemory {
    pub memory: vk::DeviceMemory,
    /// Address of the block's first byte; 0 when not host-visible.
    pub mapped: usize,
}

/// Marker slots of VK_AMD_buffer_marker: one per command list, round robin.
pub(crate) const MARKER_SLOTS: u32 = 256;

/// Why a list whose fence signaled did not reach its end marker.
/// VK_EXT_ray_tracing_invocation_reorder, newer than ash 0.38 (its structs are the NV ones
/// under these sTypes).
const REORDER_EXT_NAME: &CStr = c"VK_EXT_ray_tracing_invocation_reorder";
const REORDER_EXT_FEATURES: i32 = 1_000_581_000;
const REORDER_EXT_PROPERTIES: i32 = 1_000_581_001;

const RESET_REASON: &str = "VK_ERROR_DEVICE_LOST (not reported by the driver: the GPU queue was reset before the list reached its end marker)";

/// The breadcrumbs a logical device records (spec §6.2).
pub(crate) enum Markers {
    /// VK_AMD_buffer_marker: each list writes 0 into its slot when it starts, then the number
    /// of each group event once the work before it is done. The buffer is host-coherent and
    /// stays mapped, so it can be read on a live device as well as after a loss. A second word
    /// per slot (from `MARKER_SLOTS` on) gets the list's end value when the list ends: a list
    /// whose fence signaled without it was cut short by a reset that the driver does not report
    /// (amdgpu's per-queue reset under RADV).
    Amd {
        loader: ash::amd::buffer_marker::Device,
        buffer: vk::Buffer,
        memory: vk::DeviceMemory,
        map: MarkerMap,
        /// The next list's ticket (its slot is the ticket modulo `MARKER_SLOTS`).
        next: std::sync::atomic::AtomicU32,
        /// The ticket of the list last submitted into each slot: lists take their ticket when
        /// created, so a list held across `MARKER_SLOTS` creations runs after a newer list of
        /// its slot (review of Task 8, Important 1).
        owner: Box<[std::sync::atomic::AtomicU32]>,
        /// Beside each slot's owner: the core's id of its list (`set_list_id`), and its submit
        /// number (from 1; 0 when the submission failed), so a loss names the list that hung
        /// (final review, I-1).
        list: Box<[std::sync::atomic::AtomicU64]>,
        submitted: Box<[std::sync::atomic::AtomicU64]>,
        /// Beside each slot's owner: the number of its latest submission, which alone may check
        /// the end word (a recorded list submits into its slot many times), and that
        /// submission's timeline value (recorded lists only; 0 otherwise).
        latest: Box<[std::sync::atomic::AtomicU64]>,
        values: Box<[std::sync::atomic::AtomicU64]>,
        /// Beside each slot's owner: the physical queue of its latest submission (spec
        /// 2026-12-02-async-queues §7: each queue's earliest unfinished list is a candidate).
        queues: Box<[std::sync::atomic::AtomicUsize]>,
        /// The last submit number given.
        submits: std::sync::atomic::AtomicU64,
    },
    /// VK_NV_device_diagnostic_checkpoints: each group event sets its number as a checkpoint,
    /// read back only after a loss.
    Nv { loader: ash::nv::device_diagnostic_checkpoints::Device },
}

/// The mapping of the AMD marker buffer (`2 * MARKER_SLOTS` words). It lives as long as the
/// `Logical` and is only read (with volatile reads: the GPU writes it).
pub(crate) struct MarkerMap(*mut u32);
unsafe impl Send for MarkerMap {}
unsafe impl Sync for MarkerMap {}

impl Markers {
    /// The AMD marker buffer, zeroed and mapped; `None` when it cannot be made.
    /// Written by every queue: shared across the families in `concurrent` (spec
    /// 2026-12-02-async-queues §6.2).
    unsafe fn amd(i: &ash::Instance, device: &ash::Device, mem_props: &vk::PhysicalDeviceMemoryProperties, concurrent: &[u32]) -> Option<Self> {
        unsafe {
            let size = 8 * MARKER_SLOTS as u64;
            let info = sharing(vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::TRANSFER_DST), concurrent);
            let buffer = device.create_buffer(&info, None).ok()?;
            let req = device.get_buffer_memory_requirements(buffer);
            // Coherent explicitly: a cached, non-coherent type would need an invalidate before
            // each read (review M-9). System memory first: VRAM (a resizable BAR) is uncached for
            // the CPU and need not survive an adapter reset.
            let wanted = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let types = &mem_props.memory_types[..mem_props.memory_type_count as usize];
            let fits = |i: usize, t: &vk::MemoryType| req.memory_type_bits & (1 << i) != 0 && t.property_flags.contains(wanted);
            let memory = types
                .iter()
                .enumerate()
                .position(|(i, t)| fits(i, t) && !t.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
                .or_else(|| types.iter().enumerate().position(|(i, t)| fits(i, t)))
                .and_then(|t| device.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(t as u32), None).ok());
            let Some(memory) = memory else {
                device.destroy_buffer(buffer, None);
                return None;
            };
            let map = device.bind_buffer_memory(buffer, memory, 0).and_then(|_| device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()));
            let Ok(map) = map else {
                device.destroy_buffer(buffer, None);
                device.free_memory(memory, None);
                return None;
            };
            std::ptr::write_bytes(map as *mut u8, 0, size as usize);
            let loader = ash::amd::buffer_marker::Device::new(i, device);
            let owner = (0..MARKER_SLOTS).map(|_| std::sync::atomic::AtomicU32::new(u32::MAX)).collect();
            let zeros = || (0..MARKER_SLOTS).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
            let submits = std::sync::atomic::AtomicU64::new(0);
            Some(Markers::Amd {
                loader,
                buffer,
                memory,
                map: MarkerMap(map as *mut u32),
                next: std::sync::atomic::AtomicU32::new(0),
                owner,
                list: zeros(),
                submitted: zeros(),
                latest: zeros(),
                values: zeros(),
                queues: (0..MARKER_SLOTS).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect(),
                submits,
            })
        }
    }

    /// The numbers the AMD markers reached (non-zero slots); empty for checkpoints.
    fn reached(&self) -> Vec<u32> {
        match self {
            Markers::Amd { map, .. } => (0..MARKER_SLOTS as usize).map(|i| unsafe { std::ptr::read_volatile(map.0.add(i)) }).filter(|v| *v != 0).collect(),
            Markers::Nv { .. } => Vec::new(),
        }
    }

    /// AMD markers: a ticket for a new list, its slot's two words zeroed in `cmd` (just begun).
    pub(crate) unsafe fn begin(&self, cmd: vk::CommandBuffer) -> Option<u32> {
        let Markers::Amd { loader, buffer, next, .. } = self else { return None };
        let ticket = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let slot = (ticket % MARKER_SLOTS) as u64;
        unsafe {
            loader.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, *buffer, 4 * slot, 0);
            loader.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::TOP_OF_PIPE, *buffer, 4 * (MARKER_SLOTS as u64 + slot), 0);
        }
        Some(ticket)
    }

    /// AMD markers: list `ticket`'s end value, written into `cmd` once all of its work is done.
    pub(crate) unsafe fn record_end(&self, cmd: vk::CommandBuffer, ticket: u32) {
        if let Markers::Amd { loader, buffer, .. } = self {
            let offset = 4 * (MARKER_SLOTS + ticket % MARKER_SLOTS) as u64;
            unsafe { loader.cmd_write_buffer_marker(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *buffer, offset, end_value(ticket)) };
        }
    }

    /// AMD markers: the slot of list `ticket` claimed by a submission (at submit, before the
    /// list can run), with the core's `list_id`; returns the submit number (0 without AMD
    /// markers). The core's state lock is held: submit numbers follow queue order. `pending`
    /// tells whether a timeline value is still pending: a recorded list submitted again while
    /// an earlier submission of it runs keeps that earlier number (`claimed`).
    pub(crate) fn claim(&self, ticket: u32, list_id: u64, queue: QueueIndex, pending: impl Fn(u64) -> bool) -> u64 {
        use std::sync::atomic::Ordering::SeqCst;
        let Markers::Amd { owner, list, submitted, latest, values, queues, submits, .. } = self else { return 0 };
        let slot = (ticket % MARKER_SLOTS) as usize;
        let n = submits.fetch_add(1, SeqCst) + 1;
        let current = MarkerSlot { owner: owner[slot].load(SeqCst), list: list[slot].load(SeqCst), submitted: submitted[slot].load(SeqCst), end_word: 0, queue: queues[slot].load(SeqCst) };
        queues[slot].store(queue, SeqCst);
        let still_running = current.owner == ticket && pending(values[slot].load(SeqCst));
        list[slot].store(list_id, SeqCst);
        submitted[slot].store(claimed(current, ticket, still_running, n), SeqCst);
        latest[slot].store(n, SeqCst);
        values[slot].store(0, SeqCst);
        owner[slot].store(ticket, SeqCst);
        n
    }

    /// AMD markers: the timeline value of list `ticket`'s submission `n`, once submitted
    /// (recorded lists: the next submission's `claim` reads it).
    pub(crate) fn submitted_at(&self, ticket: u32, n: u64, value: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Markers::Amd { owner, latest, values, .. } = self {
            let slot = (ticket % MARKER_SLOTS) as usize;
            if owner[slot].load(SeqCst) == ticket && latest[slot].load(SeqCst) == n {
                values[slot].store(value, SeqCst);
            }
        }
    }

    /// AMD markers: `claim` and `record_end` of a one-shot list.
    pub(crate) unsafe fn end(&self, cmd: vk::CommandBuffer, ticket: u32, list_id: u64, queue: QueueIndex) -> u64 {
        let n = self.claim(ticket, list_id, queue, |_| false);
        unsafe { self.record_end(cmd, ticket) };
        n
    }

    /// AMD markers: whether submission `n` of list `ticket`, whose fence signaled, reached its
    /// end marker. `None` when another submission (of another list, or of the same recorded
    /// list) was made into its slot since: no telling.
    fn ended(&self, ticket: u32, n: u64) -> Option<bool> {
        let Markers::Amd { map, owner, latest, .. } = self else { return None };
        let slot = ticket % MARKER_SLOTS;
        let value = unsafe { std::ptr::read_volatile(map.0.add((MARKER_SLOTS + slot) as usize)) };
        // The owner after the read: a list that takes the slot is its owner before it can run
        // and write the word (review of Task 8, Minor 3).
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        let (o, l) = (owner[slot as usize].load(std::sync::atomic::Ordering::SeqCst), latest[slot as usize].load(std::sync::atomic::Ordering::SeqCst));
        slot_ended(o, l, ticket, n, value)
    }

    /// AMD markers: submission `n` of list `ticket` failed, so it never runs: no loss may name it.
    pub(crate) fn abandon(&self, ticket: u32, n: u64) {
        use std::sync::atomic::Ordering::SeqCst;
        if let Markers::Amd { owner, submitted, .. } = self {
            let slot = (ticket % MARKER_SLOTS) as usize;
            if owner[slot].load(SeqCst) == ticket && submitted[slot].load(SeqCst) == n {
                submitted[slot].store(0, SeqCst);
            }
        }
    }

    /// AMD markers: the core's id of the list that hung (`hung_list`), `None` when every
    /// submitted list kept in a slot reached its end marker.
    fn hung(&self) -> Option<u64> {
        hung_list(self.slots())
    }

    /// AMD markers: per physical queue, the core's id of the earliest submitted list that did
    /// not reach its end marker (spec 2026-12-02-async-queues §7).
    fn unfinished(&self) -> Vec<u64> {
        unfinished_lists(self.slots())
    }

    fn slots(&self) -> Vec<MarkerSlot> {
        use std::sync::atomic::Ordering::SeqCst;
        let Markers::Amd { map, owner, list, submitted, queues, .. } = self else { return Vec::new() };
        (0..MARKER_SLOTS as usize)
            .map(|i| MarkerSlot {
                owner: owner[i].load(SeqCst),
                list: list[i].load(SeqCst),
                submitted: submitted[i].load(SeqCst),
                end_word: unsafe { std::ptr::read_volatile(map.0.add(MARKER_SLOTS as usize + i)) },
                queue: queues[i].load(SeqCst),
            })
            .collect()
    }
}

/// What a marker slot holds: its owner's ticket (`u32::MAX`: never submitted), the core's id
/// of its list, its submit number (0: none), its end word and the physical queue it was
/// submitted on.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MarkerSlot {
    pub owner: u32,
    pub list: u64,
    pub submitted: u64,
    pub end_word: u32,
    pub queue: QueueIndex,
}

/// The list that hung: the earliest submitted one whose end word is not its end value. The
/// queue runs lists in submission order, so the ones before it finished and the ones after it
/// did not start (or were cut short with it). `None` when that list has no id (0).
pub(crate) fn hung_list(slots: impl IntoIterator<Item = MarkerSlot>) -> Option<u64> {
    slots
        .into_iter()
        .filter(|s| s.owner != u32::MAX && s.submitted != 0 && s.end_word != end_value(s.owner))
        .min_by_key(|s| s.submitted)
        .and_then(|s| (s.list != 0).then_some(s.list))
}

/// `hung_list` on each physical queue's slots, in queue order (each queue runs its lists in
/// submission order; the queues run concurrently).
pub(crate) fn unfinished_lists(slots: impl IntoIterator<Item = MarkerSlot>) -> Vec<u64> {
    let slots: Vec<MarkerSlot> = slots.into_iter().collect();
    let mut queues: Vec<QueueIndex> = slots.iter().map(|s| s.queue).collect();
    queues.sort_unstable();
    queues.dedup();
    queues.into_iter().filter_map(|q| hung_list(slots.iter().copied().filter(|s| s.queue == q))).collect()
}

/// The number a submission of list `ticket` (the queue's `n`-th) leaves in its slot, which held
/// `current`: a recorded list submitted again while an earlier submission of it may still run
/// (`still_running`: the slot's latest submission is pending) keeps the slot's number, the
/// earliest of those still running, so `hung_list` orders it right when that one hangs.
fn claimed(current: MarkerSlot, ticket: u32, still_running: bool, n: u64) -> u64 {
    if current.owner == ticket && current.submitted != 0 && still_running { current.submitted } else { n }
}

/// Whether submission `n` of list `ticket` reached its end marker, from its slot's owner, its
/// latest submission and end word: `None` when a later submission made into the slot since
/// (of another list, or of the same recorded list, which zeroes the word when it begins).
fn slot_ended(owner: u32, latest: u64, ticket: u32, n: u64, end_word: u32) -> Option<bool> {
    (owner == ticket && latest == n).then_some(end_word == end_value(ticket))
}

/// The end marker value of list `ticket` (never 0, the value the word starts with).
fn end_value(ticket: u32) -> u32 {
    ticket.wrapping_add(1).max(1)
}

macro_rules! chosen {
    ($($field:ident),* $(,)?) => {
        /// What `VulkanDevice::choose` picked for the logical device (spec 2026-12-08-native-adopt
        /// D6): the booleans travel to adopters as `NativeDevice::features` (`bits`, in
        /// declaration order, bit 0 first), so they never re-derive them. The rest is the
        /// creator's only.
        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub(crate) struct Chosen {
            $(pub $field: bool,)*
            /// The device extensions (creator only: `create_device`).
            pub extensions: Vec<&'static CStr>,
            /// Breadcrumbs: `Some(true)` VK_AMD_buffer_marker, `Some(false)` NV checkpoints
            /// (creator only, D8).
            pub markers: Option<bool>,
            /// VK_EXT_device_fault (creator only, D8).
            pub fault: bool,
            /// Vulkan's memory model with its device scope (creator only: an adopted device
            /// leaves shaders that need it to its driver).
            pub memory_model: bool,
            /// The video encode family and how many of its queues the device has (adopters: from
            /// the exported queues).
            pub video_family: Option<(u32, u32)>,
            /// The video decode family, and whether it answers result status queries (creator
            /// only).
            pub decode_family: Option<crate::backend::vulkan::video_decode::DecodeFamily>,
        }

        impl Chosen {
            pub fn bits(&self) -> u64 {
                let mut bits = 0u64;
                let mut i = 0;
                $(
                    if self.$field {
                        bits |= 1 << i;
                    }
                    i += 1;
                )*
                let _ = i;
                bits
            }

            pub fn from_bits(bits: u64) -> Self {
                let mut c = Self::default();
                let mut i = 0;
                $(
                    c.$field = bits & (1 << i) != 0;
                    i += 1;
                )*
                let _ = i;
                c
            }
        }
    };
}

chosen!(
    bindless,
    timeline,
    raytracing,
    accel_update_after_bind,
    rt_pipeline,
    micromap,
    mesh,
    dynamic_rendering,
    astc_hdr,
    ycbcr,
    view_reinterpretation,
    shader_16bit,
    push_constant16,
    input_output16,
    int64_atomics,
    int64_atomics_shared,
    draw_indirect_count,
    swapchain,
    dmabuf_import,
    video,
    timestamps,
    portability,
    queue_sparse,
    debug_utils,
    surfaces,
    indexing,
    external_memory,
    shading_rate,
    shading_rate_image,
    multiview,
    external_semaphore,
    density_map,
    density_map_plain,
    present_wait,
    // (appended: the bits above are NATIVE_VULKAN_* positions, a public contract)
    reorder_ext,
    reorder_nv,
    clusters,
    conservative_raster,
    external_memory_host,
);

/// Whether `physical` (Vulkan 1.2, with dynamic rendering) draws faster through render pass
/// objects: Mesa's V3DV, the Raspberry Pi's. It takes a render area whose size is not a multiple
/// of its tiles (1080 lines are not) as a whole one only where a framebuffer object says how
/// large the target is. Under dynamic rendering it clears by a draw, loads what the clear
/// replaces and resolves in a pass of its own: 37 ms of GPU a frame against 10 on a Raspberry
/// Pi 5 (Mesa 26.2). `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=0` keeps dynamic rendering there,
/// to measure a newer Mesa.
unsafe fn render_pass_objects_are_faster(i: &ash::Instance, physical: vk::PhysicalDevice) -> bool {
    let mut driver = vk::PhysicalDeviceDriverProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
    unsafe { i.get_physical_device_properties2(physical, &mut p2) };
    driver.driver_id == vk::DriverId::MESA_V3DV && !std::env::var("COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING").is_ok_and(|v| v == "0")
}

/// What VK_KHR_fragment_shading_rate (present on `physical`) offers: `None` without
/// pipelineFragmentShadingRate. Rates are those of single-sampled targets. Images need
/// attachmentFragmentShadingRate, `dynamic_rendering` (the attachment is chained to
/// `VkRenderingInfo`; render pass objects would need VkRenderPassCreateInfo2), R8_UINT as an
/// attachment format and a square power-of-two texel size.
unsafe fn shading_rate_support(instance: &Instance, physical: vk::PhysicalDevice, dynamic_rendering: bool) -> Option<crate::ShadingRateLimits> {
    unsafe {
        let i = &instance.instance;
        let mut f = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
        i.get_physical_device_features2(physical, &mut f2);
        if f.pipeline_fragment_shading_rate == 0 {
            return None;
        }
        let get = ash::khr::fragment_shading_rate::Instance::new(&instance.entry, i).fp().get_physical_device_fragment_shading_rates_khr;
        let mut count = 0;
        if get(physical, &mut count, std::ptr::null_mut()) != vk::Result::SUCCESS {
            return None;
        }
        let mut listed = vec![vk::PhysicalDeviceFragmentShadingRateKHR::default(); count as usize];
        if get(physical, &mut count, listed.as_mut_ptr()) != vk::Result::SUCCESS {
            return None;
        }
        // The rates listed for a sample count (1x1 always: the spec requires it at every count).
        let rates_at = |samples: vk::SampleCountFlags| {
            listed[..count as usize]
                .iter()
                .filter(|r| r.sample_counts.contains(samples))
                .filter_map(|r| crate::ShadingRate::from_size(r.fragment_size.width, r.fragment_size.height))
                .fold(1, |bits, r| bits | 1 << r.index())
        };
        let rates = rates_at(vk::SampleCountFlags::TYPE_1);
        let multisampled_rates = [vk::SampleCountFlags::TYPE_2, vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::TYPE_8].map(|c| rates_at(c) & rates);
        let mut props = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        i.get_physical_device_properties2(physical, &mut p2);
        let (min, max) = (props.min_fragment_shading_rate_attachment_texel_size, props.max_fragment_shading_rate_attachment_texel_size);
        let tile = min.width.max(min.height);
        let format = i.get_physical_device_format_properties(physical, vk::Format::R8_UINT).optimal_tiling_features;
        let image = f.attachment_fragment_shading_rate != 0
            && dynamic_rendering
            && tile.is_power_of_two()
            && tile <= max.width
            && tile <= max.height
            && format.contains(vk::FormatFeatureFlags::FRAGMENT_SHADING_RATE_ATTACHMENT_KHR);
        Some(crate::ShadingRateLimits { rates, image, image_tile_size: if image { tile } else { 0 }, multisampled_rates })
    }
}

/// `VkPhysicalDeviceIDProperties::deviceLUID` where the driver says it is valid (Vulkan 1.1).
///
/// # Safety
/// `physical` is a device of `i`, whose version is `api`.
pub(crate) unsafe fn device_luid(i: &ash::Instance, physical: vk::PhysicalDevice, api: u32) -> Option<[u8; 8]> {
    if vk::api_version_major(api) == 1 && vk::api_version_minor(api) < 1 {
        return None;
    }
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    unsafe { i.get_physical_device_properties2(physical, &mut p2) };
    (id.device_luid_valid != 0).then_some(id.device_luid)
}

pub struct VulkanDevice {
    instance: Arc<Instance>,
    physical: vk::PhysicalDevice,
    info: DeviceInfo,
    logical: OnceLock<std::result::Result<Arc<Logical>, String>>,
    /// Never use dynamic rendering (tests, as `COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING=1`).
    no_dynamic_rendering: bool,
    /// `BackendOptions::breadcrumbs`: the logical device records buffer markers or checkpoints
    /// and enables VK_EXT_device_fault where the driver has them.
    breadcrumbs: bool,
    /// `BackendOptions::video`: the logical device opens the video queues.
    video: bool,
    /// `BackendOptions::pipeline_cache`: the logical device keeps its `VkPipelineCache` on disk.
    pipeline_cache: bool,
    /// The queues the logical device gets (spec 2026-12-02-async-queues §6.2), known without
    /// opening it.
    plan: QueuePlan,
    /// A device of another copy of the crate (`adopt`): its logical device is set at once.
    adopted: bool,
}

impl VulkanDevice {
    fn new(instance: Arc<Instance>, physical: vk::PhysicalDevice, breadcrumbs: bool, video: bool, pipeline_cache: bool) -> Self {
        let i = &instance.instance;
        let families = unsafe { i.get_physical_device_queue_family_properties(physical) };
        let plan = match main_family(&families) {
            Some(main) => {
                let infos: Vec<FamilyInfo> = families.iter().map(FamilyInfo::of).collect();
                plan_queues(&infos, main, unsafe { timeline_supported(i, physical) })
            }
            // `create_logical` refuses the device.
            None => QueuePlan::main_only(0),
        };
        Self { pipeline_cache, ..Self::with_plan(instance, physical, breadcrumbs, video, plan) }
    }

    /// `new` with the queues given (an adopted device's are the exporter's).
    fn with_plan(instance: Arc<Instance>, physical: vk::PhysicalDevice, breadcrumbs: bool, video: bool, plan: QueuePlan) -> Self {
        let i = &instance.instance;
        let props = unsafe { i.get_physical_device_properties(physical) };
        let mem = unsafe { i.get_physical_device_memory_properties(physical) };
        let mut dedicated = 0u64;
        let mut shared = 0u64;
        for heap in &mem.memory_heaps[..mem.memory_heap_count as usize] {
            if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                dedicated += heap.size;
            } else {
                shared += heap.size;
            }
        }
        let is_discrete = props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        let info = DeviceInfo {
            name: props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(),
            dedicated_video_memory: if is_discrete { dedicated } else { 0 },
            dedicated_system_memory: 0,
            shared_system_memory: if is_discrete { shared } else { shared + dedicated },
            vendor_id: props.vendor_id,
            device_id: props.device_id,
            is_hardware: props.device_type != vk::PhysicalDeviceType::CPU,
            is_discrete,
            luid: unsafe { device_luid(i, physical, props.api_version) },
        };
        Self { instance, physical, info, logical: OnceLock::new(), no_dynamic_rendering: false, breadcrumbs, video, pipeline_cache: false, plan, adopted: false }
    }

    /// The physical queue of `kind`.
    fn queue_index(&self, kind: crate::QueueKind) -> QueueIndex {
        match kind {
            crate::QueueKind::Main => MAIN,
            crate::QueueKind::Compute => self.plan.compute,
            crate::QueueKind::Copy => self.plan.copy,
        }
    }

    pub(crate) fn logical(&self) -> Result<Arc<Logical>> {
        self.logical
            .get_or_init(|| unsafe { self.create_logical() }.map(Arc::new))
            .clone()
            .map_err(Error::Backend)
    }

    unsafe fn create_logical(&self) -> std::result::Result<Logical, String> {
        let _driver = crate::backend::driver_lock();
        unsafe {
            let chosen = self.choose()?;
            let device = self.create_device(&chosen)?;
            self.finish_logical(device, chosen, true, QueueLock::new())
        }
    }

    /// The extensions and features the logical device gets: what the device has, the options
    /// and the environment allow.
    unsafe fn choose(&self) -> std::result::Result<Chosen, String> {
        unsafe {
            let i = &self.instance.instance;
            let features = i.get_physical_device_features(self.physical);
            let available = i.enumerate_device_extension_properties(self.physical).unwrap_or_default();
            let has = |name: &CStr| available.iter().any(|e| e.extension_name_as_c_str() == Ok(name));
            let mut extensions: Vec<&'static CStr> = Vec::new();
            let mutable = has(ash::ext::mutable_descriptor_type::NAME);
            let indexing = has(ash::ext::descriptor_indexing::NAME);
            if mutable {
                extensions.push(ash::ext::mutable_descriptor_type::NAME);
            }
            if indexing {
                extensions.push(ash::ext::descriptor_indexing::NAME);
            }
            let portability = has(ash::khr::portability_subset::NAME);
            if portability {
                extensions.push(ash::khr::portability_subset::NAME);
            }
            // DMA-BUF import of display buffers (KMS presentation) and what it depends on.
            let mut dmabuf_import = true;
            for name in [
                ash::khr::external_memory::NAME,
                ash::khr::external_memory_fd::NAME,
                ash::ext::external_memory_dma_buf::NAME,
                ash::ext::image_drm_format_modifier::NAME,
            ] {
                if has(name) {
                    extensions.push(name);
                } else {
                    dmabuf_import = false;
                }
            }
            for name in [
                ash::khr::image_format_list::NAME,
                ash::khr::bind_memory2::NAME,
                ash::khr::get_memory_requirements2::NAME,
                ash::khr::sampler_ycbcr_conversion::NAME,
                ash::khr::maintenance1::NAME,
                ash::khr::dedicated_allocation::NAME,
                ash::ext::queue_family_foreign::NAME,
            ] {
                if has(name) {
                    extensions.push(name);
                }
            }
            // Memory exported and imported as OS handles (`shared` resources), in dedicated
            // allocations.
            let external_memory = has(ash::khr::external_memory::NAME) && has(ash::khr::dedicated_allocation::NAME) && has(resource::SHARED_EXTENSION);
            if external_memory {
                for name in [ash::khr::external_memory::NAME, resource::SHARED_EXTENSION] {
                    if !extensions.contains(&name) {
                        extensions.push(name);
                    }
                }
            }
            let draw_indirect_count = has(ash::khr::draw_indirect_count::NAME);
            if draw_indirect_count {
                extensions.push(ash::khr::draw_indirect_count::NAME);
            }
            let swapchain = self.instance.surfaces && has(ash::khr::swapchain::NAME);
            if swapchain {
                extensions.push(ash::khr::swapchain::NAME);
                // Swapchain::set_hdr_metadata; swapchain.rs asks the same question.
                if has(ash::ext::hdr_metadata::NAME) {
                    extensions.push(ash::ext::hdr_metadata::NAME);
                }
            }
            // SPIR-V compiled with CompileOptions::debug_info for Vulkan 1.2+ uses
            // SPV_KHR_non_semantic_info. It is core in Vulkan 1.3, but the instance asks for 1.2,
            // so the extension is enabled wherever the device has it.
            if has(ash::khr::shader_non_semantic_info::NAME) {
                extensions.push(ash::khr::shader_non_semantic_info::NAME);
            }
            let bindless = mutable && indexing;
            // Breadcrumbs (spec §6.2): VK_AMD_buffer_marker, else VK_NV_device_diagnostic_checkpoints
            // (first with `COMPUSHADY_VULKAN_NV_CHECKPOINTS=1`, tests: NVIDIA drivers offer
            // both), and independently VK_EXT_device_fault.
            let nv_first = std::env::var("COMPUSHADY_VULKAN_NV_CHECKPOINTS").is_ok_and(|v| v == "1");
            let amd = self.breadcrumbs && has(ash::amd::buffer_marker::NAME);
            let nv = self.breadcrumbs && has(ash::nv::device_diagnostic_checkpoints::NAME);
            let markers = if amd && !(nv_first && nv) {
                extensions.push(ash::amd::buffer_marker::NAME);
                Some(true)
            } else if nv {
                extensions.push(ash::nv::device_diagnostic_checkpoints::NAME);
                Some(false)
            } else {
                None
            };
            let fault = self.breadcrumbs && has(ash::ext::device_fault::NAME) && {
                let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut fault_features);
                i.get_physical_device_features2(self.physical, &mut f2);
                fault_features.device_fault != 0
            };
            if fault {
                extensions.push(ash::ext::device_fault::NAME);
            }

            // Inline ray tracing: the extensions, then the features they gate.
            let api = i.get_physical_device_properties(self.physical).api_version;
            let vulkan12 = vk::api_version_major(api) > 1 || vk::api_version_minor(api) >= 2;
            let rt_extensions = [ash::khr::acceleration_structure::NAME, ash::khr::ray_query::NAME, ash::khr::deferred_host_operations::NAME];
            let raytracing = vulkan12 && indexing && rt_extensions.iter().all(|n| has(n)) && {
                let mut a = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut q = vk::PhysicalDeviceRayQueryFeaturesKHR::default();
                let mut b = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a).push_next(&mut q).push_next(&mut b);
                i.get_physical_device_features2(self.physical, &mut f2);
                a.acceleration_structure != 0 && q.ray_query != 0 && b.buffer_device_address != 0
            };
            // Acceleration structures in update-after-bind (bindless and heap) sets.
            let accel_update_after_bind = raytracing && bindless && {
                let mut a = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a);
                i.get_physical_device_features2(self.physical, &mut f2);
                a.descriptor_binding_acceleration_structure_update_after_bind != 0
            };
            if raytracing {
                for name in rt_extensions {
                    extensions.push(name);
                }
                if has(ash::khr::buffer_device_address::NAME) {
                    extensions.push(ash::khr::buffer_device_address::NAME);
                }
                if has(ash::khr::spirv_1_4::NAME) {
                    extensions.push(ash::khr::spirv_1_4::NAME);
                }
                if has(ash::khr::shader_float_controls::NAME) {
                    extensions.push(ash::khr::shader_float_controls::NAME);
                }
                if !bindless && !extensions.contains(&ash::ext::descriptor_indexing::NAME) {
                    extensions.push(ash::ext::descriptor_indexing::NAME);
                }
            }
            let rt_pipeline = raytracing && has(ash::khr::ray_tracing_pipeline::NAME) && {
                let mut p = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut p);
                i.get_physical_device_features2(self.physical, &mut f2);
                // vkCmdTraceRaysIndirectKHR (dispatch_rays_indirect): the Vulkan spec requires it
                // with rayTracingPipeline; a driver without it gets no ray tracing pipelines
                // rather than half of them (spec 2026-12-02 §3.3).
                p.ray_tracing_pipeline != 0 && p.ray_tracing_pipeline_trace_rays_indirect != 0
            };
            if rt_pipeline {
                extensions.push(ash::khr::ray_tracing_pipeline::NAME);
            }
            // Shader Execution Reordering (`dx::MaybeReorderThread` in ray generation shaders):
            // the EXT extension, else NVIDIA's original (shaders::reorder translates to it),
            // which `COMPUSHADY_VULKAN_NV_REORDER=1` prefers (tests: NVIDIA drivers have both).
            let reorder_feature = |name: &CStr, s_type: i32| {
                rt_pipeline && has(name) && {
                    // The EXT feature struct is the NV one under another sType (ash 0.38 predates it).
                    let mut r = vk::PhysicalDeviceRayTracingInvocationReorderFeaturesNV { s_type: vk::StructureType::from_raw(s_type), ..Default::default() };
                    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut r);
                    i.get_physical_device_features2(self.physical, &mut f2);
                    r.ray_tracing_invocation_reorder != 0
                }
            };
            let has_reorder_nv = || reorder_feature(ash::nv::ray_tracing_invocation_reorder::NAME, vk::StructureType::PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV.as_raw());
            let nv_first = std::env::var("COMPUSHADY_VULKAN_NV_REORDER").is_ok_and(|v| v == "1") && has_reorder_nv();
            let reorder_ext = !nv_first && reorder_feature(REORDER_EXT_NAME, REORDER_EXT_FEATURES);
            let reorder_nv = nv_first || (!reorder_ext && has_reorder_nv());
            if reorder_ext {
                extensions.push(REORDER_EXT_NAME);
            }
            if reorder_nv {
                extensions.push(ash::nv::ray_tracing_invocation_reorder::NAME);
            }
            let clusters = raytracing && has(clusters::NAME) && {
                let mut c = clusters::Switch::features(false);
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut c);
                i.get_physical_device_features2(self.physical, &mut f2);
                c.is_on()
            };
            if clusters {
                extensions.push(clusters::NAME);
            }
            // Opacity micromaps: they need synchronization2, an extension at Vulkan 1.2.
            let micromap = raytracing
                && std::env::var_os("COMPUSHADY_VULKAN_NO_MICROMAP").is_none()
                && has(ash::ext::opacity_micromap::NAME)
                && has(ash::khr::synchronization2::NAME)
                && {
                    let mut m = vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default();
                    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut m);
                    i.get_physical_device_features2(self.physical, &mut f2);
                    m.micromap != 0
                };
            if micromap {
                extensions.push(ash::ext::opacity_micromap::NAME);
                if !extensions.contains(&ash::khr::synchronization2::NAME) {
                    extensions.push(ash::khr::synchronization2::NAME);
                }
            }

            // Mesh pipelines: VK_EXT_mesh_shader with both mesh and task shaders, SPIR-V 1.4.
            let mesh = vulkan12 && has(ash::ext::mesh_shader::NAME) && {
                let mut m = vk::PhysicalDeviceMeshShaderFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut m);
                i.get_physical_device_features2(self.physical, &mut f2);
                m.mesh_shader != 0 && m.task_shader != 0
            };
            if mesh {
                extensions.push(ash::ext::mesh_shader::NAME);
                if has(ash::khr::spirv_1_4::NAME) && !extensions.contains(&ash::khr::spirv_1_4::NAME) {
                    extensions.push(ash::khr::spirv_1_4::NAME);
                }
                if has(ash::khr::shader_float_controls::NAME) && !extensions.contains(&ash::khr::shader_float_controls::NAME) {
                    extensions.push(ash::khr::shader_float_controls::NAME);
                }
            }
            // Render passes: VK_KHR_dynamic_rendering (its dependencies are Vulkan 1.2 core).
            let dynamic_rendering = vulkan12
                && has(ash::khr::dynamic_rendering::NAME)
                && !self.no_dynamic_rendering
                && !std::env::var("COMPUSHADY_VULKAN_NO_DYNAMIC_RENDERING").is_ok_and(|v| v == "1")
                && {
                    let mut r = vk::PhysicalDeviceDynamicRenderingFeatures::default();
                    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut r);
                    i.get_physical_device_features2(self.physical, &mut f2);
                    r.dynamic_rendering != 0
                };
            if dynamic_rendering {
                extensions.push(ash::khr::dynamic_rendering::NAME);
            }
            // Variable rate shading: VK_KHR_fragment_shading_rate (its dependencies are Vulkan
            // 1.2 core).
            let shading_rates = if vulkan12 && has(ash::khr::fragment_shading_rate::NAME) { shading_rate_support(&self.instance, self.physical, dynamic_rendering) } else { None };
            let (shading_rate, shading_rate_image) = (shading_rates.is_some(), shading_rates.is_some_and(|l| l.image));
            if shading_rate {
                extensions.push(ash::khr::fragment_shading_rate::NAME);
            }
            let families = i.get_physical_device_queue_family_properties(self.physical);
            let family = main_family(&families).ok_or("no compute queue")?;
            // Video encoding: the extensions and an H.264 encode family the plan does not use.
            let video_family = if self.video
                && vulkan12
                && video::EXTENSIONS.iter().all(|n| has(n))
                // The instance asks for Vulkan 1.2: synchronization2 is an extension there.
                && has(ash::khr::synchronization2::NAME)
            {
                video::encode_family(i, self.physical).filter(|(f, _)| !self.plan.families().contains(f))
            } else {
                None
            };
            // Decoding likewise; on the encode family's queue where one family does both.
            let decode_codecs = video_decode::CODECS.iter().filter(|(n, _)| has(n));
            let decode_family = if self.video && vulkan12 && video_decode::EXTENSIONS.iter().all(|n| has(n)) && has(ash::khr::synchronization2::NAME) {
                let codecs = decode_codecs.clone().fold(vk::VideoCodecOperationFlagsKHR::NONE, |all, (_, c)| all | *c);
                video_decode::decode_family(i, self.physical, codecs).filter(|f| !self.plan.families().contains(&f.index))
            } else {
                None
            };
            let encode = video::EXTENSIONS.into_iter().filter(|_| video_family.is_some());
            let decode = video_decode::EXTENSIONS.into_iter().chain(decode_codecs.map(|(n, _)| *n)).filter(|_| decode_family.is_some());
            let both = [ash::khr::synchronization2::NAME].into_iter().filter(|_| video_family.is_some() || decode_family.is_some());
            for name in encode.chain(decode).chain(both) {
                if !extensions.contains(&name) {
                    extensions.push(name);
                }
            }
            debug_assert_eq!(self.plan.queues[0], (family, 0));
            let queue_sparse = families[family as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING);
            // Not on portability implementations: MoltenVK's timestamps on Apple GPUs are not GPU
            // times (a ~2 ms dispatch measured 0.0016 ms, and slots written earlier in a list
            // resolved to 0). Mac users get real timestamps from the Metal backend.
            let timestamps = !portability && i.get_physical_device_properties(self.physical).limits.timestamp_compute_and_graphics != 0 && families[family as usize].timestamp_valid_bits > 0;
            // Timeline semaphores (Vulkan 1.2 core) drive asynchronous submissions.
            let timeline = timeline_supported(i, self.physical);
            // Shared fences: timeline semaphores exported and imported as OS handles.
            let external_semaphore = timeline && has(timeline::SEMAPHORE_EXTENSION);
            if external_semaphore {
                for name in [ash::khr::external_semaphore::NAME, timeline::SEMAPHORE_EXTENSION] {
                    if has(name) && !extensions.contains(&name) {
                        extensions.push(name);
                    }
                }
            }
            // System memory several devices import (spec 2026-12-22-cross-device).
            let external_memory_host = timeline && has(ash::ext::external_memory_host::NAME);
            if external_memory_host {
                for name in [ash::khr::external_memory::NAME, ash::ext::external_memory_host::NAME] {
                    if has(name) && !extensions.contains(&name) {
                        extensions.push(name);
                    }
                }
            }
            // ASTC HDR (spec §5.2). The instance asks for Vulkan 1.2, so the 1.3 core feature
            // (VkPhysicalDeviceVulkan13Features) cannot be chained: only the extension enables it.
            let astc_hdr = has(ash::ext::texture_compression_astc_hdr::NAME) && {
                let mut a = vk::PhysicalDeviceTextureCompressionASTCHDRFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a);
                i.get_physical_device_features2(self.physical, &mut f2);
                a.texture_compression_astc_hdr != 0
            };
            if astc_hdr {
                extensions.push(ash::ext::texture_compression_astc_hdr::NAME);
            }
            // Sampler Y′CbCr conversion (Vulkan 1.1 core): NV12 images need it.
            let vulkan11 = vk::api_version_major(api) > 1 || vk::api_version_minor(api) >= 1;
            let ycbcr = vulkan11 && {
                let mut y = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut y);
                i.get_physical_device_features2(self.physical, &mut f2);
                y.sampler_ycbcr_conversion != 0
            };
            // Multiview (Vulkan 1.1 core).
            let multiview = vulkan11 && {
                let mut m = vk::PhysicalDeviceMultiviewFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut m);
                i.get_physical_device_features2(self.physical, &mut f2);
                m.multiview != 0
            };
            // Fragment density maps: VK_EXT_fragment_density_map (its dependency is Vulkan 1.1 core).
            let mut density_map_plain = false;
            let density_map = vulkan11 && has(ash::ext::fragment_density_map::NAME) && {
                let mut f = vk::PhysicalDeviceFragmentDensityMapFeaturesEXT::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f);
                i.get_physical_device_features2(self.physical, &mut f2);
                density_map_plain = f.fragment_density_map_non_subsampled_images != 0;
                f.fragment_density_map != 0
            };
            let density_map_plain = density_map && density_map_plain;
            if density_map {
                extensions.push(ash::ext::fragment_density_map::NAME);
            }
            // Conservative rasterization: an extension without features.
            let conservative_raster = vulkan11 && has(ash::ext::conservative_rasterization::NAME);
            if conservative_raster {
                extensions.push(ash::ext::conservative_rasterization::NAME);
            }
            // Frame pacing: VK_KHR_present_id and VK_KHR_present_wait.
            let present_wait = swapchain && vulkan11 && has(ash::khr::present_id::NAME) && has(ash::khr::present_wait::NAME) && {
                let mut id = vk::PhysicalDevicePresentIdFeaturesKHR::default();
                let mut wait = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut id).push_next(&mut wait);
                i.get_physical_device_features2(self.physical, &mut f2);
                id.present_id != 0 && wait.present_wait != 0
            };
            if present_wait {
                extensions.push(ash::khr::present_id::NAME);
                extensions.push(ash::khr::present_wait::NAME);
            }
            // Portability devices (MoltenVK): views with other components or bit sizes than their
            // image (NV12's R8 and R8G8 plane views) need imageViewFormatReinterpretation, enabled
            // when the device has it. Without the extension there is no such restriction.
            let view_reinterpretation = !portability || {
                let mut p = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut p);
                i.get_physical_device_features2(self.physical, &mut f2);
                p.image_view_format_reinterpretation != 0
            };
            // 16-bit shader types: shaderInt16 (core), shaderFloat16 (VK_KHR_shader_float16_int8,
            // core in 1.2), storageBuffer16BitAccess and uniformAndStorageBuffer16BitAccess
            // (VK_KHR_16bit_storage, core in 1.1). DXC's default SPIR-V puts storage buffers in the
            // Uniform storage class (BufferBlock), which needs the uniform one too. The float16
            // struct may only be chained where 1.2 or the extension provides it.
            let float16_available = vulkan12 || has(ash::khr::shader_float16_int8::NAME);
            let storage16_available = vulkan11 || has(ash::khr::_16bit_storage::NAME);
            // 16-bit push constants and stage inputs/outputs are optional on top (NVIDIA often
            // lacks storageInputOutput16): enabled when present, checked per pipeline.
            let (shader_16bit, push_constant16, input_output16) = if features.shader_int16 != 0 && float16_available && storage16_available {
                let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
                let mut s16 = vk::PhysicalDevice16BitStorageFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f16).push_next(&mut s16);
                i.get_physical_device_features2(self.physical, &mut f2);
                let on = f16.shader_float16 != 0 && s16.storage_buffer16_bit_access != 0 && s16.uniform_and_storage_buffer16_bit_access != 0;
                (on, on && s16.storage_push_constant16 != 0, on && s16.storage_input_output16 != 0)
            } else {
                (false, false, false)
            };
            if shader_16bit {
                let mut needed = Vec::new();
                if !vulkan12 {
                    needed.push(ash::khr::shader_float16_int8::NAME);
                }
                if !vulkan11 {
                    needed.extend([ash::khr::_16bit_storage::NAME, ash::khr::storage_buffer_storage_class::NAME]);
                }
                for name in needed {
                    if has(name) && !extensions.contains(&name) {
                        extensions.push(name);
                    }
                }
            }
            // Vulkan's memory model (core in 1.2, VK_KHR_vulkan_memory_model before): DXC asks for it
            // in ray tracing libraries with an intersection shader and RayTCurrent(). Never without
            // vulkanMemoryModelDeviceScope: enabling the model alone would forbid Device scope to
            // every shader, and HLSL's atomics on buffers have it.
            let memory_model = (vulkan12 || has(ash::khr::vulkan_memory_model::NAME)) && {
                let mut m = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut m);
                i.get_physical_device_features2(self.physical, &mut f2);
                m.vulkan_memory_model != 0 && m.vulkan_memory_model_device_scope != 0
            };
            if memory_model && !vulkan12 {
                extensions.push(ash::khr::vulkan_memory_model::NAME);
            }
            // 64-bit atomics: shaderInt64 (core, already enabled with the base features) and
            // VkPhysicalDeviceShaderAtomicInt64Features (core in 1.2, VK_KHR_shader_atomic_int64
            // before), chained with exactly the supported bits. Never on portability devices:
            // MoltenVK translates through SPIRV-Cross, which can't translate 64-bit atomics.
            let atomic_int64_available = vulkan12 || has(ash::khr::shader_atomic_int64::NAME);
            let (int64_atomics, int64_atomics_shared) = if !portability && features.shader_int64 != 0 && atomic_int64_available {
                let mut a = vk::PhysicalDeviceShaderAtomicInt64Features::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut a);
                i.get_physical_device_features2(self.physical, &mut f2);
                let buffer = a.shader_buffer_int64_atomics != 0;
                (buffer, buffer && a.shader_shared_int64_atomics != 0)
            } else {
                (false, false)
            };
            if int64_atomics && !vulkan12 && !extensions.contains(&ash::khr::shader_atomic_int64::NAME) {
                extensions.push(ash::khr::shader_atomic_int64::NAME);
            }
            Ok(Chosen {
                bindless,
                indexing,
                timeline,
                raytracing,
                accel_update_after_bind,
                rt_pipeline,
                reorder_ext,
                reorder_nv,
                clusters,
                micromap,
                mesh,
                dynamic_rendering,
                astc_hdr,
                ycbcr,
                multiview,
                density_map,
                density_map_plain,
                conservative_raster,
                present_wait,
                view_reinterpretation,
                shader_16bit,
                push_constant16,
                input_output16,
                memory_model,
                int64_atomics,
                int64_atomics_shared,
                draw_indirect_count,
                swapchain,
                dmabuf_import,
                video: video_family.is_some(),
                timestamps,
                portability,
                queue_sparse,
                debug_utils: self.instance.debug_utils,
                surfaces: self.instance.surfaces,
                external_memory,
                external_semaphore,
                external_memory_host,
                shading_rate,
                shading_rate_image,
                extensions,
                markers,
                fault,
                video_family,
                decode_family,
            })
        }
    }

    /// The logical device of `c`: its extensions, its features chained, the plan's queues.
    unsafe fn create_device(&self, c: &Chosen) -> std::result::Result<ash::Device, String> {
        unsafe {
            let i = &self.instance.instance;
            let features = i.get_physical_device_features(self.physical);
            let plan = &self.plan;
            // One create info per family, with as many queues as the plan takes from it.
            let in_use = plan.families();
            let counts: Vec<u32> = in_use.iter().map(|f| plan.queues.iter().filter(|q| q.0 == *f).count() as u32).collect();
            // Every encode queue: each is an encoder engine of its own where the GPU has several.
            let encode_queues = c.video_family.map_or(1, |(_, n)| n);
            let priorities = vec![1.0f32; counts.iter().copied().chain([encode_queues]).max().unwrap_or(1) as usize];
            let mut queues: Vec<vk::DeviceQueueCreateInfo> =
                in_use.iter().zip(&counts).map(|(f, n)| vk::DeviceQueueCreateInfo::default().queue_family_index(*f).queue_priorities(&priorities[..*n as usize])).collect();
            if let Some((f, n)) = c.video_family {
                queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&priorities[..n as usize]));
            }
            if let Some(f) = c.decode_family.map(|f| f.index).filter(|f| Some(*f) != c.video_family.map(|v| v.0)) {
                queues.push(vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&priorities[..1]));
            }
            let mut mutable_features = vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT::default().mutable_descriptor_type(true);
            // Non-uniform indexing (NonUniformResourceIndex): bindless shaders declare it, and
            // without the features enabled drivers may read the wrong descriptor (RADV does).
            let non_uniform = if c.indexing {
                let mut q = vk::PhysicalDeviceDescriptorIndexingFeatures::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut q);
                i.get_physical_device_features2(self.physical, &mut f2);
                [
                    q.shader_uniform_buffer_array_non_uniform_indexing != 0,
                    q.shader_sampled_image_array_non_uniform_indexing != 0,
                    q.shader_storage_buffer_array_non_uniform_indexing != 0,
                    q.shader_storage_image_array_non_uniform_indexing != 0,
                    q.shader_uniform_texel_buffer_array_non_uniform_indexing != 0,
                    q.shader_storage_texel_buffer_array_non_uniform_indexing != 0,
                ]
            } else {
                [false; 6]
            };
            let mut indexing_features = vk::PhysicalDeviceDescriptorIndexingFeatures::default()
                .shader_uniform_buffer_array_non_uniform_indexing(non_uniform[0])
                .shader_sampled_image_array_non_uniform_indexing(non_uniform[1])
                .shader_storage_buffer_array_non_uniform_indexing(non_uniform[2])
                .shader_storage_image_array_non_uniform_indexing(non_uniform[3])
                .shader_uniform_texel_buffer_array_non_uniform_indexing(non_uniform[4])
                .shader_storage_texel_buffer_array_non_uniform_indexing(non_uniform[5])
                .descriptor_binding_partially_bound(true)
                .runtime_descriptor_array(true)
                .descriptor_binding_uniform_buffer_update_after_bind(true)
                .descriptor_binding_sampled_image_update_after_bind(true)
                .descriptor_binding_storage_image_update_after_bind(true)
                .descriptor_binding_storage_buffer_update_after_bind(true)
                .descriptor_binding_uniform_texel_buffer_update_after_bind(true)
                .descriptor_binding_storage_texel_buffer_update_after_bind(true);
            let mut timeline_features = vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
            let mut accel_features = vk::PhysicalDeviceAccelerationStructureFeaturesKHR::default()
                .acceleration_structure(true)
                .descriptor_binding_acceleration_structure_update_after_bind(c.accel_update_after_bind);
            let mut ray_query_features = vk::PhysicalDeviceRayQueryFeaturesKHR::default().ray_query(true);
            let mut address_features = vk::PhysicalDeviceBufferDeviceAddressFeatures::default().buffer_device_address(true);
            let mut rt_pipeline_features = vk::PhysicalDeviceRayTracingPipelineFeaturesKHR::default().ray_tracing_pipeline(true).ray_tracing_pipeline_trace_rays_indirect(true);
            let mut micromap_features = vk::PhysicalDeviceOpacityMicromapFeaturesEXT::default().micromap(true);
            let mut reorder_features = vk::PhysicalDeviceRayTracingInvocationReorderFeaturesNV::default().ray_tracing_invocation_reorder(true);
            if c.reorder_ext {
                reorder_features.s_type = vk::StructureType::from_raw(REORDER_EXT_FEATURES);
            }
            let mut mesh_features = vk::PhysicalDeviceMeshShaderFeaturesEXT::default().mesh_shader(true).task_shader(true);
            let mut rendering_features = vk::PhysicalDeviceDynamicRenderingFeatures::default().dynamic_rendering(true);
            let mut astc_hdr_features = vk::PhysicalDeviceTextureCompressionASTCHDRFeaturesEXT::default().texture_compression_astc_hdr(true);
            let mut ycbcr_features = vk::PhysicalDeviceSamplerYcbcrConversionFeatures::default().sampler_ycbcr_conversion(true);
            // All the device has: what it lacks of plain Vulkan is the rest (multisampled arrays,
            // NV12's plane views, comparison samplers in descriptors...).
            let mut portability_features = vk::PhysicalDevicePortabilitySubsetFeaturesKHR::default();
            if c.portability {
                i.get_physical_device_features2(self.physical, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut portability_features));
                portability_features.p_next = std::ptr::null_mut();
            }
            let mut float16_features = vk::PhysicalDeviceShaderFloat16Int8Features::default().shader_float16(true);
            let mut storage16_features = vk::PhysicalDevice16BitStorageFeatures::default()
                .storage_buffer16_bit_access(true)
                .uniform_and_storage_buffer16_bit_access(true)
                .storage_push_constant16(c.push_constant16)
                .storage_input_output16(c.input_output16);
            let mut memory_model_features = vk::PhysicalDeviceVulkanMemoryModelFeatures::default().vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
            let mut fault_features = vk::PhysicalDeviceFaultFeaturesEXT::default().device_fault(true);
            let mut atomic_int64_features = vk::PhysicalDeviceShaderAtomicInt64Features::default()
                .shader_buffer_int64_atomics(c.int64_atomics)
                .shader_shared_int64_atomics(c.int64_atomics_shared);
            let mut shading_rate_features = vk::PhysicalDeviceFragmentShadingRateFeaturesKHR::default().pipeline_fragment_shading_rate(true).attachment_fragment_shading_rate(c.shading_rate_image);
            let mut density_map_features = vk::PhysicalDeviceFragmentDensityMapFeaturesEXT::default().fragment_density_map(true).fragment_density_map_non_subsampled_images(c.density_map_plain);
            let mut features2 = vk::PhysicalDeviceFeatures2::default().features(features);
            if c.density_map {
                features2 = features2.push_next(&mut density_map_features);
            }
            let mut present_id_features = vk::PhysicalDevicePresentIdFeaturesKHR::default().present_id(true);
            let mut present_wait_features = vk::PhysicalDevicePresentWaitFeaturesKHR::default().present_wait(true);
            if c.present_wait {
                features2 = features2.push_next(&mut present_id_features).push_next(&mut present_wait_features);
            }
            if c.shading_rate {
                features2 = features2.push_next(&mut shading_rate_features);
            }
            if c.bindless {
                features2 = features2.push_next(&mut indexing_features).push_next(&mut mutable_features);
            }
            if c.timeline {
                features2 = features2.push_next(&mut timeline_features);
            }
            if c.raytracing {
                features2 = features2.push_next(&mut accel_features).push_next(&mut ray_query_features).push_next(&mut address_features);
            }
            if c.rt_pipeline {
                features2 = features2.push_next(&mut rt_pipeline_features);
            }
            if c.micromap {
                features2 = features2.push_next(&mut micromap_features);
            }
            let mut cluster_features = clusters::Switch::features(true);
            if c.clusters {
                features2 = features2.push_next(&mut cluster_features);
            }
            if c.reorder_ext || c.reorder_nv {
                features2 = features2.push_next(&mut reorder_features);
            }
            if c.mesh {
                features2 = features2.push_next(&mut mesh_features);
            }
            if c.dynamic_rendering {
                features2 = features2.push_next(&mut rendering_features);
            }
            if c.astc_hdr {
                features2 = features2.push_next(&mut astc_hdr_features);
            }
            if c.ycbcr {
                features2 = features2.push_next(&mut ycbcr_features);
            }
            let mut multiview_features = vk::PhysicalDeviceMultiviewFeatures::default().multiview(true);
            if c.multiview {
                features2 = features2.push_next(&mut multiview_features);
            }
            if c.portability {
                features2 = features2.push_next(&mut portability_features);
            }
            if c.shader_16bit {
                features2 = features2.push_next(&mut float16_features).push_next(&mut storage16_features);
            }
            if c.memory_model {
                features2 = features2.push_next(&mut memory_model_features);
            }
            if c.fault {
                features2 = features2.push_next(&mut fault_features);
            }
            if c.int64_atomics {
                features2 = features2.push_next(&mut atomic_int64_features);
            }
            let extensions: Vec<*const std::ffi::c_char> = c.extensions.iter().map(|e| e.as_ptr()).collect();
            let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).enabled_extension_names(&extensions);
            if c.bindless || c.timeline || c.raytracing || c.mesh || c.dynamic_rendering || c.astc_hdr || c.ycbcr || c.multiview || c.portability || c.shader_16bit || c.memory_model || c.fault || c.int64_atomics || c.shading_rate || c.density_map || c.present_wait {
                info = info.push_next(&mut features2);
            } else {
                info = info.enabled_features(&features);
            }
            let _devices = DEVICE_LIST.write().unwrap_or_else(|e| e.into_inner());
            i.create_device(self.physical, &info, None).map_err(|e| format!("Unable to create vulkan device: {e}"))
        }
    }

    /// The `Logical` over `device`, created with `chosen` and this device's plan: its queues
    /// with their pools, fences and timelines, the extension loaders, the limits. `owned`: this
    /// copy created `device` (it destroys it, and only it has breadcrumbs, D8); else `device`
    /// was adopted from another copy, whose queue lock `lock` is.
    unsafe fn finish_logical(&self, device: ash::Device, chosen: Chosen, owned: bool, lock: QueueLock) -> std::result::Result<Logical, String> {
        unsafe {
            let i = &self.instance.instance;
            let features = i.get_physical_device_features(self.physical);
            let mem_props = i.get_physical_device_memory_properties(self.physical);
            let families = i.get_physical_device_queue_family_properties(self.physical);
            let plan = &self.plan;
            let timestamps = chosen.timestamps;
            // The copy queue never refuses a texture copy for granularity: the selection only
            // puts it on a family with a (1,1,1) one (spec 2026-12-02-async-queues §6.2).
            if plan.copy != MAIN {
                let g = families[plan.queues[plan.copy].0 as usize].min_image_transfer_granularity;
                assert!((g.width, g.height, g.depth) == (1, 1, 1), "the copy queue's family has a transfer granularity of {g:?}");
            }
            // On a transfer-only family the query reset and copy are refused (spec §6.2).
            let copy_timestamps = timestamps && plan.copy != MAIN && {
                let f = FamilyInfo::of(&families[plan.queues[plan.copy].0 as usize]);
                !f.transfer_only() && families[plan.queues[plan.copy].0 as usize].timestamp_valid_bits > 0
            };
            let destroy_device = |device: &ash::Device| {
                if owned {
                    let _devices = DEVICE_LIST.write().unwrap_or_else(|e| e.into_inner());
                    device.destroy_device(None);
                }
            };
            let mut made: Vec<Queue> = Vec::with_capacity(plan.queues.len());
            for &(f, index) in &plan.queues {
                let made_queue = (|| -> std::result::Result<Queue, String> {
                    let queue = device.get_device_queue(f, index);
                    let pool = device
                        .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(f).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                        .map_err(|e| format!("unable to create vulkan Command Pool: {e}"))?;
                    let cmd = match device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)) {
                        Ok(c) => c[0],
                        Err(e) => {
                            device.destroy_command_pool(pool, None);
                            return Err(format!("unable to create vulkan Command Buffer: {e}"));
                        }
                    };
                    let fence = match device.create_fence(&vk::FenceCreateInfo::default(), None) {
                        Ok(f) => f,
                        Err(e) => {
                            device.destroy_command_pool(pool, None);
                            return Err(e.to_string());
                        }
                    };
                    // The main queue tolerates a failed timeline semaphore (synchronous
                    // submissions); an extra queue exists only with one.
                    let timeline = if chosen.timeline {
                        let mut ty = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE).initial_value(0);
                        match device.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None) {
                            Ok(s) => Some(s),
                            Err(e) if !made.is_empty() => {
                                device.destroy_fence(fence, None);
                                device.destroy_command_pool(pool, None);
                                return Err(format!("unable to create a vulkan timeline semaphore: {e}"));
                            }
                            Err(_) => None,
                        }
                    } else {
                        None
                    };
                    let info = FamilyInfo::of(&families[f as usize]);
                    let stages = info.stages();
                    let queue_timestamps = timestamps && !info.transfer_only() && families[f as usize].timestamp_valid_bits > 0;
                    Ok(Queue { queue, family: f, stages, timestamps: queue_timestamps, pool, cmd: Mutex::new(cmd), fence, timeline, inflight: Mutex::new(Inflight::default()), scratch_pool: Mutex::new(crate::scratch::Pool::new()), relay: Mutex::default(), barrier: OnceLock::new() })
                })();
                match made_queue {
                    Ok(q) => made.push(q),
                    Err(e) => {
                        for q in made {
                            device.destroy_fence(q.fence, None);
                            if let Some(t) = q.timeline {
                                device.destroy_semaphore(t, None);
                            }
                            device.destroy_command_pool(q.pool, None);
                        }
                        destroy_device(&device);
                        return Err(e);
                    }
                }
            }
            // An extra queue needs the main queue's timeline too (its waits name it).
            if made[MAIN].timeline.is_none() && made.len() > 1 {
                for q in made {
                    device.destroy_fence(q.fence, None);
                    if let Some(t) = q.timeline {
                        device.destroy_semaphore(t, None);
                    }
                    device.destroy_command_pool(q.pool, None);
                }
                destroy_device(&device);
                return Err("unable to create a vulkan timeline semaphore".into());
            }
            let in_use = plan.families();
            let concurrent = if in_use.len() > 1 { in_use.clone() } else { Vec::new() };
            let rt_handle = if chosen.rt_pipeline {
                let mut props = vk::PhysicalDeviceRayTracingPipelinePropertiesKHR::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
                i.get_physical_device_properties2(self.physical, &mut p2);
                (props.shader_group_handle_size, props.shader_group_handle_alignment, props.shader_group_base_alignment)
            } else {
                (0, 0, 0)
            };
            let micromap_levels = if chosen.micromap {
                let mut props = vk::PhysicalDeviceOpacityMicromapPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
                i.get_physical_device_properties2(self.physical, &mut p2);
                (props.max_opacity2_state_subdivision_level, props.max_opacity4_state_subdivision_level)
            } else {
                (0, 0)
            };
            let scratch_alignment = if chosen.raytracing {
                let mut props = vk::PhysicalDeviceAccelerationStructurePropertiesKHR::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
                i.get_physical_device_properties2(self.physical, &mut p2);
                props.min_acceleration_structure_scratch_offset_alignment as u64
            } else {
                0
            };
            let mesh_limits = if chosen.mesh {
                let mut m = vk::PhysicalDeviceMeshShaderPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m);
                i.get_physical_device_properties2(self.physical, &mut p2);
                let per_dimension = [0, 1, 2].map(|d| m.max_task_work_group_count[d].min(m.max_mesh_work_group_count[d]));
                Some(crate::MeshShaderLimits {
                    max_threads_per_group: m.max_task_work_group_invocations.min(m.max_mesh_work_group_invocations),
                    max_output_vertices: m.max_mesh_output_vertices,
                    max_output_primitives: m.max_mesh_output_primitives,
                    max_payload_size: m.max_task_payload_size,
                    max_groups_per_dimension: per_dimension,
                    max_groups_total: m.max_task_work_group_total_count.min(m.max_mesh_work_group_total_count),
                    indirect_count: chosen.draw_indirect_count,
                })
            } else {
                None
            };
            let device_limits = i.get_physical_device_properties(self.physical).limits;
            let accel = chosen.raytracing.then(|| ash::khr::acceleration_structure::Device::new(i, &device));
            let mutable_types = if chosen.bindless { mutable_types(&device, chosen.accel_update_after_bind) } else { BASE_MUTABLE_TYPES.to_vec() };
            let rt_pipeline = chosen.rt_pipeline.then(|| ash::khr::ray_tracing_pipeline::Device::new(i, &device));
            let clusters = if chosen.clusters { clusters::ClusterApi::load(i, self.physical, &device) } else { None };
            let micromap = chosen.micromap.then(|| (ash::ext::opacity_micromap::Device::new(i, &device), micromap_levels.0, micromap_levels.1));
            // VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER (1): the hint is acted on.
            let reorders = (chosen.reorder_ext || chosen.reorder_nv) && {
                let mut p = vk::PhysicalDeviceRayTracingInvocationReorderPropertiesNV::default();
                if chosen.reorder_ext {
                    p.s_type = vk::StructureType::from_raw(REORDER_EXT_PROPERTIES);
                }
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
                i.get_physical_device_properties2(self.physical, &mut p2);
                p.ray_tracing_invocation_reorder_reordering_hint.as_raw() == 1
            };
            let draw_indirect_count = chosen.draw_indirect_count.then(|| ash::khr::draw_indirect_count::Device::new(i, &device));
            let mesh = mesh_limits.map(|l| (ash::ext::mesh_shader::Device::new(i, &device), l));
            let dynamic = chosen.dynamic_rendering && !render_pass_objects_are_faster(i, self.physical);
            let dynamic_rendering = dynamic.then(|| ash::khr::dynamic_rendering::Device::new(i, &device));
            // The creator's choice decides (an adopter enabled nothing itself).
            let shading_rate = chosen.shading_rate.then(|| shading_rate_support(&self.instance, self.physical, dynamic)).flatten().map(|mut l| {
                l.image &= chosen.shading_rate_image;
                if !l.image {
                    l.image_tile_size = 0;
                }
                (ash::khr::fragment_shading_rate::Device::new(i, &device), l)
            });
            let present_wait = chosen.present_wait.then(|| ash::khr::present_wait::Device::new(i, &device));
            let density_map = chosen.density_map.then(|| {
                let mut p = vk::PhysicalDeviceFragmentDensityMapPropertiesEXT::default();
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
                i.get_physical_device_properties2(self.physical, &mut p2);
                let (min, max) = (p.min_fragment_density_texel_size, p.max_fragment_density_texel_size);
                crate::DensityMapLimits {
                    min_texel_size: (min.width.max(1), min.height.max(1)),
                    max_texel_size: (max.width.max(1), max.height.max(1)),
                    plain_targets: chosen.density_map_plain,
                }
            });
            let debug_utils = self.instance.debug_utils.then(|| ash::ext::debug_utils::Device::new(i, &device));
            // Breadcrumbs are the creator's (D8): an adopted device has none.
            let fault = (owned && chosen.fault).then(|| ash::ext::device_fault::Device::new(i, &device));
            let markers = match chosen.markers.filter(|_| owned) {
                // Buffers always have a HOST_VISIBLE | HOST_COHERENT memory type (the spec's
                // memoryTypeBits guarantee): only a failed allocation or mapping leaves no markers.
                Some(true) => Markers::amd(i, &device, &mem_props, &concurrent),
                Some(false) => Some(Markers::Nv { loader: ash::nv::device_diagnostic_checkpoints::Device::new(i, &device) }),
                None => None,
            };
            let video = chosen.video_family.filter(|_| chosen.video).map(|(f, n)| video::VideoQueue {
                queues: (0..n).map(|q| video::EncodeQueue { queue: device.get_device_queue(f, q), lock: Default::default() }).collect(),
                load: Mutex::new(vec![0; n as usize]),
                family: f,
                instance_fns: ash::khr::video_queue::Instance::new(&self.instance.entry, i),
                fns: ash::khr::video_queue::Device::new(i, &device),
                encode_fns: ash::khr::video_encode_queue::Device::new(i, &device),
            });
            let video_decode = chosen.decode_family.map(|f| video_decode::DecodeQueue {
                queue: device.get_device_queue(f.index, 0),
                family: f.index,
                lock: video.as_ref().filter(|v| v.family == f.index).map(|v| v.queues[0].lock.clone()).unwrap_or_default(),
                status: f.status,
                codecs: f.codecs,
                instance_fns: ash::khr::video_queue::Instance::new(&self.instance.entry, i),
                fns: ash::khr::video_queue::Device::new(i, &device),
                decode_fns: ash::khr::video_decode_queue::Device::new(i, &device),
            });
            // Not on another copy's device: that copy keeps the file.
            let (pipeline_cache, pipeline_cache_file) = if self.pipeline_cache && owned { open_pipeline_cache(i, self.physical, &device) } else { (vk::PipelineCache::null(), None) };
            let markers_alloc = matches!(markers, Some(Markers::Amd { .. }));
            // Our own lock gets one mutex per queue (the other copy's stays one for all): a present
            // or an idle wait on one queue leaves the others free.
            let lock = match lock {
                QueueLock::Own(_) => {
                    use vk::Handle;
                    let mut keys: Vec<u64> = made.iter().map(|q| q.queue.as_raw()).collect();
                    keys.extend(video.iter().flat_map(|v| &v.queues).map(|q| q.queue.as_raw()));
                    keys.extend(video_decode.iter().map(|v| v.queue.as_raw()));
                    QueueLock::per_queue(&keys)
                }
                foreign => foreign,
            };
            Ok(Logical {
                video,
                video_decode,
                pipeline_cache,
                transforms_pass: Mutex::new(None),
                pipeline_cache_file,
                device,
                instance: self.instance.clone(),
                physical: self.physical,
                queues: made,
                concurrent,
                copy_timestamps,
                queue_sparse: chosen.queue_sparse,
                mem_props,
                features,
                astc_hdr: chosen.astc_hdr,
                ycbcr: chosen.ycbcr,
                max_views: if chosen.multiview {
                    let mut m = vk::PhysicalDeviceMultiviewProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut m);
                    i.get_physical_device_properties2(self.physical, &mut p2);
                    m.max_multiview_view_count.min(16)
                } else {
                    0
                },
                view_reinterpretation: chosen.view_reinterpretation,
                max_anisotropy: device_limits.max_sampler_anisotropy,
                max_storage_buffer_range: device_limits.max_storage_buffer_range as u64,
                max_uniform_buffer_range: device_limits.max_uniform_buffer_range as u64,
                max_texel_buffer_elements: device_limits.max_texel_buffer_elements as u64,
                bindless: chosen.bindless,
                mutable_types,
                max_dynamic_uniform_buffers: device_limits.max_descriptor_set_uniform_buffers_dynamic,
                swapchain: chosen.swapchain,
                dmabuf_import: chosen.dmabuf_import,
                external_memory: chosen.external_memory,
                external_semaphore: chosen.external_semaphore,
                #[cfg(unix)]
                sync_fd: if chosen.external_semaphore { cross::sync_fd_features(i, self.physical) } else { Default::default() },
                exported: Default::default(),
                jobs: Default::default(),
                host_import_alignment: if chosen.external_memory_host {
                    let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
                    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
                    i.get_physical_device_properties2(self.physical, &mut props);
                    host.min_imported_host_pointer_alignment.max(1)
                } else {
                    0
                },
                raytracing: chosen.raytracing,
                accel,
                rt_pipeline,
                rt_handle,
                micromap,
                clusters,
                draw_indirect_count,
                scratch_alignment,
                mesh,
                shading_rate,
                density_map,
                present_wait,
                conservative_raster: chosen.conservative_raster,
                dynamic_rendering,
                shader_16bit: chosen.shader_16bit,
                timestamps,
                portability: chosen.portability,
                int64_atomics: chosen.int64_atomics,
                int64_atomics_shared: chosen.int64_atomics_shared,
                push_constant16: chosen.push_constant16,
                input_output16: chosen.input_output16,
                memory_model: chosen.memory_model || !owned,
                name: self.info.name.clone(),
                nvidia: self.info.vendor_id == 0x10de,
                reorder: if chosen.reorder_ext {
                    crate::shaders::reorder::Reorder::Ext
                } else if chosen.reorder_nv {
                    crate::shaders::reorder::Reorder::Nv
                } else {
                    crate::shaders::reorder::Reorder::None
                },
                reorders,
                hit_objects: (chosen.reorder_ext || chosen.reorder_nv) && !crate::shaders::hit_object::turned_off(),
                render_passes: Mutex::new(HashMap::new()),
                framebuffers: Mutex::new(HashMap::new()),
                debug_utils,
                markers,
                fault,
                name_lock: Mutex::new(()),
                validation: self.instance.debug,
                names_used: std::sync::atomic::AtomicBool::new(false),
                owned,
                queue_lock: lock,
                chosen,
                // The AMD marker buffer's memory.
                allocations: std::sync::atomic::AtomicU32::new(markers_alloc as u32),
                max_allocations: {
                    let cap = std::env::var("COMPUSHADY_VULKAN_MAX_ALLOCATIONS").ok().and_then(|v| v.parse::<u32>().ok());
                    cap.map_or(device_limits.max_memory_allocation_count, |c| c.min(device_limits.max_memory_allocation_count))
                },
                buffer_blocks: Mutex::new(suballoc::Suballocator::new()),
                // 256 MiB of the usual blocks, as the scratch pool keeps.
                compact_blocks: Mutex::new(suballoc::Suballocator::keeping(4)),
            })
        }
    }
}

/// The types every mutable descriptor can hold (bindless SRV/UAV slots, heap entries).
pub(crate) const BASE_MUTABLE_TYPES: [vk::DescriptorType; 6] = [
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::STORAGE_IMAGE,
];

/// The mutable descriptor types of a bindless device: `BASE_MUTABLE_TYPES`, plus
/// ACCELERATION_STRUCTURE_KHR when acceleration structures can be update-after-bind
/// (`accel_update_after_bind`) and the device takes them in a mutable list of an update-after-bind
/// layout (vkGetDescriptorSetLayoutSupport). NVIDIA does; RADV (Mesa 26) does not (plan
/// 2026-12-04-bindless-gaps, Task 1 findings).
fn mutable_types(device: &ash::Device, accel_update_after_bind: bool) -> Vec<vk::DescriptorType> {
    let mut types = BASE_MUTABLE_TYPES.to_vec();
    if !accel_update_after_bind {
        return types;
    }
    types.push(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR);
    let bindings = [vk::DescriptorSetLayoutBinding::default()
        .binding(crate::types::SPIRV_RESOURCE_HEAP_BINDING)
        .descriptor_type(vk::DescriptorType::MUTABLE_EXT)
        .descriptor_count(4096)
        .stage_flags(vk::ShaderStageFlags::ALL)];
    let flags = [vk::DescriptorBindingFlags::PARTIALLY_BOUND | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
    let lists = [vk::MutableDescriptorTypeListEXT::default().descriptor_types(&types)];
    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
    let mut mutable_info = vk::MutableDescriptorTypeCreateInfoEXT::default().mutable_descriptor_type_lists(&lists);
    let info = vk::DescriptorSetLayoutCreateInfo::default()
        .bindings(&bindings)
        .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
        .push_next(&mut flags_info)
        .push_next(&mut mutable_info);
    let mut support = vk::DescriptorSetLayoutSupport::default();
    unsafe { device.get_descriptor_set_layout_support(&info, &mut support) };
    let supported = support.supported != 0;
    if !supported {
        types.pop();
    }
    types
}

/// The Vulkan loader's list of devices: written while one is created or destroyed, read while an
/// object is named. The loader (1.3.280, on macOS) walks that list, every device of the process in
/// it, in vkSetDebugUtilsObjectNameEXT without a lock: naming an object while another thread
/// destroyed an unrelated device crashed in `loader_get_icd_and_device`. Vulkan allows both at once.
/// Always the last lock taken.
static DEVICE_LIST: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// Records the submit-time fix-ups into a command buffer of their own (see `Logical::submit_list`).
pub(crate) type Prefix<'a> = &'a mut dyn FnMut(&ash::Device, vk::CommandBuffer);

impl Logical {
    /// vkSetDebugUtilsObjectNameEXT (no-op without VK_EXT_debug_utils).
    pub(crate) fn name<H: vk::Handle + Copy>(&self, handle: H, label: &str) {
        let Some(du) = self.debug_utils.as_ref() else { return };
        if handle.as_raw() == 0 {
            return;
        }
        let name = std::ffi::CString::new(label.replace('\0', " ")).unwrap_or_default();
        self.set_name(du, handle, vk::DebugUtilsObjectNameInfoEXT::default().object_name(&name));
    }

    /// Remove the name of `handle` (a null name; no-op without VK_EXT_debug_utils).
    pub(crate) fn clear_name<H: vk::Handle + Copy>(&self, handle: H) {
        let Some(du) = self.debug_utils.as_ref() else { return };
        if handle.as_raw() == 0 {
            return;
        }
        self.set_name(du, handle, vk::DebugUtilsObjectNameInfoEXT::default());
    }

    fn set_name<H: vk::Handle>(&self, du: &ash::ext::debug_utils::Device, handle: H, info: vk::DebugUtilsObjectNameInfoEXT<'_>) {
        let _guard = self.name_lock.lock().unwrap_or_else(|e| e.into_inner());
        let _devices = DEVICE_LIST.read().unwrap_or_else(|e| e.into_inner());
        let _ = unsafe { du.set_debug_utils_object_name(&info.object_handle(handle)) };
    }

    /// Record with `f`, submit and wait (the KMS present path; everything else goes through
    /// command lists).
    #[cfg_attr(not(all(feature = "kms", target_os = "linux")), allow(dead_code))]
    fn submit(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let main = self.main();
        if main.timeline.is_some() {
            let value = self.submit_async(f)?;
            return self.wait_value(MAIN, value);
        }
        let cmd = main.cmd.lock().unwrap();
        unsafe {
            let d = &self.device;
            d.reset_command_buffer(*cmd, vk::CommandBufferResetFlags::empty()).map_err(vkerr)?;
            Self::record(d, *cmd, f)?;
            let cmds = [*cmd];
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let submitted = {
                let _q = self.queue_lock_for(main.queue);
                d.queue_submit(main.queue, &submit, main.fence)
            };
            submitted.map_err(submit_err)?;
            d.wait_for_fences(&[main.fence], true, u64::MAX).map_err(vkerr)?;
            d.reset_fences(&[main.fence]).map_err(vkerr)?;
        }
        Ok(())
    }

    /// Physical queue `q`.
    pub(crate) fn queue(&self, q: QueueIndex) -> &Queue {
        &self.queues[q]
    }

    /// The main queue: swapchains present from it, sparse bindings and synchronous internal
    /// work run on it.
    pub(crate) fn main(&self) -> &Queue {
        &self.queues[MAIN]
    }

    /// The queue lock around a call to `queue`: only that queue's own mutex on a device of ours,
    /// so a call blocking on one queue (a present until vsync, an idle wait) never holds up
    /// another queue's submissions; the whole lock on a device adopted from another copy.
    pub(crate) fn queue_lock_for(&self, queue: vk::Queue) -> crate::native::QueueGuard<'_> {
        use vk::Handle;
        self.queue_lock.hold_queue(queue.as_raw())
    }

    /// Begin, record with `f` between full memory barriers (consecutive operations and host
    /// reads always observe previous writes), end.
    unsafe fn record(d: &ash::Device, cmd: vk::CommandBuffer, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        unsafe {
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(vkerr)?;
            full_barrier(d, cmd);
            f(d, cmd);
            host_barrier(d, cmd);
            d.end_command_buffer(cmd).map_err(vkerr)?;
        }
        Ok(())
    }

    /// Features of `format` with optimal tiling.
    pub fn format_features(&self, format: vk::Format) -> vk::FormatFeatureFlags {
        unsafe { self.instance.instance.get_physical_device_format_properties(self.physical, format) }.optimal_tiling_features
    }

    /// Spec §5.2: optimal-tiling features of the format (of its planes for NV12 and P010). A family
    /// whose feature is not enabled reports nothing.
    pub fn format_caps(&self, format: Format) -> FormatCaps {
        let feature_on = match format {
            f if f.is_bc() => self.features.texture_compression_bc != 0,
            f if (0x1000..=0x1009).contains(&f.0) => self.features.texture_compression_etc2 != 0,
            f if (0x1100..=0x1136).contains(&f.0) && f.0 % 4 == 2 => self.astc_hdr,
            f if (0x1100..=0x1136).contains(&f.0) => self.features.texture_compression_astc_ldr != 0,
            Format::NV12 | Format::P010 => self.ycbcr && self.view_reinterpretation,
            _ => true,
        };
        let Some(vk) = format::vk_format(format).filter(|_| feature_on) else { return FormatCaps::default() };
        let read_without_format = self.features.shader_storage_image_read_without_format != 0;
        let caps_of = |f: vk::FormatFeatureFlags| FormatCaps {
            sampled: f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE),
            filterable: f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR),
            storage: f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE),
            storage_read_write: f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) && read_without_format,
            render: f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT),
            blend: f.contains(vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND),
            depth: f.contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT),
            copy: f.contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST),
        };
        let own = self.format_features(vk);
        if format.is_planar() {
            // Sampled and written through its plane views: both must allow it, and the
            // image must be creatable with MUTABLE_FORMAT | EXTENDED_USAGE for that usage.
            let [y, uv] = format::plane_formats(format).map(|f| caps_of(self.format_features(f)));
            let creatable = |usage| self.image_format_ok(vk, usage, vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE);
            let copy = own.contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST);
            let sampled = y.sampled && uv.sampled && creatable(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST);
            let storage = y.storage && uv.storage && creatable(vk::ImageUsageFlags::STORAGE);
            return FormatCaps { sampled, filterable: sampled && y.filterable && uv.filterable, storage, storage_read_write: storage && y.storage_read_write && uv.storage_read_write, copy: copy && sampled, ..Default::default() };
        }
        let mut caps = caps_of(own);
        if format.is_depth() {
            caps.storage = false;
            caps.storage_read_write = false;
        }
        caps
    }

    /// `vkGetPhysicalDeviceImageFormatProperties` accepts a 2D optimal image of `format`.
    pub fn image_format_ok(&self, format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags) -> bool {
        unsafe { self.instance.instance.get_physical_device_image_format_properties(self.physical, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage, flags) }.is_ok()
    }

    /// Record with `f` and submit without waiting; returns the timeline value signaled when the
    /// work completes. Without timeline semaphores it runs synchronously (value 0).
    #[cfg_attr(not(all(feature = "kms", target_os = "linux")), allow(dead_code))]
    fn submit_async(&self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<u64> {
        let main = self.main();
        let Some(timeline) = main.timeline else {
            self.submit(f)?;
            return Ok(0);
        };
        let _pool = main.cmd.lock().unwrap();
        let d = &self.device;
        let completed = unsafe { d.get_semaphore_counter_value(timeline) }.map_err(vkerr)?;
        let mut inflight = main.inflight.lock().unwrap();
        // Recycle command buffers whose work is done.
        let (done, still): (Vec<_>, Vec<_>) = inflight.pending.drain(..).partition(|(v, _)| *v <= completed);
        inflight.pending = still;
        inflight.free.extend(done.into_iter().map(|(_, c)| c));
        let cmd = match inflight.free.pop() {
            Some(c) => {
                unsafe { d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty()) }.map_err(vkerr)?;
                c
            }
            None => unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(main.pool).command_buffer_count(1)) }
                .map_err(vkerr)?[0],
        };
        if let Err(e) = unsafe { Self::record(d, cmd, f) } {
            inflight.free.push(cmd);
            return Err(e);
        }
        let value = inflight.value + 1;
        if let Err(e) = unsafe { self.submit_timeline(main, timeline, &[cmd], value, inflight.sparse_wait, &[]) } {
            inflight.free.push(cmd);
            return Err(submit_err(e));
        }
        inflight.value = value;
        inflight.sparse_wait = None;
        inflight.pending.push((value, cmd));
        Ok(value)
    }

    /// Move queue `q`'s list pools and buffers whose work completed out of flight.
    fn collect(&self, q: &Queue, inflight: &mut Inflight) {
        let completed = q.completed(&self.device);
        let (done, still): (Vec<_>, Vec<_>) = inflight.lists_pending.drain(..).partition(|(v, _)| *v <= completed);
        inflight.lists_pending = still;
        inflight.lists_free.extend(done.into_iter().map(|(_, p)| p));
        let (dead, alive): (Vec<_>, Vec<_>) = inflight.graveyard.drain(..).partition(|(v, _)| *v <= completed);
        inflight.graveyard = alive;
        for (_, h) in dead {
            unsafe { h.destroy(self) };
        }
        let (dead, alive): (Vec<_>, Vec<_>) = inflight.pools_dead.drain(..).partition(|(v, _)| *v <= completed);
        inflight.pools_dead = alive;
        for (_, pool) in dead {
            unsafe { self.device.destroy_command_pool(pool, None) };
        }
    }

    /// The pool of a new command list, its command buffer begun. A `reusable` list (spec
    /// 2026-12-02-reusable-command-lists §5.3) gets a pool of its own, without TRANSIENT, and its
    /// command buffer is begun with SIMULTANEOUS_USE: a recorded list executes again while
    /// earlier submissions of it run.
    /// For queue `q`, in a pool of its family.
    pub(crate) fn begin_list(&self, q: QueueIndex, reusable: bool) -> Result<ListPool> {
        let d = &self.device;
        let queue = self.queue(q);
        let reused = if reusable {
            None
        } else {
            let mut inflight = queue.inflight.lock().unwrap();
            self.collect(queue, &mut inflight);
            inflight.lists_free.pop()
        };
        let list = match reused {
            Some(p) => {
                if let Err(e) = unsafe { d.reset_command_pool(p.pool, vk::CommandPoolResetFlags::empty()) } {
                    self.release_list(q, p);
                    return Err(vkerr(e));
                }
                // A labelled list may have used the pool: its names would mislabel this one.
                if self.names_used.load(std::sync::atomic::Ordering::Relaxed) {
                    self.clear_name(p.cmd);
                    self.clear_name(p.prefix);
                }
                p
            }
            None => unsafe {
                let flags = if reusable { vk::CommandPoolCreateFlags::empty() } else { vk::CommandPoolCreateFlags::TRANSIENT };
                let info = vk::CommandPoolCreateInfo::default().queue_family_index(queue.family).flags(flags);
                let pool = d.create_command_pool(&info, None).map_err(vkerr)?;
                match d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(2)) {
                    Ok(c) => ListPool { pool, cmd: c[0], prefix: c[1] },
                    Err(e) => {
                        d.destroy_command_pool(pool, None);
                        return Err(vkerr(e));
                    }
                }
            },
        };
        let flags = if reusable { vk::CommandBufferUsageFlags::SIMULTANEOUS_USE } else { vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT };
        let begin = vk::CommandBufferBeginInfo::default().flags(flags);
        if let Err(e) = unsafe { d.begin_command_buffer(list.cmd, &begin) } {
            self.release_list(q, list);
            return Err(vkerr(e));
        }
        Ok(list)
    }

    /// The pool of a list of queue `q` dropped unsubmitted (reset when it is reused).
    pub(crate) fn release_list(&self, q: QueueIndex, list: ListPool) {
        self.queue(q).inflight.lock().unwrap().lists_free.push(list);
    }

    /// End `list` with the host-visibility barrier and submit it after `prefix`, recorded in a
    /// command buffer of its own that runs first in the same `vkQueueSubmit`. Returns the
    /// timeline value signaled when the work completes; without timeline semaphores it waits
    /// (value 0). On queue `q`, whose timeline the value is of.
    /// It waits on the GPU for `waits` (other queues' timeline values, spec
    /// 2026-12-02-async-queues §4.2) before it runs.
    pub(crate) fn submit_list(&self, q: QueueIndex, list: ListPool, prefix: Option<Prefix<'_>>, waits: &[super::Wait]) -> Result<u64> {
        let d = &self.device;
        let queue = self.queue(q);
        let with_prefix = prefix.is_some();
        let recorded = unsafe {
            (|| -> Result<()> {
                if let Some(prefix) = prefix {
                    d.begin_command_buffer(list.prefix, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                        .map_err(vkerr)?;
                    prefix(d, list.prefix);
                    d.end_command_buffer(list.prefix).map_err(vkerr)?;
                }
                host_barrier(d, list.cmd);
                d.end_command_buffer(list.cmd).map_err(vkerr)
            })()
        };
        if let Err(e) = recorded {
            self.release_list(q, list);
            return Err(e);
        }
        let cmds: Vec<vk::CommandBuffer> = if with_prefix { vec![list.prefix, list.cmd] } else { vec![list.cmd] };
        // The queue's mutex guards it.
        let _queue = queue.lock_cmd();
        let mut inflight = queue.inflight.lock().unwrap();
        let Some(timeline) = queue.timeline else {
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let submitted = {
                let _q = self.queue_lock_for(queue.queue);
                unsafe { d.queue_submit(queue.queue, &submit, queue.fence) }
            };
            let r = unsafe {
                submitted
                    .map_err(submit_err)
                    .and_then(|_| d.wait_for_fences(&[queue.fence], true, u64::MAX).map_err(vkerr))
                    .and_then(|_| d.reset_fences(&[queue.fence]).map_err(vkerr))
            };
            inflight.lists_free.push(list);
            return r.map(|_| 0);
        };
        let value = inflight.value + 1;
        if let Err(e) = unsafe { self.submit_timeline(queue, timeline, &cmds, value, inflight.sparse_wait, waits) } {
            inflight.lists_free.push(list);
            return Err(submit_err(e));
        }
        inflight.value = value;
        inflight.sparse_wait = None;
        // Recycled by the next `begin_list` (one query of the timeline per list, not two).
        inflight.lists_pending.push((value, list));
        Ok(value)
    }

    /// End a recorded list's command buffer with the host-visibility barrier, as `submit_list`
    /// does, for `submit_body` to submit many times.
    pub(crate) fn end_body(&self, list: &ListPool) -> Result<()> {
        unsafe {
            host_barrier(&self.device, list.cmd);
            self.device.end_command_buffer(list.cmd).map_err(vkerr)
        }
    }

    /// Submit a recorded list's ended command buffer `body` again (spec
    /// 2026-12-02-reusable-command-lists §5.3), after `prefix`, recorded into a command buffer of
    /// the device's resettable pool (`submit_async`'s, recycled once its timeline value is
    /// reached), in one `vkQueueSubmit` that waits for pending sparse bindings and signals the
    /// timeline. Returns the timeline value; without timeline semaphores it waits (value 0). On
    /// queue `q`, whose timeline the value is of (the prefix comes from its family's pool),
    /// after `waits` (as `submit_list`).
    pub(crate) fn submit_body(&self, q: QueueIndex, body: vk::CommandBuffer, prefix: Option<Prefix<'_>>, waits: &[super::Wait]) -> Result<u64> {
        let d = &self.device;
        let queue = self.queue(q);
        // The queue's mutex guards it and its command pool.
        let _queue = queue.lock_cmd();
        let mut inflight = queue.inflight.lock().unwrap();
        let prefix_cmd = match prefix {
            Some(prefix) => {
                let completed = match queue.timeline {
                    Some(t) => unsafe { d.get_semaphore_counter_value(t) }.map_err(vkerr)?,
                    None => u64::MAX,
                };
                let (done, still): (Vec<_>, Vec<_>) = inflight.pending.drain(..).partition(|(v, _)| *v <= completed);
                inflight.pending = still;
                inflight.free.extend(done.into_iter().map(|(_, c)| c));
                let cmd = match inflight.free.pop() {
                    Some(c) => c,
                    None => unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(queue.pool).command_buffer_count(1)) }
                        .map_err(vkerr)?[0],
                };
                let recorded = unsafe {
                    (|| -> Result<()> {
                        d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(vkerr)?;
                        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
                        prefix(d, cmd);
                        d.end_command_buffer(cmd).map_err(vkerr)
                    })()
                };
                if let Err(e) = recorded {
                    inflight.free.push(cmd);
                    return Err(e);
                }
                Some(cmd)
            }
            None => None,
        };
        let cmds: Vec<vk::CommandBuffer> = prefix_cmd.into_iter().chain([body]).collect();
        let Some(timeline) = queue.timeline else {
            let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
            let submitted = {
                let _q = self.queue_lock_for(queue.queue);
                unsafe { d.queue_submit(queue.queue, &submit, queue.fence) }
            };
            let r = unsafe {
                submitted
                    .map_err(submit_err)
                    .and_then(|_| d.wait_for_fences(&[queue.fence], true, u64::MAX).map_err(vkerr))
                    .and_then(|_| d.reset_fences(&[queue.fence]).map_err(vkerr))
            };
            inflight.free.extend(prefix_cmd);
            return r.map(|_| 0);
        };
        let value = inflight.value + 1;
        if let Err(e) = unsafe { self.submit_timeline(queue, timeline, &cmds, value, inflight.sparse_wait, waits) } {
            inflight.free.extend(prefix_cmd);
            return Err(submit_err(e));
        }
        inflight.value = value;
        inflight.sparse_wait = None;
        inflight.pending.extend(prefix_cmd.map(|c| (value, c)));
        Ok(value)
    }

    /// Destroy a dropped recorded list's pool (and its command buffers) once the work of queue
    /// `q`'s timeline value `value`, its last submission, is done (0: never submitted).
    pub(crate) fn release_body(&self, q: QueueIndex, list: ListPool, value: u64) {
        let queue = self.queue(q);
        let mut inflight = queue.inflight.lock().unwrap();
        inflight.pools_dead.push((value, list.pool));
        self.collect(queue, &mut inflight);
    }

    /// Destroy `buffers` once the work of queue `q`'s timeline value `value` is done.
    pub(crate) fn retire(&self, q: QueueIndex, value: u64, buffers: Vec<raytracing::RawBuffer>) {
        let queue = self.queue(q);
        let mut inflight = queue.inflight.lock().unwrap();
        inflight.graveyard.extend(buffers.into_iter().map(|b| (value, b.into_raw())));
        self.collect(queue, &mut inflight);
    }

    /// Sparse binding ordered after the work already submitted and before the work submitted
    /// later (through the timeline); returns its timeline value. Without timeline semaphores
    /// it runs synchronously (value 0).
    pub fn bind_sparse_async(&self, buffer_binds: &[vk::SparseBufferMemoryBindInfo<'_>], image_binds: &[vk::SparseImageMemoryBindInfo<'_>]) -> Result<u64> {
        let main = self.main();
        let _pool = main.cmd.lock().unwrap();
        let d = &self.device;
        let Some(timeline) = main.timeline else {
            let info = [vk::BindSparseInfo::default().buffer_binds(buffer_binds).image_binds(image_binds)];
            unsafe {
                let bound = {
                    let _q = self.queue_lock_for(main.queue);
                    d.queue_bind_sparse(main.queue, &info, main.fence)
                };
                bound.map_err(vkerr)?;
                d.wait_for_fences(&[main.fence], true, u64::MAX).map_err(vkerr)?;
                d.reset_fences(&[main.fence]).map_err(vkerr)?;
            }
            return Ok(0);
        };
        let mut inflight = main.inflight.lock().unwrap();
        let value = inflight.value + 1;
        let wait_values = [inflight.value];
        let signal_values = [value];
        let semaphores = [timeline];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wait_values).signal_semaphore_values(&signal_values);
        let info = [vk::BindSparseInfo::default()
            .wait_semaphores(&semaphores)
            .buffer_binds(buffer_binds)
            .image_binds(image_binds)
            .signal_semaphores(&semaphores)
            .push_next(&mut timeline_info)];
        let bound = {
            let _q = self.queue_lock_for(main.queue);
            unsafe { d.queue_bind_sparse(main.queue, &info, vk::Fence::null()) }
        };
        bound.map_err(|e| Error::Backend(format!("unable to bind sparse memory: {e}")))?;
        inflight.value = value;
        inflight.sparse_wait = Some(value);
        Ok(value)
    }

    /// A scratch chunk of `size` bytes for a list of queue `q`: a free one whose list is done,
    /// else a new buffer.
    pub(crate) fn take_scratch(self: &Arc<Self>, q: QueueIndex, size: u64) -> Result<raytracing::ScratchChunk> {
        let pooled = self.queue(q).scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).take(size, |&v| self.value_done(q, v));
        match pooled {
            Some(c) => Ok(c),
            None => raytracing::ScratchChunk::new(self, size),
        }
    }

    /// The chunks of a list of queue `q`, free once its timeline value `value` is reached (0:
    /// never submitted).
    pub(crate) fn give_back_scratch(&self, q: QueueIndex, chunks: Vec<(u64, raytracing::ScratchChunk)>, value: u64) {
        let dropped = self.queue(q).scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).give_back(chunks, value, |&v| self.value_done(q, v));
        for c in dropped {
            unsafe { c.handles.destroy(self) };
        }
    }

    /// Destroy the free scratch chunks whose lists are done, and the empty blocks kept for BLASes
    /// to be compacted: their bytes.
    pub(crate) fn trim_scratch(&self) -> u64 {
        let mut bytes = 0;
        for q in 0..self.queues.len() {
            let (chunks, n) = self.queue(q).scratch_pool.lock().unwrap_or_else(|e| e.into_inner()).trim(|&v| self.value_done(q, v));
            for c in chunks {
                unsafe { c.handles.destroy(self) };
            }
            bytes += n;
        }
        for (b, n) in self.compact_blocks.lock().unwrap_or_else(|e| e.into_inner()).trim() {
            unsafe { self.free_memory(b.memory) };
            bytes += n;
        }
        bytes
    }

    /// Queue `q`'s timeline value (`u64::MAX` without timeline semaphores).
    pub fn completed(&self, q: QueueIndex) -> u64 {
        self.queues.get(q).map_or(0, |queue| queue.completed(&self.device))
    }

    pub fn value_done(&self, q: QueueIndex, value: u64) -> bool {
        match self.queue(q).timeline {
            Some(t) => unsafe { self.device.get_semaphore_counter_value(t) }.is_ok_and(|v| v >= value),
            None => true,
        }
    }

    /// Whether every queue passed `stamp`.
    pub fn stamp_done(&self, stamp: &Stamp) -> bool {
        crate::stamps::stamp_done(stamp, |q| self.completed(q))
    }

    pub fn wait_value(&self, q: QueueIndex, value: u64) -> Result<()> {
        let Some(t) = self.queue(q).timeline else { return Ok(()) };
        // Reached already (`Fence::wait` polls first): no wait call. A lost device fails the
        // query, and the wait reports it.
        if self.value_done(q, value) {
            return Ok(());
        }
        let semaphores = [t];
        let values = [value];
        let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
        unsafe { self.device.wait_semaphores(&info, u64::MAX) }.map_err(lost_or("waiting for the GPU"))
    }

    /// Wait for the work stamped `stamp` (a value per queue).
    pub fn wait_stamp(&self, stamp: &Stamp) -> Result<()> {
        for (q, &value) in stamp.iter().enumerate() {
            if value != 0 {
                self.wait_value(q, value)?;
            }
        }
        Ok(())
    }

    /// The driver reports the device lost, through any queue's timeline semaphore (never without
    /// them).
    pub(crate) fn driver_lost(&self) -> bool {
        self.queues.iter().filter_map(|q| q.timeline).any(|t| unsafe { self.device.get_semaphore_counter_value(t) } == Err(vk::Result::ERROR_DEVICE_LOST))
    }

    /// vkQueueWaitIdle (the caller holds the queue and the queue lock), but not on a lost device:
    /// there is nothing to wait for, and the validation layer (1.3.280) crashes in queue calls
    /// made after any call returned VK_ERROR_DEVICE_LOST.
    pub(crate) unsafe fn queue_idle(&self, queue: vk::Queue) {
        if !self.driver_lost() {
            // Not `device.queue_wait_idle` elsewhere: see above.
            let _ = unsafe { self.device.queue_wait_idle(queue) }; // the caller's queue_lock_for(queue)
        }
    }

    /// vkQueueWaitIdle on the main queue, with its external synchronization (swapchains and
    /// KMS, which only the main queue uses).
    pub fn wait_idle(&self) {
        let _queue = self.main().cmd.lock().unwrap();
        let _q = self.queue_lock_for(self.main().queue);
        unsafe {
            self.queue_idle(self.main().queue);
        }
    }

    /// vkQueueWaitIdle on every queue, with their external synchronization (spec
    /// 2026-12-02-async-queues §4.4: what destructors wait for, as an object last used on any
    /// queue may go with its fence). Never under the core's device state lock. The queues'
    /// mutexes are taken one at a time, in index order (spec §4.9).
    ///
    /// A queue waiting for a shared fence that has not reached its value is waited for only up
    /// to the work submitted before that wait: what follows cannot start before the fence is
    /// signaled, maybe by this thread once the destructor returns (vkQueueWaitIdle there was a
    /// deadlock), and the objects that work uses are kept alive by its own fence.
    pub fn wait_idle_all(&self) {
        for q in &self.queues {
            let _queue = q.cmd.lock().unwrap();
            let before = {
                let mut inflight = q.inflight.lock().unwrap();
                inflight.external.retain(|&(_, fence, value)| unsafe { self.device.get_semaphore_counter_value(fence) }.is_ok_and(|v| v < value));
                inflight.external.first().map(|&(batch, _, _)| batch - 1)
            };
            match (before, q.timeline) {
                (Some(value), Some(timeline)) => {
                    let semaphores = [timeline];
                    let values = [value];
                    let info = vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values);
                    let _ = unsafe { self.device.wait_semaphores(&info, u64::MAX) };
                }
                _ => {
                    let _q = self.queue_lock_for(q.queue);
                    unsafe {
                        self.queue_idle(q.queue);
                    }
                }
            }
        }
    }

    /// vkQueueWaitIdle on every queue, shared-fence waits or not, then `fence` is forgotten by
    /// the queues: what a shared fence's destructor waits for before destroying the semaphore
    /// pending batches may still wait for or signal.
    pub(crate) fn wait_idle_all_for(&self, fence: vk::Semaphore) {
        for q in &self.queues {
            let _queue = q.cmd.lock().unwrap();
            {
                let _q = self.queue_lock_for(q.queue);
                unsafe {
                    self.queue_idle(q.queue);
                }
            }
            q.inflight.lock().unwrap().external.retain(|&(_, f, _)| f != fence);
        }
    }

    /// The families buffers and images are shared across (`sharing`): empty with one family.
    pub(crate) fn concurrent(&self) -> &[u32] {
        &self.concurrent
    }

    /// vkQueueSubmit of `cmds` on `queue` (whose mutex the caller holds), signalling `value` on
    /// its `timeline`, after the pending sparse binding of its own timeline and after `waits`,
    /// other queues' timeline values (spec 2026-12-02-async-queues §4.2, §6.2): through
    /// `TimelineSemaphoreSubmitInfo`, every wait at ALL_COMMANDS.
    unsafe fn submit_timeline(
        &self,
        queue: &Queue,
        timeline: vk::Semaphore,
        cmds: &[vk::CommandBuffer],
        value: u64,
        sparse_wait: Option<u64>,
        waits: &[super::Wait],
    ) -> std::result::Result<(), vk::Result> {
        let signal_values = [value];
        let mut wait_values: Vec<u64> = Vec::with_capacity(waits.len() + 1);
        let mut wait_semaphores: Vec<vk::Semaphore> = Vec::with_capacity(waits.len() + 1);
        if let Some(v) = sparse_wait {
            wait_values.push(v);
            wait_semaphores.push(timeline);
        }
        for &(q, v) in waits {
            // Every queue has a timeline once there are several (`create_logical`).
            if let Some(t) = self.queues.get(q).and_then(|other| other.timeline) {
                wait_values.push(v);
                wait_semaphores.push(t);
            }
        }
        let wait_stages = vec![vk::PipelineStageFlags::ALL_COMMANDS; wait_values.len()];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values).wait_semaphore_values(&wait_values);
        let semaphores = [timeline];
        let submit = [vk::SubmitInfo::default()
            .command_buffers(cmds)
            .signal_semaphores(&semaphores)
            .wait_semaphores(&wait_semaphores)
            .wait_dst_stage_mask(&wait_stages)
            .push_next(&mut timeline_info)];
        // As `queue_idle`: the layer crashes on a lost device. Without it the submission reports
        // the loss itself, and costs no query.
        if self.validation && self.driver_lost() {
            return Err(vk::Result::ERROR_DEVICE_LOST);
        }
        let _q = self.queue_lock_for(queue.queue);
        unsafe { self.device.queue_submit(queue.queue, &submit, vk::Fence::null()) }
    }

    /// `vkAllocateMemory`, counted: every allocation of this copy goes through here, and fails
    /// with `ERROR_TOO_MANY_OBJECTS` past `max_allocations` (drivers may crash or misbehave
    /// past `maxMemoryAllocationCount` instead of failing).
    pub(crate) fn allocate_memory(&self, info: &vk::MemoryAllocateInfo<'_>) -> std::result::Result<vk::DeviceMemory, vk::Result> {
        use std::sync::atomic::Ordering;
        if self.allocations.fetch_add(1, Ordering::Relaxed) >= self.max_allocations {
            self.allocations.fetch_sub(1, Ordering::Relaxed);
            log::warn!("compushady: the device allows {} live VkDeviceMemory allocations, all in use", self.max_allocations);
            return Err(vk::Result::ERROR_TOO_MANY_OBJECTS);
        }
        let memory = unsafe { self.device.allocate_memory(info, None) };
        if memory.is_err() {
            self.allocations.fetch_sub(1, Ordering::Relaxed);
        }
        memory
    }

    /// `vkFreeMemory` of memory from `allocate_memory`.
    pub(crate) unsafe fn free_memory(&self, memory: vk::DeviceMemory) {
        if memory != vk::DeviceMemory::null() {
            unsafe { self.device.free_memory(memory, None) };
            self.allocations.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// `VkDeviceMemory` objects alive (`allocate_memory`).
    pub(crate) fn live_allocations(&self) -> u32 {
        self.allocations.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The size of a new `buffer_blocks` block of memory type `index`: 64 MiB, or a sixteenth
    /// of a smaller heap (a 256 MiB BAR gets 16 MiB blocks, other processes use it too).
    pub(crate) fn block_size(&self, index: u32) -> u64 {
        let heap = self.mem_props.memory_heaps[self.mem_props.memory_types[index as usize].heap_index as usize].size;
        (heap / 16).clamp(1 << 20, 64 << 20)
    }

    /// Give a range of `blocks` (`buffer_blocks` or `compact_blocks`) back, freeing its block once
    /// empty.
    pub(crate) fn free_block_range(&self, blocks: &Mutex<suballoc::Suballocator<BlockMemory>>, a: &suballoc::Allocation) {
        let empty = blocks.lock().unwrap_or_else(|e| e.into_inner()).free(a);
        if let Some(b) = empty {
            unsafe { self.free_memory(b.memory) };
        }
    }

    pub fn memory_type(&self, bits: u32, heap_type: HeapType) -> Result<u32> {
        self.memory_types(bits, heap_type).first().copied().ok_or_else(|| Error::Backend("no compatible vulkan memory type".into()))
    }

    /// The memory types to try for `heap_type`, best first. Only uploads have more than one:
    /// host-visible VRAM (the PCIe BAR, or all of VRAM with resizable BAR) comes first, so the
    /// GPU reads uploaded data at VRAM speed instead of over the bus, while CPU writes cost
    /// the same; system memory follows, for when that heap is missing or full.
    pub fn memory_types(&self, bits: u32, heap_type: HeapType) -> Vec<u32> {
        use vk::MemoryPropertyFlags as F;
        let (wanted, all): (&[F], bool) = match heap_type {
            HeapType::Default => (&[F::DEVICE_LOCAL, F::empty()], false),
            HeapType::Upload => (&[F::DEVICE_LOCAL | F::HOST_VISIBLE | F::HOST_COHERENT, F::HOST_VISIBLE | F::HOST_COHERENT], true),
            HeapType::Readback => (&[F::HOST_VISIBLE | F::HOST_COHERENT | F::HOST_CACHED, F::HOST_VISIBLE | F::HOST_COHERENT], false),
        };
        let types = &self.mem_props.memory_types[..self.mem_props.memory_type_count as usize];
        let mut out = Vec::new();
        for flags in wanted {
            if let Some(i) = types.iter().enumerate().position(|(i, t)| bits & (1 << i) != 0 && t.property_flags.contains(*flags)) {
                if !out.contains(&(i as u32)) {
                    out.push(i as u32);
                }
                if !all {
                    break;
                }
            }
        }
        out
    }
}

/// An occlusion or pipeline statistics query pool.
pub(crate) struct VulkanQueries {
    logical: Arc<Logical>,
    pub(crate) pool: vk::QueryPool,
    pub(crate) kind: crate::QueryKind,
    /// Occlusion queries count samples (`occlusionQueryPrecise`).
    pub(crate) precise: bool,
}

impl Drop for VulkanQueries {
    fn drop(&mut self) {
        // Lists and fences keep this object alive until their work is done.
        unsafe { self.logical.device.destroy_query_pool(self.pool, None) };
    }
}

impl super::QueriesImpl for VulkanQueries {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.pool, label);
    }
}

/// A timestamp query pool.
pub(crate) struct VulkanTimestamps {
    logical: Arc<Logical>,
    pub(crate) pool: vk::QueryPool,
}

impl Drop for VulkanTimestamps {
    fn drop(&mut self) {
        // Lists and fences keep this object alive until their work is done.
        unsafe { self.logical.device.destroy_query_pool(self.pool, None) };
    }
}

impl super::TimestampsImpl for VulkanTimestamps {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn set_label(&self, label: &str) {
        self.logical.name(self.pool, label);
    }
}

/// Completion of an asynchronous Vulkan submission (a timeline semaphore value).
pub(crate) struct VulkanFence {
    pub logical: Arc<Logical>,
    /// The queue whose timeline `value` is of.
    pub queue: QueueIndex,
    pub value: u64,
    /// Buffers the work reads (TLAS instances, BLAS scratch), freed after it completes.
    pub keep: Vec<raytracing::RawBuffer>,
    /// The list's AMD marker ticket and this submission's number: its end marker is checked
    /// when a wait succeeds.
    pub marker: Option<(u32, u64)>,
}

impl Drop for VulkanFence {
    fn drop(&mut self) {
        // A fence dropped before its work completed: the logical device frees them later.
        if !self.keep.is_empty() && !self.logical.value_done(self.queue, self.value) {
            self.logical.retire(self.queue, self.value, std::mem::take(&mut self.keep));
        }
    }
}

impl super::FenceImpl for VulkanFence {
    fn is_done(&self) -> bool {
        self.logical.value_done(self.queue, self.value)
    }
    fn point(&self) -> Option<(QueueIndex, u64)> {
        // 0: a device without timeline semaphores (the work completed in the submit).
        (self.value != 0).then_some((self.queue, self.value))
    }
    fn wait(&self) -> Result<()> {
        self.logical.wait_value(self.queue, self.value)?;
        // amdgpu's per-queue reset completes the hung list's fence, and RADV reports no loss
        // (it fails the next submission): only the end marker tells (breadcrumbs on).
        match (&self.logical.markers, self.marker) {
            (Some(m), Some((ticket, n))) if m.ended(ticket, n) == Some(false) => Err(Error::DeviceLost { reason: RESET_REASON.into(), report: None }),
            _ => Ok(()),
        }
    }
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }
}

pub(crate) unsafe fn full_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
}

/// Make every write visible to the host and to later work (the end of every submission).
unsafe fn host_barrier(d: &ash::Device, cmd: vk::CommandBuffer) {
    let host = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ | vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        d.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[host],
            &[],
            &[],
        )
    };
}

pub(crate) fn vkerr(e: vk::Result) -> Error {
    if e == vk::Result::ERROR_DEVICE_LOST {
        return Error::DeviceLost { reason: "VK_ERROR_DEVICE_LOST".into(), report: None };
    }
    Error::Backend(format!("vulkan error: {e}"))
}

/// A failed call: the loss on `ERROR_DEVICE_LOST`, else a backend error naming what failed.
pub(crate) fn lost_or(what: &str) -> impl FnOnce(vk::Result) -> Error + '_ {
    move |e| if e == vk::Result::ERROR_DEVICE_LOST { vkerr(e) } else { Error::Backend(format!("{what}: {e}")) }
}

/// VK_EXT_device_fault's report: the first faulting address and the text for `details`
/// (`None` when the query fails). Only on a device the driver reports lost.
unsafe fn fault_info(device: &ash::Device, fault: &ash::ext::device_fault::Device) -> Option<(Option<u64>, String)> {
    let f = fault.fp().get_device_fault_info_ext;
    let mut counts = vk::DeviceFaultCountsEXT::default();
    if unsafe { f(device.handle(), &mut counts, std::ptr::null_mut()) } != vk::Result::SUCCESS {
        return None;
    }
    let mut addresses = vec![vk::DeviceFaultAddressInfoEXT::default(); counts.address_info_count as usize];
    let mut vendors = vec![vk::DeviceFaultVendorInfoEXT::default(); counts.vendor_info_count as usize];
    // No vendor binary: it is a crash dump for vendor tools, not text.
    counts.vendor_binary_size = 0;
    let mut fi = vk::DeviceFaultInfoEXT { p_address_infos: addresses.as_mut_ptr(), p_vendor_infos: vendors.as_mut_ptr(), ..Default::default() };
    let r = unsafe { f(device.handle(), &mut counts, &mut fi) };
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return None;
    }
    addresses.truncate(counts.address_info_count as usize);
    vendors.truncate(counts.vendor_info_count as usize);
    let text = |c: &[std::ffi::c_char]| unsafe { CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
    Some((
        // The faulting access, not an instruction pointer (review of Task 8, Minor 5).
        addresses
            .iter()
            .find(|a| matches!(a.address_type, vk::DeviceFaultAddressTypeEXT::READ_INVALID | vk::DeviceFaultAddressTypeEXT::WRITE_INVALID | vk::DeviceFaultAddressTypeEXT::EXECUTE_INVALID))
            .map(|a| a.reported_address),
        format!(
            "VK_EXT_device_fault: {}\naddresses: {:?}\nvendor: {:?}",
            text(&fi.description),
            addresses.iter().map(|a| (a.address_type, a.reported_address, a.address_precision)).collect::<Vec<_>>(),
            vendors.iter().map(|v| (text(&v.description), v.vendor_fault_code, v.vendor_fault_data)).collect::<Vec<_>>()
        ),
    ))
}

/// A failed vkQueueSubmit: the loss, or a backend error.
fn submit_err(e: vk::Result) -> Error {
    lost_or("unable to submit to Queue")(e)
}

impl Drop for Logical {
    fn drop(&mut self) {
        // Of an adopted device. Before the driver lock: they may wait for a CPU signal.
        self.jobs.wait();
        let _driver = crate::backend::driver_lock();
        unsafe {
            if self.owned {
                // Adopters are gone (D15): every queue is this copy's to wait on.
                if !self.driver_lost() {
                    let _ = self.device.device_wait_idle();
                }
            } else {
                // Another copy's device (spec 2026-12-08-native-adopt): only this copy's own
                // submissions, through its timelines. vkDeviceWaitIdle would wait for the other
                // copy's work too, and needs every queue externally synchronized. Without
                // timelines every submission already waited.
                for q in &self.queues {
                    let value = q.inflight.lock().unwrap_or_else(|e| e.into_inner()).value;
                    if let Some(t) = q.timeline.filter(|_| value > 0) {
                        let semaphores = [t];
                        let values = [value];
                        let _ = self.device.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&semaphores).values(&values), u64::MAX);
                    }
                }
            }
            let mut dead_buffers = Vec::new();
            for q in &mut self.queues {
                let inflight = std::mem::take(&mut *q.inflight.lock().unwrap());
                dead_buffers.extend(inflight.graveyard.into_iter().map(|(_, h)| h));
                dead_buffers.extend(q.scratch_pool.get_mut().unwrap_or_else(|e| e.into_inner()).drain().into_iter().map(|c| c.handles));
                for p in inflight.lists_free.into_iter().chain(inflight.lists_pending.into_iter().map(|(_, p)| p)) {
                    self.device.destroy_command_pool(p.pool, None);
                }
                for (_, pool) in inflight.pools_dead {
                    self.device.destroy_command_pool(pool, None);
                }
                // No relay is left to signal one: each holds this `Logical`, or was waited for (`jobs`).
                for r in inflight.retired {
                    self.device.destroy_semaphore(r.semaphore, None);
                }
            }
            for h in dead_buffers {
                h.destroy(self);
            }
            for (_, f) in self.framebuffers.get_mut().unwrap().drain() {
                self.device.destroy_framebuffer(f, None);
            }
            for (_, p) in self.render_passes.get_mut().unwrap().drain() {
                self.device.destroy_render_pass(p, None);
            }
            if let Some((layout, pipeline)) = self.transforms_pass.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
                self.device.destroy_pipeline(pipeline, None);
                self.device.destroy_pipeline_layout(layout, None);
            }
            for q in &self.queues {
                self.device.destroy_fence(q.fence, None);
                if let Some(t) = q.timeline {
                    self.device.destroy_semaphore(t, None);
                }
                self.device.destroy_command_pool(q.pool, None);
            }
            if let Some(Markers::Amd { buffer, memory, .. }) = &self.markers {
                self.device.destroy_buffer(*buffer, None);
                self.device.free_memory(*memory, None);
            }
            // The kept empty blocks (`suballoc`), and blocks of buffers still alive (leaked).
            let blocks = self.buffer_blocks.get_mut().unwrap_or_else(|e| e.into_inner()).drain();
            for b in blocks.into_iter().chain(self.compact_blocks.get_mut().unwrap_or_else(|e| e.into_inner()).drain()) {
                self.device.free_memory(b.memory, None);
            }
            if self.pipeline_cache != vk::PipelineCache::null() {
                self.save_pipeline_cache();
                self.device.destroy_pipeline_cache(self.pipeline_cache, None);
            }
            if self.owned {
                let _devices = DEVICE_LIST.write().unwrap_or_else(|e| e.into_inner());
                self.device.destroy_device(None);
            }
        }
    }
}

impl Logical {
    /// Write the pipeline cache to its file, only when a pipeline added something to what the
    /// file holds. Whether it was written. Reading a cache needs no synchronization with the
    /// pipelines being created into it; the lock keeps two saves apart.
    /// The compute pass of `write_tlas_transforms` (tlas_transforms.comp): its 24 bytes of push
    /// constants are the source's and the first instance's addresses, the first transform of the
    /// dispatch and the count.
    pub(crate) fn transforms_pass(&self) -> Result<(vk::PipelineLayout, vk::Pipeline)> {
        let mut held = self.transforms_pass.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = *held {
            return Ok(p);
        }
        let _driver = crate::backend::driver_lock();
        let d = &self.device;
        let code = ash::util::read_spv(&mut std::io::Cursor::new(&include_bytes!("tlas_transforms.spv")[..])).map_err(|e| Error::Value(format!("tlas_transforms.spv: {e}")))?;
        let push = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(24)];
        // SAFETY: plain handles of this device; what fails half way is destroyed here.
        unsafe {
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).map_err(vkerr)?;
            let made = d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&push), None).map_err(vkerr).and_then(|layout| {
                let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
                match d.create_compute_pipelines(self.pipeline_cache, &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None) {
                    Ok(p) => Ok((layout, p[0])),
                    Err((_, e)) => {
                        d.destroy_pipeline_layout(layout, None);
                        Err(vkerr(e))
                    }
                }
            });
            d.destroy_shader_module(module, None);
            *held = Some(made?);
        }
        Ok(held.expect("just made"))
    }

    fn save_pipeline_cache(&self) -> bool {
        let Some((path, held)) = &self.pipeline_cache_file else { return false };
        let mut held = held.lock().unwrap_or_else(|e| e.into_inner());
        let Ok(data) = (unsafe { self.device.get_pipeline_cache_data(self.pipeline_cache) }) else { return false };
        let contents = CacheContents::of(&data);
        if contents == *held || !crate::shaders::cache::write_file(path, &data) {
            return false;
        }
        *held = contents;
        true
    }
}

/// What a `VkPipelineCache`'s data holds, whatever the order of its bytes: a driver may write
/// the same entries in another order each time (RADV does, from a hash table), and a cache only
/// grows, so the same length and the same bytes mean no pipeline added anything.
#[derive(PartialEq, Eq)]
struct CacheContents {
    len: usize,
    counts: Box<[u64; 256]>,
}

impl CacheContents {
    fn of(data: &[u8]) -> Self {
        let mut counts = Box::new([0u64; 256]);
        for b in data {
            counts[*b as usize] += 1;
        }
        Self { len: data.len(), counts }
    }
}

/// `BackendOptions::pipeline_cache`: the device's `VkPipelineCache`, started from the file kept
/// for this adapter and driver when it has one the driver would take, with the file to save it
/// to and what it started from. Null when the shader cache is off.
unsafe fn open_pipeline_cache(instance: &ash::Instance, physical: vk::PhysicalDevice, device: &ash::Device) -> (vk::PipelineCache, Option<(std::path::PathBuf, Mutex<CacheContents>)>) {
    use crate::shaders::cache;
    let props = unsafe { instance.get_physical_device_properties(physical) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let path = cache::pipeline_file("vulkan", |k| {
        k.str(&name).u32(props.vendor_id).u32(props.device_id).u32(props.driver_version).bytes(&props.pipeline_cache_uuid);
    });
    let Some(path) = path else { return (vk::PipelineCache::null(), None) };
    // The header every implementation writes (VkPipelineCacheHeaderVersionOne): data of another
    // device or driver build is left out rather than handed to the driver.
    let fits = |data: &[u8]| {
        let word = |at: usize| data.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
        word(0).is_some_and(|size| size >= 32) && word(4) == Some(1) && word(8) == Some(props.vendor_id) && word(12) == Some(props.device_id) && data.get(16..32) == Some(&props.pipeline_cache_uuid[..])
    };
    let initial = cache::read_file(&path).filter(|data| fits(data)).unwrap_or_default();
    let create = |data: &[u8]| unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data), None) };
    // Data the driver refuses all the same: an empty cache.
    match create(&initial).or_else(|_| create(&[])) {
        Ok(handle) => (handle, Some((path, Mutex::new(CacheContents::of(&initial))))),
        Err(_) => (vk::PipelineCache::null(), None),
    }
}

impl DeviceImpl for VulkanDevice {
    fn save_pipeline_cache(&self) -> bool {
        matches!(self.logical.get(), Some(Ok(l)) if l.save_pipeline_cache())
    }
    fn backend(&self) -> BackendKind {
        BackendKind::Vulkan
    }
    fn info(&self) -> &DeviceInfo {
        &self.info
    }
    fn capabilities(&self) -> Capabilities {
        let l = self.logical().ok();
        Capabilities {
            compute: true,
            heaps: true,
            sparse: l.as_ref().is_some_and(|l| l.features.sparse_binding != 0 && l.queue_sparse),
            bindless: l.as_ref().is_some_and(|l| l.bindless),
            push_constants: true,
            typed_buffers: true,
            texture1d: true,
            swapchain: l.as_ref().is_some_and(|l| l.swapchain),
            raytracing: l.as_ref().is_some_and(|l| l.raytracing),
            raytracing_pipeline: l.as_ref().is_some_and(|l| l.rt_pipeline.is_some()),
            opacity_micromap: l.as_ref().is_some_and(|l| l.micromap.is_some()),
            cluster_acceleration: l.as_ref().is_some_and(|l| l.clusters.is_some()),
            shader_execution_reordering: l.as_ref().is_some_and(|l| l.reorders),
            hit_objects: l.as_ref().is_some_and(|l| l.hit_objects),
            rasterizer: true,
            mesh_shader: l.as_ref().is_some_and(|l| l.mesh.is_some()),
            // Every supported feature is enabled at device creation, dualSrcBlend included.
            dual_source_blending: l.as_ref().is_some_and(|l| l.features.dual_src_blend != 0),
            shader_16bit: l.as_ref().is_some_and(|l| l.shader_16bit),
            timestamps: l.as_ref().is_some_and(|l| l.timestamps),
            reusable_lists: true,
            int64_atomics: l.as_ref().is_some_and(|l| l.int64_atomics),
            int64_atomics_shared: l.as_ref().is_some_and(|l| l.int64_atomics_shared),
            int64_atomics_min_max: l.as_ref().is_some_and(|l| l.int64_atomics),
            // Spec 2026-12-02-async-queues §3.3, §6.2: true where the kind has a physical queue
            // of its own (copy may share the compute queue's). An aliased copy queue's
            // `copy_timestamps` is set by `Device::capabilities`.
            async_compute: l.is_some() && self.plan.compute != MAIN,
            copy_queue: l.is_some() && self.plan.copy != MAIN,
            copy_timestamps: l.as_ref().is_some_and(|l| l.copy_timestamps),
            // UNIFORM_BUFFER_DYNAMIC descriptors in a set of their own (`VulkanCompute::build`).
            dynamic_constant_buffers: l.is_some(),
            // Where the device takes them in its mutable descriptors (`mutable_types`).
            heap_acceleration_structures: l.as_ref().is_some_and(|l| l.mutable_types.contains(&vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)),
            shared_memory: l.as_ref().is_some_and(|l| l.external_memory),
            shared_fences: l.as_ref().is_some_and(|l| l.external_semaphore),
            draw_indirect_count: l.as_ref().is_some_and(|l| l.draw_indirect_count.is_some()),
            shading_rate: l.as_ref().is_some_and(|l| l.shading_rate.is_some()),
            max_views: l.as_ref().map_or(0, |l| l.max_views),
            shading_rate_image: l.as_ref().is_some_and(|l| l.shading_rate.as_ref().is_some_and(|(_, s)| s.image)),
            vertex_buffers: l.is_some(),
            depth_clamp: l.as_ref().is_some_and(|l| l.features.depth_clamp != 0),
            conservative_rasterization: l.as_ref().is_some_and(|l| l.conservative_raster),
            depth_bounds: l.as_ref().is_some_and(|l| l.features.depth_bounds != 0),
            density_map: l.as_ref().is_some_and(|l| l.density_map.is_some()),
            frame_pacing: l.as_ref().is_some_and(|l| l.swapchain && l.present_wait.is_some()),
            cross_device_buffers: l.as_ref().is_some_and(|l| l.host_import_alignment != 0),
            tessellation: l.as_ref().is_some_and(|l| l.features.tessellation_shader != 0),
            occlusion_queries: l.is_some(),
            pipeline_statistics: l.as_ref().is_some_and(|l| l.features.pipeline_statistics_query != 0),
        }
    }
    fn shader_binary_type(&self) -> ShaderBinaryType {
        ShaderBinaryType::Spirv
    }
    fn create_heap(&self, heap_type: HeapType, size: u64) -> Result<Arc<dyn HeapImpl>> {
        Ok(Arc::new(VulkanHeap::new(self.logical()?, heap_type, size)?))
    }
    fn create_buffer(&self, desc: &BufferDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::new_buffer(self.logical()?, desc, heap)?))
    }
    fn export_native(&self) -> Result<crate::NativeDevice> {
        use vk::Handle;
        let l = self.logical()?;
        l.exported.store(true, std::sync::atomic::Ordering::Release);
        let [main, compute, copy] = self.plan.to_native();
        Ok(crate::NativeDevice {
            version: crate::NATIVE_VERSION,
            backend: crate::NATIVE_BACKEND_VULKAN,
            handles: [
                self.instance.instance.handle().as_raw(),
                self.physical.as_raw(),
                l.device.handle().as_raw(),
                self.instance.entry.static_fn().get_instance_proc_addr as *const () as usize as u64,
                main,
                compute,
                copy,
                QueuePlan::encode(l.video.as_ref().map(|v| (v.family, v.queues.len() as u32 - 1))),
            ],
            features: l.chosen.bits(),
            queue_lock: l.queue_lock.native(),
        })
    }
    unsafe fn adopt_buffer(&self, native: &crate::NativeResource, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { VulkanResource::adopt_buffer(self.logical()?, native, desc)? }))
    }
    unsafe fn adopt_texture(&self, native: &crate::NativeResource, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { VulkanResource::adopt_texture(self.logical()?, native, desc)? }))
    }
    unsafe fn adopt_density_map(&self, native: &crate::NativeResource, width: u32, height: u32, slices: u32) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { VulkanResource::adopt_density_map(self.logical()?, native, width, height, slices)? }))
    }
    unsafe fn adopt_accel(&self, native: &crate::NativeResource, tlas: Option<u32>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(unsafe { raytracing::VulkanAccelerationStructure::adopt(self.logical()?, native, tlas)? }))
    }
    unsafe fn import_buffer(&self, shared: &crate::SharedMemory, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::build_buffer(self.logical()?, desc, None, Some(shared), None)?))
    }
    unsafe fn import_texture(&self, shared: &crate::SharedMemory, desc: &TextureDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::build_texture(self.logical()?, desc, None, Some(shared), vk::ImageUsageFlags::empty())?))
    }
    fn host_buffer_layout(&self, desc: &BufferDesc) -> Result<(u64, u64)> {
        VulkanResource::host_layout(&*self.logical()?, desc)
    }
    fn create_host_buffer(&self, block: &Arc<crate::cross_device::HostBlock>, desc: &BufferDesc) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::build_buffer(self.logical()?, desc, None, None, Some(block))?))
    }
    fn create_shared_fence(&self, initial: u64) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(timeline::VulkanTimeline::create(self.logical()?, initial)?))
    }
    unsafe fn import_fence(&self, shared: &crate::SharedFence) -> Result<Arc<dyn super::TimelineImpl>> {
        Ok(Arc::new(unsafe { timeline::VulkanTimeline::import(self.logical()?, shared)? }))
    }
    fn queue_wait_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.logical()?.queue_wait_fence(q, fence, value)
    }
    fn queue_signal_fence(&self, q: QueueIndex, fence: &dyn super::TimelineImpl, value: u64) -> Result<()> {
        self.logical()?.queue_signal_fence(q, fence, value)
    }
    fn queue_wait_foreign(&self, q: QueueIndex, fence: &dyn super::FenceImpl) -> Result<()> {
        match fence.as_any() {
            Some(f) if f.is::<super::SignaledFence>() => Ok(()),
            Some(f) if f.is::<VulkanFence>() => self.logical()?.wait_foreign(q, f.downcast_ref().unwrap()),
            _ => Err(Error::Unsupported("waiting on Vulkan for a fence of another backend".into())),
        }
    }
    /// The queue's mutex, then the queue lock (the order of every queue call, D3), until the
    /// result drops: the body and tail submits inside it, on this queue and thread, take
    /// neither again (`Queue::lock_cmd`, the lock's reentrancy).
    ///
    /// The one exception to "nothing under the queue lock waits for anything but the queue
    /// call" (D3): on a device without timeline semaphores, `submit_list` and `submit_body`
    /// wait for their fence, here under the queue lock, so the other copy waits for the body's
    /// GPU work. The settle's correctness needs the body and its tail back to back on the
    /// queue (ruling R3, kept for those devices too).
    fn hold_queue(&self, q: QueueIndex) -> Option<Box<dyn super::QueueHold + '_>> {
        let Some(Ok(l)) = self.logical.get() else { return None };
        let queue = l.queues.get(q)?;
        /// Fields drop in order: the thread-local mark, the queue lock, then the mutex.
        struct Held<'a> {
            _restore: Restore,
            _lock: crate::native::QueueGuard<'a>,
            _cmd: std::sync::MutexGuard<'a, vk::CommandBuffer>,
        }
        struct Restore(usize);
        impl Drop for Restore {
            fn drop(&mut self) {
                HELD_QUEUE.set(self.0);
            }
        }
        let cmd = queue.cmd.lock().unwrap();
        let lock = l.queue_lock_for(queue.queue);
        let restore = Restore(HELD_QUEUE.replace(queue as *const Queue as usize));
        Some(Box::new(Held { _restore: restore, _lock: lock, _cmd: cmd }))
    }
    fn create_texture(&self, desc: &TextureDesc, heap: Option<(&Arc<dyn HeapImpl>, u64)>) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::new_texture(self.logical()?, desc, heap)?))
    }
    fn format_caps(&self, format: Format) -> FormatCaps {
        self.logical().map_or(FormatCaps::default(), |l| l.format_caps(format))
    }
    fn sample_counts(&self, format: Format) -> u32 {
        self.logical().map_or(0, |l| resource::sample_counts(&l, format))
    }
    /// `vkCmdResolveImage` needs a destination format that can be a colour attachment.
    fn can_resolve(&self, format: Format) -> bool {
        self.logical().is_ok_and(|l| l.format_caps(format).render)
    }
    /// Resolve attachments: on a tiler the samples are averaged in tile memory.
    fn resolves_in_pass(&self) -> bool {
        true
    }
    /// A `LAZILY_ALLOCATED` memory type (`VulkanResource::attach_lazy`).
    fn memoryless_targets(&self) -> bool {
        self.logical().is_ok_and(|l| {
            let props = &l.mem_props;
            (0..props.memory_type_count as usize).any(|i| props.memory_types[i].property_flags.contains(ash::vk::MemoryPropertyFlags::LAZILY_ALLOCATED))
        })
    }
    /// `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, which dynamic rendering resolves integer formats by.
    fn resolves_integer_in_pass(&self) -> bool {
        self.logical().is_ok_and(|l| l.dynamic_rendering.is_some())
    }
    /// Dynamic rendering's depth resolve (Vulkan 1.2 core, which dynamic rendering needs here)
    /// in `VK_RESOLVE_MODE_SAMPLE_ZERO_BIT`, which every device with depth resolves has.
    fn resolves_depth_in_pass(&self) -> bool {
        if !self.logical().is_ok_and(|l| l.dynamic_rendering.is_some()) {
            return false;
        }
        let mut props = vk::PhysicalDeviceDepthStencilResolveProperties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut props);
        unsafe { self.instance.instance.get_physical_device_properties2(self.physical, &mut p2) };
        props.supported_depth_resolve_modes.contains(vk::ResolveModeFlags::SAMPLE_ZERO)
    }
    fn standard_sample_locations(&self) -> bool {
        unsafe { self.instance.instance.get_physical_device_properties(self.physical) }.limits.standard_sample_locations != 0
    }
    fn create_sampler(&self, desc: &SamplerDesc) -> Result<Arc<dyn SamplerImpl>> {
        Ok(Arc::new(compute::VulkanSampler::new(self.logical()?, desc)?))
    }
    fn create_command_list(&self, desc: &super::CommandListImplDesc) -> Result<Box<dyn super::CommandListImpl>> {
        Ok(Box::new(command_list::VulkanCommandList::new(self.logical()?, self.queue_index(desc.kind), desc.reusable)?))
    }
    fn create_timestamps(&self, count: u32) -> Result<Arc<dyn super::TimestampsImpl>> {
        let logical = self.logical()?;
        let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(count);
        let pool = unsafe { logical.device.create_query_pool(&info, None) }.map_err(lost_or("unable to create a timestamp query pool"))?;
        Ok(Arc::new(VulkanTimestamps { logical, pool }))
    }
    fn create_queries(&self, kind: crate::QueryKind, count: u32) -> Result<Arc<dyn super::QueriesImpl>> {
        let logical = self.logical()?;
        use vk::QueryPipelineStatisticFlags as S;
        let info = match kind {
            crate::QueryKind::Occlusion => vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::OCCLUSION),
            // Every counter, in the order of `PipelineStatistics`.
            crate::QueryKind::PipelineStatistics => vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::PIPELINE_STATISTICS).pipeline_statistics(
                S::INPUT_ASSEMBLY_VERTICES
                    | S::INPUT_ASSEMBLY_PRIMITIVES
                    | S::VERTEX_SHADER_INVOCATIONS
                    | S::GEOMETRY_SHADER_INVOCATIONS
                    | S::GEOMETRY_SHADER_PRIMITIVES
                    | S::CLIPPING_INVOCATIONS
                    | S::CLIPPING_PRIMITIVES
                    | S::FRAGMENT_SHADER_INVOCATIONS
                    | S::TESSELLATION_CONTROL_SHADER_PATCHES
                    | S::TESSELLATION_EVALUATION_SHADER_INVOCATIONS
                    | S::COMPUTE_SHADER_INVOCATIONS,
            ),
        }
        .query_count(count);
        let pool = unsafe { logical.device.create_query_pool(&info, None) }.map_err(lost_or("unable to create a query pool"))?;
        let precise = logical.features.occlusion_query_precise != 0;
        Ok(Arc::new(VulkanQueries { logical, pool, kind, precise }))
    }
    /// Read fresh on every call: MoltenVK updates `timestampPeriod` at run time.
    fn timestamp_period_ns(&self) -> f64 {
        self.queue_timestamp_period_ns(MAIN)
    }
    /// One `timestampPeriod` for every queue; 0.0 on a queue whose family cannot write
    /// timestamps (spec 2026-12-02-async-queues §5).
    fn queue_timestamp_period_ns(&self, queue: QueueIndex) -> f64 {
        if !self.logical().is_ok_and(|l| l.timestamps && l.queues.get(queue).is_some_and(|q| q.timestamps)) {
            return 0.0;
        }
        unsafe { self.instance.instance.get_physical_device_properties(self.physical) }.limits.timestamp_period as f64
    }
    /// Images start UNDEFINED and live in GENERAL.
    fn needs_texture_init(&self) -> bool {
        true
    }
    fn draw_indirect_count(&self) -> bool {
        self.logical().is_ok_and(|l| l.draw_indirect_count.is_some())
    }
    fn render_path(&self) -> &'static str {
        match self.logical() {
            Ok(l) if l.dynamic_rendering.is_some() => "dynamic-rendering",
            _ => "render-pass",
        }
    }
    fn render_pass_fallback(&self) -> Option<Arc<dyn super::DeviceImpl>> {
        // A second logical device of its own: not for another copy's device.
        if self.adopted {
            return None;
        }
        Some(Arc::new(VulkanDevice {
            instance: self.instance.clone(),
            physical: self.physical,
            info: self.info.clone(),
            logical: OnceLock::new(),
            no_dynamic_rendering: true,
            breadcrumbs: self.breadcrumbs,
            video: self.video,
            // The first logical device keeps the file.
            pipeline_cache: false,
            plan: self.plan.clone(),
            adopted: false,
        }))
    }
    fn portability(&self) -> bool {
        self.logical().is_ok_and(|l| l.portability)
    }
    fn sync_validation(&self) -> bool {
        self.instance.sync_validation
    }
    fn debug_cross_queue_hazard(&self, r: &dyn ResourceImpl) -> Result<()> {
        let buffer = r.as_any().downcast_ref::<resource::VulkanResource>().and_then(|r| r.buffer()).ok_or_else(|| Error::Value("debug_cross_queue_hazard needs a buffer".into()))?;
        let compute = self.queue_index(crate::QueueKind::Compute);
        if compute == MAIN {
            return Err(Error::Unsupported("debug_cross_queue_hazard without a separate compute queue".into()));
        }
        let logical = self.logical()?;
        let d = &logical.device;
        // One pool, command buffer and fence per queue, made and destroyed here: the queues'
        // own command buffers and timelines stay untouched. Each queue's mutex is held only
        // while submitting to it (external synchronization).
        let mut made = Vec::new();
        let result = (|| -> Result<()> {
            for (value, q) in [(0u32, MAIN), (1, compute)] {
                let queue = logical.queue(q);
                unsafe {
                    let pool = d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(queue.family), None).map_err(vkerr)?;
                    let fence = match d.create_fence(&vk::FenceCreateInfo::default(), None) {
                        Ok(f) => f,
                        Err(e) => {
                            d.destroy_command_pool(pool, None);
                            return Err(vkerr(e));
                        }
                    };
                    made.push((pool, fence));
                    let cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map_err(vkerr)?[0];
                    d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(vkerr)?;
                    d.cmd_fill_buffer(cmd, buffer, 0, 4, value);
                    d.end_command_buffer(cmd).map_err(vkerr)?;
                    let cmds = [cmd];
                    let _guard = queue.cmd.lock().unwrap();
                    let _q = logical.queue_lock_for(queue.queue);
                    d.queue_submit(queue.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence).map_err(vkerr)?;
                }
            }
            Ok(())
        })();
        unsafe {
            let fences: Vec<vk::Fence> = made.iter().map(|m| m.1).collect();
            let waited = if fences.is_empty() { Ok(()) } else { d.wait_for_fences(&fences, true, u64::MAX).map_err(vkerr) };
            for (pool, fence) in made {
                d.destroy_fence(fence, None);
                d.destroy_command_pool(pool, None);
            }
            result.and(waited)
        }
    }
    fn framebuffer_count(&self) -> usize {
        match self.logical.get() {
            Some(Ok(l)) => l.framebuffers.lock().unwrap().len(),
            _ => 0,
        }
    }
    /// The driver's loss, through the timeline semaphore's query: always `None` on a device
    /// without timeline semaphores (so NV checkpoints and fault information are never read
    /// there; `lost_info` says so).
    fn lost_reason(&self) -> Option<String> {
        let Some(Ok(l)) = self.logical.get() else { return None };
        // Every queue's timeline (spec 2026-12-02-async-queues §7): any of them reports the loss.
        l.queues.iter().filter_map(|q| q.timeline).find_map(|t| match unsafe { l.device.get_semaphore_counter_value(t) } {
            Err(vk::Result::ERROR_DEVICE_LOST) => Some("VK_ERROR_DEVICE_LOST".into()),
            _ => None,
        })
    }
    /// Known from the physical device (`plan`): the device is not opened for it.
    fn queue(&self, kind: crate::QueueKind) -> Option<Arc<dyn super::QueueImpl>> {
        let index = self.queue_index(kind);
        (index != MAIN).then(|| Arc::new(VulkanQueue { index }) as Arc<dyn super::QueueImpl>)
    }
    fn set_queue_label(&self, queue: QueueIndex, label: &str) {
        if let Ok(l) = self.logical() {
            if let Some(q) = l.queues.get(queue) {
                l.name(q.queue, label);
            }
        }
    }
    /// Never known complete (0): the core then keeps every cross-queue wait, also for work the
    /// timeline already passed. Reading a timeline value on the host makes nothing visible to
    /// another queue (only a semaphore wait does, in Vulkan's memory model), and synchronization
    /// validation reports such a use as a race (SYNC-HAZARD-*-RACING-*). A wait for a value
    /// already reached costs nothing. The core asks this only for other queues than a list's own.
    fn completed(&self, _queue: QueueIndex) -> u64 {
        0
    }
    fn lost_info(&self) -> super::LostInfo {
        let Some(Ok(l)) = self.logical.get() else { return super::LostInfo::default() };
        let mut info = super::LostInfo::default();
        // Checkpoints and fault information may be read only once the driver reports the loss
        // (VUID-vkGetQueueCheckpointDataNV-queue-02025, VUID-vkGetDeviceFaultInfoEXT-device-07336):
        // not after the test hook, nor on a live device.
        let driver_lost = || self.lost_reason().is_some();
        match &l.markers {
            Some(m @ Markers::Amd { .. }) => {
                let reached = m.reached();
                note(&mut info.details, format!("VK_AMD_buffer_marker: reached {reached:?}"));
                // The end markers name the list, also when the hang follows its last group
                // event or it has none; the reached numbers then give its groups.
                info.list = m.hung();
                info.unfinished = m.unfinished();
                info.open_at = reached.clone();
                info.completed_at = reached;
            }
            Some(Markers::Nv { loader }) if driver_lost() => {
                // Per queue (spec 2026-12-02-async-queues §7): the numbers are device-wide, so the
                // core sorts them by the queue of the list holding them.
                let mut reached: Vec<u32> = Vec::new();
                for (i, q) in l.queues.iter().enumerate() {
                    let _queue = q.cmd.lock().unwrap_or_else(|e| e.into_inner());
                    let n = unsafe { loader.get_queue_checkpoint_data_len(q.queue) };
                    let mut data = vec![vk::CheckpointDataNV::default(); n];
                    unsafe { loader.get_queue_checkpoint_data(q.queue, &mut data) };
                    reached.extend(data.iter().filter(|c| c.stage.contains(vk::PipelineStageFlags::BOTTOM_OF_PIPE)).map(|c| c.p_checkpoint_marker as usize as u32));
                    note(&mut info.details, format!("NV checkpoints (queue {i}): {:?}", data.iter().map(|c| (c.stage, c.p_checkpoint_marker as usize)).collect::<Vec<_>>()));
                }
                info.open_at = reached.clone();
                info.completed_at = reached;
            }
            Some(Markers::Nv { .. }) => note(&mut info.details, "NV checkpoints are read only after the driver reports the loss".into()),
            None => note(&mut info.details, "no breadcrumb extension (VK_AMD_buffer_marker or VK_NV_device_diagnostic_checkpoints): no groups".into()),
        }
        if l.main().timeline.is_none() && (l.fault.is_some() || matches!(l.markers, Some(Markers::Nv { .. }))) {
            note(&mut info.details, "no timeline semaphore: the driver's loss cannot be queried, so NV checkpoints and VK_EXT_device_fault are not read".into());
        }
        if let Some((address, text)) = l.fault.as_ref().filter(|_| driver_lost()).and_then(|fault| unsafe { fault_info(&l.device, fault) }) {
            info.fault_address = address;
            note(&mut info.details, text);
        }
        info
    }
    fn breadcrumb_kind(&self) -> &'static str {
        match self.logical.get() {
            Some(Ok(l)) => match l.markers {
                Some(Markers::Amd { .. }) => "amd-buffer-marker",
                Some(Markers::Nv { .. }) => "nv-checkpoints",
                None => "none",
            },
            _ => "none",
        }
    }
    fn create_compute(&self, shader: &ShaderBlob, desc: &ComputeDescImpl<'_>) -> Result<Arc<dyn ComputeImpl>> {
        Ok(Arc::new(compute::VulkanCompute::new(self.logical()?, shader, desc)?))
    }
    fn create_rasterizer(&self, vs: &ShaderBlob, ps: &ShaderBlob, desc: &crate::backend::RasterizerDescImpl<'_>) -> Result<Arc<dyn crate::backend::RasterizerImpl>> {
        Ok(Arc::new(compute::VulkanCompute::new_graphics(self.logical()?, compute::GraphicsStages::Vertex(vs), ps, desc)?))
    }
    fn create_tessellation_rasterizer(&self, vs: &ShaderBlob, hull: &ShaderBlob, domain: &ShaderBlob, ps: &ShaderBlob, desc: &crate::backend::RasterizerDescImpl<'_>) -> Result<Arc<dyn crate::backend::RasterizerImpl>> {
        Ok(Arc::new(compute::VulkanCompute::new_graphics(self.logical()?, compute::GraphicsStages::Tessellated(vs, hull, domain), ps, desc)?))
    }
    fn limits(&self) -> crate::Limits {
        let i = &self.instance.instance;
        let props = unsafe { i.get_physical_device_properties(self.physical) };
        let l = props.limits;
        // maxBufferSize is a Vulkan 1.3 property (maintenance4); before it a buffer holds what a
        // storage buffer range does.
        let range = l.max_storage_buffer_range as u64;
        let api = props.api_version;
        let max_buffer_size = if vk::api_version_major(api) > 1 || vk::api_version_minor(api) >= 3 {
            let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
            unsafe { i.get_physical_device_properties2(self.physical, &mut p2) };
            p13.max_buffer_size.max(range)
        } else {
            range
        };
        crate::Limits {
            max_texture_2d: l.max_image_dimension2_d,
            max_texture_array_layers: l.max_image_array_layers,
            max_buffer_size,
            max_structured_buffer_range: range,
            max_texel_buffer_elements: l.max_texel_buffer_elements,
            max_constant_buffer_range: l.max_uniform_buffer_range,
            max_color_targets: l.max_color_attachments.min(8),
            // Vulkan has no such limit: the value WebGPU guarantees.
            max_color_target_bytes_per_sample: 128,
            max_compute_workgroup_size_x: l.max_compute_work_group_size[0],
            max_compute_workgroups_per_dimension: l.max_compute_work_group_count[0],
            // The descriptor set layouts take one binding per slot: an SRV is a sampled image, a
            // texel buffer or a storage buffer, a UAV a storage image, texel buffer or storage
            // buffer (storage buffers are shared by both).
            max_srv_per_stage: l.max_per_stage_descriptor_sampled_images.min(l.max_per_stage_descriptor_storage_buffers),
            max_uav_per_stage: l.max_per_stage_descriptor_storage_images.min(l.max_per_stage_descriptor_storage_buffers),
            max_samplers_per_stage: l.max_per_stage_descriptor_samplers,
            min_buffer_view_offset_alignment: [l.min_storage_buffer_offset_alignment, l.min_uniform_buffer_offset_alignment, l.min_texel_buffer_offset_alignment].into_iter().fold(16, u64::max),
        }
    }
    fn shading_rate_limits(&self) -> Option<crate::ShadingRateLimits> {
        self.logical().ok().and_then(|l| l.shading_rate.as_ref().map(|(_, limits)| *limits))
    }
    fn density_map_limits(&self) -> Option<crate::DensityMapLimits> {
        self.logical().ok().and_then(|l| l.density_map)
    }
    fn create_density_map(&self, width: u32, height: u32, slices: u32) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::new_density_map(self.logical()?, width, height, slices)?))
    }
    fn create_shading_rate_image(&self, width: u32, height: u32) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(VulkanResource::new_shading_rate_image(self.logical()?, width, height)?))
    }
    fn mesh_shader_limits(&self) -> Option<crate::MeshShaderLimits> {
        self.logical().ok().and_then(|l| l.mesh.as_ref().map(|(_, limits)| *limits))
    }
    fn create_mesh_rasterizer(
        &self,
        amplification: Option<&ShaderBlob>,
        ms: &ShaderBlob,
        ps: &ShaderBlob,
        desc: &crate::backend::RasterizerDescImpl<'_>,
    ) -> Result<Arc<dyn crate::backend::RasterizerImpl>> {
        let logical = self.logical()?;
        if logical.mesh.is_none() {
            return Err(Error::Unsupported("mesh shaders (VK_EXT_mesh_shader) on this vulkan device".into()));
        }
        Ok(Arc::new(compute::VulkanCompute::new_graphics(logical, compute::GraphicsStages::Mesh(amplification, ms), ps, desc)?))
    }
    fn create_descriptor_heap(&self, resources: u32, samplers: u32) -> Result<Arc<dyn super::DescriptorHeapImpl>> {
        Ok(Arc::new(heap::VulkanDescriptorHeap::new(self.logical()?, resources, samplers)?))
    }
    fn create_raytracer(&self, library: &ShaderBlob, desc: &super::RayTracerDescImpl<'_>) -> Result<Arc<dyn super::RayTracerImpl>> {
        let logical = self.logical()?;
        if logical.rt_pipeline.is_none() {
            return Err(Error::Unsupported("ray tracing pipelines (VK_KHR_ray_tracing_pipeline) on this device".into()));
        }
        Ok(Arc::new(compute::VulkanCompute::new_raytracing(logical, library, desc)?))
    }
    fn create_micromap(&self, usage: &[crate::MicromapUsage]) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        Ok(Arc::new(raytracing::VulkanMicromap::new(logical, usage)?))
    }
    fn create_blas_with_micromaps(&self, desc: &crate::BlasDesc<'_>, micromaps: &[Option<crate::backend::BlasMicromapImpl<'_>>]) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        Ok(Arc::new(raytracing::VulkanAccelerationStructure::new_blas_with_micromaps(logical, desc, micromaps)?))
    }
    fn cluster_limits(&self) -> Option<crate::ClusterLimits> {
        self.logical().ok()?.clusters.as_ref().map(|c| c.limits())
    }
    fn create_clusters(&self, desc: &crate::ClustersDesc) -> Result<(Arc<dyn ResourceImpl>, u64, u64)> {
        let set = clusters::VulkanClusters::new(self.logical()?, desc)?;
        let (address, slot_size) = (set.address, set.slot_size);
        Ok((Arc::new(set), address, slot_size))
    }
    fn create_cluster_blas(&self, set: &Arc<dyn ResourceImpl>, max: u32) -> Result<Arc<dyn ResourceImpl>> {
        Ok(Arc::new(clusters::VulkanClusterBlas::new(self.logical()?, set, max)?))
    }
    fn create_blas(&self, desc: &crate::BlasDesc<'_>) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query) on this device".into()));
        }
        Ok(Arc::new(raytracing::VulkanAccelerationStructure::new_blas(logical, desc)?))
    }
    fn compact_blases(&self, blases: &[&Arc<dyn ResourceImpl>]) -> Result<Vec<Arc<dyn ResourceImpl>>> {
        raytracing::VulkanAccelerationStructure::compact(&self.logical()?, blases)
    }
    fn trim_scratch(&self) -> Result<u64> {
        Ok(self.logical()?.trim_scratch())
    }
    fn create_tlas(&self, desc: &crate::TlasDesc) -> Result<Arc<dyn ResourceImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query) on this device".into()));
        }
        Ok(Arc::new(raytracing::VulkanAccelerationStructure::new_tlas(logical, desc)?))
    }
    fn create_tlas_instances(&self, max: u32) -> Result<Arc<dyn super::TlasInstancesImpl>> {
        let logical = self.logical()?;
        if !logical.raytracing {
            return Err(Error::Unsupported("ray tracing (VK_KHR_acceleration_structure + VK_KHR_ray_query) on this device".into()));
        }
        Ok(Arc::new(raytracing::VulkanTlasInstances::new(logical, max)?))
    }
    fn create_video_encoder(&self, desc: &crate::VideoEncoderDesc) -> Result<Arc<dyn super::VideoEncoderImpl>> {
        Ok(Arc::new(video::VulkanVideoEncoder::new(self.logical()?, desc)?))
    }
    fn create_video_decoder(&self, desc: &crate::VideoDecoderDesc) -> Result<Arc<dyn super::VideoDecoderImpl>> {
        Ok(Arc::new(video_decode::VulkanVideoDecoder::new(self.logical()?, desc)?))
    }
    unsafe fn create_swapchain(
        &self,
        display: raw_window_handle::RawDisplayHandle,
        window: raw_window_handle::RawWindowHandle,
        desc: &SwapchainDesc,
    ) -> Result<Arc<dyn super::SwapchainImpl>> {
        let logical = self.logical()?;
        #[cfg(all(feature = "kms", target_os = "linux"))]
        if let raw_window_handle::RawDisplayHandle::Drm(drm) = display {
            return Ok(Arc::new(unsafe { kms::KmsSwapchain::new(self.instance.clone(), self.physical, logical, drm.fd, desc)? }));
        }
        if matches!(display, raw_window_handle::RawDisplayHandle::Drm(_)) {
            return Err(Error::Unsupported("KMS presentation (Linux, `kms` feature)".into()));
        }
        Ok(Arc::new(unsafe { swapchain::VulkanSwapchain::new(self.instance.clone(), self.physical, logical, display, window, desc)? }))
    }
    unsafe fn surface_formats(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<(Format, crate::ColorSpace)>> {
        let logical = self.logical()?;
        #[cfg(all(feature = "kms", target_os = "linux"))]
        if let raw_window_handle::RawDisplayHandle::Drm(drm) = display {
            return Ok(kms::surface_formats(drm.fd));
        }
        if matches!(display, raw_window_handle::RawDisplayHandle::Drm(_)) {
            // KMS scans out 8-bit XRGB or XBGR
            return Ok(vec![(Format::B8G8R8A8_UNORM, crate::ColorSpace::Srgb), (Format::R8G8B8A8_UNORM, crate::ColorSpace::Srgb)]);
        }
        unsafe { swapchain::surface_formats(&self.instance, self.physical, &logical, display, window) }
    }
    unsafe fn surface_present_modes(&self, display: raw_window_handle::RawDisplayHandle, window: raw_window_handle::RawWindowHandle) -> Result<Vec<crate::PresentMode>> {
        let logical = self.logical()?;
        if matches!(display, raw_window_handle::RawDisplayHandle::Drm(_)) {
            // KMS flips pages at the vertical blank
            return Ok(vec![crate::PresentMode::Vsync]);
        }
        unsafe { swapchain::surface_present_modes(&self.instance, self.physical, &logical, display, window) }
    }

    fn debug_messages(&self) -> Vec<String> {
        if !self.instance.debug {
            return Vec::new();
        }
        std::mem::take(&mut *DEBUG_MESSAGES.lock().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn family(flags: vk::QueueFlags, count: u32, granularity: (u32, u32, u32)) -> FamilyInfo {
        FamilyInfo { flags, count, granularity }
    }

    const ONE: (u32, u32, u32) = (1, 1, 1);

    fn plan(queues: &[(u32, u32)], compute: QueueIndex, copy: QueueIndex) -> QueuePlan {
        QueuePlan { queues: queues.to_vec(), compute, copy }
    }

    /// Spec 2026-12-02-async-queues §6.2 against the families Task 1 recorded (its report §1).
    #[test]
    fn queue_selection_on_the_recorded_families() {
        use vk::QueueFlags as F;
        let (g, c, t, sb) = (F::GRAPHICS, F::COMPUTE, F::TRANSFER, F::SPARSE_BINDING);
        // RTX 3070 (Windows): compute = the compute-only family, copy = the transfer-only one
        // (the video and optical-flow families also carry TRANSFER).
        let rtx = [
            family(g | c | t | sb, 16, ONE),
            family(t | sb, 2, ONE),
            family(c | t | sb, 8, ONE),
            family(t | sb | F::VIDEO_DECODE_KHR, 1, ONE),
            family(t | sb | F::VIDEO_ENCODE_KHR, 1, ONE),
            family(t | sb | F::OPTICAL_FLOW_NV, 1, ONE),
        ];
        assert_eq!(plan_queues(&rtx, 0, true), plan(&[(0, 0), (2, 0), (1, 0)], 1, 2));
        // RX 6650 XT (RADV): a one-queue graphics family; compute and copy share the compute
        // family, queues 0 and 1.
        let radv = [family(g | c | t | sb, 1, ONE), family(c | t | sb, 4, ONE), family(F::VIDEO_DECODE_KHR, 1, ONE), family(F::VIDEO_ENCODE_KHR, 1, ONE), family(sb, 1, ONE)];
        assert_eq!(plan_queues(&radv, 0, true), plan(&[(0, 0), (1, 0), (1, 1)], 1, 2));
        // With RADV_PERFTEST=transfer_queue: its SDMA family's granularity is (16,16,8), skipped.
        let radv_tq = [
            family(g | c | t | sb, 1, ONE),
            family(c | t | sb, 4, ONE),
            family(F::VIDEO_DECODE_KHR, 1, ONE),
            family(t | sb, 2, (16, 16, 8)),
            family(F::VIDEO_ENCODE_KHR, 1, ONE),
            family(sb, 1, ONE),
        ];
        assert_eq!(plan_queues(&radv_tq, 0, true), plan(&[(0, 0), (1, 0), (1, 1)], 1, 2));
        // M2 Pro (MoltenVK): four identical one-queue graphics families.
        let moltenvk = [family(g | c | t, 1, ONE); 4];
        assert_eq!(plan_queues(&moltenvk, 0, true), plan(&[(0, 0), (1, 0), (2, 0)], 1, 2));
        // Without timeline semaphores both alias.
        assert_eq!(plan_queues(&rtx, 0, false), plan(&[(0, 0)], MAIN, MAIN));
    }

    /// The fallbacks the recorded families don't reach.
    #[test]
    fn queue_selection_fallbacks() {
        use vk::QueueFlags as F;
        let gct = F::GRAPHICS | F::COMPUTE | F::TRANSFER;
        // One family with several queues: compute and copy are its queues 1 and 2.
        assert_eq!(plan_queues(&[family(gct, 16, ONE)], 0, true), plan(&[(0, 0), (0, 1), (0, 2)], 1, 2));
        // Nothing left for copy: it shares the compute queue.
        assert_eq!(plan_queues(&[family(gct, 1, ONE), family(F::COMPUTE | F::TRANSFER, 1, ONE)], 0, true), plan(&[(0, 0), (1, 0)], 1, 1));
        // One queue in all: both alias.
        assert_eq!(plan_queues(&[family(gct, 1, ONE)], 0, true), plan(&[(0, 0)], MAIN, MAIN));
        // Compute aliases, copy has a transfer-only family.
        assert_eq!(plan_queues(&[family(gct, 1, ONE), family(F::TRANSFER, 1, ONE)], 0, true), plan(&[(0, 0), (1, 0)], MAIN, 1));
        // A transfer-only family with a coarse granularity and nothing else: copy aliases.
        assert_eq!(plan_queues(&[family(gct, 1, ONE), family(F::TRANSFER, 1, (16, 16, 8))], 0, true), plan(&[(0, 0)], MAIN, MAIN));
        // Families with no queues are never taken.
        assert_eq!(plan_queues(&[family(gct, 1, ONE), family(F::COMPUTE, 0, ONE)], 0, true), plan(&[(0, 0)], MAIN, MAIN));
    }

    /// Stage masks from queue flags (spec §6.2, Task 1 A7).
    #[test]
    fn family_stages_follow_the_flags() {
        use vk::PipelineStageFlags as S;
        let transfer = family(vk::QueueFlags::TRANSFER, 1, ONE).stages();
        assert!(transfer.contains(S::TRANSFER | S::TOP_OF_PIPE | S::BOTTOM_OF_PIPE | S::HOST | S::ALL_COMMANDS));
        assert!(!transfer.intersects(S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ACCELERATION_STRUCTURE_BUILD_KHR | S::VERTEX_SHADER));
        let compute = family(vk::QueueFlags::COMPUTE, 1, ONE).stages();
        assert!(compute.contains(S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::ACCELERATION_STRUCTURE_BUILD_KHR | S::RAY_TRACING_SHADER_KHR));
        assert!(!compute.intersects(S::VERTEX_INPUT | S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT));
        let graphics = family(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE, 1, ONE).stages();
        assert!(graphics.contains(S::VERTEX_INPUT | S::FRAGMENT_SHADER | S::COLOR_ATTACHMENT_OUTPUT | S::COMPUTE_SHADER));
    }

    /// The callback appends the object names the layer passed but did not print, and the
    /// command buffer labels outermost first (Q13, review M-2).
    #[test]
    fn the_callback_appends_names_and_groups() {
        let objects = [
            vk::DebugUtilsObjectNameInfoEXT::default().object_name(c"shadow cascades"),
            vk::DebugUtilsObjectNameInfoEXT::default().object_name(c"printed"),
            vk::DebugUtilsObjectNameInfoEXT::default(),
        ];
        let labels = [vk::DebugUtilsLabelEXT::default().label_name(c"shadows"), vk::DebugUtilsLabelEXT::default().label_name(c"frame")];
        let data = vk::DebugUtilsMessengerCallbackDataEXT::default().message(c"callback unit test: printed").objects(&objects).cmd_buf_labels(&labels);
        let severity = vk::DebugUtilsMessageSeverityFlagsEXT::ERROR;
        unsafe { debug_callback(severity, vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION, &data, std::ptr::null_mut()) };
        let message = {
            let mut messages = DEBUG_MESSAGES.lock().unwrap();
            let i = messages.iter().position(|m| m.starts_with("callback unit test")).expect("the callback stored the message");
            messages.remove(i)
        };
        assert_eq!(message, "callback unit test: printed [objects: shadow cascades] [groups: frame > shadows]");
    }

    use crate::groups::GroupEvent;
    use crate::lost::{InFlight, assemble};

    /// A slot of list `list`, submitted `submitted`-th, that reached its end marker or not.
    fn slot(ticket: u32, list: u64, submitted: u64, ended: bool) -> MarkerSlot {
        MarkerSlot { owner: ticket, list, submitted, end_word: if ended { end_value(ticket) } else { 0 }, queue: 0 }
    }

    fn in_flight(id: u64, label: &str, events: &[(u32, GroupEvent)]) -> InFlight {
        InFlight { queue: 0, kind: crate::QueueKind::Main, id, submission: id, label: label.into(), events: events.into(), done: std::sync::Arc::new(|| true) }
    }

    /// A group with a dispatch after it, outside any group.
    fn grouped(base: u32) -> Vec<(u32, GroupEvent)> {
        vec![(base + 1, GroupEvent::Push("shadows".into())), (base + 2, GroupEvent::Pop)]
    }

    /// The report of a loss whose AMD slots are `slots` and whose reached numbers are `reached`.
    fn report(lists: &[InFlight], slots: Vec<MarkerSlot>, reached: Vec<u32>) -> crate::DeviceLostReport {
        let info = super::super::LostInfo { list: hung_list(slots), open_at: reached.clone(), completed_at: reached, ..Default::default() };
        assemble(lists, info)
    }

    #[test]
    fn a_hang_after_the_last_pop_names_its_list() {
        // Frame 1 popped its group (event 2 reached), then hung in a dispatch outside it; frame 2
        // has groups and did not start. The numbers alone would name frame 2.
        let lists = [in_flight(1, "frame 1", &grouped(0)), in_flight(2, "frame 2", &grouped(2))];
        let r = report(&lists, vec![slot(0, 1, 1, false), slot(1, 2, 2, false)], vec![2]);
        assert_eq!(r.list, "frame 1");
        assert!(r.open_groups.is_empty(), "{r:?}");
        assert_eq!(r.last_completed.as_deref(), Some("shadows"));
    }

    #[test]
    fn a_hang_in_a_list_without_groups_names_it() {
        // Frame 1 (groups) finished; the upload list has none and hung. The numbers alone would
        // name frame 1, the list holding the last number reached.
        let lists = [in_flight(1, "frame 1", &grouped(0)), in_flight(2, "upload", &[])];
        let r = report(&lists, vec![slot(0, 1, 1, true), slot(1, 2, 2, false)], vec![2]);
        assert_eq!(r.list, "upload");
        assert!(r.open_groups.is_empty() && r.last_completed.is_none(), "{r:?}");
    }

    #[test]
    fn the_earliest_unfinished_submission_wins_over_recording_order() {
        // Four lists, recorded in another order than submitted: the slot order (tickets) is
        // not the queue order. Submitted 1 and 2 finished; 3 (list 4, in its group) hung; 4
        // never started. A slot never submitted and a failed submission count for nothing.
        let lists = [in_flight(1, "a", &grouped(0)), in_flight(2, "b", &grouped(2)), in_flight(3, "c", &grouped(4)), in_flight(4, "d", &grouped(6))];
        let slots = vec![
            slot(0, 3, 4, false),
            slot(1, 1, 1, true),
            slot(2, 4, 3, false),
            slot(3, 2, 2, true),
            MarkerSlot { owner: u32::MAX, list: 0, submitted: 0, end_word: 0, queue: 0 },
            slot(5, 9, 0, false),
        ];
        let r = report(&lists, slots, vec![2, 4, 7]);
        assert_eq!(r.list, "d");
        assert_eq!(r.open_groups, ["shadows"]);
        // Every list ended: the backend names none, and the numbers decide.
        assert_eq!(hung_list(vec![slot(0, 1, 1, true), slot(1, 2, 2, true)]), None);
    }

    /// A recorded list (ticket 0, list 7) submitted as the queue's 1st and 3rd submission, with
    /// list 8 (ticket 1) as the 2nd. Both submissions of list 7 share its slot.
    #[test]
    fn a_resubmitted_list_that_hung_first_is_named() {
        // The 1st submission was still running when the 3rd claimed the slot: the slot keeps
        // the 1st's number. The 1st hung (its end word is 0), so list 8 never finished either.
        let first = slot(0, 7, 1, false);
        let number = claimed(first, 0, true, 3);
        assert_eq!(number, 1);
        assert_eq!(hung_list(vec![slot(0, 7, number, false), slot(1, 8, 2, false)]), Some(7));
    }

    #[test]
    fn a_resubmitted_list_after_its_runs_finished_takes_the_new_number() {
        // The 1st submission had finished when the 3rd claimed the slot: the 3rd's number. List
        // 8 (the 2nd) hung, so the 3rd never started and the end word is still the 1st's.
        let number = claimed(slot(0, 7, 1, true), 0, false, 3);
        assert_eq!(number, 3);
        assert_eq!(hung_list(vec![slot(0, 7, number, true), slot(1, 8, 2, false)]), Some(8));
        // The 3rd hung after list 8 finished: list 7 is named.
        assert_eq!(hung_list(vec![slot(0, 7, number, false), slot(1, 8, 2, true)]), Some(7));
        // Another list's slot (an older ticket) never keeps its number.
        assert_eq!(claimed(slot(5, 9, 4, false), 0, true, 6), 6);
    }

    #[test]
    fn each_queue_names_its_earliest_unfinished_list() {
        // Main (queue 0) hung in list 3; the compute queue (1) finished list 2 and was cut short
        // in list 4; list 5 (main) never started.
        let on = |queue, s: MarkerSlot| MarkerSlot { queue, ..s };
        let slots = vec![on(0, slot(0, 1, 1, true)), on(1, slot(1, 2, 2, true)), on(0, slot(2, 3, 3, false)), on(1, slot(3, 4, 4, false)), on(0, slot(4, 5, 5, false))];
        assert_eq!(unfinished_lists(slots.clone()), [3, 4]);
        assert_eq!(hung_list(slots), Some(3));
        // A queue whose lists all ended names none.
        assert_eq!(unfinished_lists(vec![on(0, slot(0, 1, 1, false)), on(2, slot(1, 2, 2, true))]), [1]);
    }

    #[test]
    fn only_the_latest_submission_of_a_slot_checks_its_end_word() {
        // Submission 1 of ticket 0 completed while submission 3 (the same list) had begun and
        // zeroed the end word: no telling, not a loss.
        assert_eq!(slot_ended(0, 3, 0, 1, 0), None);
        assert_eq!(slot_ended(0, 3, 0, 3, end_value(0)), Some(true));
        assert_eq!(slot_ended(0, 3, 0, 3, 0), Some(false));
        // Another list took the slot since.
        assert_eq!(slot_ended(MARKER_SLOTS, 4, 0, 3, 0), None);
    }
}

#[cfg(test)]
mod queue_lock_tests {
    /// Every queue call holds the queue lock (spec §4.1): within 3 lines after a `hold()`.
    #[test]
    fn every_queue_call_holds_the_lock() {
        let calls = [".queue_submit(", "queue_bind_sparse(", ".queue_present(", ".queue_idle("];
        for (name, src) in [
            ("mod.rs", include_str!("mod.rs")),
            ("cross.rs", include_str!("cross.rs")),
            ("resource.rs", include_str!("resource.rs")),
            ("swapchain.rs", include_str!("swapchain.rs")),
            ("video.rs", include_str!("video.rs")),
            ("video_decode.rs", include_str!("video_decode.rs")),
        ] {
            let lines: Vec<&str> = src.lines().collect();
            for (i, l) in lines.iter().enumerate() {
                if l.trim_start().starts_with("//") || l.contains("\"") || !calls.iter().any(|c| l.contains(c)) {
                    continue;
                }
                assert!(!l.contains(".queue_wait_idle(") || l.contains("the caller's queue_lock"), "{name}:{}: `queue_idle`, which skips a lost device", i + 1);
                // The lock of the queue called: `queue_lock_for(q)`, and `q` is what the call names.
                let from = i.saturating_sub(3);
                let held = lines[from..i].iter().filter_map(|p| p.split_once("queue_lock_for(")).filter_map(|(_, rest)| rest.split_once(");")).any(|(q, _)| l.contains(&format!("{q},")) || l.contains(&format!("{q})")));
                assert!(held, "{name}:{} calls a queue without that queue's lock", i + 1);
            }
        }
    }

    #[test]
    fn queue_plans_round_trip_through_native_handles() {
        use super::{MAIN, QueuePlan};
        for plan in [
            QueuePlan { queues: vec![(0, 0)], compute: MAIN, copy: MAIN },
            QueuePlan { queues: vec![(0, 0), (2, 0), (1, 0)], compute: 1, copy: 2 },
            QueuePlan { queues: vec![(0, 0), (2, 0)], compute: 1, copy: 1 },
            QueuePlan { queues: vec![(0, 0), (0, 1), (0, 2)], compute: 1, copy: 2 },
        ] {
            assert_eq!(QueuePlan::from_native(&plan.to_native()), plan);
        }
    }

    #[test]
    fn chosen_bits_round_trip() {
        let mut c = super::Chosen::from_bits(0);
        assert_eq!(c.bits(), 0);
        c.bindless = true;
        c.indexing = true;
        assert_eq!(c.bits(), 1 | 1 << 25);
        c.timeline = true;
        assert_eq!(super::Chosen::from_bits(c.bits()), super::Chosen { extensions: Vec::new(), ..c.clone() });
        let all = (1u64 << 26) - 1;
        assert_eq!(super::Chosen::from_bits(all).bits(), all);
    }

    /// The bits someone else's device declares are a public contract: they never move.
    #[test]
    fn public_feature_bits_are_the_chosen_ones() {
        let only = |bits: u64| super::Chosen::from_bits(bits);
        assert_eq!(only(crate::NATIVE_VULKAN_TIMELINE_SEMAPHORE), super::Chosen { timeline: true, ..Default::default() });
        assert_eq!(only(crate::NATIVE_VULKAN_DYNAMIC_RENDERING), super::Chosen { dynamic_rendering: true, ..Default::default() });
        assert_eq!(only(crate::NATIVE_VULKAN_MULTIVIEW), super::Chosen { multiview: true, ..Default::default() });
        assert_eq!(only(crate::NATIVE_VULKAN_FRAGMENT_DENSITY_MAP), super::Chosen { density_map: true, ..Default::default() });
        assert_eq!(only(crate::NATIVE_VULKAN_PRESENT_WAIT), super::Chosen { present_wait: true, ..Default::default() });
    }
}
