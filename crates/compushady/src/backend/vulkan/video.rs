//! H.264 encoding through Vulkan Video (VK_KHR_video_encode_queue + VK_KHR_video_encode_h264).
//!
//! An encoder copies each NV12 picture into an image of its own on the main queue (the
//! picture's size rounded up to macroblocks, cropped back by the SPS), then encodes it on one of
//! the device's video encode queues (the encoders spread over them): an IDR frame, or a P frame
//! referencing the previous frame. Two DPB slots alternate as the reconstructed picture and the
//! reference. The bitstream buffer is host visible and read once the encode fence signals; IDR
//! frames get the SPS and PPS, which Vulkan never writes, from
//! `vkGetEncodedVideoSessionParametersKHR`.

use std::ptr;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::native as std_video;

use super::resource::{Kind, VulkanResource};
use super::{Logical, lost_or, vkerr};
use crate::backend::{HeapType, ResourceImpl, VideoEncoderImpl};
use crate::{Error, Result, VideoEncoderDesc};

/// One queue of the encode family.
pub(crate) struct EncodeQueue {
    pub queue: vk::Queue,
    /// Guards the queue (external synchronization).
    pub lock: Arc<Mutex<()>>,
}

/// The device's video encode queues (a family of its own, with H.264 encode). A GPU with several
/// encoder engines has a queue for each, and a queue uses one engine only: every encoder keeps to
/// one queue, the least loaded when it is created.
pub(crate) struct VideoQueue {
    /// Never empty.
    pub queues: Vec<EncodeQueue>,
    /// What the live encoders of each queue ask of it, in pixels a second.
    pub load: Mutex<Vec<u64>>,
    pub family: u32,
    pub instance_fns: ash::khr::video_queue::Instance,
    pub fns: ash::khr::video_queue::Device,
    pub encode_fns: ash::khr::video_encode_queue::Device,
}

impl VideoQueue {
    /// The least loaded queue (the first of equals), with `load` added to it.
    fn take(&self, load: u64) -> usize {
        let mut all = self.load.lock().unwrap_or_else(|e| e.into_inner());
        let index = least_loaded(&all);
        all[index] += load;
        index
    }

    fn give_back(&self, index: usize, load: u64) {
        self.load.lock().unwrap_or_else(|e| e.into_inner())[index] -= load;
    }
}

/// The index of the smallest load, the first of equals.
fn least_loaded(loads: &[u64]) -> usize {
    (0..loads.len()).min_by_key(|&i| loads[i]).unwrap_or(0)
}

/// The device extensions video encoding needs (synchronization2 too below Vulkan 1.3).
pub(crate) const EXTENSIONS: [&std::ffi::CStr; 3] = [ash::khr::video_queue::NAME, ash::khr::video_encode_queue::NAME, ash::khr::video_encode_h264::NAME];

/// The first family with H.264 encode, from the video properties of each family, and its number
/// of queues.
pub(crate) unsafe fn encode_family(i: &ash::Instance, physical: vk::PhysicalDevice) -> Option<(u32, u32)> {
    unsafe {
        let n = i.get_physical_device_queue_family_properties2_len(physical);
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); n];
        let mut props: Vec<vk::QueueFamilyProperties2> = video.iter_mut().map(|v| vk::QueueFamilyProperties2::default().push_next(v)).collect();
        i.get_physical_device_queue_family_properties2(physical, &mut props);
        let families: Vec<(vk::QueueFlags, u32)> = props.iter().map(|p| (p.queue_family_properties.queue_flags, p.queue_family_properties.queue_count)).collect();
        drop(props);
        (0..n)
            .find(|&f| families[f].0.contains(vk::QueueFlags::VIDEO_ENCODE_KHR) && families[f].1 > 0 && video[f].video_codec_operations.contains(vk::VideoCodecOperationFlagsKHR::ENCODE_H264))
            .map(|f| (f as u32, families[f].1))
    }
}

pub(super) const NV12: vk::Format = vk::Format::G8_B8R8_2PLANE_420_UNORM;
const DPB_SLOTS: u32 = 2;
/// log2(MaxFrameNum) of the SPS.
const LOG2_MAX_FRAME_NUM: u32 = 16;

/// The H.264 High profile, 8-bit 4:2:0, chained into `profile`.
fn make_profile<'a>(h264: &'a mut vk::VideoEncodeH264ProfileInfoKHR<'static>) -> vk::VideoProfileInfoKHR<'a> {
    vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::ENCODE_H264)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .push_next(h264)
}

fn h264_profile() -> vk::VideoEncodeH264ProfileInfoKHR<'static> {
    vk::VideoEncodeH264ProfileInfoKHR::default().std_profile_idc(std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH)
}

pub(super) fn align(v: u64, a: u64) -> u64 {
    if a <= 1 { v } else { v.div_ceil(a) * a }
}

/// The lowest level whose frame size (MaxFS, macroblocks) holds `mbs`, at most `max`.
fn level(mbs: u32, max: std_video::StdVideoH264LevelIdc) -> std_video::StdVideoH264LevelIdc {
    let l = match mbs {
        0..=8192 => std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_1,
        8193..=22080 => std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_0,
        22081..=36864 => std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_1,
        _ => std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_0,
    };
    l.min(max)
}

struct Frame {
    /// The next frame's frame_num (0 after an IDR frame is encoded... and before the first).
    frame_num: u32,
    idr_pic_id: u16,
    /// The DPB slot the next frame reconstructs into.
    slot: u32,
    /// The reference (previous frame) in the other slot, when there is one.
    reference: Option<std_video::StdVideoEncodeH264ReferenceInfo>,
    /// The session was reset and its rate control set.
    started: bool,
    /// The images left UNDEFINED.
    picture_used: bool,
    dpb_used: bool,
}

struct Memory(Vec<vk::DeviceMemory>);

pub struct VulkanVideoEncoder {
    logical: Arc<Logical>,
    desc: VideoEncoderDesc,
    coded: vk::Extent2D,
    /// The encode queue it uses (`VideoQueue::queues`) and its share of that queue's load.
    queue: usize,
    load: u64,
    session: vk::VideoSessionKHR,
    params: vk::VideoSessionParametersKHR,
    memory: Memory,
    /// SPS and PPS, Annex B.
    headers: Vec<u8>,
    picture: vk::Image,
    picture_view: vk::ImageView,
    dpb: vk::Image,
    dpb_view: vk::ImageView,
    bitstream: vk::Buffer,
    bitstream_size: u64,
    bitstream_map: *const u8,
    query_pool: vk::QueryPool,
    pool: vk::CommandPool,
    /// The copy into the picture: a command buffer of the main family and its fence.
    copy_pool: vk::CommandPool,
    copy_cmd: vk::CommandBuffer,
    copy_fence: vk::Fence,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    rate_mode: vk::VideoEncodeRateControlModeFlagsKHR,
    max_bitrate: u64,
    frame: Mutex<Frame>,
}

// Raw Vulkan handles are plain integers; recording and submission are serialized by `frame`.
unsafe impl Send for VulkanVideoEncoder {}
unsafe impl Sync for VulkanVideoEncoder {}

fn video(logical: &Logical) -> Result<&VideoQueue> {
    logical.video.as_ref().ok_or_else(|| Error::Unsupported("video encoding on this device (open it with BackendOptions::video or COMPUSHADY_VIDEO=1; needs VK_KHR_video_encode_h264 and an H.264 encode queue)".into()))
}

/// A failed Vulkan call, named.
pub(super) fn at(what: &'static str) -> impl Fn(vk::Result) -> Error {
    move |e| Error::Backend(format!("{what}: {e}"))
}

pub(super) unsafe fn allocate(logical: &Logical, req: vk::MemoryRequirements, heap_type: HeapType) -> Result<vk::DeviceMemory> {
    let index = logical.memory_type(req.memory_type_bits, heap_type)?;
    logical.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(index)).map_err(vkerr)
}

impl VulkanVideoEncoder {
    pub fn new(logical: Arc<Logical>, desc: &VideoEncoderDesc) -> Result<Self> {
        let vq = video(&logical)?;
        let d = &logical.device;
        let mut h264 = h264_profile();
        let profile = make_profile(&mut h264);
        let profiles = [profile];
        let mut caps_h264 = vk::VideoEncodeH264CapabilitiesKHR::default();
        let mut caps_encode = vk::VideoEncodeCapabilitiesKHR::default();
        let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut caps_encode).push_next(&mut caps_h264);
        unsafe { (vq.instance_fns.fp().get_physical_device_video_capabilities_khr)(logical.physical, &profiles[0], &mut caps) }
            .result()
            .map_err(|e| Error::Unsupported(format!("H.264 High profile encoding: {e}")))?;
        let (granularity, min_extent, max_extent) = (caps.picture_access_granularity, caps.min_coded_extent, caps.max_coded_extent);
        let (offset_alignment, size_alignment) = (caps.min_bitstream_buffer_offset_alignment, caps.min_bitstream_buffer_size_alignment);
        let (max_slots, max_refs, header_version) = (caps.max_dpb_slots, caps.max_active_reference_pictures, caps.std_header_version);
        let _ = caps;
        let gw = granularity.width.max(16);
        let gh = granularity.height.max(16);
        let coded = vk::Extent2D { width: desc.width.div_ceil(gw) * gw, height: desc.height.div_ceil(gh) * gh };
        if coded.width < min_extent.width || coded.height < min_extent.height || coded.width > max_extent.width || coded.height > max_extent.height {
            return Err(Error::Unsupported(format!(
                "a {}x{} video ({}x{} to {}x{} on this device)",
                desc.width, desc.height, min_extent.width, min_extent.height, max_extent.width, max_extent.height
            )));
        }
        if max_slots < DPB_SLOTS || max_refs < 1 {
            return Err(Error::Unsupported("P frames (two DPB slots, one active reference)".into()));
        }
        let modes = caps_encode.rate_control_modes;
        let rate_mode = if modes.contains(vk::VideoEncodeRateControlModeFlagsKHR::VBR) {
            vk::VideoEncodeRateControlModeFlagsKHR::VBR
        } else if modes.contains(vk::VideoEncodeRateControlModeFlagsKHR::CBR) {
            vk::VideoEncodeRateControlModeFlagsKHR::CBR
        } else {
            vk::VideoEncodeRateControlModeFlagsKHR::DEFAULT
        };
        let max_bitrate = if caps_encode.max_bitrate > 0 { caps_encode.max_bitrate } else { u64::MAX };
        let feedback = vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BUFFER_OFFSET | vk::VideoEncodeFeedbackFlagsKHR::BITSTREAM_BYTES_WRITTEN;
        if !caps_encode.supported_encode_feedback_flags.contains(feedback) {
            return Err(Error::Unsupported("video encode feedback (bitstream offset and size)".into()));
        }
        let (max_level, syntax) = (caps_h264.max_level_idc, caps_h264.std_syntax_flags);

        // NV12 as the encode source and the DPB.
        let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        for usage in [vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR, vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR] {
            let info = vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(usage).push_next(&mut list);
            let get = vq.instance_fns.fp().get_physical_device_video_format_properties_khr;
            let mut n = 0u32;
            unsafe { get(logical.physical, &info, &mut n, ptr::null_mut()) }.result().map_err(at("get"))?;
            let mut formats = vec![vk::VideoFormatPropertiesKHR::default(); n as usize];
            unsafe { get(logical.physical, &info, &mut n, formats.as_mut_ptr()) }.result().map_err(at("get"))?;
            if !formats.iter().any(|f| f.format == NV12) {
                return Err(Error::Unsupported(format!("NV12 pictures for {usage:?}")));
            }
        }

        let load = (coded.width as u64 * coded.height as u64).saturating_mul(desc.fps.max(1) as u64);
        let mut enc = Self {
            logical: logical.clone(),
            desc: *desc,
            coded,
            queue: vq.take(load),
            load,
            session: vk::VideoSessionKHR::null(),
            params: vk::VideoSessionParametersKHR::null(),
            memory: Memory(Vec::new()),
            headers: Vec::new(),
            picture: vk::Image::null(),
            picture_view: vk::ImageView::null(),
            dpb: vk::Image::null(),
            dpb_view: vk::ImageView::null(),
            bitstream: vk::Buffer::null(),
            bitstream_size: 0,
            bitstream_map: ptr::null(),
            query_pool: vk::QueryPool::null(),
            pool: vk::CommandPool::null(),
            copy_pool: vk::CommandPool::null(),
            copy_cmd: vk::CommandBuffer::null(),
            copy_fence: vk::Fence::null(),
            cmd: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            rate_mode,
            max_bitrate,
            frame: Mutex::new(Frame { frame_num: 0, idr_pic_id: 0, slot: 0, reference: None, started: false, picture_used: false, dpb_used: false }),
        };
        // From here on Drop releases what was made.
        unsafe {
            // The session and its memory.
            let info = vk::VideoSessionCreateInfoKHR::default()
                .queue_family_index(vq.family)
                .video_profile(&profiles[0])
                .picture_format(NV12)
                .max_coded_extent(coded)
                .reference_picture_format(NV12)
                .max_dpb_slots(DPB_SLOTS)
                .max_active_reference_pictures(1)
                .std_header_version(&header_version);
            (vq.fns.fp().create_video_session_khr)(d.handle(), &info, ptr::null(), &mut enc.session).result().map_err(at("create_video_session_khr"))?;
            let get = vq.fns.fp().get_video_session_memory_requirements_khr;
            let mut n = 0u32;
            get(d.handle(), enc.session, &mut n, ptr::null_mut()).result().map_err(at("handle"))?;
            let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); n as usize];
            get(d.handle(), enc.session, &mut n, reqs.as_mut_ptr()).result().map_err(at("handle"))?;
            let mut binds = Vec::new();
            for r in &reqs {
                let m = allocate(&logical, r.memory_requirements, HeapType::Default)?;
                enc.memory.0.push(m);
                binds.push(vk::BindVideoSessionMemoryInfoKHR::default().memory_bind_index(r.memory_bind_index).memory(m).memory_offset(0).memory_size(r.memory_requirements.size));
            }
            if !binds.is_empty() {
                (vq.fns.fp().bind_video_session_memory_khr)(d.handle(), enc.session, binds.len() as u32, binds.as_ptr()).result().map_err(at("bind_video_session_memory_khr"))?;
            }

            // SPS and PPS.
            let mbs = (coded.width / 16, coded.height / 16);
            let mut sps: std_video::StdVideoH264SequenceParameterSet = std::mem::zeroed();
            sps.flags.set_frame_mbs_only_flag(1);
            sps.flags.set_direct_8x8_inference_flag(1);
            sps.profile_idc = std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH;
            sps.level_idc = level(mbs.0 * mbs.1, max_level);
            sps.chroma_format_idc = std_video::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
            sps.log2_max_frame_num_minus4 = (LOG2_MAX_FRAME_NUM - 4) as u8;
            sps.pic_order_cnt_type = std_video::StdVideoH264PocType_STD_VIDEO_H264_POC_TYPE_2;
            sps.max_num_ref_frames = 1;
            sps.pic_width_in_mbs_minus1 = mbs.0 - 1;
            sps.pic_height_in_map_units_minus1 = mbs.1 - 1;
            if coded.width != desc.width || coded.height != desc.height {
                // In chroma samples (2 luma samples for 4:2:0).
                sps.flags.set_frame_cropping_flag(1);
                sps.frame_crop_right_offset = (coded.width - desc.width) / 2;
                sps.frame_crop_bottom_offset = (coded.height - desc.height) / 2;
            }
            let mut pps: std_video::StdVideoH264PictureParameterSet = std::mem::zeroed();
            pps.flags.set_entropy_coding_mode_flag(1);
            pps.flags.set_transform_8x8_mode_flag(syntax.contains(vk::VideoEncodeH264StdFlagsKHR::TRANSFORM_8X8_MODE_FLAG_SET) as u32);
            pps.flags.set_deblocking_filter_control_present_flag(1);
            let spss = [sps];
            let ppss = [pps];
            let add = vk::VideoEncodeH264SessionParametersAddInfoKHR::default().std_sp_ss(&spss).std_pp_ss(&ppss);
            let mut h264_params = vk::VideoEncodeH264SessionParametersCreateInfoKHR::default().max_std_sps_count(1).max_std_pps_count(1).parameters_add_info(&add);
            let info = vk::VideoSessionParametersCreateInfoKHR::default().video_session(enc.session).push_next(&mut h264_params);
            (vq.fns.fp().create_video_session_parameters_khr)(d.handle(), &info, ptr::null(), &mut enc.params).result().map_err(at("create_video_session_parameters_khr"))?;
            let mut h264_get = vk::VideoEncodeH264SessionParametersGetInfoKHR::default().write_std_sps(true).write_std_pps(true);
            let get_info = vk::VideoEncodeSessionParametersGetInfoKHR::default().video_session_parameters(enc.params).push_next(&mut h264_get);
            let get = vq.encode_fns.fp().get_encoded_video_session_parameters_khr;
            let mut size = 0usize;
            get(d.handle(), &get_info, ptr::null_mut(), &mut size, ptr::null_mut()).result().map_err(at("handle"))?;
            enc.headers = vec![0u8; size];
            get(d.handle(), &get_info, ptr::null_mut(), &mut size, enc.headers.as_mut_ptr().cast()).result().map_err(at("handle"))?;
            enc.headers.truncate(size);

            // The picture (copied into on the main queue, read by the encode queue) and the DPB.
            let main = logical.main().family;
            let families = [main, vq.family];
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(NV12)
                .extent(vk::Extent3D { width: coded.width, height: coded.height, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::VIDEO_ENCODE_SRC_KHR | vk::ImageUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(&families)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut list);
            enc.picture = d.create_image(&info, None).map_err(at("create_image"))?;
            let m = allocate(&logical, d.get_image_memory_requirements(enc.picture), HeapType::Default)?;
            enc.memory.0.push(m);
            d.bind_image_memory(enc.picture, m, 0).map_err(at("bind_image_memory"))?;
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(NV12)
                .extent(vk::Extent3D { width: coded.width, height: coded.height, depth: 1 })
                .mip_levels(1)
                .array_layers(DPB_SLOTS)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::VIDEO_ENCODE_DPB_KHR)
                .sharing_mode(vk::SharingMode::EXCLUSIVE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .push_next(&mut list);
            enc.dpb = d.create_image(&info, None).map_err(at("create_image"))?;
            let m = allocate(&logical, d.get_image_memory_requirements(enc.dpb), HeapType::Default)?;
            enc.memory.0.push(m);
            d.bind_image_memory(enc.dpb, m, 0).map_err(at("bind_image_memory"))?;
            let view = |image, view_type, layers| {
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers);
                d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(NV12).subresource_range(range), None).map_err(at("create_image_view"))
            };
            enc.picture_view = view(enc.picture, vk::ImageViewType::TYPE_2D, 1)?;
            enc.dpb_view = view(enc.dpb, vk::ImageViewType::TYPE_2D_ARRAY, DPB_SLOTS)?;

            // The bitstream: room for an uncompressed frame, host visible.
            enc.bitstream_size = align(coded.width as u64 * coded.height as u64 * 3 / 2 + 65536, size_alignment.max(offset_alignment));
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let info = vk::BufferCreateInfo::default().size(enc.bitstream_size).usage(vk::BufferUsageFlags::VIDEO_ENCODE_DST_KHR).push_next(&mut list);
            enc.bitstream = d.create_buffer(&info, None).map_err(at("create_buffer"))?;
            let m = allocate(&logical, d.get_buffer_memory_requirements(enc.bitstream), HeapType::Readback)?;
            enc.memory.0.push(m);
            d.bind_buffer_memory(enc.bitstream, m, 0).map_err(at("bind_buffer_memory"))?;
            enc.bitstream_map = d.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(at("map_memory"))? as *const u8;

            // Encode feedback: where the frame went and how long it is.
            let mut qh264 = h264_profile();
            let mut qprofile = make_profile(&mut qh264);
            let mut qfeedback = vk::QueryPoolVideoEncodeFeedbackCreateInfoKHR::default().encode_feedback_flags(feedback);
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::VIDEO_ENCODE_FEEDBACK_KHR).query_count(1).push_next(&mut qfeedback).push_next(&mut qprofile);
            enc.query_pool = d.create_query_pool(&info, None).map_err(at("create_query_pool"))?;

            enc.pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(vq.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(vkerr)?;
            enc.cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(enc.pool).command_buffer_count(1)).map_err(at("allocate_command_buffers"))?[0];
            enc.fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(at("create_fence"))?;
            enc.copy_pool = d
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(main).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
                .map_err(at("create_command_pool"))?;
            enc.copy_cmd = d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(enc.copy_pool).command_buffer_count(1)).map_err(at("allocate_command_buffers"))?[0];
            enc.copy_fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(at("create_fence"))?;
        }
        Ok(enc)
    }

    /// Copy the NV12 texture into the picture image, on the main queue after the work submitted
    /// so far, and wait for it. The queue's lock is held for the submission only: the wait (for
    /// all that work) does not hold back other submissions.
    unsafe fn copy_in(&self, src: vk::Image, frame: &mut Frame) -> Result<()> {
        let d = &self.logical.device;
        let main = self.logical.main();
        let cmd = self.copy_cmd;
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            super::full_barrier(d, cmd);
            let from = if frame.picture_used { vk::ImageLayout::VIDEO_ENCODE_SRC_KHR } else { vk::ImageLayout::UNDEFINED };
            let pre = [image_barrier(self.picture, from, vk::ImageLayout::TRANSFER_DST_OPTIMAL, 1)];
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &pre);
            let plane = |aspect, w, h| {
                let layers = vk::ImageSubresourceLayers::default().aspect_mask(aspect).layer_count(1);
                vk::ImageCopy::default().src_subresource(layers).dst_subresource(layers).extent(vk::Extent3D { width: w, height: h, depth: 1 })
            };
            let (w, h) = (self.desc.width, self.desc.height);
            let regions = [plane(vk::ImageAspectFlags::PLANE_0, w, h), plane(vk::ImageAspectFlags::PLANE_1, w / 2, h / 2)];
            d.cmd_copy_image(cmd, src, vk::ImageLayout::GENERAL, self.picture, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
            d.end_command_buffer(cmd).map_err(at("end_command_buffer (copy)"))?;
            let cmds = [cmd];
            {
                let _queue = main.cmd.lock().unwrap();
                let _q = self.logical.queue_lock_for(main.queue);
                d.queue_submit(main.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.copy_fence).map_err(lost_or("unable to copy the video picture"))?;
            }
            d.wait_for_fences(&[self.copy_fence], true, u64::MAX).map_err(lost_or("unable to copy the video picture"))?;
            d.reset_fences(&[self.copy_fence]).map_err(at("reset_fences"))?;
        }
        frame.picture_used = true;
        Ok(())
    }

    fn rate_layer(&self) -> vk::VideoEncodeRateControlLayerInfoKHR<'static> {
        let bitrate = self.desc.bitrate.min(self.max_bitrate);
        let max = if self.rate_mode == vk::VideoEncodeRateControlModeFlagsKHR::VBR { bitrate.saturating_mul(2).min(self.max_bitrate) } else { bitrate };
        vk::VideoEncodeRateControlLayerInfoKHR::default().average_bitrate(bitrate).max_bitrate(max).frame_rate_numerator(self.desc.fps).frame_rate_denominator(1)
    }
}

pub(super) fn image_barrier(image: vk::Image, from: vk::ImageLayout, to: vk::ImageLayout, layers: u32) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier::default()
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .old_layout(from)
        .new_layout(to)
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .subresource_range(vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers))
}

impl VideoEncoderImpl for VulkanVideoEncoder {
    fn encode(&self, picture: &dyn ResourceImpl, idr: bool) -> Result<Vec<u8>> {
        let src = picture.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: src_image, .. } = src.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let vq = video(&self.logical)?;
        let d = &self.logical.device;
        let mut frame = self.frame.lock().unwrap();
        unsafe { self.copy_in(src_image, &mut *frame)? };

        let idr = idr || frame.reference.is_none();
        if idr {
            frame.frame_num = 0;
        }
        let slot = frame.slot;
        let poc = (2 * frame.frame_num) as i32;
        let pic_type = if idr { std_video::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_IDR } else { std_video::StdVideoH264PictureType_STD_VIDEO_H264_PICTURE_TYPE_P };
        let mut this_ref: std_video::StdVideoEncodeH264ReferenceInfo = unsafe { std::mem::zeroed() };
        this_ref.primary_pic_type = pic_type;
        this_ref.FrameNum = frame.frame_num;
        this_ref.PicOrderCnt = poc;
        let prev_ref = if idr { None } else { frame.reference };

        // Std picture, slice and reference lists.
        let mut lists: std_video::StdVideoEncodeH264ReferenceListsInfo = unsafe { std::mem::zeroed() };
        lists.RefPicList0 = [0xff; 32];
        lists.RefPicList1 = [0xff; 32];
        if prev_ref.is_some() {
            lists.RefPicList0[0] = (1 - slot) as u8;
        }
        let mut pic: std_video::StdVideoEncodeH264PictureInfo = unsafe { std::mem::zeroed() };
        pic.flags.set_IdrPicFlag(idr as u32);
        pic.flags.set_is_reference(1);
        pic.idr_pic_id = frame.idr_pic_id;
        pic.primary_pic_type = pic_type;
        pic.frame_num = frame.frame_num;
        pic.PicOrderCnt = poc;
        pic.pRefLists = &lists;
        let mut slice: std_video::StdVideoEncodeH264SliceHeader = unsafe { std::mem::zeroed() };
        slice.slice_type = if idr { std_video::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_I } else { std_video::StdVideoH264SliceType_STD_VIDEO_H264_SLICE_TYPE_P };
        let nalus = [vk::VideoEncodeH264NaluSliceInfoKHR::default().std_slice_header(&slice)];
        let mut h264_pic = vk::VideoEncodeH264PictureInfoKHR::default().nalu_slice_entries(&nalus).std_picture_info(&pic);

        // Reference slots: the setup (reconstructed) picture, and the previous frame's.
        let setup_res = vk::VideoPictureResourceInfoKHR::default().coded_extent(self.coded).base_array_layer(slot).image_view_binding(self.dpb_view);
        let ref_res = vk::VideoPictureResourceInfoKHR::default().coded_extent(self.coded).base_array_layer(1 - slot).image_view_binding(self.dpb_view);
        let mut setup_dpb = vk::VideoEncodeH264DpbSlotInfoKHR::default().std_reference_info(&this_ref);
        let setup = vk::VideoReferenceSlotInfoKHR::default().slot_index(slot as i32).picture_resource(&setup_res).push_next(&mut setup_dpb);
        let prev_std = prev_ref.unwrap_or(this_ref);
        let mut ref_dpb = vk::VideoEncodeH264DpbSlotInfoKHR::default().std_reference_info(&prev_std);
        let reference = vk::VideoReferenceSlotInfoKHR::default().slot_index(1 - slot as i32).picture_resource(&ref_res).push_next(&mut ref_dpb);
        let references = [reference];
        let references: &[vk::VideoReferenceSlotInfoKHR] = if prev_ref.is_some() { &references } else { &[] };
        // Bound for the coding scope: the reference, and the setup picture not yet in a slot.
        let mut bound = references.to_vec();
        bound.push(vk::VideoReferenceSlotInfoKHR::default().slot_index(-1).picture_resource(&setup_res));

        // Rate control: set by the scope that resets the session, then named by every scope.
        let layers = [self.rate_layer()];
        let gop = self.desc.gop;
        let rated = self.rate_mode != vk::VideoEncodeRateControlModeFlagsKHR::DEFAULT;
        let src_res = vk::VideoPictureResourceInfoKHR::default().coded_extent(self.coded).image_view_binding(self.picture_view);
        let encode = vk::VideoEncodeInfoKHR::default()
            .dst_buffer(self.bitstream)
            .dst_buffer_offset(0)
            .dst_buffer_range(self.bitstream_size)
            .src_picture_resource(src_res)
            .setup_reference_slot(&setup)
            .reference_slots(references)
            .push_next(&mut h264_pic);

        let fns = vq.fns.fp();
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            let mut barriers = vec![image_barrier(self.picture, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::VIDEO_ENCODE_SRC_KHR, 1)];
            if !frame.dpb_used {
                barriers.push(image_barrier(self.dpb, vk::ImageLayout::UNDEFINED, vk::ImageLayout::VIDEO_ENCODE_DPB_KHR, DPB_SLOTS));
            }
            d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &barriers);
            d.cmd_reset_query_pool(self.cmd, self.query_pool, 0, 1);
            // As NVIDIA's samples: the scope that resets the session names a blank (default)
            // rate control state, resets and sets the rate control in one control command, and
            // encodes; later scopes name the state that was set.
            let mut h264_layers = [vk::VideoEncodeH264RateControlLayerInfoKHR::default()];
            let layers = [layers[0].push_next(&mut h264_layers[0])];
            let rate_info = || {
                let rate = vk::VideoEncodeRateControlInfoKHR::default().rate_control_mode(self.rate_mode);
                let h264 = vk::VideoEncodeH264RateControlInfoKHR::default().gop_frame_count(gop).idr_period(gop).temporal_layer_count(1);
                (if rated { rate.layers(&layers).virtual_buffer_size_in_ms(1000).initial_virtual_buffer_size_in_ms(500) } else { rate }, h264)
            };
            let (mut rate, mut h264_rate) = rate_info();
            let mut blank = vk::VideoEncodeRateControlInfoKHR::default();
            let mut begin = vk::VideoBeginCodingInfoKHR::default().video_session(self.session).video_session_parameters(self.params).reference_slots(&bound);
            if !frame.started {
                begin = begin.push_next(&mut blank);
            } else if rated {
                begin = begin.push_next(&mut rate).push_next(&mut h264_rate);
            }
            (fns.cmd_begin_video_coding_khr)(self.cmd, &begin);
            if !frame.started {
                let (mut rate, mut h264) = rate_info();
                let mut control = vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET);
                if rated {
                    control = control.flags(vk::VideoCodingControlFlagsKHR::RESET | vk::VideoCodingControlFlagsKHR::ENCODE_RATE_CONTROL).push_next(&mut rate).push_next(&mut h264);
                }
                (fns.cmd_control_video_coding_khr)(self.cmd, &control);
            }
            d.cmd_begin_query(self.cmd, self.query_pool, 0, vk::QueryControlFlags::empty());
            (vq.encode_fns.fp().cmd_encode_video_khr)(self.cmd, &encode);
            d.cmd_end_query(self.cmd, self.query_pool, 0);
            (fns.cmd_end_video_coding_khr)(self.cmd, &vk::VideoEndCodingInfoKHR::default());
            d.end_command_buffer(self.cmd).map_err(at("end_command_buffer (encode)"))?;
            let cmds = [self.cmd];
            {
                let q = &vq.queues[self.queue];
                let _queue = q.lock.lock().unwrap();
                let _q = self.logical.queue_lock_for(q.queue);
                d.queue_submit(q.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence).map_err(lost_or("unable to submit the video encode"))?;
            }
            d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(lost_or("unable to encode the video frame"))?;
            d.reset_fences(&[self.fence]).map_err(at("reset_fences"))?;
        }
        frame.started = true;
        frame.dpb_used = true;

        // [offset, bytes written, status]
        let mut result = [[0u32; 3]; 1];
        unsafe { d.get_query_pool_results(self.query_pool, 0, &mut result, vk::QueryResultFlags::WAIT | vk::QueryResultFlags::WITH_STATUS_KHR) }.map_err(at("get_query_pool_results"))?;
        let [offset, bytes, status] = result[0];
        if (status as i32) <= 0 {
            return Err(Error::Backend(format!("video encode failed (status {})", status as i32)));
        }
        if offset as u64 + bytes as u64 > self.bitstream_size {
            return Err(Error::Backend("video encode wrote past its bitstream buffer".into()));
        }
        let mut out = Vec::with_capacity(bytes as usize + if idr { self.headers.len() } else { 0 });
        if idr {
            out.extend_from_slice(&self.headers);
        }
        // SAFETY: mapped for the buffer's life; the fence wait made the GPU's writes visible
        // (host-coherent readback memory).
        out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.bitstream_map.add(offset as usize), bytes as usize) });

        frame.reference = Some(this_ref);
        frame.slot = 1 - slot;
        frame.frame_num = (frame.frame_num + 1) % (1 << LOG2_MAX_FRAME_NUM);
        if idr {
            frame.idr_pic_id = frame.idr_pic_id.wrapping_add(1);
        }
        Ok(out)
    }
}

impl Drop for VulkanVideoEncoder {
    fn drop(&mut self) {
        let d = &self.logical.device;
        unsafe {
            if let Some(vq) = self.logical.video.as_ref() {
                vq.give_back(self.queue, self.load);
                let q = &vq.queues[self.queue];
                let _queue = q.lock.lock().unwrap();
                let _q = self.logical.queue_lock_for(q.queue);
                self.logical.queue_idle(q.queue);
                let fns = vq.fns.fp();
                if self.params != vk::VideoSessionParametersKHR::null() {
                    (fns.destroy_video_session_parameters_khr)(d.handle(), self.params, ptr::null());
                }
                if self.session != vk::VideoSessionKHR::null() {
                    (fns.destroy_video_session_khr)(d.handle(), self.session, ptr::null());
                }
            }
            d.destroy_fence(self.fence, None);
            d.destroy_fence(self.copy_fence, None);
            d.destroy_command_pool(self.copy_pool, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.query_pool, None);
            d.destroy_buffer(self.bitstream, None);
            d.destroy_image_view(self.picture_view, None);
            d.destroy_image_view(self.dpb_view, None);
            d.destroy_image(self.picture, None);
            d.destroy_image(self.dpb, None);
            for m in self.memory.0.drain(..) {
                self.logical.free_memory(m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::least_loaded;

    #[test]
    fn encoders_spread_over_the_queues() {
        let mut loads = [0u64; 3];
        let mut place = |load: u64| {
            let q = least_loaded(&loads);
            loads[q] += load;
            q
        };
        assert_eq!([place(1), place(1), place(1), place(1)], [0, 1, 2, 0]);
        // A big one, then small ones around it.
        assert_eq!([place(10), place(1), place(1), place(1)], [1, 2, 0, 2]);
        assert_eq!(least_loaded(&[5]), 0);
    }
}
