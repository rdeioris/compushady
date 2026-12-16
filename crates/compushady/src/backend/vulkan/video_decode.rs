//! H.264 decoding through Vulkan Video (VK_KHR_video_decode_queue + VK_KHR_video_decode_h264).
//!
//! Pictures decode on the device's video decode queue into the layers of one image, the decoded
//! picture buffer; the main queue, after a semaphore, then copies the part shown into the
//! caller's texture. Where the device writes its output apart from the references
//! (`DPB_AND_OUTPUT_DISTINCT`), it is a second image that is copied. Vulkan takes the parameter
//! sets and the state of the references as structures and parses the slice headers itself: the
//! rest is in `crate::h264_decode`.

use std::ptr;
use std::sync::{Arc, Mutex};

use ash::vk;
use ash::vk::native as std_video;

use super::resource::{Kind, VulkanResource};
use super::video::{NV12, align, allocate, at, image_barrier};
use super::{Logical, lost_or};
use crate::backend::{HeapType, ResourceImpl, VideoDecoderImpl};
use crate::h264_decode::{Picture, Pps, ScalingLists, Sps, Stream};
use crate::{Error, Result, VideoCodec, VideoDecoderDesc};

/// The device's video decode queue.
pub(crate) struct DecodeQueue {
    pub queue: vk::Queue,
    pub family: u32,
    /// Guards the queue (external synchronization); the encoder's where they share it.
    pub lock: Arc<Mutex<()>>,
    /// The family tells how operations went.
    pub status: bool,
    pub instance_fns: ash::khr::video_queue::Instance,
    pub fns: ash::khr::video_queue::Device,
    pub decode_fns: ash::khr::video_decode_queue::Device,
}

/// The device extensions video decoding needs (synchronization2 too below Vulkan 1.3).
pub(crate) const EXTENSIONS: [&std::ffi::CStr; 3] = [ash::khr::video_queue::NAME, ash::khr::video_decode_queue::NAME, ash::khr::video_decode_h264::NAME];

/// The first family with H.264 decode, and whether it answers result status queries.
pub(crate) unsafe fn decode_family(i: &ash::Instance, physical: vk::PhysicalDevice) -> Option<(u32, bool)> {
    unsafe {
        let n = i.get_physical_device_queue_family_properties2_len(physical);
        let mut video = vec![vk::QueueFamilyVideoPropertiesKHR::default(); n];
        let mut status = vec![vk::QueueFamilyQueryResultStatusPropertiesKHR::default(); n];
        let mut props: Vec<vk::QueueFamilyProperties2> = video.iter_mut().zip(&mut status).map(|(v, s)| vk::QueueFamilyProperties2::default().push_next(v).push_next(s)).collect();
        i.get_physical_device_queue_family_properties2(physical, &mut props);
        let flags: Vec<vk::QueueFlags> = props.iter().map(|p| p.queue_family_properties.queue_flags).collect();
        drop(props);
        let f = (0..n).find(|&f| flags[f].contains(vk::QueueFlags::VIDEO_DECODE_KHR) && video[f].video_codec_operations.contains(vk::VideoCodecOperationFlagsKHR::DECODE_H264))?;
        Some((f as u32, status[f].query_result_status_support != 0))
    }
}

/// The H.264 High profile, 8-bit 4:2:0, chained into the result.
fn make_profile<'a>(h264: &'a mut vk::VideoDecodeH264ProfileInfoKHR<'static>) -> vk::VideoProfileInfoKHR<'a> {
    vk::VideoProfileInfoKHR::default()
        .video_codec_operation(vk::VideoCodecOperationFlagsKHR::DECODE_H264)
        .chroma_subsampling(vk::VideoChromaSubsamplingFlagsKHR::TYPE_420)
        .luma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .chroma_bit_depth(vk::VideoComponentBitDepthFlagsKHR::TYPE_8)
        .push_next(h264)
}

fn h264_profile() -> vk::VideoDecodeH264ProfileInfoKHR<'static> {
    vk::VideoDecodeH264ProfileInfoKHR::default()
        .std_profile_idc(std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH)
        .picture_layout(vk::VideoDecodeH264PictureLayoutFlagsKHR::PROGRESSIVE)
}

/// The position of `level_idc` among the levels, which is how Vulkan names them.
fn level(level_idc: u8) -> std_video::StdVideoH264LevelIdc {
    const LEVELS: [u8; 19] = [10, 11, 12, 13, 20, 21, 22, 30, 31, 32, 40, 41, 42, 50, 51, 52, 60, 61, 62];
    LEVELS.iter().position(|l| *l >= level_idc).unwrap_or(LEVELS.len() - 1) as std_video::StdVideoH264LevelIdc
}

fn scaling(lists: &ScalingLists) -> std_video::StdVideoH264ScalingLists {
    // The six 4x4 lists, the intra and inter luma 8x8 ones.
    let mut out = std_video::StdVideoH264ScalingLists { scaling_list_present_mask: 0xff, use_default_scaling_matrix_mask: 0, ScalingList4x4: lists.l4x4, ScalingList8x8: [[16; 64]; 6] };
    out.ScalingList8x8[..2].copy_from_slice(&lists.l8x8);
    out
}

/// `sps` for Vulkan, pointing into it and at `lists`.
fn std_sps(sps: &Sps, lists: &Option<std_video::StdVideoH264ScalingLists>, max_level: std_video::StdVideoH264LevelIdc) -> std_video::StdVideoH264SequenceParameterSet {
    let mut s: std_video::StdVideoH264SequenceParameterSet = unsafe { std::mem::zeroed() };
    let bit = |n: u32| (sps.constraints >> (7 - n) & 1) as u32;
    s.flags.set_constraint_set0_flag(bit(0));
    s.flags.set_constraint_set1_flag(bit(1));
    s.flags.set_constraint_set2_flag(bit(2));
    s.flags.set_constraint_set3_flag(bit(3));
    s.flags.set_constraint_set4_flag(bit(4));
    s.flags.set_constraint_set5_flag(bit(5));
    s.flags.set_frame_mbs_only_flag(1);
    s.flags.set_direct_8x8_inference_flag(sps.direct_8x8_inference as u32);
    s.flags.set_delta_pic_order_always_zero_flag(sps.delta_pic_order_always_zero as u32);
    s.flags.set_gaps_in_frame_num_value_allowed_flag(sps.gaps_in_frame_num_allowed as u32);
    s.profile_idc = match sps.profile_idc {
        66 => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_BASELINE,
        77 => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_MAIN,
        _ => std_video::StdVideoH264ProfileIdc_STD_VIDEO_H264_PROFILE_IDC_HIGH,
    };
    s.level_idc = level(sps.level_idc).min(max_level);
    s.chroma_format_idc = std_video::StdVideoH264ChromaFormatIdc_STD_VIDEO_H264_CHROMA_FORMAT_IDC_420;
    s.seq_parameter_set_id = sps.id as u8;
    s.log2_max_frame_num_minus4 = (sps.log2_max_frame_num - 4) as u8;
    s.pic_order_cnt_type = sps.poc_type as std_video::StdVideoH264PocType;
    s.offset_for_non_ref_pic = sps.offset_for_non_ref_pic;
    s.offset_for_top_to_bottom_field = sps.offset_for_top_to_bottom_field;
    s.log2_max_pic_order_cnt_lsb_minus4 = (sps.log2_max_poc_lsb - 4) as u8;
    s.num_ref_frames_in_pic_order_cnt_cycle = sps.offset_for_ref_frame.len() as u8;
    s.max_num_ref_frames = sps.max_num_ref_frames as u8;
    s.pic_width_in_mbs_minus1 = sps.width_mbs - 1;
    s.pic_height_in_map_units_minus1 = sps.height_mbs - 1;
    if sps.crop != [0; 4] {
        // In chroma samples (2 luma samples for 4:2:0).
        s.flags.set_frame_cropping_flag(1);
        [s.frame_crop_left_offset, s.frame_crop_right_offset, s.frame_crop_top_offset, s.frame_crop_bottom_offset] = sps.crop.map(|c| c / 2);
    }
    if !sps.offset_for_ref_frame.is_empty() {
        s.pOffsetForRefFrame = sps.offset_for_ref_frame.as_ptr();
    }
    if let Some(l) = lists {
        s.flags.set_seq_scaling_matrix_present_flag(1);
        s.pScalingLists = l;
    }
    s
}

fn std_pps(pps: &Pps, lists: &Option<std_video::StdVideoH264ScalingLists>) -> std_video::StdVideoH264PictureParameterSet {
    let mut p: std_video::StdVideoH264PictureParameterSet = unsafe { std::mem::zeroed() };
    p.flags.set_transform_8x8_mode_flag(pps.transform_8x8 as u32);
    p.flags.set_redundant_pic_cnt_present_flag(pps.redundant_pic_cnt as u32);
    p.flags.set_constrained_intra_pred_flag(pps.constrained_intra_pred as u32);
    p.flags.set_deblocking_filter_control_present_flag(pps.deblocking_control as u32);
    p.flags.set_weighted_pred_flag(pps.weighted_pred as u32);
    p.flags.set_bottom_field_pic_order_in_frame_present_flag(pps.bottom_field_pic_order_in_frame as u32);
    p.flags.set_entropy_coding_mode_flag(pps.cabac as u32);
    p.seq_parameter_set_id = pps.sps as u8;
    p.pic_parameter_set_id = pps.id as u8;
    p.num_ref_idx_l0_default_active_minus1 = pps.default_refs[0] as u8;
    p.num_ref_idx_l1_default_active_minus1 = pps.default_refs[1] as u8;
    p.weighted_bipred_idc = pps.weighted_bipred as std_video::StdVideoH264WeightedBipredIdc;
    p.pic_init_qp_minus26 = pps.init_qp as i8;
    p.pic_init_qs_minus26 = pps.init_qs as i8;
    p.chroma_qp_index_offset = pps.chroma_qp_offset as i8;
    p.second_chroma_qp_index_offset = pps.second_chroma_qp_offset as i8;
    if let Some(l) = lists {
        p.flags.set_pic_scaling_matrix_present_flag(1);
        p.pScalingLists = l;
    }
    p
}

struct Frame {
    /// The session was reset, and the images left UNDEFINED.
    started: bool,
    params: vk::VideoSessionParametersKHR,
    /// What `params` holds: the stream's version and the SPS.
    holds: Option<(u64, u32)>,
    bitstream: vk::Buffer,
    bitstream_memory: vk::DeviceMemory,
    bitstream_size: u64,
    bitstream_map: *mut u8,
}

pub struct VulkanVideoDecoder {
    logical: Arc<Logical>,
    desc: VideoDecoderDesc,
    coded: vk::Extent2D,
    session: vk::VideoSessionKHR,
    memory: Vec<vk::DeviceMemory>,
    slots: u32,
    max_level: std_video::StdVideoH264LevelIdc,
    /// Of the bitstream's offset and size.
    alignment: u64,
    /// A layer for each slot.
    dpb: vk::Image,
    dpb_view: vk::ImageView,
    /// The picture decoded, where it is not the slot (null where it is).
    output: vk::Image,
    output_view: vk::ImageView,
    /// Null where the family answers no result status queries.
    query_pool: vk::QueryPool,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    copy_pool: vk::CommandPool,
    copy_cmd: vk::CommandBuffer,
    /// From the decode to the copy, and the copy's fence.
    decoded: vk::Semaphore,
    fence: vk::Fence,
    frame: Mutex<Frame>,
}

// Raw Vulkan handles are plain integers and the mapping is the decoder's own; recording and
// submission are serialized by `frame`.
unsafe impl Send for VulkanVideoDecoder {}
unsafe impl Sync for VulkanVideoDecoder {}

fn video(logical: &Logical) -> Result<&DecodeQueue> {
    logical.video_decode.as_ref().ok_or_else(|| {
        Error::Unsupported("video decoding on this device (open it with BackendOptions::video or COMPUSHADY_VIDEO=1; needs VK_KHR_video_decode_h264 and an H.264 decode queue)".into())
    })
}

impl VulkanVideoDecoder {
    pub fn new(logical: Arc<Logical>, desc: &VideoDecoderDesc) -> Result<Self> {
        let VideoCodec::H264 = desc.codec;
        let vq = video(&logical)?;
        let d = &logical.device;
        let mut h264 = h264_profile();
        let profiles = [make_profile(&mut h264)];
        let mut caps_h264 = vk::VideoDecodeH264CapabilitiesKHR::default();
        let mut caps_decode = vk::VideoDecodeCapabilitiesKHR::default();
        let mut caps = vk::VideoCapabilitiesKHR::default().push_next(&mut caps_decode).push_next(&mut caps_h264);
        unsafe { (vq.instance_fns.fp().get_physical_device_video_capabilities_khr)(logical.physical, &profiles[0], &mut caps) }
            .result()
            .map_err(|e| Error::Unsupported(format!("H.264 High profile decoding: {e}")))?;
        let (granularity, min, max) = (caps.picture_access_granularity, caps.min_coded_extent, caps.max_coded_extent);
        let alignment = caps.min_bitstream_buffer_offset_alignment.max(caps.min_bitstream_buffer_size_alignment).max(1);
        let (max_slots, max_refs, header_version) = (caps.max_dpb_slots, caps.max_active_reference_pictures, caps.std_header_version);
        let _ = caps;
        let coded = vk::Extent2D { width: desc.width.next_multiple_of(16), height: desc.height.next_multiple_of(16) };
        if coded.width < min.width || coded.height < min.height || coded.width > max.width || coded.height > max.height {
            return Err(Error::Unsupported(format!("a {}x{} video ({}x{} to {}x{} on this device)", desc.width, desc.height, min.width, min.height, max.width, max.height)));
        }
        let slots = desc.max_references + 1;
        if slots > max_slots || desc.max_references > max_refs {
            return Err(Error::Unsupported(format!("{} reference pictures ({} on this device)", desc.max_references, max_refs.min(max_slots.saturating_sub(1)))));
        }
        let coincide = caps_decode.flags.contains(vk::VideoDecodeCapabilityFlagsKHR::DPB_AND_OUTPUT_COINCIDE);
        let max_level = caps_h264.max_level_idc;

        // The pictures: copied from, with what the decoder does with them.
        let (dst, reference, copied) = (vk::ImageUsageFlags::VIDEO_DECODE_DST_KHR, vk::ImageUsageFlags::VIDEO_DECODE_DPB_KHR, vk::ImageUsageFlags::TRANSFER_SRC);
        let dpb_usage = if coincide { dst | reference | copied } else { reference };
        for usage in if coincide { vec![dpb_usage] } else { vec![dpb_usage, dst | copied] } {
            let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
            let info = vk::PhysicalDeviceVideoFormatInfoKHR::default().image_usage(usage).push_next(&mut list);
            let get = vq.instance_fns.fp().get_physical_device_video_format_properties_khr;
            let mut n = 0u32;
            let no = |e: vk::Result| Error::Unsupported(format!("decoded pictures used as {usage:?}: {e}"));
            unsafe { get(logical.physical, &info, &mut n, ptr::null_mut()) }.result().map_err(no)?;
            let mut formats = vec![vk::VideoFormatPropertiesKHR::default(); n as usize];
            unsafe { get(logical.physical, &info, &mut n, formats.as_mut_ptr()) }.result().map_err(no)?;
            if !formats.iter().any(|f| f.format == NV12 && f.image_tiling == vk::ImageTiling::OPTIMAL) {
                return Err(Error::Unsupported(format!("NV12 pictures for {usage:?}")));
            }
        }

        let mut dec = Self {
            logical: logical.clone(),
            desc: *desc,
            coded,
            session: vk::VideoSessionKHR::null(),
            memory: Vec::new(),
            slots,
            max_level,
            alignment,
            dpb: vk::Image::null(),
            dpb_view: vk::ImageView::null(),
            output: vk::Image::null(),
            output_view: vk::ImageView::null(),
            query_pool: vk::QueryPool::null(),
            pool: vk::CommandPool::null(),
            cmd: vk::CommandBuffer::null(),
            copy_pool: vk::CommandPool::null(),
            copy_cmd: vk::CommandBuffer::null(),
            decoded: vk::Semaphore::null(),
            fence: vk::Fence::null(),
            frame: Mutex::new(Frame {
                started: false,
                params: vk::VideoSessionParametersKHR::null(),
                holds: None,
                bitstream: vk::Buffer::null(),
                bitstream_memory: vk::DeviceMemory::null(),
                bitstream_size: 0,
                bitstream_map: ptr::null_mut(),
            }),
        };
        // From here on Drop releases what was made.
        unsafe {
            let info = vk::VideoSessionCreateInfoKHR::default()
                .queue_family_index(vq.family)
                .video_profile(&profiles[0])
                .picture_format(NV12)
                .max_coded_extent(coded)
                .reference_picture_format(NV12)
                .max_dpb_slots(slots)
                .max_active_reference_pictures(desc.max_references)
                .std_header_version(&header_version);
            (vq.fns.fp().create_video_session_khr)(d.handle(), &info, ptr::null(), &mut dec.session).result().map_err(at("create_video_session_khr"))?;
            let get = vq.fns.fp().get_video_session_memory_requirements_khr;
            let mut n = 0u32;
            get(d.handle(), dec.session, &mut n, ptr::null_mut()).result().map_err(at("get_video_session_memory_requirements_khr"))?;
            let mut reqs = vec![vk::VideoSessionMemoryRequirementsKHR::default(); n as usize];
            get(d.handle(), dec.session, &mut n, reqs.as_mut_ptr()).result().map_err(at("get_video_session_memory_requirements_khr"))?;
            let mut binds = Vec::new();
            for r in &reqs {
                let m = allocate(&logical, r.memory_requirements, HeapType::Default)?;
                dec.memory.push(m);
                binds.push(vk::BindVideoSessionMemoryInfoKHR::default().memory_bind_index(r.memory_bind_index).memory(m).memory_offset(0).memory_size(r.memory_requirements.size));
            }
            if !binds.is_empty() {
                (vq.fns.fp().bind_video_session_memory_khr)(d.handle(), dec.session, binds.len() as u32, binds.as_ptr()).result().map_err(at("bind_video_session_memory_khr"))?;
            }

            let families = [logical.main().family, vq.family];
            let image = |usage: vk::ImageUsageFlags, layers| -> Result<vk::Image> {
                let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
                let mut info = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(NV12)
                    .extent(vk::Extent3D { width: coded.width.next_multiple_of(granularity.width.max(1)), height: coded.height.next_multiple_of(granularity.height.max(1)), depth: 1 })
                    .mip_levels(1)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage)
                    .initial_layout(vk::ImageLayout::UNDEFINED)
                    .push_next(&mut list);
                if usage.contains(copied) {
                    info = info.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&families);
                }
                d.create_image(&info, None).map_err(at("create_image"))
            };
            dec.dpb = image(dpb_usage, slots)?;
            if !coincide {
                dec.output = image(dst | copied, 1)?;
            }
            for i in [dec.dpb, dec.output] {
                if i != vk::Image::null() {
                    let m = allocate(&logical, d.get_image_memory_requirements(i), HeapType::Default)?;
                    dec.memory.push(m);
                    d.bind_image_memory(i, m, 0).map_err(at("bind_image_memory"))?;
                }
            }
            let view = |image, view_type, layers| {
                let range = vk::ImageSubresourceRange::default().aspect_mask(vk::ImageAspectFlags::COLOR).level_count(1).layer_count(layers);
                d.create_image_view(&vk::ImageViewCreateInfo::default().image(image).view_type(view_type).format(NV12).subresource_range(range), None).map_err(at("create_image_view"))
            };
            dec.dpb_view = view(dec.dpb, vk::ImageViewType::TYPE_2D_ARRAY, slots)?;
            if !coincide {
                dec.output_view = view(dec.output, vk::ImageViewType::TYPE_2D, 1)?;
            }

            if vq.status {
                let mut qh264 = h264_profile();
                let mut qprofile = make_profile(&mut qh264);
                let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::RESULT_STATUS_ONLY_KHR).query_count(1).push_next(&mut qprofile);
                dec.query_pool = d.create_query_pool(&info, None).map_err(at("create_query_pool"))?;
            }
            let pool = |family| d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None).map_err(at("create_command_pool"));
            let buffer = |pool| d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1)).map(|b| b[0]).map_err(at("allocate_command_buffers"));
            dec.pool = pool(vq.family)?;
            dec.cmd = buffer(dec.pool)?;
            dec.copy_pool = pool(families[0])?;
            dec.copy_cmd = buffer(dec.copy_pool)?;
            dec.decoded = d.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).map_err(at("create_semaphore"))?;
            dec.fence = d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(at("create_fence"))?;
            // Grown when a picture needs more.
            let first = (coded.width as u64 * coded.height as u64 / 2).max(65536);
            dec.grow(&mut dec.frame.lock().unwrap(), first)?;
        }
        Ok(dec)
    }

    /// A bitstream buffer of `size` bytes or more (nothing in flight uses the old one).
    unsafe fn grow(&self, frame: &mut Frame, size: u64) -> Result<()> {
        let d = &self.logical.device;
        let size = align(size.next_multiple_of(65536), self.alignment);
        let mut h264 = h264_profile();
        let profiles = [make_profile(&mut h264)];
        let mut list = vk::VideoProfileListInfoKHR::default().profiles(&profiles);
        let info = vk::BufferCreateInfo::default().size(size).usage(vk::BufferUsageFlags::VIDEO_DECODE_SRC_KHR).push_next(&mut list);
        unsafe {
            self.release_bitstream(frame);
            frame.bitstream = d.create_buffer(&info, None).map_err(at("create_buffer"))?;
            frame.bitstream_memory = allocate(&self.logical, d.get_buffer_memory_requirements(frame.bitstream), HeapType::Upload)?;
            d.bind_buffer_memory(frame.bitstream, frame.bitstream_memory, 0).map_err(at("bind_buffer_memory"))?;
            frame.bitstream_map = d.map_memory(frame.bitstream_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).map_err(at("map_memory"))? as *mut u8;
        }
        frame.bitstream_size = size;
        Ok(())
    }

    unsafe fn release_bitstream(&self, frame: &mut Frame) {
        unsafe { self.logical.device.destroy_buffer(std::mem::take(&mut frame.bitstream), None) };
        let memory = std::mem::take(&mut frame.bitstream_memory);
        if memory != vk::DeviceMemory::null() {
            unsafe { self.logical.free_memory(memory) };
        }
        (frame.bitstream_size, frame.bitstream_map) = (0, ptr::null_mut());
    }

    /// The session parameters of the picture's SPS, with every PPS of it.
    unsafe fn parameters(&self, vq: &DecodeQueue, frame: &mut Frame, stream: &Stream, sps: &Sps) -> Result<()> {
        let holds = Some((stream.version(), sps.id));
        if frame.holds == holds {
            return Ok(());
        }
        let d = &self.logical.device;
        let sps_lists = sps.scaling.as_ref().map(scaling);
        let spss = [std_sps(sps, &sps_lists, self.max_level)];
        let pps: Vec<&Pps> = stream.pictures_of(sps.id).collect();
        let pps_lists: Vec<Option<std_video::StdVideoH264ScalingLists>> = pps.iter().map(|p| p.scaling.as_ref().map(scaling)).collect();
        let ppss: Vec<_> = pps.iter().zip(&pps_lists).map(|(p, l)| std_pps(p, l)).collect();
        let add = vk::VideoDecodeH264SessionParametersAddInfoKHR::default().std_sp_ss(&spss).std_pp_ss(&ppss);
        let mut h264 = vk::VideoDecodeH264SessionParametersCreateInfoKHR::default().max_std_sps_count(1).max_std_pps_count(ppss.len() as u32).parameters_add_info(&add);
        let info = vk::VideoSessionParametersCreateInfoKHR::default().video_session(self.session).push_next(&mut h264);
        let mut params = vk::VideoSessionParametersKHR::null();
        unsafe {
            (vq.fns.fp().create_video_session_parameters_khr)(d.handle(), &info, ptr::null(), &mut params).result().map_err(at("create_video_session_parameters_khr"))?;
            if frame.params != vk::VideoSessionParametersKHR::null() {
                (vq.fns.fp().destroy_video_session_parameters_khr)(d.handle(), frame.params, ptr::null());
            }
        }
        (frame.params, frame.holds) = (params, holds);
        Ok(())
    }

    /// Record the decode of `p`, whose slices are in the bitstream buffer.
    unsafe fn record_decode(&self, vq: &DecodeQueue, frame: &Frame, p: &Picture) -> Result<()> {
        let d = &self.logical.device;
        let (cw, ch) = p.sps.coded_size();
        let extent = vk::Extent2D { width: cw, height: ch };
        let resource = |slot: usize| vk::VideoPictureResourceInfoKHR::default().coded_extent(extent).base_array_layer(slot as u32).image_view_binding(self.dpb_view);
        let reference_info = |number: u32, long_term: bool, poc| {
            let mut r: std_video::StdVideoDecodeH264ReferenceInfo = unsafe { std::mem::zeroed() };
            r.flags.set_used_for_long_term_reference(long_term as u32);
            r.FrameNum = number as u16;
            r.PicOrderCnt = poc;
            r
        };

        // The references, each in its slot.
        let decoded: Vec<_> = p.references.iter().filter_map(|r| r.slot.map(|s| (s, r))).collect();
        let infos: Vec<_> = decoded.iter().map(|(_, r)| reference_info(r.long_term.unwrap_or(r.frame_num), r.long_term.is_some(), r.poc)).collect();
        let resources: Vec<_> = decoded.iter().map(|(s, _)| resource(*s)).collect();
        let mut dpb_infos: Vec<_> = infos.iter().map(|i| vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(i)).collect();
        let references: Vec<_> =
            decoded.iter().zip(&resources).zip(&mut dpb_infos).map(|(((s, _), r), i)| vk::VideoReferenceSlotInfoKHR::default().slot_index(*s as i32).picture_resource(r).push_next(i)).collect();
        // The picture's own slot: not yet one for the coding scope.
        let (setup_info, setup_resource) = (reference_info(p.frame_num, false, p.poc), resource(p.slot));
        let mut setup_dpb = vk::VideoDecodeH264DpbSlotInfoKHR::default().std_reference_info(&setup_info);
        let setup = vk::VideoReferenceSlotInfoKHR::default().slot_index(p.slot as i32).picture_resource(&setup_resource).push_next(&mut setup_dpb);
        let mut bound = references.clone();
        bound.push(vk::VideoReferenceSlotInfoKHR::default().slot_index(-1).picture_resource(&setup_resource));

        let mut picture: std_video::StdVideoDecodeH264PictureInfo = unsafe { std::mem::zeroed() };
        picture.flags.set_is_intra(p.intra as u32);
        picture.flags.set_IdrPicFlag(p.idr as u32);
        picture.flags.set_is_reference(p.is_reference as u32);
        picture.seq_parameter_set_id = p.sps.id as u8;
        picture.pic_parameter_set_id = p.pps.id as u8;
        picture.frame_num = p.frame_num as u16;
        picture.idr_pic_id = p.idr_pic_id as u16;
        picture.PicOrderCnt = p.poc;
        let mut h264 = vk::VideoDecodeH264PictureInfoKHR::default().std_picture_info(&picture).slice_offsets(&p.slices);
        let coincide = self.output == vk::Image::null();
        let dst = if coincide { setup_resource } else { vk::VideoPictureResourceInfoKHR::default().coded_extent(extent).image_view_binding(self.output_view) };
        let decode = vk::VideoDecodeInfoKHR::default()
            .src_buffer(frame.bitstream)
            .src_buffer_offset(0)
            .src_buffer_range(align(p.data.len() as u64, self.alignment))
            .dst_picture_resource(dst)
            .setup_reference_slot(&setup)
            .reference_slots(&references)
            .push_next(&mut h264);

        let (fns, cmd) = (vq.fns.fp(), self.cmd);
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            let dpb_layout = vk::ImageLayout::VIDEO_DECODE_DPB_KHR;
            // The references' writes are seen by this picture; the images leave UNDEFINED once.
            let from = if frame.started { dpb_layout } else { vk::ImageLayout::UNDEFINED };
            let mut barriers = vec![image_barrier(self.dpb, from, dpb_layout, self.slots)];
            if !coincide {
                barriers.push(image_barrier(self.output, vk::ImageLayout::UNDEFINED, vk::ImageLayout::VIDEO_DECODE_DST_KHR, 1));
            }
            d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &barriers);
            let queried = self.query_pool != vk::QueryPool::null();
            if queried {
                d.cmd_reset_query_pool(cmd, self.query_pool, 0, 1);
            }
            let begin = vk::VideoBeginCodingInfoKHR::default().video_session(self.session).video_session_parameters(frame.params).reference_slots(&bound);
            (fns.cmd_begin_video_coding_khr)(cmd, &begin);
            if !frame.started {
                (fns.cmd_control_video_coding_khr)(cmd, &vk::VideoCodingControlInfoKHR::default().flags(vk::VideoCodingControlFlagsKHR::RESET));
            }
            if queried {
                d.cmd_begin_query(cmd, self.query_pool, 0, vk::QueryControlFlags::empty());
            }
            (vq.decode_fns.fp().cmd_decode_video_khr)(cmd, &decode);
            if queried {
                d.cmd_end_query(cmd, self.query_pool, 0);
            }
            (fns.cmd_end_video_coding_khr)(cmd, &vk::VideoEndCodingInfoKHR::default());
            d.end_command_buffer(cmd).map_err(at("end_command_buffer (decode)"))
        }
    }

    /// Record the copy of the part of `p` shown into `target`, on the main queue.
    unsafe fn record_copy(&self, p: &Picture, target: vk::Image) -> Result<()> {
        let (d, cmd) = (&self.logical.device, self.copy_cmd);
        let (source, layer, layout) =
            if self.output == vk::Image::null() { (self.dpb, p.slot as u32, vk::ImageLayout::VIDEO_DECODE_DPB_KHR) } else { (self.output, 0, vk::ImageLayout::VIDEO_DECODE_DST_KHR) };
        unsafe {
            d.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty()).map_err(at("reset_command_buffer"))?;
            d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(at("begin_command_buffer"))?;
            super::full_barrier(d, cmd);
            let turn = |from, to| {
                let mut b = image_barrier(source, from, to, 1);
                b.subresource_range.base_array_layer = layer;
                d.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &[], &[], &[b]);
            };
            turn(layout, vk::ImageLayout::TRANSFER_SRC_OPTIMAL);
            let [left, _, top, _] = p.sps.crop;
            let plane = |aspect, half: u32| {
                let layers = |layer| vk::ImageSubresourceLayers::default().aspect_mask(aspect).base_array_layer(layer).layer_count(1);
                vk::ImageCopy::default()
                    .src_subresource(layers(layer))
                    .src_offset(vk::Offset3D { x: (left / half) as i32, y: (top / half) as i32, z: 0 })
                    .dst_subresource(layers(0))
                    .extent(vk::Extent3D { width: self.desc.width / half, height: self.desc.height / half, depth: 1 })
            };
            let regions = [plane(vk::ImageAspectFlags::PLANE_0, 1), plane(vk::ImageAspectFlags::PLANE_1, 2)];
            d.cmd_copy_image(cmd, source, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, target, vk::ImageLayout::GENERAL, &regions);
            turn(vk::ImageLayout::TRANSFER_SRC_OPTIMAL, layout);
            super::full_barrier(d, cmd);
            d.end_command_buffer(cmd).map_err(at("end_command_buffer (copy)"))
        }
    }
}

impl VideoDecoderImpl for VulkanVideoDecoder {
    fn decode(&self, stream: &Stream, p: &Picture, target: &dyn ResourceImpl) -> Result<()> {
        let dst = target.as_any().downcast_ref::<VulkanResource>().ok_or_else(|| Error::Value("Expected a vulkan Texture object".into()))?;
        let Kind::Image { image: target, .. } = dst.kind else {
            return Err(Error::Value("Expected a Texture object".into()));
        };
        let (cw, ch) = p.sps.coded_size();
        if cw > self.coded.width || ch > self.coded.height {
            return Err(Error::Unsupported(format!("a video of {cw}x{ch} cropped to {}x{}", self.desc.width, self.desc.height)));
        }
        let vq = video(&self.logical)?;
        let d = &self.logical.device;
        let mut guard = self.frame.lock().unwrap();
        let frame = &mut *guard;
        let size = align(p.data.len() as u64, self.alignment);
        unsafe {
            if size > frame.bitstream_size {
                self.grow(frame, size)?;
            }
            // The slices, then zeros to the alignment.
            ptr::copy_nonoverlapping(p.data.as_ptr(), frame.bitstream_map, p.data.len());
            ptr::write_bytes(frame.bitstream_map.add(p.data.len()), 0, size as usize - p.data.len());
            self.parameters(vq, frame, stream, &p.sps)?;
            self.record_decode(vq, frame, p)?;
            self.record_copy(p, target)?;

            let (cmds, copies, semaphores) = ([self.cmd], [self.copy_cmd], [self.decoded]);
            {
                let _queue = vq.lock.lock().unwrap();
                let _q = self.logical.queue_lock.hold();
                d.queue_submit(vq.queue, &[vk::SubmitInfo::default().command_buffers(&cmds).signal_semaphores(&semaphores)], vk::Fence::null()).map_err(lost_or("unable to submit the video decode"))?;
            }
            frame.started = true;
            let main = self.logical.main();
            let copy = vk::SubmitInfo::default().command_buffers(&copies).wait_semaphores(&semaphores).wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS]);
            {
                let _queue = main.cmd.lock().unwrap();
                let _q = self.logical.queue_lock.hold();
                d.queue_submit(main.queue, &[copy], self.fence).map_err(lost_or("unable to copy the video picture"))?;
            }
            d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(lost_or("unable to decode the video picture"))?;
            d.reset_fences(&[self.fence]).map_err(at("reset_fences"))?;

            if self.query_pool != vk::QueryPool::null() {
                let mut status = [0i32; 1];
                d.get_query_pool_results(self.query_pool, 0, &mut status, vk::QueryResultFlags::WAIT | vk::QueryResultFlags::WITH_STATUS_KHR).map_err(at("get_query_pool_results"))?;
                if status[0] <= 0 {
                    return Err(Error::Backend(format!("the video picture failed to decode (status {})", status[0])));
                }
            }
        }
        Ok(())
    }
}

impl Drop for VulkanVideoDecoder {
    fn drop(&mut self) {
        let logical = self.logical.clone();
        let d = &logical.device;
        unsafe {
            let mut frame = self.frame.lock().unwrap_or_else(|e| e.into_inner());
            // Every decode waits for its copy: only one that failed can be in flight.
            if let Some(vq) = logical.video_decode.as_ref() {
                let _queue = vq.lock.lock().unwrap();
                let _q = logical.queue_lock.hold();
                let _ = d.queue_wait_idle(vq.queue);
                let fns = vq.fns.fp();
                if frame.params != vk::VideoSessionParametersKHR::null() {
                    (fns.destroy_video_session_parameters_khr)(d.handle(), frame.params, ptr::null());
                }
                if self.session != vk::VideoSessionKHR::null() {
                    (fns.destroy_video_session_khr)(d.handle(), self.session, ptr::null());
                }
            }
            self.release_bitstream(&mut frame);
            d.destroy_fence(self.fence, None);
            d.destroy_semaphore(self.decoded, None);
            d.destroy_command_pool(self.copy_pool, None);
            d.destroy_command_pool(self.pool, None);
            d.destroy_query_pool(self.query_pool, None);
            d.destroy_image_view(self.dpb_view, None);
            d.destroy_image_view(self.output_view, None);
            d.destroy_image(self.dpb, None);
            d.destroy_image(self.output, None);
            for m in &self.memory {
                logical.free_memory(*m);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_by_their_place() {
        assert_eq!(level(10), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0);
        assert_eq!(level(41), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_4_1);
        assert_eq!(level(52), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_5_2);
        // 1b, and what no level names.
        assert_eq!(level(9), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_1_0);
        assert_eq!(level(255), std_video::StdVideoH264LevelIdc_STD_VIDEO_H264_LEVEL_IDC_6_2);
    }
}
