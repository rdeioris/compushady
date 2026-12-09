# H.264 video encoding on D3D12 and Metal: design proposal

Status: implemented. D3D12: `backend/d3d12/video.rs` and `src/h264.rs` (§9). Metal: `backend/metal/video.rs` (§10). Date: 2026-12-10.

## Goal

`Device::create_video_encoder` / `VideoEncoder::{encode, request_idr}` work today only on
Vulkan (`backend/vulkan/video.rs`, Vulkan Video). Scripts that stream video from a compushady
device should work the same on D3D12 (Windows) and Metal (macOS). This proposes how, keeping the
public API (`VideoEncoderDesc`, `encode(&Resource) -> Vec<u8>`, `request_idr`) and its contract
unchanged:

- input: an NV12 `Texture2D` of exactly the encoder's size, on the same device, written by work
  submitted before `encode`;
- output: one Annex B H.264 access unit per call, High profile, 8-bit 4:2:0, I/P frames only (no
  B frames, no reordering: one picture in, one access unit out), SPS and PPS before every IDR;
- an IDR every `gop` frames, or on the frame after `request_idr` (the core already decides `idr`
  and passes it to `VideoEncoderImpl::encode`).

Recommendation in short:

| Backend | Approach | Effort |
|---|---|---|
| D3D12 | Native D3D12 Video Encode (`ID3D12VideoDevice3`, `ID3D12VideoEncodeCommandList2`) on a video encode queue, plus our own SPS/PPS writer | ~5–7 days |
| Metal | VideoToolbox `VTCompressionSession`, fed IOSurface-backed `CVPixelBuffer`s that a Metal blit fills from the NV12 texture; AVCC → Annex B | ~3–4 days |

Neither needs `BackendOptions.video`. Neither needs a new crate on Windows; Metal needs three
objc2 crates that are not yet dependencies (see §3.5; not added, waiting for approval).

## 1. What the probes found

Throwaway, uncommitted probes (scratchpad only):

**D3D12, local machine**: NVIDIA GeForce RTX 3070, driver 610.88, Windows 11 build 26300,
`windows` 0.62.2 with `Win32_Media_MediaFoundation`:

- `ID3D12VideoDevice3` available; `CreateCommandQueue(D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE)` and
  `CreateCommandList1::<ID3D12VideoEncodeCommandList2>` succeed.
- `D3D12_FEATURE_VIDEO_ENCODER_CODEC`: H.264 supported. `..._PROFILE_LEVEL`: High, levels 1–6.2.
  `..._INPUT_FORMAT`: NV12 supported. `..._RATE_CONTROL_MODE`: CQP, CBR, VBR, QVBR all supported.
- `..._OUTPUT_RESOLUTION`: **min 160×64, max 4096×4096, width/height multiple 2×2**. The same
  160×64 floor the Vulkan encoder reports on this GPU (it is NVENC's).
- `..._CODEC_CONFIGURATION_SUPPORT` (High): flags `0xfb`: CABAC, adaptive 8×8 transform,
  constrained intra, direct spatial/temporal, num_ref_idx override.
- `D3D12_FEATURE_VIDEO_ENCODER_SUPPORT` for High + CABAC + 8×8, IPPP GOP (`GOPLength` 60,
  `PPicturePeriod` 1, POC type 2), CBR and VBR, full-frame subregions: `GENERAL_SUPPORT_OK`,
  validation flags 0, support flags `0xfbdf`. Separate (non-array) reconstructed textures are
  fine here (`RECONSTRUCTED_FRAMES_REQUIRE_TEXTURE_ARRAYS` unset). **This query does not
  enforce the minimum size**: it says OK for 16×16, so the encoder must check
  `OUTPUT_RESOLUTION` itself. It also reports `MaxReferenceFramesInDPB` 0 for this
  configuration, so the reference limit needs `D3D12_FEATURE_VIDEO_ENCODER_CODEC_PICTURE_CONTROL_SUPPORT`
  instead.
- `..._HEAP_SIZE` 1080p: about 11 MB of device memory, about 0.4 MB of CPU memory.

**Metal / VideoToolbox, the Mac** (M2 Pro, macOS 26.7.3), a C program against the system
frameworks:

- With `kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder`, H.264 sessions
  are created and report `UsingHardwareAcceleratedVideoEncoder` for every size tried from
  **16×16 to 4096×2304**. 8192×4320 fails (`-12903`). No 160×64-style floor.
- `RealTime`, `AllowFrameReordering = false`, `ProfileLevel = H264_High_AutoLevel`,
  `AverageBitRate`, **`ConstantBitRate`** and `MaxKeyFrameInterval` are all accepted.
  `MaxFrameDelayCount = 0` is **rejected** (`kVTPropertyNotSupportedErr`, -12900).
- With `kVTVideoEncoderSpecification_EnableLowLatencyRateControl`, `ConstantBitRate` is
  rejected, and the hardware-encoder property no longer reads back as true.
- `CVPixelBufferCreate` with `kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange` and
  `kCVPixelBufferIOSurfacePropertiesKey` gives an IOSurface-backed buffer with 2 planes.
- Output: the first frame's callback ran inside `VTCompressionSessionEncodeFrame`. Later frames'
  callbacks ran by the time `VTCompressionSessionCompleteFrames(session, pts)` returned, one
  sample per frame, with no frame held back. `kVTEncodeFrameOptionKey_ForceKeyFrame` produced a
  key frame (no `kCMSampleAttachmentKey_NotSync`). The format description holds 2 parameter sets
  (SPS, PPS) with a 4-byte NAL length.

## 2. D3D12

### 2.1 API and availability

D3D12 Video Encode is part of the OS D3D12 runtime: `EncodeFrame` and
`D3D12_VIDEO_ENCODER_COMPRESSED_BITSTREAM` list "Windows Build 22000" (Windows 11) as the
minimum (learn.microsoft.com, d3d12video). The Agility SDK is not needed (compushady does not
ship one). On Windows 10, `ID3D12VideoDevice3` is missing: `create_video_encoder` returns
`Unsupported`.

Vendors: NVIDIA is verified here (RTX 3070, 610.88). AMD and Intel ship D3D12 encode in their
current Windows drivers, and Mesa's d3d12 video and FFmpeg/GStreamer D3D12 encoders run on
them. I have no sourced per-generation driver versions, so the encoder must decide at runtime
from the feature queries, never from vendor IDs. Testing covers NVIDIA only until an AMD or
Intel Windows machine is available.

**windows crate**: every type needed is in `windows` 0.62.2 (the workspace's version) under
`Windows::Win32::Media::MediaFoundation`: `ID3D12VideoDevice3`, `ID3D12VideoEncoder`,
`ID3D12VideoEncoderHeap`, `ID3D12VideoEncodeCommandList2`, every `D3D12_FEATURE_DATA_VIDEO_ENCODER_*`
and `D3D12_VIDEO_ENCODER_*` struct. `D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE` is in `Direct3D12`.
The only change is the `Win32_Media_MediaFoundation` feature (it implies `Win32_Media`) on the
existing `windows` dependency. That is a feature, not a new crate, but it does grow the
`windows` build, since the module is large. It compiled offline from the cached crate in the
probe.

### 2.2 What the driver does and what we do

The D3D12 encode API is low level, like Vulkan Video. The host owns:

- **Headers.** The output bitstream "is expected to contain the subregion headers, but not the
  picture, sequence, video or other headers … The host is responsible for coding those headers"
  (`D3D12_VIDEO_ENCODER_COMPRESSED_BITSTREAM` remarks; DirectX-Specs
  D3D12_Video_Encoding_H264_HEVC §2.3, §6.1.21). The driver writes slice NAL units (slice header
  + data). **We write SPS and PPS** (§2.4).
- **Frame decisions.** Per `EncodeFrame`, the host passes the frame type (`IDR_FRAME` / `P_FRAME`),
  `idr_pic_id`, `FrameDecodingOrderNumber` (frame_num), `PictureOrderCountNumber`, the L0 list
  and the reference descriptors. With I/P and one reference this is the same small state machine
  `VulkanVideoEncoder` already has (`Frame { frame_num, idr_pic_id, slot, reference }`): share
  its logic.
- **DPB.** The host allocates the reconstructed pictures (NV12 textures, two alternating slots
  as on Vulkan, `D3D12_RESOURCE_FLAG_VIDEO_ENCODE_REFERENCE_ONLY` where the driver asks, or a
  2-slice texture array when `RECONSTRUCTED_FRAMES_REQUIRE_TEXTURE_ARRAYS` is set). Pass
  `PICTURE_CONTROL_FLAG_USED_AS_REFERENCE_PICTURE` on every frame. An IDR acts as a barrier:
  drop the reference.
- **Size readback.** `EncodeFrame` writes opaque metadata into a buffer;
  `ResolveEncoderOutputMetadata` (same encode list) turns it into
  `D3D12_VIDEO_ENCODER_OUTPUT_METADATA` (`EncodeErrorFlags`, `EncodedBitstreamWrittenBytesCount`,
  …) followed by one `D3D12_VIDEO_ENCODER_FRAME_SUBREGION_METADATA` per slice (one, full frame).
  `EncodedBitstreamWrittenBytesCount` counts bytes from `FrameStartOffset`.
- **`FrameStartOffset`** lets us leave room before the frame. We do not need it: the CPU
  prepends SPS/PPS when building the `Vec<u8>`.

**Forcing IDR** is trivial: the frame type is ours per frame, so the core's `idr` flag maps to
`D3D12_VIDEO_ENCODER_FRAME_TYPE_H264_IDR_FRAME`. The GOP structure passed to the encoder
(`GOPLength = gop`, `PPicturePeriod = 1`) describes the pattern. An off-pattern IDR from
`request_idr` is allowed (Mesa and FFmpeg do the same), but it needs checking on the hardware
(open question 1).

**Rate control**: VBR when supported (target `bitrate`, peak 2× like Vulkan), else CBR, at
`TargetFrameRate = fps/1`, with VBV size about 1 s like Vulkan's virtual buffer. It is set at
encoder creation and passed unchanged in `SequenceControlDesc` with every `EncodeFrame`;
`RATE_CONTROL_CHANGE` is never set, since the bitrate cannot change after creation.
`bitrate` is clamped to the level's maximum.

### 2.3 Fit with the D3D12 backend

**Input texture.** compushady's D3D12 NV12 texture is one planar `DXGI_FORMAT_NV12` resource,
which is what `EncodeFrame` takes (`pInputFrame`, subresource 0). It must be in
`D3D12_RESOURCE_STATE_VIDEO_ENCODE_READ` on the encode list. Unlike Vulkan, there is **no copy
into an encoder-owned picture**: D3D12 takes the input size as is (multiple of 2, the encoder
pads to macroblocks internally), and we crop through the SPS. If the hardware turns out to want
16-aligned input (open question 2), fall back to Vulkan's approach: a copy on the main queue
into an aligned NV12 texture of the encoder's own.

**State tracking.** The core already settles the picture to COMMON and records the read on the
main stamp before calling the backend (`VideoEncoder::encode`, same as `Swapchain::present`).
On the encode list: barrier COMMON → `VIDEO_ENCODE_READ` before `EncodeFrame` and back to
COMMON after, so the core's view (COMMON when the call returns) stays true. Encode command
lists have their own `ResourceBarrier` taking `D3D12_RESOURCE_STATES` including the
`VIDEO_ENCODE_*` states. The DPB textures (`VIDEO_ENCODE_WRITE` for the reconstructed picture,
`VIDEO_ENCODE_READ` for the reference), the bitstream buffer and the metadata buffers are owned
and transitioned by the encoder and never seen by the core's tracker.

**Queues and fences.** No change to `BackendOptions` or device creation: D3D12 creates queues
whenever we like. The encoder owns a `D3D12_COMMAND_LIST_TYPE_VIDEO_ENCODE` queue, fence,
allocator and `ID3D12VideoEncodeCommandList2`, like the Vulkan encoder owns its fence and
command buffer. Per `encode`:

1. Signal the device's main queue fence after the work so far (the existing "signal queue q's
   fence, return the value" helper) and make the encode queue `Wait(main_fence, value)`. That
   is a GPU-side wait: unlike Vulkan's `copy_in`, the CPU does not wait for the main queue.
2. Record: barriers, `EncodeFrame`, `ResolveEncoderOutputMetadata`, barriers back. Execute,
   signal the encoder's fence, wait for it on the CPU. Report a device-removed error through the
   device's `lost` (`or_lost`), and rerun once in tests (see §5).
3. Map the resolved metadata, check `EncodeErrorFlags == 0`, read `EncodedBitstreamWrittenBytesCount`
   bytes of the bitstream, and prepend SPS/PPS on IDR frames.

Readback: video encode lists have no `CopyBufferRegion`. If the driver accepts a
`D3D12_HEAP_TYPE_READBACK` buffer (or a custom CPU-visible heap) as the compressed bitstream and
the resolved metadata, map them directly. Otherwise, copy them on the device's copy/main queue
after the encode fence (one extra submission per frame). Which works is open question 3; the
probe step decides before the design is final.

The encoder object (`ID3D12VideoEncoder`) and heap (`ID3D12VideoEncoderHeap`) are created once
with the fixed resolution, profile, level, codec configuration (CABAC, adaptive 8×8 when
supported), GOP and rate control, after the full `D3D12_FEATURE_VIDEO_ENCODER_SUPPORT` query
validates that configuration. The resolution is validated against `OUTPUT_RESOLUTION`
min/max/multiple (the full query does not). On failure, return `Unsupported` with the device's
limits in the message, as Vulkan does.

Drop: wait for the encoder's fence (encoders are idle between calls, since `encode` waits) and
release under the driver lock like other D3D12 objects ("Release wgpu devices under the driver
lock" is the precedent for flaky drivers).

### 2.4 The SPS/PPS writer

Vulkan gets SPS/PPS from `vkGetEncodedVideoSessionParametersKHR`; D3D12 does not. A small
bit writer, about 200–250 lines with tests, in a backend-neutral module (`video/h264.rs`)
so the Vulkan backend could use it too:

- bit writer with `u(n)`, `ue(v)`, `se(v)`, rbsp trailing bits, and emulation prevention
  (insert `0x03` after `00 00` before `00`–`03`) when wrapping the RBSP in a NAL unit with a
  4-byte start code;
- SPS: `profile_idc` 100, constraint flags 0, `level_idc` from the D3D12 suggested level (or
  the same `level()` table as Vulkan, clamped to the max supported), `seq_parameter_set_id` 0,
  High-profile fields (`chroma_format_idc` 1, bit depths 0, no scaling matrices),
  `log2_max_frame_num_minus4`, `pic_order_cnt_type` 2, `max_num_ref_frames` 1,
  `frame_mbs_only_flag` 1, `direct_8x8_inference_flag` 1, sizes in macroblocks, frame cropping
  to the requested size, and a VUI with timing info and `bitstream_restriction_flag` set with
  `max_num_reorder_frames` 0, so decoders do not buffer a frame;
- PPS: `entropy_coding_mode_flag` 1 (CABAC), `transform_8x8_mode_flag` matching the encoder
  config, `deblocking_filter_control_present_flag` 1, `num_ref_idx_l0_default_active_minus1` 0,
  `pic_init_qp` 26, the rest 0.

**The SPS/PPS must agree exactly with what the driver assumes when it writes slice headers**:
`log2_max_frame_num` and the POC type are given to the driver in the GOP structure, and CABAC and
8×8 in the codec configuration. A mismatch shows up as decoder errors, not API errors. Tests
must decode (§5).

### 2.5 Alternative: Media Foundation H.264 MFT

The vendor hardware MFT (found through `MFTEnumEx`, `MFT_ENUM_FLAG_HARDWARE`) writes SPS/PPS,
manages the DPB and rate control, and outputs Annex B. Against it:

- It is D3D11-based (`IMFDXGIDeviceManager` takes a D3D11 device). Feeding it compushady's D3D12
  texture means a shared NT-handle texture or D3D11On12, a second device, and cross-API
  synchronization: more glue than the native path saves.
- Hardware MFTs are asynchronous (`METransformNeedInput` / `METransformHaveOutput` events) and
  may hold frames. Getting one frame out per call needs `CODECAPI_AVLowLatencyMode`, and still
  depends on the vendor.
- It needs the whole Media Foundation surface (`MFStartup`, attributes, media types) and
  vendor-specific behaviour (NVIDIA, AMD and Intel MFTs differ in supported `ICodecAPI`
  properties, e.g. forcing key frames via `CODECAPI_AVEncVideoForceKeyFrame`).

Native D3D12 encode fits compushady's model better (same device, same fences, explicit frame
control, the same design as Vulkan), and the only extra work is the ~250-line header writer.
**Recommendation: native D3D12.** Keep MF as a fallback only if a vendor turns out to lack D3D12
encode on Windows 11 drivers that matter.

### 2.6 Effort

About 5–7 days: feature queries and limits (1); encoder, heap, DPB, encode list and fence flow
(2); SPS/PPS writer with unit tests (1); readback path and the open questions on hardware (1);
tests, example and docs (1). About 700–900 lines in `backend/d3d12/video.rs`, plus the shared
header writer.

## 3. Metal

### 3.1 API

Metal has no video encoder. The macOS path is VideoToolbox: a `VTCompressionSession` for
`kCMVideoCodecType_H264` that takes `CVPixelBuffer`s and calls back with `CMSampleBuffer`s.
Present on every Mac compushady's Metal backend supports. Apple-silicon and recent Intel Macs
have a hardware encoder. We require it
(`kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder`) rather than letting
streaming silently fall back to the software encoder; whether to allow fallback is open
question 6.

Session setup (all accepted on the Mac, §1):

- `ProfileLevel = kVTProfileLevel_H264_High_AutoLevel`
- `RealTime = true`, `AllowFrameReordering = false` (no B frames: one in, one out)
- `AverageBitRate = bitrate`. Optionally `ConstantBitRate` (accepted on M2 Pro) or
  `DataRateLimits` for a VBR peak of 2× to match Vulkan. Decision in open question 5.
- `MaxKeyFrameInterval = gop`, `ExpectedFrameRate = fps`
- `VTCompressionSessionPrepareToEncodeFrames` once.
- Do **not** set `MaxFrameDelayCount = 0`: the hardware encoder rejects it. It is not needed,
  since `CompleteFrames` drains each frame.
- `EnableLowLatencyRateControl` (low-latency mode): tempting for streaming, but on this Mac it
  disables `ConstantBitRate` and the hardware-encoder flag no longer reads back true. Leave it
  off by default; revisit with measurements (open question 5).

### 3.2 Input: NV12 texture → CVPixelBuffer

compushady's Metal NV12 texture is **two private `MTLTexture`s**: Y as `R8Unorm` at w×h, UV
as `RG8Unorm` at w/2×h/2 (`backend/metal/resource.rs`). VideoToolbox needs one `CVPixelBuffer`
of `kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange` (two planes of the same layout). For zero
copy on the GPU side, it must be IOSurface-backed.

Options:

- **A (recommended): blit into encoder-owned IOSurface buffers.** Take pixel buffers from the
  session's `pixelBufferPool` (IOSurface-backed, in the encoder's preferred layout) or create
  them with `kCVPixelBufferIOSurfacePropertiesKey` + `kCVPixelBufferMetalCompatibilityKey`.
  Wrap each plane as an `MTLTexture` with `newTextureWithDescriptor:iosurface:plane:`
  (`R8Unorm` plane 0, `RG8Unorm` plane 1; in objc2-metal behind its `objc2-io-surface`
  feature) or `CVMetalTextureCache`, cached per pooled buffer. Each `encode` does one blit
  command buffer with two `copyFromTexture` calls on the device's queue after the work so far,
  waits for it, and hands the buffer to VT. This mirrors Vulkan's `copy_in`: an extra
  w×h×1.5-byte GPU copy (about 3 MB at 1080p), negligible next to the encode, and no change
  to how textures are created.
- **B: make NV12 textures IOSurface-backed at creation.** Zero copy, but IOSurface textures
  can't be private or live in a `MTLHeap`. That changes every NV12 texture's storage mode and
  placement rules, and affects heaps, aliasing and the plane-view code, for a feature most NV12
  users don't use. And VT may still copy if the layout isn't the one it prefers. Not worth it
  now; possible later as an opt-in if profiling shows the blit matters.

Sizes: the hardware encoder takes odd-macroblock sizes and crops itself (it accepted 16×16 to
4096×2304 here), so the buffer is exactly w×h, with no aligned copy.

### 3.3 Output: AVCC → Annex B, sync vs async

`VTCompressionSessionEncodeFrame` (or `encode_frame_with_output_handler` with a block; plain
C callback is simpler, since `refcon` points at a per-encoder slot) returns at once.
The callback runs on a VT thread. `encode` then calls
`VTCompressionSessionCompleteFrames(session, pts)`, which returns after every frame up to `pts`
has been emitted. On the Mac each frame's sample was ready when it returned, so `encode` stays
synchronous: one frame in, one access unit out, latency = one hardware encode. The callback
stores the `CMSampleBuffer` (or the converted bytes) in a `Mutex<Option<…>>`, which `encode`
takes after `CompleteFrames`. A missing sample (`kVTEncodeInfo_FrameDropped`) or a non-zero
status becomes an `Error::Backend`.

Conversion (small, about 60 lines):

- Key frame = no `kCMSampleAttachmentKey_NotSync` in the sample attachments.
- On key frames, prepend `00 00 00 01` + each parameter set from
  `CMVideoFormatDescriptionGetH264ParameterSetAtIndex` (count 2: SPS, PPS; 4-byte NAL length on
  the Mac).
- Walk the `CMBlockBuffer` (`CMBlockBufferCopyDataBytes`): replace each `nal_length_size`-byte
  big-endian length with a 4-byte start code.

**Forcing IDR**: when the core passes `idr` (GOP boundary or `request_idr`), pass the frame
options `{ kVTEncodeFrameOptionKey_ForceKeyFrame: true }`. It worked on the Mac. VT's key
frames for H.264 are IDR frames in practice (FFmpeg relies on this). The design doc for
implementation must check that the NAL type is 5 (open question 4). `MaxKeyFrameInterval =
gop` makes VT's own cadence match the core's counter. Because the core already forces the GOP
boundary, the property is a safety net only.

Timestamps: `pts = frame_index / fps` (`CMTimeMake(n, fps)`), `duration = 1/fps`. They only feed
rate control.

### 3.4 Fit with the Metal backend

- `create_video_encoder` on `MetalDevice` creates the session, the pool buffers and their plane
  textures. No `BackendOptions.video`.
- `encode` gets the picture's two textures (Y in `texture`, UV in the chroma field),
  blits on the backend's command queue (the core has already settled and recorded the read on
  the main stamp), waits, encodes, completes and converts.
- Thread safety: VT sessions are not documented as thread-safe for concurrent `EncodeFrame`.
  The core already serialises `encode` per encoder (the `frames` mutex), which is enough.
- Drop: `VTCompressionSessionCompleteFrames(kCMTimeInvalid)` then `invalidate`.

### 3.5 Crates (not added)

The bindings are the objc2 0.3.2 family, matching the workspace (`objc2` 0.6, `objc2-*` 0.3):

- `objc2-video-toolbox` 0.3.2, features `VTCompressionSession`, `VTCompressionProperties`,
  `VTSession`, `VTErrors`, `VTVideoEncoderList`
- `objc2-core-media` 0.3.2, features `CMSampleBuffer`, `CMFormatDescription`, `CMBlockBuffer`,
  `CMTime`, `CMAttachment`
- `objc2-core-video` 0.3.2, features `CVPixelBuffer`, `CVPixelBufferPool`, `CVPixelBufferIOSurface`,
  `CVBuffer` (+ `CVMetalTextureCache` if used)
- plus `objc2-core-foundation` 0.3.2 (CFDictionary/CFNumber/CFBoolean) and `objc2-io-surface`
  0.3.2, and the `objc2-io-surface` feature of `objc2-metal` for `newTextureWithDescriptor:iosurface:plane:`.

They declare `objc2 >=0.6.2, <0.8` and `rust-version` 1.71, so they are compatible with the
workspace. `objc2-core-foundation`, `objc2-core-video` and `objc2-io-surface` 0.3.2 are
already in `Cargo.lock` (pulled in by `objc2-quartz-core` and `objc2-core-graphics`). `objc2-video-toolbox` and
`objc2-core-media` 0.3.2 are in the local cargo cache but not in the lockfile. **Nothing
added; adding them needs the user's OK.** They go under the `metal` feature, Apple-only.
The alternative is hand-written `extern "C"` declarations for the ~25 functions and constants
used, plus `#[link(name = "VideoToolbox", kind = "framework")]`: no new crates, more unsafe
code and no type checking. The objc2 crates are preferred because the Metal backend already
uses that family.

### 3.6 Effort

About 3–4 days: session and properties (0.5); pool buffers, IOSurface plane textures and the
blit (1); callback, CompleteFrames and AVCC→Annex B (0.5–1); tests on the Mac and docs (1). About
400–500 lines in `backend/metal/video.rs`.

## 4. API fit

- **`VideoEncoderDesc`, `encode`, `request_idr`: unchanged.** Both backends take the core's
  `idr` decision, a picture of the encoder's size, and return one Annex B access unit with
  SPS/PPS on IDR.
- **Size check**: the core checks even and non-zero sizes. Backends check their own limits and
  return `Unsupported` with them: D3D12 per `OUTPUT_RESOLUTION` (160×64 to 4096×4096, multiple
  of 2 on the RTX 3070, the same as Vulkan there); VideoToolbox by session creation failing
  (16×16 up to at least 4096×2304 on the M2 Pro). Document that minimums are device-specific,
  and that 160×64 is a safe floor across today's backends.
- **`BackendOptions.video` / `COMPUSHADY_VIDEO`**: Vulkan-only. It exists because the queue must
  be requested at device creation, and because of the NVIDIA multi-device deadlock. D3D12
  creates its encode queue per encoder on demand, and Metal needs no queue. Both ignore the
  option, and its doc comment should say "Vulkan". Whether D3D12 shows a similar driver issue
  with several encode queues in one process is untested (open question 7).
- **Bitrate semantics**: "average target, peak about 2×" (VBR) where available. Document that
  the rate controller is the hardware's and that output sizes differ between backends.
- **Output differences** worth documenting but not hiding: slice count (one, full frame, on
  D3D12; VT's choice on Metal, usually one), SEI (VT may emit SEI NALs; harmless), and level
  (D3D12: ours; VT: AutoLevel).
- **Capabilities**: consider a `Capabilities::video_encode` flag (H.264 supported, min/max size)
  so scripts can pick a backend without trying. That is an additive change; Vulkan would fill it
  from its caps as well. Optional, open question 8.
- C API / Python: no change; the `VideoEncoder` binding on the `native-adopt` branch works as
  is once the backends implement `create_video_encoder`.

## 5. Testing plan

Common: extend `crates/compushady/examples/video_encode.rs` and the existing video tests to run
on whatever backend `COMPUSHADY_BACKEND` selects, with checks that don't depend on the backend:

1. Parse the Annex B output: start codes present; the first access unit has SPS (7), PPS (8),
   then IDR slice (5); P frames have non-IDR slices (1); after `request_idr` and every `gop`
   frames, the next access unit is SPS+PPS+IDR.
2. Decode: write a `.h264` file and decode with `ffmpeg -v error -i out.h264 -f null -` where
   ffmpeg exists (local Windows box, the Mac), as an opt-in test (skips without ffmpeg). For a
   pixel check, encode a known NV12 pattern (gradient + moving square written by a compute
   shader), decode to raw NV12 with ffmpeg and compare PSNR > 35 dB.
3. Sizes: 1920×1080, 1280×720, an odd-macroblock size (e.g. 1918×1078 and 130×66 → cropping),
   the reported minimum, below-minimum → `Unsupported`.
4. Bitrate: 300 frames of the moving pattern at 2 and 8 Mbit/s. The total size should be
   within ±30% of `bitrate × seconds`.
5. Synchronization: write the picture with a compute dispatch, then immediately `encode` (no
   explicit wait). The frame must show the new content. Overwrite right after `encode` returns
   and encode again.
6. Lifetime: drop the encoder mid-stream; drop the device with a live encoder (`alive()`
   errors); two encoders on one device; encoders on two devices at once (the Vulkan deadlock
   case).

Per backend:

- **D3D12**: local Windows RTX 3070. `cargo test -p compushady --features d3d12` with
  `COMPUSHADY_BACKEND=d3d12` and the D3D12 debug layer on during development (it validates
  video encode states). The driver is flaky under load: on a device-removed error, rerun once
  before investigating. AMD and Intel are untested until hardware is available.
- **Metal**: the Mac (`ssh roberta@192.168.173.5`, run under
  `perl -e 'alarm 1800; exec @ARGV' --`, since it has no `timeout`). Same tests with
  `COMPUSHADY_BACKEND=metal`. ffmpeg on the Mac for decode checks if installed (else
  VideoToolbox decode via a small Swift/C check, or skip).
- Vulkan regression: the existing video tests on the Linux and Vulkan boxes, unchanged.

## 6. Risks

- **D3D12 header/slice mismatch**: our SPS/PPS must match the driver's slice headers (frame_num
  bits, POC type, CABAC, 8×8). Wrong values decode as corruption, not errors. Mitigated by
  decode tests from the first frame.
- **D3D12 vendor variance**: only NVIDIA tested. AMD and Intel may differ in reference handling,
  texture-array DPB, readback heaps, minimum sizes and rate control support. The code must take
  everything from the feature queries.
- **D3D12 readback**: if the bitstream can't be CPU-visible, every frame needs an extra copy
  submission and a second wait (more latency, about a ms).
- **Driver flakiness**: the local driver removes devices under load. A video queue adds another
  queue to the mix. Encoders must turn device-removed into `DeviceLost` cleanly.
- **VideoToolbox latency and behaviour**: `CompleteFrames` per frame forces a flush each frame.
  This worked here, but it is not documented to be free. Hardware encoder availability is
  shared system-wide (the encoder can be "busy", FFmpeg's message). Session creation can fail
  under load, so return a clear error.
- **VT key frames**: `ForceKeyFrame` is documented as a key frame, not explicitly IDR. Verify the
  NAL type.
- **Metal copy cost**: one extra NV12 blit per frame. It is small, but it is not zero copy.

## 7. Open questions

1. *(Settled, §9.)* D3D12: does the driver accept an IDR outside the declared GOP pattern (from `request_idr`),
   or must the GOP be declared infinite (`GOPLength` 0) with every IDR placed by us? Decide in
   the first hardware step. Declaring `GOPLength = 0` and driving all IDRs ourselves is the
   likely answer, and it matches the core owning the cadence.
2. *(Settled for NVIDIA, §9.)* D3D12: does `EncodeFrame` accept a non-16-aligned input texture (e.g. 130×66) on NVIDIA, AMD
   and Intel, or do we need Vulkan's aligned copy?
3. *(Settled for NVIDIA, §9.)* D3D12: can the compressed bitstream and resolved metadata live in a readback (or custom
   CPU-visible) heap, or is a copy needed?
4. *(Settled, §10.)* Metal: are VideoToolbox's forced key frames IDR (NAL type 5) every time?
5. *(Settled, §10.)* Metal: rate control: `AverageBitRate` + `DataRateLimits` (VBR, matching Vulkan),
   `ConstantBitRate`, or low-latency mode? Pick with measurements of latency and size
   stability on the Mac.
6. *(Settled: required, §10.)* Metal: require the hardware encoder (proposed), or allow the software fallback when the
   hardware encoder is busy or missing?
7. D3D12: any equivalent of NVIDIA's Vulkan multi-device video deadlock with several D3D12
   encode queues in one process?
8. Add `Capabilities::video_encode` (min/max size) so callers can pick a backend without trying?
9. *(Settled: the objc2 crates, §10.)* Crates for Metal: approve `objc2-video-toolbox` + `objc2-core-media` (+ `objc2-core-video`,
   `objc2-core-foundation`, `objc2-io-surface` as direct dependencies), or hand-written FFI?
   And approve the `Win32_Media_MediaFoundation` feature on `windows`.

## 8. Suggested order

1. Shared H.264 header writer (`video/h264.rs`) with unit tests, and an Annex B parser for
   the tests (backend-neutral; Vulkan tests can use the parser now).
2. D3D12 encoder, settling open questions 1–3 on the RTX 3070 first.
3. Metal encoder after the crate decision (question 9).
4. Optional `Capabilities::video_encode`, docs, and the Python example on all three backends.

## 9. D3D12: what the implementation found

Implemented as proposed in §2, tested on the RTX 3070 (driver 610.88, Windows 11 build 26300):

- **GOP**: the encoder is told `GOPLength = 0` (one IDR, then P frames forever) and every IDR is
  ours: GOP boundaries and `request_idr` both work, including an IDR off the GOP cadence
  (open question 1).
- **Sizes**: the NV12 texture is encoded as is, with no copy, at sizes that are not multiples of
  16 (1918x1078, 322x240, 202x66). The SPS crops, and ffmpeg decodes them at the requested size
  (open question 2). Below the device's 160x64, `create_video_encoder` returns `Unsupported`
  naming the limits. The full support query does not check them.
- **Readback**: the bitstream and the resolved metadata live in custom-heap buffers
  (`WRITE_BACK`, `L0`) the encoder writes directly. The opaque metadata is in a default
  heap. No copy submission (open question 3; other vendors untested).
- **Output**: the driver writes each slice as a NAL unit with a 4-byte start code. With our
  SPS/PPS (High, CABAC, adaptive 8x8, POC type 2, `log2_max_frame_num` 16, timing and
  `max_num_reorder_frames` 0 in the VUI), ffmpeg decodes with no errors. The decoded frames
  match the Vulkan encoder's of the same pictures at 53 dB PSNR on average (48.7 minimum), so
  there's no reference drift.
- **Rate control**: VBR (average `bitrate`, peak 2x, 1 s VBV buffer half full at the start):
  8.09 Mbit/s for 8 Mbit/s over 600 frames, 2.17 for 2 Mbit/s.
- **Cost**: 2.4 ms median per 1080p frame, the call included (Vulkan: 2.0 ms).
- **Synchronization**: the encode queue waits on the main queue's fence (on the GPU) for the
  work that wrote the picture. The core's settle leaves it in COMMON, and the encode list
  takes it to `VIDEO_ENCODE_READ` and back. The debug layer reports nothing.
- **Driver quirk**: on this driver, a D3D12 device stops handing out `ID3D12VideoDevice3`
  (E_NOINTERFACE) once wgpu creates its D3D12 device on the same adapter *after* it. The system
  runtime shares the device; in the opposite order both work. Caching the interface at device
  creation does not help: the encode feature queries then report no H.264. `tests/video.rs`
  therefore opens one backend's device at a time. Real programs rarely mix the two on one
  adapter, but the error message names Windows 11, which can mislead.
- **Not needed**: `BackendOptions.video` (the queue is the encoder's own) and the
  `Capabilities` flag (questions 7 and 8 remain open).

## 10. Metal: what the implementation found

Implemented as §3 proposes (option A), tested on the Mac (M2 Pro, macOS 26.7.3):

- **Crates** (approved): `objc2-core-foundation`, `objc2-core-media`, `objc2-core-video` and
  `objc2-video-toolbox` 0.3, Apple-only, under the `metal` feature. Default features are off
  where defaults would pull CoreAudio. The lockfile still lists `objc2-core-audio(-types)` as
  optional entries, but they are not built. The plane textures come from a
  `CVMetalTextureCache`, not from `newTextureWithDescriptor:iosurface:plane:`, so
  `objc2-io-surface` and `objc2-metal`'s `objc2-io-surface` feature are not needed.
- **Input**: each `encode` blits the Y and UV textures into an encoder-owned IOSurface-backed
  `420YpCbCr8BiPlanarVideoRange` pixel buffer. This is a command buffer on the main queue,
  ordered by its fence like the swapchain's present, waited for: about 0.5–0.8 ms at 1080p.
- **Output**: `CompleteFrames(pts)` after each `EncodeFrame` emits the frame before `encode`
  returns. AVCC (4-byte lengths) is rewritten as Annex B, with SPS and PPS from the format
  description on key frames. VideoToolbox's forced key frames are IDR (NAL type 5); each is
  preceded by a user-data SEI (NAL type 6), which decoders ignore (question 4).
- **Hardware only** (question 6): the session requires the hardware encoder. Sessions open from
  16x16 to 4096x2304; 8192x4320 returns `Unsupported` (status -12903).
- **Speed**: `RealTime` is set to **false**. With it true, VideoToolbox paces the encoder:
  11.5 ms per 1080p frame, against 6.2 ms without (6.8 ms median in the example, the blit
  included). `PrioritizeEncodingSpeedOverQuality` changes nothing.
- **Rate control** (question 5): `AverageBitRate` plus `DataRateLimits` (2x peak over 1 s),
  as Vulkan's VBR. On the example's pattern VideoToolbox undershoots: 4.6 Mbit/s for 8 and
  6.7 for 20 (2.01 for 2). The quality is already high: decoded Metal frames match D3D12's of the same
  pictures at 50.8 dB average PSNR (47.6 minimum). `ConstantBitRate` would hit the target (7.6
  and 19.0) by spending bits easy content doesn't need, so it is not used.
- **Checks**: `tests/video.rs` passes on Metal (cadence, `request_idr`, sizes). The Mac has no
  ffmpeg, so streams from the example were decoded on Windows: no errors at 1920x1080, 1918x1078,
  202x66, 160x64 and 16x16, with IDRs every `gop` frames and on request.

