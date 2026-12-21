Fourth alpha of the Rust rewrite.

## Breaking changes

* **The `wgpu` backend is gone**, and with it the `wgpu` Cargo feature, `BackendKind::Wgpu` and `COMPUSHADY_BACKEND=wgpu`. On the desktop use `vulkan`, `d3d12` or `metal`; machines that only had OpenGL are no longer supported. Browsers have compushady's own `webgpu` and `webgl2` backends.
* Building from source needs Rust 1.96.

## New

* **HTML and CSS pages** drawn by the GPU into textures (`compushady.html`), in every wheel.
* **Vertex buffers** on every backend: `Rasterizer(vertex_buffers=[...])` and `CommandList.set_vertex_buffer`.
* **Browser backends of our own**: WebGPU, and WebGL2 (rasterizer only) for browsers without it. Tested in Chrome, Firefox (WebGL2) and Safari.
* **Command lists and render passes**, with blending, depth state and MSAA; reusable command lists; compute and copy queues.
* **Graphics**: tessellation, multiview, variable rate shading, fragment density maps, occlusion and pipeline statistics queries, depth bounds, depth clamp, alpha-to-coverage, conservative rasterization, indirect draw counts.
* **Ray tracing**: indirect ray dispatches, TLAS transforms from the GPU, opacity micromaps, cluster acceleration structures and Shader Execution Reordering.
* **Textures**: mips, slices, planes and sRGB views, block-compressed formats, mip generation and block compression on the GPU.
* **Shaders**: compile options, structured diagnostics, WGSL overrides, a disk cache, 64-bit atomics.
* **Sharing**: mapped buffers and numpy, DLPack, CUDA and HIP, shared fences, IOSurfaces, adopting native devices and resources.
* **Video**: H.264 encoding, H.264, H.265 and AV1 decoding.
* **`compushady.utils`**: windows and input, gamepads, raw HID, images, MP4.
* **HDR swapchains**, frame pacing, and drawing straight into swapchain images.
* **Debugging**: timestamps, labels and lost-device reports.

## Install

* **Python**: `pip install compushady==1.0.0a4`. The wheels are attached below: Windows x64, Linux x86_64 and macOS universal2, for Python 3.6+. There is no Linux aarch64 wheel yet: on a Raspberry Pi stay on 1.0.0a3 for now.
* **Browsers**: `npm install compushady@alpha`, the first release [on npm](https://www.npmjs.com/package/compushady).

**Full changelog:** https://github.com/rdeioris/compushady/compare/v1.0.0a3...v1.0.0a4
