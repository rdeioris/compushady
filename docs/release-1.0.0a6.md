Sixth alpha of the Rust rewrite: ONNX models on the GPU, in Python, C, Rust and the browser.

## New

* **ONNX models** (`compushady.onnx`, `compushady/onnx` in the browser, the `onnx` feature in Rust), with no ONNX Runtime and no CUDA: a `Session` compiles a classification, detection or segmentation model into compute shaders and runs it on the GPU, on every backend with compute shaders. Tested against onnxruntime with ResNet-50, YOLO11n, its segmentation variant and YOLOX-nano, among others. `TextureToTensor` and `TensorToTexture` take pictures in and out on the GPU.
* **ONNX in Rust, beyond a `Session`**: `Runner` runs models with shapes that are known only at run time, and many more operators (1747 of the 2251 cases of the ONNX project's own suite pass), on the CPU and, with a device, on the GPU where it can. `Plan` gives a compiled model as shaders and buffers for an engine's own GPU code: [compushady for Godot](https://github.com/rdeioris/compushady/releases/tag/godot-v1.0.0-alpha.6) is made with it.
* **Cross-device buffers** (Vulkan): one block of memory that several GPUs of a computer read and write, and queues that wait for another GPU's fence.
* **Ray tracing**: BLAS compaction, hit objects (`dx::HitObject`) with a fallback where the GPU has none, callable shaders from libraries of their own, TLAS transforms written from the CPU, and scratch memory released on demand.
* `Device::save_pipeline_cache` writes the driver's pipeline cache while the device lives.
* **Browsers**: timestamps on WebGPU, `GPUTexture`s and `ImageBitmap`s as textures (Rust), and faster render passes on WebGPU and WebGL2.

## Changed

* With several GPUs, the default device is chosen by whole GiB of memory, so that cards of the same size are compared by the rest. `COMPUSHADY_DEVICE` still picks one.
* Rust: `BufferDesc` and other descriptions have new fields: write them with `..Default::default()`.

## Fixed

* **Vulkan on AMD without resizable BAR (Linux)**: shader code was left in system memory, which made ray tracing slow.
* **Vulkan**: a TLAS build crashed on devices where one memory type serves the GPU and the CPU.
* **Python**: a wrong buffer, pipeline, heap, device, fence or list is a `TypeError`, not a crash.
* **Metal**: a private variable read before a function call keeps its value, and a dropped list frees its encoders at once.
* **WebGPU**: the largest float is accepted in a shader. **WebGL2**: copies of textures from buffers take rows as WebGPU does.

## Known problems

* An ONNX `Session` takes fixed shapes and 32-bit numbers only. A very large model or batch in one run can make the driver reset the GPU.
* On GPUs without `shaderStorageImageWriteWithoutFormat`, such as the Raspberry Pi 5's, a storage texture that is still a function argument in the compiled shader may store wrong values.
* HTML pages: on a system with no fonts at all, Backspace does nothing in text inputs. Install a font, or give the page one with `add_font`.

## Install

* **Python**: `pip install compushady==1.0.0a6`. The wheels are attached below: Windows x64, Linux x86_64, Linux aarch64 and macOS universal2, for Python 3.6+.
* **Rust**: `compushady = "1.0.0-alpha.6"`.
* **Browsers**: `npm install compushady@alpha`.
* **Godot**: the addon has [releases of its own](https://github.com/rdeioris/compushady/releases/tag/godot-v1.0.0-alpha.6).

**Full changelog:** https://github.com/rdeioris/compushady/compare/v1.0.0a5...v1.0.0a6
