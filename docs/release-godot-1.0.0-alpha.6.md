First release of compushady for Godot: ONNX models in Godot 4.4 and later, from GDScript. A model runs in compute shaders on the `RenderingDevice` that Godot draws with, while the game goes on. There is nothing else to install: no ONNX Runtime, no CUDA, no Python.

```gdscript
var session: OnnxSession

func _ready() -> void:
	session = OnnxSession.create(load("res://yolo11n.onnx"), {"shapes": {"images": [1, 3, 640, 640]}})
	session.completed.connect(func(outputs: Dictionary): print(outputs["output0"].get_shape()))
	session.run_async({"images": OnnxImage.create(load("res://photo.jpg"), {"fit": "letterbox"})})
```

* `.onnx` files are resources: `load()` reads them, and they are exported with the game.
* Images and textures as inputs, with resizing, letterboxing and normalisation; outputs as arrays, images or textures.
* `dispatches_per_frame` spreads a large model over several frames.
* A CPU fallback, slow but complete, for the Compatibility renderer, headless runs and operators that the GPU does not take.

## Install

Unpack `compushady-godot-1.0.0-alpha.6.zip` into your project: it is one folder, `addons/compushady`. The [README](https://github.com/rdeioris/compushady/blob/godot-v1.0.0-alpha.6/crates/compushady-godot/README.md) describes the classes, and there is an [example with YOLO11n](https://github.com/rdeioris/compushady/tree/godot-v1.0.0-alpha.6/crates/compushady-godot/project/examples/yolo).

| Platform | Tested in Godot 4.7.2 |
| --- | --- |
| Windows x86-64 | yes |
| Linux x86-64 (glibc 2.28 or later) | yes |
| macOS 11 or later, Apple and Intel processors | yes; Intel through Rosetta, on the CPU |
| Android arm64 (Android 7 or later) | yes |
| Linux arm64 | on the CPU, on a Raspberry Pi 5 |
| iOS 14 or later | on the CPU, in the simulator; not on a device |
| Windows arm64, Android x86-64 | not tested |

## Known problems

* Godot 4.7.2 may crash as it closes the first time it opens or imports a project with this extension, and not the second time. It does so with other godot-rust extensions too.
* The macOS library has no Apple developer's signature. If macOS blocks it: `xattr -dr com.apple.quarantine addons/compushady`.
* There is no library for the web.

compushady is under the MIT licence; the licences of the crates inside are in `addons/compushady/LICENSES.txt`.
