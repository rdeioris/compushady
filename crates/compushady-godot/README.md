# compushady for Godot

ONNX models in Godot 4.4 and later: classification, detection, segmentation, any network that
`compushady::onnx` takes. A model runs in compute shaders on the `RenderingDevice` that Godot draws
with, so textures go in and out without a copy through the CPU, and the game goes on meanwhile.
There is nothing else to install: no ONNX Runtime, no CUDA, no Python.

```gdscript
extends Node

var session: OnnxSession

func _ready() -> void:
	session = OnnxSession.create(load("res://yolo11n.onnx"), {"shapes": {"images": [1, 3, 640, 640]}})
	session.completed.connect(func(outputs: Dictionary): print(outputs["output0"].get_shape()))
	session.failed.connect(func(error: String): push_error(error))

func _process(_delta: float) -> void:
	if not session.is_busy():
		session.run_async({"images": OnnxImage.create($Camera.texture, {"fit": "letterbox"})})
```

## Install

Download `compushady-godot-<version>.zip` from the
[releases](https://github.com/rdeioris/compushady/releases) (those named "compushady for Godot") and
unpack it into your project: it is one folder, `addons/compushady`, with
a library for each platform. There is nothing to switch on. Exported games get the library of their
platform.

| Platform | Library |
| --- | --- |
| Windows x86-64, arm64 | no Visual C++ runtime needed |
| Linux x86-64, arm64 | glibc 2.28 or later |
| macOS 11 or later | universal: Apple and Intel processors |
| Android arm64, x86-64 | Android 7 (API 24) or later |
| iOS 14 or later | an xcframework, for devices and simulators |

The macOS library has no Apple developer's signature. If macOS blocks it after a download:
`xattr -dr com.apple.quarantine addons/compushady`. There is no library for the web.

## Build

```
python build.py
```

puts the library for this computer into `project/addons/compushady`. Rust 1.88 is needed.
`scripts/release_godot.py`, in the repository, builds those of all platforms and the zip.

## Classes

Their full description is in Godot's own help, after the extension is loaded.

* `OnnxModel`: a resource. `load("res://model.onnx")` gives one, and `.onnx` files are exported with
  the game as other resources are. `OnnxModel.load_file(path)` reads any other file. `get_inputs()`
  and `get_outputs()` list names, types and shapes.
* `OnnxSession`: a model that runs. `run_async(inputs)` returns at once, and the signal `completed`
  has the outputs some frames later. `run(inputs)` waits, for tools and tests. Keep it in a variable:
  its run is dropped with it.
* `OnnxImage`: a picture for an input, with `fit` ("stretch", "letterbox", "letterbox_top_left"),
  `pad`, `mean`, `std` and `order`. `to_source()` takes a point of the input back to the picture.
* `OnnxTensor`: numbers of a shape. `to_float32_array()`, `to_int64_array()`, `to_image()`;
  `OnnxTensor.from_float32(shape, values)` and others make one.

An input takes an `OnnxTensor`, a packed array, an `Image`, a `Texture2D` or an `OnnxImage`.

Options of `OnnxSession.create(model, options)`:

| Option | Default | |
| --- | --- | --- |
| `backend` | `"auto"` | `"gpu"` or `"cpu"` for that one alone |
| `shapes` | `{}` | shapes of the inputs that the model leaves open; else those of the first run |
| `dispatches_per_frame` | `0`, all | how much of the model each frame gets; see `get_dispatch_count()` |
| `read_outputs` | `true` | `false` leaves the outputs on the GPU |

`session.output_texture("output", {"scale": 0.5, "offset": 0.5})`, after the signal `prepared`, is a
texture that every run writes that output into: for models that make pictures, masks and depths.

## GPU and CPU

The GPU needs the Forward+ or the Mobile renderer. With the Compatibility renderer, headless, and for
a model with an operator that the GPU does not take, the model runs on the CPU, on a thread:
`get_backend()` says which it is, `get_cpu_reason()` why. The CPU is there to be right, not to be
fast: YOLO11n took 15 seconds on a desktop computer.

A model on the GPU shares it with the game. One that takes longer than a frame has to spare makes
the game stutter: spread it with `dispatches_per_frame`.

Integers are of 32 bits on the GPU: a larger `int64` in an input is an error.

## Example and tests

`project` is a Godot project. `examples/yolo` finds things in a photograph and draws boxes; its
README says where the model comes from. `python build.py --test GODOT` runs `test/run.gd` headless,
and with `--gpu` in a window.

The first time that Godot 4.7.2 opens a project with this extension it may crash as it closes. It
does so with any godot-rust extension that has a class, and not the second time.
