"""Downloads the models compushady::onnx is tested with and writes, next to each, an input
and the outputs onnxruntime computes for it on the CPU.

    python scripts/onnx_models.py third_party/onnx-models
    python scripts/onnx_models.py --own my-onnx-models

Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS.
The second form downloads nothing: it writes the inputs and outputs of the models that are in the
directory already, of any number of inputs of fixed shapes, of floats or integers. An input file
that exists (<model>.input0.f32, and so on in the model's order; .i32 for int32 and int64) is used:
noise, or ones for integers, is not what every model is for. The test `own_models` reads the directory from COMPUSHADY_ONNX_OWN."""
import glob
import hashlib
import os
import sys
import urllib.request

import numpy
import onnxruntime

CLASSIFICATION = "https://github.com/onnx/models/raw/main/validated/vision/classification/"
YOLO11 = "https://github.com/ultralytics/assets/releases/download/v8.3.0/"
YOLOX = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/"
# Name: URL, input shape, largest input value (None for a normal distribution).
# The YOLO11 models are AGPL-3.0, YOLOX is Apache-2.0: downloaded for tests, never shipped.
MODELS = {
    "squeezenet1.1-7": (CLASSIFICATION + "squeezenet/model/squeezenet1.1-7.onnx", (1, 3, 224, 224), None),
    "mobilenetv2-12": (CLASSIFICATION + "mobilenet/model/mobilenetv2-12.onnx", (1, 3, 224, 224), None),
    "resnet50-v1-12": (CLASSIFICATION + "resnet/model/resnet50-v1-12.onnx", (1, 3, 224, 224), None),
    "yolo11n": (YOLO11 + "yolo11n.onnx", (1, 3, 640, 640), 1.0),
    "yolo11n-seg": (YOLO11 + "yolo11n-seg.onnx", (1, 3, 640, 640), 1.0),
    "yolox_nano": (YOLOX + "yolox_nano.onnx", (1, 3, 416, 416), 255.0),
}
SHA256 = {
    "squeezenet1.1-7": "1eeff551a67ae8d565ca33b572fc4b66e3ef357b0eb2863bb9ff47a918cc4088",
    "mobilenetv2-12": "c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5",
    "resnet50-v1-12": "3f03fdef724b22947eed826f1eef1dc5c34151bb4c37d634f1db89dfa2dd1526",
    "yolo11n": "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
    "yolo11n-seg": "0bc32bc92e985b881141ef9bd2216e2a746f70519d0d24da9fc85decc4428cf4",
    "yolox_nano": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
}


def verify(name, path):
    with open(path, "rb") as file:
        digest = hashlib.sha256(file.read()).hexdigest()
    if digest != SHA256[name]:
        raise SystemExit(
            f"{path} is not the {name} the tests expect: SHA-256 {digest}, expected {SHA256[name]}. "
            "Delete it and run this again."
        )


def download(name, url, model):
    # Renamed when complete, so that an interrupted download is not taken for a model.
    part = model + ".part"
    print("downloading", name)
    urllib.request.urlretrieve(url, part)
    verify(name, part)
    os.replace(part, model)


def own(directory):
    models = sorted(glob.glob(os.path.join(glob.escape(directory), "*.onnx")))
    if not models:
        raise SystemExit(f"no .onnx file in {directory}")
    for path in models:
        base = path[:-len(".onnx")]
        random = numpy.random.default_rng(0)
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        inputs = {}
        for index, declared in enumerate(session.get_inputs()):
            integers = {"tensor(int32)": "int32", "tensor(int64)": "int64"}.get(declared.type)
            file = f"{base}.input{index}." + ("i32" if integers else "f32")
            if not os.path.exists(file):
                print(file, "is missing: writing", "ones" if integers else "noise")
                if integers:
                    numpy.ones(declared.shape, "<i4").tofile(file)
                else:
                    random.uniform(-1, 1, declared.shape).astype("<f4").tofile(file)
            data = numpy.fromfile(file, "<i4" if integers else "<f4").reshape(declared.shape)
            inputs[declared.name] = data.astype(integers) if integers else data
        outputs = session.run(None, inputs)
        # Before any output file changes: the module's integers have 32 bits.
        for declared, output in zip(session.get_outputs(), outputs):
            if output.dtype.kind == "i" and numpy.any((output < -2**31) | (output >= 2**31)):
                raise SystemExit(f"{os.path.basename(path)}: output {declared.name} has integers "
                                 "that do not fit 32 bits")
        for old in glob.glob(glob.escape(base) + ".output*.[fi]32"):
            # Only ours: <model>.output<number>.f32 or .i32.
            if old[len(base) + len(".output"):-len(".f32")].isdecimal():
                os.remove(old)
        for index, output in enumerate(outputs):
            integers = output.dtype.kind == "i"
            output.astype("<i4" if integers else "<f4").tofile(f"{base}.output{index}." + ("i32" if integers else "f32"))
        print(os.path.basename(base), "outputs", *(output.shape for output in outputs))


def main(directory):
    os.makedirs(directory, exist_ok=True)
    for name, (url, shape, largest) in MODELS.items():
        model = os.path.join(directory, name + ".onnx")
        if os.path.exists(model):
            verify(name, model)
        else:
            download(name, url, model)
        random = numpy.random.default_rng(0)
        data = random.standard_normal(shape) if largest is None else random.uniform(0, largest, shape)
        data = data.astype("<f4")
        session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        outputs = session.run(None, {session.get_inputs()[0].name: data})
        data.tofile(os.path.join(directory, name + ".input.f32"))
        for index, output in enumerate(outputs):
            output.astype("<f4").tofile(os.path.join(directory, f"{name}.output{index}.f32"))
        # Those of a model that had more outputs: the test counts the files.
        prefix = os.path.join(directory, name + ".output")
        for path in glob.glob(glob.escape(prefix) + "*.f32"):
            index = path[len(prefix):-len(".f32")]
            if index.isdecimal() and int(index) >= len(outputs):
                os.remove(path)
        with open(os.path.join(directory, name + ".shape"), "w") as file:
            file.write(" ".join(str(d) for d in shape))
        print(name, "outputs", *(output.shape for output in outputs))


if __name__ == "__main__":
    if sys.argv[1] == "--own":
        own(sys.argv[2])
    else:
        main(sys.argv[1])
