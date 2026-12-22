"""Downloads the models compushady::onnx is tested with and writes, next to each, an input
and the outputs onnxruntime computes for it on the CPU.

    python scripts/onnx_models.py third_party/onnx-models

Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS."""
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
    "yolo11n": "634279b40c07c6391472c51ad45b81ebc48706a9a1fe72dd3396322acd0c053b",
    "yolo11n-seg": "0bc32bc92e985b881141ef9bd2216e2a746f70519d0d24da9fc85decc4428cf4",
    "yolox_nano": "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d",
}


def download(name, url, model):
    # Renamed when complete, so that an interrupted download is not taken for a model.
    part = model + ".part"
    print("downloading", name)
    urllib.request.urlretrieve(url, part)
    if name in SHA256:
        with open(part, "rb") as file:
            digest = hashlib.sha256(file.read()).hexdigest()
        if digest != SHA256[name]:
            raise SystemExit(f"{part}: SHA-256 {digest}, expected {SHA256[name]}")
    os.replace(part, model)


def main(directory):
    os.makedirs(directory, exist_ok=True)
    for name, (url, shape, largest) in MODELS.items():
        model = os.path.join(directory, name + ".onnx")
        if not os.path.exists(model):
            download(name, url, model)
        random = numpy.random.default_rng(0)
        data = random.standard_normal(shape) if largest is None else random.uniform(0, largest, shape)
        data = data.astype("<f4")
        session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        outputs = session.run(None, {session.get_inputs()[0].name: data})
        data.tofile(os.path.join(directory, name + ".input.f32"))
        for index, output in enumerate(outputs):
            output.astype("<f4").tofile(os.path.join(directory, f"{name}.output{index}.f32"))
        with open(os.path.join(directory, name + ".shape"), "w") as file:
            file.write(" ".join(str(d) for d in shape))
        print(name, "outputs", *(output.shape for output in outputs))


if __name__ == "__main__":
    main(sys.argv[1])
