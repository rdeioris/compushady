"""Downloads the models compushady::onnx is tested with and writes, next to each, an input
and the output onnxruntime computes for it on the CPU.

    python scripts/onnx_models.py third_party/onnx-models

Needs numpy and onnxruntime. The tests read the directory from COMPUSHADY_ONNX_MODELS."""
import os
import sys
import urllib.request

import numpy
import onnxruntime

BASE = "https://github.com/onnx/models/raw/main/validated/vision/classification/"
MODELS = {
    "squeezenet1.1-7": "squeezenet/model/squeezenet1.1-7.onnx",
    "mobilenetv2-12": "mobilenet/model/mobilenetv2-12.onnx",
    "resnet50-v1-12": "resnet/model/resnet50-v1-12.onnx",
}
SHAPE = (1, 3, 224, 224)


def main(directory):
    os.makedirs(directory, exist_ok=True)
    for name, path in MODELS.items():
        model = os.path.join(directory, name + ".onnx")
        if not os.path.exists(model):
            print("downloading", name)
            urllib.request.urlretrieve(BASE + path, model)
        data = numpy.random.default_rng(0).standard_normal(SHAPE).astype("<f4")
        session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
        output = session.run(None, {session.get_inputs()[0].name: data})[0].astype("<f4")
        data.tofile(os.path.join(directory, name + ".input.f32"))
        output.tofile(os.path.join(directory, name + ".output.f32"))
        with open(os.path.join(directory, name + ".shape"), "w") as shape:
            shape.write(" ".join(str(d) for d in SHAPE))
        print(name, "output", output.shape)


if __name__ == "__main__":
    main(sys.argv[1])
