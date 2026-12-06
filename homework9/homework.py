import hashlib
import json

import onnxruntime as ort

from preprocessing import download_image, load_image, prepare_image

SAMPLE_URL = "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg"
FILES = ["hair_classifier_v1.onnx", "hair_classifier_v1.onnx.data", "sample.jpeg"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


with open("asset_manifest.json") as f:
    manifest = json.load(f)
for name in FILES:
    assert sha256(name) == manifest["files"][name]["sha256"], name
print("Checksums OK")

session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
for i in session.get_inputs():
    print("input:", i.name, i.shape, i.type)
for o in session.get_outputs():
    print("output:", o.name, o.shape, o.type)
print("Q1:", session.get_outputs()[0].name)

image = load_image("sample.jpeg")
print("sample size:", image.size, image.mode)
tensor = prepare_image(image)
print("Q2:", "x".join(map(str, tensor.shape[2:])))
print("Q3:", round(float(tensor[0, 0, 0, 0]), 3))

remote = prepare_image(download_image(SAMPLE_URL))
output = session.run(["output"], {"input": remote})[0]
print("Q4:", round(float(output.reshape(-1)[0]), 3))

with open("Dockerfile") as f:
    print("Q5:", next(line.split()[1] for line in f if line.startswith("FROM")))
