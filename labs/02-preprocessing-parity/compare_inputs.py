#!/usr/bin/env python3
"""Compare one fixed image across Python and Android and vary one preprocessing step."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

try:
    from ai_edge_litert.interpreter import Interpreter
except ModuleNotFoundError:
    import tensorflow as tf

    Interpreter = tf.lite.Interpreter


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "app/lab-assets"
IMAGE = ROOT / "app/src/main/assets/labrador.jpg"
IMAGE_SIZE = 224
INPUT_SHAPE = (1, IMAGE_SIZE, IMAGE_SIZE, 3)


def normalize(pixels):
    return (pixels.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)


def summarize(scores, labels):
    order = np.argsort(-scores, kind="stable")[:3]
    return [
        {"index": int(index), "label": labels[index], "score": float(scores[index])}
        for index in order
    ]


def report(capture):
    labels = (ASSETS / "labels.txt").read_text(encoding="utf-8").splitlines()
    interpreter = Interpreter(model_path=str(ASSETS / "efficientnet_lite0.tflite"), num_threads=1)
    interpreter.allocate_tensors()
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]

    def infer(tensor):
        interpreter.set_tensor(input_index, np.ascontiguousarray(tensor))
        interpreter.invoke()
        return interpreter.get_tensor(output_index).reshape(-1)

    android_pixels = np.fromfile(capture / "resize-rgb.bin", dtype=np.uint8).reshape(INPUT_SHAPE)
    android_input = np.fromfile(capture / "input-f32le.bin", dtype="<f4").reshape(INPUT_SHAPE)
    android_output = np.fromfile(capture / "output-f32le.bin", dtype="<f4")
    np.testing.assert_equal(android_output.shape, (len(labels),))

    # All three controlled cases start with the same resized bytes from Android.
    reference = normalize(android_pixels)
    reference_output = infer(reference)
    np.testing.assert_array_equal(reference, android_input)
    np.testing.assert_allclose(reference_output, android_output, rtol=1e-4, atol=1e-6)

    with Image.open(IMAGE) as image:
        python_pixels = np.asarray(
            image.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        ).reshape(INPUT_SHAPE)

    variants = {
        "same_rgb_correct_normalization": reference,
        "same_rgb_wrong_0_to_1": android_pixels.astype(np.float32) / np.float32(255.0),
        "swapped_red_blue": normalize(android_pixels[..., ::-1]),
        "pillow_bilinear_from_jpeg": normalize(python_pixels),
    }
    output = {
        "python_runtime": Interpreter.__module__,
        "first_android_rgb": android_pixels[0, 0, 0].tolist(),
        "first_android_input": android_input[0, 0, 0].tolist(),
        "android_top3": summarize(android_output, labels),
        "pillow_rgb_difference": {
            "different_channels": int(np.count_nonzero(python_pixels != android_pixels)),
            "channels": int(android_pixels.size),
        },
        "cases": {},
    }
    for name, tensor in variants.items():
        scores = reference_output if name == "same_rgb_correct_normalization" else infer(tensor)
        output["cases"][name] = {
            "input_max_abs_diff": float(np.max(np.abs(tensor - android_input))),
            "output_max_abs_diff": float(np.max(np.abs(scores - android_output))),
            "top3": summarize(scores, labels),
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="Directory produced by capture_android.sh")
    args = parser.parse_args()
    print(json.dumps(report(args.capture), indent=2))
