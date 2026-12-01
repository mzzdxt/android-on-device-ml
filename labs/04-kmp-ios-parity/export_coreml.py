#!/usr/bin/env python3
"""Export the same trained model and fixture inputs used in the LiteRT lab."""

import argparse
from pathlib import Path
import shutil

import coremltools as ct
import numpy as np
from PIL import Image
import tensorflow as tf


def export(trained, output):
    output.mkdir(parents=True, exist_ok=True)
    saved = tf.saved_model.load(str(trained / "saved-model"))
    serving = saved.signatures["serving_default"]
    model = ct.convert(
        [serving],
        source="tensorflow",
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_ONLY,
        minimum_deployment_target=ct.target.iOS15,
        inputs=[ct.TensorType(name="rgb", shape=(1, 96, 96, 3), dtype=np.float32)],
    )
    model.save(str(output / "Flowers.mlpackage"))

    assets = trained / "android-assets"
    label_path = assets / "flowers-labels.txt"
    shutil.copyfile(label_path, output / "flowers-labels.txt")
    for label in label_path.read_text().splitlines():
        with Image.open(assets / f"flowers-{label}.png") as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        assert rgb.shape == (96, 96, 3)
        normalized = (rgb.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        normalized.astype("<f4").tofile(output / f"flowers-{label}.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained", type=Path, help="Results directory produced by lab 03 train.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.trained, args.output)
