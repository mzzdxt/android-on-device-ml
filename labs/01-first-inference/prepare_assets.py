#!/usr/bin/env python3
"""Download and validate the model, then extract its ordered labels."""

import argparse
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "app/lab-assets"
MODEL = "efficientnet_lite0.tflite"
MODEL_SHA256 = "6c7ab0a6e5dcbf38a8c33b960996a55a3b4300b36a018c4545801de3a3c8bde0"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/image_classifier/"
    "efficientnet_lite0/float32/1/efficientnet_lite0.tflite"
)


def prepare(source):
    ASSETS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=ASSETS) as temp:
        model = Path(temp) / MODEL
        if source is not None:
            shutil.copyfile(source, model)
        elif (ASSETS / MODEL).is_file():
            shutil.copyfile(ASSETS / MODEL, model)
        else:
            subprocess.run(
                [
                    "curl", "--fail", "--silent", "--show-error", "--location",
                    "--retry", "2", "--connect-timeout", "15", "--max-time", "180",
                    "--output", str(model), MODEL_URL,
                ],
                check=True,
            )

        digest = sha256(model.read_bytes()).hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError(f"Model SHA-256 mismatch: {digest}")

        with ZipFile(model) as archive:
            labels = archive.read("labels_without_background.txt").decode("utf-8").splitlines()
        if len(labels) != 1000 or any(not label.strip() for label in labels):
            raise ValueError("Expected 1000 nonempty labels in the model.")

        label_file = Path(temp) / "labels.txt"
        label_file.write_text("\n".join(labels) + "\n", encoding="utf-8")
        model.replace(ASSETS / MODEL)
        label_file.replace(ASSETS / "labels.txt")

    print(f"Prepared {ASSETS} (model SHA-256: {digest})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-file", type=Path, help="Use a local copy of the official model.")
    prepare(parser.parse_args().model_file)
