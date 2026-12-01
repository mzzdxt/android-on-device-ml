#!/usr/bin/env python3
"""Run a fixed classifier and a vision-language model on the same saved RGB images."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import median
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image
import tensorflow as tf


PROMPTS = {
    "describe": "Describe what is visible in one short English sentence.",
    "choose": "Which one is visible: daisy, dandelion, sunflower, or other? Answer with one word.",
}
ROOT = Path(__file__).resolve().parents[2]


def classifier_scores(interpreter, pixels):
    input_index = interpreter.get_input_details()[0]["index"]
    output_index = interpreter.get_output_details()[0]["index"]
    array = np.asarray(pixels, dtype=np.float32)
    array = ((array - np.float32(127.5)) / np.float32(127.5))[np.newaxis, ...]

    def invoke():
        interpreter.set_tensor(input_index, array)
        interpreter.invoke()
        return interpreter.get_tensor(output_index)[0]

    scores = invoke().tolist()
    timings = []
    for _ in range(30):
        started = perf_counter()
        invoke()
        timings.append((perf_counter() - started) * 1000)
    return scores, median(timings)


def run_vlm(cli, weights, projector, image, prompt):
    command = [
        str(cli), "-m", str(weights), "--mmproj", str(projector), "--image", str(image),
        "-p", prompt, "-n", "40", "-c", "2048", "-t", "4", "-ngl", "0",
        "--temp", "0", "--seed", "1701", "--no-mmproj-offload", "--no-warmup",
    ]
    started = perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, check=True, timeout=90)
    elapsed = (perf_counter() - started) * 1000
    answer = completed.stdout.partition("\nAssistant:")[0].strip()
    if not answer:
        raise ValueError(f"No output for {image} with prompt {prompt!r}")
    return {"answer": answer, "process_total_ms": elapsed, "stdout": completed.stdout}


def compare(trained, cli, weights, projector, output):
    output.mkdir(parents=True, exist_ok=True)
    assets = trained / "android-assets"
    model = assets / "flowers.tflite"
    labels = (assets / "flowers-labels.txt").read_text().splitlines()
    interpreter = tf.lite.Interpreter(model_path=str(model), num_threads=1)
    interpreter.allocate_tensors()
    sources = {name: assets / f"flowers-{name}.png" for name in labels}
    sources["other"] = ROOT / "app/src/main/assets/labrador.jpg"
    comparisons = []
    for name, source in sources.items():
        shared_image = output / f"{name}-96.png"
        with Image.open(source) as image:
            pixels = image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
            pixels.save(shared_image)
        scores, warmed_ms = classifier_scores(interpreter, pixels)
        top_class = labels[max(range(len(labels)), key=scores.__getitem__)]
        comparisons.append({
            "fixture": name,
            "input_png_sha256": sha256(shared_image.read_bytes()).hexdigest(),
            "classifier_scores": dict(zip(labels, scores)),
            "classifier_top1": top_class,
            "classifier_warm_median_ms": warmed_ms,
            "vlm": {key: run_vlm(cli, weights, projector, shared_image, prompt) for key, prompt in PROMPTS.items()},
        })
    report = {
        "machine": platform.machine(),
        "system": platform.mac_ver()[0] if platform.system() == "Darwin" else platform.system(),
        "classifier_model_bytes": model.stat().st_size,
        "vlm_language_bytes": weights.stat().st_size,
        "vlm_visual_bytes": projector.stat().st_size,
        "prompts": PROMPTS,
        "cases": comparisons,
    }
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained", type=Path)
    parser.add_argument("cli", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("projector", type=Path)
    parser.add_argument("output", type=Path)
    compare(**vars(parser.parse_args()))
