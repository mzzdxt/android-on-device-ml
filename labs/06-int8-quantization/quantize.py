#!/usr/bin/env python3
"""Convert the lab 03 model to internal INT8, then compare on the unchanged test set."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03-train-three-classes"))
from train import CLASSES, SPLIT_SIZES, load_splits, tensor


def predict(model, examples, labels):
    interpreter = tf.lite.Interpreter(model_content=model, num_threads=1)
    interpreter.allocate_tensors()
    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]
    scores = []
    for example in examples:
        interpreter.set_tensor(input_detail["index"], example[np.newaxis, ...])
        interpreter.invoke()
        scores.append(interpreter.get_tensor(output_detail["index"])[0])
    scores = np.asarray(scores)
    predictions = scores.argmax(axis=1)
    return scores, {
        "bytes": len(model),
        "input_dtype": input_detail["dtype"].__name__,
        "output_dtype": output_detail["dtype"].__name__,
        "int8_tensor_count": sum(item["dtype"] == np.int8 for item in interpreter.get_tensor_details()),
        "correct": int(np.count_nonzero(predictions == labels)),
        "confusion_matrix": tf.math.confusion_matrix(labels, predictions, num_classes=len(CLASSES)).numpy().tolist(),
    }


def quantize(archive, trained, output):
    data, manifest = load_splits(archive)
    if manifest != json.loads((trained / "split.json").read_text()):
        raise ValueError("Data split differs from lab 03; use the original archive and seed.")
    calibration = [
        row[0] for offset in range(0, len(data["train"]), SPLIT_SIZES["train"])
        for row in data["train"][offset:offset+30]
    ]

    def representatives():
        for image in calibration:
            yield [tensor(image)[np.newaxis, ...]]

    converter = tf.lite.TFLiteConverter.from_saved_model(str(trained / "saved-model"))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representatives
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.float32
    converter.inference_output_type = tf.float32
    int8_model = converter.convert()

    examples = tensor([example for example, _ in data["test"]])
    labels = np.array([label for _, label in data["test"]])
    float_model = (trained / "android-assets/flowers.tflite").read_bytes()
    float_scores, float_metrics = predict(float_model, examples, labels)
    int8_scores, int8_metrics = predict(int8_model, examples, labels)
    if not int8_metrics["int8_tensor_count"]:
        raise ValueError("The converted model contains no INT8 tensors.")
    results = {
        "classes": CLASSES,
        "calibration_samples": len(calibration),
        "test_samples": len(labels),
        "float32": float_metrics,
        "int8": int8_metrics,
        "changed_top1": int(np.count_nonzero(float_scores.argmax(axis=1) != int8_scores.argmax(axis=1))),
        "max_abs_score_difference": float(np.max(np.abs(float_scores - int8_scores))),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "flowers-int8.tflite").write_bytes(int8_model)
    (output / "quantization.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    quantize(args.archive, args.trained, args.output)
