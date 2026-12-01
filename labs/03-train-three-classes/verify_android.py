#!/usr/bin/env python3
"""Compare the Android probe scores with the corresponding Python LiteRT output."""

import argparse
import json
import math
from pathlib import Path


def verify(metrics, android):
    if "INSTRUMENTATION_CODE: -1" not in android:
        raise ValueError("The Android probe did not finish successfully.")

    rows = {}
    for line in android.splitlines():
        label, separator, raw_scores = line.partition(": ")
        if separator and label in metrics["labels"]:
            rows[label] = [float(value) for value in raw_scores.split(",")]

    for fixture in metrics["fixtures"]:
        label = fixture["label"]
        expected = fixture["scores"]
        actual = rows[label]
        if len(actual) != len(expected) or not all(
            math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-6) for a, b in zip(actual, expected)
        ):
            raise ValueError(f"Score mismatch for {label}: {actual} vs {expected}")
        index = max(range(len(actual)), key=actual.__getitem__)
        gap = max(abs(a - b) for a, b in zip(actual, expected))
        print(f"{label}: {metrics['labels'][index]} {actual[index]:.2%}, max score difference {gap:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="Metrics JSON written by train.py")
    parser.add_argument("android", type=Path, help="Text output from Android instrumentation")
    args = parser.parse_args()
    verify(json.loads(args.metrics.read_text()), args.android.read_text())
