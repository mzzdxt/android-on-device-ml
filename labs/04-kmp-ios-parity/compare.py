#!/usr/bin/env python3
"""Validate both deployed implementations against the fixed Python inputs."""

import argparse
import json
import math
from pathlib import Path


def compare(reference, android, ios):
    labels = reference["labels"]
    if "INSTRUMENTATION_CODE: -1" not in android:
        raise ValueError("The Android probe did not finish successfully.")
    android_rows = {}
    android_rankings = {}
    for line in android.splitlines():
        label, separator, scores = line.partition(": ")
        if separator and label in labels:
            android_rows[label] = [float(score) for score in scores.split(",")]
        if separator and label.startswith("rank "):
            android_rankings[label.removeprefix("rank ")] = scores.split(",")
    ios_rows = {row["fixture"]: row for row in ios}

    result = []
    for fixture in reference["fixtures"]:
        label, expected = fixture["label"], fixture["scores"]
        indices = sorted(range(len(expected)), key=lambda index: -expected[index])
        expected_top3 = [labels[index] for index in indices[:3]]
        android_scores = android_rows[label]
        ios_scores = ios_rows[label]["scores"]
        row = {"fixture": label, "top3": expected_top3}
        for name, scores, ranking in [
            ("android", android_scores, android_rankings[label]),
            ("ios", ios_scores, ios_rows[label]["top3"]),
        ]:
            if ranking != expected_top3 or len(expected) != len(scores):
                raise ValueError(f"{name} ranking or score count differs for {label}: {ranking}")
            if not all(math.isclose(a, b, rel_tol=1e-4, abs_tol=1e-5) for a, b in zip(scores, expected)):
                raise ValueError(f"{name} score differs for {label}: {scores} vs {expected}")
            row[f"{name}_max_abs_difference"] = max(abs(a - b) for a, b in zip(scores, expected))
        result.append(row)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("android", type=Path)
    parser.add_argument("ios", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(
        json.loads(args.metrics.read_text()),
        args.android.read_text(),
        json.loads(args.ios.read_text()),
    ), indent=2))
