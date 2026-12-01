#!/usr/bin/env python3
"""Summarize adjacent analyzer timestamps and per-frame timing from CameraLab logcat."""

import argparse
from itertools import groupby
import json
import math
from pathlib import Path
import re
from statistics import median


FRAME = re.compile(
    r"slow=(true|false) sensor_ns=(\d+) size=(\d+x\d+) rotation=(\d+) "
    r"preprocess_ms=([0-9.]+) inference_ms=([0-9.]+) callback_to_ui_ms=([0-9.]+)"
)


def distribution(values):
    ordered = sorted(values)
    return {"median": median(ordered), "p95": ordered[math.ceil(0.95 * len(ordered)) - 1]}


def summarize(lines, warmup, samples):
    matches = [match for line in lines if (match := FRAME.search(line))]
    longest = {}
    for key, group in groupby(matches, key=lambda match: match[1]):
        segment = list(group)
        if len(segment) > len(longest.get(key, [])):
            longest[key] = segment
    result = {}
    for label, key in (("baseline", "false"), ("delay_120_ms", "true")):
        frames = longest.get(key, [])[warmup:warmup + samples]
        if len(frames) != samples:
            raise ValueError(f"{label}: expected {samples + warmup} adjacent frames, found {len(longest.get(key, []))}")
        timestamps = [int(match[2]) for match in frames]
        gaps = [(b - a) / 1_000_000 for a, b in zip(timestamps, timestamps[1:])]
        if min(gaps) <= 0:
            raise ValueError(f"{label}: camera timestamps are not increasing")
        result[label] = {
            "samples": len(frames),
            "sizes": sorted({match[3] for match in frames}),
            "rotation_degrees": sorted({int(match[4]) for match in frames}),
            "capture_interval_ms": distribution(gaps),
            **{
                name: distribution([float(match[column]) for match in frames])
                for column, name in ((5, "preprocess_ms"), (6, "inference_ms"), (7, "callback_to_ui_ms"))
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()
    if args.warmup < 0 or args.samples < 2:
        parser.error("warmup must be nonnegative and samples must be at least 2")
    print(json.dumps(summarize(args.log.read_text().splitlines(), args.warmup, args.samples), indent=2))
