#!/usr/bin/env python3
"""Extract a benchmark report and summarize the warmed inference distribution."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def summary(values):
    ordered = sorted(values)
    return {"median": median(ordered), "p95": ordered[math.ceil(len(ordered) * .95) - 1]}


def summarize(text):
    if "INSTRUMENTATION_CODE: -1" not in text:
        raise ValueError("The Android benchmark did not finish successfully.")
    report = json.loads(next(line for line in text.splitlines() if line.startswith("{")))
    grouped = defaultdict(list)
    for result in report["rounds"]:
        grouped[result["model"]].append(result)
    output = {key: value for key, value in report.items() if key != "rounds"}
    output["models"] = {}
    for model, rounds in grouped.items():
        samples = [sample for result in rounds for sample in result["warm_inference_ms"]]
        output["models"][model] = {
            "warm_samples": len(samples),
            "session_init_ms": [sample["session_init_ms"] for sample in rounds],
            "first_inference_ms": [sample["first_inference_ms"] for sample in rounds],
            "thermal_start_end": [[row["thermal_start"], row["thermal_end"]] for row in rounds],
            "warm_inference_ms": summary(samples),
        }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.report.read_text()), indent=2))
