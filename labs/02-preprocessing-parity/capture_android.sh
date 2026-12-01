#!/bin/sh
set -eu

if [ "$#" -ne 1 ]; then
    printf 'Usage: %s OUTPUT_DIRECTORY\n' "$0" >&2
    exit 2
fi

report=$(adb shell am instrument -w -r \
    dev.edgelearning.classifier.test/dev.edgelearning.classifier.PreprocessingProbe)
printf '%s\n' "$report"
printf '%s\n' "$report" | grep -q 'INSTRUMENTATION_CODE: -1'

mkdir -p "$1"
for name in resize-rgb.bin input-f32le.bin output-f32le.bin; do
    adb exec-out run-as dev.edgelearning.classifier cat "files/preprocessing-probe/$name" > "$1/$name"
done
