#!/bin/sh
set -eu

if [ "$#" -ne 3 ]; then
    printf 'Usage: %s ASSETS_DIRECTORY SIMULATOR_UDID OUTPUT_JSON\n' "$0" >&2
    exit 2
fi
repo=$(CDPATH= cd -- "$(dirname "$0")/../.." && pwd)
assets=$(CDPATH= cd -- "$1" && pwd)
device=$2
destination=$3
arch=$(uname -m)
case "$arch" in
    x86_64) target=IosX64; folder=iosX64 ;;
    arm64) target=IosSimulatorArm64; folder=iosSimulatorArm64 ;;
    *) printf 'Unsupported Mac architecture: %s\n' "$arch" >&2; exit 1 ;;
esac
sdk=$(xcrun --sdk iphonesimulator --show-sdk-path)
(cd "$repo" && ./gradlew ":classifier-core:linkDebugFramework$target")
framework="$repo/classifier-core/build/bin/$folder/debugFramework"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT HUP INT TERM
app="$work/ClassifierProbe.app"
mkdir "$app"
xcrun coremlcompiler compile "$assets/Flowers.mlpackage" "$app"
cp "$assets"/flowers-*.bin "$assets/flowers-labels.txt" "$app/"
xcrun --sdk iphonesimulator swiftc -target "$arch-apple-ios17.0-simulator" -sdk "$sdk" \
    -parse-as-library -swift-version 5 -module-name ClassifierProbe -F "$framework" -framework ClassifierCore \
    "$repo/labs/04-kmp-ios-parity/ClassifierProbe.swift" -o "$app/ClassifierProbe"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>ClassifierProbe</string>
  <key>CFBundleIdentifier</key><string>dev.edgelearning.classifierprobe</string>
  <key>CFBundleName</key><string>ClassifierProbe</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleSupportedPlatforms</key><array><string>iPhoneSimulator</string></array>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>MinimumOSVersion</key><string>17.0</string>
  <key>UIDeviceFamily</key><array><integer>1</integer><integer>2</integer></array>
  <key>UILaunchScreen</key><dict/>
</dict>
</plist>
PLIST
codesign --force --sign - "$app"
bundle_id=dev.edgelearning.classifierprobe
xcrun simctl bootstatus "$device" -b
xcrun simctl install "$device" "$app"
container=$(xcrun simctl get_app_container "$device" "$bundle_id" data)
report="$container/Documents/parity.json"
xcrun simctl terminate "$device" "$bundle_id" >/dev/null 2>&1 || true
rm -f "$report"
xcrun simctl launch "$device" "$bundle_id"
attempt=0
until [ -s "$report" ]; do
    attempt=$((attempt + 1))
    if [ "$attempt" -ge 45 ]; then
        printf 'No iOS report available after %s seconds. Check the simulator app or logs.\n' "$attempt" >&2
        exit 1
    fi
    sleep 1
done
cp "$report" "$destination"
