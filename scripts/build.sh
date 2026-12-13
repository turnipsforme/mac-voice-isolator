#!/usr/bin/env bash
# Builds the virtual microphone driver and the menu bar app into ./build.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

command -v swift >/dev/null || { echo "Swift not found. Install Xcode or run: xcode-select --install"; exit 1; }
command -v clang++ >/dev/null || { echo "clang++ not found. Run: xcode-select --install"; exit 1; }
[[ "$(uname -m)" == "arm64" ]] || echo "Warning: this build targets Apple Silicon (arm64)."

"$ROOT/scripts/fetch-deps.sh"

echo "==> Building driver"
"$ROOT/scripts/build-driver.sh"

echo "==> Building RE-USE engine"
command -v cargo >/dev/null || { echo "Rust not found. Install it from https://rustup.rs"; exit 1; }
(cd Engine/hush-core && cargo build --release)

echo "==> Building app"
(cd App && swift build -c release --arch arm64)
BIN="$(cd App && swift build -c release --arch arm64 --show-bin-path)/VoiceIsolator"

APP="build/Mac Voice Isolator.app"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources/Models"
cp "$BIN" "$APP/Contents/MacOS/VoiceIsolator"
cp App/Resources/Info.plist "$APP/Contents/Info.plist"
cp -R App/Vendor/models/ "$APP/Contents/Resources/Models/"
# The RE-USE weights may only be redistributed with their license (section 3.1).
cp licenses/NVIDIA-One-Way-Noncommercial-License.txt "$APP/Contents/Resources/Models/"
# The driver and its installer ride along, for Settings › Driver.
cp -R build/driver/VoiceIsolator.driver "$APP/Contents/Resources/"
cp scripts/driver.sh "$APP/Contents/Resources/"
[[ -f App/Resources/AppIcon.icns ]] && cp App/Resources/AppIcon.icns "$APP/Contents/Resources/"

# Downloaded files carry extended attributes that codesign rejects.
xattr -cr "$APP"
codesign --force --sign - --timestamp=none "$APP"

echo
echo "Built:"
echo "  build/driver/VoiceIsolator.driver"
echo "  $APP"
echo "Next: scripts/install.sh"
