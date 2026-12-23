#!/usr/bin/env bash
# Installs the driver (needs your admin password once) and the app.
set -euo pipefail
cd "$(dirname "$0")/.."

DRIVER="build/driver/VoiceIsolator.driver"
APP="build/Mac Voice Isolator.app"
if [[ ! -d "$DRIVER" || ! -d "$APP" ]]; then
  scripts/build.sh
fi

echo "==> Installing driver to /Library/Audio/Plug-Ins/HAL (admin password needed)"
sudo scripts/driver.sh install "$DRIVER"
sleep 2

echo "==> Installing app to /Applications"
osascript -e 'quit app "Mac Voice Isolator"' >/dev/null 2>&1 || true
osascript -e 'quit app "Voice Isolator"' >/dev/null 2>&1 || true
rm -rf "/Applications/Voice Isolator.app"   # name used before v1.0
rm -rf "/Applications/Mac Voice Isolator.app"
cp -R "$APP" /Applications/
xattr -cr "/Applications/Mac Voice Isolator.app"   # iCloud Drive attributes break the signature check
open "/Applications/Mac Voice Isolator.app"

echo
echo "Done. Look for the waveform icon in the menu bar,"
echo "then choose \"Voice Isolator Microphone\" as the mic in your call app."
echo
echo "To uninstall later (app, virtual mic driver and voice sample), run:"
echo "  scripts/uninstall.sh"
