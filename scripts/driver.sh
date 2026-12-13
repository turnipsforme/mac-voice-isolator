#!/usr/bin/env bash
# Installs, updates or removes the Voice Isolator virtual microphone driver
# (only the driver: never the app or your voice sample). Run as root.
#   driver.sh install <path/to/VoiceIsolator.driver>   (also updates)
#   driver.sh uninstall
# The app runs its bundled copy of this script from Settings › Driver.
set -euo pipefail
DEST="/Library/Audio/Plug-Ins/HAL/VoiceIsolator.driver"

case "${1:-}" in
  install)
    SRC="${2:-}"
    [[ -f "$SRC/Contents/Info.plist" ]] || { echo "Not a driver bundle: $SRC" >&2; exit 1; }
    rm -rf "$DEST"
    cp -R "$SRC" "$DEST"
    chown -R root:wheel "$DEST"
    xattr -cr "$DEST" 2>/dev/null || true   # quarantine, iCloud Drive attributes
    ;;
  uninstall)
    rm -rf "$DEST"
    ;;
  *)
    echo "usage: $0 install <VoiceIsolator.driver> | uninstall" >&2
    exit 2
    ;;
esac

# Restart the audio system so it loads the change (sound drops out for a second).
killall coreaudiod 2>/dev/null || true
