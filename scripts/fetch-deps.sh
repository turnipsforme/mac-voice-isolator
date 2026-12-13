#!/usr/bin/env bash
# Downloads everything the build needs. Run once; the app itself never goes online.
#   - libASPL (MIT), for the virtual microphone driver
#   - sherpa-onnx v2.0.3 static libraries for macOS arm64 (Apache-2.0)
#   - VoxLock voice isolation model (Apache-2.0)
#   - NVIDIA Real-time RE-USE weights (NVIDIA One-Way Noncommercial License:
#     non-commercial research and educational use only; never committed to git)
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

SHERPA_VERSION="v2.0.3"
SHERPA_PKG="sherpa-onnx-${SHERPA_VERSION}-osx-arm64-static-no-tts-lib"
SHERPA_SHA="02d0059b66a8fcd20d711962943b37b59b499536077e6c3a42bb64c3d750455f"
MODELS_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models"
REUSE_URL="https://huggingface.co/nvidia/Real-time_RE-USE/resolve/4c0c186272ca853cd18d832fc5c28777b62f32d1/model.safetensors"
REUSE_SHA="6eac4e8cc721f99a22cde7eac3c9f8e2826ced5dc8a4234fd1977de1ec0d3ade"
VOXLOCK_SHA="bcb947f9e8676d3e963f6048b0088505c84f0843bfdc88cb26dde3264d81570b"

TMP="$ROOT/.downloads"
mkdir -p "$TMP"

fetch() { # url dest sha256
  if [[ -f "$2" ]] && echo "$3  $2" | shasum -a 256 -c --status; then
    return
  fi
  echo "Downloading $(basename "$2")..."
  curl -fL --progress-bar -o "$2.part" "$1"
  echo "$3  $2.part" | shasum -a 256 -c --status || { echo "Checksum mismatch for $2"; exit 1; }
  mv "$2.part" "$2"
}

# libASPL
if [[ ! -f Vendor/libASPL/include/aspl/Driver.hpp ]]; then
  echo "Cloning libASPL..."
  mkdir -p Vendor
  git clone --quiet --depth 1 --branch v3.1.2 https://github.com/gavv/libASPL.git Vendor/libASPL
fi

# sherpa-onnx static libraries
if [[ ! -f App/Vendor/sherpa-onnx/lib/libsherpa-onnx-c-api.a ]]; then
  fetch "https://github.com/k2-fsa/sherpa-onnx/releases/download/${SHERPA_VERSION}/${SHERPA_PKG}.tar.bz2" \
        "$TMP/${SHERPA_PKG}.tar.bz2" "$SHERPA_SHA"
  tar -xjf "$TMP/${SHERPA_PKG}.tar.bz2" -C "$TMP"
  mkdir -p App/Vendor/sherpa-onnx
  rm -rf App/Vendor/sherpa-onnx/lib
  mv "$TMP/${SHERPA_PKG}/lib" App/Vendor/sherpa-onnx/lib
fi

# Models
mkdir -p App/Vendor/models/voxlock
fetch "$REUSE_URL" App/Vendor/models/reuse.safetensors "$REUSE_SHA"
rm -f App/Vendor/models/dpdfnet2_48khz_hr.onnx
if [[ ! -f App/Vendor/models/voxlock/chunk_int8.onnx ]]; then
  fetch "$MODELS_URL/sherpa-onnx-voxlock-int8.tar.bz2" "$TMP/sherpa-onnx-voxlock-int8.tar.bz2" "$VOXLOCK_SHA"
  tar -xjf "$TMP/sherpa-onnx-voxlock-int8.tar.bz2" -C "$TMP"
  cp "$TMP/sherpa-onnx-voxlock-int8/enroll.onnx" "$TMP/sherpa-onnx-voxlock-int8/chunk_int8.onnx" App/Vendor/models/voxlock/
fi

echo "Dependencies ready."
