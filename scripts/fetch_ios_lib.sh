#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-v0.2.0}"
REPO="${TF_IOS_REPO:-BobClawblaw/tensorfold-qwen4-ios}"
OUT_DIR="$ROOT_DIR/build/ios-lib"
OUT_LIB="$OUT_DIR/libtensorfold_qwen4_ios.a"
mkdir -p "$OUT_DIR"

URL="https://github.com/${REPO}/releases/download/${TAG}/libtensorfold_qwen4_ios.a"
echo "[fetch_ios_lib] Downloading ${URL}..."
curl -fL --progress-bar "$URL" -o "${OUT_LIB}.part"
mv -f "${OUT_LIB}.part" "$OUT_LIB"

if [[ ! -s "$OUT_LIB" ]]; then
  echo "[fetch_ios_lib] Error: downloaded library is empty." >&2
  exit 1
fi

ls -lh "$OUT_LIB"
lipo -info "$OUT_LIB"
shasum -a 256 "$OUT_LIB"
