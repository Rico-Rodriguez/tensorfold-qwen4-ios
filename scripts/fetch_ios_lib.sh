#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TAG="${1:-v0.2.0}"
REPO="${TF_IOS_REPO:-BobClawblaw/tensorfold-qwen4-ios}"
OUT_DIR="$ROOT_DIR/build/ios-lib"
mkdir -p "$OUT_DIR"

URL="https://github.com/${REPO}/releases/download/${TAG}/libtensorfold_qwen4_ios.a"
echo "[fetch_ios_lib] Downloading ${URL}..."
curl -fL "$URL" -o "$OUT_DIR/libtensorfold_qwen4_ios.a"
ls -lh "$OUT_DIR/libtensorfold_qwen4_ios.a"
lipo -info "$OUT_DIR/libtensorfold_qwen4_ios.a"
