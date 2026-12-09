#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TF_ENGINE_DIR="${TF_ENGINE_DIR:-$(cd "$ROOT_DIR/.." && pwd)/TensorFold-ios-engine}"
ZIG_BIN="${ZIG_BIN:-$HOME/.local/zig/zig}"
OPT="${OPT:-ReleaseFast}"

if [[ ! -d "$TF_ENGINE_DIR" ]]; then
  echo "[build_ios_lib] Engine checkout not found at: $TF_ENGINE_DIR" >&2
  echo "[build_ios_lib] Clone it first:" >&2
  echo "  git clone -b feat/qwen4-ios-metal4 https://github.com/BobClawblaw/TensorFold.git \"$TF_ENGINE_DIR\"" >&2
  echo "[build_ios_lib] Or skip building from source and fetch the prebuilt static library:" >&2
  echo "  ./scripts/fetch_ios_lib.sh" >&2
  exit 1
fi

if [[ ! -x "$ZIG_BIN" ]]; then
  ZIG_BIN="$(command -v zig || true)"
fi
if [[ -z "$ZIG_BIN" || ! -x "$ZIG_BIN" ]]; then
  echo "[build_ios_lib] Zig 0.17+ not found. Install Zig or run ./scripts/fetch_ios_lib.sh instead." >&2
  exit 1
fi

IOS_SDK="$(xcrun --sdk iphoneos --show-sdk-path)"
echo "[build_ios_lib] TensorFold engine: $TF_ENGINE_DIR"
echo "[build_ios_lib] Zig: $ZIG_BIN ($("$ZIG_BIN" version))"
echo "[build_ios_lib] iOS SDK: $IOS_SDK"

(
  cd "$TF_ENGINE_DIR"
  "$ZIG_BIN" build qwen4-ios -Doptimize="$OPT" -Dios-sdk="$IOS_SDK"
)

mkdir -p "$ROOT_DIR/build/ios-lib"
cp "$TF_ENGINE_DIR/zig-out/lib/libtensorfold_qwen4_ios.a" "$ROOT_DIR/build/ios-lib/libtensorfold_qwen4_ios.a"
strip -S "$ROOT_DIR/build/ios-lib/libtensorfold_qwen4_ios.a"
ls -lh "$ROOT_DIR/build/ios-lib/libtensorfold_qwen4_ios.a"
lipo -info "$ROOT_DIR/build/ios-lib/libtensorfold_qwen4_ios.a"
