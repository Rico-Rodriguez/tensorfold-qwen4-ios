#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
DEVICE_ID="${1:-${IOS_DEVICE_ID:-}}"
TEAM_ID="${2:-${APPLE_TEAM_ID:-}}"
BUNDLE_ID="${3:-${IOS_BUNDLE_ID:-}}"

if [[ -z "$DEVICE_ID" ]]; then
  echo "Usage: $0 <device-udid> <apple-team-id> [unique-bundle-id]"
  echo ""
  echo "Example (for your own Apple ID):"
  echo "  $0 00000000-XXXXXXXXXXXX YOURTEAMID com.yourname.tensorfold-qwen4"
  echo ""
  echo "Connected devices:"
  xcrun devicectl list devices
  exit 2
fi

if [[ ! -f "$ROOT_DIR/build/ios-lib/libtensorfold_qwen4_ios.a" ]]; then
  if [[ -d "${TF_ENGINE_DIR:-$(cd "$ROOT_DIR/.." && pwd)/TensorFold-ios-engine}" ]]; then
    echo "[deploy_ios] libtensorfold_qwen4_ios.a missing; running scripts/build_ios_lib.sh..."
    "$ROOT_DIR/scripts/build_ios_lib.sh"
  else
    echo "[deploy_ios] libtensorfold_qwen4_ios.a missing; downloading prebuilt release via scripts/fetch_ios_lib.sh..."
    "$ROOT_DIR/scripts/fetch_ios_lib.sh"
  fi
fi

XCODE_ARGS=(
  -project "$ROOT_DIR/app/TensorFoldQwen4.xcodeproj"
  -scheme TensorFoldQwen4
  -configuration Release
  -destination "generic/platform=iOS"
  -derivedDataPath "$ROOT_DIR/build/DerivedData"
  -allowProvisioningUpdates
)
if [[ -n "$TEAM_ID" ]]; then
  XCODE_ARGS+=("DEVELOPMENT_TEAM=$TEAM_ID")
fi
if [[ -n "$BUNDLE_ID" ]]; then
  XCODE_ARGS+=("PRODUCT_BUNDLE_IDENTIFIER=$BUNDLE_ID")
fi
if [[ "${FREE_SIGNING:-0}" == "1" ]]; then
  XCODE_ARGS+=("CODE_SIGN_ENTITLEMENTS=")
fi

if ! xcodebuild "${XCODE_ARGS[@]}" build; then
  echo ""
  echo "[deploy_ios] Build or code signing failed."
  if [[ -z "$BUNDLE_ID" ]]; then
    echo "[deploy_ios] Tip: Apple Bundle IDs must be globally unique per Apple Team."
    echo "[deploy_ios] Try passing your own unique Bundle ID as the 3rd argument:"
    echo "  $0 $DEVICE_ID ${TEAM_ID:-YOURTEAMID} com.yourname.tensorfold-qwen4"
  fi
  exit 1
fi

xcrun devicectl device install app \
  --device "$DEVICE_ID" \
  "$ROOT_DIR/build/DerivedData/Build/Products/Release-iphoneos/TensorFoldQwen4.app"
