# TensorFold Qwen4-35B-A3B for iPhone & iPad (Metal 4 NAX)

Run **Qwen4-35B-A3B-Abliterated-v1** (a 35-billion-parameter multimodal Mixture-of-Experts LLM with native vision, tool calling, and voice) **100% locally and offline** on **M5 iPad Pro** and **iPhone 17 Pro Max** with a **free Apple ID** (zero paid entitlements, zero LAN server, zero Zig install required).

- **M5 iPad Pro (16 GB, Personal Team 4.99 GiB RAM limit):** **`76.0 tok/s` photo prefill**, **`72.1 tok/s` text prefill**, **`21.3 tok/s` decode**
- **iPhone 17 Pro Max (12 GB, Personal Team 3.29 GiB RAM limit):** **`52.2 tok/s` photo prefill**, **`44.6 tok/s` text prefill**, **`13.3 tok/s` decode**
- **Prebuilt Weights (`31.66 GiB`, 57 files, 1-tap in-app download):** [BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS)
- **Prebuilt iOS Engine (`libtensorfold_qwen4_ios.a`, `6.7 MB`):** [GitHub Release `v0.2.0`](https://github.com/BobClawblaw/tensorfold-qwen4-ios/releases/tag/v0.2.0) (built from [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4) `feat/qwen4-ios-metal4` @ `c1cf22e70c`)

## Live On-Device Screenshots

Captured directly from physical devices running completely standalone with zero server offload:

<table>
  <tr>
    <td width="68%" valign="top">
      <img src="docs/screenshots/ipad-m5-pro-live.png" alt="M5 iPad Pro running Qwen4-35B-A3B locally at 76 tok/s photo prefill and 21.3 tok/s decode" />
      <p align="center"><b>M5 iPad Pro 13-inch (iPadOS 27.2.1, Apple M5 GPU)</b><br/>Text: <code>72.1 tok/s</code> prefill / <code>21.3 tok/s</code> decode &bull; Photo: <code>76.0 tok/s</code> prefill / <code>18.7 tok/s</code> decode (<code>LRU 2475/2475</code> warm)</p>
    </td>
    <td width="32%" valign="top">
      <img src="docs/screenshots/iphone-17-pro-max-live.png" alt="iPhone 17 Pro Max running Qwen4-35B-A3B vision locally at 52.2 tok/s prefill and 12.0 tok/s decode" />
      <p align="center"><b>iPhone 17 Pro Max (iOS 27.2.1, A19 Pro)</b><br/>Photo: <code>52.2 tok/s</code> prefill / <code>12.0 tok/s</code> decode (<code>2.61 GiB</code> Metal RAM, <code>3.29 GiB</code> ceiling)</p>
    </td>
  </tr>
</table>

## Live Benchmarks (Real Hardware, Standalone)

All mobile runs below use the same `31.66 GiB` pack (`Q4 g64` backbone + `2.5 bpw` `mul1` EXL3 routed experts + FP8 PLE + BF16 vision), `ctx=2048`, and free Apple Personal Team Jetsam limits:

| Device | Workload | Before (Scalar) | After (Metal 4 NAX `c1cf22e70c`) | Speedup | Live Telemetry |
| --- | --- | --- | --- | --- | --- |
| **M5 iPad Pro 13-inch** (`iPad17,4`, `applegpu_g17g`) | Text (`189` prompt / `260` gen) | `7.4` prefill / `4.9` decode | **`72.1 tok/s` prefill / `21.3 tok/s` decode** | **9.7x / 4.3x** | `83.1%` hit (`2,475` slots), `4.04 GiB` Metal |
| **M5 iPad Pro 13-inch** (`iPad17,4`, `applegpu_g17g`) | Multimodal Photo (`139` prompt / `38` gen) | `7.4` prefill / `4.8` decode | **`76.0 tok/s` prefill / `18.7 tok/s` decode** | **10.3x / 3.9x** | `63.7%` hit (LRU stayed warm!), `4.05 GiB` Metal |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Text (`189` prompt / `115` gen) | - | **`44.6 tok/s` prefill / `13.3 tok/s` decode** | - | `924` slots, `2.59 GiB` Metal |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Text long reply (`27` prompt / `442` gen) | - | **`28.2 tok/s` prefill / `12.7 tok/s` decode** | - | `924/924` warm, `2.60 GiB` Metal (`0.36 GiB` avail) |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Multimodal Photo (`136` prompt / `123` gen) | `4.2` prefill / `2.5` decode | **`52.2 tok/s` prefill / `12.0 tok/s` decode** | **12.4x / 4.8x** | `57.5%` hit (`5,176 ms` IO), `2.61 GiB` Metal |
| **macOS M5 Ultra** (host C-ABI, `2.5 GiB` LRU) | Text (`201` prompt / `48` gen) | `52.8` prefill / `20.9` decode | **`406.3 tok/s` prefill / `55.1 tok/s` decode** | **7.7x / 2.6x** | `2,640` slots (full-resident: **`753.2` / `131.3 tok/s`**) |

## Install on Your Own iPhone or iPad (5 Minutes, Free Apple ID)

### Requirements
- **Apple device with Metal 4 + NAX tensor units:** M5 iPad Pro (`iPad17,4`, 16 GB) or iPhone 17 Pro / 17 Pro Max (`iPhone18,2`, 12 GB), running iOS / iPadOS 26+ (tested on 27.2.1), with **~35 GB free storage** for the model pack.
- **Mac with Xcode 16+** (Xcode 26+ recommended for Metal 4 SDK) and any **free Apple ID** (no paid Apple Developer account required).
- **No Zig installation required:** `./scripts/fetch_ios_lib.sh` pulls the prebuilt `libtensorfold_qwen4_ios.a` static library directly from GitHub Releases.

### Step 1: Clone and Fetch the Prebuilt Engine Library

```bash
git clone https://github.com/BobClawblaw/tensorfold-qwen4-ios.git
cd tensorfold-qwen4-ios
./scripts/fetch_ios_lib.sh
```

### Step 2: Build and Install on Your Device

First enable **Settings -> Privacy & Security -> Developer Mode** on your iPhone or iPad and connect it to your Mac (USB or paired Wi-Fi).

#### Option A: Install with Xcode (Easiest)
1. Open `app/TensorFoldQwen4.xcodeproj` in Xcode.
2. Click the **TensorFoldQwen4** project -> **TensorFoldQwen4** target -> **Signing & Capabilities**.
3. Under **Team**, select your Apple ID (Personal Team works out of the box).
4. **Important:** Change **Bundle Identifier** from `org.bobclawblaw.tensorfold-qwen4` to something unique to you (for example `com.yourname.tensorfold-qwen4`), because Apple requires Bundle IDs to be globally unique per Apple Team.
5. Select your physical iPhone or iPad in Xcode's device selector at the top and press **Run (`Cmd+R`)**.
6. On first install with a free Apple ID, open **Settings -> General -> VPN & Device Management** on your iPhone/iPad and tap **Trust** for your Apple ID certificate.

#### Option B: One-Line Terminal Deploy
Find your device UDID with `xcrun devicectl list devices` and pass your Apple Team ID plus a unique Bundle ID:

```bash
./scripts/deploy_ios.sh <DEVICE_UDID> <YOUR_TEAM_ID> com.yourname.tensorfold-qwen4
```

### Step 3: Download the Model Pack Inside the App

1. Open **TensorFold Qwen4** on your iPhone or iPad.
2. Check the **Probe** tab to verify your GPU shows `Metal 4 = YES`, `NAX = YES`, and `8/8` shaders compiled.
3. Switch to the **Models** tab and tap **Download from Hugging Face** (pre-filled with `BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS`, `31.66 GiB`, resumable streaming HTTPS with stall recovery).
4. Once downloaded, tap **Load** and switch to **Chat**.

> **Optional faster transfer from your Mac:** If you already downloaded the Hugging Face repo on your Mac, push it directly over USB with:
> ```bash
> python3 scripts/push_pack_devicectl.py /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS \
>   --device <DEVICE_UDID> --bundle-id com.yourname.tensorfold-qwen4
> ```

> **Paid Apple Developer Program bonus:** Personal Teams run cleanly under default Jetsam limits (`3.29 GiB` on iPhone 17 Pro Max, `4.99 GiB` on M5 iPad Pro). If you have a paid developer account, adding the `com.apple.developer.kernel.increased-memory-limit` entitlement automatically expands the GPU LRU expert cache for even higher hit rates and faster decode.

## Features

- **Native Metal 4 NAX Multimodal Vision + Optional On-Device OCR:** Attach photos from Camera or Photo Library with zero-copy `FileRepresentation` import, per-photo `64t / 128t / 192t / 256t` vision token presets, optional Apple Neural Engine OCR (`VNRecognizeTextRequest`), and block-by-block streamed Metal ViT + 3D M-RoPE (`~61 MiB` staging buffer instead of `852 MiB`). On M5 iPad Pro (`>= 480 MiB` free headroom), the GPU expert cache stays warm across photo turns.
- **Native On-Device Tool Calling:** Parses Qwen4's `<tool_call>` XML format and continues inside the live KV cache across up to 4 tool rounds (`run_javascript` via JavaScriptCore, `get_device_info`, clipboard read/write, local notes, iOS Calendar/Reminders via EventKit, Apple Shortcuts, optional `web_fetch`).
- **Offline Speech Input & Optional Voice Synthesis:** On-device `SFSpeechRecognizer` + `AVAudioEngine` microphone dictation (plus optional auto-send) and sentence-buffered `AVSpeechSynthesizer` spoken replies.
- **Full Markdown & Emoji Streaming:** Incremental UTF-8 byte buffering prevents split multi-byte emojis, and `MarkdownMessageView` renders headings, bold/italic, lists, tables, blockquotes, and copyable code blocks natively. Hardware keyboard `Return` sends (`Shift+Return` inserts a newline).

## How a 35B Multimodal Model Fits Inside iPhone & iPad RAM

Running a 35B-parameter MoE (`3B` active per token) with a `19.07 GiB` Per-Layer Embedding (PLE) table inside `3.29 GiB` (iPhone) and `4.99 GiB` (iPad) Jetsam ceilings uses five engine innovations in [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4) (`feat/qwen4-ios-metal4`):

1. **Zero-VA `pread()` Checkpoint I/O:** Reads the `19.07 GiB` FP8 E4M3 PLE table and `0.95 GiB` `embed_tokens` directly by file descriptor and byte offset (~2-6 KB per token) without `mmap()`ing 20+ GiB of virtual address space.
2. **Metal 4 NAX `uint4b_format` Q4 g64 Backbone:** Quantizes the `4.32 GiB` BF16 text backbone (`GDN`, `HC`, `QSA`, shared expert, `lm_head`) to `1.25 GiB` MLX Q4 g64, running 2-col/simdgroup coalesced decode GEMV (`r1` / `wide`) and hardware Metal 4 `uint4b_format` tensor-core prefill GEMM (`nax32` / `nax64`, zero dequantization).
3. **Metal 4 NAX `2.5 bpw` `mul1` EXL3 Routed Experts:** Coalesced 20-word tile loads + branchless 32-bit funnel shifts decode `2.5 bpw` (`halves == 5`) trellis tiles directly into Metal 4 NAX cooperative tensors across `m1`, `m8`, `m16`, `p32`, `p64`, and fused prefill `gate+up` kernels.
4. **Budget-Aware `mmap`-Backed GPU LRU Expert Cache + 6-Worker GCD Streaming:** Automatically sizes a fixed shared Metal buffer pool from `os_proc_available_memory()` (~924 slots on iPhone 17 Pro Max, ~2,475 slots on M5 iPad Pro) and streams cold misses in parallel across 6 GCD workers. Under tight ceilings, suspending the cache `munmap()`s its backing pages immediately to return 100% of physical RAM to Jetsam.
5. **Block-Streamed Metal ViT:** Streams one vision transformer block at a time (`~30.5 MiB`) through a single `~61 MiB` staging buffer instead of loading the entire `852 MiB` vision tower into GPU RAM.

### Memory & Storage Breakdown

| Component | Format | On-Disk Size | GPU RAM (iOS / iPadOS) | Access Path |
| --- | --- | ---: | ---: | --- |
| Text backbone (`485` Q4 matrices + norms/routers) | MLX Q4 g64 + BF16 | `1.25 GiB` | `1.25 GiB` | Resident Metal buffers (`uint4b_format` NAX) |
| `embed_tokens` | BF16 | `0.95 GiB` | `0 GiB` | Zero-VA `pread()` (~4 KB/tok) |
| Per-Layer Embedding (PLE) table (`5` shards) | FP8 E4M3 | `19.07 GiB` | `0 GiB` | Zero-VA `pread()` (~2 KB/tok) |
| Routed experts (`40L x 256E`) | EXL3 `2.5 bpw` `mul1` | `9.53 GiB` | Auto LRU (`0.9-2.3+ GiB`) | `mmap`-backed GPU LRU + 6-worker NVMe `pread()` |
| Vision tower (`333` tensors) | BF16 | `0.83 GiB` | `0 GiB` idle (`~0.12 GiB` peak) | Block-streamed Metal ViT + 3D M-RoPE |
| KV cache + GDN states + scratch (`ctx=2048`) | BF16 / FP32 | - | `~0.40-0.55 GiB` | Resident Metal buffers (`13 MiB` iOS GDN scratch) |
| **Total Mobile Pack** | - | **`31.66 GiB`** | **`~2.6-4.0 GiB` (auto-sized)** | Runs inside free Apple Personal Team limits |

## Building the Zig Engine or Custom Packs from Source (Optional)

You only need Zig 0.17+ if you want to modify the Metal shaders or Zig engine code:

```bash
git clone -b feat/qwen4-ios-metal4 https://github.com/BobClawblaw/TensorFold.git ../TensorFold-ios-engine
./scripts/build_ios_lib.sh
```

To build your own mobile pack from a `4.0 bpw` EXL3 checkpoint:

```bash
python3 scripts/build_ios_pack.py \
  --source-dir /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-4bpw-metal \
  --hess-dir /path/to/qwen4_hessians \
  --out-dir /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS \
  --backbone-bits 4 \
  --expert-bits 2.5 \
  --include-vision \
  --workers 4
```

## Repository Layout

- `app/` - Universal SwiftUI iPhone & iPad app (`TensorFoldQwen4.xcodeproj` with shared scheme)
- `docs/screenshots/` - Live on-device screenshots from M5 iPad Pro and iPhone 17 Pro Max
- `include/tensorfold_qwen4_ios.h` - C ABI bridge between Swift and the Zig Metal 4 engine
- `scripts/fetch_ios_lib.sh` - Fetch prebuilt `libtensorfold_qwen4_ios.a` from GitHub Releases (no Zig needed)
- `scripts/deploy_ios.sh` - Build, sign, and install `TensorFoldQwen4.app` on a physical iPhone or iPad
- `scripts/build_ios_lib.sh` - Cross-compile `libtensorfold_qwen4_ios.a` from source (`aarch64-ios`, `ReleaseFast`)
- `scripts/push_pack_devicectl.py` - Copy a local model pack directly to an iPhone or iPad via `devicectl`
- `scripts/build_ios_pack.py` - Quantize and package Qwen4-35B-A3B mobile packs (EXL3 2.0-2.5 bpw + Q4/Q8 + vision)
- `scripts/serve_pack_lan.py` - Optional local HTTP server for Wi-Fi model transfers
- `scripts/test_macos_c_api.c` - Host macOS C-ABI harness for verifying `pread()`, LRU cache, and Metal 4 parity
