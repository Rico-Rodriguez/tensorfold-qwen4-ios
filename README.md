# TensorFold Qwen4-35B-A3B for iPhone & iPad (Metal 4 NAX)

Run **Qwen4-35B-A3B-Abliterated-v1** (a 35-billion-parameter multimodal Mixture-of-Experts LLM with native vision, tool calling, and voice) **100% locally and offline** on **M5 iPad Pro** and **iPhone 17 Pro Max** with a **free Apple ID** (zero paid entitlements, zero LAN server, zero Zig install required).

- **M5 iPad Pro (16 GB, Personal Team 4.99 GiB RAM limit):** **`76.0 tok/s` photo prefill**, **`72.1 tok/s` text prefill**, **`21.3 tok/s` decode**
- **iPhone 17 Pro Max (12 GB, Personal Team 3.29 GiB RAM limit):** **`52.2 tok/s` photo prefill**, **`44.6 tok/s` text prefill**, **`13.3 tok/s` decode**
- **Prebuilt Weights (`31.66 GiB`, 57 files, 1-tap in-app download):** [BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS)
- **Prebuilt iOS Engine (`libtensorfold_qwen4_ios.a`, `2.2 MB`):** [GitHub Release `v0.3.0`](https://github.com/BobClawblaw/tensorfold-qwen4-ios/releases/tag/v0.3.0) (built from [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4) `feat/qwen4-ios-metal4` @ `8957066113`)
- **Live `recipe-harness` Qualification Report:** [Run `20261209-144801-quick` Dossier](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/20261209-144801-quick/) | [10-Question Logic Traces](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/) | [32K Prefill Dossier](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/20261209-145126-prefill-32k/)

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
| **macOS M5 Ultra** (host C-ABI, `2.5 GiB` LRU, `v0.3.0` @ `8957066113`) | Text (`201` prompt / `48` gen) | `52.8` prefill / `20.9` decode | **`695.0 tok/s` prefill / `95.7 tok/s` decode** (`69.9` novel / `105.8` code / `177.0` JSON) | **13.2x / 4.6x** | `2,640` slots + overlapped NVMe IO + lossless N-gram spec (resident: **`1,620.4` / `145.1-347.1 tok/s`**) |

## Verified `recipe-harness` Qualification (`TensorFold 8957066113` on Apple M5 Ultra)

The exact same `31.66 GiB` mobile pack (`MLX Q4 g64` backbone + `EXL3 2.5 bpw mul1` routed experts + `FP8` PLE + `BF16` vision) is qualified through [`recipe-harness`](https://bobclawblaw.github.io/recipe-harness/) against `tensorfold-native` (`64K` BF16 KV, `1` stream, vision + grammar + tools enabled):

- **Full Interactive Telemetry:** [Quick Gate Dossier (`20261209-144801-quick`)](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/20261209-144801-quick/) | [10-Question Logic Traces](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/) | [32K Prefill Dossier (`20261209-145126-prefill-32k`)](https://bobclawblaw.github.io/recipe-harness/target/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/20261209-145126-prefill-32k/)

### Gate Summary

| Check | Result | Throughput / Notes |
| --- | --- | --- |
| **10-Question Logic (Thinking Off)** | **9/10 (90.0%)** | `119.7 tok/s` avg (`5,514` tok, `46.1s`, `0` truncated) |
| **10-Question Logic (Thinking On)** | **9/10 (90.0%)** | `125.2 tok/s` avg (`6,487` tok, `8,975` reasoning chars, `0` `<think>` leaks) |
| **Built-in Vision Check** | **6/6 (100.0%)** | `91.0 tok/s` (`436` tok, `4.8s`: color/shape, OCR `CODE-4829`, counting `5`, spatial, multi-image math `164`, chart) |
| **Structured Outputs (XGrammar)** | **18/18 (100%)** | All 18 schemas/regexes obey; bad regex returns `400` |
| **Tool Calling** | **5/5 (100%)** | All 5 tool-calling cases pass |
| **Seeded Sampling Determinism** | **9/9 (100%)** | All 9 seeded repeats match bit-for-bit (`0` errors) |
| **Vision URL Safety** | **PASS** | `public 200`, `loopback 400`, `http 400` |
| **Prompt Cache / Multi-Turn** | **PASS** | `resumed == again: True` (`5,573/5,650` cached, TTFT `0.132s` vs `0.331s` cold) |
| **Ruler (Fresh / After, 1 user)** | **142.5-143.4 tok/s** | Prose `142.9/143.3`, Code `143.4/143.3`, Structured `142.5/143.3`, List `143.0/143.1` (`0.12-0.14s` TTFT) |
| **Long-Context Cold Prefill (`prefill-32k`)** | **Up to `4,409.5 tok/s`** | `2.2K`: `3,901.1 tok/s` (`0.57s`), `8.8K`: `4,226.9 tok/s` (`2.07s`), `17.5K`: `4,344.6 tok/s` (`4.03s`), `32.8K`: **`4,409.5 tok/s`** (`7.43s`) |

### 10-Question Logic Gate (Thinking Off vs Thinking On)

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 129.4 tok/s, 3.66s, 473 tok) | **PASS** (`3`, 121.4 tok/s, 4.93s, 598 tok, 1,094c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 111.5 tok/s, 3.48s, 388 tok) | **PASS** (`C`, 122.3 tok/s, 4.15s, 508 tok, 841c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 119.0 tok/s, 5.33s, 634 tok) | **PASS** (`Bob`, 126.8 tok/s, 5.98s, 758 tok, 1,327c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 117.3 tok/s, 4.14s, 486 tok) | **PASS** (`Delta`, 122.9 tok/s, 4.46s, 548 tok, 579c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 118.1 tok/s, 4.52s, 534 tok) | **PASS** (`25`, 124.8 tok/s, 3.04s, 379 tok, 106c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 118.4 tok/s, 4.21s, 498 tok) | **FAIL** (`28`, 126.1 tok/s, 4.20s, 529 tok, 509c think) | **-thinking regressed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 118.1 tok/s, 3.94s, 465 tok) | **PASS** (`68`, 128.5 tok/s, 6.67s, 857 tok, 634c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`27`, 123.4 tok/s, 7.33s, 905 tok) | **PASS** (`21`, 126.8 tok/s, 10.45s, 1,326 tok, 3,176c think) | **+thinking fixed** | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 122.3 tok/s, 6.55s, 801 tok) | **PASS** (`58`, 126.5 tok/s, 5.79s, 733 tok, 579c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 112.9 tok/s, 2.92s, 330 tok) | **PASS** (`100`, 117.5 tok/s, 2.14s, 251 tok, 130c think) | both pass | [Before/After](https://bobclawblaw.github.io/recipe-harness/logic/qwen4-35b-abliterated-v1-exl3-2p5bpw-ios-m5/dedup-invariant/) |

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

Running a 35B-parameter MoE (`3B` active per token) with a `19.07 GiB` Per-Layer Embedding (PLE) table inside `3.29 GiB` (iPhone) and `4.99 GiB` (iPad) Jetsam ceilings uses six engine innovations in [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4) (`feat/qwen4-ios-metal4` @ `8957066113`):

1. **Zero-VA `pread()` Checkpoint I/O:** Reads the `19.07 GiB` FP8 E4M3 PLE table and `0.95 GiB` `embed_tokens` directly by file descriptor and byte offset (~2-6 KB per token) without `mmap()`ing 20+ GiB of virtual address space.
2. **Fused Metal 4 NAX16 + Wide Q4 g64 Backbone:** Quantizes the `4.32 GiB` BF16 text backbone (`GDN`, `HC`, `QSA`, shared expert, `lm_head`) to `1.25 GiB` MLX Q4 g64. Fuses Hyper-Connections (`hcFusedPreNormed` + `hc_up_mix_r1`), fused shared `gate+up+SwiGLU`, mixed-format (MLX4 + BF16) `projectPacked` / `projectPair` (eliminating thousands of per-row blit copies across all 30 GDN and 10 QSA layers), 4-col/simdgroup `r1` decode GEMV, wide K-split for small-N projections (`hc.down`, `router`, `shared_expert`), and low-register Metal 4 `uint4b_format` `nax16` hardware tensor-core GEMM for large-N prefill and speculative verification.
3. **Vectorized `2.5 bpw` Decode GEMV + Metal 4 NAX `2.5 bpw` Multi-Row EXL3 Experts:** Uses a low-register FP32 `float2` vectorized `2.5 bpw` `mul1` decode GEMV for `rows=1` (1.31x faster GU and 1.26x faster DOWN vs NAX `m1` at 99.7% FP16 parity) and Metal 4 NAX cooperative-tensor `2.5 bpw` kernels (`m8`, `m16`, `p32`, `p64`, fused prefill `gate+up`) for multi-row speculative verification and prefill.
4. **Overlapped GPU/CPU Streaming LRU Cache + 3-Way Parallel Decode NVMe I/O:** Automatically sizes an `mmap`-backed shared Metal LRU pool from `os_proc_available_memory()`, splits every missed expert into 3 independent `gate`/`up`/`down` parallel GCD `pread()` tasks (up to 10 workers with sequential-write 160-byte repack), and overlaps CPU NVMe reads with GPU `shared_expert` execution via Metal 4 `waitOnly()` on the router command buffer. Under tight ceilings, suspending the cache `munmap()`s backing pages immediately to return 100% of physical RAM to Jetsam.
5. **Zero-Weight Lossless N-Gram Prompt-Lookup Speculative Decoding:** Scans recent prompt and conversation token history for 3-to-5-gram matches, verifies up to 3 rows (tight iOS) or 5 rows (iPad / macOS) in a single forward pass using `nax16` + bucketed `m8` NAX, and commits accepted frames with TensorFold's zero-copy `State.keep()` slot swap (100% lossless for both greedy and seeded sampling, zero extra weights, zero overhead when no N-gram matches).
6. **Block-Streamed Metal ViT:** Streams one vision transformer block at a time (`~30.5 MiB`) through a single `~61 MiB` staging buffer instead of loading the entire `852 MiB` vision tower into GPU RAM.

### Memory & Storage Breakdown

| Component | Format | On-Disk Size | GPU RAM (iOS / iPadOS) | Access Path |
| --- | --- | ---: | ---: | --- |
| Text backbone (`485` Q4 matrices + norms/routers) | MLX Q4 g64 + BF16 | `1.25 GiB` | `1.25 GiB` | Resident Metal buffers (`uint4b_format` NAX) |
| `embed_tokens` | BF16 | `0.95 GiB` | `0 GiB` | Zero-VA `pread()` (~4 KB/tok) |
| Per-Layer Embedding (PLE) table (`5` shards) | FP8 E4M3 | `19.07 GiB` | `0 GiB` | Zero-VA `pread()` (~2 KB/tok) |
| Routed experts (`40L x 256E`) | EXL3 `2.5 bpw` `mul1` | `9.53 GiB` | Auto LRU (`0.9-2.3+ GiB`) | `mmap`-backed GPU LRU + overlapped 3-way/10-worker NVMe `pread()` |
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
