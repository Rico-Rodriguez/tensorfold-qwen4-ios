# TensorFold Qwen4-35B-A3B for iOS & iPadOS (Metal 4 NAX)

Universal native SwiftUI app and Zig Metal 4 NAX inference static library (`libtensorfold_qwen4_ios.a`) for running **Qwen4-35B-A3B-Abliterated-v1** (text, native Metal vision, on-device tool calling, offline mic dictation, and optional voice synthesis) locally on **M5 iPad Pro** (`iPad17,4`, 16 GB) and **iPhone 17 Pro Max** (`iPhone18,2`, 12 GB) using [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4) (`feat/qwen4-ios-metal4`, pinned commit `c1cf22e70c`).

- **Prebuilt Mobile Weights (`31.66 GiB`, 57 files, includes Metal Vision):** [BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS](https://huggingface.co/BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS) (1-tap streaming HTTP Range-resumable download directly inside the iOS app -> **Models** tab)
- **Prebuilt `libtensorfold_qwen4_ios.a` (`6.7 MB`):** Attached to [GitHub Releases (`v0.2.0`)](https://github.com/BobClawblaw/tensorfold-qwen4-ios/releases/tag/v0.2.0) (fetch with `./scripts/fetch_ios_lib.sh` so you do not need to install Zig to open Xcode and run)

## Architecture

Running a 35B-parameter MoE (`3B` active) with a 19 GiB Per-Layer Embedding (PLE) table inside iOS / iPadOS Jetsam memory and virtual-address limits requires four engine adaptations built into TensorFold's `feat/qwen4-ios-metal4` branch:

1. **Zero-VA `pread()` Checkpoint I/O:** Reads the 19.07 GiB FP8 E4M3 PLE n-gram table and 0.95 GiB `embed_tokens` directly by file descriptor + offset (~2-6 KB per token) without `mmap()`ing 20+ GiB of virtual address space.
2. **Mixed-Precision Text Backbone (MLX Q4 / Q8 g64) + Metal 4 NAX Kernels:** Trims vision and MTP heads and quantizes the 4.32 GiB BF16 text backbone (`GDN`, `HC`, `QSA`, shared expert, `lm_head`) to `1.25 GiB` (Q4 g64) or `~2.20 GiB` (Q8 g64), keeping `embed_tokens`, `mlp.gate`, and `mlp.shared_expert_gate` in BF16. Runs vectorized 2-col/simdgroup Q4 GEMV (`r1` / `wide`), native Metal 4 NAX `uint4b_format` Q4 prefill GEMM (`nax32` / `nax64`, zero dequant), and coalesced 32-bit Metal 4 NAX `2.5 bpw` `mul1` EXL3 MoE kernels (`m1` / `m8` / `m16` / `p32` / `p64` + fused prefill gate/up).
3. **Budget-Aware GPU LRU Expert Cache:** Automatically sizes a fixed Metal shared-buffer pool from `os_proc_available_memory()` and `recommendedMaxWorkingSetSize` after subtracting exact backbone, KV cache, and scratch footprints. Hot EXL3 experts stay resident in GPU memory while cold misses stream per-layer from NVMe via `pread()`. Runs under default Apple Personal Team Jetsam limits and scales automatically up to 100% resident if signed with `increased-memory-limit`.
4. **Native `aarch64-ios` Static Library + Universal SwiftUI App:** Compiles TensorFold's Zig Metal 4 engine and native tokenizer into `libtensorfold_qwen4_ios.a`, linked into a Universal iPhone + iPad SwiftUI app (`TARGETED_DEVICE_FAMILY = "1,2"`) with live Metal 4 / Jetsam / NVMe diagnostics, LAN pack download, and streaming chat telemetry.

## Memory & Storage Footprint

| Component | On-Disk Size | GPU RAM (iOS / iPadOS) | Access Path |
| --- | ---: | ---: | --- |
| Text backbone (MLX Q4 g64, no vision/MTP) | 1.25 GiB | 1.25 GiB | Resident Metal buffers |
| `embed_tokens` (BF16) | 0.95 GiB | 0 GiB | Unmapped `pread()` (~4 KB/tok) |
| FP8 E4M3 PLE table (5 shards) | 19.07 GiB | 0 GiB | Unmapped `pread()` (~2 KB/tok) |
| Routed experts (EXL3 2.5 bpw `mul1`, 40L x 256E) | 9.53 GiB | Auto LRU (0.6-2.3+ GiB) | `mmap`-backed GPU LRU cache + NVMe `pread()` |
| Vision tower (`vision-bf16.safetensors`, 333 tensors) | 0.83 GiB | 0 GiB idle (~0.12 GiB streamed) | Block-by-block streamed Metal ViT + 3D M-RoPE (`~61 MiB` staging + `munmap` cleanup) |
| KV cache + GDN states + scratch (`ctx=2048`) | - | ~0.40-0.55 GiB | Resident Metal buffers (`13 MiB` iOS GDN chunk scratch) |
| **Total Mobile Pack** | **31.66 GiB** | **~2.3-4.0 GiB (auto-sized)** | Fits 12 GB iPhone & 16 GB iPad with ~800 MiB headroom |

## Target Devices

- **M5 iPad Pro 13-inch (`iPad17,4`, 16 GB unified RAM):** `applegpu_g17g` (`Apple M5 GPU`, gen 17, Metal 4 + NAX tensor units). Verified `8/8` Qwen4 Metal 4 NAX shaders; `4.99 GiB` Personal Team ceiling auto-sizes the GPU LRU cache to ~2.2-2.4 GiB (~2,300+ cached experts) plus streamed native Metal vision.
- **iPhone 17 Pro Max (`iPhone18,2`, 12 GB unified RAM):** `applegpu_g18p` (`Apple A19 Pro GPU`, gen 18, Metal 4 + NAX tensor units). Verified `8/8` Qwen4 Metal 4 NAX shaders compiling in `1.59 s` on-device; runs inside the `3.29 GiB` default Personal Team ceiling with `ctx=2048`, `max_batch_rows=128`, `13 MiB` GDN chunk scratch, block-streamed Metal vision (~120 MiB peak), 6-worker parallel NVMe `pread()` expert streaming, and an auto-sized `mmap`-backed GPU LRU expert cache (~600+ experts).

## Repository Layout

- `app/` - Universal SwiftUI iOS / iPadOS app (`TensorFoldQwen4.xcodeproj`)
- `include/tensorfold_qwen4_ios.h` - C ABI bridge between Swift and Zig Metal 4 engine
- `scripts/fetch_ios_lib.sh` - Download prebuilt `libtensorfold_qwen4_ios.a` from GitHub Releases (no Zig required)
- `scripts/build_ios_lib.sh` - Cross-compile `libtensorfold_qwen4_ios.a` from source (`aarch64-ios`, `ReleaseFast`)
- `scripts/deploy_ios.sh` - Build, sign, and install `TensorFoldQwen4.app` onto a physical iPad or iPhone
- `scripts/push_pack_devicectl.py` - Copy a local model pack directly into an iPhone or iPad via `devicectl`
- `scripts/build_ios_pack.py` - Build compact Qwen4-35B-A3B mobile pack (EXL3 2.0-2.5 bpw + Q4/Q8 backbone + FP8 PLE + optional vision)
- `scripts/serve_pack_lan.py` - Optional local HTTP pack server for Wi-Fi download into the iOS/iPadOS app
- `scripts/test_macos_c_api.c` - Host macOS harness verifying the exact same C ABI, `pread()` path, and GPU LRU cache

## Quick Start (Zero Zig Required)

### 1. Fetch Prebuilt `libtensorfold_qwen4_ios.a` (or Build from Source)

```bash
./scripts/fetch_ios_lib.sh
```

Or compile `libtensorfold_qwen4_ios.a` yourself with Zig 0.17+ and Xcode from [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4):

```bash
TF_ENGINE_DIR=/path/to/TensorFold ./scripts/build_ios_lib.sh
```

### 2. Deploy to iPhone or iPad

Enable **Settings -> Privacy & Security -> Developer Mode** on your iPhone or iPad, connect via USB or paired Wi-Fi, then run:

```bash
./scripts/deploy_ios.sh <DEVICE_UDID> <APPLE_TEAM_ID>
```

Or open `app/TensorFoldQwen4.xcodeproj` in Xcode, pick your Team under **Signing & Capabilities**, select your iPhone or iPad, and press Run.

- **Personal Team (Free Apple ID):** Works out of the box with zero special entitlements (`pread()` + auto-sized GPU LRU cache stays inside default Jetsam limits: `3.29 GiB` on iPhone 17 Pro Max, `4.99 GiB` on M5 iPad Pro).
- **Paid Apple Developer Program:** Optionally add `com.apple.developer.kernel.increased-memory-limit` to unlock a larger GPU LRU expert cache.

### 3. Download the Model Pack Directly on Your Device

Open **TensorFold Qwen4** -> **Models** tab -> tap **Download from Hugging Face** (pre-filled with `BobClawblaw/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS`, `31.66 GiB`, resumable HTTPS), then tap **Load**.

Alternatively, build your own pack from a 4.0 bpw EXL3 checkpoint and push it directly from a Mac:

```bash
python3 scripts/build_ios_pack.py \
  --source-dir /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-4bpw-metal \
  --hess-dir /path/to/qwen4_hessians \
  --out-dir /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS \
  --backbone-bits 4 \
  --expert-bits 2.5 \
  --include-vision \
  --workers 4

python3 scripts/push_pack_devicectl.py \
  /path/to/Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS \
  --device <DEVICE_UDID>
```

## Host C-ABI Verification (macOS M5 Ultra)

Verified against `libtensorfold_qwen4_macos.a` (`c1cf22e70c`, `pread_mode=1`, `context_len=2048`, `max_batch_rows=128`, Q4 g64 backbone + EXL3 2.5 bpw `mul1` `31.66 GiB` pack):

- **2.5 GiB LRU Cache (`2,640` slots, matching M5 iPad Pro budget):**
  - Short prompt (`34` tok, warm): **`203.6 tok/s` prefill** (up from `54.1 tok/s`, **3.76x faster**), **`57.7 tok/s` decode** (up from `21.2 tok/s`, **2.72x faster**).
  - Medium prompt (`201` tok): **`406.3 tok/s` prefill** (up from `52.8 tok/s`, **7.70x faster**), **`55.1 tok/s` decode** (up from `20.9 tok/s`, **2.64x faster**).
- **Full-Resident GPU Compute (`cache_mb=0`, zero NVMe misses):** **`753.2 tok/s` prefill** (`201` tok) and **`131.3 tok/s` decode** (`7.6 ms/tok`).
- **Numerical Parity:** Direct Metal 4 GPU parity tests against the scalar reference confirmed `99.98%` bit-exact BF16 (`<= 1` BF16 ULP) across `r1`, `fast`, `wide`, `nax32`, and `nax64` Q4 kernels, and `99.7%` bit-exact FP16 (`<= 1` ULP) across all `2.5 bpw` EXL3 NAX modes (`m1`, `m8`, `m16`, `p32`, `p64`).

## On-Device Hardware Probe & Live Benchmarks

All on-device numbers below are measured standalone (zero LAN server, zero paid entitlements) on the `31.66 GiB` `Qwen4-35B-A3B-Abliterated-v1-EXL3-2p5bpw-iOS` pack with `ctx=2048` and TensorFold `c1cf22e70c` (Metal 4 NAX `uint4b_format` Q4 g64 + Metal 4 NAX `2.5 bpw` `mul1` EXL3):

| Device | Workload | Before (`77a76c19a2` scalar) | After (`c1cf22e70c` Metal 4 NAX) | Speedup | Cache / Memory |
| --- | --- | --- | --- | --- | --- |
| **M5 iPad Pro 13-inch** (`iPad17,4`, `applegpu_g17g`) | Text (`189` prompt / `260` gen) | `7.4 tok/s` prefill, `4.9 tok/s` decode | **`72.1 tok/s` prefill, `21.3 tok/s` decode** | **9.7x prefill, 4.3x decode** | `83.1%` hit (`2,475` slots), `4.04 GiB` Metal |
| **M5 iPad Pro 13-inch** (`iPad17,4`, `applegpu_g17g`) | Multimodal Photo (`139` prompt / `38` gen) | `7.4 tok/s` prefill, `4.8 tok/s` decode | **`76.0 tok/s` prefill, `18.7 tok/s` decode** | **10.3x prefill, 3.9x decode** | `63.7%` hit (LRU stayed warm!), `4.05 GiB` Metal |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Text (`189` prompt / `115` gen) | - | **`44.6 tok/s` prefill, `13.3 tok/s` decode** | - | `924` slots, `2.59 GiB` Metal |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Text long reply (`27` prompt / `442` gen) | - | **`28.2 tok/s` prefill, `12.7 tok/s` decode** | - | `924/924` warm, `2.60 GiB` Metal (`0.36 GiB` avail) |
| **iPhone 17 Pro Max** (`iPhone18,2`, `applegpu_g18p`) | Multimodal Photo (`136` prompt / `123` gen) | `4.2 tok/s` prefill, `2.5 tok/s` decode | **`52.2 tok/s` prefill, `12.0 tok/s` decode** | **12.4x prefill, 4.8x decode** | `57.5%` hit (`5,176 ms` IO), `2.61 GiB` Metal |

### iPhone 17 Pro Max (`iPhone18,2`, iOS 27.2.1, Personal Team)

- **GPU:** `Apple A19 Pro GPU` (`applegpu_g18p`, gen `18`), Metal 4 Queue = `YES`, NAX Tensor Units = `YES`
- **Qwen4 Metal 4 NAX Shaders:** **`8/8` compiled** in **`1,590 ms`** (`bf16_proj` 651.6 ms, `bf16_nax` 131.7 ms, `q8_proj` 137.5 ms, `moe_exl3` 49.7 ms, `moe_exl3_nax` 285.2 ms, `qsa_flash_nax` 153.3 ms, `gdn_fast` 33.8 ms, `gdn_chunk_nax` 146.9 ms)
- **Memory:** Physical RAM `11.42 GiB`, Metal Recommended Working Set `8.00 GiB`, Max Buffer Length `6.00 GiB`, Personal Team `os_proc_available_memory` = **`3.29 GiB`** (safe ramp reached `2.50 GiB` before 768 MiB headroom guard, zero allocation errors)

### M5 iPad Pro 13-inch (`iPad17,4`, iPadOS 27.2.1, Personal Team)

- **GPU:** `Apple M5 GPU` (`applegpu_g17g`, gen `17`), Metal 4 Queue = `YES`, NAX Tensor Units = `YES`
- **Qwen4 Metal 4 NAX Shaders:** **`8/8` compiled**
- **Memory:** Physical RAM `15.03 GiB`, Metal Recommended Working Set `10.67 GiB`, Max Buffer Length `8.00 GiB`, Personal Team `os_proc_available_memory` = **`4.99 GiB`** (safe ramp reached `4.13 GiB` / `4,224 MiB` before 768 MiB headroom guard, zero allocation errors)

## Multimodal, Tools & Voice Features (v0.2)

- **Camera & Photo Library (Streamed Native Metal Qwen4 Vision + On-Device OCR):** Zero-copy `FileRepresentation` photo import + single-pass resize matched to per-photo `64 / 128 / 192 / 256` token presets, optional Apple Neural Engine OCR (`VNRecognizeTextRequest`), and block-by-block streamed Metal ViT (`~61 MiB` staging instead of `852 MiB`, live block/chunk progress banner, `munmap()` cleanup) + 3D M-RoPE (`tf_qwen4_generate_multimodal`). Suspended `mmap`-backed GPU LRU chunks are immediately `munmap()`ed during image selection and vision encoding, returning 100% of their physical pages to Darwin/Jetsam.
- **Native On-Device Tool Execution:** Parses Qwen4's native `<tool_call><function=...><parameter=...>` XML format and continues seamlessly inside the live KV cache across up to 4 tool rounds (`run_javascript` via JavaScriptCore, `get_device_info`, clipboard read/write, local notes, iOS Calendar/Reminders via EventKit, Apple Shortcuts, optional `web_fetch`).
- **Offline Speech Input & Optional Streaming Voice Output:** On-device `SFSpeechRecognizer` + `AVAudioEngine` dictation button (with optional hands-free auto-send) and optional sentence-buffered `AVSpeechSynthesizer` voice synthesis toggle + per-message speak button.
- **Streaming Markdown & Multi-Byte Emoji Rendering:** Incremental UTF-8 byte buffering prevents split BPE emojis (`\u{FFFD}`), and `MarkdownMessageView` renders headings, bold/italic/inline code, lists, quotes, tables, and copyable fenced code blocks natively.
