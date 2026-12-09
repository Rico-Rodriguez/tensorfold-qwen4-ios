# TensorFold Qwen4-35B-A3B for iOS & iPadOS (Metal 4 NAX)

Universal native SwiftUI app + Zig Metal 4 NAX inference static library (`libtensorfold_qwen4_ios.a`) for running **Qwen4-35B-A3B-Abliterated-v1** locally on **M5 iPad Pro** (`iPad17,4`, 16 GB) and **iPhone 17 Pro Max** (`iPhone18,2`, 12 GB) using [BobClawblaw/TensorFold](https://github.com/BobClawblaw/TensorFold/tree/feat/qwen4-ios-metal4).

## Architecture

Running a 35B-parameter MoE (`3B` active) with a 19 GiB Per-Layer Embedding (PLE) table inside iOS / iPadOS Jetsam memory and virtual-address limits requires four engine adaptations built into TensorFold's `feat/qwen4-ios-metal4` branch:

1. **Zero-VA `pread()` Checkpoint I/O:** Reads the 19.07 GiB FP8 E4M3 PLE n-gram table and 0.95 GiB `embed_tokens` directly by file descriptor + offset (~2-6 KB per token) without `mmap()`ing 20+ GiB of virtual address space.
2. **Mixed-Precision Text Backbone (MLX Q4 / Q8 g64) + EXL3 Routed Experts:** Trims vision and MTP heads and quantizes the 4.32 GiB BF16 text backbone (`GDN`, `HC`, `QSA`, shared expert, `lm_head`) to ~1.2 GiB (Q4 g64) or ~2.2 GiB (Q8 g64).
3. **Budget-Aware GPU LRU Expert Cache:** Sizes a fixed Metal shared-buffer pool from `os_proc_available_memory()` and `recommendedMaxWorkingSetSize`, holding hot EXL3 experts in GPU memory and streaming cold misses per-layer from NVMe via `pread()`. Fits default Personal Team Jetsam limits and scales automatically up to 100% resident if signed with `increased-memory-limit`.
4. **Native `aarch64-ios` Static Library + Universal SwiftUI App:** Compiles TensorFold's Zig Metal 4 engine + native tokenizer into `libtensorfold_qwen4_ios.a`, linked into a Universal iPhone + iPad SwiftUI app with live memory/Metal 4 diagnostics, LAN model transfer, and streaming chat telemetry.

## Repository Layout

- `app/` - Universal SwiftUI iOS / iPadOS app (`TensorFoldQwen4.xcodeproj`)
- `include/tensorfold_qwen4_ios.h` - C ABI bridge between Swift and Zig Metal 4 engine
- `scripts/build_ios_lib.sh` - Cross-compile `libtensorfold_qwen4_ios.a` (`aarch64-ios`, `ReleaseFast`)
- `scripts/build_ios_pack.py` - Build compact Qwen4-35B-A3B-Abliterated-v1 mobile pack (EXL3 2.0-2.5 bpw + Q4/Q8 backbone + FP8 PLE)
- `scripts/serve_pack_lan.py` - Local HTTP pack server for fast Wi-Fi/USB download into the iOS/iPadOS app
