#!/usr/bin/env python3
"""Push a Qwen4 iOS model pack directly into TensorFoldQwen4.app via xcrun devicectl."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time


def push_file(device: str, bundle_id: str, src: Path, dst_rel: str) -> None:
    cmd = [
        "xcrun",
        "devicectl",
        "device",
        "copy",
        "to",
        "--device",
        device,
        "--domain-type",
        "appDataContainer",
        "--domain-identifier",
        bundle_id,
        "--source",
        str(src.resolve()),
        "--destination",
        dst_rel,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"devicectl copy failed for {src.name}: {res.stderr or res.stdout}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Push Qwen4 iOS pack via devicectl")
    ap.add_argument("pack_dir", type=Path)
    ap.add_argument("--device", required=True, help="Target device UDID")
    ap.add_argument("--bundle-id", default="org.bobclawblaw.tensorfold-qwen4")
    ap.add_argument("--name", default="", help="Destination folder name inside Documents/Models")
    args = ap.parse_args()

    pack_dir = args.pack_dir.resolve()
    model_name = args.name or pack_dir.name
    files = sorted(
        [p for p in pack_dir.iterdir() if p.is_file() and not p.name.startswith(".")],
        key=lambda p: (p.name == "config.json", p.stat().st_size, p.name),
    )
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"[push] {len(files)} files ({total_bytes / (1024**3):.2f} GiB) -> {args.device}:Documents/Models/{model_name}", flush=True)

    done_bytes = 0
    t_all = time.monotonic()
    for idx, p in enumerate(files, 1):
        sz = p.stat().st_size
        dst_rel = f"Documents/Models/{model_name}/{p.name}"
        t0 = time.monotonic()
        push_file(args.device, args.bundle_id, p, dst_rel)
        dt = max(1e-3, time.monotonic() - t0)
        done_bytes += sz
        mb_s = (sz / (1024 * 1024)) / dt
        avg_mb_s = (done_bytes / (1024 * 1024)) / max(1e-3, time.monotonic() - t_all)
        pct = 100.0 * done_bytes / max(1, total_bytes)
        print(
            f"[{idx:02d}/{len(files)}] {p.name} ({sz / (1024**2):.1f} MiB in {dt:.1f}s, {mb_s:.1f} MB/s) | "
            f"total {done_bytes / (1024**3):.2f}/{total_bytes / (1024**3):.2f} GiB ({pct:.1f}%, avg {avg_mb_s:.1f} MB/s)",
            flush=True,
        )

    print(f"[push] Done in {(time.monotonic() - t_all) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
