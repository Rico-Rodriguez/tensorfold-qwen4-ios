#!/usr/bin/env python3
"""Build a compact iOS / iPadOS pack for Qwen4-35B-A3B-Abliterated-v1.

Produces a zero-vision, zero-MTP TensorFold checkpoint designed for iOS/iPadOS Jetsam budgets:
  - Text backbone quantized to MLX affine Q4 or Q8 (group_size=64) -> ~1.2 GiB (Q4) or ~2.2 GiB (Q8)
  - embed_tokens kept in standalone BF16 shard (0 GiB GPU VRAM via pread())
  - Routed MoE experts quantized to EXL3 2.0/2.5 bpw (mul1) using Metal EXL3 quantizer + Hessians
    (or reused from existing 4.0 bpw shards when --expert-bits 4.0)
  - Existing FP8 E4M3 PLE shards (0 GiB GPU VRAM / 0 GiB VA via pread())
  - Native tokenizer.json + chat_template.jinja + config.json with mixed backbone_bits metadata
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch


def find_exl3_quant_root() -> Path:
    env = os.environ.get("TF_EXL3_QUANT_ROOT")
    if env:
        return Path(env)
    cand = Path(__file__).resolve().parents[2] / "Tensorfold-exl3-quant"
    if cand.is_dir():
        return cand
    raise FileNotFoundError("Could not locate Tensorfold-exl3-quant repo; set TF_EXL3_QUANT_ROOT")


def load_gate_up_hessian(hess_dir: Path, layer: int) -> np.ndarray:
    path = hess_dir / f"layer_{layer:02d}_gate_up.h.bin"
    raw = path.read_bytes()
    magic, k, _n = struct.unpack_from("<8sIQ", raw, 0)
    if magic != b"TFEXL3H1":
        raise ValueError(f"Bad Hessian magic in {path}: {magic!r}")
    return np.frombuffer(raw, dtype=np.float64, offset=20).reshape(k, k).copy()


def load_down_hessians(hess_dir: Path, layer: int, num_experts: int, inter: int) -> np.ndarray:
    path = hess_dir / f"layer_{layer:02d}_down.bin"
    return np.fromfile(path, dtype=np.float64).reshape(num_experts, inter, inter)


def should_keep_bf16(stem: str, shape: Tuple[int, ...], group_size: int) -> bool:
    if stem.endswith(("embed_tokens", "mlp.gate", "mlp.shared_expert_gate")):
        return True
    if len(shape) != 2:
        return True
    n, k = shape
    if k % group_size != 0 or n < 16:
        return True
    return False


def quantize_backbone(
    src_backbone: Path,
    out_dir: Path,
    bits: int,
    group_size: int,
) -> Tuple[Dict[str, str], List[str]]:
    """Trim vision + MTP, split embed_tokens to BF16 shard, and MLX-quantize text backbone matrices."""
    bb_name = f"backbone-q{bits}.safetensors"
    emb_name = "embed-bf16.safetensors"
    bb_path = out_dir / bb_name
    emb_path = out_dir / emb_name

    bb_tensors: Dict[str, torch.Tensor] = {}
    emb_tensors: Dict[str, torch.Tensor] = {}
    excluded_stems: List[str] = []
    wm: Dict[str, str] = {}

    t0 = time.time()
    n_quant = 0
    n_bf16 = 0
    with safe_open(str(src_backbone), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        for k in keys:
            # Drop vision tower and MTP head to save ~2.43 GiB VRAM/disk on iOS.
            if "visual" in k or "vision" in k or k.startswith("mtp.") or ".mtp." in k:
                continue
            t = f.get_tensor(k)
            if k.endswith("embed_tokens.weight"):
                emb_tensors[k] = t.contiguous()
                wm[k] = emb_name
                continue

            if k.endswith(".weight") and t.ndim == 2 and t.dtype == torch.bfloat16:
                stem = k[:-len(".weight")]
                if not should_keep_bf16(stem, tuple(t.shape), group_size):
                    # Convert BF16 -> MLX array -> mx.quantize (exact TensorFold mlx4/mlx8 affine layout).
                    w_f32 = t.to(torch.float32).numpy()
                    w_mx = mx.array(w_f32, dtype=mx.bfloat16)
                    wq_mx, sc_mx, bi_mx = mx.quantize(w_mx, group_size=group_size, bits=bits)
                    mx.eval(wq_mx, sc_mx, bi_mx)
                    wq_np = np.array(wq_mx, copy=True)
                    # Convert MLX bfloat16 arrays to uint16 raw bits -> torch.bfloat16 cleanly.
                    sc_u16 = np.array(sc_mx.view(mx.uint16), copy=True)
                    bi_u16 = np.array(bi_mx.view(mx.uint16), copy=True)
                    bb_tensors[f"{stem}.weight"] = torch.from_numpy(wq_np)
                    bb_tensors[f"{stem}.scales"] = torch.from_numpy(sc_u16).view(torch.bfloat16)
                    bb_tensors[f"{stem}.biases"] = torch.from_numpy(bi_u16).view(torch.bfloat16)
                    wm[f"{stem}.weight"] = bb_name
                    wm[f"{stem}.scales"] = bb_name
                    wm[f"{stem}.biases"] = bb_name
                    n_quant += 1
                    continue
                else:
                    if not stem.endswith(("embed_tokens", "mlp.gate", "mlp.shared_expert_gate")):
                        excluded_stems.append(stem)

            bb_tensors[k] = t.contiguous()
            wm[k] = bb_name
            n_bf16 += 1

    save_file(bb_tensors, str(bb_path))
    save_file(emb_tensors, str(emb_path))
    dt = time.time() - t0
    print(
        f"[backbone] {bb_name}: {bb_path.stat().st_size / (1024**3):.3f} GiB "
        f"({n_quant} Q{bits}g{group_size} matrices, {n_bf16} BF16/F32 tensors) + "
        f"{emb_name}: {emb_path.stat().st_size / (1024**3):.3f} GiB in {dt:.1f}s",
        flush=True,
    )
    return wm, sorted(set(excluded_stems))


def export_vision_shard(src_backbone: Path, out_dir: Path) -> Dict[str, str]:
    """Export model.visual.* weights as a standalone BF16 shard for on-demand Metal vision."""
    vis_name = "vision-bf16.safetensors"
    vis_path = out_dir / vis_name
    vis_tensors: Dict[str, torch.Tensor] = {}
    wm: Dict[str, str] = {}
    t0 = time.time()
    with safe_open(str(src_backbone), framework="pt", device="cpu") as f:
        for k in sorted(f.keys()):
            if k.startswith(("model.visual.", "vision_tower.")):
                vis_tensors[k] = f.get_tensor(k).contiguous()
                wm[k] = vis_name
    if not vis_tensors:
        print("[vision] No model.visual.* tensors found in source backbone", flush=True)
        return {}
    save_file(vis_tensors, str(vis_path))
    print(
        f"[vision] {vis_name}: {vis_path.stat().st_size / (1024**3):.3f} GiB "
        f"({len(vis_tensors)} tensors) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return wm


def link_or_copy(src: Path, dst: Path, copy_files: bool) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_files:
        shutil.copy2(src, dst)
    else:
        os.symlink(src.resolve(), dst)


def _quantize_layer_worker(args_tuple: Tuple) -> Tuple[int, str, List[str], str]:
    (
        src_dir_str,
        hess_dir_str,
        out_dir_str,
        layer,
        layers,
        target_bits,
        codebook,
        batch_experts,
        num_experts,
        hidden,
        inter,
        src_bits,
    ) = args_tuple

    src_dir = Path(src_dir_str)
    hess_dir = Path(hess_dir_str)
    out_dir = Path(out_dir_str)
    qroot = find_exl3_quant_root()
    if str(qroot) not in sys.path:
        sys.path.insert(0, str(qroot))
    from tools.exl3_quant.bridge import CODEBOOK_MARKERS, Exl3MetalQuantizer, dequantize_exl3

    cb = codebook.lower()
    marker_info = CODEBOOK_MARKERS[cb]
    marker_suffix: Optional[str] = None
    marker_tensor: Optional[torch.Tensor] = None
    if marker_info is not None:
        marker_suffix, magic_u32 = marker_info
        magic_i32 = struct.unpack("<i", struct.pack("<I", magic_u32))[0]
        marker_tensor = torch.tensor(magic_i32, dtype=torch.int32)

    shard_name = f"experts-L{layer:02d}.safetensors"
    out_path = out_dir / shard_name
    src_path = src_dir / shard_name
    if out_path.is_file():
        with safe_open(str(out_path), framework="pt", device="cpu") as f:
            keys = list(f.keys())
        if len(keys) == num_experts * 3 * (4 if marker_suffix else 3):
            msg = f"[L{layer:02d}/{layers-1}] cached {shard_name} ({out_path.stat().st_size/(1024**2):.1f} MiB)"
            return layer, shard_name, keys, msg

    t0 = time.time()
    raw_jobs: List[Tuple[int, str, np.ndarray, np.ndarray, np.ndarray, int, int]] = []
    with safe_open(str(src_path), framework="pt", device="cpu") as sf:
        prefix = "model.language_model."
        if f"{prefix}layers.{layer}.mlp.experts.0.gate_proj.trellis" not in sf.keys():
            prefix = "model."
        for e in range(num_experts):
            for proj, k_dim, n_dim in (
                ("gate_proj", hidden, inter),
                ("up_proj", hidden, inter),
                ("down_proj", inter, hidden),
            ):
                stem = f"{prefix}layers.{layer}.mlp.experts.{e}.{proj}"
                tr = sf.get_tensor(f"{stem}.trellis").numpy()
                suh = sf.get_tensor(f"{stem}.suh").numpy()
                svh = sf.get_tensor(f"{stem}.svh").numpy()
                raw_jobs.append((e, proj, tr, suh, svh, k_dim, n_dim))

    def _deq_one(job: Tuple[int, str, np.ndarray, np.ndarray, np.ndarray, int, int]) -> Tuple[int, str, np.ndarray]:
        e, proj, tr, suh, svh, k_dim, n_dim = job
        w_kn = dequantize_exl3(tr, suh, svh, k_dim, n_dim, bits=src_bits, codebook="mul1", transpose_nk=False)
        return e, proj, w_kn

    gu_list: List[Optional[np.ndarray]] = [None] * (num_experts * 2)
    dn_list: List[Optional[np.ndarray]] = [None] * num_experts
    n_workers = min(8, max(1, (os.cpu_count() or 8) // 2))
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for e, proj, w_kn in pool.map(_deq_one, raw_jobs):
            if proj == "gate_proj":
                gu_list[e * 2] = w_kn
            elif proj == "up_proj":
                gu_list[e * 2 + 1] = w_kn
            else:
                dn_list[e] = w_kn
    del raw_jobs

    t_deq = time.time() - t0
    h_gu = load_gate_up_hessian(hess_dir, layer)
    h_dn = load_down_hessians(hess_dir, layer, num_experts, inter)

    tensors: Dict[str, torch.Tensor] = {}
    gu_snrs: List[float] = []
    dn_snrs: List[float] = []

    with Exl3MetalQuantizer() as quantizer:
        t1 = time.time()
        n_gu = len(gu_list)
        step = batch_experts * 2
        for start in range(0, n_gu, step):
            end = min(n_gu, start + step)
            w_batch = np.concatenate(gu_list[start:end], axis=1)
            res = quantizer.quantize_layer(
                w_batch,
                bits=target_bits,
                hessian=h_gu,
                codebook=cb,
                transpose_nk=False,
                fast_sram=True,
                seed=0x5446_494F_5300 + layer * 1000 + start,
            )
            tr_all = res.trellis
            suh_all = res.suh
            svh_all = res.svh
            n_tiles_one = inter // 16
            gu_snrs.append(res.stats.snr_db)
            for idx in range(start, end):
                local = idx - start
                e = idx // 2
                proj = "gate_proj" if (idx % 2 == 0) else "up_proj"
                stem = f"{prefix}layers.{layer}.mlp.experts.{e}.{proj}"
                tr_slice = tr_all[:, local * n_tiles_one : (local + 1) * n_tiles_one, :].copy()
                svh_slice = svh_all[local * inter : (local + 1) * inter].copy()
                tensors[f"{stem}.trellis"] = torch.from_numpy(tr_slice)
                tensors[f"{stem}.suh"] = torch.from_numpy(suh_all.copy())
                tensors[f"{stem}.svh"] = torch.from_numpy(svh_slice)
                if marker_suffix and marker_tensor is not None:
                    tensors[f"{stem}.{marker_suffix}"] = marker_tensor.clone()
        t_gu = time.time() - t1

        t2 = time.time()
        for e in range(num_experts):
            stem = f"{prefix}layers.{layer}.mlp.experts.{e}.down_proj"
            res = quantizer.quantize_layer(
                dn_list[e],
                bits=target_bits,
                hessian=h_dn[e],
                codebook=cb,
                transpose_nk=False,
                fast_sram=True,
                seed=0x5446_494F_5400 + layer * 1000 + e,
            )
            dn_snrs.append(res.stats.snr_db)
            tensors[f"{stem}.trellis"] = torch.from_numpy(res.trellis.copy())
            tensors[f"{stem}.suh"] = torch.from_numpy(res.suh.copy())
            tensors[f"{stem}.svh"] = torch.from_numpy(res.svh.copy())
            if marker_suffix and marker_tensor is not None:
                tensors[f"{stem}.{marker_suffix}"] = marker_tensor.clone()
        t_dn = time.time() - t2

    tmp_path = out_dir / f".{shard_name}.tmp"
    save_file(tensors, str(tmp_path))
    tmp_path.replace(out_path)
    keys = list(tensors.keys())
    msg = (
        f"[L{layer:02d}/{layers-1}] {time.time()-t0:.1f}s (deq={t_deq:.1f}s gu={t_gu:.1f}s snr={np.mean(gu_snrs):.2f}dB, "
        f"dn={t_dn:.1f}s snr={np.mean(dn_snrs):.2f}dB) -> {shard_name} ({out_path.stat().st_size/(1024**2):.1f} MiB)"
    )
    return layer, shard_name, keys, msg


def quantize_experts_from_exl3(
    src_dir: Path,
    hess_dir: Path,
    out_dir: Path,
    target_bits: float,
    codebook: str,
    batch_experts: int,
    layers: int = 40,
    num_experts: int = 256,
    hidden: int = 2048,
    inter: int = 512,
    src_bits: float = 4.0,
    workers: int = 1,
) -> Dict[str, str]:
    wm: Dict[str, str] = {}
    t_all = time.time()
    jobs = [
        (
            str(src_dir),
            str(hess_dir),
            str(out_dir),
            layer,
            layers,
            target_bits,
            codebook,
            batch_experts,
            num_experts,
            hidden,
            inter,
            src_bits,
        )
        for layer in range(layers)
    ]

    if workers <= 1:
        for job in jobs:
            _, shard_name, keys, msg = _quantize_layer_worker(job)
            for k in keys:
                wm[k] = shard_name
            print(msg, flush=True)
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            futs = [ex.submit(_quantize_layer_worker, job) for job in jobs]
            for fut in as_completed(futs):
                _, shard_name, keys, msg = fut.result()
                for k in keys:
                    wm[k] = shard_name
                print(msg, flush=True)

    print(f"[experts] All {layers} layers finished in {(time.time()-t_all)/60.0:.1f} min", flush=True)
    return wm


def main() -> None:
    ap = argparse.ArgumentParser(description="Build compact iOS/iPadOS Qwen4-35B-A3B pack")
    ap.add_argument("--source-dir", type=Path, required=True, help="Source EXL3 4bpw checkpoint (e.g. Abliterated-v1)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Destination directory for the iOS pack")
    ap.add_argument("--hess-dir", type=Path, default=None, help="Directory with EXL3 Hessians (or set TF_HESS_DIR)")
    ap.add_argument("--backbone-bits", type=int, choices=(4, 8), default=4)
    ap.add_argument("--backbone-group-size", type=int, default=64)
    ap.add_argument("--expert-bits", type=float, default=2.5)
    ap.add_argument("--codebook", default="mul1")
    ap.add_argument("--batch-experts", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4, help="Parallel Metal layer quantizer workers")
    ap.add_argument("--layers", type=int, default=40, help="Number of MoE layers to process (default: 40)")
    ap.add_argument("--include-vision", action="store_true", help="Export standalone vision-bf16.safetensors shard for on-demand Metal vision")
    ap.add_argument("--copy-ple", action="store_true", help="Copy PLE shards instead of symlinking (for standalone archive)")
    args = ap.parse_args()

    src_dir = args.source_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Quantize text backbone (MLX Q4/Q8 g64) + split embed_tokens BF16
    wm, excluded = quantize_backbone(
        src_dir / "backbone-bf16.safetensors",
        out_dir,
        bits=args.backbone_bits,
        group_size=args.backbone_group_size,
    )

    if args.include_vision:
        vis_wm = export_vision_shard(src_dir / "backbone-bf16.safetensors", out_dir)
        wm.update(vis_wm)

    # 2. Link or copy FP8 PLE shards and index their tensor names
    for ple_path in sorted(src_dir.glob("ple-fp8-*.safetensors")):
        dst_ple = out_dir / ple_path.name
        link_or_copy(ple_path, dst_ple, copy_files=args.copy_ple)
        with safe_open(str(ple_path), framework="pt", device="cpu") as pf:
            for k in pf.keys():
                wm[k] = ple_path.name

    # 3. Quantize routed experts (or reuse 4.0 bpw when --expert-bits 4.0)
    if abs(args.expert_bits - 4.0) < 1e-6:
        for exp_path in sorted(src_dir.glob("experts-L*.safetensors")):
            dst_exp = out_dir / exp_path.name
            link_or_copy(exp_path, dst_exp, copy_files=args.copy_ple)
            with safe_open(str(exp_path), framework="pt", device="cpu") as ef:
                for k in ef.keys():
                    wm[k] = exp_path.name
        print("[experts] Reused source 4.0 bpw expert shards", flush=True)
    else:
        hess_arg = args.hess_dir or (Path(os.environ["TF_HESS_DIR"]) if os.environ.get("TF_HESS_DIR") else None)
        if hess_arg is None or not hess_arg.is_dir():
            raise SystemExit("ERROR: --hess-dir (or TF_HESS_DIR) is required when --expert-bits != 4.0")
        exp_wm = quantize_experts_from_exl3(
            src_dir=src_dir,
            hess_dir=hess_arg.resolve(),
            out_dir=out_dir,
            target_bits=args.expert_bits,
            codebook=args.codebook,
            batch_experts=args.batch_experts,
            layers=args.layers,
            workers=args.workers,
        )
        wm.update(exp_wm)

    # 4. Write model.safetensors.index.json
    index_obj = {"metadata": {"format": "pt"}, "weight_map": wm}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2) + "\n", encoding="utf-8")

    # 5. Update config.json with mixed backbone_bits + expert_bits
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg["language_model_only"] = not bool(args.include_vision)
    qc = cfg.get("quantization_config") or {}
    qc["quant_method"] = "exl3"
    qc["bits"] = args.expert_bits
    qc["expert_bits"] = args.expert_bits
    qc["codebook"] = args.codebook
    qc["backbone_bits"] = args.backbone_bits
    qc["backbone_group_size"] = args.backbone_group_size
    if excluded:
        qc["backbone_exclude"] = excluded
    else:
        qc.pop("backbone_exclude", None)
    cfg["quantization_config"] = qc
    if "text_config" in cfg and isinstance(cfg["text_config"], dict):
        cfg["text_config"].pop("mtp", None)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    # 6. Copy tokenizer + metadata (+ vision processor configs if enabled)
    copy_names = [
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
        "generation_config.json",
        "abliteration_recipe.json",
    ]
    if args.include_vision:
        copy_names.extend(["preprocessor_config.json", "processor_config.json"])
    for fname in copy_names:
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, out_dir / fname)

    total_bytes = sum(p.stat().st_size for p in out_dir.iterdir() if p.is_file())
    print(f"[done] Pack written to {out_dir} ({total_bytes / (1024**3):.2f} GiB across {len(list(out_dir.iterdir()))} files)")


if __name__ == "__main__":
    main()
