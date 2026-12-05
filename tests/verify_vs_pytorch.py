#!/usr/bin/env python3
"""M0 Gate Verification: verify HeavyMetal HMQ v1 output is bit-for-bit identical
to PyTorch quantize_affine_g64 (eval_m5max_candidates.py) and raw BF16 PLE/micro tensors.
"""
from __future__ import annotations

import argparse
import json
import mmap
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


@torch.no_grad()
def pytorch_quantize_affine_g64(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Exact copy of quantize_affine_g64 from /Users/kacper/dev/fitq/scripts/eval_m5max_candidates.py."""
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % group_size == 0
    qmax = float((1 << bits) - 1)
    wf = w.float().reshape(*lead, K // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    bias = w_min.to(orig_dtype).float()
    scale_raw = ((w_max - w_min).clamp_min(0.0) / qmax).to(orig_dtype).float()
    safe_scale = torch.where(scale_raw > 0, scale_raw, torch.ones_like(scale_raw))
    q = torch.where(scale_raw > 0, ((wf - bias) / safe_scale).round().clamp(0.0, qmax), torch.zeros_like(wf))
    return (q * scale_raw + bias).reshape(*lead, K).to(orig_dtype)


def dequant_hmq_slice(mm: mmap.mmap, entry: dict, row_start: int, num_rows: int) -> torch.Tensor:
    dtype = entry["dtype"]
    K = entry["shape"][-1]
    groups_per_row = K // 64
    num_groups = num_rows * groups_per_row

    sb_off = entry["sb_offset"] + row_start * groups_per_row * 4
    sb_u16 = np.frombuffer(mm, dtype=np.uint16, count=num_groups * 2, offset=sb_off).reshape(num_groups, 2)
    sb_bf16 = torch.from_numpy(sb_u16.copy()).view(torch.bfloat16).float()
    scale = sb_bf16[:, 0:1]
    bias = sb_bf16[:, 1:2]

    if dtype == "affine8_g64":
        q_off = entry["data_offset"] + row_start * groups_per_row * 64
        q_u8 = np.frombuffer(mm, dtype=np.uint8, count=num_groups * 64, offset=q_off).reshape(num_groups, 64)
        q = torch.from_numpy(q_u8.copy()).float()
    elif dtype == "affine6_g64":
        q_off = entry["data_offset"] + row_start * groups_per_row * 48
        raw = np.frombuffer(mm, dtype=np.uint8, count=num_groups * 48, offset=q_off).reshape(num_groups, 48)
        lo4 = raw[:, :32]
        hi2 = raw[:, 32:]
        lo = np.empty((num_groups, 64), dtype=np.uint8)
        lo[:, 0::2] = lo4 & 0x0F
        lo[:, 1::2] = (lo4 >> 4) & 0x0F
        hi = np.empty((num_groups, 64), dtype=np.uint8)
        hi[:, 0::4] = (hi2 >> 0) & 0x03
        hi[:, 1::4] = (hi2 >> 2) & 0x03
        hi[:, 2::4] = (hi2 >> 4) & 0x03
        hi[:, 3::4] = (hi2 >> 6) & 0x03
        q = torch.from_numpy((lo | (hi << 4)).copy()).float()
    else:
        raise ValueError(f"Unexpected dtype {dtype}")

    return (q * scale + bias).reshape(num_rows, K).to(torch.bfloat16)


def load_src_tensor(src_dir: Path, weight_map: dict, name: str) -> torch.Tensor:
    shard = src_dir / weight_map[name]
    with safe_open(str(shard), framework="pt", device="cpu") as f:
        return f.get_tensor(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--hmq", type=Path, required=True)
    args = ap.parse_args()

    manifest = json.loads((args.hmq / "manifest.json").read_text())
    tensors = {t["name"]: t for t in manifest["tensors"]}
    idx = json.loads((args.src / "model.safetensors.index.json").read_text())
    wm = idx["weight_map"]

    with open(args.hmq / "weights.hmq", "rb") as wf, open(args.hmq / "ple.bin", "rb") as pf:
        wmm = mmap.mmap(wf.fileno(), 0, access=mmap.ACCESS_READ)
        pmm = mmap.mmap(pf.fileno(), 0, access=mmap.ACCESS_READ)

        # 1. Verify quantized tensors (single + Shared-X fused + MoE + MTP + lm_head)
        checks = [
            ("model.language_model.layers.0.mlp.experts.gate_up_proj", 6, 0, 2048),
            ("model.language_model.layers.0.mlp.experts.down_proj", 6, 0, 2048),
            ("model.language_model.layers.39.mlp.experts.gate_up_proj", 6, 255 * 1024, 1024),
            ("mtp.layers.0.mlp.experts.gate_up_proj", 6, 0, 1024),
            ("model.language_model.layers.0.linear_attn.in_proj_qkvz.weight", 8, 0, 12288),
            ("model.language_model.layers.3.self_attn.qkv_idx_proj.weight", 8, 0, 9856),
            ("model.language_model.layers.1.ple.kv_proj.weight", 8, 0, 10240),
            ("model.language_model.layers.7.mlp.shared_expert.gate_up_proj.weight", 8, 0, 1024),
            ("lm_head.weight", 8, 0, 4096),
            ("lm_head.weight", 8, 248320 - 2048, 2048),
        ]
        if manifest["quant_mode"] == "8b":
            checks = [(n, 8, rs, nr) for (n, _, rs, nr) in checks]

        print("[verify_vs_pytorch] Checking bit-exactness against PyTorch quantize_affine_g64...")
        all_ok = True
        for name, bits, r0, nr in checks:
            entry = tensors[name]
            hmq_deq = dequant_hmq_slice(wmm, entry, r0, nr)
            if "splits" in entry and entry["splits"]:
                parts = [load_src_tensor(args.src, wm, s["name"]) for s in entry["splits"]]
                src_w = torch.cat(parts, dim=0)
            else:
                src_w = load_src_tensor(args.src, wm, name)
            src_2d = src_w.reshape(-1, src_w.shape[-1])[r0 : r0 + nr]
            ref_deq = pytorch_quantize_affine_g64(src_2d, bits=bits, group_size=64)

            diff_bits = (hmq_deq.view(torch.uint16) != ref_deq.view(torch.uint16)).sum().item()
            max_err = (hmq_deq.float() - ref_deq.float()).abs().max().item()
            print(f"  {name:68s} [{r0}:{r0+nr}] -> bit_diff={diff_bits}, max_err={max_err:.6g}")
            if diff_bits != 0 or max_err != 0.0:
                all_ok = False

        # 2. Verify fused BF16 micro-linears
        bf16_checks = [
            "model.language_model.layers.0.linear_attn.in_proj_ab.weight",
            "model.language_model.layers.3.attn_hyper_connection.input_mix_down_inject.weight",
            "model.visual.blocks.0.attn.qkv.weight",
            "model.language_model.embed_tokens.weight",
        ]
        for name in bf16_checks:
            entry = tensors[name]
            if "splits" in entry and entry["splits"]:
                src_w = torch.cat([load_src_tensor(args.src, wm, s["name"]) for s in entry["splits"]], dim=0)
            else:
                src_w = load_src_tensor(args.src, wm, name)
            nbytes = entry["data_bytes"]
            # Check first 1M bytes for embed_tokens, full for smaller
            chk_bytes = min(nbytes, 1024 * 1024)
            hmq_bytes = bytes(wmm[entry["data_offset"] : entry["data_offset"] + chk_bytes])
            src_bytes = src_w.contiguous().view(torch.uint8).numpy().tobytes()[:chk_bytes]
            eq = hmq_bytes == src_bytes
            print(f"  BF16 raw {name:61s} -> exact={eq}")
            if not eq:
                all_ok = False

        # 3. Verify lossless PLE table at shard 0, shard 63, and shard 127
        ple_entry = tensors["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight"]
        rows_per_shard = 1250028
        row_bytes = 128 * 2
        for shard_id in (0, 63, 127):
            sname = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_id}.weight"
            src_shard = load_src_tensor(args.src, wm, sname)
            off = ple_entry["data_offset"] + shard_id * rows_per_shard * row_bytes
            # Check first 1024 rows and last 1024 rows of each shard
            head_ok = bytes(pmm[off : off + 1024 * row_bytes]) == src_shard[:1024].contiguous().view(torch.uint8).numpy().tobytes()
            tail_off = off + (rows_per_shard - 1024) * row_bytes
            tail_ok = bytes(pmm[tail_off : tail_off + 1024 * row_bytes]) == src_shard[-1024:].contiguous().view(torch.uint8).numpy().tobytes()
            print(f"  PLE shard_{shard_id:<3d} head/tail exact -> {head_ok}/{tail_ok}")
            if not (head_ok and tail_ok):
                all_ok = False

        wmm.close()
        pmm.close()

    if not all_ok:
        print("[verify_vs_pytorch] FAILED!")
        return 1
    print("[verify_vs_pytorch] ALL CHECKS PASSED (0 bit differences vs PyTorch)!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
