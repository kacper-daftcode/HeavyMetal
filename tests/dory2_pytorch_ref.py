#!/usr/bin/env python3
"""Exact PyTorch BF16 Reference Oracle for NVIDIA Dory 2.0 4B (Dory2ForCausalLM).

Matches vLLM (fladhak/vllm dory2-rebase-20261103) and llama.cpp (shan18/llama.cpp dory2.cpp):
  - 52 physical layers: 14 input (0..13), 24 recurrent (14..37), 14 output (38..51)
  - Runtime selectable loop budget K in {1, 2, 3, 4}
  - Exact strict_bf16_cond intermediate rounding in loop_conditioner & FiLM heads
  - Precomputed loop_cond_lut (0.0 bit-for-bit identical to on-the-fly computation)
  - Gated DeltaProduct (GDP, M=3 Householder sub-steps, FP32 recurrent state,
    exact Chunked WY prefill + exact Sequential decode, norm_before_gate=False grouped RMSNorm)
  - Pure NoPE GQA full_attention supporting both `per_loop` and `last_loop` KV cache modes,
    plus optional HeavyMetal symmetric `q8_0_g64` KV cache simulation
  - ReLU^2 2-matrix MLP (no gate_proj)
  - Hooks for intermediate activation dumping (Wave 3 Metal parity) and activation quantization
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open


DEFAULT_MODEL_DIR = os.environ.get(
    "HM_DORY2_BF16_DIR",
    str(Path.home() / "Models" / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"),
)
_UNSET: Any = object()
_HMQ_GROUP_SIZE = 64


def _validate_hmq_manifest(hmq_path: Path) -> tuple[dict[str, Any], Path, int, Path | None, int]:
    """Load and validate Dory2 HMQ v1 manifest and backing binary file sizes."""
    manifest_path = hmq_path / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in HMQ directory: {hmq_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_type") != "dory2":
        raise ValueError(f"Expected dory2 HMQ manifest, got model_type={manifest.get('model_type')!r}")
    if manifest.get("format_version") != 1:
        raise ValueError(f"Expected HMQ format_version=1, got {manifest.get('format_version')!r}")
    if manifest.get("converter_abi_version") != 1:
        raise ValueError(f"Expected Dory2 converter_abi_version=1, got {manifest.get('converter_abi_version')!r}")

    weights_path = hmq_path / "weights.hmq"
    if not weights_path.exists():
        raise FileNotFoundError(f"Missing weights.hmq in HMQ directory: {hmq_path}")
    weights_size = weights_path.stat().st_size
    if weights_size != int(manifest["weights_file_bytes"]):
        raise ValueError(
            f"weights.hmq size mismatch: disk={weights_size} != manifest={manifest['weights_file_bytes']}"
        )

    embed_bytes = int(manifest.get("embed_file_bytes", 0))
    embed_path: Path | None = None
    embed_size = 0
    if embed_bytes > 0:
        embed_path = hmq_path / "embed.bin"
        if not embed_path.exists():
            raise FileNotFoundError(f"Missing embed.bin in HMQ directory: {hmq_path}")
        embed_size = embed_path.stat().st_size
        if embed_size != embed_bytes:
            raise ValueError(f"embed.bin size mismatch: disk={embed_size} != manifest={embed_bytes}")

    return manifest, weights_path, weights_size, embed_path, embed_size


def _read_exact_at(f: Any, offset: int, nbytes: int, file_size: int, min_offset: int, name: str) -> bytes:
    if offset < min_offset or offset + nbytes > file_size:
        raise ValueError(f"Out-of-bounds offset [{offset}, {offset + nbytes}) for {name} (file_size={file_size})")
    f.seek(offset)
    raw = f.read(nbytes)
    if len(raw) != nbytes:
        raise IOError(f"Short read for {name}: got {len(raw)} bytes, expected {nbytes}")
    return raw


def _dequantize_hmq_entry_to_tensor(
    wf: Any,
    file_size: int,
    min_offset: int,
    entry: dict[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    chunk_rows: int = 8192,
) -> torch.Tensor:
    """Read and dequantize one HMQ tensor entry using exact `quant_spec.hpp` formulas.

    Supports:
      - `bf16`        : exact IEEE-754 BF16 copy
      - `fp16`, `fp32`: exact float load
      - `affine8_g64` : 64 B uint8 + 4 B BF16 (scale, bias) per 64 weights; w = bf16(float(q)*scale + bias)
      - `affine6_g64` : 32 B lo4 + 16 B hi2 + 4 B BF16 (scale, bias) per 64 weights; w = bf16(float(q)*scale + bias)
      - `affine4_g64` : 32 B nibbles + 4 B BF16 (scale, bias) per 64 weights; w = bf16(float(q)*scale + bias)
    """
    name = str(entry["name"])
    dt = str(entry["dtype"])
    shape = [int(d) for d in entry["shape"]]
    numel = 1
    for d in shape:
        numel *= d
    data_off = int(entry["data_offset"])
    data_bytes = int(entry["data_bytes"])

    if dt == "bf16":
        exp_bytes = numel * 2
        if data_bytes != exp_bytes:
            raise ValueError(f"Byte size mismatch for {name}: got {data_bytes}, expected {exp_bytes}")
        raw = _read_exact_at(wf, data_off, exp_bytes, file_size, min_offset, name)
        t = torch.frombuffer(bytearray(raw), dtype=torch.uint16).view(torch.bfloat16).reshape(shape)
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values detected in HMQ BF16 tensor: {name}")
        return t.to(device=device, dtype=dtype).contiguous()

    if dt == "fp16":
        exp_bytes = numel * 2
        if data_bytes != exp_bytes:
            raise ValueError(f"Byte size mismatch for {name}: got {data_bytes}, expected {exp_bytes}")
        raw = _read_exact_at(wf, data_off, exp_bytes, file_size, min_offset, name)
        t = torch.frombuffer(bytearray(raw), dtype=torch.float16).reshape(shape)
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values detected in HMQ FP16 tensor: {name}")
        return t.to(device=device, dtype=dtype).contiguous()

    if dt == "fp32":
        exp_bytes = numel * 4
        if data_bytes != exp_bytes:
            raise ValueError(f"Byte size mismatch for {name}: got {data_bytes}, expected {exp_bytes}")
        raw = _read_exact_at(wf, data_off, exp_bytes, file_size, min_offset, name)
        t = torch.frombuffer(bytearray(raw), dtype=torch.float32).reshape(shape)
        if not torch.isfinite(t).all():
            raise ValueError(f"Non-finite values detected in HMQ FP32 tensor: {name}")
        return t.to(device=device, dtype=dtype).contiguous()

    if dt not in ("affine8_g64", "affine6_g64", "affine4_g64"):
        raise ValueError(f"Unsupported HMQ dtype {dt!r} for Dory2 tensor {name}")

    group_size = int(entry.get("group_size", _HMQ_GROUP_SIZE))
    if group_size != _HMQ_GROUP_SIZE:
        raise ValueError(f"Expected group_size=64 for {name}, got {group_size}")
    if len(shape) < 2:
        raise ValueError(f"Expected >=2D shape for quantized tensor {name}, got {shape}")
    cols = shape[-1]
    if cols % _HMQ_GROUP_SIZE != 0:
        raise ValueError(f"Last dim {cols} of {name} not divisible by group_size={_HMQ_GROUP_SIZE}")
    rows = numel // cols
    groups_per_row = cols // _HMQ_GROUP_SIZE

    grp_bytes = 64 if dt == "affine8_g64" else (48 if dt == "affine6_g64" else 32)
    exp_q_bytes = rows * groups_per_row * grp_bytes
    exp_sb_bytes = rows * groups_per_row * 4
    sb_off = int(entry["sb_offset"])
    sb_bytes = int(entry["sb_bytes"])
    if data_bytes != exp_q_bytes:
        raise ValueError(f"Quant data byte mismatch for {name}: got {data_bytes}, expected {exp_q_bytes}")
    if sb_bytes != exp_sb_bytes:
        raise ValueError(f"Scale/bias byte mismatch for {name}: got {sb_bytes}, expected {exp_sb_bytes}")

    row_q_bytes = groups_per_row * grp_bytes
    row_sb_bytes = groups_per_row * 4
    out_cpu = torch.empty((rows, cols), dtype=torch.bfloat16)

    for r0 in range(0, rows, chunk_rows):
        rc = min(chunk_rows, rows - r0)
        raw_q = _read_exact_at(
            wf, data_off + r0 * row_q_bytes, rc * row_q_bytes, file_size, min_offset, f"{name}[q:{r0}]"
        )
        raw_sb = _read_exact_at(
            wf, sb_off + r0 * row_sb_bytes, rc * row_sb_bytes, file_size, min_offset, f"{name}[sb:{r0}]"
        )
        sb = (
            torch.frombuffer(bytearray(raw_sb), dtype=torch.uint16)
            .view(torch.bfloat16)
            .reshape(rc, groups_per_row, 2)
            .to(torch.float32)
        )
        scale = sb[:, :, 0:1]
        bias = sb[:, :, 1:2]

        if dt == "affine8_g64":
            q = torch.frombuffer(bytearray(raw_q), dtype=torch.uint8).reshape(rc, groups_per_row, 64)
        elif dt == "affine6_g64":
            packed = torch.frombuffer(bytearray(raw_q), dtype=torch.uint8).reshape(rc, groups_per_row, 48)
            lo4 = packed[:, :, :32]
            hi2 = packed[:, :, 32:48]
            lo = torch.stack((lo4 & 0x0F, (lo4 >> 4) & 0x0F), dim=-1).reshape(rc, groups_per_row, 64)
            hi = torch.stack(
                (hi2 & 0x03, (hi2 >> 2) & 0x03, (hi2 >> 4) & 0x03, (hi2 >> 6) & 0x03), dim=-1
            ).reshape(rc, groups_per_row, 64)
            q = lo | (hi << 4)
        else:  # affine4_g64
            packed = torch.frombuffer(bytearray(raw_q), dtype=torch.uint8).reshape(rc, groups_per_row, 32)
            q = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).reshape(rc, groups_per_row, 64)

        # Exact quant_spec.hpp formula: bf16_rne(float(q) * bf16_to_float(scale) + bf16_to_float(bias))
        deq_bf16 = (q.to(torch.float32) * scale + bias).to(torch.bfloat16).reshape(rc, cols)
        out_cpu[r0 : r0 + rc].copy_(deq_bf16)

    out_t = out_cpu.reshape(shape)
    if not torch.isfinite(out_t).all():
        raise ValueError(f"Non-finite values detected after dequantizing HMQ tensor: {name} ({dt})")
    return out_t.to(device=device, dtype=dtype).contiguous()


def _pack_loop_lut_dict(
    cfg_raw: dict[str, Any],
    raw_seam: torch.Tensor,
    raw_layer_cond: dict[int, torch.Tensor],
    raw_layer_agate: dict[int, torch.Tensor],
    hmq_path: Path,
    content_blake3: str,
) -> dict[str, Any]:
    n_in = int(cfg_raw["n_input_layers"])
    n_rec = int(cfg_raw["n_recurrent_layers"])
    n_tot = int(cfg_raw["num_hidden_layers"])
    k_max = int(cfg_raw["loop_conditioning_max_loops"])

    seam_lut: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
    rec_lut: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
    out_lut: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}

    for K in range(1, k_max + 1):
        for t in range(K):
            slot = K * (K - 1) // 2 + t
            seam_lut[(K, t)] = (
                raw_seam[slot, 0],
                raw_seam[slot, 1],
                raw_seam[slot, 2],
                raw_seam[slot, 3],
            )
            for l in range(n_in, n_in + n_rec):
                lc = raw_layer_cond[l]
                la = raw_layer_agate[l]
                rec_lut[(K, t, l)] = (lc[slot, 0], lc[slot, 1], lc[slot, 2], la[slot])
        for l in range(n_in + n_rec, n_tot):
            lc = raw_layer_cond[l]
            la = raw_layer_agate[l]
            out_lut[(K, l)] = (lc[K - 1, 0], lc[K - 1, 1], lc[K - 1, 2], la[K - 1])

    return {
        "seam": seam_lut,
        "rec": rec_lut,
        "out": out_lut,
        "raw_seam": raw_seam,
        "raw_layer_cond": raw_layer_cond,
        "raw_layer_agate": raw_layer_agate,
        "hmq_dir": str(hmq_path),
        "content_blake3": content_blake3,
    }


def load_packed_luts_from_hmq(
    hmq_dir: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Load authoritative precomputed BF16 loop LUTs directly from a Dory2 HMQ checkpoint.

    Reads:
      - `model.loop_seam.lut`                   [10, 4, D]
      - `model.layers.{L}.loop_cond.lut`        [10, 3, D] (L=14..37) / [4, 3, D] (L=38..51)
      - `model.layers.{L}.loop_cond.agate_lut`  [10, R]    (L=14..37) / [4, R]    (L=38..51)

    Returns the exact `loop_cond_lut` dictionary layout used by `Dory2ForCausalLM`.
    """
    hmq_path = Path(hmq_dir)
    manifest, weights_path, file_size, _, _ = _validate_hmq_manifest(hmq_path)
    cfg = manifest["config"]
    n_in = int(cfg["n_input_layers"])
    n_rec = int(cfg["n_recurrent_layers"])
    n_tot = int(cfg["num_hidden_layers"])
    D = int(cfg["hidden_size"])
    R = int(cfg["loop_adapter_rank"])
    k_max = int(cfg["loop_conditioning_max_loops"])
    rec_slots = k_max * (k_max + 1) // 2

    entries = {t["name"]: t for t in manifest["tensors"]}
    dev = torch.device(device)

    with open(weights_path, "rb") as wf:
        def read_bf16_tensor(name: str, expected_shape: list[int]) -> torch.Tensor:
            if name not in entries:
                raise KeyError(f"Missing required Dory2 LUT tensor in HMQ manifest: {name}")
            e = entries[name]
            if e["dtype"] != "bf16":
                raise ValueError(f"Expected bf16 dtype for {name}, got {e['dtype']!r}")
            if e["file"] != "weights.hmq":
                raise ValueError(f"Expected weights.hmq backing for {name}, got {e['file']!r}")
            if list(e["shape"]) != expected_shape:
                raise ValueError(f"Shape mismatch for {name}: got {e['shape']}, expected {expected_shape}")
            return _dequantize_hmq_entry_to_tensor(wf, file_size, 64, e, dev, dtype)

        raw_seam = read_bf16_tensor("model.loop_seam.lut", [rec_slots, 4, D])
        raw_layer_cond: dict[int, torch.Tensor] = {}
        raw_layer_agate: dict[int, torch.Tensor] = {}

        for l in range(n_in, n_in + n_rec):
            raw_layer_cond[l] = read_bf16_tensor(f"model.layers.{l}.loop_cond.lut", [rec_slots, 3, D])
            raw_layer_agate[l] = read_bf16_tensor(f"model.layers.{l}.loop_cond.agate_lut", [rec_slots, R])
        for l in range(n_in + n_rec, n_tot):
            raw_layer_cond[l] = read_bf16_tensor(f"model.layers.{l}.loop_cond.lut", [k_max, 3, D])
            raw_layer_agate[l] = read_bf16_tensor(f"model.layers.{l}.loop_cond.agate_lut", [k_max, R])

    return _pack_loop_lut_dict(
        cfg, raw_seam, raw_layer_cond, raw_layer_agate, hmq_path, str(manifest.get("content_blake3", ""))
    )


def _expected_dory2_non_lut_weight_keys(cfg: "Dory2Config") -> set[str]:
    keys: set[str] = {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm_f.weight",
        "model.loop_seam.entry_norm.weight",
        "model.state_update.proj.weight",
        "model.state_update.proj.bias",
        "model.state_update.base_alpha_raw",
    }
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}"
        keys.add(f"{p}.norm.weight")
        lt = cfg.layer_types[l]
        if lt == "linear_attention":
            keys.update({
                f"{p}.mixer.v_proj.weight",
                f"{p}.mixer.k_proj.weight",
                f"{p}.mixer.q_proj.weight",
                f"{p}.mixer.z_proj.weight",
                f"{p}.mixer.a_proj.weight",
                f"{p}.mixer.b_proj.weight",
                f"{p}.mixer.conv1d.weight",
                f"{p}.mixer.A_log",
                f"{p}.mixer.dt_bias",
                f"{p}.mixer.norm.weight",
                f"{p}.mixer.out_proj.weight",
            })
        elif lt == "full_attention":
            keys.update({
                f"{p}.mixer.q_proj.weight",
                f"{p}.mixer.k_proj.weight",
                f"{p}.mixer.v_proj.weight",
                f"{p}.mixer.o_proj.weight",
            })
        elif lt == "mlp":
            keys.update({
                f"{p}.mixer.up_proj.weight",
                f"{p}.mixer.down_proj.weight",
            })
        else:
            raise ValueError(f"Unknown layer_type {lt!r} at layer {l}")
        if l >= cfg.n_input_layers:
            keys.add(f"{p}.loop_conditioning.down_proj.weight")
            keys.add(f"{p}.loop_conditioning.up_proj.weight")
    return keys


def load_weights_and_luts_from_hmq(
    hmq_dir: str | Path,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16,
) -> tuple["Dory2Config", dict[str, torch.Tensor], dict[str, Any], dict[str, Any]]:
    """Load ALL model weights and packed BF16 loop LUTs directly from a Dory2 HMQ checkpoint.

    Dequantizes `AFFINE8_G64`, `AFFINE6_G64`, `AFFINE4_G64`, and `BF16` tensors into `dtype`
    (BF16) using HeavyMetal's exact `quant_spec.hpp` formulas, unfusing:
      - `vkqz_proj` -> `v_proj`, `k_proj`, `q_proj`, `z_proj`
      - `kqz_proj`  -> `k_proj`, `q_proj`, `z_proj` (alongside standalone `v_proj` in `6b8b_v6`)
      - `ab_proj`   -> `a_proj`, `b_proj`
      - `qkv_proj`  -> `q_proj`, `k_proj`, `v_proj`
      - squeezed `conv1d.weight` `[D_conv, 4]` -> `[D_conv, 1, 4]`
      - precomputed `loop_seam.lut`, `loop_cond.lut`, `loop_cond.agate_lut` -> `loop_cond_lut`
    """
    hmq_path = Path(hmq_dir)
    manifest, weights_path, weights_size, embed_path, embed_size = _validate_hmq_manifest(hmq_path)
    cfg_raw = manifest["config"]
    cfg = Dory2Config.from_dict(cfg_raw)
    dev = torch.device(device)

    n_in = cfg.n_input_layers
    n_rec = cfg.n_recurrent_layers
    n_tot = cfg.num_hidden_layers
    D = cfg.hidden_size
    R = cfg.loop_adapter_rank
    k_max = cfg.loop_conditioning_max_loops
    rec_slots = k_max * (k_max + 1) // 2

    weights: dict[str, torch.Tensor] = {}
    raw_seam: torch.Tensor | None = None
    raw_layer_cond: dict[int, torch.Tensor] = {}
    raw_layer_agate: dict[int, torch.Tensor] = {}
    dtype_counts: dict[str, int] = {}

    ef = open(embed_path, "rb") if embed_path is not None else None
    try:
        with open(weights_path, "rb") as wf:
            for entry in manifest["tensors"]:
                name = str(entry["name"])
                role = str(entry.get("role", ""))
                src_file = str(entry["file"])
                dt = str(entry["dtype"])
                dtype_counts[dt] = dtype_counts.get(dt, 0) + 1

                if src_file == "weights.hmq":
                    fh, fsz, min_off = wf, weights_size, 64
                elif src_file == "embed.bin":
                    if ef is None:
                        raise FileNotFoundError(f"Tensor {name} references embed.bin which is missing")
                    fh, fsz, min_off = ef, embed_size, 0
                else:
                    raise ValueError(f"Unsupported HMQ backing file {src_file!r} for {name}")

                t = _dequantize_hmq_entry_to_tensor(fh, fsz, min_off, entry, dev, dtype)

                if role == "loop_lut" or name == "model.loop_seam.lut" or name.endswith(".loop_cond.lut") or name.endswith(".loop_cond.agate_lut"):
                    if name == "model.loop_seam.lut":
                        if list(t.shape) != [rec_slots, 4, D]:
                            raise ValueError(f"Unexpected shape for {name}: {list(t.shape)}")
                        raw_seam = t
                    elif name.endswith(".loop_cond.lut"):
                        l_idx = int(name.split(".")[2])
                        exp_slots = rec_slots if l_idx < n_in + n_rec else k_max
                        if list(t.shape) != [exp_slots, 3, D]:
                            raise ValueError(f"Unexpected shape for {name}: {list(t.shape)}")
                        raw_layer_cond[l_idx] = t
                    elif name.endswith(".loop_cond.agate_lut"):
                        l_idx = int(name.split(".")[2])
                        exp_slots = rec_slots if l_idx < n_in + n_rec else k_max
                        if list(t.shape) != [exp_slots, R]:
                            raise ValueError(f"Unexpected shape for {name}: {list(t.shape)}")
                        raw_layer_agate[l_idx] = t
                    else:
                        raise ValueError(f"Unknown Dory2 loop_lut tensor: {name}")
                    continue

                splits = entry.get("splits")
                if splits:
                    total_dim0 = sum(int(sp["dim0"]) for sp in splits)
                    if total_dim0 != int(t.shape[0]):
                        raise ValueError(
                            f"Split dim0 sum {total_dim0} != tensor shape[0] {t.shape[0]} for {name}"
                        )
                    off0 = 0
                    for sp in splits:
                        sp_name = str(sp["name"])
                        sp_n = int(sp["dim0"])
                        weights[sp_name] = t[off0 : off0 + sp_n].contiguous()
                        off0 += sp_n
                    continue

                if name.endswith(".mixer.conv1d.weight") and t.ndim == 2:
                    t = t.unsqueeze(1).contiguous()

                weights[name] = t
    finally:
        if ef is not None:
            ef.close()

    # Hard invariant: verify 100% of expected weights and LUTs were loaded
    if raw_seam is None:
        raise KeyError("Missing model.loop_seam.lut in HMQ checkpoint")
    for l in range(n_in, n_tot):
        if l not in raw_layer_cond:
            raise KeyError(f"Missing model.layers.{l}.loop_cond.lut in HMQ checkpoint")
        if l not in raw_layer_agate:
            raise KeyError(f"Missing model.layers.{l}.loop_cond.agate_lut in HMQ checkpoint")

    expected_keys = _expected_dory2_non_lut_weight_keys(cfg)
    missing_keys = sorted(expected_keys - set(weights.keys()))
    extra_keys = sorted(set(weights.keys()) - expected_keys)
    if missing_keys:
        raise KeyError(
            f"HMQ checkpoint {hmq_path} missing {len(missing_keys)} required weight(s): {missing_keys[:8]}"
        )
    if extra_keys:
        raise ValueError(
            f"HMQ checkpoint {hmq_path} produced {len(extra_keys)} unexpected weight(s): {extra_keys[:8]}"
        )

    lut = _pack_loop_lut_dict(
        cfg_raw, raw_seam, raw_layer_cond, raw_layer_agate, hmq_path, str(manifest.get("content_blake3", ""))
    )
    lut["dtype_counts"] = dtype_counts
    return cfg, weights, lut, manifest


@dataclass
class Dory2Config:
    vocab_size: int = 131072
    hidden_size: int = 3072
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    bos_token_id: int = 1
    eos_token_id: int = 11
    pad_token_id: int = 11
    num_hidden_layers: int = 52
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    layer_types: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Dory2Config":
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})

    @classmethod
    def from_json(cls, path: Path) -> "Dory2Config":
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @property
    def linear_v_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim  # 3072

    @property
    def linear_k_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim  # 512

    @property
    def linear_conv_dim(self) -> int:
        m = self.linear_num_householder
        return m * self.linear_v_dim + (m + 1) * self.linear_k_dim  # 11264


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def quantize_q8_0_g64_kv(x: torch.Tensor) -> torch.Tensor:
    """Exact HeavyMetal symmetric Q8_0 g=64 KV cache quantization (engine6_bailing_mla_w5.metal).

    x: [B, H_kv, T, head_dim] where head_dim % 64 == 0.
    s = fp16(min(max_abs / 127.0, 65504.0))
    q = clamp(round(x / s), -127, 127)
    x_deq = (q * s).to(x.dtype)
    """
    orig_dtype = x.dtype
    *lead, D = x.shape
    assert D % 64 == 0
    xg = x.float().reshape(*lead, D // 64, 64)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    s_fp16 = (amax * (1.0 / 127.0)).clamp_max(65504.0).to(torch.float16)
    s = s_fp16.float()
    inv_s = torch.where(s > 0.0, 1.0 / s, torch.zeros_like(s))
    q = torch.round(xg * inv_s).clamp(-127.0, 127.0)
    return (q * s).reshape(*lead, D).to(orig_dtype)


def _inv_unit_lower_tri(A_strict: torch.Tensor) -> torch.Tensor:
    """Exact recursive 2x2 block inversion of (I + A_strict) for power-of-2 C on MPS/CUDA/CPU."""
    C = A_strict.shape[-1]
    lead = A_strict.shape[:-2]
    T_cur = torch.ones(*lead, C, 1, 1, device=A_strict.device, dtype=A_strict.dtype)
    m = 1
    while m < C:
        nb = C // (2 * m)
        A_diag = (
            A_strict.reshape(*lead, nb, 2 * m, nb, 2 * m)
            .diagonal(dim1=-4, dim2=-2)
            .movedim(-1, -3)
        )
        L21 = A_diag[..., m:, :m]
        T_pair = T_cur.reshape(*lead, nb, 2, m, m)
        T11 = T_pair[..., 0, :, :]
        T22 = T_pair[..., 1, :, :]
        T21 = -(T22 @ (L21 @ T11))
        Z = torch.zeros_like(T11)
        T_cur = torch.cat(
            [torch.cat([T11, Z], dim=-1), torch.cat([T21, T22], dim=-1)], dim=-2
        )
        m *= 2
    return T_cur.squeeze(-3)


def gdp_recurrence_sequential(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact sequential 3-step Gated DeltaProduct recurrence in FP32.

    Shapes:
      q:     [B, T, H_K, d_K]     (L2-normed and scaled by 1/sqrt(d_K))
      k:     [B, T, M, H_K, d_K]  (L2-normed)
      v:     [B, T, M, H_V, d_V]
      beta:  [B, T, M, H_V]
      g:     [B, T, H_V]          (<= 0)
      state: [B, H_V, d_V, d_K]   (FP32)
    Returns:
      out:   [B, T, H_V, d_V]     (FP32)
      state: [B, H_V, d_V, d_K]   (FP32)
    """
    B, T, M, HV, dV = v.shape
    HK, dK = q.shape[2], q.shape[3]
    rep = HV // HK
    if state is None:
        S = torch.zeros(B, HV, dV, dK, device=q.device, dtype=torch.float32)
    else:
        S = state.float().clone()

    q_exp = q.float().repeat_interleave(rep, dim=2)
    k_exp = k.float().repeat_interleave(rep, dim=3)
    v_f = v.float()
    beta_f = beta.float()
    g_f = g.float()

    outs = []
    for t in range(T):
        S = S * torch.exp(g_f[:, t]).unsqueeze(-1).unsqueeze(-1)
        for s in range(M):
            ks = k_exp[:, t, s]  # [B, HV, dK]
            vs = v_f[:, t, s]  # [B, HV, dV]
            bs = beta_f[:, t, s].unsqueeze(-1)  # [B, HV, 1]
            Sk = torch.matmul(S, ks.unsqueeze(-1)).squeeze(-1)  # [B, HV, dV]
            delta = bs * (vs - Sk)
            S = S + delta.unsqueeze(-1) * ks.unsqueeze(-2)
        ot = torch.matmul(S, q_exp[:, t].unsqueeze(-1)).squeeze(-1)  # [B, HV, dV]
        outs.append(ot)
    return torch.stack(outs, dim=1), S


def gdp_recurrence_chunked_wy(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    state: torch.Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Algebraically exact Chunked WY Gated DeltaProduct recurrence in FP32.

    Matches `gdp_recurrence_sequential` to ~1e-6 FP32 while running ~20x faster on MPS.
    """
    B, T, M, HV, dV = v.shape
    HK, dK = q.shape[2], q.shape[3]
    rep = HV // HK
    T_virt = T * M
    C = chunk_size
    pad = (C - (T_virt % C)) % C
    n_chunks = (T_virt + pad) // C

    k_v = k.float().permute(0, 3, 1, 2, 4).reshape(B, HK, T_virt, dK)
    v_v = v.float().permute(0, 3, 1, 2, 4).reshape(B, HV, T_virt, dV)
    beta_v = beta.float().permute(0, 3, 1, 2).reshape(B, HV, T_virt)

    g_v = torch.zeros(B, HV, T, M, device=q.device, dtype=torch.float32)
    g_v[:, :, :, 0] = g.float().permute(0, 2, 1)
    g_v = g_v.reshape(B, HV, T_virt)

    q_v = torch.zeros(B, HK, T, M, dK, device=q.device, dtype=torch.float32)
    q_v[:, :, :, M - 1, :] = q.float().permute(0, 2, 1, 3)
    q_v = q_v.reshape(B, HK, T_virt, dK)

    if pad > 0:
        k_v = F.pad(k_v, (0, 0, 0, pad))
        v_v = F.pad(v_v, (0, 0, 0, pad))
        beta_v = F.pad(beta_v, (0, pad))
        g_v = F.pad(g_v, (0, pad))
        q_v = F.pad(q_v, (0, 0, 0, pad))

    k_c = k_v.reshape(B, HK, n_chunks, C, dK)
    q_c = q_v.reshape(B, HK, n_chunks, C, dK)
    v_c = v_v.reshape(B, HV, n_chunks, C, dV)
    beta_c = beta_v.reshape(B, HV, n_chunks, C)
    g_c = g_v.reshape(B, HV, n_chunks, C)

    G_c = g_c.cumsum(dim=-1)
    mask_strict = torch.tril(
        torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1
    )
    mask_causal = torch.tril(
        torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0
    )

    kk = (k_c @ k_c.transpose(-1, -2)).repeat_interleave(rep, dim=1)
    qk = (q_c @ k_c.transpose(-1, -2)).repeat_interleave(rep, dim=1)

    diff_G = (G_c.unsqueeze(-1) - G_c.unsqueeze(-2)).clamp(max=0.0)
    exp_diff = torch.exp(diff_G)

    A = (beta_c.unsqueeze(-1) * exp_diff * kk).masked_fill(~mask_strict, 0.0)
    T_inv = _inv_unit_lower_tri(A)

    exp_G = torch.exp(G_c)
    k_c_exp = k_c.repeat_interleave(rep, dim=1)
    q_c_exp = q_c.repeat_interleave(rep, dim=1)

    U = T_inv @ (beta_c.unsqueeze(-1) * v_c)
    W = T_inv @ ((beta_c * exp_G).unsqueeze(-1) * k_c_exp)

    M_attn = (exp_diff * qk).masked_fill(~mask_causal, 0.0)
    Q_scaled = exp_G.unsqueeze(-1) * q_c_exp
    G_end = G_c[:, :, :, -1]
    decay_end = torch.exp(G_end)
    K_decay = (
        torch.exp((G_end.unsqueeze(-1) - G_c).clamp(max=0.0)).unsqueeze(-1) * k_c_exp
    )

    # Keep transposed state H = S^T: [B, HV, dK, dV]
    if state is None:
        H = torch.zeros(B, HV, dK, dV, device=q.device, dtype=torch.float32)
    else:
        H = state.float().transpose(-1, -2).clone()

    out_chunks = []
    for c in range(n_chunks):
        Delta = U[:, :, c] - W[:, :, c] @ H
        O_c = Q_scaled[:, :, c] @ H + M_attn[:, :, c] @ Delta
        out_chunks.append(O_c)
        H = (
            decay_end[:, :, c].unsqueeze(-1).unsqueeze(-1) * H
            + K_decay[:, :, c].transpose(-1, -2) @ Delta
        )

    O_virt = torch.cat(out_chunks, dim=2)[:, :, :T_virt, :]
    O_real = (
        O_virt.reshape(B, HV, T, M, dV)[:, :, :, M - 1, :]
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    return O_real, H.transpose(-1, -2).contiguous()


class Dory2Cache:
    """KV + GDP SSM + Conv1d state cache supporting `per_loop` and `last_loop` modes."""

    def __init__(
        self,
        cfg: Dory2Config,
        batch_size: int,
        max_seq_len: int,
        num_loops: int,
        kv_cache_mode: str = "per_loop",
        device: torch.device | str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        kv_quant: str | None = None,
    ) -> None:
        if kv_cache_mode not in ("per_loop", "last_loop"):
            raise ValueError(f"Unsupported kv_cache_mode: {kv_cache_mode!r}")
        if kv_quant not in (None, "q8_0_g64"):
            raise ValueError(f"Unsupported kv_quant: {kv_quant!r}")
        if not (1 <= num_loops <= cfg.loop_conditioning_max_loops):
            raise ValueError(f"num_loops={num_loops} out of range [1, {cfg.loop_conditioning_max_loops}]")
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len
        self.num_loops = num_loops
        self.kv_cache_mode = kv_cache_mode
        self.device = torch.device(device)
        self.dtype = dtype
        self.kv_quant = kv_quant
        self.seq_len = 0

        self.kv: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self.ssm: dict[tuple[int, int], torch.Tensor] = {}
        self.conv: dict[tuple[int, int], torch.Tensor] = {}

    @property
    def kv_mode(self) -> str:
        return self.kv_cache_mode

    def kv_slot(self, layer_idx: int, loop_idx: int) -> tuple[int, int]:
        is_rec = (
            self.cfg.n_input_layers
            <= layer_idx
            < self.cfg.n_input_layers + self.cfg.n_recurrent_layers
        )
        if is_rec and self.kv_cache_mode == "last_loop":
            return (layer_idx, 0)
        return (layer_idx, loop_idx)

    def update_and_get_kv(
        self,
        layer_idx: int,
        loop_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write K, V at [seq_len : seq_len + T] and return [0 : seq_len + T]."""
        key = self.kv_slot(layer_idx, loop_idx)
        B, H, T, D = k.shape
        pos = self.seq_len
        end = pos + T
        if end > self.max_seq_len:
            raise ValueError(f"Cache overflow: {end} > max_seq_len={self.max_seq_len}")
        if key not in self.kv:
            k_buf = torch.empty(
                B, H, self.max_seq_len, D, device=self.device, dtype=self.dtype
            )
            v_buf = torch.empty(
                B, H, self.max_seq_len, D, device=self.device, dtype=self.dtype
            )
            self.kv[key] = (k_buf, v_buf)
        k_buf, v_buf = self.kv[key]
        if self.kv_quant == "q8_0_g64":
            k = quantize_q8_0_g64_kv(k)
            v = quantize_q8_0_g64_kv(v)
        k_buf[:, :, pos:end, :] = k
        v_buf[:, :, pos:end, :] = v
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def get_gdp_state(
        self, layer_idx: int, loop_idx: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        # GDP SSM and conv states are ALWAYS per-loop in BOTH per_loop and last_loop modes!
        key = (layer_idx, loop_idx)
        return self.ssm.get(key, None), self.conv.get(key, None)

    def set_gdp_state(
        self,
        layer_idx: int,
        loop_idx: int,
        ssm: torch.Tensor,
        conv: torch.Tensor,
    ) -> None:
        key = (layer_idx, loop_idx)
        self.ssm[key] = ssm
        self.conv[key] = conv


class Dory2ForCausalLM:
    """Exact, clean PyTorch BF16 reference implementation of NVIDIA Dory 2.0 4B."""

    def __init__(
        self,
        cfg: Dory2Config,
        weights: dict[str, torch.Tensor],
        device: torch.device | str = "mps",
        dtype: torch.dtype = torch.bfloat16,
        build_lut: bool = True,
        hmq_dir: str | Path | None = None,
        loop_cond_lut: dict[str, Any] | None = None,
        hmq_quant_mode: str | None = None,
        hmq_weights_loaded: bool = False,
        hmq_manifest: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.dtype = dtype
        self.weights = weights  # flat dict mapping exact checkpoint tensor names -> device tensors
        self.loop_cond_lut: dict[str, Any] = {}
        self.hmq_dir: str | None = str(Path(hmq_dir)) if hmq_dir is not None else None
        self.hmq_content_blake3: str | None = None
        self.hmq_quant_mode: str | None = hmq_quant_mode
        self.hmq_weights_loaded: bool = hmq_weights_loaded
        self.hmq_manifest: dict[str, Any] | None = hmq_manifest
        if loop_cond_lut is not None:
            self.loop_cond_lut = loop_cond_lut
            self.hmq_dir = loop_cond_lut.get("hmq_dir") or self.hmq_dir
            self.hmq_content_blake3 = loop_cond_lut.get("content_blake3") or None
        elif hmq_dir is not None:
            self.load_luts_from_hmq(hmq_dir)
        elif build_lut:
            self.build_loop_cond_lut()

    @classmethod
    def from_hmq(
        cls,
        hmq_dir: str | Path,
        device: str | torch.device = "mps",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "Dory2ForCausalLM":
        """Load ALL weights and packed BF16 loop LUTs directly from an HMQ checkpoint."""
        dev = torch.device(device)
        cfg, weights, lut, manifest = load_weights_and_luts_from_hmq(
            hmq_dir, device=dev, dtype=dtype
        )
        return cls(
            cfg=cfg,
            weights=weights,
            device=dev,
            dtype=dtype,
            build_lut=False,
            hmq_dir=hmq_dir,
            loop_cond_lut=lut,
            hmq_quant_mode=str(manifest.get("quant_mode", "unknown")),
            hmq_weights_loaded=True,
            hmq_manifest=manifest,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str | torch.device = "mps",
        dtype: torch.dtype = torch.bfloat16,
        build_lut: bool = True,
        hmq_dir: str | Path | None = None,
        hmq_weights: bool = False,
    ) -> "Dory2ForCausalLM":
        if hmq_weights:
            if hmq_dir is None:
                raise ValueError("hmq_weights=True requires hmq_dir to be specified")
            return cls.from_hmq(hmq_dir, device=device, dtype=dtype)
        model_dir = Path(model_dir)
        cfg = Dory2Config.from_json(model_dir / "config.json")
        dev = torch.device(device)
        weights = cls.load_weights_dict(model_dir, device=dev, dtype=dtype)
        return cls(cfg, weights, device=dev, dtype=dtype, build_lut=build_lut, hmq_dir=hmq_dir)

    @torch.no_grad()
    def load_luts_from_hmq(self, hmq_dir: str | Path) -> dict[str, Any]:
        """Replace `self.loop_cond_lut` with the exact packed BF16 LUTs from an HMQ checkpoint."""
        lut = load_packed_luts_from_hmq(hmq_dir, device=self.device, dtype=self.dtype)
        self.loop_cond_lut = lut
        self.hmq_dir = lut["hmq_dir"]
        self.hmq_content_blake3 = lut.get("content_blake3") or None
        return lut

    @staticmethod
    def load_weights_dict(
        model_dir: str | Path,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> dict[str, torch.Tensor]:
        model_dir = Path(model_dir)
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        wm: dict[str, str] = idx["weight_map"]
        by_shard: dict[str, list[str]] = {}
        for k, shard in wm.items():
            by_shard.setdefault(shard, []).append(k)
        dev = torch.device(device)
        weights: dict[str, torch.Tensor] = {}
        for shard, keys in sorted(by_shard.items()):
            with safe_open(str(model_dir / shard), framework="pt", device="cpu") as f:
                for k in keys:
                    t = f.get_tensor(k)
                    if t.dtype != dtype:
                        t = t.to(dtype)
                    weights[k] = t.to(dev) if dev.type != "cpu" else t
        return weights

    # ------------------------------------------------------------------
    # Loop Conditioning (strict_bf16_cond matching vLLM) & Precomputed LUT
    # ------------------------------------------------------------------
    def _sinusoidal_embed(self, v: float) -> torch.Tensor:
        half = self.cfg.loop_conditioning_hidden_size // 2  # 128
        j = torch.arange(half, device=self.device, dtype=torch.float32)
        omega = torch.exp(-math.log(100.0) * j / float(half))
        theta = 100.0 * float(v) * omega
        phi = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1)
        return phi.to(self.dtype)

    def compute_cond_vec(self, progress: float, budget: float) -> torch.Tensor:
        e = torch.cat([self._sinusoidal_embed(progress), self._sinusoidal_embed(budget)], dim=-1)
        w = self.weights
        h = F.linear(
            e,
            w["model.loop_conditioner.mlp.0.weight"],
            w["model.loop_conditioner.mlp.0.bias"],
        )
        h = F.silu(h)
        c = F.linear(
            h,
            w["model.loop_conditioner.mlp.2.weight"],
            w["model.loop_conditioner.mlp.2.bias"],
        )
        return c

    def compute_seam_cond(
        self, c: torch.Tensor, loop_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.weights
        entry_scale = 1.0 + F.linear(
            c, w["model.loop_seam.entry_gamma.weight"], w["model.loop_seam.entry_gamma.bias"]
        )
        entry_shift = F.linear(
            c, w["model.loop_seam.entry_beta.weight"], w["model.loop_seam.entry_beta.bias"]
        )
        input_mix = F.linear(
            c, w["model.loop_seam.input_mix.weight"], w["model.loop_seam.input_mix.bias"]
        )
        prior = 1.0 if loop_idx == 0 else 0.0
        exit_gate = prior + F.linear(
            c, w["model.loop_seam.exit_gate.weight"], w["model.loop_seam.exit_gate.bias"]
        )
        return entry_scale, entry_shift, input_mix, exit_gate

    def compute_layer_cond(
        self, layer_idx: int, c: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        w = self.weights
        p = f"model.layers.{layer_idx}.loop_conditioning"
        scale = 1.0 + F.linear(c, w[f"{p}.gamma_head.weight"], w[f"{p}.gamma_head.bias"])
        shift = F.linear(c, w[f"{p}.beta_head.weight"], w[f"{p}.beta_head.bias"])
        gate = 1.0 + F.linear(c, w[f"{p}.gate_head.weight"], w[f"{p}.gate_head.bias"])
        agate = F.linear(c, w[f"{p}.adapter_gate.weight"], w[f"{p}.adapter_gate.bias"])
        return scale, shift, gate, agate

    @torch.no_grad()
    def build_loop_cond_lut(self) -> None:
        """Precompute exact strict_bf16_cond FiLM/seam vectors for all K in 1..4."""
        k_max = self.cfg.loop_conditioning_max_loops
        n_in = self.cfg.n_input_layers
        n_rec = self.cfg.n_recurrent_layers
        n_tot = self.cfg.num_hidden_layers

        seam_lut: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        rec_lut: dict[tuple[int, int, int], tuple[torch.Tensor, ...]] = {}
        out_lut: dict[tuple[int, int], tuple[torch.Tensor, ...]] = {}
        c_lut: dict[tuple[int, int], torch.Tensor] = {}

        for K in range(1, k_max + 1):
            budget = min(K, k_max) / float(k_max)
            for t in range(K):
                progress = (t + 1) / float(K)
                c_t = self.compute_cond_vec(progress, budget)
                c_lut[(K, t)] = c_t
                seam_lut[(K, t)] = self.compute_seam_cond(c_t, t)
                for l in range(n_in, n_in + n_rec):
                    rec_lut[(K, t, l)] = self.compute_layer_cond(l, c_t)
            c_out = self.compute_cond_vec(1.0, budget)
            for l in range(n_in + n_rec, n_tot):
                out_lut[(K, l)] = self.compute_layer_cond(l, c_out)

        self.loop_cond_lut = {
            "c": c_lut,
            "seam": seam_lut,
            "rec": rec_lut,
            "out": out_lut,
        }

    # ------------------------------------------------------------------
    # Linear wrapper supporting optional activation quantization hook
    # ------------------------------------------------------------------
    def _linear(
        self,
        x: torch.Tensor,
        weight_key: str,
        bias_key: str | None = None,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if act_quant_fn is not None:
            x = act_quant_fn(x, weight_key)
        b = self.weights[bias_key] if bias_key is not None else None
        return F.linear(x, self.weights[weight_key], b)

    # ------------------------------------------------------------------
    # Layer Mixers
    # ------------------------------------------------------------------
    def _forward_gdp(
        self,
        y: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        cache: Dory2Cache | None,
        force_sequential_gdp: bool,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None,
        layer_emit: Callable[[str, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        w = self.weights
        p = f"model.layers.{layer_idx}.mixer"
        B, T, _ = y.shape
        M = cfg.linear_num_householder  # 3
        HV, dV = cfg.linear_num_value_heads, cfg.linear_value_head_dim  # 96, 32
        HK, dK = cfg.linear_num_key_heads, cfg.linear_key_head_dim  # 8, 64

        z = self._linear(y, f"{p}.z_proj.weight", None, act_quant_fn)
        v_raw = self._linear(y, f"{p}.v_proj.weight", None, act_quant_fn)
        k_raw = self._linear(y, f"{p}.k_proj.weight", None, act_quant_fn)
        q_raw = self._linear(y, f"{p}.q_proj.weight", None, act_quant_fn)
        b_raw = self._linear(y, f"{p}.b_proj.weight", None, act_quant_fn)
        a_raw = self._linear(y, f"{p}.a_proj.weight", None, act_quant_fn)

        if layer_emit is not None:
            layer_emit("post_vkqz", torch.cat([v_raw, k_raw, q_raw, z], dim=-1))
            layer_emit("post_ab", torch.cat([a_raw, b_raw], dim=-1))

        # Causal depthwise conv1d in exact channel order [v | k | q]
        u_conv = torch.cat([v_raw, k_raw, q_raw], dim=-1)  # [B, T, 11264]
        u_t = u_conv.transpose(1, 2)  # [B, 11264, T]

        ssm_state, conv_state = (
            cache.get_gdp_state(layer_idx, loop_idx) if cache is not None else (None, None)
        )
        if conv_state is None:
            conv_state = torch.zeros(
                B, cfg.linear_conv_dim, cfg.linear_conv_kernel_dim - 1,
                device=y.device, dtype=y.dtype,
            )
        u_cat = torch.cat([conv_state, u_t], dim=-1)  # [B, 11264, 3 + T]
        new_conv_state = u_cat[:, :, -(cfg.linear_conv_kernel_dim - 1):].contiguous()

        conv_out = F.conv1d(
            u_cat, w[f"{p}.conv1d.weight"], bias=None, padding=0, groups=cfg.linear_conv_dim
        )
        u_hat = F.silu(conv_out.transpose(1, 2))  # [B, T, 11264]
        if layer_emit is not None:
            layer_emit("post_conv_silu", u_hat)

        # Step-major split
        v_dim_tot = M * cfg.linear_v_dim  # 9216
        k_dim_tot = M * cfg.linear_k_dim  # 1536
        V = u_hat[..., :v_dim_tot].view(B, T, M, HV, dV)
        K = u_hat[..., v_dim_tot : v_dim_tot + k_dim_tot].view(B, T, M, HK, dK)
        Q = u_hat[..., v_dim_tot + k_dim_tot :].view(B, T, HK, dK)

        # L2 normalization (FP32, eps=1e-6) + Q scaling 1/sqrt(d_K)
        Kf = K.float()
        Qf = Q.float()
        K_hat = Kf * torch.rsqrt(Kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        Q_tilde = Qf * torch.rsqrt(Qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6) * (1.0 / math.sqrt(float(dK)))

        # Write strengths beta and log-decay g (FP32)
        beta = torch.sigmoid(b_raw.float()).view(B, T, M, HV)
        A_log = w[f"{p}.A_log"].float()
        dt_bias = w[f"{p}.dt_bias"].float()
        g = -torch.exp(A_log) * F.softplus(a_raw.float() + dt_bias)

        # Exact 3-step GDP recurrence
        if force_sequential_gdp or T <= 4:
            o, new_ssm_state = gdp_recurrence_sequential(Q_tilde, K_hat, V, beta, g, ssm_state)
        else:
            o, new_ssm_state = gdp_recurrence_chunked_wy(Q_tilde, K_hat, V, beta, g, ssm_state, chunk_size=64)

        if cache is not None:
            cache.set_gdp_state(layer_idx, loop_idx, new_ssm_state, new_conv_state)

        # Gated Grouped RMSNorm (norm_before_gate = False! 8 groups of 384)
        o_flat = o.reshape(B, T, cfg.linear_v_dim)
        if layer_emit is not None:
            layer_emit("post_gdp_out", o_flat)
        m = o_flat * F.silu(z.float())
        m_g = m.view(B, T, HK, cfg.linear_v_dim // HK)
        inv_rms = torch.rsqrt(m_g.pow(2).mean(dim=-1, keepdim=True) + cfg.rms_norm_eps)
        m_hat = (m_g * inv_rms).reshape(B, T, cfg.linear_v_dim)
        normed = (m_hat * w[f"{p}.norm.weight"].float()).to(y.dtype)
        if layer_emit is not None:
            layer_emit("post_gdp_gnorm", normed)

        return self._linear(normed, f"{p}.out_proj.weight", None, act_quant_fn)

    def _forward_attn(
        self,
        y: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        cache: Dory2Cache | None,
        kv_quant: str | None,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None,
        layer_emit: Callable[[str, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        p = f"model.layers.{layer_idx}.mixer"
        B, T, _ = y.shape
        Hq, Hkv, D = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim

        q = self._linear(y, f"{p}.q_proj.weight", None, act_quant_fn).view(B, T, Hq, D).transpose(1, 2)
        k = self._linear(y, f"{p}.k_proj.weight", None, act_quant_fn).view(B, T, Hkv, D).transpose(1, 2)
        v = self._linear(y, f"{p}.v_proj.weight", None, act_quant_fn).view(B, T, Hkv, D).transpose(1, 2)

        if cache is not None:
            past_len = cache.seq_len
            k_all, v_all = cache.update_and_get_kv(layer_idx, loop_idx, k, v)
        else:
            past_len = 0
            if kv_quant == "q8_0_g64":
                k = quantize_q8_0_g64_kv(k)
                v = quantize_q8_0_g64_kv(v)
            k_all, v_all = k, v

        total_len = past_len + T
        if T == 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, is_causal=False, enable_gqa=True
            )
        elif past_len == 0:
            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, is_causal=True, enable_gqa=True
            )
        else:
            q_pos = past_len + torch.arange(T, device=y.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=y.device).unsqueeze(0)
            attn_mask = k_pos <= q_pos
            attn_out = F.scaled_dot_product_attention(
                q, k_all, v_all, attn_mask=attn_mask, enable_gqa=True
            )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, Hq * D)
        out = self._linear(attn_out, f"{p}.o_proj.weight", None, act_quant_fn)
        if layer_emit is not None:
            layer_emit("post_gqa_out", out)
        return out

    def _forward_mlp(
        self,
        y: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None,
        relu2_hook: Callable[[int, int, torch.Tensor], None] | None,
        layer_emit: Callable[[str, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        p = f"model.layers.{layer_idx}.mixer"
        h = self._linear(y, f"{p}.up_proj.weight", None, act_quant_fn)
        h = F.relu(h).pow(2)
        if relu2_hook is not None:
            relu2_hook(layer_idx, loop_idx, h)
        if layer_emit is not None:
            layer_emit("post_mlp_up_relu2", h)
        out = self._linear(h, f"{p}.down_proj.weight", None, act_quant_fn)
        if layer_emit is not None:
            layer_emit("post_mlp_out", out)
        return out

    def _forward_decoder_layer(
        self,
        x: torch.Tensor,
        layer_idx: int,
        loop_idx: int,
        layer_cond: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None,
        cache: Dory2Cache | None,
        kv_quant: str | None,
        force_sequential_gdp: bool,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None,
        emit_fn: Callable[[str, torch.Tensor], None] | None,
        relu2_hook: Callable[[int, int, torch.Tensor], None] | None,
        should_capture_layer: bool = True,
    ) -> torch.Tensor:
        p = f"model.layers.{layer_idx}"
        prefix = f"layer.{layer_idx}.loop.{loop_idx}"
        layer_emit: Callable[[str, torch.Tensor], None] | None = None
        if emit_fn is not None and should_capture_layer:
            def layer_emit(tag: str, tensor: torch.Tensor) -> None:
                emit_fn(f"{prefix}.{tag}", tensor)

        r = x
        x_hat = rms_norm(x, self.weights[f"{p}.norm.weight"], self.cfg.rms_norm_eps)

        if layer_cond is not None:
            scale, shift, gate, agate = layer_cond
            y0 = scale * x_hat + shift
            if layer_emit is not None:
                layer_emit("post_film", y0)
            ad_h = self._linear(y0, f"{p}.loop_conditioning.down_proj.weight", None, act_quant_fn)
            ad_out = self._linear(
                agate * ad_h, f"{p}.loop_conditioning.up_proj.weight", None, act_quant_fn
            )
            y = y0 + ad_out
            if layer_emit is not None:
                layer_emit("post_adapter", y)
        else:
            gate = None
            y = x_hat

        ltype = self.cfg.layer_types[layer_idx]
        if ltype == "linear_attention":
            m_out = self._forward_gdp(
                y, layer_idx, loop_idx, cache, force_sequential_gdp, act_quant_fn, layer_emit
            )
        elif ltype == "full_attention":
            m_out = self._forward_attn(
                y, layer_idx, loop_idx, cache, kv_quant, act_quant_fn, layer_emit
            )
        elif ltype == "mlp":
            m_out = self._forward_mlp(y, layer_idx, loop_idx, act_quant_fn, relu2_hook, layer_emit)
        else:
            raise ValueError(f"Unknown layer_type: {ltype}")

        x_out = r + (gate * m_out if gate is not None else m_out)
        if layer_emit is not None:
            layer_emit("post_layer", x_out)
        return x_out

    # ------------------------------------------------------------------
    # Full Forward Pass
    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        num_loops: int = 4,
        cache: Dory2Cache | None = None,
        kv_cache_mode: str | None = None,
        kv_mode: str | None = None,
        kv_quant: Any = _UNSET,
        use_lut: bool = True,
        force_sequential_gdp: bool = False,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        hook_fn: Callable[[str, torch.Tensor], None] | None = None,
        relu2_hook: Callable[[int, int, torch.Tensor], None] | None = None,
        capture_intermediates: bool = False,
        capture_layers: set[int] | list[int] | None = None,
        capture_loops: set[int] | list[int] | None = None,
        return_hidden_only: bool = False,
        logits_last_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Forward pass returning logits [B, T, V] (or [B, 1, V] if logits_last_only,
        or final pre-lm_head hidden [B, T, D] if return_hidden_only).
        When `capture_intermediates=True`, returns `(output, captured_dict)`.

        Cache ownership (P0.4): when `cache is not None`, `cache.kv_mode` and `cache.kv_quant`
        are authoritative; passing an explicit conflicting `kv_mode`, `kv_cache_mode`, `kv_quant`,
        or `num_loops` raises `ValueError` immediately.
        """
        cfg = self.cfg
        w = self.weights
        if not (1 <= num_loops <= cfg.loop_conditioning_max_loops):
            raise ValueError(f"num_loops={num_loops} out of range [1, {cfg.loop_conditioning_max_loops}]")
        if not use_lut and "model.loop_conditioner.mlp.0.weight" not in w:
            raise ValueError(
                "use_lut=False is not supported when model weights are loaded via --hmq-weights "
                "(FiLM heads are constant-folded into HMQ packed LUTs); pass use_lut=True."
            )

        if kv_cache_mode is not None and kv_mode is not None and kv_cache_mode != kv_mode:
            raise ValueError(f"Conflicting kv_cache_mode={kv_cache_mode!r} and kv_mode={kv_mode!r}")
        explicit_kv_mode = kv_mode if kv_mode is not None else kv_cache_mode
        if explicit_kv_mode is not None and explicit_kv_mode not in ("per_loop", "last_loop"):
            raise ValueError(f"Unsupported kv_mode: {explicit_kv_mode!r}")
        if kv_quant is not _UNSET and kv_quant not in (None, "q8_0_g64"):
            raise ValueError(f"Unsupported kv_quant: {kv_quant!r}")

        if cache is not None:
            if cache.num_loops != num_loops:
                raise ValueError(
                    f"Conflicting num_loops: forward num_loops={num_loops} != cache.num_loops={cache.num_loops}"
                )
            if explicit_kv_mode is not None and explicit_kv_mode != cache.kv_cache_mode:
                raise ValueError(
                    f"Conflicting kv_mode: explicit {explicit_kv_mode!r} != cache.kv_mode {cache.kv_cache_mode!r}"
                )
            if kv_quant is not _UNSET and kv_quant != cache.kv_quant:
                raise ValueError(
                    f"Conflicting kv_quant: explicit {kv_quant!r} != cache.kv_quant {cache.kv_quant!r}"
                )
            eff_kv_mode = cache.kv_cache_mode
            eff_kv_quant = cache.kv_quant
        else:
            eff_kv_mode = explicit_kv_mode if explicit_kv_mode is not None else "per_loop"
            eff_kv_quant = None if kv_quant is _UNSET else kv_quant
        _ = eff_kv_mode  # Owned by cache when cache is present; fresh causal attention otherwise

        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        B, T = input_ids.shape

        captured: dict[str, torch.Tensor] | None = {} if capture_intermediates else None
        layer_filter = set(capture_layers) if capture_layers is not None else None
        loop_filter = set(capture_loops) if capture_loops is not None else None

        emit_fn: Callable[[str, torch.Tensor], None] | None = None
        if capture_intermediates or hook_fn is not None:
            def emit_fn(name: str, tensor: torch.Tensor) -> None:
                if captured is not None:
                    captured[name] = tensor.detach().cpu()
                if hook_fn is not None:
                    hook_fn(name, tensor)

        def want_layer(l: int, loop_i: int) -> bool:
            if layer_filter is not None and l not in layer_filter:
                return False
            if loop_filter is not None and loop_i not in loop_filter:
                return False
            return True

        def want_loop(t: int) -> bool:
            return loop_filter is None or t in loop_filter

        # 1. Token Embedding
        h = F.embedding(input_ids, w["model.embed_tokens.weight"])
        if emit_fn is not None:
            emit_fn("embed_out", h)

        # 2. Input Block (layers 0..13)
        for l in range(cfg.n_input_layers):
            h = self._forward_decoder_layer(
                h, l, 0, None, cache, eff_kv_quant, force_sequential_gdp,
                act_quant_fn, emit_fn, relu2_hook, should_capture_layer=want_layer(l, 0),
            )

        # 3. Initialize recurrent state and skip input
        h_in = h
        s = h
        if emit_fn is not None:
            emit_fn("h_in", h_in)

        # Precompute alpha = softplus(base_alpha_raw) in FP32
        base_alpha = F.softplus(w["model.state_update.base_alpha_raw"].float())
        k_max = cfg.loop_conditioning_max_loops
        budget = min(num_loops, k_max) / float(k_max)

        # 4. Recurrent Loop (t = 0 .. K-1)
        for t in range(num_loops):
            if use_lut:
                entry_scale, entry_shift, input_mix, exit_gate = self.loop_cond_lut["seam"][(num_loops, t)]
            else:
                c_t = self.compute_cond_vec((t + 1) / float(num_loops), budget)
                entry_scale, entry_shift, input_mix, exit_gate = self.compute_seam_cond(c_t, t)

            u_loop = s + h_in
            if emit_fn is not None and want_loop(t):
                emit_fn(f"loop.{t}.u_loop", u_loop)

            if t == 0:
                x = u_loop
            else:
                u_hat = rms_norm(u_loop, w["model.loop_seam.entry_norm.weight"], cfg.rms_norm_eps)
                x = entry_scale * u_hat + entry_shift + input_mix * h_in
            if emit_fn is not None and want_loop(t):
                emit_fn(f"loop.{t}.post_seam_entry", x)

            for l in range(cfg.n_input_layers, cfg.n_input_layers + cfg.n_recurrent_layers):
                if use_lut:
                    lcond = self.loop_cond_lut["rec"][(num_loops, t, l)]
                else:
                    lcond = self.compute_layer_cond(l, c_t)
                x = self._forward_decoder_layer(
                    x, l, t, lcond, cache, eff_kv_quant, force_sequential_gdp,
                    act_quant_fn, emit_fn, relu2_hook, should_capture_layer=want_layer(l, t),
                )

            # state_update(s, x, u_loop)
            su_proj = self._linear(
                u_loop, "model.state_update.proj.weight", "model.state_update.proj.bias", act_quant_fn
            )
            beta_state = (torch.sigmoid(su_proj.float()) * base_alpha).to(s.dtype)
            s_tilde = s + beta_state * (x - s)
            if emit_fn is not None and want_loop(t):
                emit_fn(f"loop.{t}.post_state_update", s_tilde)
            # loop_seam.exit (runs for ALL t >= 0, including t = 0)
            s = s + exit_gate * (s_tilde - s)
            if emit_fn is not None and want_loop(t):
                emit_fn(f"loop.{t}.post_seam_exit", s)

        # 5. Output Block (layers 38..51, WITH loop_conditioning using c_out = c_{K-1})
        h = s
        if not use_lut:
            c_out = self.compute_cond_vec(1.0, budget)
        for l in range(cfg.n_input_layers + cfg.n_recurrent_layers, cfg.num_hidden_layers):
            if use_lut:
                lcond = self.loop_cond_lut["out"][(num_loops, l)]
            else:
                lcond = self.compute_layer_cond(l, c_out)
            h = self._forward_decoder_layer(
                h, l, 0, lcond, cache, eff_kv_quant, force_sequential_gdp,
                act_quant_fn, emit_fn, relu2_hook, should_capture_layer=want_layer(l, 0),
            )

        # Advance cache length AFTER all loops & output layers complete
        if cache is not None:
            cache.seq_len += T

        # 6. Final RMSNorm & LM Head
        h_final = rms_norm(h, w["model.norm_f.weight"], cfg.rms_norm_eps)
        if emit_fn is not None:
            emit_fn("final_norm", h_final)
        if return_hidden_only:
            return (h_final, captured) if capture_intermediates else h_final

        h_head = h_final[:, -1:, :] if logits_last_only else h_final
        logits = self._linear(h_head, "lm_head.weight", None, act_quant_fn)
        if emit_fn is not None:
            emit_fn("logits", logits)
        return (logits, captured) if capture_intermediates else logits

    @torch.no_grad()
    def generate_greedy(
        self,
        input_ids: list[int],
        max_new_tokens: int = 128,
        num_loops: int = 2,
        kv_cache_mode: str = "per_loop",
        eos_token_ids: tuple[int, ...] = (2, 11),
    ) -> list[int]:
        ids = torch.tensor([input_ids], device=self.device, dtype=torch.long)
        cache = Dory2Cache(
            self.cfg,
            batch_size=1,
            max_seq_len=len(input_ids) + max_new_tokens + 16,
            num_loops=num_loops,
            kv_cache_mode=kv_cache_mode,
            device=self.device,
            dtype=self.dtype,
        )
        logits = self.forward(ids, num_loops=num_loops, cache=cache, logits_last_only=True)
        next_tok = int(logits[0, -1].argmax().item())
        generated = [next_tok]
        for _ in range(max_new_tokens - 1):
            if next_tok in eos_token_ids:
                break
            step_ids = torch.tensor([[next_tok]], device=self.device, dtype=torch.long)
            logits = self.forward(step_ids, num_loops=num_loops, cache=cache, logits_last_only=True)
            next_tok = int(logits[0, -1].argmax().item())
            generated.append(next_tok)
        return generated


# ----------------------------------------------------------------------
# Self-Verification Suite (LUT parity, HMQ LUT parity, Cache Ownership,
# Prefill==Decode parity, Intermediates Dump, Generation)
# ----------------------------------------------------------------------
def _run_self_tests(
    model_dir: str,
    hmq_dir: str | None = None,
    hmq_weights: bool = False,
    verify_bf16_exact: bool = False,
    dump_dir: str | None = None,
    kv_mode: str = "per_loop",
    kv_quant: str | None = None,
    dump_loops: tuple[int, ...] = (1, 2, 4),
    skip_gen: bool = False,
) -> int:
    from transformers import PreTrainedTokenizerFast

    if hmq_weights and hmq_dir is None:
        raise ValueError("--hmq-weights requires --hmq-dir <path>")

    t0 = time.time()
    if hmq_weights:
        assert hmq_dir is not None
        print(f"[dory2_ref] Loading ALL weights & LUTs directly from HMQ {hmq_dir} onto MPS (BF16)...", flush=True)
        model = Dory2ForCausalLM.from_hmq(hmq_dir, device="mps", dtype=torch.bfloat16)
        tok_src = Path(hmq_dir) if (Path(hmq_dir) / "tokenizer.json").exists() else Path(model_dir)
        tok = PreTrainedTokenizerFast.from_pretrained(str(tok_src))
        print(
            f"[dory2_ref] Loaded {len(model.weights)} unfused weights + packed LUTs "
            f"(quant_mode={model.hmq_quant_mode}, dtypes={model.loop_cond_lut.get('dtype_counts')}, "
            f"blake3={model.hmq_content_blake3}) in {time.time() - t0:.2f}s",
            flush=True,
        )
    else:
        print(f"[dory2_ref] Loading model from {model_dir} onto MPS (BF16)...", flush=True)
        model = Dory2ForCausalLM.from_pretrained(model_dir, device="mps", dtype=torch.bfloat16)
        tok = PreTrainedTokenizerFast.from_pretrained(model_dir)
        print(f"[dory2_ref] Loaded {len(model.weights)} tensors + built PyTorch loop_cond_lut in {time.time() - t0:.2f}s", flush=True)

    sample_prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Compute 17 * 23 step by step."}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    sample_ids = tok.encode(sample_prompt, add_special_tokens=False)
    ids_t = torch.tensor([sample_ids], device=model.device, dtype=torch.long)

    if hmq_weights:
        print("\n=== Test 1: HMQ-Weights Constant-Folded LUT Guard & Optional BF16 Weight Diff ===", flush=True)
        raised_otf = False
        try:
            model.forward(ids_t[:, :1], num_loops=2, use_lut=False)
        except ValueError:
            raised_otf = True
        assert raised_otf, "Expected ValueError when calling use_lut=False on HMQ-weights model!"
        print("  PASS: use_lut=False cleanly rejected on constant-folded HMQ-weights model!", flush=True)

        if verify_bf16_exact:
            print(f"  Comparing all {len(model.weights)} HMQ-dequantized weights against {model_dir}...", flush=True)
            ref_weights = Dory2ForCausalLM.load_weights_dict(model_dir, device="cpu", dtype=torch.bfloat16)
            max_w_diff = 0.0
            total_w_elems = 0
            total_w_bit_diffs = 0
            worst_key = ""
            for k, wt in model.weights.items():
                ref_t = ref_weights[k]
                got_t = wt.detach().cpu()
                assert got_t.shape == ref_t.shape, f"Shape mismatch on {k}: {got_t.shape} vs {ref_t.shape}"
                d = (got_t.float() - ref_t.float()).abs().max().item()
                bd = int((got_t.view(torch.uint16) != ref_t.view(torch.uint16)).sum().item())
                total_w_elems += ref_t.numel()
                total_w_bit_diffs += bd
                if d > max_w_diff:
                    max_w_diff = d
                    worst_key = k
            print(
                f"  Weight diff vs Orig BF16 ({total_w_elems} elems): max_abs_diff={max_w_diff:.6g} "
                f"(worst={worst_key or 'none'}), bit_diffs={total_w_bit_diffs}",
                flush=True,
            )
            if model.hmq_quant_mode == "bf16":
                assert max_w_diff == 0.0 and total_w_bit_diffs == 0, (
                    f"BF16 HMQ weights did not match original BF16 safetensors bit-for-bit! "
                    f"max_diff={max_w_diff} on {worst_key}, bit_diffs={total_w_bit_diffs}"
                )
                print("  PASS: 0.0 bit-for-bit exact weight match on BF16 HMQ checkpoint!", flush=True)
    else:
        # 1. Verify precomputed PyTorch loop_cond_lut == on-the-fly computation (exact 0.0 bit-for-bit!)
        print("\n=== Test 1: Precomputed loop_cond_lut vs On-the-Fly (Exact Bit Parity) ===", flush=True)
        for K in (1, 2, 3, 4):
            out_lut = model.forward(ids_t, num_loops=K, use_lut=True)
            out_otf = model.forward(ids_t, num_loops=K, use_lut=False)
            max_diff = (out_lut.float() - out_otf.float()).abs().max().item()
            bit_diffs = (out_lut.view(torch.uint16) != out_otf.view(torch.uint16)).sum().item()
            print(f"  K={K}: max_abs_diff={max_diff:.6g}, bit_diffs={bit_diffs}", flush=True)
            assert max_diff == 0.0 and bit_diffs == 0, f"LUT parity failed at K={K}!"
        print("  PASS: Exact 0.0 bit-for-bit LUT parity across K=1..4!", flush=True)

        # 1b. If --hmq-dir provided, load authoritative packed BF16 LUTs from HMQ and verify parity!
        if hmq_dir is not None:
            print(f"\n=== Test 1b: HMQ Packed BF16 LUT Verification ({hmq_dir}) ===", flush=True)
            pt_lut = model.loop_cond_lut
            hmq_lut = model.load_luts_from_hmq(hmq_dir)
            max_lut_diff = 0.0
            total_lut_elems = 0
            total_lut_bit_diffs = 0
            for key, pt_tuple in pt_lut["seam"].items():
                hmq_tuple = hmq_lut["seam"][key]
                for a, b in zip(pt_tuple, hmq_tuple):
                    max_lut_diff = max(max_lut_diff, (a.float() - b.float()).abs().max().item())
                    total_lut_elems += a.numel()
                    total_lut_bit_diffs += int((a.view(torch.uint16) != b.view(torch.uint16)).sum().item())
            for key, pt_tuple in pt_lut["rec"].items():
                hmq_tuple = hmq_lut["rec"][key]
                for a, b in zip(pt_tuple, hmq_tuple):
                    max_lut_diff = max(max_lut_diff, (a.float() - b.float()).abs().max().item())
                    total_lut_elems += a.numel()
                    total_lut_bit_diffs += int((a.view(torch.uint16) != b.view(torch.uint16)).sum().item())
            for key, pt_tuple in pt_lut["out"].items():
                hmq_tuple = hmq_lut["out"][key]
                for a, b in zip(pt_tuple, hmq_tuple):
                    max_lut_diff = max(max_lut_diff, (a.float() - b.float()).abs().max().item())
                    total_lut_elems += a.numel()
                    total_lut_bit_diffs += int((a.view(torch.uint16) != b.view(torch.uint16)).sum().item())
            print(
                f"  HMQ vs PyTorch LUTs ({total_lut_elems} elems): max_abs_diff={max_lut_diff:.6g}, "
                f"bit_diffs={total_lut_bit_diffs}, content_blake3={model.hmq_content_blake3}",
                flush=True,
            )
            assert max_lut_diff < 1e-2, f"HMQ LUT diverged from PyTorch LUT: max_diff={max_lut_diff}"
            print("  PASS: Authoritative HMQ packed BF16 LUTs loaded & verified!", flush=True)

    # 1c. P0.4 Cache Configuration Ownership Enforcement Checks
    print("\n=== Test 1c: Cache Configuration Ownership Enforcement (P0.4) ===", flush=True)
    c_own = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, 2, "per_loop", model.device, model.dtype, kv_quant=None)
    for desc, kwargs in [
        ("conflicting kv_quant='q8_0_g64'", {"kv_quant": "q8_0_g64"}),
        ("conflicting kv_mode='last_loop'", {"kv_mode": "last_loop"}),
        ("conflicting kv_cache_mode='last_loop'", {"kv_cache_mode": "last_loop"}),
        ("conflicting num_loops=4", {"num_loops": 4}),
    ]:
        raised = False
        try:
            call_kw = {"num_loops": 2, "cache": c_own}
            call_kw.update(kwargs)
            model.forward(ids_t[:, :1], **call_kw)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {desc}!"
    c_q8 = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, 2, "last_loop", model.device, model.dtype, kv_quant="q8_0_g64")
    raised_none = False
    try:
        model.forward(ids_t[:, :1], num_loops=2, cache=c_q8, kv_quant=None)
    except ValueError:
        raised_none = True
    assert raised_none, "Expected ValueError when passing explicit kv_quant=None against q8_0_g64 cache!"
    # Matching explicit args & omitted args both succeed
    _ = model.forward(ids_t[:, :1], num_loops=2, cache=c_q8, kv_mode="last_loop", kv_quant="q8_0_g64")
    print("  PASS: All cache ownership conflict checks raised ValueError immediately!", flush=True)

    # 2. Verify Prefill (Chunked WY GDP) vs Sequential Token-by-Token Decode in per_loop mode
    print("\n=== Test 2: Prefill (Chunked WY) vs Sequential Token-by-Token Decode ===", flush=True)
    for K in (1, 2, 4):
        c_pf = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, K, "per_loop", model.device, model.dtype)
        logits_pf = model.forward(ids_t, num_loops=K, cache=c_pf)

        c_dec = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, K, "per_loop", model.device, model.dtype)
        dec_steps = []
        for i in range(len(sample_ids)):
            step_in = ids_t[:, i : i + 1]
            dec_steps.append(model.forward(step_in, num_loops=K, cache=c_dec))
        logits_dec = torch.cat(dec_steps, dim=1)

        diff = (logits_pf.float() - logits_dec.float()).abs()
        max_d = diff.max().item()
        mean_d = diff.mean().item()
        cos = F.cosine_similarity(logits_pf.float(), logits_dec.float(), dim=-1).mean().item()
        kl = (
            F.softmax(logits_pf.float(), dim=-1)
            * (F.log_softmax(logits_pf.float(), dim=-1) - F.log_softmax(logits_dec.float(), dim=-1))
        ).sum(dim=-1).mean().item()
        top1_eq = (logits_pf.argmax(-1) == logits_dec.argmax(-1)).float().mean().item()
        ssm_pf = c_pf.ssm[(37, K - 1)]
        ssm_dec = c_dec.ssm[(37, K - 1)]
        ssm_max = (ssm_pf - ssm_dec).abs().max().item()
        print(
            f"  K={K} (T={len(sample_ids)}): max_diff={max_d:.4e}, mean_diff={mean_d:.4e}, "
            f"cos={cos:.6f}, KL={kl:.5f}, top1={top1_eq*100:.1f}%, L37_ssm_diff={ssm_max:.4e}",
            flush=True,
        )
        assert cos > 0.999 and kl < 0.01, f"Prefill vs Decode parity failed at K={K}: cos={cos}, kl={kl}"
    print("  PASS: Prefill == Sequential Decode parity verified (BF16 GEMM vs GEMV noise floor)!", flush=True)

    # 3. Verify last_loop mode runs cleanly for sequential decode and differs gently from per_loop
    print("\n=== Test 3: last_loop vs per_loop Sequential Decode Check (K=2) ===", flush=True)
    c_ll = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, 2, "last_loop", model.device, model.dtype)
    ll_steps = [model.forward(ids_t[:, i : i + 1], num_loops=2, cache=c_ll) for i in range(len(sample_ids))]
    logits_ll = torch.cat(ll_steps, dim=1)
    c_pl = Dory2Cache(model.cfg, 1, len(sample_ids) + 4, 2, "per_loop", model.device, model.dtype)
    pl_steps = [model.forward(ids_t[:, i : i + 1], num_loops=2, cache=c_pl) for i in range(len(sample_ids))]
    logits_pl = torch.cat(pl_steps, dim=1)
    cos_ll = F.cosine_similarity(logits_pl.float(), logits_ll.float(), dim=-1).mean().item()
    print(
        f"  K=2 last_loop vs per_loop: KV buffers={len(c_ll.kv)} vs {len(c_pl.kv)}, "
        f"GDP states={len(c_ll.ssm)} vs {len(c_pl.ssm)}, cos={cos_ll:.6f}",
        flush=True,
    )
    assert len(c_ll.kv) == 6 and len(c_pl.kv) == 9, "Unexpected KV buffer counts!"
    assert len(c_ll.ssm) == 34 and len(c_pl.ssm) == 34, "GDP states must remain per-loop!"

    # 3b. Fine-grained intermediate capture verification
    print("\n=== Test 3b: Fine-Grained Intermediate Capture Hooks (K=2) ===", flush=True)
    _, cap_check = model.forward(
        ids_t,
        num_loops=2,
        kv_mode=kv_mode,
        kv_quant=kv_quant,
        capture_intermediates=True,
        capture_layers={0, 1, 5, 14, 15, 19, 38, 39, 42},
        capture_loops={0, 1},
    )
    required_keys = [
        "h_in",
        "loop.0.u_loop",
        "loop.0.post_seam_entry",
        "loop.0.post_state_update",
        "loop.0.post_seam_exit",
        "loop.1.u_loop",
        "loop.1.post_seam_entry",
        "loop.1.post_state_update",
        "loop.1.post_seam_exit",
        "layer.0.loop.0.post_vkqz",
        "layer.0.loop.0.post_ab",
        "layer.0.loop.0.post_conv_silu",
        "layer.0.loop.0.post_gdp_out",
        "layer.0.loop.0.post_gdp_gnorm",
        "layer.0.loop.0.post_layer",
        "layer.1.loop.0.post_mlp_up_relu2",
        "layer.1.loop.0.post_mlp_out",
        "layer.5.loop.0.post_gqa_out",
        "layer.14.loop.1.post_film",
        "layer.14.loop.1.post_adapter",
        "layer.14.loop.1.post_vkqz",
        "layer.14.loop.1.post_gdp_gnorm",
        "layer.19.loop.1.post_gqa_out",
        "layer.38.loop.0.post_film",
        "layer.38.loop.0.post_adapter",
        "layer.38.loop.0.post_mlp_up_relu2",
        "final_norm",
        "logits",
    ]
    missing = [k for k in required_keys if k not in cap_check]
    assert not missing, f"Missing captured intermediate keys: {missing}"
    print(f"  PASS: Captured {len(cap_check)} fine-grained intermediates (all {len(required_keys)} required tags verified)!", flush=True)

    # 4. Coherent Generation Check at K=1 and K=2 (math, coding, reasoning with <think>)
    if not skip_gen:
        print("\n=== Test 4: Greedy Generation Verification (K=1 & K=2) ===", flush=True)
        prompts = [
            ("math_direct", "What is 17 * 23? Reply with just the number.", False, 24),
            ("coding", "Write a concise Python function `is_palindrome(s)` that ignores case and non-alphanumeric characters.", False, 96),
            ("reasoning_think", "What is 17 * 23?", True, 128),
        ]
        for name, user_msg, think, max_tok in prompts:
            rendered = tok.apply_chat_template(
                [{"role": "user", "content": user_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=think,
            )
            p_ids = tok.encode(rendered, add_special_tokens=False)
            for K in (1, 2):
                tg0 = time.time()
                gen_ids = model.generate_greedy(p_ids, max_new_tokens=max_tok, num_loops=K)
                dt = time.time() - tg0
                text = tok.decode(gen_ids, skip_special_tokens=False)
                print(f"\n  [{name} | K={K} | {len(gen_ids)} tok in {dt:.2f}s ({len(gen_ids)/dt:.1f} tok/s)]:", flush=True)
                print("   ", repr(text[:300]), flush=True)

    # Optional Wave 3 fine-grained activation dump + metadata JSON
    if dump_dir is not None:
        out_p = Path(dump_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        all_meta: dict[str, Any] = {
            "model_dir": str(model_dir),
            "hmq_dir": model.hmq_dir,
            "hmq_weights_loaded": model.hmq_weights_loaded,
            "hmq_quant_mode": model.hmq_quant_mode,
            "hmq_content_blake3": model.hmq_content_blake3,
            "kv_mode": kv_mode,
            "kv_quant": kv_quant,
            "input_ids": sample_ids,
            "runs": {},
        }
        for K in dump_loops:
            c_dump = Dory2Cache(
                model.cfg, 1, len(sample_ids) + 4, K, kv_mode, model.device, model.dtype, kv_quant=kv_quant
            )
            _, dumped = model.forward(ids_t, num_loops=K, cache=c_dump, capture_intermediates=True)
            meta = {
                "num_loops": K,
                "kv_mode": kv_mode,
                "kv_quant": kv_quant,
                "hmq_dir": model.hmq_dir,
                "hmq_weights_loaded": model.hmq_weights_loaded,
                "hmq_quant_mode": model.hmq_quant_mode,
                "hmq_content_blake3": model.hmq_content_blake3,
                "model_dir": str(model_dir),
                "input_ids": sample_ids,
                "tensor_count": len(dumped),
                "captured_keys": sorted(dumped.keys()),
            }
            torch.save({"input_ids": ids_t.cpu(), "K": K, "meta": meta, "tensors": dumped}, out_p / f"dory2_ref_K{K}.pt")
            (out_p / f"dory2_ref_K{K}_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            all_meta["runs"][f"K{K}"] = meta
        (out_p / "metadata.json").write_text(json.dumps(all_meta, indent=2) + "\n", encoding="utf-8")
        print(f"\n[dory2_ref] Saved Wave 3 reference dumps + metadata JSON to {out_p}", flush=True)

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--hmq-dir", default=None, help="Load authoritative packed BF16 loop LUTs (and with --hmq-weights, all model weights) from HMQ checkpoint")
    ap.add_argument("--hmq-weights", action="store_true", help="Load ALL weights from --hmq-dir and dequantize AFFINE8/6/4_G64 & BF16 into BF16 using exact quant_spec.hpp formulas")
    ap.add_argument("--verify-bf16-exact", action="store_true", help="With --hmq-weights, compare every loaded weight tensor against --model-dir BF16 safetensors")
    ap.add_argument("--dump-dir", default=None, help="Directory to dump fine-grained intermediates + metadata JSON")
    ap.add_argument("--kv-mode", default="per_loop", choices=("per_loop", "last_loop"))
    ap.add_argument("--kv-quant", default=None, choices=(None, "q8_0_g64"))
    ap.add_argument("--dump-loops", default="1,2,4", help="Comma-separated K loop budgets to dump (default: 1,2,4)")
    ap.add_argument("--skip-gen", action="store_true", help="Skip greedy generation smoke test")
    args = ap.parse_args()
    dump_loops = tuple(int(x.strip()) for x in args.dump_loops.split(",") if x.strip())
    return _run_self_tests(
        model_dir=args.model_dir,
        hmq_dir=args.hmq_dir,
        hmq_weights=args.hmq_weights,
        verify_bf16_exact=args.verify_bf16_exact,
        dump_dir=args.dump_dir,
        kv_mode=args.kv_mode,
        kv_quant=args.kv_quant,
        dump_loops=dump_loops,
        skip_gen=args.skip_gen,
    )


if __name__ == "__main__":
    raise SystemExit(main())
