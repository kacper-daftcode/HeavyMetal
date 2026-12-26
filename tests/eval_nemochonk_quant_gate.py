#!/usr/bin/env python3
"""Rigorous Quantization Frontier & Ablation Study for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview).

Keeps ALL 46.22 GiB native packed MXFP4 routed experts 100% untouched and evaluates dense trunk +
lm_head + MTP + Pixtral Vision + KV cache quantization on Apple M5 Max MPS against the exact
BF16-trunk teacher and exact Official MXFP8 baseline.

Evaluates:
  1. Exact Official MXFP8 Baseline (`Official_MXFP8_vLLM` using shipped `qscale_weight` on scaled
     modules + dynamic MXFP8 activations into scaled modules & MXFP4 routed experts + `fp8_ds_mla` KV,
     plus `MXFP8_AllTrunk_W8A8` with online MXFP8 across ALL trunk linears).
  2. HeavyMetal HMQ ABI v2 Trunk Recipes (bit-exact with `include/hm/quant_spec.hpp` & `tools/dory2_calibrate.py`):
       - Cand A   : `AFFINE8_G64` trunk + `AFFINE8_G64` `lm_head`
       - Cand B1  : `AFFINE6_G64` trunk (RTN) + `AFFINE8_G64` `lm_head`
       - Cand B2  : `AFFINE6_G64` trunk (RTN) + `AFFINE6_G64` `lm_head`
       - Cand C1  : Calibrated `5b6b` (`RHT128_LM5_G128` LDLQ + `AFFINE6_G64_T_INLINE` sparse `w2` + `AFFINE8_G64` head)
       - Cand C2  : Calibrated `5b6b` (`RHT128_LM5_G128` LDLQ + `AFFINE6_G64_T_INLINE` sparse `w2` + `AFFINE6_G64` GPTQ head)
       - Cand D1  : Ultra-fast calibrated `4b5b` (`RHT128_LM4_G128` LDLQ on largest trunk weights + `LM5` on sensitive + `AFFINE6_T` on `w2` + `AFFINE6` GPTQ head)
       - Cand D2  : Ultra-fast calibrated `4b6b` (`AFFINE4_G64` GPTQ on largest weights + `AFFINE6` GPTQ rest + `AFFINE6_T` on `w2` + `AFFINE6` GPTQ head)
       - Cand D3  : Aggressive `4b` (`RHT128_LM4_G128` LDLQ on ALL non-`w2` trunk + `AFFINE6_T` on `w2` + `AFFINE6` GPTQ head)
       - Cand C_sens: Sensitivity-guided `4b5b` (keeps high-sensitivity layers at `LM5`/`AFFINE6`, drops low-sensitivity layers to `LM4`!)
  3. KV Cache Ablation: `BF16` vs Official `fp8_ds_mla` vs HeavyMetal `Q8_0_G64` vs HeavyMetal `4-bit L=12 Trellis-KV`.
  4. MTP Draft `lm_head` Ablation: `BF16` vs `AFFINE6_G64` vs `AFFINE4_G64` vs `RHT_LM3_G64` (top-1 draft agreement & cosine).
  5. Pixtral Vision Encoder (`3.11 GiB` BF16) Ablation: `BF16` vs `AFFINE8_G64` vs `AFFINE6_G64` vs `AFFINE4_G64` (output embedding cosine & multimodal KL).
"""
from __future__ import annotations

import argparse
import base64
import gc
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nemochonk_pytorch_ref import (
    DEFAULT_MODEL_DIR,
    NemoChonkCache,
    NemoChonkConfig,
    NemoChonkModel,
    SparsityAccumulator,
    quantize_mxfp8_dynamic_act,
    quantize_mxfp8_weight_with_qscale,
    tokenize_with_mistral_common,
)


# =============================================================================
# 1. Exact HeavyMetal HMQ ABI v2 Constants & Codebooks (quant_spec.hpp)
# =============================================================================
LM5_V1_CODEBOOK: list[float] = [
    -3.260731936, -2.691118956, -2.317738771, -2.028727770,
    -1.787232518, -1.576227427, -1.386339664, -1.211803675,
    -1.048782706, -0.894564569, -0.747135222, -0.604933202,
    -0.466699183, -0.331378073, -0.198051676, -0.065889612,
    +0.065889612, +0.198051676, +0.331378073, +0.466699183,
    +0.604933202, +0.747135222, +0.894564569, +1.048782706,
    +1.211803675, +1.386339664, +1.576227427, +1.787232518,
    +2.028727770, +2.317738771, +2.691118956, +3.260731936,
]

# Exact 16-level N(0, 1) Gaussian Lloyd-Max codebook (Max 1960 / Lloyd 1982, exact to 9 digits)
LM4_CODEBOOK: list[float] = [
    -2.732593012, -2.069015111, -1.618046910, -1.256157952,
    -0.942343850, -0.656758077, -0.388047717, -0.128395220,
    +0.128395220, +0.388047717, +0.656758077, +0.942343850,
    +1.256157952, +1.618046910, +2.069015111, +2.732593012,
]

# Exact kLm3Codebook from include/hm/quant_spec.hpp
LM3_CODEBOOK: list[float] = [
    -2.152226, -1.344201, -0.756239, -0.245214,
    +0.245163, +0.756239, +1.344201, +2.152226,
]

_MIN_NORMAL_FP32 = 1.1754943508222875e-38
_MAX_FINITE_BF16 = 3.38953139e38


def hm_rht_signs_vec(seed: int, K: int) -> np.ndarray:
    """Exact bit-exact vectorized `hm::rht_sign` matching `include/hm/quant_spec.hpp`."""
    ks = np.arange(K, dtype=np.uint32)
    s = np.uint32(seed & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (s ^ (ks * np.uint32(0x9E3779B9))) * np.uint32(0x85EBCA6B)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
        bits = (h ^ (h >> np.uint32(16))) & np.uint32(1)
    return np.where(bits != 0, 1.0, -1.0).astype(np.float32)


def nemochonk_rht_seed(site_key: str) -> int:
    """Deterministic per-site RHT seed for NemoChonk Engine 8."""
    digest = hashlib.blake2b(site_key.encode("utf-8"), digest_size=4).digest()
    seed = int.from_bytes(digest, "little") & 0xFFFFFFFF
    return seed if seed != 0 else 1


@lru_cache(maxsize=4)
def hadamard_matrix(n: int) -> torch.Tensor:
    H = torch.ones((1, 1), dtype=torch.float64)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return H / math.sqrt(float(n))


def apply_rht_weights(W: torch.Tensor, d: torch.Tensor, block: int = 128) -> torch.Tensor:
    n_out, K = W.shape
    assert K % block == 0
    Hb = hadamard_matrix(block).to(device=W.device, dtype=torch.float32)
    df = d.to(device=W.device, dtype=torch.float32)
    return ((W.float() * df).reshape(n_out, K // block, block) @ Hb).reshape(n_out, K)


def invert_rht_weights(W_rot: torch.Tensor, d: torch.Tensor, block: int = 128) -> torch.Tensor:
    n_out, K = W_rot.shape
    Hb = hadamard_matrix(block).to(device=W_rot.device, dtype=torch.float32)
    df = d.to(device=W_rot.device, dtype=torch.float32)
    return ((W_rot.float().reshape(n_out, K // block, block) @ Hb).reshape(n_out, K) * df)


def apply_rht_hessian(H: torch.Tensor, d: torch.Tensor, block: int = 128) -> torch.Tensor:
    K = int(H.shape[0])
    assert K % block == 0
    nb = K // block
    H64 = H.cpu().double()
    d64 = d.cpu().double()
    Hb = hadamard_matrix(block)
    Hd = H64 * d64.unsqueeze(1) * d64.unsqueeze(0)
    tmp = (Hb @ Hd.reshape(nb, block, K)).reshape(K, nb, block)
    out = (tmp @ Hb).reshape(K, K)
    return 0.5 * (out + out.T)


def prepare_cholesky_U(
    H: torch.Tensor, damp: float = 0.01
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    Hc = H.cpu().double().clone()
    Hc = 0.5 * (Hc + Hc.T)
    diag = torch.diagonal(Hc)
    dead = diag <= 0.0
    live = ~dead
    if bool(dead.any()):
        Hc[dead, :] = 0.0
        Hc[:, dead] = 0.0
    mean_live = diag[live].mean() if bool(live.any()) else torch.tensor(1.0, dtype=torch.float64)
    # Robust damping ladder if near-singular
    for mult in (1.0, 3.0, 10.0, 50.0):
        Ht = Hc.clone()
        Ht.diagonal().add_(damp * mult * mean_live)
        if bool(dead.any()):
            Ht[dead, dead] = 1.0
        try:
            L = torch.linalg.cholesky(Ht)
            Hinv = torch.cholesky_inverse(L)
            U = torch.linalg.cholesky(Hinv, upper=True).float()
            h_diag = torch.diagonal(Ht).float()
            return dead, U, h_diag
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even with 50x damping")


def _sanitize_fp16_nonneg(s_f32: torch.Tensor) -> torch.Tensor:
    s_clamped = torch.nan_to_num(s_f32, nan=0.0, posinf=65504.0, neginf=0.0).clamp(0.0, 65504.0)
    s_fp16 = s_clamped.to(torch.float16)
    return torch.where(s_fp16 > 0.0, s_fp16, torch.zeros_like(s_fp16))


def _sanitize_bf16_scale(s_f32: torch.Tensor) -> torch.Tensor:
    s_bf16 = s_f32.clamp(0.0, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(s_bf16.float() >= _MIN_NORMAL_FP32, s_bf16, torch.zeros_like(s_bf16))


def _sanitize_bf16_bias(b_f32: torch.Tensor) -> torch.Tensor:
    b_bf16 = b_f32.clamp(-_MAX_FINITE_BF16, _MAX_FINITE_BF16).to(torch.bfloat16)
    return torch.where(b_bf16.float().abs() >= _MIN_NORMAL_FP32, b_bf16, torch.zeros_like(b_bf16))


# =============================================================================
# 2. Bit-Exact Quantization Primitives (RTN, GPTQ, Transposed GPTQ, RHT+LDLQ)
# =============================================================================
@torch.no_grad()
def quantize_affine_g64_rtn(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Bit-exact HeavyMetal AFFINE{8,6,4}_G64 RTN (include/hm/quant_spec.hpp)."""
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % group_size == 0
    qmax = float((1 << bits) - 1)
    wf = w.float().reshape(*lead, K // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    bias = w_min.to(orig_dtype).float()
    scale = ((w_max - w_min).clamp_min(0.0) / qmax).to(orig_dtype).float()
    safe_s = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.where(
        scale > 0.0,
        torch.round((wf - bias) / safe_s).clamp(0.0, qmax),
        torch.zeros_like(wf),
    )
    return (q * scale + bias).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_mxfp8_online_weight(w: torch.Tensor) -> torch.Tensor:
    """Online MXFP8 E4M3FN block-32 weight quant/dequant matching `mxfp8_utils.py`."""
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % 32 == 0
    wb = w.float().reshape(*lead, K // 32, 32)
    amax = wb.abs().amax(dim=-1, keepdim=True).clamp(min=torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0.0, 254.0)
    descale = torch.exp2(sb - 127.0)
    q = (wb / descale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * descale).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_rht_lm3_g64_rtn(w: torch.Tensor, seed: int) -> torch.Tensor:
    """Bit-exact HeavyMetal `RHT_LM3_G64` (`quantize_rht_lm3_group` in `quant_spec.hpp`)."""
    dev = w.device
    orig_dtype = w.dtype
    N, K = w.shape
    assert K % 64 == 0
    d = torch.from_numpy(hm_rht_signs_vec(seed, K)).to(dev)
    W_rot = apply_rht_weights(w, d, block=64).reshape(N, K // 64, 64)
    levels = torch.tensor(LM3_CODEBOOK, device=dev, dtype=torch.float32)
    mids = 0.5 * (levels[:-1] + levels[1:])

    scale = W_rot.pow(2).mean(dim=-1, keepdim=True).sqrt()
    active = scale > 1e-8
    for _ in range(2):
        inv_s = torch.where(active, 1.0 / scale.clamp_min(1e-8), torch.zeros_like(scale))
        idx = torch.bucketize(W_rot * inv_s, mids)
        cv = levels[idx]
        num = (W_rot * cv).sum(dim=-1, keepdim=True)
        den = (cv * cv).sum(dim=-1, keepdim=True)
        scale = torch.where(active & (den > 1e-8), (num / den.clamp_min(1e-8)).clamp_min(0.0), torch.zeros_like(scale))
    s_bf = scale.to(torch.bfloat16).float()
    act = s_bf > 0.0
    safe_s = torch.where(act, s_bf, torch.ones_like(s_bf))
    idx = torch.bucketize(W_rot / safe_s, mids)
    Q_rot = torch.where(act, levels[idx] * s_bf, torch.zeros_like(W_rot)).reshape(N, K)
    return invert_rht_weights(Q_rot, d, block=64).to(orig_dtype)


@torch.no_grad()
def _fit_affine_group_bf16(
    Wg: torch.Tensor,
    bits: int,
    h_diag_g: torch.Tensor | None = None,
    refit_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    qmax = float((1 << bits) - 1)
    wf = Wg.float()
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    mid = 0.5 * (w_min + w_max)
    half = 0.5 * (w_max - w_min)

    hw = (
        h_diag_g.to(device=wf.device, dtype=torch.float32).clamp_min(0.0).unsqueeze(0)
        if h_diag_g is not None
        else None
    )
    if hw is not None and float(hw.sum().item()) <= 0.0:
        hw = None

    ratios = torch.tensor(
        [1.00, 0.96, 0.92, 0.88] if bits >= 6 else [1.00, 0.95, 0.90, 0.85, 0.80],
        device=wf.device,
        dtype=torch.float32,
    ).view(-1, 1, 1)
    nr = ratios.shape[0]
    lo = mid.unsqueeze(0) - ratios * half.unsqueeze(0)
    hi = mid.unsqueeze(0) + ratios * half.unsqueeze(0)
    b_bf_all = _sanitize_bf16_bias(lo)
    s_bf_all = _sanitize_bf16_scale((hi - lo).clamp_min(0.0) / qmax)
    s_all = s_bf_all.float()
    b_all = b_bf_all.float()
    act_all = s_all > 0.0
    safe_s_all = torch.where(act_all, s_all, torch.ones_like(s_all))
    q_all = torch.where(
        act_all,
        torch.round((wf.unsqueeze(0) - b_all) / safe_s_all).clamp(0.0, qmax),
        torch.zeros((nr, wf.shape[0], wf.shape[1]), device=wf.device, dtype=torch.float32),
    )
    diff2 = (wf.unsqueeze(0) - (q_all * s_all + b_all)).pow(2)
    err_all = (diff2 * hw.unsqueeze(0)).sum(dim=-1) if hw is not None else diff2.sum(dim=-1)
    best_idx = err_all.argmin(dim=0)
    row_ar = torch.arange(wf.shape[0], device=wf.device)
    best_err = err_all[best_idx, row_ar].unsqueeze(1)
    best_s_bf = s_bf_all[best_idx, row_ar]
    best_b_bf = b_bf_all[best_idx, row_ar]

    if refit_iters > 0:
        w_wt = hw if hw is not None else torch.ones((1, wf.shape[1]), device=wf.device, dtype=torch.float32)
        sw = w_wt.sum(dim=-1, keepdim=True)
        for _ in range(refit_iters):
            s = best_s_bf.float()
            b = best_b_bf.float()
            active = s > 0.0
            safe_s = torch.where(active, s, torch.ones_like(s))
            q = torch.where(active, torch.round((wf - b) / safe_s).clamp(0.0, qmax), torch.zeros_like(wf))
            sq = (w_wt * q).sum(dim=-1, keepdim=True)
            sq2 = (w_wt * q * q).sum(dim=-1, keepdim=True)
            sy = (w_wt * wf).sum(dim=-1, keepdim=True)
            sqy = (w_wt * q * wf).sum(dim=-1, keepdim=True)
            det = sw * sq2 - sq * sq
            valid = det > 1e-18
            s_new = torch.where(valid, (sw * sqy - sq * sy) / det.clamp_min(1e-18), s).clamp_min(0.0)
            b_new = torch.where(valid, (sq2 * sy - sq * sqy) / det.clamp_min(1e-18), b)
            s_cand = _sanitize_bf16_scale(s_new)
            b_cand = _sanitize_bf16_bias(b_new)
            sc, bc = s_cand.float(), b_cand.float()
            act_c = sc > 0.0
            safe_sc = torch.where(act_c, sc, torch.ones_like(sc))
            q_cand = torch.where(act_c, torch.round((wf - bc) / safe_sc).clamp(0.0, qmax), torch.zeros_like(wf))
            err_cand = ((wf - (q_cand * sc + bc)).pow(2) * w_wt).sum(dim=-1, keepdim=True)
            imp = err_cand < best_err
            best_err = torch.where(imp, err_cand, best_err)
            best_s_bf = torch.where(imp, s_cand, best_s_bf)
            best_b_bf = torch.where(imp, b_cand, best_b_bf)

    return best_s_bf, best_b_bf


@torch.no_grad()
def _fit_lm_group_scale_fp16(
    Wg: torch.Tensor,
    levels: torch.Tensor,
    thresholds: torch.Tensor,
    h_diag_g: torch.Tensor | None = None,
    refit_iters: int = 3,
) -> torch.Tensor:
    wf = Wg.float()
    hw = (
        h_diag_g.to(device=wf.device, dtype=torch.float32).clamp_min(0.0).unsqueeze(0)
        if h_diag_g is not None
        else None
    )
    if hw is not None and float(hw.sum().item()) <= 0.0:
        hw = None
    is_zero = wf.abs().amax(dim=-1, keepdim=True) == 0.0
    if hw is not None:
        rms = ((wf * wf * hw).sum(dim=-1, keepdim=True) / hw.sum(dim=-1, keepdim=True)).sqrt()
    else:
        rms = wf.pow(2).mean(dim=-1, keepdim=True).sqrt()

    def eval_cand(sc_raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sc_fp16 = _sanitize_fp16_nonneg(torch.where(is_zero, torch.zeros_like(sc_raw), sc_raw))
        sc = sc_fp16.float()
        active = sc > 0.0
        safe_s = torch.where(active, sc, torch.ones_like(sc))
        idx = torch.where(active, torch.bucketize(wf / safe_s, thresholds), torch.zeros_like(wf, dtype=torch.long))
        rec = torch.where(active, levels[idx] * sc, torch.zeros_like(wf))
        d2 = (wf - rec).pow(2)
        err = (d2 * hw).sum(dim=-1, keepdim=True) if hw is not None else d2.sum(dim=-1, keepdim=True)
        return sc_fp16, err

    best_fp16, best_err = eval_cand(rms)
    for mult in (0.90, 0.95, 1.05, 1.12):
        sc_fp16, err = eval_cand(rms * mult)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_fp16 = torch.where(imp, sc_fp16, best_fp16)

    for _ in range(refit_iters):
        s_cur = best_fp16.float()
        active = s_cur > 0.0
        safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))
        idx = torch.where(active, torch.bucketize(wf / safe_s, thresholds), torch.zeros_like(wf, dtype=torch.long))
        cv = levels[idx]
        if hw is not None:
            num = (wf * cv * hw).sum(dim=-1, keepdim=True)
            den = (cv * cv * hw).sum(dim=-1, keepdim=True)
        else:
            num = (wf * cv).sum(dim=-1, keepdim=True)
            den = (cv * cv).sum(dim=-1, keepdim=True)
        sc_raw = torch.where(active & (den > 1e-18), (num / den.clamp_min(1e-18)).clamp_min(0.0), s_cur)
        sc_fp16, err = eval_cand(sc_raw)
        imp = err < best_err
        best_err = torch.where(imp, err, best_err)
        best_fp16 = torch.where(imp, sc_fp16, best_fp16)

    return _sanitize_fp16_nonneg(torch.where(is_zero, torch.zeros_like(best_fp16.float()), best_fp16.float()))


@torch.no_grad()
def quantize_rht_lm_ldlq(
    W: torch.Tensor,
    rht_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    codebook: list[float],
    block: int = 128,
    max_rows: int = 32768,
) -> torch.Tensor:
    """Bit-exact 1D RHT-block + Lloyd-Max (`lm5_v1`/`lm4`/`lm3`) LDLQ matching `dory2_calibrate.py`."""
    dev = W.device
    orig_dtype = W.dtype
    N, K = int(W.shape[0]), int(W.shape[1])
    assert K % block == 0
    ng = K // block

    d_cpu, dead_cpu, U_cpu, h_diag_cpu = rht_chol
    U = U_cpu.to(dev)
    h_diag_dev = h_diag_cpu.to(dev)
    dead_dev = dead_cpu.to(dev) if bool(dead_cpu.any()) else None
    levels = torch.tensor(codebook, device=dev, dtype=torch.float32)
    thresholds = 0.5 * (levels[:-1] + levels[1:])

    out = torch.empty((N, K), device=dev, dtype=orig_dtype)
    for r0 in range(0, N, max_rows):
        r1 = min(N, r0 + max_rows)
        W_rot = apply_rht_weights(W[r0:r1], d_cpu, block=block)
        if dead_dev is not None:
            W_rot[:, dead_dev] = 0.0
        Q_rot = torch.empty_like(W_rot)
        for g in range(ng):
            i1 = g * block
            i2 = i1 + block
            W1 = W_rot[:, i1:i2].clone()
            E1 = torch.empty_like(W1)
            U1 = U[i1:i2, i1:i2]
            s_fp16 = _fit_lm_group_scale_fp16(
                W1, levels, thresholds, h_diag_g=h_diag_dev[i1:i2], refit_iters=3
            )
            s_cur = s_fp16.squeeze(-1).float()
            active = s_cur > 0.0
            safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))
            for j in range(block):
                w_col = W1[:, j]
                idx = torch.where(
                    active,
                    torch.bucketize(w_col / safe_s, thresholds),
                    torch.zeros_like(w_col, dtype=torch.long),
                )
                q_col = torch.where(active, levels[idx] * s_cur, torch.zeros_like(w_col))
                Q_rot[:, i1 + j] = q_col
                err = (w_col - q_col) / U1[j, j]
                if j + 1 < block:
                    W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
                E1[:, j] = err
            if i2 < K:
                W_rot[:, i2:] -= E1 @ U[i1:i2, i2:]
        out[r0:r1] = invert_rht_weights(Q_rot, d_cpu, block=block).to(orig_dtype)
    return out


@torch.no_grad()
def quantize_affine_g64_gptq(
    W: torch.Tensor,
    unrot_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    bits: int,
    max_rows: int = 32768,
) -> torch.Tensor:
    """Bit-exact Clipped Sequential GPTQ (`AFFINE6_G64` / `AFFINE4_G64`) matching `dory2_calibrate.py`."""
    dev = W.device
    orig_dtype = W.dtype
    N, K = int(W.shape[0]), int(W.shape[1])
    assert K % 64 == 0
    qmax = float((1 << bits) - 1)

    dead_cpu, U_cpu, h_diag_cpu = unrot_chol
    U = U_cpu.to(dev)
    h_diag_dev = h_diag_cpu.to(dev)
    dead_dev = dead_cpu.to(dev) if bool(dead_cpu.any()) else None

    B = min(128, K)
    out = torch.empty((N, K), device=dev, dtype=orig_dtype)
    for r0 in range(0, N, max_rows):
        r1 = min(N, r0 + max_rows)
        rc = r1 - r0
        Wf = W[r0:r1].float().clone()
        if dead_dev is not None:
            Wf[:, dead_dev] = 0.0
        Q = torch.empty_like(Wf)
        s_cur = torch.zeros((rc,), device=dev, dtype=torch.float32)
        b_cur = torch.zeros((rc,), device=dev, dtype=torch.float32)
        active = torch.zeros((rc,), device=dev, dtype=torch.bool)
        safe_s = torch.ones((rc,), device=dev, dtype=torch.float32)

        for i1 in range(0, K, B):
            i2 = min(i1 + B, K)
            W1 = Wf[:, i1:i2].clone()
            E1 = torch.empty_like(W1)
            U1 = U[i1:i2, i1:i2]
            for j in range(i2 - i1):
                col = i1 + j
                if col % 64 == 0:
                    s_bf, b_bf = _fit_affine_group_bf16(
                        W1[:, j : j + 64], bits=bits, h_diag_g=h_diag_dev[col : col + 64], refit_iters=2
                    )
                    s_cur = s_bf.squeeze(-1).float()
                    b_cur = b_bf.squeeze(-1).float()
                    active = s_cur > 0.0
                    safe_s = torch.where(active, s_cur, torch.ones_like(s_cur))
                w_col = W1[:, j]
                q_int = torch.where(
                    active,
                    torch.round((w_col - b_cur) / safe_s).clamp(0.0, qmax),
                    torch.zeros_like(w_col),
                )
                q_col = q_int * s_cur + b_cur
                Q[:, col] = q_col
                err = (w_col - q_col) / U1[j, j]
                if j + 1 < (i2 - i1):
                    W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
                E1[:, j] = err
            if i2 < K:
                Wf[:, i2:] -= E1 @ U[i1:i2, i2:]
        out[r0:r1] = Q.to(orig_dtype)
    return out


@torch.no_grad()
def quantize_affine6_t_inline_gptq(
    W: torch.Tensor,
    unrot_chol: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Bit-exact Transposed Clipped GPTQ (`AFFINE6_G64_T_INLINE`) preserving 100% of w2 sparsity."""
    dev = W.device
    orig_dtype = W.dtype
    N, K = int(W.shape[0]), int(W.shape[1])
    assert N % 256 == 0 and N % 64 == 0
    ng_out = N // 64
    qmax = 63.0

    dead_cpu, U_cpu, _ = unrot_chol
    U = U_cpu.to(dev)
    Wf = W.float().clone()
    if bool(dead_cpu.any()):
        Wf[:, dead_cpu.to(dev)] = 0.0
    Q = torch.empty_like(Wf)

    B = min(128, K)
    for i1 in range(0, K, B):
        i2 = min(i1 + B, K)
        W1 = Wf[:, i1:i2].clone()
        E1 = torch.empty_like(W1)
        U1 = U[i1:i2, i1:i2]
        for j in range(i2 - i1):
            col = i1 + j
            w_col = W1[:, j].reshape(ng_out, 64)
            s_bf, b_bf = _fit_affine_group_bf16(w_col, bits=6, h_diag_g=None, refit_iters=2)
            s, b = s_bf.float(), b_bf.float()
            active = s > 0.0
            safe_s = torch.where(active, s, torch.ones_like(s))
            q_int = torch.where(
                active,
                torch.round((w_col - b) / safe_s).clamp(0.0, qmax),
                torch.zeros_like(w_col),
            )
            q_col = (q_int * s + b).reshape(N)
            Q[:, col] = q_col
            err = (W1[:, j] - q_col) / U1[j, j]
            if j + 1 < (i2 - i1):
                W1[:, j + 1 :] -= err.unsqueeze(1) * U1[j, j + 1 :].unsqueeze(0)
            E1[:, j] = err
        if i2 < K:
            Wf[:, i2:] -= E1 @ U[i1:i2, i2:]
    return Q.to(orig_dtype)


# =============================================================================
# 3. Strictly Disjoint 6-Domain Evaluation & Calibration Corpora (Tekken v15)
# =============================================================================
EVAL_CORPUS_RAW: list[tuple[str, str]] = [
    (
        "english_prose",
        """In the autumn of 1665, as plague emptied the colleges of Cambridge, Isaac Newton returned to Woolsthorpe Manor with little more than notebooks, glass prisms, and an extraordinary habit of sustained concentration. Over eighteen months of rural isolation he formulated the method of fluxions, decomposed white sunlight into its continuous spectrum, and began testing whether the same inverse-square law that guides a falling apple might also hold the Moon in its elliptical path around Earth. What distinguished Newton's notebooks from earlier natural philosophy was not merely mathematical ingenuity, but a willingness to treat terrestrial mechanics and celestial astronomy as expressions of a single quantitative framework. Every hypothesis had to survive numerical comparison against Tycho Brahe's observations and Kepler's empirical laws. Decades later, when Edmond Halley traveled north to ask what orbit a planet would trace under an inverse-square attraction, Newton answered immediately that it must be an ellipse, having already worked through the proof years before. The resulting Principia Mathematica reshaped the vocabulary of science: force, mass, momentum, and inertia ceased to be vague philosophical metaphors and became exact variables connected by differential equations. Even when twentieth-century physics revealed relativistic and quantum regimes beyond Newtonian mechanics, his intellectual template—expressing physical laws as compact mathematical symmetries tested ruthlessly against measurement—remained the bedrock of empirical inquiry. Historians of science often note that Newton's breakthroughs were equally indebted to centuries of prior craft: lens grinders in the Netherlands, metallurgists refining brass quadrants, and printers circulating logarithmic tables across Europe made precise observation possible.""",
    ),
    (
        "code_py_cpp",
        """```python
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

@dataclass(slots=True)
class Interval:
    start: int
    end: int
    weight: float = 1.0

def merge_weighted_intervals(items: Iterable[Interval]) -> List[Interval]:
    ordered = sorted(items, key=lambda x: (x.start, x.end))
    merged: List[Interval] = []
    for cur in ordered:
        if cur.end < cur.start:
            raise ValueError(f"Invalid interval: {cur}")
        if not merged or cur.start > merged[-1].end:
            merged.append(Interval(cur.start, cur.end, cur.weight))
        else:
            prev = merged[-1]
            prev.end = max(prev.end, cur.end)
            prev.weight += cur.weight
    return merged
```

```cpp
#include <cstdint>
#include <span>
#include <vector>

template <typename T>
class RingBuffer {
public:
    explicit RingBuffer(size_t pow2_cap) : mask_(pow2_cap - 1), buf_(pow2_cap) {}
    bool push(const T& val) noexcept {
        if (size_ == buf_.size()) return false;
        buf_[(head_ + size_) & mask_] = val;
        ++size_;
        return true;
    }
    bool pop(T& out) noexcept {
        if (size_ == 0) return false;
        out = buf_[head_];
        head_ = (head_ + 1) & mask_;
        --size_;
        return true;
    }
private:
    size_t mask_, head_ = 0, size_ = 0;
    std::vector<T> buf_;
};
```""",
    ),
    (
        "math_reasoning",
        """Problem: Let A be an n x n real symmetric positive definite matrix, and let P = Q * diag(d) be an orthogonal matrix satisfying P^T P = I. Suppose we seek to minimize the quadratic quantization objective J(Q_w) = trace((W - Q_w) H (W - Q_w)^T), where H = (1/N) X^T X is the empirical activation Hessian.

Proof of Invariance under Orthogonal Rotation:
Define the rotated weight matrix W_rot = W P and the rotated Hessian H_rot = P^T H P. Since P is orthogonal, P P^T = I. Therefore, for any quantized matrix Q_rot in the rotated coordinate system, the reconstructed unrotated matrix Q_w = Q_rot P^T satisfies:
(W - Q_w) H (W - Q_w)^T = (W_rot - Q_rot) P^T H P (W_rot - Q_rot)^T = (W_rot - Q_rot) H_rot (W_rot - Q_rot)^T.
Consequently, the trace objective J is identically preserved!

Now consider Cholesky-based LDLQ error feedback. Let H_rot + lambda I = L D L^T, or equivalently (H_rot + lambda I)^{-1} = U^T U with U upper triangular. When quantizing column j of W_rot with scalar rounding error e_j = (w_j - q_j) / U_{jj}, updating the remaining columns k > j by subtracting e_j * U_{jk} minimizes the incremental quadratic penalty conditioned on all previously fixed columns 1..j. For isotropic Gaussian coordinates generated by a randomized Walsh-Hadamard transform of block size B = 128, the marginal distribution converges rapidly toward N(0, sigma^2), where a 5-bit Lloyd-Max quantizer achieves SQNR = 26.54 dB compared to 24.1 dB for uniform quantization.""",
    ),
    (
        "polish_text",
        """Kwantyzacja dużych modeli językowych polega na obniżeniu precyzji liczbowej wag oraz stanów pośrednich z szesnastobitowego formatu zmiennoprzecinkowego (BF16 lub FP16) do reprezentacji ośmio-, sześcio-, pięcio- lub czterobitowej. W architekturach hybrydowych łączących liniową uwagę rekurencyjną z rzadką uwagą opartą na indeksowaniu (DSA) oraz rzadkimi sieciami ekspertów (MoE), głównym wąskim gardłem podczas generowania pojedynczych tokenów nie jest moc obliczeniowa jednostek macierzowych, lecz przepustowość pamięci zunifikowanej. Każdy wygenerowany token wymaga odczytania wszystkich aktywnych wag pnia gęstego oraz wybranego podzbioru ekspertów. Zastosowanie losowej transformacji Walsha-Hadamarda przed kwantyzacją Lloyda-Maksa spłaszcza wartości odstające, co pozwala zachować rozkład prawdopodobieństwa wyjściowych logitów niemal identyczny z modelem wzorcowym przy dwukrotnym lub trzykrotnym zmniejszeniu transferu danych z pamięci. W przypadku warstw z aktywacją kwadratowego ReLU ponad osiemdziesiąt procent neuronów przyjmuje dokładnie wartość zero, dzięki czemu odpowiedni układ transponowany macierzy wyjściowej umożliwia całkowicie bezstratne pomijanie nieaktywnych kolumn podczas obliczeń na układach Apple Silicon.""",
    ),
    (
        "json_tool_calling",
        """{"conversation_id": "conv_94812", "model": "nemochonk-nano-95b", "tools": [{"type": "function", "function": {"name": "query_telemetry", "description": "Fetch GPU kernel latency and memory bandwidth metrics for a benchmark run.", "parameters": {"type": "object", "properties": {"run_id": {"type": "string"}, "metrics": {"type": "array", "items": {"type": "string", "enum": ["ttft_ms", "tpot_ms", "bw_gbps", "kl_nats", "peak_vram_gib"]}}, "percentiles": {"type": "array", "items": {"type": "number"}}}, "required": ["run_id", "metrics"]}}}], "messages": [{"role": "user", "content": "Compare run_2026_12_a and run_2026_12_b on tpot_ms and bw_gbps at p50 and p99."}, {"role": "assistant", "tool_calls": [{"id": "call_001", "type": "function", "function": {"name": "query_telemetry", "arguments": "{\"run_id\": \"run_2026_12_a\", \"metrics\": [\"tpot_ms\", \"bw_gbps\", \"kl_nats\"], \"percentiles\": [50, 99]}"}}, {"id": "call_002", "type": "function", "function": {"name": "query_telemetry", "arguments": "{\"run_id\": \"run_2026_12_b\", \"metrics\": [\"tpot_ms\", \"bw_gbps\", \"kl_nats\"], \"percentiles\": [50, 99]}"}}]}, {"role": "tool", "tool_call_id": "call_001", "content": "{\"run_id\": \"run_2026_12_a\", \"tpot_ms\": {\"p50\": 6.42, \"p99\": 7.18}, \"bw_gbps\": {\"p50\": 548.2, \"p99\": 531.0}, \"kl_nats\": 0.0018}"}, {"role": "tool", "tool_call_id": "call_002", "content": "{\"run_id\": \"run_2026_12_b\", \"tpot_ms\": {\"p50\": 5.11, \"p99\": 5.64}, \"bw_gbps\": {\"p50\": 562.7, \"p99\": 544.9}, \"kl_nats\": 0.0031}"}]}""",
    ),
    (
        "technical_systems",
        """Modern unified-memory accelerators such as Apple M5 Max eliminate the PCIe transfer boundary between host DRAM and GPU compute units, placing up to 128 GiB of coherent LPDDR5X memory behind a wide multi-channel fabric delivering over 600 GB/s of sustained streaming bandwidth. However, achieving peak effective throughput during autoregressive LLM decoding requires careful alignment between weight layout, cache-line granularity, and threadgroup cooperative loads. Each 128-byte cache line must be consumed coalesced across SIMD lanes with zero bank conflicts and zero unaligned bit-unpacking stalls. In a hybrid Mixture-of-Experts architecture with 512 total experts and top-10 routing per token, the routed expert pool occupies 46 GiB in packed 4-bit MXFP4 format, yet only 893 MiB is read per token. Consequently, the dense trunk—composed of 32 Gated DeltaProduct linear-attention mixers, 8 sparse multi-query attention layers, 28 shared experts, 4 dense FFNs, and a 262K-vocabulary unembedding head—dominates per-token bandwidth unless compressed aggressively with Hessian-calibrated 5-bit and 6-bit formats. Moreover, speculative Multi-Token Prediction (MTP) amortizes every weight fetch across 2.5 to 3.5 verified tokens per forward pass, shifting decode from strictly memory-bound toward balanced tensor-core utilization.""",
    ),
    (
        "chat_reasoning_eval",
        """User: Explain why a 3-stream WideResidual connection with learned sigmoid read/write gates and bounded retention (1 - 0.1 * sigmoid(-r)) can outperform a standard single-stream residual connection in deep hybrid GDP/DSA networks, and show how to fuse the write-and-read step in Metal.
Assistant: <think>
Let's break down the architectural advantages of 3-stream WideResidual:
1. Information routing across parallel lanes: Unlike a single additive residual stream where every sublayer writes into and reads from the same 3072-dim subspace, maintaining S=3 parallel streams gives the network 3x residual bandwidth (9216 dims) at negligible parameter cost (9 scalars per sublayer).
2. Soft forgetting via bounded retention: Each stream multiplies its prior value by r_s = 1 - 0.1 * sigmoid(-retention_logit_s) in [0.9, 1.0], preventing unbounded activation norm growth across 72 sublayers while guaranteeing stable gradient flow (retention >= 0.9).
3. Shortcut MoE synergy: Because the routed MoE reads streams BEFORE the attention mixer writes its update, the MoE and mixer execute cleanly in parallel, cutting critical-path latency without sacrificing residual expressivity.
</think>
A 3-stream WideResidual architecture expands the inter-layer communication channel from 3,072 to 9,216 floats while adding only 9 learned scalars per sublayer. Its bounded retention factor r_s in [0.9, 1.0] stabilizes deep 72-sublayer dynamics, and in Metal 4.1 the previous sublayer's write, next sublayer's weighted read, and RMSNorm fuse into a single bandwidth-optimal kernel reading streams once.""",
    ),
    (
        "long_algorithm_trace",
        """Consider the design of a lock-free multi-producer single-consumer radix trie used for KV-cache prefix sharing across concurrent inference sessions. Each node in the trie corresponds to a fixed-size page of 64 consecutive token IDs hashed via BLAKE3-256 over the cumulative prefix (parent_hash || page_tokens). When a new prompt arrives, the scheduler traverses the trie from the root, matching complete 64-token pages in O(L/64) hash lookups. Matched pages increment an atomic reference count and are directly mapped into the request's logical block table without recomputing attention keys, values, or Gated DeltaProduct recurrent states—provided that the Gated DeltaProduct state checkpoint was emitted on the matching 64-token alignment boundary. When GPU memory pressure exceeds the high-watermark threshold, an LRU eviction daemon walks leaf nodes with refcount == 0, demoting cold KV pages asynchronously to NVMe storage via direct I/O while preserving their metadata handles in the L1 directory. Upon a cache hit on an evicted L2 page, DMA prefetch pipelines overlap SSD reads with prompt tokenization and early dense-layer execution, reducing time-to-first-token by over 80% on multi-turn agentic workloads with 100K-token system prompts.""",
    ),
]

# STRICTLY DISJOINT Calibration Corpus (16 diverse sequences across all 6 domains, ZERO overlap with EVAL!)
CALIB_CORPUS_RAW: list[str] = [
    # 1. Science / biology prose
    """Photosynthetic organisms convert solar photons into chemical energy through two coupled protein complexes embedded in the thylakoid membrane: Photosystem II and Photosystem I. When chlorophyll pigments absorb light around 680 nanometers, an excited electron is transferred through pheophytin and plastoquinone to the cytochrome b6f complex, pumping protons into the thylakoid lumen. The resulting electrochemical gradient drives ATP synthase like a molecular turbine, while water oxidation at the manganese-calcium cluster replenishes lost electrons and releases molecular oxygen. Downstream in the Calvin-Benson cycle, the enzyme RuBisCO fixes atmospheric carbon dioxide onto ribulose-1,5-bisphosphate, producing three-carbon sugars that fuel cellulose synthesis, starch storage, and cellular respiration across virtually every terrestrial ecosystem on Earth.""",
    # 2. History / economics prose
    """During the late nineteenth century, the completion of transcontinental railways and submarine telegraph cables compressed global commodity markets in ways that startled contemporary merchants. Grain prices in Chicago, Liverpool, and Odessa began converging within hours rather than weeks, as arbitrageurs wired shipping orders ahead of steamships crossing the Atlantic. Standardizing railroad track gauges, refrigerated freight cars, and uniform grain-grading rules turned perishable harvests into fungible financial contracts traded on futures exchanges. Yet this integration also transmitted local credit shocks across borders at unprecedented speed, forcing central banks to invent lender-of-last-resort doctrines and coordinated gold-reserve policies.""",
    # 3. Python numerical & async code
    """```python
import asyncio
import heapq
from collections import defaultdict

async def dijkstra_parallel(adj: dict[int, list[tuple[int, float]]], sources: list[int]) -> dict[int, dict[int, float]]:
    async def solve_one(src: int) -> tuple[int, dict[int, float]]:
        dist = defaultdict(lambda: float("inf"))
        dist[src] = 0.0
        pq: list[tuple[float, int]] = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u]:
                continue
            for v, w in adj.get(u, ()):
                nd = d + w
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(pq, (nd, v))
            await asyncio.sleep(0)
        return src, dict(dist)
    pairs = await asyncio.gather(*(solve_one(s) for s in sources))
    return dict(pairs)
```""",
    # 4. Rust & SQL code
    """```rust
pub fn binary_search_first_ge(slice: &[i64], target: i64) -> usize {
    let (mut lo, mut hi) = (0usize, slice.len());
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if slice[mid] < target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}
```
```sql
WITH daily_stats AS (
    SELECT service_name, DATE_TRUNC('day', ts) AS day,
           PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms,
           COUNT(*) AS total_reqs,
           SUM(CASE WHEN status_code >= 500 THEN 1 ELSE 0 END) AS err_5xx
    FROM http_access_logs
    WHERE ts >= NOW() - INTERVAL '14 days'
    GROUP BY 1, 2
)
SELECT service_name, day, ROUND(p95_ms::numeric, 2) AS p95_ms,
       ROUND(100.0 * err_5xx / NULLIF(total_reqs, 0), 4) AS err_pct
FROM daily_stats ORDER BY day DESC, err_pct DESC;
```""",
    # 5. Math: calculus & probability
    """Theorem (Chernoff-Hoeffding Bound): Let X_1, ..., X_n be independent random variables taking values in [a_i, b_i], and let S_n = sum_{i=1}^n X_i with mean mu = E[S_n]. Then for any t > 0, P(S_n - mu >= t) <= exp(-2 t^2 / sum_{i=1}^n (b_i - a_i)^2). Proof: Apply Markov's inequality to exp(s (S_n - mu)) for s > 0, factor the expectation by independence, bound each moment generating function via Hoeffding's lemma E[exp(s (X_i - E[X_i]))] <= exp(s^2 (b_i - a_i)^2 / 8), and optimize over s = 4t / sum (b_i - a_i)^2. As an application, estimating the mean of a Bernoulli random variable within additive error epsilon = 0.01 with confidence 99% requires at most n = ceil(ln(200) / (2 * 0.0001)) = 26,492 independent samples.""",
    # 6. Math: number theory & combinatorics
    """Let p be an odd prime and consider the multiplicative group (Z/pZ)^*. Because Z/pZ is a finite field, the polynomial x^d - 1 has at most d roots for every divisor d of p - 1, which implies that (Z/pZ)^* is cyclic of order p - 1. By Euler's criterion, an integer a coprime to p is a quadratic residue modulo p if and only if a^{(p-1)/2} == 1 (mod p). Furthermore, the law of quadratic reciprocity states that for distinct odd primes p and q, (p/q)(q/p) = (-1)^{((p-1)/2)((q-1)/2)}. In enumerative combinatorics, the number of balanced parenthesizations of length 2n equals the n-th Catalan number C_n = (1/(n+1)) * binomial(2n, n), whose ordinary generating function satisfies x C(x)^2 - C(x) + 1 = 0.""",
    # 7. Polish prose (history & geography)
    """Karpaty stanowią jeden z najważniejszych łańcuchów górskich Europy Środkowej, rozciągając się łukiem o długości ponad tysiąca trzystu kilometrów od okolic Bratysławy aż po Żelazną Bramę nad Dunajem. W granicach Polski najwyższą częścią tego pasma są Tatry, gdzie granitowe szczyty wznoszą się powyżej dwóch tysięcy pięciuset metrów nad poziomem morza, tworząc unikalne piętra roślinności od regla dolnego po piętro turniowe. Wody spływające ze stoków karpackich zasilają dorzecza Wisły oraz Dunaju, a budowa geologiczna fliszu karpackiego decyduje o rzeźbie łagodnych grzbietów Beskidów i Bieszczadów. Przez stulecia przełęcze górskie pełniły funkcję szlaków handlowych łączących miasta Małopolski z Niziną Węgierską.""",
    # 8. Polish technical (compilers & OS)
    """Współczesne kompilatory optymalizujące, takie jak LLVM, przekształcają kod źródłowy w pośrednią reprezentację w postaci pojedynczego statycznego przypisania (SSA). Dzięki temu każda zmienna wirtualna jest definiowana dokładnie raz, co radykalnie upraszcza analizę przepływu danych, propagację stałych, eliminację martwego kodu oraz wektoryzację pętli na instrukcje SIMD. Na etapie generowania kodu maszynowego alokator rejestrów rozwiązuje problem kolorowania grafu kolizji, starając się minimalizować kosztowne odkładanie wartości na stos. W przypadku jąder obliczeniowych uruchamianych na procesorach graficznych kluczowe znaczenie ma dodatkowo kontrola użycia rejestrów przypadających na wątek, ponieważ zbyt wysoka presja rejestrowa obniża obłożenie jednostek wykonawczych i ogranicza ukrywanie opóźnień dostępu do pamięci.""",
    # 9. JSON API & Kubernetes config
    """{"apiVersion": "apps/v1", "kind": "Deployment", "metadata": {"name": "inference-gateway", "namespace": "prod-ml", "labels": {"app": "gateway", "tier": "edge"}}, "spec": {"replicas": 6, "strategy": {"type": "RollingUpdate", "rollingUpdate": {"maxSurge": 2, "maxUnavailable": 0}}, "template": {"spec": {"containers": [{"name": "proxy", "image": "registry.internal/gateway:4.12.3", "ports": [{"containerPort": 8443}], "resources": {"requests": {"cpu": "2000m", "memory": "4Gi"}, "limits": {"cpu": "4000m", "memory": "8Gi"}}, "readinessProbe": {"httpGet": {"path": "/healthz", "port": 8443}, "initialDelaySeconds": 5, "periodSeconds": 10}}]}}}}""",
    # 10. JSON tool-use workflow (travel/booking)
    """{"task": "plan_itinerary", "constraints": {"origin": "WAW", "destination": "ZRH", "max_budget_eur": 450, "cabin": "economy", "direct_only": true}, "tool_trace": [{"step": 1, "tool": "search_flights", "args": {"from": "WAW", "to": "ZRH", "date": "2026-05-14", "direct": true}, "result": [{"flight": "LO411", "dep": "07:25", "arr": "09:30", "eur": 189}, {"flight": "LX1349", "dep": "14:40", "arr": "16:45", "eur": 215}]}, {"step": 2, "tool": "check_weather", "args": {"city": "Zurich", "date": "2026-05-14"}, "result": {"temp_c": 17, "precip_prob": 0.25, "summary": "Partly cloudy"}}], "recommendation": {"flight": "LO411", "reason": "Lowest fare under budget with morning arrival."}}""",
    # 11. Distributed systems / databases
    """In log-structured merge-tree (LSM) storage engines such as RocksDB and Pebble, incoming writes append sequentially to a write-ahead log and populate an in-memory sorted MemTable, achieving high random-write throughput without in-place disk seeks. Once a MemTable reaches its size limit, it becomes immutable and flushes to Level-0 sorted string tables (SSTables). Background compaction merges overlapping key ranges across levels using leveled or tiered strategies, reclaiming deleted tombstones and bounding read amplification. Bloom filters stored per SSTable block eliminate unnecessary disk reads for missing keys, while block caches retain hot index and data blocks in RAM.""",
    # 12. Hardware / signal processing
    """In orthogonal frequency-division multiplexing (OFDM), a high-rate bitstream is partitioned across hundreds of closely spaced narrowband subcarriers synthesized efficiently via an Inverse Fast Fourier Transform (IFFT). Prepending a cyclic prefix longer than the channel impulse response transforms linear multipath convolution into circular convolution, enabling single-tap frequency-domain equalization per subcarrier at the receiver. Pilot symbols inserted on a known time-frequency grid track carrier frequency offset and phase noise, while soft-decision LDPC decoding approaches the Shannon capacity limit within a fraction of a decibel.""",
    # 13. C++20 SIMD / Metal shading
    """```cpp
#include <arm_neon.h>
#include <cstddef>

float dot_f32_neon(const float* a, const float* b, size_t n) noexcept {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) sum += a[i] * b[i];
    return sum;
}
```""",
    # 14. Chat Q&A on ML / attention
    """User: Why do sliding-window or sparse attention layers still pair well with linear-attention layers in modern 100K-context models?
Assistant: Linear-attention layers such as Gated DeltaNet compress history into a fixed-size recurrent state matrix S of size d_v x d_k per head, giving O(1) memory and compute per decode token regardless of context length. However, fixed-size states have bounded associative recall capacity for exact verbatim needle retrieval across hundreds of thousands of tokens. Interleaving periodic sparse attention layers (for example 1 DSA layer every 4 GDP layers) provides exact random-access retrieval over the top-2048 relevant past tokens while keeping KV cache memory 8x smaller than full attention.""",
    # 15. Finance / statistics prose
    """Portfolio optimization under mean-variance theory faces severe estimation risk when sample covariance matrices are inverted directly in high dimensions. Small eigenvalues driven by finite-sample noise get amplified disproportionately by Sigma^{-1}, producing unstable leveraged weights that perform poorly out of sample. Ledoit-Wolf shrinkage remedies this by taking a convex combination of the sample covariance matrix and a structured target such as the constant-correlation or scaled-identity matrix, with optimal shrinkage intensity derived asymptotically by minimizing expected Frobenius loss.""",
    # 16. Chemistry / physics prose
    """Superconducting transmon qubits operate at millikelvin temperatures inside dilution refrigerators to suppress thermal excitations well below their 4 to 6 gigahertz transition frequencies. By shunting a Josephson junction with a large capacitance, the transmon exponentially reduces sensitivity to charge noise at the cost of a modest anharmonicity around 200 to 300 megahertz. Microwave pulses shaped with DRAG envelopes implement single-qubit rotations in 20 nanoseconds while suppressing leakage to the second excited state, and tunable couplers mediate high-fidelity two-qubit CZ gates across planar processor lattices.""",
]


def build_disjoint_token_batches(
    model_dir: str | Path,
    eval_seq_len: int = 256,
    calib_seq_len: int = 256,
) -> tuple[torch.Tensor, list[str], torch.Tensor]:
    """Tokenize eval and calibration corpora via official Tekken v15 and verify strict disjointness."""
    reqs = []
    for _, txt in EVAL_CORPUS_RAW:
        reqs.append({"mode": "raw_encode", "text": txt, "bos": True})
    for txt in CALIB_CORPUS_RAW:
        reqs.append({"mode": "raw_encode", "text": txt, "bos": True})
    res = tokenize_with_mistral_common(model_dir, reqs)

    n_eval = len(EVAL_CORPUS_RAW)
    eval_rows = []
    eval_cats = []
    for i, (cat, _) in enumerate(EVAL_CORPUS_RAW):
        toks = res[i]["tokens"]
        if len(toks) < eval_seq_len:
            # Repeat cleanly only if slightly short (shouldn't happen for our ~260-350 tok texts)
            toks = (toks * ((eval_seq_len // len(toks)) + 2))[:eval_seq_len]
        else:
            toks = toks[:eval_seq_len]
        eval_rows.append(toks)
        eval_cats.append(cat)

    calib_rows = []
    for i in range(n_eval, len(res)):
        toks = res[i]["tokens"]
        if len(toks) < calib_seq_len:
            toks = (toks * ((calib_seq_len // len(toks)) + 2))[:calib_seq_len]
        else:
            toks = toks[:calib_seq_len]
        calib_rows.append(toks)

    eval_t = torch.tensor(eval_rows, dtype=torch.long)
    calib_t = torch.tensor(calib_rows, dtype=torch.long)

    # Anti-leakage check: zero shared 16-gram windows between eval and calib!
    eval_ngrams = {tuple(row[j : j + 16]) for row in eval_rows for j in range(0, len(row) - 16, 4)}
    calib_ngrams = {tuple(row[j : j + 16]) for row in calib_rows for j in range(0, len(row) - 16, 4)}
    overlap = eval_ngrams & calib_ngrams
    assert len(overlap) == 0, f"Calibration/eval leakage detected: {len(overlap)} overlapping 16-grams!"
    return eval_t, eval_cats, calib_t


# =============================================================================
# 4. Tensor Classification, Hessian Site Mapping & Exact Byte Accounting
# =============================================================================
def build_trunk_linear_specs(
    model: NemoChonkModel,
) -> dict[str, dict[str, Any]]:
    """Map every quantizable dense trunk + lm_head weight to its functional role, Hessian site, and shape."""
    cfg = model.cfg
    specs: dict[str, dict[str, Any]] = {}

    for block in cfg.blocks:
        b = block.block_idx
        mp = f"layers.{block.mixer_sublayer_idx}"
        if block.is_gdp:
            for proj, role in [
                ("wq", "gdp_wq"),
                ("wk", "gdp_wk"),
                ("wv", "gdp_wv"),
                ("wo_gate", "gdp_wo_gate"),
            ]:
                k = f"{mp}.attention.{proj}.weight"
                specs[k] = {
                    "role": role,
                    "hess_key": f"B{b}.gdp_in",
                    "block_idx": b,
                    "shape": tuple(model.weights[k].shape),
                    "has_qscale": f"{mp}.attention.{proj}.qscale_weight" in model.qscales,
                }
            k_wo = f"{mp}.attention.wo.weight"
            specs[k_wo] = {
                "role": "gdp_wo",
                "hess_key": f"B{b}.gdp_out",
                "block_idx": b,
                "shape": tuple(model.weights[k_wo].shape),
                "has_qscale": f"{mp}.attention.wo.qscale_weight" in model.qscales,
            }
        else:
            for proj in ("wq", "wk", "wv"):
                k = f"{mp}.attention.{proj}.weight"
                specs[k] = {
                    "role": "dsa_qkv",
                    "hess_key": f"B{b}.dsa_in",
                    "block_idx": b,
                    "shape": tuple(model.weights[k].shape),
                    "has_qscale": f"{mp}.attention.{proj}.qscale_weight" in model.qscales,
                }
            k_wo = f"{mp}.attention.wo.weight"
            specs[k_wo] = {
                "role": "dsa_wo",
                "hess_key": f"B{b}.dsa_out",
                "block_idx": b,
                "shape": tuple(model.weights[k_wo].shape),
                "has_qscale": f"{mp}.attention.wo.qscale_weight" in model.qscales,
            }
            k_iwq = f"{mp}.attention.indexer.wq_b.weight"
            specs[k_iwq] = {
                "role": "dsa_idx_wq",
                "hess_key": f"B{b}.idx_qin",
                "block_idx": b,
                "shape": tuple(model.weights[k_iwq].shape),
                "has_qscale": f"{mp}.attention.indexer.wq_b.qscale_weight" in model.qscales,
            }

        if block.is_dense_ffn:
            assert block.ffn_sublayer_idx is not None
            fp = f"layers.{block.ffn_sublayer_idx}"
            k1 = f"{fp}.ffn.ffn.w1.weight"
            k2 = f"{fp}.ffn.ffn.w2.weight"
            specs[k1] = {
                "role": "dense_w1",
                "hess_key": f"B{b}.dense_w1",
                "block_idx": b,
                "shape": tuple(model.weights[k1].shape),
                "has_qscale": f"{fp}.ffn.ffn.w1.qscale_weight" in model.qscales,
            }
            specs[k2] = {
                "role": "dense_w2",
                "hess_key": f"B{b}.dense_w2",
                "block_idx": b,
                "shape": tuple(model.weights[k2].shape),
                "has_qscale": f"{fp}.ffn.ffn.w2.qscale_weight" in model.qscales,
            }
        elif block.is_moe:
            k_sw1 = f"{mp}.shared_experts.w1.weight"
            k_sw2 = f"{mp}.shared_experts.w2.weight"
            k_dn = f"{mp}.routed_expert_down_proj.weight"
            k_up = f"{mp}.routed_expert_up_proj.weight"
            specs[k_sw1] = {
                "role": "shared_w1",
                "hess_key": f"B{b}.sh_w1",
                "block_idx": b,
                "shape": tuple(model.weights[k_sw1].shape),
                "has_qscale": f"{mp}.shared_experts.w1.qscale_weight" in model.qscales,
            }
            specs[k_sw2] = {
                "role": "shared_w2",
                "hess_key": f"B{b}.sh_w2",
                "block_idx": b,
                "shape": tuple(model.weights[k_sw2].shape),
                "has_qscale": f"{mp}.shared_experts.w2.qscale_weight" in model.qscales,
            }
            specs[k_dn] = {
                "role": "moe_latent",
                "hess_key": f"B{b}.moe_down",
                "block_idx": b,
                "shape": tuple(model.weights[k_dn].shape),
                "has_qscale": False,
            }
            specs[k_up] = {
                "role": "moe_latent",
                "hess_key": f"B{b}.moe_up",
                "block_idx": b,
                "shape": tuple(model.weights[k_up].shape),
                "has_qscale": False,
            }

    specs["output.weight"] = {
        "role": "lm_head",
        "hess_key": "lm_head",
        "block_idx": -1,
        "shape": tuple(model.weights["output.weight"].shape),
        "has_qscale": False,
    }
    return specs


def bytes_for_scheme(shape: tuple[int, ...], scheme: str) -> int:
    """Exact HMQ / MXFP8 / BF16 physical storage bytes matching `include/hm/quant_spec.hpp`."""
    N, K = shape
    if scheme == "bf16":
        return N * K * 2
    if scheme in ("mxfp8_qscale", "mxfp8_online"):
        # 1 B FP8 weight + 1 B E8M0 scale per 32 weights = 33/32 B/param
        return N * K + N * (K // 32)
    if scheme == "a8_rtn":
        # 64 B data + 4 B scale_bias per 64 weights = 68 B / 64 weights
        return N * (K // 64) * 68
    if scheme in ("a6_rtn", "a6_gptq"):
        # 48 B data + 4 B scale_bias per 64 weights = 52 B / 64 weights
        return N * (K // 64) * 52
    if scheme == "a6_t_inline":
        # K * (N/256) * 208 B = 52 B / 64 weights (exact same storage as a6, inline transposed!)
        return K * (N // 256) * 208
    if scheme in ("a4_rtn", "a4_gptq"):
        # 32 B data + 4 B scale_bias per 64 weights = 36 B / 64 weights
        return N * (K // 64) * 36
    if scheme == "rht128_lm5":
        # 80 B (lo4 64B + hi1 16B) + 2 B FP16 scale per 128 weights = 82 B / 128 weights
        return N * (K // 128) * 82
    if scheme == "rht128_lm4":
        # 64 B nibbles + 2 B FP16 scale per 128 weights = 66 B / 128 weights
        return N * (K // 128) * 66
    if scheme == "rht_lm3":
        # 24 B + 2 B BF16 scale per 64 weights = 26 B / 64 weights
        return N * (K // 64) * 26
    raise ValueError(f"Unknown scheme: {scheme}")


def compute_candidate_memory_budget(
    specs: dict[str, dict[str, Any]],
    scheme_map: dict[str, str],
    dense_w2_zero_frac: float,
    shared_w2_zero_frac: float,
    *,
    vision_scheme: str = "a6_rtn",
    mtp_dense_bytes: int = 90 * 1024 * 1024,
) -> dict[str, float]:
    """Exact byte budget: decode bytes/tok (dense & sparse-w2-adjusted), GPU GiB, Disk GiB."""
    # Fixed protected trunk weights (moe_router 84 + gdp_gates 18 + idx_small 6.19 + conv 4.12 + norms 0.88 MiB)
    protected_trunk_bytes = int(113.19 * 1024 * 1024)
    # Packed MXFP4 routed experts (28 trunk layers = 45,696 MiB; 1 MTP = 1,632 MiB)
    trunk_mxfp4_total = 45696 * 1024 * 1024
    mtp_mxfp4_total = 1632 * 1024 * 1024
    active_mxfp4_per_tok = trunk_mxfp4_total * (10.0 / 512.0)  # 892.50 MiB/tok
    embed_bytes = 1536 * 1024 * 1024  # CPU-mmapable in HeavyMetal!

    # Vision encoder linear bytes (1668.28M params -> 3182 MiB BF16 + 2.54 MiB protected)
    vis_bf16 = 3182 * 1024 * 1024
    vis_ratio = {
        "bf16": 1.0,
        "a8_rtn": 68.0 / 128.0,
        "a6_rtn": 52.0 / 128.0,
        "a4_rtn": 36.0 / 128.0,
    }[vision_scheme]
    vision_bytes = int(vis_bf16 * vis_ratio) + int(2.54 * 1024 * 1024)

    quant_trunk_bytes = 0
    lm_head_bytes = 0
    sparse_saved_bytes = 0.0

    for k, sp in specs.items():
        sch = scheme_map[k]
        nb = bytes_for_scheme(sp["shape"], sch)
        if sp["role"] == "lm_head":
            lm_head_bytes += nb
        else:
            quant_trunk_bytes += nb
            if sch == "a6_t_inline":
                if sp["role"] == "dense_w2":
                    sparse_saved_bytes += nb * dense_w2_zero_frac
                elif sp["role"] == "shared_w2":
                    sparse_saved_bytes += nb * shared_w2_zero_frac

    trunk_plus_head_dense_read = quant_trunk_bytes + protected_trunk_bytes + lm_head_bytes
    total_read_dense = trunk_plus_head_dense_read + active_mxfp4_per_tok
    total_read_sparse = total_read_dense - sparse_saved_bytes

    # Text-only GPU resident (trunk + lm_head + 28L MXFP4 + MTP; embed on CPU-mmap)
    gpu_text_bytes = (
        quant_trunk_bytes + protected_trunk_bytes + lm_head_bytes
        + trunk_mxfp4_total + mtp_mxfp4_total + mtp_dense_bytes
    )
    gpu_vlm_bytes = gpu_text_bytes + vision_bytes
    disk_vlm_bytes = gpu_vlm_bytes + embed_bytes

    G = float(1024 ** 3)
    return {
        "trunk_head_gib": trunk_plus_head_dense_read / G,
        "total_read_gib_per_tok": total_read_dense / G,
        "sparse_read_gib_per_tok": total_read_sparse / G,
        "gpu_text_gib": gpu_text_bytes / G,
        "gpu_vlm_gib": gpu_vlm_bytes / G,
        "disk_vlm_gib": disk_vlm_bytes / G,
    }


# =============================================================================
# 5. Exact Logit Metrics & Hessian Collection
# =============================================================================
@torch.no_grad()
def evaluate_logits_against_teacher(
    model: NemoChonkModel,
    eval_ids: torch.Tensor,
    eval_cats: list[str],
    teacher_h_cpu: torch.Tensor,  # [R, S, D] BF16
    teacher_head_cpu: torch.Tensor,  # [V, D] BF16
    *,
    kv_mode: str = "bf16",
    indexer_fp8: bool = True,
    act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
    routed_act_mxfp8: bool = False,
    sparsity: SparsityAccumulator | None = None,
    cand_head_override: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Run batched forward on eval_ids (ONE single pass over MXFP4 experts!) and compute exact metrics."""
    dev = model.device
    R, S = eval_ids.shape
    t0 = time.time()

    # Single batched forward over all R sequences (8x fewer MXFP4 dequants!)
    h_cand = model.forward(
        eval_ids.to(dev),
        kv_mode=kv_mode,
        indexer_fp8=indexer_fp8,
        return_hidden_only=True,
        act_quant_fn=act_quant_fn,
        routed_act_mxfp8=routed_act_mxfp8,
        sparsity=sparsity,
    )  # [R, S, D]

    q_head = cand_head_override if cand_head_override is not None else model.weights["output.weight"]
    t_head_dev = teacher_head_cpu.to(dev)

    kl_all, t1_all, t5_all, hcm_all, hcf_all, nll_t_all, nll_q_all, cos_all = [], [], [], [], [], [], [], []
    per_domain_kl: dict[str, list[float]] = {}

    # Compute exact FP32 logits row-by-row to bound MPS peak memory (~260 MiB per row)
    for r in range(R):
        ht = teacher_h_cpu[r, :-1].to(dev)  # [S-1, D]
        hq = h_cand[r, :-1]  # [S-1, D]
        tgt = eval_ids[r, 1:].to(dev)  # [S-1]

        ol = F.linear(ht.float(), t_head_dev.float())  # [S-1, V] FP32
        ql = F.linear(hq.float(), q_head.float())  # [S-1, V] FP32

        log_pt = F.log_softmax(ol, dim=-1)
        log_pq = F.log_softmax(ql, dim=-1)
        pt = log_pt.exp()
        kl = (pt * (log_pt - log_pq)).sum(dim=-1).clamp_min(0.0)  # [S-1]

        t_argmax = ol.argmax(dim=-1)
        q_argmax = ql.argmax(dim=-1)
        t1 = (t_argmax == q_argmax)
        q_top5 = ql.topk(5, dim=-1).indices
        t5 = (q_top5 == t_argmax.unsqueeze(-1)).any(dim=-1)

        p_max = pt.max(dim=-1).values
        hcm = p_max >= 0.80
        hcf = hcm & (~t1)

        nll_t = -log_pt.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        nll_q = -log_pq.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        cos = F.cosine_similarity(ol, ql, dim=-1)

        assert torch.isfinite(kl).all(), f"Non-finite KL on row {r}!"
        kl_np = kl.cpu().numpy().astype(np.float64)
        kl_all.append(kl_np)
        t1_all.append(t1.cpu().numpy())
        t5_all.append(t5.cpu().numpy())
        hcm_all.append(hcm.cpu().numpy())
        hcf_all.append(hcf.cpu().numpy())
        nll_t_all.append(nll_t.cpu().numpy().astype(np.float64))
        nll_q_all.append(nll_q.cpu().numpy().astype(np.float64))
        cos_all.append(cos.cpu().numpy().astype(np.float64))
        per_domain_kl.setdefault(eval_cats[r], []).append(float(kl_np.mean()))

        del ol, ql, log_pt, log_pq, pt

    del h_cand, t_head_dev
    if dev.type == "mps":
        torch.mps.empty_cache()

    kl_v = np.concatenate(kl_all)
    t1_v = np.concatenate(t1_all)
    t5_v = np.concatenate(t5_all)
    hcm_v = np.concatenate(hcm_all)
    hcf_v = np.concatenate(hcf_all)
    nll_t_v = np.concatenate(nll_t_all)
    nll_q_v = np.concatenate(nll_q_all)
    cos_v = np.concatenate(cos_all)

    ppl_t = float(np.exp(nll_t_v.mean()))
    ppl_q = float(np.exp(nll_q_v.mean()))
    return {
        "n_tokens": int(kl_v.size),
        "kl_mean": float(kl_v.mean()),
        "kl_p95": float(np.percentile(kl_v, 95)),
        "top1_pct": float(100.0 * t1_v.mean()),
        "top5_pct": float(100.0 * t5_v.mean()),
        "hc80_flip_pct": float(100.0 * hcf_v.sum() / max(int(hcm_v.sum()), 1)),
        "logit_cos": float(cos_v.mean()),
        "ppl_teacher": ppl_t,
        "ppl_cand": ppl_q,
        "delta_ppl": ppl_q - ppl_t,
        "per_domain_kl": {k: round(float(np.mean(v)), 6) for k, v in per_domain_kl.items()},
        "elapsed_s": round(time.time() - t0, 2),
    }


@torch.no_grad()
def collect_hessians(
    model: NemoChonkModel,
    calib_ids: torch.Tensor,
    batch_size: int = 8,
) -> dict[str, torch.Tensor]:
    """Collect exact FP64 input-activation Hessians H = (1/N) X^T X for every trunk site + lm_head."""
    dev = model.device
    R, S = calib_ids.shape
    H_acc: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}

    def hook(site_key: str, x: torch.Tensor) -> None:
        xf = x.reshape(-1, x.shape[-1]).float()
        n = xf.shape[0]
        # Compute X^T X on MPS in FP32, accumulate into CPU FP64!
        xtx = (xf.T @ xf).cpu().double()
        if site_key not in H_acc:
            H_acc[site_key] = xtx
            counts[site_key] = n
        else:
            H_acc[site_key].add_(xtx)
            counts[site_key] += n

    t0 = time.time()
    for b0 in range(0, R, batch_size):
        b1 = min(R, b0 + batch_size)
        _ = model.forward(
            calib_ids[b0:b1].to(dev),
            kv_mode="bf16",
            indexer_fp8=False,
            return_hidden_only=True,
            hess_hook=hook,
        )
        print(f"[hess] processed calibration batch {b0}:{b1} / {R} ({time.time() - t0:.1f}s)", flush=True)

    # Normalize by token count & store as FP32 symmetric matrices to keep RAM compact (~6.5 GiB)
    H_out: dict[str, torch.Tensor] = {}
    for k, mat in H_acc.items():
        mat.div_(max(counts[k], 1))
        H_out[k] = (0.5 * (mat + mat.T)).float()
    del H_acc
    gc.collect()
    print(f"[hess] collected {len(H_out)} site Hessians over {R * S} calibration tokens in {time.time() - t0:.1f}s", flush=True)
    return H_out


# =============================================================================
# 6. Candidate Weight Builder with Cholesky & Quantized Weight Caching
# =============================================================================
class QuantWeightBank:
    """Caches Cholesky factors and quantized weights per (tensor_key, scheme) so multi-candidate
    sweeps NEVER recompute the same LDLQ/GPTQ weight twice!"""

    def __init__(
        self,
        model: NemoChonkModel,
        specs: dict[str, dict[str, Any]],
        hessians: dict[str, torch.Tensor],
    ) -> None:
        self.model = model
        self.specs = specs
        self.hessians = hessians
        self.dev = model.device
        # Keep BF16 CPU master copy of ONLY quantizable weights (~7.9 GiB CPU RAM)
        self.cpu_master: dict[str, torch.Tensor] = {
            k: model.weights[k].detach().cpu().clone() for k in specs
        }
        self._unrot_chol: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._rht_chol: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._q_cache: dict[tuple[str, str], torch.Tensor] = {}  # CPU BF16 cache of calibrated weights

    def get_unrot_chol(self, hess_key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if hess_key not in self._unrot_chol:
            self._unrot_chol[hess_key] = prepare_cholesky_U(self.hessians[hess_key], damp=0.01)
        return self._unrot_chol[hess_key]

    def get_rht_chol(
        self, hess_key: str, block: int = 128
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (hess_key, block)
        if key not in self._rht_chol:
            H = self.hessians[hess_key]
            K = int(H.shape[0])
            seed = nemochonk_rht_seed(hess_key)
            d_cpu = torch.from_numpy(hm_rht_signs_vec(seed, K))
            H_rot = apply_rht_hessian(H, d_cpu, block=block)
            dead, U, h_diag = prepare_cholesky_U(H_rot, damp=0.01)
            self._rht_chol[key] = (d_cpu, dead, U, h_diag)
        return self._rht_chol[key]

    @torch.no_grad()
    def get_quantized_weight_dev(self, w_key: str, scheme: str) -> torch.Tensor:
        if scheme == "bf16":
            return self.cpu_master[w_key].to(self.dev, non_blocking=True)
        # Fast RTN / MXFP8 schemes don't need CPU caching (compute directly on MPS in <1ms)
        if scheme in ("a8_rtn", "a6_rtn", "a4_rtn", "mxfp8_qscale", "mxfp8_online", "rht_lm3"):
            w_dev = self.cpu_master[w_key].to(self.dev, non_blocking=True)
            if scheme == "a8_rtn":
                return quantize_affine_g64_rtn(w_dev, 8)
            if scheme == "a6_rtn":
                return quantize_affine_g64_rtn(w_dev, 6)
            if scheme == "a4_rtn":
                return quantize_affine_g64_rtn(w_dev, 4)
            if scheme == "mxfp8_qscale":
                qs_key = w_key[:-len(".weight")] + ".qscale_weight"
                return quantize_mxfp8_weight_with_qscale(w_dev, self.model.qscales[qs_key])
            if scheme == "mxfp8_online":
                return quantize_mxfp8_online_weight(w_dev)
            if scheme == "rht_lm3":
                return quantize_rht_lm3_g64_rtn(w_dev, nemochonk_rht_seed(w_key))

        # Calibrated GPTQ / LDLQ schemes: compute once and cache on CPU BF16!
        ckey = (w_key, scheme)
        if ckey not in self._q_cache:
            w_dev = self.cpu_master[w_key].to(self.dev, non_blocking=True)
            hk = self.specs[w_key]["hess_key"]
            if scheme == "a6_gptq":
                q_dev = quantize_affine_g64_gptq(w_dev, self.get_unrot_chol(hk), bits=6)
            elif scheme == "a4_gptq":
                q_dev = quantize_affine_g64_gptq(w_dev, self.get_unrot_chol(hk), bits=4)
            elif scheme == "a6_t_inline":
                q_dev = quantize_affine6_t_inline_gptq(w_dev, self.get_unrot_chol(hk))
            elif scheme == "rht128_lm5":
                q_dev = quantize_rht_lm_ldlq(w_dev, self.get_rht_chol(hk, 128), LM5_V1_CODEBOOK, block=128)
            elif scheme == "rht128_lm4":
                q_dev = quantize_rht_lm_ldlq(w_dev, self.get_rht_chol(hk, 128), LM4_CODEBOOK, block=128)
            else:
                raise ValueError(f"Unknown calibrated scheme: {scheme}")
            self._q_cache[ckey] = q_dev.cpu()
            return q_dev
        return self._q_cache[ckey].to(self.dev, non_blocking=True)

    @torch.no_grad()
    def apply_scheme_map(
        self, scheme_map: dict[str, str], label: str, *, cache_schemes: set[str] | None = None
    ) -> float:
        t0 = time.time()
        for k, sch in scheme_map.items():
            q_dev = self.get_quantized_weight_dev(k, sch)
            self.model.weights[k] = q_dev
            if cache_schemes is not None and sch not in cache_schemes:
                self._q_cache.pop((k, sch), None)
        if self.dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        dt = time.time() - t0
        print(f"[quant] materialized {label} ({len(scheme_map)} tensors) in {dt:.1f}s", flush=True)
        return dt

    def evict_cache_except(self, keep_schemes: set[str]) -> None:
        drop = [ck for ck in self._q_cache if ck[1] not in keep_schemes]
        for ck in drop:
            del self._q_cache[ck]
        gc.collect()

    @torch.no_grad()
    def restore_bf16(self) -> None:
        for k, w_cpu in self.cpu_master.items():
            self.model.weights[k] = w_cpu.to(self.dev, non_blocking=True)
        if self.dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    @torch.no_grad()
    def compute_layer_h_sensitivity(self, scheme: str) -> dict[str, float]:
        """Exact relative H-weighted proxy error Tr((W-Q) H (W-Q)^T) / Tr(W H W^T) per weight."""
        sens: dict[str, float] = {}
        for k, sp in self.specs.items():
            if sp["role"] == "lm_head":
                continue
            W = self.cpu_master[k].float()
            Q = self.get_quantized_weight_dev(k, scheme).cpu().float()
            H = self.hessians[sp["hess_key"]].float()
            D = W - Q
            num = float(((D @ H) * D).sum().item())
            den = float(((W @ H) * W).sum().item())
            sens[k] = num / max(den, 1e-30)
        return sens


# =============================================================================
# 7. Component Ablations: KV Cache, MTP Draft lm_head, Pixtral Vision Encoder
# =============================================================================
@torch.no_grad()
def run_mtp_draft_head_ablation(
    model: NemoChonkModel,
    bank: QuantWeightBank,
    eval_ids: torch.Tensor,
    teacher_h_cpu: torch.Tensor,
) -> dict[str, Any]:
    """Evaluate MTP draft `lm_head` at BF16 vs AFFINE6 vs AFFINE4 vs RHT_LM3_G64 (and GPTQ/LDLQ)."""
    dev = model.device
    bank.restore_bf16()
    # Collect MTP hidden states on first 4 eval sequences (4 x 255 = 1,020 draft positions)
    R_mtp = min(4, eval_ids.shape[0])
    inp = eval_ids[:R_mtp, 1:].to(dev)
    h_in = teacher_h_cpu[:R_mtp, :-1].to(dev)
    mtp_h = model.forward_mtp(inp, h_in)  # [R_mtp, S-1, D]

    # Reference BF16 draft logits
    w_bf16 = bank.cpu_master["output.weight"].to(dev)
    ref_logits_list = []
    for r in range(R_mtp):
        ref_logits_list.append(F.linear(mtp_h[r].float(), w_bf16.float()).cpu())

    # Candidate draft lm_head weights
    head_schemes = {
        "BF16": w_bf16,
        "AFFINE6_G64_RTN": quantize_affine_g64_rtn(w_bf16, 6),
        "AFFINE6_G64_GPTQ": bank.get_quantized_weight_dev("output.weight", "a6_gptq"),
        "AFFINE4_G64_RTN": quantize_affine_g64_rtn(w_bf16, 4),
        "AFFINE4_G64_GPTQ": bank.get_quantized_weight_dev("output.weight", "a4_gptq"),
        "RHT_LM3_G64_RTN": quantize_rht_lm3_g64_rtn(w_bf16, nemochonk_rht_seed("output.weight")),
        "RHT_LM3_G64_LDLQ": quantize_rht_lm_ldlq(
            w_bf16, bank.get_rht_chol("lm_head", 64), LM3_CODEBOOK, block=64
        ),
    }

    out: dict[str, Any] = {}
    for name, w_q in head_schemes.items():
        t1_hits, t5_hits, total = 0, 0, 0
        cos_vals, kl_vals = [], []
        for r in range(R_mtp):
            ol = ref_logits_list[r].to(dev)
            ql = F.linear(mtp_h[r].float(), w_q.float())
            log_pt = F.log_softmax(ol, dim=-1)
            log_pq = F.log_softmax(ql, dim=-1)
            kl = (log_pt.exp() * (log_pt - log_pq)).sum(dim=-1).clamp_min(0.0)
            t_arg = ol.argmax(dim=-1)
            q_arg = ql.argmax(dim=-1)
            q_top5 = ql.topk(5, dim=-1).indices
            t1_hits += int((t_arg == q_arg).sum().item())
            t5_hits += int((q_top5 == t_arg.unsqueeze(-1)).any(dim=-1).sum().item())
            total += int(t_arg.numel())
            cos_vals.append(F.cosine_similarity(ol, ql, dim=-1).cpu().numpy())
            kl_vals.append(kl.cpu().numpy())
            del ol, ql, log_pt, log_pq

        sch_b = {
            "BF16": "bf16",
            "AFFINE6_G64_RTN": "a6_rtn",
            "AFFINE6_G64_GPTQ": "a6_gptq",
            "AFFINE4_G64_RTN": "a4_rtn",
            "AFFINE4_G64_GPTQ": "a4_gptq",
            "RHT_LM3_G64_RTN": "rht_lm3",
            "RHT_LM3_G64_LDLQ": "rht_lm3",
        }[name]
        mb = bytes_for_scheme(tuple(w_bf16.shape), sch_b) / (1024 ** 2)
        out[name] = {
            "size_mib": round(mb, 1),
            "top1_agree_pct": round(100.0 * t1_hits / max(total, 1), 3),
            "top5_agree_pct": round(100.0 * t5_hits / max(total, 1), 3),
            "kl_vs_bf16": round(float(np.concatenate(kl_vals).mean()), 6),
            "cosine": round(float(np.concatenate(cos_vals).mean()), 6),
            "n_positions": total,
        }
        print(
            f"  [MTP head] {name:20s} ({mb:6.1f} MiB): Top-1={out[name]['top1_agree_pct']:6.2f}% "
            f"Top-5={out[name]['top5_agree_pct']:6.2f}% KL={out[name]['kl_vs_bf16']:.5f} Cos={out[name]['cosine']:.6f}",
            flush=True,
        )
    if dev.type == "mps":
        torch.mps.empty_cache()
    return out


@torch.no_grad()
def run_vision_encoder_ablation(model_dir: str | Path, device: str) -> dict[str, Any]:
    """Evaluate Pixtral Vision Encoder (3.11 GiB BF16) at BF16 vs AFFINE8_G64 vs AFFINE6_G64 vs AFFINE4_G64."""
    # Load ONLY vision weights (fast: < 3s, only 3.11 GiB!)
    vis_model = NemoChonkModel.from_pretrained(
        model_dir,
        device=device,
        expert_device="cpu",
        load_vision=True,
        load_mtp=False,
        load_experts=False,
        verbose=False,
    )
    dev = vis_model.device

    # Build 4 diverse synthetic 224x224 RGB test images (shapes, checkerboard, gradients, stripes)
    imgs_req = []
    size = 224
    yy, xx = np.mgrid[0:size, 0:size]
    # 1. Geometric shapes
    im1 = np.full((size, size, 3), 240, dtype=np.uint8)
    im1[(xx >= 16) & (xx <= 96) & (yy >= 20) & (yy <= 100)] = [220, 20, 20]
    im1[(xx - 168) ** 2 + (yy - 60) ** 2 <= 38 ** 2] = [20, 60, 220]
    im1[(yy >= 120) & (yy <= 204) & (np.abs(xx - 112) <= (yy - 120) * 0.6)] = [20, 175, 40]
    # 2. High-contrast checkerboard
    chk = (((xx // 16) + (yy // 16)) % 2).astype(np.uint8)
    im2 = np.stack([chk * 230 + 10, (1 - chk) * 200 + 20, chk * 180 + 40], axis=-1)
    # 3. Smooth multi-channel gradient + bright bars
    im3 = np.stack(
        [
            (xx * 255 // size).astype(np.uint8),
            (yy * 255 // size).astype(np.uint8),
            (((xx + yy) * 127) // size).astype(np.uint8),
        ],
        axis=-1,
    )
    # 4. Fine horizontal/vertical grid lines (OCR-like high frequency)
    im4 = np.full((size, size, 3), 250, dtype=np.uint8)
    im4[(yy % 14 < 3) | (xx % 28 < 2)] = [15, 15, 25]

    for im in (im1, im2, im3, im4):
        imgs_req.append(
            {
                "prompt": "Describe this image.",
                "reasoning_effort": "low",
                "image_rgb_b64": base64.b64encode(im.tobytes()).decode("ascii"),
                "image_hw": [size, size],
            }
        )
    enc = tokenize_with_mistral_common(model_dir, imgs_req)
    images = [
        torch.from_numpy(
            np.frombuffer(base64.b64decode(e["images"][0]["data_b64"]), dtype=np.float32)
            .reshape(e["images"][0]["shape"])
            .copy()
        )
        for e in enc
    ]

    vis_lin_keys = [
        k
        for k, t in vis_model.weights.items()
        if k.startswith(("vision_encoder.", "patch_merger.", "vision_language_adapter."))
        and k.endswith(".weight")
        and t.ndim == 2
        and t.shape[1] % 64 == 0
    ]
    master_vis = {k: vis_model.weights[k].detach().cpu().clone() for k in vis_lin_keys}

    ref_embs = [e.float().cpu() for e in vis_model.encode_images(images)]
    results: dict[str, Any] = {}

    for name, bits in [("BF16", 16), ("AFFINE8_G64", 8), ("AFFINE6_G64", 6), ("AFFINE4_G64", 4)]:
        tot_bytes = int(2.54 * 1024 * 1024)  # patch_conv + norms
        for k in vis_lin_keys:
            w = master_vis[k].to(dev)
            if bits == 16:
                vis_model.weights[k] = w
                tot_bytes += bytes_for_scheme(tuple(w.shape), "bf16")
            else:
                vis_model.weights[k] = quantize_affine_g64_rtn(w, bits)
                tot_bytes += bytes_for_scheme(tuple(w.shape), f"a{bits}_rtn")
        q_embs = [e.float().cpu() for e in vis_model.encode_images(images)]
        cos_all, rel_l2_all, max_abs_all = [], [], []
        for re_t, qe_t in zip(ref_embs, q_embs):
            cos_all.append(float(F.cosine_similarity(re_t, qe_t, dim=-1).mean().item()))
            rel_l2_all.append(float((re_t - qe_t).norm().item() / max(re_t.norm().item(), 1e-12)))
            max_abs_all.append(float((re_t - qe_t).abs().max().item()))
        results[name] = {
            "size_gib": round(tot_bytes / (1024 ** 3), 3),
            "embed_cosine": round(float(np.mean(cos_all)), 6),
            "rel_l2_err": round(float(np.mean(rel_l2_all)), 6),
            "max_abs_diff": round(float(np.max(max_abs_all)), 5),
        }
        print(
            f"  [Vision] {name:12s} ({results[name]['size_gib']:.3f} GiB): "
            f"cosine={results[name]['embed_cosine']:.6f}, rel_L2={results[name]['rel_l2_err']:.5f}, "
            f"max_diff={results[name]['max_abs_diff']:.5f}",
            flush=True,
        )

    del vis_model, master_vis
    gc.collect()
    if dev.type == "mps":
        torch.mps.empty_cache()
    return results


# =============================================================================
# 8. Main Quantization Frontier Orchestrator
# =============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="NemoChonk-Nano-95B Quantization Frontier Study")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--eval-seq-len", type=int, default=256)
    parser.add_argument("--calib-seq-len", type=int, default=256)
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()

    t_start = time.time()
    print("=== 1. Tokenizing strictly disjoint Eval & Calibration corpora (Tekken v15) ===", flush=True)
    eval_ids, eval_cats, calib_ids = build_disjoint_token_batches(
        args.model_dir, eval_seq_len=args.eval_seq_len, calib_seq_len=args.calib_seq_len
    )
    print(
        f"Eval corpus: {tuple(eval_ids.shape)} ({eval_ids.shape[0] * (eval_ids.shape[1] - 1)} scored tokens) "
        f"across {eval_cats}\n"
        f"Calib corpus: {tuple(calib_ids.shape)} ({calib_ids.numel()} tokens), zero 16-gram overlap verified!",
        flush=True,
    )

    print("\n=== 2. Running Pixtral Vision Encoder Quantization Ablation (3.11 GiB) ===", flush=True)
    vision_results = run_vision_encoder_ablation(args.model_dir, args.device)

    print("\n=== 3. Loading NemoChonk-Nano-95B Text+MTP Model (packed MXFP4 experts on CPU) ===", flush=True)
    model = NemoChonkModel.from_pretrained(
        args.model_dir,
        device=args.device,
        expert_device=args.expert_device,
        load_vision=False,
        load_mtp=True,
        load_experts=True,
    )
    specs = build_trunk_linear_specs(model)
    print(f"Classified {len(specs)} quantizable dense trunk + lm_head linear tensors.", flush=True)

    print("\n=== 4. Computing Exact BF16-Trunk Teacher Logits & Sparsity ===", flush=True)
    sparsity_eval = SparsityAccumulator()
    t0 = time.time()
    teacher_h_dev = model.forward(
        eval_ids.to(model.device),
        kv_mode="bf16",
        indexer_fp8=False,
        return_hidden_only=True,
        sparsity=sparsity_eval,
    )
    teacher_h_cpu = teacher_h_dev.detach().cpu()
    del teacher_h_dev
    if model.device.type == "mps":
        torch.mps.empty_cache()
    sp_eval = sparsity_eval.summary()
    dense_w2_z = sp_eval["dense_ffn_zero_pct"] / 100.0
    shared_w2_z = sp_eval["shared_experts_zero_pct"] / 100.0
    print(
        f"Teacher forward done in {time.time() - t0:.1f}s | "
        f"clamped_relu2 zeros: DenseFFN={sp_eval['dense_ffn_zero_pct']:.2f}%, "
        f"Shared={sp_eval['shared_experts_zero_pct']:.2f}%, "
        f"Routed={sp_eval['routed_experts_zero_pct']:.2f}%",
        flush=True,
    )

    print("\n=== 5. Collecting Exact Per-Site Calibration Hessians H = X^T X ===", flush=True)
    hessians = collect_hessians(model, calib_ids, batch_size=8)
    bank = QuantWeightBank(model, specs, hessians)
    teacher_head_cpu = bank.cpu_master["output.weight"]

    # Helper to construct policy scheme maps cleanly
    def make_scheme_map(fn: Callable[[str, dict[str, Any]], str]) -> dict[str, str]:
        return {k: fn(k, sp) for k, sp in specs.items()}

    # -------------------------------------------------------------------------
    # Build Candidate Policies
    # -------------------------------------------------------------------------
    qscale_set = {k for k, sp in specs.items() if sp["has_qscale"]}

    policies: list[tuple[str, dict[str, str], dict[str, Any]]] = [
        (
            "BF16_Teacher",
            make_scheme_map(lambda k, sp: "bf16"),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Official_MXFP8_vLLM",
            make_scheme_map(lambda k, sp: "mxfp8_qscale" if sp["has_qscale"] else "bf16"),
            {"kv_mode": "fp8_ds_mla", "act_mode": "qscale_only", "routed_act_mxfp8": True},
        ),
        (
            "MXFP8_AllTrunk_W8A8",
            make_scheme_map(
                lambda k, sp: "bf16"
                if sp["role"] == "lm_head"
                else ("mxfp8_qscale" if sp["has_qscale"] else "mxfp8_online")
            ),
            {"kv_mode": "fp8_ds_mla", "act_mode": "all_trunk", "routed_act_mxfp8": True},
        ),
        (
            "Cand_A_8b",
            make_scheme_map(lambda k, sp: "a8_rtn"),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_B1_6b8b_RTN",
            make_scheme_map(lambda k, sp: "a8_rtn" if sp["role"] == "lm_head" else "a6_rtn"),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_B2_6b6b_RTN",
            make_scheme_map(lambda k, sp: "a6_rtn"),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_C1_5b6b_Head8b",
            make_scheme_map(
                lambda k, sp: "a8_rtn"
                if sp["role"] == "lm_head"
                else (
                    "a6_t_inline"
                    if sp["role"] in ("dense_w2", "shared_w2")
                    else ("a6_gptq" if sp["role"] == "dsa_idx_wq" else "rht128_lm5")
                )
            ),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_C2_5b6b_Head6b",
            make_scheme_map(
                lambda k, sp: "a6_gptq"
                if sp["role"] in ("lm_head", "dsa_idx_wq")
                else ("a6_t_inline" if sp["role"] in ("dense_w2", "shared_w2") else "rht128_lm5")
            ),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_D1_4b5b_LM4Mix",
            make_scheme_map(
                lambda k, sp: "a6_gptq"
                if sp["role"] in ("lm_head", "dsa_idx_wq")
                else (
                    "a6_t_inline"
                    if sp["role"] in ("dense_w2", "shared_w2")
                    else (
                        "rht128_lm4"
                        if sp["role"] in ("gdp_wk", "gdp_wv", "gdp_wq", "shared_w1", "dense_w1")
                        else "rht128_lm5"
                    )
                )
            ),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_D2_4b6b_Affine4",
            make_scheme_map(
                lambda k, sp: "a6_gptq"
                if sp["role"] in ("lm_head", "dsa_idx_wq")
                else (
                    "a6_t_inline"
                    if sp["role"] in ("dense_w2", "shared_w2")
                    else (
                        "a4_gptq"
                        if sp["role"] in ("gdp_wk", "gdp_wv", "shared_w1", "dense_w1")
                        else "a6_gptq"
                    )
                )
            ),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
        (
            "Cand_D3_4b_AllLM4",
            make_scheme_map(
                lambda k, sp: "a6_gptq"
                if sp["role"] in ("lm_head", "dsa_idx_wq")
                else ("a6_t_inline" if sp["role"] in ("dense_w2", "shared_w2") else "rht128_lm4")
            ),
            {"kv_mode": "bf16", "act_mode": None, "routed_act_mxfp8": False},
        ),
    ]

    def make_act_fn(act_mode: str | None) -> Callable[[torch.Tensor, str], torch.Tensor] | None:
        if act_mode is None:
            return None
        if act_mode == "qscale_only":
            return lambda x, wk: quantize_mxfp8_dynamic_act(x) if wk in qscale_set else x
        if act_mode == "all_trunk":
            trunk_set = {k for k, sp in specs.items() if sp["role"] != "lm_head"}
            return lambda x, wk: quantize_mxfp8_dynamic_act(x) if wk in trunk_set else x
        raise ValueError(act_mode)

    print("\n=== 6. Running Full Quantization Frontier Sweep ===", flush=True)
    keep_cached = {"rht128_lm5", "rht128_lm4", "a6_t_inline"}
    frontier_results: dict[str, Any] = {}
    for name, smap, opts in policies:
        # Keep lm_head a6_gptq cached too since C2/D1/D2/D3/D4/MTP all reuse it!
        bank.apply_scheme_map(smap, name, cache_schemes=keep_cached | {"a6_gptq"})
        if name == "Cand_D2_4b6b_Affine4":
            # Evict non-lm_head a6_gptq & a4_gptq right after D2 finishes eval below
            pass
        metrics = evaluate_logits_against_teacher(
            model,
            eval_ids,
            eval_cats,
            teacher_h_cpu,
            teacher_head_cpu,
            kv_mode=opts["kv_mode"],
            indexer_fp8=True,
            act_quant_fn=make_act_fn(opts["act_mode"]),
            routed_act_mxfp8=opts["routed_act_mxfp8"],
        )
        if name == "Cand_D2_4b6b_Affine4":
            for ck in list(bank._q_cache.keys()):
                if ck[1] == "a4_gptq" or (
                    ck[1] == "a6_gptq" and specs[ck[0]]["role"] not in ("lm_head", "dsa_idx_wq")
                ):
                    del bank._q_cache[ck]
            gc.collect()
        budget = compute_candidate_memory_budget(
            specs,
            smap,
            dense_w2_zero_frac=dense_w2_z,
            shared_w2_zero_frac=shared_w2_z,
            vision_scheme="bf16" if name in ("BF16_Teacher", "Official_MXFP8_vLLM") else "a6_rtn",
        )
        frontier_results[name] = {**metrics, **budget}
        print(
            f"  [FRONTIER] {name:22s} | KL={metrics['kl_mean']:.6f} (p95={metrics['kl_p95']:.5f}) "
            f"| Top1={metrics['top1_pct']:6.2f}% | Top5={metrics['top5_pct']:6.2f}% "
            f"| HC80={metrics['hc80_flip_pct']:5.2f}% | Read={budget['total_read_gib_per_tok']:.2f} "
            f"(sparse {budget['sparse_read_gib_per_tok']:.2f}) GiB/tok "
            f"| GPU={budget['gpu_vlm_gib']:.2f} GiB | {metrics['elapsed_s']:.1f}s",
            flush=True,
        )

    # Also evaluate sensitivity-guided 4b5b mix: keep top-30% most H-sensitive layers at LM5, drop rest to LM4!
    print("\n=== 7. Computing Per-Layer H-Sensitivity & Evaluating Sensitivity-Guided 4b5b ===", flush=True)
    lm4_sens = bank.compute_layer_h_sensitivity("rht128_lm4")
    # Group sensitivity by role
    by_role_sens: dict[str, list[float]] = {}
    for k, v in lm4_sens.items():
        by_role_sens.setdefault(specs[k]["role"], []).append(v)
    role_sens_summary = {r: round(float(np.mean(vs)), 6) for r, vs in sorted(by_role_sens.items())}
    print(f"  Mean H-weighted rel error at RHT128_LM4 by role: {role_sens_summary}", flush=True)

    # Pick top 35% highest-sensitivity non-w2 layers to keep at LM5, rest at LM4
    elig_keys = [
        k for k, sp in specs.items()
        if sp["role"] not in ("lm_head", "dsa_idx_wq", "dense_w2", "shared_w2")
    ]
    sorted_elig = sorted(elig_keys, key=lambda k: lm4_sens[k], reverse=True)
    keep_lm5 = set(sorted_elig[: int(len(sorted_elig) * 0.35)])
    sens_smap = make_scheme_map(
        lambda k, sp: "a6_gptq"
        if sp["role"] in ("lm_head", "dsa_idx_wq")
        else (
            "a6_t_inline"
            if sp["role"] in ("dense_w2", "shared_w2")
            else ("rht128_lm5" if k in keep_lm5 else "rht128_lm4")
        )
    )
    bank.apply_scheme_map(sens_smap, "Cand_D4_4b5b_SensOpt")
    m_sens = evaluate_logits_against_teacher(
        model, eval_ids, eval_cats, teacher_h_cpu, teacher_head_cpu, kv_mode="bf16"
    )
    b_sens = compute_candidate_memory_budget(specs, sens_smap, dense_w2_z, shared_w2_z)
    frontier_results["Cand_D4_4b5b_SensOpt"] = {**m_sens, **b_sens}
    print(
        f"  [FRONTIER] {'Cand_D4_4b5b_SensOpt':22s} | KL={m_sens['kl_mean']:.6f} (p95={m_sens['kl_p95']:.5f}) "
        f"| Top1={m_sens['top1_pct']:6.2f}% | Top5={m_sens['top5_pct']:6.2f}% "
        f"| Read={b_sens['total_read_gib_per_tok']:.2f} (sparse {b_sens['sparse_read_gib_per_tok']:.2f}) GiB/tok",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # 8. KV Cache Ablation (BF16 vs Official fp8_ds_mla vs Q8_0 vs 4-bit L=12 Trellis-KV)
    # -------------------------------------------------------------------------
    print("\n=== 8. Running KV Cache Ablation (BF16 trunk + Winning HMQ trunk) ===", flush=True)
    bank.restore_bf16()
    kv_ablation: dict[str, Any] = {"on_bf16_trunk": {}, "on_c2_5b6b_trunk": {}}
    for kv_mode in ("bf16", "fp8_ds_mla", "q8_0_g64", "trellis_kv_4b"):
        km = evaluate_logits_against_teacher(
            model, eval_ids, eval_cats, teacher_h_cpu, teacher_head_cpu, kv_mode=kv_mode
        )
        kv_ablation["on_bf16_trunk"][kv_mode] = km
        print(
            f"  [KV on BF16] {kv_mode:15s}: KL={km['kl_mean']:.6f}, Top1={km['top1_pct']:.2f}%, "
            f"Top5={km['top5_pct']:.2f}%, Cos={km['logit_cos']:.6f}",
            flush=True,
        )

    # Also check exact FP8 vs BF16 Lightning Indexer under forced active sparsity (topk=64 on 256-tok eval)
    h_idx_bf16 = model.forward(
        eval_ids.to(model.device), kv_mode="bf16", indexer_fp8=False, topk_override=64, return_hidden_only=True
    ).cpu()
    h_idx_fp8 = model.forward(
        eval_ids.to(model.device), kv_mode="bf16", indexer_fp8=True, topk_override=64, return_hidden_only=True
    ).cpu()
    idx_cos = float(F.cosine_similarity(h_idx_bf16.float(), h_idx_fp8.float(), dim=-1).mean().item())
    idx_rel = float((h_idx_bf16.float() - h_idx_fp8.float()).norm().item() / max(h_idx_bf16.float().norm().item(), 1e-12))
    kv_ablation["indexer_fp8_vs_bf16_topk64"] = {
        "hidden_cosine": round(idx_cos, 6),
        "hidden_rel_l2": round(idx_rel, 6),
    }
    print(
        f"  [Indexer topk=64] FP8 UE8M0 vs BF16: hidden_cosine={idx_cos:.6f}, rel_L2={idx_rel:.6f}",
        flush=True,
    )
    del h_idx_bf16, h_idx_fp8

    # Also test KV modes on Cand_C2_5b6b_Head6b!
    c2_smap = dict(policies[7][1])
    bank.apply_scheme_map(c2_smap, "Cand_C2_5b6b_Head6b (KV test)")
    for kv_mode in ("bf16", "q8_0_g64", "trellis_kv_4b"):
        km = evaluate_logits_against_teacher(
            model, eval_ids, eval_cats, teacher_h_cpu, teacher_head_cpu, kv_mode=kv_mode
        )
        kv_ablation["on_c2_5b6b_trunk"][kv_mode] = km
        print(
            f"  [KV on 5b6b] {kv_mode:15s}: KL={km['kl_mean']:.6f}, Top1={km['top1_pct']:.2f}%, "
            f"Top5={km['top5_pct']:.2f}%, Cos={km['logit_cos']:.6f}",
            flush=True,
        )

    # -------------------------------------------------------------------------
    # 9. MTP Draft lm_head Ablation (BF16 vs 6b vs 4b vs 3b RHT_LM3_G64)
    # -------------------------------------------------------------------------
    print("\n=== 9. Running MTP Draft lm_head Ablation (BF16 vs 6b vs 4b vs 3b) ===", flush=True)
    mtp_head_results = run_mtp_draft_head_ablation(model, bank, eval_ids, teacher_h_cpu)

    # -------------------------------------------------------------------------
    # 10. Save Complete Report & Print Final Summary Table
    # -------------------------------------------------------------------------
    full_report = {
        "eval_tokens": int(eval_ids.shape[0] * (eval_ids.shape[1] - 1)),
        "calib_tokens": int(calib_ids.numel()),
        "sparsity_eval": sp_eval,
        "role_lm4_sensitivity": role_sens_summary,
        "frontier": frontier_results,
        "kv_ablation": kv_ablation,
        "mtp_draft_head": mtp_head_results,
        "vision_ablation": vision_results,
        "total_wall_s": round(time.time() - t_start, 1),
    }

    print("\n" + "=" * 116)
    print(f"{'CANDIDATE':23s} {'KL_vs_BF16':>10s} {'TOP-1':>7s} {'TOP-5':>7s} {'HC80':>6s} "
          f"{'READ_GiB/t':>10s} {'SPARSE_GiB/t':>12s} {'GPU_VLM_GiB':>11s} {'DISK_GiB':>9s}")
    print("-" * 116)
    for cname, r in frontier_results.items():
        print(
            f"{cname:23s} {r['kl_mean']:10.6f} {r['top1_pct']:6.2f}% {r['top5_pct']:6.2f}% "
            f"{r['hc80_flip_pct']:5.2f}% {r['total_read_gib_per_tok']:10.3f} "
            f"{r['sparse_read_gib_per_tok']:12.3f} {r['gpu_vlm_gib']:11.2f} {r['disk_vlm_gib']:9.2f}"
        )
    print("=" * 116, flush=True)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(full_report, indent=2, ensure_ascii=False))
        print(f"\n[SAVED] Full quantization frontier report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
