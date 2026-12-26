#!/usr/bin/env python3
"""Exact PyTorch Reference Oracle for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).

Mathematically verified line-by-line against the official Mistral 5 vLLM modeling code:
  - 40 fused decoder blocks covering 72 sublayers (`hybrid_layer_pattern`):
      * 3-stream WideResidual (`num_residuals=3`, `max_forget=0.1`) + `wide_residual_readout` + `norm`
      * 32x Gated DeltaProduct (GDP, H=3 Householder updates, n_qk=24, n_v=24, d_k=128, d_v=64,
        causal depthwise conv1d k=4 + SiLU, L2-normed q/k eps=1e-6, scale=128^-0.5,
        softplus log_decay, FP32 sigmoid beta, RMSNormGated(norm_before_gate=False, silu, g=64),
        algebraically exact Chunked WY prefill + exact Sequential decode with cached states)
      * 8x DSA Sparse-MQA + Lightning Indexer (NoPE, H_q=16, H_kv=1, d=256, scale=256^-0.5,
        topk=2048; 4-head d=128 LayerNorm(1e-6) indexer with exact UE8M0 FP8 or BF16 scoring;
        KV cache supporting `bf16`, official `fp8_ds_mla`, HeavyMetal `q8_0_g64`, and
        exact HeavyMetal 4-bit L=12 128-state `trellis_kv_4b`)
      * 4x DenseFFN (`hidden_dim=12288`, `clamped_relu2(16.0)` per `mlp.py`)
      * 28x Shortcut Latent MXFP4 MoE (512 routed experts kept packed uint8 `(512, N, K/2)` +
        uint8 E8M0 scales `(512, N, K/32)`, on-the-fly chunked dequantization of ONLY active
        top-10 experts; exact `NORMALIZED_SIGMOID` score-space bias routing with `routed_scale=3.16`;
        `shortcut_wide_residual -> shortcut_norm -> gate & down_proj -> experts -> routed_expert_norm -> up_proj`
        in parallel with mixer + `shared_experts`)
  - Sequential MTP (`mtp_layers.0`: `mtp_norm_e`, `mtp_norm_h`, `mtp_linear`, single-residual
    DSA + Shortcut Latent MXFP4 MoE, `mtp_norm`, shared `lm_head`, autoregressive depth=1..3)
  - Pixtral Vision Encoder (30L ViT, 14x14 `patch_conv`, `ln_pre`, 2D RoPE theta=10000, SwiGLU,
    `pre_mm_projector_norm`, 2x2 channel-major `patch_merger`, `vision_language_adapter` with
    `GELU(approximate='tanh')`)

Memory discipline (128 GB Apple M5 Max):
  - Routed MXFP4 experts (46.22 GiB across 28 trunk + 1 MTP layers) NEVER expand all 512 experts
    at once; they remain packed uint8 on `expert_device` (default CPU) and only active experts are
    dequantized in bounded chunks (`<= 32` experts = `< 384 MiB` temporary) on MPS!
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


DEFAULT_MODEL_DIR = os.environ.get(
    "HM_NEMOCHONK_DIR",
    str(Path.home() / "dev" / "models" / "NemoChonk-Nano-95B-A7B-Preview"),
)
REPO_ROOT = Path(__file__).resolve().parent.parent

# Exact OCP E2M1 lookup table (sign in bit 3, 4-bit code 0..15)
_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


# =============================================================================
# 1. Exact Hybrid Pattern Parsing & Configuration
# =============================================================================
@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_sublayer_idx: int
    ffn_sublayer_idx: int | None
    mixer_type: str  # "linear_attention" or "full_attention"
    ffn_type: str  # "none", "dense", or "moe"
    has_indexer: bool

    @property
    def is_gdp(self) -> bool:
        return self.mixer_type == "linear_attention"

    @property
    def is_dsa(self) -> bool:
        return self.mixer_type == "full_attention"

    @property
    def is_moe(self) -> bool:
        return self.ffn_type == "moe"

    @property
    def is_dense_ffn(self) -> bool:
        return self.ffn_type == "dense"


@dataclass
class NemoChonkConfig:
    dim: int = 3072
    n_layers: int = 72
    head_dim: int = 256
    hidden_dim: int = 12288
    n_heads: int = 16
    n_kv_heads: int = 1
    norm_eps: float = 1e-5
    vocab_size: int = 262144
    unemb_logits_in_fp32: bool = True
    squared_relu_tanh_clamp_scale: float = 16.0
    hybrid_layer_pattern: str = ""
    # Wide residual
    num_residual_streams: int = 3
    wide_residual_max_forget: float = 0.1
    # GDP
    gdp_n_qk_heads: int = 24
    gdp_n_v_heads: int = 24
    gdp_qk_head_dim: int = 128
    gdp_v_head_dim: int = 64
    gdp_conv_kernel_size: int = 4
    gdp_num_householder: int = 3
    gdp_decay_lower_bound: float | None = None
    # DSA
    dsa_topk: int = 2048
    dsa_index_n_heads: int = 4
    dsa_index_head_dim: int = 128
    dsa_index_norm_eps: float = 1e-6
    dsa_fp8_indexer: bool = True
    dsa_fp8_kv_cache: bool = True
    # MoE
    moe_num_experts: int = 512
    moe_top_k: int = 10
    moe_routed_scale: float = 3.16
    moe_expert_hidden_dim: int = 4096
    moe_num_shared_experts: int = 1
    moe_latent_dim: int = 768
    moe_router_bias_space: str = "score"
    # MTP
    mtp_n_layers: int = 1
    mtp_depth: int = 3
    mtp_norm_strategy: str = "megatron"
    mtp_is_moe: bool = True
    mtp_shortcut_moe: bool = True
    mtp_dsa_topk: int = 2048
    mtp_dsa_index_n_heads: int = 4
    mtp_dsa_index_head_dim: int = 128
    mtp_dsa_index_norm_eps: float = 1e-6
    mtp_dsa_fp8_indexer: bool = True
    mtp_dsa_fp8_kv_cache: bool = False
    # Vision
    vision_hidden_size: int = 2048
    vision_intermediate_size: int = 6144
    vision_num_hidden_layers: int = 30
    vision_num_attention_heads: int = 16
    vision_patch_size: int = 14
    vision_image_size: int = 1540
    vision_rope_theta: float = 10000.0
    vision_spatial_merge_size: int = 2
    vision_image_token_id: int = 10
    vision_image_break_token_id: int = 12
    vision_image_end_token_id: int = 13
    vision_add_pre_mm_norm: bool = True
    vision_adapter_bias: bool = False
    vision_projector_gelu_tanh: bool = True
    # Parsed blocks
    blocks: list[BlockSpec] = field(default_factory=list)
    sublayer_to_block: list[int] = field(default_factory=list)

    @classmethod
    def from_params_json(cls, path: Path) -> "NemoChonkConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        pattern = str(raw["hybrid_layer_pattern"])
        dsa = raw["dsa"]
        moe = raw["moe"]
        gdp = raw["gdp"]
        res = raw["residual"]["wide_residual"]
        mtp = raw["mtp"]
        mtp_dsa = mtp["dsa"]
        vis = raw["vision_encoder"]

        sharing = dsa["sharing"].split(",")
        assert len(sharing) == len(pattern)

        blocks: list[BlockSpec] = []
        sublayer_to_block: list[int] = []
        block_idx = -1
        for i, ch in enumerate(pattern):
            if ch in ("M", "*"):
                block_idx += 1
                sublayer_to_block.append(block_idx)
                mixer_type = "linear_attention" if ch == "M" else "full_attention"
                has_idx = (ch == "*") and (sharing[i] == "full")
                blocks.append(
                    BlockSpec(
                        block_idx=block_idx,
                        mixer_sublayer_idx=i,
                        ffn_sublayer_idx=None,
                        mixer_type=mixer_type,
                        ffn_type="none",
                        has_indexer=has_idx,
                    )
                )
            elif ch in ("-", "E"):
                assert block_idx >= 0 and blocks[-1].ffn_type == "none"
                sublayer_to_block.append(block_idx)
                prev = blocks[-1]
                blocks[-1] = BlockSpec(
                    block_idx=prev.block_idx,
                    mixer_sublayer_idx=prev.mixer_sublayer_idx,
                    ffn_sublayer_idx=i,
                    mixer_type=prev.mixer_type,
                    ffn_type="dense" if ch == "-" else "moe",
                    has_indexer=prev.has_indexer,
                )
            else:
                raise ValueError(f"Unexpected symbol {ch!r} in hybrid_layer_pattern")

        return cls(
            dim=int(raw["dim"]),
            n_layers=int(raw["n_layers"]),
            head_dim=int(raw["head_dim"]),
            hidden_dim=int(raw["hidden_dim"]),
            n_heads=int(raw["n_heads"]),
            n_kv_heads=int(raw["n_kv_heads"]),
            norm_eps=float(raw["norm_eps"]),
            vocab_size=int(raw["vocab_size"]),
            unemb_logits_in_fp32=bool(raw.get("unemb_logits_in_fp32", True)),
            squared_relu_tanh_clamp_scale=float(raw["squared_relu_tanh_clamp_scale"]),
            hybrid_layer_pattern=pattern,
            num_residual_streams=int(res["num_residuals"]),
            wide_residual_max_forget=float(res["retention"]["max_forget"]),
            gdp_n_qk_heads=int(gdp["n_qk_heads"]),
            gdp_n_v_heads=int(gdp["n_v_heads"]),
            gdp_qk_head_dim=int(gdp["qk_head_dim"]),
            gdp_v_head_dim=int(gdp["v_head_dim"]),
            gdp_conv_kernel_size=int(gdp["conv_kernel_size"]),
            gdp_num_householder=int(gdp["num_householder"]),
            gdp_decay_lower_bound=gdp["decay"].get("lower_bound"),
            dsa_topk=int(dsa["topk"]),
            dsa_index_n_heads=int(dsa["n_heads"]),
            dsa_index_head_dim=int(dsa["head_dim"]),
            dsa_index_norm_eps=float(dsa["norm_eps"]),
            dsa_fp8_indexer=bool(dsa["fp8_indexer"]),
            dsa_fp8_kv_cache=bool(dsa["fp8_kv_cache"]),
            moe_num_experts=int(moe["num_experts"]),
            moe_top_k=int(moe["num_experts_per_tok"]),
            moe_routed_scale=float(moe["routed_scale"]),
            moe_expert_hidden_dim=int(moe["expert_hidden_dim"]),
            moe_num_shared_experts=int(moe["num_shared_experts"]),
            moe_latent_dim=int(moe["expert_latent_dim"]),
            moe_router_bias_space=str(moe["router_bias_space"]),
            mtp_n_layers=int(mtp["n_layers"]),
            mtp_depth=int(mtp["depth"]),
            mtp_norm_strategy=str(mtp["norm_strategy"]),
            mtp_is_moe=bool(mtp["is_moe"]),
            mtp_shortcut_moe=bool(mtp["shortcut_moe"]),
            mtp_dsa_topk=int(mtp_dsa["topk"]),
            mtp_dsa_index_n_heads=int(mtp_dsa["n_heads"]),
            mtp_dsa_index_head_dim=int(mtp_dsa["head_dim"]),
            mtp_dsa_index_norm_eps=float(mtp_dsa["norm_eps"]),
            mtp_dsa_fp8_indexer=bool(mtp_dsa["fp8_indexer"]),
            mtp_dsa_fp8_kv_cache=bool(mtp_dsa["fp8_kv_cache"]),
            vision_hidden_size=int(vis["hidden_size"]),
            vision_intermediate_size=int(vis["intermediate_size"]),
            vision_num_hidden_layers=int(vis["num_hidden_layers"]),
            vision_num_attention_heads=int(vis["num_attention_heads"]),
            vision_patch_size=int(vis["patch_size"]),
            vision_image_size=int(vis["image_size"]),
            vision_rope_theta=float(vis["rope_theta"]),
            vision_spatial_merge_size=int(vis["spatial_merge_size"]),
            vision_image_token_id=int(vis["image_token_id"]),
            vision_image_break_token_id=int(vis["image_break_token_id"]),
            vision_image_end_token_id=int(vis["image_end_token_id"]),
            vision_add_pre_mm_norm=bool(vis["add_pre_mm_projector_layer_norm"]),
            vision_adapter_bias=bool(vis["adapter_bias"]),
            vision_projector_gelu_tanh=bool(vis["projector_gelu_tanh_approximate"]),
            blocks=blocks,
            sublayer_to_block=sublayer_to_block,
        )


# =============================================================================
# 2. Exact Math Primitives (RMSNorm, WideResidual, ClampedReLU2, MXFP4, MXFP8, KV)
# =============================================================================
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(x.dtype)


def layer_norm_exact(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    diff = xf - mean
    var = (diff * diff).mean(dim=-1, keepdim=True)
    y = diff * torch.rsqrt(var + eps) * weight.float() + bias.float()
    return y.to(x.dtype)


def rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    group_size: int = 64,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Exact vLLM RMSNormGated(norm_before_gate=False, activation='silu', group_size=64)."""
    orig_dtype = x.dtype
    xf = x.float() * F.silu(gate.float())
    *lead, D = xf.shape
    xg = xf.reshape(*lead, D // group_size, group_size)
    inv_rms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = (xg * inv_rms).reshape(*lead, D) * weight.float()
    return out.to(orig_dtype)


def wide_read(streams: torch.Tensor, read_logit: torch.Tensor) -> torch.Tensor:
    """Exact WideResidualReadout.read: streams [B, T, S, D], read_logit [S] -> [B, T, D]."""
    factors = torch.sigmoid(read_logit.float()).to(streams.dtype).float()
    return torch.einsum("s,btsd->btd", factors, streams.float()).to(streams.dtype)


def wide_write(
    streams: torch.Tensor,
    update: torch.Tensor,
    write_logit: torch.Tensor,
    retention_logit: torch.Tensor,
    max_forget: float = 0.1,
) -> torch.Tensor:
    """Exact WideResidualConnection.write matching wide_residual.py."""
    w = (2.0 * torch.sigmoid(write_logit.float())).to(streams.dtype).float().view(1, 1, -1, 1)
    r = (
        1.0 - max_forget * torch.sigmoid(-retention_logit.float())
    ).to(streams.dtype).float().view(1, 1, -1, 1)
    out = streams.float() * r + update.float().unsqueeze(2) * w
    return out.to(streams.dtype)


def clamped_relu2_mlp(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact `mlp.py` `_clamped_relu2_kernel` (DenseFFN & shared_experts): FP32 relu^2 -> BF16."""
    clamped = clamp_scale * torch.tanh(x.float() * (1.0 / clamp_scale))
    r = torch.relu(clamped)
    return (r * r).to(x.dtype)


def clamped_relu2_moe(x: torch.Tensor, clamp_scale: float = 16.0) -> torch.Tensor:
    """Exact `moe.py` `clamped_relu2` (routed experts): BF16 rounding point before relu().square()."""
    clamped = (clamp_scale * torch.tanh(x.float() / clamp_scale)).to(x.dtype)
    return torch.relu(clamped).square()


def _make_e2m1_byte_lut(device: torch.device) -> torch.Tensor:
    """256x2 FP32 LUT mapping every packed uint8 MXFP4 byte -> (even_val, odd_val)."""
    lut16 = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
    b = torch.arange(256, dtype=torch.int64)
    lo = lut16[b & 0x0F]
    hi = lut16[(b >> 4) & 0x0F]
    return torch.stack((lo, hi), dim=-1).to(device)  # [256, 2]


def _make_e8m0_lut(device: torch.device) -> torch.Tensor:
    """256-entry FP32 LUT matching `torch.float8_e8m0fnu` bit-for-bit on MPS and CPU."""
    vals = [2.0 ** (-127)] + [2.0 ** (i - 127) for i in range(1, 255)] + [float("nan")]
    return torch.tensor(vals, dtype=torch.float32, device=device)


@torch.no_grad()
def dequantize_mxfp4_packed(
    q_u8: torch.Tensor,
    s_u8: torch.Tensor,
    byte_lut: torch.Tensor,
    e8m0_lut: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact OCP MXFP4 dequantization matching `dequantize_mxfp4_e8m0` bit-for-bit (0.0 diff)."""
    vals = byte_lut[q_u8.to(torch.int32)].reshape(*s_u8.shape, 32)
    sc = e8m0_lut[s_u8.to(torch.int32)].unsqueeze(-1)
    return (vals * sc).reshape(*q_u8.shape[:-1], -1).to(out_dtype)


def _ue8m0_ceil_scale(amax: torch.Tensor, fp8_max: float = 448.0, amax_floor: float = 0.0) -> torch.Tensor:
    """Exact upward power-of-two FP32 scale from `indexer.py` / `sparse_mqa_fp8_cache.py`."""
    a = amax.float()
    if amax_floor > 0.0:
        a = a.clamp_min(amax_floor)
    scale = a / fp8_max
    bits = scale.view(torch.int32)
    # Positive non-negative FP32: (bits + 0x007FFFFF) & 0x7F800000
    rounded_bits = (bits + 0x007FFFFF) & 0x7F800000
    return rounded_bits.view(torch.float32)


@torch.no_grad()
def quantize_fp8_ds_mla_kv(x: torch.Tensor, scale_floor: float = 0.0) -> torch.Tensor:
    """Exact official `sparse_mqa_fp8_cache.py` KV cache quant/dequant (group=128, UE8M0 FP8 E4M3)."""
    orig_dtype = x.dtype
    *lead, D = x.shape
    assert D == 256
    xg = x.float().reshape(*lead, 2, 128)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = _ue8m0_ceil_scale(amax, fp8_max=448.0, amax_floor=448.0 * scale_floor)
    inv_s = torch.where(scale > 0.0, 1.0 / scale, torch.zeros_like(scale))
    q_fp8 = (xg * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q_fp8.float() * scale).reshape(*lead, D).to(orig_dtype)


@torch.no_grad()
def quantize_q8_0_g64_kv(x: torch.Tensor) -> torch.Tensor:
    """Exact HeavyMetal symmetric Q8_0 g=64 KV cache quant/dequant."""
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


@torch.no_grad()
def quantize_mxfp8_dynamic_act(x: torch.Tensor) -> torch.Tensor:
    """Exact official vLLM dynamic MXFP8 (group=32, UE8M0, E4M3FN) activation quant/dequant."""
    orig_dtype = x.dtype
    *lead, K = x.shape
    assert K % 32 == 0
    xb = x.float().reshape(*lead, K // 32, 32)
    amax = xb.abs().amax(dim=-1, keepdim=True)
    # Matches _rms_norm_store in wide_residual.py & _mxfp8_e4m3_quantize_torch
    bits = (amax * (1.0 / 448.0)).view(torch.int32)
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    round_up = (mant != 0) & ((exp != 0) | (mant > 0x400000))
    e8m0 = (exp + round_up.to(torch.int32)).clamp(0, 254)
    inv_s = torch.where(e8m0 == 0, torch.zeros_like(amax), ((254 - e8m0) << 23).view(torch.float32))
    descale = torch.where(e8m0 > 0, (e8m0 << 23).view(torch.float32), torch.full_like(amax, 2.0 ** (-127)))
    q = (xb * inv_s).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * descale).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_mxfp8_weight_with_qscale(w: torch.Tensor, qscale: torch.Tensor) -> torch.Tensor:
    """Exact official `quantize_weight_to_mxfp8` + dequant back to BF16 using shipped `qscale_weight`."""
    m, n = qscale.shape
    bm, bn = w.shape[0] // m, w.shape[1] // n
    sf = qscale.to(device=w.device, dtype=torch.float32)
    scaled = (w.float().view(m, bm, n, bn) / sf.view(m, 1, n, 1)).reshape_as(w)
    qw = scaled.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = qw.float().view(m, bm, n, bn) * sf.view(m, 1, n, 1)
    return deq.reshape_as(w).to(w.dtype)


# =============================================================================
# 3. Exact HeavyMetal 4-bit L=12 (128-state) Trellis-KV C++ Bridge (Bit-Exact!)
# =============================================================================
_TRELLIS_LIB: ctypes.CDLL | None = None


def _get_trellis_kv_lib() -> ctypes.CDLL:
    """Compile/load tiny C++ wrapper implementing bit-exact `trellis_kv.mm` CPU Viterbi."""
    global _TRELLIS_LIB
    if _TRELLIS_LIB is not None:
        return _TRELLIS_LIB

    cache_dir = Path.home() / ".cache" / "heavymetal"
    cache_dir.mkdir(parents=True, exist_ok=True)
    code = r'''
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {
constexpr uint32_t kLutSize = 2048u;
constexpr double kSigma = 1.10;
constexpr std::array<uint32_t, 8> kSignMask = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

double acklam_norm_ppf(double p) noexcept {
    static constexpr double a[] = {
        -3.969683028665376e+01,  2.209460984245205e+02,
        -2.759285104469687e+02,  1.383577518672690e+02,
        -3.066479806614716e+01,  2.506628277459239e+00
    };
    static constexpr double b[] = {
        -5.447609879822406e+01,  1.615858368580409e+02,
        -1.556989798598866e+02,  6.680131188771972e+01,
        -1.328068155288572e+01
    };
    static constexpr double c[] = {
        -7.784894002430293e-03, -3.223964580411365e-01,
        -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00,  2.938163982698783e+00
    };
    static constexpr double d[] = {
         7.784695709041462e-03,  3.224671290700398e-01,
         2.445134137142996e+00,  3.754408661907416e+00
    };
    constexpr double plow = 0.02425;
    constexpr double phigh = 1.0 - plow;
    if (p < plow) {
        double q = std::sqrt(-2.0 * std::log(p));
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
               ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    } else if (p <= phigh) {
        double q = p - 0.5;
        double r = q * q;
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q /
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0);
    } else {
        double q = std::sqrt(-2.0 * std::log(1.0 - p));
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) /
                ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0);
    }
}

inline uint64_t splitmix64_next(uint64_t& state) noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline float fp16_to_f32(uint16_t bits) noexcept {
    return static_cast<float>(std::bit_cast<_Float16>(bits));
}

inline uint16_t f32_to_fp16(float f) noexcept {
    return std::bit_cast<uint16_t>(static_cast<_Float16>(f));
}

inline float sign256(uint32_t idx) noexcept {
    return ((kSignMask[idx >> 5u] >> (idx & 31u)) & 1u) ? -1.0f : 1.0f;
}

inline void fwht256(float* v) noexcept {
    for (uint32_t len = 1u; len < 256u; len <<= 1u) {
        for (uint32_t i = 0u; i < 256u; i += (len << 1u)) {
            for (uint32_t j = 0u; j < len; ++j) {
                float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (uint32_t i = 0u; i < 256u; ++i) v[i] *= 0.0625f;
}

const float* get_lut_f32() {
    static float lut_f[kLutSize];
    static bool init = false;
    if (!init) {
        std::vector<uint16_t> q(kLutSize);
        for (uint32_t i = 0; i < kLutSize; ++i) {
            double p = (double(i) + 0.5) / double(kLutSize);
            q[i] = f32_to_fp16(static_cast<float>(acklam_norm_ppf(p) * kSigma));
        }
        std::vector<uint32_t> perm(kLutSize);
        std::iota(perm.begin(), perm.end(), 0u);
        uint64_t rng = 0x5452454C4C49534BULL;
        for (uint32_t i = kLutSize - 1u; i > 0u; --i) {
            uint32_t j = static_cast<uint32_t>(splitmix64_next(rng) % (uint64_t(i) + 1u));
            std::swap(perm[i], perm[j]);
        }
        for (uint32_t i = 0; i < kLutSize; ++i) lut_f[i] = fp16_to_f32(q[perm[i]]);
        init = true;
    }
    return lut_f;
}
} // namespace

extern "C" void hm_trellis_kv_qdq_batch(const float* in_ptr, float* out_ptr, int64_t n_vecs) {
    const float* lut_f = get_lut_f32();
    for (int64_t v = 0; v < n_vecs; ++v) {
        const float* in256 = in_ptr + v * 256;
        float* out256 = out_ptr + v * 256;
        float x_rot[256];
        for (uint32_t i = 0; i < 256u; ++i) x_rot[i] = in256[i] * sign256(i);
        fwht256(x_rot);

        float ss = 0.0f;
        for (uint32_t i = 0; i < 256u; ++i) ss = std::fma(x_rot[i], x_rot[i], ss);
        if (ss == 0.0f) {
            std::memset(out256, 0, 256 * sizeof(float));
            continue;
        }
        float rms_f = std::sqrt(ss * (1.0f / 256.0f) + 1e-8f);
        uint16_t rms_bits = f32_to_fp16(std::min(rms_f, 65504.0f));
        float rms_q = fp16_to_f32(rms_bits);
        float inv_rms = (rms_q > 0.0f) ? (1.0f / rms_q) : 0.0f;
        for (uint32_t i = 0; i < 256u; ++i) x_rot[i] *= inv_rms;

        float cost[2][128];
        for (uint32_t s = 0; s < 128u; ++s) cost[0][s] = 0.0f;
        uint8_t bp[128u * 128u];

        for (uint32_t k = 0; k < 128u; ++k) {
            const float x0 = x_rot[2u * k];
            const float x1 = x_rot[2u * k + 1u];
            uint8_t bp0[128];
            for (uint32_t sn = 0; sn < 128u; ++sn) {
                const uint32_t base_sp = sn >> 4u;
                float best_c = 1e30f;
                uint32_t best_p = 0u;
                for (uint32_t p = 0; p < 16u; ++p) {
                    float d = lut_f[(p << 7u) | sn] - x0;
                    float c = std::fma(d, d, cost[0][(p << 3u) | base_sp]);
                    if (c < best_c) { best_c = c; best_p = p; }
                }
                cost[1][sn] = best_c;
                bp0[sn] = static_cast<uint8_t>(best_p);
            }
            for (uint32_t sn = 0; sn < 128u; ++sn) {
                const uint32_t base_sp = sn >> 4u;
                float best_c = 1e30f;
                uint32_t best_p = 0u;
                for (uint32_t p = 0; p < 16u; ++p) {
                    float d = lut_f[(p << 7u) | sn] - x1;
                    float c = std::fma(d, d, cost[1][(p << 3u) | base_sp]);
                    if (c < best_c) { best_c = c; best_p = p; }
                }
                cost[0][sn] = best_c;
                bp[k * 128u + sn] = static_cast<uint8_t>(bp0[sn] | (best_p << 4u));
            }
        }
        uint32_t s = 0u;
        float best_v = cost[0][0];
        for (uint32_t k = 1u; k < 128u; ++k) {
            if (cost[0][k] < best_v) { best_v = cost[0][k]; s = k; }
        }
        uint32_t packed33[33];
        for (int w = 31; w >= 0; --w) {
            uint32_t packed = 0u;
            for (int j = 3; j >= 0; --j) {
                const uint32_t k_pair = static_cast<uint32_t>(w * 4 + j);
                uint32_t u_odd = s & 0xFu;
                uint32_t p_odd = (static_cast<uint32_t>(bp[k_pair * 128u + s]) >> 4u) & 0xFu;
                s = (p_odd << 3u) | (s >> 4u);
                uint32_t u_even = s & 0xFu;
                uint32_t p_even = static_cast<uint32_t>(bp[k_pair * 128u + s]) & 0xFu;
                s = (p_even << 3u) | (s >> 4u);
                const uint32_t shift = static_cast<uint32_t>(j) * 8u;
                packed |= (u_even << shift) | (u_odd << (shift + 4u));
            }
            packed33[1u + static_cast<uint32_t>(w)] = packed;
        }
        packed33[0] = static_cast<uint32_t>(rms_bits) | ((s & 0x7Fu) << 16u);

        const uint32_t hdr = packed33[0];
        const float rms = fp16_to_f32(static_cast<uint16_t>(hdr & 0xFFFFu));
        for (uint32_t lane = 0u; lane < 32u; ++lane) {
            uint32_t w_cur = packed33[1u + lane];
            uint32_t st = (lane == 0u)
                ? ((hdr >> 16u) & 0x7Fu)
                : ((((packed33[lane] >> 24u) & 0x7u) << 4u) | (packed33[lane] >> 28u));
            for (uint32_t j = 0u; j < 8u; ++j) {
                uint32_t key = (st << 4u) | (w_cur & 0xFu);
                out256[lane * 8u + j] = lut_f[key] * rms;
                st = key & 0x7Fu;
                w_cur >>= 4u;
            }
        }
        fwht256(out256);
        for (uint32_t i = 0; i < 256u; ++i) out256[i] *= sign256(i);
    }
}
'''
    h = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
    dylib_path = cache_dir / f"libhm_trellis_kv_py_{h}.dylib"
    if not dylib_path.exists():
        with tempfile.TemporaryDirectory(prefix="hm_trellis_kv_") as td:
            src = Path(td) / "trellis_qdq.cpp"
            src.write_text(code, encoding="utf-8")
            tmp_out = cache_dir / f".tmp_trellis_{os.getpid()}.dylib"
            res = subprocess.run(
                ["clang++", "-O3", "-std=c++20", "-shared", "-fPIC", str(src), "-o", str(tmp_out)],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                raise RuntimeError(f"clang++ trellis_kv failed: {res.stderr}")
            os.replace(tmp_out, dylib_path)
    lib = ctypes.CDLL(str(dylib_path))
    lib.hm_trellis_kv_qdq_batch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.hm_trellis_kv_qdq_batch.restype = None
    _TRELLIS_LIB = lib
    return lib


@torch.no_grad()
def quantize_trellis_kv_4b(x: torch.Tensor) -> torch.Tensor:
    """Bit-exact HeavyMetal 4-bit L=12 (128-state) Trellis-KV quant/dequant for d=256."""
    orig_dtype = x.dtype
    orig_dev = x.device
    orig_shape = x.shape
    assert orig_shape[-1] == 256
    arr_in = np.ascontiguousarray(x.float().cpu().numpy().reshape(-1, 256), dtype=np.float32)
    arr_out = np.empty_like(arr_in)
    lib = _get_trellis_kv_lib()
    lib.hm_trellis_kv_qdq_batch(arr_in.ctypes.data, arr_out.ctypes.data, arr_in.shape[0])
    return torch.from_numpy(arr_out).reshape(orig_shape).to(device=orig_dev, dtype=orig_dtype)


def apply_kv_quant(x: torch.Tensor, kv_mode: str) -> torch.Tensor:
    if kv_mode == "bf16":
        return x
    if kv_mode == "fp8_ds_mla":
        return quantize_fp8_ds_mla_kv(x)
    if kv_mode == "q8_0_g64":
        return quantize_q8_0_g64_kv(x)
    if kv_mode == "trellis_kv_4b":
        return quantize_trellis_kv_4b(x)
    raise ValueError(f"Unsupported kv_mode: {kv_mode!r}")


# =============================================================================
# 4. Exact GDP Recurrence (Sequential + Algebraically Exact Chunked WY)
# =============================================================================
def _inv_unit_lower_tri(A_strict: torch.Tensor) -> torch.Tensor:
    """Exact recursive 2x2 block inversion of (I + A_strict) for power-of-2 C."""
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
    """Exact sequential H-step Gated DeltaProduct recurrence in FP32.

    Shapes:
      q:     [B, T, H_K, d_K]     (L2-normed, scaled by d_K^-0.5)
      k:     [B, T, M, H_K, d_K]  (L2-normed)
      v:     [B, T, M, H_V, d_V]
      beta:  [B, T, M, H_V]       (FP32 sigmoid)
      g:     [B, T, H_V]          (FP32 log_decay <= 0)
      state: [B, H_V, d_V, d_K]   (FP32)
    """
    B, T, M, HV, dV = v.shape
    HK, dK = q.shape[2], q.shape[3]
    assert HK == HV
    if state is None:
        S = torch.zeros(B, HV, dV, dK, device=q.device, dtype=torch.float32)
    else:
        S = state.float().clone()

    qf = q.float()
    kf = k.float()
    vf = v.float()
    bf = beta.float()
    gf = g.float()

    outs = []
    for t in range(T):
        S = S * torch.exp(gf[:, t]).unsqueeze(-1).unsqueeze(-1)
        for s in range(M):
            ks = kf[:, t, s]  # [B, HV, dK]
            vs = vf[:, t, s]  # [B, HV, dV]
            bs = bf[:, t, s].unsqueeze(-1)  # [B, HV, 1]
            Sk = torch.matmul(S, ks.unsqueeze(-1)).squeeze(-1)  # [B, HV, dV]
            delta = bs * (vs - Sk)
            S = S + delta.unsqueeze(-1) * ks.unsqueeze(-2)
        ot = torch.matmul(S, qf[:, t].unsqueeze(-1)).squeeze(-1)  # [B, HV, dV]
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
    """Algebraically exact Chunked WY Gated DeltaProduct recurrence in FP32."""
    B, T, M, HV, dV = v.shape
    HK, dK = q.shape[2], q.shape[3]
    assert HK == HV
    T_virt = T * M
    C = chunk_size
    pad = (C - (T_virt % C)) % C
    n_chunks = (T_virt + pad) // C

    k_v = k.float().permute(0, 3, 1, 2, 4).reshape(B, HV, T_virt, dK)
    v_v = v.float().permute(0, 3, 1, 2, 4).reshape(B, HV, T_virt, dV)
    beta_v = beta.float().permute(0, 3, 1, 2).reshape(B, HV, T_virt)

    g_v = torch.zeros(B, HV, T, M, device=q.device, dtype=torch.float32)
    g_v[:, :, :, 0] = g.float().permute(0, 2, 1)
    g_v = g_v.reshape(B, HV, T_virt)

    q_v = torch.zeros(B, HV, T, M, dK, device=q.device, dtype=torch.float32)
    q_v[:, :, :, M - 1, :] = q.float().permute(0, 2, 1, 3)
    q_v = q_v.reshape(B, HV, T_virt, dK)

    if pad > 0:
        k_v = F.pad(k_v, (0, 0, 0, pad))
        v_v = F.pad(v_v, (0, 0, 0, pad))
        beta_v = F.pad(beta_v, (0, pad))
        g_v = F.pad(g_v, (0, pad))
        q_v = F.pad(q_v, (0, 0, 0, pad))

    k_c = k_v.reshape(B, HV, n_chunks, C, dK)
    q_c = q_v.reshape(B, HV, n_chunks, C, dK)
    v_c = v_v.reshape(B, HV, n_chunks, C, dV)
    beta_c = beta_v.reshape(B, HV, n_chunks, C)
    g_c = g_v.reshape(B, HV, n_chunks, C)

    G_c = g_c.cumsum(dim=-1)
    mask_strict = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=-1)
    mask_causal = torch.tril(torch.ones(C, C, device=q.device, dtype=torch.bool), diagonal=0)

    kk = k_c @ k_c.transpose(-1, -2)
    qk = q_c @ k_c.transpose(-1, -2)

    diff_G = (G_c.unsqueeze(-1) - G_c.unsqueeze(-2)).clamp(max=0.0)
    exp_diff = torch.exp(diff_G)

    A = (beta_c.unsqueeze(-1) * exp_diff * kk).masked_fill(~mask_strict, 0.0)
    T_inv = _inv_unit_lower_tri(A)

    exp_G = torch.exp(G_c)
    U = T_inv @ (beta_c.unsqueeze(-1) * v_c)
    W = T_inv @ ((beta_c * exp_G).unsqueeze(-1) * k_c)

    M_attn = (exp_diff * qk).masked_fill(~mask_causal, 0.0)
    Q_scaled = exp_G.unsqueeze(-1) * q_c
    G_end = G_c[:, :, :, -1]
    decay_end = torch.exp(G_end)
    K_decay = torch.exp((G_end.unsqueeze(-1) - G_c).clamp(max=0.0)).unsqueeze(-1) * k_c

    # Transposed state H = S^T: [B, HV, dK, dV]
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


# =============================================================================
# 5. State Caches (GDP conv+SSM, DSA KV+Indexer K, MTP DSA KV+Indexer K)
# =============================================================================
class NemoChonkCache:
    """Exact incremental inference cache for 32x GDP + 8x DSA + 1x MTP."""

    def __init__(
        self,
        kv_mode: str = "bf16",
        indexer_fp8: bool = True,
        mtp_kv_mode: str = "bf16",
    ) -> None:
        self.kv_mode = kv_mode
        self.indexer_fp8 = indexer_fp8
        self.mtp_kv_mode = mtp_kv_mode
        self.seq_len = 0
        self.mtp_seq_len = 0
        # GDP states keyed by block_idx: conv=(q_st, k_st, v_st), ssm=[B, 24, 64, 128]
        self.gdp_conv: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.gdp_ssm: dict[int, torch.Tensor] = {}
        # DSA states keyed by block_idx (or -1 for MTP): k=[B, 1, S, 256], v=[B, 1, S, 256]
        self.dsa_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        # Indexer K cache keyed by block_idx (or -1 for MTP): (k_cached [B, S, 128], k_scale [B, S] or None)
        self.idx_k: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}

    def clone_mtp_state(self) -> tuple[int, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor | None] | None]:
        kv = self.dsa_kv.get(-1)
        ik = self.idx_k.get(-1)
        kv_c = (kv[0].clone(), kv[1].clone()) if kv is not None else None
        ik_c = (ik[0].clone(), ik[1].clone() if ik[1] is not None else None) if ik is not None else None
        return self.mtp_seq_len, kv_c, ik_c

    def restore_mtp_state(
        self,
        saved: tuple[int, tuple[torch.Tensor, torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor | None] | None],
    ) -> None:
        self.mtp_seq_len, kv_c, ik_c = saved
        if kv_c is None:
            self.dsa_kv.pop(-1, None)
        else:
            self.dsa_kv[-1] = kv_c
        if ik_c is None:
            self.idx_k.pop(-1, None)
        else:
            self.idx_k[-1] = ik_c


# =============================================================================
# 6. Packed MXFP4 Routed Expert Container (NEVER expands all 512 experts at once!)
# =============================================================================
@dataclass
class PackedMXFP4Experts:
    """Stores 512 routed experts packed as uint8 (1.594 GiB/layer)."""

    w1_q: torch.Tensor  # [512, 4096, 384] uint8
    w1_s: torch.Tensor  # [512, 4096, 24] uint8
    w2_q: torch.Tensor  # [512, 768, 2048] uint8
    w2_s: torch.Tensor  # [512, 768, 128] uint8


# =============================================================================
# 7. Exact Sparsity Stats Accumulator
# =============================================================================
@dataclass
class SparsityAccumulator:
    dense_zeros: int = 0
    dense_total: int = 0
    dense_per_block: dict[int, list[int]] = field(default_factory=dict)
    shared_zeros: int = 0
    shared_total: int = 0
    shared_per_block: dict[int, list[int]] = field(default_factory=dict)
    routed_zeros: int = 0
    routed_total: int = 0
    routed_per_block: dict[int, list[int]] = field(default_factory=dict)

    def record(self, kind: str, block_idx: int, act: torch.Tensor) -> None:
        z = int((act == 0).sum().item())
        n = int(act.numel())
        if kind == "dense":
            self.dense_zeros += z
            self.dense_total += n
            acc = self.dense_per_block.setdefault(block_idx, [0, 0])
            acc[0] += z
            acc[1] += n
        elif kind == "shared":
            self.shared_zeros += z
            self.shared_total += n
            acc = self.shared_per_block.setdefault(block_idx, [0, 0])
            acc[0] += z
            acc[1] += n
        elif kind == "routed":
            self.routed_zeros += z
            self.routed_total += n
            acc = self.routed_per_block.setdefault(block_idx, [0, 0])
            acc[0] += z
            acc[1] += n

    def summary(self) -> dict[str, Any]:
        def pct(z: int, n: int) -> float:
            return 100.0 * z / max(n, 1)

        return {
            "dense_ffn_zero_pct": pct(self.dense_zeros, self.dense_total),
            "dense_ffn_per_block": {
                b: round(pct(v[0], v[1]), 3) for b, v in sorted(self.dense_per_block.items())
            },
            "shared_experts_zero_pct": pct(self.shared_zeros, self.shared_total),
            "shared_experts_per_block": {
                b: round(pct(v[0], v[1]), 3) for b, v in sorted(self.shared_per_block.items())
            },
            "routed_experts_zero_pct": pct(self.routed_zeros, self.routed_total),
            "routed_experts_per_block": {
                b: round(pct(v[0], v[1]), 3) for b, v in sorted(self.routed_per_block.items())
            },
        }


# =============================================================================
# 8. Pixtral 2D RoPE Helpers
# =============================================================================
def precompute_freqs_cis_2d(
    dim: int, height: int, width: int, theta: float = 10000.0
) -> torch.Tensor:
    """Exact `pixtral.py` 2D RoPE frequencies -> real [height, width, dim//2, 2]."""
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    h = torch.arange(height, dtype=torch.float32)
    w = torch.arange(width, dtype=torch.float32)
    freqs_h = torch.outer(h, freqs[::2]).float()
    freqs_w = torch.outer(w, freqs[1::2]).float()
    freqs_2d = torch.cat(
        [
            freqs_h[:, None, :].repeat(1, width, 1),
            freqs_w[None, :, :].repeat(height, 1, 1),
        ],
        dim=-1,
    )
    return torch.stack((torch.cos(freqs_2d), torch.sin(freqs_2d)), dim=-1)


def apply_rotary_emb_vit(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact `pixtral.py` `_apply_rotary_emb_vit_real` (MPS-safe, no complex ops needed)."""
    cos = freqs_cis[None, :, None, :, 0]
    sin = freqs_cis[None, :, None, :, 1]

    def rotate(x: torch.Tensor) -> torch.Tensor:
        x_ = x.float().reshape(*x.shape[:-1], -1, 2)
        x_re, x_im = x_[..., 0], x_[..., 1]
        out = torch.stack((x_re * cos - x_im * sin, x_re * sin + x_im * cos), dim=-1)
        return out.flatten(3).to(x.dtype)

    return rotate(xq), rotate(xk)


# =============================================================================
# 9. Complete NemoChonk-Nano-95B-A7B Reference Model
# =============================================================================
_EXPERT_KEY_RE = re.compile(
    r"^(layers\.(\d+)|mtp_layers\.0)\.experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$"
)


class NemoChonkModel:
    """100% mathematically exact PyTorch reference model for Mistral 5 Nano."""

    def __init__(
        self,
        cfg: NemoChonkConfig,
        weights: dict[str, torch.Tensor],
        qscales: dict[str, torch.Tensor],
        experts: dict[str, PackedMXFP4Experts],
        device: torch.device,
        expert_device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.cfg = cfg
        self.weights = weights  # canonical checkpoint keys -> device tensors
        self.qscales = qscales  # canonical checkpoint keys (ending in .qscale_weight) -> CPU FP32
        self.experts = experts  # keyed by "layers.{sublayer_idx}" or "mtp_layers.0"
        self.device = device
        self.expert_device = expert_device
        self.dtype = dtype

        self.byte_lut = _make_e2m1_byte_lut(device)
        self.e8m0_lut = _make_e8m0_lut(device)
        self._vision_freqs_cis: torch.Tensor | None = None

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        device: str | torch.device = "mps",
        expert_device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        load_vision: bool = True,
        load_mtp: bool = True,
        load_experts: bool = True,
        verbose: bool = True,
    ) -> "NemoChonkModel":
        t0 = time.time()
        model_path = Path(model_dir)
        cfg = NemoChonkConfig.from_params_json(model_path / "params.json")
        idx_data = json.loads((model_path / "consolidated.safetensors.index.json").read_text())
        wm: dict[str, str] = idx_data["weight_map"]

        dev = torch.device(device)
        edev = torch.device(expert_device)

        weights: dict[str, torch.Tensor] = {}
        qscales: dict[str, torch.Tensor] = {}
        experts: dict[str, PackedMXFP4Experts] = {}

        # Pre-allocate packed uint8 expert containers on expert_device
        if load_experts:
            moe_prefixes = [
                f"layers.{b.mixer_sublayer_idx}" for b in cfg.blocks if b.is_moe
            ]
            if load_mtp and cfg.mtp_is_moe:
                moe_prefixes.append("mtp_layers.0")
            for pref in moe_prefixes:
                experts[pref] = PackedMXFP4Experts(
                    w1_q=torch.empty(
                        (cfg.moe_num_experts, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim // 2),
                        dtype=torch.uint8,
                        device=edev,
                    ),
                    w1_s=torch.empty(
                        (cfg.moe_num_experts, cfg.moe_expert_hidden_dim, cfg.moe_latent_dim // 32),
                        dtype=torch.uint8,
                        device=edev,
                    ),
                    w2_q=torch.empty(
                        (cfg.moe_num_experts, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim // 2),
                        dtype=torch.uint8,
                        device=edev,
                    ),
                    w2_s=torch.empty(
                        (cfg.moe_num_experts, cfg.moe_latent_dim, cfg.moe_expert_hidden_dim // 32),
                        dtype=torch.uint8,
                        device=edev,
                    ),
                )

        # Group keys by shard for sequential disk reads
        by_shard: dict[str, list[str]] = {}
        for k, sh in wm.items():
            by_shard.setdefault(sh, []).append(k)

        vis_prefixes = (
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
        )

        n_loaded = 0
        for sh in sorted(by_shard.keys()):
            sh_path = model_path / sh
            if verbose:
                print(f"[load] reading {sh} ({len(by_shard[sh])} tensors)...", flush=True)
            with safe_open(str(sh_path), framework="pt", device="cpu") as f:
                for k in by_shard[sh]:
                    if not load_vision and k.startswith(vis_prefixes):
                        continue
                    if not load_mtp and k.startswith("mtp_"):
                        continue

                    m = _EXPERT_KEY_RE.match(k)
                    if m is not None:
                        if not load_experts:
                            continue
                        pref = m.group(1)
                        e_idx = int(m.group(3))
                        proj = m.group(4)
                        kind = m.group(5)
                        t = f.get_tensor(k)
                        box = experts[pref]
                        if proj == "w1" and kind == "weight":
                            box.w1_q[e_idx].copy_(t)
                        elif proj == "w1" and kind == "weight_scale":
                            box.w1_s[e_idx].copy_(t)
                        elif proj == "w2" and kind == "weight":
                            box.w2_q[e_idx].copy_(t)
                        else:
                            box.w2_s[e_idx].copy_(t)
                        n_loaded += 1
                        continue

                    t = f.get_tensor(k)
                    if k.endswith(".qscale_weight"):
                        qscales[k] = t.to(torch.float32)
                    elif k.endswith(".router_biases"):
                        weights[k] = t.to(device=dev, dtype=torch.float32)
                    else:
                        weights[k] = t.to(device=dev, dtype=dtype)
                    n_loaded += 1

        if dev.type == "mps":
            torch.mps.synchronize()
        if verbose:
            print(
                f"[load] loaded {n_loaded} tensors ({len(weights)} dense on {dev}, "
                f"{len(qscales)} qscales on cpu, {len(experts)} packed MXFP4 MoE layers on {edev}) "
                f"in {time.time() - t0:.2f}s",
                flush=True,
            )
        return cls(cfg, weights, qscales, experts, dev, edev, dtype)

    # -------------------------------------------------------------------------
    # Linear helper with optional activation quant & Hessian capture hooks
    # -------------------------------------------------------------------------
    def _linear(
        self,
        x: torch.Tensor,
        w_key: str,
        *,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
        hess_key: str | None = None,
    ) -> torch.Tensor:
        if hess_hook is not None and hess_key is not None:
            hess_hook(hess_key, x)
        if act_quant_fn is not None:
            x = act_quant_fn(x, w_key)
        return F.linear(x, self.weights[w_key])

    # -------------------------------------------------------------------------
    # Exact GDP Linear Attention Block
    # -------------------------------------------------------------------------
    def _forward_gdp(
        self,
        x: torch.Tensor,
        block: BlockSpec,
        cache: NemoChonkCache | None,
        *,
        use_sequential: bool = False,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x.shape
        p = f"layers.{block.mixer_sublayer_idx}.attention"
        b_idx = block.block_idx
        hk_in = f"B{b_idx}.gdp_in"

        if hess_hook is not None:
            hess_hook(hk_in, x)

        q = self._linear(x, f"{p}.wq.weight", act_quant_fn=act_quant_fn)
        k = self._linear(x, f"{p}.wk.weight", act_quant_fn=act_quant_fn)
        v = self._linear(x, f"{p}.wv.weight", act_quant_fn=act_quant_fn)
        gate = self._linear(x, f"{p}.wo_gate.weight", act_quant_fn=act_quant_fn)
        decay = self._linear(x, f"{p}.w_decay.weight", act_quant_fn=act_quant_fn)
        beta_logits = self._linear(x, f"{p}.w_beta.weight", act_quant_fn=act_quant_fn)

        # Causal depthwise conv1d (k=4, no bias) + SiLU
        k_size = cfg.gdp_conv_kernel_size
        state_len = k_size - 1
        prev_conv = cache.gdp_conv.get(b_idx) if cache is not None else None
        new_conv: list[torch.Tensor] = []

        def run_conv(
            tensor: torch.Tensor, w_name: str, st: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            # tensor: [B, T, C] -> [B, C, T]
            xt = tensor.transpose(1, 2).float()
            C = xt.shape[1]
            if st is None:
                st_in = torch.zeros(B, C, state_len, device=xt.device, dtype=torch.float32)
            else:
                st_in = st.float()
            x_cat = torch.cat([st_in, xt], dim=-1)  # [B, C, state_len + T]
            next_st = x_cat[:, :, -state_len:].to(tensor.dtype).contiguous()
            cw = self.weights[w_name].float().unsqueeze(1)  # [C, 1, 4]
            y = F.conv1d(x_cat, cw, bias=None, padding=0, groups=C)
            return F.silu(y).to(tensor.dtype).transpose(1, 2).contiguous(), next_st

        q, q_st = run_conv(q, f"{p}.q_conv1d.weight", prev_conv[0] if prev_conv else None)
        k, k_st = run_conv(k, f"{p}.k_conv1d.weight", prev_conv[1] if prev_conv else None)
        v, v_st = run_conv(v, f"{p}.v_conv1d.weight", prev_conv[2] if prev_conv else None)
        if cache is not None:
            cache.gdp_conv[b_idx] = (q_st, k_st, v_st)

        # Head-major reshape matching MistralGDPAttention._split_qkv & _beta_logits!
        H = cfg.gdp_num_householder
        n_h = cfg.gdp_n_v_heads
        d_k = cfg.gdp_qk_head_dim
        d_v = cfg.gdp_v_head_dim

        q_h = q.view(B, T, n_h, d_k).float()
        k_h = k.view(B, T, n_h, H, d_k).transpose(2, 3).float()  # [B, T, H, n_h, d_k]
        v_h = v.view(B, T, n_h, H, d_v).transpose(2, 3).float()  # [B, T, H, n_h, d_v]
        beta_h = torch.sigmoid(
            beta_logits.view(B, T, n_h, H).transpose(2, 3).float()
        )  # [B, T, H, n_h]

        # Exact L2 norm (eps=1e-6) + q scaling (d_k^-0.5)
        q_h = q_h * torch.rsqrt((q_h * q_h).sum(dim=-1, keepdim=True) + 1e-6) * (d_k ** -0.5)
        k_h = k_h * torch.rsqrt((k_h * k_h).sum(dim=-1, keepdim=True) + 1e-6)

        a_log = self.weights[f"{p}.decay.A_log"].float()
        dt_bias = self.weights[f"{p}.decay.dt_bias"].float()
        log_decay = -torch.exp(a_log) * F.softplus(decay.float() + dt_bias)
        if cfg.gdp_decay_lower_bound is not None:
            log_decay = log_decay.clamp_min(cfg.gdp_decay_lower_bound)

        prev_ssm = cache.gdp_ssm.get(b_idx) if cache is not None else None
        if T == 1 or use_sequential:
            o_h, next_ssm = gdp_recurrence_sequential(q_h, k_h, v_h, beta_h, log_decay, prev_ssm)
        else:
            o_h, next_ssm = gdp_recurrence_chunked_wy(q_h, k_h, v_h, beta_h, log_decay, prev_ssm)
        if cache is not None:
            cache.gdp_ssm[b_idx] = next_ssm

        o_flat = o_h.reshape(B, T, n_h * d_v).to(x.dtype)
        o_normed = rms_norm_gated(
            o_flat,
            gate,
            self.weights[f"{p}.o_norm.weight"],
            group_size=d_v,
            eps=cfg.norm_eps,
        )
        return self._linear(
            o_normed,
            f"{p}.wo.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"B{b_idx}.gdp_out",
        )

    # -------------------------------------------------------------------------
    # Exact DSA Sparse-MQA + Lightning Indexer (Trunk & MTP)
    # -------------------------------------------------------------------------
    def _forward_dsa(
        self,
        x: torch.Tensor,
        prefix: str,
        cache_key: int,
        cache: NemoChonkCache | None,
        *,
        topk: int,
        kv_mode: str,
        indexer_fp8: bool,
        index_n_heads: int = 4,
        index_head_dim: int = 128,
        index_norm_eps: float = 1e-6,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
        hess_prefix: str = "",
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, _ = x.shape
        p = f"{prefix}.attention"

        if hess_hook is not None and hess_prefix:
            hess_hook(f"{hess_prefix}.dsa_in", x)

        q = self._linear(x, f"{p}.wq.weight", act_quant_fn=act_quant_fn)
        k = self._linear(x, f"{p}.wk.weight", act_quant_fn=act_quant_fn)
        v = self._linear(x, f"{p}.wv.weight", act_quant_fn=act_quant_fn)

        q = q.view(B, T, cfg.n_heads, cfg.head_dim).transpose(1, 2)  # [B, 16, T, 256]
        k = k.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)  # [B, 1, T, 256]
        v = v.view(B, T, cfg.n_kv_heads, cfg.head_dim).transpose(1, 2)  # [B, 1, T, 256]

        # KV cache quantization (exact official fp8_ds_mla, HeavyMetal q8_0_g64, or trellis_kv_4b)
        k_q = apply_kv_quant(k, kv_mode)
        v_q = apply_kv_quant(v, kv_mode)

        if cache is not None and cache_key in cache.dsa_kv:
            k_prev, v_prev = cache.dsa_kv[cache_key]
            past_len = k_prev.shape[2]
            k_all = torch.cat([k_prev, k_q], dim=2)
            v_all = torch.cat([v_prev, v_q], dim=2)
        else:
            past_len = 0
            k_all = k_q
            v_all = v_q
        if cache is not None:
            cache.dsa_kv[cache_key] = (k_all, v_all)
        S_total = k_all.shape[2]

        # Lightning Indexer (exact MistralLarge5Indexer)
        ip = f"{p}.indexer"
        q_in_idx = layer_norm_exact(
            x,
            self.weights[f"{ip}.q_input_norm.weight"],
            self.weights[f"{ip}.q_input_norm.bias"],
            eps=index_norm_eps,
        )
        q_idx = self._linear(
            q_in_idx,
            f"{ip}.wq_b.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.idx_qin" if hess_prefix else None,
        ).view(B, T, index_n_heads, index_head_dim)
        k_idx_raw = self._linear(x, f"{ip}.wk.weight", act_quant_fn=act_quant_fn)
        k_idx = layer_norm_exact(
            k_idx_raw,
            self.weights[f"{ip}.k_norm.weight"],
            self.weights[f"{ip}.k_norm.bias"],
            eps=index_norm_eps,
        )  # [B, T, 128]
        w_idx = self._linear(x, f"{ip}.weights_proj.weight", act_quant_fn=act_quant_fn).float()  # [B, T, 4]
        weights_scale = (index_head_dim ** -0.5) * (index_n_heads ** -0.5)

        if indexer_fp8:
            # Exact UE8M0 FP8 E4M3 quantization matching indexer.py
            q_amax = q_idx.float().abs().amax(dim=-1, keepdim=True)
            q_sc = _ue8m0_ceil_scale(q_amax, fp8_max=448.0, amax_floor=1e-10)
            q_inv = torch.where(q_sc > 0.0, 1.0 / q_sc, torch.zeros_like(q_sc))
            q_idx_q = (q_idx.float() * q_inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            w_eff = w_idx * q_sc.squeeze(-1) * weights_scale  # [B, T, 4]

            k_amax = k_idx.float().abs().amax(dim=-1, keepdim=True)
            k_sc = _ue8m0_ceil_scale(k_amax, fp8_max=448.0, amax_floor=1e-10)
            k_inv = torch.where(k_sc > 0.0, 1.0 / k_sc, torch.zeros_like(k_sc))
            k_idx_q = (k_idx.float() * k_inv).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
            k_sc_1d = k_sc.squeeze(-1)  # [B, T]
        else:
            q_idx_q = q_idx.float()
            k_idx_q = k_idx.float()
            k_sc_1d = None
            w_eff = w_idx * weights_scale

        if cache is not None and cache_key in cache.idx_k:
            prev_k, prev_ks = cache.idx_k[cache_key]
            k_idx_all = torch.cat([prev_k, k_idx_q], dim=1)
            k_sc_all = (
                torch.cat([prev_ks, k_sc_1d], dim=1)
                if (prev_ks is not None and k_sc_1d is not None)
                else None
            )
        else:
            k_idx_all = k_idx_q
            k_sc_all = k_sc_1d
        if cache is not None:
            cache.idx_k[cache_key] = (k_idx_all, k_sc_all)

        # Build causal mask [T, S_total]
        q_pos = torch.arange(past_len, past_len + T, device=x.device).unsqueeze(1)
        k_pos = torch.arange(S_total, device=x.device).unsqueeze(0)
        causal_mask = k_pos <= q_pos  # [T, S_total]

        # Only need top-k selection when any query has more than `topk` causal keys!
        need_sparse = (past_len + T) > topk
        if need_sparse:
            # Exact indexer logits: sum_h w_eff[b, t, h] * relu(dot(q[b, t, h], k[b, s]) * k_sc[b, s])
            dot = torch.einsum("bthd,bsd->bhts", q_idx_q, k_idx_all)  # [B, 4, T, S]
            if k_sc_all is not None:
                dot = dot * k_sc_all[:, None, None, :]
            idx_scores = (F.relu(dot) * w_eff.permute(0, 2, 1).unsqueeze(-1)).sum(dim=1)  # [B, T, S]
            idx_scores = idx_scores.masked_fill(~causal_mask.unsqueeze(0), float("-inf"))
            k_keep = min(topk, S_total)
            top_indices = torch.topk(idx_scores, k=k_keep, dim=-1).indices  # [B, T, k_keep]
            sparse_mask = torch.zeros((B, T, S_total), dtype=torch.bool, device=x.device)
            sparse_mask.scatter_(-1, top_indices, True)
            attn_mask = sparse_mask & causal_mask.unsqueeze(0)  # [B, T, S]
        else:
            attn_mask = causal_mask.unsqueeze(0).expand(B, -1, -1)

        # MQA attention: Q [B, 16, T, 256], K/V [B, 1, S, 256], scale = 256^-0.5
        scale = cfg.head_dim ** -0.5
        scores = torch.matmul(q.float(), k_all.float().transpose(-1, -2)) * scale  # [B, 16, T, S]
        scores = scores.masked_fill(~attn_mask.unsqueeze(1), float("-inf"))
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(probs, v_all.float()).to(x.dtype)  # [B, 16, T, 256]
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, cfg.n_heads * cfg.head_dim)

        return self._linear(
            attn_out,
            f"{p}.wo.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.dsa_out" if hess_prefix else None,
        )

    # -------------------------------------------------------------------------
    # Exact Shortcut Latent MXFP4 MoE (Chunked On-the-Fly Active-Only Dequant!)
    # -------------------------------------------------------------------------
    def _forward_routed_experts_mxfp4(
        self,
        latent_in: torch.Tensor,  # [N, 768] BF16 on self.device
        topk_ids: torch.Tensor,  # [N, 10] int64 on self.device
        topk_weights: torch.Tensor,  # [N, 10] fp32 on self.device
        exp_key: str,
        block_idx: int,
        *,
        expert_chunk: int = 16,
        act_mxfp8: bool = False,
        sparsity: SparsityAccumulator | None = None,
    ) -> torch.Tensor:
        box = self.experts[exp_key]
        N, D_lat = latent_in.shape
        dev = latent_in.device
        x_in = quantize_mxfp8_dynamic_act(latent_in) if act_mxfp8 else latent_in

        # Fast path for single-token decode (N == 1): exactly 10 unique experts!
        if N == 1:
            e_ids = topk_ids[0]  # [10]
            e_cpu = e_ids.to(box.w1_q.device)
            w1_q = box.w1_q[e_cpu].to(dev, non_blocking=True)
            w1_s = box.w1_s[e_cpu].to(dev, non_blocking=True)
            W1 = dequantize_mxfp4_packed(w1_q, w1_s, self.byte_lut, self.e8m0_lut, self.dtype)  # [10, 4096, 768]
            h = torch.matmul(W1, x_in.squeeze(0))  # [10, 4096]
            h = clamped_relu2_moe(h, self.cfg.squared_relu_tanh_clamp_scale)
            if sparsity is not None:
                sparsity.record("routed", block_idx, h)
            if act_mxfp8:
                h = quantize_mxfp8_dynamic_act(h)
            w2_q = box.w2_q[e_cpu].to(dev, non_blocking=True)
            w2_s = box.w2_s[e_cpu].to(dev, non_blocking=True)
            W2 = dequantize_mxfp4_packed(w2_q, w2_s, self.byte_lut, self.e8m0_lut, self.dtype)  # [10, 768, 4096]
            y = torch.bmm(W2, h.unsqueeze(-1)).squeeze(-1).float()  # [10, 768]
            out = (y * topk_weights[0].unsqueeze(-1)).sum(dim=0, keepdim=True)
            return out.to(self.dtype)

        # Prefill / batched path (N > 1): group assignments by expert, process in bounded chunks!
        K_top = topk_ids.shape[1]
        flat_e = topk_ids.reshape(-1).cpu().numpy()
        flat_tok = np.repeat(np.arange(N, dtype=np.int64), K_top)
        flat_w = topk_weights.reshape(-1).cpu().numpy()

        order = np.argsort(flat_e, kind="stable")
        sorted_e = flat_e[order]
        sorted_tok = flat_tok[order]
        sorted_w = flat_w[order]

        uniq_e, starts, counts = np.unique(sorted_e, return_index=True, return_counts=True)
        out_f32 = torch.zeros((N, D_lat), device=dev, dtype=torch.float32)

        n_uniq = len(uniq_e)
        for c0 in range(0, n_uniq, expert_chunk):
            c1 = min(c0 + expert_chunk, n_uniq)
            chunk_ids = torch.from_numpy(uniq_e[c0:c1].astype(np.int64)).to(box.w1_q.device)
            w1_q = box.w1_q[chunk_ids].to(dev, non_blocking=True)
            w1_s = box.w1_s[chunk_ids].to(dev, non_blocking=True)
            W1_chunk = dequantize_mxfp4_packed(w1_q, w1_s, self.byte_lut, self.e8m0_lut, self.dtype)
            del w1_q, w1_s

            w2_q = box.w2_q[chunk_ids].to(dev, non_blocking=True)
            w2_s = box.w2_s[chunk_ids].to(dev, non_blocking=True)
            W2_chunk = dequantize_mxfp4_packed(w2_q, w2_s, self.byte_lut, self.e8m0_lut, self.dtype)
            del w2_q, w2_s

            for local_i in range(c1 - c0):
                gi = c0 + local_i
                s0 = int(starts[gi])
                s1 = s0 + int(counts[gi])
                tok_idx = torch.from_numpy(sorted_tok[s0:s1]).to(dev)
                wt = torch.from_numpy(sorted_w[s0:s1]).to(dev, dtype=torch.float32).unsqueeze(-1)
                xe = x_in.index_select(0, tok_idx)
                h = F.linear(xe, W1_chunk[local_i])
                h = clamped_relu2_moe(h, self.cfg.squared_relu_tanh_clamp_scale)
                if sparsity is not None:
                    sparsity.record("routed", block_idx, h)
                if act_mxfp8:
                    h = quantize_mxfp8_dynamic_act(h)
                ye = F.linear(h, W2_chunk[local_i]).float() * wt
                out_f32.index_add_(0, tok_idx, ye)

            del W1_chunk, W2_chunk

        return out_f32.to(self.dtype)

    def _forward_shortcut_moe(
        self,
        ffn_in: torch.Tensor,
        shortcut_in: torch.Tensor,
        prefix: str,
        block_idx: int,
        *,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
        hess_prefix: str = "",
        routed_act_mxfp8: bool = False,
        sparsity: SparsityAccumulator | None = None,
    ) -> torch.Tensor:
        cfg = self.cfg
        B, T, D = ffn_in.shape

        # 1. Shared expert (ClampedReLU2FeedForward per mlp.py)
        sh_h = self._linear(
            ffn_in,
            f"{prefix}.shared_experts.w1.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.sh_w1" if hess_prefix else None,
        )
        sh_h = clamped_relu2_mlp(sh_h, cfg.squared_relu_tanh_clamp_scale)
        if sparsity is not None:
            sparsity.record("shared", block_idx, sh_h)
        shared_out = self._linear(
            sh_h,
            f"{prefix}.shared_experts.w2.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.sh_w2" if hess_prefix else None,
        )

        # 2. Router (FP32 compute, NORMALIZED_SIGMOID with score-space bias & routed_scale=3.16)
        router_logits = F.linear(
            shortcut_in.float(), self.weights[f"{prefix}.gate.weight"].float()
        )  # [B, T, 512] FP32
        scores = torch.sigmoid(router_logits)
        bias = self.weights[f"{prefix}.router_biases"].float()
        keys = (
            router_logits + bias
            if cfg.moe_router_bias_space == "logit"
            else scores + bias
        )
        topk_ids = torch.topk(keys, k=cfg.moe_top_k, dim=-1).indices  # [B, T, 10]
        topk_weights = scores.gather(-1, topk_ids)
        topk_weights = (
            topk_weights / topk_weights.sum(dim=-1, keepdim=True) * cfg.moe_routed_scale
        )

        # 3. Latent down_proj -> packed MXFP4 routed experts -> latent RMSNorm -> up_proj
        latent_in = self._linear(
            shortcut_in,
            f"{prefix}.routed_expert_down_proj.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.moe_down" if hess_prefix else None,
        )
        routed_latent = self._forward_routed_experts_mxfp4(
            latent_in.reshape(B * T, cfg.moe_latent_dim),
            topk_ids.reshape(B * T, cfg.moe_top_k),
            topk_weights.reshape(B * T, cfg.moe_top_k),
            prefix,
            block_idx,
            act_mxfp8=routed_act_mxfp8,
            sparsity=sparsity,
        ).reshape(B, T, cfg.moe_latent_dim)
        routed_normed = rms_norm(
            routed_latent,
            self.weights[f"{prefix}.routed_expert_norm.weight"],
            eps=cfg.norm_eps,
        )
        routed_out = self._linear(
            routed_normed,
            f"{prefix}.routed_expert_up_proj.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key=f"{hess_prefix}.moe_up" if hess_prefix else None,
        )
        return routed_out + shared_out

    # -------------------------------------------------------------------------
    # Exact Pixtral Vision Encoder + PatchMerger + VisionLanguageAdapter
    # -------------------------------------------------------------------------
    def encode_images(
        self,
        images: list[torch.Tensor],
        *,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
    ) -> list[torch.Tensor]:
        """Encode normalized CHW float32/bf16 images -> list of [N_merged, 3072] BF16 embeddings."""
        cfg = self.cfg
        dev = self.device
        ps = cfg.vision_patch_size
        n_heads = cfg.vision_num_attention_heads
        head_dim = cfg.vision_hidden_size // n_heads
        max_side = cfg.vision_image_size // ps

        if self._vision_freqs_cis is None:
            self._vision_freqs_cis = precompute_freqs_cis_2d(
                head_dim, max_side, max_side, cfg.vision_rope_theta
            ).to(dev)

        patch_w = self.weights["vision_encoder.patch_conv.weight"]  # [2048, 3, 14, 14]
        outputs: list[torch.Tensor] = []

        for img in images:
            # img: [3, H, W]
            img_t = img.to(device=dev, dtype=self.dtype).unsqueeze(0)
            _, _, H, W = img_t.shape
            gh, gw = H // ps, W // ps

            # Patch conv -> [1, gh*gw, 2048]
            x = F.conv2d(img_t, patch_w, stride=ps)  # [1, 2048, gh, gw]
            x = x.flatten(2).transpose(1, 2).contiguous()  # [1, N, 2048]
            x = rms_norm(x, self.weights["vision_encoder.ln_pre.weight"], eps=1e-5)

            # 2D RoPE positions
            rows = torch.arange(gh, device=dev).unsqueeze(1).expand(gh, gw).reshape(-1)
            cols = torch.arange(gw, device=dev).unsqueeze(0).expand(gh, gw).reshape(-1)
            freqs = self._vision_freqs_cis[rows, cols]  # [N, head_dim//2, 2]

            for l in range(cfg.vision_num_hidden_layers):
                lp = f"vision_encoder.transformer.layers.{l}"
                h_in = rms_norm(x, self.weights[f"{lp}.attention_norm.weight"], eps=1e-5)
                q = self._linear(h_in, f"{lp}.attention.wq.weight", act_quant_fn=act_quant_fn)
                k = self._linear(h_in, f"{lp}.attention.wk.weight", act_quant_fn=act_quant_fn)
                v = self._linear(h_in, f"{lp}.attention.wv.weight", act_quant_fn=act_quant_fn)
                q = q.view(1, gh * gw, n_heads, head_dim)
                k = k.view(1, gh * gw, n_heads, head_dim)
                v = v.view(1, gh * gw, n_heads, head_dim)
                q, k = apply_rotary_emb_vit(q, k, freqs)
                # Bidirectional full attention
                attn_out = F.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=False
                )
                attn_out = attn_out.transpose(1, 2).reshape(1, gh * gw, cfg.vision_hidden_size)
                r = self._linear(attn_out, f"{lp}.attention.wo.weight", act_quant_fn=act_quant_fn)
                h = x + r

                fn_in = rms_norm(h, self.weights[f"{lp}.ffn_norm.weight"], eps=1e-5)
                g_val = self._linear(fn_in, f"{lp}.feed_forward.w1.weight", act_quant_fn=act_quant_fn)
                u_val = self._linear(fn_in, f"{lp}.feed_forward.w3.weight", act_quant_fn=act_quant_fn)
                ff = self._linear(
                    (F.silu(g_val.float()) * u_val.float()).to(self.dtype),
                    f"{lp}.feed_forward.w2.weight",
                    act_quant_fn=act_quant_fn,
                )
                x = h + ff

            feats = x.squeeze(0)  # [gh*gw, 2048]
            if cfg.vision_add_pre_mm_norm:
                feats = rms_norm(
                    feats, self.weights["pre_mm_projector_norm.weight"], eps=cfg.norm_eps
                )

            # 2x2 PatchMerger (exact channel-major F.unfold order matching pixtral.py!)
            m = cfg.vision_spatial_merge_size
            assert gh % m == 0 and gw % m == 0
            img_grid = feats.view(gh, gw, cfg.vision_hidden_size).permute(2, 0, 1).unsqueeze(0)
            sub_grids = F.unfold(img_grid, kernel_size=m, stride=m)  # [1, D*m*m, (gh/m)*(gw/m)]
            merged = sub_grids[0].transpose(0, 1).contiguous()  # [N_merged, 8192]
            merged = self._linear(
                merged, "patch_merger.merging_layer.weight", act_quant_fn=act_quant_fn
            )  # [N_merged, 2048]

            # VisionLanguageAdapter with GELU(approximate='tanh')
            ad_h = self._linear(
                merged, "vision_language_adapter.w_in.weight", act_quant_fn=act_quant_fn
            )
            ad_h = F.gelu(
                ad_h.float(), approximate="tanh" if cfg.vision_projector_gelu_tanh else "none"
            ).to(self.dtype)
            ad_out = self._linear(
                ad_h, "vision_language_adapter.w_out.weight", act_quant_fn=act_quant_fn
            )
            outputs.append(ad_out)
        return outputs

    def build_inputs_embeds(
        self,
        input_ids: torch.Tensor,
        images: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        embeds = F.embedding(input_ids, self.weights["tok_embeddings.weight"])
        if images:
            img_embeds_list = self.encode_images(images)
            all_img_embeds = torch.cat(img_embeds_list, dim=0)  # [N_img_tok, D]
            mask = input_ids == self.cfg.vision_image_token_id
            assert int(mask.sum().item()) == all_img_embeds.shape[0], (
                f"Image token count mismatch: prompt has {int(mask.sum().item())}, "
                f"vision encoder produced {all_img_embeds.shape[0]}"
            )
            embeds = embeds.clone()
            embeds[mask] = all_img_embeds.to(embeds.dtype)
        return embeds

    # -------------------------------------------------------------------------
    # Exact Full Trunk Forward (40 Fused Wide-Residual Blocks)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        images: list[torch.Tensor] | None = None,
        cache: NemoChonkCache | None = None,
        kv_mode: str = "bf16",
        indexer_fp8: bool = True,
        topk_override: int | None = None,
        use_sequential_gdp: bool = False,
        return_hidden_only: bool = False,
        return_hidden_and_logits: bool = False,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        routed_act_mxfp8: bool = False,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
        sparsity: SparsityAccumulator | None = None,
        trace_out: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        if inputs_embeds is None:
            assert input_ids is not None
            x_emb = self.build_inputs_embeds(input_ids, images=images)
        else:
            x_emb = inputs_embeds

        B, T, D = x_emb.shape
        if cache is not None:
            kv_mode = cache.kv_mode
            indexer_fp8 = cache.indexer_fp8

        # Initialize 3 wide-residual streams: embed.repeat(1, 3) -> [B, T, 3, D]
        streams = x_emb.unsqueeze(2).expand(B, T, cfg.num_residual_streams, D).clone()
        if trace_out is not None:
            trace_out["embed"] = x_emb.detach().cpu()

        topk = topk_override if topk_override is not None else cfg.dsa_topk

        for block in cfg.blocks:
            mp = f"layers.{block.mixer_sublayer_idx}"

            # 1. Pre-mixer wide read (+ pre-mixer shortcut read if MoE!)
            mixer_in = rms_norm(
                wide_read(streams, self.weights[f"{mp}.attention_connection.reader.read_logit"]),
                self.weights[f"{mp}.attention_norm.weight"],
                eps=cfg.norm_eps,
            )
            shortcut_in: torch.Tensor | None = None
            if block.is_moe:
                shortcut_in = rms_norm(
                    wide_read(streams, self.weights[f"{mp}.shortcut_moe_reader.read_logit"]),
                    self.weights[f"{mp}.shortcut_moe_pre_norm.weight"],
                    eps=cfg.norm_eps,
                )

            # 2. Mixer (GDP or DSA)
            if block.is_gdp:
                mixer_out = self._forward_gdp(
                    mixer_in,
                    block,
                    cache,
                    use_sequential=use_sequential_gdp,
                    act_quant_fn=act_quant_fn,
                    hess_hook=hess_hook,
                )
            else:
                mixer_out = self._forward_dsa(
                    mixer_in,
                    mp,
                    block.block_idx,
                    cache,
                    topk=topk,
                    kv_mode=kv_mode,
                    indexer_fp8=indexer_fp8,
                    index_n_heads=cfg.dsa_index_n_heads,
                    index_head_dim=cfg.dsa_index_head_dim,
                    index_norm_eps=cfg.dsa_index_norm_eps,
                    act_quant_fn=act_quant_fn,
                    hess_hook=hess_hook,
                    hess_prefix=f"B{block.block_idx}",
                )

            # 3. Write mixer output to wide-residual streams
            streams = wide_write(
                streams,
                mixer_out,
                self.weights[f"{mp}.attention_connection.writer.write_logit"],
                self.weights[f"{mp}.attention_connection.writer.discount.retention_logit"],
                max_forget=cfg.wide_residual_max_forget,
            )

            # 4. Optional FFN (DenseFFN or Shortcut Latent MoE)
            if block.is_dense_ffn:
                assert block.ffn_sublayer_idx is not None
                fp = f"layers.{block.ffn_sublayer_idx}"
                ffn_in = rms_norm(
                    wide_read(streams, self.weights[f"{fp}.ffn_connection.reader.read_logit"]),
                    self.weights[f"{fp}.ffn_norm.weight"],
                    eps=cfg.norm_eps,
                )
                h = self._linear(
                    ffn_in,
                    f"{fp}.ffn.ffn.w1.weight",
                    act_quant_fn=act_quant_fn,
                    hess_hook=hess_hook,
                    hess_key=f"B{block.block_idx}.dense_w1",
                )
                h = clamped_relu2_mlp(h, cfg.squared_relu_tanh_clamp_scale)
                if sparsity is not None:
                    sparsity.record("dense", block.block_idx, h)
                ffn_out = self._linear(
                    h,
                    f"{fp}.ffn.ffn.w2.weight",
                    act_quant_fn=act_quant_fn,
                    hess_hook=hess_hook,
                    hess_key=f"B{block.block_idx}.dense_w2",
                )
                streams = wide_write(
                    streams,
                    ffn_out,
                    self.weights[f"{fp}.ffn_connection.writer.write_logit"],
                    self.weights[f"{fp}.ffn_connection.writer.discount.retention_logit"],
                    max_forget=cfg.wide_residual_max_forget,
                )
            elif block.is_moe:
                assert shortcut_in is not None
                ffn_in = rms_norm(
                    wide_read(streams, self.weights[f"{mp}.ffn_connection.reader.read_logit"]),
                    self.weights[f"{mp}.ffn_norm.weight"],
                    eps=cfg.norm_eps,
                )
                ffn_out = self._forward_shortcut_moe(
                    ffn_in,
                    shortcut_in,
                    mp,
                    block.block_idx,
                    act_quant_fn=act_quant_fn,
                    hess_hook=hess_hook,
                    hess_prefix=f"B{block.block_idx}",
                    routed_act_mxfp8=routed_act_mxfp8,
                    sparsity=sparsity,
                )
                streams = wide_write(
                    streams,
                    ffn_out,
                    self.weights[f"{mp}.ffn_connection.writer.write_logit"],
                    self.weights[f"{mp}.ffn_connection.writer.discount.retention_logit"],
                    max_forget=cfg.wide_residual_max_forget,
                )

            if trace_out is not None and block.block_idx in (0, 2, 3, 4, 19, 39):
                trace_out[f"block_{block.block_idx}_streams"] = streams.detach().cpu()

        if cache is not None:
            cache.seq_len += T

        # 5. Final wide-residual readout + final RMSNorm
        h_final = rms_norm(
            wide_read(streams, self.weights["wide_residual_readout.read_logit"]),
            self.weights["norm.weight"],
            eps=cfg.norm_eps,
        )
        if hess_hook is not None:
            hess_hook("lm_head", h_final)
        if trace_out is not None:
            trace_out["final_hidden"] = h_final.detach().cpu()

        if return_hidden_only:
            return h_final

        logits = self.compute_logits(h_final)
        if return_hidden_and_logits:
            return h_final, logits
        return logits

    @torch.no_grad()
    def compute_logits(
        self, h: torch.Tensor, lm_head_weight: torch.Tensor | None = None
    ) -> torch.Tensor:
        w = self.weights["output.weight"] if lm_head_weight is None else lm_head_weight
        if self.cfg.unemb_logits_in_fp32:
            return F.linear(h.float(), w.float())
        return F.linear(h, w).float()

    # -------------------------------------------------------------------------
    # Exact Sequential MTP (`mtp_layers.0`, autoregressive depth=1..3)
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def forward_mtp(
        self,
        input_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        cache: NemoChonkCache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        kv_mode: str | None = None,
        indexer_fp8: bool | None = None,
        act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
        routed_act_mxfp8: bool = False,
        hess_hook: Callable[[str, torch.Tensor], None] | None = None,
    ) -> torch.Tensor:
        """Exact `MistralLarge5MTPModel.forward` returning post-`mtp_norm` hidden states."""
        cfg = self.cfg
        if inputs_embeds is None:
            e = F.embedding(input_ids, self.weights["tok_embeddings.weight"])
        else:
            e = inputs_embeds

        if cfg.mtp_norm_strategy == "megatron":
            e = rms_norm(e, self.weights["mtp_norm_e.weight"], eps=cfg.norm_eps)
            h = rms_norm(hidden_states, self.weights["mtp_norm_h.weight"], eps=cfg.norm_eps)
        else:
            h = hidden_states

        cat_eh = torch.cat([e, h], dim=-1)
        x = self._linear(
            cat_eh,
            "mtp_linear.weight",
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_key="MTP.mtp_linear",
        )

        # Single-residual decoder block (`mtp_layers.0`)
        mp = "mtp_layers.0"
        residual = x
        normed_attn = rms_norm(x, self.weights[f"{mp}.attention_norm.weight"], eps=cfg.norm_eps)
        shortcut_in = (
            rms_norm(residual, self.weights[f"{mp}.shortcut_moe_pre_norm.weight"], eps=cfg.norm_eps)
            if cfg.mtp_shortcut_moe
            else None
        )

        eff_kv = kv_mode if kv_mode is not None else (cache.mtp_kv_mode if cache is not None else "bf16")
        eff_idx_fp8 = indexer_fp8 if indexer_fp8 is not None else cfg.mtp_dsa_fp8_indexer
        attn_out = self._forward_dsa(
            normed_attn,
            mp,
            -1,
            cache,
            topk=cfg.mtp_dsa_topk,
            kv_mode=eff_kv,
            indexer_fp8=eff_idx_fp8,
            index_n_heads=cfg.mtp_dsa_index_n_heads,
            index_head_dim=cfg.mtp_dsa_index_head_dim,
            index_norm_eps=cfg.mtp_dsa_index_norm_eps,
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_prefix="MTP",
        )

        residual = residual + attn_out
        normed_ffn = rms_norm(residual, self.weights[f"{mp}.ffn_norm.weight"], eps=cfg.norm_eps)
        assert shortcut_in is not None
        ffn_out = self._forward_shortcut_moe(
            normed_ffn,
            shortcut_in,
            mp,
            -1,
            act_quant_fn=act_quant_fn,
            hess_hook=hess_hook,
            hess_prefix="MTP",
            routed_act_mxfp8=routed_act_mxfp8,
        )
        if cache is not None:
            cache.mtp_seq_len += x.shape[1]
        return rms_norm(residual + ffn_out, self.weights["mtp_norm.weight"], eps=cfg.norm_eps)

    @torch.no_grad()
    def propose_mtp_drafts(
        self,
        last_token_id: int,
        last_hidden: torch.Tensor,  # [1, 1, D] post-norm hidden state from target
        cache: NemoChonkCache,
        *,
        depth: int = 3,
        draft_lm_head_weight: torch.Tensor | None = None,
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Autoregressively propose `depth` draft tokens starting from `(last_token_id, last_hidden)`.

        Restores MTP KV cache to post-step-1 state if caller only wants speculative peek, or caller
        can snapshot/restore via `cache.clone_mtp_state()`. Here we snapshot and restore automatically
        so `cache` is NOT polluted by unverified draft steps!
        """
        saved = cache.clone_mtp_state()
        draft_ids: list[int] = []
        draft_logits: list[torch.Tensor] = []
        cur_tok = torch.tensor([[last_token_id]], device=self.device, dtype=torch.long)
        cur_h = last_hidden
        for _ in range(depth):
            cur_h = self.forward_mtp(cur_tok, cur_h, cache=cache)
            logits = self.compute_logits(cur_h[:, -1, :], lm_head_weight=draft_lm_head_weight)
            nxt = int(logits.argmax(dim=-1).item())
            draft_ids.append(nxt)
            draft_logits.append(logits.detach().cpu())
            cur_tok = torch.tensor([[nxt]], device=self.device, dtype=torch.long)
        cache.restore_mtp_state(saved)
        return draft_ids, draft_logits

    # -------------------------------------------------------------------------
    # Greedy Generation with Cache
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def generate_greedy(
        self,
        prompt_ids: list[int],
        max_new_tokens: int = 40,
        *,
        images: list[torch.Tensor] | None = None,
        eos_token_ids: set[int] = frozenset({2}),
        kv_mode: str = "bf16",
        indexer_fp8: bool = True,
        sparsity: SparsityAccumulator | None = None,
        measure_mtp_depth: int = 0,
    ) -> dict[str, Any]:
        cache = NemoChonkCache(kv_mode=kv_mode, indexer_fp8=indexer_fp8)
        inp = torch.tensor([prompt_ids], device=self.device, dtype=torch.long)

        t0 = time.time()
        h_prefill, logits = self.forward(
            inp,
            images=images,
            cache=cache,
            return_hidden_and_logits=True,
            sparsity=sparsity,
        )
        prefill_s = time.time() - t0
        next_tok = int(logits[0, -1].argmax().item())
        generated = [next_tok]
        h_hist = [h_prefill]  # list of [1, T_i, D]

        # Track MTP predictions vs actual target tokens
        mtp_preds: list[list[int]] = []
        if measure_mtp_depth > 0:
            # Prefill MTP cache with prompt[1:] + [next_tok] paired with h_prefill
            if len(prompt_ids) > 1:
                mtp_in_ids = torch.tensor([prompt_ids[1:]], device=self.device, dtype=torch.long)
                _ = self.forward_mtp(mtp_in_ids, h_prefill[:, :-1, :], cache=cache)
            d_ids, _ = self.propose_mtp_drafts(
                next_tok, h_prefill[:, -1:, :], cache, depth=measure_mtp_depth
            )
            mtp_preds.append(d_ids)

        t1 = time.time()
        for step in range(1, max_new_tokens):
            if next_tok in eos_token_ids:
                break
            prev_tok = next_tok
            prev_h = h_hist[-1][:, -1:, :]
            tok_t = torch.tensor([[prev_tok]], device=self.device, dtype=torch.long)
            h_step, step_logits = self.forward(
                tok_t,
                cache=cache,
                return_hidden_and_logits=True,
                sparsity=sparsity,
            )
            next_tok = int(step_logits[0, -1].argmax().item())
            generated.append(next_tok)
            h_hist.append(h_step)

            if measure_mtp_depth > 0:
                # Advance MTP cache by 1 verified token (prev_tok paired with prev_h)
                _ = self.forward_mtp(tok_t, prev_h, cache=cache)
                d_ids, _ = self.propose_mtp_drafts(
                    next_tok, h_step[:, -1:, :], cache, depth=measure_mtp_depth
                )
                mtp_preds.append(d_ids)

        decode_s = time.time() - t1

        mtp_stats: dict[str, Any] = {}
        if measure_mtp_depth > 0 and len(generated) > 1:
            for d in range(1, measure_mtp_depth + 1):
                hits = 0
                total = 0
                for idx in range(len(generated) - d):
                    if idx < len(mtp_preds):
                        total += 1
                        if mtp_preds[idx][d - 1] == generated[idx + d]:
                            hits += 1
                mtp_stats[f"depth_{d}_top1_acc"] = (hits / max(total, 1))
                mtp_stats[f"depth_{d}_hits"] = f"{hits}/{total}"
            # Also compute mean accepted draft length per step (sequential speculative acceptance)
            acc_lens = []
            for idx in range(len(generated) - measure_mtp_depth):
                acc = 0
                for d in range(measure_mtp_depth):
                    if mtp_preds[idx][d] == generated[idx + 1 + d]:
                        acc += 1
                    else:
                        break
                acc_lens.append(acc)
            mtp_stats["mean_accepted_drafts"] = float(np.mean(acc_lens)) if acc_lens else 0.0

        return {
            "generated_ids": generated,
            "prefill_s": prefill_s,
            "decode_s": decode_s,
            "tok_per_s": max(len(generated) - 1, 0) / max(decode_s, 1e-6),
            "mtp_stats": mtp_stats,
        }


# =============================================================================
# 10. Official Tokenizer Subprocess Helper (`mistral_common 2.0.0rc1`)
# =============================================================================
def tokenize_with_mistral_common(
    model_dir: str | Path,
    requests: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Call official `mistral_common[image]>=2.0.0rc1` via `uv run` to get exact Tekken v15 tokens & images."""
    tekken_path = str(Path(model_dir) / "tekken.json")
    script = r'''
import json, sys, base64, io
import numpy as np
from PIL import Image
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.chunk import TextChunk, ImageChunk

tekken_path = sys.argv[1]
reqs = json.loads(sys.stdin.read())
tok = MistralTokenizer.from_file(tekken_path)
out = []
for r in reqs:
    mode = r.get("mode", "chat")
    if mode == "decode":
        out.append({"text": tok.decode(r["ids"])})
    elif mode == "raw_encode":
        ids = tok.instruct_tokenizer.tokenizer.encode(r["text"], bos=r.get("bos", True), eos=False)
        out.append({"tokens": ids})
    else:
        chunks = []
        if r.get("image_rgb_b64"):
            h, w = r["image_hw"]
            arr = np.frombuffer(base64.b64decode(r["image_rgb_b64"]), dtype=np.uint8).reshape(h, w, 3)
            img = Image.fromarray(arr, mode="RGB")
            chunks.append(ImageChunk(image=img))
        elif r.get("image_png_b64"):
            img = Image.open(io.BytesIO(base64.b64decode(r["image_png_b64"]))).convert("RGB")
            chunks.append(ImageChunk(image=img))
        chunks.append(TextChunk(text=r["prompt"]))
        creq = ChatCompletionRequest(
            messages=[UserMessage(content=chunks)],
            reasoning_effort=r.get("reasoning_effort", "low"),
        )
        res = tok.encode_chat_completion(creq)
        imgs_b64 = []
        for im in res.images:
            arr = np.asarray(im, dtype=np.float32)
            imgs_b64.append({
                "shape": list(arr.shape),
                "data_b64": base64.b64encode(arr.tobytes()).decode("ascii"),
            })
        out.append({"tokens": list(res.tokens), "images": imgs_b64})
print(json.dumps(out))
'''
    proc = subprocess.run(
        [
            "uv",
            "run",
            "--with",
            "mistral_common[image]>=2.0.0rc1",
            "--prerelease=allow",
            "python3",
            "-c",
            script,
            tekken_path,
        ],
        input=json.dumps(requests),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def make_synthetic_test_image_rgb(size: int = 224) -> tuple[str, list[int]]:
    """Create a crisp 224x224 synthetic RGB image (pure NumPy, zero PIL dependency):
    top-left red square, top-right blue circle, bottom-center green triangle on light background.
    """
    import base64

    img = np.full((size, size, 3), 245, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    # Red square on top-left
    sq = (xx >= 18) & (xx <= 98) & (yy >= 20) & (yy <= 100)
    img[sq] = [225, 25, 25]
    # Blue circle on top-right
    circ = (xx - 166) ** 2 + (yy - 60) ** 2 <= 40 ** 2
    img[circ] = [25, 65, 225]
    # Green equilateral-ish triangle on bottom-center: apex (112, 120), base y=204, x in [62, 162]
    dy = yy - 120
    half_w = dy * (50.0 / 84.0)
    tri = (yy >= 120) & (yy <= 204) & (np.abs(xx - 112) <= half_w)
    img[tri] = [20, 175, 45]
    return base64.b64encode(img.tobytes()).decode("ascii"), [size, size]


# =============================================================================
# 11. End-to-End Oracle Verification & Golden Fixture Dumper
# =============================================================================
def run_verification(args: argparse.Namespace) -> None:
    import base64

    model = NemoChonkModel.from_pretrained(
        args.model_dir,
        device=args.device,
        expert_device=args.expert_device,
        load_vision=not args.skip_vision,
        load_mtp=True,
    )

    # 1. Tokenize diverse text prompts + 1 vision prompt via official mistral_common 2.0.0rc1
    img_rgb_b64, img_hw = make_synthetic_test_image_rgb(224)
    prompt_specs = [
        {
            "name": "math_low",
            "prompt": "Compute 37 * 43 step by step and give the final integer answer.",
            "reasoning_effort": "low",
        },
        {
            "name": "math_high",
            "prompt": "What is the sum of the first 10 prime numbers? Think carefully.",
            "reasoning_effort": "high",
        },
        {
            "name": "python_code",
            "prompt": "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters.",
            "reasoning_effort": "low",
        },
        {
            "name": "polish",
            "prompt": "Wyjaśnij w trzech krótkich zdaniach po polsku, czym jest kwantyzacja sieci neuronowych.",
            "reasoning_effort": "low",
        },
    ]
    if not args.skip_vision:
        prompt_specs.append(
            {
                "name": "vision_shapes",
                "prompt": "Describe the three colored geometric shapes in this image (their colors, shapes, and positions).",
                "reasoning_effort": "low",
                "image_rgb_b64": img_rgb_b64,
                "image_hw": img_hw,
            }
        )

    encoded = tokenize_with_mistral_common(args.model_dir, prompt_specs)
    sparsity = SparsityAccumulator()
    report: dict[str, Any] = {"prompts": {}, "parity": {}, "vision": {}}

    # 2. Prefill vs Incremental Decode Parity Check (exact token-by-token!)
    parity_ids = encoded[0]["tokens"][:24]
    inp_full = torch.tensor([parity_ids], device=model.device, dtype=torch.long)
    trace_prefill: dict[str, torch.Tensor] = {}
    h_full, logits_full = model.forward(
        inp_full, return_hidden_and_logits=True, trace_out=trace_prefill
    )

    # Incremental: prefill first 16 tokens, then decode 8 tokens one-by-one!
    cache_inc = NemoChonkCache(kv_mode="bf16", indexer_fp8=True)
    _, l_pre = model.forward(
        inp_full[:, :16], cache=cache_inc, return_hidden_and_logits=True
    )
    inc_logits = [l_pre]
    for pos in range(16, len(parity_ids)):
        _, l_step = model.forward(
            inp_full[:, pos : pos + 1], cache=cache_inc, return_hidden_and_logits=True
        )
        inc_logits.append(l_step)
    logits_inc = torch.cat(inc_logits, dim=1)

    max_diff = float((logits_full.float() - logits_inc.float()).abs().max().item())
    mean_diff = float((logits_full.float() - logits_inc.float()).abs().mean().item())
    argmax_match = bool((logits_full.argmax(dim=-1) == logits_inc.argmax(dim=-1)).all().item())
    last_cos = float(
        F.cosine_similarity(logits_full[0, -1].float(), logits_inc[0, -1].float(), dim=-1).item()
    )
    report["parity"] = {
        "seq_len": len(parity_ids),
        "prefill_split": 16,
        "max_logit_diff": max_diff,
        "mean_logit_diff": mean_diff,
        "argmax_all_match": argmax_match,
        "last_tok_cosine": last_cos,
    }
    print(
        f"\n[PARITY] prefill vs incremental decode (16 + 8x1): "
        f"max_diff={max_diff:.5f}, mean_diff={mean_diff:.6f}, "
        f"argmax_match={argmax_match}, last_cos={last_cos:.8f}",
        flush=True,
    )

    # Also verify forced small topk=8 indexer path runs cleanly without NaN
    logits_sp8 = model.forward(inp_full, topk_override=8)
    assert torch.isfinite(logits_sp8).all(), "Non-finite logits with forced sparse topk=8!"
    print("[PARITY] forced sparse topk=8 indexer check: PASSED (finite)", flush=True)

    # 3. Greedy generation + MTP acceptance + exact clamped_relu2 sparsity
    decode_reqs = []
    gen_results = []
    for spec, enc in zip(prompt_specs, encoded):
        imgs = None
        if enc["images"]:
            imgs = [
                torch.from_numpy(
                    np.frombuffer(base64.b64decode(im["data_b64"]), dtype=np.float32)
                    .reshape(im["shape"])
                    .copy()
                )
                for im in enc["images"]
            ]
        is_vis = imgs is not None
        res = model.generate_greedy(
            enc["tokens"],
            max_new_tokens=args.max_new_tokens,
            images=imgs,
            sparsity=sparsity if not is_vis else None,
            measure_mtp_depth=3 if spec["name"] in ("math_low", "python_code", "polish") else 0,
        )
        gen_results.append((spec, enc, res))
        decode_reqs.append({"mode": "decode", "ids": res["generated_ids"]})

    decoded_texts = tokenize_with_mistral_common(args.model_dir, decode_reqs)
    for (spec, enc, res), dec in zip(gen_results, decoded_texts):
        entry = {
            "prompt_len": len(enc["tokens"]),
            "gen_len": len(res["generated_ids"]),
            "prefill_s": round(res["prefill_s"], 3),
            "decode_s": round(res["decode_s"], 3),
            "tok_per_s": round(res["tok_per_s"], 2),
            "mtp_stats": res["mtp_stats"],
            "output_text": dec["text"],
        }
        report["prompts"][spec["name"]] = entry
        print(f"\n=== [{spec['name']}] (prompt={len(enc['tokens'])}t, gen={len(res['generated_ids'])}t, "
              f"prefill={res['prefill_s']:.2f}s, decode={res['tok_per_s']:.2f} tok/s) ===")
        if res["mtp_stats"]:
            print(f"MTP stats: {res['mtp_stats']}")
        print(dec["text"], flush=True)

    sp_summary = sparsity.summary()
    report["sparsity"] = sp_summary
    print("\n=== EXACT clamped_relu2(16.0) ACTIVATION SPARSITY (% EXACT ZEROS) ===")
    print(f"  4x  DenseFFN (hidden=12288):       {sp_summary['dense_ffn_zero_pct']:.2f}%  {sp_summary['dense_ffn_per_block']}")
    print(f"  28x shared_experts (hidden=4096):  {sp_summary['shared_experts_zero_pct']:.2f}%")
    print(f"  28x routed_experts (top-10, 4096): {sp_summary['routed_experts_zero_pct']:.2f}%", flush=True)

    # 4. Optional golden parity fixture dump for Metal Engine 8 verification
    if args.dump_fixture:
        fixture_path = Path(args.dump_fixture)
        fixture_path.parent.mkdir(parents=True, exist_ok=True)

        # Capture MTP golden logits on parity_ids
        mtp_cache = NemoChonkCache(kv_mode="bf16", indexer_fp8=True)
        mtp_h = model.forward_mtp(inp_full[:, 1:], h_full[:, :-1, :], cache=mtp_cache)
        mtp_logits = model.compute_logits(mtp_h)
        mtp_top32_v, mtp_top32_i = torch.topk(mtp_logits[0, -1].float(), 32)

        prefill_top32_v, prefill_top32_i = torch.topk(logits_full[0].float(), 32, dim=-1)
        inc_top32_v, inc_top32_i = torch.topk(logits_inc[0].float(), 32, dim=-1)

        fixture: dict[str, Any] = {
            "model": "NemoChonk-Nano-95B-A7B-Preview",
            "parity_prompt_ids": parity_ids,
            "prefill_split": 16,
            "prefill_top32_vals": prefill_top32_v.cpu(),
            "prefill_top32_ids": prefill_top32_i.cpu(),
            "inc_top32_vals": inc_top32_v.cpu(),
            "inc_top32_ids": inc_top32_i.cpu(),
            "prefill_final_hidden": h_full[0].cpu(),
            "layer_checkpoints": {k: v[0] for k, v in trace_prefill.items()},
            "mtp_last_hidden": mtp_h[0, -1].cpu(),
            "mtp_last_top32_vals": mtp_top32_v.cpu(),
            "mtp_last_top32_ids": mtp_top32_i.cpu(),
            "parity_metrics": report["parity"],
            "sparsity": sp_summary,
        }
        if not args.skip_vision:
            vis_enc = encoded[-1]
            vis_img = torch.from_numpy(
                np.frombuffer(base64.b64decode(vis_enc["images"][0]["data_b64"]), dtype=np.float32)
                .reshape(vis_enc["images"][0]["shape"])
                .copy()
            )
            vis_emb = model.encode_images([vis_img])[0].cpu()
            fixture["vision_input_image"] = vis_img
            fixture["vision_output_embeds"] = vis_emb
            fixture["vision_prompt_ids"] = vis_enc["tokens"]

        torch.save(fixture, fixture_path)
        print(f"\n[FIXTURE] Saved golden parity fixture to {fixture_path} "
              f"({fixture_path.stat().st_size / (1024**2):.2f} MiB)", flush=True)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"[REPORT] Saved JSON summary to {args.json_out}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mistral 5 Nano PyTorch Reference Oracle")
    parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--dump-fixture", type=str, default="")
    parser.add_argument("--json-out", type=str, default="")
    args = parser.parse_args()
    run_verification(args)


if __name__ == "__main__":
    main()
