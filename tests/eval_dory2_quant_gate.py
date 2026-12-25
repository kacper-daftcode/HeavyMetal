#!/usr/bin/env python3
"""Wave 2A Empirical FP8-Alike Quantization Quality Gate & Ablation Suite for Dory 2.0 4B.

Evaluates HeavyMetal quantization candidates (bit-exact with include/hm/quant_spec.hpp)
against the exact PyTorch BF16 Teacher (bs=1) on fitq's 6-domain assistant-masked
evaluation corpus across loop budgets K = 1, 2, 3, 4 on Apple M5 Max MPS.

Also runs targeted ablations at K = 2, 4:
  1. Cand C_safe (6b MLP+GDP, 8b GQA) & Cand D4 (4b8b MLP) loop compounding check
  2. Symmetric Q8_0 G64 KV cache impact (matching engine6_bailing_mla_w5.metal)
  3. last_loop vs per_loop KV cache under exact sequential token-by-token decode
  4. Dynamic INT8 prefill activation quantization: per-group-64 vs per-row (Codex P1.4)
  5. Empirical ReLU^2 activation density per layer + M=4 union density (Codex P2.3)
  6. Self-speculative loop_draft acceptance rate alpha (Full-K1 vs HMQ v2 4b-Lite-K1
     with 8b head and 4b-lite head, plus 4b-Native-K1) against Cand B target at K=2,3,4.
"""
from __future__ import annotations

import argparse
import gc
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerFast

# Ensure sibling import of dory2_pytorch_ref works regardless of cwd
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from dory2_pytorch_ref import (
    DEFAULT_MODEL_DIR,
    Dory2Cache,
    Dory2Config,
    Dory2ForCausalLM,
)
from fitq.eval import _compute_logit_tensors, _load_eval_tokens
from fitq.text import ingest as text_ingest


# ======================================================================
# Exact Quantization Primitives (matching include/hm/quant_spec.hpp)
# ======================================================================
@torch.no_grad()
def quantize_affine_g64(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Bit-exact HeavyMetal AFFINE{8,6,4}_G64 (include/hm/quant_spec.hpp)."""
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % group_size == 0, f"K={K} not divisible by {group_size}"
    qmax = float((1 << bits) - 1)
    wf = w.float().reshape(*lead, K // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    bias = w_min.to(orig_dtype).float()
    scale = ((w_max - w_min).clamp_min(0.0) / qmax).to(orig_dtype).float()
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.where(
        scale > 0.0,
        torch.round((wf - bias) / safe_scale).clamp(0.0, qmax),
        torch.zeros_like(wf),
    )
    return (q * scale + bias).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_affine_prog_lite_g64(w: torch.Tensor, full_bits: int, group_size: int = 64) -> torch.Tensor:
    """Bit-exact HeavyMetal HMQ v2 Progressive MSB-first 4-bit Lite dequantization.

    Matches `dequantize_affine6_prog_lite` (full_bits=6: hi4 = q >> 2, s_eff = 4*s, b_eff = b + 1.5*s)
    and `dequantize_affine8_prog_lite` (full_bits=8: hi4 = q >> 4, s_eff = 16*s, b_eff = b + 7.5*s)
    in include/hm/quant_spec.hpp.
    """
    assert full_bits in (6, 8)
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % group_size == 0
    qmax = float((1 << full_bits) - 1)
    wf = w.float().reshape(*lead, K // group_size, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    bias = w_min.to(orig_dtype).float()
    scale = ((w_max - w_min).clamp_min(0.0) / qmax).to(orig_dtype).float()
    safe_scale = torch.where(scale > 0.0, scale, torch.ones_like(scale))
    q = torch.where(
        scale > 0.0,
        torch.round((wf - bias) / safe_scale).clamp(0.0, qmax),
        torch.zeros_like(wf),
    )
    if full_bits == 6:
        hi4 = torch.floor(q / 4.0)
        s_eff = 4.0 * scale
        b_eff = bias + 1.5 * scale
    else:
        hi4 = torch.floor(q / 16.0)
        s_eff = 16.0 * scale
        b_eff = bias + 7.5 * scale
    return (hi4 * s_eff + b_eff).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_fp8_e4m3_block(w: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """OCP FP8 E4M3FN 1x128 blockwise weight quantization (DeepSeek/vLLM reference)."""
    orig_dtype = w.dtype
    *lead, K = w.shape
    assert K % block_size == 0, f"K={K} not divisible by {block_size}"
    wf = w.float().reshape(*lead, K // block_size, block_size)
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp_min(1e-12)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_fp8_e4m3_per_channel(w: torch.Tensor) -> torch.Tensor:
    """OCP FP8 E4M3FN per-output-channel weight quantization."""
    orig_dtype = w.dtype
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp_min(1e-12)
    q = (wf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).to(orig_dtype)


@torch.no_grad()
def quantize_act_fp8_b128(x: torch.Tensor) -> torch.Tensor:
    """Dynamic 1x128 blockwise FP8 E4M3FN activation quantization."""
    orig_dtype = x.dtype
    *lead, K = x.shape
    assert K % 128 == 0
    xf = x.float().reshape(*lead, K // 128, 128)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = (amax / 448.0).clamp_min(1e-12)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (q.float() * scale).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_act_i8_g64(x: torch.Tensor) -> torch.Tensor:
    """Exact HeavyMetal per-group-64 symmetric signed INT8 prefill activation quant (engine1_moe.metal)."""
    orig_dtype = x.dtype
    *lead, K = x.shape
    assert K % 64 == 0
    xf = x.float().reshape(*lead, K // 64, 64)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sa = amax * (1.0 / 127.0)
    inv_sa = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(xf * inv_sa).clamp(-127.0, 127.0)
    return (q * sa).reshape(*lead, K).to(orig_dtype)


@torch.no_grad()
def quantize_act_i8_per_row(x: torch.Tensor) -> torch.Tensor:
    """Naive per-row (per-token) symmetric signed INT8 activation quantization."""
    orig_dtype = x.dtype
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sa = amax * (1.0 / 127.0)
    inv_sa = torch.where(amax > 0.0, 127.0 / amax, torch.zeros_like(amax))
    q = torch.round(xf * inv_sa).clamp(-127.0, 127.0)
    return (q * sa).to(orig_dtype)


# ======================================================================
# Tensor Role Classification & Policy Application
# ======================================================================
def classify_tensor(name: str, cfg: Dory2Config) -> str:
    """Classify each checkpoint tensor into exact functional role for quant policies."""
    if name == "lm_head.weight":
        return "lm_head"
    if name == "model.embed_tokens.weight":
        return "protected"
    if not name.startswith("model.layers."):
        # state_update, loop_seam, loop_conditioner, norm_f -> always BF16 (FiLM folded into LUT)
        return "protected"

    parts = name.split(".")
    l_idx = int(parts[2])
    ltype = cfg.layer_types[l_idx]
    rest = ".".join(parts[3:])

    if rest in ("loop_conditioning.down_proj.weight", "loop_conditioning.up_proj.weight"):
        return "adapters"
    if rest.startswith("loop_conditioning."):
        # FiLM heads (gamma/beta/gate/adapter_gate) -> folded losslessly into BF16 loop_cond_lut
        return "protected"
    if rest == "norm.weight":
        return "protected"

    if ltype == "mlp":
        if rest in ("mixer.up_proj.weight", "mixer.down_proj.weight"):
            return "mlp"
        return "protected"
    if ltype == "full_attention":
        if rest in (
            "mixer.q_proj.weight",
            "mixer.k_proj.weight",
            "mixer.v_proj.weight",
            "mixer.o_proj.weight",
        ):
            return "gqa"
        return "protected"
    if ltype == "linear_attention":
        if rest == "mixer.v_proj.weight":
            return "gdp_v"
        if rest in (
            "mixer.q_proj.weight",
            "mixer.k_proj.weight",
            "mixer.z_proj.weight",
            "mixer.out_proj.weight",
        ):
            return "gdp_kqz_out"
        # a_proj, b_proj, conv1d, A_log, dt_bias, mixer.norm -> protected BF16
        return "protected"
    return "protected"


POLICIES: dict[str, dict[str, str]] = {
    "BF16": {},
    "FP8_W8A16_b128": {
        "mlp": "fp8_b128",
        "gdp_v": "fp8_b128",
        "gdp_kqz_out": "fp8_b128",
        "gqa": "fp8_b128",
        "adapters": "fp8_b128",
        "lm_head": "fp8_b128",
    },
    "FP8_W8A16_pc": {
        "mlp": "fp8_pc",
        "gdp_v": "fp8_pc",
        "gdp_kqz_out": "fp8_pc",
        "gqa": "fp8_pc",
        "adapters": "fp8_pc",
        "lm_head": "fp8_pc",
    },
    "FP8_W8A8_b128": {
        "mlp": "fp8_b128",
        "gdp_v": "fp8_b128",
        "gdp_kqz_out": "fp8_b128",
        "gqa": "fp8_b128",
        "adapters": "fp8_b128",
        "lm_head": "fp8_b128",
    },
    "Cand_A_8b": {
        "mlp": "a8",
        "gdp_v": "a8",
        "gdp_kqz_out": "a8",
        "gqa": "a8",
        "adapters": "a8",
        "lm_head": "a8",
    },
    "Cand_B_6b8b": {
        "mlp": "a6",
        "gdp_v": "a8",
        "gdp_kqz_out": "a8",
        "gqa": "a8",
        "adapters": "a8",
        "lm_head": "a8",
    },
    "Cand_Bp_6b8b_v6": {
        "mlp": "a6",
        "gdp_v": "a6",
        "gdp_kqz_out": "a8",
        "gqa": "a8",
        "adapters": "a8",
        "lm_head": "a8",
    },
    "Cand_C_6b_all": {
        "mlp": "a6",
        "gdp_v": "a6",
        "gdp_kqz_out": "a6",
        "gqa": "a6",
        "adapters": "a8",
        "lm_head": "a8",
    },
    "Cand_C_safe_gqa8": {
        "mlp": "a6",
        "gdp_v": "a6",
        "gdp_kqz_out": "a6",
        "gqa": "a8",
        "adapters": "a8",
        "lm_head": "a8",
    },
    "Cand_D4_4b8b": {
        "mlp": "a4",
        "gdp_v": "a8",
        "gdp_kqz_out": "a8",
        "gqa": "a8",
        "adapters": "a8",
        "lm_head": "a8",
    },
    # Progressive HMQ v2 4-bit Lite drafters derived from Cand B (6b8b)
    "Lite4_CandB_8bHead": {
        "mlp": "a6_prog_lite",
        "gdp_v": "a8_prog_lite",
        "gdp_kqz_out": "a8_prog_lite",
        "gqa": "a8_prog_lite",
        "adapters": "a8_prog_lite",
        "lm_head": "a8",
    },
    "Lite4_CandB_4bHead": {
        "mlp": "a6_prog_lite",
        "gdp_v": "a8_prog_lite",
        "gdp_kqz_out": "a8_prog_lite",
        "gqa": "a8_prog_lite",
        "adapters": "a8_prog_lite",
        "lm_head": "a8_prog_lite",
    },
    "Native4_All_4bHead": {
        "mlp": "a4",
        "gdp_v": "a4",
        "gdp_kqz_out": "a4",
        "gqa": "a4",
        "adapters": "a4",
        "lm_head": "a4",
    },
}


@torch.no_grad()
def apply_quant_scheme(w_gpu: torch.Tensor, scheme: str) -> torch.Tensor:
    if scheme == "bf16":
        return w_gpu
    if scheme == "a8":
        return quantize_affine_g64(w_gpu, bits=8)
    if scheme == "a6":
        return quantize_affine_g64(w_gpu, bits=6)
    if scheme == "a4":
        return quantize_affine_g64(w_gpu, bits=4)
    if scheme == "a6_prog_lite":
        return quantize_affine_prog_lite_g64(w_gpu, full_bits=6)
    if scheme == "a8_prog_lite":
        return quantize_affine_prog_lite_g64(w_gpu, full_bits=8)
    if scheme == "fp8_b128":
        return quantize_fp8_e4m3_block(w_gpu, block_size=128)
    if scheme == "fp8_pc":
        return quantize_fp8_e4m3_per_channel(w_gpu)
    raise ValueError(f"Unknown scheme: {scheme}")


@torch.no_grad()
def load_policy_weights(
    model: Dory2ForCausalLM,
    cpu_master: dict[str, torch.Tensor],
    role_map: dict[str, str],
    policy: dict[str, str],
) -> None:
    """Swap quantized weights into `model.weights` directly on MPS without disk I/O.

    Protected tensors (embed_tokens, state_update, ab_proj, norms, conv1d, FiLM LUT)
    stay untouched in exact BF16.
    """
    dev = model.device
    for name, role in role_map.items():
        if role == "protected":
            continue
        scheme = policy.get(role, "bf16")
        w_dev = cpu_master[name].to(dev, non_blocking=True)
        model.weights[name] = apply_quant_scheme(w_dev, scheme)
    if dev.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def make_act_quant_fn(
    mode: str | None,
    role_map: dict[str, str],
    include_lm_head: bool = False,
) -> Callable[[torch.Tensor, str], torch.Tensor] | None:
    if mode is None:
        return None
    fn = {
        "fp8_b128": quantize_act_fp8_b128,
        "i8_g64": quantize_act_i8_g64,
        "i8_row": quantize_act_i8_per_row,
    }[mode]
    quant_roles = {"mlp", "gdp_v", "gdp_kqz_out", "gqa", "adapters"}
    if include_lm_head:
        quant_roles.add("lm_head")

    def _hook(x: torch.Tensor, weight_key: str) -> torch.Tensor:
        if role_map.get(weight_key, "protected") in quant_roles:
            return fn(x)
        return x

    return _hook


# ======================================================================
# Metric Evaluation Helpers (exact match with fitq._compute_logit_tensors)
# ======================================================================
@torch.no_grad()
def eval_candidate_against_teacher(
    model: Dory2ForCausalLM,
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    row_cats: list[str],
    teacher_h_by_k: dict[int, list[torch.Tensor]],
    teacher_lm_head_gpu: torch.Tensor,
    ks: tuple[int, ...],
    *,
    batch_size: int = 1,
    kv_quant: str | None = None,
    act_quant_fn: Callable[[torch.Tensor, str], torch.Tensor] | None = None,
    save_h_out: dict[int, list[torch.Tensor]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Run forward across requested K values and compute full KL/Top-1/Top-5/HC/Cos/PPL metrics."""
    R, S = int(ids.shape[0]), int(ids.shape[1])
    pred_len = S - 1
    dev = model.device
    results: dict[int, dict[str, Any]] = {}

    # Precompute active indices per row
    active_by_row: list[torch.Tensor] = [
        torch.nonzero(score_mask[r].reshape(-1), as_tuple=False).squeeze(-1) for r in range(R)
    ]

    for K in ks:
        t0 = time.time()
        kl_list: list[np.ndarray] = []
        t1_list: list[np.ndarray] = []
        t5_list: list[np.ndarray] = []
        hcm80_list: list[np.ndarray] = []
        hcf80_list: list[np.ndarray] = []
        hcm90_list: list[np.ndarray] = []
        hcf90_list: list[np.ndarray] = []
        no_list: list[np.ndarray] = []
        nq_list: list[np.ndarray] = []
        cos_list: list[np.ndarray] = []
        dom_kl: dict[str, list[np.ndarray]] = {}
        dom_t1: dict[str, list[np.ndarray]] = {}

        if save_h_out is not None:
            save_h_out[K] = [torch.empty(0) for _ in range(R)]

        q_head = model.weights["lm_head.weight"]

        for r0 in range(0, R, batch_size):
            r1 = min(R, r0 + batch_size)
            batch_ids = ids[r0:r1].to(dev)
            h_batch = model.forward(
                batch_ids,
                num_loops=K,
                kv_quant=kv_quant,
                act_quant_fn=act_quant_fn,
                return_hidden_only=True,
            )  # [B, S, D]

            for bi, r in enumerate(range(r0, r1)):
                act = active_by_row[r]
                if act.numel() == 0:
                    continue
                act_dev = act.to(dev)
                h_q = h_batch[bi, :pred_len, :].index_select(0, act_dev)  # [N_act, D]
                if save_h_out is not None:
                    save_h_out[K][r] = h_q.detach().cpu()

                h_t = teacher_h_by_k[K][r].to(dev)
                tgt = ids[r, 1:].to(dev).index_select(0, act_dev)

                ol = F.linear(h_t, teacher_lm_head_gpu).float()
                ql = F.linear(h_q, q_head).float()

                kl_t, t1_t, t5_t, hcm80_t, hcf80_t, no_t, nq_t, ok = _compute_logit_tensors(
                    ol, ql, tgt, hc_threshold=0.80
                )
                assert bool(ok.item()), f"Non-finite or negative KL at K={K}, row={r}"

                # Also compute hc@0.90 and logit cosine similarity
                p_max = F.softmax(ol, dim=-1).max(dim=-1).values
                hcm90_t = p_max >= 0.90
                hcf90_t = hcm90_t & (~t1_t)
                cos_t = F.cosine_similarity(ol, ql, dim=-1)

                kl_np = kl_t.cpu().numpy().astype(np.float64)
                t1_np = t1_t.cpu().numpy().astype(np.bool_)
                kl_list.append(kl_np)
                t1_list.append(t1_np)
                t5_list.append(t5_t.cpu().numpy().astype(np.bool_))
                hcm80_list.append(hcm80_t.cpu().numpy().astype(np.bool_))
                hcf80_list.append(hcf80_t.cpu().numpy().astype(np.bool_))
                hcm90_list.append(hcm90_t.cpu().numpy().astype(np.bool_))
                hcf90_list.append(hcf90_t.cpu().numpy().astype(np.bool_))
                no_list.append(no_t.cpu().numpy().astype(np.float64))
                nq_list.append(nq_t.cpu().numpy().astype(np.float64))
                cos_list.append(cos_t.cpu().numpy().astype(np.float64))

                cat = row_cats[r]
                dom_kl.setdefault(cat, []).append(kl_np)
                dom_t1.setdefault(cat, []).append(t1_np)

                del ol, ql, h_t, h_q

            del h_batch

        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        kl_all = np.concatenate(kl_list)
        t1_all = np.concatenate(t1_list)
        t5_all = np.concatenate(t5_list)
        hcm80_all = np.concatenate(hcm80_list)
        hcf80_all = np.concatenate(hcf80_list)
        hcm90_all = np.concatenate(hcm90_list)
        hcf90_all = np.concatenate(hcf90_list)
        no_all = np.concatenate(no_list)
        nq_all = np.concatenate(nq_list)
        cos_all = np.concatenate(cos_list)

        orig_ppl = float(math.exp(float(no_all.mean())))
        quant_ppl = float(math.exp(float(nq_all.mean())))
        rel_dppl = (quant_ppl - orig_ppl) / orig_ppl * 100.0

        per_dom = {
            c: {
                "kl": float(np.concatenate(dom_kl[c]).mean()),
                "top1": float(np.concatenate(dom_t1[c]).mean()),
                "n": int(sum(len(a) for a in dom_kl[c])),
            }
            for c in sorted(dom_kl.keys())
        }

        results[K] = {
            "n_tokens": int(kl_all.size),
            "kl_mean": float(kl_all.mean()),
            "kl_p95": float(np.percentile(kl_all, 95)),
            "top1": float(t1_all.mean()),
            "top5": float(t5_all.mean()),
            "hc80_total": int(hcm80_all.sum()),
            "hc80_flips": int(hcf80_all.sum()),
            "hc80_rate": float(hcf80_all.sum() / max(1, hcm80_all.sum())),
            "hc90_total": int(hcm90_all.sum()),
            "hc90_flips": int(hcf90_all.sum()),
            "hc90_rate": float(hcf90_all.sum() / max(1, hcm90_all.sum())),
            "cos_sim": float(cos_all.mean()),
            "orig_ppl": orig_ppl,
            "quant_ppl": quant_ppl,
            "rel_delta_ppl_pct": rel_dppl,
            "per_domain": per_dom,
            "elapsed_s": time.time() - t0,
        }
    return results


def _apply_top_p(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_p, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cdf = sorted_p.cumsum(dim=-1)
    keep = (cdf - sorted_p) < top_p
    keep[..., 0] = True
    f_sorted = torch.where(keep, sorted_p, torch.zeros_like(sorted_p))
    f_sorted = f_sorted / f_sorted.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, f_sorted)
    return out


@torch.no_grad()
def measure_speculative_acceptance(
    draft_h_rows: list[torch.Tensor],
    draft_head_gpu: torch.Tensor,
    target_h_by_k: dict[int, list[torch.Tensor]],
    target_head_gpu: torch.Tensor,
    row_cats: list[str],
    target_ks: tuple[int, ...] = (2, 3, 4),
    device: torch.device = torch.device("mps"),
) -> dict[int, dict[str, Any]]:
    """Measure exact greedy & stochastic rejection-sampling acceptance rate alpha."""
    out: dict[int, dict[str, Any]] = {}
    R = len(draft_h_rows)
    for K in target_ks:
        g_hits, s10_list, s06_list, stp_list, kl_list = [], [], [], [], []
        dom_g: dict[str, list[np.ndarray]] = {}
        dom_s10: dict[str, list[np.ndarray]] = {}
        dom_stp: dict[str, list[np.ndarray]] = {}
        for r in range(R):
            hd = draft_h_rows[r]
            if hd.numel() == 0:
                continue
            ht = target_h_by_k[K][r]
            ld = F.linear(hd.to(device), draft_head_gpu).float()
            lt = F.linear(ht.to(device), target_head_gpu).float()

            # Greedy Top-1 agreement
            gh = (ld.argmax(dim=-1) == lt.argmax(dim=-1)).cpu().numpy().astype(np.bool_)

            # Exact stochastic acceptance alpha(T=1.0) = sum_v min(p_tgt, p_draft)
            log_pd = F.log_softmax(ld, dim=-1)
            log_pt = F.log_softmax(lt, dim=-1)
            pd = log_pd.exp()
            pt = log_pt.exp()
            alpha_10 = torch.minimum(pt, pd).sum(dim=-1).cpu().numpy().astype(np.float64)
            kl_dt = (pt * (log_pt - log_pd)).sum(dim=-1).clamp_min(0.0).cpu().numpy().astype(np.float64)

            # Stochastic acceptance at T=0.6
            pd06 = F.softmax(ld / 0.6, dim=-1)
            pt06 = F.softmax(lt / 0.6, dim=-1)
            alpha_06 = torch.minimum(pt06, pd06).sum(dim=-1).cpu().numpy().astype(np.float64)

            # Stochastic acceptance at Dory 2.0 default sampling (T=1.0, top_p=0.95)
            pdp = _apply_top_p(pd, 0.95)
            ptp = _apply_top_p(pt, 0.95)
            alpha_tp = torch.minimum(ptp, pdp).sum(dim=-1).cpu().numpy().astype(np.float64)

            g_hits.append(gh)
            s10_list.append(alpha_10)
            s06_list.append(alpha_06)
            stp_list.append(alpha_tp)
            kl_list.append(kl_dt)

            cat = row_cats[r]
            dom_g.setdefault(cat, []).append(gh)
            dom_s10.setdefault(cat, []).append(alpha_10)
            dom_stp.setdefault(cat, []).append(alpha_tp)

            del ld, lt, pd, pt, pd06, pt06, pdp, ptp

        if device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

        out[K] = {
            "alpha_greedy": float(np.concatenate(g_hits).mean()),
            "alpha_stoch_t10": float(np.concatenate(s10_list).mean()),
            "alpha_stoch_t10_topp95": float(np.concatenate(stp_list).mean()),
            "alpha_stoch_t06": float(np.concatenate(s06_list).mean()),
            "kl_tgt_draft": float(np.concatenate(kl_list).mean()),
            "per_domain": {
                c: {
                    "greedy": float(np.concatenate(dom_g[c]).mean()),
                    "stoch_t10": float(np.concatenate(dom_s10[c]).mean()),
                    "stoch_topp95": float(np.concatenate(dom_stp[c]).mean()),
                }
                for c in sorted(dom_g.keys())
            },
        }
    return out


# ======================================================================
# Ablation: last_loop vs per_loop Sequential Decode (B=6 across 6 domains)
# ======================================================================
@torch.no_grad()
def eval_last_loop_sequential(
    model: Dory2ForCausalLM,
    ids: torch.Tensor,
    score_mask: torch.Tensor,
    row_cats: list[str],
    ks: tuple[int, ...] = (2, 4),
    prefill_len: int = 256,
    decode_steps: int = 255,
) -> dict[int, dict[str, Any]]:
    """Run exact deployed `last_loop` vs `per_loop` evaluation across all 6 domains:
      1. Batched prefill of prefix [0 : prefill_len] (leaves loop K-1 KV in shared cache for last_loop)
      2. Exact token-by-token sequential decode of [prefill_len : prefill_len + decode_steps]
    Scores all assistant-masked positions inside the sequential decode window.
    """
    S = int(ids.shape[1])
    P = min(prefill_len, S - 2)
    T_end = min(P + decode_steps, S - 1)  # last input token index (predicting T_end + 1 <= S-1)

    # Pick 1 row per domain with maximum scored tokens inside [P : T_end]
    by_cat: dict[str, list[int]] = {}
    for i, c in enumerate(row_cats):
        by_cat.setdefault(c, []).append(i)
    chosen_rows: list[int] = []
    chosen_cats: list[str] = []
    for c in sorted(by_cat.keys()):
        best_r = max(
            by_cat[c],
            key=lambda r: int(score_mask[r, P:T_end].sum().item()),
        )
        chosen_rows.append(best_r)
        chosen_cats.append(c)

    B = len(chosen_rows)
    sub_ids = ids[chosen_rows, : T_end + 1].to(model.device)
    sub_mask = score_mask[chosen_rows, P:T_end]  # [B, T_end - P]
    head = model.weights["lm_head.weight"]
    out: dict[int, dict[str, Any]] = {}

    for K in ks:
        t0 = time.time()
        c_pl = Dory2Cache(model.cfg, B, T_end + 8, K, "per_loop", model.device, model.dtype)
        c_ll = Dory2Cache(model.cfg, B, T_end + 8, K, "last_loop", model.device, model.dtype)

        # 1. Prefill [0 : P]
        _ = model.forward(sub_ids[:, :P], num_loops=K, cache=c_pl, return_hidden_only=True)
        _ = model.forward(sub_ids[:, :P], num_loops=K, cache=c_ll, return_hidden_only=True)

        # 2. Sequential token-by-token decode [P : T_end]
        h_pl_steps = []
        h_ll_steps = []
        for pos in range(P, T_end):
            tok_step = sub_ids[:, pos : pos + 1]
            h_pl_steps.append(
                model.forward(tok_step, num_loops=K, cache=c_pl, return_hidden_only=True)
            )
            h_ll_steps.append(
                model.forward(tok_step, num_loops=K, cache=c_ll, return_hidden_only=True)
            )
        h_pl = torch.cat(h_pl_steps, dim=1)  # [B, T_end - P, D]
        h_ll = torch.cat(h_ll_steps, dim=1)

        kl_all, t1_all, t5_all, hcm_all, hcf_all, no_all, nq_all, cos_all = [], [], [], [], [], [], [], []
        per_dom: dict[str, dict[str, Any]] = {}
        for bi in range(B):
            act = torch.nonzero(sub_mask[bi], as_tuple=False).squeeze(-1).to(model.device)
            if act.numel() == 0:
                continue
            ol = F.linear(h_pl[bi].index_select(0, act), head).float()
            ql = F.linear(h_ll[bi].index_select(0, act), head).float()
            tgt = sub_ids[bi, P + 1 : T_end + 1].index_select(0, act)
            kl_t, t1_t, t5_t, hcm_t, hcf_t, no_t, nq_t, ok = _compute_logit_tensors(
                ol, ql, tgt, hc_threshold=0.80
            )
            assert bool(ok.item())
            cos_t = F.cosine_similarity(ol, ql, dim=-1)

            kl_np = kl_t.cpu().numpy().astype(np.float64)
            t1_np = t1_t.cpu().numpy().astype(np.bool_)
            kl_all.append(kl_np)
            t1_all.append(t1_np)
            t5_all.append(t5_t.cpu().numpy().astype(np.bool_))
            hcm_all.append(hcm_t.cpu().numpy().astype(np.bool_))
            hcf_all.append(hcf_t.cpu().numpy().astype(np.bool_))
            no_all.append(no_t.cpu().numpy().astype(np.float64))
            nq_all.append(nq_t.cpu().numpy().astype(np.float64))
            cos_all.append(cos_t.cpu().numpy().astype(np.float64))
            per_dom[chosen_cats[bi]] = {
                "kl": float(kl_np.mean()),
                "top1": float(t1_np.mean()),
                "n": int(kl_np.size),
            }

        kl_c = np.concatenate(kl_all)
        t1_c = np.concatenate(t1_all)
        t5_c = np.concatenate(t5_all)
        hcm_c = np.concatenate(hcm_all)
        hcf_c = np.concatenate(hcf_all)
        no_c = np.concatenate(no_all)
        nq_c = np.concatenate(nq_all)
        cos_c = np.concatenate(cos_all)
        orig_ppl = float(math.exp(float(no_c.mean())))
        quant_ppl = float(math.exp(float(nq_c.mean())))

        out[K] = {
            "n_tokens": int(kl_c.size),
            "prefill_len": P,
            "decode_steps": T_end - P,
            "kl_mean": float(kl_c.mean()),
            "top1": float(t1_c.mean()),
            "top5": float(t5_c.mean()),
            "hc80_rate": float(hcf_c.sum() / max(1, hcm_c.sum())),
            "cos_sim": float(cos_c.mean()),
            "rel_delta_ppl_pct": (quant_ppl - orig_ppl) / orig_ppl * 100.0,
            "per_domain": per_dom,
            "elapsed_s": time.time() - t0,
        }
        del c_pl, c_ll, h_pl, h_ll, h_pl_steps, h_ll_steps
        if model.device.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
    return out


# ======================================================================
# Formatting Helpers
# ======================================================================
def _fmt_row(name: str, K: int, m: dict[str, Any], floor_kl: float | None = None) -> str:
    ratio = f"{m['kl_mean'] / floor_kl:5.2f}x" if (floor_kl and floor_kl > 0) else "  n/a"
    return (
        f"  {name:24s} | K={K} | KL={m['kl_mean']:.6f} ({ratio}) | "
        f"Top1={m['top1']*100:6.2f}% | Top5={m['top5']*100:6.2f}% | "
        f"HC80={m['hc80_rate']*100:5.3f}% | Cos={m['cos_sim']:.6f} | "
        f"dPPL={m['rel_delta_ppl_pct']:+6.2f}% | {m['elapsed_s']:4.1f}s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--rows", type=int, default=24)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--last-loop-prefill", type=int, default=256)
    ap.add_argument("--last-loop-decode", type=int, default=255)
    args = ap.parse_args()

    t_global = time.time()
    model_dir = Path(args.model_dir)
    dev = torch.device("mps")

    print("=" * 105, flush=True)
    print(f"[Wave 2A] Dory 2.0 4B Empirical FP8-Alike Quality Gate (R={args.rows}, S={args.seq_len})", flush=True)
    print("=" * 105, flush=True)

    # 1. Load exact 6-domain assistant-masked eval tokens via fitq
    tok = PreTrainedTokenizerFast.from_pretrained(str(model_dir))
    ev_spec = text_ingest.default_eval_source()
    text_specs = [ev_spec if isinstance(ev_spec, str) else ev_spec[0]]
    dom_weights = dict(text_ingest.DEFAULT_EVAL_DOMAIN_WEIGHTS)

    ids, valid_mask, score_mask, info = _load_eval_tokens(
        text_specs,
        model_dir,
        max_rows=args.rows,
        seq_len=args.seq_len,
        domain_weights=dom_weights,
        score_tokens="auto",
        tokenizer=tok,
    )
    row_cats: list[str] = list(info["row_categories"])
    R, S = int(ids.shape[0]), int(ids.shape[1])
    per_dom_counts: dict[str, int] = {}
    for i, c in enumerate(row_cats):
        per_dom_counts[c] = per_dom_counts.get(c, 0) + int(score_mask[i].sum().item())
    print(
        f"[Dataset] R={R}, S={S}, scored={info['scored_tokens']:,}/{info['total_valid_tokens']:,}, "
        f"mode={info['score_tokens_mode']}",
        flush=True,
    )
    print(f"[Dataset] Per-domain scored tokens: {dict(sorted(per_dom_counts.items()))}", flush=True)

    # 2. Load BF16 master weights on CPU and initialize MPS model
    print("\n[Model] Loading 774 BF16 checkpoint tensors...", flush=True)
    t0 = time.time()
    cfg = Dory2Config.from_json(model_dir / "config.json")
    cpu_master = Dory2ForCausalLM.load_weights_dict(model_dir, device="cpu", dtype=torch.bfloat16)
    gpu_weights = {k: v.to(dev) for k, v in cpu_master.items()}
    model = Dory2ForCausalLM(cfg, gpu_weights, device=dev, dtype=torch.bfloat16, build_lut=True)
    role_map = {k: classify_tensor(k, cfg) for k in cpu_master.keys()}
    role_counts: dict[str, int] = {}
    for role in role_map.values():
        role_counts[role] = role_counts.get(role, 0) + 1
    print(f"[Model] Loaded + built exact BF16 loop_cond_lut in {time.time() - t0:.2f}s", flush=True)
    print(f"[Model] Role tensor counts: {dict(sorted(role_counts.items()))}", flush=True)

    teacher_lm_head_gpu = cpu_master["lm_head.weight"].to(dev)

    # 3. Run BF16 Teacher (bs=1) across K=1..4 AND collect exact ReLU^2 sparsity stats at K=4!
    print("\n=== Phase 1: Exact BF16 Teacher (bs=1, K=1..4) + ReLU^2 Sparsity Audit ===", flush=True)
    active_by_row = [
        torch.nonzero(score_mask[r].reshape(-1), as_tuple=False).squeeze(-1) for r in range(R)
    ]
    teacher_h_by_k: dict[int, list[torch.Tensor]] = {K: [] for K in (1, 2, 3, 4)}

    # ReLU^2 stats accumulators at K=4: keyed by (layer_idx, loop_idx)
    relu2_stats: dict[tuple[int, int], dict[str, float]] = {}
    cur_valid_len = 0

    def _relu2_hook(layer_idx: int, loop_idx: int, h: torch.Tensor) -> None:
        # h: [1, S, 12288] after ReLU^2
        # Slice only valid (non-padded) tokens [0 : cur_valid_len]
        hv = h[0, :cur_valid_len, :]  # [Tv, 12288]
        Tv = hv.shape[0]
        if Tv == 0:
            return
        nz = hv > 0.0
        nz_gt1e2 = hv > 0.01
        d1 = nz.float().mean().item()
        d1_gt1e2 = nz_gt1e2.float().mean().item()
        # M=4 consecutive token union density
        n_grp4 = Tv // 4
        if n_grp4 > 0:
            u4 = nz[: n_grp4 * 4].view(n_grp4, 4, -1).any(dim=1).float().mean().item()
            u4_gt1e2 = nz_gt1e2[: n_grp4 * 4].view(n_grp4, 4, -1).any(dim=1).float().mean().item()
        else:
            u4 = d1
            u4_gt1e2 = d1_gt1e2
        rec = relu2_stats.setdefault(
            (layer_idx, loop_idx),
            {"tok": 0.0, "d1_sum": 0.0, "d1_gt_sum": 0.0, "grp4": 0.0, "u4_sum": 0.0, "u4_gt_sum": 0.0},
        )
        rec["tok"] += Tv
        rec["d1_sum"] += d1 * Tv
        rec["d1_gt_sum"] += d1_gt1e2 * Tv
        rec["grp4"] += n_grp4
        rec["u4_sum"] += u4 * n_grp4
        rec["u4_gt_sum"] += u4_gt1e2 * n_grp4

    for K in (1, 2, 3, 4):
        tk0 = time.time()
        hook = _relu2_hook if K == 4 else None
        for r in range(R):
            cur_valid_len = int(valid_mask[r].sum().item()) + 1  # valid_mask has length S-1
            cur_valid_len = min(cur_valid_len, S)
            h_row = model.forward(
                ids[r : r + 1].to(dev),
                num_loops=K,
                return_hidden_only=True,
                relu2_hook=hook,
            )  # [1, S, D]
            act_dev = active_by_row[r].to(dev)
            h_act = h_row[0, : S - 1, :].index_select(0, act_dev).detach().cpu()
            teacher_h_by_k[K].append(h_act)
            del h_row
        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()
        print(f"  Teacher BF16 K={K} done in {time.time() - tk0:.2f}s", flush=True)

    # 4. BF16 Reduction Noise Floor (bs=4 vs bs=1)
    print("\n=== Phase 2: BF16 Reduction Noise Floor (bs=4 vs bs=1, K=1..4) ===", flush=True)
    floor_res = eval_candidate_against_teacher(
        model, ids, score_mask, row_cats, teacher_h_by_k, teacher_lm_head_gpu,
        ks=(1, 2, 3, 4), batch_size=4,
    )
    for K in (1, 2, 3, 4):
        print(_fmt_row("BF16_Floor(bs=4)", K, floor_res[K], floor_res[K]["kl_mean"]), flush=True)

    # 5. Main Quality Gate Sweep across K = 1, 2, 3, 4 (all bs=1)
    print("\n=== Phase 3: Main FP8-Alike Quality Gate (bs=1, K=1..4) ===", flush=True)
    main_candidates = [
        ("FP8_W8A16_b128", None),
        ("FP8_W8A16_pc", None),
        ("FP8_W8A8_b128", "fp8_b128"),
        ("Cand_A_8b", None),
        ("Cand_B_6b8b", None),
        ("Cand_Bp_6b8b_v6", None),
        ("Cand_C_6b_all", None),
    ]
    main_results: dict[str, dict[int, dict[str, Any]]] = {}
    cand_b_h_by_k: dict[int, list[torch.Tensor]] = {}
    cand_b_lm_head_cpu: torch.Tensor | None = None

    for cand_name, act_mode in main_candidates:
        load_policy_weights(model, cpu_master, role_map, POLICIES[cand_name])
        act_fn = make_act_quant_fn(act_mode, role_map, include_lm_head=False)
        save_h = cand_b_h_by_k if cand_name == "Cand_B_6b8b" else None
        if cand_name == "Cand_B_6b8b":
            cand_b_lm_head_cpu = model.weights["lm_head.weight"].detach().cpu()

        res = eval_candidate_against_teacher(
            model, ids, score_mask, row_cats, teacher_h_by_k, teacher_lm_head_gpu,
            ks=(1, 2, 3, 4), batch_size=1, act_quant_fn=act_fn, save_h_out=save_h,
        )
        main_results[cand_name] = res
        print(f"\n--- {cand_name} ---", flush=True)
        for K in (1, 2, 3, 4):
            print(_fmt_row(cand_name, K, res[K], floor_res[K]["kl_mean"]), flush=True)
        ratio_41 = res[4]["kl_mean"] / max(res[1]["kl_mean"], 1e-12)
        gamma = math.log(max(ratio_41, 1e-12)) / math.log(4.0)
        print(
            f"  [Compounding] KL(K=4)/KL(K=1) = {ratio_41:.3f}x, gamma_emp = {gamma:.3f}",
            flush=True,
        )
        for K_dom in (1, 2, 3, 4):
            print(
                f"    K={K_dom} per-domain KL: " + ", ".join(
                    f"{d}={v['kl']:.5f}" for d, v in res[K_dom]["per_domain"].items()
                ),
                flush=True,
            )
        gc.collect()
        torch.mps.empty_cache()

    # 6. Targeted Ablations at K = 2 & K = 4
    print("\n=== Phase 4: Targeted Ablations (K = 2 & K = 4) ===", flush=True)
    ablation_specs = [
        ("Cand_C_safe_gqa8", "Cand_C_safe_gqa8", None, None),
        ("Cand_D4_4b8b", "Cand_D4_4b8b", None, None),
        ("BF16 + Q8_0_G64_KV", "BF16", "q8_0_g64", None),
        ("Cand_B + Q8_0_G64_KV", "Cand_B_6b8b", "q8_0_g64", None),
        ("Cand_A + i8_act_g64", "Cand_A_8b", None, "i8_g64"),
        ("Cand_A + i8_act_row", "Cand_A_8b", None, "i8_row"),
        ("Cand_B + i8_act_g64", "Cand_B_6b8b", None, "i8_g64"),
        ("Cand_B + i8_act_row", "Cand_B_6b8b", None, "i8_row"),
    ]
    ablation_results: dict[str, dict[int, dict[str, Any]]] = {}
    for label, pol_name, kv_q, act_mode in ablation_specs:
        load_policy_weights(model, cpu_master, role_map, POLICIES[pol_name])
        act_fn = make_act_quant_fn(act_mode, role_map, include_lm_head=False)
        res = eval_candidate_against_teacher(
            model, ids, score_mask, row_cats, teacher_h_by_k, teacher_lm_head_gpu,
            ks=(2, 4), batch_size=1, kv_quant=kv_q, act_quant_fn=act_fn,
        )
        ablation_results[label] = res
        print(f"\n--- Ablation: {label} ---", flush=True)
        for K in (2, 4):
            print(_fmt_row(label, K, res[K], floor_res[K]["kl_mean"]), flush=True)
            print(
                f"    K={K} per-domain KL: " + ", ".join(
                    f"{d}={v['kl']:.5f}" for d, v in res[K]["per_domain"].items()
                ),
                flush=True,
            )
        gc.collect()
        torch.mps.empty_cache()

    # 7. Targeted Ablation: last_loop vs per_loop sequential decode (exact BF16)
    print("\n=== Phase 5: last_loop vs per_loop KV Cache (Prefill + Sequential Decode, B=6 across 6 domains, K=2,4) ===", flush=True)
    load_policy_weights(model, cpu_master, role_map, POLICIES["BF16"])
    ll_res = eval_last_loop_sequential(
        model, ids, score_mask, row_cats, ks=(2, 4),
        prefill_len=args.last_loop_prefill, decode_steps=args.last_loop_decode,
    )
    for K in (2, 4):
        m = ll_res[K]
        print(
            f"  last_loop vs per_loop | K={K} (n={m['n_tokens']}, P={m['prefill_len']}+{m['decode_steps']}) | "
            f"KL={m['kl_mean']:.6f} | Top1={m['top1']*100:6.2f}% | Top5={m['top5']*100:6.2f}% | "
            f"HC80={m['hc80_rate']*100:5.3f}% | Cos={m['cos_sim']:.6f} | "
            f"dPPL={m['rel_delta_ppl_pct']:+6.2f}% | {m['elapsed_s']:.1f}s",
            flush=True,
        )
        print(
            f"    K={K} per-domain KL: " + ", ".join(
                f"{d}={v['kl']:.5f}(t1={v['top1']*100:.1f}%,n={v['n']})" for d, v in m["per_domain"].items()
            ),
            flush=True,
        )

    # 8. Print Empirical ReLU^2 Sparsity Report (Codex P2.3)
    print("\n=== Phase 6: Empirical ReLU^2 Activation Density per Layer + M=4 Union Density (K=4) ===", flush=True)
    print("  Layer | Block     | Loop | M=1 (h>0) | M=1 (h>0.01) | M=4 Union (h>0) | M=4 Union (h>0.01)", flush=True)
    block_agg: dict[str, dict[str, float]] = {}
    for (l_idx, loop_idx), rec in sorted(relu2_stats.items()):
        blk = "input" if l_idx < 14 else ("recurrent" if l_idx < 38 else "output")
        d1 = rec["d1_sum"] / rec["tok"]
        d1g = rec["d1_gt_sum"] / rec["tok"]
        u4 = rec["u4_sum"] / rec["grp4"]
        u4g = rec["u4_gt_sum"] / rec["grp4"]
        print(
            f"   L{l_idx:2d}  | {blk:9s} |  t={loop_idx} |  {d1*100:7.2f}% |     {d1g*100:7.2f}% |        {u4*100:7.2f}% |           {u4g*100:7.2f}%",
            flush=True,
        )
        for key in (blk, "ALL_K4_VISITS"):
            ba = block_agg.setdefault(key, {"d1": 0.0, "d1g": 0.0, "u4": 0.0, "u4g": 0.0, "n": 0.0})
            ba["d1"] += d1
            ba["d1g"] += d1g
            ba["u4"] += u4
            ba["u4g"] += u4g
            ba["n"] += 1.0
    print("\n  [ReLU^2 Summary Averages across K=4 Visits (53 total MLP visits = 6 in + 40 rec + 7 out)]", flush=True)
    for key in ("input", "recurrent", "output", "ALL_K4_VISITS"):
        ba = block_agg[key]
        n = ba["n"]
        print(
            f"    {key:14s} ({int(n):2d} visits): M=1 (h>0)={ba['d1']/n*100:5.2f}%, "
            f"M=1 (h>0.01)={ba['d1g']/n*100:5.2f}%, "
            f"M=4 Union (h>0)={ba['u4']/n*100:5.2f}%, "
            f"M=4 Union (h>0.01)={ba['u4g']/n*100:5.2f}%",
            flush=True,
        )

    # 9. Self-Speculative loop_draft Acceptance Rate alpha (Full-K1 vs 4b-Lite-K1 against Cand B K=2,3,4)
    print("\n=== Phase 7: Self-Speculative loop_draft Acceptance Rate alpha vs Cand B Target (K=2, 3, 4) ===", flush=True)
    assert cand_b_lm_head_cpu is not None
    cand_b_head_gpu = cand_b_lm_head_cpu.to(dev)

    drafters: list[tuple[str, list[torch.Tensor], torch.Tensor]] = [
        ("Full-K1 (Cand B)", cand_b_h_by_k[1], cand_b_head_gpu),
    ]
    for d_name in ("Lite4_CandB_8bHead", "Lite4_CandB_4bHead", "Native4_All_4bHead"):
        load_policy_weights(model, cpu_master, role_map, POLICIES[d_name])
        d_head_gpu = model.weights["lm_head.weight"].clone()
        d_h_rows: list[torch.Tensor] = []
        td0 = time.time()
        for r in range(R):
            h_row = model.forward(ids[r : r + 1].to(dev), num_loops=1, return_hidden_only=True)
            act_dev = active_by_row[r].to(dev)
            d_h_rows.append(h_row[0, : S - 1, :].index_select(0, act_dev).detach().cpu())
            del h_row
        # Also evaluate drafter K=1 KL vs BF16 teacher for reference!
        print(f"  Ran drafter {d_name} (K=1) in {time.time() - td0:.2f}s", flush=True)
        drafters.append((d_name, d_h_rows, d_head_gpu))
        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    # M5 Max achievable GEMV latency constants for Cand B (6b8b, folded FiLM, ctx=0K) from roofline:
    # Plain M=1: K=1: 6.357ms (157.3 tok/s), K=2: 8.953ms (111.7), K=3: 11.561ms (86.5), K=4: 14.144ms (70.7)
    # Verify M=4: K=2: 9.65ms, K=3: 12.46ms, K=4: 15.27ms
    # Draft M=1 (K=1): Full-K1 = 6.357ms; Lite4_8bHead = 4.28ms; Lite4_4bHead = 3.90ms; Native4 = 3.90ms
    plain_ms = {2: 8.953, 3: 11.561, 4: 14.144}
    verify_m4_ms = {2: 9.650, 3: 12.460, 4: 15.270}
    draft_ms_map = {
        "Full-K1 (Cand B)": 6.357,
        "Lite4_CandB_8bHead": 4.280,
        "Lite4_CandB_4bHead": 3.900,
        "Native4_All_4bHead": 3.900,
    }

    for d_name, d_h_rows, d_head_gpu in drafters:
        acc = measure_speculative_acceptance(
            d_h_rows, d_head_gpu, cand_b_h_by_k, cand_b_head_gpu, row_cats, target_ks=(2, 3, 4), device=dev
        )
        t_d = draft_ms_map[d_name]
        print(f"\n--- Drafter: {d_name} (T_draft={t_d:.2f} ms) vs Cand B Target ---", flush=True)
        for K in (2, 3, 4):
            a = acc[K]
            # Compute implied M5 Max speedup for N=3 using both greedy & default sampling (T=1.0, top_p=0.95)
            t_cyc = 3.0 * t_d + verify_m4_ms[K]
            def _sp(alpha: float) -> tuple[float, float, float]:
                etok = (1.0 - alpha ** 4) / max(1.0 - alpha, 1e-9) if alpha < 0.9999 else 4.0
                tps = etok / (t_cyc / 1000.0)
                return etok, tps, tps / (1000.0 / plain_ms[K])
            et_g, tps_g, sp_g = _sp(a["alpha_greedy"])
            et_p, tps_p, sp_p = _sp(a["alpha_stoch_t10_topp95"])
            et_s, tps_s, sp_s = _sp(a["alpha_stoch_t10"])
            print(
                f"  K={K} | a_greedy={a['alpha_greedy']:.4f} (N=3: {et_g:.2f}tok, {tps_g:5.1f} tok/s, {sp_g:.2f}x) | "
                f"a_topp95={a['alpha_stoch_t10_topp95']:.4f} ({tps_p:5.1f} tok/s, {sp_p:.2f}x) | "
                f"a_t1.0={a['alpha_stoch_t10']:.4f} ({tps_s:5.1f} tok/s, {sp_s:.2f}x) | "
                f"a_t0.6={a['alpha_stoch_t06']:.4f} | KL={a['kl_tgt_draft']:.4f}",
                flush=True,
            )
            print(
                f"    per-domain a_greedy: " + ", ".join(
                    f"{d}={v['greedy']:.3f}(p95={v['stoch_topp95']:.3f})" for d, v in a["per_domain"].items()
                ),
                flush=True,
            )

    print(f"\n[Wave 2A] COMPLETE in {time.time() - t_global:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
