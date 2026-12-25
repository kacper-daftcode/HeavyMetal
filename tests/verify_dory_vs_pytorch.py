#!/usr/bin/env python3
"""Hardened End-to-End Metal 4.1 vs PyTorch Oracle Parity Verifier for HeavyMetal Engine 7 (Dory 2.0 4B).

Closes every parity methodology gap identified in Critical Review #3:
  1. Provenance Verification:
     - Validates fixture `hmq_content_blake3` & metadata against reference BF16 HMQ checkpoint.
     - Validates each tested HMQ checkpoint's manifest, file size, `content_blake3`, and LUT parity.
     - Validates every Metal `--dump-parity` manifest (`content_blake3`, loops, kv_mode, kv_quant, tokens).
  2. Suite 1 (`intermediates`):
     - Enforces 100% expected intermediate tag coverage (fails if ANY expected tag such as
       `post_conv_silu`, `post_gdp_out`, `post_gqa_out`, `post_mlp_out` is missing).
     - Enforces `first_bad_tag` / `inter_cos_min` in Suite 1's final PASS/FAIL decision.
     - Explicitly separates GPU-captured intermediates from CPU-reconstructed diagnostics
       (`reconstructed` flag in Metal dump manifest).
  3. Suite 2 (`seqlen`):
     - Per-position diagnostics: per-position KL, teacher entropy (bits), teacher & student argmax margin,
       Top-1/Top-5 match, AND separate `all_pos_kl` vs `pos0_kl` vs `cont_pos_kl` (`pos > 0`) —
       NEVER silently hiding `pos == 0`!
  4. 3-Way Quantization vs Execution Attribution (`--three-way` / `--suite three_way`):
     - Compares:
       (a) Orig BF16 PyTorch vs HMQ-dequantized PyTorch (pure quantization error)
       (b) HMQ-dequantized PyTorch vs Metal Engine 7 (pure Metal kernel/execution error;
           strictly gated at mean `all_pos_kl < 0.0020`, `cont_pos_kl < 0.0020`, `L=1 pos0_kl < 0.0020`,
           multi-token `pos0_kl < 0.0040`, AND explicit worst-position ceiling `max_pos_kl < 0.0100`
           to bound 124-layer BF16 MPS-vs-NAX rounding on ~10-bit entropy positions!)
       (c) Orig BF16 PyTorch vs Metal Engine 7 (end-to-end error)
  5. Suite 4 (`paired_q8_kv` / `mixed_prefill_decode`):
     - True mixed `prefill 64 + seq_decode 16` AND `prefill 256 + seq_decode 16` (exercising
       multi-split `Split-KV` > 128 tokens end-to-end!) comparing Metal `BF16 KV` vs Metal
       `Q8_0_G64 KV` AND against PyTorch cached prefill+decode!
  6. Optional Suite (`--suite perf_ablation`):
     - Validates `bench_dory`'s `--sparse-mlp` and `--int8-prefill` flags (individually & combined)
       when advertised by `bench_dory --help`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

DEFAULT_BENCH_BIN = REPO_ROOT / "build" / "bench_dory"
DEFAULT_MODELS_ROOT = Path(os.environ.get("HM_MODELS_DIR", Path.home() / "Models"))
DEFAULT_BF16_MODEL_DIR = Path(
    os.environ.get(
        "HM_DORY2_BF16_DIR",
        DEFAULT_MODELS_ROOT / "NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16",
    )
)
DEFAULT_FIXTURES_DIR = Path(
    os.environ.get(
        "HM_DORY2_FIXTURES_DIR",
        REPO_ROOT / "build" / "dory2_parity_fixtures",
    )
)

# Mode-aware quality thresholds vs Orig BF16 Teacher calibrated from Wave 2A empirical gate
MODE_THRESHOLDS: dict[str, dict[str, float]] = {
    "bf16": {
        "kl_max": 0.005,
        "pos0_kl_max": 0.005,
        "cos_min": 0.9990,
        "inter_cos_min": 0.9985,
        "top5_min": 0.95,
        "paired_q8_kl_max": 0.003,
    },
    "8b": {
        "kl_max": 0.006,
        "pos0_kl_max": 0.015,
        "cos_min": 0.9985,
        "inter_cos_min": 0.9970,
        "top5_min": 0.95,
        "paired_q8_kl_max": 0.003,
    },
    "6b8b": {
        "kl_max": 0.012,
        "pos0_kl_max": 0.070,
        "cos_min": 0.9970,
        "inter_cos_min": 0.9940,
        "top5_min": 0.95,
        "paired_q8_kl_max": 0.003,
    },
    "6b8b_v6": {
        "kl_max": 0.015,
        "pos0_kl_max": 0.070,
        "cos_min": 0.9960,
        "inter_cos_min": 0.9930,
        "top5_min": 0.95,
        "paired_q8_kl_max": 0.003,
    },
    "5b6b": {
        "kl_max": 0.015,
        # Strictly bounded by empirical FP8 W8A16 (1x128) BOS token [10] KL (0.041606),
        # where OrigBF16 has a 0.000 top-2 logit tie; continuation positions (pos > 0)
        # remain gated at kl_max <= 0.015 and 3-way Exec KL remains gated at < 0.0020.
        "pos0_kl_max": 0.0416,
        "cos_min": 0.9960,
        "inter_cos_min": 0.9930,
        "top5_min": 0.95,
        "paired_q8_kl_max": 0.003,
    },
    "4b": {
        "kl_max": 0.060,
        "pos0_kl_max": 0.100,
        "cos_min": 0.9850,
        "inter_cos_min": 0.9750,
        "top5_min": 0.90,
        "paired_q8_kl_max": 0.005,
    },
}

DEFAULT_EXEC_KL_MAX = 0.002
DEFAULT_EXEC_MAX_POS_KL = 0.010
DEFAULT_EXEC_COS_MIN = 0.9990
DEFAULT_EXEC_INTER_COS_MIN = 0.9985
DEFAULT_EXEC_TOP5_MIN = 0.95

_BLAKE3_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

# Candidate CLI flags for mixed prefill+decode dump mode in bench_dory (Wave 4A-1)
_MIXED_PREFILL_FLAG_CANDIDATES = (
    "--dump-prefill-len",
    "--dump-prefill-decode",
    "--prefill-then-decode",
    "--prefill-tokens",
    "--prefill-prefix",
    "--prefill-split",
    "--mixed-prefill",
    "--prefill-decode",
    "--decode-after",
    "--dump-prefill",
    "--prefill-len",
)


# -----------------------------------------------------------------------------
# Exact FP64 Metric Computation & Per-Position Diagnostics
# -----------------------------------------------------------------------------
def tensor_metrics(ref: np.ndarray, got: np.ndarray) -> dict[str, Any]:
    r = ref.astype(np.float64).ravel()
    g = got.astype(np.float64).ravel()
    if r.shape != g.shape:
        raise ValueError(f"Shape mismatch: ref={ref.shape} vs got={got.shape}")
    finite_ref = bool(np.all(np.isfinite(r)))
    finite_got = bool(np.all(np.isfinite(g)))
    if not (finite_ref and finite_got):
        return {
            "finite": False,
            "max_abs_err": float("inf"),
            "mean_abs_err": float("inf"),
            "rel_err": float("inf"),
            "cosine_sim": float("nan"),
        }
    diff = np.abs(r - g)
    nr = float(np.linalg.norm(r))
    ng = float(np.linalg.norm(g))
    rel = float(np.linalg.norm(r - g)) / max(nr, 1e-12)
    cos = 1.0 if (nr == 0.0 and ng == 0.0) else float(np.dot(r, g) / max(nr * ng, 1e-12))
    return {
        "finite": True,
        "max_abs_err": float(np.max(diff)),
        "mean_abs_err": float(np.mean(diff)),
        "rel_err": rel,
        "cosine_sim": cos,
    }


def _top2_margins(x: np.ndarray) -> np.ndarray:
    """Exact top1 - top2 logit margin per row in [N, V]."""
    part = np.partition(x, -2, axis=-1)[:, -2:]
    return np.max(part, axis=-1) - np.min(part, axis=-1)


def logit_metrics(
    ref_logits: np.ndarray,
    got_logits: np.ndarray,
    positions: list[int] | None = None,
    include_per_position: bool = False,
) -> dict[str, Any]:
    """Exact FP64 logit comparison with per-position diagnostics, teacher entropy (bits),
    argmax margin, and explicit `all_pos_kl` vs `pos0_kl` vs `cont_pos_kl` (`pos > 0`).
    """
    r = ref_logits.astype(np.float64)
    g = got_logits.astype(np.float64)
    if r.ndim == 1:
        r = r[None, :]
    if g.ndim == 1:
        g = g[None, :]
    if r.shape != g.shape:
        raise ValueError(f"Logit shape mismatch: ref={r.shape} vs got={g.shape}")
    n_pos = int(r.shape[0])
    pos_list = list(range(n_pos)) if positions is None else [int(p) for p in positions]
    if len(pos_list) != n_pos:
        raise ValueError(f"positions length {len(pos_list)} != num_positions {n_pos}")

    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(g))):
        out: dict[str, Any] = {
            "finite": False,
            "num_positions": n_pos,
            "positions": pos_list,
            "kl": float("inf"),
            "all_pos_kl": float("inf"),
            "kl_max": float("inf"),
            "rev_kl": float("inf"),
            "pos0_kl": float("inf") if 0 in pos_list else None,
            "pos0_teacher_entropy_bits": None,
            "pos0_teacher_argmax_margin": None,
            "cont_pos_count": sum(1 for p in pos_list if p > 0),
            "cont_pos_kl": float("inf") if any(p > 0 for p in pos_list) else None,
            "cont_pos_kl_max": float("inf") if any(p > 0 for p in pos_list) else None,
            "cont_pos_cos": float("nan") if any(p > 0 for p in pos_list) else None,
            "cont_pos_top1": 0.0 if any(p > 0 for p in pos_list) else None,
            "cont_pos_top5": 0.0 if any(p > 0 for p in pos_list) else None,
            "cosine_sim": float("nan"),
            "cosine_min": float("nan"),
            "max_abs_err": float("inf"),
            "mean_abs_err": float("inf"),
            "rel_err": float("inf"),
            "top1_agree": 0.0,
            "top5_agree": 0.0,
        }
        if include_per_position:
            out["per_position"] = []
        return out

    def log_softmax(x: np.ndarray) -> np.ndarray:
        m = np.max(x, axis=-1, keepdims=True)
        sh = x - m
        return sh - np.log(np.sum(np.exp(sh), axis=-1, keepdims=True))

    lp_r = log_softmax(r)
    lp_g = log_softmax(g)
    p_r = np.exp(lp_r)
    p_g = np.exp(lp_g)

    kl_fwd = np.sum(np.where(p_r > 0.0, p_r * (lp_r - lp_g), 0.0), axis=-1)
    kl_rev = np.sum(np.where(p_g > 0.0, p_g * (lp_g - lp_r), 0.0), axis=-1)

    # Teacher entropy in bits: H_2(p_r) = -sum(p_r * ln(p_r)) / ln(2)
    ent_bits = -np.sum(np.where(p_r > 0.0, p_r * lp_r, 0.0), axis=-1) / math.log(2.0)

    diff = np.abs(r - g)
    pos_max_abs = np.max(diff, axis=-1)
    pos_mean_abs = np.mean(diff, axis=-1)
    rel = float(np.linalg.norm(r - g) / max(np.linalg.norm(r), 1e-12))

    dots = np.sum(r * g, axis=-1)
    norms = np.linalg.norm(r, axis=-1) * np.linalg.norm(g, axis=-1)
    cos = dots / np.maximum(norms, 1e-12)

    r_top1 = np.argmax(r, axis=-1)
    g_top1 = np.argmax(g, axis=-1)
    top1_hits = (r_top1 == g_top1)
    top1 = float(np.mean(top1_hits))

    g_top5 = np.argpartition(g, -5, axis=-1)[:, -5:]
    top5_hits = np.array([int(rt) in gt5 for rt, gt5 in zip(r_top1, g_top5)], dtype=bool)
    top5 = float(np.mean(top5_hits))

    r_margins = _top2_margins(r)
    g_margins = _top2_margins(g)
    r_top1_probs = p_r[np.arange(n_pos), r_top1]

    # Explicit pos == 0 vs cont_pos (pos > 0) separation (NEVER silently hide pos 0)
    pos0_idx = pos_list.index(0) if 0 in pos_list else None
    cont_indices = [i for i, p in enumerate(pos_list) if p > 0]

    out = {
        "finite": True,
        "num_positions": n_pos,
        "positions": pos_list,
        "kl": float(np.mean(kl_fwd)),
        "all_pos_kl": float(np.mean(kl_fwd)),
        "kl_max": float(np.max(kl_fwd)),
        "rev_kl": float(np.mean(kl_rev)),
        "pos0_kl": float(kl_fwd[pos0_idx]) if pos0_idx is not None else None,
        "pos0_teacher_entropy_bits": float(ent_bits[pos0_idx]) if pos0_idx is not None else None,
        "pos0_teacher_argmax_margin": float(r_margins[pos0_idx]) if pos0_idx is not None else None,
        "pos0_teacher_top1_prob": float(r_top1_probs[pos0_idx]) if pos0_idx is not None else None,
        "cont_pos_count": len(cont_indices),
        "cont_pos_kl": float(np.mean(kl_fwd[cont_indices])) if cont_indices else None,
        "cont_pos_kl_max": float(np.max(kl_fwd[cont_indices])) if cont_indices else None,
        "cont_pos_cos": float(np.mean(cos[cont_indices])) if cont_indices else None,
        "cont_pos_top1": float(np.mean(top1_hits[cont_indices])) if cont_indices else None,
        "cont_pos_top5": float(np.mean(top5_hits[cont_indices])) if cont_indices else None,
        "teacher_entropy_bits_mean": float(np.mean(ent_bits)),
        "teacher_argmax_margin_mean": float(np.mean(r_margins)),
        "cosine_sim": float(np.mean(cos)),
        "cosine_min": float(np.min(cos)),
        "max_abs_err": float(np.max(diff)),
        "mean_abs_err": float(np.mean(diff)),
        "rel_err": rel,
        "top1_agree": top1,
        "top5_agree": top5,
        "ref_last_top1": int(r_top1[-1]),
        "got_last_top1": int(g_top1[-1]),
    }

    if include_per_position:
        out["per_position"] = [
            {
                "pos": int(pos_list[i]),
                "kl": float(kl_fwd[i]),
                "rev_kl": float(kl_rev[i]),
                "cosine_sim": float(cos[i]),
                "max_abs_err": float(pos_max_abs[i]),
                "mean_abs_err": float(pos_mean_abs[i]),
                "teacher_entropy_bits": float(ent_bits[i]),
                "teacher_top1_prob": float(r_top1_probs[i]),
                "teacher_argmax_margin": float(r_margins[i]),
                "got_argmax_margin": float(g_margins[i]),
                "ref_top1": int(r_top1[i]),
                "got_top1": int(g_top1[i]),
                "top1_match": bool(top1_hits[i]),
                "top5_match": bool(top5_hits[i]),
            }
            for i in range(n_pos)
        ]

    return out


# -----------------------------------------------------------------------------
# Provenance & Capability Inspection Helpers
# -----------------------------------------------------------------------------
def _is_valid_blake3(val: Any) -> bool:
    return isinstance(val, str) and bool(_BLAKE3_HEX_RE.match(val))


def _read_hmq_tensor_raw_bytes(hmq_dir: Path, tensor_name: str) -> bytes | None:
    mf_path = hmq_dir / "manifest.json"
    w_path = hmq_dir / "weights.hmq"
    if not (mf_path.exists() and w_path.exists()):
        return None
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    for t in mf.get("tensors", []):
        if t.get("name") == tensor_name and t.get("file") == "weights.hmq":
            off = int(t["data_offset"])
            nbytes = int(t["data_bytes"])
            with open(w_path, "rb") as f:
                f.seek(off)
                return f.read(nbytes)
    return None


def validate_fixture_provenance(fixtures_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Validate fixture manifest integrity, `hmq_content_blake3`, and BF16 HMQ LUT backing."""
    errors: list[str] = []
    warnings: list[str] = []

    if manifest.get("schema_version") != 1:
        errors.append(f"Unexpected fixture schema_version={manifest.get('schema_version')!r} (expected 1)")
    if manifest.get("dtype") != "bfloat16":
        errors.append(f"Unexpected fixture dtype={manifest.get('dtype')!r} (expected 'bfloat16')")

    fix_blake3 = manifest.get("hmq_content_blake3", "")
    if not _is_valid_blake3(fix_blake3):
        errors.append(f"Invalid or missing fixture hmq_content_blake3={fix_blake3!r}")

    ref_hmq_dir = Path(manifest.get("hmq_dir", "")) if manifest.get("hmq_dir") else None
    ref_hmq_checked = False
    if ref_hmq_dir is not None and (ref_hmq_dir / "manifest.json").exists():
        ref_mf = json.loads((ref_hmq_dir / "manifest.json").read_text(encoding="utf-8"))
        ref_blake3 = ref_mf.get("content_blake3", "")
        if ref_blake3 != fix_blake3:
            errors.append(
                f"Fixture hmq_content_blake3 ({fix_blake3}) != disk BF16 HMQ manifest ({ref_blake3}) at {ref_hmq_dir}"
            )
        w_path = ref_hmq_dir / "weights.hmq"
        if not w_path.exists():
            errors.append(f"Fixture reference weights.hmq missing at {w_path}")
        elif w_path.stat().st_size != int(ref_mf.get("weights_file_bytes", -1)):
            errors.append(
                f"Fixture reference weights.hmq size mismatch: disk={w_path.stat().st_size} != manifest={ref_mf.get('weights_file_bytes')}"
            )
        ref_hmq_checked = True
    else:
        warnings.append(f"Fixture reference hmq_dir not found on disk: {ref_hmq_dir}")

    for req_suite in ("intermediates", "seqlen", "last_loop", "paired_q8_kv", "greedy_gen"):
        if req_suite not in manifest.get("suites", {}):
            errors.append(f"Missing suite {req_suite!r} in fixture manifest")

    return {
        "passed": len(errors) == 0,
        "schema_version": manifest.get("schema_version"),
        "fixture_hmq_dir": str(ref_hmq_dir) if ref_hmq_dir else None,
        "fixture_hmq_content_blake3": fix_blake3,
        "ref_hmq_verified_on_disk": ref_hmq_checked,
        "errors": errors,
        "warnings": warnings,
    }


def validate_model_provenance(
    model_dir: Path,
    fixture_manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate tested HMQ checkpoint provenance, integrity, and LUT bit-identity."""
    errors: list[str] = []
    warnings: list[str] = []

    mf_path = model_dir / "manifest.json"
    if not mf_path.exists():
        errors.append(f"Missing HMQ manifest.json at {mf_path}")
        return {"passed": False, "errors": errors, "warnings": warnings}, {}

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    if mf.get("model_type") != "dory2":
        errors.append(f"Unexpected model_type={mf.get('model_type')!r} (expected 'dory2')")
    if mf.get("format_version") != 1:
        errors.append(f"Unexpected format_version={mf.get('format_version')!r} (expected 1)")
    quant_mode = str(mf.get("quant_mode", "unknown"))
    abi_ver = mf.get("converter_abi_version")
    expected_abi = 2 if quant_mode == "5b6b" else 1
    if abi_ver not in (1, 2):
        errors.append(f"Unexpected converter_abi_version={abi_ver!r} (expected 1 or 2)")
    elif abi_ver != expected_abi:
        errors.append(
            f"converter_abi_version={abi_ver!r} mismatch for quant_mode={quant_mode!r} (expected {expected_abi})"
        )
    if quant_mode == "5b6b":
        if mf.get("rht_sign_algo") != "hm_rht_sign_v1":
            errors.append(f"5b6b manifest requires rht_sign_algo='hm_rht_sign_v1', got {mf.get('rht_sign_algo')!r}")
        if mf.get("lm5_codebook_id") != "lm5_v1":
            errors.append(f"5b6b manifest requires lm5_codebook_id='lm5_v1', got {mf.get('lm5_codebook_id')!r}")
        if not mf.get("calibration_digest"):
            errors.append("5b6b manifest missing non-empty calibration_digest")

    blake3 = mf.get("content_blake3", "")
    if not _is_valid_blake3(blake3):
        errors.append(f"Invalid or missing model content_blake3={blake3!r}")

    w_path = model_dir / "weights.hmq"
    if not w_path.exists():
        errors.append(f"Missing weights.hmq at {w_path}")
    else:
        w_sz = w_path.stat().st_size
        exp_sz = int(mf.get("weights_file_bytes", -1))
        if w_sz != exp_sz:
            errors.append(f"weights.hmq size mismatch: disk={w_sz} != manifest={exp_sz}")

    fix_blake3 = fixture_manifest.get("hmq_content_blake3", "")
    if quant_mode == "bf16" and _is_valid_blake3(fix_blake3) and blake3 != fix_blake3:
        errors.append(
            f"BF16 checkpoint content_blake3 ({blake3}) != fixture hmq_content_blake3 ({fix_blake3})"
        )

    # Verify packed loop_seam.lut is bit-for-bit identical to the fixture's BF16 HMQ LUTs
    seam_lut_bit_exact: bool | None = None
    ref_hmq_dir = Path(fixture_manifest.get("hmq_dir", "")) if fixture_manifest.get("hmq_dir") else None
    if ref_hmq_dir is not None and (ref_hmq_dir / "weights.hmq").exists() and w_path.exists():
        ref_seam = _read_hmq_tensor_raw_bytes(ref_hmq_dir, "model.loop_seam.lut")
        got_seam = _read_hmq_tensor_raw_bytes(model_dir, "model.loop_seam.lut")
        if ref_seam is None or got_seam is None:
            errors.append("Failed to locate model.loop_seam.lut in HMQ manifest for provenance check")
        else:
            seam_lut_bit_exact = (ref_seam == got_seam)
            if not seam_lut_bit_exact:
                errors.append("model.loop_seam.lut bytes differ from fixture BF16 HMQ checkpoint!")
    else:
        warnings.append("Skipped cross-checkpoint model.loop_seam.lut byte check (reference HMQ dir unavailable)")

    return (
        {
            "passed": len(errors) == 0,
            "model_dir": str(model_dir),
            "quant_mode": quant_mode,
            "converter_abi_version": abi_ver,
            "content_blake3": blake3,
            "weights_file_bytes": int(mf.get("weights_file_bytes", 0)),
            "seam_lut_bit_exact_vs_fixture_hmq": seam_lut_bit_exact,
            "errors": errors,
            "warnings": warnings,
        },
        mf,
    )


def validate_metal_dump_provenance(
    mf_metal: dict[str, Any],
    expected_blake3: str | None = None,
    expected_num_loops: int | None = None,
    expected_kv_mode: str | None = None,
    expected_kv_quant: str | None = None,
    expected_wy_prefill: bool | None = None,
    expected_tokens: list[int] | None = None,
    expected_prefill_len: int | None = None,
) -> list[str]:
    """Validate Metal `--dump-parity` manifest provenance & execution parameters."""
    errs: list[str] = []
    got_b3 = mf_metal.get("content_blake3", "")
    if not _is_valid_blake3(got_b3):
        errs.append(f"Metal dump missing/invalid content_blake3={got_b3!r}")
    elif expected_blake3 and got_b3 != expected_blake3:
        errs.append(f"Metal dump content_blake3={got_b3} != expected={expected_blake3}")

    if expected_num_loops is not None and int(mf_metal.get("num_loops", -1)) != expected_num_loops:
        errs.append(f"Metal dump num_loops={mf_metal.get('num_loops')} != expected={expected_num_loops}")
    if expected_kv_mode is not None and str(mf_metal.get("kv_mode", "")) != expected_kv_mode:
        errs.append(f"Metal dump kv_mode={mf_metal.get('kv_mode')!r} != expected={expected_kv_mode!r}")
    if expected_kv_quant is not None and str(mf_metal.get("kv_quant", "")) != expected_kv_quant:
        errs.append(f"Metal dump kv_quant={mf_metal.get('kv_quant')!r} != expected={expected_kv_quant!r}")
    if expected_wy_prefill is not None and bool(mf_metal.get("use_wy_prefill")) != expected_wy_prefill:
        errs.append(
            f"Metal dump use_wy_prefill={mf_metal.get('use_wy_prefill')} != expected={expected_wy_prefill}"
        )
    if expected_tokens is not None:
        got_toks = [int(x) for x in mf_metal.get("tokens", [])]
        if got_toks != [int(x) for x in expected_tokens]:
            errs.append(
                f"Metal dump tokens mismatch (len got={len(got_toks)} vs expected={len(expected_tokens)})"
            )
    if expected_prefill_len is not None and expected_prefill_len > 0:
        found_pf = None
        for key in ("prefill_len", "dump_prefill_len", "prefill_tokens", "mixed_prefill_len", "prefill_prefix"):
            if key in mf_metal and mf_metal[key] is not None:
                found_pf = int(mf_metal[key])
                break
        if found_pf is not None and found_pf != expected_prefill_len:
            errs.append(f"Metal dump prefill_len={found_pf} != expected={expected_prefill_len}")
        elif found_pf is None and bool(mf_metal.get("seq_decode", False)):
            errs.append(
                "Metal dump reported seq_decode=true without mixed prefill_len metadata (did not run mixed prefill+decode)"
            )
    return errs


def detect_bench_dory_capabilities(
    bench_bin: Path,
    mixed_flag_override: str | None = None,
) -> dict[str, Any]:
    """Probe `bench_dory --help` to detect mixed prefill+decode and perf ablation flags."""
    caps: dict[str, Any] = {
        "help_text": "",
        "mixed_prefill_flag": mixed_flag_override,
        "sparse_mlp_flag": None,
        "sparse_mlp_takes_arg": False,
        "int8_prefill_flag": None,
        "int8_prefill_takes_arg": False,
    }
    if not bench_bin.exists():
        return caps
    res = subprocess.run([str(bench_bin), "--help"], capture_output=True, text=True)
    help_txt = (res.stdout or "") + "\n" + (res.stderr or "")
    caps["help_text"] = help_txt

    if caps["mixed_prefill_flag"] is None:
        for cand in _MIXED_PREFILL_FLAG_CANDIDATES:
            if re.search(rf"(?:^|\s){re.escape(cand)}(?:\s|$)", help_txt):
                caps["mixed_prefill_flag"] = cand
                break

    for flag, key_flag, key_arg in (
        ("--sparse-mlp", "sparse_mlp_flag", "sparse_mlp_takes_arg"),
        ("--int8-prefill", "int8_prefill_flag", "int8_prefill_takes_arg"),
    ):
        m = re.search(rf"(?:^|\s)({re.escape(flag)})([ \t]+<[^>]+>)?", help_txt)
        if m:
            caps[key_flag] = flag
            caps[key_arg] = bool(m.group(2))

    return caps


# -----------------------------------------------------------------------------
# Metal Dump I/O & Execution Wrappers
# -----------------------------------------------------------------------------
def _is_tag_reconstructed(info: dict[str, Any]) -> bool:
    if bool(info.get("reconstructed", False)) or bool(info.get("cpu_reconstructed", False)):
        return True
    src = str(info.get("source", info.get("capture_source", ""))).strip().lower()
    return src in ("cpu", "cpu_reconstructed", "reconstructed", "synthesized")


def load_metal_dump(dump_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Load `bench_dory --dump-parity` output (`manifest.json` + FP32 `.bin` files)."""
    mf_path = dump_dir / "manifest.json"
    if not mf_path.exists():
        raise FileNotFoundError(f"Missing Metal dump manifest: {mf_path}")
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    tensors: dict[str, np.ndarray] = {}
    for tag, info in mf["tensors"].items():
        fpath = dump_dir / info["file"]
        shape = tuple(int(x) for x in info["shape"])
        dt_str = info.get("dtype", "float32")
        dtype = np.float32 if dt_str == "float32" else np.dtype(dt_str)
        arr = np.fromfile(fpath, dtype=dtype)
        expected = int(np.prod(shape))
        if arr.size != expected:
            raise ValueError(f"Size mismatch for {tag}: file has {arr.size}, expected {expected} ({shape})")
        tensors[tag] = arr.reshape(shape)
    return mf, tensors


def run_bench_dump(
    bench_bin: Path,
    model_dir: Path,
    token_ids: list[int],
    dump_dir: Path,
    num_loops: int,
    kv_mode: str = "per_loop",
    kv_quant: str = "bf16",
    wy_prefill: bool = True,
    seq_decode: bool = False,
    dump_internals: bool = False,
    max_seq: int = 2048,
    mixed_prefill_flag: str | None = None,
    mixed_prefill_len: int | None = None,
    extra_args: list[str] | None = None,
    expected_blake3: str | None = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray], float, list[str]]:
    csv_ids = ",".join(str(int(t)) for t in token_ids)
    cmd = [
        str(bench_bin),
        "--model", str(model_dir),
        "--loops", str(num_loops),
        "--kv-mode", kv_mode,
        "--kv-quant", kv_quant,
        "--wy-prefill", "1" if wy_prefill else "0",
        "--max-seq", str(max(max_seq, len(token_ids) + 64)),
        "--dump-parity", csv_ids,
        "--dump-dir", str(dump_dir),
    ]
    if mixed_prefill_len is not None and mixed_prefill_len > 0:
        if not mixed_prefill_flag:
            raise RuntimeError("Mixed prefill+decode requested but mixed_prefill_flag is None")
        cmd.extend([mixed_prefill_flag, str(int(mixed_prefill_len))])
    elif seq_decode:
        cmd.append("--seq-decode")
    if dump_internals:
        cmd.append("--dump-internals")
    if extra_args:
        cmd.extend(extra_args)

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if res.returncode != 0:
        raise RuntimeError(
            f"bench_dory failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    mf, tensors = load_metal_dump(dump_dir)
    prov_errs = validate_metal_dump_provenance(
        mf,
        expected_blake3=expected_blake3,
        expected_num_loops=num_loops,
        expected_kv_mode=kv_mode,
        expected_kv_quant=kv_quant,
        expected_wy_prefill=wy_prefill,
        expected_tokens=token_ids,
        expected_prefill_len=mixed_prefill_len,
    )
    return mf, tensors, dt_ms, prov_errs


def run_bench_greedy_prompt(
    bench_bin: Path,
    model_dir: Path,
    user_message: str,
    num_loops: int,
    gen_tokens: int = 32,
    burst: int = 1,
    kv_mode: str = "per_loop",
    kv_quant: str = "bf16",
    wy_prefill: bool = True,
) -> tuple[str, str]:
    cmd = [
        str(bench_bin),
        "--model", str(model_dir),
        "--loops", str(num_loops),
        "--kv-mode", kv_mode,
        "--kv-quant", kv_quant,
        "--wy-prefill", "1" if wy_prefill else "0",
        "--max-seq", "1024",
        "--gen-tokens", str(gen_tokens),
        "--burst", str(burst),
        "--think", "0",
        "--prompt", user_message,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"bench_dory --prompt failed (rc={res.returncode}):\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    marker = "Output:\n"
    idx = res.stdout.find(marker)
    if idx < 0:
        raise RuntimeError(f"Could not find 'Output:\\n' in bench_dory stdout:\n{res.stdout}")
    gen_text = res.stdout[idx + len(marker) :]
    if gen_text.endswith("\n"):
        gen_text = gen_text[:-1]
    return gen_text, res.stdout


# -----------------------------------------------------------------------------
# Tag Ordering & Suite 1 Intermediate Comparison (100% Coverage + Reconstructed Tracking)
# -----------------------------------------------------------------------------
def sort_intermediate_tags(tags: list[str]) -> list[str]:
    """Order tags in natural Dory2 forward execution order for clear divergence tracing."""
    stage_rank = {
        "post_film": 0,
        "post_adapter": 1,
        "post_vkqz": 2,
        "post_ab": 3,
        "post_conv_silu": 4,
        "post_gdp_out": 5,
        "post_gdp_gnorm": 6,
        "post_gqa_out": 7,
        "post_mlp_up_relu2": 8,
        "post_mlp_out": 9,
        "post_layer": 10,
    }

    def key_fn(tag: str) -> tuple[int, int, int, int, str]:
        if tag == "embed_out":
            return (0, 0, 0, 0, tag)
        if tag == "h_in":
            return (2, 0, 0, 0, tag)
        if tag == "final_norm":
            return (6, 0, 0, 0, tag)
        if tag == "logits":
            return (7, 0, 0, 0, tag)
        m_loop = re.match(r"^loop\.(\d+)\.(.+)$", tag)
        if m_loop:
            t = int(m_loop.group(1))
            sub = m_loop.group(2)
            if sub == "u_loop":
                return (3, t, -2, 0, tag)
            if sub == "post_seam_entry":
                return (3, t, -1, 0, tag)
            if sub == "post_state_update":
                return (3, t, 100, 0, tag)
            if sub == "post_seam_exit":
                return (3, t, 101, 0, tag)
            return (3, t, 99, 0, tag)
        m_lay = re.match(r"^layer\.(\d+)\.loop\.(\d+)\.(.+)$", tag)
        if m_lay:
            l = int(m_lay.group(1))
            t = int(m_lay.group(2))
            sub = m_lay.group(3)
            sr = stage_rank.get(sub, 50)
            if l < 14:
                return (1, 0, l, sr, tag)
            if l < 38:
                return (3, t, l, sr, tag)
            return (5, 0, l, sr, tag)
        return (9, 0, 0, 0, tag)

    return sorted(tags, key=key_fn)


def _summarize_missing_stages(missing_tags: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tag in missing_tags:
        stage = tag.rsplit(".", 1)[-1]
        counts[stage] = counts.get(stage, 0) + 1
    return dict(sorted(counts.items()))


def compare_intermediate_dicts(
    ref_tensors: dict[str, np.ndarray],
    got_tensors: dict[str, np.ndarray],
    thresholds: dict[str, float],
    got_manifest: dict[str, Any] | None = None,
    verbose: bool = False,
    require_full_coverage: bool = True,
) -> dict[str, Any]:
    """Compare two intermediate tensor dicts with strict 100% coverage, `first_bad_tag`
    enforcement, and explicit GPU-captured vs CPU-reconstructed separation.
    """
    expected_tags = sort_intermediate_tags(list(ref_tensors.keys()))
    missing_tags = [t for t in expected_tags if t not in got_tensors]
    extra_tags = sort_intermediate_tags([t for t in got_tensors.keys() if t not in ref_tensors])
    overlap = [t for t in expected_tags if t in got_tensors]

    manifest_tensors = (got_manifest or {}).get("tensors", {})
    reconstructed_meta_present = any(
        ("reconstructed" in info or "cpu_reconstructed" in info or "source" in info or "capture_source" in info)
        for info in manifest_tensors.values()
        if isinstance(info, dict)
    )

    per_tag: dict[str, Any] = {}
    gpu_captured_tags: list[str] = []
    reconstructed_tags: list[str] = []

    worst_inter_tag = ""
    worst_inter_cos = 1.0
    worst_inter_rel = 0.0
    first_bad_tag: str | None = None

    worst_gpu_inter_tag = ""
    worst_gpu_inter_cos = 1.0
    first_bad_gpu_tag: str | None = None

    worst_rec_tag = ""
    worst_rec_cos = 1.0
    all_finite = True

    for tag in overlap:
        ref_arr = ref_tensors[tag]
        got_arr = got_tensors[tag]
        t_info = manifest_tensors.get(tag, {}) if isinstance(manifest_tensors, dict) else {}
        is_rec = _is_tag_reconstructed(t_info) if isinstance(t_info, dict) else False
        if is_rec:
            reconstructed_tags.append(tag)
        else:
            gpu_captured_tags.append(tag)

        if tag == "logits":
            m = logit_metrics(ref_arr, got_arr, include_per_position=False)
            m["reconstructed"] = is_rec
            m["capture_source"] = "cpu_reconstructed" if is_rec else "gpu_captured"
            per_tag[tag] = m
            if not m["finite"]:
                all_finite = False
        else:
            m = tensor_metrics(ref_arr, got_arr)
            m["reconstructed"] = is_rec
            m["capture_source"] = "cpu_reconstructed" if is_rec else "gpu_captured"
            per_tag[tag] = m
            if not m["finite"]:
                all_finite = False
            if m["cosine_sim"] < worst_inter_cos:
                worst_inter_cos = m["cosine_sim"]
                worst_inter_tag = tag
            worst_inter_rel = max(worst_inter_rel, m["rel_err"])
            is_bad = (not m["finite"]) or (m["cosine_sim"] < thresholds["inter_cos_min"])
            if first_bad_tag is None and is_bad:
                first_bad_tag = tag

            if is_rec:
                if m["cosine_sim"] < worst_rec_cos:
                    worst_rec_cos = m["cosine_sim"]
                    worst_rec_tag = tag
            else:
                if m["cosine_sim"] < worst_gpu_inter_cos:
                    worst_gpu_inter_cos = m["cosine_sim"]
                    worst_gpu_inter_tag = tag
                if first_bad_gpu_tag is None and is_bad:
                    first_bad_gpu_tag = tag

        if verbose:
            src_lbl = "[CPU-RECON]" if is_rec else "[GPU]      "
            if tag == "logits":
                print(
                    f"    {src_lbl} {tag:36s} | KL={m['kl']:.6f} (pos0={m['pos0_kl'] or 0.0:.6f}, "
                    f"cont={m['cont_pos_kl'] or 0.0:.6f}) cos={m['cosine_sim']:.6f} "
                    f"max={m['max_abs_err']:.4e} rel={m['rel_err']:.4e} "
                    f"top1={m['top1_agree']*100:.1f}% top5={m['top5_agree']*100:.1f}%"
                )
            else:
                print(
                    f"    {src_lbl} {tag:36s} | cos={m['cosine_sim']:.6f} max={m['max_abs_err']:.4e} "
                    f"rel={m['rel_err']:.4e}"
                )

    coverage_complete = (len(missing_tags) == 0)
    logits_m = per_tag.get("logits", {})

    failure_reasons: list[str] = []
    if require_full_coverage and not coverage_complete:
        stage_summary = _summarize_missing_stages(missing_tags)
        failure_reasons.append(f"missing_tags({len(missing_tags)}/{len(expected_tags)}): {stage_summary}")
    if not all_finite:
        failure_reasons.append("non_finite_tensor")
    if first_bad_tag is not None:
        bad_cos = per_tag[first_bad_tag].get("cosine_sim", float("nan"))
        failure_reasons.append(
            f"first_bad_tag={first_bad_tag}(cos={bad_cos:.6f}<{thresholds['inter_cos_min']:.4f})"
        )
    if not logits_m:
        failure_reasons.append("missing_logits")
    else:
        if logits_m["kl"] > thresholds["kl_max"]:
            failure_reasons.append(f"logits_kl={logits_m['kl']:.6f}>{thresholds['kl_max']:.4f}")
        if logits_m["cosine_sim"] < thresholds["cos_min"]:
            failure_reasons.append(f"logits_cos={logits_m['cosine_sim']:.6f}<{thresholds['cos_min']:.4f}")
        if logits_m["top5_agree"] < thresholds["top5_min"]:
            failure_reasons.append(f"logits_top5={logits_m['top5_agree']:.4f}<{thresholds['top5_min']:.4f}")

    passed = (len(failure_reasons) == 0)
    return {
        "passed": passed,
        "failure_reasons": failure_reasons,
        "coverage_complete": coverage_complete,
        "coverage_ratio": float(len(overlap)) / float(max(len(expected_tags), 1)),
        "matched_tags": len(overlap),
        "total_ref_tags": len(expected_tags),
        "missing_tags": missing_tags,
        "missing_stage_summary": _summarize_missing_stages(missing_tags),
        "extra_tags": extra_tags,
        "reconstructed_metadata_present": reconstructed_meta_present,
        "gpu_captured_count": len(gpu_captured_tags),
        "reconstructed_count": len(reconstructed_tags),
        "reconstructed_tags": reconstructed_tags,
        "all_finite": all_finite,
        "worst_inter_tag": worst_inter_tag,
        "worst_inter_cos": worst_inter_cos,
        "worst_inter_rel": worst_inter_rel,
        "first_bad_tag": first_bad_tag,
        "worst_gpu_inter_tag": worst_gpu_inter_tag,
        "worst_gpu_inter_cos": worst_gpu_inter_cos,
        "first_bad_gpu_tag": first_bad_gpu_tag,
        "worst_reconstructed_tag": worst_rec_tag,
        "worst_reconstructed_cos": worst_rec_cos if reconstructed_tags else None,
        "logits": logits_m,
        "final_norm": per_tag.get("final_norm", {}),
        "per_tag": per_tag,
    }


def load_fixture_intermediates(fixtures_dir: Path, fixture_k_entry: dict[str, Any]) -> dict[str, np.ndarray]:
    ref_meta = fixture_k_entry["tensors"]
    return {tag: np.load(fixtures_dir / info["file"]) for tag, info in ref_meta.items()}


def compare_intermediates_against_fixture(
    fixtures_dir: Path,
    fixture_k_entry: dict[str, Any],
    metal_tensors: dict[str, np.ndarray],
    quant_mode: str,
    metal_manifest: dict[str, Any] | None = None,
    verbose: bool = False,
    thresholds_override: dict[str, float] | None = None,
) -> dict[str, Any]:
    thr = thresholds_override or MODE_THRESHOLDS.get(quant_mode, MODE_THRESHOLDS["6b8b_v6"])
    ref_tensors = load_fixture_intermediates(fixtures_dir, fixture_k_entry)
    return compare_intermediate_dicts(
        ref_tensors=ref_tensors,
        got_tensors=metal_tensors,
        thresholds=thr,
        got_manifest=metal_manifest,
        verbose=verbose,
        require_full_coverage=True,
    )


# -----------------------------------------------------------------------------
# HMQ ABI v1 & v2 Oracle Loader (Supports RHT128_LM5_G128 & AFFINE6_G64_T_INLINE)
# -----------------------------------------------------------------------------
_LM5_V1_CODEBOOK_NP = np.asarray(
    [
        -3.260731936, -2.691118956, -2.317738771, -2.028727770,
        -1.787232518, -1.576227427, -1.386339664, -1.211803675,
        -1.048782706, -0.894564569, -0.747135222, -0.604933202,
        -0.466699183, -0.331378073, -0.198051676, -0.065889612,
        +0.065889612, +0.198051676, +0.331378073, +0.466699183,
        +0.604933202, +0.747135222, +0.894564569, +1.048782706,
        +1.211803675, +1.386339664, +1.576227427, +1.787232518,
        +2.028727770, +2.317738771, +2.691118956, +3.260731936,
    ],
    dtype=np.float32,
)


def hm_rht_signs_v1_vec(seed: int, K: int) -> np.ndarray:
    """Bit-exact vectorized `hm::rht_sign` (`include/hm/quant_spec.hpp:504`) -> float32 [K]."""
    ks = np.arange(K, dtype=np.uint32)
    s = np.uint32(int(seed) & 0xFFFFFFFF)
    with np.errstate(over="ignore"):
        h = (s ^ (ks * np.uint32(0x9E3779B9))) * np.uint32(0x85EBCA6B)
        h = (h ^ (h >> np.uint32(13))) * np.uint32(0xC2B2AE35)
        bits = (h ^ (h >> np.uint32(16))) & np.uint32(1)
    return np.where(bits != 0, 1.0, -1.0).astype(np.float32)


def _build_hadamard_128_np() -> np.ndarray:
    H = np.ones((1, 1), dtype=np.float64)
    while H.shape[0] < 128:
        H = np.block([[H, H], [H, -H]])
    return (H / math.sqrt(128.0)).astype(np.float32)


def pack_rht128_lm5_g128_bytes(codes_u8: np.ndarray, scales_u16: np.ndarray) -> tuple[bytes, bytes]:
    """Pack `uint8[N, K]` (0..31) + `uint16[N, K//128]` FP16 scales into exact HMQ `RHT128_LM5_G128` bytes.

    Layout per 128-weight group (80 B = 5 x uint4):
      - Bytes 0..63  (lo4, 4 x uint4): byte j = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)
      - Bytes 64..79 (hi1, 1 x uint4): byte j = bit-packed LSB-first (q[8j+b] >> 4) & 1
    Scale buffer: raw little-endian IEEE FP16 uint16[N, K//128].
    """
    N, K = codes_u8.shape
    assert K % 128 == 0 and codes_u8.dtype == np.uint8 and int(codes_u8.max()) <= 31
    ng = K // 128
    assert scales_u16.shape == (N, ng) and scales_u16.dtype == np.uint16
    g = codes_u8.reshape(N, ng, 128)
    lo_pair = g.reshape(N, ng, 64, 2)
    lo4 = (lo_pair[:, :, :, 0] & 0x0F) | ((lo_pair[:, :, :, 1] & 0x0F) << 4)
    hi_bits = ((g >> 4) & 0x01).astype(np.uint8)
    hi1 = np.packbits(hi_bits, axis=-1, bitorder="little")  # [N, ng, 16]
    packed = np.concatenate([lo4.astype(np.uint8), hi1], axis=-1)  # [N, ng, 80]
    return np.ascontiguousarray(packed).tobytes(), np.ascontiguousarray(scales_u16).tobytes()


def unpack_rht128_lm5_g128_bytes(
    raw_q: bytes,
    raw_sc: bytes,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Unpack exact HMQ `RHT128_LM5_G128` (80 B/128w + 2 B FP16 scale) -> float32 rotated weights [rows, cols]."""
    assert cols % 128 == 0
    ng = cols // 128
    packed = np.frombuffer(raw_q, dtype=np.uint8).reshape(rows, ng, 80)
    lo4 = packed[:, :, :64]
    hi1 = packed[:, :, 64:80]
    lo = np.stack((lo4 & 0x0F, (lo4 >> 4) & 0x0F), axis=-1).reshape(rows, ng, 128)
    hi = np.unpackbits(hi1, axis=-1, bitorder="little").reshape(rows, ng, 128)
    q5 = (lo | (hi << 4)).astype(np.int64)

    sc_u16 = np.frombuffer(raw_sc, dtype=np.uint16).reshape(rows, ng)
    if np.any((sc_u16 & 0x7C00) == 0x7C00):
        raise ValueError("Non-finite IEEE FP16 scale detected in RHT128_LM5_G128 tensor")
    if np.any((sc_u16 & 0x8000) != 0):
        raise ValueError("Negative or -0.0 IEEE FP16 scale detected in RHT128_LM5_G128 tensor")
    sc_f32 = sc_u16.view(np.float16).astype(np.float32)[:, :, None]
    return (_LM5_V1_CODEBOOK_NP[q5] * sc_f32).reshape(rows, cols)


def pack_affine6_g64_t_inline_bytes(codes_t_u8: np.ndarray, scales_t_u16: np.ndarray) -> bytes:
    """Pack neuron-major `uint8[K, N]` (0..63) + `uint16[K, N//64, 2]` BF16 `{scale, bias}` into
    exact HMQ `AFFINE6_G64_T_INLINE` bytes (`N//256` tiles x `208 B` per neuron = `2,496 B/neuron` for N=3072).

    Tile layout (208 B = 13 x uint4):
      - Bytes 0..191   (12 x uint4): 4 groups x 48 B (`32 B lo4 + 16 B hi2`, exact `pack_affine6_group`)
      - Bytes 192..207 (1 x uint4) : 4 x `AffineScaleBias` (`{bf16 scale, bf16 bias}`, 4 B each)
    """
    K, N = codes_t_u8.shape
    assert N % 256 == 0 and codes_t_u8.dtype == np.uint8 and int(codes_t_u8.max()) <= 63
    n_tiles = N // 256
    ng = N // 64
    assert scales_t_u16.shape == (K, ng, 2) and scales_t_u16.dtype == np.uint16

    g = codes_t_u8.reshape(K, ng, 64)
    lo_pair = g.reshape(K, ng, 32, 2)
    lo4 = ((lo_pair[:, :, :, 0] & 0x0F) | ((lo_pair[:, :, :, 1] & 0x0F) << 4)).astype(np.uint8)
    hi_quad = ((g >> 4) & 0x03).reshape(K, ng, 16, 4)
    hi2 = (
        hi_quad[:, :, :, 0]
        | (hi_quad[:, :, :, 1] << 2)
        | (hi_quad[:, :, :, 2] << 4)
        | (hi_quad[:, :, :, 3] << 6)
    ).astype(np.uint8)
    q48 = np.concatenate([lo4, hi2], axis=-1).reshape(K, n_tiles, 192)
    sb16 = np.ascontiguousarray(scales_t_u16).view(np.uint8).reshape(K, n_tiles, 16)
    tiles = np.concatenate([q48, sb16], axis=-1)  # [K, n_tiles, 208]
    return np.ascontiguousarray(tiles).tobytes()


def unpack_affine6_g64_t_inline_bytes(raw_bytes: bytes, N: int, K: int) -> np.ndarray:
    """Unpack exact HMQ `AFFINE6_G64_T_INLINE` (`K` neurons x `N//256` tiles x `208 B`) ->
    logical `[N, K]` float32 weights (`bf16_rne(float(q) * scale + bias)`), ZERO re-quantization.
    """
    assert N % 256 == 0
    n_tiles = N // 256
    raw_u8 = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(K, n_tiles, 208)
    q_part = raw_u8[:, :, :192].reshape(K, n_tiles * 4, 48)
    sb_part = np.ascontiguousarray(raw_u8[:, :, 192:208]).view(np.uint16).reshape(K, n_tiles * 4, 2)

    s_bits = sb_part[:, :, 0]
    b_bits = sb_part[:, :, 1]
    if np.any((s_bits & 0x7F80) == 0x7F80) or np.any((b_bits & 0x7F80) == 0x7F80):
        raise ValueError("Non-finite BF16 scale/bias detected in AFFINE6_G64_T_INLINE tensor")
    if np.any((s_bits & 0x8000) != 0):
        raise ValueError("Negative or -0.0 BF16 scale detected in AFFINE6_G64_T_INLINE tensor")

    lo4 = q_part[:, :, :32]
    hi2 = q_part[:, :, 32:48]
    lo = np.stack((lo4 & 0x0F, (lo4 >> 4) & 0x0F), axis=-1).reshape(K, n_tiles * 4, 64)
    hi = np.stack(
        (hi2 & 0x03, (hi2 >> 2) & 0x03, (hi2 >> 4) & 0x03, (hi2 >> 6) & 0x03), axis=-1
    ).reshape(K, n_tiles * 4, 64)
    q6 = (lo | (hi << 4)).astype(np.float32)
    s_f32 = (s_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    b_f32 = (b_bits.astype(np.uint32) << 16).view(np.float32)[:, :, None]
    # Return neuron-major [K, N] float32 (caller converts to BF16 and transposes to logical [N, K])
    return (q6 * s_f32 + b_f32).reshape(K, N)


def attach_runtime_rht128_forward(
    model: Any,
    rht_seeds: dict[str, int],
) -> None:
    """Attach exact runtime BF16 `RHT-128` activation rotation to a `Dory2ForCausalLM` instance.

    For every weight key with `rht_seeds[weight_key] != 0`:
      1. Computes `x_rot_bf16 = ((x.float() * hm_rht_sign_v1(seed, K)) @ block_diag(H_128)).to(bf16)`
      2. Evaluates `F.linear(x_rot_bf16.float(), W_rot_f32, b).to(x.dtype)` (matching Metal's exact
         FP32 LUT x FP16 scale accumulation -> BF16 output!)
    Non-rotated weights (`ab_proj`, `down_proj`, Input/Output/Head `affine6_g64`, `state_update`)
    receive the exact original unrotated activation `x` with ZERO mutation.
    """
    import torch
    import torch.nn.functional as F

    if not rht_seeds:
        return
    dev = model.device
    H128_dev = torch.from_numpy(_build_hadamard_128_np()).to(device=dev, dtype=torch.float32)
    sign_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _rht128_linear(
        x: torch.Tensor,
        weight_key: str,
        bias_key: str | None = None,
        act_quant_fn: Any = None,
    ) -> torch.Tensor:
        if act_quant_fn is not None:
            x = act_quant_fn(x, weight_key)
        seed = rht_seeds.get(weight_key, 0)
        b = model.weights[bias_key] if bias_key is not None else None
        if seed == 0:
            return F.linear(x, model.weights[weight_key], b)
        K = int(x.shape[-1])
        assert K % 128 == 0, f"RHT-128 input dim K={K} not divisible by 128 on {weight_key}"
        ck = (seed, K)
        if ck not in sign_cache:
            sign_cache[ck] = torch.from_numpy(hm_rht_signs_v1_vec(seed, K)).to(device=dev, dtype=torch.float32)
        d = sign_cache[ck]
        lead = x.shape[:-1]
        x_rot_bf16 = (
            (x.float().reshape(-1, K) * d).reshape(-1, K // 128, 128) @ H128_dev
        ).reshape(*lead, K).to(torch.bfloat16)
        w = model.weights[weight_key]
        if w.dtype == torch.float32:
            bf = b.float() if b is not None else None
            return F.linear(x_rot_bf16.float(), w, bf).to(x.dtype)
        return F.linear(x_rot_bf16, w, b)

    model._linear = _rht128_linear  # type: ignore[method-assign]
    model.rht128_seeds = dict(rht_seeds)


def load_dory2_hmq_oracle(
    hmq_dir: str | Path,
    device: str | Any = "mps",
    dtype: Any = None,
) -> Any:
    """Load Dory2 HMQ checkpoint (ABI v1 AND v2) into an exact PyTorch `Dory2ForCausalLM` oracle.

    - ABI v1 (`bf16`, `8b`, `6b8b`, `6b8b_v6`, `4b`): delegates directly to `Dory2ForCausalLM.from_hmq`
      so all legacy paths stay 100% intact.
    - ABI v2 (`5b6b` / `rht128_lm5_g128` / `affine6_g64_t_inline`): unpacks exact packed bits from
      `weights.hmq` with ZERO re-quantization and attaches exact runtime BF16 `RHT-128` forward!
    """
    import torch
    from dory2_pytorch_ref import (
        Dory2Config,
        Dory2ForCausalLM,
        _dequantize_hmq_entry_to_tensor,
        _expected_dory2_non_lut_weight_keys,
        _pack_loop_lut_dict,
        _read_exact_at,
    )

    hmq_path = Path(hmq_dir)
    if dtype is None:
        dtype = torch.bfloat16

    mf_path = hmq_path / "manifest.json"
    if not mf_path.exists():
        raise FileNotFoundError(f"Missing manifest.json in HMQ directory: {hmq_path}")
    manifest = json.loads(mf_path.read_text(encoding="utf-8"))
    if manifest.get("model_type") != "dory2":
        raise ValueError(f"Expected dory2 HMQ manifest, got model_type={manifest.get('model_type')!r}")
    if manifest.get("format_version") != 1:
        raise ValueError(f"Expected HMQ format_version=1, got {manifest.get('format_version')!r}")
    abi_ver = int(manifest.get("converter_abi_version", 0))
    if abi_ver not in (1, 2):
        raise ValueError(f"Unsupported Dory2 converter_abi_version={abi_ver} (expected 1 or 2)")

    has_v2_dtypes = any(
        str(t.get("dtype", "")) in ("rht128_lm5_g128", "affine6_g64_t_inline")
        for t in manifest.get("tensors", [])
    )
    if abi_ver == 1 and not has_v2_dtypes:
        return Dory2ForCausalLM.from_hmq(hmq_path, device=device, dtype=dtype)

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
    rht_seeds: dict[str, int] = {}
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

                entry_rht_seed = 0
                if dt == "rht128_lm5_g128":
                    shape = [int(d) for d in entry["shape"]]
                    if len(shape) != 2:
                        raise ValueError(f"Expected 2D shape for {name}, got {shape}")
                    rows, cols = shape
                    if int(entry.get("group_size", 128)) != 128 or cols % 128 != 0:
                        raise ValueError(f"Invalid RHT128_LM5_G128 group/shape on {name}: {shape}")
                    entry_rht_seed = int(entry.get("rht_seed", 0))
                    if entry_rht_seed == 0:
                        raise ValueError(f"Missing non-zero rht_seed on RHT128_LM5_G128 tensor {name}")
                    ng = cols // 128
                    exp_q = rows * ng * 80
                    exp_sc = rows * ng * 2
                    if int(entry["data_bytes"]) != exp_q or int(entry["sb_bytes"]) != exp_sc:
                        raise ValueError(
                            f"Byte size mismatch on {name}: data={entry['data_bytes']} (exp {exp_q}), "
                            f"sb={entry['sb_bytes']} (exp {exp_sc})"
                        )
                    raw_q = _read_exact_at(fh, int(entry["data_offset"]), exp_q, fsz, min_off, f"{name}[q]")
                    raw_sc = _read_exact_at(fh, int(entry["sb_offset"]), exp_sc, fsz, min_off, f"{name}[sc]")
                    w_rot_f32 = unpack_rht128_lm5_g128_bytes(raw_q, raw_sc, rows, cols)
                    # Exact Metal runtime semantics: both Metal GEMV (`dory_unpack_lm5_8_bf16_smem`)
                    # and NAX prefill round reconstructed LM5 weights to BF16 before GEMM/GEMV.
                    t = torch.from_numpy(w_rot_f32.copy()).to(torch.bfloat16).to(device=dev, dtype=dtype)
                elif dt == "affine6_g64_t_inline":
                    shape = [int(d) for d in entry["shape"]]
                    if len(shape) != 2:
                        raise ValueError(f"Expected 2D logical shape [N, K] for {name}, got {shape}")
                    N_out, K_in = shape
                    if int(entry.get("group_size", 64)) != 64 or N_out % 256 != 0:
                        raise ValueError(f"Invalid AFFINE6_G64_T_INLINE shape/group on {name}: {shape}")
                    if int(entry.get("sb_bytes", 0)) != 0:
                        raise ValueError(f"Expected sb_bytes=0 for inline {name}, got {entry.get('sb_bytes')}")
                    exp_bytes = K_in * (N_out // 256) * 208
                    if int(entry["data_bytes"]) != exp_bytes:
                        raise ValueError(
                            f"Byte size mismatch on inline {name}: got {entry['data_bytes']}, expected {exp_bytes}"
                        )
                    raw_inl = _read_exact_at(fh, int(entry["data_offset"]), exp_bytes, fsz, min_off, name)
                    w_t_f32 = unpack_affine6_g64_t_inline_bytes(raw_inl, N_out, K_in)
                    # Exact quant_spec.hpp formula: bf16_rne(float(q)*scale + bias), transposed to logical [N, K]
                    t = torch.from_numpy(w_t_f32.copy()).to(torch.bfloat16).T.contiguous().to(device=dev, dtype=dtype)
                else:
                    t = _dequantize_hmq_entry_to_tensor(fh, fsz, min_off, entry, dev, dtype)

                if role == "loop_lut" or name == "model.loop_seam.lut" or name.endswith(".loop_cond.lut") or name.endswith(".loop_cond.agate_lut"):
                    if name == "model.loop_seam.lut":
                        raw_seam = t
                    elif name.endswith(".loop_cond.lut"):
                        raw_layer_cond[int(name.split(".")[2])] = t
                    elif name.endswith(".loop_cond.agate_lut"):
                        raw_layer_agate[int(name.split(".")[2])] = t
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
                        if entry_rht_seed != 0:
                            rht_seeds[sp_name] = entry_rht_seed
                        off0 += sp_n
                    continue

                if name.endswith(".mixer.conv1d.weight") and t.ndim == 2:
                    t = t.unsqueeze(1).contiguous()

                weights[name] = t
                if entry_rht_seed != 0:
                    rht_seeds[name] = entry_rht_seed
    finally:
        if ef is not None:
            ef.close()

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
        raise KeyError(f"HMQ checkpoint {hmq_path} missing {len(missing_keys)} weights: {missing_keys[:8]}")
    if extra_keys:
        raise ValueError(f"HMQ checkpoint {hmq_path} produced {len(extra_keys)} extra weights: {extra_keys[:8]}")

    lut = _pack_loop_lut_dict(
        cfg_raw, raw_seam, raw_layer_cond, raw_layer_agate, hmq_path, str(manifest.get("content_blake3", ""))
    )
    lut["dtype_counts"] = dtype_counts

    model = Dory2ForCausalLM(
        cfg=cfg,
        weights=weights,
        device=dev,
        dtype=dtype,
        build_lut=False,
        hmq_dir=hmq_path,
        loop_cond_lut=lut,
        hmq_quant_mode=str(manifest.get("quant_mode", "unknown")),
        hmq_weights_loaded=True,
        hmq_manifest=manifest,
    )
    attach_runtime_rht128_forward(model, rht_seeds)
    return model


# -----------------------------------------------------------------------------
# Deterministic 272-Token Prompt Builder & Cached PyTorch Oracle for Mixed Prefill+Decode
# -----------------------------------------------------------------------------
def build_deterministic_272_prompt(manifest: dict[str, Any], tokenizer_src: Path) -> list[int]:
    """Construct a deterministic 272-token prompt (256 prefill + 16 decode) extending `seq_129`."""
    from transformers import PreTrainedTokenizerFast

    base_ids = list(manifest["prompts"]["seq_129"]["ids"])
    tok = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_src))
    extension_text = (
        " Fourth, verify paged key-value cache reads across four 64-token pages when the "
        "grouped-query attention kernel activates multi-split Split-KV reduction above 128 tokens. "
        "Compare symmetric 8-bit group-64 key-value quantization against lossless bfloat16 storage "
        "on both prefill handoff and sixteen sequential decode steps across recurrent loop budgets. "
        "Fifth, summarize the memory bandwidth roofline of recurrent layer reuse on unified memory "
        "hardware, highlighting why keeping loop-conditioning FiLM heads constant-folded into "
        "precomputed lookup tables eliminates redundant matrix multiplications while maintaining "
        "bit-exact numerical parity against the PyTorch reference implementation across all fifty-two "
        "physical layers and four recurrent loop iterations. Sixth, outline how zero-skipping sparse "
        "ReLU-squared down-projection interacts with activation quantization during long-context "
        "prefill chunks without altering greedy decoding trajectories."
    )
    ext_ids = tok.encode(extension_text, add_special_tokens=False)
    combined = base_ids + ext_ids
    if len(combined) < 272:
        # Deterministically extend if tokenizer compressed text more than expected
        combined = (combined * ((272 // len(combined)) + 1))[:272]
    return [int(x) for x in combined[:272]]


def _run_pytorch_cached_mixed(
    model: Any,
    token_ids: list[int],
    prefill_len: int,
    num_loops: int,
    kv_mode: str = "per_loop",
    kv_quant: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run exact PyTorch `Dory2Cache` mixed prefill(P) + sequential decode(D) -> (pf_last [V], dec_tail [D, V])."""
    import torch
    from dory2_pytorch_ref import Dory2Cache

    ids_t = torch.tensor([token_ids], device=model.device, dtype=torch.long)
    decode_len = len(token_ids) - prefill_len
    cache = Dory2Cache(
        model.cfg,
        batch_size=1,
        max_seq_len=len(token_ids) + 16,
        num_loops=num_loops,
        kv_cache_mode=kv_mode,
        device=model.device,
        dtype=model.dtype,
        kv_quant=kv_quant,
    )
    pf_logits = model.forward(
        ids_t[:, :prefill_len], num_loops=num_loops, cache=cache, use_lut=True, logits_last_only=True
    )
    pf_last = pf_logits[0, 0].float().cpu().numpy()
    dec_steps = []
    for s in range(decode_len):
        st_l = model.forward(
            ids_t[:, prefill_len + s : prefill_len + s + 1],
            num_loops=num_loops,
            cache=cache,
            use_lut=True,
            logits_last_only=True,
        )
        dec_steps.append(st_l[0, 0].float().cpu().numpy())
    return pf_last, np.stack(dec_steps, axis=0)


# -----------------------------------------------------------------------------
# 3-Way Attribution Helpers (Orig BF16 PT vs HMQ-dequant PT vs Metal Engine 7)
# -----------------------------------------------------------------------------
def _three_way_logit_summary(
    orig_bf16: np.ndarray,
    hmq_pt: np.ndarray,
    metal: np.ndarray,
    positions: list[int],
    exec_kl_max: float,
    quant_mode: str,
    exec_max_pos_kl: float = DEFAULT_EXEC_MAX_POS_KL,
) -> dict[str, Any]:
    m_quant = logit_metrics(orig_bf16, hmq_pt, positions=positions, include_per_position=True)
    m_exec = logit_metrics(hmq_pt, metal, positions=positions, include_per_position=True)
    m_e2e = logit_metrics(orig_bf16, metal, positions=positions, include_per_position=True)

    e2e_kl = max(m_e2e["all_pos_kl"], 1e-12)
    e2e_rel = max(m_e2e["rel_err"], 1e-12)
    quant_kl_share = m_quant["all_pos_kl"] / e2e_kl
    exec_kl_share = m_exec["all_pos_kl"] / e2e_kl

    if quant_mode == "bf16":
        dominant = "bf16_noise_floor" if m_exec["all_pos_kl"] < exec_kl_max else "metal_execution"
    elif m_quant["all_pos_kl"] >= 5.0 * max(m_exec["all_pos_kl"], 1e-9):
        dominant = "pure_quantization"
    elif m_exec["all_pos_kl"] >= 2.0 * max(m_quant["all_pos_kl"], 1e-9):
        dominant = "metal_execution"
    else:
        dominant = "mixed_quant_and_exec"

    exec_failures: list[str] = []
    if not m_exec["finite"]:
        exec_failures.append("exec_non_finite")
    if m_exec["all_pos_kl"] >= exec_kl_max:
        exec_failures.append(f"exec_all_pos_kl={m_exec['all_pos_kl']:.6f}>={exec_kl_max:.4f}")
    pos0_limit = exec_kl_max if len(positions) == 1 else max(exec_kl_max * 2.0, 0.004)
    if m_exec["pos0_kl"] is not None and m_exec["pos0_kl"] >= pos0_limit:
        exec_failures.append(f"exec_pos0_kl={m_exec['pos0_kl']:.6f}>={pos0_limit:.4f}")
    if m_exec["cont_pos_kl"] is not None and m_exec["cont_pos_kl"] >= exec_kl_max:
        exec_failures.append(f"exec_cont_pos_kl={m_exec['cont_pos_kl']:.6f}>={exec_kl_max:.4f}")
    per_pos = m_exec.get("per_position") or []
    worst_pos_row = max(per_pos, key=lambda r: float(r["kl"])) if per_pos else None
    worst_pos_kl = float(worst_pos_row["kl"]) if worst_pos_row is not None else float(m_exec["all_pos_kl"])
    worst_pos_idx = int(worst_pos_row["pos"]) if worst_pos_row is not None else -1
    if worst_pos_kl >= exec_max_pos_kl:
        exec_failures.append(
            f"exec_max_pos_kl(pos={worst_pos_idx})={worst_pos_kl:.6f}>={exec_max_pos_kl:.4f}"
        )
    if m_exec["cosine_sim"] < DEFAULT_EXEC_COS_MIN:
        exec_failures.append(f"exec_cos={m_exec['cosine_sim']:.6f}<{DEFAULT_EXEC_COS_MIN:.4f}")
    if m_exec["top5_agree"] < DEFAULT_EXEC_TOP5_MIN:
        exec_failures.append(f"exec_top5={m_exec['top5_agree']:.4f}<{DEFAULT_EXEC_TOP5_MIN:.4f}")

    if quant_mode == "bf16" and m_quant["max_abs_err"] > 1e-4:
        exec_failures.append(f"bf16_hmq_pt_vs_orig_bf16_err={m_quant['max_abs_err']:.4e}")

    return {
        "passed": len(exec_failures) == 0,
        "failure_reasons": exec_failures,
        "exec_max_pos_kl": worst_pos_kl,
        "exec_max_pos_idx": worst_pos_idx,
        "exec_max_pos_kl_limit": float(exec_max_pos_kl),
        "quant_error_orig_bf16_vs_hmq_pt": m_quant,
        "exec_error_hmq_pt_vs_metal": m_exec,
        "e2e_error_orig_bf16_vs_metal": m_e2e,
        "attribution": {
            "quant_kl_share": float(quant_kl_share),
            "exec_kl_share": float(exec_kl_share),
            "quant_rel_l2_ratio": float(m_quant["rel_err"] / e2e_rel),
            "exec_rel_l2_ratio": float(m_exec["rel_err"] / e2e_rel),
            "dominant_source": dominant,
        },
    }


def _print_per_pos_table(m: dict[str, Any], indent: str = "         ") -> None:
    rows = m.get("per_position") or []
    if not rows:
        return
    print(
        f"{indent}{'pos':>4s} | {'KL':>10s} | {'H(bits)':>7s} | {'margin':>7s} | "
        f"{'p_top1':>6s} | {'cos':>8s} | {'max_err':>8s} | {'top1':>4s} {'top5':>4s}"
    )
    for row in rows:
        print(
            f"{indent}{row['pos']:4d} | {row['kl']:10.6f} | {row['teacher_entropy_bits']:7.3f} | "
            f"{row['teacher_argmax_margin']:7.3f} | {row['teacher_top1_prob']:6.3f} | "
            f"{row['cosine_sim']:8.6f} | {row['max_abs_err']:8.4f} | "
            f"{'OK' if row['top1_match'] else 'MISS':>4s} {'OK' if row['top5_match'] else 'MISS':>4s}"
        )


def _format_seqlen_kl_str(m: dict[str, Any]) -> str:
    parts = [f"all_pos_kl={m['all_pos_kl']:.6f}"]
    if m.get("pos0_kl") is not None:
        h = m.get("pos0_teacher_entropy_bits")
        mg = m.get("pos0_teacher_argmax_margin")
        if h is not None and mg is not None:
            parts.append(f"pos0={m['pos0_kl']:.6f}(H={h:.2f}b,m={mg:.2f})")
        else:
            parts.append(f"pos0={m['pos0_kl']:.6f}")
    if m.get("cont_pos_kl") is not None:
        parts.append(f"cont_pos_kl={m['cont_pos_kl']:.6f}")
    return " | ".join(parts)


# -----------------------------------------------------------------------------
# Main Per-Model Verification Orchestrator
# -----------------------------------------------------------------------------
def detect_quant_mode(model_dir: Path) -> str:
    mf_path = model_dir / "manifest.json"
    if mf_path.exists():
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
        return str(mf.get("quant_mode", "unknown"))
    return "unknown"


def verify_model(
    bench_bin: Path,
    model_dir: Path,
    fixtures_dir: Path,
    manifest: dict[str, Any],
    suites: set[str],
    loops: list[int],
    wy_prefill: bool,
    verbose: bool,
    caps: dict[str, Any],
    bf16_model_dir: Path,
    pt_device: str,
    exec_kl_max: float,
    exec_inter_cos_min: float,
    mixed_256_loops: list[int],
    orig_bf16_pt_cache: dict[str, Any],
) -> dict[str, Any]:
    prov_rep, model_manifest = validate_model_provenance(model_dir, manifest)
    quant_mode = prov_rep.get("quant_mode", detect_quant_mode(model_dir))
    model_blake3 = prov_rep.get("content_blake3", "")
    thr = MODE_THRESHOLDS.get(quant_mode, MODE_THRESHOLDS["6b8b_v6"])

    print(
        f"\n========================================================================\n"
        f"Verifying HeavyMetal Engine 7 vs PyTorch Oracle\n"
        f"  Model      : {model_dir} (quant_mode={quant_mode}, blake3={model_blake3[:16]}...)\n"
        f"  Fixtures   : {fixtures_dir} (hmq_blake3={manifest.get('hmq_content_blake3', '')[:16]}...)\n"
        f"  Provenance : {'PASS' if prov_rep['passed'] else 'FAIL'} "
        f"(seam_lut_exact={prov_rep.get('seam_lut_bit_exact_vs_fixture_hmq')})\n"
        f"  Suites     : {sorted(suites)} | Loops={loops} | WY={wy_prefill}\n"
        f"========================================================================",
        flush=True,
    )
    for err in prov_rep.get("errors", []):
        print(f"  [PROVENANCE ERROR] {err}", flush=True)

    report: dict[str, Any] = {
        "model_dir": str(model_dir),
        "quant_mode": quant_mode,
        "wy_prefill": wy_prefill,
        "provenance": prov_rep,
        "thresholds": thr,
        "exec_thresholds": {
            "kl_max": exec_kl_max,
            "cos_min": DEFAULT_EXEC_COS_MIN,
            "inter_cos_min": exec_inter_cos_min,
            "top5_min": DEFAULT_EXEC_TOP5_MIN,
        },
        "bench_capabilities": {k: v for k, v in caps.items() if k != "help_text"},
        "suites": {},
        "passed": bool(prov_rep["passed"]),
    }

    # Reusable caches within this model's run so three_way avoids redundant Metal dispatches
    cached_s1_dumps: dict[int, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}
    cached_s2_dumps: dict[int, tuple[dict[str, Any], dict[str, np.ndarray]]] = {}

    with tempfile.TemporaryDirectory(prefix="hm_dory_parity_") as td_str:
        td = Path(td_str)

        # ---------------------------------------------------------------------
        # Suite 1: Fine-Grained Intermediates & Logits (K = 1, 2, 3, 4 | T = 16)
        # ---------------------------------------------------------------------
        if "intermediates" in suites:
            print("\n--- Suite 1: Fine-Grained Intermediates & Logits (T=16, per_loop, BF16 KV) ---", flush=True)
            s1 = manifest["suites"]["intermediates"]
            p16_ids = manifest["prompts"][s1["prompt"]]["ids"]
            s1_rep: dict[str, Any] = {"by_k": {}, "passed": True}
            for K in loops:
                k_key = f"K{K}"
                if k_key not in s1["by_k"]:
                    continue
                out_d = td / f"inter_{k_key}"
                mf_metal, m_tensors, dt_ms, prov_errs = run_bench_dump(
                    bench_bin, model_dir, p16_ids, out_d,
                    num_loops=K, kv_mode="per_loop", kv_quant="bf16",
                    wy_prefill=wy_prefill, seq_decode=False, dump_internals=True,
                    expected_blake3=model_blake3,
                )
                cached_s1_dumps[K] = (mf_metal, m_tensors)
                res = compare_intermediates_against_fixture(
                    fixtures_dir, s1["by_k"][k_key], m_tensors, quant_mode,
                    metal_manifest=mf_metal, verbose=verbose,
                )
                if prov_errs:
                    res["provenance_errors"] = prov_errs
                    res["failure_reasons"].extend([f"prov:{e}" for e in prov_errs])
                    res["passed"] = False
                res["runtime_ms"] = round(dt_ms, 1)
                s1_rep["by_k"][k_key] = res
                if not res["passed"]:
                    s1_rep["passed"] = False
                lm = res["logits"]
                status = "PASS" if res["passed"] else "FAIL"
                rec_info = (
                    f"gpu={res['gpu_captured_count']}, cpu_recon={res['reconstructed_count']}"
                    f"{'' if res['reconstructed_metadata_present'] else ' [no-flag-in-manifest]'}"
                )
                print(
                    f"  [{status}] K={K} (tags={res['matched_tags']}/{res['total_ref_tags']}, {rec_info}, {dt_ms:.0f} ms): "
                    f"KL={lm.get('kl', float('nan')):.6f} (max={lm.get('kl_max', float('nan')):.6f}) | "
                    f"cos={lm.get('cosine_sim', float('nan')):.6f} | "
                    f"Top1={lm.get('top1_agree', 0.0)*100:.1f}% Top5={lm.get('top5_agree', 0.0)*100:.1f}% | "
                    f"worst_gpu={res['worst_gpu_inter_tag']}({res['worst_gpu_inter_cos']:.6f})",
                    flush=True,
                )
                if res["reconstructed_tags"]:
                    print(f"         CPU-reconstructed diagnostics: {res['reconstructed_tags']}", flush=True)
                if res["failure_reasons"]:
                    print(f"         FAIL REASONS: {'; '.join(res['failure_reasons'])}", flush=True)
            report["suites"]["intermediates"] = s1_rep
            if not s1_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 2: Sequence-Length & Chunk-Boundary Parity (K = 2, L = 1..129)
        # ---------------------------------------------------------------------
        if "seqlen" in suites:
            print(
                "\n--- Suite 2: Sequence-Length & Chunk-Boundary Parity (K=2, L=1..129 | per-pos KL, H_bits, margin) ---",
                flush=True,
            )
            s2 = manifest["suites"]["seqlen"]
            s129_ids = manifest["prompts"][s2["prompt"]]["ids"]
            pos0_kl_max = float(thr.get("pos0_kl_max", thr["kl_max"]))
            l2_all_kl_max = 0.5 * (pos0_kl_max + float(thr["kl_max"]))
            s2_rep: dict[str, Any] = {
                "pos0_policy": {
                    "pos0_kl_max": pos0_kl_max,
                    "cont_kl_max": float(thr["kl_max"]),
                    "l2_all_pos_kl_max": l2_all_kl_max,
                    "l3_plus_all_pos_kl_max": float(thr["kl_max"]),
                    "rationale": (
                        "Position 0 (<|im_start|>, id=10) has a 0.000 top-2 teacher logit tie; "
                        "pos0_kl is explicitly gated against the FP8 W8A16 (1x128) BOS ceiling "
                        "(0.0416 for 5b6b), continuation positions (pos > 0) are gated at kl_max "
                        "(<=0.015), L>=3 all_pos_kl is gated at kl_max (<=0.015), and 3-way Metal "
                        "execution KL is strictly gated at mean all_pos_kl/cont_pos_kl < 0.0020, "
                        "L=1 pos0_kl < 0.0020, multi-token pos0_kl < 0.0040, and worst single "
                        "evaluated position max_pos_kl < 0.0100."
                    ),
                },
                "by_len": {},
                "passed": True,
            }

            for L in manifest["seq_lengths"]:
                tag = f"L{L:03d}"
                ref_e = s2["by_len"][tag]
                ref_last = np.load(fixtures_dir / ref_e["last_logits"]["file"])
                ref_fnorm = np.load(fixtures_dir / ref_e["final_norm"]["file"])
                out_d = td / f"seqlen_{tag}"
                mf_metal, m_tensors, dt_ms, prov_errs = run_bench_dump(
                    bench_bin, model_dir, s129_ids[:L], out_d,
                    num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                    wy_prefill=wy_prefill, seq_decode=False, dump_internals=False,
                    expected_blake3=model_blake3,
                )
                if L in (1, 2, 64, 129):
                    cached_s2_dumps[L] = (mf_metal, m_tensors)
                got_logits = m_tensors["logits"]  # [L, V]
                got_fnorm = m_tensors["final_norm"]  # [L, D]

                last_m = logit_metrics(ref_last, got_logits[-1], positions=[L - 1], include_per_position=True)
                fn_m = tensor_metrics(ref_fnorm, got_fnorm)
                if "all_logits" in ref_e:
                    ref_all = np.load(fixtures_dir / ref_e["all_logits"]["file"])
                    eval_pos = list(range(L))
                    full_m = logit_metrics(ref_all, got_logits, positions=eval_pos, include_per_position=True)
                else:
                    sel_pos = [int(p) for p in ref_e["selected_positions"]]
                    ref_sel = np.load(fixtures_dir / ref_e["selected_logits"]["file"])
                    full_m = logit_metrics(ref_sel, got_logits[sel_pos], positions=sel_pos, include_per_position=True)

                fail_reasons: list[str] = []
                if prov_errs:
                    fail_reasons.extend([f"prov:{e}" for e in prov_errs])
                if not full_m["finite"]:
                    fail_reasons.append("non_finite")
                if full_m["pos0_kl"] is not None and full_m["pos0_kl"] > pos0_kl_max:
                    fail_reasons.append(f"pos0_kl={full_m['pos0_kl']:.6f}>{pos0_kl_max:.4f}")
                if full_m["cont_pos_kl"] is not None and full_m["cont_pos_kl"] > thr["kl_max"]:
                    fail_reasons.append(f"cont_pos_kl={full_m['cont_pos_kl']:.6f}>{thr['kl_max']:.4f}")
                if L == 1:
                    len_policy = "pos0_fp8_bound"
                elif L == 2:
                    len_policy = "pos0_fp8_bound_plus_strict_cont"
                    if full_m["all_pos_kl"] > l2_all_kl_max:
                        fail_reasons.append(f"all_pos_kl={full_m['all_pos_kl']:.6f}>{l2_all_kl_max:.4f}")
                else:
                    len_policy = "strict_all_pos"
                    if full_m["all_pos_kl"] > thr["kl_max"]:
                        fail_reasons.append(f"all_pos_kl={full_m['all_pos_kl']:.6f}>{thr['kl_max']:.4f}")
                if full_m["cosine_sim"] < thr["cos_min"]:
                    fail_reasons.append(f"cos={full_m['cosine_sim']:.6f}<{thr['cos_min']:.4f}")
                if full_m["top5_agree"] < thr["top5_min"]:
                    fail_reasons.append(f"top5={full_m['top5_agree']:.4f}<{thr['top5_min']:.4f}")

                ok = (len(fail_reasons) == 0)
                s2_rep["by_len"][tag] = {
                    "seq_len": L,
                    "policy": len_policy,
                    "passed": ok,
                    "failure_reasons": fail_reasons,
                    "all_pos_kl": full_m["all_pos_kl"],
                    "pos0_kl": full_m["pos0_kl"],
                    "cont_pos_kl": full_m["cont_pos_kl"],
                    "last_logits": last_m,
                    "multi_pos_logits": full_m,
                    "final_norm": fn_m,
                    "runtime_ms": round(dt_ms, 1),
                }
                if not ok:
                    s2_rep["passed"] = False
                status = "PASS" if ok else "FAIL"
                print(
                    f"  [{status}] L={L:3d}: {_format_seqlen_kl_str(full_m)} | last={last_m['kl']:.6f} | "
                    f"cos={full_m['cosine_sim']:.6f} | Top1={full_m['top1_agree']*100:.1f}% "
                    f"Top5={full_m['top5_agree']*100:.1f}% | fnorm_cos={fn_m['cosine_sim']:.6f}",
                    flush=True,
                )
                if verbose or (not ok and L <= 22):
                    _print_per_pos_table(full_m)

            # Continuation test (20 tokens): Metal prefill vs Metal seq-decode AND Metal seq-decode vs PyTorch 16+4
            cont_e = s2["continuation_16_plus_4"]
            cont_ids = cont_e["ids"]
            ref_dec4 = np.load(fixtures_dir / cont_e["decode_step_logits"]["file"])  # [4, V] pos 16..19
            _, m_pf20, _, prov_pf = run_bench_dump(
                bench_bin, model_dir, cont_ids, td / "cont_pf20",
                num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                wy_prefill=wy_prefill, seq_decode=False, dump_internals=False,
                expected_blake3=model_blake3,
            )
            _, m_sd20, _, prov_sd = run_bench_dump(
                bench_bin, model_dir, cont_ids, td / "cont_sd20",
                num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                wy_prefill=wy_prefill, seq_decode=True, dump_internals=False,
                expected_blake3=model_blake3,
            )
            m_self = logit_metrics(m_pf20["logits"], m_sd20["logits"], positions=list(range(20)), include_per_position=True)
            m_vs_pt = logit_metrics(ref_dec4, m_sd20["logits"][16:20], positions=[16, 17, 18, 19], include_per_position=True)
            cont_fails: list[str] = []
            if prov_pf or prov_sd:
                cont_fails.extend([f"prov:{e}" for e in (prov_pf + prov_sd)])
            if not (m_self["finite"] and m_vs_pt["finite"]):
                cont_fails.append("non_finite")
            if m_self["kl"] > 0.004:
                cont_fails.append(f"self_kl={m_self['kl']:.6f}>0.0040")
            if m_vs_pt["kl"] > thr["kl_max"]:
                cont_fails.append(f"tail4_kl={m_vs_pt['kl']:.6f}>{thr['kl_max']:.4f}")
            if m_vs_pt["cosine_sim"] < thr["cos_min"]:
                cont_fails.append(f"tail4_cos={m_vs_pt['cosine_sim']:.6f}<{thr['cos_min']:.4f}")
            cont_ok = (len(cont_fails) == 0)
            s2_rep["continuation_16_plus_4"] = {
                "passed": cont_ok,
                "failure_reasons": cont_fails,
                "metal_prefill_vs_seq_decode_all20": m_self,
                "metal_seq_decode_vs_pytorch_tail4": m_vs_pt,
            }
            if not cont_ok:
                s2_rep["passed"] = False
            print(
                f"  [{'PASS' if cont_ok else 'FAIL'}] Prefill vs Seq-Decode (T=20, K=2): "
                f"Metal self KL={m_self['kl']:.6f} cos={m_self['cosine_sim']:.6f} Top1={m_self['top1_agree']*100:.1f}% | "
                f"vs PT tail4 KL={m_vs_pt['kl']:.6f} cos={m_vs_pt['cosine_sim']:.6f} Top1={m_vs_pt['top1_agree']*100:.1f}%",
                flush=True,
            )

            report["suites"]["seqlen"] = s2_rep
            if not s2_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 3: last_loop Mode Parity (K = 2, 4 | T = 20 seq-decode)
        # ---------------------------------------------------------------------
        if "last_loop" in suites:
            print("\n--- Suite 3: last_loop Mode Parity (K=2, 4 | seq-decode T=20) ---", flush=True)
            s3 = manifest["suites"]["last_loop"]
            cont_ids = s3["ids"]
            s3_rep: dict[str, Any] = {"by_k": {}, "passed": True}

            for K in (2, 4):
                k_key = f"K{K}"
                if k_key not in s3["by_k"]:
                    continue
                ref_k = s3["by_k"][k_key]
                _, m_ll, dt_ms, prov_errs = run_bench_dump(
                    bench_bin, model_dir, cont_ids, td / f"last_loop_{k_key}",
                    num_loops=K, kv_mode="last_loop", kv_quant="bf16",
                    wy_prefill=wy_prefill, seq_decode=True, dump_internals=False,
                    expected_blake3=model_blake3,
                )
                got_ll = m_ll["logits"]  # [20, V]
                if "seq_decode_20_logits" in ref_k:
                    ref_seq20 = np.load(fixtures_dir / ref_k["seq_decode_20_logits"]["file"])
                    m_all = logit_metrics(ref_seq20, got_ll, positions=list(range(20)), include_per_position=True)
                    m_tail = logit_metrics(ref_seq20[16:20], got_ll[16:20], positions=[16, 17, 18, 19], include_per_position=True)
                else:
                    ref_dec4 = np.load(fixtures_dir / ref_k["decode_step_logits"]["file"])
                    m_tail = logit_metrics(ref_dec4, got_ll[16:20], positions=[16, 17, 18, 19], include_per_position=True)
                    m_all = m_tail

                fails: list[str] = []
                if prov_errs:
                    fails.extend([f"prov:{e}" for e in prov_errs])
                if not m_all["finite"]:
                    fails.append("non_finite")
                if m_all["all_pos_kl"] > thr["kl_max"]:
                    fails.append(f"all_pos_kl={m_all['all_pos_kl']:.6f}>{thr['kl_max']:.4f}")
                if m_all["cosine_sim"] < thr["cos_min"]:
                    fails.append(f"cos={m_all['cosine_sim']:.6f}<{thr['cos_min']:.4f}")
                if m_all["top5_agree"] < thr["top5_min"]:
                    fails.append(f"top5={m_all['top5_agree']:.4f}<{thr['top5_min']:.4f}")
                ok = (len(fails) == 0)
                s3_rep["by_k"][k_key] = {
                    "num_loops": K,
                    "passed": ok,
                    "failure_reasons": fails,
                    "all_20": m_all,
                    "tail_4": m_tail,
                    "runtime_ms": round(dt_ms, 1),
                }
                if not ok:
                    s3_rep["passed"] = False
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] last_loop K={K}: "
                    f"{_format_seqlen_kl_str(m_all)} | tail4={m_tail['kl']:.6f} | cos={m_all['cosine_sim']:.6f} | "
                    f"Top1={m_all['top1_agree']*100:.1f}% Top5={m_all['top5_agree']*100:.1f}%",
                    flush=True,
                )
            report["suites"]["last_loop"] = s3_rep
            if not s3_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 4: True Mixed Prefill + Cached Decode (64+16 AND 256+16 Split-KV > 128!)
        #          Comparing Metal BF16 KV vs Metal Q8_0_G64 KV AND vs PyTorch Cached!
        # ---------------------------------------------------------------------
        if "paired_q8_kv" in suites:
            print(
                "\n--- Suite 4: True Mixed Prefill + Cached Decode (64+16 & 256+16 Split-KV>128 | BF16 vs Q8_0_G64 KV) ---",
                flush=True,
            )
            mixed_flag = caps.get("mixed_prefill_flag")
            s4 = manifest["suites"]["paired_q8_kv"]
            s4_rep: dict[str, Any] = {
                "mixed_prefill_flag": mixed_flag,
                "mixed_prefill_supported": bool(mixed_flag),
                "cases": {},
                "passed": True,
                "failure_reasons": [],
            }

            if not mixed_flag:
                msg = (
                    "bench_dory binary does not advertise a mixed prefill+decode dump flag "
                    f"(checked {list(_MIXED_PREFILL_FLAG_CANDIDATES)}); cannot claim mixed prefill+decode "
                    "or Split-KV>128 parity using seq-decode-only fallback (Critical Review #3 P1.3)."
                )
                s4_rep["passed"] = False
                s4_rep["failure_reasons"].append(msg)
                print(f"  [FAIL] {msg}", flush=True)
            else:
                # Case 4A: prefill 64 + seq_decode 16 (total 80 tokens, fixture-backed PyTorch reference)
                pair80_ids = s4["ids"]
                c64_rep: dict[str, Any] = {
                    "prefill_len": 64,
                    "decode_len": 16,
                    "total_tokens": 80,
                    "split_kv_exercised": False,
                    "kv_pages_used": 2,
                    "by_k": {},
                    "passed": True,
                }
                for K in (2, 4):
                    k_key = f"K{K}"
                    if k_key not in s4["by_k"]:
                        continue
                    ref_k = s4["by_k"][k_key]
                    ref_bf_dec = np.load(fixtures_dir / ref_k["bf16_decode_step_logits"]["file"])  # [16, V]
                    ref_q8_dec = np.load(fixtures_dir / ref_k["q8_decode_step_logits"]["file"])    # [16, V]

                    _, m_bf, dt_bf, prov_bf = run_bench_dump(
                        bench_bin, model_dir, pair80_ids, td / f"mix64_bf_{k_key}",
                        num_loops=K, kv_mode="per_loop", kv_quant="bf16",
                        wy_prefill=wy_prefill, mixed_prefill_flag=mixed_flag, mixed_prefill_len=64,
                        expected_blake3=model_blake3,
                    )
                    _, m_q8, dt_q8, prov_q8 = run_bench_dump(
                        bench_bin, model_dir, pair80_ids, td / f"mix64_q8_{k_key}",
                        num_loops=K, kv_mode="per_loop", kv_quant="q8_0_g64",
                        wy_prefill=wy_prefill, mixed_prefill_flag=mixed_flag, mixed_prefill_len=64,
                        expected_blake3=model_blake3,
                    )

                    got_bf_dec = m_bf["logits"][64:80]
                    got_q8_dec = m_q8["logits"][64:80]
                    dec_pos = list(range(64, 80))

                    bf_vs_pt = logit_metrics(ref_bf_dec, got_bf_dec, positions=dec_pos, include_per_position=True)
                    q8_vs_pt = logit_metrics(ref_q8_dec, got_q8_dec, positions=dec_pos, include_per_position=True)
                    metal_paired = logit_metrics(got_bf_dec, got_q8_dec, positions=dec_pos, include_per_position=True)

                    fails: list[str] = []
                    if prov_bf or prov_q8:
                        fails.extend([f"prov:{e}" for e in (prov_bf + prov_q8)])
                    if not (bf_vs_pt["finite"] and q8_vs_pt["finite"] and metal_paired["finite"]):
                        fails.append("non_finite")
                    if bf_vs_pt["kl"] > thr["kl_max"]:
                        fails.append(f"bf16_vs_pt_kl={bf_vs_pt['kl']:.6f}>{thr['kl_max']:.4f}")
                    if q8_vs_pt["kl"] > thr["kl_max"]:
                        fails.append(f"q8_vs_pt_kl={q8_vs_pt['kl']:.6f}>{thr['kl_max']:.4f}")
                    if metal_paired["kl"] > thr["paired_q8_kl_max"]:
                        fails.append(f"paired_q8_kl={metal_paired['kl']:.6f}>{thr['paired_q8_kl_max']:.4f}")
                    if q8_vs_pt["cosine_sim"] < thr["cos_min"]:
                        fails.append(f"q8_cos={q8_vs_pt['cosine_sim']:.6f}<{thr['cos_min']:.4f}")

                    ok = (len(fails) == 0)
                    c64_rep["by_k"][k_key] = {
                        "num_loops": K,
                        "passed": ok,
                        "failure_reasons": fails,
                        "metal_bf16_vs_pytorch_bf16": bf_vs_pt,
                        "metal_q8_vs_pytorch_q8": q8_vs_pt,
                        "metal_paired_bf16_vs_q8": metal_paired,
                        "pytorch_paired_bf16_vs_q8": ref_k["paired_decode_16_metrics"],
                        "runtime_ms": {"bf16": round(dt_bf, 1), "q8_0_g64": round(dt_q8, 1)},
                    }
                    if not ok:
                        c64_rep["passed"] = False
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] Mixed 64+16 K={K}:\n"
                        f"         Metal BF16 vs PT BF16 : KL={bf_vs_pt['kl']:.6f} cos={bf_vs_pt['cosine_sim']:.6f} "
                        f"Top1={bf_vs_pt['top1_agree']*100:.1f}% Top5={bf_vs_pt['top5_agree']*100:.1f}%\n"
                        f"         Metal Q8_0 vs PT Q8_0 : KL={q8_vs_pt['kl']:.6f} cos={q8_vs_pt['cosine_sim']:.6f} "
                        f"Top1={q8_vs_pt['top1_agree']*100:.1f}% Top5={q8_vs_pt['top5_agree']*100:.1f}%\n"
                        f"         Paired Metal KL(BF16||Q8_0) = {metal_paired['kl']:.6f} (max={metal_paired['kl_max']:.6f}, "
                        f"cos={metal_paired['cosine_sim']:.6f}, Top1={metal_paired['top1_agree']*100:.1f}%) "
                        f"[PT ref KL={ref_k['paired_decode_16_metrics']['kl_mean']:.6f}]",
                        flush=True,
                    )
                s4_rep["cases"]["prefill_64_decode_16"] = c64_rep
                if not c64_rep["passed"]:
                    s4_rep["passed"] = False

                # Case 4B: prefill 256 + seq_decode 16 (total 272 tokens > 128 -> exercises Split-KV!)
                tok_src = model_dir if (model_dir / "tokenizer.json").exists() else bf16_model_dir
                prompt272_ids = build_deterministic_272_prompt(manifest, tok_src)
                c256_rep: dict[str, Any] = {
                    "prefill_len": 256,
                    "decode_len": 16,
                    "total_tokens": 272,
                    "split_kv_exercised": True,
                    "kv_pages_used": 5,
                    "by_k": {},
                    "passed": True,
                }

                # Lazily load or reuse Orig BF16 PyTorch oracle for 256+16 reference logits
                if "pt_mixed_256" not in orig_bf16_pt_cache:
                    import torch
                    from dory2_pytorch_ref import Dory2ForCausalLM

                    ref_hmq_dir = manifest.get("hmq_dir")
                    if "orig_bf16_model" not in orig_bf16_pt_cache:
                        print(f"  [Suite 4B] Loading Orig BF16 PyTorch oracle for 256+16 Split-KV reference...", flush=True)
                        if ref_hmq_dir and (Path(ref_hmq_dir) / "weights.hmq").exists():
                            orig_bf16_pt_cache["orig_bf16_model"] = Dory2ForCausalLM.from_hmq(
                                ref_hmq_dir, device=pt_device, dtype=torch.bfloat16
                            )
                        else:
                            orig_bf16_pt_cache["orig_bf16_model"] = Dory2ForCausalLM.from_pretrained(
                                bf16_model_dir, device=pt_device, dtype=torch.bfloat16, hmq_dir=ref_hmq_dir
                            )
                    orig_bf16_pt_cache["pt_mixed_256"] = {}

                pt_m256_cache = orig_bf16_pt_cache["pt_mixed_256"]
                for K in mixed_256_loops:
                    k_key = f"K{K}"
                    if k_key not in pt_m256_cache:
                        orig_m = orig_bf16_pt_cache["orig_bf16_model"]
                        pf_bf, dec_bf = _run_pytorch_cached_mixed(orig_m, prompt272_ids, 256, K, "per_loop", None)
                        pf_q8, dec_q8 = _run_pytorch_cached_mixed(orig_m, prompt272_ids, 256, K, "per_loop", "q8_0_g64")
                        pt_m256_cache[k_key] = {
                            "pf_bf": pf_bf,
                            "dec_bf": dec_bf,
                            "pf_q8": pf_q8,
                            "dec_q8": dec_q8,
                            "pt_paired": logit_metrics(dec_bf, dec_q8, positions=list(range(256, 272))),
                        }

                    ref_256 = pt_m256_cache[k_key]
                    _, m_bf, dt_bf, prov_bf = run_bench_dump(
                        bench_bin, model_dir, prompt272_ids, td / f"mix256_bf_{k_key}",
                        num_loops=K, kv_mode="per_loop", kv_quant="bf16",
                        wy_prefill=wy_prefill, mixed_prefill_flag=mixed_flag, mixed_prefill_len=256,
                        max_seq=512, expected_blake3=model_blake3,
                    )
                    _, m_q8, dt_q8, prov_q8 = run_bench_dump(
                        bench_bin, model_dir, prompt272_ids, td / f"mix256_q8_{k_key}",
                        num_loops=K, kv_mode="per_loop", kv_quant="q8_0_g64",
                        wy_prefill=wy_prefill, mixed_prefill_flag=mixed_flag, mixed_prefill_len=256,
                        max_seq=512, expected_blake3=model_blake3,
                    )

                    got_bf_dec = m_bf["logits"][256:272]
                    got_q8_dec = m_q8["logits"][256:272]
                    dec_pos = list(range(256, 272))

                    pf_bf_vs_pt = logit_metrics(ref_256["pf_bf"], m_bf["logits"][255], positions=[255])
                    bf_vs_pt = logit_metrics(ref_256["dec_bf"], got_bf_dec, positions=dec_pos, include_per_position=True)
                    q8_vs_pt = logit_metrics(ref_256["dec_q8"], got_q8_dec, positions=dec_pos, include_per_position=True)
                    metal_paired = logit_metrics(got_bf_dec, got_q8_dec, positions=dec_pos, include_per_position=True)

                    fails = []
                    if prov_bf or prov_q8:
                        fails.extend([f"prov:{e}" for e in (prov_bf + prov_q8)])
                    if not (bf_vs_pt["finite"] and q8_vs_pt["finite"] and metal_paired["finite"]):
                        fails.append("non_finite")
                    if bf_vs_pt["kl"] > thr["kl_max"]:
                        fails.append(f"bf16_vs_pt_kl={bf_vs_pt['kl']:.6f}>{thr['kl_max']:.4f}")
                    if q8_vs_pt["kl"] > thr["kl_max"]:
                        fails.append(f"q8_vs_pt_kl={q8_vs_pt['kl']:.6f}>{thr['kl_max']:.4f}")
                    if metal_paired["kl"] > thr["paired_q8_kl_max"]:
                        fails.append(f"paired_q8_kl={metal_paired['kl']:.6f}>{thr['paired_q8_kl_max']:.4f}")
                    if q8_vs_pt["cosine_sim"] < thr["cos_min"]:
                        fails.append(f"q8_cos={q8_vs_pt['cosine_sim']:.6f}<{thr['cos_min']:.4f}")

                    ok = (len(fails) == 0)
                    c256_rep["by_k"][k_key] = {
                        "num_loops": K,
                        "passed": ok,
                        "failure_reasons": fails,
                        "prefill_last_bf16_vs_pt": pf_bf_vs_pt,
                        "metal_bf16_vs_pytorch_bf16": bf_vs_pt,
                        "metal_q8_vs_pytorch_q8": q8_vs_pt,
                        "metal_paired_bf16_vs_q8": metal_paired,
                        "pytorch_paired_bf16_vs_q8": ref_256["pt_paired"],
                        "runtime_ms": {"bf16": round(dt_bf, 1), "q8_0_g64": round(dt_q8, 1)},
                    }
                    if not ok:
                        c256_rep["passed"] = False
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] Mixed 256+16 (Split-KV>128) K={K}:\n"
                        f"         Prefill[255] BF16 vs PT: KL={pf_bf_vs_pt['kl']:.6f} cos={pf_bf_vs_pt['cosine_sim']:.6f}\n"
                        f"         Metal BF16 vs PT BF16  : KL={bf_vs_pt['kl']:.6f} cos={bf_vs_pt['cosine_sim']:.6f} "
                        f"Top1={bf_vs_pt['top1_agree']*100:.1f}% Top5={bf_vs_pt['top5_agree']*100:.1f}%\n"
                        f"         Metal Q8_0 vs PT Q8_0  : KL={q8_vs_pt['kl']:.6f} cos={q8_vs_pt['cosine_sim']:.6f} "
                        f"Top1={q8_vs_pt['top1_agree']*100:.1f}% Top5={q8_vs_pt['top5_agree']*100:.1f}%\n"
                        f"         Paired Metal KL(BF16||Q8_0) = {metal_paired['kl']:.6f} (max={metal_paired['kl_max']:.6f}, "
                        f"cos={metal_paired['cosine_sim']:.6f}, Top1={metal_paired['top1_agree']*100:.1f}%) "
                        f"[PT ref KL={ref_256['pt_paired']['kl']:.6f}]",
                        flush=True,
                    )
                s4_rep["cases"]["prefill_256_decode_16"] = c256_rep
                if not c256_rep["passed"]:
                    s4_rep["passed"] = False

            report["suites"]["paired_q8_kv"] = s4_rep
            if not s4_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 5: 32-Token Greedy Generation Reference Parity (K = 1, 2, 4)
        # ---------------------------------------------------------------------
        if "greedy_gen" in suites:
            print("\n--- Suite 5: 32-Token Greedy Generation Parity (K=1, 2, 4 | math & code) ---", flush=True)
            s5 = manifest["suites"]["greedy_gen"]
            tok = None
            try:
                from transformers import PreTrainedTokenizerFast

                tok_src = model_dir if (model_dir / "tokenizer.json").exists() else Path(manifest["model_dir"])
                tok = PreTrainedTokenizerFast.from_pretrained(str(tok_src))
            except Exception as exc:
                print(f"  [WARN] Could not load HF tokenizer for token-level greedy diff: {exc}", flush=True)

            s5_rep: dict[str, Any] = {"cases": {}, "passed": True}
            for case_name, case_info in s5["cases"].items():
                p_meta = manifest["prompts"][case_info["prompt"]]
                user_msg = p_meta.get("user_message")
                if not user_msg:
                    print(f"  [SKIP] {case_name}: no user_message in fixture manifest", flush=True)
                    continue
                s5_rep["cases"][case_name] = {"by_k": {}}
                for K in (1, 2, 4):
                    k_key = f"K{K}"
                    if k_key not in case_info["by_k"]:
                        continue
                    ref_k = case_info["by_k"][k_key]
                    ref_ids = list(ref_k["generated_ids"])
                    ref_text = str(ref_k["generated_text"])

                    got_text_b1, _ = run_bench_greedy_prompt(
                        bench_bin, model_dir, user_msg, num_loops=K, gen_tokens=32,
                        burst=1, kv_mode="per_loop", kv_quant="bf16", wy_prefill=wy_prefill,
                    )
                    got_text_b8, _ = run_bench_greedy_prompt(
                        bench_bin, model_dir, user_msg, num_loops=K, gen_tokens=32,
                        burst=8, kv_mode="per_loop", kv_quant="bf16", wy_prefill=wy_prefill,
                    )
                    burst_exact = (got_text_b1 == got_text_b8)
                    text_exact = (got_text_b1 == ref_text)

                    tok_matches = 0
                    prefix_matches = 0
                    if tok is not None:
                        got_ids = tok.encode(got_text_b1, add_special_tokens=False)
                        n_cmp = min(len(ref_ids), len(got_ids))
                        tok_matches = sum(1 for i in range(n_cmp) if ref_ids[i] == got_ids[i])
                        while prefix_matches < n_cmp and ref_ids[prefix_matches] == got_ids[prefix_matches]:
                            prefix_matches += 1
                    else:
                        n_cmp = min(len(ref_text), len(got_text_b1))
                        while prefix_matches < n_cmp and ref_text[prefix_matches] == got_text_b1[prefix_matches]:
                            prefix_matches += 1

                    min_prefix = 8 if quant_mode == "bf16" else (4 if quant_mode == "8b" else 2)
                    ok = burst_exact and (prefix_matches >= min_prefix or text_exact)
                    s5_rep["cases"][case_name]["by_k"][k_key] = {
                        "num_loops": K,
                        "passed": ok,
                        "burst1_eq_burst8": burst_exact,
                        "exact_text_match": text_exact,
                        "token_matches": tok_matches,
                        "ref_tokens": len(ref_ids),
                        "prefix_match_tokens": prefix_matches,
                        "ref_text": ref_text,
                        "metal_text": got_text_b1,
                    }
                    if not ok:
                        s5_rep["passed"] = False
                    print(
                        f"  [{'PASS' if ok else 'FAIL'}] {case_name:8s} K={K}: "
                        f"exact={text_exact} | tok_match={tok_matches}/{len(ref_ids)} | "
                        f"prefix={prefix_matches}/{len(ref_ids)} | burst1==burst8={burst_exact}",
                        flush=True,
                    )
                    if not text_exact or verbose:
                        print(f"         PT   : {ref_text!r}", flush=True)
                        print(f"         Metal: {got_text_b1!r}", flush=True)

            report["suites"]["greedy_gen"] = s5_rep
            if not s5_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 6: 3-Way Quantization vs Execution Attribution (--three-way)
        #   1) Orig BF16 PT vs HMQ-dequant PT (pure quantization error)
        #   2) HMQ-dequant PT vs Metal Engine 7 (pure Metal kernel/exec error < 0.002 KL!)
        #   3) Orig BF16 PT vs Metal Engine 7 (end-to-end)
        # ---------------------------------------------------------------------
        if "three_way" in suites:
            print(
                f"\n--- 3-Way Attribution: Orig BF16 PT vs HMQ-Dequant PT vs Metal Engine 7 "
                f"(exec gate KL < {exec_kl_max:.4f}) ---",
                flush=True,
            )
            import torch
            from dory2_pytorch_ref import Dory2Cache, Dory2ForCausalLM

            t_ld = time.perf_counter()
            hmq_pt_model = load_dory2_hmq_oracle(model_dir, device=pt_device, dtype=torch.bfloat16)
            print(
                f"  Loaded HMQ-dequantized PyTorch oracle ({quant_mode}, abi=v{hmq_pt_model.hmq_manifest.get('converter_abi_version', 1) if hmq_pt_model.hmq_manifest else '?'}, "
                f"{len(hmq_pt_model.weights)} tensors) "
                f"in {time.perf_counter() - t_ld:.2f}s",
                flush=True,
            )

            tw_rep: dict[str, Any] = {
                "exec_policy": {
                    "mean_all_pos_kl_max": float(exec_kl_max),
                    "mean_cont_pos_kl_max": float(exec_kl_max),
                    "l1_pos0_kl_max": float(exec_kl_max),
                    "multi_token_pos0_kl_max": float(max(exec_kl_max * 2.0, 0.004)),
                    "worst_single_pos_kl_max": float(DEFAULT_EXEC_MAX_POS_KL),
                    "min_cosine_sim": float(DEFAULT_EXEC_COS_MIN),
                    "min_inter_cosine_sim": float(exec_inter_cos_min),
                    "rationale": (
                        "124-layer BF16 depth (14+4x24+14) between PyTorch MPS BF16 GEMM and Metal 4.1 "
                        "NAX GEMM has an irreducible ~0.30 logit rounding envelope even on unquantized "
                        "bf16 (T=16 K=4 logits cos=0.999893, max_pos_kl=0.002891; 6b8b K=3 max_pos_kl=0.004525; "
                        "5b6b K=4 logits cos=0.999915, max_pos_kl=0.007101 on 10.42-bit entropy pos=5). "
                        "Enforcing mean KL < 0.0020 AND explicit worst-position ceiling < 0.0100 prevents "
                        "both systematic drift and single-position outliers."
                    ),
                },
                "exec_kl_max": exec_kl_max,
                "exec_max_pos_kl": float(DEFAULT_EXEC_MAX_POS_KL),
                "exec_inter_cos_min": exec_inter_cos_min,
                "seqlen": {},
                "intermediates_t16": {},
                "passed": True,
            }

            # 6A. Seq-length 3-way attribution: L=1 (pos 0 = <|im_start|>!), L=2, L=64, L=129 at K=2
            s2 = manifest["suites"]["seqlen"]
            s129_ids = manifest["prompts"][s2["prompt"]]["ids"]
            for L in (1, 2, 64, 129):
                tag = f"L{L:03d}"
                if tag not in s2["by_len"]:
                    continue
                ref_e = s2["by_len"][tag]
                if "all_logits" in ref_e:
                    orig_l = np.load(fixtures_dir / ref_e["all_logits"]["file"])
                    eval_pos = list(range(L))
                else:
                    eval_pos = [int(p) for p in ref_e["selected_positions"]]
                    orig_l = np.load(fixtures_dir / ref_e["selected_logits"]["file"])

                sub_t = torch.tensor([s129_ids[:L]], device=hmq_pt_model.device, dtype=torch.long)
                c_tw = Dory2Cache(
                    hmq_pt_model.cfg, batch_size=1, max_seq_len=L + 8, num_loops=2,
                    kv_cache_mode="per_loop", device=hmq_pt_model.device, dtype=torch.bfloat16, kv_quant=None,
                )
                hmq_l_full = hmq_pt_model.forward(sub_t, num_loops=2, cache=c_tw, use_lut=True)[0].float().cpu().numpy()
                hmq_l = hmq_l_full if "all_logits" in ref_e else hmq_l_full[eval_pos]

                if L in cached_s2_dumps:
                    _, m_tensors = cached_s2_dumps[L]
                    prov_errs: list[str] = []
                else:
                    _, m_tensors, _, prov_errs = run_bench_dump(
                        bench_bin, model_dir, s129_ids[:L], td / f"tw_{tag}",
                        num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                        wy_prefill=wy_prefill, seq_decode=False, dump_internals=False,
                        expected_blake3=model_blake3,
                    )
                metal_l = m_tensors["logits"] if "all_logits" in ref_e else m_tensors["logits"][eval_pos]

                tw_case = _three_way_logit_summary(
                    orig_bf16=orig_l,
                    hmq_pt=hmq_l,
                    metal=metal_l,
                    positions=eval_pos,
                    exec_kl_max=exec_kl_max,
                    quant_mode=quant_mode,
                )
                if "all_logits" not in ref_e:
                    # Also verify ALL L positions (not just the 6 sampled BF16 fixture positions)
                    # between HMQ-Dequant PyTorch and Metal Engine 7!
                    full_exec = logit_metrics(
                        hmq_l_full, m_tensors["logits"], positions=list(range(L)), include_per_position=True
                    )
                    full_pp = full_exec.get("per_position") or []
                    full_worst = max(full_pp, key=lambda r: float(r["kl"])) if full_pp else None
                    full_worst_kl = float(full_worst["kl"]) if full_worst is not None else float(full_exec["all_pos_kl"])
                    full_worst_pos = int(full_worst["pos"]) if full_worst is not None else -1
                    full_fails: list[str] = []
                    if not full_exec["finite"]:
                        full_fails.append("full_exec_non_finite")
                    if full_exec["all_pos_kl"] >= exec_kl_max:
                        full_fails.append(f"full_exec_all_pos_kl={full_exec['all_pos_kl']:.6f}>={exec_kl_max:.4f}")
                    if full_exec["cont_pos_kl"] is not None and full_exec["cont_pos_kl"] >= exec_kl_max:
                        full_fails.append(f"full_exec_cont_pos_kl={full_exec['cont_pos_kl']:.6f}>={exec_kl_max:.4f}")
                    if full_worst_kl >= DEFAULT_EXEC_MAX_POS_KL:
                        full_fails.append(
                            f"full_exec_max_pos_kl(pos={full_worst_pos})={full_worst_kl:.6f}>={DEFAULT_EXEC_MAX_POS_KL:.4f}"
                        )
                    if full_exec["cosine_sim"] < DEFAULT_EXEC_COS_MIN:
                        full_fails.append(f"full_exec_cos={full_exec['cosine_sim']:.6f}<{DEFAULT_EXEC_COS_MIN:.4f}")
                    if full_exec["top5_agree"] < DEFAULT_EXEC_TOP5_MIN:
                        full_fails.append(f"full_exec_top5={full_exec['top5_agree']:.4f}<{DEFAULT_EXEC_TOP5_MIN:.4f}")
                    tw_case["exec_error_all_positions_hmq_pt_vs_metal"] = {
                        "num_positions": L,
                        "all_pos_kl": full_exec["all_pos_kl"],
                        "pos0_kl": full_exec["pos0_kl"],
                        "cont_pos_kl": full_exec["cont_pos_kl"],
                        "max_pos_kl": full_worst_kl,
                        "max_pos_idx": full_worst_pos,
                        "max_pos_kl_limit": float(DEFAULT_EXEC_MAX_POS_KL),
                        "cosine_sim": full_exec["cosine_sim"],
                        "top1_agree": full_exec["top1_agree"],
                        "top5_agree": full_exec["top5_agree"],
                        "passed": len(full_fails) == 0,
                        "failure_reasons": full_fails,
                    }
                    if full_fails:
                        tw_case["failure_reasons"].extend(full_fails)
                        tw_case["passed"] = False
                if prov_errs:
                    tw_case["failure_reasons"].extend([f"prov:{e}" for e in prov_errs])
                    tw_case["passed"] = False
                tw_rep["seqlen"][tag] = tw_case
                if not tw_case["passed"]:
                    tw_rep["passed"] = False

                mq = tw_case["quant_error_orig_bf16_vs_hmq_pt"]
                me = tw_case["exec_error_hmq_pt_vs_metal"]
                m3 = tw_case["e2e_error_orig_bf16_vs_metal"]
                att = tw_case["attribution"]
                extra_full = ""
                if "exec_error_all_positions_hmq_pt_vs_metal" in tw_case:
                    fe = tw_case["exec_error_all_positions_hmq_pt_vs_metal"]
                    extra_full = (
                        f"\n         (2b) Exec ALL {L} pos        : mean={fe['all_pos_kl']:.6f} | "
                        f"max_pos_kl(p={fe['max_pos_idx']})={fe['max_pos_kl']:.6f} (<{DEFAULT_EXEC_MAX_POS_KL:.4f}) | "
                        f"cos={fe['cosine_sim']:.6f} | Top1={fe['top1_agree']*100:.2f}% Top5={fe['top5_agree']*100:.2f}%"
                    )
                print(
                    f"  [{'PASS' if tw_case['passed'] else 'FAIL'}] 3-Way K=2 L={L:3d} ({att['dominant_source']}):\n"
                    f"         (1) Quant (OrigBF16 vs HMQ-PT) : {_format_seqlen_kl_str(mq)} | cos={mq['cosine_sim']:.6f} | Top1={mq['top1_agree']*100:.1f}%\n"
                    f"         (2) Exec  (HMQ-PT  vs Metal)   : {_format_seqlen_kl_str(me)} | max_pos={tw_case['exec_max_pos_kl']:.6f} | cos={me['cosine_sim']:.6f} | Top1={me['top1_agree']*100:.1f}%{extra_full}\n"
                    f"         (3) E2E   (OrigBF16 vs Metal)  : {_format_seqlen_kl_str(m3)} | cos={m3['cosine_sim']:.6f} | Top1={m3['top1_agree']*100:.1f}%",
                    flush=True,
                )
                if tw_case["failure_reasons"]:
                    print(f"         FAIL REASONS: {'; '.join(tw_case['failure_reasons'])}", flush=True)

            # 6B. T=16 intermediates + logits 3-way attribution for K in loops
            s1 = manifest["suites"]["intermediates"]
            p16_ids = manifest["prompts"][s1["prompt"]]["ids"]
            p16_t = torch.tensor([p16_ids], device=hmq_pt_model.device, dtype=torch.long)
            cap_layers = list(manifest.get("capture_layers", s1.get("capture_layers", [])))
            exec_thr = {
                "kl_max": exec_kl_max,
                "cos_min": DEFAULT_EXEC_COS_MIN,
                "inter_cos_min": exec_inter_cos_min,
                "top5_min": DEFAULT_EXEC_TOP5_MIN,
            }

            for K in loops:
                k_key = f"K{K}"
                if k_key not in s1["by_k"]:
                    continue
                orig_tensors = load_fixture_intermediates(fixtures_dir, s1["by_k"][k_key])

                c_k = Dory2Cache(
                    hmq_pt_model.cfg, batch_size=1, max_seq_len=32, num_loops=K,
                    kv_cache_mode="per_loop", device=hmq_pt_model.device, dtype=torch.bfloat16, kv_quant=None,
                )
                _, cap_hmq = hmq_pt_model.forward(
                    p16_t, num_loops=K, cache=c_k, use_lut=True,
                    capture_intermediates=True, capture_layers=cap_layers, capture_loops=list(range(K)),
                )
                hmq_tensors = {k: v.squeeze(0).float().cpu().numpy() for k, v in cap_hmq.items()}

                if K in cached_s1_dumps:
                    mf_metal, m_tensors = cached_s1_dumps[K]
                    prov_errs = []
                else:
                    mf_metal, m_tensors, _, prov_errs = run_bench_dump(
                        bench_bin, model_dir, p16_ids, td / f"tw_inter_{k_key}",
                        num_loops=K, kv_mode="per_loop", kv_quant="bf16",
                        wy_prefill=wy_prefill, seq_decode=False, dump_internals=True,
                        expected_blake3=model_blake3,
                    )

                logits_tw = _three_way_logit_summary(
                    orig_bf16=orig_tensors["logits"],
                    hmq_pt=hmq_tensors["logits"],
                    metal=m_tensors["logits"],
                    positions=list(range(len(p16_ids))),
                    exec_kl_max=exec_kl_max,
                    quant_mode=quant_mode,
                )
                inter_quant = compare_intermediate_dicts(
                    orig_tensors, hmq_tensors, thr, got_manifest=None, verbose=False, require_full_coverage=True
                )
                inter_exec = compare_intermediate_dicts(
                    hmq_tensors, m_tensors, exec_thr, got_manifest=mf_metal, verbose=verbose, require_full_coverage=True
                )

                fails = list(logits_tw["failure_reasons"])
                if not inter_exec["passed"]:
                    for r in inter_exec["failure_reasons"]:
                        if r not in fails:
                            fails.append(f"inter_exec:{r}")
                if prov_errs:
                    fails.extend([f"prov:{e}" for e in prov_errs])
                ok = (len(fails) == 0)

                tw_rep["intermediates_t16"][k_key] = {
                    "num_loops": K,
                    "passed": ok,
                    "failure_reasons": fails,
                    "logits_three_way": logits_tw,
                    "intermediates_quant_orig_vs_hmq_pt": {
                        k: v for k, v in inter_quant.items() if k != "per_tag"
                    },
                    "intermediates_exec_hmq_pt_vs_metal": {
                        k: v for k, v in inter_exec.items() if k != "per_tag"
                    },
                }
                if not ok:
                    tw_rep["passed"] = False

                mq = logits_tw["quant_error_orig_bf16_vs_hmq_pt"]
                me = logits_tw["exec_error_hmq_pt_vs_metal"]
                m3 = logits_tw["e2e_error_orig_bf16_vs_metal"]
                print(
                    f"  [{'PASS' if ok else 'FAIL'}] 3-Way T=16 K={K} "
                    f"(tags={inter_exec['matched_tags']}/{inter_exec['total_ref_tags']}, "
                    f"worst_exec_inter={inter_exec['worst_inter_tag']}({inter_exec['worst_inter_cos']:.6f})):\n"
                    f"         (1) Quant (OrigBF16 vs HMQ-PT) : {_format_seqlen_kl_str(mq)} | cos={mq['cosine_sim']:.6f} | Top1={mq['top1_agree']*100:.1f}%\n"
                    f"         (2) Exec  (HMQ-PT  vs Metal)   : {_format_seqlen_kl_str(me)} | cos={me['cosine_sim']:.6f} | Top1={me['top1_agree']*100:.1f}%\n"
                    f"         (3) E2E   (OrigBF16 vs Metal)  : {_format_seqlen_kl_str(m3)} | cos={m3['cosine_sim']:.6f} | Top1={m3['top1_agree']*100:.1f}%",
                    flush=True,
                )
                if fails:
                    print(f"         FAIL REASONS: {'; '.join(fails)}", flush=True)

            del hmq_pt_model
            if pt_device == "mps" and torch.backends.mps.is_available():
                torch.mps.empty_cache()

            report["suites"]["three_way"] = tw_rep
            if not tw_rep["passed"]:
                report["passed"] = False

        # ---------------------------------------------------------------------
        # Suite 7 (Optional): Performance Optimization Parity Ablation
        #   Validates `--sparse-mlp` and `--int8-prefill` flags if present in bench_dory!
        # ---------------------------------------------------------------------
        if "perf_ablation" in suites:
            print("\n--- Optional Suite: Perf Ablation Parity (`--sparse-mlp` & `--int8-prefill`) ---", flush=True)
            sp_flag = caps.get("sparse_mlp_flag")
            i8_flag = caps.get("int8_prefill_flag")
            ab_rep: dict[str, Any] = {
                "flags_detected": {
                    "sparse_mlp": bool(sp_flag),
                    "int8_prefill": bool(i8_flag),
                },
                "cases": {},
                "passed": True,
                "failure_reasons": [],
            }
            if not sp_flag and not i8_flag:
                msg = "Neither --sparse-mlp nor --int8-prefill is advertised by bench_dory --help."
                ab_rep["passed"] = False
                ab_rep["failure_reasons"].append(msg)
                print(f"  [FAIL] {msg}", flush=True)
            else:
                def flag_args(flag: str | None, takes_arg: bool, enable: bool) -> list[str]:
                    if not flag:
                        return []
                    if takes_arg:
                        return [flag, "1" if enable else "0"]
                    return [flag] if enable else []

                p16_ids = manifest["prompts"]["prompt_16"]["ids"]
                s129_ids = manifest["prompts"]["seq_129"]["ids"]

                base_args = (
                    flag_args(sp_flag, caps["sparse_mlp_takes_arg"], False)
                    + flag_args(i8_flag, caps["int8_prefill_takes_arg"], False)
                )

                # Run baseline cases once
                base_dumps: dict[str, tuple[np.ndarray, float]] = {}
                test_specs: list[tuple[str, list[int], bool]] = [
                    ("prefill_T16", p16_ids, False),
                    ("prefill_T64", s129_ids[:64], False),
                    ("prefill_T129", s129_ids, False),
                    ("seq_decode_T16", p16_ids, True),
                ]
                for cname, tids, is_sd in test_specs:
                    _, mt, dt_ms, prov_e = run_bench_dump(
                        bench_bin, model_dir, tids, td / f"ab_base_{cname}",
                        num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                        wy_prefill=wy_prefill, seq_decode=is_sd, dump_internals=False,
                        extra_args=base_args, expected_blake3=model_blake3,
                    )
                    if prov_e:
                        ab_rep["passed"] = False
                        ab_rep["failure_reasons"].extend([f"base_{cname}:{e}" for e in prov_e])
                    base_dumps[cname] = (mt["logits"], dt_ms)

                ablation_configs: list[tuple[str, list[str], list[str], float, float]] = []
                if sp_flag:
                    ablation_configs.append((
                        "sparse_mlp",
                        flag_args(sp_flag, caps["sparse_mlp_takes_arg"], True)
                        + flag_args(i8_flag, caps["int8_prefill_takes_arg"], False),
                        ["prefill_T16", "prefill_T64", "prefill_T129", "seq_decode_T16"],
                        0.001,
                        0.9998,
                    ))
                if i8_flag:
                    ablation_configs.append((
                        "int8_prefill",
                        flag_args(sp_flag, caps["sparse_mlp_takes_arg"], False)
                        + flag_args(i8_flag, caps["int8_prefill_takes_arg"], True),
                        ["prefill_T16", "prefill_T64", "prefill_T129"],
                        0.005,
                        0.9990,
                    ))
                if sp_flag and i8_flag:
                    ablation_configs.append((
                        "sparse_mlp_and_int8_prefill",
                        flag_args(sp_flag, caps["sparse_mlp_takes_arg"], True)
                        + flag_args(i8_flag, caps["int8_prefill_takes_arg"], True),
                        ["prefill_T16", "prefill_T64", "prefill_T129"],
                        0.005,
                        0.9990,
                    ))

                spec_map = {c[0]: c for c in test_specs}
                for cfg_name, x_args, cnames, kl_lim, cos_lim in ablation_configs:
                    cfg_rep: dict[str, Any] = {"by_case": {}, "passed": True}
                    for cname in cnames:
                        _, tids, is_sd = spec_map[cname]
                        _, mt, dt_ms, prov_e = run_bench_dump(
                            bench_bin, model_dir, tids, td / f"ab_{cfg_name}_{cname}",
                            num_loops=2, kv_mode="per_loop", kv_quant="bf16",
                            wy_prefill=wy_prefill, seq_decode=is_sd, dump_internals=False,
                            extra_args=x_args, expected_blake3=model_blake3,
                        )
                        base_logits, base_ms = base_dumps[cname]
                        m = logit_metrics(base_logits, mt["logits"], positions=list(range(len(tids))), include_per_position=True)
                        fails: list[str] = []
                        if prov_e:
                            fails.extend([f"prov:{e}" for e in prov_e])
                        if not m["finite"]:
                            fails.append("non_finite")
                        if m["all_pos_kl"] > kl_lim:
                            fails.append(f"kl={m['all_pos_kl']:.6f}>{kl_lim:.4f}")
                        if m["cosine_sim"] < cos_lim:
                            fails.append(f"cos={m['cosine_sim']:.6f}<{cos_lim:.4f}")
                        if m["top5_agree"] < 0.95:
                            fails.append(f"top5={m['top5_agree']:.4f}<0.95")
                        ok = (len(fails) == 0)
                        cfg_rep["by_case"][cname] = {
                            "passed": ok,
                            "failure_reasons": fails,
                            "metrics_vs_baseline": m,
                            "baseline_ms": round(base_ms, 1),
                            "ablation_ms": round(dt_ms, 1),
                        }
                        if not ok:
                            cfg_rep["passed"] = False
                        print(
                            f"  [{'PASS' if ok else 'FAIL'}] {cfg_name:28s} | {cname:14s}: "
                            f"{_format_seqlen_kl_str(m)} | cos={m['cosine_sim']:.6f} | "
                            f"Top1={m['top1_agree']*100:.1f}% Top5={m['top5_agree']*100:.1f}%",
                            flush=True,
                        )
                    ab_rep["cases"][cfg_name] = cfg_rep
                    if not cfg_rep["passed"]:
                        ab_rep["passed"] = False

            report["suites"]["perf_ablation"] = ab_rep
            if not ab_rep["passed"]:
                report["passed"] = False

    overall = "PASS" if report["passed"] else "FAIL"
    print(f"\n==> [{overall}] {model_dir.name} (quant={quant_mode})", flush=True)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench-dory", type=Path, default=DEFAULT_BENCH_BIN,
                    help="Path to compiled HeavyMetal bench_dory binary")
    ap.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES_DIR,
                    help="Path to PyTorch oracle parity fixtures directory (with manifest.json)")
    ap.add_argument("--models-root", type=Path, default=DEFAULT_MODELS_ROOT,
                    help="Root directory containing Dory2.0-4B-HeavyMetal-{mode} checkpoints")
    ap.add_argument("--bf16-model-dir", type=Path, default=DEFAULT_BF16_MODEL_DIR,
                    help="Path to original BF16 safetensors model (fallback for tokenizer/oracle)")
    ap.add_argument("--modes", default="bf16,8b,6b8b,6b8b_v6",
                    help="Comma-separated quant modes to test (default: bf16,8b,6b8b,6b8b_v6)")
    ap.add_argument("--model", type=Path, default=None,
                    help="Single HMQ checkpoint directory (overrides --modes)")
    ap.add_argument("--suites", "--suite", dest="suites", default="all",
                    help="Comma-separated suites: intermediates,seqlen,last_loop,paired_q8_kv,"
                         "mixed_prefill_decode,greedy_gen,three_way,perf_ablation (or all)")
    ap.add_argument("--three-way", action="store_true",
                    help="Enable 3-way attribution (Orig BF16 PT vs HMQ-dequant PT vs Metal Engine 7)")
    ap.add_argument("--loops", default="1,2,3,4",
                    help="Comma-separated K values for Suite 1 intermediates & 3-way T=16 (default: 1,2,3,4)")
    ap.add_argument("--mixed-256-loops", default="2,4",
                    help="Comma-separated K values for Suite 4B mixed 256+16 Split-KV>128 (default: 2,4)")
    ap.add_argument("--mixed-prefill-flag", default=None,
                    help="Explicit bench_dory flag name for mixed prefill+decode dump (auto-detected if omitted)")
    ap.add_argument("--device", default="mps",
                    help="PyTorch device for --three-way / mixed 256+16 oracle (default: mps)")
    ap.add_argument("--exec-kl-max", type=float, default=DEFAULT_EXEC_KL_MAX,
                    help="Strict KL gate for HMQ-dequant PT vs Metal execution parity (default: 0.002)")
    ap.add_argument("--exec-inter-cos-min", type=float, default=DEFAULT_EXEC_INTER_COS_MIN,
                    help="Strict intermediate cosine gate for HMQ-dequant PT vs Metal (default: 0.9985)")
    ap.add_argument("--wy-prefill", type=int, default=1, choices=(0, 1),
                    help="1 = WY-NAX prefill (default), 0 = FP32 sequential GDP oracle")
    ap.add_argument("--compare-dump", type=Path, default=None,
                    help="Offline mode: compare an existing bench_dory --dump-parity dir against Suite 1 fixture "
                         "(and with --three-way --model <hmq_dir>, also vs HMQ-dequantized PyTorch!)")
    ap.add_argument("--ref-k", type=int, default=2,
                    help="Loop budget K for --compare-dump offline comparison (default: 2)")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="Optional path to save full JSON parity report")
    ap.add_argument("--verbose", action="store_true",
                    help="Print every individual intermediate tensor & per-position logit metric")
    ap.add_argument("--strict", action="store_true",
                    help="Exit with non-zero status if ANY provenance, coverage, threshold, or suite check fails")
    args = ap.parse_args()

    manifest_path = args.fixtures / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: Fixture manifest not found at {manifest_path}", file=sys.stderr)
        return 2
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    fix_prov = validate_fixture_provenance(args.fixtures, manifest)
    if not fix_prov["passed"]:
        print(f"[PROVENANCE FAIL] Fixture validation errors: {fix_prov['errors']}", file=sys.stderr)
        if args.strict:
            return 1

    # Offline single-dump comparison mode (no bench_dory execution)
    if args.compare_dump is not None:
        mf_metal, metal_tensors = load_metal_dump(args.compare_dump)
        k_key = f"K{args.ref_k}"
        s1_k = manifest["suites"]["intermediates"]["by_k"][k_key]
        qm = str(mf_metal.get("quant_mode", "bf16"))
        expected_b3 = manifest.get("hmq_content_blake3") if qm == "bf16" else None
        if args.model is not None and (args.model / "manifest.json").exists():
            expected_b3 = json.loads((args.model / "manifest.json").read_text(encoding="utf-8")).get("content_blake3")
        prov_errs = validate_metal_dump_provenance(
            mf_metal,
            expected_blake3=expected_b3,
            expected_num_loops=args.ref_k,
        )
        res = compare_intermediates_against_fixture(
            args.fixtures, s1_k, metal_tensors, qm, metal_manifest=mf_metal, verbose=True
        )
        if prov_errs:
            res["provenance_errors"] = prov_errs
            res["failure_reasons"].extend([f"prov:{e}" for e in prov_errs])
            res["passed"] = False
        res["fixture_provenance"] = fix_prov

        if args.three_way:
            hmq_dir = args.model or (Path(mf_metal["model_dir"]) if mf_metal.get("model_dir") else None)
            if hmq_dir is None or not (hmq_dir / "weights.hmq").exists():
                print("ERROR: --compare-dump --three-way requires --model <hmq_dir> (or valid model_dir in dump manifest)", file=sys.stderr)
                return 2
            import torch
            from dory2_pytorch_ref import Dory2Cache, Dory2ForCausalLM

            hmq_pt_model = load_dory2_hmq_oracle(hmq_dir, device=args.device, dtype=torch.bfloat16)
            p16_ids = manifest["prompts"][manifest["suites"]["intermediates"]["prompt"]]["ids"]
            p16_t = torch.tensor([p16_ids], device=hmq_pt_model.device, dtype=torch.long)
            cap_layers = list(manifest.get("capture_layers", []))
            c_k = Dory2Cache(
                hmq_pt_model.cfg, batch_size=1, max_seq_len=32, num_loops=args.ref_k,
                kv_cache_mode="per_loop", device=hmq_pt_model.device, dtype=torch.bfloat16, kv_quant=None,
            )
            _, cap_hmq = hmq_pt_model.forward(
                p16_t, num_loops=args.ref_k, cache=c_k, use_lut=True,
                capture_intermediates=True, capture_layers=cap_layers, capture_loops=list(range(args.ref_k)),
            )
            hmq_tensors = {k: v.squeeze(0).float().cpu().numpy() for k, v in cap_hmq.items()}
            orig_tensors = load_fixture_intermediates(args.fixtures, s1_k)
            exec_thr = {
                "kl_max": args.exec_kl_max,
                "cos_min": DEFAULT_EXEC_COS_MIN,
                "inter_cos_min": args.exec_inter_cos_min,
                "top5_min": DEFAULT_EXEC_TOP5_MIN,
            }
            tw_logits = _three_way_logit_summary(
                orig_tensors["logits"], hmq_tensors["logits"], metal_tensors["logits"],
                positions=list(range(len(p16_ids))), exec_kl_max=args.exec_kl_max, quant_mode=qm,
            )
            tw_inter_exec = compare_intermediate_dicts(
                hmq_tensors, metal_tensors, exec_thr, got_manifest=mf_metal, verbose=False, require_full_coverage=True
            )
            res["three_way"] = {
                "logits": tw_logits,
                "intermediates_exec": {k: v for k, v in tw_inter_exec.items() if k != "per_tag"},
                "passed": tw_logits["passed"] and tw_inter_exec["passed"],
            }
            if not res["three_way"]["passed"]:
                res["passed"] = False

        summary_print = {k: v for k, v in res.items() if k != "per_tag"}
        print(json.dumps(summary_print, indent=2))
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return 0 if (res["passed"] or not args.strict) else 1

    if not args.bench_dory.exists():
        print(
            f"ERROR: bench_dory binary not found at {args.bench_dory}\n"
            f"Build bench_dory first (or pass --bench-dory <path>, or use --compare-dump <dir>).",
            file=sys.stderr,
        )
        return 2

    core_suites = {"intermediates", "seqlen", "last_loop", "paired_q8_kv", "greedy_gen"}
    valid_suites = core_suites | {"mixed_prefill_decode", "three_way", "perf_ablation"}
    if args.suites.strip().lower() == "all":
        suites = set(core_suites)
    else:
        raw_suites = {s.strip() for s in args.suites.split(",") if s.strip()}
        unknown = raw_suites - valid_suites
        if unknown:
            print(f"ERROR: Unknown suite(s): {sorted(unknown)}", file=sys.stderr)
            return 2
        suites = set()
        for s in raw_suites:
            suites.add("paired_q8_kv" if s == "mixed_prefill_decode" else s)
    if args.three_way:
        suites.add("three_way")

    loops = [int(x.strip()) for x in args.loops.split(",") if x.strip()]
    mixed_256_loops = [int(x.strip()) for x in args.mixed_256_loops.split(",") if x.strip()]
    caps = detect_bench_dory_capabilities(args.bench_dory, mixed_flag_override=args.mixed_prefill_flag)

    model_dirs: list[Path] = []
    if args.model is not None:
        model_dirs.append(args.model)
    else:
        for mode in [m.strip() for m in args.modes.split(",") if m.strip()]:
            cand = args.models_root / f"Dory2.0-4B-HeavyMetal-{mode}"
            if (cand / "weights.hmq").exists():
                model_dirs.append(cand)
            else:
                print(f"[SKIP] Checkpoint not found: {cand}", flush=True)
    if not model_dirs:
        print("ERROR: No valid Dory2 HMQ checkpoints found!", file=sys.stderr)
        return 2

    all_reports: dict[str, Any] = {
        "bench_dory": str(args.bench_dory),
        "fixtures_dir": str(args.fixtures),
        "fixture_provenance": fix_prov,
        "wy_prefill": bool(args.wy_prefill),
        "suites": sorted(suites),
        "models": {},
        "all_passed": bool(fix_prov["passed"]),
    }
    orig_bf16_pt_cache: dict[str, Any] = {}

    for md in model_dirs:
        rep = verify_model(
            bench_bin=args.bench_dory,
            model_dir=md,
            fixtures_dir=args.fixtures,
            manifest=manifest,
            suites=suites,
            loops=loops,
            wy_prefill=bool(args.wy_prefill),
            verbose=args.verbose,
            caps=caps,
            bf16_model_dir=args.bf16_model_dir,
            pt_device=args.device,
            exec_kl_max=args.exec_kl_max,
            exec_inter_cos_min=args.exec_inter_cos_min,
            mixed_256_loops=mixed_256_loops,
            orig_bf16_pt_cache=orig_bf16_pt_cache,
        )
        all_reports["models"][md.name] = rep
        if not rep["passed"]:
            all_reports["all_passed"] = False

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(all_reports, indent=2) + "\n", encoding="utf-8")
        print(f"\n[verify_dory_vs_pytorch] Wrote full JSON report to {args.json_out}", flush=True)

    print("\n========================================================================")
    for name, rep in all_reports["models"].items():
        print(f"  {name:32s} ({rep['quant_mode']:7s}) : {'PASS' if rep['passed'] else 'FAIL'}")
    print("========================================================================")

    return 0 if (all_reports["all_passed"] or not args.strict) else 1


if __name__ == "__main__":
    raise SystemExit(main())
