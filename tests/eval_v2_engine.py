#!/usr/bin/env python3
"""End-to-end M2/M3 Quality Gate for HeavyMetal Qwen4Engine vs exact PyTorch BF16 Teacher.

Runs the exact fitq v2 multi-domain eval tokens through:
  1. HeavyMetal C++20/Metal 4.1 engine (`hm-generate --dump-logits`)
  2. Exact PyTorch BF16 teacher (40 layers + lossless BF16 PLE + BF16 lm_head)
and computes exact KL(teacher || HeavyMetal), Top-1 agreement, High-Confidence flip rate, and ΔPPL.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

# Optional external reference eval repo path (set HM_FITQ_ROOT env var)
FITQ_ROOT = Path(os.environ.get("HM_FITQ_ROOT", ""))
if str(FITQ_ROOT) and str(FITQ_ROOT) not in sys.path:
    sys.path.insert(0, str(FITQ_ROOT))

from fitq.convert.arch import load_arch
from fitq.convert.runtime.mps_compat import empty_cache
from fitq.eval import (
    _compute_logit_tensors,
    _effective_batch_size,
    _load_eval_tokens,
    _run_batched_embed,
    _run_batched_layer,
    _summarize_token_slice,
)
from fitq.text import ingest as text_ingest


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hm-bin", default=str(repo_root / "build" / "hm-generate"))
    ap.add_argument("--hm-model", default=os.environ.get("HM_TEST_QWEN4_DIR", ""))
    ap.add_argument("--bf16-model", default=os.environ.get("HM_TEST_QWEN4_SRC_DIR", ""))
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--max-kl", type=float, default=0.025)
    ap.add_argument("--extra-arg", action="append", default=[])
    a = ap.parse_args()

    t0 = time.time()
    bf16_dir = Path(a.bf16_model)
    ev_spec = text_ingest.default_eval_source()
    text_specs = [ev_spec if isinstance(ev_spec, str) else ev_spec[0]]
    dom_weights = dict(text_ingest.DEFAULT_EVAL_DOMAIN_WEIGHTS)

    ids, _valid_mask, score_mask, text_info = _load_eval_tokens(
        text_specs,
        bf16_dir,
        max_rows=a.rows,
        seq_len=a.seq_len,
        domain_weights=dom_weights,
        score_tokens="auto",
        trust_remote_code=True,
    )
    R, S = int(ids.shape[0]), int(ids.shape[1])
    print(
        f"[eval_v2_engine] Loaded v2 eval tokens: R={R}, S={S}, "
        f"scored={text_info['scored_tokens']:,}/{text_info['total_valid_tokens']:,}, "
        f"mode={text_info['score_tokens_mode']}",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="hm_eval_") as tmpd:
        in_path = Path(tmpd) / "ids.bin"
        out_path = Path(tmpd) / "hm_logits.bin"
        with open(in_path, "wb") as f:
            f.write(struct.pack("<II", R, S))
            f.write(ids.cpu().numpy().astype(np.int32).tobytes())

        cmd = [
            a.hm_bin,
            "--model", a.hm_model,
            "--max-seq", str(max(S + 64, 4096)),
            "--dump-logits", str(in_path), str(out_path),
            *a.extra_arg,
        ]
        print(f"[eval_v2_engine] Running HeavyMetal engine: {' '.join(cmd)}", flush=True)
        th0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"[eval_v2_engine] HeavyMetal forward completed in {time.time() - th0:.2f} s", flush=True)

        # Compute or load cached exact PyTorch BF16 Teacher hidden states
        dev = torch.device(a.device)
        eff_bs = _effective_batch_size(min(4, R), S, device=dev)
        arch = load_arch(bf16_dir, device=dev, dtype=torch.bfloat16)
        manifest = json.loads((Path(a.hm_model) / "manifest.json").read_text(encoding="utf-8"))
        vocab = int(manifest["config"]["vocab_size"])
        hm_logits = np.memmap(out_path, dtype=np.float32, mode="r", shape=(R, S, vocab))

        teacher_cache = Path(f"/tmp/hm_teacher_r{R}_s{S}.pt")
        with torch.no_grad():
            if teacher_cache.exists():
                print(f"[eval_v2_engine] Loading cached BF16 teacher hidden states from {teacher_cache}", flush=True)
                orig_h = torch.load(teacher_cache, map_location="cpu", weights_only=True)
            else:
                print(f"[eval_v2_engine] Running exact PyTorch BF16 Teacher (40 layers, bs={eff_bs})...", flush=True)
                tt0 = time.time()
                orig_h = _run_batched_embed(arch, ids, eff_bs).cpu()
                for l in range(arch.n_layers):
                    layer = arch.build_layer(l)
                    with arch.ple_cache([l], ids):
                        orig_h = _run_batched_layer(
                            arch, layer, l, orig_h, ids, eff_bs, takes_app=False, app=0
                        ).cpu()
                    if dev.type == "mps":
                        torch.mps.synchronize()
                    del layer
                    if (l + 1) % 10 == 0:
                        gc.collect()
                        empty_cache(dev)
                        print(f"  teacher layer {l + 1:2d}/{arch.n_layers} ({time.time() - tt0:.1f}s)", flush=True)
                torch.save(orig_h, teacher_cache)
                print(f"[eval_v2_engine] Cached BF16 teacher hidden states -> {teacher_cache}", flush=True)

            orig_head = arch.head_weight().to(device=dev, dtype=arch.dtype)
            pred_len = S - 1
            score_mask_np = score_mask.cpu().numpy().astype(np.bool_)
            hc_threshold = 0.8

            kl_rows = np.zeros((R, pred_len), dtype=np.float64)
            top1_rows = np.zeros((R, pred_len), dtype=np.bool_)
            top5_rows = np.zeros((R, pred_len), dtype=np.bool_)
            hcm_rows = np.zeros((R, pred_len), dtype=np.bool_)
            hcf_rows = np.zeros((R, pred_len), dtype=np.bool_)
            no_rows = np.zeros((R, pred_len), dtype=np.float64)
            nq_rows = np.zeros((R, pred_len), dtype=np.float64)

            for r in range(R):
                active_idx = torch.nonzero(score_mask[r].reshape(-1), as_tuple=False).squeeze(-1)
                if active_idx.numel() == 0:
                    continue
                oh_f = arch.final(orig_h[r : r + 1].to(dev, arch.dtype))[:, :pred_len, :]
                oh = oh_f.reshape(-1, oh_f.shape[-1])
                tgt = ids[r, 1:].to(dev).reshape(-1)
                act_dev = active_idx.to(dev)
                act_np = active_idx.cpu().numpy()

                oh_act = oh.index_select(0, act_dev)
                tgt_act = tgt.index_select(0, act_dev)

                # Load corresponding HeavyMetal FP32 logits for scored positions
                ql_np = np.array(hm_logits[r, act_np, :], dtype=np.float32)
                ql_all = torch.from_numpy(ql_np).to(dev)

                # Compute exact logit cosine similarity on first few scored tokens as sanity check
                ol_all = arch.logits(oh_act, orig_head).float()
                if r == 0:
                    cos_l = torch.nn.functional.cosine_similarity(ol_all, ql_all, dim=-1).mean().item()
                    max_d = (ol_all - ql_all).abs().max().item()
                    print(f"[eval_v2_engine] Row 0 logit cos_sim={cos_l:.6f}, max_abs_diff={max_d:.4f}", flush=True)

                kl_t, t1_t, t5_t, hcm_t, hcf_t, no_t, nq_t, ok = _compute_logit_tensors(
                    ol_all, ql_all, tgt_act, hc_threshold=hc_threshold
                )
                assert bool(ok.item()), "non-finite or negative KL!"
                rm = score_mask_np[r]
                kl_rows[r, rm] = kl_t.detach().cpu().numpy().astype(np.float64)
                top1_rows[r, rm] = t1_t.detach().cpu().numpy().astype(np.bool_)
                top5_rows[r, rm] = t5_t.detach().cpu().numpy().astype(np.bool_)
                hcm_rows[r, rm] = hcm_t.detach().cpu().numpy().astype(np.bool_)
                hcf_rows[r, rm] = hcf_t.detach().cpu().numpy().astype(np.bool_)
                no_rows[r, rm] = no_t.detach().cpu().numpy().astype(np.float64)
                nq_rows[r, rm] = nq_t.detach().cpu().numpy().astype(np.float64)
                del oh, oh_act, tgt, tgt_act, ol_all, ql_all
            empty_cache(dev)

            ov = _summarize_token_slice(
                kl_rows, top1_rows, top5_rows, hcm_rows, hcf_rows, no_rows, nq_rows,
                mask=score_mask_np, hc_threshold=hc_threshold,
            )
            print("\n=== HeavyMetal End-to-End Quality Gate vs Exact PyTorch BF16 Teacher ===")
            print(f"  Scored tokens : {int(score_mask_np.sum()):,} (R={R}, S={S})")
            print(f"  Mean KL       : {ov['kl_mean']:.6f}  (gate <= {a.max_kl:.4f})")
            print(f"  Top-1 Match   : {ov['top1_match'] * 100:.2f}%")
            print(f"  Top-5 Match   : {ov['top5_match'] * 100:.2f}%")
            print(f"  HC Flips      : {ov['hc_flips']}/{ov['hc_total']} ({ov['hc_flip_rate'] * 100:.3f}%)")
            print(f"  Teacher PPL   : {ov.get('orig_ppl', float('nan')):.4f}")
            print(f"  HeavyMetal PPL: {ov.get('quant_ppl', float('nan')):.4f} ({ov['rel_delta_ppl_pct']:+.2f}%)")
            print(f"  Total elapsed : {time.time() - t0:.1f} s")

            if ov["kl_mean"] > a.max_kl:
                print(f"\n[eval_v2_engine] FAILED QUALITY GATE: KL {ov['kl_mean']:.6f} > {a.max_kl:.4f}")
                return 1
            print("\n[eval_v2_engine] QUALITY GATE PASSED!")
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
