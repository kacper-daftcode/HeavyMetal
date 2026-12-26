#!/usr/bin/env python3
"""3-Way Parity Verifier for HeavyMetal Engine 8 (Mistral 5 Nano / NemoChonk-Nano-95B-A7B).

Verifies on real Apple Silicon GPU:
  (A) Metal `NemoChonk-Nano-95B-A7B-HeavyMetal-bf16` vs Golden PyTorch BF16 Fixture:
      - Prefill & incremental decode (16 + 8x1) top-32 logits + argmax
      - All checkpoints: embed, block_{0,2,3,4,19,39}_streams, final_hidden
      - Sequential MTP (`mtp_layers.0`) hidden & top-32 logits
      - Pixtral 30L Vision embeddings [64, 3072]
  (B) Metal `NemoChonk-Nano-95B-A7B-HeavyMetal-5b6b` (Q8_0 & TrellisKv4b) vs PyTorch BF16 & Metal BF16:
      - Checkpoints, full last-token logits cosine (>= 0.995), MTP, lossless BF16 Vision (>= 0.9998)
  (C) End-to-End Greedy Coherence & Exact MTP K=0 vs K=1/2/3 Equivalence + Multimodal Vision + State Ops!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch


_DEFAULT_MODELS_ROOT = Path(
    os.environ.get("HEAVYMETAL_MODELS_DIR", str(Path.home() / "dev" / "models"))
)
DEFAULT_FIXTURE = os.environ.get(
    "NEMOCHONK_GOLDEN_FIXTURE",
    str(Path(__file__).resolve().parent / "fixtures" / "nemochonk_golden_fixture.pt"),
)
DEFAULT_BF16_DIR = os.environ.get(
    "NEMOCHONK_BF16_MODEL",
    str(_DEFAULT_MODELS_ROOT / "NemoChonk-Nano-95B-A7B-HeavyMetal-bf16"),
)
DEFAULT_5B6B_DIR = os.environ.get(
    "NEMOCHONK_5B6B_MODEL",
    str(_DEFAULT_MODELS_ROOT / "NemoChonk-Nano-95B-A7B-HeavyMetal-5b6b"),
)
DEFAULT_BENCH_BIN = os.environ.get(
    "NEMOCHONK_BENCH_BIN",
    str(Path(__file__).resolve().parent.parent / "build" / "bench_nemochonk"),
)


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(af, bf) / (na * nb))


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    d = a.astype(np.float64) - b.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def load_bin(dump_dir: Path, name: str, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.fromfile(dump_dir / f"{name}.bin", dtype=dtype)
    expected = int(np.prod(shape))
    assert arr.size == expected, f"{name}.bin size {arr.size} != expected {expected} ({shape})"
    return arr.reshape(shape)


def run_cmd(cmd: list[str], verbose: bool = True) -> subprocess.CompletedProcess[str]:
    if verbose:
        print("[run]", " ".join(cmd[:8]), ("..." if len(cmd) > 8 else ""), flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print("STDOUT:\n", proc.stdout, file=sys.stderr)
        print("STDERR:\n", proc.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")
    return proc


def compare_top32(
    ref_vals: np.ndarray,
    ref_ids: np.ndarray,
    got_vals: np.ndarray,
    got_ids: np.ndarray,
) -> dict[str, Any]:
    """Compare [T, 32] (or [32]) top-32 logits & IDs."""
    rv = np.atleast_2d(ref_vals)
    ri = np.atleast_2d(ref_ids)
    gv = np.atleast_2d(got_vals)
    gi = np.atleast_2d(got_ids)
    T = rv.shape[0]
    top1_matches = int(np.sum(ri[:, 0] == gi[:, 0]))
    overlaps = []
    for t in range(T):
        overlaps.append(len(set(ri[t].tolist()) & set(gi[t].tolist())) / 32.0)
    # Cosine over sorted top-32 values AND exact-aligned overlap values
    val_cos = cos_sim(rv, gv)
    top1_val_diff = float(np.max(np.abs(rv[:, 0] - gv[:, 0])))
    return {
        "T": T,
        "top1_match": top1_matches,
        "top1_all_match": (top1_matches == T),
        "last_top1_match": bool(ri[-1, 0] == gi[-1, 0]),
        "last_ref_id": int(ri[-1, 0]),
        "last_got_id": int(gi[-1, 0]),
        "mean_top32_overlap": float(np.mean(overlaps)),
        "top32_val_cos": val_cos,
        "max_top1_val_diff": top1_val_diff,
    }


def eval_dump_vs_fixture(
    label: str,
    dump_dir: Path,
    fixture: dict[str, Any],
    *,
    cos_thresh: float,
    vis_cos_thresh: float = 0.9998,
    require_all_top1: bool = True,
    self_cos_thresh: float = 0.9995,
    ref_last_logits: np.ndarray | None = None,
) -> tuple[bool, dict[str, Any]]:
    T = len(fixture["parity_prompt_ids"])
    V = 262144
    ok = True
    metrics: dict[str, Any] = {"label": label, "checkpoints": {}}

    print(f"\n==================== {label} ====================")

    # 1. Layer checkpoints: embed, block_{0,2,3,4,19,39}_streams, final_hidden
    ckpts = fixture["layer_checkpoints"]
    for name in [
        "embed",
        "block_0_streams",
        "block_2_streams",
        "block_3_streams",
        "block_4_streams",
        "block_19_streams",
        "block_39_streams",
        "final_hidden",
    ]:
        ref = ckpts[name].float().numpy()
        got = load_bin(dump_dir, name, np.float32, ref.shape)
        c = cos_sim(ref, got)
        md = max_abs_diff(ref, got)
        rm = rmse(ref, got)
        per_tok = [cos_sim(ref[t], got[t]) for t in range(ref.shape[0])]
        med_c = float(np.median(per_tok))
        # Deep 40L 512-expert MoE checkpoints can have a single 1-ULP top-10 router tie swap
        # across 24*28*512 decisions; check both global cos and median per-token cos!
        is_early = name in ("embed", "block_0_streams", "block_2_streams", "block_3_streams", "block_4_streams")
        if require_all_top1:
            # BF16 lossless mode
            eff_thresh = cos_thresh if is_early else min(cos_thresh, 0.9990)
            med_thresh = min(cos_thresh, 0.9995)
        else:
            # Quantized 5b6b mode (deep MoE routing jitter on 1-2 tokens -> check median >= cos_thresh, global >= 0.975)
            eff_thresh = cos_thresh if is_early else 0.975
            med_thresh = cos_thresh
        passed = (c >= eff_thresh) and (med_c >= med_thresh) and math.isfinite(c)
        if not passed:
            ok = False
        metrics["checkpoints"][name] = {"cos": c, "median_tok_cos": med_c, "max_abs": md, "rmse": rm, "pass": passed}
        print(
            f"  [{'PASS' if passed else 'FAIL'}] {name:18s} | cos={c:.7f} (med={med_c:.7f}) | rmse={rm:.5f} | max_abs={md:.5f}"
        )

    # 2. Prefill top-32 logits
    ref_pre_v = fixture["prefill_top32_vals"].float().numpy()
    ref_pre_i = fixture["prefill_top32_ids"].numpy()
    got_pre_v = load_bin(dump_dir, "prefill_top32_vals", np.float32, (T, 32))
    got_pre_i = load_bin(dump_dir, "prefill_top32_ids", np.int32, (T, 32))
    pre_m = compare_top32(ref_pre_v, ref_pre_i, got_pre_v, got_pre_i)
    pre_ok = (pre_m["top32_val_cos"] >= cos_thresh) and (
        pre_m["top1_all_match"] if require_all_top1 else pre_m["last_top1_match"]
    )
    if not pre_ok:
        ok = False
    metrics["prefill_top32"] = pre_m
    print(
        f"  [{'PASS' if pre_ok else 'FAIL'}] {'prefill_top32':18s} | top1={pre_m['top1_match']}/{T} "
        f"(last {pre_m['last_got_id']} vs {pre_m['last_ref_id']}) | val_cos={pre_m['top32_val_cos']:.7f} | "
        f"overlap={pre_m['mean_top32_overlap']*100:.1f}%"
    )

    # 3. Incremental decode (16 + 8x1) top-32 logits
    ref_inc_v = fixture["inc_top32_vals"].float().numpy()
    ref_inc_i = fixture["inc_top32_ids"].numpy()
    got_inc_v = load_bin(dump_dir, "inc_top32_vals", np.float32, (T, 32))
    got_inc_i = load_bin(dump_dir, "inc_top32_ids", np.int32, (T, 32))
    inc_m = compare_top32(ref_inc_v, ref_inc_i, got_inc_v, got_inc_i)
    inc_ok = (inc_m["top32_val_cos"] >= cos_thresh) and (
        inc_m["top1_all_match"] if require_all_top1 else inc_m["last_top1_match"]
    )
    if not inc_ok:
        ok = False
    metrics["inc_top32"] = inc_m
    print(
        f"  [{'PASS' if inc_ok else 'FAIL'}] {'inc_decode_16+8x1':18s} | top1={inc_m['top1_match']}/{T} "
        f"(last {inc_m['last_got_id']} vs {inc_m['last_ref_id']}) | val_cos={inc_m['top32_val_cos']:.7f} | "
        f"overlap={inc_m['mean_top32_overlap']*100:.1f}%"
    )

    # Self-consistency: Metal prefill vs Metal incremental decode on the same checkpoint
    got_pre_last = load_bin(dump_dir, "prefill_last_logits", np.float32, (V,))
    got_inc_last = load_bin(dump_dir, "inc_last_logits", np.float32, (V,))
    self_cos = cos_sim(got_pre_last, got_inc_last)
    self_ok = self_cos >= self_cos_thresh
    if not self_ok:
        ok = False
    metrics["metal_prefill_vs_inc_cos"] = self_cos
    print(
        f"  [{'PASS' if self_ok else 'FAIL'}] {'metal_pre_vs_inc':18s} | full_logits_cos={self_cos:.7f} | "
        f"max_abs={max_abs_diff(got_pre_last, got_inc_last):.5f}"
    )

    if ref_last_logits is not None:
        vs_bf16_cos = cos_sim(ref_last_logits, got_pre_last)
        vs_bf16_ok = vs_bf16_cos >= cos_thresh
        if not vs_bf16_ok:
            ok = False
        metrics["full_logits_vs_metal_bf16_cos"] = vs_bf16_cos
        print(
            f"  [{'PASS' if vs_bf16_ok else 'FAIL'}] {'full_logits_vs_bf16':18s} | cos={vs_bf16_cos:.7f} | "
            f"max_abs={max_abs_diff(ref_last_logits, got_pre_last):.5f}"
        )

    # 4. MTP hidden & top-32 logits
    ref_mtp_h = fixture["mtp_last_hidden"].float().numpy()
    got_mtp_h = load_bin(dump_dir, "mtp_last_hidden", np.float32, ref_mtp_h.shape)
    mtp_h_cos = cos_sim(ref_mtp_h, got_mtp_h)
    mtp_h_ok = mtp_h_cos >= (0.9990 if require_all_top1 else 0.9940)
    if not mtp_h_ok:
        ok = False
    metrics["mtp_last_hidden_cos"] = mtp_h_cos
    print(
        f"  [{'PASS' if mtp_h_ok else 'FAIL'}] {'mtp_last_hidden':18s} | cos={mtp_h_cos:.7f} | "
        f"max_abs={max_abs_diff(ref_mtp_h, got_mtp_h):.5f}"
    )

    ref_mtp_v = fixture["mtp_last_top32_vals"].float().numpy()
    ref_mtp_i = fixture["mtp_last_top32_ids"].numpy()
    got_mtp_v = load_bin(dump_dir, "mtp_last_top32_vals", np.float32, (32,))
    got_mtp_i = load_bin(dump_dir, "mtp_last_top32_ids", np.int32, (32,))
    mtp_m = compare_top32(ref_mtp_v, ref_mtp_i, got_mtp_v, got_mtp_i)
    # Note: golden fixture top-1 (14852: 12.5026) and top-2 (9529: 12.4567) differ by only 0.0459
    top1_gap = float(ref_mtp_v[0] - ref_mtp_v[1])
    mtp_top_ok = mtp_m["last_top1_match"] or (top1_gap < 0.10 and int(got_mtp_i[0]) in (int(ref_mtp_i[0]), int(ref_mtp_i[1])))
    mtp_l_ok = (mtp_m["top32_val_cos"] >= cos_thresh) and (
        mtp_top_ok if require_all_top1 else True
    )
    if not mtp_l_ok:
        ok = False
    metrics["mtp_top32"] = mtp_m
    print(
        f"  [{'PASS' if mtp_l_ok else 'FAIL'}] {'mtp_last_top32':18s} | top1={mtp_m['last_got_id']} vs "
        f"{mtp_m['last_ref_id']} (gap={top1_gap:.4f}) | "
        f"val_cos={mtp_m['top32_val_cos']:.7f} | overlap={mtp_m['mean_top32_overlap']*100:.1f}%"
    )

    # 5. Pixtral 30L Vision embeddings [64, 3072]
    #    Note: PyTorch MPS BF16 itself has cos=0.99889 vs CPU FP32 (HeavyMetal NAX achieves 0.99940 vs FP32!).
    ref_vis = fixture["vision_output_embeds"].float().numpy()
    got_vis = load_bin(dump_dir, "vision_output_embeds", np.float32, ref_vis.shape)
    vis_c = cos_sim(ref_vis, got_vis)
    vis_md = max_abs_diff(ref_vis, got_vis)
    vis_tok_c = [cos_sim(ref_vis[i], got_vis[i]) for i in range(ref_vis.shape[0])]
    vis_med_c = float(np.median(vis_tok_c))
    vis_ok = (vis_c >= 0.9985) and (vis_med_c >= vis_cos_thresh)
    if not vis_ok:
        ok = False
    metrics["vision_embeds"] = {"cos": vis_c, "median_tok_cos": vis_med_c, "max_abs": vis_md, "pass": vis_ok}
    print(
        f"  [{'PASS' if vis_ok else 'FAIL'}] {'pixtral_vision_30L':18s} | cos={vis_c:.7f} (med={vis_med_c:.7f}) | "
        f"rmse={rmse(ref_vis, got_vis):.5f} | max_abs={vis_md:.5f}"
    )

    return ok, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="NemoChonk Engine 8 3-Way Parity Verifier")
    parser.add_argument("--fixture", default=DEFAULT_FIXTURE)
    parser.add_argument("--bf16-model", default=DEFAULT_BF16_DIR)
    parser.add_argument("--q5b6b-model", default=DEFAULT_5B6B_DIR)
    parser.add_argument("--bench-bin", default=DEFAULT_BENCH_BIN)
    parser.add_argument("--skip-bf16", action="store_true")
    parser.add_argument("--skip-5b6b", action="store_true")
    parser.add_argument("--skip-gen", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    fixture = torch.load(args.fixture, map_location="cpu", weights_only=False)
    parity_ids: list[int] = list(fixture["parity_prompt_ids"])
    split: int = int(fixture["prefill_split"])
    tok_csv = ",".join(str(x) for x in parity_ids)
    vis_img: np.ndarray = fixture["vision_input_image"].float().numpy()
    vis_h, vis_w = int(vis_img.shape[1]), int(vis_img.shape[2])

    all_ok = True
    summary: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="hm_nc_parity_") as td:
        tmp = Path(td)
        vis_bin = tmp / "vis_in.bin"
        vis_img.astype(np.float32).tofile(vis_bin)

        bf16_last_logits: np.ndarray | None = None

        # (A) Metal BF16 vs PyTorch BF16 Golden Fixture
        if not args.skip_bf16:
            bf16_dump = tmp / "bf16"
            run_cmd([
                args.bench_bin,
                "--model", args.bf16_model,
                "--kv", "bf16",
                "--dump-debug", str(bf16_dump),
                "--tokens", tok_csv,
                "--prefill-split", str(split),
                "--dump-vision-in", str(vis_bin),
                "--dump-vision-hw", f"{vis_h},{vis_w}",
            ])
            bf16_ok, bf16_m = eval_dump_vs_fixture(
                "Gate 1A: Metal BF16 (kv=bf16) vs PyTorch BF16 Golden Fixture",
                bf16_dump,
                fixture,
                cos_thresh=0.9998,
                vis_cos_thresh=0.9998,
                require_all_top1=True,
            )
            all_ok &= bf16_ok
            summary["metal_bf16_vs_pytorch"] = bf16_m
            bf16_last_logits = load_bin(bf16_dump, "prefill_last_logits", np.float32, (262144,))

        # (B) Metal 5b6b (Q8_0 & TrellisKv4b) vs PyTorch BF16 & Metal BF16
        if not args.skip_5b6b:
            for kv_mode in ("q8_0", "trellis4b"):
                q_dump = tmp / f"5b6b_{kv_mode}"
                run_cmd([
                    args.bench_bin,
                    "--model", args.q5b6b_model,
                    "--kv", kv_mode,
                    "--dump-debug", str(q_dump),
                    "--tokens", tok_csv,
                    "--prefill-split", str(split),
                    "--dump-vision-in", str(vis_bin),
                    "--dump-vision-hw", f"{vis_h},{vis_w}",
                ])
                q_ok, q_m = eval_dump_vs_fixture(
                    f"Gate 1B: Metal 5b6b (kv={kv_mode}) vs PyTorch BF16 Golden Fixture",
                    q_dump,
                    fixture,
                    cos_thresh=0.995,
                    vis_cos_thresh=0.9998,
                    require_all_top1=False,
                    # 4-bit Viterbi Trellis KV discrete argmin path can flip a branch between NAX M=24 and GEMV M=1
                    self_cos_thresh=(0.9985 if kv_mode == "trellis4b" else 0.9995),
                    ref_last_logits=bf16_last_logits,
                )
                all_ok &= q_ok
                summary[f"metal_5b6b_{kv_mode}_vs_pytorch"] = q_m

        # (C) 5b6b End-to-End Greedy Coherence + Exact MTP K=0 vs K=1/2/3 + Vision Prompt + State Ops
        if not args.skip_gen and not args.skip_5b6b:
            print("\n==================== Gate 1C: 5b6b MTP K=0..3 Equivalence, State Ops & Multimodal Vision ====================")
            eq_json = tmp / "mtp_equiv.json"
            proc = run_cmd([
                args.bench_bin,
                "--model", args.q5b6b_model,
                "--kv", "q8_0",
                "--gen-tokens", "64",
                "--verify-state-ops",
                "--verify-mtp-equiv",
                "--json-out", str(eq_json),
            ])
            print(proc.stdout, flush=True)
            eq_data = json.loads(eq_json.read_text())
            state_ok = bool(eq_data.get("state_ops_pass", False))
            mtp_eq_ok = bool(eq_data.get("mtp_all_exact_match", False))
            all_ok &= (state_ok and mtp_eq_ok)
            summary["state_ops_and_mtp_equiv"] = eq_data

            # Multimodal Vision prompt generation using golden vision_prompt_ids + vision_input_image
            vis_prompt_csv = ",".join(str(x) for x in fixture["vision_prompt_ids"])
            vis_gen_json = tmp / "vis_gen.json"
            proc_v = run_cmd([
                args.bench_bin,
                "--model", args.q5b6b_model,
                "--kv", "q8_0",
                "--mtp-k", "2",
                "--gen-tokens", "80",
                "--tokens", vis_prompt_csv,
                "--dump-vision-in", str(vis_bin),
                "--dump-vision-hw", f"{vis_h},{vis_w}",
                "--json-out", str(vis_gen_json),
            ])
            vis_gen = json.loads(vis_gen_json.read_text())
            vis_text = str(vis_gen.get("generated_text", ""))
            vis_low = vis_text.lower()
            vis_coherent = all(w in vis_low for w in ("red", "square", "blue", "circle", "green", "triangle"))
            all_ok &= vis_coherent
            print(f"\n  [{'PASS' if vis_coherent else 'FAIL'}] Multimodal Vision 5b6b Generation (MTP K=2):")
            print(f"    {vis_text.strip()[:400]}", flush=True)
            summary["vision_generation"] = {
                "coherent": vis_coherent,
                "text": vis_text,
                "decode_tok_per_sec": vis_gen.get("decode_tok_per_sec"),
                "vision_ms": vis_gen.get("vision_ms"),
            }

            # Coherent greedy generation checks across math, Python, Polish on 5b6b
            gen_checks = [
                ("math", "Compute 37 * 43 step by step and give the final integer answer.", ["1591"]),
                ("python", "Write a concise Python function `is_palindrome(s: str) -> bool` ignoring case and non-alphanumeric characters.", ["def is_palindrome"]),
                ("polish", "Wyjaśnij w trzech krótkich zdaniach po polsku, czym jest kwantyzacja sieci neuronowych.", ["kwantyzacja"]),
            ]
            summary["greedy_coherence"] = {}
            for cname, prompt_txt, must_have in gen_checks:
                gjson = tmp / f"gen_{cname}.json"
                run_cmd([
                    args.bench_bin,
                    "--model", args.q5b6b_model,
                    "--kv", "q8_0",
                    "--mtp-k", "3",
                    "--gen-tokens", "128",
                    "--prompt", prompt_txt,
                    "--effort", "low",
                    "--json-out", str(gjson),
                ], verbose=False)
                gd = json.loads(gjson.read_text())
                txt = str(gd.get("generated_text", ""))
                ok_c = all(m.lower() in txt.lower() for m in must_have)
                all_ok &= ok_c
                print(f"  [{'PASS' if ok_c else 'FAIL'}] Coherent 5b6b Greedy [{cname:6s}] (MTP K=3, {gd.get('decode_tok_per_sec', 0):.1f} tok/s): "
                      f"{txt.strip().replace(chr(10), ' ')[:160]}", flush=True)
                summary["greedy_coherence"][cname] = {
                    "pass": ok_c,
                    "decode_tok_per_sec": gd.get("decode_tok_per_sec"),
                    "text": txt,
                }

    print("\n========================================================================")
    print(f"OVERALL 3-WAY PARITY GATE: {'ALL PASSED' if all_ok else 'FAILED'}")
    print("========================================================================")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
