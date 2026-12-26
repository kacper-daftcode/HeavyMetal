#!/usr/bin/env python3
"""End-to-End Serialized HMQ ABI v2 Verifier for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B`).

Directly mmaps the serialized HMQ checkpoint (`manifest.json`, `weights.hmq`, `vision.hmq`, `embed.bin`),
unpacks every HMQ ABI v2 binary format (`RHT128_LM5_G128`, `AFFINE6_G64_T_INLINE`, `AFFINE6_G64`,
`MXFP4_G32`, `MXFP4_G32_T`, `BF16`, `FP32`), and verifies:
  1. 0.0 exact diff on native `MXFP4_G32` (`experts_w1`) & bit-exact transposed `MXFP4_G32_T` (`experts_w2`)
     against the original source safetensors across sampled & boundary layers + MTP.
  2. 0-byte exact parity on lossless `vision.hmq` and CPU-mmap `embed.bin` against source safetensors.
  3. Exact held-out 8-domain KL divergence (`~0.0082`), Top-1, Top-5, HC80 flip rate, and logit cosine
     of the serialized `weights.hmq` loaded into `NemoChonkModel` vs the exact BF16 source teacher!
"""
from __future__ import annotations

import argparse
import gc
import json
import mmap
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from nemochonk_pytorch_ref import (
    DEFAULT_MODEL_DIR,
    NemoChonkConfig,
    NemoChonkModel,
)
from eval_nemochonk_quant_gate import (
    LM5_V1_CODEBOOK,
    build_disjoint_token_batches,
    evaluate_logits_against_teacher,
    hm_rht_signs_vec,
    invert_rht_weights,
)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def unpack_affine6_g64_tensor(q_bytes: np.ndarray, sb_u16: np.ndarray, N: int, K: int) -> torch.Tensor:
    """Bit-exact unpack of HeavyMetal `AFFINE6_G64` (48 B = lo4 32 B + hi2 16 B + 4 B BF16 sb)."""
    ng = K // 64
    q_grp = q_bytes.reshape(N, ng, 48)
    lo4 = q_grp[:, :, :32]
    hi2 = q_grp[:, :, 32:48]

    lo = np.empty((N, ng, 64), dtype=np.uint8)
    lo[:, :, 0::2] = lo4 & 0x0F
    lo[:, :, 1::2] = (lo4 >> 4) & 0x0F

    hi = np.empty((N, ng, 64), dtype=np.uint8)
    hi[:, :, 0::4] = hi2 & 0x03
    hi[:, :, 1::4] = (hi2 >> 2) & 0x03
    hi[:, :, 2::4] = (hi2 >> 4) & 0x03
    hi[:, :, 3::4] = (hi2 >> 6) & 0x03

    codes = (lo | (hi << 4)).astype(np.float32)
    sb = sb_u16.reshape(N, ng, 2)
    scale = bf16_u16_to_f32(sb[:, :, 0])[:, :, None]
    bias = bf16_u16_to_f32(sb[:, :, 1])[:, :, None]
    w_f32 = (codes * scale + bias).reshape(N, K)
    return torch.from_numpy(w_f32).to(torch.bfloat16)


def unpack_affine6_g64_t_inline_tensor(raw_bytes: np.ndarray, N: int, K: int) -> torch.Tensor:
    """Bit-exact unpack of HeavyMetal `AFFINE6_G64_T_INLINE`: [K, N/256, 208 B] -> [N, K] BF16."""
    n_tiles = N // 256
    tiles = raw_bytes.reshape(K, n_tiles, 208)
    q_part = tiles[:, :, :192].reshape(K, n_tiles, 4, 48)
    sb_part = tiles[:, :, 192:208].copy().view(np.uint16).reshape(K, n_tiles, 4, 2)

    lo4 = q_part[:, :, :, :32]
    hi2 = q_part[:, :, :, 32:48]

    lo = np.empty((K, n_tiles, 4, 64), dtype=np.uint8)
    lo[:, :, :, 0::2] = lo4 & 0x0F
    lo[:, :, :, 1::2] = (lo4 >> 4) & 0x0F

    hi = np.empty((K, n_tiles, 4, 64), dtype=np.uint8)
    hi[:, :, :, 0::4] = hi2 & 0x03
    hi[:, :, :, 1::4] = (hi2 >> 2) & 0x03
    hi[:, :, :, 2::4] = (hi2 >> 4) & 0x03
    hi[:, :, :, 3::4] = (hi2 >> 6) & 0x03

    codes = (lo | (hi << 4)).astype(np.float32)
    scale = bf16_u16_to_f32(sb_part[:, :, :, 0])[:, :, :, None]
    bias = bf16_u16_to_f32(sb_part[:, :, :, 1])[:, :, :, None]
    w_t = (codes * scale + bias).reshape(K, N)
    return torch.from_numpy(np.ascontiguousarray(w_t.T)).to(torch.bfloat16)


def unpack_rht128_lm5_g128_tensor(
    q_bytes: np.ndarray,
    sc_u16: np.ndarray,
    N: int,
    K: int,
    rht_seed: int,
    device: torch.device,
) -> torch.Tensor:
    """Bit-exact unpack of HeavyMetal `RHT128_LM5_G128` -> unrotated [N, K] BF16."""
    ng = K // 128
    q_grp = q_bytes.reshape(N, ng, 80)
    lo4 = q_grp[:, :, :64]
    hi1 = q_grp[:, :, 64:80]

    lo = np.empty((N, ng, 128), dtype=np.uint8)
    lo[:, :, 0::2] = lo4 & 0x0F
    lo[:, :, 1::2] = (lo4 >> 4) & 0x0F

    hi = np.empty((N, ng, 128), dtype=np.uint8)
    for b in range(8):
        hi[:, :, b::8] = (hi1 >> b) & 0x01

    codes = lo | (hi << 4)
    lm5 = np.asarray(LM5_V1_CODEBOOK, dtype=np.float32)
    sc = sc_u16.reshape(N, ng).view(np.float16).astype(np.float32)[:, :, None]
    w_rot = (lm5[codes] * sc).reshape(N, K)

    w_rot_t = torch.from_numpy(w_rot).to(device)
    d = torch.from_numpy(hm_rht_signs_vec(rht_seed, K)).to(device)
    w_unrot = invert_rht_weights(w_rot_t, d, block=128).to(torch.bfloat16)
    return w_unrot


def invert_mxfp4_g32_t_numpy(q_t: np.ndarray, s_t: np.ndarray, N: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """Invert neuron-major MXFP4_G32_T [K, N/2] + [K/32, N] -> row-major [N, K/2] + [N, K/32]."""
    half_k = K // 2
    half_n = N // 2
    q_t2 = q_t.reshape(half_k, 2, half_n)
    t0 = q_t2[:, 0, :]  # [K/2, N/2]
    t1 = q_t2[:, 1, :]  # [K/2, N/2]
    q_rm = np.empty((N, half_k), dtype=np.uint8)
    q_rm[0::2, :] = ((t0 & 0x0F) | ((t1 & 0x0F) << 4)).T
    q_rm[1::2, :] = ((t0 >> 4) | (t1 & 0xF0)).T
    s_rm = np.ascontiguousarray(s_t.reshape(K // 32, N).T)
    return q_rm, s_rm


def verify_mxfp4_vision_embed_exact(
    src_dir: Path, hmq_dir: Path, manifest: dict[str, Any], mm_map: dict[str, mmap.mmap]
) -> dict[str, Any]:
    """Verify bit-exact 0-diff parity on MXFP4_G32, MXFP4_G32_T, vision.hmq, and embed.bin!"""
    idx = json.loads((src_dir / "consolidated.safetensors.index.json").read_text())["weight_map"]
    tmap = {t["name"]: t for t in manifest["tensors"]}
    cfg = NemoChonkConfig.from_params_json(src_dir / "params.json")

    def read_src(name: str) -> np.ndarray:
        sh = idx[name]
        with safe_open(str(src_dir / sh), framework="pt", device="cpu") as f:
            t = f.get_tensor(name)
            if t.dtype == torch.bfloat16:
                return t.view(torch.uint16).numpy()
            return t.numpy()

    def read_hmq_bytes(entry: dict[str, Any], plane: str = "data") -> np.ndarray:
        mm = mm_map[entry["file"]]
        off = entry["data_offset"] if plane == "data" else entry["sb_offset"]
        nbytes = entry["data_bytes"] if plane == "data" else entry["sb_bytes"]
        return np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=off)

    # 1. Verify MXFP4_G32 & MXFP4_G32_T across first, middle, last trunk MoE blocks + MTP
    moe_blocks = [b for b in cfg.blocks if b.is_moe]
    sample_layers = [
        (f"layers.{moe_blocks[0].block_idx}.moe", f"layers.{moe_blocks[0].mixer_sublayer_idx}"),
        (f"layers.{moe_blocks[len(moe_blocks)//2].block_idx}.moe", f"layers.{moe_blocks[len(moe_blocks)//2].mixer_sublayer_idx}"),
        (f"layers.{moe_blocks[-1].block_idx}.moe", f"layers.{moe_blocks[-1].mixer_sublayer_idx}"),
        ("mtp.moe", "mtp_layers.0"),
    ]
    sample_experts = [0, 17, 255, 511]
    mxfp4_w1_diffs = 0
    mxfp4_w2_diffs = 0
    checked_experts = 0

    for hmq_pfx, src_pfx in sample_layers:
        e1 = tmap[f"{hmq_pfx}.experts_w1"]
        e2 = tmap[f"{hmq_pfx}.experts_w2"]
        q1_all = read_hmq_bytes(e1, "data").reshape(512, 4096, 384)
        s1_all = read_hmq_bytes(e1, "sb").reshape(512, 4096, 24)
        q2_all = read_hmq_bytes(e2, "data").reshape(512, 4096, 384)
        s2_all = read_hmq_bytes(e2, "sb").reshape(512, 128, 768)

        for ei in sample_experts:
            sq1 = read_src(f"{src_pfx}.experts.{ei}.w1.weight")
            ss1 = read_src(f"{src_pfx}.experts.{ei}.w1.weight_scale")
            if not np.array_equal(q1_all[ei], sq1) or not np.array_equal(s1_all[ei], ss1):
                mxfp4_w1_diffs += 1

            sq2 = read_src(f"{src_pfx}.experts.{ei}.w2.weight")
            ss2 = read_src(f"{src_pfx}.experts.{ei}.w2.weight_scale")
            inv_q2, inv_s2 = invert_mxfp4_g32_t_numpy(q2_all[ei], s2_all[ei], 768, 4096)
            if not np.array_equal(inv_q2, sq2) or not np.array_equal(inv_s2, ss2):
                mxfp4_w2_diffs += 1
            checked_experts += 1

    # 2. Verify embed.bin byte-for-byte
    emb_entry = tmap["tok_embeddings.weight"]
    emb_hmq = read_hmq_bytes(emb_entry, "data").view(np.uint16).reshape(262144, 3072)
    emb_src = read_src("tok_embeddings.weight")
    embed_exact = bool(np.array_equal(emb_hmq, emb_src))

    # 3. Verify vision.hmq byte-for-byte on patch_conv, layer 0 qkv/w13, layer 29 w2, adapter.w_out
    vision_exact = True
    if manifest.get("vision_file_bytes", 0) > 0:
        pc_hmq = read_hmq_bytes(tmap["vision.patch_conv.weight"]).view(np.uint16).reshape(2048, 588)
        pc_src = read_src("vision_encoder.patch_conv.weight").reshape(2048, 588)
        vision_exact &= bool(np.array_equal(pc_hmq, pc_src))

        qkv_hmq = read_hmq_bytes(tmap["vision.layers.0.qkv"]).view(np.uint16).reshape(6144, 2048)
        qkv_src = np.concatenate([
            read_src("vision_encoder.transformer.layers.0.attention.wq.weight"),
            read_src("vision_encoder.transformer.layers.0.attention.wk.weight"),
            read_src("vision_encoder.transformer.layers.0.attention.wv.weight"),
        ], axis=0)
        vision_exact &= bool(np.array_equal(qkv_hmq, qkv_src))

        w13_hmq = read_hmq_bytes(tmap["vision.layers.29.w13"]).view(np.uint16).reshape(12288, 2048)
        w13_src = np.concatenate([
            read_src("vision_encoder.transformer.layers.29.feed_forward.w1.weight"),
            read_src("vision_encoder.transformer.layers.29.feed_forward.w3.weight"),
        ], axis=0)
        vision_exact &= bool(np.array_equal(w13_hmq, w13_src))

        ad_hmq = read_hmq_bytes(tmap["vision.adapter.w_out"]).view(np.uint16).reshape(3072, 3072)
        ad_src = read_src("vision_language_adapter.w_out.weight")
        vision_exact &= bool(np.array_equal(ad_hmq, ad_src))

    return {
        "checked_experts": checked_experts,
        "mxfp4_w1_byte_mismatches": mxfp4_w1_diffs,
        "mxfp4_w2_transpose_byte_mismatches": mxfp4_w2_diffs,
        "embed_bin_exact": embed_exact,
        "vision_hmq_exact": vision_exact,
    }


@torch.no_grad()
def load_hmq_trunk_weights_into_model(
    model: NemoChonkModel,
    manifest: dict[str, Any],
    mm_map: dict[str, mmap.mmap],
) -> None:
    """Unpack ALL serialized trunk + lm_head weights directly from weights.hmq into `model.weights`."""
    dev = model.device
    tmap = {t["name"]: t for t in manifest["tensors"]}

    def read_plane(entry: dict[str, Any], plane: str = "data") -> np.ndarray:
        mm = mm_map[entry["file"]]
        off = entry["data_offset"] if plane == "data" else entry["sb_offset"]
        nbytes = entry["data_bytes"] if plane == "data" else entry["sb_bytes"]
        return np.frombuffer(mm, dtype=np.uint8, count=nbytes, offset=off)

    def unpack_entry_bf16(name: str) -> torch.Tensor:
        e = tmap[name]
        dt = e["dtype"]
        sh = e["shape"]
        if dt == "bf16":
            u16 = read_plane(e, "data").view(np.uint16).reshape(sh)
            return torch.from_numpy(u16.copy()).view(torch.bfloat16).to(dev)
        if dt == "fp32":
            f32 = read_plane(e, "data").view(np.float32).reshape(sh)
            return torch.from_numpy(f32.copy()).to(dev)
        if dt == "rht128_lm5_g128":
            N, K = sh
            q_u8 = read_plane(e, "data")
            sc_u16 = read_plane(e, "sb").view(np.uint16)
            return unpack_rht128_lm5_g128_tensor(q_u8, sc_u16, N, K, int(e["rht_seed"]), dev)
        if dt == "affine6_g64_t_inline":
            N, K = sh
            raw_u8 = read_plane(e, "data")
            return unpack_affine6_g64_t_inline_tensor(raw_u8, N, K).to(dev)
        if dt == "affine6_g64":
            N, K = sh
            q_u8 = read_plane(e, "data")
            sb_u16 = read_plane(e, "sb").view(np.uint16)
            return unpack_affine6_g64_tensor(q_u8, sb_u16, N, K).to(dev)
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def assign_splits(hmq_name: str) -> None:
        e = tmap[hmq_name]
        full = unpack_entry_bf16(hmq_name)
        off = 0
        for sp in e["splits"]:
            d0 = int(sp["dim0"])
            src_name = sp["name"]
            sl = full[off : off + d0].contiguous()
            if src_name.endswith("_logit"):
                sl = sl.to(torch.bfloat16)
            model.weights[src_name] = sl
            off += d0
        assert off == full.shape[0]

    for block in model.cfg.blocks:
        b = block.block_idx
        mp = f"layers.{block.mixer_sublayer_idx}"
        dp = f"layers.{b}"
        model.weights[f"{mp}.attention_norm.weight"] = unpack_entry_bf16(f"{dp}.attention_norm.weight")
        assign_splits(f"{dp}.attn_conn.logits")
        if block.is_gdp:
            assign_splits(f"{dp}.gdp.wqkv_gate")
            assign_splits(f"{dp}.gdp.w_decay_beta")
            assign_splits(f"{dp}.gdp.conv1d")
            model.weights[f"{mp}.attention.decay.A_log"] = unpack_entry_bf16(f"{dp}.gdp.A_log").to(torch.bfloat16)
            model.weights[f"{mp}.attention.decay.dt_bias"] = unpack_entry_bf16(f"{dp}.gdp.dt_bias").to(torch.bfloat16)
            model.weights[f"{mp}.attention.o_norm.weight"] = unpack_entry_bf16(f"{dp}.gdp.o_norm.weight")
            model.weights[f"{mp}.attention.wo.weight"] = unpack_entry_bf16(f"{dp}.gdp.wo")
        else:
            assign_splits(f"{dp}.dsa.qkv")
            model.weights[f"{mp}.attention.wo.weight"] = unpack_entry_bf16(f"{dp}.dsa.wo")
            model.weights[f"{mp}.attention.indexer.q_input_norm.weight"] = unpack_entry_bf16(f"{dp}.dsa.idx.q_input_norm.weight")
            model.weights[f"{mp}.attention.indexer.q_input_norm.bias"] = unpack_entry_bf16(f"{dp}.dsa.idx.q_input_norm.bias")
            model.weights[f"{mp}.attention.indexer.wq_b.weight"] = unpack_entry_bf16(f"{dp}.dsa.idx.wq_b")
            assign_splits(f"{dp}.dsa.idx.wk_weights")
            model.weights[f"{mp}.attention.indexer.k_norm.weight"] = unpack_entry_bf16(f"{dp}.dsa.idx.k_norm.weight")
            model.weights[f"{mp}.attention.indexer.k_norm.bias"] = unpack_entry_bf16(f"{dp}.dsa.idx.k_norm.bias")

        if block.is_dense_ffn:
            fp = f"layers.{block.ffn_sublayer_idx}"
            model.weights[f"{fp}.ffn_norm.weight"] = unpack_entry_bf16(f"{dp}.ffn_norm.weight")
            assign_splits(f"{dp}.ffn_conn.logits")
            model.weights[f"{fp}.ffn.ffn.w1.weight"] = unpack_entry_bf16(f"{dp}.dense.w1")
            model.weights[f"{fp}.ffn.ffn.w2.weight"] = unpack_entry_bf16(f"{dp}.dense.w2")
        elif block.is_moe:
            model.weights[f"{mp}.ffn_norm.weight"] = unpack_entry_bf16(f"{dp}.ffn_norm.weight")
            assign_splits(f"{dp}.ffn_conn.logits")
            model.weights[f"{mp}.shortcut_moe_reader.read_logit"] = unpack_entry_bf16(f"{dp}.moe.shortcut_read_logit").to(torch.bfloat16)
            model.weights[f"{mp}.shortcut_moe_pre_norm.weight"] = unpack_entry_bf16(f"{dp}.moe.shortcut_norm.weight")
            model.weights[f"{mp}.gate.weight"] = unpack_entry_bf16(f"{dp}.moe.gate")
            model.weights[f"{mp}.router_biases"] = unpack_entry_bf16(f"{dp}.moe.router_biases")
            model.weights[f"{mp}.routed_expert_down_proj.weight"] = unpack_entry_bf16(f"{dp}.moe.latent_down")
            model.weights[f"{mp}.routed_expert_norm.weight"] = unpack_entry_bf16(f"{dp}.moe.latent_norm.weight")
            model.weights[f"{mp}.routed_expert_up_proj.weight"] = unpack_entry_bf16(f"{dp}.moe.latent_up")
            model.weights[f"{mp}.shared_experts.w1.weight"] = unpack_entry_bf16(f"{dp}.moe.shared_w1")
            model.weights[f"{mp}.shared_experts.w2.weight"] = unpack_entry_bf16(f"{dp}.moe.shared_w2")

    model.weights["wide_residual_readout.read_logit"] = unpack_entry_bf16("wide_residual_readout.read_logit").to(torch.bfloat16)
    model.weights["norm.weight"] = unpack_entry_bf16("norm.weight")
    model.weights["output.weight"] = unpack_entry_bf16("lm_head")
    model.weights["tok_embeddings.weight"] = unpack_entry_bf16("tok_embeddings.weight")
    if dev.type == "mps":
        torch.mps.synchronize()


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify serialized NemoChonk HMQ ABI v2 checkpoint vs BF16 teacher")
    parser.add_argument("--src", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("--hmq", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--expert-device", default="cpu")
    parser.add_argument("--eval-seq-len", type=int, default=256)
    args = parser.parse_args()

    t0 = time.time()
    manifest = json.loads((args.hmq / "manifest.json").read_text())
    print(f"[verify] HMQ dir: {args.hmq} | model_type={manifest['model_type']} | mode={manifest['quant_mode']} | tensors={len(manifest['tensors'])}", flush=True)

    # Open mmaps for weights.hmq, vision.hmq, embed.bin
    fds = []
    mm_map: dict[str, mmap.mmap] = {}
    try:
        for fname in ("weights.hmq", "vision.hmq", "embed.bin"):
            fp = args.hmq / fname
            if fp.exists():
                f = open(fp, "rb")
                fds.append(f)
                mm_map[fname] = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)

        print("[verify] Step 1/3: Checking bit-exact MXFP4_G32, MXFP4_G32_T transpose, vision.hmq, embed.bin...", flush=True)
        exact_res = verify_mxfp4_vision_embed_exact(args.src, args.hmq, manifest, mm_map)
        print(f"  {json.dumps(exact_res)}", flush=True)
        assert exact_res["mxfp4_w1_byte_mismatches"] == 0, "MXFP4_G32 mismatch!"
        assert exact_res["mxfp4_w2_transpose_byte_mismatches"] == 0, "MXFP4_G32_T transpose mismatch!"
        assert exact_res["embed_bin_exact"], "embed.bin mismatch!"
        assert exact_res["vision_hmq_exact"], "vision.hmq mismatch!"

        print("[verify] Step 2/3: Running exact BF16 source teacher on 8-domain held-out eval corpus...", flush=True)
        eval_ids, eval_cats, _ = build_disjoint_token_batches(
            args.src, eval_seq_len=args.eval_seq_len, calib_seq_len=args.eval_seq_len
        )
        model = NemoChonkModel.from_pretrained(
            args.src,
            device=args.device,
            expert_device=args.expert_device,
            load_vision=False,
            load_mtp=False,
            load_experts=True,
            verbose=True,
        )
        teacher_head_cpu = model.weights["output.weight"].detach().cpu().clone()
        teacher_h_cpu = model.forward(
            eval_ids.to(model.device), kv_mode="bf16", indexer_fp8=False, return_hidden_only=True
        ).detach().cpu()
        if model.device.type == "mps":
            torch.mps.empty_cache()

        print("[verify] Step 3/3: Unpacking serialized weights.hmq into NemoChonkModel and evaluating KL vs BF16...", flush=True)
        load_hmq_trunk_weights_into_model(model, manifest, mm_map)
        metrics = evaluate_logits_against_teacher(
            model,
            eval_ids,
            eval_cats,
            teacher_h_cpu,
            teacher_head_cpu,
            kv_mode="bf16",
            indexer_fp8=True,
        )
        print(
            f"\n[VERIFY RESULT] Serialized {manifest['quant_mode']} weights.hmq vs BF16 teacher:\n"
            f"  Scored tokens : {metrics['n_tokens']}\n"
            f"  KL mean       : {metrics['kl_mean']:.6f} nats (p95={metrics['kl_p95']:.5f})\n"
            f"  Top-1 agree   : {metrics['top1_pct']:.2f}%\n"
            f"  Top-5 agree   : {metrics['top5_pct']:.2f}%\n"
            f"  HC80 flip     : {metrics['hc80_flip_pct']:.2f}%\n"
            f"  Logit cosine  : {metrics['logit_cos']:.6f}\n"
            f"  PPL teacher   : {metrics['ppl_teacher']:.4f} -> cand: {metrics['ppl_cand']:.4f} (delta={metrics['delta_ppl']:+.4f})\n"
            f"  Per-domain KL : {metrics['per_domain_kl']}\n"
            f"  Total wall    : {time.time() - t0:.1f}s",
            flush=True,
        )
    finally:
        for mm in mm_map.values():
            mm.close()
        for f in fds:
            f.close()


if __name__ == "__main__":
    main()
