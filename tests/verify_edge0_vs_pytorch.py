#!/usr/bin/env python3
"""End-to-end logit & greedy token parity check: HeavyMetal Edge0-8B-A1B vs PyTorch MPS Oracle."""
import json
import math
import os
import struct
import subprocess
import tempfile
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.environ.get("HM_TEST_EDGE0_SRC_DIR", "")
HMQ_DIR = os.environ.get("HM_TEST_EDGE0_DIR", "")
HM_GEN  = os.environ.get("HM_GEN_BIN", os.path.join(REPO_ROOT, "build", "hm-generate"))
DEVICE  = "mps"


def dequant_mlx_a4(w_u32, scales, biases):
    # w_u32: [..., K/8] uint32 (loaded as int32 view in torch)
    orig = w_u32.shape
    u = w_u32.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, device=u.device, dtype=torch.int64)
    nibbles = ((u.unsqueeze(-1) >> shifts) & 0xF).to(torch.float32)
    nibbles = nibbles.reshape(*orig[:-1], orig[-1] * 8)
    s = scales.to(torch.float32).unsqueeze(-1)
    b = biases.to(torch.float32).unsqueeze(-1)
    out = (nibbles.reshape(*orig[:-1], -1, 64) * s + b).reshape(*orig[:-1], -1)
    return out.to(torch.bfloat16)


def rms_norm(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(torch.bfloat16)


def apply_rope_interleave(x, pos_ids, theta=6000000.0):
    # x: [S, H, 64]
    S, H, D = x.shape
    inv_freq = 1.0 / (theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D))
    freqs = pos_ids.float().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [S, 32]
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)  # [S, 1, 64]
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)
    # de-interleave even/odd
    x_de = x.float().view(S, H, D // 2, 2).transpose(3, 2).reshape(S, H, D)
    x_rot = torch.cat([-x_de[..., D // 2:], x_de[..., :D // 2]], dim=-1)
    return (x_de * cos + x_rot * sin).to(torch.bfloat16)


@torch.no_grad()
def pytorch_forward_logits(token_ids):
    cfg = json.load(open(f"{SRC_DIR}/config.json"))
    S = len(token_ids)
    ids = torch.tensor(token_ids, device=DEVICE, dtype=torch.long)
    pos = torch.arange(S, device=DEVICE, dtype=torch.long)
    eps = cfg["rms_norm_eps"]
    lora_scale = 2.0

    with safe_open(f"{SRC_DIR}/model.safetensors", framework="pt", device=DEVICE) as f, \
         safe_open(f"{SRC_DIR}/lora_edge0_8b.safetensors", framework="pt", device=DEVICE) as fl:

        def get_w(prefix):
            return dequant_mlx_a4(
                f.get_tensor(f"{prefix}.weight"),
                f.get_tensor(f"{prefix}.scales"),
                f.get_tensor(f"{prefix}.biases"),
            )

        def linear_lora(x, prefix):
            W = get_w(prefix)
            y = F.linear(x, W)
            la_k = f"{prefix}.lora_A"
            if la_k in fl.keys():
                A = fl.get_tensor(la_k).to(torch.bfloat16)
                B = fl.get_tensor(f"{prefix}.lora_B").to(torch.bfloat16)
                y = y + lora_scale * F.linear(F.linear(x, A), B)
            return y

        # Embeddings
        emb_w = get_w("model.word_embeddings")
        h = emb_w[ids]  # [S, 1536] bf16

        for l in range(24):
            p = f"model.layers.{l}"
            xn = rms_norm(h, f.get_tensor(f"{p}.input_layernorm.weight"), eps)
            is_mla = ((l + 1) % 4 == 0)

            if not is_mla:
                q = linear_lora(xn, f"{p}.attention.q_proj")
                k = linear_lora(xn, f"{p}.attention.k_proj")
                v = linear_lora(xn, f"{p}.attention.v_proj")
                f_raw = linear_lora(xn, f"{p}.attention.f_proj")
                g_raw = linear_lora(xn, f"{p}.attention.g_proj")
                b_raw = linear_lora(xn, f"{p}.attention.b_proj")

                # Causal conv1d (k=4) + SiLU
                def conv_silu(x, w):
                    # x: [S, 2048], w: [2048, 1, 4] or [2048, 4]
                    w3 = w.reshape(w.shape[0], 1, 4).float()
                    xt = x.float().transpose(0, 1).unsqueeze(0)  # [1, 2048, S]
                    xt = F.pad(xt, (3, 0))
                    yt = F.conv1d(xt, w3, groups=w.shape[0]).squeeze(0).transpose(0, 1)
                    return F.silu(yt).to(torch.bfloat16)

                q = conv_silu(q, f.get_tensor(f"{p}.attention.q_conv1d.weight")).view(S, 16, 128).float()
                k = conv_silu(k, f.get_tensor(f"{p}.attention.k_conv1d.weight")).view(S, 16, 128).float()
                v = conv_silu(v, f.get_tensor(f"{p}.attention.v_conv1d.weight")).view(S, 16, 128).float()

                q = q * torch.rsqrt(q.pow(2).sum(-1, keepdim=True) + eps) * (128.0 ** -0.5)
                k = k * torch.rsqrt(k.pow(2).sum(-1, keepdim=True) + eps)

                A_log = f.get_tensor(f"{p}.attention.A_log").float().view(16, 1)
                dt_bias = f.get_tensor(f"{p}.attention.dt_bias").float().view(16, 128)
                f_v = f_raw.float().view(S, 16, 128)
                beta = torch.sigmoid(b_raw.float())  # [S, 16]

                state = torch.zeros(16, 128, 128, device=DEVICE, dtype=torch.float32)
                outs = []
                for t in range(S):
                    gk = -5.0 * torch.sigmoid(torch.exp(A_log) * (f_v[t] + dt_bias))  # [16, 128]
                    state = state * torch.exp(gk).unsqueeze(-1)
                    v_pred = torch.einsum("hkv,hk->hv", state, k[t])
                    delta = beta[t].unsqueeze(-1) * (v[t] - v_pred)
                    state = state + torch.einsum("hk,hv->hkv", k[t], delta)
                    o_t = torch.einsum("hkv,hk->hv", state, q[t])
                    outs.append(o_t)
                o = torch.stack(outs, dim=0)  # [S, 16, 128]
                o_norm_w = f.get_tensor(f"{p}.attention.o_norm.weight")
                o = rms_norm(o.to(torch.bfloat16), o_norm_w, eps)
                o = (o.float() * torch.sigmoid(g_raw.float().view(S, 16, 128))).to(torch.bfloat16).reshape(S, 2048)
                attn_out = linear_lora(o, f"{p}.attention.o_proj")
            else:
                q_a = rms_norm(linear_lora(xn, f"{p}.attention.q_a_proj"), f.get_tensor(f"{p}.attention.q_a_layernorm.weight"), eps)
                q_b = linear_lora(q_a, f"{p}.attention.q_b_proj").view(S, 16, 192)
                q_nope, q_pe = q_b[..., :128], q_b[..., 128:]

                kv_a = linear_lora(xn, f"{p}.attention.kv_a_proj_with_mqa")
                c_kv = rms_norm(kv_a[..., :512], f.get_tensor(f"{p}.attention.kv_a_layernorm.weight"), eps)
                k_pe = kv_a[..., 512:].view(S, 1, 64)

                q_pe = apply_rope_interleave(q_pe, pos)
                k_pe = apply_rope_interleave(k_pe, pos)

                kv_b = linear_lora(c_kv, f"{p}.attention.kv_b_proj").view(S, 16, 256)
                k_nope, v_val = kv_b[..., :128], kv_b[..., 128:]

                Q = torch.cat([q_nope, q_pe], dim=-1).transpose(0, 1).float()  # [16, S, 192]
                K = torch.cat([k_nope, k_pe.expand(S, 16, 64)], dim=-1).transpose(0, 1).float()
                V = v_val.transpose(0, 1).float()

                scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(192.0)
                mask = torch.triu(torch.full((S, S), float("-inf"), device=DEVICE), diagonal=1)
                probs = torch.softmax(scores + mask, dim=-1)
                o_h = torch.matmul(probs, V).transpose(0, 1).to(torch.bfloat16)  # [S, 16, 128]
                g_gate = torch.sigmoid(linear_lora(xn, f"{p}.attention.g_proj").float()).unsqueeze(-1)
                o_h = (o_h.float() * g_gate).to(torch.bfloat16).reshape(S, 2048)
                attn_out = linear_lora(o_h, f"{p}.attention.dense")

            h = (h.float() + attn_out.float()).to(torch.bfloat16)
            xn = rms_norm(h, f.get_tensor(f"{p}.post_attention_layernorm.weight"), eps)

            if l == 0:
                gate = linear_lora(xn, f"{p}.mlp.gate_proj")
                up = linear_lora(xn, f"{p}.mlp.up_proj")
                mid = (F.silu(gate.float()) * up.float()).to(torch.bfloat16)
                mlp_out = linear_lora(mid, f"{p}.mlp.down_proj")
            else:
                sh_g = linear_lora(xn, f"{p}.mlp.shared_experts.gate_proj")
                sh_u = linear_lora(xn, f"{p}.mlp.shared_experts.up_proj")
                sh_m = (F.silu(sh_g.float()) * sh_u.float()).to(torch.bfloat16)
                sh_out = linear_lora(sh_m, f"{p}.mlp.shared_experts.down_proj")

                gate_w = f.get_tensor(f"{p}.mlp.gate.weight").float()
                ebias = f.get_tensor(f"{p}.mlp.gate.expert_bias").float()
                logits = F.linear(xn.float(), gate_w)
                scores = torch.sigmoid(logits)
                scores_b = scores + ebias
                # 8 groups x 16 experts -> top-2 sum -> top-4 groups -> top-8 experts
                grp_sc = scores_b.view(S, 8, 16).topk(2, dim=-1).values.sum(-1)
                top_g = grp_sc.topk(4, dim=-1).indices
                g_mask = torch.zeros(S, 8, device=DEVICE, dtype=torch.bool).scatter_(1, top_g, True)
                e_mask = g_mask.unsqueeze(-1).expand(S, 8, 16).reshape(S, 128)
                masked = scores_b.masked_fill(~e_mask, float("-inf"))
                topk_idx = masked.topk(8, dim=-1).indices  # [S, 8]
                topk_w = scores.gather(1, topk_idx)
                topk_w = (topk_w / (topk_w.sum(-1, keepdim=True) + 1e-20)) * 2.5

                eg_w = f.get_tensor(f"{p}.mlp.experts.gate_proj.weight")
                eg_s = f.get_tensor(f"{p}.mlp.experts.gate_proj.scales")
                eg_b = f.get_tensor(f"{p}.mlp.experts.gate_proj.biases")
                eu_w = f.get_tensor(f"{p}.mlp.experts.up_proj.weight")
                eu_s = f.get_tensor(f"{p}.mlp.experts.up_proj.scales")
                eu_b = f.get_tensor(f"{p}.mlp.experts.up_proj.biases")
                ed_w = f.get_tensor(f"{p}.mlp.experts.down_proj.weight")
                ed_s = f.get_tensor(f"{p}.mlp.experts.down_proj.scales")
                ed_b = f.get_tensor(f"{p}.mlp.experts.down_proj.biases")

                routed = torch.zeros_like(xn, dtype=torch.float32)
                active_e = topk_idx.unique().tolist()
                for e in active_e:
                    eg = dequant_mlx_a4(eg_w[e], eg_s[e], eg_b[e])
                    eu = dequant_mlx_a4(eu_w[e], eu_s[e], eu_b[e])
                    ed = dequant_mlx_a4(ed_w[e], ed_s[e], ed_b[e])
                    tok_pos, slot_pos = torch.where(topk_idx == e)
                    xe = xn[tok_pos]
                    me = (F.silu(F.linear(xe, eg).float()) * F.linear(xe, eu).float()).to(torch.bfloat16)
                    ye = F.linear(me, ed).float() * topk_w[tok_pos, slot_pos].unsqueeze(-1)
                    routed.index_add_(0, tok_pos, ye)
                mlp_out = (routed + sh_out.float()).to(torch.bfloat16)

            h = (h.float() + mlp_out.float()).to(torch.bfloat16)

        h_final = rms_norm(h, f.get_tensor("model.norm.weight"), eps)
        lm_w = get_w("lm_head")
        logits = F.linear(h_final.float(), lm_w.float())  # [S, 157184] fp32
        return logits.cpu().numpy()


def main():
    tok = Tokenizer.from_file(f"{SRC_DIR}/tokenizer.json")
    prompts = [
        "<role>SYSTEM</role>detailed thinking off<|role_end|><role>HUMAN</role>What is 17 * 23? Answer briefly.<|role_end|><role>ASSISTANT</role>\n<think></think>",
        "<role>SYSTEM</role>detailed thinking on<|role_end|><role>HUMAN</role>Explain why Apple M5 Max unified memory accelerates MoE models.<|role_end|><role>ASSISTANT</role>\n<think>",
    ]
    rows = [tok.encode(p, add_special_tokens=False).ids for p in prompts]
    S = max(len(r) for r in rows)
    # Pad to equal S (or evaluate each row separately!)
    for idx, ids in enumerate(rows):
        with tempfile.TemporaryDirectory() as td:
            in_p = os.path.join(td, "ids.bin")
            out_p = os.path.join(td, "logits.bin")
            with open(in_p, "wb") as fp:
                fp.write(struct.pack("<II", 1, len(ids)))
                fp.write(struct.pack(f"<{len(ids)}i", *ids))

            subprocess.run(
                [HM_GEN, "--model", HMQ_DIR, "--dump-logits", in_p, out_p],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            hm_logits = np.fromfile(out_p, dtype=np.float32).reshape(len(ids), 157184)

        pt_logits = pytorch_forward_logits(ids)

        # Compare ALL positions and specifically the LAST position (next token distribution!)
        all_cos = float(np.dot(hm_logits.ravel(), pt_logits.ravel()) /
                        (np.linalg.norm(hm_logits) * np.linalg.norm(pt_logits)))
        hm_last = hm_logits[-1]
        pt_last = pt_logits[-1]
        last_cos = float(np.dot(hm_last, pt_last) / (np.linalg.norm(hm_last) * np.linalg.norm(pt_last)))

        # KL(PyTorch || HeavyMetal) on last token
        def log_softmax(x):
            x = x - x.max()
            return x - np.log(np.exp(x).sum())
        lp_pt = log_softmax(pt_last.astype(np.float64))
        lp_hm = log_softmax(hm_last.astype(np.float64))
        kl = float(np.sum(np.exp(lp_pt) * (lp_pt - lp_hm)))

        pt_top5 = np.argsort(pt_last)[::-1][:5].tolist()
        hm_top5 = np.argsort(hm_last)[::-1][:5].tolist()
        top1_match = (pt_top5[0] == hm_top5[0])
        all_pos_top1 = float(np.mean(np.argmax(pt_logits, axis=-1) == np.argmax(hm_logits, axis=-1)))

        print(f"Prompt {idx} (len={len(ids)}):")
        print(f"  All-pos cos   = {all_cos:.6f} | All-pos Top-1 match = {all_pos_top1*100:.1f}%")
        print(f"  Last-pos cos  = {last_cos:.6f} | KL(PT||HM) = {kl:.6f}")
        print(f"  PT Top-5      = {pt_top5} ({[tok.decode([t]) for t in pt_top5]})")
        print(f"  HM Top-5      = {hm_top5} ({[tok.decode([t]) for t in hm_top5]})")
        assert last_cos > 0.999, f"Cosine too low: {last_cos}"
        assert kl < 0.01, f"KL too high: {kl}"
        assert top1_match, f"Top-1 mismatch: PT={pt_top5[0]} vs HM={hm_top5[0]}"

    print("\n[verify_edge0_vs_pytorch] 100% PYTORCH ORACLE PARITY PASSED!")


if __name__ == "__main__":
    main()
