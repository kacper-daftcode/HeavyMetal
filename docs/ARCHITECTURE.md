# HeavyMetal — Architecture & Silicon Design

**Goal:** A zero-dependency native **C++20 / Objective-C++20 + Metal 4.1 (`-std=metal4.1`)** inference engine and multi-model macOS service built from scratch for Apple Silicon (**Apple M5 Max, 128 GB Unified RAM, 40 GPU cores, 18 CPU cores**), supporting both **`Qwen4-35B-A3B`** (Engines 1–5) and **`Edge0-8B-A1B` / `BailingMoeV3`** (Engine 6).

---

## 1. Silicon Measurements & Quantization Quality Gate (Apple M5 Max)

### 1.1 Measured Hardware Characteristics (`-std=metal4.1`)

| Metric | Measured Value | Architectural Implication |
|---|---:|---|
| GPU / Unified Memory | Apple M5 Max (40 cores), `Unified=YES` | Zero PCIe/UVA overhead; full weights + up to 3M KV tokens fit in Unified RAM |
| `recommendedMaxWorkingSetSize` | **`117.19 GiB`** | Safe GPU working set with generous OS headroom |
| `maxBufferLength` | **`80.64 GiB`** | Full `weights.hmq` (`29.4 GiB`) and `ple.bin` (`38.1 GiB`) map as single zero-copy `MTLBuffer NoCopy` objects |
| `maxThreadgroupMemoryLength` | **`32,768 B` (32.0 KiB)** | Hard ceiling for on-chip `4-bit L=12` Trellis-KV Viterbi encoder (`18,608 B` in 2-pass `128+127` layout) |
| Cold-DRAM streaming ceiling (`uint4`) | **`574.8 GB/s`** | 93.6% of peak bandwidth; enforces 128-bit coalesced `uint4` loads (`uchar2` dropped 3.3× to `167.5 GB/s`) |
| NAX Peak `bf16×bf16` / `fp16` / `fp8` / `bf16×u4` / `bf16×i8` | **`63.6 – 65.3 TFLOPS`** | FP8 runs at BF16/FP16 rate on M5 Max |
| **NAX Peak `int8 × int8 → int32`** | **`122.36 TOPS` (`1.90×`)** | **True 2× hardware peak** — used in prefill (`M ≥ 64`) via dynamic per-token A8 + signed `int8` weights |
| Cold-DRAM GEMV `M=1` (`affine8` / `affine6`) | **`555.7 GB/s`** (`32.1 µs`) / **`538.2 GB/s`** (`25.3 µs`) | Near hardware DRAM ceiling across 16 slabs `[8192, 2048]` |
| Cold-DRAM GEMV `M=4` (MTP3 verify) | **`542.7 GB/s`** (`32.8 µs`) / **`505.2 GB/s`** (`27.0 µs`) | `affine6` outperforms rotated 6-bit without FWHT-256 overhead |
| **GEMV → Metal 4 NAX crossover** | **Exactly `M = 8`** | `M ≤ 4`: coalesced register GEMV; `M ∈ [8, 32]`: NAX `matmul2d` stays flat at **`45.6–49.5 µs/slab`** |

### 1.2 Quality Gate `v2` (6 Domains, Assistant-Masked, 21,395 Tokens, Lossless BF16 PLE)

| Weight Format | Mean KL | ×Floor | Top-1 | `code` | `tools` | `chat` | `math` | `struct` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher BF16 floor (`bs=1` vs `4`) | `0.01536` | `1.00×` | `96.03%` | `0.00717` | `0.01061` | `0.01216` | `0.01095` | `0.01279` |
| **`affine_8b_all_h8`** (`--mode 8b`) | **`0.01621`** | **`1.06×`** | `95.99%` | `0.00428` | `0.01713` | `0.01281` | `0.01156` | `0.01738` |
| **`★ affine_6b_8b_h8`** (default) | **`0.01811`** | **`1.18×`** | `95.51%` | `0.00540` | **`0.01727`** | `0.01547` | `0.01480` | `0.01813` |
| Official `FP8 W8A16` (gate) | `0.01954` | `1.27×` | `95.66%` | `0.00500` | `0.03270` | `0.01553` | `0.01494` | `0.01887` |
| Official `FP8 W8A8` (served) | `0.02216` | `1.44×` | `95.23%` | `0.00586` | `0.02340` | `0.01902` | `0.01703` | `0.02238` |
| `affine_6b_dense6b_h6` | `0.02256` | `1.47×` | `94.68%` | `0.00729` | `0.02472` | `0.01993` | `0.01562` | `0.02261` |
| `affine_5b_8b_h8` | `0.02482` | `1.62×` | `94.70%` | `0.00724` | `0.02432` | `0.02191` | `0.01907` | `0.02414` |
| `affine_4b_8b_h6` | `0.04488` | `2.92×` | `93.11%` | `0.01343` | `0.04529` | `0.04173` | `0.03518` | `0.04377` |

**Design decision:** Default format is **`Affine 6b/8b g=64`** (`-7.3%` KL vs `FP8 W8A16`, `-18.3%` vs `FP8 W8A8`, nearly `2×` lower KL on `tools`, zero calibration required), with first-class support for `--mode 8b` (`1.06×` floor) and `--mode 4b` (`Edge0-8B-A1B`).

---

## 2. HMQ v1 & Progressive HMQ v2 Container Formats

### 2.1 Files on Disk

- `manifest.json` — model architecture metadata (`qwen4_moe` or `bailing_moe_v3`), tensor directory (offsets, shapes, dtypes, Shared-X `splits`), and per-file **BLAKE3-256 checksums**.
- **HMQ v1 (`weights.hmq`):** Single contiguous 16 KiB-aligned weight container with 128 B per-tensor alignment (`29.44 GiB` for Qwen4-35B-A3B `6b8b`; `4.17 GiB` for Edge0-8B-A1B `4b`).
- **HMQ v2 Progressive (`weights_base.hmq` + `weights_delta.hmq`):**
  - Qwen4 `6b8b` splits 6-bit routed experts and 8-bit dense weights (including shared experts and the LM head) into a 4-bit base in `weights_base.hmq` (`~20.8 GiB`) and refinement bits in `weights_delta.hmq` (`~8.6 GiB`).
  - When repacking an `8b` checkpoint, routed experts in both the trunk and MTP stay contiguous (`AFFINE8_G64`) in `weights_base.hmq`. Only dense weights use the split 8-bit layout.
  - Allows serving **both `qwen4-35b-a3b` (Full 6b/8b) and `qwen4-35b-a3b-lite` (4-bit base + Core 96K vocab shortlist)** from the **exact same weight buffer with `+0 B` RAM duplication**.
  - Supports `--lite-only` downloads (omitting `weights_delta.hmq` entirely on smaller-RAM Macs).
- `ple.bin` (`38.15 GiB`, Qwen4 only) — lossless BF16 n-gram embedding table (`[160003584, 128]`), mapped via pure CPU `mmap(PROT_READ)` to keep `38.15 GiB` out of the GPU Working Set and eliminate 19 s IOAccelerator wire-in.
- Tokenizer & processor assets (`tiktoken.model` or `tokenizer.json`, `tokenizer_config.json`, `config.json`, `generation_config.json`, `preprocessor_config.json`).

### 2.2 Group-64 Bit-Packing Layouts

- **`AFFINE8_G64` (`64 B` payload + `4 B` BF16 `(scale, bias)`):**
  `uint8_t q[64]` (`4 × uint4` per group). For NAX `int8 × int8` (`122.4 TOPS`): on-the-fly `q_s = int8(q ^ 0x80)` (1 cycle) + `128 * row_sum(x_q)` epilogue compensation in FP32 — zero accuracy loss.
- **`AFFINE6_G64` (`48 B` payload + `4 B` BF16 `(scale, bias)`, `lo4 + hi2`):**
  - `lo4` (`32 B` = `2 × uint4`): lower 4 bits of 64 weights (`8` weights / `uint32`).
  - `hi2` (`16 B` = `1 × uint4`): upper 2 bits of 64 weights (`16` weights / `uint32`).
  - Zero cross-word splits, 100% coalesced 128-bit `uint4` loads, fast unpack to `bf16` or `int8` in TG-SRAM.
- **`AFFINE4_G64` (`32 B` payload + `4 B` BF16 `(scale, bias)`):**
  Used by Edge0-8B-A1B (`BailingMoeV3`), Qwen4 HMQ v2 base profile, and the on-the-fly 4-bit MTP3 draft head.

### 2.3 Shared-X Fusion Groups (Qwen4-35B-A3B)

Concatenated along the output dimension `N` at conversion time (`1,466 → 1,122` tensors):

1. `self_attn.qkv_idx_proj` (`10L` + `mtp.layers.0`, `AFFINE8_G64`, `[9856, 2048]`): `q_proj (8192) + k_proj (512) + v_proj (512) + indexer.index_qk_proj (640)`.
2. `linear_attn.in_proj_qkvz` (`30L`, `AFFINE8_G64`, `[12288, 2048]`): `in_proj_qkv (8192) + in_proj_z (4096)`.
3. `linear_attn.in_proj_ab` (`30L`, `BF16`, `[64, 2048]`): `in_proj_a (32) + in_proj_b (32)`.
4. `mlp.shared_expert.gate_up_proj` (`40L` + `mtp.layers.0`, `AFFINE8_G64`, `[1024, 2048]`): `gate_proj (512) + up_proj (512)`.
5. `ple.kv_proj` (`L=1`, `AFFINE8_G64`, `[10240, 2048]`): `key_proj (8192) + value_proj (2048)`.
6. `{attn,mlp}_hyper_connection.input_mix_down_inject` (`40L×2` + `mtp×2`, `BF16`, `[260, 8192]`): `input_mix_weight_down (256) + block_inject_weight (4)`.

---

## 3. Six Hardware-Tuned Metal 4.1 Compute Engines

### Engine 1 — Deduplicated Fused `Affine 6b` (`8b`) Routed MoE (`engine1_moe.metal`)
- **Cross-token routing & deduplication (`M = C × (1 + K_mtp)`):** BF16 router (`[256, 2048]`) → softmax + top-8 + renorm → threadgroup bitonic sort producing `expert_offsets[257]`, `sorted_tok_idx`, and `sorted_weights`.
- **3-path GPU indirect dispatch per expert (`cnt = tokens_hitting_expert`):**
  - `cnt ∈ [1, 3]`: coalesced `uint4` register GEMV (`~505 GB/s`, NR=2 SSA), fused **`gate + up + SiLU`** in registers, then `down` scaled by router weight.
  - `cnt ∈ [4, 63]`: **Metal 4.1 NAX `matmul2d`** (`BM=16, BN=64`, `6b → bf16` unpack in TG-SRAM).
  - `cnt ≥ 64` (prefill): **Metal 4.1 NAX `int8 × int8 → int32` (`122.4 TOPS`)** with dynamic per-token A8 + `6b → int8` unpack.
- **Deterministic atomic-free `gather_out`:** each token sums its 8 experts in fixed order `k = 0..7` for bit-exact reproducibility.

### Engine 2 — Shared-X `Affine 8b` Dense & `lm_head` (`engine2_dense.metal`)
- `M ≤ 4`: coalesced `uint4` register GEMV (`542–556 GB/s`, 1–4 rows/SG).
- `M ∈ [8, 63]`: Metal 4.1 NAX `bf16 × u8 → fp32` (`45.6–49.5 µs` flat).
- `M ≥ 64`: Metal 4.1 NAX **`int8 × int8 → int32` (`122.4 TOPS`)**.
- Dedicated `lm_head` (`[248320, 2048]` Full or Core 96K + prompt-unique dynamic shortlist for Lite / MTP3) with fused GPU argmax and top-64 softmax extraction (`0` full-vocab CPU scans on the hot path).

### Engine 3 — BF16 Micro-Linears, 4-Stream Hyper-Connection & 30L GDN (`engine3_micro_gdn.metal`)
- Zero-split-K warp-GEMV for 199 BF16 micro-projections (`input_mix_weight_up`, `input_mix_down_inject`, `in_proj_ab`, `mlp.gate`, `shared_expert_gate`).
- Fused 4-stream Hyper-Connection (`hc_count=4, hc_lowrank=256`).
- **30-layer Gated DeltaNet (`linear_attention`):**
  - **Decode / MTP3 (`M = 1..4` per slot):** single fused batched kernel per layer (`conv1d k=4` + SiLU + L2-norm Q/K + FP32 state `S [32, 128, 128]` update + RMSNorm-gate `z`) with **zero-copy 4-ring speculative rollback**.
  - **Prefill:** chunked **WY-transform GDN** on Metal 4.1 NAX (`64 TFLOPS`).

### Engine 4 — On-Chip `≤32 KiB` TG-SRAM `4-bit L=12` Trellis-KV, 1M QSA & Lossless PLE (`engine4_qsa_ple.metal`, `trellis_kv.metal`)
- **`4-bit L=12` Trellis-KV (`132 B/vec`, 11 QSA layers = 10 trunk + 1 MTP):**
  - Hadamard `H_256` rotation + 128-state Viterbi encoder in `18,608 B` TG-SRAM (`SQNR = 22.72 dB`, `+2.48 dB` over scalar 4-bit + FWHT, `5.67 GiB` per 1M context tokens).
  - Selective Hadamard decoder + `FP8` sparse indexer (4-token blocks, top-512 blocks = `≤ 2,048` tokens/query) with 3-path block deduplication and Metal 4.1 NAX indexed attention.
  - Full 10L QSA at **1M context** from Unified RAM: **`0.305 ms`** (`M=1`), **`0.742 ms`** (`M=4`), only `+0.0029` end-to-end KL delta.
- **Lossless BF16 PLE (`L=1`):** direct CPU `mmap` gather of 16 n-grams (`4 KiB/tok`) from `ple.bin` + `ple.kv_proj` + dilated depthwise `conv1d` (`k=4, d=3`) + 4-stream HC gating.

### Engine 5 — 27-Layer BF16 Vision Tower (`Qwen4MoeVision`) & 3D MRoPE (`engine5_vision.metal`)
- Exact BF16 27-layer ViT (`832 MiB`): `Conv3D` patch embed (`t=2, p=16`) + bilinear 2D `pos_embed` + 27 NAX FlashAttention blocks with FP32 residual stream + `gelu_pytorch_tanh` MLP + `2×2` spatial merger (`cos = 0.999854` vs PyTorch FP32, `21.7 ms` @ `448×448`).
- Native interleaved 3D MRoPE (`[11, 11, 10]`) in QSA and MTP3.
- Content-addressed SHA-256 Image Embedding Cache (L1 RAM `0.020 ms` + L2 NVMe `0.229 ms`), mixed into Prefix Cache page hashes for 100% multi-turn multimodal prefix hits.

### Engine 6 — Edge0-8B-A1B (`BailingMoeV3`, `engine6_bailing*.metal`)
- Full 24-layer hybrid architecture (**18 KDA recurrent layers + 6 MLA latent attention layers** + 4-bit routed MoE with shared expert + native LoRA adapters `lora_A` / `lora_B`).
- **Wave 5 Paged `Q8_0` MLA KV pool:** `41 KiB` per `(page, layer)` (`246 KiB` / 64-token page across 6 MLA layers — `1.76×` smaller than BF16) with FlashMLA NAX prefill and single-CB decode.
- Continuous batching up to `C = 32` slots, adaptive `K = 4..10` N-gram speculative drafting with dynamic KDA snapshot pooling, single-slot GPU decode bursts, and native zero-dependency C++20 ByteLevel BPE tokenizer (`BailingTokenizer`).

---

## 4. Runtime, Serving & Laptop-Native Platform Architecture

### 4.1 Continuous Batching & 2-Tier Persistent Prefix Cache
- **Unified `ContinuousBatchScheduler`:** serves both Qwen4 (`C=1..8` + MTP3 `K=3`) and Edge0 (`C=1..32` + N-gram drafting) with priority scheduling, profile-homogeneous micro-batching (Full vs Lite), interactive-protected chunked prefill, non-blocking control plane (`~0.002 ms` latency mid-GPU-step), and exact Leviathan-2023 speculative verification.
- **2-Tier Persistent Prefix Cache (`prefix_cache.cpp`):**
  - 64-token paged Radix tree keyed by ARM64 NEON BLAKE3 chain hashes (zero-copy ref-counted across slots).
  - Recurrent state anchors (GDN for Qwen4, KDA for Edge0) captured every `anchor_interval` tokens and at turn/tool boundaries.
  - **L2 NVMe (`~/.cache/heavymetal/`):** async `write_through` (`0.0012 ms` avg pause), `F_NOCACHE` direct `pread`/`pwrite`, hardware CRC32C integrity checks, exclusive `flock` ownership, and quant-mode namespace isolation — cold restores `100K` tokens in **`55.3 ms` (`11.24 GiB/s`)**.
  - Explicit prefix pinning (`pin_prefix`) exposed to Anthropic `cache_control: {"type": "ephemeral"}`.

### 4.2 Multi-Model Lifecycle & macOS Power Integration
- **`ModelManagerBackend` (`model_manager.mm`):** hosts all configured checkpoints on a single dual-stack HTTP/SSE port with per-model lazy loading (`0 GB` GPU RAM when idle), transparent auto-wake, LRU memory-budget eviction (`max_loaded_memory_gb`), and `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` WARN/CRITICAL eviction.
- **`PowerMonitor` (`power_monitor.mm`):** native IOKit + `NSProcessInfo` background observer:
  - Reference-counted `IOPMAssertion` (`PreventUserIdleSystemSleep`) active only while `active_slots > 0`.
  - `IORegisterForSystemPower` `will_sleep` hook flushes L2 NVMe caches and unloads idle models before lid-close sleep.
  - Dynamic AC ↔ Battery / Low Power Mode / Thermal policy automatically scales lazy backend `idle_timeout_sec` (`300s` AC → `60s` battery) and biases `"model": "auto"` toward Eco routing (`edge0-8b-a1b`).

### 4.3 Protocol Layer & Jev Decision Engine
- **OpenAI + Anthropic HTTP/1.1 & SSE Server (`http_server.cpp`, `anthropic_api.cpp`):**
  - `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/messages`, `POST /v1/decide`, `GET /v1/models`, `POST /v1/wake`, `POST /unload`, `GET /health`, `GET /metrics`.
- **Structured Outputs (`structured_output.cpp`):**
  - Zero-dependency incremental JSON / JSON Schema PDA/DFA with per-token logit masking (`~0.068 ms` for 10K tokens) and forced prefix injection for `tool_choice` (`required` / forced function) + tool-tag forbidding (`none`).
- **Jev Decision Engine (`jev_engine.cpp`):**
  - Single-pass prefill-only logit extraction (`decision_candidate_tokens` + `on_decision_logits`) requiring 0 decode steps and `+0 B` extra weights.
  - Shared byte-identical `context_prefix` + compact `question_suffix` yields 100% L1 Prefix Cache + Vision Image Cache reuse across batched decisions (`noul`, `choice`, `rating`).
  - Calibrated probabilities via bounded LRU **PMI Prior Cache** (`z - α·z_prior`) or **2-way option permutation**, with automatic selective S1 (`edge0-8b-a1b`) → S2 (`qwen4-35b-a3b`) confidence escalation and Multimodal Vision Jev (`qwen4-35b-a3b-lite`).

---

## 5. Verification Summary (`18/18` CTest Suites)

| Suite | Scope |
|---|---|
| `test_quant`, `test_metal_dequant` | Bit-exact `Affine 6b/8b/4b` quantization CPU ↔ Metal GPU ↔ PyTorch |
| `test_tokenizer`, `test_bailing_tokenizer` | Native C++20 Qwen4 `tiktoken` (`6.72 M tok/s`) & Edge0 ByteLevel BPE roundtrip/parity |
| `test_m1_kernels`, `test_bailing_kernels` | Metal 4.1 Engines 1–3, HMQ v2 progressive kernels, and Engine 6 (`BailingMoeV3` MLA/KDA/MoE) |
| `test_qsa_ple`, `test_trellis_kv` | Engine 4 `4-bit L=12` Trellis-KV (`SQNR = 22.72 dB`), 1M QSA sparse attention, BF16 PLE |
| `test_vision` | Engine 5 27-layer BF16 ViT, 3D MRoPE, and SHA-256 Image Cache |
| `test_prefix_cache` | 2-tier L1 Radix + L2 NVMe `F_NOCACHE`, GDN/KDA anchors, CRC32C, `pin_prefix` |
| `test_mtp3_scheduler` | Batched MTP3, 4-ring GDN rollback, Leviathan-2023 MC parity, continuous batching, thinking budgets, Jev decision callbacks & logit masking |
| `test_server_protocol`, `test_production_readiness` | OpenAI/Anthropic HTTP/SSE, auth, CORS, dual-stack `localhost`, embedded metallib, LaunchAgent XML, config/env, power telemetry, `/v1/decide` |
| `test_anthropic_structured` | Anthropic `/v1/messages` translation & SSE formatting + JSON Schema PDA/DFA & `tool_choice` |
| `test_power_monitor` | Live macOS IOKit power/thermal queries, deterministic policy matrix, `ActiveWorkGuard` sleep assertions |
| `test_cache_admin` | L2 cache directory inspection, `flock` safety, clear/prune, ANSI `hm top` rendering |
| `test_router_pull` | Smart Auto-Router rules, BLAKE3 manifest checksums, resumable `hm pull` & `--lite-only`, safe `hm rm` |
| `test_jev_engine` | `/v1/decide` parser, calibration (`none`/`prior`/`permute`), entropy, LRU prior cache, S1→S2 escalation |
