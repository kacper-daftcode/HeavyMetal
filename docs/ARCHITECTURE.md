# HeavyMetal — Architektura i Plan Budowy

**Cel:** Natywny silnik wnioskowania C++20 / Objective-C++20 + **Metal 4.1** zbudowany od zera dla **`Qwen4-35B-A3B`** na **Apple M5 Max (128 GB Unified RAM, 40 GPU cores, 18 CPU cores)**, łączący lokalne pomiary krzemu i jakości z architekturą z raportów *Qwen4-35B-A3B RTX 5090 SM120* (`vLLM-Moet` / `trellis-kv`) oraz *Kimi-K3.1-Pro 4×M5 Ultra Exo*.

---

## 1. Twarde pomiary wyjściowe (Apple M5 Max + Bramka Jakościowa v2)

### 1.1 Charakterystyka krzemu (zmierzona natywnie przez `-std=metal4.1`)

| Parametr | Zmierzona wartość | Implikacja architektoniczna |
|---|---:|---|
| GPU / Pamięć zunifikowana | Apple M5 Max (40 rdzeni), `Unified=YES` | Zero PCIe/UVA; cały model + 3M KV mieści się w RAM |
| `recommendedMaxWorkingSetSize` | **`117.19 GiB`** | Bezpieczny budżet roboczy GPU z ~34 GB zapasu dla OS |
| `maxBufferLength` | **`80.64 GiB`** | Całe `weights.hmq` (29.4 GiB) i `ple.bin` (38.1 GiB) mapowane jako pojedyncze zero-copy `MTLBuffer NoCopy` |
| `maxThreadgroupMemoryLength` | **`32,768 B` (32.0 KiB)** | Twardy limit dla `4-bit L=12 trellis-kv`: backpointers `255×128 B = 32,640 B`, koszty Viterbiego w rejestrach SIMD (`simd_shuffle_xor`) lub 2-pass `128+127` (`16.6 KiB`) |
| Cold-DRAM streaming ceiling (`uint4`) | **`574.8 GB/s`** | 93.6% specyfikacji; wymusza 128-bitowe koalescowane odczyty `uint4` (wąskie `uchar2` spadały 3.3× do `167.5 GB/s`) |
| NAX Peak `bf16 × bf16` / `fp16` / `fp8` / `bf16×u4` / `bf16×i8` | **`63.6 – 65.3 TFLOPS`** | FP8 na M5 Max nie daje 2×; działa w tempie FP16/BF16 |
| **NAX Peak `int8 × int8 → int32`** | **`122.36 TOPS` (`1.90×`)** | **Prawdziwy sprzętowy 2× peak!** Używany w prefillu (`M ≥ 128`) przez dynamiczne per-token A8 + signed `int8` wagi |
| Cold-DRAM GEMV `M=1` (`affine8` / `affine6`) | **`555.7 GB/s`** (`32.1 µs`) / **`538.2 GB/s`** (`25.3 µs`) | Blisko sufitu sprzętowego na 16 slabach `[8192, 2048]` |
| Cold-DRAM GEMV `M=4` (MTP3 verify) | **`542.7 GB/s`** (`32.8 µs`) / **`505.2 GB/s`** (`27.0 µs`) | `affine6` wygrywa z `fitq_t6` (`27.8 µs`) bez podatku rotacji FWHT-256 |
| **Próg przejścia GEMV → Metal 4 NAX** | **Dokładnie `M = 8`** | `M ≤ 4`: koalescowany register GEMV; `M ∈ [8, 32]`: NAX `matmul2d` trzyma płaskie **`45.6–49.5 µs/slab`** |

### 1.2 Bramka jakościowa `v2` (6 domen, maskowanie asystenta, 21 395 tokenów, bezstratne BF16 PLE)

| Format wag | KL mean | ×Floor | Top-1 | `code` | `tools` | `chat` | `math` | `struct` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Teacher BF16 floor (`bs=1` vs `4`) | `0.01536` | `1.00×` | `96.03%` | `0.00717` | `0.01061` | `0.01216` | `0.01095` | `0.01279` |
| **`affine_8b_all_h8`** (`--mode 8b`) | **`0.01621`** | **`1.06×`** | `95.99%` | `0.00428` | `0.01713` | `0.01281` | `0.01156` | `0.01738` |
| **`★ affine_6b_8b_h8`** (domyślny) | **`0.01811`** | **`1.18×`** | `95.51%` | `0.00540` | **`0.01727`** | `0.01547` | `0.01480` | `0.01813` |
| Official `FP8 W8A16` (gate) | `0.01954` | `1.27×` | `95.66%` | `0.00500` | `0.03270` | `0.01553` | `0.01494` | `0.01887` |
| Official `FP8 W8A8` (served) | `0.02216` | `1.44×` | `95.23%` | `0.00586` | `0.02340` | `0.01902` | `0.01703` | `0.02238` |
| `affine_6b_dense6b_h6` | `0.02256` | `1.47×` | `94.68%` | `0.00729` | `0.02472` | `0.01993` | `0.01562` | `0.02261` |
| `FITQ 4.83 bpw (A8)` | `0.02372` | `1.54×` | `95.10%` | `0.00728` | `0.03100` | `0.02000` | `0.01603` | `0.02684` |
| `affine_5b_8b_h8` | `0.02482` | `1.62×` | `94.70%` | `0.00724` | `0.02432` | `0.02191` | `0.01907` | `0.02414` |
| `affine_4b_8b_h6` | `0.04488` | `2.92×` | `93.11%` | `0.01343` | `0.04529` | `0.04173` | `0.03518` | `0.04377` |

**Decyzja:** Domyślny format to **`Affine 6b/8b g=64`** (`-7.3%` KL vs `FP8 W8A16`, `-18.3%` vs `FP8 W8A8`, prawie `2×` niższy KL w `tools`, zero kalibracji), z pełnym wsparciem `--mode 8b` (`1.06×` floor, `+8 GB` RAM) w tym samym silniku.

---

## 2. Format kontenera `HMQ v1` i budżet pamięci Unified RAM (`128 GB`)

### 2.1 Pliki kontenera

- `manifest.json` — pełna konfiguracja `Qwen4Moe`, lista 1 122 tensorów (ze sklejonymi 1 466 źródłowymi), offsety, kształty, podziały Shared-X (`splits`).
- `weights.hmq` (**29.44 GiB**, wyrównanie tensorów 128 B, cały plik 16 KiB) — 64-bajtowy nagłówek + wszystkie wagi trunka, MTP3, `lm_head`, `embed_tokens` i `Vision Tower`.
- `ple.bin` (**38.15 GiB**, wyrównanie 16 KiB) — bezstratna tabela `BF16` z 128 sklejonych shardów `layers.1.ple.ple_embedding.ngram_embedding` (`[160003584, 128]`), mapowana zero-copy (`MTLBuffer NoCopy`, cold load **`5.32 ms`**).
- Pliki tokenizera i konfiguracji (`tiktoken.model`, `tokenizer_config.json`, `config.json`, `generation_config.json`, `preprocessor_config.json`).

### 2.2 Układ pakowania bitowego (`group_size = 64`)

- **`AFFINE8_G64` (`64 B` danych + `4 B` BF16 `(scale, bias)`):**
  `uint8_t q[64]` (`4 × uint4` na grupę). Dla NAX `int8 × int8` (`122.4 TOPS`): konwersja w locie `q_s = int8(q ^ 0x80)` (1 cykl) + kompensacja `128 * row_sum(x_q)` w epilogu FP32 — 0 bitów utraty dokładności.
- **`AFFINE6_G64` (`48 B` danych + `4 B` BF16 `(scale, bias)`, układ `lo4 + hi2`):**
  - `lo4` (`32 B` = `2 × uint4`): dolne 4 bity 64 wag (`8` wag / `uint32`).
  - `hi2` (`16 B` = `1 × uint4`): górne 2 bity 64 wag (`16` wag / `uint32`).
  - Zero rozłamów przez granice słów `uint32`, 100% koalescowane 128-bitowe ładowania `uint4`, błyskawiczny unpack do `bf16` lub `int8` w TG-SRAM.

### 2.3 Grupy fuzji Shared-X (sklejone przy konwersji wzdłuż osi `N`)

1. `self_attn.qkv_idx_proj` (`10L` + `mtp.layers.0`, `AFFINE8_G64`, `[9856, 2048]`): `q_proj (8192) + k_proj (512) + v_proj (512) + indexer.index_qk_proj (640)`.
2. `linear_attn.in_proj_qkvz` (`30L`, `AFFINE8_G64`, `[12288, 2048]`): `in_proj_qkv (8192) + in_proj_z (4096)`.
3. `linear_attn.in_proj_ab` (`30L`, `BF16`, `[64, 2048]`): `in_proj_a (32) + in_proj_b (32)`.
4. `mlp.shared_expert.gate_up_proj` (`40L` + `mtp.layers.0`, `AFFINE8_G64`, `[1024, 2048]`): `gate_proj (512) + up_proj (512)`.
5. `ple.kv_proj` (`L=1`, `AFFINE8_G64`, `[10240, 2048]`): `key_proj (8192) + value_proj (2048)`.
6. `{attn,mlp}_hyper_connection.input_mix_down_inject` (`40L×2` + `mtp×2`, `BF16`, `[260, 8192]`): `input_mix_weight_down (256) + block_inject_weight (4)`.

### 2.4 Całkowity budżet RAM (128 GB M5 Max)

| Obszar | Rozmiar |
|---|---:|
| `weights.hmq` (routed 6b, dense 8b, head 8b, micro BF16, embed, ViT BF16, MTP3) | `29.44 GiB` |
| `ple.bin` (lossless BF16 n-gram table) | `38.15 GiB` |
| Pula KV Cache L1 (`3,000,000` tokenów `4-bit L=12 trellis-kv` + `FP8` indexer @ `6,160 B/tok`) | `~17.21 GiB` |
| Kotwice stanów GDN + bufory aktywacji (`C ≤ 8`) + Image-Embedding Cache L1 | `~2.50 GiB` |
| **RAZEM** | **`~87.3 GiB`** (`~40 GB` wolnego RAM dla macOS i IDE) |

---

## 3. Pięć silników sprzętowych Metal 4.1

### Engine 1 — Deduplicated Fused `Affine 6b` (`8b`) Routed MoE
- **Routing + Deduplikacja w poprzek `M` tokenów (`M = C × (1 + K_mtp)`):** router BF16 (`[256, 2048]`) → softmax + top-8 + renorm → `bitonic sort` w TG buduje `expert_offsets[257]`, `sorted_tok_idx`, `sorted_weights`.
- **3-ścieżkowy dispatch per ekspert (wg `cnt = tokens_hitting_expert`):**
  - `cnt ∈ [1, 3]`: koalescowany `uint4` register GEMV (`~505 GB/s`), sfuzowany **`gate + up + SiLU`** w rejestrach bez pośredniego zapisu do DRAM, następnie `down` z mnożeniem przez wagę routera.
  - `cnt ∈ [4, 63]`: **Metal 4.1 NAX `matmul2d`** (`BM=16, BN=64`, rozpakowanie `6b → bf16` w TG-SRAM).
  - `cnt ≥ 64` (prefill `chunk=4096`): **Metal 4.1 NAX `int8 × int8 → int32` (`122.4 TOPS`)** z dynamicznym per-token A8 + unpack `6b → int8` w TG-SRAM.
- **Deterministyczne `gather_out` bez atomików:** każdy token sumuje swoje 8 wyjść w stałej kolejności `k = 0..7` (zero atomików, bitowy determinizm).

### Engine 2 — Descriptor-Driven Shared-X `Affine 8b` Dense + `lm_head`
- Wspólny interfejs dla sklejonych projekcji Shared-X i pojedynczych projekcji `8b`:
  - `M ≤ 4`: koalescowany `uint4` register GEMV (`542–556 GB/s`, 1–4 wiersze/SG).
  - `M ∈ [8, 63]`: Metal 4.1 NAX `bf16 × u8 → fp32` (`45.6–49.5 µs` flat, `64 TFLOPS`).
  - `M ≥ 64`: Metal 4.1 NAX **`int8 × int8 → int32` (`122.4 TOPS`)** (`q_s = q ^ 0x80` + korekta `128 * sum_x`).
- **`lm_head` (`[248320, 2048]` `8b`):** dedykowany warp-GEMV bez split-K z natychmiastowym argmax/top-k dla `M = 1..4` (MTP3 weryfikacja 4 tokenów w jednym przejściu po wagach `< 1.0 ms`).

### Engine 3 — BF16 Micro-Linears + 4-Stream Hyper-Connection + GDN Linear Attention
- **199 mikrowarstw BF16:** zero-split-K warp-GEMV dla `wide-N/small-K` (`input_mix_weight_up [8192, 256]`) i `small-N/wide-K` (`input_mix_down_inject [260, 8192]`, `in_proj_ab [64, 2048]`, `mlp.gate [256, 2048]`, `shared_expert_gate [1, 2048]`).
- **4-stream Hyper-Connection (`hc_count=4, hc_lowrank=256`):** sfuzowana ścieżka `hc_norm → mix_down+inject → mix_up → residual mix` (4 strumienie po `2048` = `8192`).
- **30 warstw `linear_attention` (Gated DeltaNet + causal conv1d):**
  - **Decode / MTP3 (`M=1..4` na slot):** pojedynczy sfuzowany kernel per warstwa (conv1d `k=4` + SiLU + L2-norm Q/K + aktualizacja stanu `S [32, 128, 128]` w `FP32` + wyjście + RMSNorm-gate `z`).
  - **Prefill (`chunk=4096`):** chunkowany **WY-transform GDN** na **Metal 4.1 NAX (`64 TFLOPS`)** z bezpośrednim zapisem stanu końcowego chunka do kotwicy prefix cache.

### Engine 4 — On-Chip ≤32 KiB TG-SRAM `4-bit L=12 trellis-kv` + 1M QSA + Lossless BF16 PLE
- **`4-bit L=12 trellis-kv` (`132 B/vec`, 11 warstw QSA = 10 trunk + 1 MTP):**
  - Zrotowana baza Hadamarda `H_256` + `128`-stanowy koder Viterbiego mieszczący się w **`32,768 B` TG-SRAM** na M5 Max:
    - Backpointers `255 × 128 B = 32,640 B` w TG-SRAM + `128` kosztów `fp16` trzymanych w rejestrach SIMD (`4` stany/wątek × `32` wątki, przejścia przez `simd_shuffle_xor`), albo wariant 2-pass `128+127` (`16.6 KiB` TG-SRAM, wyższe occupancy).
  - Dekoder selektywny w bazie `H_256` + `FP8` sparse indexer (bloki 4-tok, top-512 bloków = `≤ 2,048` tokenów / zapytanie).
  - 3-ścieżkowa deduplikacja bloków (`T=1` direct, `2≤T≤8` 1-TG lock-free hash dla MTP3, `T>8` device hash + przyczynowy `blocked_topk` `q_block=1024` w prefillu) + Metal 4 NAX `indexed_attention`.
  - Całe 10L QSA przy `1M` kontekście z Unified RAM: **`< 0.6 ms`**.
- **Lossless BF16 PLE (`L=1`):** bezpośredni gather 16 n-gramów (`16 × 128 BF16 = 4 KiB/tok`) z `ple.bin` (`MTLBuffer NoCopy`) + `ple.kv_proj` (`8b`) + dilated depthwise `conv1d` (`k=4, d=3`) + gating na 4 strumieniach HC.

### Engine 5 — Multimodal Vision Tower (`Qwen4MoeVision` 27L BF16) + 3D MRoPE + Image Cache
- Pełny 27-warstwowy ViT w dokładnym `BF16` (`832 MiB`): `Conv3D` patch embed (`t=2, p=16`) + 2D biliniowy `pos_embed` + 27 bloków FlashAttention-NAX + `gelu_pytorch_tanh` MLP + Spatial Merger (`2×2 → 2048`).
- Natywne 3D `mrope_interleaved ([11, 11, 10])` w kernelu RoPE dla QSA i MTP.
- **Content-Addressed Image Embedding Cache:** kluczowany przez `BLAKE3(image_bytes || dims)` (L1 RAM + L2 NVMe); hash obrazu jest mieszany w kluczach stron Prefix Cache, więc wieloturowe rozmowy ze screenshotami/PDF-ami w 100% trafiają w prefix cache bez powtórnego uruchamiania ViT.

---

## 4. Runtime: Continuous Batching (`C=1..8` + MTP3), Chunked Prefill i 2-Tier Prefix Cache

1. **Natywny tokenizer C++20 (`tiktoken.model`):** pełne wsparcie BPE z 248 320 tokenami, pre-tokenizacją Qwen4, tokenami specjalnymi (`<|im_start|>`, `<|im_end|>`, `<|vision_start|>`, `<|image_pad|>`, `<think>`, `<tool_call>`) i szablonem czatu.
2. **Continuous Batching (`C = 1..8`) z MTP3 w każdym slocie:**
   - Każdy aktywny slot generuje z MTP3 (`K=3`, weryfikacja `4` tokenów/krok).
   - Auto-przełączanie ścieżek: `C=1` (`M=4`, GEMV) ↔ `C=2..8` (`M=8..32`, Metal 4.1 NAX).
   - Chunked Prefill (`4096`, ogon `≤ 1024`, adaptacyjne mniejsze kawałki przy aktywnym slocie interaktywnym) bez blokowania streamingu.
   - Pre-encoded command buffers (`1–2` commity na krok MTP3, zero Pythona na gorącej ścieżce).
3. **Heavy / Persistent 2-Tier Prefix Cache (L1 Unified RAM + L2 NVMe `F_NOCACHE`):**
   - Stronicowanie po `P = 64` tokeny (`16` bloków indexera `FP8` + `trellis-kv` wszystkich 11 warstw QSA = `~394 KiB/strona`), kluczowanie łańcuchem `BLAKE3` w drzewie Radix (ref-counted zero-copy między slotami).
   - **Kotwice stanów GDN** (`30L linear_attn + conv1d + PLE conv1d`, `~35 MiB/kotwica`): zapisywane co `4,096` tokenów i na granicach tur/narzędzi w ramach limitu `snapshot_budget`; przy trafieniu częściowym cofnięcie do najbliższej kotwicy GDN i przeliczenie wyłącznie ogona.
   - **L2 NVMe (`~/.cache/heavymetal/kv_l2/`):** asynchroniczny `write_through` (`< 1 ms` pauzy), odczyt/zapis przez `F_NOCACHE` (`pread`/`pwrite`) omijający OS page cache — cold restore `100K` (`~630 MB`) w **`< 0.1 s`**, `1M` (`~6.1 GB`) w **`< 1.0 s`**.
4. **Serwer HTTP/SSE OpenAI-compatible:** `/v1/chat/completions`, `/v1/models`, `/metrics`, streaming SSE, parsowanie `reasoning_content` (`<think>`) i `tool_calls` (`<tool_call>`), obsługa `image_url` (base64 / plik lokalny).

---

## 5. Kamienie milowe i zmierzone wyniki końcowe (Apple M5 Max)

| Faza | Status | Zakres | Zmierzone wyniki na krzemie M5 Max |
|---|---|---|---|
| **M0** | **DONE** | Repo, CMake + Metal 4.1 (`-std=metal4.1`), konwerter C++20 `HMQ v1`, zero-copy loader, testy bit-exact CPU/GPU/PyTorch | `weights.hmq` (`29.44 GiB`) w **`7.85 s`** (`4.03 GB/s`), cold load **`3.02–5.32 ms`**, **`0` bit diff** CPU↔GPU↔PyTorch |
| **M1** | **DONE** | Natywny tokenizer C++20 `tiktoken` (`6.72 M tok/s`, 35/35 = 100% parity), Engine 1 (dedup `Affine 6b/8b` MoE + GPU indirect dispatch), Engine 2 (`Affine 8b` GEMV `m1/m4/m8` + NAX `bf16`/`i8`), Engine 3 (BF16 mikrowarstwy, 4-stream HC, GDN) | `cos ≥ 0.99994` (`1.00000` na GDN + `nax_bf16_dynamic`), 40L MoE `M=1: 3.25 ms`, `M=4: 7.19 ms (~398 GB/s)`, 30L `in_proj_qkvz: 1.77 ms (453 GB/s)`, prefill **`58.4 TFLOPS`** BF16 / **`85.5 TOPS`** INT8, 30L GDN **`0.63/0.76 ms`** |
| **M2** | **DONE** | Pełny forward 40L (`Qwen4Engine`), CPU `mmap` PLE (zwalnia `38.15 GiB` GPU Working Set i usuwa 19 s IOAccelerator wire-in), CLI `hm-generate`, bramka jakościowa `v2` vs dokładny BF16 Teacher | Na identycznych `6×512` (1 559 tokenów, 6 domen): PyTorch ref `KL=0.03066`, HeavyMetal BF16 KV **`KL=0.03210`** (identyczne **`94.29%` Top-1 / `99.87%` Top-5**, lepsze `ΔPPL +0.64%` vs `+1.04%`); `M=1` decode **`88.4–97.8 tok/s`** |
| **M3** | **DONE** | `4-bit L=12 trellis-kv` w **`18,608 B` TG-SRAM** (`132 B/vec`, `5.67 GiB / 1M` KV), 1M QSA sparse indexer (`top-512` + tail), 3-ścieżkowa dedup | **`SQNR = 22.72 dB`** (`+2.48 dB` vs scalar 4-bit+FWHT), `0` bit diff CPU↔GPU; 10L QSA @ **1M ctx** (`5.16 GiB`): `M=1: 0.305 ms`, `M=4: 0.742 ms`; end-to-end 40L `KL_trellis` delta **`+0.0029`** (`0.03502`, `99.94%` Top-5, `0.234%` HC flips) |
| **M4** | **DONE** | Natywny `Mtp3Drafter` (`K=3` w 1 CB: **`4.45 ms`**), GPU `uint4` zero-recompute rollback (`0.12 ms`), `ContinuousBatchScheduler` (`C=1..8`, adaptacyjne MTP3, Chunked Prefill `4096`/`512`) | `C=1` MTP3 **`120.4 tok/s`** (`1.49×` vs `80.6 tok/s`, `accept=62.0%`, `95/96` greedy parity); `C=4` **`131.8 tok/s`** agg; `C=8` **`151.0 tok/s`** agg (`+60%` po `hm_affine8_gemv_m8`); 200K Monte Carlo Leviathan-2023 `max|ΔP|=0.00123` |
| **M5** | **DONE** | 2-Tier Persistent Prefix Cache (ARM64 NEON BLAKE3 Radix 64-tok + kotwice GDN + L2 async NVMe `F_NOCACHE` + hardware CRC32C) | Async `write_through` **`0.0012 ms` avg**; 100K NVMe restore **`55.3 ms` (`11.24 GiB/s`)**; E2E 1681-tok TTFT: cold `1,165 ms` → L1 hit **`210.6 ms` (`5.5×`)** → L2 NVMe cold restore **`76.2 ms` (`15.3×`, `0` diff L1↔L2)** |
| **M6** | **DONE** | 27L BF16 `Qwen4MoeVision` (FP32 residual + NAX Flash Attn + SHA-256 Image Cache + 3D MRoPE) + OpenAI HTTP/1.1 & SSE Server (`hm-serve`, `Qwen4ChatRenderer` 100% parity z `encoding_qwen4.py`, `Qwen4StreamParser` 100% parity z `qwen4_detector.py`) | ViT `448×448`: **`cos=0.999854`** vs PyTorch FP32 (bije PyTorch MPS BF16 `0.99892`), **`21.7 ms`** (L1 hit `0.020 ms`, L2 `0.229 ms`); Live `hm-serve`: SSE `<think>` (`230 ms`), XML `<tool_call>` → `tool_calls` (`738 ms`), base64 PNG Vision (`423 ms`), concurrent `C=4` SSE (`423 ms`), `10/10` CTest PASS |
