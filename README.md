# HeavyMetal

Natywny silnik wnioskowania C++20 / Objective-C++20 + **Metal 4.1** zaprojektowany od zera dla **`Qwen4-35B-A3B`** na **Apple M5 Max (128 GB Unified RAM, 40 GPU cores, Metal 4.1 NAX)**.

## Architektura docelowa (fuzja pomiarów M5 Max + raportów RTX 5090 / 4× M5 Ultra)

Pełna specyfikacja architektury, zmierzone liczby z krzemu i bramki jakościowej `v2`, schemat 5 silników Metal 4.1 oraz roadmapa M0–M6: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

- **Format wag (`HMQ v1`):** `Affine 6b/8b g=64` (domyślny: `KL = 0.01811`, `-7.3%` vs oficjalny FP8 W8A16, `~2×` niższy KL w `tools`) + tryb `--mode 8b` (`KL = 0.01621 = 1.06×` floor).
  - Routed MoE (`40L + MTP`): `Affine 6b g=64` w układzie `lo4+hi2` (`3 × uint4 = 48 B` / 64 wagi, zero rozłamów między słowami).
  - Dense trunk (`GDN`, `QSA`, `Shared`, `Indexer`, `PLE proj`, `MTP fc`) + `lm_head`: `Affine 8b g=64` (`4 × uint4 = 64 B` / 64 wagi) ze sklejonymi grupami Shared-X przy konwersji.
  - 199 mikrowarstw (`hyper_connection`, `mlp.gate`, `in_proj_ab`, `shared_expert_gate`), `embed_tokens` i pełny 27-warstwowy `Vision Tower`: dokładne `BF16`.
  - `PLE` (`L=2`): bezstratny `BF16` w osobnym pliku `ple.bin` (`40.96 GB`), mapowany zero-copy przez `mmap` + `newBufferWithBytesNoCopy`.
- **5 silników Metal 4.1:**
  1. Deduplicated Fused MoE (`uint4` GEMV `cnt < 4`, Metal 4 NAX `cnt ≥ 4`, `int8×int8` `122.4 TOPS` w prefillu).
  2. Descriptor-Driven Shared-X Dense `8b` + `lm_head` (próg przejścia GEMV → NAX dokładnie przy `M = 8`).
  3. Zero-Split-K BF16 mikrowarstwy + sfuzowany GDN decode / WY-transform NAX prefill.
  4. On-chip `≤ 32 KiB` TG-SRAM `4-bit L=12 trellis-kv` + 1M QSA Attention + lossless BF16 PLE.
  5. Multimodal Vision Tower (`Qwen4MoeVision` 27L BF16) + 3D `mrope_interleaved` + SHA-256 Image-Embedding Cache.
- **Runtime:** Continuous Batching (`C = 1..8` z MTP3 w każdym slocie), Chunked Prefill (`4096`), oraz 2-Tier Persistent Prefix Cache (L1 Unified RAM 3M-tok + L2 NVMe `F_NOCACHE` z kotwicami GDN).

## Kamienie milowe

- **M0 (aktualny):** Szkielet CMake/Metal 4.1, równoległy konwerter C++20 `hm-convert` (`safetensors → HMQ v1 + ple.bin`), zero-copy loader `MTLBuffer`, testy bit-exact (`max_err == 0`) CPU + GPU Metal 4.1 + weryfikacja przeciw PyTorch.
- **M1:** Kernele obliczeniowe Metal 4.1 (MoE, Shared-X Dense, BF16 micro-linears, GDN).
- **M2:** Pełny forward 40L + bramka jakościowa `v2` (`KL ≤ 0.0185`).
- **M3:** `4-bit L=12 trellis-kv` w `≤ 32 KiB` TG-SRAM + 1M QSA.
- **M4:** MTP3 + Continuous Batching (`C = 1..8`) + Chunked Prefill.
- **M5:** 2-Tier Persistent Prefix Cache (L1 RAM + L2 NVMe `F_NOCACHE`).
- **M6:** Vision Tower + serwer OpenAI API (SSE, `tool_calls`, `reasoning_content`, `image_url`).

## Budowanie

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```
