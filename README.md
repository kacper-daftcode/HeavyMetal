# HeavyMetal

Natywny, bez-zależnościowy silnik wnioskowania **C++20 / Objective-C++20 + Metal 4.1 (`-std=metal4.1`)** zbudowany od zera dla **`Qwen4-35B-A3B`** na **Apple M5 Max (128 GB Unified RAM, 40 GPU cores, Metal 4.1 NAX)**.

Pełna specyfikacja architektury, pomiary krzemu i wyniki bramki jakościowej `v2`: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Zrealizowane podsystemy (M0–M6 — 100% DONE)

- **M0 — Kontener `HMQ v1` i Zero-Copy Loader:**
  - `hm-convert`: równoległy konwerter `safetensors → weights.hmq (29.44 GiB) + ple.bin (38.15 GiB)` z fuzją Shared-X (`1466 → 1122` tensorów) w **`7.85 s` (`4.03 GB/s`)**, `0` bit-diff vs PyTorch & Metal GPU.
  - Cold load w **`3.02–5.32 ms`**; `ple.bin` mapowane czystym CPU `mmap(PROT_READ)` (oszczędza `38.15 GiB` GPU Working Set i usuwa 19 s IOAccelerator wire-in).
- **M1 — Natywny Tokenizer + 3 Silniki Obliczeniowe Metal 4.1:**
  - Bez-zależnościowy tokenizer `tiktoken` (`248 320` tokenów, ładowanie `27 ms`, **`6.72 M tok/s`**, `35/35` = 100% parity z oficjalnym `tiktoken`).
  - Engine 1 (dedup `Affine 6b/8b` MoE + GPU indirect dispatch: 40L `M=1: 3.25 ms`, `M=4: 7.19 ms ~398 GB/s`), Engine 2 (`Affine 8b` GEMV `m1/m4/m8` + `58.4 TFLOPS` BF16 / `85.5 TOPS` INT8 NAX), Engine 3 (4-stream HC + 30L GDN: `0.63/0.76 ms`, `cos = 1.00000`).
- **M2 — Pełny 40-warstwowy silnik `Qwen4Engine` + CLI `hm-generate`:**
  - Jakość end-to-end vs dokładny BF16 Teacher (`6×512`, 6 domen): `KL = 0.03210` (vs symulacja PyTorch `0.03066`), identyczne **`94.29%` Top-1 / `99.87%` Top-5**, lepsze `ΔPPL (+0.64% vs +1.04%)`.
- **M3 — On-Chip `≤ 32 KiB` TG-SRAM `4-bit L=12 trellis-kv` + 1M QSA:**
  - 128-stanowy koder Viterbiego w **`18,608 B` TG-SRAM**, **`SQNR = 22.72 dB`** (`+2.48 dB` vs scalar 4-bit+FWHT), **`5.67 GiB / 1M` tokenów KV**.
  - 10L QSA @ **1M kontekście** (`5.16 GiB` DRAM): `M=1: 0.305 ms`, `M=4: 0.742 ms`; narzut end-to-end na 40L: tylko **`+0.0029` KL** (`99.94%` Top-5).
- **M4 — Natywne MTP3 (`K=3`) + Continuous Batching (`C=1..8`) + Chunked Prefill:**
  - `Mtp3Drafter` (`K=3` w 1 CB: **`4.45 ms`**) + GPU `uint4` zero-recompute rollback (`0.12 ms`) + dokładny weryfikator Leviathan-2023.
  - `C=1` MTP3 **`120.4 tok/s`** (`1.49×` vs `M=1`, `accept = 62%`), `C=4` **`131.8 tok/s`**, `C=8` **`151.0 tok/s`** aggregate.
- **M5 — 2-Tier Persistent Prefix Cache (L1 Unified RAM Radix + L2 NVMe `F_NOCACHE`):**
  - ARM64 NEON BLAKE3 + kotwice GDN + sprzętowe CRC32C: async `write_through` **`0.0012 ms` avg**, cold restore `100K` **`55.3 ms` (`11.24 GiB/s`)**.
  - E2E TTFT na 1 681 tok: cold `1,165 ms` → L1 hit **`210.6 ms` (`5.5×`)** → L2 NVMe cold restore **`76.2 ms` (`15.3×`, `0` diff L1↔L2)**.
- **M6 — 27L BF16 Vision Tower + 3D MRoPE + Serwer OpenAI HTTP/SSE (`hm-serve`):**
  - `Qwen4MoeVision` (`cos = 0.999854` vs PyTorch FP32, `21.7 ms` @ `448×448`, SHA-256 L1/L2 Image Cache `0.020 ms` / `0.229 ms`).
  - Zero-dependency HTTP/1.1 + SSE (`hm-serve`): `/v1/chat/completions`, `/v1/models`, `/metrics`, `/health`, 100% parity z `encoding_qwen4.py` i `qwen4_detector.py` (`reasoning_content`, XML `<tool_call>` → `tool_calls`, base64 `image_url`).

## Budowanie i testy (`10/10` CTest + live E2E)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

## Narzędzia CLI

```bash
# 1. Konwersja checkpointu BF16 -> HMQ v1 (Affine 6b/8b + ple.bin)
./build/hm-convert /path/to/Qwen4-35B-A3B /path/to/Qwen4-35B-A3B-HeavyMetal-6b8b --mode 6b8b

# 2. Inspekcja i weryfikacja bit-exact GPU vs CPU
./build/hm-inspect /path/to/Qwen4-35B-A3B-HeavyMetal-6b8b --verify-gpu

# 3. Generowanie CLI (tekst + opcjonalnie Vision --image + --prefix-cache + --kv trellis|bf16)
./build/hm-generate --model /path/to/Qwen4-35B-A3B-HeavyMetal-6b8b \
  --chat --kv trellis --prompt "Explain Metal 4.1 NAX in two sentences."

# 4. Produkcyjny serwer OpenAI HTTP/SSE (C=1..8, MTP3, Trellis-KV, L1/L2 NVMe Prefix Cache, Vision)
./build/hm-serve --model /path/to/Qwen4-35B-A3B-HeavyMetal-6b8b \
  --host 127.0.0.1 --port 8080 --max-slots 8 --max-seq 32768 --kv-pages 2048
```
