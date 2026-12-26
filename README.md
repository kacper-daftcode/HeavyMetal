# HeavyMetal

**A zero-dependency native C++20 / Objective-C++20 + Metal 4.1 (`-std=metal4.1`) LLM inference engine and laptop-native macOS daemon for Apple Silicon.**

HeavyMetal runs directly on Metal 4.1 NAX silicon with custom hand-tuned GPU kernels, persistent 2-tier L1/L2 NVMe Prefix Caching, 1M-context `4-bit L=12` Trellis-KV compression, native MTP3 speculative decoding, multimodal vision, multi-model serving with **`0 GB` idle GPU RAM**, OpenAI + **Anthropic Messages (`/v1/messages`)** compatibility, strict JSON Schema / `tool_choice` enforcement, and a single-pass **Jev Decision Engine (`POST /v1/decide`)** with zero weight duplication.

> Full silicon architecture, quantization math, and M5 Max benchmarks: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** · Technical Report: **[docs/HeavyMetal-Qwen4-35B-A3B-M5Max-Metal41-Report.pdf](docs/HeavyMetal-Qwen4-35B-A3B-M5Max-Metal41-Report.pdf)**

---

## Highlights

- **Zero external runtime dependencies:** Pure C++20 + Objective-C++20 + Metal 4.1. No Python, no PyTorch, no Docker, no Node.js. `heavymetal.metallib` is embedded directly into the Mach-O binary so `hm` is completely standalone.
- **Quad-architecture multi-model serving on one port:**
  - **`NemoChonk-Nano-95B-A7B` (Mistral 5 Nano, Engine 8):** Flagship **`49.06 GiB`** GPU (`53.7 GiB` disk) calibrated `5b6b` HMQ ABI v2 hybrid (`40` fused blocks / `72` sublayers: `32×` `H=3` Householder GDP + `8×` DeepSeek Sparse Attention `16Q/1KV` with Lightning Indexer `top-2048` + `WideResidual S=3` + `512`-expert native OCP **MXFP4** MoE with bit-exact transposed `MXFP4_G32_T` **86.85%** sparse decode), lossless CPU-`mmap` BF16 `embed.bin` (`1.50 GiB`), lazy-loaded 30-layer BF16 **Pixtral Vision** (`3.11 GiB`, `2.6 ms` load), native **1M context** (`4-bit L=12` Trellis-KV in `~2.06 GiB` KV + `~1.16 GiB` indexer, or paged `Q8_0`), and native **MTP (`K=1..3`)** hitting **`130.5–149.6 tok/s`** at `C=1` and **`293.7 tok/s`** aggregate at `C=8` on M5 Max (`KL = 0.00836`, beating Official MXFP8 `0.00967`).
  - **`Dory2.0-4B` (`Dory2ForCausalLM`, Engine 7):** Ultra-compact **`3.36 GiB`** calibrated `5b6b` HMQ ABI v2 looped-recurrent hybrid (`14 in + 24 rec × K∈{1..4} + 14 out`, `H=3` Householder GDP + GQA + ReLU² sparse MLP) featuring `RHT128_LM5_G128` + inline 6-bit sparse `down_proj`, 4-tier per-request `effort_scales_loops` (`off`/`low` → `K=1`, `medium` → `K=2`, `high` → `K=3`, `xhigh` → `K=4`), and lossless multi-slot **`loop_draft` speculative decoding** (`K_draft=1 → K_target ∈ {3, 4}`, up to **`178.5 tok/s`** at `K=1` and **`95.3–100.4 tok/s`** at `K=4`/`K=3` over live HTTP on M5 Max).
  - **`Qwen4-35B-A3B` (Full, Lite & Low-RAM 3b):** 40-layer hybrid GDN + QSA MoE with lossless CPU-`mmap` BF16/4b PLE, `4-bit L=12` Trellis-KV (1M context in `5.67 GiB`), native MTP3 (`K=3`, up to `120.4 tok/s` @ `C=1` and `151.0 tok/s` @ `C=8` on M5 Max), and 27-layer BF16 Vision Tower (`cos = 0.999854` vs PyTorch FP32). Both Full and Lite profiles share the exact same `weights_base.hmq` buffer (`+0 B` extra RAM).
  - **`Edge0-8B-A1B` (`BailingMoeV3`, Engine 6):** Ultra-fast `4.17 GiB` 4-bit MoE (1B active parameters) with paged `Q8_0` MLA KV cache, 18-layer KDA recurrent state, LoRA adapters, and N-gram speculative drafting — ideal for low-latency text, autocomplete, and System-1 decisions.
- **OpenAI + Anthropic Messages API + Structured Outputs:**
  - `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/models`, `GET /health`, `GET /metrics` (Prometheus & JSON).
  - `POST /v1/messages` with full Anthropic SSE streaming, `thinking` blocks, `tool_use` / `tool_result`, `x-api-key` auth, and `cache_control: {"type": "ephemeral"}` mapped directly to `PrefixCache::pin_prefix()`. Works out-of-the-box with **Claude Code**.
  - Incremental RFC-8259 JSON & JSON Schema PDA/DFA logit masking for `response_format` (`json_object`, `json_schema`) and real `tool_choice` (`auto`, `none`, `required`, forced function).
- **Jev Decision Engine (`POST /v1/decide`) — System-1 classification with `+0 B` duplicate weights:**
  - Single-pass forward with **0 autoregressive decode steps** supporting `noul` (boolean), `choice` (2–16 options), and `rating` (discrete + continuous expected value $\mathbb{E}[r]$ for RAG reranking).
  - Built-in probability calibration (`prior` with bounded LRU PMI prior cache, 2-way `permute` for 0% positional bias), selective S1 → S2 confidence escalation (`escalate_below`), and **Multimodal Vision Jev** (automatically routes `images` to `nemochonk-nano` or `qwen4-35b-a3b-lite`).
- **Smart Auto-Router (`"model": "auto"`):** Routes each request automatically across registered models using vision presence, context size, reasoning effort, loaded state, and battery/Eco policy (emitting `X-HeavyMetal-Routed-Model` and `X-HeavyMetal-Route-Reason`).
- **Laptop-Native macOS System Service (`launchd` + `PowerMonitor` + `HeavyMetalBar.app`):**
  - Starts at **`0 GB` GPU RAM** (`start_idle: true`), auto-wakes on the first request, flushes L2 NVMe Prefix Cache and auto-unloads after idle timeout (`300s` on AC, `60s` on battery).
  - Native `IOKit` / `NSProcessInfo` integration: holds `IOPMAssertion` (`PreventUserIdleSystemSleep`) strictly while inference slots are active, flushes and unloads on `will_sleep`, and reacts to macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` and thermal state.
  - Lightweight native SwiftUI/AppKit **Menu Bar app** (`HeavyMetalBar.app`, launched via `hm bar`), live terminal dashboard (`hm top`), and L2 cache CLI (`hm cache stats|clear|prune`).

---

## Requirements

- **Hardware:** Apple Silicon Mac (tuned for **Apple M5 Max**; Metal 4.1 NAX kernels require Apple Silicon with Metal 4.1 support).
- **OS & Toolchain:** macOS 26+ / Xcode 26+ SDK supporting `xcrun -sdk macosx metal -std=metal4.1`, CMake `>= 3.24`.
- **Unified Memory recommendations:**

| Profile / Model | Disk Size (HMQ) | Active RAM | Recommended Mac RAM |
|---|---:|---:|---:|
| `dory2-4b` (calibrated `5b6b` HMQ ABI v2) | `3.36 GiB` | `~6–13.8 GiB` | `16 GB+` |
| `edge0-8b-a1b` (4-bit HMQ v1) | `4.17 GiB` | `~5–6 GiB` | `16 GB+` |
| `qwen4-35b-a3b-3b` (3-bit RHT-64 Low-RAM) | `26.7 GiB` | `~15.6 GiB` GPU | `24–32 GB+` |
| `nemochonk-nano` (Mistral 5 Nano `5b6b` + MXFP4 + Pixtral) | `53.7 GiB` | `49.6–54.9 GiB` GPU | `64–128 GB` |
| `qwen4-35b-a3b-lite` (HMQ v2 `--lite-only`) | `~59 GiB` (`base` + `ple`) | `~26–35 GiB` | `64 GB+` |
| `qwen4-35b-a3b` (Full HMQ v2 `6b8b`) | `67.59 GiB` | `~44–87 GiB` (up to 1M KV) | `96–128 GB` |
| Multi-model (`nemochonk` + `qwen4` + `edge0` + `dory2`, lazy idle) | `128.8 GiB` | `0 GB` idle / LRU budget | `96–128 GB` |

---

## Quick Start

### 1. Build & Install

```bash
git clone https://github.com/kacper-daftcode/HeavyMetal.git
cd HeavyMetal

# One-command build & install (~/.local/bin/hm + ~/Applications/HeavyMetalBar.app)
./scripts/install.sh --test
```

Or build manually with CMake:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DHM_BUILD_MENUBAR=ON
cmake --build build -j
ctest --test-dir build --output-on-failure
cmake --install build --prefix ~/.local
```

> All **26/26** CTest suites pass cleanly on a fresh checkout without any downloaded weights (checkpoint-specific tests skip automatically unless `HM_TEST_QWEN4_DIR` / `HM_TEST_EDGE0_DIR` / `HM_TEST_DORY2_DIR` / `HM_TEST_NEMOCHONK_DIR` are set).

### 2. Pull Pre-Packaged HMQ Models (Zero BF16 Download)

```bash
# Mistral 5 Nano NemoChonk-95B-A7B (53.7 GiB calibrated 5b6b + native MXFP4 + lazy Pixtral Vision + MTP)
hm pull nemochonk

# Dory2.0-4B (3.36 GiB calibrated 5b6b HMQ ABI v2 + BLAKE3 -> auto-registers with effort_scales_loops + loop_draft)
hm pull dory2

# Edge0-8B-A1B (4.17 GiB HMQ v1 4-bit + BLAKE3 verification -> auto-registers)
hm pull edge0

# Qwen4-35B-A3B Progressive HMQ v2 (Full 6b/8b + Lite sharing +0 B extra RAM)
hm pull qwen4

# Or Low-RAM 3b (26.7 GiB disk, 15.6 GiB GPU) / Lite-only on 64 GB Macs
hm pull qwen4-3b
hm pull qwen4-lite

# Or convert any local HuggingFace BF16 / MLX-4b checkpoint into HMQ
hm convert --src /path/to/Qwen4-35B-A3B --dst ~/Models/Qwen4-35B-A3B-HMQ --mode 6b8b
hm convert --src ~/Models/Qwen4-35B-A3B-HMQ --dst ~/Models/Qwen4-35B-A3B-HMQ-v2 --repack-v2
hm init --models-dir ~/Models
```

Pre-converted HMQ checkpoints with BLAKE3 checksums are hosted on Hugging Face:
- [`thepiratelab/NemoChonk-Nano-95B-A7B-HMQ`](https://huggingface.co/thepiratelab/NemoChonk-Nano-95B-A7B-HMQ) (`53.7 GiB` disk / `49.1 GiB` GPU, calibrated `5b6b` + native MXFP4 + 1M Trellis-KV + MTP + lazy Pixtral 30L Vision)
- [`thepiratelab/Dory2.0-4B-HMQ`](https://huggingface.co/thepiratelab/Dory2.0-4B-HMQ) (`3.36 GiB`, calibrated `5b6b` HMQ ABI v2, `effort_scales_loops` + `loop_draft`)
- [`thepiratelab/Edge0-8B-A1B-HMQ`](https://huggingface.co/thepiratelab/Edge0-8B-A1B-HMQ) (`4.17 GiB`, HMQ v1 4-bit)
- [`thepiratelab/Qwen4-35B-A3B-HMQ-3b`](https://huggingface.co/thepiratelab/Qwen4-35B-A3B-HMQ-3b) (`26.7 GiB`, 3-bit RHT-64 Low-RAM + 4-bit PLE)
- [`thepiratelab/Qwen4-35B-A3B-HMQ-v2`](https://huggingface.co/thepiratelab/Qwen4-35B-A3B-HMQ-v2) (`67.6 GiB`, Progressive HMQ v2 `6b/8b`, supports `--lite-only`)

### 3. Run as a macOS System Service

```bash
hm doctor                # Verify GPU, Metal 4.1, power/thermal, config, models & service
hm service install       # Install & start com.heavymetal.server LaunchAgent (0 GB GPU idle)
hm service status        # Check daemon state, GPU RAM, RSS & per-model idle timers
hm bar                   # Open HeavyMetalBar in the macOS Menu Bar
hm top                   # Live ANSI terminal dashboard
```

---

## API Usage Examples

### Claude Code (Anthropic Messages API)

```bash
ANTHROPIC_BASE_URL=http://localhost:8080 ANTHROPIC_API_KEY=local claude --model auto
```

Direct `POST /v1/messages` request with prompt caching (`cache_control` pins the prefix in L1/L2 Prefix Cache):

```bash
curl -s http://localhost:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "auto",
    "max_tokens": 256,
    "system": [{"type": "text", "text": "You are a concise systems engineer.", "cache_control": {"type": "ephemeral"}}],
    "messages": [{"role": "user", "content": "Explain Metal 4.1 NAX in two sentences."}]
  }'
```

### OpenAI Chat Completions with `"model": "auto"` & Strict JSON Schema

```bash
curl -s -D - http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "temperature": 0,
    "enable_thinking": false,
    "messages": [{"role": "user", "content": "Return JSON for Warsaw (pop 1860000, capital)."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "city_info",
        "strict": true,
        "schema": {
          "type": "object",
          "properties": {
            "city": {"type": "string"},
            "population": {"type": "integer"},
            "is_capital": {"type": "boolean"}
          },
          "required": ["city", "population", "is_capital"],
          "additionalProperties": false
        }
      }
    }
  }'
```

### Jev Decision Engine (`POST /v1/decide`)

Evaluate multiple isolated decisions over a shared context (and optional screenshots) in a single pass with zero generated tokens:

```bash
curl -s http://localhost:8080/v1/decide \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "policy": "Interrupt ONLY for prod outages, security leaks, or urgent live messages.",
    "context": "PagerDuty ALERT: Production Postgres primary disk at 99.4%, writes failing.",
    "calibrate": "permute",
    "escalate_below": 0.80,
    "decisions": [
      {"id": "interrupt_user", "type": "noul",   "question": "Immediately interrupt the user?"},
      {"id": "category",       "type": "choice", "question": "Event type", "options": ["outage", "promo", "social", "newsletter"]},
      {"id": "urgency",        "type": "rating", "question": "Urgency (1=ignore, 5=critical)", "min": 1, "max": 5}
    ]
  }'
```

- **Action guardrails:** Use `"calibrate": "permute"` to run forward and reversed option orders off the same cached prefix anchor, eliminating positional bias.
- **Multimodal screen triage:** Pass `"images": ["data:image/png;base64,..."]` with `"model": "auto"` to automatically score screenshots via `qwen4-35b-a3b-lite` (27L BF16 ViT + 4-bit HMQ v2 base, `~265 ms` on M5 Max).

---

## CLI Reference

| Command | Description |
|---|---|
| `hm serve [opts]` | Run HTTP/SSE server (`--config`, `--model`, `--host`, `--port`, `--api-key`, `--start-idle`, `--idle-timeout`) |
| `hm service <action>` | Manage macOS LaunchAgent (`install`, `uninstall`, `start`, `stop`, `restart`, `status`, `logs [-f]`) |
| `hm init [opts]` | Scan HMQ checkpoints and write `~/.config/heavymetal/config.json` |
| `hm pull <src> [opts]` | Pull & verify HMQ / MLX-4b / BF16 models (`--lite-only`, `--hf-token`, `--id`) |
| `hm rm <model>` | Unregister model from config (`--delete-files` to remove local weights) |
| `hm cache <action>` | Manage L2 NVMe Prefix Cache (`stats`, `clear`, `prune --max-gb N`) |
| `hm top` | Live ANSI terminal dashboard (GPU RAM, tok/s, Prefix Cache hit %, Power/Thermal, models) |
| `hm bar` | Launch native macOS Menu Bar app (`HeavyMetalBar.app`) |
| `hm doctor` | Full diagnostic check (GPU, Metal 4.1, Battery/Thermal, config, models, service) |
| `hm list` | List configured and discovered HMQ checkpoints |
| `hm wake [model]` | Pre-load a model into GPU/Unified RAM |
| `hm unload [model]` | Unload idle model(s) immediately to reclaim GPU RAM |
| `hm run [opts]` | One-shot CLI generation (`--model`, `--chat`, `--image`, `--kv trellis\|bf16`) |
| `hm convert [opts]` | Convert BF16 / MLX-4b safetensors to HMQ v1/v2 with BLAKE3 checksums |
| `hm inspect <dir>` | Inspect HMQ manifest (`--verify-gpu`, `--verify-checksums`) |

---

## Measured Silicon Performance (Apple M5 Max, 128 GB)

| Subsystem / Benchmark | Measured Result |
|---|---:|
| `NemoChonk-Nano-95B-A7B` (`5b6b`) `C=1` decode (`M=1` / native MTP `K=1..3`) | **`106.4 tok/s`** / **`130.5–149.6 tok/s`** (`KL = 0.00836`) |
| `NemoChonk-Nano-95B-A7B` Continuous Batching (`C=4` / `C=8`) | **`283.4 tok/s`** / **`293.7 tok/s`** |
| `NemoChonk-Nano-95B-A7B` Cold Prefill (`1K` / `4K` / `16K`, WY NAX) | **`2,046.9`** / **`1,934.6`** / **`1,702.0 tok/s`** |
| `NemoChonk-Nano-95B-A7B` 4-bit `L=12` Trellis-KV + Pixtral 30L (`224`/`448`) | **`128.4–141.9 tok/s`** (`~2.06 GiB`/1M) · **`20.2`/`85.4 ms`** |
| `Dory2.0-4B` (`5b6b`) live HTTP: `K=1` (`low`) / `K=2` (`medium`) GPU burst | **`178.5 tok/s`** / **`124.6 tok/s`** |
| `Dory2.0-4B` (`5b6b`) live HTTP: `K=3` (`high`) / `K=4` (`xhigh`) `loop_draft` | **`100.4 tok/s`** / **`95.3 tok/s`** (`160 ms` wake) |
| `Qwen4-35B-A3B` HMQ `6b8b` vs BF16 Teacher (`6×512`, 6 domains) | `KL = 0.03210` (`94.29%` Top-1, `99.87%` Top-5) |
| `Qwen4-35B-A3B` `C=1` decode with native MTP3 (`K=3`, `accept=62%`) | **`120.4 tok/s`** (`1.49×` vs `M=1`) |
| `Qwen4-35B-A3B` Continuous Batching aggregate (`C=4` / `C=8`) | **`131.8 tok/s`** / **`151.0 tok/s`** |
| `4-bit L=12` Trellis-KV (`18.6 KiB` TG-SRAM, 10L QSA @ **1M context**) | `SQNR = 22.72 dB`, `0.305 ms` (`M=1`), `5.67 GiB / 1M tok` |
| 2-Tier L1/L2 NVMe Prefix Cache (100K cold NVMe restore) | **`55.3 ms`** (`11.24 GiB/s`, `0` diff L1↔L2) |
| 27L BF16 Vision Tower (`448×448` PNG) | **`21.7 ms`** (`0.020 ms` L1 image cache hit, `cos = 0.999854`) |
| `POST /v1/messages` (`edge0-8b-a1b`, sync / SSE) | **`25.9 ms`** / **`21.5 ms`** |
| `POST /v1/decide` (3 decisions, warm PMI prior + L1 Prefix Cache) | **`36.4 ms`** (`~12 ms`/decision) |
| `POST /v1/decide` Multimodal Vision Jev (`qwen4-35b-a3b-lite`, PNG) | **`265.5 ms`** |
| Idle daemon footprint (`start_idle: true` or post-unload) | **`0.00 GiB` GPU**, `~17 MiB` RSS |

---

## Running Tests

```bash
# Run all 26 tests (checkpoint-dependent tests skip automatically if not configured)
ctest --test-dir build --output-on-failure

# Run with local HMQ checkpoints enabled for full silicon verification
HM_TEST_QWEN4_DIR=/path/to/Qwen4-35B-A3B-HMQ \
HM_TEST_EDGE0_DIR=/path/to/Edge0-8B-A1B-HMQ \
HM_TEST_DORY2_DIR=/path/to/Dory2.0-4B-HMQ \
HM_TEST_NEMOCHONK_DIR=/path/to/NemoChonk-Nano-95B-A7B-HMQ \
ctest --test-dir build --output-on-failure
```

---

## Security

HeavyMetal binds to `localhost` only, disables local file image loading (`allow_local_file_images: false`) and CORS by default, enforces strict model validation, and supports `HM_API_KEY` (`Authorization: Bearer` and `x-api-key`). See **[SECURITY.md](SECURITY.md)** for full details.

## License

Licensed under the **[Apache License, Version 2.0](LICENSE)**.
