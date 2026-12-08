# Changelog

All notable changes to HeavyMetal are documented in this file.

## [0.2.0] — 2026-12-08

### Added
- **Unified `hm` CLI & macOS `launchd` System Service:**
  - `hm init`, `hm service install|uninstall|start|stop|restart|status|logs`, `hm doctor`, `hm list`, `hm wake`, `hm unload`, `hm run`, `hm serve`, `hm convert`, `hm inspect`.
  - Standalone binaries with embedded `heavymetal.metallib` inside Mach-O `__TEXT,__const`.
  - Multi-model serving on a single port (`ModelManagerBackend`) with per-model lazy loading, `0 GB` idle GPU RAM, LRU memory-budget eviction, and macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` reaction.
  - Structured rotating file/JSON logging, dual-stack `localhost` (`127.0.0.1` + `::1`), Bearer / `x-api-key` auth, configurable CORS, and strict model validation.
- **Engine 6 — Edge0-8B-A1B (`BailingMoeV3`) Support:**
  - Native Metal 4.1 kernels (`engine6_bailing*.metal`) with paged Q8_0 MLA KV cache, 18-layer KDA recurrent state, LoRA adapters, N-gram speculative drafting, and native C++20 ByteLevel BPE tokenizer (`BailingTokenizer`).
- **HMQ v2 Progressive Format:**
  - Split `weights_base.hmq` (4-bit MSB) + `weights_delta.hmq` (low-bit refinement) enabling dual Full + Lite profiles (`qwen4-35b-a3b` & `qwen4-35b-a3b-lite`) with zero weight duplication.
- **Anthropic Messages API (`POST /v1/messages`):**
  - Full Claude Code compatibility with streaming SSE (`message_start` → `message_stop`), `thinking` blocks, `tool_use` / `tool_result`, `x-api-key` auth, and `cache_control: {"type": "ephemeral"}` mapped to `PrefixCache::pin_prefix()`.
- **Structured Outputs & `tool_choice` Enforcement:**
  - Zero-dependency incremental JSON & JSON Schema PDA/DFA logit masking for `response_format` (`json_object`, `json_schema`) and real `tool_choice` (`auto`, `none`, `required`, forced function).
- **Jev Decision Engine (`POST /v1/decide`):**
  - Single-pass zero-AR logit extraction supporting `noul` (boolean), `choice` (2–16 options), and `rating` (discrete + continuous expected value) with zero weight duplication.
  - Built-in calibration (`none`, `prior` with bounded LRU PMI prior cache, 2-way `permute`), selective S1 → S2 confidence escalation (`escalate_below`), and Multimodal Vision Jev (`images` automatically routed to `qwen4-35b-a3b-lite`).
- **Smart Auto-Router (`"model": "auto"`):**
  - Automatic per-request routing across registered models with `X-HeavyMetal-Routed-Model` and `X-HeavyMetal-Route-Reason` headers, aware of vision inputs, context length, reasoning effort, loaded state, and battery/Eco policy.
- **Laptop-Native Power, Battery, Thermal & Sleep/Wake Lifecycle (`PowerMonitor`):**
  - Reference-counted `IOPMAssertion` (`PreventUserIdleSystemSleep`) while inference is active, automatic L2 cache flush + idle unload on `will_sleep`, and dynamic AC ↔ Battery idle timeout adjustment.
  - Power and thermal telemetry exposed in `GET /health`, `GET /metrics`, Prometheus metrics, `hm top`, `hm doctor`, and `HeavyMetalBar.app`.
- **Native macOS Menu Bar App & Cache/Model Management:**
  - Lightweight SwiftUI/AppKit menu bar app (`HeavyMetalBar.app`, launched via `hm bar`) showing live GPU RAM, tok/s, Prefix Cache hit %, power/thermal state, per-model Wake/Unload, and 1-click Unload All.
  - `hm cache stats|clear|prune`, `hm top`, `hm pull` (with BLAKE3 verification and `--lite-only`), and `hm rm`.

### Fixed
- Scheduler callback ordering for single-pass Jev decision extraction (`on_decision_logits` dispatched strictly before terminal `on_delta`).
- Portable CTest suite (`18/18` pass both with and without local model checkpoints via `HM_TEST_QWEN4_DIR` / `HM_TEST_EDGE0_DIR`).

## [0.1.0] — 2026-12-06

### Added
- Initial Metal 4.1 (`-std=metal4.1`) inference engine for `Qwen4-35B-A3B` on Apple M5 Max:
  - HMQ v1 container (`Affine 6b/8b g=64`) and zero-copy loader (`hm-convert`, `hm-inspect`).
  - Native C++20 `tiktoken` tokenizer.
  - Metal 4.1 Engines 1–5: deduplicated MoE, Shared-X NAX dense, 4-stream HC + 30L GDN, 4-bit L=12 Trellis-KV + 1M QSA + CPU-mmap BF16 PLE, and 27L BF16 Vision Tower with 3D MRoPE.
  - Native MTP3 (`K=3`) speculative decoding, continuous batching (`C=1..8`), 2-tier L1/L2 NVMe Prefix Cache, and OpenAI-compatible HTTP/SSE server (`hm-serve`, `hm-generate`).
