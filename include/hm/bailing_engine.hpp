#pragma once

#include "hm/bailing_kernels.hpp"
#include "hm/bailing_tokenizer.hpp"
#include "hm/engine.hpp"
#include "hm/loader.hpp"
#include "hm/metal_context.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/sampler.hpp"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace hm {

// Native Apple M5 Max Metal 4.1 inference engine for Edge0-8B-A1B (BailingMoeV3ForCausalLM).
// Features:
//   - Zero-copy mmap HMQ v1 (native MLX AFFINE4_G64 + Recover-LoRA r=16) -> ~1 ms cold load
//   - 18L Kimi Delta Attention (KDA): register-resident float4 fused decode & 2-stage BF16 NAX WY-KDA prefill
//   - 6L Absorbed Multi-Latent Attention (MLA): paged 576-BF16/tok lossless compressed latent KV (short + Split-K)
//   - 23L 128-expert K=8 native 4-bit MoE (Direct-9 M=1 decode, 64 TFLOPS BF16 NAX prefill) + 1 shared expert
//   - Autonomous multi-step single-CB GPU greedy decode + 2-tier L1 RAM / L2 NVMe PrefixCache
class BailingEngine {
public:
    BailingEngine();
    ~BailingEngine();

    BailingEngine(const BailingEngine&) = delete;
    BailingEngine& operator=(const BailingEngine&) = delete;

    void init(const EngineOptions& opts);
    void warmup();
    void reset_state();

    uint32_t seq_len() const noexcept;

    // Each logical MLA page maps to a distinct physical page in the pool.
    // Short tables limit forward calls to 64 tokens per mapped page.
    void set_page_table(const std::vector<int32_t>& pages);
    const std::vector<int32_t>& page_table() const noexcept;

    // Capture / restore complete 18-layer KDA recurrent state (conv_state + FP32 S)
    std::vector<uint8_t> capture_kda_state() const;
    void restore_kda_state(std::span<const uint8_t> blob);

    // Run forward pass on `token_ids` (length M >= 1), advancing sequence state from `seq_len()`.
    //   out_logits_last : optional [vocab_size] FP32 logits for LAST token.
    //   out_logits_all  : optional [M * vocab_size] FP32 logits for ALL M tokens.
    //   out_argmax_last : optional GPU-computed argmax token ID for LAST token (fast greedy path).
    void forward(
        const int32_t* token_ids,
        uint32_t M,
        float* out_logits_last = nullptr,
        float* out_logits_all = nullptr,
        int32_t* out_argmax_last = nullptr
    );

    // Execute K autoregressive greedy decode steps inside a SINGLE Metal command buffer,
    // feeding `first_token` at `seq_len()`, then feeding each GPU argmax output directly into
    // the next step without CPU/driver roundtrips. Writes K generated tokens to `out_tokens`
    // and advances `seq_len()` by K. 100% bit-exact with K calls to forward(&tok, 1, ..., &tok).
    void forward_greedy_steps(
        int32_t first_token,
        uint32_t K,
        int32_t* out_tokens
    );

    // Lossless speculative verification of 1 committed token + K (1..4) draft tokens in ONE Metal CB.
    // Exact greedy rejection sampling: writes 1..K+1 emitted tokens to `out_accepted_tokens`
    // (draft_0..draft_{n-1} plus bonus/corrected token), rolls back KDA state via GPU blit only if
    // any draft token is rejected (ZERO copy when all K match!), and advances `seq_len()` by
    // the exact number of emitted tokens. 100% bit-exact with 1-step greedy decode.
    uint32_t forward_verify_speculative(
        int32_t committed_token,
        std::span<const int32_t> draft_tokens,
        int32_t* out_accepted_tokens
    );

    // High-level generation with optional streaming callback and automatic 2-tier PrefixCache reuse
    GenerateStats generate(
        const std::vector<int32_t>& prompt_ids,
        const SamplingParams& params,
        std::vector<int32_t>& out_generated_ids,
        const std::function<void(int32_t, std::string_view)>& on_token = nullptr
    );

    const BailingTokenizer& tokenizer() const noexcept;
    const HmqManifest& manifest() const noexcept;
    const MetalContext& metal_context() const noexcept;
    const HmqModelLoader& loader() const noexcept;
    PrefixCache* prefix_cache() noexcept;
    const PrefixCache* prefix_cache() const noexcept;
    void flush_cache();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hm
