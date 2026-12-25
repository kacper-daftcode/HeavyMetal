#pragma once

#include "hm/hmq_format.hpp"
#include "hm/http_server.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace hm {

// Metadata snapshot for one registered model candidate evaluated by the Smart Auto-Router.
struct AutoRouterModelInfo {
    std::string id;
    std::string arch;                   // "qwen4_moe" | "bailing_moe_v3" | "dory2" | ...
    bool is_lite = false;
    bool supports_vision = false;
    uint32_t max_seq_len = 0;           // 0 = unspecified/unbounded
    bool loaded = false;
    uint32_t active_slots = 0;
    uint64_t estimated_memory_bytes = 0;
    ModelArchitecture architecture = ModelArchitecture::Unknown;
};

// Extracted request & host-power signals used for deterministic auto-routing.
struct AutoRouterSignals {
    bool has_images = false;
    bool has_tools = false;
    size_t tool_count = 0;
    size_t total_chars = 0;
    size_t estimated_prompt_tokens = 0;
    std::string reasoning_effort;       // "off" | "low" | "medium" | "high" | "xhigh"
    bool force_empty_think = false;
    bool on_battery = false;
    bool prefer_eco = false;
    bool has_code = false;
    std::optional<int> num_loops;       // Optional explicit Dory2 loop count request [1..4]
    bool wants_medium_effort = false;   // True when reasoning_effort="medium"/"efficient" or medium_effort set
};

// Deterministic routing outcome with human-readable explanation (for logs / headers).
struct RouteDecision {
    std::string model_id;
    std::string reason;
};

// Returns true when `model` requests Smart Auto-Routing (e.g. "auto" or "heavymetal/auto").
bool is_auto_model_name(std::string_view model) noexcept;

// Best-effort cached (5s TTL) macOS battery power detection via IOKit/CoreFoundation.
// Returns false on AC power, desktops, or non-macOS platforms.
bool detect_macos_on_battery() noexcept;

// Inspect an OpenAI ChatCompletionRequest to extract routing signals
// (character/token estimates, multimodal images, tools, reasoning effort, code blocks).
AutoRouterSignals extract_router_signals(
    const ChatCompletionRequest& req,
    bool on_battery = false,
    bool prefer_eco = false
);

// Deterministically select the best registered model for `sig` using transparent rules:
//   1. Vision (has_images) -> vision-capable model (Full, or Lite when prefer_eco)
//   2. Long context (estimated_prompt_tokens > 32768) -> largest max_seq_len (Qwen4 1M)
//   3. Deep reasoning (xhigh, or high with code/tools/complex prompt) -> Full (or Lite if prefer_eco on battery)
//   4. Short/fast/eco/non-thinking/simple prompts -> lightweight fast model (bailing_moe_v3 / edge0), else -lite, else default
//   5. Warm-model affinity -> prefer already-loaded fast model over waking a cold heavy model for medium non-vision, non-xhigh prompts
//   6. Graceful fallback when only 1 model (or a subset of tiers) is registered
RouteDecision select_auto_model(
    const AutoRouterSignals& sig,
    const std::vector<AutoRouterModelInfo>& models
);

} // namespace hm
