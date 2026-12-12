#include "hm/hmq_format.hpp"
#include "hm/json.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace hm {
namespace {

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream ifs(path);
    if (!ifs) throw std::runtime_error("Cannot open file for reading: " + path.string());
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

JsonValue serialize_config(const Qwen4Config& c) {
    JsonValue o = JsonValue::object();
    o.set("num_hidden_layers", c.num_hidden_layers);
    o.set("hidden_size", c.hidden_size);
    o.set("vocab_size", c.vocab_size);
    o.set("hc_count", c.hc_count);
    o.set("hc_lowrank", c.hc_lowrank);
    o.set("num_attention_heads", c.num_attention_heads);
    o.set("num_key_value_heads", c.num_key_value_heads);
    o.set("head_dim", c.head_dim);
    o.set("partial_rotary_factor", static_cast<double>(c.partial_rotary_factor));
    o.set("rope_theta", c.rope_theta);
    o.set("indexer_budget", c.indexer_budget);
    o.set("indexer_compress_ratio", c.indexer_compress_ratio);
    o.set("indexer_head_dim", c.indexer_head_dim);
    o.set("indexer_kv_heads", c.indexer_kv_heads);
    o.set("indexer_n_heads", c.indexer_n_heads);
    o.set("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    o.set("linear_key_head_dim", c.linear_key_head_dim);
    o.set("linear_num_key_heads", c.linear_num_key_heads);
    o.set("linear_num_value_heads", c.linear_num_value_heads);
    o.set("linear_value_head_dim", c.linear_value_head_dim);
    o.set("num_experts", c.num_experts);
    o.set("num_experts_per_tok", c.num_experts_per_tok);
    o.set("moe_intermediate_size", c.moe_intermediate_size);
    o.set("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    o.set("ple_layer_id", c.ple_layer_id);
    o.set("ple_embed_dim", c.ple_embed_dim);
    o.set("ple_conv_kernel_size", c.ple_conv_kernel_size);
    o.set("ngram_size", c.ngram_size);
    o.set("heads_per_ngram", c.heads_per_ngram);
    o.set("split_ngram_parts", c.split_ngram_parts);
    o.set("mtp_num_hidden_layers", c.mtp_num_hidden_layers);
    o.set("vision_depth", c.vision_depth);
    o.set("vision_hidden_size", c.vision_hidden_size);
    o.set("vision_intermediate_size", c.vision_intermediate_size);
    o.set("vision_num_heads", c.vision_num_heads);
    o.set("vision_patch_size", c.vision_patch_size);
    o.set("vision_spatial_merge_size", c.vision_spatial_merge_size);
    o.set("vision_temporal_patch_size", c.vision_temporal_patch_size);
    o.set("rms_norm_eps", static_cast<double>(c.rms_norm_eps));
    o.set("max_position_embeddings", c.max_position_embeddings);
    JsonValue lt = JsonValue::array();
    for (const auto& s : c.layer_types) lt.push_back(s);
    o.set("layer_types", std::move(lt));
    return o;
}

Qwen4Config deserialize_config(const JsonValue& o) {
    Qwen4Config c;
    auto gi = [&](const char* k, int def) {
        if (const auto* v = o.find(k)) return static_cast<int>(v->as_int());
        return def;
    };
    auto gd = [&](const char* k, double def) {
        if (const auto* v = o.find(k)) return v->as_double();
        return def;
    };
    c.num_hidden_layers = gi("num_hidden_layers", c.num_hidden_layers);
    c.hidden_size = gi("hidden_size", c.hidden_size);
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.hc_count = gi("hc_count", c.hc_count);
    c.hc_lowrank = gi("hc_lowrank", c.hc_lowrank);
    c.num_attention_heads = gi("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = gi("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = gi("head_dim", c.head_dim);
    c.partial_rotary_factor = static_cast<float>(gd("partial_rotary_factor", c.partial_rotary_factor));
    c.rope_theta = gd("rope_theta", c.rope_theta);
    c.indexer_budget = gi("indexer_budget", c.indexer_budget);
    c.indexer_compress_ratio = gi("indexer_compress_ratio", c.indexer_compress_ratio);
    c.indexer_head_dim = gi("indexer_head_dim", c.indexer_head_dim);
    c.indexer_kv_heads = gi("indexer_kv_heads", c.indexer_kv_heads);
    c.indexer_n_heads = gi("indexer_n_heads", c.indexer_n_heads);
    c.linear_conv_kernel_dim = gi("linear_conv_kernel_dim", c.linear_conv_kernel_dim);
    c.linear_key_head_dim = gi("linear_key_head_dim", c.linear_key_head_dim);
    c.linear_num_key_heads = gi("linear_num_key_heads", c.linear_num_key_heads);
    c.linear_num_value_heads = gi("linear_num_value_heads", c.linear_num_value_heads);
    c.linear_value_head_dim = gi("linear_value_head_dim", c.linear_value_head_dim);
    c.num_experts = gi("num_experts", c.num_experts);
    c.num_experts_per_tok = gi("num_experts_per_tok", c.num_experts_per_tok);
    c.moe_intermediate_size = gi("moe_intermediate_size", c.moe_intermediate_size);
    c.shared_expert_intermediate_size = gi("shared_expert_intermediate_size", c.shared_expert_intermediate_size);
    c.ple_layer_id = gi("ple_layer_id", c.ple_layer_id);
    c.ple_embed_dim = gi("ple_embed_dim", c.ple_embed_dim);
    c.ple_conv_kernel_size = gi("ple_conv_kernel_size", c.ple_conv_kernel_size);
    c.ngram_size = gi("ngram_size", c.ngram_size);
    c.heads_per_ngram = gi("heads_per_ngram", c.heads_per_ngram);
    c.split_ngram_parts = gi("split_ngram_parts", c.split_ngram_parts);
    c.mtp_num_hidden_layers = gi("mtp_num_hidden_layers", c.mtp_num_hidden_layers);
    c.vision_depth = gi("vision_depth", c.vision_depth);
    c.vision_hidden_size = gi("vision_hidden_size", c.vision_hidden_size);
    c.vision_intermediate_size = gi("vision_intermediate_size", c.vision_intermediate_size);
    c.vision_num_heads = gi("vision_num_heads", c.vision_num_heads);
    c.vision_patch_size = gi("vision_patch_size", c.vision_patch_size);
    c.vision_spatial_merge_size = gi("vision_spatial_merge_size", c.vision_spatial_merge_size);
    c.vision_temporal_patch_size = gi("vision_temporal_patch_size", c.vision_temporal_patch_size);
    c.rms_norm_eps = static_cast<float>(gd("rms_norm_eps", c.rms_norm_eps));
    c.max_position_embeddings = gi("max_position_embeddings", c.max_position_embeddings);
    if (const auto* lt = o.find("layer_types")) {
        c.layer_types.clear();
        for (const auto& item : lt->as_array()) {
            c.layer_types.push_back(item.as_string());
        }
    }
    return c;
}

JsonValue serialize_bailing_config(const BailingConfig& c) {
    JsonValue o = JsonValue::object();
    o.set("num_hidden_layers", c.num_hidden_layers);
    o.set("hidden_size", c.hidden_size);
    o.set("intermediate_size", c.intermediate_size);
    o.set("vocab_size", c.vocab_size);
    o.set("first_k_dense_replace", c.first_k_dense_replace);
    o.set("layer_group_size", c.layer_group_size);
    o.set("num_attention_heads", c.num_attention_heads);
    o.set("num_key_value_heads", c.num_key_value_heads);
    o.set("head_dim", c.head_dim);
    o.set("q_lora_rank", c.q_lora_rank);
    o.set("kv_lora_rank", c.kv_lora_rank);
    o.set("qk_nope_head_dim", c.qk_nope_head_dim);
    o.set("qk_rope_head_dim", c.qk_rope_head_dim);
    o.set("v_head_dim", c.v_head_dim);
    o.set("rope_theta", c.rope_theta);
    o.set("rope_interleave", c.rope_interleave);
    o.set("gated_attention", c.gated_attention);
    o.set("short_conv_kernel_size", c.short_conv_kernel_size);
    o.set("kda_lower_bound", static_cast<double>(c.kda_lower_bound));
    o.set("kda_safe_gate", c.kda_safe_gate);
    o.set("num_experts", c.num_experts);
    o.set("num_experts_per_tok", c.num_experts_per_tok);
    o.set("n_group", c.n_group);
    o.set("topk_group", c.topk_group);
    o.set("moe_intermediate_size", c.moe_intermediate_size);
    o.set("moe_shared_expert_intermediate_size", c.moe_shared_expert_intermediate_size);
    o.set("num_shared_experts", c.num_shared_experts);
    o.set("routed_scaling_factor", static_cast<double>(c.routed_scaling_factor));
    o.set("lora_enabled", c.lora_enabled);
    o.set("lora_rank", c.lora_rank);
    o.set("lora_alpha", static_cast<double>(c.lora_alpha));
    o.set("rms_norm_eps", static_cast<double>(c.rms_norm_eps));
    o.set("max_position_embeddings", c.max_position_embeddings);
    o.set("bos_token_id", c.bos_token_id);
    o.set("pad_token_id", c.pad_token_id);
    o.set("eos_token_id", c.eos_token_id);
    return o;
}

BailingConfig deserialize_bailing_config(const JsonValue& o) {
    BailingConfig c;
    auto gi = [&](const char* k, int def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return static_cast<int>(v->as_int());
        return def;
    };
    auto gd = [&](const char* k, double def) {
        if (const auto* v = o.find(k); v && !v->is_null()) return v->as_double();
        return def;
    };
    auto gb = [&](const char* k, bool def) {
        if (const auto* v = o.find(k); v && v->is_bool()) return v->as_bool();
        return def;
    };
    c.num_hidden_layers = gi("num_hidden_layers", c.num_hidden_layers);
    c.hidden_size = gi("hidden_size", c.hidden_size);
    c.intermediate_size = gi("intermediate_size", c.intermediate_size);
    c.vocab_size = gi("vocab_size", c.vocab_size);
    c.first_k_dense_replace = gi("first_k_dense_replace", c.first_k_dense_replace);
    c.layer_group_size = gi("layer_group_size", c.layer_group_size);
    c.num_attention_heads = gi("num_attention_heads", c.num_attention_heads);
    c.num_key_value_heads = gi("num_key_value_heads", c.num_key_value_heads);
    c.head_dim = gi("head_dim", c.head_dim);
    c.q_lora_rank = gi("q_lora_rank", c.q_lora_rank);
    c.kv_lora_rank = gi("kv_lora_rank", c.kv_lora_rank);
    c.qk_nope_head_dim = gi("qk_nope_head_dim", c.qk_nope_head_dim);
    c.qk_rope_head_dim = gi("qk_rope_head_dim", c.qk_rope_head_dim);
    c.v_head_dim = gi("v_head_dim", c.v_head_dim);
    c.rope_theta = gd("rope_theta", c.rope_theta);
    c.rope_interleave = gb("rope_interleave", c.rope_interleave);
    if (const auto* g = o.find("gated_attention"); g && g->is_string()) {
        c.gated_attention = g->as_string();
    } else if (const auto* g2 = o.find("gated_attention_proj_granularity_type"); g2 && g2->is_string()) {
        c.gated_attention = g2->as_string();
    }
    c.short_conv_kernel_size = gi("short_conv_kernel_size", c.short_conv_kernel_size);
    c.kda_lower_bound = static_cast<float>(gd("kda_lower_bound", c.kda_lower_bound));
    c.kda_safe_gate = gb("kda_safe_gate", c.kda_safe_gate);
    c.num_experts = gi("num_experts", c.num_experts);
    c.num_experts_per_tok = gi("num_experts_per_tok", c.num_experts_per_tok);
    c.n_group = gi("n_group", c.n_group);
    c.topk_group = gi("topk_group", c.topk_group);
    c.moe_intermediate_size = gi("moe_intermediate_size", c.moe_intermediate_size);
    c.moe_shared_expert_intermediate_size = gi("moe_shared_expert_intermediate_size", c.moe_shared_expert_intermediate_size);
    c.num_shared_experts = gi("num_shared_experts", c.num_shared_experts);
    c.routed_scaling_factor = static_cast<float>(gd("routed_scaling_factor", c.routed_scaling_factor));
    c.lora_enabled = gb("lora_enabled", c.lora_enabled);
    c.lora_rank = gi("lora_rank", c.lora_rank);
    c.lora_alpha = static_cast<float>(gd("lora_alpha", c.lora_alpha));
    c.rms_norm_eps = static_cast<float>(gd("rms_norm_eps", c.rms_norm_eps));
    c.max_position_embeddings = gi("max_position_embeddings", c.max_position_embeddings);
    c.bos_token_id = gi("bos_token_id", c.bos_token_id);
    c.pad_token_id = gi("pad_token_id", c.pad_token_id);
    c.eos_token_id = gi("eos_token_id", c.eos_token_id);
    return c;
}

} // namespace

Qwen4Config parse_qwen4_config_file(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    const JsonValue& tc = root.find("text_config") ? root.at("text_config") : root;
    Qwen4Config c = deserialize_config(tc);
    if (const auto* rp = tc.find("rope_parameters")) {
        if (const auto* th = rp->find("rope_theta")) c.rope_theta = th->as_double();
        if (const auto* prf = rp->find("partial_rotary_factor")) {
            c.partial_rotary_factor = static_cast<float>(prf->as_double());
        }
    }
    if (const auto* ple_ids = tc.find("ple_layer_ids"); ple_ids && ple_ids->is_array() && !ple_ids->as_array().empty()) {
        // config.json ple_layer_ids is 1-based (layer_idx + 1); store 0-based index internally
        c.ple_layer_id = static_cast<int>(ple_ids->as_array()[0].as_int()) - 1;
    }
    if (const auto* vc = root.find("vision_config")) {
        if (const auto* v = vc->find("depth")) c.vision_depth = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("hidden_size")) c.vision_hidden_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("intermediate_size")) c.vision_intermediate_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("num_heads")) c.vision_num_heads = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("patch_size")) c.vision_patch_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("spatial_merge_size")) c.vision_spatial_merge_size = static_cast<int>(v->as_int());
        if (const auto* v = vc->find("temporal_patch_size")) c.vision_temporal_patch_size = static_cast<int>(v->as_int());
    }
    return c;
}

BailingConfig parse_bailing_config_file(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    BailingConfig c = deserialize_bailing_config(root);
    if (const auto* rp = root.find("rope_parameters"); rp && rp->is_object()) {
        if (const auto* th = rp->find("rope_theta"); th && !th->is_null()) {
            c.rope_theta = th->as_double();
        }
    }
    return c;
}

std::string detect_source_model_type(const std::filesystem::path& config_json_path) {
    JsonValue root = JsonValue::parse(read_text_file(config_json_path));
    if (const auto* archs = root.find("architectures"); archs && archs->is_array()) {
        for (const auto& a : archs->as_array()) {
            if (a.is_string() && a.as_string().find("BailingMoeV3") != std::string::npos) {
                return "bailing_moe_v3";
            }
        }
    }
    if (const auto* mt = root.find("model_type"); mt && mt->is_string()) {
        if (mt->as_string().find("bailing") != std::string::npos) {
            return "bailing_moe_v3";
        }
    }
    return "qwen4_moe";
}

void HmqManifest::rebuild_index() {
    index.clear();
    index.reserve(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) {
        index.emplace(tensors[i].name, i);
    }
}

const HmqTensorEntry* HmqManifest::find(const std::string& name) const noexcept {
    auto it = index.find(name);
    if (it == index.end()) return nullptr;
    return &tensors[it->second];
}

void HmqManifest::save_to_file(const std::filesystem::path& path) const {
    JsonValue root = JsonValue::object();
    root.set("format", format_version >= kHmqFormatVersionV2 ? "heavymetal-hmq/2" : "heavymetal-hmq/1");
    root.set("format_version", static_cast<int64_t>(format_version));
    root.set("model_type", model_type);
    root.set("quant_mode", std::string(quant_mode_name(quant_mode)));
    root.set("group_size", static_cast<int64_t>(group_size));
    root.set("head_bf16", head_bf16);
    root.set("weights_file_bytes", static_cast<int64_t>(weights_file_bytes));
    if (delta_file_bytes > 0 || format_version >= kHmqFormatVersionV2) {
        root.set("delta_file_bytes", static_cast<int64_t>(delta_file_bytes));
    }
    root.set("ple_file_bytes", static_cast<int64_t>(ple_file_bytes));
    if (embed_file_bytes > 0) {
        root.set("embed_file_bytes", static_cast<int64_t>(embed_file_bytes));
    }
    if (is_bailing()) {
        root.set("config", serialize_bailing_config(bailing_config));
    } else {
        root.set("config", serialize_config(config));
    }

    JsonValue arr = JsonValue::array();
    for (const auto& t : tensors) {
        JsonValue to = JsonValue::object();
        to.set("name", t.name);
        to.set("role", t.role);
        to.set("file", t.file);
        to.set("dtype", std::string(dtype_name(t.dtype)));
        JsonValue sh = JsonValue::array();
        for (int64_t d : t.shape) sh.push_back(d);
        to.set("shape", std::move(sh));
        to.set("data_offset", static_cast<int64_t>(t.data_offset));
        to.set("data_bytes", static_cast<int64_t>(t.data_bytes));
        if (t.sb_bytes > 0) {
            to.set("sb_offset", static_cast<int64_t>(t.sb_offset));
            to.set("sb_bytes", static_cast<int64_t>(t.sb_bytes));
            to.set("group_size", static_cast<int64_t>(t.group_size));
        } else if (t.group_size > 0) {
            to.set("group_size", static_cast<int64_t>(t.group_size));
        }
        if (t.rht_seed != 0u) {
            to.set("rht_seed", static_cast<int64_t>(t.rht_seed));
        }
        if (t.delta_bytes > 0) {
            to.set("delta_file", t.delta_file);
            to.set("delta_offset", static_cast<int64_t>(t.delta_offset));
            to.set("delta_bytes", static_cast<int64_t>(t.delta_bytes));
        }
        if (!t.splits.empty()) {
            JsonValue sp = JsonValue::array();
            for (const auto& s : t.splits) {
                JsonValue so = JsonValue::object();
                so.set("name", s.name);
                so.set("dim0", s.dim0_size);
                sp.push_back(std::move(so));
            }
            to.set("splits", std::move(sp));
        }
        arr.push_back(std::move(to));
    }
    root.set("tensors", std::move(arr));

    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open manifest for writing: " + path.string());
    ofs << root.dump(2) << "\n";
}

HmqManifest HmqManifest::load_from_file(const std::filesystem::path& path) {
    JsonValue root = JsonValue::parse(read_text_file(path));
    HmqManifest m;
    m.format_version = static_cast<uint32_t>(root.at("format_version").as_int());
    if (m.format_version != kHmqFormatVersion && m.format_version != kHmqFormatVersionV2) {
        throw std::runtime_error("Unsupported HMQ format version: " + std::to_string(m.format_version));
    }
    m.model_type = root.at("model_type").as_string();
    const std::string& qm = root.at("quant_mode").as_string();
    if (qm == "6b8b") m.quant_mode = QuantMode::Affine6b8b;
    else if (qm == "8b") m.quant_mode = QuantMode::Affine8bAll;
    else if (qm == "4b") m.quant_mode = QuantMode::Affine4b;
    else if (qm == "3b") m.quant_mode = QuantMode::Rht3b;
    else if (qm == "2b3b") m.quant_mode = QuantMode::Rht2b3b;
    else throw std::runtime_error("Unknown quant_mode in manifest: " + qm);

    m.group_size = static_cast<uint32_t>(root.at("group_size").as_int());
    if (const auto* hb = root.find("head_bf16")) m.head_bf16 = hb->as_bool();
    m.weights_file_bytes = static_cast<uint64_t>(root.at("weights_file_bytes").as_int());
    if (const auto* dfb = root.find("delta_file_bytes")) {
        m.delta_file_bytes = static_cast<uint64_t>(dfb->as_int());
    }
    m.ple_file_bytes = static_cast<uint64_t>(root.at("ple_file_bytes").as_int());
    if (const auto* efb = root.find("embed_file_bytes")) {
        m.embed_file_bytes = static_cast<uint64_t>(efb->as_int());
    }
    if (m.is_bailing()) {
        m.bailing_config = deserialize_bailing_config(root.at("config"));
    } else {
        m.config = deserialize_config(root.at("config"));
    }

    for (const auto& to : root.at("tensors").as_array()) {
        HmqTensorEntry e;
        e.name = to.at("name").as_string();
        e.role = to.at("role").as_string();
        e.file = to.at("file").as_string();
        if (!parse_dtype(to.at("dtype").as_string(), e.dtype)) {
            throw std::runtime_error("Unknown dtype in manifest: " + to.at("dtype").as_string());
        }
        for (const auto& d : to.at("shape").as_array()) {
            e.shape.push_back(d.as_int());
        }
        e.data_offset = static_cast<uint64_t>(to.at("data_offset").as_int());
        e.data_bytes = static_cast<uint64_t>(to.at("data_bytes").as_int());
        if (const auto* sbo = to.find("sb_offset")) e.sb_offset = static_cast<uint64_t>(sbo->as_int());
        if (const auto* sbb = to.find("sb_bytes")) e.sb_bytes = static_cast<uint64_t>(sbb->as_int());
        if (const auto* gs = to.find("group_size")) e.group_size = static_cast<uint32_t>(gs->as_int());
        if (const auto* rs = to.find("rht_seed")) e.rht_seed = static_cast<uint32_t>(rs->as_int());
        if (const auto* df = to.find("delta_file")) e.delta_file = df->as_string();
        if (const auto* dof = to.find("delta_offset")) e.delta_offset = static_cast<uint64_t>(dof->as_int());
        if (const auto* db = to.find("delta_bytes")) e.delta_bytes = static_cast<uint64_t>(db->as_int());
        if (const auto* sp = to.find("splits")) {
            for (const auto& so : sp->as_array()) {
                e.splits.push_back({so.at("name").as_string(), so.at("dim0").as_int()});
            }
        }
        m.tensors.push_back(std::move(e));
    }
    m.rebuild_index();
    // Qwen requires matching affine formats for both expert projections.
    // RHT projections have independent 2/3-bit selectors, including mixed 2b3b.
    if (!m.is_bailing()) {
        for (const auto& t : m.tensors) {
            if (!t.is_routed_expert()) continue;
            if (t.dtype != DType::AFFINE6_G64 && t.dtype != DType::AFFINE8_G64 &&
                !(t.dtype == DType::AFFINE6_PROG_G64 && m.format_version == kHmqFormatVersionV2) &&
                !t.is_rht_lloydmax()) {
                throw std::runtime_error("Unsupported Qwen4 routed format " + std::string(dtype_name(t.dtype)) +
                                         " for " + t.name + ". Repack the original HMQ v1 checkpoint.");
            }
            if (t.sb_bytes == 0 || t.group_size != kGroupSize) {
                throw std::runtime_error("Missing or incompatible expert scale data for " + t.name);
            }
            constexpr std::string_view gate = "gate_up_proj";
            if (!t.name.ends_with(gate)) continue;
            const auto* down = m.find(t.name.substr(0, t.name.size() - gate.size()) + "down_proj");
            if (down && t.dtype != down->dtype && !(t.is_rht_lloydmax() && down->is_rht_lloydmax())) {
                throw std::runtime_error("Incompatible Qwen4 routed formats for " + t.name + " and " + down->name);
            }
        }
    }
    return m;
}

} // namespace hm
