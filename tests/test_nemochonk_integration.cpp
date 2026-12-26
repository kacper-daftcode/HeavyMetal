#include "hm/anthropic_api.hpp"
#include "hm/auto_router.hpp"
#include "hm/blake3.hpp"
#include "hm/chat_template.hpp"
#include "hm/config.hpp"
#include "hm/hmq_format.hpp"
#include "hm/http_server.hpp"
#include "hm/json.hpp"
#include "hm/model_pull.hpp"
#include "hm/mtp3.hpp"
#include "hm/prefix_cache.hpp"
#include "hm/sampler.hpp"
#include "hm/scheduler.hpp"
#include "hm/structured_output.hpp"

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

struct TempDir {
    std::filesystem::path path;
    explicit TempDir(const std::string& tag) {
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() /
               ("hm_test_nc_" + tag + "_" + std::to_string(now));
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

void write_bytes(const std::filesystem::path& p, std::string_view content) {
    std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
    if (!ofs) throw std::runtime_error("Cannot create test file: " + p.string());
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

void write_synthetic_nemochonk_dir(const std::filesystem::path& dir,
                                   const std::string& content_b3 = std::string(64, 'a'),
                                   const std::string& vision_b3 = std::string(64, 'b')) {
    std::filesystem::create_directories(dir);
    write_bytes(dir / "weights.hmq", std::string(4096, 'W'));
    write_bytes(dir / "vision.hmq", std::string(1024, 'V'));
    write_bytes(dir / "embed.bin", std::string(512, 'E'));
    write_bytes(dir / "tekken.json", "{\"config\":{\"default_vocab_size\":262144}}");
    write_bytes(dir / "params.json", "{\"dim\":3072,\"n_layers\":72}");

    hm::HmqManifest m;
    m.format_version = hm::kHmqFormatVersion;
    m.converter_abi_version = 2u;
    m.model_type = "nemochonk";
    m.quant_mode = hm::QuantMode::Dory5b6b;
    m.group_size = hm::kGroupSize;
    m.head_bf16 = false;
    m.weights_file_bytes = 4096;
    m.ple_file_bytes = 0;
    m.embed_file_bytes = 512;
    m.vision_file_bytes = 1024;
    m.content_blake3 = content_b3;
    m.vision_blake3 = vision_b3;
    m.rht_sign_algo = "hm_rht_sign_v1";
    m.lm5_codebook_id = "lm5_v1";
    m.calibration_digest = std::string(64, 'c');
    m.nemochonk_config.converter_abi_version = 2;
    m.nemochonk_config.content_blake3 = content_b3;
    m.nemochonk_config.rht_sign_algo = m.rht_sign_algo;
    m.nemochonk_config.lm5_codebook_id = m.lm5_codebook_id;
    m.nemochonk_config.calibration_digest = m.calibration_digest;
    m.nemochonk_config.rebuild_blocks_from_pattern();
    m.sync_nemochonk_compat_config();
    m.save_to_file(dir / "manifest.json");
}

struct HttpResp {
    int status = 0;
    std::string headers;
    std::string body;
};

HttpResp http_post_json(uint16_t port, const std::string& path, const std::string& json_body) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket failed");

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("connect failed");
    }

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << json_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json_body;
    const std::string s = req.str();
    size_t sent = 0;
    while (sent < s.size()) {
        ssize_t n = ::send(fd, s.data() + sent, s.size() - sent, 0);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }

    std::string raw;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);

    HttpResp resp;
    const size_t sep = raw.find("\r\n\r\n");
    if (sep != std::string::npos) {
        resp.headers = raw.substr(0, sep);
        resp.body = raw.substr(sep + 4);
        const size_t sp1 = resp.headers.find(' ');
        if (sp1 != std::string::npos) {
            resp.status = std::atoi(resp.headers.c_str() + sp1 + 1);
        }
    }
    return resp;
}

// Decode chunked transfer encoding if present
std::string decode_chunked_if_needed(const HttpResp& r) {
    if (r.headers.find("Transfer-Encoding: chunked") == std::string::npos) {
        return r.body;
    }
    std::string out;
    size_t pos = 0;
    while (pos < r.body.size()) {
        size_t crlf = r.body.find("\r\n", pos);
        if (crlf == std::string::npos) break;
        size_t len = std::strtoull(r.body.substr(pos, crlf - pos).c_str(), nullptr, 16);
        pos = crlf + 2;
        if (len == 0) break;
        if (pos + len > r.body.size()) break;
        out.append(r.body, pos, len);
        pos += len + 2;
    }
    return out;
}

class MockMistral5Backend final : public hm::InferenceBackend {
public:
    std::string last_effective_effort;
    float last_min_p = -1.0f;
    bool last_pin_prefix = false;
    bool last_has_response_format = false;
    bool last_has_image = false;
    std::string raw_output_to_emit = "[THINK]Let me check.[/THINK]42";

    std::string model_id() override { return "nemochonk-nano"; }
    bool uses_mistral5_format() const noexcept override { return true; }

    hm::MetricsSnapshot get_metrics() override { return hm::MetricsSnapshot{}; }

    void run_chat_completion(
        const hm::ChatCompletionRequest& req,
        const hm::StreamCallback& on_chunk,
        std::atomic<bool>& /*client_disconnected*/
    ) override {
        last_effective_effort = req.effective_reasoning_effort;
        last_min_p = req.sampling.min_p;
        last_pin_prefix = req.pin_prefix;
        const auto ctr = req.to_chat_template_request();
        last_has_response_format = ctr.response_format.has_value();

        last_has_image = false;
        for (const auto& m : req.messages) {
            const auto* c = m.find("content");
            if (c && c->is_array()) {
                for (const auto& part : c->as_array()) {
                    const auto* ty = part.find("type");
                    if (ty && ty->is_string() && ty->as_string() == "image_url") {
                        last_has_image = true;
                    }
                }
            }
        }

        // Emit raw_text in 5-byte chunks so HttpServer's Mistral5StreamParser exercises boundary splitting!
        for (size_t i = 0; i < raw_output_to_emit.size(); i += 5) {
            hm::StreamChunk ch;
            ch.raw_text = raw_output_to_emit.substr(i, std::min<size_t>(5, raw_output_to_emit.size() - i));
            on_chunk(ch);
        }
        hm::StreamChunk fin;
        fin.is_final = true;
        fin.finish_reason = "stop";
        fin.usage.prompt_tokens = 16;
        fin.usage.completion_tokens = 8;
        fin.usage.cached_tokens = req.pin_prefix ? 12 : 0;
        on_chunk(fin);
    }
};

// ============================================================================
// 1. Config, hm init Defaults, Memory Estimate & Cache Fingerprint
// ============================================================================
void test_config_and_init() {
    TempDir td("cfg");
    const auto nc_dir = td.path / "NemoChonk-Nano-95B-A7B-HeavyMetal-5b6b";
    write_synthetic_nemochonk_dir(nc_dir);

    const auto dm = hm::inspect_hmq_dir(nc_dir);
    check(dm.valid, "inspect_hmq_dir recognizes synthetic NemoChonk dir");
    check(dm.model_type == "nemochonk", "inspect_hmq_dir model_type == nemochonk");
    check(dm.id == "nemochonk-nano", "default_model_id_for nemochonk == nemochonk-nano");

    const uint64_t ram_128g = 128ULL * 1024 * 1024 * 1024;
    const hm::AppConfig rec = hm::generate_recommended_config({td.path}, ram_128g);
    check(rec.models.size() == 1, "generate_recommended_config discovers 1 NemoChonk model");
    if (rec.models.size() == 1) {
        const auto& m = rec.models[0];
        check(m.id == "nemochonk-nano", "hm init id == nemochonk-nano");
        check(m.is_default, "hm init marks sole NemoChonk model as default");
        check(!m.enable_lite, "hm init disables lite for NemoChonk");
        check(m.mtp3_enabled, "hm init enables mtp for NemoChonk");
        check(m.mtp_k.has_value() && *m.mtp_k == 2u, "hm init mtp_k == 2");
        check(m.kv_quant == "q8_0" && m.has_kv_quant, "hm init kv_quant == q8_0");
        check(m.max_slots == 4u, "hm init max_slots == 4");
        check(m.max_seq_len == 262144u, "hm init max_seq == 262144");
        check(m.kv_pool_pages == 4096u, "hm init kv_pages == 4096");
        check(m.gdn_anchors == 8u, "hm init gdn_anchors == 8");
        check(m.max_l2_bytes == 32ULL * 1024 * 1024 * 1024, "hm init max_l2_gb == 32");
    }

    // Round-trip save/load config with mtp_k and kv_quant=trellis4b
    if (rec.models.empty()) return;
    const auto cfg_path = td.path / "config.json";
    hm::AppConfig mod = rec;
    mod.models[0].kv_quant = "trellis4b";
    mod.models[0].mtp_k = 3u;
    hm::save_app_config(mod, cfg_path);
    const hm::AppConfig loaded = hm::load_app_config(cfg_path);
    check(loaded.models.size() == 1, "loaded config has 1 model");
    check(loaded.models[0].kv_quant == "trellis4b", "kv_quant trellis4b round-trips cleanly");
    check(loaded.models[0].has_kv_quant, "has_kv_quant set after load");
    check(loaded.models[0].mtp_k.has_value() && *loaded.models[0].mtp_k == 3u, "mtp_k=3 round-trips cleanly");

    // [P1-5] Explicit kv_quant="bf16" MUST round-trip faithfully through save_app_config -> load_app_config!
    {
        const auto bf16_cfg_path = td.path / "config_bf16.json";
        hm::AppConfig mod_bf16 = rec;
        mod_bf16.models[0].kv_quant = "bf16";
        mod_bf16.models[0].has_kv_quant = true;
        hm::save_app_config(mod_bf16, bf16_cfg_path);

        std::ifstream ifs(bf16_cfg_path);
        std::ostringstream oss;
        oss << ifs.rdbuf();
        const std::string saved_text = oss.str();
        check(saved_text.find("\"kv_quant\"") != std::string::npos &&
              saved_text.find("\"bf16\"") != std::string::npos,
              "[P1-5] save_app_config serializes explicit kv_quant=\"bf16\"");

        const hm::AppConfig loaded_bf16 = hm::load_app_config(bf16_cfg_path);
        check(loaded_bf16.models.size() == 1 &&
              loaded_bf16.models[0].kv_quant == "bf16" &&
              loaded_bf16.models[0].has_kv_quant,
              "[P1-5] explicit kv_quant=\"bf16\" round-trips cleanly with has_kv_quant=true");
    }

    // Reject invalid mtp_k = 4 and invalid kv_quant = fp4
    {
        const auto bad_mtp = td.path / "bad_mtp.json";
        write_bytes(bad_mtp, "{\"models\":{\"nemochonk-nano\":{\"path\":\"" + nc_dir.string() + "\",\"mtp_k\":4}}}");
        bool threw = false;
        try { (void)hm::load_app_config(bad_mtp); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "config rejects mtp_k=4");
    }
    {
        const auto bad_kv = td.path / "bad_kv.json";
        write_bytes(bad_kv, "{\"models\":{\"nemochonk-nano\":{\"path\":\"" + nc_dir.string() + "\",\"kv_quant\":\"fp4\"}}}");
        bool threw = false;
        try { (void)hm::load_app_config(bad_kv); } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "config rejects kv_quant=fp4");
    }

    // Memory estimate ordering across kv_quant modes
    hm::ModelEntryConfig e_bf16 = rec.models[0];
    e_bf16.kv_quant = "bf16"; e_bf16.has_kv_quant = true;
    hm::ModelEntryConfig e_q8 = rec.models[0];
    e_q8.kv_quant = "q8_0"; e_q8.has_kv_quant = true;
    hm::ModelEntryConfig e_tkv = rec.models[0];
    e_tkv.kv_quant = "trellis4b"; e_tkv.has_kv_quant = true;

    const auto sc = hm::resolve_model_engine_config(rec, e_q8, ram_128g);
    const uint64_t mem_bf16 = hm::estimate_model_memory_bytes(sc, e_bf16);
    const uint64_t mem_q8   = hm::estimate_model_memory_bytes(sc, e_q8);
    const uint64_t mem_tkv  = hm::estimate_model_memory_bytes(sc, e_tkv);
    check(mem_bf16 > mem_q8 && mem_q8 > mem_tkv && mem_tkv > 0,
          "estimate_model_memory_bytes strictly orders bf16 > q8_0 > trellis4b > 0");

    // Cache fingerprint sensitivity
    const auto mf = hm::HmqManifest::load_from_file(nc_dir / "manifest.json");
    const std::string fp_q8 = hm::compute_model_cache_fingerprint(mf, false, "", "q8_0", 1, nc_dir, false);
    const std::string fp_bf = hm::compute_model_cache_fingerprint(mf, false, "", "bf16", 1, nc_dir, false);
    const std::string fp_t4 = hm::compute_model_cache_fingerprint(mf, false, "", "trellis4b", 1, nc_dir, false);
    check(fp_q8 != fp_bf && fp_q8 != fp_t4 && fp_bf != fp_t4,
          "NemoChonk cache fingerprint differentiates bf16 / q8_0 / trellis4b");
    write_bytes(nc_dir / "tekken.json", "{\"config\":{\"default_vocab_size\":262144,\"v\":2}}");
    const std::string fp_tok2 = hm::compute_model_cache_fingerprint(mf, false, "", "q8_0", 1, nc_dir, false);
    check(fp_q8 != fp_tok2, "NemoChonk cache fingerprint hashes tekken.json");
}

// ============================================================================
// 2. Pull Aliases, BLAKE3 Verification & Auto-Registration
// ============================================================================
void test_pull_aliases_and_checksums() {
    for (const char* alias_name : {"nemochonk", "nemochonk-nano", "nemochonk-5b6b"}) {
        const auto a = hm::resolve_builtin_alias(alias_name);
        check(a.has_value(), "resolve_builtin_alias resolves nemochonk alias");
        if (a.has_value()) {
            check(a->hf_repo == "thepiratelab/NemoChonk-Nano-95B-A7B-HMQ",
                  "nemochonk alias points to thepiratelab/NemoChonk-Nano-95B-A7B-HMQ");
            check(a->default_model_id == "nemochonk-nano",
                  "nemochonk alias default_model_id == nemochonk-nano");
            check(!a->default_lite_only, "nemochonk alias is not lite_only");
        }
    }

    TempDir td("pull");
    const auto src_dir = td.path / "src_nc";
    const auto models_dir = td.path / "models";
    const auto cfg_path = td.path / "config.json";
    write_synthetic_nemochonk_dir(src_dir);

    hm::add_checksums_to_manifest(src_dir);
    const auto ok_rep = hm::verify_hmq_checksums(src_dir);
    check(ok_rep.ok && ok_rep.verified_files == 5u,
          "add_checksums_to_manifest & verify_hmq_checksums verify weights.hmq, vision.hmq, embed.bin, tekken.json, params.json");

    // Local pull into models_dir + config.json auto-registration
    hm::PullOptions opts;
    opts.source = src_dir.string();
    opts.models_dir = models_dir;
    opts.config_path = cfg_path;
    opts.register_in_config = true;
    opts.verify_checksums = true;
    const auto pres = hm::pull_model(opts);
    check(pres.ok, "pull_model succeeds for local verified NemoChonk checkpoint");
    check(pres.model_id == "nemochonk-nano", "pull_model derives model_id == nemochonk-nano");

    const auto loaded_cfg = hm::load_app_config(cfg_path);
    check(loaded_cfg.models.size() == 1 && loaded_cfg.models[0].id == "nemochonk-nano",
          "pull_model auto-registers nemochonk-nano in config.json");
    if (!loaded_cfg.models.empty()) {
        check(loaded_cfg.models[0].kv_quant == "q8_0", "pull upsert sets kv_quant=q8_0");
        check(loaded_cfg.models[0].mtp_k.has_value() && *loaded_cfg.models[0].mtp_k == 2u,
              "pull upsert sets mtp_k=2");
        check(loaded_cfg.models[0].max_seq_len == 262144u, "pull upsert sets max_seq=262144");
    }

    // Tamper vision.hmq -> verification MUST fail!
    write_bytes(src_dir / "vision.hmq", std::string(1024, 'X'));
    const auto bad_rep = hm::verify_hmq_checksums(src_dir);
    check(!bad_rep.ok, "verify_hmq_checksums detects tampered vision.hmq");

    // [P1-3] Raw local & HF NemoChonk safetensors checkpoints (params.json only, no config.json):
    //   - detect_source_model_type_from_dir() recognizes params.json as "nemochonk"
    //   - pull_from_local_dir() accepts params.json + *.safetensors and defaults to mode=5b6b + cpu_embed=true
    //   - pull_from_hf_repo() accepts params.json + downloads consolidated.safetensors.index.json + defaults to 5b6b
    {
        const std::string minimal_nc_params =
            R"({"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,"vocab_size":262144,)"
            R"("hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",)"
            R"("gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},)"
            R"("dsa":{"topk":2048,"n_heads":4,"head_dim":128},)"
            R"("moe":{"num_experts":512,"num_experts_per_tok":10,"expert_hidden_dim":4096,"expert_latent_dim":768}})";

        auto make_empty_safetensors = []() {
            const std::string hdr = "{}";
            const uint64_t hlen = hdr.size();
            std::string blob(8 + hdr.size(), '\0');
            std::memcpy(blob.data(), &hlen, 8);
            std::memcpy(blob.data() + 8, hdr.data(), hdr.size());
            return blob;
        };
        const std::string empty_st = make_empty_safetensors();

        const auto raw_local = td.path / "raw_nc_local";
        std::filesystem::create_directories(raw_local);
        write_bytes(raw_local / "params.json", minimal_nc_params);
        write_bytes(raw_local / "consolidated.safetensors", empty_st);

        check(hm::detect_source_model_type_from_dir(raw_local) == "nemochonk",
              "[P1-3] detect_source_model_type_from_dir identifies params.json-only NemoChonk dir");

        hm::PullOptions local_raw_opts;
        local_raw_opts.source = raw_local.string();
        local_raw_opts.models_dir = td.path / "models_raw";
        local_raw_opts.config_path = td.path / "cfg_raw.json";
        local_raw_opts.register_in_config = false;
        const auto local_raw_res = hm::pull_model(local_raw_opts);
        check(!local_raw_res.ok, "[P1-3] incomplete synthetic safetensors fails during tensor plan");
        check(local_raw_res.message.find("neither an HMQ checkpoint") == std::string::npos,
              "[P1-3] pull_from_local_dir accepts params.json without config.json");
        check(local_raw_res.message.find("Unsupported QuantMode") == std::string::npos,
              "[P1-3] pull_from_local_dir defaults NemoChonk conversion to QuantMode::Dory5b6b");
        check(local_raw_res.message.find("Missing required NemoChonk source tensor") != std::string::npos,
              "[P1-3] pull_from_local_dir reaches NemoChonk conversion plan cleanly");

        // Loopback mock HF server verifying pull_from_hf_repo accepts params.json & downloads
        // consolidated.safetensors.index.json!
        const std::string idx_json =
            R"({"weight_map":{"dummy":"consolidated-00001-of-00001.safetensors"}})";
        const std::string tree_json =
            std::string("[") +
            R"({"type":"file","path":"params.json","size":)" + std::to_string(minimal_nc_params.size()) + "}," +
            R"({"type":"file","path":"consolidated.safetensors.index.json","size":)" + std::to_string(idx_json.size()) + "}," +
            R"({"type":"file","path":"consolidated-00001-of-00001.safetensors","size":)" + std::to_string(empty_st.size()) + "}" +
            "]";

        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        check(lfd >= 0, "[P1-3] mock HF socket created");
        if (lfd >= 0) {
            int one = 1;
            ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
            sockaddr_in addr{};
            addr.sin_family = AF_INET;
            addr.sin_port = 0;
            ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
            const bool bound = (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                                ::listen(lfd, 8) == 0);
            socklen_t alen = sizeof(addr);
            ::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen);
            const uint16_t hf_port = ntohs(addr.sin_port);
            check(bound && hf_port > 0, "[P1-3] mock HF server bound");

            std::atomic<bool> stop_hf{false};
            std::mutex req_mu;
            std::set<std::string> requested_paths;
            std::thread hf_thread([&]() {
                while (!stop_hf.load(std::memory_order_acquire)) {
                    int cfd = ::accept(lfd, nullptr, nullptr);
                    if (cfd < 0) break;
                    char rbuf[4096];
                    const ssize_t n = ::recv(cfd, rbuf, sizeof(rbuf) - 1, 0);
                    if (n > 0) {
                        rbuf[n] = '\0';
                        std::string req_line(rbuf, static_cast<size_t>(n));
                        const size_t sp1 = req_line.find(' ');
                        const size_t sp2 = (sp1 != std::string::npos) ? req_line.find(' ', sp1 + 1) : std::string::npos;
                        const std::string path = (sp1 != std::string::npos && sp2 != std::string::npos)
                                                     ? req_line.substr(sp1 + 1, sp2 - sp1 - 1)
                                                     : std::string{};
                        {
                            std::lock_guard<std::mutex> lk(req_mu);
                            requested_paths.insert(path);
                        }
                        std::string body;
                        int code = 200;
                        if (path == "/api/models/org/nc-raw/tree/main") body = tree_json;
                        else if (path == "/org/nc-raw/resolve/main/params.json") body = minimal_nc_params;
                        else if (path == "/org/nc-raw/resolve/main/consolidated.safetensors.index.json") body = idx_json;
                        else if (path == "/org/nc-raw/resolve/main/consolidated-00001-of-00001.safetensors") body = empty_st;
                        else code = 404;

                        std::ostringstream resp;
                        resp << "HTTP/1.1 " << code << (code == 200 ? " OK\r\n" : " Not Found\r\n")
                             << "Content-Length: " << body.size() << "\r\n"
                             << "Connection: close\r\n\r\n"
                             << body;
                        const std::string rs = resp.str();
                        size_t sent = 0;
                        while (sent < rs.size()) {
                            ssize_t wn = ::send(cfd, rs.data() + sent, rs.size() - sent, 0);
                            if (wn <= 0) break;
                            sent += static_cast<size_t>(wn);
                        }
                    }
                    ::close(cfd);
                }
            });

            const char* prev_ep = std::getenv("HM_HF_ENDPOINT");
            const std::string prev_ep_str = prev_ep ? prev_ep : "";
            const bool had_prev_ep = (prev_ep != nullptr);
            ::setenv("HM_HF_ENDPOINT", ("http://127.0.0.1:" + std::to_string(hf_port)).c_str(), 1);

            hm::PullOptions hf_opts;
            hf_opts.source = "org/nc-raw";
            hf_opts.models_dir = td.path / "models_hf_raw";
            hf_opts.config_path = td.path / "cfg_hf_raw.json";
            hf_opts.register_in_config = false;
            const auto hf_res = hm::pull_model(hf_opts);

            if (had_prev_ep) ::setenv("HM_HF_ENDPOINT", prev_ep_str.c_str(), 1);
            else ::unsetenv("HM_HF_ENDPOINT");

            stop_hf.store(true, std::memory_order_release);
            ::shutdown(lfd, SHUT_RDWR);
            // Wake accept() cleanly on macOS
            int wfd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (wfd >= 0) {
                (void)::connect(wfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
                ::close(wfd);
            }
            ::close(lfd);
            hf_thread.join();

            check(requested_paths.count("/org/nc-raw/resolve/main/params.json") == 1u,
                  "[P1-3] pull_from_hf_repo downloads params.json");
            check(requested_paths.count("/org/nc-raw/resolve/main/consolidated.safetensors.index.json") == 1u,
                  "[P1-3] pull_from_hf_repo downloads consolidated.safetensors.index.json");
            check(requested_paths.count("/org/nc-raw/resolve/main/consolidated-00001-of-00001.safetensors") == 1u,
                  "[P1-3] pull_from_hf_repo downloads consolidated safetensors shard");
            check(hf_res.message.find("Unsupported QuantMode") == std::string::npos,
                  "[P1-3] pull_from_hf_repo defaults NemoChonk conversion to QuantMode::Dory5b6b");
            check(hf_res.message.find("Missing required NemoChonk source tensor") != std::string::npos,
                  "[P1-3] pull_from_hf_repo reaches NemoChonk conversion plan cleanly");
        }
    }
}

// ============================================================================
// 3. AutoRouter Capabilities (Vision, 1M Context, Deep Reasoning)
// ============================================================================
void test_auto_router() {
    hm::AutoRouterModelInfo nc;
    nc.id = "nemochonk-nano";
    nc.arch = "nemochonk";
    nc.architecture = hm::ModelArchitecture::NemoChonk;
    nc.supports_vision = true;
    nc.max_seq_len = 1048576;
    nc.estimated_memory_bytes = 55ULL * 1024 * 1024 * 1024;

    hm::AutoRouterModelInfo dory;
    dory.id = "dory2-4b";
    dory.arch = "dory2";
    dory.architecture = hm::ModelArchitecture::Dory2;
    dory.supports_vision = false;
    dory.max_seq_len = 262144;
    dory.estimated_memory_bytes = 4ULL * 1024 * 1024 * 1024;

    hm::AutoRouterModelInfo edge;
    edge.id = "edge0-8b-a1b";
    edge.arch = "bailing_moe_v3";
    edge.architecture = hm::ModelArchitecture::BailingMoeV3;
    edge.supports_vision = false;
    edge.max_seq_len = 131072;
    edge.estimated_memory_bytes = 6ULL * 1024 * 1024 * 1024;

    const std::vector<hm::AutoRouterModelInfo> models = {edge, dory, nc};

    // Vision routes to nemochonk-nano (never text-only edge/dory)
    {
        hm::AutoRouterSignals sig;
        sig.has_images = true;
        sig.estimated_prompt_tokens = 300;
        const auto dec = hm::select_auto_model(sig, models);
        check(dec.model_id == "nemochonk-nano", "AutoRouter routes vision to nemochonk-nano");
    }
    // 1M long context routes to nemochonk-nano
    {
        hm::AutoRouterSignals sig;
        sig.estimated_prompt_tokens = 300000;
        const auto dec = hm::select_auto_model(sig, models);
        check(dec.model_id == "nemochonk-nano", "AutoRouter routes 300K context to nemochonk-nano");
    }
    // Max reasoning effort routes to nemochonk-nano
    {
        hm::AutoRouterSignals sig;
        sig.reasoning_effort = "max";
        sig.estimated_prompt_tokens = 500;
        const auto dec = hm::select_auto_model(sig, models);
        check(dec.model_id == "nemochonk-nano", "AutoRouter routes effort=max to nemochonk-nano");
    }
    // High effort + code routes to nemochonk-nano
    {
        hm::AutoRouterSignals sig;
        sig.reasoning_effort = "high";
        sig.has_code = true;
        sig.estimated_prompt_tokens = 800;
        const auto dec = hm::select_auto_model(sig, models);
        check(dec.model_id == "nemochonk-nano", "AutoRouter routes high+code to nemochonk-nano");
    }
    // Short simple non-thinking routes to edge0-8b-a1b
    {
        hm::AutoRouterSignals sig;
        sig.reasoning_effort = "off";
        sig.estimated_prompt_tokens = 128;
        const auto dec = hm::select_auto_model(sig, models);
        check(dec.model_id == "edge0-8b-a1b", "AutoRouter routes short non-thinking to edge0-8b-a1b");
    }
}

// ============================================================================
// 4. Sampling min_p Filtering & StructuredConstraint (ToolCallFormat::Mistral5)
// ============================================================================
void test_min_p_and_structured_mistral5() {
    // 4a. min_p exact filtering in Sampler & build_filtered_distribution
    {
        const std::vector<float> logits = {10.0f, 9.5f, 5.0f, 0.0f, -5.0f};
        hm::SamplingParams sp;
        sp.temperature = 1.0f;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.2f; // exp(9.5 - 10) = 0.606 >= 0.2 kept; exp(5 - 10) = 0.0067 < 0.2 dropped!

        const auto dist = hm::detail::build_filtered_distribution(logits.data(), logits.size(), sp, nullptr);
        check(dist.prob_of(0) > 0.5 && dist.prob_of(1) > 0.2, "min_p keeps tokens >= min_p * max_prob");
        check(dist.prob_of(2) == 0.0 && dist.prob_of(3) == 0.0 && dist.prob_of(4) == 0.0,
              "min_p zeroes tail tokens below min_p * max_prob");

        hm::Sampler sampler(123);
        bool all_in_01 = true;
        for (int i = 0; i < 64; ++i) {
            int32_t tok = sampler.sample(logits.data(), logits.size(), sp);
            if (tok != 0 && tok != 1) all_in_01 = false;
        }
        check(all_in_01, "Sampler::sample respects min_p truncation");
    }

    // 4b. StructuredConstraint with ToolCallFormat::Mistral5
    const std::vector<std::string> vocab = {
        "", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]",
        "{", "}", "\"", ":", ",", " ", "city", "Paris", "get_weather", "hello", "123", "</s>"
    };
    const std::vector<int32_t> eos = {16};

    // JSON schema with optional leading [THINK]...[/THINK]
    {
        hm::JsonValue sch = hm::JsonValue::parse(
            R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false})");
        hm::ResponseFormatSpec rf;
        rf.type = hm::ResponseFormatType::JsonSchema;
        rf.schema = sch;
        rf.strict = true;

        auto sc = hm::StructuredConstraint::create(rf, {}, hm::ToolCallFormat::Mistral5, /*start_in_thinking=*/true);
        std::vector<uint8_t> mask;
        sc.build_allowed_token_mask(vocab, mask, eos);
        check(mask[1] == 1 && mask[5] == 1 && mask[14] == 0 && mask[16] == 0,
              "Mistral5 json_schema(think=true) allows [THINK] or '{', forbids plain text & EOS");

        // Path A: model opens [THINK], reasons, closes [/THINK], then emits JSON
        check(sc.accept_bytes("[THINK]"), "Mistral5 accepts [THINK]");
        check(sc.in_thinking(), "Mistral5 enters thinking state");
        check(sc.accept_bytes("hello"), "Mistral5 allows free text inside [THINK]");
        check(!sc.is_complete(), "Mistral5 json_schema not complete inside [THINK]");
        check(sc.accept_bytes("[/THINK]"), "Mistral5 closes [/THINK]");
        check(!sc.in_thinking(), "Mistral5 exits thinking after [/THINK]");
        check(sc.accept_bytes("{\"city\":\"Paris\"}"), "Mistral5 accepts schema-valid JSON after [/THINK]");
        check(sc.is_complete(), "Mistral5 json_schema complete after valid JSON");

        // Path B: model with start_in_thinking=false forbids [THINK]
        auto sc_low = hm::StructuredConstraint::create(rf, {}, hm::ToolCallFormat::Mistral5, /*start_in_thinking=*/false);
        sc_low.build_allowed_token_mask(vocab, mask, eos);
        check(mask[1] == 0 && mask[5] == 1, "Mistral5 json_schema(think=false) forbids [THINK] and allows '{'");
    }

    // Forced function tool_choice
    {
        hm::ToolChoiceSpec tc;
        tc.mode = hm::ToolChoiceMode::ForcedFunction;
        tc.forced_function_name = "get_weather";
        auto sc = hm::StructuredConstraint::create({}, tc, hm::ToolCallFormat::Mistral5, false);
        check(sc.forced_prefix() == "[TOOL_CALLS]get_weather[ARGS]",
              "Mistral5 ForcedFunction prefix == [TOOL_CALLS]get_weather[ARGS]");
        sc.mark_prefix_injected();
        check(!sc.is_complete(), "Mistral5 ForcedFunction incomplete before args JSON");
        check(!sc.can_accept_bytes("hello"), "Mistral5 ForcedFunction rejects non-JSON after [ARGS]");
        check(sc.accept_bytes("{\"city\":\"Paris\"}"), "Mistral5 ForcedFunction accepts JSON args");
        check(sc.is_complete(), "Mistral5 ForcedFunction complete once JSON args object closes");
    }

    // Required tool_choice
    {
        hm::ToolChoiceSpec tc;
        tc.mode = hm::ToolChoiceMode::Required;
        auto sc = hm::StructuredConstraint::create({}, tc, hm::ToolCallFormat::Mistral5, false);
        check(sc.forced_prefix() == "[TOOL_CALLS]", "Mistral5 Required prefix == [TOOL_CALLS]");
        sc.mark_prefix_injected();
        check(!sc.can_accept_bytes("[ARGS]"), "Mistral5 Required rejects empty tool name");
        check(sc.accept_bytes("get_weather"), "Mistral5 Required accepts tool name");
        check(sc.accept_bytes("[ARGS]"), "Mistral5 Required accepts [ARGS]");
        check(!sc.is_complete(), "Mistral5 Required incomplete before JSON args");
        check(sc.accept_bytes("{\"city\":\"Paris\"}"), "Mistral5 Required accepts JSON args");
        check(sc.is_complete(), "Mistral5 Required complete after JSON args");
    }

    // tool_choice == none
    {
        hm::ToolChoiceSpec tc;
        tc.mode = hm::ToolChoiceMode::None;
        auto sc = hm::StructuredConstraint::create({}, tc, hm::ToolCallFormat::Mistral5, false);
        check(!sc.can_accept_bytes("[TOOL_CALLS]"), "Mistral5 tool_choice=none forbids [TOOL_CALLS]");
        const auto forb = sc.forbid_tool_call_tokens(vocab);
        check(forb.size() == 1 && forb[0] == 3, "Mistral5 forbid_tool_call_tokens identifies [TOOL_CALLS]");
    }

    // [P2-6] Mutually exclusive response_format (json_object / json_schema) + tool_choice (required / forced)
    {
        hm::ResponseFormatSpec rf_obj;
        rf_obj.type = hm::ResponseFormatType::JsonObject;

        hm::ResponseFormatSpec rf_sch;
        rf_sch.type = hm::ResponseFormatType::JsonSchema;
        rf_sch.schema = hm::JsonValue::parse(R"({"type":"object","properties":{"a":{"type":"integer"}}})");

        hm::ToolChoiceSpec tc_req;
        tc_req.mode = hm::ToolChoiceMode::Required;

        hm::ToolChoiceSpec tc_forced;
        tc_forced.mode = hm::ToolChoiceMode::ForcedFunction;
        tc_forced.forced_function_name = "get_weather";

        hm::ToolChoiceSpec tc_none;
        tc_none.mode = hm::ToolChoiceMode::None;

        hm::ToolChoiceSpec tc_auto;
        tc_auto.mode = hm::ToolChoiceMode::Auto;

        bool threw_req = false;
        try {
            (void)hm::StructuredConstraint::create(rf_obj, tc_req, hm::ToolCallFormat::Mistral5, false);
        } catch (const std::invalid_argument&) {
            threw_req = true;
        }
        check(threw_req, "[P2-6] StructuredConstraint::create rejects json_object + tool_choice=required");

        bool threw_forced = false;
        try {
            (void)hm::StructuredConstraint::create(rf_sch, tc_forced, hm::ToolCallFormat::Mistral5, false);
        } catch (const std::invalid_argument&) {
            threw_forced = true;
        }
        check(threw_forced, "[P2-6] StructuredConstraint::create rejects json_schema + tool_choice=forced");

        // Non-conflicting combinations remain valid
        auto sc_none = hm::StructuredConstraint::create(rf_obj, tc_none, hm::ToolCallFormat::Mistral5, false);
        auto sc_auto = hm::StructuredConstraint::create(rf_sch, tc_auto, hm::ToolCallFormat::Mistral5, false);
        check(sc_none.is_active() && sc_auto.is_active(),
              "[P2-6] json_object + tool_choice=none/auto remain valid");
    }
}

// ============================================================================
// 5. PrefixCache Root Hash & Multimodal VisionSpan Isolation
// ============================================================================
void test_prefix_cache_hash_isolation() {
    const auto h_q8   = hm::compute_nemochonk_root_hash("nemochonk-nano", "q8_0");
    const auto h_bf16 = hm::compute_nemochonk_root_hash("nemochonk-nano", "bf16");
    const auto h_t4   = hm::compute_nemochonk_root_hash("nemochonk-nano", "trellis4b");
    const auto h_alt  = hm::compute_nemochonk_root_hash("nemochonk-custom", "q8_0");
    const auto h_dory = hm::compute_dory2_root_hash(2, "per_loop", "q8_0");
    const auto h_full = hm::compute_profile_root_hash(hm::ModelProfile::Full);

    check(h_q8 != h_bf16 && h_q8 != h_t4 && h_bf16 != h_t4,
          "compute_nemochonk_root_hash isolates bf16 vs q8_0 vs trellis4b");
    check(h_q8 != h_alt, "compute_nemochonk_root_hash isolates different model IDs");
    check(h_q8 != h_dory && h_q8 != h_full,
          "compute_nemochonk_root_hash isolates NemoChonk from Dory2 & Qwen4");

    // Text vs Vision & Image A vs Image B on identical 64-token page!
    std::vector<int32_t> page_toks(64, 10);
    const std::vector<uint8_t> img_a(64, 0x11);
    const std::vector<uint8_t> img_b(64, 0x22);
    const hm::VisionSpan span_a{4u, 16u, hm::compute_image_hash(img_a, 28, 28)};
    const hm::VisionSpan span_b{4u, 16u, hm::compute_image_hash(img_b, 28, 28)};

    const auto p_text = hm::compute_page_hash(h_q8, page_toks, 0u, {});
    const auto p_imgA = hm::compute_page_hash(h_q8, page_toks, 0u, std::span<const hm::VisionSpan>(&span_a, 1));
    const auto p_imgB = hm::compute_page_hash(h_q8, page_toks, 0u, std::span<const hm::VisionSpan>(&span_b, 1));
    check(p_text != p_imgA && p_text != p_imgB && p_imgA != p_imgB,
          "PrefixCache page hash isolates text vs Image A vs Image B on identical token IDs");
}

// ============================================================================
// 6. Live Loopback HTTP/Anthropic Protocol Wiring for Mistral 5
// ============================================================================
void test_http_and_anthropic_mistral5_wiring() {
    auto mock = std::make_shared<MockMistral5Backend>();

    hm::HttpServerConfig scfg;
    scfg.host = "127.0.0.1";
    scfg.port = 0;
    scfg.num_threads = 4;
    scfg.access_log = false;

    hm::HttpServer server(mock, scfg);
    server.start();
    const uint16_t port = server.bound_port();
    check(port > 0, "MockMistral5 HttpServer bound to loopback port");

    // 6a. OpenAI effort mapping ("low", "minimal", "medium", "high", "max") + min_p + [THINK] split
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"max","min_p":0.05,"temperature":0.6})");
        check(r.status == 200, "OpenAI effort=max + min_p=0.05 returns 200");
        check(mock->last_effective_effort == "max", "Mistral5 maps effort=max -> max");
        check(std::fabs(mock->last_min_p - 0.05f) < 1e-6f, "min_p=0.05 forwarded to backend");
        auto j = hm::JsonValue::parse(r.body);
        const auto& msg = j.at("choices").as_array().at(0).at("message");
        check(msg.at("reasoning_content").as_string() == "Let me check.",
              "OpenAI extracts [THINK]...[/THINK] into reasoning_content");
        check(msg.at("content").as_string() == "42",
              "OpenAI extracts post-[/THINK] answer into content");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"minimal"})");
        check(r.status == 200, "OpenAI effort=minimal accepted on Mistral5");
        check(mock->last_effective_effort == "low", "Mistral5 maps effort=minimal -> low");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"medium"})");
        check(r.status == 200, "OpenAI effort=medium accepted on Mistral5");
        check(mock->last_effective_effort == "high", "Mistral5 maps effort=medium -> high");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"high"})");
        check(r.status == 400, "Conflicting enable_thinking=false + reasoning_effort=high rejected with 400");
    }
    // [P1-4] Valid Mistral 5 effort controls: enable_thinking=false + "low" & case-insensitive efforts!
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"low"})");
        check(r.status == 200, "[P1-4] Mistral5 accepts enable_thinking=false + reasoning_effort=low");
        check(mock->last_effective_effort == "low", "[P1-4] Mistral5 maps enable_thinking=false + low -> low");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"LOW"})");
        check(r.status == 200, "[P1-4] Mistral5 accepts enable_thinking=false + reasoning_effort=LOW");
        check(mock->last_effective_effort == "low", "[P1-4] Mistral5 maps enable_thinking=false + LOW -> low");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"MAX"})");
        check(r.status == 200, "[P1-4] Mistral5 accepts case-insensitive reasoning_effort=MAX");
        check(mock->last_effective_effort == "max", "[P1-4] Mistral5 maps MAX -> max");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"MINIMAL"})");
        check(r.status == 200, "[P1-4] Mistral5 accepts case-insensitive reasoning_effort=MINIMAL");
        check(mock->last_effective_effort == "low", "[P1-4] Mistral5 maps MINIMAL -> low");
    }
    // [P2-6] HTTP 400 on combined response_format + tool_choice=required/forced
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"response_format":{"type":"json_object"},"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"})");
        check(r.status == 400, "[P2-6] OpenAI rejects response_format=json_object + tool_choice=required with 400");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"s","schema":{"type":"object"}}},"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":{"type":"function","function":{"name":"f"}}})");
        check(r.status == 400, "[P2-6] OpenAI rejects response_format=json_schema + forced tool_choice with 400");
    }
    {
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","messages":[{"role":"user","content":"Hi"}],"min_p":1.5})");
        check(r.status == 400, "Invalid min_p=1.5 rejected with 400");
    }

    // 6b. OpenAI SSE streaming with Mistral 5 tool call ([TOOL_CALLS]name[ARGS]{...})
    {
        mock->raw_output_to_emit = "[THINK]Call weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Tokyo\"}";
        auto r = http_post_json(
            port, "/v1/chat/completions",
            R"({"model":"nemochonk-nano","stream":true,"messages":[{"role":"user","content":"Weather?"}],"response_format":{"type":"json_object"}})");
        check(r.status == 200, "OpenAI SSE streaming returns 200");
        check(mock->last_has_response_format, "ChatCompletionRequest::to_chat_template_request forwards response_format");
        const std::string body = decode_chunked_if_needed(r);
        check(body.find("reasoning_content") != std::string::npos, "SSE streams reasoning_content");
        check(body.find("get_weather") != std::string::npos, "SSE streams Mistral5 tool_calls");
        check(body.find("Tokyo") != std::string::npos, "SSE streams tool arguments");
        check(body.find("data: [DONE]") != std::string::npos, "SSE ends with [DONE]");
    }

    // 6c. Anthropic /v1/messages sync + output_config.effort + output_config.format + cache_control + image + tool_use
    {
        mock->raw_output_to_emit = "[THINK]Checking image.[/THINK][TOOL_CALLS]classify[ARGS]{\"label\":\"cat\"}";
        auto r = http_post_json(
            port, "/v1/messages",
            R"({
                "model":"nemochonk-nano",
                "max_tokens":128,
                "output_config":{"effort":"max","format":{"type":"json_schema","schema":{"type":"object"}}},
                "system":[{"type":"text","text":"Be helpful","cache_control":{"type":"ephemeral"}}],
                "messages":[{
                    "role":"user",
                    "content":[
                        {"type":"image","source":{"type":"base64","media_type":"image/png","data":"iVBORw0KGgo="}},
                        {"type":"text","text":"Classify"}
                    ]
                }]
            })");
        check(r.status == 200, "Anthropic /v1/messages returns 200");
        check(mock->last_effective_effort == "max", "Anthropic output_config.effort=max -> max");
        check(mock->last_pin_prefix, "Anthropic cache_control ephemeral -> pin_prefix=true");
        check(mock->last_has_response_format, "Anthropic output_config.format json_schema forwarded");
        check(mock->last_has_image, "Anthropic base64 image block forwarded as image_url");

        auto j = hm::JsonValue::parse(r.body);
        check(j.at("stop_reason").as_string() == "tool_use", "Anthropic stop_reason == tool_use");
        const auto& content = j.at("content").as_array();
        bool saw_think = false, saw_tool = false;
        for (const auto& blk : content) {
            if (blk.at("type").as_string() == "thinking" &&
                blk.at("thinking").as_string() == "Checking image.") {
                saw_think = true;
            }
            if (blk.at("type").as_string() == "tool_use" &&
                blk.at("name").as_string() == "classify" &&
                blk.at("id").as_string().rfind("toolu_", 0) == 0 &&
                blk.at("input").at("label").as_string() == "cat") {
                saw_tool = true;
            }
        }
        check(saw_think, "Anthropic response contains thinking block from [THINK]");
        check(saw_tool, "Anthropic response contains tool_use block (toolu_*) from [TOOL_CALLS]");
    }

    // [P1-4] Anthropic Mistral5: thinking:disabled + output_config.effort=low & uppercase effort=MAX
    {
        mock->raw_output_to_emit = "Direct answer";
        auto r = http_post_json(
            port, "/v1/messages",
            R"({"model":"nemochonk-nano","max_tokens":64,"thinking":{"type":"disabled"},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
        check(r.status == 200, "[P1-4] Anthropic Mistral5 accepts thinking:disabled + output_config.effort=low");
        check(mock->last_effective_effort == "low", "[P1-4] Anthropic Mistral5 maps disabled+low -> low");
    }
    {
        mock->raw_output_to_emit = "[THINK]Max[/THINK]OK";
        auto r = http_post_json(
            port, "/v1/messages",
            R"({"model":"nemochonk-nano","max_tokens":64,"output_config":{"effort":"MAX"},"messages":[{"role":"user","content":"Hi"}]})");
        check(r.status == 200, "[P1-4] Anthropic Mistral5 accepts case-insensitive output_config.effort=MAX");
        check(mock->last_effective_effort == "max", "[P1-4] Anthropic Mistral5 maps effort=MAX -> max");
    }
    // [P2-6] Anthropic rejects output_config.format + tool_choice=any with HTTP 400
    {
        auto r = http_post_json(
            port, "/v1/messages",
            R"({"model":"nemochonk-nano","max_tokens":64,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}},"tools":[{"name":"f","input_schema":{"type":"object"}}],"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"Hi"}]})");
        check(r.status == 400, "[P2-6] Anthropic rejects output_config.format + tool_choice=any with 400");
    }

    server.stop();

    // [P1-4] Strict post-routing rejection preserved on Dory2 & Qwen4 backends!
    struct SimpleArchMockBackend final : public hm::InferenceBackend {
        std::string id;
        bool medium_effort_supported = false;
        std::string last_effort;

        SimpleArchMockBackend(std::string m, bool med)
            : id(std::move(m)), medium_effort_supported(med) {}

        std::string model_id() override { return id; }
        bool supports_medium_effort() const noexcept override { return medium_effort_supported; }
        hm::MetricsSnapshot get_metrics() override { return hm::MetricsSnapshot{}; }
        void run_chat_completion(
            const hm::ChatCompletionRequest& req,
            const hm::StreamCallback& on_chunk,
            std::atomic<bool>& /*client_disconnected*/
        ) override {
            last_effort = req.effective_reasoning_effort;
            hm::StreamChunk ch;
            ch.content_delta = "ok";
            on_chunk(ch);
            hm::StreamChunk fin;
            fin.is_final = true;
            fin.finish_reason = "stop";
            on_chunk(fin);
        }
    };

    // Dory2 strict post-routing checks
    {
        auto dory_mock = std::make_shared<SimpleArchMockBackend>("dory2-4b", true);
        hm::HttpServer dory_srv(dory_mock, scfg);
        dory_srv.start();
        const uint16_t dp = dory_srv.bound_port();

        auto r_oai = http_post_json(
            dp, "/v1/chat/completions",
            R"({"model":"dory2-4b","messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"low"})");
        check(r_oai.status == 400, "[P1-4] Dory2 rejects enable_thinking=false + reasoning_effort=low post-routing (400)");

        auto r_ant = http_post_json(
            dp, "/v1/messages",
            R"({"model":"dory2-4b","max_tokens":64,"thinking":{"type":"disabled"},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
        check(r_ant.status == 400, "[P1-4] Dory2 Anthropic rejects thinking:disabled + effort=low post-routing (400)");

        auto r_min = http_post_json(
            dp, "/v1/chat/completions",
            R"({"model":"dory2-4b","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"minimal"})");
        check(r_min.status == 400, "[P1-4] Dory2 rejects reasoning_effort=minimal post-routing (400)");

        auto r_med = http_post_json(
            dp, "/v1/chat/completions",
            R"({"model":"dory2-4b","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"MEDIUM"})");
        check(r_med.status == 200 && dory_mock->last_effort == "medium",
              "[P1-4] Dory2 accepts case-insensitive reasoning_effort=MEDIUM");
        dory_srv.stop();
    }

    // Qwen4 strict post-routing checks
    {
        auto qwen_mock = std::make_shared<SimpleArchMockBackend>("qwen4-35b-a3b", false);
        hm::HttpServer qwen_srv(qwen_mock, scfg);
        qwen_srv.start();
        const uint16_t qp = qwen_srv.bound_port();

        auto r_oai = http_post_json(
            qp, "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hi"}],"enable_thinking":false,"reasoning_effort":"low"})");
        check(r_oai.status == 400, "[P1-4] Qwen4 rejects enable_thinking=false + reasoning_effort=low post-routing (400)");

        auto r_ant = http_post_json(
            qp, "/v1/messages",
            R"({"model":"qwen4-35b-a3b","max_tokens":64,"thinking":{"type":"disabled"},"output_config":{"effort":"low"},"messages":[{"role":"user","content":"Hi"}]})");
        check(r_ant.status == 400, "[P1-4] Qwen4 Anthropic rejects thinking:disabled + effort=low post-routing (400)");

        auto r_min = http_post_json(
            qp, "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"minimal"})");
        check(r_min.status == 400, "[P1-4] Qwen4 rejects reasoning_effort=minimal post-routing (400)");

        auto r_hi = http_post_json(
            qp, "/v1/chat/completions",
            R"({"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hi"}],"reasoning_effort":"HIGH"})");
        check(r_hi.status == 200 && qwen_mock->last_effort == "high",
              "[P1-4] Qwen4 accepts case-insensitive reasoning_effort=HIGH");
        qwen_srv.stop();
    }
}

// ============================================================================
// 7. [P1-2] Scheduler `think_open_token_id` Armed Thinking Budget Unit Test
// ============================================================================
void test_scheduler_think_open_budget() {
    constexpr size_t kVocab = 256;
    constexpr int32_t kThinkOpen = 34;
    constexpr int32_t kThinkClose = 35;
    constexpr int32_t kEos = 2;

    class ScriptedBackend final : public hm::BatchStepBackend {
    public:
        std::vector<int32_t> script;
        std::unordered_map<uint32_t, size_t> cursor;

        size_t vocab_size() const noexcept override { return kVocab; }
        void reset_slot(uint32_t slot_id) override { cursor[slot_id] = 0; }

        int32_t next_tok(uint32_t slot_id) {
            size_t& idx = cursor[slot_id];
            if (idx < script.size()) return script[idx++];
            return kEos;
        }

        hm::PrefillChunkOutput prefill_slot(const hm::PrefillChunkRequest& req) override {
            hm::PrefillChunkOutput out;
            if (req.need_last_logits) {
                const int32_t t = next_tok(req.slot_id);
                out.last_logits.assign(kVocab, -10.0f);
                out.last_logits[static_cast<size_t>(t)] = 10.0f;
                out.last_argmax = t;
            }
            return out;
        }

        std::vector<hm::DecodeVerifySlotOutput> decode_verify_batch(
            std::span<const hm::DecodeVerifySlotInput> slots
        ) override {
            std::vector<hm::DecodeVerifySlotOutput> outs;
            outs.reserve(slots.size());
            for (const auto& s : slots) {
                const int32_t t = next_tok(s.slot_id);
                hm::DecodeVerifySlotOutput o;
                o.slot_id = s.slot_id;
                o.target_logits.assign(kVocab, -10.0f);
                o.target_logits[static_cast<size_t>(t)] = 10.0f;
                o.target_argmax = {t};
                outs.push_back(std::move(o));
            }
            return outs;
        }

        hm::MtpDraftResult draft_mtp3(const hm::DraftMtp3Request&) override { return {}; }
        bool restore_gdn_anchor(uint32_t, uint32_t, std::span<const uint32_t>,
                                const std::vector<uint8_t>&) override { return false; }
        std::vector<uint8_t> capture_gdn_anchor(uint32_t, uint32_t) override { return {}; }
    };

    auto run_script = [&](const std::vector<int32_t>& script,
                          uint32_t max_think,
                          int32_t think_open_id,
                          int32_t think_close_id,
                          std::vector<int32_t>& emitted,
                          hm::RequestCompletionStats& out_stats) {
        ScriptedBackend be;
        be.script = script;
        hm::SchedulerConfig scfg;
        scfg.max_slots = 1;
        scfg.max_seq_len = 256;
        scfg.mtp_max_active_slots = 0;
        hm::ContinuousBatchScheduler sched(&be, nullptr, scfg);

        emitted.clear();
        out_stats = {};
        hm::InferenceRequest req;
        req.prompt_ids = {1, 10, 11};
        req.sampling_params.temperature = 0.0f;
        req.sampling_params.max_tokens = 32;
        req.sampling_params.stop_token_ids = {kEos};
        req.max_thinking_tokens = max_think;
        req.think_open_token_id = think_open_id;
        req.think_close_token_id = think_close_id;
        req.mtp_enabled = false;
        req.mtp_draft_k = 0;
        req.on_delta = [&](int32_t tid, bool finished, hm::FinishReason reason) {
            if (tid >= 0 && (!finished || reason == hm::FinishReason::Length)) {
                emitted.push_back(tid);
            }
        };
        req.on_complete = [&](const hm::RequestCompletionStats& st) {
            out_stats = st;
        };
        sched.submit(std::move(req));
        (void)sched.run_until_idle();
    };

    // Case A: Mistral 5 armed mode — model emits [THINK] on tok0, capped at 4 thinking tokens
    // ([THINK] itself MUST NOT count toward max_thinking_tokens!)
    {
        std::vector<int32_t> emitted;
        hm::RequestCompletionStats st;
        run_script({kThinkOpen, 50, 51, 52, 53, 54, 60, 61, kEos},
                   /*max_think=*/4u, kThinkOpen, kThinkClose, emitted, st);
        // Expected: [34, 50, 51, 52, 53, 35(forced replacing 54), 60, 61]
        const std::vector<int32_t> expected = {kThinkOpen, 50, 51, 52, 53, kThinkClose, 60, 61};
        check(emitted == expected,
              "[P1-2] Mistral5 armed budget counts 4 thinking tokens (excluding [THINK]) and forces [/THINK] at index 5");
        check(st.thinking_tokens_used == 4u && st.thinking_capped,
              "[P1-2] Mistral5 armed budget records thinking_tokens_used==4 and thinking_capped==true");
    }

    // Case B: Mistral 5 armed mode — model omits [THINK] (e.g. direct JSON '{' / direct answer)
    // MUST disarm immediately on tok0 and NEVER inject a stray [/THINK]!
    {
        std::vector<int32_t> emitted;
        hm::RequestCompletionStats st;
        run_script({100, 101, 102, 103, 104, 105, 106, kEos},
                   /*max_think=*/4u, kThinkOpen, kThinkClose, emitted, st);
        const std::vector<int32_t> expected = {100, 101, 102, 103, 104, 105, 106};
        check(emitted == expected,
              "[P1-2] Mistral5 armed budget disarms when tok0 != [THINK] (zero stray [/THINK] injected!)");
        check(st.thinking_tokens_used == 0u && !st.thinking_capped,
              "[P1-2] Mistral5 disarmed answer records thinking_tokens_used==0 and thinking_capped==false");
    }

    // Case C: Mistral 5 armed mode — model opens [THINK] and closes naturally before cap
    {
        std::vector<int32_t> emitted;
        hm::RequestCompletionStats st;
        run_script({kThinkOpen, 50, 51, kThinkClose, 60, 61, 62, kEos},
                   /*max_think=*/8u, kThinkOpen, kThinkClose, emitted, st);
        const std::vector<int32_t> expected = {kThinkOpen, 50, 51, kThinkClose, 60, 61, 62};
        check(emitted == expected,
              "[P1-2] Mistral5 armed budget leaves naturally closed [THINK]...[/THINK] untouched");
        check(st.thinking_tokens_used == 2u && !st.thinking_capped,
              "[P1-2] Mistral5 natural close records thinking_tokens_used==2 and thinking_capped==false");
    }

    // Case D: Legacy Qwen4/Dory2 mode (think_open_token_id == -1) preserved bit-identically
    {
        std::vector<int32_t> emitted;
        hm::RequestCompletionStats st;
        run_script({50, 51, 52, 53, 60, kEos},
                   /*max_think=*/3u, /*think_open_id=*/-1, kThinkClose, emitted, st);
        const std::vector<int32_t> expected = {50, 51, 52, kThinkClose, 60};
        check(emitted == expected,
              "[P1-2] Legacy think_open_token_id=-1 (Qwen4/Dory2) forces </think> at exact index max_thinking_tokens");
        check(st.thinking_tokens_used == 3u && st.thinking_capped,
              "[P1-2] Legacy mode records thinking_tokens_used==3 and thinking_capped==true");
    }
}

} // namespace

int main() {
    try {
        test_config_and_init();
        test_pull_aliases_and_checksums();
        test_auto_router();
        test_min_p_and_structured_mistral5();
        test_prefix_cache_hash_isolation();
        test_http_and_anthropic_mistral5_wiring();
        test_scheduler_think_open_budget();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "UNCAUGHT EXCEPTION: %s\n", e.what());
        ++g_fail;
    }

    std::printf("[test_nemochonk_integration] %d passed, %d failed\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
