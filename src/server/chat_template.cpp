#include "hm/chat_template.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace hm {
namespace {

// ============================================================================
// String, UTF-8, & Python-Compatible JSON Utilities
// ============================================================================

inline char ascii_lower(char c) noexcept {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
}

std::string to_lower_ascii(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) out.push_back(ascii_lower(c));
    return out;
}

bool is_unicode_whitespace(uint32_t cp) noexcept {
    if (cp <= 0x20u) {
        return cp == 0x09u || cp == 0x0Au || cp == 0x0Bu || cp == 0x0Cu || cp == 0x0Du ||
               cp == 0x1Cu || cp == 0x1Du || cp == 0x1Eu || cp == 0x1Fu || cp == 0x20u;
    }
    if (cp == 0x85u || cp == 0xA0u || cp == 0x1680u || cp == 0x2028u || cp == 0x2029u ||
        cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return cp >= 0x2000u && cp <= 0x200Au;
}

// Decode one UTF-8 codepoint starting at pos; returns next_pos.
uint32_t decode_utf8_cp(std::string_view s, size_t pos, size_t& next_pos) noexcept {
    const unsigned char c0 = static_cast<unsigned char>(s[pos]);
    if (c0 < 0x80u) {
        next_pos = pos + 1;
        return c0;
    }
    if ((c0 & 0xE0u) == 0xC0u && pos + 1 < s.size()) {
        next_pos = pos + 2;
        return ((c0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[pos + 1]) & 0x3Fu);
    }
    if ((c0 & 0xF0u) == 0xE0u && pos + 2 < s.size()) {
        next_pos = pos + 3;
        return ((c0 & 0x0Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 2]) & 0x3Fu);
    }
    if ((c0 & 0xF8u) == 0xF0u && pos + 3 < s.size()) {
        next_pos = pos + 4;
        return ((c0 & 0x07u) << 18) |
               ((static_cast<unsigned char>(s[pos + 1]) & 0x3Fu) << 12) |
               ((static_cast<unsigned char>(s[pos + 2]) & 0x3Fu) << 6) |
               (static_cast<unsigned char>(s[pos + 3]) & 0x3Fu);
    }
    next_pos = pos + 1;
    return 0xFFFDu;
}

std::string utf8_lstrip(std::string_view s) {
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = pos;
        uint32_t cp = decode_utf8_cp(s, pos, next);
        if (!is_unicode_whitespace(cp)) break;
        pos = next;
    }
    return std::string(s.substr(pos));
}

std::string utf8_rstrip(std::string_view s) {
    size_t last_non_ws_end = 0;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = pos;
        uint32_t cp = decode_utf8_cp(s, pos, next);
        if (!is_unicode_whitespace(cp)) {
            last_non_ws_end = next;
        }
        pos = next;
    }
    return std::string(s.substr(0, last_non_ws_end));
}

std::string utf8_strip(std::string_view s) {
    return utf8_rstrip(utf8_lstrip(s));
}

void escape_json_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

// Exact shortest round-trip decimal format matching Python repr(float) / json.dumps(float):
//   - Fixed-point notation for 1e-4 <= |x| < 1e16 (adding ".0" for integer-valued floats when
//     force_decimal_point is true, e.g. 1e15 -> "1000000000000000.0")
//   - Scientific notation for |x| < 1e-4 or |x| >= 1e16 (e.g. 1e-5 -> "1e-05", 1e16 -> "1e+16")
//   - Preserves signed zero (-0.0 -> "-0.0")
void format_double_python(std::string& out, double d, bool force_decimal_point) {
    if (!std::isfinite(d)) {
        out += "null";
        return;
    }
    if (d == 0.0) {
        if (std::signbit(d)) {
            out += force_decimal_point ? "-0.0" : "-0";
        } else {
            out += force_decimal_point ? "0.0" : "0";
        }
        return;
    }
    if (std::signbit(d)) {
        out.push_back('-');
        d = -d;
    }

    char buf[64];
    auto res = std::to_chars(buf, buf + sizeof(buf), d, std::chars_format::scientific);
    if (res.ec != std::errc{}) {
        int n = std::snprintf(buf, sizeof(buf), "%.17e", d);
        res.ptr = buf + (n > 0 ? n : 0);
    }
    std::string_view sci(buf, static_cast<size_t>(res.ptr - buf));
    const size_t e_pos = sci.find('e');
    if (e_pos == std::string_view::npos) {
        out.append(sci.data(), sci.size());
        return;
    }

    std::string digits;
    digits.reserve(e_pos);
    for (size_t i = 0; i < e_pos; ++i) {
        if (sci[i] != '.') digits.push_back(sci[i]);
    }
    while (digits.size() > 1 && digits.back() == '0') digits.pop_back();

    int exp = 0;
    const size_t exp_start = e_pos + 1 + ((e_pos + 1 < sci.size() && sci[e_pos + 1] == '+') ? 1u : 0u);
    std::from_chars(sci.data() + exp_start, sci.data() + sci.size(), exp);

    if (exp >= -4 && exp < 16) {
        if (exp >= 0) {
            const size_t int_digits = static_cast<size_t>(exp + 1);
            if (digits.size() <= int_digits) {
                out += digits;
                out.append(int_digits - digits.size(), '0');
                if (force_decimal_point) out += ".0";
            } else {
                out.append(digits.data(), int_digits);
                out.push_back('.');
                out.append(digits.data() + int_digits, digits.size() - int_digits);
            }
        } else {
            out += "0.";
            out.append(static_cast<size_t>(-exp - 1), '0');
            out += digits;
        }
    } else {
        out.push_back(digits[0]);
        if (digits.size() > 1) {
            out.push_back('.');
            out.append(digits.data() + 1, digits.size() - 1);
        }
        out.push_back('e');
        out.push_back(exp < 0 ? '-' : '+');
        const int abs_exp = (exp < 0) ? -exp : exp;
        if (abs_exp < 10) out.push_back('0');
        out += std::to_string(abs_exp);
    }
}

void dump_json_impl(const JsonValue& v, std::string& out, bool python_style) {
    if (v.is_null()) {
        out += "null";
        return;
    }
    if (v.is_bool()) {
        out += v.as_bool() ? "true" : "false";
        return;
    }
    if (v.is_int()) {
        out += std::to_string(v.as_int());
        return;
    }
    if (v.is_double()) {
        format_double_python(out, v.as_double(), true);
        return;
    }
    if (v.is_string()) {
        escape_json_string(out, v.as_string());
        return;
    }
    if (v.is_array()) {
        const auto& a = v.as_array();
        out.push_back('[');
        for (size_t i = 0; i < a.size(); ++i) {
            if (i > 0) out += (python_style ? ", " : ",");
            dump_json_impl(a[i], out, python_style);
        }
        out.push_back(']');
        return;
    }
    if (v.is_object()) {
        const auto& o = v.as_object();
        out.push_back('{');
        for (size_t i = 0; i < o.size(); ++i) {
            if (i > 0) out += (python_style ? ", " : ",");
            escape_json_string(out, o[i].first);
            out += (python_style ? ": " : ":");
            dump_json_impl(o[i].second, out, python_style);
        }
        out.push_back('}');
    }
}

std::string as_text_python(const JsonValue& v) {
    if (v.is_string()) return v.as_string();
    return dump_json_python(v);
}

std::string python_str_scalar(const JsonValue& v) {
    if (v.is_string()) return v.as_string();
    if (v.is_int()) return std::to_string(v.as_int());
    if (v.is_bool()) return v.as_bool() ? "True" : "False";
    if (v.is_double()) {
        std::string s;
        format_double_python(s, v.as_double(), true);
        return s;
    }
    if (v.is_null()) return "None";
    return dump_json_python(v);
}

// ============================================================================
// Multimodal Image Extraction (data URI / file:// / /abs/path)
// ============================================================================

std::string percent_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int hi = hex_val(s[i + 1]);
            int lo = hex_val(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    return out;
}

std::string infer_mime_from_path(std::string_view path) {
    size_t dot = path.rfind('.');
    if (dot == std::string_view::npos) return "application/octet-stream";
    std::string ext = to_lower_ascii(path.substr(dot));
    if (ext == ".png") return "image/png";
    if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
    if (ext == ".webp") return "image/webp";
    if (ext == ".gif") return "image/gif";
    if (ext == ".bmp") return "image/bmp";
    if (ext == ".tif" || ext == ".tiff") return "image/tiff";
    if (ext == ".heic" || ext == ".heif") return "image/heic";
    return "application/octet-stream";
}

struct ScopedReadFd {
    int fd = -1;
    explicit ScopedReadFd(int f) noexcept : fd(f) {}
    ~ScopedReadFd() {
        if (fd >= 0) ::close(fd);
    }
    ScopedReadFd(const ScopedReadFd&) = delete;
    ScopedReadFd& operator=(const ScopedReadFd&) = delete;
};

std::vector<uint8_t> read_file_bytes(const std::string& path, size_t max_bytes) {
    if (path.empty() || path.find('\0') != std::string::npos) {
        throw std::invalid_argument("Invalid image file path");
    }
    int flags = O_RDONLY | O_NONBLOCK;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    ScopedReadFd fd(::open(path.c_str(), flags));
    if (fd.fd < 0) {
        throw std::runtime_error("Failed to open image file: " + path + " (" + std::strerror(errno) + ")");
    }
    struct stat st{};
    if (::fstat(fd.fd, &st) != 0) {
        throw std::runtime_error("Failed to stat image file: " + path + " (" + std::strerror(errno) + ")");
    }
    if (!S_ISREG(st.st_mode)) {
        throw std::invalid_argument("Image path is not a regular file: " + path);
    }
    if (st.st_size < 0 || static_cast<uint64_t>(st.st_size) > max_bytes) {
        throw std::invalid_argument("Image file exceeds maximum allowed size (" +
                                    std::to_string(max_bytes) + " bytes): " + path);
    }
    std::vector<uint8_t> bytes;
    bytes.reserve(static_cast<size_t>(st.st_size));
    uint8_t buf[65536];
    for (;;) {
        const size_t remaining_budget = max_bytes - bytes.size();
        const size_t to_read = (remaining_budget < sizeof(buf)) ? (remaining_budget + 1) : sizeof(buf);
        ssize_t n = ::read(fd.fd, buf, to_read);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Failed to read image file: " + path + " (" + std::strerror(errno) + ")");
        }
        if (n == 0) break;
        if (static_cast<size_t>(n) > remaining_budget) {
            throw std::invalid_argument("Image file exceeds maximum allowed size (" +
                                        std::to_string(max_bytes) + " bytes): " + path);
        }
        bytes.insert(bytes.end(), buf, buf + n);
    }
    return bytes;
}

ExtractedImage extract_image_from_part(
    const JsonValue& part,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    std::string uri;
    if (const auto* iu = part.find("image_url")) {
        if (iu->is_string()) {
            uri = iu->as_string();
        } else if (iu->is_object()) {
            if (const auto* u = iu->find("url"); u && u->is_string()) {
                uri = u->as_string();
            }
        }
    }
    if (uri.empty()) {
        if (const auto* u = part.find("url"); u && u->is_string()) {
            uri = u->as_string();
        } else if (const auto* im = part.find("image"); im && im->is_string()) {
            uri = im->as_string();
        }
    }

    ExtractedImage img;
    if (uri.empty()) {
        return img;
    }

    if (uri.starts_with("data:")) {
        size_t comma = uri.find(',');
        if (comma == std::string::npos) {
            throw std::invalid_argument("Malformed data URI in image_url (missing comma)");
        }
        std::string_view header = std::string_view(uri).substr(5, comma - 5);
        std::string_view payload = std::string_view(uri).substr(comma + 1);
        bool is_base64 = false;
        std::string mime = "image/png";
        size_t semi = header.find(';');
        if (semi == std::string_view::npos) {
            if (!header.empty()) mime = std::string(header);
        } else {
            if (semi > 0) mime = std::string(header.substr(0, semi));
            std::string_view rest = header.substr(semi + 1);
            if (rest.find("base64") != std::string_view::npos) {
                is_base64 = true;
            }
        }
        if (!is_base64) {
            throw std::invalid_argument("Unsupported non-base64 data URI in image_url");
        }
        img.mime_type = std::move(mime);
        img.source_uri = "data:" + img.mime_type + ";base64";
        img.bytes = base64_decode(payload);
        return img;
    }

    if (uri.size() >= 7 && to_lower_ascii(std::string_view(uri).substr(0, 7)) == "file://") {
        if (!allow_local_files) {
            throw std::invalid_argument("Local file image URLs are disabled");
        }
        std::string_view rest = std::string_view(uri).substr(7);
        if (rest.size() >= 10 && to_lower_ascii(rest.substr(0, 10)) == "localhost/") {
            rest.remove_prefix(9); // keep leading '/'
        }
        std::string path = percent_decode(rest);
        img.mime_type = infer_mime_from_path(path);
        img.source_uri = path;
        img.bytes = read_file_bytes(path, max_local_image_bytes);
        return img;
    }

    if (uri.starts_with("/")) {
        if (!allow_local_files) {
            throw std::invalid_argument("Local file image URLs are disabled");
        }
        img.mime_type = infer_mime_from_path(uri);
        img.source_uri = uri;
        img.bytes = read_file_bytes(uri, max_local_image_bytes);
        return img;
    }

    throw std::invalid_argument("Unsupported image_url scheme (expected data:...;base64,..., file://..., or /abs/path): " + uri);
}

// ============================================================================
// Qwen4ChatRenderer Internal Helpers (exact match to encoding_qwen4.py)
// ============================================================================

void append_sp(std::vector<EncodeSegment>& segs, std::string text, std::string tag, bool trainable = false) {
    if (text.empty()) return;
    segs.push_back(EncodeSegment{std::move(text), true, trainable, std::move(tag)});
}

void append_dt(std::vector<EncodeSegment>& segs, std::string text, std::string tag, bool trainable = false) {
    if (text.empty()) return;
    segs.push_back(EncodeSegment{std::move(text), false, trainable, std::move(tag)});
}

void erase_json_key(JsonValue& obj, std::string_view key) {
    if (!obj.is_object()) return;
    auto& entries = obj.as_object();
    entries.erase(
        std::remove_if(entries.begin(), entries.end(),
                       [key](const auto& kv) { return kv.first == key; }),
        entries.end());
}

struct ToolCallIndexEntry {
    int position = 0; // 1-based
    std::optional<std::string> name;
};

std::unordered_map<std::string, ToolCallIndexEntry> build_tool_call_id_index(const JsonValue* tool_calls) {
    std::unordered_map<std::string, ToolCallIndexEntry> index;
    if (!tool_calls || !tool_calls->is_array()) return index;
    int position = 0;
    for (const auto& tc : tool_calls->as_array()) {
        ++position;
        if (!tc.is_object()) continue;
        const auto* id_val = tc.find("id");
        if (!id_val || id_val->is_null()) continue;
        std::string key = python_str_scalar(*id_val);
        if (index.find(key) != index.end()) continue; // duplicate IDs retain first occurrence
        std::optional<std::string> name;
        const auto* fn = tc.find("function");
        if (fn && fn->is_object()) {
            if (const auto* n = fn->find("name"); n && n->is_string()) {
                name = n->as_string();
            }
        } else if (const auto* n = tc.find("name"); n && n->is_string()) {
            name = n->as_string();
        }
        index.emplace(std::move(key), ToolCallIndexEntry{position, std::move(name)});
    }
    return index;
}

std::vector<JsonValue> reorder_tool_results_impl(const std::vector<JsonValue>& messages) {
    std::vector<JsonValue> out;
    out.reserve(messages.size());
    std::unordered_map<std::string, ToolCallIndexEntry> id_index;
    size_t i = 0;
    const size_t n = messages.size();
    while (i < n) {
        const auto& m = messages[i];
        const auto* r = m.find("role");
        std::string_view role = (r && r->is_string()) ? std::string_view(r->as_string()) : std::string_view{};
        if (role == "assistant") {
            id_index = build_tool_call_id_index(m.find("tool_calls"));
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }

        struct RunItem {
            int pos = 0;
            size_t off = 0;
            const JsonValue* msg = nullptr;
            std::optional<std::string> name;
        };
        std::vector<RunItem> run;
        size_t off = 0;
        bool unresolved = false;
        while (i < n) {
            const auto& tm = messages[i];
            const auto* tr = tm.find("role");
            if (!tr || !tr->is_string() || tr->as_string() != "tool") break;

            const JsonValue* cid = tm.find("tool_call_id");
            if (!cid) cid = tm.find("id");

            auto it = id_index.end();
            if (cid && !cid->is_null()) {
                it = id_index.find(python_str_scalar(*cid));
            }
            if (it == id_index.end()) {
                unresolved = true;
                run.push_back(RunItem{0, off, &tm, std::nullopt});
            } else {
                run.push_back(RunItem{it->second.position, off, &tm, it->second.name});
            }
            ++off;
            ++i;
        }

        if (unresolved) {
            for (const auto& item : run) {
                out.push_back(*item.msg);
            }
        } else {
            std::sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.off < b.off;
            });
            for (const auto& item : run) {
                JsonValue resolved = *item.msg;
                if (item.name.has_value()) {
                    resolved.set("tool", JsonValue(*item.name));
                    if (resolved.find("name") != nullptr) {
                        resolved.set("name", JsonValue(*item.name));
                    }
                }
                out.push_back(std::move(resolved));
            }
        }
    }
    return out;
}

std::vector<JsonValue> normalize_tools_impl(const std::vector<JsonValue>& tools) {
    std::vector<JsonValue> out;
    out.reserve(tools.size());
    for (const auto& t : tools) {
        if (!t.is_object()) {
            throw std::invalid_argument("unsupported tool spec: expected JSON object");
        }
        const auto* ty = t.find("type");
        const auto* fn = t.find("function");
        if (ty && ty->is_string() && ty->as_string() == "function" && fn) {
            out.push_back(t);
        } else if (fn) {
            JsonValue wrapped = JsonValue::object();
            wrapped.set("type", JsonValue("function"));
            wrapped.set("function", *fn);
            out.push_back(std::move(wrapped));
        } else {
            JsonValue wrapped = JsonValue::object();
            wrapped.set("type", JsonValue("function"));
            wrapped.set("function", t);
            out.push_back(std::move(wrapped));
        }
    }
    return out;
}

std::string reasoning_to_text(const JsonValue* reasoning) {
    if (!reasoning || reasoning->is_null()) return "";
    if (reasoning->is_string()) return reasoning->as_string();
    if (reasoning->is_array()) {
        std::string out;
        for (const auto& part : reasoning->as_array()) {
            if (part.is_string()) {
                out += part.as_string();
            } else if (part.is_object()) {
                const auto* ptype = part.find("type");
                if (!ptype || ptype->is_null() || (ptype->is_string() && ptype->as_string() == "text")) {
                    if (const auto* txt = part.find("text"); txt && txt->is_string()) {
                        out += txt->as_string();
                    }
                } else {
                    out += as_text_python(part);
                }
            } else {
                out += as_text_python(part);
            }
        }
        return out;
    }
    return as_text_python(*reasoning);
}

void render_content(
    std::vector<EncodeSegment>& segs,
    const JsonValue* content,
    const std::string& tag,
    bool trainable,
    std::vector<ExtractedImage>* out_images,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    if (!content || content->is_null()) return;
    if (content->is_string()) {
        append_dt(segs, content->as_string(), tag, trainable);
        return;
    }
    if (content->is_array()) {
        for (const auto& part : content->as_array()) {
            if (part.is_string()) {
                append_dt(segs, part.as_string(), tag, trainable);
                continue;
            }
            if (!part.is_object()) {
                throw std::invalid_argument("unsupported content part: expected string or object");
            }
            const auto* ptype_val = part.find("type");
            std::string ptype = (ptype_val && ptype_val->is_string()) ? ptype_val->as_string() : "";
            if (ptype == "text") {
                if (const auto* txt = part.find("text"); txt && txt->is_string()) {
                    append_dt(segs, txt->as_string(), tag, trainable);
                }
            } else if (ptype == "image" || ptype == "image_url") {
                append_sp(segs,
                          std::string(kVisionStart) + std::string(kImagePad) + std::string(kVisionEnd),
                          tag + "/image", false);
                if (out_images) {
                    out_images->push_back(extract_image_from_part(part, allow_local_files, max_local_image_bytes));
                }
            } else if (ptype == "video" || ptype == "video_url") {
                append_sp(segs,
                          std::string(kVisionStart) + std::string(kVideoPad) + std::string(kVisionEnd),
                          tag + "/video", false);
            } else if (ptype == "audio" || ptype == "audio_url") {
                append_sp(segs,
                          std::string(kAudioStart) + std::string(kAudioPad) + std::string(kAudioEnd),
                          tag + "/audio", false);
            } else {
                throw std::invalid_argument("unsupported content part type: '" + ptype + "'");
            }
        }
        return;
    }
    append_dt(segs, as_text_python(*content), tag, trainable);
}

void render_tools_block(std::vector<EncodeSegment>& segs, const std::vector<JsonValue>& tools_norm) {
    append_sp(
        segs,
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n",
        "tools/prose", false);
    for (const auto& t : tools_norm) {
        append_dt(segs, dump_json_python(t), "tools/schema", false);
        append_sp(segs, "\n", "tools/sep", false);
    }
    append_sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        "tools/prose2", false);
    append_sp(segs, std::string(kToolCallOpen) + "\n", "tools/ex", false);
    append_dt(
        segs,
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n",
        "tools/ex", false);
    append_sp(segs, std::string(kToolCallClose), "tools/ex", false);
}

std::vector<std::pair<std::string, JsonValue>> normalize_arguments(
    const JsonValue* arguments,
    bool strict_arguments
) {
    std::vector<std::pair<std::string, JsonValue>> pairs;
    if (!arguments || arguments->is_null()) {
        return pairs;
    }
    JsonValue parsed_storage;
    const JsonValue* effective = arguments;
    if (arguments->is_string()) {
        std::string s = utf8_strip(arguments->as_string());
        if (s.empty()) return pairs;
        try {
            parsed_storage = JsonValue::parse(s);
            effective = &parsed_storage;
        } catch (const std::exception&) {
            if (strict_arguments) {
                throw std::invalid_argument("tool arguments not valid JSON: " + arguments->as_string());
            }
            pairs.emplace_back("", *arguments);
            return pairs;
        }
    }
    if (effective->is_object()) {
        for (const auto& [k, v] : effective->as_object()) {
            pairs.emplace_back(k, v);
        }
        return pairs;
    }
    if (effective->is_array()) {
        for (const auto& item : effective->as_array()) {
            if (item.is_object()) {
                for (const auto& [k, v] : item.as_object()) {
                    pairs.emplace_back(k, v);
                }
            } else if (strict_arguments) {
                throw std::invalid_argument("list argument element must be object");
            }
        }
        return pairs;
    }
    if (strict_arguments) {
        throw std::invalid_argument("unsupported tool arguments type");
    }
    pairs.emplace_back("", *effective);
    return pairs;
}

void append_tool_call_segments(
    std::vector<EncodeSegment>& segs,
    const JsonValue& tc,
    bool trainable,
    bool strict_arguments
) {
    std::string name;
    const JsonValue* arguments = nullptr;
    if (const auto* fn = tc.find("function"); fn && fn->is_object()) {
        if (const auto* n = fn->find("name"); n && n->is_string()) name = n->as_string();
        arguments = fn->find("arguments");
    } else {
        if (const auto* n = tc.find("name"); n && n->is_string()) name = n->as_string();
        arguments = tc.find("arguments");
    }

    auto pairs = normalize_arguments(arguments, strict_arguments);
    std::string body;
    body.reserve(64 + name.size() + pairs.size() * 48);
    body += "<function=";
    body += name;
    body += ">\n";
    for (const auto& [k, v] : pairs) {
        body += "<parameter=";
        body += k;
        body += ">\n";
        body += as_text_python(v);
        body += "\n</parameter>\n";
    }
    body += "</function>\n";

    segs.push_back(EncodeSegment{std::string(kToolCallOpen) + "\n", true, trainable, "tc/open"});
    segs.push_back(EncodeSegment{std::move(body), false, trainable, "tc/body"});
    segs.push_back(EncodeSegment{std::string(kToolCallClose), true, trainable, "tc/close"});
}

void render_system(
    std::vector<EncodeSegment>& segs,
    const JsonValue& m,
    const std::vector<JsonValue>* tools_norm,
    std::vector<ExtractedImage>* out_images,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    append_sp(segs, std::string(kImStart) + "system\n", "sys/role", false);
    std::vector<EncodeSegment> content_segs;
    render_content(content_segs, m.find("content"), "sys/content", false, out_images,
                   allow_local_files, max_local_image_bytes);
    bool has_text = false;
    for (const auto& s : content_segs) {
        if (!s.text.empty()) {
            has_text = true;
            break;
        }
    }
    for (auto& s : content_segs) {
        segs.push_back(std::move(s));
    }
    if (tools_norm && !tools_norm->empty()) {
        if (has_text) {
            append_sp(segs, "\n\n", "sys/sep", false);
        }
        render_tools_block(segs, *tools_norm);
    }
    append_sp(segs, std::string(kImEnd) + "\n", "sys/role", false);
}

void render_user(
    std::vector<EncodeSegment>& segs,
    const JsonValue& m,
    std::vector<ExtractedImage>* out_images,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    append_sp(segs, std::string(kImStart) + "user\n", "user/role", false);
    render_content(segs, m.find("content"), "user/content", false, out_images,
                   allow_local_files, max_local_image_bytes);
    append_sp(segs, std::string(kImEnd) + "\n", "user/role", false);
}

void render_tool(
    std::vector<EncodeSegment>& segs,
    const JsonValue& m,
    std::vector<ExtractedImage>* out_images,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    append_sp(segs, std::string(kImStart) + "tool\n", "tool/role", false);
    render_content(segs, m.find("content"), "tool/content", false, out_images,
                   allow_local_files, max_local_image_bytes);
    append_sp(segs, "\n" + std::string(kImEnd) + "\n", "tool/role", false);
}

void render_assistant(
    std::vector<EncodeSegment>& segs,
    const JsonValue& m,
    bool thinking_off,
    bool strict_arguments,
    std::vector<ExtractedImage>* out_images,
    bool allow_local_files,
    size_t max_local_image_bytes
) {
    append_sp(segs, std::string(kImStart) + "assistant\n", "asst/role", false);

    std::vector<EncodeSegment> content_block;
    render_content(content_block, m.find("content"), "asst/content", true, out_images,
                   allow_local_files, max_local_image_bytes);

    // Canonicalize outer data-text boundaries only, stopping at first control/media segment.
    for (auto& seg : content_block) {
        if (seg.text.empty()) continue;
        if (seg.allow_special) break;
        seg.text = utf8_lstrip(seg.text);
        if (!seg.text.empty()) break;
    }
    for (auto it = content_block.rbegin(); it != content_block.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->allow_special) break;
        it->text = utf8_rstrip(it->text);
        if (!it->text.empty()) break;
    }

    std::string reasoning_text = utf8_strip(reasoning_to_text(m.find("reasoning_content")));
    append_sp(segs, std::string(kThinkOpen), "asst/think", false);
    append_dt(segs, reasoning_text, "asst/think", true);
    append_sp(segs, std::string(kThinkClose), "asst/think",
              !(thinking_off && reasoning_text.empty()));

    for (auto& seg : content_block) {
        segs.push_back(std::move(seg));
    }

    if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
        for (const auto& tc : tcs->as_array()) {
            if (tc.is_object()) {
                append_tool_call_segments(segs, tc, true, strict_arguments);
            }
        }
    }

    append_sp(segs, std::string(kImEnd), "asst/role", true);
    append_sp(segs, "\n", "asst/role", false);
}

// ============================================================================
// Exact Port of qwen4_detector.py (XML Tool Call & Schema Decoder)
// ============================================================================

std::optional<std::string> schema_type(const JsonValue* schema) {
    if (!schema || !schema->is_object()) return std::nullopt;

    if (const auto* direct = schema->find("type")) {
        if (direct->is_string()) {
            return to_lower_ascii(direct->as_string());
        }
        if (direct->is_array()) {
            for (const auto& item : direct->as_array()) {
                std::string s = to_lower_ascii(python_str_scalar(item));
                if (s != "null") return s;
            }
            return std::string("null");
        }
    }

    for (std::string_view union_key : {"anyOf", "oneOf"}) {
        if (const auto* choices = schema->find(union_key); choices && choices->is_array()) {
            for (const auto& choice : choices->as_array()) {
                auto t = schema_type(&choice);
                if (t.has_value() && !t->empty() && *t != "null") {
                    return t;
                }
            }
            return std::nullopt;
        }
    }

    if (schema->find("properties") != nullptr) return std::string("object");
    if (schema->find("items") != nullptr) return std::string("array");

    if (const auto* en = schema->find("enum"); en && en->is_array()) {
        std::vector<const JsonValue*> values;
        for (const auto& item : en->as_array()) {
            if (!item.is_null()) values.push_back(&item);
        }
        if (values.empty()) return std::string("null");
        bool all_str = true, all_bool = true, all_int = true, all_num = true;
        for (const auto* v : values) {
            if (!v->is_string()) all_str = false;
            if (!v->is_bool()) all_bool = false;
            if (!v->is_int()) all_int = false;
            if (!v->is_number()) all_num = false;
        }
        if (all_str) return std::string("string");
        if (all_bool) return std::string("boolean");
        if (all_int) return std::string("integer");
        if (all_num) return std::string("number");
    }

    return std::nullopt;
}

const JsonValue* find_function_properties(
    std::string_view function_name,
    const std::vector<JsonValue>& tools
) {
    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        const JsonValue* fn = nullptr;
        const auto* ty = tool.find("type");
        const auto* wrapped_fn = tool.find("function");
        if (wrapped_fn && wrapped_fn->is_object()) {
            if (ty && (!ty->is_string() || ty->as_string() != "function")) continue;
            fn = wrapped_fn;
        } else {
            if (ty && (!ty->is_string() || ty->as_string() != "function")) continue;
            fn = &tool;
        }
        const auto* name = fn->find("name");
        if (!name || !name->is_string() || name->as_string() != function_name) continue;
        const auto* params = fn->find("parameters");
        if (!params || !params->is_object()) return nullptr;
        const auto* props = params->find("properties");
        if (props && props->is_object()) return props;
        return nullptr;
    }
    return nullptr;
}

// Match exact newline sequence (\r\n or \n) at pos; returns new pos or npos if mismatch.
size_t match_eol(std::string_view s, size_t pos) noexcept {
    if (pos < s.size() && s[pos] == '\n') return pos + 1;
    if (pos + 1 < s.size() && s[pos] == '\r' && s[pos + 1] == '\n') return pos + 2;
    return std::string_view::npos;
}

JsonValue decode_tool_call_body(
    std::string_view raw_body,
    std::string_view fn_name,
    const std::vector<JsonValue>& tools
) {
    // Normalize \r\n -> \n in body
    std::string body;
    body.reserve(raw_body.size());
    for (size_t i = 0; i < raw_body.size(); ++i) {
        if (raw_body[i] == '\r' && i + 1 < raw_body.size() && raw_body[i + 1] == '\n') {
            continue;
        }
        body.push_back(raw_body[i]);
    }

    const JsonValue* prop_schemas = find_function_properties(fn_name, tools);
    JsonValue args = JsonValue::object();

    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamOpenNl = "\n<parameter=";
    constexpr std::string_view kParamClose = "\n</parameter>";
    constexpr std::string_view kParamCloseBare = "</parameter>";

    size_t cur = 0;
    while (cur < body.size()) {
        size_t key_start = std::string::npos;
        if (cur == 0 && std::string_view(body).starts_with(kParamOpen)) {
            key_start = kParamOpen.size();
        } else {
            size_t found = body.find(kParamOpenNl, cur);
            if (found == std::string::npos) break;
            key_start = found + kParamOpenNl.size();
        }

        size_t key_end = body.find(">\n", key_start);
        if (key_end == std::string::npos) break;
        std::string key = body.substr(key_start, key_end - key_start);
        size_t val_start = key_end + 2;

        std::string_view val_raw;
        std::string_view rem_after_key = std::string_view(body).substr(val_start);
        if (rem_after_key.starts_with(kParamCloseBare) &&
            (rem_after_key.size() == kParamCloseBare.size() ||
             rem_after_key[kParamCloseBare.size()] == '\n')) {
            val_raw = std::string_view{};
            cur = val_start + kParamCloseBare.size();
        } else {
            size_t val_end = body.find(kParamClose, val_start);
            if (val_end == std::string::npos) break;
            val_raw = std::string_view(body.data() + val_start, val_end - val_start);
            cur = val_end + kParamClose.size();
        }

        const JsonValue* param_schema = prop_schemas ? prop_schemas->find(key) : nullptr;
        args.set(std::move(key), Qwen4StreamParser::decode_tool_value(val_raw, param_schema));
    }

    return args;
}

size_t partial_suffix_len(std::string_view buf, std::string_view tag) noexcept {
    const size_t max_len = std::min(buf.size(), tag.size() - 1);
    for (size_t sz = max_len; sz > 0; --sz) {
        if (tag.starts_with(buf.substr(buf.size() - sz))) {
            return sz;
        }
    }
    return 0;
}

} // namespace

// ============================================================================
// Public Utilities
// ============================================================================

std::string dump_json_python(const JsonValue& val) {
    std::string out;
    out.reserve(128);
    dump_json_impl(val, out, true);
    return out;
}

std::string dump_json_compact(const JsonValue& val) {
    std::string out;
    out.reserve(128);
    dump_json_impl(val, out, false);
    return out;
}

std::vector<uint8_t> base64_decode(std::string_view input) {
    static constexpr auto kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
        for (int i = 0; i < 26; ++i) t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
        for (int i = 0; i < 10; ++i) t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62; // URL-safe
        t[static_cast<size_t>('_')] = 63; // URL-safe
        return t;
    }();

    std::vector<uint8_t> out;
    out.reserve((input.size() * 3) / 4);
    uint32_t acc = 0;
    int bits = 0;
    bool seen_pad = false;

    for (unsigned char c : input) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            seen_pad = true;
            continue;
        }
        if (seen_pad) {
            throw std::invalid_argument("Invalid base64 data after padding");
        }
        int8_t v = kTable[c];
        if (v < 0) {
            throw std::invalid_argument("Invalid base64 character");
        }
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFFu));
        }
    }
    return out;
}

std::string base64_encode(const uint8_t* data, size_t size) {
    static constexpr char kChars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((size + 2) / 3) * 4);
    size_t i = 0;
    while (i + 3 <= size) {
        uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                     (static_cast<uint32_t>(data[i + 1]) << 8) |
                     static_cast<uint32_t>(data[i + 2]);
        out.push_back(kChars[(n >> 18) & 63u]);
        out.push_back(kChars[(n >> 12) & 63u]);
        out.push_back(kChars[(n >> 6) & 63u]);
        out.push_back(kChars[n & 63u]);
        i += 3;
    }
    if (i < size) {
        uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        if (i + 1 < size) n |= static_cast<uint32_t>(data[i + 1]) << 8;
        out.push_back(kChars[(n >> 18) & 63u]);
        out.push_back(kChars[(n >> 12) & 63u]);
        out.push_back((i + 1 < size) ? kChars[(n >> 6) & 63u] : '=');
        out.push_back('=');
    }
    return out;
}

bool is_valid_utf8(std::string_view s) noexcept {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(s[i]);
        if (b0 < 0x80u) {
            ++i;
        } else if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0u) != 0x80u) return false;
            i += 2;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            if (b0 == 0xE0u && (b1 < 0xA0u || b1 > 0xBFu)) return false;
            if (b0 == 0xEDu && (b1 < 0x80u || b1 > 0x9Fu)) return false;
            if (b0 != 0xE0u && b0 != 0xEDu && (b1 & 0xC0u) != 0x80u) return false;
            if ((b2 & 0xC0u) != 0x80u) return false;
            i += 3;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3 >= n) return false;
            const unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            const unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
            const unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
            if (b0 == 0xF0u && (b1 < 0x90u || b1 > 0xBFu)) return false;
            if (b0 == 0xF4u && (b1 < 0x80u || b1 > 0x8Fu)) return false;
            if (b0 != 0xF0u && b0 != 0xF4u && (b1 & 0xC0u) != 0x80u) return false;
            if ((b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return false;
            i += 4;
        } else {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Qwen4ChatRenderer
// ============================================================================

std::string Qwen4ChatRenderer::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::optional<std::string>& reasoning_effort
) {
    if (reasoning_effort.has_value()) {
        const auto& e = *reasoning_effort;
        if (e != "xhigh" && e != "high" && e != "low" && e != "off") {
            throw std::invalid_argument(
                "unsupported reasoning_effort value: '" + e +
                "', expected one of ('xhigh', 'high', 'low', 'off')");
        }
    }

    if (!enable_thinking.has_value()) {
        return reasoning_effort.value_or("high");
    }
    if (*enable_thinking == false) {
        if (!reasoning_effort.has_value() || *reasoning_effort == "off") {
            return "off";
        }
        throw std::invalid_argument(
            "conflict thinking settings: enable_thinking=false reasoning_effort='" +
            *reasoning_effort + "'");
    }
    // *enable_thinking == true
    if (!reasoning_effort.has_value()) {
        return "high";
    }
    if (*reasoning_effort == "off") {
        throw std::invalid_argument(
            "conflict thinking settings: enable_thinking=true reasoning_effort='off'");
    }
    return *reasoning_effort;
}

std::vector<JsonValue> Qwen4ChatRenderer::normalize_messages(
    const std::vector<JsonValue>& messages,
    bool preserve_thinking,
    bool reorder_tool_results
) {
    std::vector<JsonValue> msgs = messages;
    for (auto& m : msgs) {
        if (!m.is_object()) {
            throw std::invalid_argument("each message must be a JSON object");
        }
        const auto* r = m.find("role");
        if (!r || !r->is_string()) {
            throw std::invalid_argument("message missing string 'role'");
        }
        std::string role = r->as_string();
        if (role == "developer") {
            role = "system";
            m.set("role", JsonValue("system"));
        }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument(
                "unsupported message role: '" + role +
                "', expected ('system', 'user', 'assistant', 'tool')");
        }
        if (m.find("reasoning_content") == nullptr) {
            if (const auto* reasoning = m.find("reasoning")) {
                JsonValue copied = *reasoning;
                m.set("reasoning_content", std::move(copied));
                erase_json_key(m, "reasoning");
            }
        }
    }

    if (!preserve_thinking) {
        int64_t last_user = -1;
        for (int64_t i = static_cast<int64_t>(msgs.size()) - 1; i >= 0; --i) {
            const auto* r = msgs[static_cast<size_t>(i)].find("role");
            if (r && r->is_string() && r->as_string() == "user") {
                last_user = i;
                break;
            }
        }
        for (int64_t i = 0; i < last_user; ++i) {
            auto& m = msgs[static_cast<size_t>(i)];
            const auto* r = m.find("role");
            if (r && r->is_string() && r->as_string() == "assistant") {
                m.set("reasoning_content", JsonValue::array());
            }
        }
    }

    if (reorder_tool_results) {
        msgs = reorder_tool_results_impl(msgs);
    }
    return msgs;
}

std::vector<EncodeSegment> Qwen4ChatRenderer::encode(
    const ChatTemplateRequest& req,
    std::vector<ExtractedImage>* out_images
) {
    if (out_images) out_images->clear();

    const std::string effort = normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort);
    std::vector<JsonValue> msgs = normalize_messages(
        req.messages, req.preserve_thinking, req.reorder_tool_results);
    std::vector<JsonValue> tools_norm = normalize_tools_impl(req.tools);

    // Insert leading system turn with reasoning effort instruction (exact match to encoding_qwen4.py).
    {
        JsonValue effort_msg = JsonValue::object();
        effort_msg.set("role", JsonValue("system"));
        effort_msg.set("content", JsonValue("Reasoning effort is set to " + effort + "."));
        msgs.insert(msgs.begin(), std::move(effort_msg));
    }

    // Decide where tools go, synthesizing a leading system turn if needed.
    std::optional<size_t> tools_target;
    if (!tools_norm.empty()) {
        if (!msgs.empty()) {
            const auto* r0 = msgs[0].find("role");
            if (r0 && r0->is_string() && r0->as_string() == "system") {
                tools_target = 0;
            }
        }
        if (!tools_target.has_value()) {
            JsonValue sys_msg = JsonValue::object();
            sys_msg.set("role", JsonValue("system"));
            sys_msg.set("content", JsonValue(""));
            msgs.insert(msgs.begin(), std::move(sys_msg));
            tools_target = 0;
        }
    }

    std::vector<EncodeSegment> segs;
    segs.reserve(msgs.size() * 4 + 4);
    const bool thinking_off = (effort == "off");

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string& role = m.at("role").as_string();
        if (role == "system") {
            const auto* tptr = (tools_target.has_value() && *tools_target == i) ? &tools_norm : nullptr;
            render_system(segs, m, tptr, out_images, req.allow_local_file_images, req.max_local_image_bytes);
        } else if (role == "user") {
            render_user(segs, m, out_images, req.allow_local_file_images, req.max_local_image_bytes);
        } else if (role == "assistant") {
            render_assistant(segs, m, thinking_off, req.strict_arguments, out_images,
                             req.allow_local_file_images, req.max_local_image_bytes);
        } else if (role == "tool") {
            render_tool(segs, m, out_images, req.allow_local_file_images, req.max_local_image_bytes);
        } else {
            throw std::invalid_argument("unsupported message role: '" + role + "'");
        }
    }

    if (req.add_generation_prompt) {
        append_sp(segs, std::string(kImStart) + "assistant\n", "gen", false);
        append_sp(segs, std::string(kThinkOpen), "gen", false);
        if (thinking_off || req.force_empty_think) {
            append_sp(segs, std::string(kThinkClose), "gen", false);
        }
    }

    return segs;
}

std::string Qwen4ChatRenderer::render_string(
    const ChatTemplateRequest& req,
    std::vector<ExtractedImage>* out_images
) {
    auto segs = encode(req, out_images);
    size_t total = 0;
    for (const auto& s : segs) total += s.text.size();
    std::string out;
    out.reserve(total);
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<int32_t> Qwen4ChatRenderer::to_tokens(
    const Qwen4Tokenizer& tokenizer,
    const std::vector<EncodeSegment>& segments
) {
    std::vector<int32_t> ids;
    for (const auto& seg : segments) {
        if (seg.text.empty()) continue;
        auto seg_ids = tokenizer.encode(seg.text, seg.allow_special);
        ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
    }
    return ids;
}

RenderedTokens Qwen4ChatRenderer::render_tokens(
    const Qwen4Tokenizer& tokenizer,
    const ChatTemplateRequest& req
) {
    RenderedTokens result;
    result.effective_reasoning_effort = normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort);
    auto segs = encode(req, &result.extracted_images);
    result.token_ids = to_tokens(tokenizer, segs);
    return result;
}

// ============================================================================
// BailingChatRenderer (exact C++20 port of Edge0 / BailingMoeV3 chat_template.jinja)
// ============================================================================

namespace {

std::string strip_leading_newlines(std::string_view s) {
    size_t i = 0;
    while (i < s.size() && s[i] == '\n') ++i;
    return std::string(s.substr(i));
}

std::string strip_trailing_newlines(std::string_view s) {
    size_t e = s.size();
    while (e > 0 && s[e - 1] == '\n') --e;
    return std::string(s.substr(0, e));
}

std::string strip_both_newlines(std::string_view s) {
    return strip_trailing_newlines(strip_leading_newlines(s));
}

std::string extract_plain_content(const JsonValue& msg) {
    const auto* cv = msg.find("content");
    if (!cv || cv->is_null()) return {};
    if (cv->is_string()) return cv->as_string();
    if (cv->is_array()) {
        std::string out;
        for (const auto& part : cv->as_array()) {
            if (part.is_object()) {
                if (const auto* t = part.find("text"); t && t->is_string()) {
                    out += t->as_string();
                }
            } else if (part.is_string()) {
                out += part.as_string();
            }
        }
        return out;
    }
    return {};
}

JsonValue decode_bailing_tool_body(
    std::string_view body,
    std::string_view fn_name,
    const std::vector<JsonValue>& tools
) {
    constexpr std::string_view kKeyOpen = "<arg_key>";
    constexpr std::string_view kKeyClose = "</arg_key>";
    constexpr std::string_view kValOpen = "<arg_value>";
    constexpr std::string_view kValClose = "</arg_value>";

    const JsonValue* props_obj = find_function_properties(fn_name, tools);
    JsonValue args = JsonValue::object();
    size_t pos = 0;
    while (pos < body.size()) {
        size_t ko = body.find(kKeyOpen, pos);
        if (ko == std::string_view::npos) break;
        size_t kc = body.find(kKeyClose, ko + kKeyOpen.size());
        if (kc == std::string_view::npos) break;
        std::string key = utf8_strip(body.substr(ko + kKeyOpen.size(), kc - (ko + kKeyOpen.size())));
        size_t vo = body.find(kValOpen, kc + kKeyClose.size());
        if (vo == std::string_view::npos) break;
        size_t vc = body.find(kValClose, vo + kValOpen.size());
        if (vc == std::string_view::npos) break;
        std::string_view val_raw = body.substr(vo + kValOpen.size(), vc - (vo + kValOpen.size()));
        const JsonValue* param_schema = props_obj ? props_obj->find(key) : nullptr;
        args.set(std::move(key), Qwen4StreamParser::decode_tool_value(val_raw, param_schema));
        pos = vc + kValClose.size();
    }
    return args;
}

} // namespace

std::vector<EncodeSegment> BailingChatRenderer::encode(const ChatTemplateRequest& req) {
    const std::string effort = Qwen4ChatRenderer::normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort);
    const std::string thinking_option = (effort == "off") ? "off" : "on";
    const bool preserved_thinking = req.preserve_thinking;

    // Normalize developer -> system
    std::vector<JsonValue> msgs = req.messages;
    for (auto& m : msgs) {
        if (!m.is_object()) throw std::invalid_argument("each message must be a JSON object");
        const auto* r = m.find("role");
        if (!r || !r->is_string()) throw std::invalid_argument("message missing string 'role'");
        if (r->as_string() == "developer") m.set("role", JsonValue("system"));
        if (m.find("reasoning_content") == nullptr) {
            if (const auto* reasoning = m.find("reasoning")) {
                m.set("reasoning_content", *reasoning);
            }
        }
    }

    std::vector<EncodeSegment> segs;
    segs.reserve(msgs.size() * 4 + 8);

    auto push_sp = [&](std::string s, const char* tag) {
        if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), true, false, tag});
    };
    auto push_txt = [&](std::string s, const char* tag) {
        if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), false, false, tag});
    };

    const bool has_first_sys = !msgs.empty() && msgs[0].at("role").as_string() == "system";
    const std::string first_sys_content = has_first_sys ? extract_plain_content(msgs[0]) : std::string{};
    const bool sys_has_explicit_think =
        has_first_sys &&
        (first_sys_content.find("detailed thinking on") != std::string::npos ||
         first_sys_content.find("detailed thinking off") != std::string::npos);

    // System turn (exact match to chat_template.jinja lines 19-46)
    push_sp("<role>SYSTEM</role>", "sys");
    if (!req.tools.empty()) {
        if (has_first_sys) {
            push_txt(first_sys_content + "\n", "sys");
        }
        std::string tools_block =
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
        for (const auto& tool : req.tools) {
            tools_block += "\n";
            tools_block += dump_json_compact(tool);
        }
        tools_block +=
            "\n</tools>\n\nIf none of the functions can be used, point it out. "
            "If the given question lacks the parameters required by the function, also point it out.\n"
            "If you need to use a function, for each function call, output the function name and "
            "arguments within the following XML format:\n"
            "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n"
            "<arg_value>{arg-value-1}</arg_value>\n<arg_key>{arg-key-2}</arg_key>\n"
            "<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n";
        push_txt(std::move(tools_block), "sys");
        if (!sys_has_explicit_think) {
            push_txt("detailed thinking " + thinking_option, "sys");
        }
        push_sp("<|role_end|>", "sys");
    } else {
        if (has_first_sys) {
            if (sys_has_explicit_think) {
                push_txt(first_sys_content, "sys");
            } else {
                push_txt(first_sys_content + "\ndetailed thinking " + thinking_option, "sys");
            }
            push_sp("<|role_end|>", "sys");
        } else {
            push_txt("detailed thinking " + thinking_option, "sys");
            push_sp("<|role_end|>", "sys");
        }
    }

    // Find last_query_index (exact match to chat_template.jinja lines 47-54)
    int64_t last_query_index = static_cast<int64_t>(msgs.size()) - 1;
    for (int64_t i = static_cast<int64_t>(msgs.size()) - 1; i >= 0; --i) {
        const auto& m = msgs[static_cast<size_t>(i)];
        if (m.at("role").as_string() == "user") {
            const std::string c = extract_plain_content(m);
            const bool is_tool_resp = c.starts_with("<tool_response>") && c.ends_with("</tool_response>");
            if (!is_tool_resp) {
                last_query_index = i;
                break;
            }
        }
    }

    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        const std::string& role = m.at("role").as_string();
        std::string content = extract_plain_content(m);

        if (role == "user") {
            push_sp("<role>HUMAN</role>", "user");
            push_txt(std::move(content), "user");
            push_sp("<|role_end|>", "user");
        } else if (role == "system" && i != 0) {
            push_sp("<role>SYSTEM</role>", "sys");
            push_txt(std::move(content), "sys");
            push_sp("<|role_end|>", "sys");
        } else if (role == "assistant") {
            std::string reasoning;
            if (const auto* rc = m.find("reasoning_content"); rc && rc->is_string() && !rc->as_string().empty()) {
                reasoning = rc->as_string();
            } else {
                const size_t close_pos = content.find("</think>");
                if (close_pos != std::string::npos) {
                    std::string before = strip_trailing_newlines(std::string_view(content).substr(0, close_pos));
                    const size_t open_pos = before.rfind("<think>");
                    if (open_pos != std::string::npos) {
                        reasoning = strip_leading_newlines(std::string_view(before).substr(open_pos + 7));
                    } else {
                        reasoning = strip_leading_newlines(before);
                    }
                    content = strip_leading_newlines(std::string_view(content).substr(close_pos + 8));
                }
            }

            push_sp("<role>ASSISTANT</role>", "asst");
            if ((preserved_thinking || static_cast<int64_t>(i) > last_query_index) && !reasoning.empty()) {
                push_sp("\n<think>", "asst");
                push_txt(strip_both_newlines(reasoning), "asst");
                push_sp("</think>", "asst");
                push_txt(strip_leading_newlines(content), "asst");
            } else {
                push_sp("\n<think></think>", "asst");
                push_txt(content, "asst");
            }

            if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array() && !tcs->as_array().empty()) {
                const auto& arr = tcs->as_array();
                for (size_t j = 0; j < arr.size(); ++j) {
                    if ((j == 0 && !content.empty()) || j > 0) {
                        push_txt("\n", "asst");
                    }
                    const JsonValue* tc = &arr[j];
                    if (const auto* fn = tc->find("function"); fn && fn->is_object()) tc = fn;
                    const std::string name = tc->at("name").as_string();
                    push_sp("<tool_call>", "asst");
                    push_txt(name, "asst");
                    push_txt("\n", "asst");

                    JsonValue args_obj = JsonValue::object();
                    if (const auto* av = tc->find("arguments")) {
                        if (av->is_object()) {
                            args_obj = *av;
                        } else if (av->is_string() && !av->as_string().empty()) {
                            try { args_obj = JsonValue::parse(av->as_string()); } catch (...) {}
                        }
                    }
                    if (args_obj.is_object()) {
                        for (const auto& [ak, av] : args_obj.as_object()) {
                            push_sp("<arg_key>", "asst");
                            push_txt(ak, "asst");
                            push_sp("</arg_key>", "asst");
                            push_sp("\n<arg_value>", "asst");
                            if (av.is_string()) push_txt(av.as_string(), "asst");
                            else push_txt(dump_json_compact(av), "asst");
                            push_sp("</arg_value>", "asst");
                        }
                    }
                    push_sp("\n</tool_call>", "asst");
                }
            }
            push_sp("<|role_end|>", "asst");
        } else if (role == "tool") {
            const bool prev_is_tool = (i > 0 && msgs[i - 1].at("role").as_string() == "tool");
            const bool next_is_tool = (i + 1 < msgs.size() && msgs[i + 1].at("role").as_string() == "tool");
            if (!prev_is_tool) {
                push_sp("<role>OBSERVATION</role>", "tool");
            }
            push_sp("\n<tool_response>\n", "tool");
            push_txt(std::move(content), "tool");
            push_sp("\n</tool_response>", "tool");
            if (!next_is_tool) {
                push_sp("<|role_end|>", "tool");
            }
        }
    }

    if (req.add_generation_prompt) {
        push_sp("<role>ASSISTANT</role>", "gen");
        if (thinking_option == "on" && !req.force_empty_think) {
            push_sp("\n<think>", "gen");
        } else {
            push_sp("\n<think></think>", "gen");
        }
    }

    return segs;
}

std::string BailingChatRenderer::render_string(const ChatTemplateRequest& req) {
    auto segs = encode(req);
    std::string out;
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<int32_t> BailingChatRenderer::to_tokens(
    const BailingTokenizer& tokenizer,
    const std::vector<EncodeSegment>& segments
) {
    std::vector<int32_t> ids;
    for (const auto& seg : segments) {
        if (seg.text.empty()) continue;
        auto seg_ids = tokenizer.encode(seg.text, seg.allow_special);
        ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
    }
    return ids;
}

RenderedTokens BailingChatRenderer::render_tokens(
    const BailingTokenizer& tokenizer,
    const ChatTemplateRequest& req
) {
    RenderedTokens result;
    result.effective_reasoning_effort = Qwen4ChatRenderer::normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort);
    auto segs = encode(req);
    result.token_ids = to_tokens(tokenizer, segs);
    return result;
}

// ============================================================================
// Dory2ChatRenderer (exact C++20 port of NVIDIA Dory 2.0 chat_template.jinja)
// ============================================================================

namespace {

void dory2_python_repr_string(std::string& out, std::string_view s) {
    const bool has_single = (s.find('\'') != std::string_view::npos);
    const bool has_double = (s.find('"') != std::string_view::npos);
    const char quote = (has_single && !has_double) ? '"' : '\'';
    out.push_back(quote);
    for (unsigned char c : s) {
        if (c == '\\') {
            out += "\\\\";
        } else if (static_cast<char>(c) == quote) {
            out.push_back('\\');
            out.push_back(quote);
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c == '\t') {
            out += "\\t";
        } else if (c < 0x20u || c == 0x7Fu) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\x%02x", static_cast<unsigned>(c));
            out += buf;
        } else {
            out.push_back(static_cast<char>(c));
        }
    }
    out.push_back(quote);
}

void dory2_python_repr(const JsonValue& v, std::string& out) {
    if (v.is_string()) {
        dory2_python_repr_string(out, v.as_string());
        return;
    }
    if (v.is_int()) {
        out += std::to_string(v.as_int());
        return;
    }
    if (v.is_bool()) {
        out += v.as_bool() ? "True" : "False";
        return;
    }
    if (v.is_double()) {
        format_double_python(out, v.as_double(), true);
        return;
    }
    if (v.is_null()) {
        out += "None";
        return;
    }
    if (v.is_array()) {
        const auto& a = v.as_array();
        out.push_back('[');
        for (size_t i = 0; i < a.size(); ++i) {
            if (i > 0) out += ", ";
            dory2_python_repr(a[i], out);
        }
        out.push_back(']');
        return;
    }
    if (v.is_object()) {
        const auto& o = v.as_object();
        out.push_back('{');
        for (size_t i = 0; i < o.size(); ++i) {
            if (i > 0) out += ", ";
            dory2_python_repr_string(out, o[i].first);
            out += ": ";
            dory2_python_repr(o[i].second, out);
        }
        out.push_back('}');
    }
}

// Matches Jinja2 `| string` filter (Python `str(v)`).
std::string dory2_python_str(const JsonValue& v) {
    if (v.is_string()) return v.as_string();
    std::string out;
    dory2_python_repr(v, out);
    return out;
}

std::string dory2_message_content(const JsonValue& msg) {
    const auto* cv = msg.find("content");
    if (!cv || cv->is_null()) return {};
    if (cv->is_string()) return cv->as_string();
    if (cv->is_array()) {
        std::string out;
        for (const auto& part : cv->as_array()) {
            if (part.is_object()) {
                if (const auto* t = part.find("text"); t && t->is_string()) {
                    out += t->as_string();
                }
            } else if (part.is_string()) {
                out += part.as_string();
            }
        }
        return out;
    }
    return dory2_python_str(*cv);
}

void dory2_render_extra_keys(
    std::string& out,
    const JsonValue& obj,
    std::initializer_list<std::string_view> handled
) {
    if (!obj.is_object()) return;
    for (const auto& [k, v] : obj.as_object()) {
        bool is_handled = false;
        for (std::string_view hk : handled) {
            if (k == hk) {
                is_handled = true;
                break;
            }
        }
        if (is_handled) continue;
        out += "\n<";
        out += k;
        out.push_back('>');
        if (v.is_object() || v.is_array()) {
            out += dump_json_python(v);
        } else {
            out += dory2_python_str(v);
        }
        out += "</";
        out += k;
        out.push_back('>');
    }
}

void dory2_push_sp(std::vector<EncodeSegment>& segs, std::string_view s, const char* tag) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::string(s), true, false, tag});
}

void dory2_push_dt(std::vector<EncodeSegment>& segs, std::string s, const char* tag) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), false, false, tag});
}

// Emit assistant text splitting ONLY exact `<think>` and `</think>` delimiters into
// allow_special=true segments while keeping all other text allow_special=false.
// Strictly O(N): caches next `<think>` and `</think>` positions so each byte is scanned at most once per tag.
void dory2_emit_with_think_tags(
    std::vector<EncodeSegment>& segs,
    std::string_view text,
    const char* tag
) {
    size_t pos = 0;
    const size_t n = text.size();
    size_t open_p = text.find(kThinkOpen, 0);
    size_t close_p = text.find(kThinkClose, 0);
    while (pos < n) {
        if (open_p != std::string_view::npos && open_p < pos) {
            open_p = text.find(kThinkOpen, pos);
        }
        if (close_p != std::string_view::npos && close_p < pos) {
            close_p = text.find(kThinkClose, pos);
        }
        size_t hit = std::string_view::npos;
        std::string_view hit_tag;
        if (open_p != std::string_view::npos &&
            (close_p == std::string_view::npos || open_p < close_p)) {
            hit = open_p;
            hit_tag = kThinkOpen;
        } else if (close_p != std::string_view::npos) {
            hit = close_p;
            hit_tag = kThinkClose;
        }
        if (hit == std::string_view::npos) {
            dory2_push_dt(segs, std::string(text.substr(pos)), tag);
            break;
        }
        if (hit > pos) {
            dory2_push_dt(segs, std::string(text.substr(pos, hit - pos)), tag);
        }
        dory2_push_sp(segs, hit_tag, "asst/think");
        pos = hit + hit_tag.size();
    }
}

bool dory2_is_safe_tool_identifier(std::string_view s) noexcept {
    if (s.empty() || s.size() > 128u) return false;
    for (unsigned char c : s) {
        const bool ok =
            (c >= 'A' && c <= 'Z') ||
            (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') ||
            c == '_' || c == '.' || c == '-' || c == ':';
        if (!ok) return false;
    }
    return true;
}

} // namespace

// Explicit documented precedence for `medium_effort_override`:
//   1. Validate `(enable_thinking, reasoning_effort)` first (conflicting pairs throw std::invalid_argument).
//   2. If `medium_effort_override` is provided, it takes explicit precedence over the medium_effort flag
//      derived from `reasoning_effort`, AND reconciles `effective_reasoning_effort` so reported effort
//      always matches the rendered prompt:
//        - When `enable_thinking == true`:
//            * `medium_effort_override == true`  -> `medium_effort = true`,  `effective_reasoning_effort = "medium"`
//              (prompt appends "\n\n{reasoning effort: efficient}" to last user turn).
//            * `medium_effort_override == false` -> `medium_effort = false`, and if derived effort was `"medium"`
//              it is normalized to `"high"` (prompt omits the efficient suffix; non-medium `"low"`/`"high"`/`"xhigh"`
//              are preserved).
//        - When `enable_thinking == false`:
//            * `medium_effort = *medium_effort_override` (preserving exact Jinja2 template parity when callers pass
//              `enable_thinking=false, medium_effort=true`), while `effective_reasoning_effort` remains `"off"`
//              because thinking is disabled (`<think></think>`).
Dory2ThinkingControls Dory2ChatRenderer::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::optional<std::string>& reasoning_effort,
    std::optional<bool> medium_effort_override
) {
    bool has_effort = reasoning_effort.has_value();
    bool effort_is_off = false;
    bool effort_is_medium = false;
    std::string canonical = "high";

    if (has_effort) {
        const std::string& e = *reasoning_effort;
        if (e == "off" || e == "none") {
            effort_is_off = true;
            canonical = "off";
        } else if (e == "medium" || e == "efficient") {
            effort_is_medium = true;
            canonical = "medium";
        } else if (e == "high" || e == "max" || e == "on") {
            canonical = "high";
        } else if (e == "xhigh") {
            canonical = "xhigh";
        } else if (e == "low") {
            canonical = "low";
        } else {
            throw std::invalid_argument(
                "unsupported Dory2 reasoning_effort value: '" + e +
                "', expected one of ('off', 'none', 'low', 'medium', 'efficient', 'high', 'max', 'on', 'xhigh')");
        }
    }

    Dory2ThinkingControls ctrl;
    if (!enable_thinking.has_value()) {
        ctrl.enable_thinking = has_effort ? !effort_is_off : true;
        ctrl.medium_effort = has_effort ? effort_is_medium : false;
        ctrl.effective_reasoning_effort = canonical;
    } else if (*enable_thinking == false) {
        if (!has_effort || effort_is_off) {
            ctrl.enable_thinking = false;
            ctrl.medium_effort = false;
            ctrl.effective_reasoning_effort = "off";
        } else {
            throw std::invalid_argument(
                "conflict thinking settings: enable_thinking=false reasoning_effort='" +
                *reasoning_effort + "'");
        }
    } else {
        // *enable_thinking == true
        if (has_effort && effort_is_off) {
            throw std::invalid_argument(
                "conflict thinking settings: enable_thinking=true reasoning_effort='" +
                *reasoning_effort + "'");
        }
        ctrl.enable_thinking = true;
        ctrl.medium_effort = has_effort ? effort_is_medium : false;
        ctrl.effective_reasoning_effort = canonical;
    }

    if (medium_effort_override.has_value()) {
        ctrl.medium_effort = *medium_effort_override;
        if (ctrl.enable_thinking) {
            if (ctrl.medium_effort) {
                ctrl.effective_reasoning_effort = "medium";
            } else if (ctrl.effective_reasoning_effort == "medium") {
                ctrl.effective_reasoning_effort = "high";
            }
        } else {
            ctrl.effective_reasoning_effort = "off";
        }
    }
    return ctrl;
}

std::vector<EncodeSegment> Dory2ChatRenderer::encode(const ChatTemplateRequest& req) {
    const Dory2ThinkingControls ctrl = normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort, req.medium_effort);
    const bool enable_thinking = ctrl.enable_thinking;
    const bool medium_effort = ctrl.medium_effort;
    const bool truncate_history_thinking = req.truncate_history_thinking.value_or(true);

    std::vector<JsonValue> msgs = req.messages;
    for (auto& m : msgs) {
        if (!m.is_object()) {
            throw std::invalid_argument("each message must be a JSON object");
        }
        const auto* r = m.find("role");
        if (!r || !r->is_string()) {
            throw std::invalid_argument("message missing string 'role'");
        }
        if (r->as_string() == "developer") {
            m.set("role", JsonValue("system"));
        }
        if (m.find("reasoning_content") == nullptr) {
            if (const auto* reasoning = m.find("reasoning")) {
                m.set("reasoning_content", *reasoning);
            }
        }
    }

    // Strip leading system message (exact match to chat_template.jinja lines 22-28)
    std::string system_message;
    size_t loop_start = 0;
    if (!msgs.empty() && msgs[0].at("role").as_string() == "system") {
        system_message = dory2_message_content(msgs[0]);
        loop_start = 1;
    }

    // Compute last_user_idx over loop_messages (AFTER stripping leading system message)
    int64_t last_user_idx = -1;
    for (size_t i = loop_start; i < msgs.size(); ++i) {
        if (msgs[i].at("role").as_string() == "user") {
            last_user_idx = static_cast<int64_t>(i - loop_start);
        }
    }

    std::vector<EncodeSegment> segs;
    segs.reserve(msgs.size() * 6 + 12);

    // Always emit leading system block (matching `system_message is defined` in chat_template.jinja)
    dory2_push_sp(segs, kImStart, "sys/role");
    dory2_push_dt(segs, "system\n", "sys/role");
    dory2_push_dt(segs, system_message, "sys/content");

    if (!req.tools.empty()) {
        if (!system_message.empty()) {
            dory2_push_dt(segs, "\n\n", "sys/sep");
        }
        std::string tools_xml;
        tools_xml.reserve(req.tools.size() * 256 + 256);
        tools_xml += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& raw_tool : req.tools) {
            if (!raw_tool.is_object()) {
                throw std::invalid_argument("unsupported tool spec: expected JSON object");
            }
            const JsonValue* tool_ptr = &raw_tool;
            if (const auto* fn = raw_tool.find("function"); fn && fn->is_object()) {
                tool_ptr = fn;
            }
            const JsonValue& tool = *tool_ptr;

            const auto* nv = tool.find("name");
            if (!nv || !nv->is_string() || !dory2_is_safe_tool_identifier(nv->as_string())) {
                throw std::invalid_argument(
                    "Invalid Dory2 tool function name: must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
            }
            const std::string& fn_name = nv->as_string();
            tools_xml += "\n<function>\n<name>";
            tools_xml += fn_name;
            tools_xml += "</name>";
            if (const auto* desc = tool.find("description")) {
                tools_xml += "\n<description>";
                tools_xml += utf8_strip(dory2_python_str(*desc));
                tools_xml += "</description>";
            }
            tools_xml += "\n<parameters>";
            if (const auto* params = tool.find("parameters"); params && params->is_object()) {
                if (const auto* props = params->find("properties"); props && props->is_object()) {
                    for (const auto& [param_name, param_fields] : props->as_object()) {
                        if (!dory2_is_safe_tool_identifier(param_name)) {
                            throw std::invalid_argument(
                                "Invalid Dory2 tool parameter name in function '" + fn_name +
                                "': must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                        }
                        tools_xml += "\n<parameter>\n<name>";
                        tools_xml += param_name;
                        tools_xml += "</name>";
                        if (param_fields.is_object()) {
                            if (const auto* ptype = param_fields.find("type")) {
                                tools_xml += "\n<type>";
                                tools_xml += dory2_python_str(*ptype);
                                tools_xml += "</type>";
                            }
                            if (const auto* pdesc = param_fields.find("description")) {
                                tools_xml += "\n<description>";
                                tools_xml += utf8_strip(dory2_python_str(*pdesc));
                                tools_xml += "</description>";
                            }
                            if (const auto* penum = param_fields.find("enum")) {
                                tools_xml += "\n<enum>";
                                tools_xml += dump_json_python(*penum);
                                tools_xml += "</enum>";
                            }
                            dory2_render_extra_keys(
                                tools_xml, param_fields, {"name", "type", "description", "enum"});
                        }
                        tools_xml += "\n</parameter>";
                    }
                }
                dory2_render_extra_keys(
                    tools_xml, *params, {"type", "properties", "required"});
                if (const auto* req_val = params->find("required")) {
                    tools_xml += "\n<required>";
                    tools_xml += dump_json_python(*req_val);
                    tools_xml += "</required>";
                }
            }
            tools_xml += "\n</parameters>";
            dory2_render_extra_keys(
                tools_xml, tool, {"type", "name", "description", "parameters"});
            tools_xml += "\n</function>";
        }
        tools_xml +=
            "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n";
        dory2_push_dt(segs, std::move(tools_xml), "tools/schema");

        dory2_push_sp(segs, kToolCallOpen, "tools/ex");
        dory2_push_dt(
            segs,
            "\n<function=example_function_name>\n"
            "<parameter=example_parameter_1>\n"
            "value_1\n"
            "</parameter>\n"
            "<parameter=example_parameter_2>\n"
            "This is the value for the second parameter\n"
            "that can span\n"
            "multiple lines\n"
            "</parameter>\n"
            "</function>\n",
            "tools/ex");
        dory2_push_sp(segs, kToolCallClose, "tools/ex");
        dory2_push_dt(
            segs,
            "\n\n<IMPORTANT>\nReminder:\n"
            "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within ",
            "tools/important");
        dory2_push_sp(segs, kToolCallOpen, "tools/important");
        dory2_push_sp(segs, kToolCallClose, "tools/important");
        dory2_push_dt(
            segs,
            " XML tags\n"
            "- Required parameters MUST be specified\n"
            "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
            "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
            "</IMPORTANT>",
            "tools/important");
    }

    dory2_push_sp(segs, kImEnd, "sys/role");
    dory2_push_dt(segs, "\n", "sys/role");

    // Render loop_messages (exact match to chat_template.jinja lines 97-187)
    for (size_t i = loop_start; i < msgs.size(); ++i) {
        const int64_t idx = static_cast<int64_t>(i - loop_start);
        const auto& m = msgs[i];
        const std::string& role = m.at("role").as_string();

        if (role == "assistant") {
            const auto* rc = m.find("reasoning_content");
            const bool has_rc = (rc && rc->is_string() && !utf8_strip(rc->as_string()).empty());
            const std::string raw_content = dory2_message_content(m);
            std::string content;
            if (has_rc) {
                content = "<think>\n" + rc->as_string() + "</think>" + raw_content;
            } else {
                content = raw_content;
                if (content.find(kThinkOpen) == std::string::npos &&
                    content.find(kThinkClose) == std::string::npos) {
                    content = "<think></think>" + content;
                }
            }

            const auto* tcs = m.find("tool_calls");
            const bool has_tool_calls = (tcs && tcs->is_array() && !tcs->as_array().empty());
            const bool do_truncate = truncate_history_thinking && (idx < last_user_idx);

            dory2_push_sp(segs, kImStart, "asst/role");
            dory2_push_dt(segs, "assistant\n", "asst/role");

            if (has_tool_calls) {
                std::string trimmed = utf8_strip(content);
                if (!trimmed.empty()) {
                    if (!do_truncate) {
                        dory2_emit_with_think_tags(segs, trimmed + "\n", "asst/content");
                    } else {
                        std::string c = content;
                        if (const size_t close_pos = c.rfind(kThinkClose); close_pos != std::string::npos) {
                            c = c.substr(close_pos + kThinkClose.size());
                        } else if (const size_t open_pos = c.find(kThinkOpen); open_pos != std::string::npos) {
                            c = c.substr(0, open_pos);
                        }
                        c = "<think></think>" + c;
                        if (!c.empty()) {
                            dory2_emit_with_think_tags(segs, c + "\n", "asst/content");
                        }
                    }
                } else {
                    dory2_push_sp(segs, kThinkOpen, "asst/think");
                    dory2_push_sp(segs, kThinkClose, "asst/think");
                }

                for (const auto& tc_item : tcs->as_array()) {
                    if (!tc_item.is_object()) continue;
                    const JsonValue* tc = &tc_item;
                    if (const auto* fn = tc->find("function"); fn && fn->is_object()) {
                        tc = fn;
                    }
                    const auto* nv = tc->find("name");
                    if (!nv || !nv->is_string() || !dory2_is_safe_tool_identifier(nv->as_string())) {
                        throw std::invalid_argument(
                            "Invalid Dory2 tool_call function name: must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                    }
                    const std::string& fn_name = nv->as_string();
                    dory2_push_sp(segs, kToolCallOpen, "tc/open");
                    std::string body;
                    body.reserve(64 + fn_name.size());
                    body += "\n<function=";
                    body += fn_name;
                    body += ">\n";

                    if (const auto* av = tc->find("arguments"); av && !av->is_null()) {
                        JsonValue parsed_args;
                        const JsonValue* args_obj = nullptr;
                        if (av->is_object()) {
                            args_obj = av;
                        } else if (av->is_string()) {
                            const std::string trimmed_args = utf8_strip(av->as_string());
                            if (!trimmed_args.empty()) {
                                try {
                                    parsed_args = JsonValue::parse(trimmed_args);
                                } catch (const std::exception& e) {
                                    throw std::invalid_argument(
                                        "Dory2 tool_call arguments for '" + fn_name +
                                        "' is not valid JSON: " + e.what());
                                }
                                if (!parsed_args.is_object()) {
                                    throw std::invalid_argument(
                                        "Dory2 tool_call arguments for '" + fn_name +
                                        "' must decode to a JSON object");
                                }
                                args_obj = &parsed_args;
                            }
                        } else {
                            throw std::invalid_argument(
                                "Dory2 tool_call arguments for '" + fn_name +
                                "' must be a JSON object or JSON object string");
                        }
                        if (args_obj) {
                            for (const auto& [ak, arg_v] : args_obj->as_object()) {
                                if (!dory2_is_safe_tool_identifier(ak)) {
                                    throw std::invalid_argument(
                                        "Invalid Dory2 tool_call parameter name in function '" + fn_name +
                                        "': must be 1..128 ASCII [A-Za-z0-9_.-:] characters");
                                }
                                body += "<parameter=";
                                body += ak;
                                body += ">\n";
                                if (arg_v.is_object() || arg_v.is_array()) {
                                    body += dump_json_python(arg_v);
                                } else {
                                    body += dory2_python_str(arg_v);
                                }
                                body += "\n</parameter>\n";
                            }
                        }
                    }
                    body += "</function>\n";
                    dory2_push_dt(segs, std::move(body), "tc/body");
                    dory2_push_sp(segs, kToolCallClose, "tc/close");
                    dory2_push_dt(segs, "\n", "tc/sep");
                }
                dory2_push_sp(segs, kImEnd, "asst/role");
                dory2_push_dt(segs, "\n", "asst/role");
            } else {
                if (!do_truncate) {
                    dory2_emit_with_think_tags(segs, utf8_strip(content), "asst/content");
                } else {
                    std::string c = content;
                    if (c.find(kThinkOpen) != std::string::npos &&
                        c.find(kThinkClose) != std::string::npos) {
                        const size_t close_pos = c.rfind(kThinkClose);
                        c = "<think></think>" + c.substr(close_pos + kThinkClose.size());
                    }
                    c = utf8_strip(c);
                    if (!c.empty()) {
                        dory2_emit_with_think_tags(segs, c, "asst/content");
                    }
                }
                dory2_push_sp(segs, kImEnd, "asst/role");
                dory2_push_dt(segs, "\n", "asst/role");
            }
        } else if (role == "user" || role == "system") {
            const char* rtag = (role == "user") ? "user/role" : "sys/role";
            const char* ctag = (role == "user") ? "user/content" : "sys/content";
            dory2_push_sp(segs, kImStart, rtag);
            dory2_push_dt(segs, role + "\n", rtag);
            dory2_push_dt(segs, dory2_message_content(m), ctag);
            if (role == "user" && idx == last_user_idx && medium_effort) {
                dory2_push_dt(segs, "\n\n{reasoning effort: efficient}", "user/effort");
            }
            dory2_push_sp(segs, kImEnd, rtag);
            dory2_push_dt(segs, "\n", rtag);
        } else if (role == "tool") {
            const bool has_prev = (i > loop_start);
            const bool prev_is_tool = has_prev && (msgs[i - 1].at("role").as_string() == "tool");
            const bool is_last = (i + 1 == msgs.size());
            const bool next_is_tool = (!is_last) && (msgs[i + 1].at("role").as_string() == "tool");

            if (has_prev && !prev_is_tool) {
                dory2_push_sp(segs, kImStart, "tool/role");
                dory2_push_dt(segs, "user\n", "tool/role");
            }
            dory2_push_sp(segs, kToolResponseOpen, "tool/open");
            dory2_push_dt(segs, "\n" + dory2_message_content(m) + "\n", "tool/content");
            dory2_push_sp(segs, kToolResponseClose, "tool/close");
            dory2_push_dt(segs, "\n", "tool/sep");
            if (is_last || !next_is_tool) {
                dory2_push_sp(segs, kImEnd, "tool/role");
                dory2_push_dt(segs, "\n", "tool/role");
            }
        } else {
            dory2_push_sp(segs, kImStart, "other/role");
            dory2_push_dt(segs, role + "\n" + dory2_message_content(m), "other/content");
            dory2_push_sp(segs, kImEnd, "other/role");
            dory2_push_dt(segs, "\n", "other/role");
        }
    }

    if (req.add_generation_prompt) {
        dory2_push_sp(segs, kImStart, "gen");
        dory2_push_dt(segs, "assistant\n", "gen");
        dory2_push_sp(segs, kThinkOpen, "gen");
        if (enable_thinking && !req.force_empty_think) {
            dory2_push_dt(segs, "\n", "gen");
        } else {
            dory2_push_sp(segs, kThinkClose, "gen");
        }
    }

    return segs;
}

std::string Dory2ChatRenderer::render_string(const ChatTemplateRequest& req) {
    auto segs = encode(req);
    size_t total = 0;
    for (const auto& s : segs) total += s.text.size();
    std::string out;
    out.reserve(total);
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<int32_t> Dory2ChatRenderer::to_tokens(
    const BailingTokenizer& tokenizer,
    const std::vector<EncodeSegment>& segments,
    bool literal_untrusted
) {
    std::vector<int32_t> ids;
    std::string pending_dt;

    auto flush_dt = [&]() {
        if (pending_dt.empty()) return;
        auto seg_ids = literal_untrusted
                           ? tokenizer.encode_literal(pending_dt)
                           : tokenizer.encode(pending_dt, false);
        ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
        pending_dt.clear();
    };

    for (const auto& seg : segments) {
        if (seg.text.empty()) continue;
        if (!seg.allow_special) {
            pending_dt += seg.text;
        } else {
            flush_dt();
            auto seg_ids = tokenizer.encode(seg.text, true);
            ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
        }
    }
    flush_dt();
    return ids;
}

RenderedTokens Dory2ChatRenderer::render_tokens(
    const BailingTokenizer& tokenizer,
    const ChatTemplateRequest& req,
    bool literal_untrusted
) {
    RenderedTokens result;
    const Dory2ThinkingControls ctrl = normalize_thinking_controls(
        req.enable_thinking, req.reasoning_effort, req.medium_effort);
    result.effective_reasoning_effort = ctrl.effective_reasoning_effort;
    auto segs = encode(req);
    result.token_ids = to_tokens(tokenizer, segs, literal_untrusted);
    return result;
}

// ============================================================================
// Qwen4StreamParser
// ============================================================================

Qwen4StreamParser::Qwen4StreamParser(StreamParserConfig cfg)
    : cfg_(std::move(cfg)) {
    reset();
}

void Qwen4StreamParser::reset() {
    phase_ = cfg_.start_in_thinking ? Phase::ThinkingStart : Phase::Initial;
    utf8_pending_.clear();
    tag_buf_.clear();
    content_buf_.clear();
    content_offset_ = 0;
    post_tool_ws_.clear();
    after_tool_call_ = false;
    reset_tool_scan_state();
    emitted_tool_count_ = 0;
    finished_ = false;
}

JsonValue Qwen4StreamParser::decode_tool_value(
    std::string_view raw,
    const JsonValue* schema
) {
    auto kind = schema_type(schema);
    if (kind.has_value() && *kind == "string") {
        return JsonValue(std::string(raw));
    }
    JsonValue value;
    try {
        value = JsonValue::parse(raw);
    } catch (const std::exception&) {
        return JsonValue(std::string(raw));
    }

    if (!kind.has_value()) {
        return value;
    }
    if (*kind == "integer") {
        if (value.is_int()) return value;
        if (value.is_double()) {
            double d = value.as_double();
            if (std::isfinite(d) && std::trunc(d) == d &&
                d >= static_cast<double>(std::numeric_limits<int64_t>::min()) &&
                d < static_cast<double>(std::numeric_limits<int64_t>::max())) {
                return JsonValue(static_cast<int64_t>(d));
            }
        }
        return JsonValue(std::string(raw));
    }
    if (*kind == "number") {
        return value.is_number() ? value : JsonValue(std::string(raw));
    }
    if (*kind == "boolean") {
        return value.is_bool() ? value : JsonValue(std::string(raw));
    }
    if (*kind == "object") {
        return value.is_object() ? value : JsonValue(std::string(raw));
    }
    if (*kind == "array") {
        return value.is_array() ? value : JsonValue(std::string(raw));
    }
    if (*kind == "null") {
        return value.is_null() ? JsonValue(nullptr) : JsonValue(std::string(raw));
    }
    return value;
}

void Qwen4StreamParser::drain_utf8(std::string_view incoming, bool is_eof, std::string& out_valid) {
    static constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

    if (!incoming.empty()) {
        utf8_pending_.append(incoming.data(), incoming.size());
    }
    const size_t n = utf8_pending_.size();
    size_t i = 0;

    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(utf8_pending_[i]);
        if (b0 < 0x80u) {
            out_valid.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 2);
                i += 2;
            } else {
                out_valid += kReplacement;
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xE0u) b1_ok = (b1 >= 0xA0u && b1 <= 0xBFu);
            else if (b0 == 0xEDu) b1_ok = (b1 >= 0x80u && b1 <= 0x9Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(utf8_pending_[i + 2]);
            if ((b2 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 3);
                i += 3;
            } else {
                out_valid += kReplacement;
                i += 2;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xF0u) b1_ok = (b1 >= 0x90u && b1 <= 0xBFu);
            else if (b0 == 0xF4u) b1_ok = (b1 >= 0x80u && b1 <= 0x8Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(utf8_pending_[i + 2]);
            if ((b2 & 0xC0u) != 0x80u) {
                out_valid += kReplacement;
                i += 2;
                continue;
            }
            if (i + 3 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b3 = static_cast<unsigned char>(utf8_pending_[i + 3]);
            if ((b3 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 4);
                i += 4;
            } else {
                out_valid += kReplacement;
                i += 3;
            }
            continue;
        }
        // Invalid byte (0x80..0xC1, 0xF5..0xFF)
        out_valid += kReplacement;
        ++i;
    }

    if (i > 0) {
        utf8_pending_.erase(0, i);
    }
}

void Qwen4StreamParser::process_thinking(std::string_view text, StreamDelta& delta) {
    if (!text.empty()) {
        tag_buf_.append(text.data(), text.size());
    }
    size_t close_pos = tag_buf_.find(kThinkClose);
    if (close_pos != std::string::npos) {
        if (close_pos > 0) {
            delta.reasoning_content.append(tag_buf_.data(), close_pos);
        }
        std::string rem = tag_buf_.substr(close_pos + kThinkClose.size());
        tag_buf_.clear();
        phase_ = Phase::Content;
        if (!rem.empty()) {
            process_content(rem, delta);
        }
        return;
    }
    size_t partial = partial_suffix_len(tag_buf_, kThinkClose);
    size_t safe = tag_buf_.size() - partial;
    if (safe > 0) {
        delta.reasoning_content.append(tag_buf_.data(), safe);
        tag_buf_.erase(0, safe);
    }
}

std::string_view Qwen4StreamParser::remaining_content_view() const noexcept {
    if (content_offset_ >= content_buf_.size()) return std::string_view{};
    return std::string_view(content_buf_.data() + content_offset_,
                            content_buf_.size() - content_offset_);
}

void Qwen4StreamParser::consume_content(size_t n) {
    content_offset_ += n;
    if (content_offset_ >= content_buf_.size()) {
        content_buf_.clear();
        content_offset_ = 0;
    } else if (content_offset_ >= 4096 && content_offset_ * 2 >= content_buf_.size()) {
        content_buf_.erase(0, content_offset_);
        content_offset_ = 0;
    }
}

void Qwen4StreamParser::flush_post_tool_ws(StreamDelta& delta) {
    if (!post_tool_ws_.empty()) {
        delta.content.append(post_tool_ws_);
        post_tool_ws_.clear();
    }
    after_tool_call_ = false;
}

void Qwen4StreamParser::reset_tool_scan_state() noexcept {
    tool_header_matched_ = false;
    tool_name_start_ = 0;
    tool_name_end_ = 0;
    tool_body_start_ = 0;
    tool_scan_pos_ = 0;
}

Qwen4StreamParser::ToolParseStep Qwen4StreamParser::step_tool_call(StreamDelta& delta) {
    if (cfg_.bailing_tool_format) {
        // Bailing XML format: <tool_call>{fn_name}\n<arg_key>k</arg_key>\n<arg_value>v</arg_value>\n</tool_call>
        std::string_view sv = remaining_content_view();
        const size_t after_open = kToolCallOpen.size();
        const size_t close_pos = sv.find(kToolCallClose, after_open);
        if (close_pos == std::string_view::npos) {
            tool_header_matched_ = true;
            return ToolParseStep::NeedMoreData;
        }
        std::string_view inner = sv.substr(after_open, close_pos - after_open);
        // Function name is up to first '<' or newline
        size_t name_end = inner.find_first_of("<\r\n");
        if (name_end == std::string_view::npos) name_end = inner.size();
        std::string fn_name = utf8_strip(inner.substr(0, name_end));
        if (!fn_name.empty()) {
            JsonValue args = decode_bailing_tool_body(inner.substr(name_end), fn_name, cfg_.tools);
            const int32_t idx = emitted_tool_count_++;
            ToolCall tc;
            tc.index = idx;
            tc.id = cfg_.call_id_prefix + std::to_string(idx);
            tc.name = std::move(fn_name);
            tc.arguments_json = dump_json_python(args);
            delta.tool_calls.push_back(std::move(tc));
        }
        consume_content(close_pos + kToolCallClose.size());
        reset_tool_scan_state();
        post_tool_ws_.clear();
        phase_ = Phase::Content;
        after_tool_call_ = true;
        return ToolParseStep::ConsumedToolCall;
    }

    constexpr std::string_view kFnOpen = "<function=";
    constexpr std::string_view kFnClose = "</function>";

    std::string_view sv = remaining_content_view();
    if (!tool_header_matched_) {
        const size_t after_open = kToolCallOpen.size();
        if (sv.size() <= after_open) {
            return ToolParseStep::NeedMoreData;
        }
        if (sv[after_open] == '\r' && after_open + 1 == sv.size()) {
            return ToolParseStep::NeedMoreData;
        }
        const size_t after_nl1 = match_eol(sv, after_open);
        if (after_nl1 == std::string_view::npos) {
            flush_post_tool_ws(delta);
            delta.content.append(sv.data(), after_open);
            consume_content(after_open);
            reset_tool_scan_state();
            phase_ = Phase::Content;
            return ToolParseStep::RejectedNotToolCall;
        }
        if (sv.size() - after_nl1 < kFnOpen.size()) {
            if (kFnOpen.starts_with(sv.substr(after_nl1))) {
                return ToolParseStep::NeedMoreData;
            }
            flush_post_tool_ws(delta);
            delta.content.append(sv.data(), after_nl1);
            consume_content(after_nl1);
            reset_tool_scan_state();
            phase_ = Phase::Content;
            return ToolParseStep::RejectedNotToolCall;
        }
        if (sv.substr(after_nl1, kFnOpen.size()) != kFnOpen) {
            flush_post_tool_ws(delta);
            delta.content.append(sv.data(), after_nl1);
            consume_content(after_nl1);
            reset_tool_scan_state();
            phase_ = Phase::Content;
            return ToolParseStep::RejectedNotToolCall;
        }

        const size_t name_start = after_nl1 + kFnOpen.size();
        size_t scan = std::max(tool_scan_pos_, name_start);
        while (scan < sv.size()) {
            size_t gt = sv.find('>', scan);
            if (gt == std::string_view::npos) {
                tool_scan_pos_ = sv.size();
                return ToolParseStep::NeedMoreData;
            }
            if (gt + 1 == sv.size() || (sv[gt + 1] == '\r' && gt + 2 == sv.size())) {
                tool_scan_pos_ = gt;
                return ToolParseStep::NeedMoreData;
            }
            size_t after_gt_nl = match_eol(sv, gt + 1);
            if (after_gt_nl != std::string_view::npos) {
                tool_header_matched_ = true;
                tool_name_start_ = name_start;
                tool_name_end_ = gt;
                tool_body_start_ = after_gt_nl;
                tool_scan_pos_ = after_gt_nl;
                // Confirmed XML tool call header: drop held inter-tool whitespace.
                post_tool_ws_.clear();
                after_tool_call_ = false;
                break;
            }
            scan = gt + 1;
        }
        if (!tool_header_matched_) {
            tool_scan_pos_ = sv.size();
            return ToolParseStep::NeedMoreData;
        }
    }

    size_t bscan = std::max(tool_scan_pos_, tool_body_start_);
    while (bscan < sv.size()) {
        size_t fc = sv.find(kFnClose, bscan);
        if (fc == std::string_view::npos) {
            const size_t back = kFnClose.size() - 1;
            const size_t tail = (sv.size() > back) ? std::max(tool_body_start_, sv.size() - back) : tool_body_start_;
            tool_scan_pos_ = std::max(bscan, tail);
            return ToolParseStep::NeedMoreData;
        }
        const size_t after_fc = fc + kFnClose.size();
        if (after_fc == sv.size() || (sv[after_fc] == '\r' && after_fc + 1 == sv.size())) {
            tool_scan_pos_ = fc;
            return ToolParseStep::NeedMoreData;
        }
        const size_t after_fc_nl = match_eol(sv, after_fc);
        if (after_fc_nl != std::string_view::npos) {
            if (sv.size() - after_fc_nl < kToolCallClose.size()) {
                if (kToolCallClose.starts_with(sv.substr(after_fc_nl))) {
                    tool_scan_pos_ = fc;
                    return ToolParseStep::NeedMoreData;
                }
                bscan = fc + 1;
                continue;
            }
            if (sv.substr(after_fc_nl, kToolCallClose.size()) == kToolCallClose) {
                const size_t body_end = fc;
                const size_t call_end = after_fc_nl + kToolCallClose.size();
                std::string fn_name = utf8_strip(sv.substr(tool_name_start_, tool_name_end_ - tool_name_start_));
                if (!fn_name.empty()) {
                    JsonValue args = decode_tool_call_body(
                        sv.substr(tool_body_start_, body_end - tool_body_start_),
                        fn_name,
                        cfg_.tools);
                    const int32_t idx = emitted_tool_count_++;
                    ToolCall tc;
                    tc.index = idx;
                    tc.id = cfg_.call_id_prefix + std::to_string(idx);
                    tc.name = std::move(fn_name);
                    tc.arguments_json = dump_json_python(args);
                    delta.tool_calls.push_back(std::move(tc));
                }
                consume_content(call_end);
                reset_tool_scan_state();
                phase_ = Phase::Content;
                after_tool_call_ = true;
                return ToolParseStep::ConsumedToolCall;
            }
        }
        bscan = fc + 1;
    }
    const size_t back = kFnClose.size() - 1;
    const size_t tail = (sv.size() > back) ? std::max(tool_body_start_, sv.size() - back) : tool_body_start_;
    tool_scan_pos_ = std::max(bscan, tail);
    return ToolParseStep::NeedMoreData;
}

void Qwen4StreamParser::extract_tool_calls(StreamDelta& delta) {
    while (!remaining_content_view().empty()) {
        if (phase_ == Phase::ToolCalls) {
            ToolParseStep step = step_tool_call(delta);
            if (step == ToolParseStep::NeedMoreData) {
                break;
            }
            continue;
        }

        std::string_view sv = remaining_content_view();
        if (after_tool_call_) {
            size_t ws = 0;
            while (ws < sv.size() &&
                   (sv[ws] == ' ' || sv[ws] == '\t' || sv[ws] == '\r' || sv[ws] == '\n')) {
                ++ws;
            }
            if (ws > 0) {
                post_tool_ws_.append(sv.data(), ws);
                consume_content(ws);
                sv = remaining_content_view();
                if (sv.empty()) break;
            }
        }

        size_t open_pos = sv.find(kToolCallOpen);
        if (open_pos == std::string_view::npos) {
            size_t partial = partial_suffix_len(sv, kToolCallOpen);
            size_t safe = sv.size() - partial;
            if (safe > 0) {
                flush_post_tool_ws(delta);
                delta.content.append(sv.data(), safe);
                consume_content(safe);
            }
            break;
        }

        if (open_pos > 0) {
            flush_post_tool_ws(delta);
            delta.content.append(sv.data(), open_pos);
            consume_content(open_pos);
        }

        phase_ = Phase::ToolCalls;
        reset_tool_scan_state();
    }
}

void Qwen4StreamParser::process_content(std::string_view text, StreamDelta& delta) {
    if (!text.empty()) {
        content_buf_.append(text.data(), text.size());
    }
    extract_tool_calls(delta);
}

void Qwen4StreamParser::process_valid_utf8(std::string_view text, StreamDelta& delta) {
    if (text.empty()) return;

    if (phase_ == Phase::Initial) {
        tag_buf_.append(text.data(), text.size());
        if (tag_buf_.size() >= kThinkOpen.size()) {
            if (std::string_view(tag_buf_).starts_with(kThinkOpen)) {
                std::string rem = tag_buf_.substr(kThinkOpen.size());
                tag_buf_.clear();
                phase_ = Phase::InThinking;
                if (!rem.empty()) process_thinking(rem, delta);
                return;
            }
            std::string rem = std::move(tag_buf_);
            tag_buf_.clear();
            phase_ = Phase::Content;
            process_content(rem, delta);
            return;
        }
        if (kThinkOpen.starts_with(tag_buf_)) {
            return; // Still a prefix of "<think>"
        }
        std::string rem = std::move(tag_buf_);
        tag_buf_.clear();
        phase_ = Phase::Content;
        process_content(rem, delta);
        return;
    }

    if (phase_ == Phase::ThinkingStart) {
        tag_buf_.append(text.data(), text.size());
        std::string_view sv(tag_buf_);
        if (sv.starts_with(kThinkOpen)) {
            std::string rem = tag_buf_.substr(kThinkOpen.size());
            tag_buf_.clear();
            phase_ = Phase::InThinking;
            if (!rem.empty()) process_thinking(rem, delta);
            return;
        }
        if (sv.starts_with(kThinkClose)) {
            std::string rem = tag_buf_.substr(kThinkClose.size());
            tag_buf_.clear();
            phase_ = Phase::Content;
            if (!rem.empty()) process_content(rem, delta);
            return;
        }
        if (kThinkOpen.starts_with(sv) || kThinkClose.starts_with(sv)) {
            return; // Wait for enough bytes to disambiguate <think> vs </think>
        }
        std::string rem = std::move(tag_buf_);
        tag_buf_.clear();
        phase_ = Phase::InThinking;
        process_thinking(rem, delta);
        return;
    }

    if (phase_ == Phase::InThinking) {
        process_thinking(text, delta);
        return;
    }

    process_content(text, delta);
}

StreamDelta Qwen4StreamParser::feed(std::string_view chunk_bytes) {
    StreamDelta delta;
    if (finished_ || chunk_bytes.empty()) return delta;

    std::string valid;
    valid.reserve(chunk_bytes.size() + utf8_pending_.size());
    drain_utf8(chunk_bytes, false, valid);
    if (!valid.empty()) {
        process_valid_utf8(valid, delta);
    }
    return delta;
}

StreamDelta Qwen4StreamParser::finish() {
    StreamDelta delta;
    if (finished_) return delta;
    finished_ = true;

    std::string valid_tail;
    drain_utf8("", true, valid_tail);
    if (!valid_tail.empty()) {
        process_valid_utf8(valid_tail, delta);
    }

    if (phase_ == Phase::Initial) {
        std::string rem = std::move(tag_buf_);
        tag_buf_.clear();
        phase_ = Phase::Content;
        if (!rem.empty()) {
            process_content(rem, delta);
        }
    }

    if (phase_ == Phase::ThinkingStart || phase_ == Phase::InThinking) {
        if (!tag_buf_.empty()) {
            delta.reasoning_content.append(tag_buf_);
            tag_buf_.clear();
        }
    } else {
        extract_tool_calls(delta);
        std::string_view rem = remaining_content_view();
        if (!rem.empty()) {
            if (phase_ == Phase::Content || !tool_header_matched_) {
                flush_post_tool_ws(delta);
                delta.content.append(rem.data(), rem.size());
            }
        }
        post_tool_ws_.clear();
        content_buf_.clear();
        content_offset_ = 0;
        after_tool_call_ = false;
        reset_tool_scan_state();
    }

    return delta;
}

ParsedAssistantMessage Qwen4StreamParser::parse_complete(
    std::string_view full_text,
    const StreamParserConfig& cfg
) {
    Qwen4StreamParser parser(cfg);
    StreamDelta d1 = parser.feed(full_text);
    StreamDelta d2 = parser.finish();
    ParsedAssistantMessage out;
    out.reasoning_content = std::move(d1.reasoning_content);
    out.reasoning_content += d2.reasoning_content;
    out.content = std::move(d1.content);
    out.content += d2.content;
    out.tool_calls = std::move(d1.tool_calls);
    for (auto& tc : d2.tool_calls) {
        out.tool_calls.push_back(std::move(tc));
    }
    return out;
}

// ============================================================================
// Mistral5ChatRenderer (exact C++20 port of mistral_common 2.0.0rc1 V15)
// ============================================================================

namespace {

struct MistralChunk {
    enum class Kind : uint8_t {
        Text,
        Think,
        Image,
    };
    Kind kind = Kind::Text;
    std::string text;
    bool closed = true;
    ExtractedImage image;
    PixtralPreprocessedImage preprocessed;
    std::string image_tokens_str;
};

struct MistralToolCallNorm {
    std::string id;
    std::string name;
    std::string arguments_json; // already normalized for v15 encoding
};

struct MistralMessageNorm {
    std::string role;
    bool is_plain_string = true;
    std::string plain_text;
    std::vector<MistralChunk> chunks;
    std::vector<MistralToolCallNorm> tool_calls;
    std::string tool_call_id;
    bool prefix = false;
};

std::string mistral5_normalize_tool_args_for_encoding(const JsonValue* arguments) {
    // Exact port of FunctionCall.validate_arguments -> _normalize_json_content ->
    // _prepare_function_call -> json.dumps(prepared["arguments"], ensure_ascii=False).
    if (!arguments || arguments->is_null()) {
        return "{}";
    }
    if (arguments->is_object() || arguments->is_array() ||
        arguments->is_bool() || arguments->is_number()) {
        return dump_json_python(*arguments);
    }
    if (arguments->is_string()) {
        const std::string& raw = arguments->as_string();
        if (raw.empty()) return "{}";
        try {
            JsonValue parsed = JsonValue::parse(raw);
            return dump_json_python(parsed);
        } catch (const std::exception&) {
            // Non-JSON string: _parse_json_content leaves it as str, then json.dumps quotes it!
            return dump_json_python(JsonValue(raw));
        }
    }
    return "{}";
}

std::string mistral5_image_tokens_to_string(const std::vector<int32_t>& toks, const PixtralImageConfig& cfg) {
    std::string out;
    out.reserve(toks.size() * 6u);
    for (int32_t tid : toks) {
        if (tid == cfg.image_token_id) out += kMistralImg;
        else if (tid == cfg.image_break_token_id) out += kMistralImgBreak;
        else if (tid == cfg.image_end_token_id) out += kMistralImgEnd;
    }
    return out;
}

MistralChunk mistral5_build_image_chunk(
    const JsonValue& part,
    const ChatTemplateRequest& req,
    const PixtralImageConfig& img_cfg
) {
    MistralChunk mc;
    mc.kind = MistralChunk::Kind::Image;
    mc.image = extract_image_from_part(part, req.allow_local_file_images, req.max_local_image_bytes);
    if (!mc.image.bytes.empty()) {
        mc.preprocessed = pixtral_preprocess_image_bytes(
            mc.image.bytes.data(), mc.image.bytes.size(), img_cfg);
    } else {
        const auto* wv = part.find("width");
        const auto* hv = part.find("height");
        if (wv && wv->is_int() && hv && hv->is_int()) {
            mc.preprocessed.grid = pixtral_compute_grid(
                static_cast<int32_t>(wv->as_int()),
                static_cast<int32_t>(hv->as_int()),
                img_cfg);
            mc.preprocessed.tokens = pixtral_make_image_tokens(mc.preprocessed.grid, img_cfg);
        } else {
            mc.preprocessed.grid = PixtralImageGrid{
                1, 1,
                img_cfg.merge_patch_pixels(), img_cfg.merge_patch_pixels(),
                img_cfg.spatial_merge_size, img_cfg.spatial_merge_size
            };
            mc.preprocessed.tokens = pixtral_make_image_tokens(mc.preprocessed.grid, img_cfg);
        }
    }
    mc.image_tokens_str = mistral5_image_tokens_to_string(mc.preprocessed.tokens, img_cfg);
    return mc;
}

// Convert a single raw OpenAI message into an unaggregated MistralMessageNorm.
MistralMessageNorm mistral5_convert_openai_message(
    const JsonValue& msg,
    const ChatTemplateRequest& req,
    const PixtralImageConfig& img_cfg
) {
    if (!msg.is_object()) {
        throw std::invalid_argument("Mistral5ChatRenderer: each message must be a JSON object");
    }
    const auto* rv = msg.find("role");
    if (!rv || !rv->is_string()) {
        throw std::invalid_argument("Mistral5ChatRenderer: message missing string 'role'");
    }

    MistralMessageNorm out;
    out.role = rv->as_string();
    if (out.role == "developer") {
        out.role = "system";
    }
    if (out.role != "system" && out.role != "user" && out.role != "assistant" && out.role != "tool") {
        throw std::invalid_argument("Mistral5ChatRenderer: unsupported message role: '" + out.role + "'");
    }

    if (const auto* pv = msg.find("prefix"); pv && pv->is_bool()) {
        out.prefix = pv->as_bool();
    }
    if (const auto* tcid = msg.find("tool_call_id"); tcid && !tcid->is_null()) {
        out.tool_call_id = python_str_scalar(*tcid);
    }

    // Parse content
    const JsonValue* cv = msg.find("content");
    if (!cv || cv->is_null()) {
        out.is_plain_string = true;
        out.plain_text.clear();
    } else if (cv->is_string()) {
        out.is_plain_string = true;
        out.plain_text = cv->as_string();
    } else if (cv->is_array()) {
        out.is_plain_string = false;
        for (const auto& part : cv->as_array()) {
            if (part.is_string()) {
                MistralChunk mc;
                mc.kind = MistralChunk::Kind::Text;
                mc.text = part.as_string();
                out.chunks.push_back(std::move(mc));
                continue;
            }
            if (!part.is_object()) {
                throw std::invalid_argument("Mistral5ChatRenderer: content part must be object or string");
            }
            const auto* tv = part.find("type");
            const std::string ptype = (tv && tv->is_string()) ? tv->as_string() : std::string{};
            if (ptype == "text") {
                MistralChunk mc;
                mc.kind = MistralChunk::Kind::Text;
                if (const auto* tx = part.find("text"); tx && tx->is_string()) {
                    mc.text = tx->as_string();
                }
                out.chunks.push_back(std::move(mc));
            } else if (ptype == "thinking") {
                if (out.role == "system") {
                    throw std::invalid_argument("Mistral5ChatRenderer: ThinkChunk in system message is not supported");
                }
                MistralChunk mc;
                mc.kind = MistralChunk::Kind::Think;
                if (const auto* th = part.find("thinking"); th && th->is_string()) {
                    mc.text = th->as_string();
                }
                if (const auto* cl = part.find("closed"); cl && cl->is_bool()) {
                    mc.closed = cl->as_bool();
                }
                out.chunks.push_back(std::move(mc));
            } else if (ptype == "image" || ptype == "image_url" || ptype == "input_image") {
                out.chunks.push_back(mistral5_build_image_chunk(part, req, img_cfg));
            } else {
                throw std::invalid_argument("Mistral5ChatRenderer: unsupported content chunk type: '" + ptype + "'");
            }
        }
    } else {
        out.is_plain_string = true;
        out.plain_text = as_text_python(*cv);
    }

    // Assistant OpenAI reasoning / reasoning_content -> leading ThinkChunk (matching AssistantMessage.from_openai)
    if (out.role == "assistant") {
        const JsonValue* rc_val = msg.find("reasoning_content");
        const JsonValue* r_val = msg.find("reasoning");
        const bool has_rc = (rc_val && !rc_val->is_null());
        const bool has_r = (r_val && !r_val->is_null());
        std::string thinking_str;
        if (has_rc && has_r) {
            const std::string s_rc = reasoning_to_text(rc_val);
            const std::string s_r = reasoning_to_text(r_val);
            if (s_rc != s_r) {
                throw std::invalid_argument(
                    "Mistral5ChatRenderer: 'reasoning_content' and 'reasoning' must be equal when both set");
            }
            thinking_str = s_r;
        } else if (has_rc) {
            thinking_str = reasoning_to_text(rc_val);
        } else if (has_r) {
            thinking_str = reasoning_to_text(r_val);
        }

        if (!thinking_str.empty()) {
            if (!out.is_plain_string) {
                for (const auto& ch : out.chunks) {
                    if (ch.kind == MistralChunk::Kind::Think) {
                        throw std::invalid_argument(
                            "Mistral5ChatRenderer: message cannot have both thinking chunks and reasoning_content");
                    }
                }
            }
            MistralChunk tc;
            tc.kind = MistralChunk::Kind::Think;
            tc.text = std::move(thinking_str);
            tc.closed = true;
            if (out.is_plain_string) {
                std::vector<MistralChunk> next;
                next.push_back(std::move(tc));
                if (!out.plain_text.empty() || (cv && cv->is_string())) {
                    MistralChunk txt;
                    txt.kind = MistralChunk::Kind::Text;
                    txt.text = std::move(out.plain_text);
                    next.push_back(std::move(txt));
                }
                out.plain_text.clear();
                out.is_plain_string = false;
                out.chunks = std::move(next);
            } else {
                out.chunks.insert(out.chunks.begin(), std::move(tc));
            }
        }

        // Parse tool_calls
        if (const auto* tcs = msg.find("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc_item : tcs->as_array()) {
                if (!tc_item.is_object()) continue;
                MistralToolCallNorm ntc;
                if (const auto* idv = tc_item.find("id"); idv && !idv->is_null()) {
                    ntc.id = python_str_scalar(*idv);
                }
                const JsonValue* fn = tc_item.find("function");
                if (fn && fn->is_object()) {
                    if (const auto* nv = fn->find("name"); nv && nv->is_string()) {
                        ntc.name = nv->as_string();
                    }
                    ntc.arguments_json = mistral5_normalize_tool_args_for_encoding(fn->find("arguments"));
                } else {
                    if (const auto* nv = tc_item.find("name"); nv && nv->is_string()) {
                        ntc.name = nv->as_string();
                    }
                    ntc.arguments_json = mistral5_normalize_tool_args_for_encoding(tc_item.find("arguments"));
                }
                out.tool_calls.push_back(std::move(ntc));
            }
        }
    }

    return out;
}

// Exact port of mistral_common._aggregate_content_chunks_impl for V15
// (msg_join_str = "\n\n", chunk_join_str = "").
void mistral5_aggregate_chunks_v15(
    const std::vector<MistralMessageNorm*>& group,
    bool& out_is_plain_string,
    std::string& out_plain_text,
    std::vector<MistralChunk>& out_chunks
) {
    out_chunks.clear();
    out_plain_text.clear();
    std::string cur_text;

    auto flush_text = [&]() {
        if (!cur_text.empty()) {
            MistralChunk mc;
            mc.kind = MistralChunk::Kind::Text;
            mc.text = std::move(cur_text);
            cur_text.clear();
            out_chunks.push_back(std::move(mc));
        }
    };

    for (MistralMessageNorm* m : group) {
        bool needs_new_msg_sep = !cur_text.empty();
        if (m->is_plain_string) {
            if (m->plain_text.empty()) continue;
            if (needs_new_msg_sep) cur_text += "\n\n";
            cur_text += m->plain_text;
        } else {
            if (m->chunks.empty()) continue;
            for (auto& ch : m->chunks) {
                if (ch.kind == MistralChunk::Kind::Text) {
                    if (ch.text.empty()) continue;
                    if (!cur_text.empty() && needs_new_msg_sep) {
                        cur_text += "\n\n";
                    }
                    cur_text += ch.text;
                    needs_new_msg_sep = false;
                } else {
                    flush_text();
                    out_chunks.push_back(std::move(ch));
                }
            }
        }
    }

    if (out_chunks.empty()) {
        out_is_plain_string = true;
        out_plain_text = std::move(cur_text);
    } else {
        flush_text();
        out_is_plain_string = false;
    }
}

// Exact port of InstructTokenizerV3._maybe_put_image_first.
void mistral5_maybe_put_image_first(std::vector<MistralChunk>& chunks) {
    if (chunks.size() < 2u) return;
    if (chunks.back().kind != MistralChunk::Kind::Image) return;
    for (size_t i = 0; i + 1 < chunks.size(); ++i) {
        if (chunks[i].kind != MistralChunk::Kind::Text) return;
    }
    MistralChunk img = std::move(chunks.back());
    chunks.pop_back();
    chunks.insert(chunks.begin(), std::move(img));
}

// Exact port of Tool.from_openai + model_dump(exclude={"function": {"strict": True}}).
JsonValue mistral5_normalize_tools(const std::vector<JsonValue>& tools) {
    JsonValue arr = JsonValue::array();
    for (const auto& t : tools) {
        if (!t.is_object()) {
            throw std::invalid_argument("Mistral5ChatRenderer: tool spec must be a JSON object");
        }
        const JsonValue* fn = t.find("function");
        const JsonValue* src_fn = (fn && fn->is_object()) ? fn : &t;

        const auto* nv = src_fn->find("name");
        if (!nv || !nv->is_string() || nv->as_string().empty()) {
            throw std::invalid_argument("Mistral5ChatRenderer: tool function missing non-empty 'name'");
        }
        std::string desc;
        if (const auto* dv = src_fn->find("description"); dv && dv->is_string()) {
            desc = dv->as_string();
        }
        JsonValue params = JsonValue::object();
        if (const auto* pv = src_fn->find("parameters"); pv && pv->is_object()) {
            params = *pv;
        }

        JsonValue fn_obj = JsonValue::object();
        fn_obj.set("name", JsonValue(nv->as_string()));
        fn_obj.set("description", JsonValue(std::move(desc)));
        fn_obj.set("parameters", std::move(params));

        JsonValue tool_obj = JsonValue::object();
        tool_obj.set("type", JsonValue("function"));
        tool_obj.set("function", std::move(fn_obj));
        arr.push_back(std::move(tool_obj));
    }
    return arr;
}

std::optional<JsonValue> mistral5_resolve_json_schema(const ChatTemplateRequest& req) {
    if (req.response_format.has_value() && !req.response_format->is_null()) {
        const JsonValue& rf = *req.response_format;
        if (!rf.is_object()) {
            throw std::invalid_argument("Mistral5ChatRenderer: response_format must be a JSON object");
        }
        std::string rf_type = "text";
        if (const auto* tv = rf.find("type"); tv && tv->is_string()) {
            rf_type = tv->as_string();
        }
        if (rf_type == "text") {
            return std::nullopt;
        }
        if (rf_type == "json_object") {
            JsonValue obj_t = JsonValue::object();
            obj_t.set("type", JsonValue("object"));
            JsonValue arr_t = JsonValue::object();
            arr_t.set("type", JsonValue("array"));
            JsonValue any_of = JsonValue::array();
            any_of.push_back(std::move(obj_t));
            any_of.push_back(std::move(arr_t));
            JsonValue schema = JsonValue::object();
            schema.set("anyOf", std::move(any_of));
            return schema;
        }
        if (rf_type == "json_schema") {
            const auto* jsv = rf.find("json_schema");
            if (!jsv || !jsv->is_object()) {
                throw std::invalid_argument(
                    "Mistral5ChatRenderer: response_format 'json_schema' must define 'json_schema' object");
            }
            const auto* sc = jsv->find("schema");
            if (!sc) sc = jsv->find("custom_schema");
            if (!sc || !sc->is_object()) {
                throw std::invalid_argument(
                    "Mistral5ChatRenderer: response_format.json_schema must define 'schema' object");
            }
            return *sc;
        }
        throw std::invalid_argument("Mistral5ChatRenderer: unsupported response_format type: '" + rf_type + "'");
    }
    if (req.json_schema.has_value() && !req.json_schema->is_null()) {
        if (!req.json_schema->is_object()) {
            throw std::invalid_argument("Mistral5ChatRenderer: json_schema must be a JSON object");
        }
        return *req.json_schema;
    }
    return std::nullopt;
}

void mistral5_push_sp(std::vector<EncodeSegment>& segs, std::string_view s, const char* tag) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::string(s), true, false, tag});
}

void mistral5_push_dt(std::vector<EncodeSegment>& segs, std::string s, const char* tag) {
    if (!s.empty()) segs.push_back(EncodeSegment{std::move(s), false, false, tag});
}

void mistral5_emit_chunks(
    std::vector<EncodeSegment>& segs,
    std::vector<MistralChunk>& chunks,
    bool force_img_first,
    const char* tag,
    std::vector<ExtractedImage>* out_images,
    std::vector<PixtralPreprocessedImage>* out_preprocessed
) {
    if (force_img_first) {
        mistral5_maybe_put_image_first(chunks);
    }
    for (auto& ch : chunks) {
        if (ch.kind == MistralChunk::Kind::Text) {
            mistral5_push_dt(segs, std::move(ch.text), tag);
        } else if (ch.kind == MistralChunk::Kind::Think) {
            mistral5_push_sp(segs, kMistralThinkOpen, "asst/think");
            mistral5_push_dt(segs, std::move(ch.text), "asst/think");
            if (ch.closed) {
                mistral5_push_sp(segs, kMistralThinkClose, "asst/think");
            }
        } else if (ch.kind == MistralChunk::Kind::Image) {
            mistral5_push_sp(segs, ch.image_tokens_str, "img");
            if (out_images) {
                out_images->push_back(std::move(ch.image));
            }
            if (out_preprocessed) {
                out_preprocessed->push_back(std::move(ch.preprocessed));
            }
        }
    }
}

} // namespace

std::string Mistral5ChatRenderer::normalize_reasoning_effort(
    std::optional<bool> enable_thinking,
    const std::optional<std::string>& reasoning_effort
) {
    std::string mapped = "high";
    bool explicit_off = false;
    bool explicit_high_or_max = false;

    if (reasoning_effort.has_value()) {
        const std::string e = to_lower_ascii(*reasoning_effort);
        if (e == "off" || e == "none") {
            mapped = "low";
            explicit_off = true;
        } else if (e == "minimal" || e == "low") {
            mapped = "low";
        } else if (e == "medium" || e == "high" || e == "on") {
            mapped = "high";
            explicit_high_or_max = true;
        } else if (e == "xhigh" || e == "max") {
            mapped = "max";
            explicit_high_or_max = true;
        } else {
            throw std::invalid_argument(
                "unsupported Mistral 5 reasoning_effort value: '" + *reasoning_effort +
                "', expected one of ('off', 'none', 'minimal', 'low', 'medium', 'high', 'on', 'xhigh', 'max')");
        }
    }

    if (enable_thinking.has_value()) {
        if (*enable_thinking == false) {
            if (explicit_high_or_max) {
                throw std::invalid_argument(
                    "conflict thinking settings: enable_thinking=false reasoning_effort='" +
                    *reasoning_effort + "'");
            }
            return "low";
        }
        // *enable_thinking == true
        if (explicit_off) {
            throw std::invalid_argument(
                "conflict thinking settings: enable_thinking=true reasoning_effort='" +
                *reasoning_effort + "'");
        }
    }

    return mapped;
}

std::vector<EncodeSegment> Mistral5ChatRenderer::encode(
    const ChatTemplateRequest& req,
    std::vector<ExtractedImage>* out_images,
    std::vector<PixtralPreprocessedImage>* out_preprocessed,
    const PixtralImageConfig& img_cfg
) {
    if (out_images) out_images->clear();
    if (out_preprocessed) out_preprocessed->clear();

    const std::string effort = normalize_reasoning_effort(req.enable_thinking, req.reasoning_effort);
    const std::optional<JsonValue> schema = mistral5_resolve_json_schema(req);

    // Step 1: Convert OpenAI messages to MistralMessageNorm
    std::vector<MistralMessageNorm> raw_msgs;
    raw_msgs.reserve(req.messages.size());
    for (const auto& m : req.messages) {
        raw_msgs.push_back(mistral5_convert_openai_message(m, req, img_cfg));
    }

    if (req.continue_final_message) {
        if (raw_msgs.empty() || raw_msgs.back().role != "assistant") {
            throw std::invalid_argument(
                "Mistral5ChatRenderer: continue_final_message=true requires final message to be 'assistant'");
        }
        raw_msgs.back().prefix = true;
    }

    // Step 2: Aggregate consecutive same-role messages (exact InstructRequestNormalizerV15 behavior)
    std::vector<MistralMessageNorm> msgs;
    msgs.reserve(raw_msgs.size());
    std::vector<std::string> latest_call_ids;

    size_t idx = 0;
    while (idx < raw_msgs.size()) {
        const std::string role = raw_msgs[idx].role;
        size_t end = idx + 1;
        while (end < raw_msgs.size() && raw_msgs[end].role == role) {
            ++end;
        }

        if (role == "system") {
            for (size_t k = idx; k < end; ++k) {
                std::vector<MistralMessageNorm*> one = {&raw_msgs[k]};
                MistralMessageNorm agg;
                agg.role = "system";
                mistral5_aggregate_chunks_v15(one, agg.is_plain_string, agg.plain_text, agg.chunks);
                msgs.push_back(std::move(agg));
            }
        } else if (role == "user") {
            std::vector<MistralMessageNorm*> grp;
            grp.reserve(end - idx);
            for (size_t k = idx; k < end; ++k) grp.push_back(&raw_msgs[k]);
            MistralMessageNorm agg;
            agg.role = "user";
            mistral5_aggregate_chunks_v15(grp, agg.is_plain_string, agg.plain_text, agg.chunks);
            msgs.push_back(std::move(agg));
        } else if (role == "assistant") {
            std::vector<MistralMessageNorm*> grp;
            grp.reserve(end - idx);
            MistralMessageNorm agg;
            agg.role = "assistant";
            for (size_t k = idx; k < end; ++k) {
                grp.push_back(&raw_msgs[k]);
                for (auto& tc : raw_msgs[k].tool_calls) {
                    agg.tool_calls.push_back(std::move(tc));
                }
                agg.prefix = agg.prefix || raw_msgs[k].prefix;
            }
            mistral5_aggregate_chunks_v15(grp, agg.is_plain_string, agg.plain_text, agg.chunks);
            for (const auto& tc : agg.tool_calls) {
                latest_call_ids.push_back(tc.id);
            }
            msgs.push_back(std::move(agg));
        } else if (role == "tool") {
            std::vector<MistralMessageNorm> tmsgs;
            tmsgs.reserve(end - idx);
            for (size_t k = idx; k < end; ++k) {
                std::vector<MistralMessageNorm*> one = {&raw_msgs[k]};
                MistralMessageNorm agg;
                agg.role = "tool";
                agg.tool_call_id = raw_msgs[k].tool_call_id;
                mistral5_aggregate_chunks_v15(one, agg.is_plain_string, agg.plain_text, agg.chunks);
                tmsgs.push_back(std::move(agg));
            }
            if (req.reorder_tool_results && !latest_call_ids.empty() && tmsgs.size() > 1u) {
                std::unordered_map<std::string, size_t> call_pos;
                for (size_t ci = 0; ci < latest_call_ids.size(); ++ci) {
                    call_pos.emplace(latest_call_ids[ci], ci);
                }
                std::vector<size_t> order(tmsgs.size());
                for (size_t oi = 0; oi < tmsgs.size(); ++oi) order[oi] = oi;
                std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                    auto ita = call_pos.find(tmsgs[a].tool_call_id);
                    auto itb = call_pos.find(tmsgs[b].tool_call_id);
                    const size_t pa = (ita != call_pos.end()) ? ita->second : std::numeric_limits<size_t>::max();
                    const size_t pb = (itb != call_pos.end()) ? itb->second : std::numeric_limits<size_t>::max();
                    return pa < pb;
                });
                std::vector<MistralMessageNorm> sorted;
                sorted.reserve(tmsgs.size());
                for (size_t oi : order) sorted.push_back(std::move(tmsgs[oi]));
                tmsgs = std::move(sorted);
            }
            for (auto& tm : tmsgs) msgs.push_back(std::move(tm));
            latest_call_ids.clear();
        }
        idx = end;
    }

    // Step 3: Build [AVAILABLE_TOOLS] JSON & [MODEL_SETTINGS] JSON (top-level keys sorted!)
    std::string tools_json;
    if (!req.tools.empty()) {
        tools_json = dump_json_python(mistral5_normalize_tools(req.tools));
    }

    JsonValue settings_obj = JsonValue::object();
    // Alphabetical top-level key order: "json_schema" (if set), then "reasoning_effort".
    // User's JSON schema internal property order is preserved verbatim!
    if (schema.has_value()) {
        settings_obj.set("json_schema", *schema);
    }
    settings_obj.set("reasoning_effort", JsonValue(effort));
    const std::string settings_json = dump_json_python(settings_obj);

    // Step 4: Find first_user_idx (tools & model_settings are emitted right before first [INST])
    int64_t first_user_idx = -1;
    for (size_t i = 0; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") {
            first_user_idx = static_cast<int64_t>(i);
            break;
        }
    }

    // Step 5: Emit segments starting with <s>
    std::vector<EncodeSegment> segs;
    segs.reserve(msgs.size() * 4u + 8u);
    mistral5_push_sp(segs, kMistralBos, "bos");

    for (size_t i = 0; i < msgs.size(); ++i) {
        auto& m = msgs[i];
        if (m.role == "system") {
            mistral5_push_sp(segs, kMistralSystemOpen, "sys/open");
            if (m.is_plain_string) {
                mistral5_push_dt(segs, std::move(m.plain_text), "sys/content");
            } else {
                mistral5_emit_chunks(segs, m.chunks, true, "sys/content", out_images, out_preprocessed);
            }
            mistral5_push_sp(segs, kMistralSystemClose, "sys/close");
        } else if (m.role == "user") {
            if (static_cast<int64_t>(i) == first_user_idx) {
                if (!tools_json.empty()) {
                    mistral5_push_sp(segs, kMistralToolsOpen, "tools/open");
                    mistral5_push_dt(segs, tools_json, "tools/json");
                    mistral5_push_sp(segs, kMistralToolsClose, "tools/close");
                }
                mistral5_push_sp(segs, kMistralModelSettingsOpen, "settings/open");
                mistral5_push_dt(segs, settings_json, "settings/json");
                mistral5_push_sp(segs, kMistralModelSettingsClose, "settings/close");
            }
            mistral5_push_sp(segs, kMistralInstOpen, "user/open");
            if (m.is_plain_string) {
                mistral5_push_dt(segs, std::move(m.plain_text), "user/content");
            } else {
                mistral5_emit_chunks(segs, m.chunks, true, "user/content", out_images, out_preprocessed);
            }
            mistral5_push_sp(segs, kMistralInstClose, "user/close");
        } else if (m.role == "assistant") {
            if (m.is_plain_string) {
                if (!m.plain_text.empty()) {
                    if (m.prefix) {
                        while (!m.plain_text.empty() && m.plain_text.back() == ' ') {
                            m.plain_text.pop_back();
                        }
                    }
                    mistral5_push_dt(segs, std::move(m.plain_text), "asst/content");
                }
            } else {
                mistral5_emit_chunks(segs, m.chunks, false, "asst/content", out_images, out_preprocessed);
            }
            for (auto& tc : m.tool_calls) {
                mistral5_push_sp(segs, kMistralToolCalls, "tc/open");
                mistral5_push_dt(segs, std::move(tc.name), "tc/name");
                mistral5_push_sp(segs, kMistralArgs, "tc/args");
                mistral5_push_dt(segs, std::move(tc.arguments_json), "tc/args_json");
            }
            if (!m.prefix) {
                mistral5_push_sp(segs, kMistralEos, "asst/eos");
            }
        } else if (m.role == "tool") {
            mistral5_push_sp(segs, kMistralToolResultsOpen, "tool/open");
            if (m.is_plain_string) {
                mistral5_push_dt(segs, std::move(m.plain_text), "tool/content");
            } else {
                mistral5_emit_chunks(segs, m.chunks, true, "tool/content", out_images, out_preprocessed);
            }
            mistral5_push_sp(segs, kMistralToolResultsClose, "tool/close");
        }
    }

    return segs;
}

std::string Mistral5ChatRenderer::render_string(
    const ChatTemplateRequest& req,
    std::vector<ExtractedImage>* out_images,
    std::vector<PixtralPreprocessedImage>* out_preprocessed,
    const PixtralImageConfig& img_cfg
) {
    auto segs = encode(req, out_images, out_preprocessed, img_cfg);
    size_t total = 0;
    for (const auto& s : segs) total += s.text.size();
    std::string out;
    out.reserve(total);
    for (const auto& s : segs) out += s.text;
    return out;
}

std::vector<int32_t> Mistral5ChatRenderer::to_tokens(
    const TekkenTokenizer& tokenizer,
    const std::vector<EncodeSegment>& segments
) {
    std::vector<int32_t> ids;
    std::string pending_dt;

    auto flush_dt = [&]() {
        if (pending_dt.empty()) return;
        auto seg_ids = tokenizer.encode_literal(pending_dt);
        ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
        pending_dt.clear();
    };

    for (const auto& seg : segments) {
        if (seg.text.empty()) continue;
        if (!seg.allow_special) {
            pending_dt += seg.text;
        } else {
            flush_dt();
            auto seg_ids = tokenizer.encode(seg.text, false, false, /*parse_special=*/true);
            ids.insert(ids.end(), seg_ids.begin(), seg_ids.end());
        }
    }
    flush_dt();
    return ids;
}

Mistral5RenderedTokens Mistral5ChatRenderer::render_tokens(
    const TekkenTokenizer& tokenizer,
    const ChatTemplateRequest& req
) {
    Mistral5RenderedTokens result;
    result.effective_reasoning_effort = normalize_reasoning_effort(
        req.enable_thinking, req.reasoning_effort);
    const PixtralImageConfig img_cfg = PixtralImageConfig::from_tokenizer(tokenizer);
    auto segs = encode(req, &result.extracted_images, &result.preprocessed_images, img_cfg);
    result.token_ids = to_tokens(tokenizer, segs);
    return result;
}

// ============================================================================
// Mistral5StreamParser ([THINK]/[/THINK] + [TOOL_CALLS]name[ARGS]{...})
// ============================================================================

namespace {

// Find earliest occurrence among a small list of candidate control tags in `sv`.
std::pair<size_t, std::string_view> find_earliest_tag(
    std::string_view sv,
    std::initializer_list<std::string_view> tags
) noexcept {
    size_t best_pos = std::string_view::npos;
    std::string_view best_tag;
    for (std::string_view t : tags) {
        const size_t p = sv.find(t);
        if (p != std::string_view::npos && p < best_pos) {
            best_pos = p;
            best_tag = t;
        }
    }
    return {best_pos, best_tag};
}

// Longest suffix of `sv` that is a proper prefix of any tag in `tags`.
size_t max_partial_suffix(
    std::string_view sv,
    std::initializer_list<std::string_view> tags
) noexcept {
    size_t best = 0;
    for (std::string_view t : tags) {
        const size_t p = partial_suffix_len(sv, t);
        if (p > best) best = p;
    }
    return best;
}

} // namespace

Mistral5StreamParser::Mistral5StreamParser(Mistral5StreamParserConfig cfg)
    : cfg_(std::move(cfg)) {
    reset();
}

void Mistral5StreamParser::reset() {
    phase_ = cfg_.start_in_thinking ? Phase::ThinkingStart : Phase::Content;
    utf8_pending_.clear();
    buf_.clear();
    cur_tool_name_.clear();
    cur_tool_call_id_.clear();
    cur_tool_args_.clear();
    emitted_tool_count_ = 0;
    finished_ = false;
}

void Mistral5StreamParser::drain_utf8(std::string_view incoming, bool is_eof, std::string& out_valid) {
    static constexpr std::string_view kReplacement = "\xEF\xBF\xBD";

    if (!incoming.empty()) {
        utf8_pending_.append(incoming.data(), incoming.size());
    }
    const size_t n = utf8_pending_.size();
    size_t i = 0;

    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(utf8_pending_[i]);
        if (b0 < 0x80u) {
            out_valid.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 2);
                i += 2;
            } else {
                out_valid += kReplacement;
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xE0u) b1_ok = (b1 >= 0xA0u && b1 <= 0xBFu);
            else if (b0 == 0xEDu) b1_ok = (b1 >= 0x80u && b1 <= 0x9Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(utf8_pending_[i + 2]);
            if ((b2 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 3);
                i += 3;
            } else {
                out_valid += kReplacement;
                i += 2;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b1 = static_cast<unsigned char>(utf8_pending_[i + 1]);
            bool b1_ok = true;
            if (b0 == 0xF0u) b1_ok = (b1 >= 0x90u && b1 <= 0xBFu);
            else if (b0 == 0xF4u) b1_ok = (b1 >= 0x80u && b1 <= 0x8Fu);
            else b1_ok = ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out_valid += kReplacement;
                ++i;
                continue;
            }
            if (i + 2 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b2 = static_cast<unsigned char>(utf8_pending_[i + 2]);
            if ((b2 & 0xC0u) != 0x80u) {
                out_valid += kReplacement;
                i += 2;
                continue;
            }
            if (i + 3 >= n) {
                if (is_eof) {
                    out_valid += kReplacement;
                    i = n;
                }
                break;
            }
            const unsigned char b3 = static_cast<unsigned char>(utf8_pending_[i + 3]);
            if ((b3 & 0xC0u) == 0x80u) {
                out_valid.append(utf8_pending_.data() + i, 4);
                i += 4;
            } else {
                out_valid += kReplacement;
                i += 3;
            }
            continue;
        }
        out_valid += kReplacement;
        ++i;
    }

    if (i > 0) {
        utf8_pending_.erase(0, i);
    }
}

void Mistral5StreamParser::finalize_current_tool_call(StreamDelta& delta) {
    std::string fn_name = utf8_strip(cur_tool_name_);
    std::string call_id = utf8_strip(cur_tool_call_id_);
    std::string raw_args = utf8_strip(cur_tool_args_);
    cur_tool_name_.clear();
    cur_tool_call_id_.clear();
    cur_tool_args_.clear();

    if (fn_name.empty()) return;

    const int32_t idx = emitted_tool_count_++;
    ToolCall tc;
    tc.index = idx;
    tc.id = !call_id.empty() ? std::move(call_id) : (cfg_.call_id_prefix + std::to_string(idx));
    tc.name = std::move(fn_name);
    if (raw_args.empty()) {
        tc.arguments_json = "{}";
    } else {
        try {
            JsonValue parsed = JsonValue::parse(raw_args);
            tc.arguments_json = dump_json_python(parsed);
        } catch (const std::exception&) {
            tc.arguments_json = std::move(raw_args);
        }
    }
    delta.tool_calls.push_back(std::move(tc));
}

void Mistral5StreamParser::append_literal_to_phase(std::string_view text, StreamDelta& delta) {
    if (text.empty() || phase_ == Phase::Done) return;
    switch (phase_) {
        case Phase::ThinkingStart:
            phase_ = Phase::InThinking;
            delta.reasoning_content.append(text.data(), text.size());
            break;
        case Phase::InThinking:
            delta.reasoning_content.append(text.data(), text.size());
            break;
        case Phase::Content:
            delta.content.append(text.data(), text.size());
            break;
        case Phase::ToolName:
            cur_tool_name_.append(text.data(), text.size());
            break;
        case Phase::ToolCallId:
            cur_tool_call_id_.append(text.data(), text.size());
            break;
        case Phase::ToolArgs:
            cur_tool_args_.append(text.data(), text.size());
            break;
        case Phase::Done:
            break;
    }
}

void Mistral5StreamParser::handle_control_transition(std::string_view tag, StreamDelta& delta) {
    if (tag == kMistralEos) {
        if (phase_ == Phase::ToolName || phase_ == Phase::ToolCallId || phase_ == Phase::ToolArgs) {
            finalize_current_tool_call(delta);
        }
        phase_ = Phase::Done;
        return;
    }
    if (tag == kMistralThinkOpen) {
        if (phase_ == Phase::ThinkingStart || phase_ == Phase::Content) {
            phase_ = Phase::InThinking;
        }
        return;
    }
    if (tag == kMistralThinkClose) {
        if (phase_ == Phase::ThinkingStart || phase_ == Phase::InThinking) {
            phase_ = Phase::Content;
        }
        return;
    }
    if (tag == kMistralToolCalls) {
        if (phase_ == Phase::ToolName || phase_ == Phase::ToolCallId || phase_ == Phase::ToolArgs) {
            finalize_current_tool_call(delta);
        }
        cur_tool_name_.clear();
        cur_tool_call_id_.clear();
        cur_tool_args_.clear();
        phase_ = Phase::ToolName;
        return;
    }
    if (tag == kMistralCallId) {
        if (phase_ == Phase::ToolName) {
            phase_ = Phase::ToolCallId;
        }
        return;
    }
    if (tag == kMistralArgs) {
        if (phase_ == Phase::ToolName || phase_ == Phase::ToolCallId) {
            phase_ = Phase::ToolArgs;
        }
        return;
    }
}

void Mistral5StreamParser::process_valid_utf8(std::string_view text, StreamDelta& delta) {
    if (text.empty() || phase_ == Phase::Done) return;
    buf_.append(text.data(), text.size());

    while (!buf_.empty() && phase_ != Phase::Done) {
        std::string_view sv(buf_);
        if (phase_ == Phase::ThinkingStart) {
            if (sv.starts_with(kMistralThinkOpen)) {
                buf_.erase(0, kMistralThinkOpen.size());
                phase_ = Phase::InThinking;
                continue;
            }
            if (sv.starts_with(kMistralThinkClose)) {
                buf_.erase(0, kMistralThinkClose.size());
                phase_ = Phase::Content;
                continue;
            }
            if (sv.starts_with(kMistralEos)) {
                buf_.erase(0, kMistralEos.size());
                phase_ = Phase::Done;
                break;
            }
            if (kMistralThinkOpen.starts_with(sv) ||
                kMistralThinkClose.starts_with(sv) ||
                kMistralEos.starts_with(sv)) {
                break; // Need more bytes to disambiguate
            }
            phase_ = Phase::InThinking;
            continue;
        }

        if (phase_ == Phase::InThinking) {
            auto [pos, tag] = find_earliest_tag(sv, {kMistralThinkClose, kMistralEos});
            if (pos != std::string_view::npos) {
                if (pos > 0) delta.reasoning_content.append(sv.data(), pos);
                buf_.erase(0, pos + tag.size());
                handle_control_transition(tag, delta);
                continue;
            }
            const size_t keep = max_partial_suffix(sv, {kMistralThinkClose, kMistralEos});
            const size_t safe = sv.size() - keep;
            if (safe > 0) {
                delta.reasoning_content.append(sv.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }

        if (phase_ == Phase::Content) {
            auto [pos, tag] = find_earliest_tag(sv, {kMistralThinkOpen, kMistralToolCalls, kMistralEos});
            if (pos != std::string_view::npos) {
                if (pos > 0) delta.content.append(sv.data(), pos);
                buf_.erase(0, pos + tag.size());
                handle_control_transition(tag, delta);
                continue;
            }
            const size_t keep = max_partial_suffix(sv, {kMistralThinkOpen, kMistralToolCalls, kMistralEos});
            const size_t safe = sv.size() - keep;
            if (safe > 0) {
                delta.content.append(sv.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }

        if (phase_ == Phase::ToolName) {
            auto [pos, tag] = find_earliest_tag(sv, {kMistralCallId, kMistralArgs, kMistralToolCalls, kMistralEos});
            if (pos != std::string_view::npos) {
                if (pos > 0) cur_tool_name_.append(sv.data(), pos);
                buf_.erase(0, pos + tag.size());
                handle_control_transition(tag, delta);
                continue;
            }
            const size_t keep = max_partial_suffix(sv, {kMistralCallId, kMistralArgs, kMistralToolCalls, kMistralEos});
            const size_t safe = sv.size() - keep;
            if (safe > 0) {
                cur_tool_name_.append(sv.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }

        if (phase_ == Phase::ToolCallId) {
            auto [pos, tag] = find_earliest_tag(sv, {kMistralArgs, kMistralToolCalls, kMistralEos});
            if (pos != std::string_view::npos) {
                if (pos > 0) cur_tool_call_id_.append(sv.data(), pos);
                buf_.erase(0, pos + tag.size());
                handle_control_transition(tag, delta);
                continue;
            }
            const size_t keep = max_partial_suffix(sv, {kMistralArgs, kMistralToolCalls, kMistralEos});
            const size_t safe = sv.size() - keep;
            if (safe > 0) {
                cur_tool_call_id_.append(sv.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }

        if (phase_ == Phase::ToolArgs) {
            auto [pos, tag] = find_earliest_tag(sv, {kMistralToolCalls, kMistralEos});
            if (pos != std::string_view::npos) {
                if (pos > 0) cur_tool_args_.append(sv.data(), pos);
                buf_.erase(0, pos + tag.size());
                handle_control_transition(tag, delta);
                continue;
            }
            const size_t keep = max_partial_suffix(sv, {kMistralToolCalls, kMistralEos});
            const size_t safe = sv.size() - keep;
            if (safe > 0) {
                cur_tool_args_.append(sv.data(), safe);
                buf_.erase(0, safe);
            }
            break;
        }
    }
}

void Mistral5StreamParser::flush_token_bytes_as_literal(bool is_eof, StreamDelta& delta) {
    if (utf8_pending_.empty()) return;
    std::string valid;
    drain_utf8("", is_eof, valid);
    if (!valid.empty()) {
        append_literal_to_phase(valid, delta);
    }
}

StreamDelta Mistral5StreamParser::feed(std::string_view chunk_bytes) {
    StreamDelta delta;
    if (finished_ || phase_ == Phase::Done || chunk_bytes.empty()) return delta;

    std::string valid;
    valid.reserve(chunk_bytes.size() + utf8_pending_.size());
    drain_utf8(chunk_bytes, false, valid);
    if (!valid.empty()) {
        process_valid_utf8(valid, delta);
    }
    return delta;
}

StreamDelta Mistral5StreamParser::feed_token(int32_t token_id, const TekkenTokenizer& tokenizer) {
    StreamDelta delta;
    if (finished_ || phase_ == Phase::Done || token_id < 0 || token_id >= tokenizer.vocab_size()) {
        return delta;
    }

    if (tokenizer.is_special(token_id)) {
        // Flush any buffered UTF-8 bytes from prior ordinary tokens before applying control transition
        flush_token_bytes_as_literal(true, delta);

        if (token_id == tokenizer.eos_id()) {
            handle_control_transition(kMistralEos, delta);
        } else if (token_id == tokenizer.think_open_id()) {
            handle_control_transition(kMistralThinkOpen, delta);
        } else if (token_id == tokenizer.think_close_id()) {
            handle_control_transition(kMistralThinkClose, delta);
        } else if (token_id == tokenizer.tool_calls_id()) {
            handle_control_transition(kMistralToolCalls, delta);
        } else if (token_id == tokenizer.call_id_token()) {
            handle_control_transition(kMistralCallId, delta);
        } else if (token_id == tokenizer.args_id()) {
            handle_control_transition(kMistralArgs, delta);
        }
        return delta;
    }

    std::string_view piece = tokenizer.token_bytes(token_id);
    if (!piece.empty()) {
        std::string valid;
        valid.reserve(piece.size() + utf8_pending_.size());
        drain_utf8(piece, false, valid);
        if (!valid.empty()) {
            append_literal_to_phase(valid, delta);
        }
    }
    return delta;
}

StreamDelta Mistral5StreamParser::finish() {
    StreamDelta delta;
    if (finished_) return delta;
    finished_ = true;

    if (phase_ == Phase::Done) {
        utf8_pending_.clear();
        buf_.clear();
        return delta;
    }

    std::string valid_tail;
    drain_utf8("", true, valid_tail);
    if (!valid_tail.empty()) {
        if (!buf_.empty()) {
            process_valid_utf8(valid_tail, delta);
        } else {
            // Check if valid_tail could complete a control tag in text mode, or flush literally
            process_valid_utf8(valid_tail, delta);
        }
    }

    if (!buf_.empty()) {
        std::string rem = std::move(buf_);
        buf_.clear();
        append_literal_to_phase(rem, delta);
    }

    if (phase_ == Phase::ToolName || phase_ == Phase::ToolCallId || phase_ == Phase::ToolArgs) {
        finalize_current_tool_call(delta);
    }

    phase_ = Phase::Done;
    return delta;
}

ParsedAssistantMessage Mistral5StreamParser::parse_complete(
    std::string_view full_text,
    const Mistral5StreamParserConfig& cfg
) {
    Mistral5StreamParser parser(cfg);
    StreamDelta d1 = parser.feed(full_text);
    StreamDelta d2 = parser.finish();
    ParsedAssistantMessage out;
    out.reasoning_content = std::move(d1.reasoning_content);
    out.reasoning_content += d2.reasoning_content;
    out.content = std::move(d1.content);
    out.content += d2.content;
    out.tool_calls = std::move(d1.tool_calls);
    for (auto& tc : d2.tool_calls) out.tool_calls.push_back(std::move(tc));
    return out;
}

ParsedAssistantMessage Mistral5StreamParser::parse_tokens(
    const std::vector<int32_t>& token_ids,
    const TekkenTokenizer& tokenizer,
    const Mistral5StreamParserConfig& cfg
) {
    Mistral5StreamParser parser(cfg);
    ParsedAssistantMessage out;
    for (int32_t id : token_ids) {
        StreamDelta d = parser.feed_token(id, tokenizer);
        out.reasoning_content += d.reasoning_content;
        out.content += d.content;
        for (auto& tc : d.tool_calls) out.tool_calls.push_back(std::move(tc));
    }
    StreamDelta fin = parser.finish();
    out.reasoning_content += fin.reasoning_content;
    out.content += fin.content;
    for (auto& tc : fin.tool_calls) out.tool_calls.push_back(std::move(tc));
    return out;
}

} // namespace hm
