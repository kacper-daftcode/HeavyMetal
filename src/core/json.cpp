#include "hm/json.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace hm {
namespace {

class Parser {
public:
    static constexpr int kMaxDepth = JsonValue::kMaxDepth;

    explicit Parser(std::string_view src) : s_(src) {}

    JsonValue parse_root() {
        skip_ws();
        JsonValue v = parse_value(0);
        skip_ws();
        if (pos_ != s_.size()) {
            throw std::runtime_error("Trailing characters in JSON");
        }
        return v;
    }

private:
    std::string_view s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) {
            ++pos_;
        }
    }

    char peek() const {
        if (pos_ >= s_.size()) throw std::runtime_error("Unexpected EOF in JSON");
        return s_[pos_];
    }

    char get() {
        char c = peek();
        ++pos_;
        return c;
    }

    JsonValue parse_value(int depth) {
        if (depth > kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeded");
        }
        skip_ws();
        char c = peek();
        if (c == '{') return parse_object(depth);
        if (c == '[') return parse_array(depth);
        if (c == '"') return JsonValue(parse_string());
        if (c == 't') { expect("true"); return JsonValue(true); }
        if (c == 'f') { expect("false"); return JsonValue(false); }
        if (c == 'n') { expect("null"); return JsonValue(nullptr); }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number();
        throw std::runtime_error(std::string("Unexpected JSON char: ") + c);
    }

    void expect(std::string_view lit) {
        if (s_.substr(pos_, lit.size()) != lit) {
            throw std::runtime_error("Expected JSON literal: " + std::string(lit));
        }
        pos_ += lit.size();
    }

    uint32_t parse_hex4() {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = get();
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(10 + c - 'a');
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(10 + c - 'A');
            else throw std::runtime_error("Invalid hex escape in JSON string");
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7Fu) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    std::string parse_string() {
        if (get() != '"') throw std::runtime_error("Expected '\"'");
        std::string out;
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return out;
            if (c == '\\') {
                char esc = get();
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = parse_hex4();
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos_ + 1 >= s_.size() || s_[pos_] != '\\' || s_[pos_ + 1] != 'u') {
                                throw std::runtime_error("Unpaired high UTF-16 surrogate in JSON string");
                            }
                            pos_ += 2;
                            uint32_t lo = parse_hex4();
                            if (lo < 0xDC00u || lo > 0xDFFFu) {
                                throw std::runtime_error("Invalid low UTF-16 surrogate in JSON string");
                            }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                            throw std::runtime_error("Unpaired low UTF-16 surrogate in JSON string");
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: throw std::runtime_error("Invalid escape sequence in JSON string");
                }
            } else {
                out.push_back(c);
            }
        }
        throw std::runtime_error("Unterminated JSON string");
    }

    JsonValue parse_number() {
        size_t start = pos_;
        bool is_float = false;
        if (pos_ < s_.size() && s_[pos_] == '-') ++pos_;
        while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        if (pos_ < s_.size() && s_[pos_] == '.') {
            is_float = true;
            ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
        }
        std::string tok(s_.substr(start, pos_ - start));
        if (!is_float) {
            int64_t iv = 0;
            auto res = std::from_chars(tok.data(), tok.data() + tok.size(), iv);
            if (res.ec == std::errc{} && res.ptr == tok.data() + tok.size()) {
                return JsonValue(iv);
            }
        }
        char* end = nullptr;
        double dv = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size()) {
            throw std::runtime_error("Invalid JSON number: " + tok);
        }
        return JsonValue(dv);
    }

    JsonValue parse_array(int depth) {
        if (depth >= kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeded");
        }
        get(); // '['
        JsonValue::Array arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return JsonValue(std::move(arr)); }
        for (;;) {
            arr.push_back(parse_value(depth + 1));
            skip_ws();
            char c = get();
            if (c == ']') break;
            if (c != ',') throw std::runtime_error("Expected ',' or ']' in JSON array");
        }
        return JsonValue(std::move(arr));
    }

    JsonValue parse_object(int depth) {
        if (depth >= kMaxDepth) {
            throw std::runtime_error("JSON nesting depth exceeded");
        }
        get(); // '{'
        JsonValue::Object obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return JsonValue(std::move(obj)); }
        for (;;) {
            skip_ws();
            std::string key = parse_string();
            skip_ws();
            if (get() != ':') throw std::runtime_error("Expected ':' in JSON object");
            JsonValue val = parse_value(depth + 1);
            obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            char c = get();
            if (c == '}') break;
            if (c != ',') throw std::runtime_error("Expected ',' or '}' in JSON object");
        }
        return JsonValue(std::move(obj));
    }
};

void escape_string(std::string& out, std::string_view s) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
}

void dump_impl(const JsonValue& v, std::string& out, int indent, int depth) {
    if (v.is_null()) { out += "null"; return; }
    if (v.is_bool()) { out += (v.as_bool() ? "true" : "false"); return; }
    if (v.is_int()) { out += std::to_string(v.as_int()); return; }
    if (v.is_double()) {
        const double dv = v.as_double();
        if (!std::isfinite(dv)) {
            out += "null";
            return;
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.17g", dv);
        out += buf;
        return;
    }
    if (v.is_string()) { escape_string(out, v.as_string()); return; }
    if (v.is_array()) {
        const auto& a = v.as_array();
        if (a.empty()) { out += "[]"; return; }
        // Keep short primitive arrays on one line for readable manifests
        bool simple = a.size() <= 8;
        for (const auto& item : a) {
            if (item.is_object() || item.is_array()) { simple = false; break; }
        }
        out.push_back('[');
        for (size_t i = 0; i < a.size(); ++i) {
            if (i > 0) out += (simple || indent <= 0) ? ", " : ",";
            if (!simple && indent > 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent), ' ');
            }
            dump_impl(a[i], out, indent, depth + 1);
        }
        if (!simple && indent > 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent), ' ');
        }
        out.push_back(']');
        return;
    }
    if (v.is_object()) {
        const auto& o = v.as_object();
        if (o.empty()) { out += "{}"; return; }
        out.push_back('{');
        for (size_t i = 0; i < o.size(); ++i) {
            if (i > 0) out.push_back(',');
            if (indent > 0) {
                out.push_back('\n');
                out.append(static_cast<size_t>((depth + 1) * indent), ' ');
            }
            escape_string(out, o[i].first);
            out += (indent > 0 ? ": " : ":");
            dump_impl(o[i].second, out, indent, depth + 1);
        }
        if (indent > 0) {
            out.push_back('\n');
            out.append(static_cast<size_t>(depth * indent), ' ');
        }
        out.push_back('}');
    }
}

} // namespace

JsonValue JsonValue::parse(std::string_view text) {
    Parser p(text);
    return p.parse_root();
}

std::string JsonValue::dump(int indent) const {
    std::string out;
    dump_impl(*this, out, indent, 0);
    return out;
}

} // namespace hm
