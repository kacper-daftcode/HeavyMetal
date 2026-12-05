#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace hm {

// Minimal, zero-dependency RFC-8259 JSON DOM preserving object key insertion order.
class JsonValue {
public:
    using Array = std::vector<JsonValue>;
    using Object = std::vector<std::pair<std::string, JsonValue>>;

    JsonValue() : data_(std::monostate{}) {}
    JsonValue(std::nullptr_t) : data_(std::monostate{}) {}
    JsonValue(bool b) : data_(b) {}
    JsonValue(int v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(int64_t v) : data_(v) {}
    JsonValue(uint64_t v) : data_(static_cast<int64_t>(v)) {}
    JsonValue(double v) : data_(v) {}
    JsonValue(const char* s) : data_(std::string(s)) {}
    JsonValue(std::string s) : data_(std::move(s)) {}
    JsonValue(Array a) : data_(std::move(a)) {}
    JsonValue(Object o) : data_(std::move(o)) {}

    static JsonValue object() { return JsonValue(Object{}); }
    static JsonValue array() { return JsonValue(Array{}); }

    bool is_null() const noexcept { return std::holds_alternative<std::monostate>(data_); }
    bool is_bool() const noexcept { return std::holds_alternative<bool>(data_); }
    bool is_int() const noexcept { return std::holds_alternative<int64_t>(data_); }
    bool is_double() const noexcept { return std::holds_alternative<double>(data_); }
    bool is_number() const noexcept { return is_int() || is_double(); }
    bool is_string() const noexcept { return std::holds_alternative<std::string>(data_); }
    bool is_array() const noexcept { return std::holds_alternative<Array>(data_); }
    bool is_object() const noexcept { return std::holds_alternative<Object>(data_); }

    bool as_bool() const { return std::get<bool>(data_); }
    int64_t as_int() const {
        if (auto* p = std::get_if<int64_t>(&data_)) return *p;
        if (auto* p = std::get_if<double>(&data_)) return static_cast<int64_t>(*p);
        throw std::runtime_error("JsonValue is not a number");
    }
    double as_double() const {
        if (auto* p = std::get_if<double>(&data_)) return *p;
        if (auto* p = std::get_if<int64_t>(&data_)) return static_cast<double>(*p);
        throw std::runtime_error("JsonValue is not a number");
    }
    const std::string& as_string() const { return std::get<std::string>(data_); }
    const Array& as_array() const { return std::get<Array>(data_); }
    Array& as_array() { return std::get<Array>(data_); }
    const Object& as_object() const { return std::get<Object>(data_); }
    Object& as_object() { return std::get<Object>(data_); }

    const JsonValue* find(std::string_view key) const noexcept {
        if (!is_object()) return nullptr;
        for (const auto& [k, v] : as_object()) {
            if (k == key) return &v;
        }
        return nullptr;
    }

    const JsonValue& at(std::string_view key) const {
        if (const JsonValue* p = find(key)) return *p;
        throw std::runtime_error("Missing JSON key: " + std::string(key));
    }

    void set(std::string key, JsonValue val) {
        auto& obj = as_object();
        for (auto& [k, v] : obj) {
            if (k == key) { v = std::move(val); return; }
        }
        obj.emplace_back(std::move(key), std::move(val));
    }

    void push_back(JsonValue val) {
        as_array().push_back(std::move(val));
    }

    static constexpr int kMaxDepth = 128;

    static JsonValue parse(std::string_view text);
    std::string dump(int indent = 2) const;

private:
    std::variant<std::monostate, bool, int64_t, double, std::string, Array, Object> data_;
};

} // namespace hm
