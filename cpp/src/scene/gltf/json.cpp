#include "bolt/scene/json.hpp"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace bolt {

    namespace {

        class Reader {
        public:
            explicit Reader(const std::string& text) : s_(text) {}

            Json document() {
                Json v = value();
                space();
                if (at_ != s_.size()) {
                    fail("text after the document");
                }
                return v;
            }

        private:
            const std::string& s_;
            std::size_t at_ = 0;

            [[noreturn]] void fail(const std::string& what) const {
                throw std::invalid_argument("JSON: " + what + " at byte " + std::to_string(at_));
            }

            void space() {
                while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\t' || s_[at_] == '\n' || s_[at_] == '\r')) {
                    ++at_;
                }
            }

            char peek() {
                space();
                if (at_ >= s_.size()) {
                    fail("unexpected end");
                }
                return s_[at_];
            }

            void expect(char c) {
                if (peek() != c) {
                    fail(std::string("expected '") + c + "'");
                }
                ++at_;
            }

            void word(const char* w) {
                for (const char* p = w; *p != '\0'; ++p, ++at_) {
                    if (at_ >= s_.size() || s_[at_] != *p) {
                        fail(std::string("expected ") + w);
                    }
                }
            }

            Json value() {
                Json v;
                const char c = peek();
                if (c == '{') {
                    v.kind = Json::Kind::OBJECT;
                    ++at_;
                    if (peek() == '}') {
                        ++at_;
                        return v;
                    }
                    while (true) {
                        if (peek() != '"') {
                            fail("expected a member's name");
                        }
                        std::string key = string();
                        expect(':');
                        v.members[key] = value();
                        if (peek() == ',') {
                            ++at_;
                            continue;
                        }
                        expect('}');
                        return v;
                    }
                }
                if (c == '[') {
                    v.kind = Json::Kind::ARRAY;
                    ++at_;
                    if (peek() == ']') {
                        ++at_;
                        return v;
                    }
                    while (true) {
                        v.items.push_back(value());
                        if (peek() == ',') {
                            ++at_;
                            continue;
                        }
                        expect(']');
                        return v;
                    }
                }
                if (c == '"') {
                    v.kind = Json::Kind::STRING;
                    v.text = string();
                    return v;
                }
                if (c == 't') {
                    word("true");
                    v.kind = Json::Kind::BOOL;
                    v.boolean = true;
                    return v;
                }
                if (c == 'f') {
                    word("false");
                    v.kind = Json::Kind::BOOL;
                    return v;
                }
                if (c == 'n') {
                    word("null");
                    return v;
                }
                v.kind = Json::Kind::NUMBER;
                v.number = number();
                return v;
            }

            Real number() {
                const std::size_t start = at_;
                if (at_ < s_.size() && s_[at_] == '-') {
                    ++at_;
                }
                auto digits = [&] {
                    const std::size_t from = at_;
                    while (at_ < s_.size() && s_[at_] >= '0' && s_[at_] <= '9') {
                        ++at_;
                    }
                    if (at_ == from) {
                        fail("expected a digit");
                    }
                };
                digits();
                if (at_ < s_.size() && s_[at_] == '.') {
                    ++at_;
                    digits();
                }
                if (at_ < s_.size() && (s_[at_] == 'e' || s_[at_] == 'E')) {
                    ++at_;
                    if (at_ < s_.size() && (s_[at_] == '+' || s_[at_] == '-')) {
                        ++at_;
                    }
                    digits();
                }
                const std::string token = s_.substr(start, at_ - start);
                return static_cast<Real>(std::strtod(token.c_str(), nullptr));
            }

            unsigned hex4() {
                unsigned u = 0;
                for (int k = 0; k < 4; ++k, ++at_) {
                    if (at_ >= s_.size()) {
                        fail("unexpected end in \\u");
                    }
                    const char h = s_[at_];
                    u <<= 4;
                    if (h >= '0' && h <= '9') {
                        u |= static_cast<unsigned>(h - '0');
                    } else if (h >= 'a' && h <= 'f') {
                        u |= static_cast<unsigned>(h - 'a' + 10);
                    } else if (h >= 'A' && h <= 'F') {
                        u |= static_cast<unsigned>(h - 'A' + 10);
                    } else {
                        fail("bad \\u escape");
                    }
                }
                return u;
            }

            static void utf8(std::string& out, unsigned cp) {
                if (cp < 0x80) {
                    out += static_cast<char>(cp);
                } else if (cp < 0x800) {
                    out += static_cast<char>(0xC0 | (cp >> 6));
                    out += static_cast<char>(0x80 | (cp & 0x3F));
                } else if (cp < 0x10000) {
                    out += static_cast<char>(0xE0 | (cp >> 12));
                    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    out += static_cast<char>(0x80 | (cp & 0x3F));
                } else {
                    out += static_cast<char>(0xF0 | (cp >> 18));
                    out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
                    out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
                    out += static_cast<char>(0x80 | (cp & 0x3F));
                }
            }

            std::string string() {
                expect('"');
                std::string out;
                while (true) {
                    if (at_ >= s_.size()) {
                        fail("unterminated string");
                    }
                    const char c = s_[at_++];
                    if (c == '"') {
                        return out;
                    }
                    if (c != '\\') {
                        out += c;
                        continue;
                    }
                    if (at_ >= s_.size()) {
                        fail("unterminated escape");
                    }
                    const char e = s_[at_++];
                    switch (e) {
                        case '"':
                            out += '"';
                            break;
                        case '\\':
                            out += '\\';
                            break;
                        case '/':
                            out += '/';
                            break;
                        case 'b':
                            out += '\b';
                            break;
                        case 'f':
                            out += '\f';
                            break;
                        case 'n':
                            out += '\n';
                            break;
                        case 'r':
                            out += '\r';
                            break;
                        case 't':
                            out += '\t';
                            break;
                        case 'u': {
                            unsigned cp = hex4();
                            if (cp >= 0xD800 && cp < 0xDC00 && at_ + 1 < s_.size() && s_[at_] == '\\' &&
                                s_[at_ + 1] == 'u') {
                                at_ += 2;
                                const unsigned lo = hex4();
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                            utf8(out, cp);
                            break;
                        }
                        default:
                            fail("bad escape");
                    }
                }
            }
        };

    }  // namespace

    bool Json::has(const std::string& key) const {
        return find(key) != nullptr;
    }

    const Json* Json::find(const std::string& key) const {
        if (kind != Kind::OBJECT) {
            return nullptr;
        }
        const auto it = members.find(key);
        return it == members.end() ? nullptr : &it->second;
    }

    const Json& Json::at(const std::string& key) const {
        const Json* v = find(key);
        if (v == nullptr) {
            throw std::invalid_argument("JSON: no member '" + key + "'");
        }
        return *v;
    }

    Real Json::number_or(const std::string& key, Real otherwise) const {
        const Json* v = find(key);
        if (v == nullptr) {
            return otherwise;
        }
        if (!v->is_number()) {
            throw std::invalid_argument("JSON: member '" + key + "' is not a number");
        }
        return v->number;
    }

    long Json::integer_or(const std::string& key, long otherwise) const {
        const Json* v = find(key);
        if (v == nullptr) {
            return otherwise;
        }
        if (!v->is_number() || std::floor(v->number) != v->number) {
            throw std::invalid_argument("JSON: member '" + key + "' is not an integer");
        }
        return static_cast<long>(v->number);
    }

    std::string Json::string_or(const std::string& key, const std::string& otherwise) const {
        const Json* v = find(key);
        if (v == nullptr) {
            return otherwise;
        }
        if (!v->is_string()) {
            throw std::invalid_argument("JSON: member '" + key + "' is not a string");
        }
        return v->text;
    }

    Json parse_json(const std::string& text) {
        return Reader(text).document();
    }

}  // namespace bolt
