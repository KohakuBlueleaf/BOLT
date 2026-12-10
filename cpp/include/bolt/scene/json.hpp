// A JSON document read into a tree (RFC 8259): the reader of a glTF file's JSON part.
// Numbers are kept as Real; strings with their escapes resolved (\uXXXX as UTF-8).
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bolt/core/real.hpp"

namespace bolt {

    struct Json {
        enum class Kind { NUL, BOOL, NUMBER, STRING, ARRAY, OBJECT };
        Kind kind = Kind::NUL;
        bool boolean = false;
        Real number = 0.0;
        std::string text;
        std::vector<Json> items;
        std::map<std::string, Json> members;

        bool is_object() const { return kind == Kind::OBJECT; }
        bool is_array() const { return kind == Kind::ARRAY; }
        bool is_number() const { return kind == Kind::NUMBER; }
        bool is_string() const { return kind == Kind::STRING; }
        // Whether an object has the member `key`.
        bool has(const std::string& key) const;
        // The member `key` of an object; throws std::invalid_argument naming it when
        // absent or when this is not an object.
        const Json& at(const std::string& key) const;
        // The member `key`, or nullptr when absent (or this is not an object).
        const Json* find(const std::string& key) const;
        // The member `key` as a number, or `otherwise` when absent; throws when present
        // and not a number.
        Real number_or(const std::string& key, Real otherwise) const;
        // The member `key` as an integer (a number with no fraction), or `otherwise`.
        long integer_or(const std::string& key, long otherwise) const;
        // The member `key` as a string, or `otherwise`.
        std::string string_or(const std::string& key, const std::string& otherwise) const;
    };

    // The document in `text`; throws std::invalid_argument with the byte offset of the
    // first fault.
    Json parse_json(const std::string& text);

}  // namespace bolt
