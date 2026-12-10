#include "gltf_document.hpp"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace bolt {

    namespace {

        constexpr std::uint32_t GLB_MAGIC = 0x46546C67;   // "glTF"
        constexpr std::uint32_t CHUNK_JSON = 0x4E4F534A;  // "JSON"
        constexpr std::uint32_t CHUNK_BIN = 0x004E4942;   // "BIN\0"

        std::string read_file(const std::string& path) {
            std::ifstream in(path, std::ios::binary);
            if (!in) {
                throw std::invalid_argument("glTF: cannot open " + path);
            }
            std::ostringstream all;
            all << in.rdbuf();
            return all.str();
        }

        std::uint32_t le32(const std::string& s, std::size_t at) {
            std::uint32_t u = 0;
            for (int k = 3; k >= 0; --k) {
                u = (u << 8) | static_cast<unsigned char>(s[at + static_cast<std::size_t>(k)]);
            }
            return u;
        }

        std::string percent_decode(const std::string& s) {
            std::string out;
            for (std::size_t k = 0; k < s.size(); ++k) {
                if (s[k] == '%' && k + 2 < s.size()) {
                    out += static_cast<char>(std::stoi(s.substr(k + 1, 2), nullptr, 16));
                    k += 2;
                } else {
                    out += s[k];
                }
            }
            return out;
        }

        std::string base64_decode(const std::string& s) {
            std::string out;
            unsigned bits = 0;
            int have = 0;
            for (const char c : s) {
                int v;
                if (c >= 'A' && c <= 'Z') {
                    v = c - 'A';
                } else if (c >= 'a' && c <= 'z') {
                    v = c - 'a' + 26;
                } else if (c >= '0' && c <= '9') {
                    v = c - '0' + 52;
                } else if (c == '+' || c == '-') {
                    v = 62;
                } else if (c == '/' || c == '_') {
                    v = 63;
                } else {
                    continue;  // '=' and whitespace
                }
                bits = (bits << 6) | static_cast<unsigned>(v);
                have += 6;
                if (have >= 8) {
                    have -= 8;
                    out += static_cast<char>((bits >> have) & 0xFF);
                }
            }
            return out;
        }

        // An IEEE binary32 given as its bits, exactly, as a Real.
        Real decode_binary32(std::uint32_t bits) {
            const bool negative = (bits >> 31) != 0;
            const int exponent = static_cast<int>((bits >> 23) & 0xFF);
            const std::uint32_t mantissa = bits & 0x7FFFFF;
            Real v;
            if (exponent == 0xFF) {
                v = mantissa == 0 ? std::numeric_limits<Real>::infinity()
                                  : std::numeric_limits<Real>::quiet_NaN();
            } else if (exponent == 0) {
                v = std::ldexp(static_cast<Real>(mantissa), -149);
            } else {
                v = std::ldexp(static_cast<Real>(mantissa | 0x800000), exponent - 150);
            }
            return negative ? -v : v;
        }

        int component_size(int type) {
            switch (type) {
                case 5120:
                case 5121: return 1;
                case 5122:
                case 5123: return 2;
                case 5125:
                case 5126: return 4;
                default:
                    throw std::invalid_argument("glTF: unknown componentType " +
                                                std::to_string(type));
            }
        }

        int type_components(const std::string& t) {
            if (t == "SCALAR") return 1;
            if (t == "VEC2") return 2;
            if (t == "VEC3") return 3;
            if (t == "VEC4") return 4;
            throw std::invalid_argument("glTF: accessor type " + t + " is not read");
        }

        // The component at `p` of the given componentType as a Real (normalized
        // integers mapped by the specification).
        Real decode_component(const char* p, int type, bool normalized) {
            const std::string bytes(p, static_cast<std::size_t>(component_size(type)));
            std::uint32_t u = 0;
            for (std::size_t k = bytes.size(); k-- > 0;) {
                u = (u << 8) | static_cast<unsigned char>(bytes[k]);
            }
            switch (type) {
                case 5126: return decode_binary32(u);
                case 5120: {
                    const Real c = static_cast<std::int8_t>(u);
                    return normalized ? std::fmax(c / 127.0, -1.0) : c;
                }
                case 5121: return normalized ? u / 255.0 : static_cast<Real>(u);
                case 5122: {
                    const Real c = static_cast<std::int16_t>(u);
                    return normalized ? std::fmax(c / 32767.0, -1.0) : c;
                }
                case 5123: return normalized ? u / 65535.0 : static_cast<Real>(u);
                default: return normalized ? u / 4294967295.0 : static_cast<Real>(u);
            }
        }

        struct Layout {
            int view = -1;
            int count = 0, type = 0, size = 0, components = 0;
            std::size_t offset = 0, stride = 0;
            bool normalized = false;
        };

    }  // namespace

    GltfDocument::GltfDocument(const std::string& path) {
        const std::size_t slash = path.find_last_of('/');
        directory_ = slash == std::string::npos ? "" : path.substr(0, slash + 1);
        const std::string file = read_file(path);
        std::string json_text, bin;
        if (file.size() >= 12 && le32(file, 0) == GLB_MAGIC) {
            if (le32(file, 4) != 2) {
                throw std::invalid_argument("glTF: a .glb of version other than 2");
            }
            const std::size_t total = std::min<std::size_t>(le32(file, 8), file.size());
            for (std::size_t at = 12; at + 8 <= total;) {
                const std::size_t len = le32(file, at);
                const std::uint32_t kind = le32(file, at + 4);
                if (at + 8 + len > total) {
                    throw std::invalid_argument("glTF: a .glb chunk past the end");
                }
                if (kind == CHUNK_JSON && json_text.empty()) {
                    json_text = file.substr(at + 8, len);
                } else if (kind == CHUNK_BIN && bin.empty()) {
                    bin = file.substr(at + 8, len);
                }
                at += 8 + ((len + 3) / 4) * 4;
            }
        } else {
            json_text = file;
        }
        root_ = parse_json(json_text);
        if (!root_.is_object()) {
            throw std::invalid_argument("glTF: the document is not an object");
        }
        if (const Json* bs = root_.find("buffers")) {
            for (std::size_t i = 0; i < bs->items.size(); ++i) {
                const Json& b = bs->items[i];
                std::string data;
                if (const Json* uri = b.find("uri")) {
                    data = uri_bytes(uri->text);
                } else if (i == 0 && !bin.empty()) {
                    data = bin;
                } else {
                    throw std::invalid_argument("glTF: buffer " + std::to_string(i) +
                                                " has no data");
                }
                if (data.size() < static_cast<std::size_t>(b.integer_or("byteLength", 0))) {
                    throw std::invalid_argument("glTF: buffer " + std::to_string(i) +
                                                " is shorter than its byteLength");
                }
                buffers_.push_back(std::move(data));
            }
        }
    }

    std::string GltfDocument::uri_bytes(const std::string& uri) const {
        if (uri.rfind("data:", 0) == 0) {
            const std::size_t comma = uri.find(',');
            if (comma == std::string::npos) {
                throw std::invalid_argument("glTF: a data URI with no data");
            }
            return base64_decode(uri.substr(comma + 1));
        }
        return read_file(directory_ + percent_decode(uri));
    }

    std::string GltfDocument::view_bytes(int index) const {
        const Json& views = root_.at("bufferViews");
        if (index < 0 || static_cast<std::size_t>(index) >= views.items.size()) {
            throw std::invalid_argument("glTF: no bufferView " + std::to_string(index));
        }
        const Json& v = views.items[static_cast<std::size_t>(index)];
        const long b = v.integer_or("buffer", 0);
        const std::size_t at = static_cast<std::size_t>(v.integer_or("byteOffset", 0));
        const std::size_t len = static_cast<std::size_t>(v.at("byteLength").number);
        if (b < 0 || static_cast<std::size_t>(b) >= buffers_.size() ||
            at + len > buffers_[static_cast<std::size_t>(b)].size()) {
            throw std::invalid_argument("glTF: bufferView " + std::to_string(index) +
                                        " lies outside its buffer");
        }
        return buffers_[static_cast<std::size_t>(b)].substr(at, len);
    }

    bool GltfDocument::is_sparse(int index) const {
        return root_.at("accessors").items.at(static_cast<std::size_t>(index)).has("sparse");
    }

    namespace {

        Layout layout_of(const Json& root, int index) {
            const Json& accessors = root.at("accessors");
            if (index < 0 || static_cast<std::size_t>(index) >= accessors.items.size()) {
                throw std::invalid_argument("glTF: no accessor " + std::to_string(index));
            }
            const Json& a = accessors.items[static_cast<std::size_t>(index)];
            Layout l;
            l.count = static_cast<int>(a.at("count").number);
            l.type = static_cast<int>(a.at("componentType").number);
            l.size = component_size(l.type);
            l.components = type_components(a.at("type").text);
            l.normalized = a.has("normalized") && a.at("normalized").boolean;
            l.offset = static_cast<std::size_t>(a.integer_or("byteOffset", 0));
            if (const Json* bv = a.find("bufferView")) {
                l.view = static_cast<int>(bv->number);
                l.stride = static_cast<std::size_t>(
                    root.at("bufferViews")
                        .items.at(static_cast<std::size_t>(l.view))
                        .integer_or("byteStride", 0));
            }
            if (l.stride == 0) {
                l.stride = static_cast<std::size_t>(l.size * l.components);
            }
            return l;
        }

    }  // namespace

    Accessed GltfDocument::read(int index) const {
        const Layout l = layout_of(root_, index);
        Accessed out;
        out.components = l.components;
        out.values.assign(static_cast<std::size_t>(l.count * l.components), 0.0);
        if (l.view < 0 || l.count == 0) {
            return out;  // an accessor with no buffer view is zeros
        }
        const std::string bytes = view_bytes(l.view);
        const std::size_t last =
            l.offset + l.stride * static_cast<std::size_t>(l.count - 1) +
            static_cast<std::size_t>(l.size * l.components);
        if (last > bytes.size()) {
            throw std::invalid_argument("glTF: accessor " + std::to_string(index) +
                                        " reads past its bufferView");
        }
        for (int e = 0; e < l.count; ++e) {
            for (int c = 0; c < l.components; ++c) {
                const std::size_t at = l.offset + l.stride * static_cast<std::size_t>(e) +
                                       static_cast<std::size_t>(c * l.size);
                out.values[static_cast<std::size_t>(e * l.components + c)] =
                    decode_component(bytes.data() + at, l.type, l.normalized);
            }
        }
        return out;
    }

    std::vector<std::uint32_t> GltfDocument::read_indices(int index) const {
        const Layout l = layout_of(root_, index);
        if (l.components != 1 || l.type == 5126 || l.type == 5120 || l.type == 5122) {
            throw std::invalid_argument("glTF: indices accessor " + std::to_string(index) +
                                        " is not unsigned scalar integers");
        }
        std::vector<std::uint32_t> out(static_cast<std::size_t>(l.count), 0);
        if (l.view < 0 || l.count == 0) {
            return out;
        }
        const std::string bytes = view_bytes(l.view);
        const std::size_t last = l.offset + l.stride * static_cast<std::size_t>(l.count - 1) +
                                 static_cast<std::size_t>(l.size);
        if (last > bytes.size()) {
            throw std::invalid_argument("glTF: accessor " + std::to_string(index) +
                                        " reads past its bufferView");
        }
        for (int e = 0; e < l.count; ++e) {
            const std::size_t at = l.offset + l.stride * static_cast<std::size_t>(e);
            std::uint32_t u = 0;
            for (int k = l.size - 1; k >= 0; --k) {
                u = (u << 8) | static_cast<unsigned char>(bytes[at + static_cast<std::size_t>(k)]);
            }
            out[static_cast<std::size_t>(e)] = u;
        }
        return out;
    }

}  // namespace bolt
