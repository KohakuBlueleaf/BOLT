#include "kit_gltf.hpp"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace bolt {

    namespace {

        // The nearest binary32 of v, as its bits.
        std::uint32_t binary32(Real v) {
            if (v == 0.0 || !std::isfinite(v)) {
                return 0;
            }
            int e = 0;
            const Real m = std::frexp(std::fabs(v), &e);
            long mant = std::lround(std::ldexp(m, 24));
            if (mant == (1L << 24)) {
                mant >>= 1;
                ++e;
            }
            return (v < 0.0 ? 0x80000000u : 0u) | (static_cast<std::uint32_t>(e + 126) << 23) |
                   (static_cast<std::uint32_t>(mant) & 0x7FFFFFu);
        }

        void put(std::string& s, std::uint32_t v, int bytes) {
            for (int k = 0; k < bytes; ++k) {
                s += static_cast<char>((v >> (8 * k)) & 0xFF);
            }
        }

        std::string base64(const std::string& s) {
            static const char* digits =
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            std::string out;
            for (std::size_t k = 0; k < s.size(); k += 3) {
                const std::size_t n = std::min<std::size_t>(3, s.size() - k);
                std::uint32_t v = 0;
                for (std::size_t j = 0; j < 3; ++j) {
                    v = (v << 8) | (j < n ? static_cast<unsigned char>(s[k + j]) : 0u);
                }
                for (std::size_t j = 0; j < 4; ++j) {
                    out += j <= n ? digits[(v >> (18 - 6 * j)) & 63] : '=';
                }
            }
            return out;
        }

        std::string number(Real v) {
            std::ostringstream o;
            o.precision(17);
            o << v;
            return o.str();
        }

    }  // namespace

    std::string KitGltf::add_view(const std::string& data) {
        while (bin_.size() % 4 != 0) {
            bin_ += '\0';
        }
        const std::string view = std::string(view_count_ > 0 ? "," : "") +
                                 "{\"buffer\":0,\"byteOffset\":" + std::to_string(bin_.size()) +
                                 ",\"byteLength\":" + std::to_string(data.size()) + "}";
        bin_ += data;
        views_ += view;
        return std::to_string(view_count_++);
    }

    int KitGltf::accessor(const std::string& data, int component_type, int count, const char* type,
                          const std::string& extra) {
        const std::string view = add_view(data);
        accessors_ += std::string(accessor_count_ > 0 ? "," : "") + "{\"bufferView\":" + view +
                      ",\"componentType\":" + std::to_string(component_type) +
                      ",\"count\":" + std::to_string(count) + ",\"type\":\"" + type + "\"" + extra +
                      "}";
        return accessor_count_++;
    }

    int KitGltf::mesh(const std::vector<Vec3>& position, const std::vector<Vec2>& uv,
                      const std::vector<unsigned>& index, int material,
                      const std::vector<Vec3>& normal, const std::vector<Vec3>& tangent) {
        std::string pos, tex, idx;
        Vec3 lo = position[0], hi = position[0];
        for (const Vec3& p : position) {
            for (const Real v : {p.x, p.y, p.z}) {
                put(pos, binary32(v), 4);
            }
            lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
            hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
        }
        for (const Vec2& t : uv) {
            put(tex, binary32(t.x), 4);
            put(tex, binary32(t.y), 4);
        }
        for (const unsigned i : index) {
            put(idx, i, 4);
        }
        const int a_pos = accessor(pos, 5126, static_cast<int>(position.size()), "VEC3", "");
        const int a_idx = accessor(idx, 5125, static_cast<int>(index.size()), "SCALAR", "");
        std::string attrs = "\"POSITION\":" + std::to_string(a_pos);
        if (!uv.empty()) {
            attrs += ",\"TEXCOORD_0\":" +
                     std::to_string(accessor(tex, 5126, static_cast<int>(uv.size()), "VEC2", ""));
        }
        if (!normal.empty()) {
            std::string data;
            for (const Vec3& n : normal) {
                for (const Real v : {n.x, n.y, n.z}) {
                    put(data, binary32(v), 4);
                }
            }
            attrs += ",\"NORMAL\":" +
                     std::to_string(accessor(data, 5126, static_cast<int>(normal.size()), "VEC3", ""));
        }
        if (!tangent.empty()) {
            std::string data;
            for (const Vec3& t : tangent) {
                for (const Real v : {t.x, t.y, t.z, Real(1.0)}) {
                    put(data, binary32(v), 4);
                }
            }
            attrs += ",\"TANGENT\":" +
                     std::to_string(accessor(data, 5126, static_cast<int>(tangent.size()), "VEC4", ""));
        }
        meshes_ += std::string(mesh_count_ > 0 ? "," : "") + "{\"primitives\":[{\"attributes\":{" +
                   attrs + "},\"indices\":" + std::to_string(a_idx) +
                   ",\"material\":" + std::to_string(material) + "}]}";
        return mesh_count_++;
    }

    void KitGltf::node(int mesh, Vec3 t) {
        nodes_ += std::string(node_count_ > 0 ? "," : "") + "{\"mesh\":" + std::to_string(mesh) +
                  ",\"translation\":[" + number(t.x) + "," + number(t.y) + "," + number(t.z) + "]}";
        ++node_count_;
    }

    int KitGltf::material(const std::string& members) {
        materials_ += std::string(material_count_ > 0 ? "," : "") + "{" + members + "}";
        return material_count_++;
    }

    int KitGltf::texture(const Image& image, bool clamp) {
        const int source = texture_count_;
        images_ += std::string(texture_count_ > 0 ? "," : "") +
                   "{\"uri\":\"data:image/png;base64," + base64(encode_png(image)) + "\"}";
        const std::string wrap = clamp ? "33071" : "10497";
        textures_ += std::string(texture_count_ > 0 ? "," : "") + "{\"sampler\":" +
                     std::to_string(source) + ",\"source\":" + std::to_string(source) + "}";
        samplers_ += std::string(texture_count_ > 0 ? "," : "") + "{\"wrapS\":" + wrap +
                     ",\"wrapT\":" + wrap + ",\"magFilter\":9729}";
        return texture_count_++;
    }

    void KitGltf::region_line(const std::string& line) {
        regions_ += line + "\n";
    }

    GltfScene KitGltf::load(const std::string& name, int width, int height) const {
        std::ostringstream roots;
        for (int k = 0; k < node_count_; ++k) {
            roots << (k > 0 ? "," : "") << k;
        }
        std::string json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[" +
                           roots.str() + "]}],\"nodes\":[" + nodes_ + "],\"meshes\":[" + meshes_ +
                           "],\"materials\":[" + materials_ + "]";
        if (texture_count_ > 0) {
            json += ",\"textures\":[" + textures_ + "],\"images\":[" + images_ +
                    "],\"samplers\":[" + samplers_ + "]";
        }
        json += ",\"bufferViews\":[" + views_ + "],\"accessors\":[" + accessors_ +
                "],\"buffers\":[{\"byteLength\":" + std::to_string(bin_.size()) +
                ",\"uri\":\"data:application/octet-stream;base64," + base64(bin_) + "\"}]}";
        const std::filesystem::path dir =
            std::filesystem::temp_directory_path() /
            ("bolt_kit_gltf_" + std::to_string(::getpid()) + "_" + name);
        std::filesystem::create_directories(dir);
        const std::string path = (dir / (name + ".gltf")).string();
        std::ofstream(path) << json;
        std::ofstream(dir / (name + ".regions")) << regions_;
        try {
            GltfScene g = load_gltf(path, width, height);
            std::filesystem::remove_all(dir);
            return g;
        } catch (...) {
            std::filesystem::remove_all(dir);
            throw;
        }
    }

}  // namespace bolt
