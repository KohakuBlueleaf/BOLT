#include "bolt/scene/material_rules.hpp"

#include <cmath>
#include <stdexcept>

namespace bolt {

    namespace {

        [[noreturn]] void fail(std::size_t material, const std::string& what) {
            throw std::invalid_argument("materials: material " + std::to_string(material) +
                                        " " + what);
        }

        bool unit_interval(Real v) {
            return std::isfinite(v) && v >= 0.0 && v <= 1.0;
        }

    }  // namespace

    void validate_materials(const Scene& s) {
        const int textures = static_cast<int>(s.textures.size());
        auto texture_ok = [&](int t) { return t == -1 || (t >= 0 && t < textures); };
        for (std::size_t k = 0; k < s.materials.size(); ++k) {
            const Material& m = s.materials[k];
            if (!unit_interval(m.opacity.factor)) {
                fail(k, "has an alpha factor outside [0, 1]");
            }
            if (!unit_interval(m.opacity.cutoff)) {
                fail(k, "has an alpha cutoff outside [0, 1]");
            }
            if (!unit_interval(m.coat.factor)) {
                fail(k, "has a clear coat factor outside [0, 1]");
            }
            if (!unit_interval(m.coat.roughness)) {
                fail(k, "has a clear coat roughness outside [0, 1]");
            }
            if (!std::isfinite(m.normal.scale)) {
                fail(k, "has a normal scale that is not finite");
            }
            if (!texture_ok(m.base_texture) || !texture_ok(m.opacity.texture) ||
                !texture_ok(m.coat.factor_texture) || !texture_ok(m.coat.roughness_texture) ||
                !texture_ok(m.normal.texture)) {
                fail(k, "names a texture the scene does not have");
            }
        }
    }

    std::string unread_materials(const Scene& s, bool reads_opacity, bool reads_coat,
                                 bool reads_normal) {
        std::string opacity, coat, normal;
        for (std::size_t k = 0; k < s.materials.size(); ++k) {
            // Only a material a triangle uses can be met.
            bool used = false;
            for (const Triangle& t : s.triangles) {
                if (static_cast<std::size_t>(t.material) == k) {
                    used = true;
                    break;
                }
            }
            if (!used) {
                continue;
            }
            if (!reads_opacity && s.materials[k].opacity.partial()) {
                opacity += (opacity.empty() ? "" : ", ") + std::to_string(k);
            }
            if (!reads_coat && s.materials[k].coat.present()) {
                coat += (coat.empty() ? "" : ", ") + std::to_string(k);
            }
            if (!reads_normal && s.materials[k].normal.present()) {
                normal += (normal.empty() ? "" : ", ") + std::to_string(k);
            }
        }
        std::string what;
        if (!opacity.empty()) {
            what += "materials " + opacity + " have an alpha mode MASK or BLEND";
        }
        if (!coat.empty()) {
            what += (what.empty() ? "" : ", ") + std::string("materials ") + coat +
                    " a clear coat";
        }
        if (!normal.empty()) {
            what += (what.empty() ? "" : ", ") + std::string("materials ") + normal +
                    " a normal texture";
        }
        if (what.empty()) {
            return "";
        }
        return "scene " + s.name + ": " + what + ": not read yet by this stage";
    }

}  // namespace bolt
