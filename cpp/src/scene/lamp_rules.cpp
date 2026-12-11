#include "bolt/scene/lamp_rules.hpp"

#include <cmath>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        [[noreturn]] void fail(const std::string& what) {
            throw std::invalid_argument("lamps: " + what);
        }

        bool channel_ok(Colour c) {
            for (const Real v : {c.x, c.y, c.z}) {
                if (!(std::isfinite(v) && v >= 0.0)) {
                    return false;
                }
            }
            return true;
        }

        void unit(Vec3 v, const std::string& who, const char* what) {
            if (!(std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z)) ||
                std::fabs(length(v) - 1.0) > numerics().region_unit_length) {
                fail(who + "'s " + what + " is not a unit vector");
            }
        }

    }  // namespace

    void validate_lamps(const Scene& s) {
        for (std::size_t k = 0; k < s.points.size(); ++k) {
            const std::string who = "point light " + std::to_string(k);
            if (!channel_ok(s.points[k].intensity)) {
                fail(who + " has a negative or non-finite intensity");
            }
        }
        for (std::size_t k = 0; k < s.spots.size(); ++k) {
            const SpotLamp& l = s.spots[k];
            const std::string who = "spot light " + std::to_string(k);
            if (!channel_ok(l.intensity)) {
                fail(who + " has a negative or non-finite intensity");
            }
            unit(l.axis, who, "axis");
            if (!(0.0 <= l.inner_angle && l.inner_angle <= l.outer_angle && l.outer_angle <= PI)) {
                fail(who + " has a cone that is not 0 <= inner <= outer <= pi");
            }
        }
        for (std::size_t k = 0; k < s.directionals.size(); ++k) {
            const DirectionalLamp& l = s.directionals[k];
            const std::string who = "directional light " + std::to_string(k);
            if (!channel_ok(l.irradiance)) {
                fail(who + " has a negative or non-finite irradiance");
            }
            unit(l.direction, who, "direction");
            if (!(0.0 <= l.half_angle && l.half_angle < 0.5 * PI)) {
                fail(who + " has an angular size outside [0, pi / 2)");
            }
        }
        if (!s.sky.empty()) {
            if (s.sky.width < 1 || s.sky.height < 1 ||
                s.sky.rgb.size() != 3 * static_cast<std::size_t>(s.sky.width) *
                                        static_cast<std::size_t>(s.sky.height)) {
                fail("the sky map's array is not 3 x width x height");
            }
            for (const Real v : s.sky.rgb) {
                if (!(std::isfinite(v) && v >= 0.0)) {
                    fail("the sky map holds a negative or non-finite value");
                }
            }
            if (s.environment.x != 0.0 || s.environment.y != 0.0 || s.environment.z != 0.0) {
                fail("the scene has a sky map and a non-zero constant environment: one or "
                     "the other");
            }
        }
    }

    std::string unread_lamps(const Scene& s) {
        std::string what;
        auto add = [&](std::size_t n, const char* name) {
            if (n > 0) {
                what += (what.empty() ? "" : ", ") + std::to_string(n) + " " + name +
                        (n > 1 ? "s" : "");
            }
        };
        add(s.points.size(), "point light");
        add(s.spots.size(), "spot light");
        add(s.directionals.size(), "directional light");
        if (!s.sky.empty()) {
            what += (what.empty() ? "" : " and ") + std::string("a sky map");
        }
        if (what.empty()) {
            return "";
        }
        return "scene " + s.name + " carries " + what +
               ": lamps with no geometry and a sky map are not read yet by this stage";
    }

}  // namespace bolt
