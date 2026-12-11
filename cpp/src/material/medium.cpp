#include "bolt/material/medium.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "bolt/core/squares.hpp"

namespace bolt {

    Real flight_depth(Real u) {
        return -std::log(1.0 - u);
    }

    Real flight_distance(Real u, Real sigma) {
        return flight_depth(u) / sigma;
    }

    Real flight_density(Real t, Real sigma) {
        return sigma * std::exp(-sigma * t);
    }

    Real transmittance(Real sigma, Real l) {
        return std::exp(-sigma * l);
    }

    Real phase(Real cos, Real g) {
        const Real q = 1.0 + g * g - 2.0 * g * cos;
        return (1.0 - g * g) / (4.0 * PI * q * std::sqrt(q));
    }

    Real phase_half_power_solid_angle(Real g) {
        const Real a = std::abs(g);
        if (!(a > 0.0)) {
            return 4.0 * PI;
        }
        // p(c) = p(1) / 2: (1 + g^2 - 2 g c)^(3/2) = 2 (1 - g)^3.
        const Real c = (1.0 + a * a - std::cbrt(4.0) * (1.0 - a) * (1.0 - a)) / (2.0 * a);
        return c > -1.0 ? 2.0 * PI * (1.0 - c) : 4.0 * PI;
    }

    Real phase_cos(Real u, Real g) {
        // cos = (1 + g^2 - s^2) / (2 g), s = (1 - g^2) / (1 + g c), c = 2 u - 1,
        // expanded so that the division by g cancels.
        const Real c = 2.0 * u - 1.0;
        const Real a = 1.0 + g * c;
        const Real cos = (c + 0.5 * g * (c * c + 3.0) + g * g * c +
                          0.5 * g * g * g * (c * c - 1.0)) /
                         (a * a);
        return std::min<Real>(1.0, std::max<Real>(-1.0, cos));
    }

    Vec3 phase_direction(Vec3 along, Real g, Vec2 u) {
        const Real cos = phase_cos(u.x, g);
        const Real sin = std::sqrt(std::max<Real>(0.0, 1.0 - cos * cos));
        const Real phi = 2.0 * PI * u.y;
        // Two axes across `along`, a function of `along` alone.
        const Vec3 x = std::abs(along.x) < 0.5 ? Vec3{1.0, 0.0, 0.0}
                                               : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(x - dot(x, along) * along);
        const Vec3 t2 = cross(along, t1);
        return normalize((sin * std::cos(phi)) * t1 + (sin * std::sin(phi)) * t2 +
                         cos * along);
    }

    void validate_media(const Scene& s) {
        std::vector<int> filled(s.regions.size(), 0);
        for (std::size_t m = 0; m < s.media.size(); ++m) {
            const Medium& md = s.media[m];
            const std::string which = "scene " + s.name + ": medium " + std::to_string(m);
            if (md.region < 0 || md.region >= static_cast<int>(s.regions.size()) ||
                filled[static_cast<std::size_t>(md.region)]++ > 0) {
                throw std::invalid_argument(which +
                                            " names no region, or one already filled");
            }
            bool ok = md.extinction >= 0.0 && std::isfinite(md.extinction) &&
                      md.g > -1.0 && md.g < 1.0;
            for (const Real v : {md.albedo.x, md.albedo.y, md.albedo.z}) {
                ok = ok && v >= 0.0 && v < 1.0;
            }
            for (const Real v : {md.emitted.x, md.emitted.y, md.emitted.z}) {
                ok = ok && v >= 0.0;
            }
            if (!ok) {
                throw std::invalid_argument(
                    which + " has an extinction below 0, an albedo outside [0, 1), a "
                            "g outside (-1, 1) or an emission below 0");
            }
        }
    }

}  // namespace bolt
