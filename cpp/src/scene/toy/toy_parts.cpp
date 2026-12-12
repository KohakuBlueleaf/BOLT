// The parts the toy scenes share: their definitions.
#include "bolt/scene/toy_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>
#include "bolt/core/squares.hpp"
#include "kit.hpp"
#include "toy_parts.hpp"

namespace bolt {

    namespace toy_detail {

    using namespace kit_detail;

        // A Lambert surface of albedo rho that emits `emitted` (a channel each).
        int lambert(Kit& k, Colour rho, Colour emitted) {
            Material m;
            m.rho = rho;
            m.emitted = emitted;
            k.scene.materials.push_back(m);
            return static_cast<int>(k.scene.materials.size()) - 1;
        }

        // A rectangle facing down just under height y, centre (cx, cz), half sides hx and hz, of radiance
        // `radiance` (a channel each), in a thin region touching height y.
        void lamp_down(Kit& k, const std::string& name, Real cx, Real cz, Real y, Real hx, Real hz, Real radiance) {
            const int lit = lambert(k, {}, {radiance, radiance, radiance});
            k.quad({Real(cx - hx), Real(y - 0.002), Real(cz - hz)}, 2.0 * hx * X, 2.0 * hz * Z, -1.0 * Y, lit, -1);
            k.region(name, {Real(cx - hx), Real(y - 0.02), Real(cz - hz)}, {Real(cx + hx), y, Real(cz + hz)});
        }

        // The irradiance a diffuse rectangle of radiance L and half sides hx, hz gives at the point h below
        // its centre, on a surface normal to the axis. The corner formula: a point at height h under a corner
        // of a rectangle of sides A h and B h has the configuration factor
        //   F = 1 / (2 pi) [ A / sqrt(1 + A^2) atan(B / sqrt(1 + A^2)) + B / sqrt(1 + B^2) atan(A / sqrt(1 + B^2)) ],
        // so the irradiance pi L F = (L / 2) bracket(A, B). The point under the CENTRE of the rectangle is four
        // corners, of sides a h and b h (a = hx / h, b = hz / h): E = 4 (L / 2) bracket(a, b) = 2 L bracket(a, b).
        // Checks: a small lamp (area 4 hx hz) gives bracket = 2 a b, E = 4 L a b = L A / h^2; a and b to
        // infinity at a fixed ratio give bracket -> atan(b / a) + atan(a / b) = pi / 2, so E -> pi L.
        Real rectangle_irradiance(Real L, Real hx, Real hz, Real h) {
            const Real a = hx / h, b = hz / h;
            const Real sa = std::sqrt(1.0 + a * a), sb = std::sqrt(1.0 + b * b);
            return 2.0 * L * (a / sa * std::atan(b / sa) + b / sb * std::atan(a / sb));
        }

        Real sheet_coefficient() { return (1.0 - SHEET_COVER_A) * (1.0 - SHEET_COVER_B); }

        Real mirror_irradiance() {
            const Real r2 = 4.0 * 4.0 + 1.0, c = 4.0 / std::sqrt(r2);
            const Real A = 4.0 * MIRROR_LAMP_HALF * MIRROR_LAMP_HALF;
            return MIRROR_RHO * sheet_coefficient() * sheet_coefficient() * SHEET_LAMP_L * A * c * c / r2;
        }

        OccluderSetup occluder_setup(const std::string& variant) {
            if (variant == "none") {
                return {0.5, {}, {-0.3, 0.0, 0.4}};
            }
            if (variant == "slits") {
                return {0.5,
                        {{1.0, -OCCLUDER_REACH, -0.3}, {1.0, -0.1, 0.1}, {1.0, 0.3, OCCLUDER_REACH}},
                        {-0.3, 0.0, 0.4}};
            }
            if (variant == "overlap") {
                return {0.5, {{0.8, -0.5, 0.0}, {1.4, -0.2, 0.2}}, {0.0, 0.1, 0.2}};
            }
            return {0.01, {{1.0, 0.0, OCCLUDER_REACH}}, {-0.005, 0.0, 0.005}};
        }

        // The irradiance fraction at xP: the weight h^2 / (h^2 + d^2)^2 summed (midpoint, 400 samples across
        // the lamp's width, the same density in each lit interval, 400 across z) over the lit part, over the
        // same over the whole lamp (always positive: the weight is).
        // The integral of the weight h^2 / (h^2 + d^2)^2 over the lamp's strip u in [u0, u1] (all v): the
        // irradiance at P is the lamp's radiance times it.
        Real weight_integral(const OccluderSetup& s, Real xP, Real u0, Real u1) {
            const int N = 400;
            const int nu = std::max(16, static_cast<int>(std::lround(N * (u1 - u0) / (2.0 * s.half))));
            double sum = 0.0;
            for (int i = 0; i < nu; ++i) {
                const double u = u0 + (u1 - u0) * (i + 0.5) / nu;
                for (int j = 0; j < N; ++j) {
                    const double v = -s.half + 2.0 * s.half * (j + 0.5) / N;
                    const double d2 = (u - xP) * (u - xP) + v * v;
                    const double r2 = OCCLUDER_LAMP_H * OCCLUDER_LAMP_H + d2;
                    sum += OCCLUDER_LAMP_H * OCCLUDER_LAMP_H / (r2 * r2) * (u1 - u0) / nu;
                }
            }
            return static_cast<Real>(sum * 2.0 * s.half / N);
        }

    }  // namespace toy_detail

}  // namespace bolt
