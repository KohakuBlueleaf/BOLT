// The closed form of each toy scene: its expected values.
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

    using namespace kit_detail;
    using namespace toy_detail;

    namespace {

        Real beam_flux() { return BEAM_I * 2.0 * PI * (1.0 - std::cos(BEAM_ALPHA)); }

        Real beam_second_moment(Real d) { return d * d * (1.0 - std::cos(BEAM_ALPHA)) / std::cos(BEAM_ALPHA); }

        // ---- toy_identity_10 ---------------------------------------------------------------------------
        // Ten empty cells in a row (z from 0 to 3, each 0.3 deep) that a spot beam (half angle 0.05) crosses
        // along its axis to a wall at z = 3 (the spot is 0.2 before the first cell: d = 3.2). An interface of
        // two empty cells is the identity, so after ten the beam is what it was: flux I Omega, centroid on the
        // axis (x 0, y 1), mean squared distance to the axis d^2 (1 - cos alpha) / cos alpha.
        constexpr Real IDENTITY_D = 3.2;

        // The first-bounce factor of the FINITE wall (half width W, height H) for the floor point on the centre
        // line x = 0 at distance s from the corner: the integral over the wall (x in [-W, W], y in [0, H]) of
        // s y / [pi (s^2 + x^2 + y^2)^2] dx dy (cos at the floor s... the cosines are y / r on the floor point's
        // normal and s / r on the wall's, over pi r^2). Integrating over y first, then x, gives, with q =
        // sqrt(s^2 + H^2): F = [atan(W / s) - (s / q) atan(W / q)] / pi. (0.49374 at s = .05, 0.43788 at .5, 0.27598
        // at 2; W to infinity gives the 2-D value (1 - s / q) / 2.)
        Real corner_view_factor(Real s) {
            const Real q = std::sqrt(s * s + CORNER_H * CORNER_H);
            return (std::atan(CORNER_W / s) - s / q * std::atan(CORNER_W / q)) / PI;
        }

        // The series of the comment above: {the first term E_1(P), the sum over the trips}. A midpoint quadrature
        // (the floor in cells of 0.15, the lamp 20 x 20; the sum moves by under 0.01 % at 0.10), made once.
        struct MirrorSeries {
            double first, total;
        };

        const MirrorSeries& mirror_series() {
            static const MirrorSeries series = [] {
                const double rm = MIRROR_RHO, rf = FLOOR_RHO, half = 1.5;
                const auto inside = [&](double x, double z) { return std::fabs(x) <= half && std::fabs(z) <= half; };
                // The transmission of the path y -> M -> x through the two sheets (each leg crosses each).
                const auto transmission = [&](double yx, double yz, double xx, double xz) {
                    const double mx = 0.5 * (yx + xx), mz = 0.5 * (yz + xz);
                    double t = 1.0;
                    const double heights[2] = {SHEET_Y_A, SHEET_Y_B}, covers[2] = {SHEET_COVER_A, SHEET_COVER_B};
                    for (int s = 0; s < 2; ++s) {
                        const double f = heights[s] / 2.0;
                        t *= inside(yx + f * (mx - yx), yz + f * (mz - yz)) ? 1.0 - covers[s] : 1.0;
                        t *= inside(xx + f * (mx - xx), xz + f * (mz - xz)) ? 1.0 - covers[s] : 1.0;
                    }
                    return t;
                };
                const auto kernel = [](double dx, double dz) {
                    const double r = 16.0 + dx * dx + dz * dz;
                    return 16.0 / (r * r);
                };
                const double g = 0.15;
                const int n = static_cast<int>(std::lround(6.0 / g));
                std::vector<double> ys(static_cast<std::size_t>(n) * n), yz(ys.size());
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < n; ++j) {
                        ys[static_cast<std::size_t>(i) * n + j] = -3.0 + g * (i + 0.5);
                        yz[static_cast<std::size_t>(i) * n + j] = -3.0 + g * (j + 0.5);
                    }
                }
                const int m = 20;
                const double side = 2.0 * MIRROR_LAMP_HALF / m, area = side * side;
                const auto e1 = [&](double x, double z) {
                    double sum = 0.0;
                    for (int a = 0; a < m; ++a) {
                        for (int b = 0; b < m; ++b) {
                            const double lx = 1.0 - MIRROR_LAMP_HALF + side * (a + 0.5);
                            const double lz = -MIRROR_LAMP_HALF + side * (b + 0.5);
                            sum += kernel(x - lx, z - lz) * transmission(lx, lz, x, z) * area;
                        }
                    }
                    return rm * SHEET_LAMP_L * sum;
                };
                std::vector<double> e(ys.size());
                for (std::size_t k = 0; k < e.size(); ++k) {
                    e[k] = e1(ys[k], yz[k]);
                }
                MirrorSeries out{e1(0.0, 0.0), 0.0};
                out.total = out.first;
                for (int trip = 2; trip <= 8; ++trip) {
                    double at_p = 0.0;
                    std::vector<double> next(e.size());
                    for (std::size_t x = 0; x < e.size(); ++x) {
                        double sum = 0.0;
                        for (std::size_t y = 0; y < e.size(); ++y) {
                            sum += e[y] * kernel(ys[y] - ys[x], yz[y] - yz[x]) * transmission(ys[y], yz[y], ys[x], yz[x]);
                        }
                        next[x] = rf * rm / PI * sum * g * g;
                    }
                    for (std::size_t y = 0; y < e.size(); ++y) {
                        at_p += e[y] * kernel(ys[y], yz[y]) * transmission(ys[y], yz[y], 0.0, 0.0);
                    }
                    out.total += rf * rm / PI * at_p * g * g;
                    e = next;
                }
                return out;
            }();
            return series;
        }

        // The lit intervals of the lamp's x range from P = (xP, 0, 0): the lamp less the projected plates.
        std::vector<std::pair<Real, Real>> lit_intervals(const OccluderSetup& s, Real xP) {
            std::vector<std::pair<Real, Real>> blocked;
            for (const Plate& p : s.plates) {
                const Real k = OCCLUDER_LAMP_H / p.height;
                const Real a = std::max(xP + (p.lo - xP) * k, -s.half), b = std::min(xP + (p.hi - xP) * k, s.half);
                if (b > a) {
                    blocked.push_back({a, b});
                }
            }
            std::sort(blocked.begin(), blocked.end());
            std::vector<std::pair<Real, Real>> lit;
            Real end = -s.half;
            for (const auto& iv : blocked) {
                if (iv.first > end) {
                    lit.push_back({end, iv.first});
                }
                end = std::max(end, iv.second);
            }
            if (end < s.half) {
                lit.push_back({end, s.half});
            }
            return lit;
        }

        // The area fraction of the lamp that is lit.
        Real lit_fraction(const OccluderSetup& s, Real xP) {
            Real length = 0.0;
            for (const auto& iv : lit_intervals(s, xP)) {
                length += iv.second - iv.first;
            }
            return length / (2.0 * s.half);
        }

        Real irradiance_fraction(const OccluderSetup& s, Real xP) {
            Real lit = 0.0;
            for (const auto& iv : lit_intervals(s, xP)) {
                lit += weight_integral(s, xP, iv.first, iv.second);
            }
            return lit / weight_integral(s, xP, -s.half, s.half);
        }

    }  // namespace

    std::vector<ToyExpected> toy_expected(const std::string& name) {
        std::vector<ToyExpected> out;
        if (name == "toy_uniform") {
            out.push_back({"radiance of every patch and pixel", UNIFORM_E / (1.0 - UNIFORM_RHO),
                           "e / (1 - rho): the furnace"});
        } else if (name == "toy_ramp") {
            for (const Real x : {0.25, 0.5, 0.75}) {
                out.push_back({"radiance at x = " + std::to_string(x).substr(0, 4), Real(0.99 * x * RAMP_E / PI),
                               "0.99 x E / pi (the texture is linear in x)"});
            }
        } else if (name == "toy_narrow_beam") {
            out.push_back({"flux landed on the floor", beam_flux(), "I 2 pi (1 - cos alpha)"});
            out.push_back({"flux reflected by the floor", BEAM_RHO * beam_flux(), "rho I 2 pi (1 - cos alpha)"});
            out.push_back({"centroid x", 0.0, "the axis' point"});
            out.push_back({"centroid z", 0.0, "the axis' point"});
            out.push_back({"mean squared distance to the axis", beam_second_moment(BEAM_HEIGHT),
                           "d^2 (1 - cos alpha) / cos alpha"});
        } else if (name == "toy_identity_10") {
            out.push_back({"flux on the wall after ten cells", beam_flux(), "I 2 pi (1 - cos alpha): unchanged"});
            out.push_back({"centroid x", 0.0, "the axis"});
            out.push_back({"centroid y", 1.0, "the axis"});
            out.push_back({"mean squared distance to the axis", beam_second_moment(IDENTITY_D),
                           "d^2 (1 - cos alpha) / cos alpha: unchanged by ten identity interfaces"});
        } else if (name == "toy_corner_layers") {
            const char* const channel[3] = {"red", "green", "blue"};
            for (const Real s : {0.05, 0.5, 2.0}) {
                for (int c = 0; c < 3; ++c) {
                    const Real L_B = CORNER_B[c] * CORNER_E / PI;
                    const Real first = CORNER_FLOOR * L_B * corner_view_factor(s);
                    const std::string at = std::string(channel[c]) + ", s = " + std::to_string(s).substr(0, 4);
                    out.push_back({"floor radiance, first bounce (lower end), " + at, first,
                                   "rho_F L_B F(s), F = [atan(W / s) - (s / q) atan(W / q)] / pi, q = sqrt(s^2 + H^2), the finite wall; the layer behind must add nothing",
                                   1});
                    out.push_back({"floor radiance, all bounces (upper end), " + at,
                                   Real(first / (1.0 - CORNER_B[c] * CORNER_FLOOR / 4.0)),
                                   "first bounce / (1 - rho_B rho_F / 4): the wall and the floor each see the other in "
                                   "at most half their hemisphere",
                                   2});
                }
            }
        } else if (name == "toy_two_sheets") {
            const Real E0 = rectangle_irradiance(SHEET_LAMP_L, SHEET_LAMP_HALF, SHEET_LAMP_HALF, SHEET_LAMP_H);
            out.push_back({"direct coefficient", sheet_coefficient(), "(1 - 0.25)(1 - 0.5)"});
            out.push_back({"direct irradiance at P, unobstructed", E0, "rectangle formula"});
            out.push_back({"direct irradiance at P", sheet_coefficient() * E0, "0.375 E0"});
        } else if (name == "toy_two_sheets_mirror") {
            const MirrorSeries& series = mirror_series();
            const Real no_sheets = mirror_irradiance() / (sheet_coefficient() * sheet_coefficient());
            out.push_back({"coefficient of the light at P over the mirror's, no sheets", static_cast<Real>(series.total) / no_sheets,
                           "the series of all trips (1.058 times the first term) over the small-lamp value with no sheets"});
            out.push_back({"irradiance at P, all trips", static_cast<Real>(series.total),
                           "lamp -> mirror -> P and k trips floor -> mirror -> floor, by quadrature with the sheets' exact crossings"});
            out.push_back({"irradiance at P, the mirror path alone (lamp -> mirror -> P)", static_cast<Real>(series.first),
                           "the first term: a picture holds all trips, so this line is n/a"});
        } else if (name.rfind("toy_occluders_", 0) == 0) {
            const OccluderSetup s = occluder_setup(name.substr(14));
            for (const Real x : s.points) {
                const std::string at = " at x = " + std::to_string(x).substr(0, 6);
                out.push_back({"irradiance fraction" + at, irradiance_fraction(s, x),
                               "the lit part of the lamp (its area less the plates' intervals projected on the lamp's "
                               "plane) weighted by h^2 / (h^2 + d^2)^2, over the whole lamp's: quadrature"});
                out.push_back({"area fraction" + at, lit_fraction(s, x),
                               "the lit area over the lamp's area (the irradiance fraction for a small lamp)"});
            }
        } else if (name == "toy_fog_slab") {
            out.push_back({"straight transmission (fog alone)", std::exp(-FOG_SIGMA * (FOG_D - FOG_L)),
                           "exp(-sigma (D - L)): no medium inside the closed slab"});
            out.push_back({"with the glass's base colour on two surfaces", std::exp(-FOG_SIGMA * (FOG_D - FOG_L)) *
                                                                             FOG_TINT * FOG_TINT,
                           "times 0.99^2 if the material tints its transmission"});
        } else if (name == "toy_fog_sheet") {
            out.push_back({"straight transmission (fog alone)", std::exp(-FOG_SIGMA * FOG_D),
                           "exp(-sigma D): a thin sheet displaces nothing"});
            out.push_back({"with the glass's base colour on two sides",
                           std::exp(-FOG_SIGMA * FOG_D) * FOG_TINT * FOG_TINT,
                           "times 0.99^2 if the material tints its transmission"});
        } else if (name == "toy_black_channel") {
            out.push_back({"wall radiance, red", 0.0, "rho_red = 0: exactly 0"});
            out.push_back({"wall radiance, green", 0.6, "rho E / pi"});
            out.push_back({"wall radiance, blue", 0.6, "rho E / pi"});
            out.push_back({"emitting patch radiance, each channel", 0.5, "its emission; rho 0"});
        } else {
            throw std::invalid_argument("unknown toy scene '" + name + "'");
        }
        return out;
    }

}  // namespace bolt
