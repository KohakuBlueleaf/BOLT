// Property: the formula kind's reconstruction of a surface (docs/implementation.md 5.5, 9.3): a point of a surface
// patch is read by the patch alone, R(x) = S + g . (x - c), S the patch's solved mean, c the area centroid of its
// fragments and g the slope fitted over the patches joined to it by open surface, constrained to the range of the
// stencil's means and to no negative radiance on the patch. The identities, each printing FAILED where it
// does not hold (the program ends with status 0 when it ran: it is read, not a test):
//   A. on every uniform surface patch of every cell of a built-in scene (the cell as built, no patch dark):
//      conservation (the integral of R over the patch is S times its area, for any S), a constant field reproduced
//      exactly, an affine field (positive on the patch) reproduced by the patches of each class: full rank two-sided,
//      full rank one-sided (the rim), and rank-deficient (a stencil on one line: the slope along it only);
//   B. on the slope function itself (`stencil_slope`), the three counter-examples of a limiter: the unit square with
//      means 1, 5, 1 (the constrained minimiser, nothing negative), a neighbour across the gradient with its mean
//      equal to the patch's (the fit kept), the two one-sided stencils of exactly representable numbers (the fit
//      kept) with the continuity sweep of the tangential neighbour's mean through zero (the change of the slope
//      is within the bound the projection gives), and random affine data in each class of stencil, the vertex
//      order reversed (the same bits).
// The program is built for double precision only (bolt_property); nothing here depends on a path or a machine.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "../../../../src/frontend/formula/formula_patches.hpp"
#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/formula/formula_constants.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    constexpr Real EPS = std::numeric_limits<Real>::epsilon();
    int failures = 0;

    // One identity: the line (condition, measured, theory, error) and the verdict.
    void identity(const std::string& statement, const std::string& condition, const std::string& measured,
                  const std::string& theory, Real error, Real bound) {
        const bool ok = error <= bound;
        property_line(statement + (ok ? "" : "  ** FAILED **"), condition, measured, theory,
                      sci(error) + " (bound " + sci(bound) + ")");
        if (!ok) {
            ++failures;
        }
    }

    // The same sequence of numbers every run (a linear congruential generator, 64 bits).
    struct Random {
        std::uint64_t state = 0x9e3779b97f4a7c15ull;
        Real next() {
            state = state * 6364136223846793005ull + 1442695040888963407ull;
            return static_cast<Real>(state >> 11) * (Real(1.0) / Real(9007199254740992.0));
        }
        Real between(Real lo, Real hi) { return lo + (hi - lo) * next(); }
    };

    // ------------------------------------------------------------------------------------------------------------
    // B. the slope function

    using Offset = std::array<Real, 2>;

    struct Stencil {
        std::vector<Offset> offsets;
        std::vector<Real> values;
        Real own = 1.0;
        std::vector<Offset> vertex = {{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};
        Real scale = 1.0;
    };

    Offset slope_of(const Stencil& s) {
        std::vector<Colour> values;
        for (const Real v : s.values) {
            values.push_back(Colour{v, v, v});
        }
        Colour gx, gy;
        if (!detail::stencil_slope(s.offsets, s.vertex, s.scale, Colour{s.own, s.own, s.own}, values, &gx, &gy)) {
            return {0.0, 0.0};
        }
        return {gx.x, gy.x};
    }

    // The normal matrix A = sum d d^T of the stencil.
    std::array<Real, 3> normal_matrix(const Stencil& s) {
        Real a00 = 0.0, a01 = 0.0, a11 = 0.0;
        for (const Offset& d : s.offsets) {
            a00 += d[0] * d[0];
            a01 += d[0] * d[1];
            a11 += d[1] * d[1];
        }
        return {a00, a01, a11};
    }

    // The unconstrained least-squares fit, by the normal equations (independent of the kind's code); a full-rank
    // stencil only.
    Offset unconstrained(const Stencil& s) {
        const auto a = normal_matrix(s);
        Real b0 = 0.0, b1 = 0.0;
        for (std::size_t k = 0; k < s.offsets.size(); ++k) {
            b0 += s.offsets[k][0] * (s.values[k] - s.own);
            b1 += s.offsets[k][1] * (s.values[k] - s.own);
        }
        const Real det = a[0] * a[2] - a[1] * a[1];
        return {(a[2] * b0 - a[1] * b1) / det, (a[0] * b1 - a[1] * b0) / det};
    }

    Real residual(const Stencil& s, const Offset& g) {
        Real r = 0.0;
        for (std::size_t k = 0; k < s.offsets.size(); ++k) {
            const Real e = s.values[k] - s.own - g[0] * s.offsets[k][0] - g[1] * s.offsets[k][1];
            r += e * e;
        }
        return r;
    }

    // The least value of the patch's piece R = own + g . v over the vertices.
    Real least_value(const Stencil& s, const Offset& g) {
        Real m = std::numeric_limits<Real>::infinity();
        for (const Offset& v : s.vertex) {
            m = std::min(m, s.own + g[0] * v[0] + g[1] * v[1]);
        }
        return m;
    }

    // Whether g is admissible: the stencil's range at each neighbour's centroid, and no negative value at a vertex,
    // each to the rounding of its evaluation (`slack`).
    bool admissible(const Stencil& s, const Offset& g, Real slack) {
        Real lo = s.own, hi = s.own;
        for (const Real v : s.values) {
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        for (const Offset& d : s.offsets) {
            const Real at = s.own + g[0] * d[0] + g[1] * d[1];
            if (at < lo - slack || at > hi + slack) {
                return false;
            }
        }
        return least_value(s, g) >= -slack;
    }

    void counter_examples() {
        // 1. the unit square, own mean 1, a neighbour to the right (mean 5, offset (1, 0)) and one above (mean 1,
        //    offset (0, 1)): the fit is (4, 0), which is -1 at the left edge of the patch; the constrained minimiser
        //    is (2, 0) (the vertex of the cone the two vertices at the left edge cut), 0 there, and no other
        //    admissible slope has a smaller residual.
        {
            Stencil s;
            s.offsets = {{1, 0}, {0, 1}};
            s.values = {5, 1};
            const Offset g0 = unconstrained(s), g = slope_of(s);
            const Real error = std::max({std::abs(g0[0] - 4.0), std::abs(g0[1]), std::abs(g[0] - 2.0), std::abs(g[1])});
            identity("counter-example 1: the unit square, means 1 / 5 / 1: the constrained minimiser (2, 0)",
                     "offsets (1,0) (0,1), vertices +-0.5; the unconstrained fit (" + num(g0[0]) + ", " + num(g0[1]) +
                         ")",
                     "g = (" + num(g[0]) + ", " + num(g[1]) + ")", "(2, 0)", error, 4 * EPS);
            identity("counter-example 1: nothing negative on the patch", "the same",
                     "least value " + num(least_value(s, g)), "0 (the fit's -1 cut to the edge)",
                     std::abs(least_value(s, g)), 4 * EPS);
            Random rng;
            Real best = residual(s, g);
            long trials = 0, admitted = 0;
            Real worst_gain = 0.0;
            for (int k = 0; k < 400000; ++k) {
                const Offset t = {rng.between(-1, 6), rng.between(-3, 3)};
                ++trials;
                if (!admissible(s, t, 0.0)) {
                    continue;
                }
                ++admitted;
                worst_gain = std::max(worst_gain, best - residual(s, t));
            }
            identity("counter-example 1: no admissible slope fits better",
                     num(double(trials)) + " random slopes, " + num(double(admitted)) + " admissible",
                     "least residual over them: gain " + sci(worst_gain),
                     "0 (a gain would be a better admissible slope)", worst_gain, 4 * EPS * std::max<Real>(best, 1.0));
        }
        // 2. a neighbour across the gradient with its mean equal to the patch's: the slope is the fit, not zero. The
        //    field 5 + b . x, b = 0.1 (cos, sin) of one angle, a neighbour at the offset perpendicular to b (its mean
        //    is the patch's), the others on both sides along b.
        for (const Real angle : {0.0, 0.7, 2.1}) {
            Stencil s;
            const Real c = std::cos(angle), si = std::sin(angle);
            const Offset b = {0.1 * c, 0.1 * si};
            s.own = 5.0;
            s.offsets = {{c, si}, {-c, -si}, {-0.5 * si, 0.5 * c}, {0.3 * c + 0.4 * si, 0.3 * si - 0.4 * c}};
            for (const Offset& d : s.offsets) {
                s.values.push_back(s.own + b[0] * d[0] + b[1] * d[1]);
            }
            s.values[2] = s.own;  // the neighbour across the gradient: its mean is the patch's
            const Offset g0 = unconstrained(s), g = slope_of(s);
            identity("counter-example 2: a neighbour across the gradient, mean equal to the patch's: the fit is kept",
                     "gradient 0.1 at angle " + num(angle) + ", four neighbours, unit square",
                     "g = (" + num(g[0]) + ", " + num(g[1]) + "), the fit (" + num(g0[0]) + ", " + num(g0[1]) + ")",
                     "g = the fit", std::max(std::abs(g[0] - g0[0]), std::abs(g[1] - g0[1])) / std::hypot(g0[0], g0[1]),
                     8 * EPS);
        }
        // 3. two one-sided stencils of exactly representable numbers (support the square of half-width 1/64): the
        //    fit is (1, 5) and (1, 3), admissible, kept; the least values 0.90625 and 0.9375. The continuity sweep:
        //    the mean of the tangential neighbour (the first) from own - 1e-3 to own + 1e-3: the slope changes by no
        //    more than the projection allows (non-expansive in the metric A of the fit: |dg|_A <= |dg0|_A, hence
        //    |dg| <= |dv| sqrt(d^T A^-1 d / lambda_min)).
        for (int type = 0; type < 2; ++type) {
            Stencil s;
            s.own = 1.0;
            s.vertex = {{-1. / 64, -1. / 64}, {1. / 64, -1. / 64}, {1. / 64, 1. / 64}, {-1. / 64, 1. / 64}};
            s.scale = 1.0 / 32;
            if (type == 0) {
                s.offsets = {{5. / 32, -1. / 32}, {1. / 32, 0}, {0, 2. / 32}};
                s.values = {1, 1.03125, 1.3125};
            } else {
                s.offsets = {{3. / 32, -1. / 32}, {1. / 32, 0}, {0, 2. / 32}};
                s.values = {1, 1.03125, 1.1875};
            }
            const Offset g0 = unconstrained(s), g = slope_of(s);
            const Real want = type == 0 ? 0.90625 : 0.9375;
            identity("counter-example 3." + std::to_string(type + 1) + ": the one-sided stencil's fit is kept",
                     std::string("offsets in 1/32, own mean 1, support the square of half-width 1/64"),
                     "g = (" + num(g[0]) + ", " + num(g[1]) + "), the fit (" + num(g0[0]) + ", " + num(g0[1]) + ")",
                     type == 0 ? "(1, 5)" : "(1, 3)",
                     std::max(std::abs(g[0] - g0[0]), std::abs(g[1] - g0[1])) / std::hypot(g0[0], g0[1]), 16 * EPS);
            identity("counter-example 3." + std::to_string(type + 1) + ": the least value of the patch's piece",
                     "the same", "least value " + num(least_value(s, g)), num(want), std::abs(least_value(s, g) - want),
                     1e-12);
            // the sweep
            const auto a = normal_matrix(s);
            const Real det = a[0] * a[2] - a[1] * a[1];
            const Real trace = a[0] + a[2];
            const Real lambda_min = 0.5 * trace - std::sqrt(std::max<Real>(0.0, 0.25 * trace * trace - det));
            const Offset d = s.offsets[0];
            const Real dAd = (a[2] * d[0] * d[0] - 2 * a[1] * d[0] * d[1] + a[0] * d[1] * d[1]) / det;
            const Real lipschitz = std::sqrt(dAd / lambda_min);
            for (const int steps : {200, 2000}) {
                Offset previous = {0, 0};
                Real worst = 0.0;
                bool first = true;
                for (int k = 0; k <= steps; ++k) {
                    Stencil q = s;
                    q.values[0] = 1.0 - 1e-3 + 2e-3 * Real(k) / Real(steps);
                    const Offset h = slope_of(q);
                    if (!first) {
                        worst = std::max(worst, std::hypot(h[0] - previous[0], h[1] - previous[1]));
                    }
                    first = false;
                    previous = h;
                }
                const Real step = 2e-3 / Real(steps);
                identity("counter-example 3." + std::to_string(type + 1) +
                             ": continuity of the slope as the tangential mean passes through zero",
                         std::to_string(steps) + " steps of " + sci(step, 2) + " from own - 1e-3 to own + 1e-3",
                         "largest change of g between steps " + sci(worst) + " = " + num(worst / step) + " x step",
                         "at most " + num(lipschitz) + " x step", worst / step,
                         lipschitz + 16 * EPS * std::hypot(g[0], g[1]) / step);
            }
        }
    }

    // A patch of 20,000 vertices on a hull of 4 corners (a tessellated floor): the unit square of counter-example 1
    // with its interior filled with vertices; the slope is that of its 4 corners, and is found within a stated time
    // (the search that tried every pair of planes and scanned every plane for each took hours on such a patch).
    void big_patch() {
        Stencil corners;
        corners.offsets = {{1, 0}, {0, 1}};
        corners.values = {5, 1};
        Stencil big = corners;
        Random rng;
        for (int k = 0; k < 20000; ++k) {
            big.vertex.push_back({rng.between(-0.5, 0.5), rng.between(-0.5, 0.5)});
        }
        const Offset g4 = slope_of(corners);
        const auto start = std::chrono::steady_clock::now();
        const Offset gb = slope_of(big);
        const Real seconds = std::chrono::duration<Real>(std::chrono::steady_clock::now() - start).count();
        identity("a patch of 20,000 vertices on a hull of 4 corners gives the slope of its 4 corners",
                 "the unit square, means 1 / 5 / 1, 20,004 vertices (the 4 corners and 20,000 inside)",
                 "g = (" + num(gb[0]) + ", " + num(gb[1]) + ") against (" + num(g4[0]) + ", " + num(g4[1]) + ")",
                 "the same, within 4 eps", std::max(std::abs(gb[0] - g4[0]), std::abs(gb[1] - g4[1])), 4 * EPS);
        identity("... in a stated time",
                 "the same, one slope call (the planes: 2 neighbours' range and 20,004 vertices)", num(seconds) + " s",
                 "at most 1 s", seconds, 1.0);
    }

    // Random affine data in each class of stencil: g_true reproduced, the vertex order reversed with the same bits.
    void random_stencils() {
        struct Class {
            const char* name;
            long count = 0;
            Real worst = 0.0, worst_bound_ratio = 0.0;
            long changed = 0, reversal_differs = 0;
        };
        Class classes[4] = {{"full rank, two-sided"},
                            {"full rank, one-sided (every neighbour on one side)"},
                            {"full rank, with a neighbour across the gradient (mean equal to the patch's)"},
                            {"rank-deficient (neighbours on one line): the slope along the line"}};
        Random rng;
        const int per_class = 20000;
        for (int cls = 0; cls < 4; ++cls) {
            Class& C = classes[cls];
            for (int trial = 0; trial < per_class; ++trial) {
                const Real half = rng.between(0.2, 0.8);
                const Real angle_g = rng.between(0.0, 2 * PI), size_g = rng.between(0.1, 3.0);
                const Offset g = {size_g * std::cos(angle_g), size_g * std::sin(angle_g)};
                Stencil s;
                s.vertex = {{-half, -half}, {half, -half}, {half, half}, {-half, half}};
                s.scale = 1.0;
                // the mean at the patch's centroid: the affine field is not negative on the patch
                s.own = size_g * half * 1.5 + rng.between(0.1, 2.0);
                const int n = 3 + static_cast<int>(rng.next() * 5);
                std::vector<Offset> offsets;
                if (cls == 3) {
                    const Real a = rng.between(0.0, PI);
                    const Offset u = {std::cos(a), std::sin(a)};
                    const int m = 2 + static_cast<int>(rng.next() * 3);
                    for (int k = 0; k < m; ++k) {
                        Real t = rng.between(0.2, 1.0) * (rng.next() < 0.5 ? -1.0 : 1.0);
                        offsets.push_back({t * u[0], t * u[1]});
                    }
                } else {
                    for (int k = 0; k < n; ++k) {
                        const Real radius = rng.between(0.2, 1.0);
                        Real angle = cls == 1 ? rng.between(-1.3, 1.3) : rng.between(0.0, 2 * PI);
                        offsets.push_back({radius * std::cos(angle + angle_g), radius * std::sin(angle + angle_g)});
                    }
                    if (cls == 0) {  // two neighbours on opposite sides
                        const Real radius = rng.between(0.2, 1.0), a = rng.between(0.0, 2 * PI);
                        offsets.push_back({radius * std::cos(a), radius * std::sin(a)});
                        offsets.push_back({-radius * std::cos(a + 0.4), -radius * std::sin(a + 0.4)});
                    }
                    if (cls == 2) {  // one neighbour perpendicular to the gradient
                        const Real radius = rng.between(0.2, 1.0);
                        offsets.push_back({-radius * std::sin(angle_g), radius * std::cos(angle_g)});
                    }
                }
                s.offsets = offsets;
                for (const Offset& d : offsets) {
                    s.values.push_back(s.own + g[0] * d[0] + g[1] * d[1]);
                }
                if (cls == 2) {
                    s.values.back() = s.own;
                }
                // the class's own condition: a full rank stencil of the eigenvalue floor
                const auto a = normal_matrix(s);
                const Real trace = a[0] + a[2], det = a[0] * a[2] - a[1] * a[1];
                const Real l1 = 0.5 * trace + std::sqrt(std::max<Real>(0.0, 0.25 * trace * trace - det));
                const Real l2 = l1 > 0 ? det / l1 : 0.0;
                if (cls != 3 && !(l2 > 10 * formula_constants::SLOPE_EIGENVALUE_FLOOR * l1)) {
                    continue;
                }
                if (cls == 2) {
                    // the neighbour across the gradient has its mean equal to the patch's: the field it was made
                    // from must be that field's value there (zero up to rounding), which the construction gives
                }
                const Offset out = slope_of(s);
                Stencil r = s;
                std::reverse(r.vertex.begin(), r.vertex.end());
                const Offset back = slope_of(r);
                if (back[0] != out[0] || back[1] != out[1]) {
                    ++C.reversal_differs;
                }
                ++C.count;
                Real error, bound;
                Real vmax = s.own, dmin = 1e30;
                for (const Real v : s.values) {
                    vmax = std::max(vmax, std::abs(v));
                }
                for (const Offset& d : s.offsets) {
                    dmin = std::min(dmin, std::hypot(d[0], d[1]));
                }
                if (cls == 3) {
                    const Offset u = {s.offsets[0][0] / std::hypot(s.offsets[0][0], s.offsets[0][1]),
                                      s.offsets[0][1] / std::hypot(s.offsets[0][0], s.offsets[0][1])};
                    error = std::abs((out[0] - g[0]) * u[0] + (out[1] - g[1]) * u[1]);
                    bound = 256 * EPS * vmax / dmin;
                } else {
                    error = std::hypot(out[0] - g[0], out[1] - g[1]);
                    bound = 256 * EPS * (l1 / l2) * vmax / dmin;
                }
                C.worst = std::max(C.worst, error / bound);
                if (error > bound) {
                    ++C.changed;
                }
            }
        }
        for (const Class& C : classes) {
            identity(std::string("affine data reproduced, class: ") + C.name,
                     num(double(C.count)) +
                         " random stencils of 3 to 7 neighbours, data an affine field not negative on the patch",
                     "worst error over its bound " + sci(C.worst) + ", stencils above the bound " +
                         num(double(C.changed)),
                     "slope = the field's (along the line for a rank-deficient stencil), the bound 256 eps cond max|v| "
                     "/ min|d|",
                     C.worst, 1.0);
            identity(std::string("vertex order reversed, same slope bits, class: ") + C.name, "the same stencils",
                     num(double(C.reversal_differs)) + " differ", "0", Real(C.reversal_differs), 0.0);
        }
    }

    // ------------------------------------------------------------------------------------------------------------
    // A. the patches of a built-in scene

    struct Quadrature {
        std::vector<Vec3> point;
        std::vector<Real> weight;
    };

    // The fan triangles of a patch's fragments, each by its centroid with its area: exact for an affine function.
    Quadrature quadrature(const detail::PatchSet& set, int q) {
        Quadrature out;
        for (const int fi : set.patch(q).fragments) {
            const detail::Fragment& fr = set.fragments()[static_cast<std::size_t>(fi)];
            for (std::size_t i = 1; i + 1 < fr.poly.size(); ++i) {
                const Vec3 a = fr.poly[0], b = fr.poly[i], c = fr.poly[i + 1];
                out.point.push_back((1.0 / 3.0) * (a + b + c));
                out.weight.push_back(0.5 * length(cross(b - a, c - a)));
            }
        }
        return out;
    }

    struct ByClass {
        const char* name;
        long patches = 0;
        Real worst = 0.0;
    };

    void patches_of_scene(const std::string& name) {
        auto scene = std::make_shared<const Scene>(load_scene(name, 480, 270));
        KindChoice choice;
        UnifiedScene u = unified_scene(scene, 8, 4, {}, choice);
        const AssembledScene assembled = assemble(u.cells, 8, 8);
        const Ownership own = own_scene(*scene);
        Random rng;
        long patches = 0, cells = 0;
        Real worst_conservation = 0.0, worst_constant = 0.0, worst_hull = 0.0;
        long hull_patches = 0, hull_vertices = 0, all_vertices = 0;
        struct Conservation {
            long patches = 0;
            Real worst_ratio = 0.0, worst_bound_units = 0.0;
        } conservation[4];
        ByClass classes[4] = {
            {"full rank, two-sided"}, {"full rank, one-sided"}, {"rank-deficient (along the line)"}, {"no neighbour"}};
        for (std::size_t c = 0; c < scene->regions.size(); ++c) {
            const UnifiedCell& cu = u.cells[c];
            std::vector<Piece> pieces;
            for (Piece pc : own.cells[c]) {
                for (Vec3& p : pc.p) {
                    p = p - cu.placement.origin;
                }
                const Material& m = scene->materials[static_cast<std::size_t>(pc.material)];
                pc.two_sided = pc.two_sided || (m.gltf && m.transmission > 0.0) || m.opacity.partial();
                pieces.push_back(pc);
            }
            if (pieces.empty()) {
                continue;
            }
            detail::PatchSet set(*scene, pieces, cu.placement.origin, cu.geometry, assembled.cell_entries[c], nullptr,
                                 false);
            set.fix_support(std::vector<char>(static_cast<std::size_t>(set.leaving_count()), 0));
            ++cells;
            const int N = set.count();
            const int arriving = set.arriving_count();
            std::vector<int> uniform;
            for (int q = 0; q < N; ++q) {
                const detail::Patch& P = set.patch(q);
                if (!P.box && P.uniform) {
                    uniform.push_back(q);
                }
            }
            const auto value_at = [&](const std::vector<Colour>& arrival, const std::vector<Colour>& slopes, int q,
                                      Vec3 x) {
                std::vector<detail::PatchSet::Node> nodes;
                set.reconstruction_nodes(q, x, &nodes);
                Real v = 0.0;
                for (const auto& n : nodes) {
                    const std::size_t a = static_cast<std::size_t>(set.arriving_first(n.patch));
                    v += n.phi * (arrival[a].x + n.dx * slopes[2 * a].x + n.dy * slopes[2 * a + 1].x);
                }
                return v;
            };
            // the class of a patch's stencil: the neighbours its slope reads, in its frame (0 full rank two-sided,
            // 1 full rank one-sided, 2 rank-deficient with the line's direction, 3 none)
            const auto classify = [&](int q, Offset* axis_out) {
                const detail::Patch& P = set.patch(q);
                std::vector<Offset> offsets;
                for (const int r : P.neighbours) {
                    const detail::Patch& Q = set.patch(r);
                    if (r == q || Q.box || !Q.uniform) {
                        continue;
                    }
                    const Vec3 d = Q.centroid - P.centroid;
                    offsets.push_back({dot(d, P.frame.t1), dot(d, P.frame.t2)});
                }
                int cls;
                *axis_out = {0, 0};
                if (offsets.empty()) {
                    cls = 3;
                } else {
                    Real a00 = 0, a01 = 0, a11 = 0;
                    for (const Offset& d : offsets) {
                        a00 += d[0] * d[0];
                        a01 += d[0] * d[1];
                        a11 += d[1] * d[1];
                    }
                    const Real trace = a00 + a11, det = a00 * a11 - a01 * a01;
                    const Real l1 = 0.5 * trace + std::sqrt(std::max<Real>(0.0, 0.25 * trace * trace - det));
                    const Real l2 = det / l1;
                    if (l2 > formula_constants::SLOPE_EIGENVALUE_FLOOR * l1) {
                        // one-sided: the neighbours in an open half-plane (the largest gap between their
                        // directions above a half turn)
                        std::vector<Real> angle;
                        for (const Offset& d : offsets) {
                            angle.push_back(std::atan2(d[1], d[0]));
                        }
                        std::sort(angle.begin(), angle.end());
                        Real gap = 2 * PI - (angle.back() - angle.front());
                        for (std::size_t k = 1; k < angle.size(); ++k) {
                            gap = std::max(gap, angle[k] - angle[k - 1]);
                        }
                        cls = gap > PI + 1e-9 ? 1 : 0;
                    } else {
                        cls = 2;
                        const Offset& d = offsets.front();
                        const Real len = std::hypot(d[0], d[1]);
                        *axis_out = {d[0] / len, d[1] / len};
                    }
                }
                return cls;
            };
            // conservation, for a random mean on every patch
            {
                std::vector<Colour> arrival(static_cast<std::size_t>(arriving), Colour{}), slopes;
                for (const int q : uniform) {
                    const Real v = rng.between(1.0, 3.0);
                    arrival[static_cast<std::size_t>(set.arriving_first(q))] = Colour{v, v, v};
                }
                set.arrival_slopes(arrival, &slopes);
                for (const int q : uniform) {
                    const Quadrature quad = quadrature(set, q);
                    Real integral = 0.0, magnitude = 0.0, area = 0.0;
                    for (std::size_t k = 0; k < quad.point.size(); ++k) {
                        const Real r = value_at(arrival, slopes, q, quad.point[k]);
                        integral += quad.weight[k] * r;
                        magnitude += quad.weight[k] * std::abs(r);
                        area += quad.weight[k];
                    }
                    const Real own_mean = arrival[static_cast<std::size_t>(set.arriving_first(q))].x;
                    const Real error = std::abs(integral / area - own_mean);
                    const Real bound = (static_cast<Real>(quad.point.size()) + 8) * EPS * magnitude / area;
                    worst_conservation = std::max(worst_conservation, error / bound);
                    Offset unused;
                    Conservation& K = conservation[classify(q, &unused)];
                    ++K.patches;
                    K.worst_ratio = std::max(K.worst_ratio, error / own_mean);
                    K.worst_bound_units = std::max(K.worst_bound_units, error / bound);
                    ++patches;
                }
            }
            // a constant field: every point reads the constant, exactly
            {
                std::vector<Colour> arrival(static_cast<std::size_t>(arriving), Colour{}), slopes;
                for (const int q : uniform) {
                    arrival[static_cast<std::size_t>(set.arriving_first(q))] = Colour{3.25, 3.25, 3.25};
                }
                set.arrival_slopes(arrival, &slopes);
                for (const int q : uniform) {
                    for (const Vec3& x : quadrature(set, q).point) {
                        worst_constant = std::max(worst_constant, std::abs(value_at(arrival, slopes, q, x) - 3.25));
                    }
                }
            }
            // the HULL of a patch's vertices carries every one of its constraints: the slope with the hull's vertices
            // and with all the fragments' vertices (a random positive mean on every patch)
            {
                std::vector<Colour> arrival(static_cast<std::size_t>(arriving), Colour{}), slopes;
                for (const int q : uniform) {
                    // (about half of the patches dark: a mean of the solve's noise, where most vertices bind)
                    const Real size = rng.next() < 0.5 ? Real(1e-8) : Real(1.0);
                    arrival[static_cast<std::size_t>(set.arriving_first(q))] = Colour{
                        size * rng.between(0.5, 3.0), size * rng.between(0.5, 3.0), size * rng.between(0.5, 3.0)};
                }
                for (const int q : uniform) {
                    const detail::Patch& P = set.patch(q);
                    std::vector<Offset> offsets, with_hull, with_all;
                    std::vector<Colour> values;
                    Real scale = std::max({std::abs(P.centroid.x), std::abs(P.centroid.y), std::abs(P.centroid.z)});
                    for (const int r : P.neighbours) {
                        const detail::Patch& Q = set.patch(r);
                        if (r == q || Q.box || !Q.uniform) {
                            continue;
                        }
                        const Vec3 d = Q.centroid - P.centroid;
                        offsets.push_back({dot(d, P.frame.t1), dot(d, P.frame.t2)});
                        values.push_back(arrival[static_cast<std::size_t>(set.arriving_first(r))]);
                        scale =
                            std::max({scale, std::abs(Q.centroid.x), std::abs(Q.centroid.y), std::abs(Q.centroid.z)});
                    }
                    for (const Vec3& v : P.hull) {
                        with_hull.push_back({dot(v - P.centroid, P.frame.t1), dot(v - P.centroid, P.frame.t2)});
                        scale = std::max({scale, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
                    }
                    for (const int fi : P.fragments) {
                        for (const Vec3& v : set.fragments()[static_cast<std::size_t>(fi)].poly) {
                            with_all.push_back({dot(v - P.centroid, P.frame.t1), dot(v - P.centroid, P.frame.t2)});
                        }
                    }
                    Colour hx, hy, ax, ay;
                    const Colour own = arrival[static_cast<std::size_t>(set.arriving_first(q))];
                    if (!detail::stencil_slope(offsets, with_hull, scale, own, values, &hx, &hy) ||
                        !detail::stencil_slope(offsets, with_all, scale, own, values, &ax, &ay)) {
                        continue;
                    }
                    const Real size = std::max({std::abs(ax.x), std::abs(ay.x), std::abs(ax.y), std::abs(ay.y),
                                                std::abs(ax.z), std::abs(ay.z), Real(1e-300)});
                    const Real diff = std::max({std::abs(hx.x - ax.x), std::abs(hy.x - ay.x), std::abs(hx.y - ax.y),
                                                std::abs(hy.y - ay.y), std::abs(hx.z - ax.z), std::abs(hy.z - ay.z)});
                    worst_hull = std::max(worst_hull, diff / size);
                    hull_vertices += static_cast<long>(P.hull.size());
                    all_vertices += static_cast<long>(with_all.size());
                    ++hull_patches;
                }
            }
            // an affine field, positive on the cell: S is its mean over each patch
            {
                Real extent = 0.0;
                for (const detail::Fragment& f : set.fragments()) {
                    for (const Vec3& v : f.poly) {
                        extent = std::max({extent, std::abs(v.x), std::abs(v.y), std::abs(v.z)});
                    }
                }
                const Vec3 grad{0.5, 0.3, 0.2};
                const Real c0 = 1.0 + (std::abs(grad.x) + std::abs(grad.y) + std::abs(grad.z)) * extent;
                const auto field = [&](Vec3 x) { return c0 + dot(grad, x); };
                const Real range = (std::abs(grad.x) + std::abs(grad.y) + std::abs(grad.z)) * 2 * extent;
                std::vector<Colour> arrival(static_cast<std::size_t>(arriving), Colour{}), slopes;
                for (const int q : uniform) {
                    const Quadrature quad = quadrature(set, q);
                    Real m = 0.0, w = 0.0;
                    for (std::size_t k = 0; k < quad.point.size(); ++k) {
                        m += quad.weight[k] * field(quad.point[k]);
                        w += quad.weight[k];
                    }
                    arrival[static_cast<std::size_t>(set.arriving_first(q))] = Colour{m / w, m / w, m / w};
                }
                set.arrival_slopes(arrival, &slopes);
                for (const int q : uniform) {
                    const detail::Patch& P = set.patch(q);
                    Offset axis = {0, 0};
                    const int cls = classify(q, &axis);
                    ++classes[cls].patches;
                    if (cls == 3) {
                        continue;
                    }
                    Real worst = 0.0;
                    if (cls == 2) {
                        // along the line only: the slope's component along it against the field's
                        const std::size_t a = static_cast<std::size_t>(set.arriving_first(q));
                        const Real gt1 = dot(grad, P.frame.t1), gt2 = dot(grad, P.frame.t2);
                        const Real along = (slopes[2 * a].x - gt1) * axis[0] + (slopes[2 * a + 1].x - gt2) * axis[1];
                        worst = std::abs(along) / (std::abs(grad.x) + std::abs(grad.y) + std::abs(grad.z));
                    } else {
                        for (const Vec3& x : quadrature(set, q).point) {
                            worst = std::max(worst, std::abs(value_at(arrival, slopes, q, x) - field(x)) / range);
                        }
                    }
                    classes[cls].worst = std::max(classes[cls].worst, worst);
                }
            }
        }
        const std::string condition = "the cells of the scene '" + name + "' (" + num(double(cells)) + " cells, " +
                                      num(double(patches)) + " uniform surface patches), no patch dark";
        for (int k = 0; k < 4; ++k) {
            const Conservation& K = conservation[k];
            if (K.patches == 0) {
                continue;
            }
            identity(
                std::string("conservation by class (") + classes[k].name +
                    "): the integral of the reconstruction over a patch is its mean times its area",
                condition + ", " + num(double(K.patches)) + " patches of the class, a random mean on each",
                "worst |ratio - 1| " + sci(K.worst_ratio) +
                    "; in units of the summation's rounding bound (n + 8) eps sum|R| / A: " + sci(K.worst_bound_units),
                "ratio 1 within the bound", K.worst_bound_units, 1.0);
        }
        identity("the hull of a patch's vertices carries all its constraints: the slope with the hull's vertices is "
                 "the slope "
                 "with every fragment's vertex",
                 condition + ", a random mean on every patch, about half of them dark (1e-8)",
                 num(double(hull_patches)) + " patches, " + num(double(hull_vertices)) + " hull vertices against " +
                     num(double(all_vertices)) +
                     " fragment vertices; worst |difference| over the largest slope component " + sci(worst_hull),
                 "0 (rounding only)", worst_hull, 1e-9);
        identity("a constant field is reproduced exactly", condition,
                 "largest |R - 3.25| over every patch's quadrature points " + sci(worst_constant), "0", worst_constant,
                 0.0);
        for (const ByClass& C : classes) {
            if (C.patches == 0) {
                property_line(std::string("an affine field is reproduced, class: ") + C.name, condition,
                              "no patch of this class in this scene",
                              "(the class is covered by the random stencils in B)", "-");
                continue;
            }
            if (std::string(C.name) == "no neighbour") {
                property_line(std::string("a patch with ") + C.name, condition,
                              num(double(C.patches)) + " patches (no slope, nothing to reproduce)", "-", "-");
                continue;
            }
            identity(std::string("an affine field is reproduced, class: ") + C.name, condition,
                     num(double(C.patches)) +
                         " patches, worst error over the field's range (along the line, over its gradient, for the "
                         "rank-deficient) " +
                         sci(C.worst),
                     "0 (rounding only)", C.worst, 1e-9);
        }
    }

    int program_main(int, char**) {
        patches_of_scene("slit");
        counter_examples();
        big_patch();
        random_stencils();
        std::printf("%s\n", failures == 0 ? "all identities hold" : "AN IDENTITY FAILED");
        return 0;
    }

}  // namespace

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
