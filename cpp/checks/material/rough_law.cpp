// Check: the glTF metallic-roughness law (docs/implementation.md 13.1) against itself,
// as functions of the material and two directions alone.
// (1) f is reciprocal, f(wo, wi) = f(wi, wo), to rounding, at a lattice of pairs.
// (2) The literal mix of the glTF appendix, (1 - F(o.h)) diffuse + F(o.h) D V, by a
//     brute-force quadrature at roughness 0.15 and cos_o 0.1 (plastic): its albedo
//     exceeds 1 (the row printed is the reason for the law of 13.1, not a judgement).
// (3) The law's directional albedo is at most 1 in every channel, on a grid of
//     roughness (0.05 to 1), metallic (0, 0.5, 1), a bright and a coloured base, and
//     cos_o from 0.05 to 1, by the brute-force quadrature of the hemisphere where its
//     grid resolves the lobe (the lobe's width in the azimuth, about 2 alpha cos_o, at
//     least several steps: rough_quadrature.hpp) and by the sampler's own
//     draws (within 4 standard errors) everywhere; the albedo of the draws equals the
//     quadrature's within 4 standard errors, and the tables' closed form
//     (rough_albedo) is within check_rough_tables of both.
// (4) The sampler follows the density it reports, on eight materials and four cosines:
//     the means of two test functions of the drawn direction against the quadrature
//     of the function times the density, the histogram (nine polar by eight azimuthal
//     cells, the draws that fall below the surface as one more) against the density's
//     mass in each cell within 4.5 standard errors of a count, and the density's
//     integral against 1 less the share of draws that fall below the surface.
// (5) The weights of the draw (13.1, "Drawing a direction"): over a grid of roughness (0.05
//     to 1), base and cos_o (0.05 to 1), 2^21 draws a case, the largest weight over the mean
//     weight, and the largest weight over the bound the document states (below 1 in every
//     case).
// (6) The scatter density's normaliser against the mean the response reads: printed.
// Arguments: none.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/material/rough_quadrature.hpp"

using namespace bolt;
using namespace bolt::quad;

namespace {

    constexpr long DRAWS = 1L << 16;
    // The quadrature's grid is this many times coarser (96 panels by 1024 azimuths for the
    // albedo, 192 by 2048 for the histogram) and resolves the lobes that are that many times
    // wider.
    constexpr int GRID_COARSE = 4, HIST_COARSE = 2;

    struct Case {
        const char* name;
        Colour base;
        Real metallic, roughness;
    };

    Material material_of(const Case& c) {
        Material m;
        m.rho = c.base;
        m.gltf = true;
        m.metallic = c.metallic;
        m.roughness = c.roughness;
        return m;
    }

    bool reciprocity(const Case* cases, int n, const Frame& side) {
        Real worst = 0.0;
        for (int c = 0; c < n; ++c) {
            const Material m = material_of(cases[c]);
            auto dir = [&](int a, int b) {
                const Real th = 0.5 * PI * (a + 0.5) / 24.0,
                           ph = 2.0 * PI * (b + 0.5) / 24.0;
                return std::sin(th) * std::cos(ph) * side.t1 +
                       std::sin(th) * std::sin(ph) * side.t2 + std::cos(th) * side.m;
            };
            for (int i = 0; i < 24; ++i) {
                for (int j = 0; j < 24; ++j) {
                    const Vec3 x = dir(i, j), y = dir(23 - j, (i * 5 + 3) % 24);
                    const Colour f = rough_response(m, side, x, y).f,
                                 g = rough_response(m, side, y, x).f;
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real big = std::max(f[ch], g[ch]);
                        if (big > 0.0) {
                            worst = std::max(worst, std::abs(f[ch] - g[ch]) / big);
                        }
                    }
                }
            }
        }
        const bool ok = worst <= numerics().check_rough_reciprocity;
        std::printf("reciprocity f(wo, wi) = f(wi, wo): largest relative difference "
                    "%.2e  %s\n",
                    worst, ok ? "ok" : "FAIL");
        return ok;
    }

// The literal mix of the glTF appendix: (1 - F(o.h)) (1 - m) c / pi + F(o.h) D V, F0 =
// 0.04 (1 - m) + c m (Schlick).
LawResponse literal_response(const Material& m, const Frame& side, Vec3 wo, Vec3 wi) {
    LawResponse r;
    const Real co = dot(side.m, wo), ci = dot(side.m, wi);
    if (!(co > 0.0) || !(ci > 0.0)) {
        return r;
    }
    const Real alpha = std::max(m.roughness * m.roughness, numerics().rough_alpha_min);
    const Real a2 = alpha * alpha;
    const Vec3 h = normalize(wo + wi);
    const Real ch = dot(side.m, h), oh = dot(wo, h);
    const Real q = ch * ch * (a2 - 1.0) + 1.0;
    const Real D = a2 / (PI * q * q);
    const Real V = 0.5 / (ci * std::sqrt(co * co * (1.0 - a2) + a2) +
                          co * std::sqrt(ci * ci * (1.0 - a2) + a2));
    const Real x = 1.0 - oh, x5 = x * x * x * x * x;
    const Real d = 0.04 * (1.0 - m.metallic);
    const Colour f0 = Colour{d, d, d} + m.metallic * m.rho;
    const Colour one{1.0, 1.0, 1.0};
    const Colour F = f0 + x5 * (one - f0);
    r.f = ((1.0 - m.metallic) / PI) * ((one - F) * m.rho) + (D * V) * F;
    return r;
}

struct Draws {
    Real sum[3] = {0, 0, 0}, sq[3] = {0, 0, 0};
    Real g1 = 0.0, g2 = 0.0, g1sq = 0.0, g2sq = 0.0;
    long below = 0;
    std::vector<long> count = std::vector<long>(THETA_BINS * PHI_BINS, 0);
};

// `n` keyed draws of the law from wo.
Draws draw(const Material& m, const Frame& side, Vec3 wo, long id, long n) {
    Draws out;
#pragma omp parallel
    {
        Draws local;
#pragma omp for schedule(static)
        for (long s = 0; s < n; ++s) {
            auto key = [&](Purpose p) {
                return keyed_uniform(static_cast<std::uint64_t>(id),
                                     static_cast<std::uint64_t>(s), 0, p);
            };
            const LawSample d =
                rough_sample(m, side, wo, key(PURPOSE_LOBE),
                             {key(PURPOSE_DIRECTION_U), key(PURPOSE_DIRECTION_V)});
            for (int ch = 0; ch < 3; ++ch) {
                local.sum[ch] += d.weight[ch];
                local.sq[ch] += d.weight[ch] * d.weight[ch];
            }
            if (!(d.pdf > 0.0)) {
                local.below += 1;
                continue;
            }
            const Real c2 = dot(d.direction, side.m) * dot(d.direction, side.m);
            const Real t2 = dot(d.direction, side.t1) * dot(d.direction, side.t1);
            local.g1 += c2;
            local.g2 += t2;
            local.g1sq += c2 * c2;
            local.g2sq += t2 * t2;
            local.count[static_cast<std::size_t>(cell_of(side, d.direction))] += 1;
        }
#pragma omp critical
        {
            for (int ch = 0; ch < 3; ++ch) {
                out.sum[ch] += local.sum[ch];
                out.sq[ch] += local.sq[ch];
            }
            out.g1 += local.g1;
            out.g2 += local.g2;
            out.g1sq += local.g1sq;
            out.g2sq += local.g2sq;
            out.below += local.below;
            for (std::size_t b = 0; b < out.count.size(); ++b) {
                out.count[b] += local.count[b];
            }
        }
    }
    return out;
}

// The standard errors of (mean_sum / n - exact).
Real z_of(Real n, Real mean_sum, Real sq_sum, Real exact) {
    const Real mean = mean_sum / n;
    const Real var = std::max<Real>(0.0, sq_sum / n - mean * mean);
    return (mean - exact) / std::sqrt(std::max(var, Real(1e-300)) / n);
}

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    layer_albedo(1.0, 1.0);  // the tables, made outside the parallel regions
    const Frame side = frame_about(normalize({0.3, 0.5, 0.8}));
    auto wo_of = [&](Real co) { return std::sqrt(1.0 - co * co) * side.t1 + co * side.m; };
    const Case cases[] = {{"metal 0.15", {0.9, 0.9, 0.9}, 1.0, 0.15},
                          {"metal 0.3", {0.9, 0.65, 0.3}, 1.0, 0.3},
                          {"metal 0.6", {0.9, 0.9, 0.9}, 1.0, 0.6},
                          {"metal 1.0", {0.9, 0.65, 0.3}, 1.0, 1.0},
                          {"plastic 0.15", {0.8, 0.12, 0.08}, 0.0, 0.15},
                          {"plastic 0.5", {0.8, 0.12, 0.08}, 0.0, 0.5},
                          {"plastic 1.0", {0.8, 0.12, 0.08}, 0.0, 1.0},
                          {"half 0.5", {0.7, 0.3, 0.2}, 0.5, 0.5}};
    const auto t0 = std::chrono::steady_clock::now();
    const auto lap = [&](const char* what) {
        std::printf("  (%s: %.1f s so far)\n", what,
                    std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count());
    };
    bool ok = reciprocity(cases, 8, side);

    // (2) The literal mix of the glTF appendix: a brute-force midpoint quadrature of
    // 8000 x 3000 (polar x azimuth) points, the lobe at this angle being the narrowest
    // thing in the check; the law of 13.1 there by its draws.
    {
        Material m = material_of(cases[4]);
        const Vec3 wo = wo_of(0.1);
        constexpr int NT = 8000, NP = 3000;
        Real a[3] = {0, 0, 0};
#pragma omp parallel for reduction(+ : a[:3]) schedule(static)
        for (int i = 0; i < NT; ++i) {
            const Real th = 0.5 * PI * (i + 0.5) / NT;
            const Real w = std::sin(th) * (0.5 * PI / NT) * (2.0 * PI / NP) * std::cos(th);
            for (int j = 0; j < NP; ++j) {
                const Real ph = 2.0 * PI * (j + 0.5) / NP;
                const Vec3 wi = std::sin(th) * std::cos(ph) * side.t1 +
                                std::sin(th) * std::sin(ph) * side.t2 +
                                std::cos(th) * side.m;
                const Colour f = literal_response(m, side, wo, wi).f;
                a[0] += w * f.x;
                a[1] += w * f.y;
                a[2] += w * f.z;
            }
        }
        const Draws d = draw(m, side, wo, 77, DRAWS);
        const Real n = static_cast<Real>(DRAWS);
        std::printf(
            "the literal mix of the glTF appendix: albedo %.4f %.4f %.4f at roughness "
            "0.15, cos_o 0.1 (plastic, base 0.8 0.12 0.08); the law of 13.1 there: "
            "%.4f %.4f %.4f (draws)\n",
            a[0], a[1], a[2], d.sum[0] / n, d.sum[1] / n, d.sum[2] / n);
    }

    lap("(1) and (2)");
    // (3) The albedo on the grid.
    const Real roughness[] = {0.05, 0.15, 0.3, 0.6, 1.0};
    const Real metallic[] = {0.0, 0.5, 1.0};
    const Colour bases[] = {{0.95, 0.95, 0.95}, {0.9, 0.5, 0.2}};
    const Real grid_cosines[] = {0.05, 0.1, 0.4, 0.75, 1.0};
    const long grid_draws = 1L << 16;
    Real worst_excess = -1.0, worst_table = 0.0;
    long id = 1000, grid_cases = 0, failed = 0;
    for (Real r : roughness) {
        for (Real me : metallic) {
            for (const Colour& base : bases) {
                Material m;
                m.rho = base;
                m.gltf = true;
                m.metallic = me;
                m.roughness = r;
                for (Real co : grid_cosines) {
                    const Vec3 wo = wo_of(co);
                    const Draws d = draw(m, side, wo, id++, grid_draws);
                    const Real n = static_cast<Real>(grid_draws);
                    const Colour closed = rough_albedo(m, co);
                    Colour quad = closed;
                    bool have_quad = resolves(r, co, GRID_COARSE);
                    if (have_quad) {
                        quad = quadrature(m, side, wo, false, GRID_COARSE).albedo;
                    }
                    for (int ch = 0; ch < 3; ++ch) {
                        const Real mean = d.sum[ch] / n;
                        const Real se =
                            std::sqrt(std::max<Real>(0.0, d.sq[ch] / n - mean * mean) / n);
                        const Real best = have_quad ? quad[ch] : mean;
                        // The albedo itself (by the quadrature where there is one, by
                        // the draws otherwise) against 1; the draws against the
                        // quadrature; the closed form against what they give.
                        const Real excess = (have_quad ? quad[ch] : mean + 4.0 * se) - 1.0;
                        worst_excess = std::max(worst_excess, excess);
                        // The closed form against the quadrature, or against the draws
                        // within their error where the grid does not resolve the lobe.
                        const Real gap = std::abs(closed[ch] - best);
                        const Real slack = have_quad ? 0.0 : 4.0 * se;
                        if (have_quad) {
                            worst_table = std::max(worst_table, gap);
                        }
                        const bool good =
                            excess <= numerics().check_rough_tables &&
                            gap <= numerics().check_rough_tables + slack &&
                            (!have_quad || std::abs(mean - quad[ch]) <= 4.0 * se);
                        if (!good) {
                            failed += 1;
                            std::printf(
                                "  FAIL roughness %.2f metallic %.1f base %.2f %.2f %.2f "
                                "cos_o %.2f channel %d: quadrature %.5f draws %.5f +- "
                                "%.5f closed form %.5f\n",
                                r, me, base.x, base.y, base.z, co, ch, quad[ch], mean, se,
                                closed[ch]);
                        }
                    }
                    grid_cases += 1;
                }
            }
        }
    }
    const bool grid_ok = failed == 0;
    std::printf(
        "albedo grid: %ld cases (roughness 0.05 to 1, metallic 0 to 1, cos_o 0.05 to 1): "
        "largest albedo above 1 %+.2e (the tables' bound check_rough_tables %.1e), "
        "largest |closed form - quadrature| %.2e  %s\n",
        grid_cases, worst_excess, numerics().check_rough_tables, worst_table,
        grid_ok ? "ok" : "FAIL");
    ok = grid_ok && ok;

    lap("(3)");
    // (4) The sampler against its density.
    const Real cosines[] = {0.1, 0.4, 0.75, 1.0};
    id = 0;
    for (const Case& c : cases) {
        const Material m = material_of(c);
        for (Real co : cosines) {
            if (!resolves(c.roughness, co, HIST_COARSE)) {
                std::printf("%-12s cos_o %.2f  skipped: the quadrature does not resolve "
                            "the lobe\n",
                            c.name, co);
                continue;
            }
            const Vec3 wo = wo_of(co);
            const Quadrature q = quadrature(m, side, wo, true, HIST_COARSE);
            const Draws d = draw(m, side, wo, id++, DRAWS);
            const Real n = static_cast<Real>(DRAWS);
            Real zmax = 0.0;
            for (int ch = 0; ch < 3; ++ch) {
                zmax = std::max(zmax, std::abs(z_of(n, d.sum[ch], d.sq[ch], q.albedo[ch])));
            }
            const Real z1 = z_of(n, d.g1, d.g1sq, q.cos2),
                       z2 = z_of(n, d.g2, d.g2sq, q.tangent2);
            const Real outside = static_cast<Real>(d.below) / n;
            const Real pse = std::sqrt(std::max(outside * (1.0 - outside), 1.0 / n) / n);
            const Real zp = ((1.0 - outside) - q.density) / pse;
            Real zh = 0.0;
            for (int b = 0; b < THETA_BINS * PHI_BINS; ++b) {
                const Real expect = q.mass[b] * n;
                const Real got = static_cast<Real>(d.count[static_cast<std::size_t>(b)]);
                if (expect < 20.0 && got < 20.0) {
                    continue;
                }
                zh = std::max(zh, std::abs((got - expect) / std::sqrt(expect + 1.0)));
            }
            const bool good = zmax < 4.0 && std::abs(z1) < 4.0 && std::abs(z2) < 4.0 &&
                              std::abs(zp) < 4.0 && zh < 4.5;
            std::printf(
                "%-12s cos_o %.2f  albedo %.4f %.4f %.4f  draws %+.2f standard errors  "
                "E cos^2 %+.2f  E tangent^2 %+.2f  density %.5f (1 - below %.5f) %+.2f  "
                "histogram worst %.2f  %s\n",
                c.name, co, q.albedo.x, q.albedo.y, q.albedo.z, zmax, z1, z2, q.density,
                1.0 - outside, zp, zh, good ? "ok" : "FAIL");
            ok = good && ok;
        }
    }
    lap("(4)");
    // (5) The weights of the draw: the largest over the mean, by case.
    {
        struct Row {
            const char* name;
            Colour base;
            Real metallic;
        };
        const Row rows[] = {{"metal", {0.9, 0.9, 0.9}, 1.0},
                            {"gold", {0.9, 0.65, 0.3}, 1.0},
                            {"plastic", {0.8, 0.12, 0.08}, 0.0},
                            {"half", {0.7, 0.3, 0.2}, 0.5}};
        const Real rough[] = {0.05, 0.10, 0.15, 0.20, 0.25, 0.50, 1.00};
        const Real cs[] = {0.05, 0.2, 0.5, 1.0};
        const long n = 1L << 18;
        std::printf("weights of the draw (%ld draws a case): per cos_o, the largest weight over the "
                    "mean, then over the stated bound (13.1)\n",
                    n);
        std::printf("  %-8s %-9s", "material", "roughness");
        for (Real co : cs) {
            std::printf("  cos_o %.2f       ", co);
        }
        std::printf("\n");
        Real worst_ratio = 0.0;
        long wid = 5000;
        for (const Row& row : rows) {
            for (Real r : rough) {
                Material m;
                m.rho = row.base;
                m.gltf = true;
                m.metallic = row.metallic;
                m.roughness = r;
                std::printf("  %-8s %-9.2f", row.name, r);
                for (Real co : cs) {
                    const Vec3 wo = wo_of(co);
                    Real largest = 0.0, sum[3] = {0, 0, 0};
                    ++wid;
#pragma omp parallel for reduction(max : largest) reduction(+ : sum[:3]) schedule(static)
                    for (long s = 0; s < n; ++s) {
                        auto key = [&](Purpose p) {
                            return keyed_uniform(static_cast<std::uint64_t>(wid),
                                                 static_cast<std::uint64_t>(s), 0, p);
                        };
                        const LawSample d = rough_sample(
                            m, side, wo, key(PURPOSE_LOBE),
                            {key(PURPOSE_DIRECTION_U), key(PURPOSE_DIRECTION_V)});
                        for (int ch = 0; ch < 3; ++ch) {
                            sum[ch] += d.weight[ch];
                            largest = std::max(largest, d.weight[ch]);
                        }
                    }
                    const Real mean_max = std::max({sum[0], sum[1], sum[2]}) / n;
                    const Real ratio = largest / rough_weight_bound(m, co);
                    worst_ratio = std::max(worst_ratio, ratio);
                    std::printf("  %8.2f %6.3f", mean_max > 0.0 ? largest / mean_max : 0.0,
                                ratio);
                }
                std::printf("\n");
            }
        }
        const bool bounded = worst_ratio < 1.0;
        std::printf("the largest weight over its bound, every case: %.4f  %s\n", worst_ratio,
                    bounded ? "ok" : "FAIL");
        ok = bounded && ok;
    }

    // (6) The scatter density's normaliser against the mean the response reads (13.1): the
    // integral of 2 (1 - A1) mu d mu through the table's own interpolation (linear in sqrt
    // mu), by a midpoint rule, over 1 - A1_avg.
    {
        Real worst = 0.0;
        const int steps = 1 << 16;
        for (Real r : {0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0}) {
            Real total = 0.0;
            for (int k = 0; k < steps; ++k) {
                const Real x = (k + 0.5) / steps;
                total += 4.0 * (1.0 - layer_albedo(x * x, r).a1) * x * x * x / steps;
            }
            worst = std::max(worst, std::abs(total / (1.0 - layer_mean(r).a1) - 1.0));
        }
        std::printf("the scatter density's normaliser over 1 - A1_avg: within %.2e of 1 "
                    "(roughness 0.05 to 1)\n",
                    worst);
    }
    return ok ? 0 : 1;
}
