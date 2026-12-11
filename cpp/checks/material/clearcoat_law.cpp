// Check: the clear coat's law (docs/implementation.md 13.6) as pure functions, over a Lambert
// base, a plastic (metallic 0) and a metal (metallic 1), each under coats of several factors
// and roughnesses.
// (1) Reciprocity: f(wo, wi) = f(wi, wo) at a lattice of pairs, to rounding.
// (2) The albedo, the integral of f cos over the hemisphere, by a quadrature in the polar and
//     azimuthal angle at six cosines of the viewer (0.05 to 1): printed by case, and the largest
//     over every case (a white base under a coat of factor 1: the law's loss and excess).
// (3) The sampler follows the law: the draws (half a million a case, keyed) give the albedo of (2)
//     within 4 standard errors (coats of roughness 0.3 and above, whose lobe the quadrature
//     resolves), and the histogram of the drawn directions over the hemisphere (nine polar by
//     eight azimuthal cells) the density's mass in each cell within 4.5 standard errors of a
//     count; the density integrates to 1 less the share of draws below the side.
// (4) The weights are bounded: no weight of any draw exceeds w_b / (1 - k / 2) + 2, w_b =
//     f_b cos / p_b of the base at the direction drawn (1 for Lambert; the metallic-roughness
//     law's own weight, bounded by rough_weight_bound, 13.1); the largest weight, the largest w_b
//     and the largest ratio of the one to the bound, and to the bound with the base's stated
//     bound in place of w_b, are printed.
// (5) What the law conserves: no albedo above 1 (+ the tables' 2e-3, 13.1) for a base whose
//     albedo is at most 1; and, beside it, the albedo of the extension's own layering (the
//     base attenuated by 1 - k F_c(wo.h)), which creates light at grazing: its excess is the
//     reason for the attenuation the law uses.
// Arguments: none.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/clearcoat.hpp"

using namespace bolt;

namespace {

    constexpr int POLAR = 1024, AZIMUTH = 1024;
    constexpr int THETA_BINS = 9, PHI_BINS = 8;
    constexpr long DRAWS = 1L << 19;
    // The standard errors a sampled quantity may stand from its truth (the albedo, a count).
    constexpr Real ALBEDO_ERRORS = 4.0, COUNT_ERRORS = 4.5;
    // The tables' allowance of the law's albedo above 1 (13.1).
    constexpr Real TABLE_EXCESS = 2e-3;

    const Frame SIDE{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}};

    struct Case {
        std::string name;
        Material base;
        Coat coat;
        Real base_bound;
    };

    Material lambert(Real rho) {
        Material m;
        m.rho = {rho, rho, rho};
        return m;
    }
    Material gltf(Real colour, Real metallic, Real roughness) {
        Material m;
        m.rho = {colour, colour, colour};
        m.gltf = true;
        m.metallic = metallic;
        m.roughness = roughness;
        return m;
    }

    Vec3 direction(Real theta, Real phi) {
        return {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi),
                std::cos(theta)};
    }

    int failures = 0;
    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    // The albedo by quadrature, a channel's mean (the cases' channels are equal).
    Real albedo(const Case& c, Vec3 wo) {
        Real sum = 0.0;
        for (int i = 0; i < POLAR; ++i) {
            const Real theta = 0.5 * PI * (i + 0.5) / POLAR;
            Real row = 0.0;
            for (int j = 0; j < AZIMUTH; ++j) {
                const Real phi = 2.0 * PI * (j + 0.5) / AZIMUTH;
                const Vec3 wi = direction(theta, phi);
                row += coated_response(c.base, c.coat, SIDE, wo, wi).f.x * wi.z;
            }
            sum += row * std::sin(theta);
        }
        return sum * (0.5 * PI / POLAR) * (2.0 * PI / AZIMUTH);
    }

    LawSample draw(const Case& c, Vec3 wo, long k, std::uint64_t stream) {
        return coated_sample(c.base, c.coat, SIDE, wo, keyed_uniform(stream, k, 0, 1),
                             keyed_uniform(stream, k, 0, 2),
                             {keyed_uniform(stream, k, 0, 3), keyed_uniform(stream, k, 0, 4)});
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    std::vector<Case> cases;
    const struct {
        Real k, r;
    } coats[] = {{1.0, 0.05}, {1.0, 0.3}, {0.6, 0.6}, {0.3, 0.3}};
    for (const auto& co : coats) {
        const std::string tag = " under k " + std::to_string(co.k).substr(0, 3) + " r " +
                                std::to_string(co.r).substr(0, 4);
        cases.push_back({"lambert 0.999" + tag, lambert(0.999), {co.k, co.r}, 1.0});
        cases.push_back({"lambert 0.5" + tag, lambert(0.5), {co.k, co.r}, 1.0});
        cases.push_back({"plastic 0.999 r 0.5" + tag, gltf(0.999, 0.0, 0.5), {co.k, co.r}, 0.0});
        cases.push_back({"metal 0.999 r 0.3" + tag, gltf(0.999, 1.0, 0.3), {co.k, co.r}, 0.0});
        cases.push_back({"metal 0.999 r 0.1" + tag, gltf(0.999, 1.0, 0.1), {co.k, co.r}, 0.0});
    }

    // (1) reciprocity.
    {
        Real worst = 0.0;
        long pairs = 0;
        for (const Case& c : cases) {
            for (int a = 0; a < 12; ++a) {
                for (int b = 0; b < 12; ++b) {
                    const Vec3 wo = direction(0.12 + 1.4 * a / 12.0, 0.5 + 0.9 * a),
                               wi = direction(0.08 + 1.45 * b / 12.0, 2.1 + 0.7 * b);
                    const Colour x = coated_response(c.base, c.coat, SIDE, wo, wi).f,
                                 y = coated_response(c.base, c.coat, SIDE, wi, wo).f;
                    const Real scale = std::abs(x.x) + std::abs(y.x);
                    if (scale > 0.0) {
                        worst = std::max(worst, std::abs(x.x - y.x) / scale);
                    }
                    ++pairs;
                }
            }
        }
        std::printf("reciprocity: %ld pairs, worst |f(wo,wi) - f(wi,wo)| / (|.| + |.|) %.3e\n",
                    pairs, worst);
        expect(worst <= numerics().check_rough_reciprocity, "f(wo, wi) = f(wi, wo) to rounding");
    }

    // (2) the albedo by angle; (3) the sampler's; (4) the weights.
    const Real cosines[] = {0.05, 0.1, 0.2, 0.4, 0.7, 1.0};
    Real largest_albedo = 0.0, least_white = 1e9, largest_weight_ratio = 0.0, albedo_above_one = 0.0;
    Real largest_stated_ratio = 0.0;
    std::string where_largest, where_least;
    std::uint64_t stream = 100;
    for (const Case& c : cases) {
        std::printf("%s\n  albedo by cos_o:", c.name.c_str());
        const bool lobes_resolved = c.coat.roughness >= 0.3 && (!c.base.gltf || c.base.roughness >= 0.3);
        bool sampler_ok = true, bound_ok = true;
        Real largest_weight = 0.0, largest_base_weight = 0.0;
        for (const Real mu : cosines) {
            const bool resolved = lobes_resolved && mu >= 0.2;
            const Vec3 wo = direction(std::acos(mu), 0.3);
            const Real quad = resolved ? albedo(c, wo) : 0.0;
            ++stream;
            Real sum = 0.0, sum2 = 0.0;
            long below = 0;
            std::vector<long> count(static_cast<std::size_t>(THETA_BINS * PHI_BINS), 0);
            for (long k = 0; k < DRAWS; ++k) {
                const LawSample s = draw(c, wo, k, stream);
                sum += s.weight.x;
                sum2 += s.weight.x * s.weight.x;
                const Real w = std::max({s.weight.x, s.weight.y, s.weight.z});
                largest_weight = std::max(largest_weight, w);
                if (s.pdf > 0.0) {
                    const Real wi_cos = s.direction.z;
                    const Real base_pdf = base_density(c.base, SIDE, wo, s.direction);
                    const Real wb = base_pdf > 0.0
                                        ? base_response(c.base, SIDE, wo, s.direction).x * wi_cos / base_pdf
                                        : Real(0.0);
                    largest_base_weight = std::max(largest_base_weight, wb);
                    const Real bound = wb / (1.0 - 0.5 * c.coat.factor) + 2.0;
                    largest_weight_ratio = std::max(largest_weight_ratio, w / bound);
                    if (w > bound * (1.0 + 1e-9)) {
                        bound_ok = false;
                    }
                    // The bound as the documents state it: the base's stated bound (1 for a
                    // Lambert base, rough_weight_bound at the viewer's cosine otherwise).
                    const Real stated =
                        (c.base.gltf ? rough_weight_bound(c.base, mu) : Real(1.0)) /
                            (1.0 - 0.5 * c.coat.factor) + 2.0;
                    largest_stated_ratio = std::max(largest_stated_ratio, w / stated);
                    if (w > stated * (1.0 + 1e-9)) {
                        bound_ok = false;
                    }
                }
                if (!(s.direction.z > 0.0) || !(s.pdf > 0.0)) {
                    ++below;
                    continue;
                }
                const Real theta = std::acos(std::min<Real>(1.0, s.direction.z));
                Real phi = std::atan2(s.direction.y, s.direction.x);
                if (phi < 0.0) {
                    phi += 2.0 * PI;
                }
                const int tb = std::min(THETA_BINS - 1, static_cast<int>(theta / (0.5 * PI) * THETA_BINS));
                const int pb = std::min(PHI_BINS - 1, static_cast<int>(phi / (2.0 * PI) * PHI_BINS));
                ++count[static_cast<std::size_t>(tb * PHI_BINS + pb)];
            }
            const Real mean = sum / DRAWS;
            const Real se = std::sqrt(std::max<Real>(0.0, sum2 / DRAWS - mean * mean) / DRAWS);
            // The albedo shown: the quadrature where the lobes are resolved, else the sampler's.
            const Real shown = resolved ? quad : mean;
            std::printf(" %.4f", shown);
            if (shown > 1.0 + TABLE_EXCESS && c.base.rho.x > 0.99) {
                albedo_above_one = std::max(albedo_above_one, shown);
            }
            if (c.coat.factor == 1.0 && c.base.rho.x > 0.99) {
                if (shown > largest_albedo) {
                    largest_albedo = shown;
                    where_largest = c.name + " at cos " + std::to_string(mu).substr(0, 4);
                }
                if (shown < least_white) {
                    least_white = shown;
                    where_least = c.name + " at cos " + std::to_string(mu).substr(0, 4);
                }
            }
            if (resolved && std::abs(mean - quad) > ALBEDO_ERRORS * se + 3e-4) {
                sampler_ok = false;
                std::printf("\n    the sampler's albedo %.5f (se %.5f) against the quadrature %.5f at cos %.2f",
                            mean, se, quad, mu);
            }
            // The histogram against the density's mass in each cell.
            if (resolved) {
                Real mass_total = 0.0;
                for (int tb = 0; tb < THETA_BINS; ++tb) {
                    for (int pb = 0; pb < PHI_BINS; ++pb) {
                        Real mass = 0.0;
                        const int sub = 48;
                        for (int i = 0; i < sub; ++i) {
                            const Real th = 0.5 * PI * (tb + (i + 0.5) / sub) / THETA_BINS;
                            for (int j = 0; j < sub; ++j) {
                                const Real ph = 2.0 * PI * (pb + (j + 0.5) / sub) / PHI_BINS;
                                mass += coated_response(c.base, c.coat, SIDE, wo,
                                                        direction(th, ph)).pdf * std::sin(th);
                            }
                        }
                        mass *= (0.5 * PI / THETA_BINS / sub) * (2.0 * PI / PHI_BINS / sub);
                        mass_total += mass;
                        const Real expected = mass * DRAWS;
                        const Real sigma = std::sqrt(std::max<Real>(1.0, expected * (1.0 - mass)));
                        const long got = count[static_cast<std::size_t>(tb * PHI_BINS + pb)];
                        if (std::abs(static_cast<Real>(got) - expected) > COUNT_ERRORS * sigma) {
                            sampler_ok = false;
                            std::printf("\n    cell (%d, %d) at cos %.2f: %ld draws, the density says %.1f",
                                        tb, pb, mu, got, static_cast<double>(expected));
                        }
                    }
                }
                const Real above = 1.0 - static_cast<Real>(below) / DRAWS;
                if (std::abs(mass_total - above) > 3e-3) {
                    sampler_ok = false;
                    std::printf("\n    the density's mass %.5f against the share above the side %.5f at cos %.2f",
                                mass_total, above, mu);
                }
            }
        }
        std::printf("\n  largest weight %.4f, the base's own largest w_b %.4f\n", largest_weight,
                    largest_base_weight);
        expect(sampler_ok, c.name + (lobes_resolved ? ": the sampler follows the law (albedo, histogram, mass)"
                                              : ": (lobe narrower than the quadrature: not held)"));
        expect(bound_ok, c.name + ": no weight above its bound");
    }
    std::printf("white base under a coat of factor 1, this law: the albedo is at most %.4f (%s) and at "
                "least %.4f (%s)\n",
                largest_albedo, where_largest.c_str(), least_white, where_least.c_str());
    std::printf("the largest ratio of a weight to its bound: %.4f; to the stated bound (the base's own "
                "stated bound / (1 - k / 2) + 2): %.4f\n",
                largest_weight_ratio, largest_stated_ratio);
    expect(albedo_above_one == 0.0, "no white base's albedo above 1 + the tables' 2e-3 (the quadrature)");
    // The extension's own layering: the base (white Lambert) attenuated by 1 - k F_c(wo.h).
    {
        Real worst = 0.0, at_mu = 0.0, at_k = 0.0, at_r = 0.0;
        for (const auto& co : coats) {
            for (const Real mu : cosines) {
                const Vec3 wo = direction(std::acos(mu), 0.3);
                Real sum = 0.0;
                for (int i = 0; i < POLAR; ++i) {
                    const Real theta = 0.5 * PI * (i + 0.5) / POLAR;
                    Real row = 0.0;
                    for (int j = 0; j < AZIMUTH; ++j) {
                        const Real phi = 2.0 * PI * (j + 0.5) / AZIMUTH;
                        const Vec3 wi = direction(theta, phi);
                        const Vec3 h = normalize(wo + wi);
                        const Coat coat{co.k, co.r};
                        const Real base = 0.999 / PI * (1.0 - co.k * coat_fresnel(dot(wo, h)));
                        row += (base + coat_lobe(coat, SIDE, wo, wi).f.x) * wi.z;
                    }
                    sum += row * std::sin(theta);
                }
                sum *= (0.5 * PI / POLAR) * (2.0 * PI / AZIMUTH);
                if (co.r >= 0.3 && sum > worst) {
                    worst = sum;
                    at_mu = mu;
                    at_k = co.k;
                    at_r = co.r;
                }
            }
        }
        std::printf("the extension's layering over a white Lambert base: the albedo reaches %.4f "
                    "(k %.1f r %.1f at cos %.2f; coats of roughness 0.3 and above)\n",
                    worst, at_k, at_r, at_mu);
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
