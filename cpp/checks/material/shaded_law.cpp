// Check: the law of a shaded surface (docs/implementation.md 13.4) as pure functions: a base
// law (Lambert, plastic, metal) in the shading frame times min(q(wo), q(wi)), q the ratio of
// the shading cosine to the geometric one. The geometric normal is +z, the shading normal
// tilted from it by 0 to 70 degrees about x.
// (1) Reciprocity f(wo, wi) = f(wi, wo) to rounding, 576 direction pairs a tilt and base.
// (2) The albedo of the geometric flux, the integral of f cos_g over the geometric hemisphere
//     (a midpoint rule in polar and azimuth), is at most the base law's albedo in every
//     direction (no light is created); the loss by tilt and angle for a white Lambert base is
//     printed (a viewer toward the tilt, away from it, across it) with the cosine-weighted mean
//     over the viewer's directions.
// (3) The draw follows the law: the mean of the draws' weights equals that albedo within 4
//     standard errors (Lambert, plastic roughness 0.5, metal roughness 0.6: lobes the rule
//     resolves), the weight never exceeds the base draw's bound (rho; rough_weight_bound at the
//     shading cosine), and a draw below either surface has weight 0.
// (4) A shading normal that is the geometric one gives the base law's response, density and draw
//     bit for bit.
// (5) The sides: where a direction is above the shading surface and below the geometric one, or
//     the reverse, and for a viewer below either, f, the weight and the albedo are 0.
// Arguments: none.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/shaded_surface.hpp"

using namespace bolt;

namespace {

    int failures = 0;
    void expect(bool ok, const std::string& what) {
        std::printf("  %-110s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    const Vec3 GEOMETRIC{0.0, 0.0, 1.0};

    // The shading normal tilted from +z by `degrees` about x (toward -y), and its frame.
    Vec3 tilted(Real degrees) {
        const Real a = degrees * PI / 180.0;
        return {0.0, -std::sin(a), std::cos(a)};
    }

    Vec3 direction(Real theta, Real phi) {
        return {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)};
    }

    Material lambert(Real rho) {
        Material m;
        m.rho = {rho, rho, rho};
        return m;
    }
    Material gltf(Colour base, Real metallic, Real roughness) {
        Material m;
        m.rho = base;
        m.gltf = true;
        m.metallic = metallic;
        m.roughness = roughness;
        return m;
    }

    struct Base {
        const char* name;
        Material m;
        bool resolved;  // the quadrature resolves the lobes
    };

    // The albedo of the geometric flux: the integral of f cos_g over the geometric hemisphere.
    Colour albedo(const Material& m, const Frame& shading, Vec3 wo, int polar, int azimuth) {
        Colour sum{};
        for (int i = 0; i < polar; ++i) {
            const Real theta = 0.5 * PI * (i + 0.5) / polar;
            for (int j = 0; j < azimuth; ++j) {
                const Real phi = 2.0 * PI * (j + 0.5) / azimuth;
                const Vec3 wi = direction(theta, phi);
                const Colour f = shaded_response(m, shading, GEOMETRIC, wo, wi).f;
                const Real w = std::sin(theta) * std::cos(theta);
                sum = sum + w * f;
            }
        }
        return (0.5 * PI / polar * 2.0 * PI / azimuth) * sum;
    }

    // The base law's own albedo at the viewer (the shading cosine): rho or the tables'.
    Colour base_albedo(const Material& m, Real cos_s) {
        if (!(cos_s > 0.0)) {
            return {};
        }
        return m.gltf ? rough_albedo(m, cos_s) : m.rho;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    layer_albedo(1.0, 1.0);  // the tables, outside any parallel region
    const Base bases[] = {{"lambert 0.8", lambert(0.8), true},
                          {"plastic 0.5", gltf({0.7, 0.2, 0.1}, 0.0, 0.5), true},
                          {"metal 0.6", gltf({0.9, 0.7, 0.3}, 1.0, 0.6), true},
                          {"metal 0.15", gltf({0.9, 0.9, 0.9}, 1.0, 0.15), false}};
    const Real tilts[] = {0.0, 10.0, 25.0, 45.0, 70.0};

    // (1) Reciprocity.
    {
        Real worst = 0.0;
        long pairs = 0;
        for (const Base& b : bases) {
            for (const Real t : tilts) {
                const Vec3 ns = tilted(t);
                const Frame shading = frame_about_normal(ns);
                for (int a = 0; a < 24; ++a) {
                    for (int c = 0; c < 24; ++c) {
                        const Vec3 wo = direction(0.03 + 1.5 * a / 24.0, 0.4 + 0.8 * a),
                                   wi = direction(0.02 + 1.5 * c / 24.0, 2.2 + 0.9 * c);
                        const Colour f = shaded_response(b.m, shading, GEOMETRIC, wo, wi).f,
                                     g = shaded_response(b.m, shading, GEOMETRIC, wi, wo).f;
                        for (int ch = 0; ch < 3; ++ch) {
                            const Real big = std::max(f[ch], g[ch]);
                            if (big > 0.0) {
                                worst = std::max(worst, std::abs(f[ch] - g[ch]) / big);
                            }
                        }
                        ++pairs;
                    }
                }
            }
        }
        std::printf("reciprocity: %ld pairs, worst relative difference %.3e\n", pairs, worst);
        expect(worst <= numerics().check_rough_reciprocity, "f(wo, wi) = f(wi, wo) to rounding, every tilt and base");
    }

    // (2) Albedo and its loss.
    {
        std::printf("albedo of the geometric flux, white Lambert base (rho 0.999), by tilt: viewer at "
                    "polar angle 0 / 40 / 70 / 85 degrees toward the tilt (T), away (A), across (X)\n");
        const Real viewer[] = {0.0, 40.0, 70.0, 85.0};
        bool below_base = true;
        Real worst_excess = -1.0;
        for (const Real t : tilts) {
            const Vec3 ns = tilted(t);
            const Frame shading = frame_about_normal(ns);
            const Material white = lambert(0.999);
            std::printf("  tilt %4.0f:", t);
            for (const int side : {0, 1, 2}) {
                for (const Real v : viewer) {
                    if (v == 0.0 && side != 0) {
                        continue;
                    }
                    // toward the tilt: the shading normal leans to -y, so the viewer at -y.
                    const Real phi = side == 0 ? 1.5 * PI : side == 1 ? 0.5 * PI : 0.0;
                    const Vec3 wo = direction(v * PI / 180.0, phi);
                    const Colour a = albedo(white, shading, wo, 600, 600);
                    const Colour bound = base_albedo(white, dot(ns, wo));
                    worst_excess = std::max(worst_excess, a.x - bound.x);
                    below_base = below_base && a.x <= bound.x + 2e-3;
                    std::printf(" %c%.0f:%.4f", side == 0 ? 'T' : side == 1 ? 'A' : 'X', v, a.x);
                }
            }
            // The cosine-weighted mean over the viewer's directions: the plate's albedo in a
            // uniform radiance.
            Real mean = 0.0;
            const int P = 32, Q = 64;
            for (int i = 0; i < P; ++i) {
                const Real th = 0.5 * PI * (i + 0.5) / P;
                for (int j = 0; j < Q; ++j) {
                    const Real ph = 2.0 * PI * (j + 0.5) / Q;
                    const Colour a = albedo(white, shading, direction(th, ph), 90, 90);
                    mean += a.x * std::sin(th) * std::cos(th);
                }
            }
            mean *= (0.5 * PI / P) * (2.0 * PI / Q) / PI;
            std::printf("  | mean %.4f\n", mean);
        }
        std::printf("  largest albedo above the base law's own: %+.2e\n", worst_excess);
        expect(below_base, "the albedo is at most the base law's (white Lambert, 5 tilts, 10 viewers)");
    }

    // (3) The draw, (4) flat, (5) the sides.
    {
        const long draws = 1L << 16;
        Real worst_ratio = 0.0;
        bool below_zero = true, mean_ok = true;
        std::uint64_t stream = 1;
        for (const Base& b : bases) {
            for (const Real t : {25.0, 45.0, 70.0}) {
                const Vec3 ns = tilted(t);
                const Frame shading = frame_about_normal(ns);
                for (const Real v : {0.0, 40.0, 70.0}) {
                    for (const int side : {0, 1}) {
                        const Vec3 wo = direction(v * PI / 180.0, side == 0 ? 1.5 * PI : 0.5 * PI);
                        if (!(dot(ns, wo) > 0.0)) {
                            continue;
                        }
                        ++stream;
                        Real sum = 0.0, sum2 = 0.0;
                        const Real bound = b.m.gltf ? rough_weight_bound(b.m, dot(ns, wo)) : b.m.rho.x;
                        for (long k = 0; k < draws; ++k) {
                            const LawSample s = shaded_sample(
                                b.m, shading, GEOMETRIC, wo, keyed_uniform(stream, k, 0, 7),
                                {keyed_uniform(stream, k, 0, 4), keyed_uniform(stream, k, 0, 5)});
                            const Real w = std::max({s.weight.x, s.weight.y, s.weight.z});
                            worst_ratio = std::max(worst_ratio, bound > 0.0 ? w / bound : 0.0);
                            if (!(s.direction.z > 0.0) || !(dot(ns, s.direction) > 0.0)) {
                                below_zero = below_zero && w == 0.0;
                            }
                            sum += s.weight.x;
                            sum2 += s.weight.x * s.weight.x;
                        }
                        if (b.resolved) {
                            const Real mean = sum / draws;
                            const Real se = std::sqrt(std::max<Real>(0.0, sum2 / draws - mean * mean) / draws);
                            const Real quad = albedo(b.m, shading, wo, 600, 600).x;
                            if (std::abs(mean - quad) > 4.0 * se + 2e-3) {
                                mean_ok = false;
                                std::printf("  %s tilt %.0f viewer %.0f: draws %.5f (se %.5f), quadrature %.5f\n",
                                            b.name, t, v, mean, se, quad);
                            }
                        }
                    }
                }
            }
        }
        std::printf("the largest weight over the base draw's bound: %.4f\n", worst_ratio);
        expect(mean_ok, "the mean of the draws' weights is the albedo of the response (within 4 se + 2e-3)");
        expect(worst_ratio <= 1.0 + 1e-12, "no weight exceeds the base draw's bound (rho; rough_weight_bound)");
        expect(below_zero, "a draw below the shading or the geometric surface has weight 0");
    }
    {
        bool same = true;
        const Frame frame = frame_about_normal(GEOMETRIC);
        for (const Base& b : bases) {
            for (int a = 0; a < 12; ++a) {
                for (int c = 0; c < 12; ++c) {
                    const Vec3 wo = direction(0.1 + 1.3 * a / 12.0, 0.3 * a),
                               wi = direction(0.1 + 1.3 * c / 12.0, 1.1 * c);
                    LawResponse base;
                    if (b.m.gltf) {
                        base = rough_response(b.m, frame, wo, wi);
                    } else {
                        base.f = (1.0 / PI) * b.m.rho;
                        base.pdf = wi.z / PI;
                    }
                    const LawResponse shaded = shaded_response(b.m, frame, GEOMETRIC, wo, wi);
                    same = same && shaded.f.x == base.f.x && shaded.f.y == base.f.y &&
                           shaded.f.z == base.f.z && shaded.pdf == base.pdf;
                    if (b.m.gltf) {
                        const Real u0 = (a + 0.5) / 12.0, u1 = (c + 0.5) / 12.0;
                        const LawSample x = rough_sample(b.m, frame, wo, u0 * u1, {u0, u1});
                        const LawSample y = shaded_sample(b.m, frame, GEOMETRIC, wo, u0 * u1, {u0, u1});
                        same = same && x.weight.x == y.weight.x && x.weight.y == y.weight.y &&
                               x.weight.z == y.weight.z && x.pdf == y.pdf &&
                               x.direction.x == y.direction.x && x.direction.z == y.direction.z;
                    }
                }
            }
        }
        expect(same, "the shading normal is the geometric one: the base law's f, density and draw, bit for bit");
    }
    {
        const Vec3 ns = tilted(30.0);
        const Frame shading = frame_about_normal(ns);
        const Material m = lambert(0.8);
        const Vec3 wo = direction(0.3, 1.5 * PI);
        // Above the shading surface, below the geometric one: the direction opened by the tilt
        // and closed by the geometry (toward the tilt, 5 degrees under the plane).
        const Vec3 under = normalize(Vec3{0.0, -std::cos(5.0 * PI / 180.0), -std::sin(5.0 * PI / 180.0)});
        // Above the geometric one, below the shading one (away from the tilt, 3 degrees above).
        const Vec3 over = normalize(Vec3{0.0, std::cos(3.0 * PI / 180.0), std::sin(3.0 * PI / 180.0)});
        expect(dot(ns, under) > 0.0 && under.z < 0.0 && dot(ns, over) < 0.0 && over.z > 0.0,
               "the two directions of the test lie on opposite sides of the two surfaces");
        expect(shaded_response(m, shading, GEOMETRIC, wo, under).f.x == 0.0 &&
                   shaded_response(m, shading, GEOMETRIC, wo, over).f.x == 0.0,
               "f is 0 for a direction above the one surface and below the other");
        const Vec3 behind = normalize(Vec3{0.0, 0.99, 0.12});  // above the plane, below the shading horizon
        expect(dot(ns, behind) < 0.0 && behind.z > 0.0 &&
                   albedo(m, shading, behind, 200, 200).x == 0.0 &&
                   shaded_sample(m, shading, GEOMETRIC, behind, 0.5, {0.3, 0.6}).weight.x == 0.0,
               "a viewer below the shading horizon: f, the draw and the albedo are 0");
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
