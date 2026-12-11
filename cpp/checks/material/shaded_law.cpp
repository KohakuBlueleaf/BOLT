// Check: the law of a shaded surface (docs/implementation.md 13.4) as pure functions: the surface
// at a point is two facets, the mapped one (normal n_s, the base law) and a mirror wall; the law is
// the sum over the paths of one reflection by the mapped facet, a mirror reflection by the wall
// before it and after it where the geometry gives one. The geometric normal is +z, the shading
// normal tilted from it by 10 to 70 degrees toward -y.
// (1) Reciprocity f(wo, wi) = f(wi, wo) to rounding, 11520 direction pairs.
// (2) The albedo of the geometric flux (the integral of f cos_g over the geometric hemisphere) of
//     a white Lambert base by tilt and viewer, the table of 13.4, against an independent ray
//     tracer of the sawtooth: the same walk with at most one reflection by the mapped facet (it
//     must give the law's albedo) and with any number (the part the law does not sum).
// (3) The draw follows the law: the mean of the weights is the albedo of the response (Lambert,
//     plastic, metal), the weight is never above the base draw's bound, the integral of the draw's
//     density is the share of draws that are paths of the law and its moments are the draws'.
// (4) A shading normal that is the geometric one gives the base law's f, density and draw bit for
//     bit.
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

    // The shading normal tilted from +z by `degrees` toward -y.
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
                sum = sum + (std::sin(theta) * std::cos(theta)) * f;
            }
        }
        return (0.5 * PI / polar * 2.0 * PI / azimuth) * sum;
    }

    // The independent ray tracer: the sawtooth of the profile (t along the tilt, z along n_g):
    // period k has the mapped facet from (k, 0) down to (k + 1, -H) and the wall at x = k + 1 from
    // z = -H up to 0 (normal -t). A walk from the viewer: the first facet its ray meets, a Lambert
    // reflection by the mapped facet (the cosine about n_s, weight rho), a mirror reflection by the
    // wall; it escapes by going up out of the profile. `limit` bounds the reflections by the mapped
    // facet (a walk that needs more is absorbed).
    struct Sawtooth {
        Real tau, height, c, s;
        explicit Sawtooth(Real degrees)
            : tau(degrees * PI / 180.0), height(std::tan(tau)), c(std::cos(tau)), s(std::sin(tau)) {}

        // The nearest facet a ray (px, pz) + t (dx, dz) meets: 0 none, 1 the mapped facet (with its
        // x in the period, in *x), 2 the wall (with its height z, in *x).
        int hit(Real px, Real pz, Real dx, Real dz, Real* x, Real* t_hit, Real* nx, Real* nz) const {
            int kind = 0;
            Real best = 1e300;
            const int k0 = static_cast<int>(std::floor(px));
            for (int k = k0 - 24; k <= k0 + 24; ++k) {
                // The slope: (k + u, -H u), u in [0, 1].
                const Real det = dx * (-height) - dz * 1.0;
                if (std::abs(det) > 1e-15) {
                    const Real rx = k - px, rz = 0.0 - pz;
                    const Real t = (rx * (-height) - rz * 1.0) / det;
                    const Real u = (rx * dz - rz * dx) / det;
                    if (t > 1e-9 && u >= 0.0 && u <= 1.0 && t < best) {
                        best = t;
                        kind = 1;
                        *x = u;
                        *nx = px + t * dx;
                        *nz = pz + t * dz;
                    }
                }
                // The wall at x = k + 1, z in [-H, 0].
                if (std::abs(dx) > 1e-15) {
                    const Real t = (k + 1 - px) / dx;
                    const Real z = pz + t * dz;
                    if (t > 1e-9 && z >= -height && z <= 0.0 && t < best) {
                        best = t;
                        kind = 2;
                        *x = z;
                        *nx = px + t * dx;
                        *nz = z;
                    }
                }
            }
            *t_hit = best;
            return kind;
        }

        // One walk's weight (rho per reflection by the mapped facet; 0 absorbed).
        Real walk(Vec3 wo_t_n_y, std::uint64_t stream, long id, Real rho, int limit) const {
            auto u = [&](int k) { return keyed_uniform(stream, id, k, 11); };
            Real px = u(0) * 1.0, pz = 1.0;
            Real dx = -wo_t_n_y.x, dz = -wo_t_n_y.y;
            Real x, t, nx, nz;
            int events = 0;
            Real weight = 1.0;
            for (int bounce = 0; bounce < 64; ++bounce) {
                const int kind = hit(px, pz, dx, dz, &x, &t, &nx, &nz);
                if (kind == 0) {
                    return dz > 0.0 ? weight : 0.0;
                }
                if (kind == 1) {
                    if (++events > limit) {
                        return 0.0;
                    }
                    weight *= rho;
                    const Real r = std::sqrt(u(1 + 2 * bounce)), phi = 2.0 * PI * u(2 + 2 * bounce);
                    const Real a = r * std::cos(phi), b = r * std::sin(phi);
                    const Real z = std::sqrt(std::max<Real>(0.0, 1.0 - r * r));
                    (void)a;
                    // n_s = (s, c) in (t, z); in-plane perpendicular (c, -s).
                    dx = z * s + b * c;
                    dz = z * c - b * s;
                } else {
                    dx = -dx;
                }
                px = nx;
                pz = nz;
            }
            return 0.0;
        }

        Real escape(Vec3 wo_t_n_y, long n, std::uint64_t stream, Real rho, int limit, Real* error) const {
            Real sum = 0.0, sum2 = 0.0;
            for (long k = 0; k < n; ++k) {
                const Real w = walk(wo_t_n_y, stream, k, rho, limit);
                sum += w;
                sum2 += w * w;
            }
            const Real mean = sum / n;
            *error = std::sqrt(std::max<Real>(0.0, sum2 / n - mean * mean) / n);
            return mean;
        }
    };

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    layer_albedo(1.0, 1.0);  // the tables, outside any parallel region
    const Base bases[] = {{"lambert 0.8", lambert(0.8)},
                          {"plastic 0.5", gltf({0.7, 0.2, 0.1}, 0.0, 0.5)},
                          {"metal 0.6", gltf({0.9, 0.7, 0.3}, 1.0, 0.6)},
                          {"metal 0.15", gltf({0.9, 0.9, 0.9}, 1.0, 0.15)}};
    const Real tilts[] = {10.0, 25.0, 45.0, 70.0};

    // (1) Reciprocity.
    {
        Real worst = 0.0;
        long pairs = 0;
        for (const Base& b : bases) {
            for (const Real t : {0.0, 10.0, 25.0, 45.0, 70.0}) {
                const Frame shading = frame_about_normal(tilted(t));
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

    // (2) Albedo of a white Lambert base by tilt and viewer; the independent tracer.
    {
        std::printf("albedo of the geometric flux, white Lambert base (rho 0.999): the law, then the tracer's walks "
                    "of one reflection (must equal it) and of any number\n");
        struct Viewer {
            const char* name;
            Real polar, azimuth;
        };
        // The tilt is toward -y: a viewer toward the tilt is at azimuth 3 pi / 2.
        const Viewer viewers[] = {{"T0", 0.0, 0.0},         {"T40", 40.0, 1.5 * PI}, {"T70", 70.0, 1.5 * PI},
                                  {"A40", 40.0, 0.5 * PI},  {"A70", 70.0, 0.5 * PI}, {"X40", 40.0, 0.0},
                                  {"X70", 70.0, 0.0}};
        const Material white = lambert(0.999);
        bool one_ok = true, below_full = true, below_base = true;
        std::uint64_t stream = 1000;
        for (const Real t : tilts) {
            const Vec3 ns = tilted(t);
            const Frame shading = frame_about_normal(ns);
            const SurfaceFacets f = surface_facets(GEOMETRIC, ns);
            const Sawtooth saw(t);
            std::printf("  tilt %4.0f:", t);
            for (const Viewer& v : viewers) {
                const Vec3 wo = direction(v.polar * PI / 180.0, v.azimuth);
                const Real law = albedo(white, shading, wo, 180, 180).x;
                Real e1 = 0.0, e_all = 0.0;
                const Vec3 profile{dot(wo, f.t), dot(wo, GEOMETRIC), 0.0};
                const Real one = saw.escape(profile, 100000, ++stream, 0.999, 1, &e1);
                const Real all = saw.escape(profile, 100000, ++stream, 0.999, 64, &e_all);
                std::printf(" %s %.3f/%.3f/%.3f", v.name, law, one, all);
                one_ok = one_ok && std::abs(law - one) <= 4.0 * e1 + 4e-3;
                below_full = below_full && law <= all + 4.0 * e_all + 4e-3;
                below_base = below_base && law <= 0.999 * std::max<Real>(0.0, 1.0) + 2e-3;
            }
            std::printf("\n");
        }
        expect(one_ok, "the law's albedo equals the tracer's walks of one reflection by the mapped facet (4 se + 4e-3)");
        expect(below_full, "the law's albedo is at most the walks of any number of reflections (what it does not sum)");
        expect(below_base, "the law's albedo is at most the base law's");
        std::printf("the mean over the viewer's directions (the plate in a uniform radiance), law / any number of reflections:\n");
        for (const Real t : tilts) {
            const Frame shading = frame_about_normal(tilted(t));
            const SurfaceFacets f = surface_facets(GEOMETRIC, tilted(t));
            const Sawtooth saw(t);
            Real mean = 0.0, mean_all = 0.0, norm = 0.0;
            const int P = 8, Q = 16;
            for (int i = 0; i < P; ++i) {
                const Real th = 0.5 * PI * (i + 0.5) / P;
                for (int j = 0; j < Q; ++j) {
                    const Real ph = 2.0 * PI * (j + 0.5) / Q;
                    const Vec3 wo = direction(th, ph);
                    const Real w = std::sin(th) * std::cos(th);
                    norm += w;
                    mean += w * albedo(white, shading, wo, 48, 48).x;
                    Real e;
                    mean_all += w * saw.escape({dot(wo, f.t), dot(wo, GEOMETRIC), 0.0}, 2000, 5000 + i * Q + j, 0.999, 64, &e);
                }
            }
            std::printf("  tilt %4.0f: %.4f / %.4f\n", t, mean / norm, mean_all / norm);
        }
    }

    // (3) The draw.
    {
        const long draws = 1L << 15;
        Real worst_ratio = 0.0;
        bool mean_ok = true, density_ok = true, moments_ok = true;
        std::uint64_t stream = 1;
        for (const Base& b : bases) {
            for (const Real t : {25.0, 45.0, 70.0}) {
                const Vec3 ns = tilted(t);
                const Frame shading = frame_about_normal(ns);
                const SurfaceFacets f = surface_facets(GEOMETRIC, ns);
                for (const auto& view : {std::pair<Real, Real>{0.0, 0.0}, {40.0, 1.5 * PI}, {40.0, 0.5 * PI},
                                         {70.0, 0.5 * PI}, {40.0, 0.0}}) {
                    const Vec3 wo = direction(view.first * PI / 180.0, view.second);
                    // The bound: the base draw's at either direction the base is drawn from.
                    const Vec3 mirror = wo - (2.0 * dot(wo, f.t)) * f.t;
                    Real bound = 0.0;
                    for (const Vec3& from : {wo, mirror}) {
                        if (dot(ns, from) > 0.0) {
                            bound = std::max(bound, b.m.gltf ? rough_weight_bound(b.m, dot(ns, from))
                                                             : b.m.rho.x);
                        }
                    }
                    ++stream;
                    Real sum = 0.0, sum2 = 0.0, valid = 0.0, mt2 = 0.0, mn2 = 0.0;
                    for (long k = 0; k < draws; ++k) {
                        const LawSample s = shaded_sample(
                            b.m, shading, GEOMETRIC, wo, keyed_uniform(stream, k, 0, 7),
                            {keyed_uniform(stream, k, 0, 4), keyed_uniform(stream, k, 0, 5)},
                            keyed_uniform(stream, k, 0, 8));
                        const Real w = std::max({s.weight.x, s.weight.y, s.weight.z});
                        worst_ratio = std::max(worst_ratio, bound > 0.0 ? w / bound : 0.0);
                        sum += s.weight.x;
                        sum2 += s.weight.x * s.weight.x;
                        if (w > 0.0) {
                            valid += 1.0;
                            mt2 += dot(s.direction, f.t) * dot(s.direction, f.t);
                            mn2 += s.direction.z * s.direction.z;
                        }
                    }
                    const Real mean = sum / draws;
                    const Real se = std::sqrt(std::max<Real>(0.0, sum2 / draws - mean * mean) / draws);
                    if (b.m.gltf && b.m.roughness < 0.3) {
                        continue;  // a lobe the quadrature below does not resolve
                    }
                    const Real quad = albedo(b.m, shading, wo, 240, 240).x;
                    if (std::abs(mean - quad) > 4.0 * se + 3e-3) {
                        mean_ok = false;
                        std::printf("  %s tilt %.0f viewer %.0f/%.2f: draws %.5f (se %.5f), quadrature %.5f\n",
                                    b.name, t, view.first, view.second, mean, se, quad);
                    }
                    if (!b.m.gltf) {
                        // The density: its integral over the geometric hemisphere is the share of
                        // draws that are paths of the law; its moments are the valid draws'.
                        Real mass = 0.0, pt2 = 0.0, pn2 = 0.0;
                        const int P = 240;
                        for (int i = 0; i < P; ++i) {
                            const Real th = 0.5 * PI * (i + 0.5) / P;
                            for (int j = 0; j < P; ++j) {
                                const Real ph = 2.0 * PI * (j + 0.5) / P;
                                const Vec3 wi = direction(th, ph);
                                const Real p = shaded_response(b.m, shading, GEOMETRIC, wo, wi).pdf;
                                const Real dw = std::sin(th) * (0.5 * PI / P) * (2.0 * PI / P);
                                mass += p * dw;
                                pt2 += p * dw * dot(wi, f.t) * dot(wi, f.t);
                                pn2 += p * dw * wi.z * wi.z;
                            }
                        }
                        const Real share = valid / draws;
                        const Real sd = std::sqrt(std::max<Real>(1.0 / draws, share * (1.0 - share) / draws));
                        if (std::abs(mass - share) > 4.0 * sd + 3e-3) {
                            density_ok = false;
                            std::printf("  tilt %.0f viewer %.0f: density mass %.5f, valid draws %.5f\n", t, view.first, mass, share);
                        }
                        if (std::abs(pt2 - mt2 / draws) > 4.0 * sd + 3e-3 || std::abs(pn2 - mn2 / draws) > 4.0 * sd + 3e-3) {
                            moments_ok = false;
                            std::printf("  tilt %.0f viewer %.0f: moments %.5f %.5f against %.5f %.5f\n", t, view.first, pt2, pn2,
                                        mt2 / draws, mn2 / draws);
                        }
                    }
                }
            }
        }
        std::printf("the largest weight over the base draw's bound: %.4f\n", worst_ratio);
        expect(mean_ok, "the mean of the draws' weights is the albedo of the response (within 4 se + 3e-3)");
        expect(worst_ratio <= 1.0 + 1e-12, "no weight exceeds the base draw's bound (rho; rough_weight_bound)");
        expect(density_ok, "the integral of the draw's density is the share of the draws that are paths of the law");
        expect(moments_ok, "the draws' second moments of the direction are the density's (Lambert)");
    }

    // (4) Flat.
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
                        const LawSample y = shaded_sample(b.m, frame, GEOMETRIC, wo, u0 * u1, {u0, u1}, 0.37);
                        same = same && x.weight.x == y.weight.x && x.weight.y == y.weight.y &&
                               x.weight.z == y.weight.z && x.direction.x == y.direction.x &&
                               x.direction.z == y.direction.z;
                    }
                }
            }
        }
        expect(same, "the shading normal is the geometric one: the base law's f, density and draw, bit for bit");
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
