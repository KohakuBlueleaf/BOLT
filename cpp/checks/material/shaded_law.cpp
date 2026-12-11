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
// (5) Dielectrics (13.4): the photon walk of a base's events at the mapped facet. (a) With a
//     Lambert event the walk equals the closed-form law's albedo (the walk is the law). (b) Path
//     reversal: a walk that reflects or refracts at the mapped facet, run backwards from where it
//     left, gives the reversed direction and the same weight, to rounding (the flux form of the
//     reciprocity of a law across two media; the radiance form multiplies by the squared indices).
//     (c) The energy: for a glass of index 1.5, from the air and from the glass, tilts 10, 25, 45,
//     the flux that leaves into the air and into the glass by the unshaded event, by an
//     independent tracer of the sawtooth with the wall the SAME interface (any number of events:
//     the truth), with the wall a mirror (any number), with the wall a mirror and at most one
//     event at the mapped facet, and by the walk (the law): the last two must agree; the L1
//     distance of the exit-direction distributions of the law and of the mirror-wall tracer from
//     the interface-wall one, and the mass the law drops.
// Arguments: none.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/dielectric.hpp"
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


    // ---- The dielectric sawtooth, an independent tracer in the plane of incidence. ----
    struct Fresnel2 {
        // Unpolarised reflectance and the refracted direction of a unit D at the unit normal Nn
        // facing it (from index n1 into n2).
        static Real reflectance(Real cos_i, Real n1, Real n2) {
            const Real st2 = (n1 / n2) * (n1 / n2) * (1.0 - cos_i * cos_i);
            if (st2 >= 1.0) {
                return 1.0;
            }
            const Real ct = std::sqrt(1.0 - st2);
            const Real rs = (n1 * cos_i - n2 * ct) / (n1 * cos_i + n2 * ct);
            const Real rp = (n2 * cos_i - n1 * ct) / (n2 * cos_i + n1 * ct);
            return 0.5 * (rs * rs + rp * rp);
        }
    };

    struct Exit {
        bool air = false, glass = false, lost = true;
        Real angle = 0.0;  // atan2(dx, |dz|), the leaving direction's angle from the normal
    };

    // The sawtooth's period 1, the mapped facet from (k, 0) to (k + 1, -H), the wall x = k + 1.
    // `interface_wall`: the wall refracts as well as reflects; else a mirror on both sides.
    // `max_m`: the events at the mapped facet allowed (more are lost).
    Exit trace(Real H, bool interface_wall, int max_m, Real dx, Real dz, bool glass, Real x0,
               std::uint64_t stream, long id, Real index = 1.5) {
        Exit out;
        Real px = x0, pz = glass ? -H : 0.0;
        const Real nm = 1.0 / std::sqrt(1.0 + H * H);
        int m_events = 0;
        long skip = -1000000;
        auto cross2 = [](Real ax, Real ay, Real bx, Real by) { return ax * by - ay * bx; };
        for (int step = 0; step < 200; ++step) {
            Real best = 1e300;
            long hit = 0;
            bool found = false;
            Real nx = 0.0, nz = 0.0;
            const long k0 = static_cast<long>(std::floor(px));
            for (long k = k0 - 12; k <= k0 + 12; ++k) {
                for (int w = 0; w < 2; ++w) {
                    const long key = 2 * k + w;
                    if (key == skip) {
                        continue;
                    }
                    const Real ax = w == 0 ? Real(k) : Real(k + 1), az = w == 0 ? 0.0 : -H;
                    const Real ex = w == 0 ? 1.0 : 0.0, ez = w == 0 ? -H : H;
                    const Real den = cross2(dx, dz, ex, ez);
                    if (std::abs(den) < 1e-14) {
                        continue;
                    }
                    const Real s = cross2(ax - px, az - pz, ex, ez) / den;
                    const Real r = cross2(ax - px, az - pz, dx, dz) / den;
                    if (s > 1e-12 && r >= 0.0 && r <= 1.0 && s < best) {
                        best = s;
                        hit = key;
                        found = true;
                        nx = w == 0 ? H * nm : -1.0;
                        nz = w == 0 ? nm : 0.0;
                    }
                }
            }
            if (!found) {
                const bool up = dz > 0.0;
                out.lost = glass ? up : !up;
                out.air = !glass && up;
                out.glass = glass && !up;
                out.angle = std::atan2(dx, std::abs(dz));
                return out;
            }
            px += best * dx;
            pz += best * dz;
            skip = hit;
            const bool is_m = (hit % 2 + 2) % 2 == 0;
            if (is_m && ++m_events > max_m) {
                return out;
            }
            const bool from_air = dx * nx + dz * nz < 0.0;
            if (!is_m && !interface_wall) {
                const Real dn = dx * nx + dz * nz;
                dx -= 2.0 * dn * nx;
                dz -= 2.0 * dn * nz;
                continue;
            }
            const Real n1 = from_air ? 1.0 : index, n2 = from_air ? index : 1.0;
            const Real fx = from_air ? nx : -nx, fz = from_air ? nz : -nz;  // facing the ray
            const Real cos_i = -(dx * fx + dz * fz);
            const Real F = Fresnel2::reflectance(cos_i, n1, n2);
            const Real pick = keyed_uniform(stream, id, step, 12);
            if (pick < F) {
                dx += 2.0 * cos_i * fx;
                dz += 2.0 * cos_i * fz;
            } else {
                const Real eta = n1 / n2;
                const Real ct = std::sqrt(1.0 - eta * eta * (1.0 - cos_i * cos_i));
                const Real ox = eta * dx + (eta * cos_i - ct) * fx, oz = eta * dz + (eta * cos_i - ct) * fz;
                dx = ox;
                dz = oz;
                glass = !glass;
            }
        }
        return out;
    }

    struct Split {
        Real air = 0.0, glass = 0.0, lost = 0.0;
        std::vector<Real> air_hist = std::vector<Real>(360, 0.0), glass_hist = std::vector<Real>(360, 0.0);
    };

    void add_exit(Split& s, const Exit& e, Real weight) {
        if (!(e.air || e.glass)) {
            s.lost += weight;
            return;
        }
        const int bin = std::clamp(static_cast<int>((e.angle + 0.5 * PI) / PI * 360.0), 0, 359);
        if (e.air) {
            s.air += weight;
            s.air_hist[static_cast<std::size_t>(bin)] += weight;
        } else {
            s.glass += weight;
            s.glass_hist[static_cast<std::size_t>(bin)] += weight;
        }
    }

    Real l1(const Split& a, const Split& b) {
        Real sum = 0.0;
        for (std::size_t i = 0; i < 360; ++i) {
            sum += std::abs(a.air_hist[i] - b.air_hist[i]) + std::abs(a.glass_hist[i] - b.glass_hist[i]);
        }
        return sum;
    }

    // The tracer's split for N stratified start points.
    Split traced(Real H, bool interface_wall, int max_m, Real dx, Real dz, bool glass, long n,
                 std::uint64_t stream) {
        Split s;
        for (long k = 0; k < n; ++k) {
            add_exit(s, trace(H, interface_wall, max_m, dx, dz, glass, (k + 0.5) / n, stream, k), 1.0 / n);
        }
        return s;
    }

    // The mapped facet alone (a smooth surface of normal n_s, no sawtooth): the branches' flux and
    // the directions about n_s. `unshaded`: about the geometric normal instead.
    Split smooth(const SurfaceFacets& f, bool unshaded, Real dx, Real dz, bool glass, Real index = 1.5) {
        Split s;
        const Vec3 travel = dx * f.t + dz * f.n_g;
        const Vec3 N = unshaded ? f.n_g : f.n_s;
        const Vec3 nf = glass ? -1.0 * N : N;
        if (!(dot(travel, nf) < 0.0)) {
            return s;  // arrives from behind the surface: nothing
        }
        const DielectricInterface di =
            dielectric_interface(travel, nf, glass ? index : 1.0, glass ? 1.0 : index);
        for (int line = 0; line < 2; ++line) {
            Vec3 d = line == 0 ? di.reflected : (di.total ? di.reflected : di.refracted);
            Real w = line == 0 ? di.fresnel : (di.total ? 0.0 : 1.0 - di.fresnel);
            if (!(w > 0.0)) {
                continue;
            }
            Exit e;
            e.lost = false;
            const bool crosses = line == 1;
            const bool to_glass = crosses ? !glass : glass;
            e.air = !to_glass;
            e.glass = to_glass;
            e.angle = std::atan2(dot(d, f.t), std::abs(dot(d, f.n_g)));
            add_exit(s, e, w);
        }
        return s;
    }

    // The law's split: the walk with the glass's two events (line 0 the reflection, line 1 the
    // refraction), flux form.
    Split walked(const SurfaceFacets& f, Real dx, Real dz, bool glass, long n, Real index = 1.5) {
        Split s;
        for (int line = 0; line < 2; ++line) {
            const FacetLaw law = [&](Vec3 travel, Vec3 normal, bool from_glass) {
                const Vec3 nf = from_glass ? -1.0 * normal : normal;
                const DielectricInterface di = dielectric_interface(
                    travel, nf, from_glass ? index : 1.0, from_glass ? 1.0 : index);
                FacetEvent e{travel, Colour{}};
                if (line == 0) {
                    e.direction = di.reflected;
                    e.weight = Colour{di.fresnel, di.fresnel, di.fresnel};
                } else {
                    e.direction = di.total ? di.reflected : di.refracted;
                    if (!di.total) {
                        const Real w = 1.0 - di.fresnel;
                        e.weight = Colour{w, w, w};
                    }
                }
                return e;
            };
            for (long k = 0; k < n; ++k) {
                const Vec3 travel = dx * f.t + dz * f.n_g;
                const FacetWalk w = facet_walk(f, travel, glass, (k + 0.5) / n, law);
                Exit e;
                e.lost = false;
                e.air = w.weight.x > 0.0 && !w.glass;
                e.glass = w.weight.x > 0.0 && w.glass;
                e.angle = std::atan2(dot(w.direction, f.t), std::abs(dot(w.direction, f.n_g)));
                add_exit(s, e, w.weight.x / n);
            }
        }
        return s;
    }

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

    // (5) Dielectrics.
    {
        // (a) The walk with a Lambert event is the closed-form law.
        {
            bool ok = true;
            for (const Real t : {25.0, 45.0}) {
                const Vec3 ns = tilted(t);
                const SurfaceFacets f = surface_facets(GEOMETRIC, ns);
                const Frame shading = frame_about_normal(ns);
                const Material white = lambert(0.999);
                for (const auto& view : {std::pair<Real, Real>{0.0, 0.0}, {40.0, 1.5 * PI}, {40.0, 0.5 * PI},
                                         {70.0, 0.5 * PI}, {70.0, 1.5 * PI}}) {
                    const Vec3 wo = direction(view.first * PI / 180.0, view.second);
                    Real sum = 0.0, sum2 = 0.0;
                    const long n = 40000;
                    for (long k = 0; k < n; ++k) {
                        const FacetLaw law = [&](Vec3, Vec3 normal, bool from_glass) {
                            FacetEvent e{normal, Colour{}};
                            if (!from_glass) {
                                const Frame fr = frame_about_normal(normal);
                                e.direction = square_direction(fr, {keyed_uniform(7, k, 0, 4), keyed_uniform(7, k, 0, 5)});
                                e.weight = white.rho;
                            }
                            return e;
                        };
                        const FacetWalk w = facet_walk(f, -1.0 * wo, false, (k + 0.5) / n, law);
                        sum += w.weight.x;
                        sum2 += w.weight.x * w.weight.x;
                    }
                    const Real mean = sum / n, se = std::sqrt(std::max<Real>(0.0, sum2 / n - mean * mean) / n);
                    const Real closed = albedo(white, shading, wo, 180, 180).x;
                    ok = ok && std::abs(mean - closed) <= 4.0 * se + 3e-3;
                }
            }
            expect(ok, "the photon walk with a Lambert event equals the closed-form law's albedo (4 se + 3e-3)");
        }
        // (b) Path reversal.
        {
            long tested = 0, dropped = 0;
            Real worst_weight = 0.0, worst_direction = 0.0;
            for (const Real t : {10.0, 25.0, 45.0}) {
                const SurfaceFacets f = surface_facets(GEOMETRIC, tilted(t));
                for (int a = 0; a < 40; ++a) {
                    for (int branch = 0; branch < 2; ++branch) {
                        for (const bool glass : {false, true}) {
                            const Real theta = (glass ? 0.7 : 1.5) * (a + 0.5) / 40.0;
                            const Real side = (a % 2 == 0) ? 1.0 : -1.0;
                            const Real dx = side * std::sin(theta);
                            const Real dz = glass ? std::cos(theta) : -std::cos(theta);
                            const Vec3 travel = dx * f.t + dz * f.n_g;
                            for (int k = 0; k < 40; ++k) {
                                const Real x0 = (k + 0.37) / 40.0;
                                // The branch the forward walk takes, recorded to be forced on the
                                // reversal: 0 reflection, 1 refraction (a total reflection counts as 0).
                                int took = -1;
                                const FacetLaw forward = [&](Vec3 d, Vec3 normal, bool from_glass) {
                                    const Vec3 nf = from_glass ? -1.0 * normal : normal;
                                    const DielectricInterface di = dielectric_interface(
                                        d, nf, from_glass ? 1.5 : 1.0, from_glass ? 1.0 : 1.5);
                                    FacetEvent e{d, Colour{}};
                                    if (branch == 0 || di.total) {
                                        took = 0;
                                        e.direction = di.reflected;
                                        e.weight = Colour{di.fresnel, di.fresnel, di.fresnel};
                                    } else {
                                        took = 1;
                                        e.direction = di.refracted;
                                        const Real w = 1.0 - di.fresnel;
                                        e.weight = Colour{w, w, w};
                                    }
                                    return e;
                                };
                                const FacetWalk fw = facet_walk(f, travel, glass, x0, forward);
                                if (!(fw.weight.x > 0.0)) {
                                    ++dropped;
                                    continue;
                                }
                                // The reversal: from the point the ray left, along its reverse. The
                                // ray left from (x, z) along D: the reversed ray arrives along -D
                                // and crosses the start plane (z = 0 into the air, z = -H into the
                                // glass: where it came from) at the x of that line.
                                const Real ex = dot(fw.direction, f.t), ez = dot(fw.direction, f.n_g);
                                const bool back_in_glass = fw.glass;
                                const Real plane = back_in_glass ? -f.height : 0.0;
                                if (std::abs(ez) < 1e-9) {
                                    continue;
                                }
                                const Real xs = fw.x + (plane - fw.z) / ez * ex;
                                const Real frac = xs - std::floor(xs);
                                const FacetLaw reverse = [&](Vec3 d, Vec3 normal, bool from_glass) {
                                    const Vec3 nf = from_glass ? -1.0 * normal : normal;
                                    const DielectricInterface di = dielectric_interface(
                                        d, nf, from_glass ? 1.5 : 1.0, from_glass ? 1.0 : 1.5);
                                    FacetEvent e{d, Colour{}};
                                    // The reverse of the forward branch: reflection stays reflection;
                                    // a refraction is a refraction.
                                    if (took == 0) {
                                        e.direction = di.reflected;
                                        e.weight = Colour{di.fresnel, di.fresnel, di.fresnel};
                                    } else {
                                        e.direction = di.total ? di.reflected : di.refracted;
                                        const Real w = di.total ? 0.0 : 1.0 - di.fresnel;
                                        e.weight = Colour{w, w, w};
                                    }
                                    return e;
                                };
                                const FacetWalk rw = facet_walk(f, -1.0 * fw.direction, back_in_glass, frac, reverse);
                                ++tested;
                                worst_weight = std::max(worst_weight, std::abs(rw.weight.x - fw.weight.x));
                                worst_direction = std::max(worst_direction, length(rw.direction + travel));
                            }
                        }
                    }
                }
            }
            std::printf("path reversal: %ld walks reversed (%ld dropped), worst weight difference %.2e, worst direction "
                        "difference %.2e\n", tested, dropped, static_cast<double>(worst_weight),
                        static_cast<double>(worst_direction));
            expect(tested > 1000 && worst_weight < 1e-9 && worst_direction < 1e-9,
                   "a walk reversed from where it left returns along the reverse with the same weight (flux form)");
        }
        // (c) The energy, by tilt and incidence.
        {
            std::printf("energy of a glass of index 1.5, by tilt (degrees) and incidence (T toward the tilt, A away): the "
                        "flux that leaves into the AIR / into the GLASS; columns: unshaded | smooth (about n_s) | "
                        "interface wall (the sawtooth's truth) | mirror wall | mirror wall, one event | the law (walk); "
                        "then L1 distances of the exit directions (0.5 degree bins) from the smooth surface of the "
                        "unshaded event, of the law, and from the truth of the mirror wall, and the mass the law drops\n");
            struct Incidence {
                const char* name;
                bool glass;
                Real angle, side;
            };
            const Incidence incidences[] = {
                {"air T0", false, 0.0, -1.0},    {"air T40", false, 40.0, -1.0},  {"air T70", false, 70.0, -1.0},
                {"air A40", false, 40.0, 1.0}, {"air A70", false, 70.0, 1.0}, {"glass 0", true, 0.0, 1.0},
                {"glass T25", true, 25.0, -1.0}, {"glass A25", true, 25.0, 1.0}, {"glass A38", true, 38.0, 1.0}};
            bool agree = true, conserved = true;
            Real worst_drop_small = 0.0, worst_law_small = 0.0, worst_unshaded_small = 0.0;
            for (const Real t : {0.5, 2.0, 10.0, 25.0, 45.0}) {
                const SurfaceFacets f = surface_facets(GEOMETRIC, tilted(t));
                std::printf("  tilt %.1f\n", t);
                for (const Incidence& inc : incidences) {
                    const Real dx = inc.side * std::sin(inc.angle * PI / 180.0);
                    const Real dz = (inc.glass ? 1.0 : -1.0) * std::cos(inc.angle * PI / 180.0);
                    const long n = 20000;
                    const Split plain = smooth(f, true, dx, dz, inc.glass);
                    const Split mapped = smooth(f, false, dx, dz, inc.glass);
                    const Split truth = traced(f.height, true, 1000, dx, dz, inc.glass, n, 100);
                    const Split mirror = traced(f.height, false, 1000, dx, dz, inc.glass, n, 200);
                    const Split one = traced(f.height, false, 1, dx, dz, inc.glass, n, 300);
                    const Split law = walked(f, dx, dz, inc.glass, n);
                    const auto pair = [](const Split& s) { return s.air; };
                    std::printf("    %-9s %.3f/%.3f | %.3f/%.3f | %.3f/%.3f | %.3f/%.3f | %.3f/%.3f | %.3f/%.3f   L1: unshaded %.3f, law %.3f, "
                                "mirror-vs-truth %.3f; drops %.4f\n",
                                inc.name, pair(plain), plain.glass, pair(mapped), mapped.glass, pair(truth), truth.glass,
                                pair(mirror), mirror.glass, pair(one), one.glass, pair(law), law.glass,
                                static_cast<double>(l1(plain, mapped)), static_cast<double>(l1(law, mapped)),
                                static_cast<double>(l1(mirror, truth)), static_cast<double>(1.0 - law.air - law.glass));
                    agree = agree && std::abs(law.air - one.air) < 6e-3 && std::abs(law.glass - one.glass) < 6e-3;
                    conserved = conserved && law.air + law.glass <= 1.0 + 1e-9;
                    if (t <= 2.0) {
                        worst_drop_small = std::max(worst_drop_small, 1.0 - law.air - law.glass);
                        worst_law_small = std::max(worst_law_small, l1(law, mapped));
                        worst_unshaded_small = std::max(worst_unshaded_small, l1(plain, mapped));
                    }
                }
            }
            std::printf("  at the tilts of a mesh (0.5 and 2 degrees): largest mass the law drops %.4f; largest L1 distance of "
                        "the exit directions from the smooth surface: law %.3f, unshaded event %.3f\n",
                        static_cast<double>(worst_drop_small), static_cast<double>(worst_law_small),
                        static_cast<double>(worst_unshaded_small));
            expect(agree, "the walk equals the independent tracer with a mirror wall and one event at the mapped facet (6e-3)");
            expect(conserved, "the flux that leaves is at most the flux that arrives");
        }
    }

    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
