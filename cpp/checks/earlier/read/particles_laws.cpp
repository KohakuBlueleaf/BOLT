// Check: the light particles follow the same law as the path tracer's estimator, law by law
// (docs/implementation.md 8, 13), by face and without a picture. The flux that crosses a face
// of a region is an integral both can take: the particles count it where they cross (their
// batches give the standard error); the estimator takes the adjoint, flux = integral over the
// face of the radiance that arrives at it times the cosine, by points uniform on the face and
// directions cosine-weighted about the normal, each ray the path tracer's own estimate
// (estimate_path, its next-event estimation and its walk, with the law of every surface and
// medium it meets): A pi mean(L). Per face and per side (light into the region through it, out
// of it), channels summed, the two within 4.5 standard errors of their difference. A face that a
// surface lies in (a face on a floor) is left out: the radiance at its plane is the surface's
// own.
// The laws, each on one small scene: Lambert, mirror, the metallic-roughness law at two
// roughnesses (a plastic of roughness 0.15, a gold metal of 0.6), a texture (tex_base's ball),
// smooth glass, frosted glass (0.3), the medium at g = 0 and at g = 0.7.
// Arguments: [BATCHES PER_BATCH RAYS] (10 600 4000: a face's flux to about 4 percent of the
// particles' error, so a law's flux wrong by 15 percent is beyond 4.5 standard errors).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    Real total(Colour c) {
        return c.x + c.y + c.z;
    }

    // True if a triangle of the scene lies in the plane of face f of the region.
    bool surface_in_face(const Scene& s, const Region& r, int f) {
        const RegionFace face = r.face(f);
        Real scale = length(face.eu) + length(face.ev);
        for (const Triangle& t : s.triangles) {
            bool in = true;
            for (const Vec3& v : t.p) {
                in = in && std::abs(dot(v - face.origin, face.normal)) <= 1e-9 * scale;
            }
            if (in) {
                return true;
            }
        }
        return false;
    }

    struct Estimate {
        Real mean = 0.0, error = 0.0;
    };

    bool law(const std::string& name, const Scene& s, const std::string& region, int batches,
             long per_batch, long rays) {
        std::size_t ri = s.regions.size();
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            if (s.regions[r].name == region) {
                ri = r;
            }
        }
        if (ri == s.regions.size()) {
            std::printf("%-22s no region %s\n", name.c_str(), region.c_str());
            return false;
        }
        const auto started = std::chrono::steady_clock::now();
        const Region& reg = s.regions[ri];
        const int faces = reg.face_count();
        const int threads = omp_get_max_threads();
        // Particles: per batch, per face, in and out.
        std::vector<std::vector<Real>> batch(static_cast<std::size_t>(batches),
                                             std::vector<Real>(static_cast<std::size_t>(2 * faces), 0.0));
        for (int b = 0; b < batches; ++b) {
            std::vector<std::vector<Real>> local(static_cast<std::size_t>(threads),
                                                 std::vector<Real>(static_cast<std::size_t>(2 * faces), 0.0));
            trace_particles(s, per_batch, static_cast<long>(b) * per_batch,
                            [&](int t, const Crossing& c) {
                                if (c.region == static_cast<int>(ri)) {
                                    local[static_cast<std::size_t>(t)]
                                         [static_cast<std::size_t>(2 * c.face + (c.into ? 0 : 1))] +=
                                        total(c.flux);
                                }
                            });
            for (const auto& v : local) {
                for (std::size_t q = 0; q < v.size(); ++q) {
                    batch[static_cast<std::size_t>(b)][q] += v[q];
                }
            }
        }
        const ControlTracer control(s);
        bool ok = true;
        std::printf("%s (region %s):\n", name.c_str(), region.c_str());
        for (int f = 0; f < faces; ++f) {
            if (surface_in_face(s, reg, f)) {
                std::printf("  face %d: a surface lies in it, left out\n", f);
                continue;
            }
            const RegionFace face = reg.face(f);
            const Real area = length(cross(face.eu, face.ev));
            for (int side = 0; side < 2; ++side) {  // 0 into the region, 1 out of it
                // The radiance that arrives at the face: for light going into the region the
                // rays look outward (along the normal), for light going out they look inward.
                const Vec3 m = side == 0 ? face.normal : -1.0 * face.normal;
                const Vec3 a = std::abs(m.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
                const Vec3 t1 = normalize(cross(a, m));
                const Frame frame{t1, cross(m, t1), m};
                Real sum = 0.0, sq = 0.0;
#pragma omp parallel for reduction(+ : sum, sq) schedule(static)
                for (long k = 0; k < rays; ++k) {
                    const std::uint64_t stream = 9000 + static_cast<std::uint64_t>(2 * f + side);
                    auto u = [&](int purpose) {
                        return keyed_uniform(stream, static_cast<std::uint64_t>(k), 0,
                                             static_cast<std::uint64_t>(purpose));
                    };
                    Camera cam;
                    cam.eye = face.point({u(1), u(2)});
                    cam.forward = square_direction(frame, {u(3), u(4)});
                    cam.right = t1;
                    cam.up = cross(cam.forward, t1);
                    cam.width = cam.height = 1;
                    cam.tan_half_x = cam.tan_half_y = 1.0;
                    PathStats stats;
                    // The sample number is the ray's own: no two rays share keys.
                    const Colour L = estimate_path(
                        control, cam, 0, 0,
                        static_cast<int>(k + (2 * f + side) * rays), stats);
                    const Real v = total(L);
                    sum += v;
                    sq += v * v;
                }
                const Real n = static_cast<Real>(rays);
                const Real mean = sum / n;
                const Real e_se = area * PI * std::sqrt(std::max<Real>(0.0, sq / n - mean * mean) / n);
                const Real e_flux = area * PI * mean;
                Real pm = 0.0, pq = 0.0;
                for (int b = 0; b < batches; ++b) {
                    const Real v = batch[static_cast<std::size_t>(b)][static_cast<std::size_t>(2 * f + side)];
                    pm += v;
                    pq += v * v;
                }
                pm /= batches;
                const Real p_se = std::sqrt(std::max<Real>(0.0, pq / batches - pm * pm) / (batches - 1));
                const Real se = std::hypot(e_se, p_se);
                const Real z = se > 0.0 ? (pm - e_flux) / se : 0.0;
                const bool good = (pm == 0.0 && e_flux == 0.0) || std::abs(z) < 4.5;
                std::printf("  face %d %-4s: particles %9.4f +- %.4f, estimator %9.4f +- %.4f  "
                            "(%+.2f standard errors)  %s\n",
                            f, side == 0 ? "into" : "out", pm, p_se, e_flux, e_se, z,
                            good ? "ok" : "FAIL");
                ok = good && ok;
            }
        }
        std::printf("  (%.1f s)\n",
                    std::chrono::duration<Real>(std::chrono::steady_clock::now() - started).count());
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int batches = argc > 3 ? std::atoi(argv[1]) : 10;
    const long per_batch = argc > 3 ? std::atol(argv[2]) : 600;
    const long rays = argc > 3 ? std::atol(argv[3]) : 4000;
    bool ok = true;
    // `share` of the counts: a law whose particles walk long (the smooth glass ball traps a
    // particle in its flat faces for thousands of crossings) takes a part of them.
    auto ball = [&](const std::string& name, Material m, Real share = 1.0, int lat = 16,
                    int lon = 32) {
        const Scene s = scene_law_ball(16, 9, m, lat, lon);
        return law(name, s, "ball", batches, static_cast<long>(share * per_batch),
                   static_cast<long>(share * rays));
    };
    Material lambert;
    lambert.rho = {0.8, 0.4, 0.2};
    ok = ball("Lambert", lambert) && ok;
    Material mirror;
    mirror.rho = {0.85, 0.85, 0.85};
    mirror.mirror = true;
    ok = ball("mirror", mirror) && ok;
    Material plastic;
    plastic.rho = {0.8, 0.12, 0.08};
    plastic.gltf = true;
    plastic.metallic = 0.0;
    plastic.roughness = 0.15;
    ok = ball("plastic, roughness 0.15", plastic) && ok;
    Material gold;
    gold.rho = {0.9, 0.65, 0.3};
    gold.gltf = true;
    gold.metallic = 1.0;
    gold.roughness = 0.6;
    ok = ball("gold, roughness 0.6", gold) && ok;
    Material glass;
    glass.rho = {0.95, 0.98, 0.95};
    glass.gltf = true;
    glass.transmission = 1.0;
    glass.roughness = 0.0;
    glass.ior = 1.5;
    ok = ball("smooth glass", glass, 0.25) && ok;
    Material frosted = glass;
    frosted.roughness = 0.3;
    ok = ball("frosted glass, roughness 0.3", frosted, 0.5) && ok;
    ok = law("texture (tex_base's ball)", scene_by_name("tex_base", 16, 9), "noise_ball", batches,
             per_batch, rays) && ok;
    for (Real g : {0.0, 0.7}) {
        Scene fog = scene_fog(16, 9);
        fog.media[0].g = g;
        ok = law("medium, g = " + std::to_string(g).substr(0, 3), fog, "fog", batches, per_batch,
                 rays) && ok;
    }
    return ok ? 0 : 1;
}
