// Check: the control with shading normals (docs/implementation.md 13.4), in the furnace room
// (every surface emits 1, none reflects) with a ball of n_lat x n_lon facets on its floor.
// (1) A smooth-shaded Lambert ball of albedo rho shows at a pixel whose viewer is above the
//     shading horizon rho (1 + cos tau) / 2, tau the angle between the interpolated normal
//     at the hit and the facet's: the share (1 - cos tau) / 2 of the cosine lobe that falls
//     below the geometric surface is dropped. Per pixel to its own standard error on the
//     whole (rms z below 1.25, no channel beyond 5), its mean over the pixels rising toward
//     rho as the facets shrink (8 x 16, 16 x 32, 32 x 64), no pixel above rho.
// (2) A smooth-shaded mirror ball of weight k shows k at EVERY pixel, silhouette included
//     (the raised normal keeps the reflection above the surface), to rounding.
// (3) A smooth-shaded clear glass ball shows F + (1 - F) c at the pixels met at a cosine of
//     0.5 or more, F the Fresnel term at the interpolated normal, where the flat-faced ball of
//     check glass_control is trapped by its facets: rms z below 1.25, no channel beyond 5.
// (4) On shading_normals (a smooth-shaded Lambert ball, cylinder and rough ball) the three
//     forms of the direct light agree (three_forms.hpp): the dropped direction is the same
//     in the sampling and in next-event estimation.
// Arguments: [WIDTH HEIGHT SAMPLES] (32 18 128).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/scene/scenes.hpp"
#include "three_forms.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    constexpr Real FAR = 5.0;

    // The interpolated unit normal of triangle t at the point of the ray o + s d it meets,
    // by Moeller-Trumbore's barycentric weights (a route of its own).
    Vec3 interpolated(const Triangle& t, Vec3 o, Vec3 d) {
        const Vec3 e1 = t.p[1] - t.p[0], e2 = t.p[2] - t.p[0];
        const Vec3 pv = cross(d, e2);
        const Real det = dot(e1, pv);
        const Vec3 tv = o - t.p[0];
        const Real a = dot(tv, pv) / det;
        const Real b = dot(d, cross(tv, e1)) / det;
        return normalize((1.0 - a - b) * t.normal[0] + a * t.normal[1] + b * t.normal[2]);
    }

    struct Pixel {
        int p;
        Real expect;
    };

    struct Result {
        Real mean = 0.0, expected = 0.0, rms_z = 0.0, worst_z = 0.0, above = -1e9, worst_abs = 0.0;
        long count = 0;
    };

    // The picture of the scene and the judgement of the pixels listed.
    Result judge(const Rendering& r, const std::vector<Pixel>& px, Real ceiling) {
        Result out;
        Real zsq = 0.0;
        long channels = 0;
        for (const Pixel& q : px) {
            for (int ch = 0; ch < 3; ++ch) {
                const std::size_t k = static_cast<std::size_t>(3 * q.p + ch);
                const Real se = std::max(r.error[k], Real(1e-300));
                const Real z = (r.mean[k] - q.expect) / se;
                zsq += z * z;
                out.worst_z = std::max(out.worst_z, std::abs(z));
                out.above = std::max(out.above, (r.mean[k] - ceiling) / se);
                out.worst_abs = std::max(out.worst_abs, std::abs(r.mean[k] - q.expect));
                out.mean += r.mean[k] / 3.0;
                ++channels;
            }
        }
        for (const Pixel& q : px) {
            out.expected += q.expect;
        }
        out.count = static_cast<long>(px.size());
        out.mean /= static_cast<Real>(px.size());
        out.expected /= static_cast<Real>(px.size());
        out.rms_z = std::sqrt(zsq / static_cast<Real>(channels));
        return out;
    }

    bool lambert(int w, int h, int spp) {
        bool ok = true;
        Real previous = 0.0;
        for (int n : {8, 16, 32}) {
            const Scene s = scene_shaded_furnace(w, h, FurnaceBall::LAMBERT, n, 2 * n, true);
            const ControlTracer control(s);
            const Rendering r = render(control, s.camera, spp);
            std::vector<Pixel> px;
            for (int p = 0; p < w * h; ++p) {
                const Vec3 d = camera_direction(s.camera, p % w, p / w);
                Real t;
                bool back = false;
                const int i = control.nearest(s.camera.eye, d, -1, t, back);
                if (i < 0 || !control.shaded(i)) {
                    continue;
                }
                const Triangle& tri = s.triangles[static_cast<std::size_t>(i)];
                const Vec3 ng = control.frames()[static_cast<std::size_t>(i)].m;
                const Vec3 ns = interpolated(tri, s.camera.eye, d);
                // The viewer above the shading horizon (else the normal is bent).
                if (!(dot(-1.0 * d, ns) > 0.0)) {
                    continue;
                }
                const Real rho = s.materials[static_cast<std::size_t>(tri.material)].rho.x;
                px.push_back({p, rho * (1.0 + dot(ng, ns)) / 2.0});
            }
            const Result res = judge(r, px, 0.6);
            const bool good =
                res.count > 0 && res.rms_z < 1.25 && res.worst_z < FAR && res.above < FAR && res.mean > previous;
            std::printf("Lambert ball %d x %d facets: %ld pixels, mean %.4f against rho (1 + cos tau) "
                        "/ 2 of %.4f (rho 0.6), rms z %.2f, worst z %.2f, largest (pixel - rho) / se "
                        "%.2f  %s\n",
                        n, 2 * n, res.count, res.mean, res.expected, res.rms_z, res.worst_z, res.above,
                        good ? "ok" : "FAIL");
            ok = good && ok;
            previous = res.mean;
        }
        return ok;
    }

    bool mirror(int w, int h, int spp) {
        const Scene s = scene_shaded_furnace(w, h, FurnaceBall::MIRROR, 16, 32, true);
        const ControlTracer control(s);
        const Rendering r = render(control, s.camera, spp);
        long ball = 0;
        Real worst = 0.0;
        for (int p = 0; p < w * h; ++p) {
            const Vec3 d = camera_direction(s.camera, p % w, p / w);
            Real t;
            bool back = false;
            const int i = control.nearest(s.camera.eye, d, -1, t, back);
            if (i < 0 || !control.shaded(i)) {
                continue;
            }
            ++ball;
            for (int ch = 0; ch < 3; ++ch) {
                worst = std::max(worst, std::abs(r.mean[static_cast<std::size_t>(3 * p + ch)] - 0.8));
            }
        }
        const bool ok = ball > 0 && worst <= numerics().check_exact_walk;
        std::printf("mirror ball 16 x 32 facets: %ld pixels, largest |pixel - k| %.2e (k = "
                    "0.8)  %s\n",
                    ball, worst, ok ? "ok" : "FAIL");
        return ok;
    }

    bool glass(int w, int h, int spp) {
        const Scene s = scene_shaded_furnace(w, h, FurnaceBall::GLASS, 32, 64, true);
        const ControlTracer control(s);
        const Rendering r = render(control, s.camera, spp);
        std::vector<Pixel> px;
        for (int p = 0; p < w * h; ++p) {
            const Vec3 d = camera_direction(s.camera, p % w, p / w);
            Real t;
            bool back = false;
            const int i = control.nearest(s.camera.eye, d, -1, t, back);
            if (i < 0 || !control.shaded(i)) {
                continue;
            }
            const Triangle& tri = s.triangles[static_cast<std::size_t>(i)];
            const Vec3 ng = control.frames()[static_cast<std::size_t>(i)].m;
            if (-dot(d, ng) < 0.5) {
                continue;
            }
            const Vec3 ns = interpolated(tri, s.camera.eye, d);
            const Material& m = s.materials[static_cast<std::size_t>(tri.material)];
            const Real F = fresnel_dielectric(-dot(d, ns), 1.0, m.ior);
            px.push_back({p, F + (1.0 - F) * m.rho.x});
        }
        const Result res = judge(r, px, 1.0);
        const bool ok = res.count > 0 && res.rms_z < 1.25 && res.worst_z < FAR;
        std::printf("glass ball 32 x 64 facets, smooth-shaded: %ld pixels met at cos >= 0.5, "
                    "mean %.4f, rms z %.2f, worst z %.2f, largest relative deviation %.2e  %s\n",
                    res.count, res.mean, res.rms_z, res.worst_z, res.worst_abs, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 32;
    const int h = argc > 3 ? std::atoi(argv[2]) : 18;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 128;
    bool ok = lambert(w, h, spp);
    ok = mirror(w, h, 16) && ok;
    ok = glass(w, h, spp) && ok;
    ok = forms::three_forms("shading_normals", 16, 9, 16, 4.0) && ok;
    static_cast<void>(ok);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
