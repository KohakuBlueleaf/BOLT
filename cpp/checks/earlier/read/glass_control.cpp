// Check: the control (path tracing over the scene's triangles) with smooth dielectrics
// (docs/implementation.md 13.2).
// (1) glass_furnace and glass_slab_furnace: a room whose every surface emits 1 and reflects
//     nothing, with a clear glass ball, or a slab of attenuating glass. At every pixel the ball covers a line that
//     enters leaves, whatever its internal reflections, and the factors of the index
//     cancel: the pixel is F + (1 - F) c, F the Fresnel term at the facet the camera's line
//     meets (where that is met at a cosine of 0.5 or more: nearer the silhouette a ball of
//     flat facets traps lines). At every pixel the slab's front face covers (away from its edges, where the
//     lines stay inside it) the series of its internal reflections gives F + (1 - F)^2 c T /
//     (1 - F T), T = exp(-sigma d / cos_t) a channel, d the thickness, F the same at both
//     faces. Each within its own standard error on the whole (rms z below 1.25, no channel
//     beyond 5, the sum of the deviations within 4 standard errors); the pixels that are
//     neither show 1 to rounding.
// (2) On glass_slab the three forms of the direct light (next-event estimation alone, the
//     combined form, the walk's own form) agree (three_forms.hpp): the light through the
//     glass is found by the lines that pass it, whatever the form.
// Arguments: [WIDTH HEIGHT SAMPLES] (48 27 256).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/scene/scenes.hpp"
#include "three_forms.hpp"

using namespace bolt;

namespace {

    // A channel beyond FAR standard errors is a fault (the pixel's own error is that of
    // 1024 samples, which under-states a rare large weight).
    constexpr Real FAR = 5.0;
    // The ball's pixels judged: those whose facet is met at a cosine of at least this. A
    // ball of flat facets traps a line that enters near the silhouette (it meets the
    // facets inside at an angle past the critical one, again and again): a smooth ball
    // never does (13.4, the shading normals, removes it).
    constexpr Real BALL_COS = 0.5;

    // `slab_scene`: the scene with the slab (else the one with the ball).
    bool furnace(int w, int h, int spp, bool slab_scene) {
        const Scene s =
            slab_scene ? scene_glass_slab_furnace(w, h) : scene_glass_furnace(w, h);
        const ControlTracer control(s);
        const int n = w * h;
        // The slab: its centre, half sizes and the margin kept from its edges.
        const Region* slab = nullptr;
        for (const Region& r : s.regions) {
            if (r.name == "slab") {
                slab = &r;
            }
        }
        if (slab_scene && slab == nullptr) {
            std::printf("%s has no slab\n", s.name.c_str());
            return false;
        }
        const Real thickness = slab != nullptr ? 2.0 * slab->half.z : 0.0;
        const Real margin = 0.4;
        std::vector<Colour> exact(static_cast<std::size_t>(n), Colour{1.0, 1.0, 1.0});
        // 0 neither, 1 ball, 2 slab, 3 judged by neither (an edge of the slab, the ball near its
        // silhouette).
        std::vector<char> where(static_cast<std::size_t>(n), 0);
        int ball = 0, face = 0;
        for (int p = 0; p < n; ++p) {
            const Vec3 d = camera_direction(s.camera, p % w, p / w);
            Real t;
            bool back = false;
            const int i = control.nearest(s.camera.eye, d, -1, t, back);
            if (i < 0 || !control.glass(i)) {
                continue;
            }
            const Material& m = s.materials[static_cast<std::size_t>(
                s.triangles[static_cast<std::size_t>(i)].material)];
            const Vec3 normal = control.frames()[static_cast<std::size_t>(i)].m;
            const Real ci = -dot(d, normal);
            const Real f = fresnel_dielectric(ci, 1.0, m.ior);
            const Vec3 q = s.camera.eye + t * d;
            if (m.attenuation.x == 0.0 && m.attenuation.y == 0.0 && m.attenuation.z == 0.0) {
                if (ci < BALL_COS) {
                    where[static_cast<std::size_t>(p)] = 3;
                    continue;
                }
                where[static_cast<std::size_t>(p)] = 1;
                ball += 1;
                exact[static_cast<std::size_t>(p)] = {f + (1.0 - f) * m.rho.x,
                                                      f + (1.0 - f) * m.rho.y,
                                                      f + (1.0 - f) * m.rho.z};
                continue;
            }
            // The slab: its front face (normal +z).
            const bool inside = std::abs(q.x - slab->centre.x) <= slab->half.x - margin &&
                                std::abs(q.y - slab->centre.y) <= slab->half.y - margin;
            if (!(normal.z > 0.5) || !inside) {
                where[static_cast<std::size_t>(p)] = 3;
                continue;
            }
            const Real sin_t = std::sqrt(1.0 - ci * ci) / m.ior;
            const Real ct = std::sqrt(1.0 - sin_t * sin_t);
            auto series = [&](Real sigma, Real c) {
                const Real T = std::exp(-sigma * thickness / ct);
                return f + (1.0 - f) * (1.0 - f) * c * T / (1.0 - f * T);
            };
            where[static_cast<std::size_t>(p)] = 2;
            face += 1;
            exact[static_cast<std::size_t>(p)] = {series(m.attenuation.x, m.rho.x),
                                                  series(m.attenuation.y, m.rho.y),
                                                  series(m.attenuation.z, m.rho.z)};
        }
        std::printf("%s %dx%d: %d pixels of the ball, %d of the slab's face\n",
                    s.name.c_str(), w, h, ball, face);
        bool ok = slab_scene ? face > 0 : ball > 0;
        const Rendering r = render(control, s.camera, spp);
        for (int part = slab_scene ? 2 : 1; part <= (slab_scene ? 2 : 1); ++part) {
            long beyond = 0, channels = 0;
            Real zsum = 0.0, zsq = 0.0, worst_rel = 0.0;
            for (int p = 0; p < n; ++p) {
                if (where[static_cast<std::size_t>(p)] != part) {
                    continue;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const std::size_t k = static_cast<std::size_t>(3 * p + ch);
                    const Real z = (r.mean[k] - exact[static_cast<std::size_t>(p)][ch]) /
                                   std::max(r.error[k], Real(1e-300));
                    if (std::abs(z) > FAR) {
                        beyond += 1;
                        std::printf("    pixel (%d, %d) channel %d: %.5f against %.5f, "
                                    "z %+.2f\n",
                                    p % w, p / w, ch, r.mean[k],
                                    exact[static_cast<std::size_t>(p)][ch], z);
                    }
                    worst_rel = std::max(
                        worst_rel,
                        std::abs(r.mean[k] / exact[static_cast<std::size_t>(p)][ch] - 1.0));
                    channels += 1;
                    zsum += z;
                    zsq += z * z;
                }
            }
            const Real zmean = zsum / std::sqrt(static_cast<Real>(channels));
            const Real rms = std::sqrt(zsq / static_cast<Real>(channels));
            const bool good = beyond == 0 && rms < 1.25 && std::abs(zmean) < 4.0;
            std::printf("  %-5s %d spp: %ld channels of %ld beyond %.0f standard errors, sum "
                        "of z over sqrt(channels) %+.2f, rms z %.2f, largest relative "
                        "deviation %.2e  %s\n",
                        part == 1 ? "ball" : "slab", spp, beyond, channels / 3, FAR, zmean,
                        rms, worst_rel, good ? "ok" : "FAIL");
            ok = good && ok;
        }
        Real off = 0.0;
        for (int p = 0; p < n; ++p) {
            if (where[static_cast<std::size_t>(p)] == 0) {
                for (int ch = 0; ch < 3; ++ch) {
                    off = std::max(off, std::abs(r.mean[static_cast<std::size_t>(3 * p + ch)] - 1.0));
                }
            }
        }
        const bool off_ok = off <= numerics().check_exact_walk;
        std::printf("  off the glass: largest deviation from 1 %.2e  %s\n", off,
                    off_ok ? "ok" : "FAIL");
        return ok && off_ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 48;
    const int h = argc > 3 ? std::atoi(argv[2]) : 27;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 256;
    bool ok = furnace(w, h, spp, false);
    ok = furnace(w, h, spp, true) && ok;
    ok = forms::three_forms("glass_slab", 16, 9, 16, 4.0) && ok;
    return ok ? 0 : 1;
}
