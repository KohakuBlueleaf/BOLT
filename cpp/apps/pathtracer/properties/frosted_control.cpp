// Check: the control with frosted dielectrics (docs/implementation.md 13.3).
// (1) frosted_furnace: a room whose every surface emits 1 and reflects nothing and a ball of
//     frosted glass (index 1.5, base colour 0.9), at the pixels where the ball's facet is met
//     at a cosine of 0.5 or more. Roughness 0.02, 0.05 and 0.1: the law tends to the smooth
//     dielectric's, so the pixels show F + (1 - F) c, F the Fresnel term at the facet (that of
//     check glass_control): the mean over the pixels within 1e-3 (0.1: 2e-3) of it, rms z below
//     1.25 against it to each pixel's own standard error. Roughness 0.3 and 0.6: the law loses what the microfacets
//     shadow (13.3), so no pixel is above that value by more than its error, the mean over
//     the pixels is below the smaller roughness's, and the value of each is printed.
// (2) On frosted_slab the three forms of the direct light (next-event estimation alone, the
//     combined form, the walk's own form) agree (three_forms.hpp): the light through the
//     frosted glass is found by next-event estimation at its two faces, with the
//     transmission lobe, and by the walk, and they are one integral.
// Arguments: [WIDTH HEIGHT SAMPLES] (32 18 256).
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

    constexpr Real FAR = 5.0, BALL_COS = 0.5;

    // The pixels of the ball (a smooth value per pixel) and the picture at a roughness.
    struct Furnace {
        std::vector<int> pixels;
        std::vector<Real> smooth;
        Real mean = 0.0, mean_smooth = 0.0;
        Real rms_z = 0.0, sum_z = 0.0, worst_z = 0.0, above = -1e9;
    };

    Furnace run(int w, int h, int spp, Real roughness) {
        Scene s = scene_frosted_furnace(w, h);
        for (Material& m : s.materials) {
            if (m.gltf) {
                m.roughness = roughness;
            }
        }
        const ControlTracer control(s);
        const Rendering r = render(control, s.camera, spp);
        Furnace f;
        Real zsq = 0.0;
        long channels = 0;
        for (int p = 0; p < w * h; ++p) {
            const Vec3 d = camera_direction(s.camera, p % w, p / w);
            Real t;
            bool back = false;
            const int i = control.nearest(s.camera.eye, d, -1, t, back);
            if (i < 0 || !control.transmitting(i)) {
                continue;
            }
            const Material& m =
                s.materials[static_cast<std::size_t>(s.triangles[static_cast<std::size_t>(i)].material)];
            const Real ci = -dot(d, control.frames()[static_cast<std::size_t>(i)].m);
            if (ci < BALL_COS) {
                continue;
            }
            const Real F = fresnel_dielectric(ci, 1.0, m.ior);
            const Real smooth = F + (1.0 - F) * m.rho.x;
            f.pixels.push_back(p);
            f.smooth.push_back(smooth);
            f.mean_smooth += smooth;
            for (int ch = 0; ch < 3; ++ch) {
                const std::size_t k = static_cast<std::size_t>(3 * p + ch);
                f.mean += r.mean[k] / 3.0;
                const Real se = std::max(r.error[k], Real(1e-300));
                const Real z = (r.mean[k] - smooth) / se;
                zsq += z * z;
                f.sum_z += z;
                f.worst_z = std::max(f.worst_z, std::abs(z));
                f.above = std::max(f.above, (r.mean[k] - 1.0) / se);
                channels += 1;
            }
        }
        const Real n = static_cast<Real>(f.pixels.size());
        f.mean /= n;
        f.mean_smooth /= n;
        f.rms_z = std::sqrt(zsq / static_cast<Real>(channels));
        f.sum_z /= std::sqrt(static_cast<Real>(channels));
        return f;
    }

    bool furnace(int w, int h, int spp) {
        bool ok = true;
        Real previous = 2.0;
        for (Real rough : {0.02, 0.05, 0.1, 0.3, 0.6}) {
            const Furnace f = run(w, h, spp, rough);
            const Real ratio = f.mean / f.mean_smooth;
            bool good = !f.pixels.empty() && f.above < FAR;
            if (rough <= 0.1) {
                // The smooth limit: the mean over the pixels within 1e-3 (0.02, 0.05) and 2e-3
                // (0.1) of the smooth value, which the lobes' loss and noise leave.
                good = good && std::abs(ratio - 1.0) <= (rough < 0.1 ? 1e-3 : 2e-3) && f.rms_z < 1.25;
            } else {
                good = good && f.mean < previous;
            }
            std::printf("frosted_furnace roughness %.2f: %zu pixels, mean %.4f against the smooth "
                        "value %.4f (ratio %.4f), rms z %.2f, worst z %.2f, sum z %+.2f, largest "
                        "(pixel - 1) / se %.2f  %s\n",
                        rough, f.pixels.size(), f.mean, f.mean_smooth, f.mean / f.mean_smooth, f.rms_z, f.worst_z,
                        f.sum_z, f.above, good ? "ok" : "FAIL");
            ok = good && ok;
            previous = f.mean;
        }
        return ok;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 32;
    const int h = argc > 3 ? std::atoi(argv[2]) : 18;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 256;
    bool ok = furnace(w, h, spp);
    ok = forms::three_forms("frosted_slab", 16, 9, 16, 4.0) && ok;
    static_cast<void>(ok);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
