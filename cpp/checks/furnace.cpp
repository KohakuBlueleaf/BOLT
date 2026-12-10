// Check: the furnace (docs/implementation.md 8). Scene 1's room with every surface
// emitting Le = 1 and of albedo rho = 0.5, no panel; walks cut after N = walk_cut(rho).
// (1) By the walk's own form of the direct light every path is Le (1 - rho^N) /
//     (1 - rho), with no variance: every pixel of the control and of the traced
//     estimator equals it to rounding (1e-12). A pixel that differs is a ray that
//     reached the sink, a back face or a wrong owner.
// (2) By next-event estimation (points uniform in the emitters' solid angle, bounded)
//     the picture is Le (1 - rho^(N+1)) / (1 - rho) within its noise: the picture's
//     mean within 4 standard errors (from 16 batch means), and channels beyond 4
//     standard errors of their pixel no more than one in a thousand, plus one.
// (3) (1) again on the scenes sphere_tight, prism and ramp (regions that are not boxes)
//     with every surface emitting Le and of albedo rho.
// Arguments: [WIDTH HEIGHT SAMPLES] (48 27 16).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/cells/make_cells.hpp"
#include "bolt/read/control.hpp"
#include "bolt/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // Prints and judges one rendering by the walk's own form against the exact value.
    bool judge(const char* what, const Rendering& r, double exact) {
        double worst = 0.0;
        long differ = 0;
        for (double v : r.mean) {
            const double d = std::abs(v - exact) / exact;
            worst = std::max(worst, d);
            differ += d > 1e-12;
        }
        const bool ok = worst <= 1e-12;
        std::printf(
            "%-7s walk's own form: largest pixel difference %.3e of the exact %.15f,"
            " channels differing %ld of %zu  %s\n",
            what, worst, exact, differ, r.mean.size(), ok ? "ok" : "FAIL");
        return ok;
    }

    // Judges next-event estimation's picture against the exact value.
    bool judge_nee(const char* what, const World& world, const Camera& cam, int samples,
                   double exact) {
        constexpr int B = 16;
        const int n = cam.width * cam.height;
        std::vector<double> batch(B, 0.0);
        long beyond = 0;
#pragma omp parallel
        {
            std::vector<double> local(B, 0.0);
            PathStats stats;
            long out = 0;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                Colour sum{}, sq{};
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(world, cam, p % cam.width,
                                                   p / cam.width, s, stats);
                    local[static_cast<std::size_t>(s % B)] += c.x + c.y + c.z;
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const double m = sum[ch] / samples;
                    const double se = std::sqrt(
                        std::max(0.0, sq[ch] / samples - m * m) / (samples - 1));
                    out += std::abs(m - exact) > 4.0 * se;
                }
            }
#pragma omp critical
            {
                for (int b = 0; b < B; ++b) {
                    batch[static_cast<std::size_t>(b)] +=
                        local[static_cast<std::size_t>(b)];
                }
                beyond += out;
            }
        }
        const double per = 3.0 * n * (samples / B);
        double mean = 0.0;
        for (double v : batch) {
            mean += v / per / B;
        }
        double var = 0.0;
        for (double v : batch) {
            var += (v / per - mean) * (v / per - mean);
        }
        const double se = std::sqrt(var / (B - 1) / B);
        const double z = (mean - exact) / se;
        const long channels = 3L * n;
        const bool ok = std::abs(z) < 4.0 && beyond <= channels / 1000 + 1;
        std::printf(
            "%-7s next-event estimation: mean pixel %.6f against %.6f (%+.2f "
            "standard errors of %.2e), channels beyond 4 standard errors %ld of "
            "%ld  %s\n",
            what, mean, exact, z, se, beyond, channels, ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    const int w = argc > 3 ? std::atoi(argv[1]) : 48;
    const int h = argc > 3 ? std::atoi(argv[2]) : 27;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 16;
    const double le = 1.0, rho = 0.5;
    const Scene s = scene_furnace(w, h, {le, le, le}, {rho, rho, rho});
    const ControlTracer control(s);
    const World world(s, make_cells(s, own_scene(s)));
    const int cut = walk_cut(rho);
    const double walk_exact = le * (1.0 - std::pow(rho, cut)) / (1.0 - rho);
    std::printf("the walk's cut: N = %d (rho^N = %.3e)\n", cut, std::pow(rho, cut));
    const bool a =
        judge("control", render(control, s.camera, spp, Direct::WALK), walk_exact);
    const bool b =
        judge("traced", render(world, s.camera, spp, Direct::WALK), walk_exact);
    // Next-event estimation counts the camera's emission and one estimate at each of
    // the N events: N + 1 terms.
    const double nee_exact = le * (1.0 - std::pow(rho, cut + 1)) / (1.0 - rho);
    const bool c = judge_nee("traced", world, s.camera, spp * 64, nee_exact);
    // The same furnace with regions that are not boxes: the scenes sphere_tight, prism
    // and ramp with every surface emitting Le and of albedo rho: still a closed room,
    // every path exactly Le (1 - rho^N) / (1 - rho) by the walk's own form.
    bool d = true;
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        Scene p = scene_by_name(name, w, h);
        for (Material& m : p.materials) {
            m.rho = {rho, rho, rho};
            m.emitted = {le, le, le};
        }
        const ControlTracer pc(p);
        const World pw(p, make_cells(p, own_scene(p)));
        std::printf("%s (regions of planes):\n", name);
        d = judge("control", render(pc, p.camera, spp, Direct::WALK), walk_exact) && d;
        d = judge("traced", render(pw, p.camera, spp, Direct::WALK), walk_exact) && d;
    }
    return a && b && c && d ? 0 : 1;
}
