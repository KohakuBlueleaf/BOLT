// Check: the furnace (docs/implementation.md 8). Scene 1's room with every surface
// emitting Le = 1 and of albedo rho = 0.5, no panel; walks cut after N = walk_cut(rho).
// (1) By the walk's own form of the direct light every path is Le (1 - rho^N) /
//     (1 - rho), with no variance: every pixel of the control and of the traced
//     estimator equals it to rounding (1e-12). A pixel that differs is a ray that
//     reached the sink, a back face or a wrong owner.
//     (The control's walk ends by the roulette, so its pixels are random: its picture's mean is judged against the
//     uncut series Le / (1 - rho) within 4 standard errors, the error of the pixels' channel means (picture_mean.hpp),
//     a band the line prints; and with the roulette off (the walk cut after N events) every pixel of the control is
//     the exact series, judged as the traced estimator's are, so a walk cut short is caught path by path; the traced
//     estimator's pixels stay exact.)
// (2) By next-event estimation (points uniform in the emitters' solid angle, bounded)
//     the picture is Le (1 - rho^(N+1)) / (1 - rho) within its noise: the picture's
//     mean within 4 standard errors (from 16 batch means), and channels beyond 4
//     standard errors of their pixel no more than one in a thousand, plus one.
// (3) (1) again on the scenes sphere_tight, prism and ramp (regions that are not boxes)
//     with every surface emitting Le and of albedo rho.
// (4) The mirror furnace (docs/implementation.md 11): the scenes mirror_wall,
//     mirror_box and mirror_tilt with every surface, diffuse or mirror, emitting Le and
//     returning rho: by the walk's own form every pixel lies between the series cut at
//     N and the uncut series (a path may pass more than N events, its sharp ones
//     besides), to 1e-12.
// Arguments: [WIDTH HEIGHT SAMPLES] (48 27 16).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/entry.hpp"
#include "picture_mean.hpp"

using namespace bolt;

namespace {

    // Prints and judges one rendering by the walk's own form against the exact value.
    // Judges a furnace with sharp surfaces: a path may pass more than N events in all
    // (N smoothing events and its sharp ones), so every pixel lies in [low, high], the
    // series cut at N and uncut, to 1e-12.
    bool judge_between(const char* what, const Rendering& r, Real low, Real high) {
        Real below = 0.0, above = 0.0;
        for (Real v : r.mean) {
            below = std::max(below, (low - v) / low);
            above = std::max(above, (v - high) / high);
        }
        const Real tol = numerics().check_exact_walk;
        const bool ok = below <= tol && above <= tol;
        std::printf("%-7s walk's own form: every pixel in [%.12f, %.12f]: largest excess "
                    "below %.2e, above %.2e\n",
                    what, low, high, below, above);
        return ok;
    }

    // The control's walk ends by the roulette (docs/implementation.md 7): a pixel is a random number whose mean is the
    // uncut series, so the picture's mean is judged against it within 4 standard errors.
    bool judge_mean(const char* what, const Rendering& r, Real exact) {
        const means::PictureMean m = means::picture_mean(r);
        const bool ok = std::abs(m.mean - exact) <= 4.0 * m.error;
        std::printf(
            "%-7s walk's own form, by the roulette: mean pixel %.6f against the uncut series %.6f (%+.2f standard "
            "errors of %.2e; the band of 4 is %.2f %% of the series)\n",
            what, m.mean, exact, (m.mean - exact) / m.error, m.error, 400.0 * m.error / exact);
        return ok;
    }

    bool judge(const char* what, const Rendering& r, Real exact) {
        Real worst = 0.0;
        long differ = 0;
        for (Real v : r.mean) {
            const Real d = std::abs(v - exact) / exact;
            worst = std::max(worst, d);
            differ += d > numerics().check_exact_walk;
        }
        const bool ok = worst <= numerics().check_exact_walk;
        std::printf("%-7s walk's own form: largest pixel difference %.3e of the exact %.15f,"
                    " channels differing %ld of %zu\n",
                    what, worst, exact, differ, r.mean.size());
        return ok;
    }

    // Judges next-event estimation's picture against the exact value.
    bool judge_nee(const char* what, const World& world, const Camera& cam, int samples, Real exact) {
        constexpr int B = 16;
        const int n = cam.width * cam.height;
        std::vector<Real> batch(B, 0.0);
        long beyond = 0;
#pragma omp parallel
        {
            std::vector<Real> local(B, 0.0);
            PathStats stats;
            long out = 0;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                Colour sum{}, sq{};
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(world, cam, p % cam.width, p / cam.width, s, stats);
                    local[static_cast<std::size_t>(s % B)] += c.x + c.y + c.z;
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[ch] / samples;
                    const Real se = std::sqrt(std::max<Real>(0.0, sq[ch] / samples - m * m) / (samples - 1));
                    out += std::abs(m - exact) > 4.0 * se;
                }
            }
#pragma omp critical
            {
                for (int b = 0; b < B; ++b) {
                    batch[static_cast<std::size_t>(b)] += local[static_cast<std::size_t>(b)];
                }
                beyond += out;
            }
        }
        const Real per = 3.0 * n * (samples / B);
        Real mean = 0.0;
        for (Real v : batch) {
            mean += v / per / B;
        }
        Real var = 0.0;
        for (Real v : batch) {
            var += (v / per - mean) * (v / per - mean);
        }
        const Real se = std::sqrt(var / (B - 1) / B);
        const Real z = (mean - exact) / se;
        const long channels = 3L * n;
        const bool ok = std::abs(z) < 4.0 && beyond <= channels / 1000 + 1;
        std::printf("%-7s next-event estimation: mean pixel %.6f against %.6f (%+.2f "
                    "standard errors of %.2e), channels beyond 4 standard errors %ld of "
                    "%ld\n",
                    what, mean, exact, z, se, beyond, channels);
        return ok;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 48;
    const int h = argc > 3 ? std::atoi(argv[2]) : 27;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 16;
    const Real le = 1.0, rho = 0.5;
    const Scene s = scene_furnace(w, h, {le, le, le}, {rho, rho, rho});
    const ControlTracer control(s);
    ControlTracer cut_control(s);
    cut_control.set_roulette_from(std::numeric_limits<int>::max());
    const World world(s, make_cells(s, own_scene(s)));
    const int cut = walk_cut(rho);
    const Real walk_exact = le * (1.0 - std::pow(rho, cut)) / (1.0 - rho);
    std::printf("the walk's cut: N = %d (rho^N = %.3e)\n", cut, std::pow(rho, cut));
    bool a = judge_mean("control", render(control, s.camera, spp, Direct::WALK), le / (1.0 - rho));
    a = judge("control, roulette off", render(cut_control, s.camera, spp, Direct::WALK, cut), walk_exact) && a;
    const bool b = judge("traced", render(world, s.camera, spp, Direct::WALK), walk_exact);
    // Next-event estimation counts the camera's emission and one estimate at each of
    // the N events: N + 1 terms.
    const Real nee_exact = le * (1.0 - std::pow(rho, cut + 1)) / (1.0 - rho);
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
        ControlTracer pc_cut(p);
        pc_cut.set_roulette_from(std::numeric_limits<int>::max());
        const World pw(p, make_cells(p, own_scene(p)));
        std::printf("%s (regions of planes):\n", name);
        d = judge_mean("control", render(pc, p.camera, spp, Direct::WALK), le / (1.0 - rho)) && d;
        d = judge("control, roulette off", render(pc_cut, p.camera, spp, Direct::WALK, cut), walk_exact) && d;
        d = judge("traced", render(pw, p.camera, spp, Direct::WALK), walk_exact) && d;
    }
    // The mirror furnace (11): every surface, diffuse or mirror, emits Le and returns
    // rho.
    bool e = true;
    for (const char* name : {"mirror_wall", "mirror_box", "mirror_tilt"}) {
        Scene p = scene_by_name(name, w, h);
        for (Material& m : p.materials) {
            m.rho = {rho, rho, rho};
            m.emitted = {le, le, le};
        }
        const ControlTracer pc(p);
        ControlTracer pc_cut(p);
        pc_cut.set_roulette_from(std::numeric_limits<int>::max());
        const World pw(p, make_cells(p, own_scene(p)));
        std::printf("%s (mirrors, every surface emitting):\n", name);
        const Real high = le / (1.0 - rho);
        e = judge_mean("control", render(pc, p.camera, spp, Direct::WALK), high) && e;
        e = judge_between("control, roulette off", render(pc_cut, p.camera, spp, Direct::WALK, cut), walk_exact,
                          high) &&
            e;
        e = judge_between("traced", render(pw, p.camera, spp, Direct::WALK), walk_exact, high) && e;
    }
    static_cast<void>(a && b && c && d && e);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
