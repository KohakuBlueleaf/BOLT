// Check: the environment's ray form (docs/implementation.md 4.1) on scene open_sky.
// The control's walk ends by the unbiased roulette (docs/implementation.md 7), so a control pixel is a random number
// whose mean is exact; each identity of it is stated twice: per pixel with the roulette off (the walk cut after
// N = walk_cut events, where it is true path by path), and as the picture's mean with the roulette on, within 4
// standard errors (picture_mean.hpp).
// (1) The traced estimator equals the control, with no content access from outside the cells: path by path (1e-9 of the
//     mean pixel, the roulette off) and in the picture's mean (the roulette on).
// (2) The sky furnace, exact: every surface of albedo rho = 0.5 emitting (1 - rho) L_env.
//     By the walk's own form a path that meets m surfaces and then reaches the sink is
//     (1 - rho) L_env (1 + ... + rho^(m-1)) + rho^m L_env = L_env exactly, and one cut
//     after N = walk_cut events is L_env (1 - rho^N): with the roulette off every pixel of the control and of the
//     traced estimator lies in [L_env (1 - rho^N), L_env] to rounding (1e-12); with the roulette on the control's
//     picture mean is L_env, the uncut series, within 4 standard errors. A line that goes to the sink must bring back
//     exactly its weight times L_env, at every depth.
// (3) The environment's particles: entered = absorbed + sink + cut, and per region
//     out - in = -absorbed, to 1e-12 of the entered power.
// The program prints FAIL where a line does not hold and ends with status 0 when it ran: it is read, not a test.
// Arguments: [WIDTH HEIGHT SAMPLES] (64 36 16).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

#include <omp.h>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/particles.hpp"
#include "bolt/pathtracer/sum.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/entry.hpp"
#include "picture_mean.hpp"

using namespace bolt;
using namespace bolt::means;

namespace {

    Real mean_of(const Rendering& r) {
        Real m = 0.0;
        for (Real v : r.mean) {
            m += v;
        }
        return m / static_cast<Real>(r.mean.size());
    }

    Real largest_difference(const Rendering& a, const Rendering& b, long* parted) {
        const Real mean = mean_of(a);
        Real worst = 0.0;
        *parted = 0;
        for (std::size_t k = 0; k < a.mean.size(); ++k) {
            const Real d = std::abs(a.mean[k] - b.mean[k]);
            worst = std::max(worst, d);
            *parted += d > numerics().check_traced_control * mean;
        }
        return worst / mean;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 64;
    const int h = argc > 3 ? std::atoi(argv[2]) : 36;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 16;
    bool ok = true;

    // (1) traced = control.
    const Scene s = scene_open_sky(w, h);
    const ControlTracer control(s);
    ControlTracer cut_control(s);
    cut_control.set_roulette_from(std::numeric_limits<int>::max());
    const World world(s, make_cells(s, own_scene(s)));
    for (const Direct form : {Direct::NEXT_EVENT, Direct::WALK}) {
        const char* name = form == Direct::WALK ? "walk's form " : "next-event  ";
        // Path by path: the control cut after N events, the roulette off.
        const Rendering a = render(cut_control, s.camera, spp, form, cut_control.cut());
        guard::reset();
        const Rendering b = render(world, s.camera, spp, form);
        const unsigned long long outside = guard::outside();
        long parted = 0;
        const Real d = largest_difference(a, b, &parted);
        const bool good = d <= numerics().check_traced_control && parted == 0 && outside == 0;
        std::printf("open_sky %s: traced = control, path by path (roulette off, N %d): mean %.6f, largest difference "
                    "%.3e of the mean, parted %ld, content accesses from outside cells %llu  %s\n",
                    name, cut_control.cut(), mean_of(a), d, parted, outside, good ? "ok" : "FAIL");
        ok = ok && good;
        // In the mean: the control with its roulette against the traced estimator, the two on the same keys.
        const PairedMeans pm = paired_means(control, world, s.camera, spp, form);
        Real z = 0.0;
        const bool agree = paired_agree(pm, numerics().check_traced_control, &z);
        std::printf("open_sky %s: traced = control, picture mean (roulette on, N %d): control %.6f, traced %.6f, "
                    "difference %+.2e +- %.2e = %+.2f standard errors  %s\n",
                    name, control.roulette_from(), pm.mean_a, pm.mean_b, pm.difference, pm.error, z,
                    agree ? "ok" : "FAIL");
        ok = ok && agree;
    }

    // (2) The sky furnace.
    Scene f = s;
    const Real rho = 0.5, env = 1.0;
    f.environment = {env, env, env};
    for (Material& m : f.materials) {
        m.rho = {rho, rho, rho};
        m.emitted = {(1.0 - rho) * env, (1.0 - rho) * env, (1.0 - rho) * env};
    }
    const ControlTracer fc(f);
    ControlTracer fc_cut(f);
    fc_cut.set_roulette_from(std::numeric_limits<int>::max());
    const World fw(f, make_cells(f, own_scene(f)));
    for (const auto& [what, r] :
         {std::pair{"control (roulette off)", render(fc_cut, f.camera, spp, Direct::WALK, fc_cut.cut())},
          std::pair{"traced (no roulette)", render(fw, f.camera, spp, Direct::WALK)}}) {
        const Real low = env * (1.0 - std::pow(rho, fc.cut()));
        Real below = 0.0, above = 0.0;
        for (Real v : r.mean) {
            below = std::max(below, (low - v) / env);
            above = std::max(above, (v - env) / env);
        }
        const bool good = below <= numerics().check_exact_walk && above <= numerics().check_exact_walk;
        std::printf("sky furnace %s, path by path: every pixel in [L_env (1 - rho^N), L_env] = [%.12f, %.1f] (N %d): "
                    "largest excess below %.3e, above %.3e, of L_env  %s\n",
                    what, low, env, fc.cut(), below, above, good ? "ok" : "FAIL");
        ok = ok && good;
    }
    {
        // With the roulette: the picture's mean against the uncut series L_env.
        const PictureMean m = picture_mean(fc, f.camera, spp, Direct::WALK);
        Real z = 0.0;
        const bool good = means_agree(m, {env, 0.0}, numerics().check_exact_walk, &z);
        std::printf("sky furnace control, picture mean (roulette on, N %d): %.6f +- %.2e against L_env %.1f = %+.2f "
                    "standard errors  %s\n",
                    fc.roulette_from(), m.mean, m.error, env, z, good ? "ok" : "FAIL");
        ok = ok && good;
    }

    // (3) The environment's particles.
    std::vector<std::vector<Sum>> seen(static_cast<std::size_t>(omp_get_max_threads()),
                                       std::vector<Sum>(s.regions.size()));
    long flagged = 0, all = 0;
    std::vector<long> flags(static_cast<std::size_t>(omp_get_max_threads()), 0);
    std::vector<long> counts(static_cast<std::size_t>(omp_get_max_threads()), 0);
    const ParticleLedger led = trace_environment_particles(s, 400000, 0, [&](int thread, const Crossing& c) {
        const std::size_t t = static_cast<std::size_t>(thread);
        seen[t][static_cast<std::size_t>(c.region)].add((c.into ? -1.0 : 1.0) * (c.flux.x + c.flux.y + c.flux.z));
        flags[t] += c.environment;
        counts[t] += 1;
    });
    for (std::size_t t = 0; t < flags.size(); ++t) {
        flagged += flags[t];
        all += counts[t];
    }
    auto sum = [](Colour c) { return c.x + c.y + c.z; };
    const Real e = sum(led.entered);
    const Real global = std::abs(e + sum(led.emitted) - sum(led.absorbed) - sum(led.sink) - sum(led.cut)) / e;
    Real worst = 0.0, worst_seen = 0.0;
    for (std::size_t r = 0; r < s.regions.size(); ++r) {
        const Real net = sum(led.region_out[r]) - sum(led.region_in[r]);
        worst = std::max(worst, std::abs(net - sum(led.region_emitted[r]) + sum(led.region_absorbed[r])) / e);
        Real cb = 0.0;
        for (const auto& t : seen) {
            cb += t[r].value();
        }
        worst_seen = std::max(worst_seen, std::abs(cb - net) / e);
    }
    const Real tol = numerics().check_ledger;
    const bool good =
        global <= tol && worst <= tol && worst_seen <= tol && flagged == all && sum(led.emitted) == 0.0 && e > 0.0;
    std::printf("environment particles %ld: entered power %.6f, sink %.3e and cut %.3e of "
                "it; ledger %.2e, worst region %.2e, callback %.2e, crossings flagged %ld of "
                "%ld, unowned events %ld  %s\n",
                led.particles, e, sum(led.sink) / e, sum(led.cut) / e, global, worst, worst_seen, flagged, all,
                led.unowned_events, good ? "ok" : "FAIL");
    ok = ok && good;
    static_cast<void>(ok);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
