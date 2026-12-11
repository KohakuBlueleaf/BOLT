// Check: a homogeneous medium in the path tracer, the control (docs/implementation.md
// 13). The cell side of a medium is not built, so every identity is of the control and
// of the particles that share its walk.
// (1) The medium furnace: scene furnace with a block of medium inside, the medium and
//     every surface emitting Le and returning the share rho; by the walk's own form every
//     pixel is Le (1 - rho^N) / (1 - rho) to rounding, the camera outside the medium and
//     inside it; and the same furnace with the medium's albedo changed is NOT the exact
//     value (the furnace sees the medium).
// (2) The particles' ledger on fog and fog_pair: emitted = absorbed in surfaces +
//     absorbed in the medium + sink + cut, and every region's net flux out is its
//     emission less its absorption, to rounding; the crossings reported add up to the
//     ledger's.
// (3) A medium of zero extinction: every picture is the same to the bit as the scene's
//     without the medium; and a medium moves the picture (a check that passes with no
//     scattering at all is empty).
// (4) Next-event estimation and the walk's own form agree within their noise on fog and
//     fog_pair (this holds `sample` against `response` and the free flight against the
//     transmittance): per pixel, the three channels as one sample, z = (A - B) / its
//     standard error; the pooled z below 4 and the share of pixels beyond 4 at most one
//     in a thousand, plus one.
// (5) A scene with a medium is refused by the cells (their side is not built), and a
//     medium outside its range is refused by the control.
// Arguments: [WIDTH HEIGHT SAMPLES] (64 36 4).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/sum.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // A box region [lo, hi] with its axes the world's.
    Region box(const std::string& name, Vec3 lo, Vec3 hi) {
        return {name, 0.5 * (lo + hi), {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0},
                                        Vec3{0.0, 0.0, 1.0}},
                0.5 * (hi - lo)};
    }

    // The scene's fog block: [1.25, 2.75] x [0, 1.5] x [1.75, 3.25] (scene fog's).
    Scene with_fog(Scene s, const Medium& m) {
        s.regions.push_back(box("fog", {1.25, 0.0, 1.75}, {2.75, 1.5, 3.25}));
        Medium md = m;
        md.region = static_cast<int>(s.regions.size()) - 1;
        s.media.push_back(md);
        return s;
    }

    // Scene fog and a second medium beside the first, sharing a face with it.
    Scene fog_pair(int w, int h) {
        Scene s = scene_by_name("fog", w, h);
        s.name = "fog_pair";
        s.regions.push_back(box("fog_b", {2.75, 0.0, 1.75}, {3.6, 1.5, 3.25}));
        s.media.push_back(
            {static_cast<int>(s.regions.size()) - 1, 0.6, {0.5, 0.6, 0.7}, -0.4, {}});
        return s;
    }

    // The furnace of scene furnace with a medium block in it that emits Le and returns
    // the albedo rho.
    Scene furnace_fog(int w, int h, Real le, Real rho) {
        Scene s = scene_furnace(w, h, {le, le, le}, {rho, rho, rho});
        s.name = "furnace_fog";
        return with_fog(s, {-1, 0.9, {rho, rho, rho}, 0.4, {le, le, le}});
    }

    // (1) Every pixel of a rendering by the walk's own form equals the exact value.
    bool furnace(const char* what, const Rendering& r, Real exact) {
        Real worst = 0.0;
        for (Real v : r.mean) {
            worst = std::max(worst, std::abs(v - exact) / exact);
        }
        const bool ok = worst <= numerics().check_exact_walk;
        std::printf("furnace_fog %-18s every pixel against the exact %.12f: largest "
                    "difference %.3e  %s\n",
                    what, exact, worst, ok ? "ok" : "FAIL");
        return ok;
    }

    // (2) The ledger.
    bool ledger(const Scene& s, long count) {
        std::vector<std::vector<Sum>> seen(
            static_cast<std::size_t>(omp_get_max_threads()),
            std::vector<Sum>(s.regions.size()));
        const ParticleLedger led =
            trace_particles(s, count, 0, [&](int thread, const Crossing& c) {
                seen[static_cast<std::size_t>(thread)]
                    [static_cast<std::size_t>(c.region)]
                        .add((c.into ? -1.0 : 1.0) * (c.flux.x + c.flux.y + c.flux.z));
            });
        auto sum = [](Colour c) { return c.x + c.y + c.z; };
        const Real e = sum(led.emitted);
        Real in_medium = 0.0;
        for (const Medium& m : s.media) {
            in_medium += sum(led.region_absorbed[static_cast<std::size_t>(m.region)]);
        }
        const Real in_surfaces = sum(led.absorbed) - in_medium;
        const Real global =
            std::abs(e - in_surfaces - in_medium - sum(led.sink) - sum(led.cut)) / e;
        Real worst = 0.0, worst_seen = 0.0;
        for (std::size_t r = 0; r < s.regions.size(); ++r) {
            const Real net = sum(led.region_out[r]) - sum(led.region_in[r]);
            worst = std::max(worst, std::abs(net - sum(led.region_emitted[r]) +
                                             sum(led.region_absorbed[r])) /
                                        e);
            Real cb = 0.0;
            for (const auto& t : seen) {
                cb += t[r].value();
            }
            worst_seen = std::max(worst_seen, std::abs(cb - net) / e);
        }
        const Real tol = numerics().check_ledger;
        const bool ok = global <= tol && worst <= tol && worst_seen <= tol &&
                        in_medium > 0.0 && led.unowned_events == 0;
        std::printf(
            "%-10s particles %ld  emitted %.6f = surfaces %.6f + medium %.6f + sink "
            "%.6f + cut %.3e  global %.2e  worst region %.2e  callback %.2e  unowned "
            "events %ld  %s\n",
            s.name.c_str(), led.particles, e, in_surfaces / e, in_medium / e,
            sum(led.sink) / e, sum(led.cut) / e, global, worst, worst_seen,
            led.unowned_events, ok ? "ok" : "FAIL");
        return ok;
    }

    // (3) The same to the bit, and the medium moves the picture.
    bool same_to_the_bit(const Scene& fog, int spp) {
        Scene thin = fog;
        for (Medium& m : thin.media) {
            m.extinction = 0.0;
        }
        Scene without = fog;
        without.media.clear();
        const Rendering ct = render(ControlTracer(thin), thin.camera, spp);
        const Rendering co = render(ControlTracer(without), thin.camera, spp);
        const Rendering cf = render(ControlTracer(fog), fog.camera, spp);
        const bool a = ct.mean == co.mean && ct.error == co.error;
        Real moved = 0.0, mean = 0.0;
        for (std::size_t k = 0; k < co.mean.size(); ++k) {
            moved += std::abs(cf.mean[k] - co.mean[k]);
            mean += co.mean[k];
        }
        std::printf("%-10s zero extinction: the picture the same to the bit as without "
                    "the medium: %s; the medium itself moves the picture by %.3f of "
                    "the mean\n",
                    fog.name.c_str(), a ? "yes" : "NO", moved / mean);
        return a && moved > 0.0;
    }

    // (4) Next-event estimation against the walk's own form, per pixel.
    bool nee_against_walk(const Scene& s, int samples) {
        const ControlTracer world(s);
        const int n = s.camera.width * s.camera.height;
        long beyond = 0;
        Real zsum = 0.0, worst = 0.0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : beyond, zsum) \
    reduction(max : worst)
        for (int p = 0; p < n; ++p) {
            PathStats stats;
            Real a = 0.0, a2 = 0.0, b = 0.0, b2 = 0.0;
            for (int k = 0; k < samples; ++k) {
                const Colour ca = estimate_path(world, s.camera, p % s.camera.width,
                                                p / s.camera.width, k, stats);
                const Colour cb = estimate_path(world, s.camera, p % s.camera.width,
                                                p / s.camera.width, k + (1 << 28),
                                                stats, Direct::WALK);
                const Real va = ca.x + ca.y + ca.z, vb = cb.x + cb.y + cb.z;
                a += va;
                a2 += va * va;
                b += vb;
                b2 += vb * vb;
            }
            const Real m = static_cast<Real>(samples);
            const Real va = std::max<Real>(0.0, a2 / m - (a / m) * (a / m)) / (m - 1.0);
            const Real vb = std::max<Real>(0.0, b2 / m - (b / m) * (b / m)) / (m - 1.0);
            const Real se = std::sqrt(va + vb);
            const Real z = se > 0.0 ? (a - b) / m / se : 0.0;
            zsum += z;
            worst = std::max(worst, std::abs(z));
            beyond += std::abs(z) > 4.0;
        }
        const Real pooled = zsum / std::sqrt(static_cast<Real>(n));
        const bool ok = std::abs(pooled) < 4.0 && beyond <= n / 1000 + 1;
        std::printf("%-10s next-event estimation against the walk's own form, %d "
                    "pixels x %d samples: pooled z %+.2f, pixels beyond 4 standard "
                    "errors %ld, largest |z| %.2f  %s\n",
                    s.name.c_str(), n, samples, pooled, beyond, worst,
                    ok ? "ok" : "FAIL");
        return ok;
    }

    // True if f throws std::invalid_argument whose message holds `part`.
    template <class F>
    bool refuses(const char* what, const std::string& part, F f) {
        bool ok = false;
        std::string said;
        try {
            f();
            said = "no exception";
        } catch (const std::invalid_argument& e) {
            said = e.what();
            ok = said.find(part) != std::string::npos;
        }
        std::printf("refused: %-52s %s  (%s)\n", what, ok ? "ok" : "FAIL", said.c_str());
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 64,
              h = argc > 3 ? std::atoi(argv[2]) : 36;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 4;
    int failures = 0;
    auto judge = [&](bool ok) { failures += ok ? 0 : 1; };

    // (1)
    {
        const Real le = 1.0, rho = 0.5;
        for (const bool inside : {false, true}) {
            Scene s = furnace_fog(w, h, le, rho);
            if (inside) {
                s.camera = look_at({2.0, 0.9, 3.1}, {2.0, 0.9, 0.0}, 70.0, w, h);
            }
            const int cut = walk_cut(largest_albedo(s));
            const Real exact = le * (1.0 - std::pow(rho, cut)) / (1.0 - rho);
            judge(furnace(inside ? "camera inside" : "camera outside",
                          render(ControlTracer(s), s.camera, spp, Direct::WALK), exact));
        }
    }
    {
        // The furnace is sensitive to the medium: its albedo off by 0.1.
        Scene s = furnace_fog(w, h, 1.0, 0.5);
        s.media[0].albedo = {0.4, 0.4, 0.4};
        const Rendering r = render(ControlTracer(s), s.camera, spp, Direct::WALK);
        const Real exact = (1.0 - std::pow(0.5, walk_cut(0.5))) / (1.0 - 0.5);
        Real worst = 0.0;
        for (Real v : r.mean) {
            worst = std::max(worst, std::abs(v - exact) / exact);
        }
        const bool ok = worst > numerics().check_exact_walk;
        std::printf("furnace_fog albedo 0.4 against 0.5: largest difference from the "
                    "exact %.3e  %s\n", worst, ok ? "ok" : "FAIL");
        judge(ok);
    }

    // (2)
    judge(ledger(scene_by_name("fog", 16, 9), 200000));
    judge(ledger(fog_pair(16, 9), 200000));

    // (3)
    judge(same_to_the_bit(scene_by_name("fog", w, h), spp));
    judge(same_to_the_bit(fog_pair(w, h), spp));

    // (4)
    judge(nee_against_walk(scene_by_name("fog", 16, 9), 8192));
    judge(nee_against_walk(fog_pair(16, 9), 8192));

    // (5)
    {
        const Scene s = scene_by_name("fog", 16, 9);
        judge(refuses("the cells of a scene with a medium",
                      "the cell side of a medium is not built yet",
                      [&] { make_cells(s, own_scene(s)); }));
        Scene bad = s;
        bad.media[0].albedo = {1.0, 0.5, 0.5};
        judge(refuses("an albedo of 1", "albedo outside [0, 1)",
                      [&] { ControlTracer control(bad); }));
        bad = s;
        bad.media[0].g = 1.0;
        judge(refuses("a g of 1", "g outside (-1, 1)", [&] { ControlTracer control(bad); }));
    }
    std::printf("%s\n", failures == 0 ? "medium: ok" : "medium: FAIL");
    return failures == 0 ? 0 : 1;
}
