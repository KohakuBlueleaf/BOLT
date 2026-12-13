// Property: the furnace of crossings (docs/implementation.md 2, 13.5, 11). A CLOSED room whose every surface reflects
// rho and emits the same radiance E: every camera line reads E / (1 - rho), whatever stands inside that loses nothing.
// Variants (scene/toy_scenes.hpp, toy_furnace_crossings): (a) a perforated plate (MASK) with its back face in the plane
// of the back wall, (b) the same plate with BLEND coverage 0.5, (c) a lossless glass block standing on the floor and a
// second one against the side wall, (d) a glass ball with smooth normals, (e) the empty room. For each and each rho:
// the picture's mean with its standard error against E / (1 - rho), and the worst 8 x 8 block of pixels (its mean
// against the value, in the block's standard errors). For the glass ball also the branches dropped at smooth normals
// (13.4), the number and the weight, and for every variant the weight the stop of the sharp chains absorbed (a cut of
// the walk), as a share of the camera weight. Each is rendered twice, by next-event estimation (the estimator) and by
// the walk's own form of the direct light (the emission counted wherever the walk meets it). Arguments: [WIDTH HEIGHT
// SAMPLES [ROULETTE_FROM]] (96 54 64 0). The lines are in the form of apps/common/property_line.hpp.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bolt/pathtracer/control.hpp"
#include "bolt/scene/toy_scenes.hpp"
#include "../../common/entry.hpp"
#include "../../common/property_line.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    int roulette_from = ROULETTE_FROM_DEFAULT;  // the roulette's N (argument 4)

    struct Variant {
        const char* name;
        const char* what;
    };

    void measure(const Variant& v, Real rho, int w, int h, int spp, Direct form) {
        const Real e = 1.0, theory = e / (1.0 - rho);
        const Scene s = toy_furnace_crossings(v.name, rho, e, w, h);
        ControlTracer control(s);
        control.set_roulette_from(roulette_from);
        const Rendering r = render(control, s.camera, spp, form);
        // The picture's mean over the three channels (they are one: grey) and its standard error.
        const std::size_t n = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
        Real mean = 0.0, var = 0.0;
        for (std::size_t k = 0; k < r.mean.size(); ++k) {
            mean += r.mean[k];
            var += r.error[k] * r.error[k];
        }
        mean /= static_cast<Real>(3 * n);
        const Real se = std::sqrt(var) / static_cast<Real>(3 * n);
        // The worst 8 x 8 block: its mean against the value, in its own standard errors.
        Real worst = 0.0, worst_rel = 0.0;
        int wx = 0, wy = 0;
        for (int by = 0; by + 8 <= h; by += 8) {
            for (int bx = 0; bx + 8 <= w; bx += 8) {
                Real m = 0.0, q = 0.0;
                for (int y = by; y < by + 8; ++y) {
                    for (int x = bx; x < bx + 8; ++x) {
                        for (int c = 0; c < 3; ++c) {
                            const std::size_t k = 3 * (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) +
                                                       static_cast<std::size_t>(x)) +
                                                  static_cast<std::size_t>(c);
                            m += r.mean[k];
                            q += r.error[k] * r.error[k];
                        }
                    }
                }
                m /= 192.0;
                const Real bse = std::sqrt(q) / 192.0;
                const Real z = bse > 0.0 ? (m - theory) / bse : 0.0;
                if (std::abs(z) > std::abs(worst)) {
                    worst = z;
                    worst_rel = m / theory - 1.0;
                    wx = bx;
                    wy = by;
                }
            }
        }
        const std::string condition = std::string(v.what) + ", rho " + num(rho) + ", E 1, " + num(w) + "x" + num(h) +
                                      ", " + num(spp) + " samples, " +
                                      (form == Direct::WALK ? "the walk's own form" : "next-event estimation");
        property_line("a closed room of one albedo and one emission with " + std::string(v.name) +
                          ": every camera line reads E / (1 - rho)",
                      condition,
                      "picture mean " + num(mean) + " +- " + sci(se) + ", worst 8x8 block (" + num(wx) + "," + num(wy) +
                          ") " + num(worst_rel * 100.0) + " % (" + num(worst) + " se)",
                      "E / (1 - rho) = " + num(theory),
                      "mean / theory - 1 = " + sci(mean / theory - 1.0) + " (" + num((mean - theory) / se) + " se)");
        property_line("the weight the stops of the walk took with " + std::string(v.name), condition,
                      "dropped branches " + num(static_cast<double>(control.dropped())) + ", their weight " +
                          sci(control.dropped_weight() / (static_cast<Real>(n) * spp)) +
                          " of the camera weight; the sharp chains' stop " +
                          sci(r.stats.cut / static_cast<Real>(r.stats.paths)) + " of the camera weight",
                      "0 for a lossless body with nothing dropped", "n/a: a measurement");
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 96;
    const int h = argc > 3 ? std::atoi(argv[2]) : 54;
    const int spp = argc > 3 ? std::atoi(argv[3]) : 64;
    roulette_from = argc > 4 ? std::atoi(argv[4]) : ROULETTE_FROM_DEFAULT;
    const Variant variants[] = {{"plate_mask", "a perforated plate in the plane of the back wall"},
                                {"plate_blend", "the plate with BLEND coverage 0.5"},
                                {"sheet_blend", "a two-sided BLEND sheet free in the room"},
                                {"glass_blocks", "a glass block on the floor and one against the wall"},
                                {"glass_ball", "a glass ball with smooth normals"},
                                {"empty", "the empty room"}};
    for (const Real rho : {Real(0.5), Real(0.8)}) {
        for (const Variant& v : variants) {
            measure(v, rho, w, h, spp, Direct::NEXT_EVENT);
            measure(v, rho, w, h, spp, Direct::WALK);
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
