// Check (docs/implementation.md 8 and 9, solve): the ledger closes, emitted = the lamp
// end's own + the field's absorbed + sink + lost + cut, to 1e-10 of the emitted (the
// iteration stops at 1e-12 of the solution's sum); in the furnace (every surface emits Le
// with albedo rho) the mean radiance of u over the walls' out-entries is Le rho / (1 - rho)
// to 1e-10, and entry by entry to the lattices' noise, printed for three lattices (it must
// fall).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#include "bolt/cells/make_cells.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/solve.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    void expect(bool ok, const char* what) {
        if (!ok) {
            std::printf("    FAIL: %s\n", what);
            failures += 1;
        }
    }

    struct Run {
        Interface itf;
        FieldForm ff;
        LampEnd le;
        Solution s;
    };

    Run run(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q, int lamp_p,
            int lamp_d) {
        Run r;
        r.itf = build_interface(scene, n, K);
        const Ownership own = own_scene(scene);
        const auto cells = make_cells(scene, own);
        r.ff = field_form(r.itf, cells, l_p, l_d);
        const Transport tr = transport(r.itf, m, q);
        r.le = lamp_end(scene, r.itf, make_cells(scene, own), cells, lamp_p, lamp_d, 0, 0);
        r.s = solve(r.itf, r.ff, tr, r.le.S, 1e-12);
        const Ledger l = ledger(r.itf, r.ff, tr, r.le, r.s);
        double worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::abs(l.residual[ch]) / l.emitted[ch]);
        }
        std::printf("  %-7s n %d K %d l_p %d l_d %d m %d q %d lamp %dx%d: iterations %d; "
                    "emitted %.6f = lamp end (sink %.2e, absorbed %.6f) + field (absorbed "
                    "%.6f, sink %.2e, lost %.2e, cut %.2e); residual %.2e\n",
                    scene.name.c_str(), n, K, l_p, l_d, m, q, lamp_p, lamp_d, r.s.iterations,
                    l.emitted.x, l.lamp_sink.x, l.lamp_absorbed.x, l.absorbed.x, l.sink.x,
                    l.lost.x, l.cut.x, worst);
        expect(worst <= 1e-10, "the ledger closes");
        return r;
    }

}  // namespace

int main() {
    std::printf("the ledger\n");
    run(scene_by_name("room", 16, 9), 4, 2, 4, 2, 4, 4, 16, 16);
    run(scene_by_name("box", 16, 9), 4, 2, 4, 2, 4, 4, 16, 16);
    std::printf("the furnace, Le 1, rho 0.5: u is the reflected part, Le rho / (1 - rho)\n");
    const Scene f = scene_by_name("furnace", 16, 9);
    double last = 2.0;
    for (const auto& [l_p, l_d] : {std::pair{4, 2}, std::pair{8, 4}, std::pair{16, 8}}) {
        const Run r = run(f, 4, 2, l_p, l_d, 4, 16, 4 * l_p, 2 * l_d);
        const double want = 0.5 / (1.0 - 0.5);
        double total = 0.0, nu = 0.0, worst = 0.0, mean = 0.0;
        int lit = 0;
        for (int e = 0; e < r.itf.entry_count(); ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            if (r.itf.entry_side(e) != SIDE_OUT || r.s.u[i].x == 0.0) {
                continue;
            }
            const double radiance = r.s.u[i].x / r.itf.measure(e);
            total += r.s.u[i].x;
            nu += r.itf.measure(e);
            worst = std::max(worst, std::abs(radiance / want - 1.0));
            mean += std::abs(radiance / want - 1.0);
            lit += 1;
        }
        const double whole = std::abs(total / nu / want - 1.0);
        std::printf("    %d lit out-entries; mean radiance of all %.15f (want %.1f, %.2e); by "
                    "entry worst %.3e, mean %.3e\n",
                    lit, total / nu, want, whole, worst, mean / lit);
        expect(whole <= 1e-10, "the furnace's mean");
        // By entry the radiance is limited by the lattices' own sampling (the field form's
        // walk directions, the lamp end's lines): it must fall as both grow.
        expect(mean / lit < last, "the furnace by entry falls with the rays");
        last = mean / lit;
    }
    return failures == 0 ? 0 : 1;
}
