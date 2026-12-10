// Check (docs/implementation.md 9, solve): the ledger closes, emitted = absorbed + sink +
// lost + cut to 1e-10 of the emitted (the iteration stops at 1e-12 of the solution's sum);
// in the furnace (every surface emits Le with albedo rho) the out-light of the walls is
// Le / (1 - rho) in total to 1e-10, and entry by entry to the field form's own sampling
// of the walk's directions, printed for three lattices (it must fall).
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
        Transport tr;
        Solution s;
    };

    Run run(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q) {
        Run r;
        r.itf = build_interface(scene, n, K);
        r.ff = field_form(r.itf, make_cells(scene, own_scene(scene)), l_p, l_d);
        r.tr = transport(r.itf, m, q);
        r.s = solve(r.itf, r.ff, r.tr, 1e-12);
        const Ledger l = ledger(r.itf, r.ff, r.tr, r.s);
        double worst = 0.0;
        for (int ch = 0; ch < 3; ++ch) {
            worst = std::max(worst, std::abs(l.residual[ch]) / l.emitted[ch]);
        }
        std::printf("  %-7s n %d K %d l_p %d l_d %d m %d q %d: iterations %d + %d; emitted "
                    "%.6f = absorbed %.6f + sink %.6f + lost %.2e + cut %.2e; residual "
                    "%.2e\n",
                    scene.name.c_str(), n, K, l_p, l_d, m, q, r.s.iterations_y0,
                    r.s.iterations_u, l.emitted.x, l.absorbed.x, l.sink.x, l.lost.x, l.cut.x,
                    worst);
        expect(worst <= 1e-10, "the ledger closes");
        return r;
    }

}  // namespace

int main() {
    std::printf("the ledger\n");
    run(scene_by_name("room", 16, 9), 4, 2, 4, 2, 4, 4);
    run(scene_by_name("box", 16, 9), 4, 2, 4, 2, 4, 4);
    std::printf("the furnace, Le 1, rho 0.5\n");
    const Scene f = scene_by_name("furnace", 16, 9);
    double last = 2.0;
    for (const auto& [l_p, l_d] : {std::pair{4, 2}, std::pair{8, 4}, std::pair{16, 8}}) {
        const Run r = run(f, 4, 2, l_p, l_d, 4, 16);
        const double want = 1.0 / (1.0 - 0.5);
        double total = 0.0, nu = 0.0, worst = 0.0, mean = 0.0;
        int lit = 0;
        for (int e = 0; e < r.itf.entry_count(); ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            if (r.itf.entry_side(e) != SIDE_OUT || r.ff.s0[i].x == 0.0) {
                continue;
            }
            const double y = r.s.y0[i].x + r.s.u[i].x;
            const double radiance = y / r.itf.measure(e);
            total += y;
            nu += r.itf.measure(e);
            worst = std::max(worst, std::abs(radiance / want - 1.0));
            mean += std::abs(radiance / want - 1.0);
            lit += 1;
        }
        const double whole = std::abs(total / nu / want - 1.0);
        std::printf("    l_p %2d: %d emitting out-entries; mean radiance of all %.15f (want "
                    "%.1f, %.2e); by entry worst %.3e, mean %.3e\n",
                    l_p, lit, total / nu, want, whole, worst, mean / lit);
        expect(whole <= 1e-10, "the furnace's total");
        // By entry the radiance is limited by the field form's own sampling of the walk's
        // directions (the rows of F1 are Monte Carlo sums): it must fall as the rays grow.
        expect(mean / lit < last, "the furnace by entry falls with the field form's rays");
        last = mean / lit;
    }
    return failures == 0 ? 0 : 1;
}
