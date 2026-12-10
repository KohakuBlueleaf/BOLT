// Check (docs/implementation.md 8 and 9, solve): the ledger closes, emitted = the lamp
// end's own + the field's absorbed + sink + lost + cut, to 1e-10 of the emitted (the
// iteration stops at 1e-12 of the solution's sum); the two-level iteration (6.1) equals the
// plain one, the reference kept only here, to 1e-10 of the solution's sum, both counts
// printed; in the furnace (every surface emits Le
// with albedo rho) the mean radiance of u over the walls' out-entries is Le rho / (1 - rho)
// to 1e-10, and entry by entry to the lattices' noise, printed for three lattices (it must
// fall); what an entry cannot hold (6.2): D_dir 0 exactly for an out-entry of a face in
// which a diffuse surface lies (room, furnace), and in the furnace every other D over the
// entry's light only the lattices' noise, falling with them.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <utility>

#include "bolt/cells/make_cells.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/entry_errors.hpp"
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

    // The plain iteration u <- F H u + S to tol of the solution's sum: the reference of the
    // two-level iteration (6.1), here and nowhere else. Its count of applications of T.
    std::vector<Colour> plain(const Interface& itf, const FieldForm& ff, const Transport& tr,
                              const std::vector<Colour>& S, double tol, int* count) {
        const int n = itf.entry_count();
        const std::size_t nn = static_cast<std::size_t>(n);
        ColourTriplets all = ff.F0;
        all.rows.insert(all.rows.end(), ff.F1.rows.begin(), ff.F1.rows.end());
        all.cols.insert(all.cols.end(), ff.F1.cols.begin(), ff.F1.cols.end());
        all.vals.insert(all.vals.end(), ff.F1.vals.begin(), ff.F1.vals.end());
        const Csr F = csr_of(n, all);
        std::vector<Colour> u = S, x(nn), next(nn);
        for (int it = 1;; ++it) {
            tr.H.apply(u, x);
            F.apply(x, next);
            double worst = 0.0;
            for (std::size_t e = 0; e < nn; ++e) {
                next[e] = next[e] + S[e];
            }
            for (int ch = 0; ch < 3; ++ch) {
                double change = 0.0, total = 0.0;
                for (std::size_t e = 0; e < nn; ++e) {
                    change += std::abs(next[e][ch] - u[e][ch]);
                    total += std::abs(next[e][ch]);
                }
                worst = std::max(worst, total > 0.0 ? change / total : 0.0);
            }
            u.swap(next);
            if (worst <= tol) {
                *count = it;
                return u;
            }
        }
    }

    struct Run {
        Interface itf;
        FieldForm ff;
        LampEnd le;
        Solution s;
        Transport tr;
    };

    // What the entries cannot hold (6.2), D over the entry's own mean radiance (the larger
    // channel): the largest D_dir of a lit out-entry (in a scene whose every surface lies in
    // a face, 0 exactly: one light), and the largest and mean D_dir of the lit in-entries
    // and D_pos of every lit entry.
    struct EpsRow {
        double out_dir = 0.0, in_dir = 0.0, pos = 0.0, in_dir_mean = 0.0, pos_mean = 0.0;
    };
    EpsRow eps_row(const Run& r) {
        const EntryErrors ee = entry_errors(r.itf, r.ff, r.tr, r.le.S, r.s);
        EpsRow row;
        int ins = 0, all = 0;
        for (int e = 0; e < r.itf.entry_count(); ++e) {
            const std::size_t i = static_cast<std::size_t>(e);
            const bool out = r.itf.entry_side(e) == SIDE_OUT;
            const Colour v = out ? r.s.u[i] : r.s.xu[i];
            if (v.x + v.y + v.z == 0.0) {
                continue;
            }
            all += 1;
            const double m = r.itf.measure(e);
            auto rel = [&](Colour D) {
                return std::max({D.x * m / v.x, D.y * m / v.y, D.z * m / v.z});
            };
            const double dpos = rel(ee.D_pos[i]), ddir = rel(ee.D_dir[i]);
            row.pos = std::max(row.pos, dpos);
            row.pos_mean += dpos;
            if (out) {
                row.out_dir = std::max(row.out_dir, ddir);
            } else {
                ins += 1;
                row.in_dir = std::max(row.in_dir, ddir);
                row.in_dir_mean += ddir;
            }
        }
        row.in_dir_mean /= std::max(ins, 1);
        row.pos_mean /= std::max(all, 1);
        std::printf("    D / L (6.2): lit out-entries' D_dir largest %.3e; lit in-entries' D_dir "
                    "largest %.3e, mean %.3e; D_pos largest %.3e, mean %.3e\n",
                    row.out_dir, row.in_dir, row.in_dir_mean, row.pos, row.pos_mean);
        return row;
    }

    Run run(const Scene& scene, int n, int K, int l_p, int l_d, int m, int q, int lamp_p,
            int lamp_d) {
        Run r;
        r.itf = build_interface(scene, n, K);
        const Ownership own = own_scene(scene);
        const auto cells = make_cells(scene, own);
        r.ff = field_form(r.itf, cells, l_p, l_d);
        r.tr = transport(r.itf, m, q);
        const Transport& tr = r.tr;
        r.le = lamp_end(scene, r.itf, make_cells(scene, own), cells, lamp_p, lamp_d, 0, 0);
        r.s = solve(r.itf, r.ff, tr, r.le.S, 1e-12);
        const Ledger l = ledger(r.itf, r.ff, tr, r.le, r.s);
        {
            int count = 0;
            const std::vector<Colour> ref = plain(r.itf, r.ff, tr, r.le.S, 1e-12, &count);
            double diff = 0.0, total = 0.0;
            for (std::size_t e = 0; e < ref.size(); ++e) {
                for (int ch = 0; ch < 3; ++ch) {
                    diff += std::abs(r.s.u[e][ch] - ref[e][ch]);
                    total += std::abs(ref[e][ch]);
                }
            }
            std::printf("    two-level (6.1): %d rounds against the plain iteration's %d; %d coarse "
                        "unknowns; set-up %.3f s, loop %.3f s; |u - u_plain| %.2e of the sum\n",
                        r.s.iterations, count, r.s.coarse_unknowns, r.s.setup_seconds,
                        r.s.loop_seconds, diff / total);
            expect(diff <= 1e-10 * total, "the two-level iteration equals the plain one");
        }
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
    {
        const Run r = run(scene_by_name("room", 16, 9), 4, 2, 4, 2, 4, 4, 16, 16);
        expect(eps_row(r).out_dir == 0.0,
               "an out-entry of a face in which a diffuse surface lies has D_dir 0");
    }
    run(scene_by_name("box", 16, 9), 4, 2, 4, 2, 4, 4, 16, 16);
    std::printf("the furnace, Le 1, rho 0.5: u is the reflected part, Le rho / (1 - rho)\n");
    const Scene f = scene_by_name("furnace", 16, 9);
    double last = 2.0, last_in = 1e300, last_pos = 1e300;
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
        // Every D of the furnace is 0 but for the lattices' own noise: exactly 0 for the
        // out-entries (one light each), falling with the rays elsewhere.
        const EpsRow row = eps_row(r);
        expect(row.out_dir == 0.0, "the furnace's out-entries have D_dir 0");
        expect(row.in_dir_mean < last_in && row.pos_mean < last_pos,
               "the furnace's D / L fall with the rays");
        last_in = row.in_dir_mean;
        last_pos = row.pos_mean;
    }
    return failures == 0 ? 0 : 1;
}
