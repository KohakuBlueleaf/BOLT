// The solve (docs/implementation.md 6): y0, u, x0, xu from a scene's field form (read from
// the field stage's files) and its hand-over and empty table, with the ledger.
// Usage: solve_field SCENE n K l_p l_d m q  (reads out/field/SCENE_n<n>_K<K>_lp<l_p>_ld<l_d>/,
// writes solve_m<m>_q<q>/ in it).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/field/store.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/solve/solve.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc != 8) {
        std::fprintf(stderr, "usage: %s SCENE n K l_p l_d m q\n", argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const int m = std::atoi(argv[6]), q = std::atoi(argv[7]);
    const Scene scene = scene_by_name(argv[1], 16, 9);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string fdir = field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d);
    const FieldForm ff = load_field_form(fdir);
    const Interface itf = build_interface(scene, n, K);
    const auto ti = std::chrono::steady_clock::now();
    const Transport tr = transport(itf, m, q);
    const auto t1 = std::chrono::steady_clock::now();
    const Solution s = solve(itf, ff, tr, 1e-12);
    const auto t2 = std::chrono::steady_clock::now();
    const std::string dir = solve_dir(fdir, m, q);
    save_solution(dir, s);
    const Ledger l = ledger(itf, ff, tr, s);
    auto secs = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
    std::printf("solve_field %s n %d K %d l_p %d l_d %d m %d q %d: %d entries; iterations y0 "
                "%d, u %d\n",
                scene.name.c_str(), n, K, l_p, l_d, m, q, itf.entry_count(), s.iterations_y0,
                s.iterations_u);
    for (int ch = 0; ch < 3; ++ch) {
        const double e = l.emitted[ch];
        std::printf("  channel %d: emitted %.9f = absorbed %.9f + sink %.9f + lost %.3e + cut "
                    "%.3e; residual %.3e of the emitted\n",
                    ch, e, l.absorbed[ch], l.sink[ch], l.lost[ch], l.cut[ch],
                    l.residual[ch] / e);
    }
    std::printf("  interface %.2f s (%zu pieces, %d entries); hand-over and empty table %.2f s "
                "(%zu values); solve %.3f s (%zu + %zu values of F) -> %s\n",
                secs(t0, ti), itf.pieces.size(), itf.entry_count(), secs(ti, t1),
                tr.H.vals.size(), secs(t1, t2), ff.F0.vals.size(), ff.F1.vals.size(),
                dir.c_str());
    return 0;
}
