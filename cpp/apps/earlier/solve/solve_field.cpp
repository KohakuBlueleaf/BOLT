// The solve (docs/implementation.md 6): the lamp end S by lines, then u = F H u + S from a
// scene's field form (read from the field stage's files) and its hand-over and empty
// table, with the ledger.
// Usage: solve_field SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d  (reads
// out/field/SCENE_n<n>_K<K>_lp<l_p>_ld<l_d>/, writes solve_m<m>_q<q>_lamp<p>x<d>_env<p>x<d>/
// in it). With --splits=FILE (anywhere among the arguments) the interface refined by FILE's
// leaf splits and the field form of field_build with the same option.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/earlier/solve/entry_errors.hpp"
#include "bolt/earlier/solve/solve.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const SplitsOption sp = take_splits_option(argc, argv);
    if (argc != 12) {
        std::fprintf(stderr, "usage: %s SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d [--splits=FILE]\n",
                     argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const int m = std::atoi(argv[6]), q = std::atoi(argv[7]);
    const int lamp_p = std::atoi(argv[8]), lamp_d = std::atoi(argv[9]);
    const int env_p = std::atoi(argv[10]), env_d = std::atoi(argv[11]);
    const Scene scene = scene_by_name(argv[1], 16, 9);
    const auto t0 = std::chrono::steady_clock::now();
    const std::string fdir = field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d) + sp.tag;
    const FieldForm ff = load_field_form(fdir);
    const Interface itf = build_interface(scene, n, K, {}, sp.splits);
    const auto ti = std::chrono::steady_clock::now();
    const Transport tr = transport(itf, m, q);
    const auto tt = std::chrono::steady_clock::now();
    const Ownership own = own_scene(scene);
    const auto cells = make_cells(scene, own);
    guard::reset();
    const LampEnd le = lamp_end(scene, itf, make_cells(scene, own), cells, lamp_p, lamp_d,
                                env_p, env_d);
    const auto t1 = std::chrono::steady_clock::now();
    const Solution s = solve(itf, ff, tr, le.S, numerics().solve_stop);
    const auto t2 = std::chrono::steady_clock::now();
    const EntryErrors ee = entry_errors(itf, ff, tr, le.S, s);
    const auto t3 = std::chrono::steady_clock::now();
    const std::string dir = solve_dir(fdir, m, q, lamp_p, lamp_d, env_p, env_d);
    save_solution(dir, s, le);
    save_entry_errors(dir, ee);
    const Ledger l = ledger(itf, ff, tr, le, s);
    auto secs = [](auto a, auto b) { return std::chrono::duration<Real>(b - a).count(); };
    std::printf("solve_field %s n %d K %d l_p %d l_d %d m %d q %d lamp %dx%d env %dx%d: %d "
                "entries; %ld lines of the lamps, %ld of the environment; two-level iteration: block b "
                "%d (0: a face), %d coarse unknowns, factorisation %.3e against one application "
                "of T %.3e (x8 %.3e), set-up products %.3e, a correction %.3e, %d rounds, set-up %.3f s, loop %.3f s\n",
                scene.name.c_str(), n, K, l_p, l_d, m, q, lamp_p, lamp_d, env_p, env_d,
                itf.entry_count(), le.lines, le.env_lines, s.coarse_block, s.coarse_unknowns,
                s.factor_count, s.apply_count, 8.0 * s.apply_count, s.build_count,
                s.correction_count, s.iterations,
                s.setup_seconds, s.loop_seconds);
    for (int ch = 0; ch < 3; ++ch) {
        const Real e = l.emitted[ch];
        std::printf("  channel %d: emitted %.9f + entered %.9f = lamp end (sink %.6f + "
                    "absorbed %.9f + cut %.1e + lost %.1e) + S %.9f; S = field absorbed %.9f + "
                    "sink %.6f + lost %.1e + cut %.1e; residual %.2e\n",
                    ch, e, l.entered[ch], l.lamp_sink[ch], l.lamp_absorbed[ch], l.lamp_cut[ch],
                    l.lamp_lost[ch], l.S[ch], l.absorbed[ch], l.sink[ch], l.lost[ch],
                    l.cut[ch], l.residual[ch] / (e + l.entered[ch]));
    }
    std::printf("  what an entry cannot hold (6.2), %.2f s, a cell:\n", secs(t2, t3));
    std::vector<char> lit(static_cast<std::size_t>(itf.entry_count()), 0);
    std::vector<Colour> mean(static_cast<std::size_t>(itf.entry_count()));
    for (int e = 0; e < itf.entry_count(); ++e) {
        const Colour v = itf.entry_side(e) == SIDE_OUT ? s.u[static_cast<std::size_t>(e)]
                                                       : s.xu[static_cast<std::size_t>(e)];
        lit[static_cast<std::size_t>(e)] = v.x + v.y + v.z > 0.0;
        mean[static_cast<std::size_t>(e)] = (1.0 / itf.measure(e)) * v;
    }
    print_entry_errors(itf, ee, mean, lit, 0.02);
    std::printf("  interface %.2f s (%zu pieces, %d entries); hand-over and empty table %.2f s "
                "(%zu values); lamp end %.2f s; solve %.3f s (%zu + %zu values of F); "
                "content accesses from outside cells %llu -> %s\n",
                secs(t0, ti), itf.pieces.size(), itf.entry_count(), secs(ti, tt),
                tr.H.vals.size(), secs(tt, t1), secs(t1, t2), ff.F0.vals.size(),
                ff.F1.vals.size(), static_cast<unsigned long long>(guard::outside()),
                dir.c_str());
    return guard::outside() == 0 ? 0 : 1;
}
