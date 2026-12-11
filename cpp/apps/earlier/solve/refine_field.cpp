// The loop build, solve, split (docs/implementation.md 6.3): from the uniform grid, each
// round builds the interface with the splits so far, the field form, the hand-over and the
// table, the lamp end, solves and makes what the entries cannot hold; freezes the children
// at an edge and splits the leaves with r > tau = (4/3) e T^2; until a round splits nothing
// or ROUNDS rounds have split.
// Usage: refine_field [--numerics=FILE] SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d e T ROUNDS
// (writes out/splits/<STEM>.npy, the splits, and <STEM>_frozen.npy, the frozen leaves as
// (cell, face, iu, iv, level, x, y, ratio), STEM = SCENE_n<n>_K<K>_lp<l_p>_ld<l_d>_m<m>_q<q>
// _lamp<p>x<d>_env<p>x<d>_e<e>_T<T>_r<ROUNDS>; and the last round's field form, solution
// and entry errors where field_build and solve_field with --splits=out/splits/<STEM>.npy
// write them).
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/earlier/field/store.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/earlier/solve/refine.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc != 15) {
        std::fprintf(stderr,
                     "usage: %s SCENE n K l_p l_d m q lamp_p lamp_d env_p env_d e T ROUNDS\n",
                     argv[0]);
        return 2;
    }
    const int n = std::atoi(argv[2]), K = std::atoi(argv[3]);
    const int l_p = std::atoi(argv[4]), l_d = std::atoi(argv[5]);
    const int m = std::atoi(argv[6]), q = std::atoi(argv[7]);
    const int lamp_p = std::atoi(argv[8]), lamp_d = std::atoi(argv[9]);
    const int env_p = std::atoi(argv[10]), env_d = std::atoi(argv[11]);
    const std::string e_arg = argv[12], T_arg = argv[13];
    const Real e = std::atof(argv[12]), T = std::atof(argv[13]);
    const int rounds = std::atoi(argv[14]);
    const Scene scene = scene_by_name(argv[1], 16, 9);
    std::printf("refine_field %s n %d K %d l_p %d l_d %d m %d q %d lamp %dx%d env %dx%d e %s T "
                "%s ROUNDS %d: tau = (4/3) e T^2 = %.4e\n",
                scene.name.c_str(), n, K, l_p, l_d, m, q, lamp_p, lamp_d, env_p, env_d,
                e_arg.c_str(), T_arg.c_str(), rounds, (4.0 / 3.0) * e * T * T);
    const auto t0 = std::chrono::steady_clock::now();
    auto last = t0;
    const Refinement ref = refine(
        scene, n, K, l_p, l_d, m, q, lamp_p, lamp_d, env_p, env_d, e, T, rounds,
        [&](const RefineRound& r) {
            const auto now = std::chrono::steady_clock::now();
            std::printf("  round %d: %zu pieces, %d entries, F %zu values, H %zu values, solve "
                        "%d rounds; leaves split %d, frozen %d (%.1f s)\n",
                        r.round, r.pieces, r.entries, r.F_values, r.H_values, r.solve_rounds,
                        r.split, r.frozen, std::chrono::duration<Real>(now - last).count());
            last = now;
            for (std::size_t c = 0; c < r.cells.size(); ++c) {
                const RefineRound::CellRatios& x = r.cells[c];
                if (x.lit == 0) {
                    continue;
                }
                std::printf("    %-14s r over %5d lit pieces: median %.3e, 90th %.3e, largest "
                            "%.3e; above tau %d\n",
                            scene.regions[c].name.c_str(), x.lit, x.median, x.p90, x.largest,
                            x.above);
                if (x.children > 0) {
                    std::printf("    %-14s children: %d leaves, r(child) / r(parent) over %d "
                                "pieces: median %.3f, 90th %.3f (beside a coarser leaf %d: "
                                "median %.3f; the others: %.3f); frozen %d, settled %d\n",
                                "", x.children, x.judged, x.ratio_median, x.ratio_p90,
                                x.judged_coarser, x.ratio_coarser, x.ratio_level,
                                x.children_frozen, x.children_settled);
                }
            }
            std::fflush(stdout);
        });

    const std::string stem = scene.name + "_n" + std::to_string(n) + "_K" + std::to_string(K) +
                             "_lp" + std::to_string(l_p) + "_ld" + std::to_string(l_d) + "_m" +
                             std::to_string(m) + "_q" + std::to_string(q) + "_lamp" +
                             std::to_string(lamp_p) + "x" + std::to_string(lamp_d) + "_env" +
                             std::to_string(env_p) + "x" + std::to_string(env_d) + "_e" + e_arg +
                             "_T" + T_arg + "_r" + std::to_string(rounds);
    const std::string sdir = std::string(BOLT_OUT_DIR) + "/splits";
    std::filesystem::create_directories(sdir);
    const std::string file = sdir + "/" + stem + ".npy";
    write_splits(file, ref.splits);
    std::vector<Real> fr;
    for (const FrozenLeaf& f : ref.frozen) {
        const LeafSplit& l = f.leaf;
        fr.insert(fr.end(), {static_cast<Real>(l.cell), static_cast<Real>(l.face),
                             static_cast<Real>(l.iu), static_cast<Real>(l.iv),
                             static_cast<Real>(l.leaf.level), static_cast<Real>(l.leaf.x),
                             static_cast<Real>(l.leaf.y), f.ratio});
    }
    write_npy(sdir + "/" + stem + "_frozen.npy", fr, {ref.frozen.size(), 8});
    const std::string fdir =
        field_dir(BOLT_OUT_DIR, scene.name, n, K, l_p, l_d) + "_splits-" + stem;
    save_field_form(fdir, ref.ff, ref.itf.entry_count());
    const std::string dir = solve_dir(fdir, m, q, lamp_p, lamp_d, env_p, env_d);
    save_solution(dir, ref.s, ref.le);
    save_entry_errors(dir, ref.ee);
    std::printf("  %d rounds split %zu leaves, %zu frozen; last: %zu pieces, %d entries; %.1f s "
                "-> %s\n",
                ref.rounds, ref.splits.size(), ref.frozen.size(), ref.itf.pieces.size(),
                ref.itf.entry_count(),
                std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count(),
                file.c_str());
    return 0;
}
