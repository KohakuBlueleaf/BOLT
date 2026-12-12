// empty_table SCENE n K [OUT [s [c]]]: the empty space's table by geometry with the nodes
// of the bound c (1/2 when not given; c "off" or 0: one node a square), an s x s rule of
// sub-directions for the receiving squares (s 8 when not given), from the interface in
// OUT/SCENE/n<n>_K<K>/interface alone, written to .../empty (OUT = the build's cpp/out when
// not given or given as -).
#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <omp.h>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/empty/files.hpp"
#include "bolt/backend/interface/files.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv, {"SCENE n K [OUT [s [c]]]", 6, {}}, nullptr)) {
        return 2;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: empty_table SCENE n K [OUT [s [c]]]\n");
        return 2;
    }
    const std::string name = argv[1];
    const int n = std::stoi(argv[2]), K = std::stoi(argv[3]);
    const std::string out = argc > 4 && std::string(argv[4]) != "-" ? argv[4] : BOLT_OUT_DIR;
    const int s = argc > 5 ? std::stoi(argv[5]) : 8;
    const Real c = argc > 6 ? (std::string(argv[6]) == "off"
                                   ? Real(0.0)
                                   : static_cast<Real>(std::stod(argv[6])))
                            : Real(0.5);
    const std::string base = out + "/" + name + "/n" + std::to_string(n) + "_K" + std::to_string(K);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = read_interface(base + "/interface");
    const auto t1 = std::chrono::steady_clock::now();
    const std::clock_t cpu0 = std::clock();
    const EmptyTable t = empty_table(itf, s, c);
    const Real cpu_seconds = static_cast<Real>(std::clock() - cpu0) / CLOCKS_PER_SEC;
    const auto t2 = std::chrono::steady_clock::now();
    const std::string dir = base + "/empty";
    write_empty_table(t, itf, dir);
    // sum G + sink = 1 for every exposed out-entry.
    std::vector<Real> col(itf.entry_count(), 0.0);
    for (size_t k = 0; k < t.G.vals.size(); ++k) {
        col[t.G.cols[k]] += t.G.vals[k];
    }
    Real worst = 0.0, worst_leaf = 0.0, lost = 0.0, sink = 0.0;
    int outs = 0;
    for (int e = 0; e < itf.entry_count(); ++e) {
        const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
        if (itf.entry_side(e) != SIDE_OUT || itf.parts[p.part].shared) {
            continue;
        }
        outs += 1;
        const Real d = std::fabs(col[e] + t.sink[e] - 1.0);
        worst = std::max<Real>(worst, d);
        // Held in units of the out-entry's leaf (section 4).
        worst_leaf = std::max(worst_leaf,
                              d * std::min<Real>(1.0, p.area / itf.cell_area(itf.entry_piece(e))));
        lost = std::max<Real>(lost, t.lost[e]);
        sink += t.sink[e];
    }
    std::printf("%s n %d K %d: %d exposed out-entries, %zu values; worst |sum G + sink - 1| "
                "%.2e, worst lost %.2e, mean sink %.4f; read %.3f s, table %.3f s -> %s\n",
                name.c_str(), n, K, outs, t.G.vals.size(), worst, lost, sink / outs,
                std::chrono::duration<Real>(t1 - t0).count(),
                std::chrono::duration<Real>(t2 - t1).count(), dir.c_str());
    const EmptyTable::Counts& k = t.counts;
    std::printf("work: nodes landed %ld (%.2f an out-entry), nodes visited %ld, decision lines %ld, decision "
                "find_entry calls %ld, faces examined %ld (%.2f a node), fragment splits %ld, receiving pieces "
                "intersected %ld, sub-directions %ld; values %ld; nodes made by division %ld, at the cap %ld "
                "(weight %.4f of %d out-entries' squares)\n",
                k.directions, static_cast<Real>(k.directions) / outs, k.visits, k.decision_lines,
                k.decision_finds, k.faces_tested,
                static_cast<Real>(k.faces_tested) / static_cast<Real>(k.directions), k.splits,
                k.piece_tests, k.sub_directions, k.values, k.strata, k.at_cap,
                static_cast<Real>(k.cap_weight) / outs, outs);
    std::printf("hardware: table wall %.3f s = set-up %.3f (serial) + loop %.3f (parallel) + merge %.3f "
                "(serial); cpu %.3f s, cpu / wall %.2f on %d threads\n",
                std::chrono::duration<Real>(t2 - t1).count(), k.set_up_seconds, k.loop_seconds,
                k.merge_seconds, cpu_seconds, std::chrono::duration<Real>(t2 - t1).count() > 0.0
                    ? cpu_seconds / std::chrono::duration<Real>(t2 - t1).count() : 0.0,
                omp_get_max_threads());
    // The moments' energy: for every exposed out-entry, sum over the in-entries of M plus the sink's and
    // the lost share's moments is 0 (the integral of (y - y_o) over the entry is 0): the worst residual
    // by axis (s, t, x, y), and the worst absolute moment for scale; the stored values.
    {
        std::vector<std::array<Real, 4>> sum(static_cast<std::size_t>(itf.entry_count()), std::array<Real, 4>{});
        for (size_t kk = 0; kk < t.G.vals.size(); ++kk) {
            for (int a = 0; a < 4; ++a) {
                sum[static_cast<std::size_t>(t.G.cols[kk])][static_cast<std::size_t>(a)] += t.M[kk][static_cast<std::size_t>(a)];
            }
        }
        std::array<Real, 4> residual{}, largest{};
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) != SIDE_OUT || itf.parts[p.part].shared) {
                continue;
            }
            for (std::size_t a = 0; a < 4; ++a) {
                const Real r = sum[static_cast<std::size_t>(e)][a] + t.sink_moment[static_cast<std::size_t>(e)][a] +
                               t.lost_moment[static_cast<std::size_t>(e)][a];
                residual[a] = std::max<Real>(residual[a], std::fabs(r));
                largest[a] = std::max<Real>(largest[a], std::fabs(t.sink_moment[static_cast<std::size_t>(e)][a]));
            }
        }
        std::printf("moments: %zu values x 4 (stored values x%.1f against G); worst |sum_e M + sink + lost| by axis "
                    "s %.2e t %.2e x %.2e y %.2e (largest sink moment s %.2e t %.2e x %.2e y %.2e)\n",
                    t.M.size(), 5.0, residual[0], residual[1], residual[2], residual[3], largest[0], largest[1],
                    largest[2], largest[3]);
    }
    return worst_leaf <= numerics().check_table_sum ? 0 : 1;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
