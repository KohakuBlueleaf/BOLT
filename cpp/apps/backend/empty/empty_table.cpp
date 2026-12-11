// empty_table SCENE n K q [OUT [s [c [rings]]]]: the empty space's table by geometry
// with a q x q rule, an s x s rule of sub-directions for the receiving squares (s 8
// when not given) and the strata across the rim (c 1/4 and 3 rings when not given;
// c "off" or 0: none), from the interface in OUT/SCENE/n<n>_K<K>/interface alone,
// written to .../empty_q<q> (OUT = the build's cpp/out when not given or given as -).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/backend/empty/files.hpp"
#include "bolt/backend/interface/files.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc < 5) {
        std::fprintf(stderr, "usage: empty_table SCENE n K q [OUT [s [c [rings]]]]\n");
        return 2;
    }
    const std::string name = argv[1];
    const int n = std::stoi(argv[2]), K = std::stoi(argv[3]), q = std::stoi(argv[4]);
    const std::string out = argc > 5 && std::string(argv[5]) != "-" ? argv[5] : BOLT_OUT_DIR;
    const int s = argc > 6 ? std::stoi(argv[6]) : 8;
    const Real c = argc > 7 ? (std::string(argv[7]) == "off"
                                   ? Real(0.0)
                                   : static_cast<Real>(std::stod(argv[7])))
                            : Real(0.25);
    const int rings = argc > 8 ? std::stoi(argv[8]) : 3;
    const std::string base = out + "/" + name + "/n" + std::to_string(n) + "_K" + std::to_string(K);
    const auto t0 = std::chrono::steady_clock::now();
    const Interface itf = read_interface(base + "/interface");
    const auto t1 = std::chrono::steady_clock::now();
    const EmptyTable t = empty_table(itf, q, s, c, rings);
    const auto t2 = std::chrono::steady_clock::now();
    const std::string dir = base + "/empty_q" + std::to_string(q);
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
                              d * std::min<Real>(1.0, p.area / itf.leaf_area(itf.entry_piece(e))));
        lost = std::max<Real>(lost, t.lost[e]);
        sink += t.sink[e];
    }
    std::printf("%s n %d K %d q %d: %d exposed out-entries, %zu values; worst |sum G + sink - 1| "
                "%.2e, worst lost %.2e, mean sink %.4f; read %.3f s, table %.3f s -> %s\n",
                name.c_str(), n, K, q, outs, t.G.vals.size(), worst, lost, sink / outs,
                std::chrono::duration<Real>(t1 - t0).count(),
                std::chrono::duration<Real>(t2 - t1).count(), dir.c_str());
    return worst_leaf <= numerics().check_table_sum ? 0 : 1;
}
