// scale_counts n K q m [--s=S] [--c=C] [--rings=R] [--feet] SCENE...: the work of the
// interface, the hand-over and the empty space's table as counts, scene by scene (a
// measurement, not a stage): regions, faces, pieces, entries, shared parts, cut lines;
// build_interface's face pairs tested, shared parts scanned and subtracted, grid cells
// intersected; the table's directions, faces examined, receivers kept and idle,
// fragment splits, receiving pieces intersected, values; the largest resident memory
// and the times, a footnote. --s=S: the table's s x s rule of sub-directions for the
// receiving squares (8 when not given); --c=C (or off), --rings=R: the strata across
// the rim (1/4 and 3 when not given). With --feet the floor's top face is
// refined, by builds in a loop, until no leaf holds the foot (the shared part) of more than
// one region that is not a slab of the room: a use of the leaves driven from outside.
#include <chrono>
#include <map>
#include <set>
#include <cstdio>
#include <string>
#include <sys/resource.h>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc < 6) {
        std::fprintf(stderr, "usage: scale_counts n K q m [--s=S] [--c=C] [--rings=R] "
                             "[--feet] SCENE...\n");
        return 2;
    }
    const int n = std::stoi(argv[1]), K = std::stoi(argv[2]), q = std::stoi(argv[3]);
    const int m = std::stoi(argv[4]);
    std::printf("%-13s %4s %6s %7s %8s %7s %6s | %12s %9s %9s %9s | %9s %12s %12s %12s %12s "
                "%12s %12s %13s %11s | %7s %6s %6s %7s\n",
                "scene", "R", "faces", "pieces", "entries", "shared", "cuts", "face_pairs",
                "scanned", "subtr", "gridcells", "handover", "directions", "faces_tested",
                "receivers", "idle", "splits", "splits_idle", "piece_tests", "values", "rss_MB", "t_itf", "t_hand",
                "t_table");
    int first = 5;
    int sub = 8, rings = 3;
    Real cut = 0.25;
    for (; argc > first && std::string(argv[first]).rfind("--", 0) == 0 &&
           std::string(argv[first]) != "--feet";
         ++first) {
        const std::string a = argv[first];
        if (a.rfind("--s=", 0) == 0) {
            sub = std::stoi(a.substr(4));
        } else if (a.rfind("--c=", 0) == 0) {
            cut = a.substr(4) == "off" ? Real(0.0)
                                       : static_cast<Real>(std::stod(a.substr(4)));
        } else if (a.rfind("--rings=", 0) == 0) {
            rings = std::stoi(a.substr(8));
        } else {
            std::fprintf(stderr, "scale_counts: unknown option %s\n", a.c_str());
            return 2;
        }
    }
    const bool feet = argc > first && std::string(argv[first]) == "--feet";
    first += feet ? 1 : 0;
    for (int i = first; i < argc; ++i) {
        const Scene scene = scene_by_name(argv[i], 16, 9);
        std::vector<LeafSplit> splits;
        int rounds = 0;
        if (feet) {
            // Build, find the floor's top-face leaves that hold more than one foot, split
            // them, build again.
            for (; rounds < 12; ++rounds) {
                const Interface it = build_interface(scene, n, K, {}, splits);
                int floor = -1;
                for (std::size_t r = 0; r < it.regions.size(); ++r) {
                    floor = it.regions[r].name == "floor" ? static_cast<int>(r) : floor;
                }
                std::map<std::array<int, 5>, std::set<int>> held;
                for (const PositionPiece& q : it.pieces) {
                    const Part& p = it.parts[q.part];
                    if (q.cell != floor || q.face != 3 || !p.shared) {
                        continue;
                    }
                    const std::string& other =
                        it.regions[p.cell_a == floor ? p.cell_b : p.cell_a].name;
                    if (other.rfind("wall", 0) == 0 || other == "ceiling") {
                        continue;
                    }
                    held[{q.iu, q.iv, q.leaf.level, q.leaf.x, q.leaf.y}].insert(q.part);
                }
                std::size_t before = splits.size();
                for (const auto& [k, parts] : held) {
                    if (parts.size() > 1) {
                        splits.push_back({floor, 3, k[0], k[1], {k[2], k[3], k[4]}});
                    }
                }
                if (splits.size() == before) {
                    break;
                }
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        const Interface itf = build_interface(scene, n, K, {}, splits);
        if (feet) {
            std::printf("# %s: %zu leaf splits in %d rounds\n", argv[i], splits.size(), rounds);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const Triplets h = hand_over(itf, m);
        const auto t2 = std::chrono::steady_clock::now();
        const EmptyTable t = empty_table(itf, q, sub, cut, rings);
        const auto t3 = std::chrono::steady_clock::now();
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        const auto& c = itf.counts;
        const auto& e = t.counts;
        auto s = [](auto a, auto b) { return std::chrono::duration<Real>(b - a).count(); };
        std::printf("%-13s %4zu %6d %7zu %8d %7ld %6ld | %12ld %9ld %9ld %9ld | %9zu %12ld %12ld "
                    "%12ld %12ld %12ld %12ld %13ld %11ld | %7.0f %6.2f %6.2f %7.2f\n",
                    (std::string(argv[i]) + (feet ? "+feet" : "")).c_str(), itf.regions.size(), itf.face_total(), itf.pieces.size(),
                    itf.entry_count(), c.shared, c.cut_lines, c.face_pairs, c.shared_scanned,
                    c.subtractions, c.grid_cells, h.vals.size(), e.directions, e.faces_tested,
                    e.receivers, e.receivers_idle, e.splits, e.splits_idle, e.piece_tests, e.values,
                    ru.ru_maxrss / 1024.0, s(t0, t1), s(t1, t2), s(t2, t3));
        std::printf("#   %s: strata across the rim (c %g, rings %d): samples divided "
                    "%ld, strata landed %ld, samples at the cap of 16 %ld\n",
                    argv[i], t.c, t.rings, e.strata_samples, e.strata, e.at_cap);
        std::fflush(stdout);
    }
    return 0;
}
