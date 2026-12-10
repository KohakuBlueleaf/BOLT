// scale_counts n K q m SCENE...: the work of the interface, the hand-over and the empty
// space's table as counts, scene by scene (a measurement, not a stage): regions, faces,
// pieces, entries, shared parts, cut lines; build_interface's face pairs tested, shared parts
// scanned and subtracted, grid cells intersected; the table's directions, faces examined,
// receivers kept and idle, fragment splits, receiving pieces intersected, values; the
// largest resident memory and the times, a footnote.
#include <chrono>
#include <cstdio>
#include <string>
#include <sys/resource.h>

#include "bolt/empty/table.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: scale_counts n K q m SCENE...\n");
        return 2;
    }
    const int n = std::stoi(argv[1]), K = std::stoi(argv[2]), q = std::stoi(argv[3]);
    const int m = std::stoi(argv[4]);
    std::printf("%-8s %4s %6s %7s %8s %7s %6s | %12s %9s %9s %9s | %9s %12s %12s %12s %12s "
                "%12s %12s %13s %11s | %7s %6s %6s %7s\n",
                "scene", "R", "faces", "pieces", "entries", "shared", "cuts", "face_pairs",
                "scanned", "subtr", "gridcells", "handover", "directions", "faces_tested",
                "receivers", "idle", "splits", "splits_idle", "piece_tests", "values", "rss_MB", "t_itf", "t_hand",
                "t_table");
    for (int i = 5; i < argc; ++i) {
        const Scene scene = scene_by_name(argv[i], 16, 9);
        const auto t0 = std::chrono::steady_clock::now();
        const Interface itf = build_interface(scene, n, K);
        const auto t1 = std::chrono::steady_clock::now();
        const Triplets h = hand_over(itf, m);
        const auto t2 = std::chrono::steady_clock::now();
        const EmptyTable t = empty_table(itf, q);
        const auto t3 = std::chrono::steady_clock::now();
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        const auto& c = itf.counts;
        const auto& e = t.counts;
        auto s = [](auto a, auto b) { return std::chrono::duration<double>(b - a).count(); };
        std::printf("%-8s %4zu %6d %7zu %8d %7ld %6ld | %12ld %9ld %9ld %9ld | %9zu %12ld %12ld "
                    "%12ld %12ld %12ld %12ld %13ld %11ld | %7.0f %6.2f %6.2f %7.2f\n",
                    argv[i], itf.regions.size(), itf.face_total(), itf.pieces.size(),
                    itf.entry_count(), c.shared, c.cut_lines, c.face_pairs, c.shared_scanned,
                    c.subtractions, c.grid_cells, h.vals.size(), e.directions, e.faces_tested,
                    e.receivers, e.receivers_idle, e.splits, e.splits_idle, e.piece_tests, e.values,
                    ru.ru_maxrss / 1024.0, s(t0, t1), s(t1, t2), s(t2, t3));
        std::fflush(stdout);
    }
    return 0;
}
