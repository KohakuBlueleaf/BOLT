// Check (docs/implementation.md 9, empty table), the default run: sum G + sink = 1 for
// every out-entry; reciprocity falling with q; agreement with dense deterministic lines;
// the same table for the configuration scaled, turned and moved; the interface written to
// files and read back giving the same table to the bit. Each section's time is printed; the
// heavy sections are in empty_table_long.cpp (ctest label `long`).
#include "empty_table_common.hpp"

using namespace empty_check;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    // 1. Sums, on every configuration.
    std::printf("sum G + sink = 1:\n");
    std::vector<Scene> scenes = {gap(), configs::room(), configs::turned_box()};
    for (const Scene& s : scenes) {
        const Interface itf = build_interface(s, 4, 3);
        sums(itf, empty_table(itf, 3), s.name.c_str());
    }
    section_done("1");
    // 2. Reciprocity, falling with q.
    std::printf("reciprocity, sum |G nu - G' nu'| / sum G nu:\n");
    for (const Scene& s : {gap(), configs::room()}) {
        const Interface itf = build_interface(s, 3, 2);
        Real prev = INFINITY;
        for (const int q : {2, 4, 8}) {
            const EmptyTable t = empty_table(itf, q);
            const Real r = reciprocity(itf, t);
            std::printf("  %-8s n 3 K 2 q %d: %.3e\n", s.name.c_str(), q, r);
            if (!(r < prev)) {
                failures += 1;
            }
            prev = r;
        }
    }
    section_done("2");
    // 3. Dense lines, on every 5th exposed out-entry of the gap. (A) Lines in exactly the q
    // rule's directions, positions refined: the difference is the position partition's alone
    // and falls with the lines. (B) Lines dense in direction (an odd lattice, never a point of
    // an even q rule): the difference falls with q.
    {
        const Interface itf = build_interface(gap(), 3, 2);
        const long ne = itf.entry_count();
        std::vector<int> probe;
        for (int e = 0; e < itf.entry_count(); ++e) {
            if (exposed_out(itf, e) && e % 5 == 0) {
                probe.push_back(e);
            }
        }
        // Mean over the probed out-entries of sum |G - lines| over the column and the sink.
        auto compare = [&](const EmptyTable& t, int L, int M) {
            const std::unordered_map<long, Real> m = as_map(t, ne);
            std::vector<Real> d(probe.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < static_cast<int>(probe.size()); ++i) {
                const int e = probe[i];
                Real sink = 0.0;
                const std::unordered_map<int, Real> got = lines(itf, e, L, M, sink);
                Real x = std::fabs(sink - t.sink[e]);
                std::unordered_map<int, Real> col;
                for (const auto& [key, v] : m) {
                    if (key % ne == e) {
                        col[static_cast<int>(key / ne)] = v;
                    }
                }
                for (const auto& [row, v] : col) {
                    const auto it = got.find(row);
                    x += std::fabs(v - (it == got.end() ? 0.0 : it->second));
                }
                for (const auto& [row, v] : got) {
                    if (!col.count(row)) {
                        x += v;
                    }
                }
                d[i] = x;
            }
            Real mean = 0.0;
            for (const Real x : d) {
                mean += x / probe.size();
            }
            return mean;
        };
        std::printf("against dense lines (%zu out-entries of the gap, n 3 K 2), mean of "
                    "sum |G - lines| with the sink:\n", probe.size());
        // (A) holds the rule's own directions: the table without the strata across the
        // rim (which land some samples along other nodes; (B) holds the table with
        // them).
        const EmptyTable t4 = empty_table(itf, 4, 8, 0.0);
        Real prev = INFINITY;
        std::printf("  (A) q 4, lines in the rule's 4 x 4 directions, L x L positions:");
        for (const int L : {4, 8, 16, 32, 64}) {
            const Real x = compare(t4, L, 4);
            std::printf("  L %d %.3e", L, x);
            if (!(x < prev)) {
                failures += 1;
            }
            prev = x;
        }
        std::printf("\n  (B) lines 16 x 16 positions by 63 x 63 directions:");
        prev = INFINITY;
        for (const int q : {2, 4, 8, 16}) {
            const Real x = compare(empty_table(itf, q), 16, 63);
            std::printf("  q %d %.3e", q, x);
            if (!(x < prev)) {
                failures += 1;
            }
            prev = x;
        }
        std::printf("\n");
    }
    section_done("3");
    // 4. Invariance: scaled by 10 and moved, then also turned by 37 degrees: the same
    // entries and the same table to rounding, squares included (every frame is a face's own).
    std::printf("invariance (gap, n 3 K 2 q 4):\n");
    {
        const Scene s = gap();
        const Interface a = build_interface(s, 3, 2);
        const EmptyTable ta = empty_table(a, 4);
        const long ne = a.entry_count();
        const auto ma = as_map(ta, ne);
        for (const Real angle : {0.0, 37.0}) {
            const Interface b = build_interface(
                configs::moved(s, 10.0, normalize({1, 2, -0.7}), angle * PI / 180.0, {3, -7, 11}),
                3, 2);
            const EmptyTable tb = empty_table(b, 4);
            const auto mb = as_map(tb, ne);
            Real worst = 0.0;
            for (const auto& [k, v] : ma) {
                const auto it = mb.find(k);
                worst = std::max<Real>(worst, std::fabs(v - (it == mb.end() ? 0.0 : it->second)));
            }
            for (const auto& [k, v] : mb) {
                if (!ma.count(k)) {
                    worst = std::max<Real>(worst, v);
                }
            }
            for (int e = 0; e < std::min<long>(ne, b.entry_count()); ++e) {
                worst = std::max<Real>(worst, std::fabs(ta.sink[e] - tb.sink[e]));
            }
            std::printf("  scaled by 10, turned by %.0f degrees, moved: entries %d / %d, values "
                        "%zu / %zu, worst |G - G'| and |sink - sink'| %.2e\n",
                        angle, a.entry_count(), b.entry_count(), ta.G.vals.size(),
                        tb.G.vals.size(), worst);
            if (!(worst <= numerics().check_same_values) || a.entry_count() != b.entry_count() ||
                ta.G.vals.size() != tb.G.vals.size()) {
                failures += 1;
            }
        }
    }
    section_done("4");
    // 5. The interface written to files and read back gives the same table to the bit.
    {
        const Interface a = build_interface(gap(), 3, 2);
        const std::string dir =
            (std::filesystem::temp_directory_path() / "bolt_check_empty_round_trip").string();
        write_interface(a, "gap", 32, dir);
        const Interface b = read_interface(dir);
        std::filesystem::remove_all(dir);
        const EmptyTable ta = empty_table(a, 3), tb = empty_table(b, 3);
        const bool same = ta.G.rows == tb.G.rows && ta.G.cols == tb.G.cols &&
                          ta.G.vals == tb.G.vals && ta.sink == tb.sink;
        std::printf("files: the interface read back gives the same table: %s\n",
                    same ? "yes, to the bit" : "NO");
        failures += same ? 0 : 1;
    }
    section_done("5");
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}

