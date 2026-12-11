// Check (docs/implementation.md 9, empty table), the default run: sum G + sink = 1 for
// every out-entry; reciprocity falling with q; agreement with dense deterministic lines;
// the same table for the configuration scaled, turned and moved; the interface written to
// files and read back giving the same table to the bit; the rim's unbounded samples against
// dense lines. Each section's time is printed; the heavy sections are in
// empty_table_long.cpp (ctest label `long`).
#include <map>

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
        for (const Real angle : {0.0, 37.0}) {
            const Interface b = build_interface(
                configs::moved(s, 10.0, normalize({1, 2, -0.7}), angle * PI / 180.0, {3, -7, 11}),
                3, 2);
            const EmptyTable tb = empty_table(b, 4);
            const TableDiff diff =
                compare_tables(ta, a.entry_count(), tb, b.entry_count());
            std::printf("  scaled by 10, turned by %.0f degrees, moved: entries %d / %d, values "
                        "%zu / %zu, %s\n",
                        angle, a.entry_count(), b.entry_count(), ta.G.vals.size(),
                        tb.G.vals.size(), diff.text().c_str());
            failures += diff.worst() <= numerics().check_same_values ? 0 : 1;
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
    // 6. The rim's unbounded samples (section 4): in two_boxes the boxes face walls
    // parallel to them, and the outer ring's sub-squares of a box's squares have an
    // outer edge that never reaches such a wall: their landing has no bound and they
    // are divided to the cap. Against dense lines (8 x 8 positions by 25 x 25
    // directions) on the outer squares of the boxes' exposed out-entries: the mean of
    // sum |G - lines| with the sink falls with q and is smaller with the strata than
    // without them at q 4; and the flux between faces is reciprocal, F(A -> B) = F(B ->
    // A), better with the strata than without them at every floor of the flux (with the
    // earlier rule, which left those samples undivided, the asymmetry of the pairs
    // above 1e-2 of the flux was 1.2e-2 against 3.9e-3 without).
    {
        const Interface itf = build_interface(scene_by_name("two_boxes", 4, 4), 4, 4);
        const long ne = itf.entry_count();
        std::vector<int> probe;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            const std::string& name = itf.regions[p.cell].name;
            const int K = itf.K_of(p.cell), k = itf.entry_square(e);
            const bool outer =
                k % K == 0 || k % K == K - 1 || k / K == 0 || k / K == K - 1;
            if (exposed_out(itf, e) && outer && (name == "tall" || name == "short") &&
                e % 9 == 0) {
                probe.push_back(e);
            }
        }
        // The flux between faces, F(A -> B) = sum over out-entries o of A and
        // in-entries e of B of nu(o) G[e <- o]: the geometry is reciprocal, F(A -> B) =
        // F(B -> A); the worst |F(A -> B) - F(B -> A)| / (F(A -> B) + F(B -> A)) over
        // the pairs above `floor` of the total.
        auto face_asymmetry = [](const Interface& itf, const EmptyTable& t,
                                 Real floor) {
            std::map<std::pair<int, int>, Real> flux;
            Real total = 0.0;
            for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
                const PositionPiece& po = itf.pieces[itf.entry_piece(t.G.cols[k])];
                const PositionPiece& pe = itf.pieces[itf.entry_piece(t.G.rows[k])];
                const Real v = t.G.vals[k] * itf.measure(t.G.cols[k]);
                flux[{itf.face_index(po.cell, po.face),
                      itf.face_index(pe.cell, pe.face)}] += v;
                total += v;
            }
            Real worst = 0.0;
            for (const auto& [ab, f] : flux) {
                const auto it = flux.find({ab.second, ab.first});
                const Real g = it == flux.end() ? 0.0 : it->second;
                if (ab.first < ab.second && f + g > floor * total) {
                    worst = std::max<Real>(worst, std::fabs(f - g) / (f + g));
                }
            }
            return worst;
        };
        auto compare = [&](const EmptyTable& t) {
            const std::unordered_map<long, Real> m = as_map(t, ne);
            std::vector<Real> d(probe.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < static_cast<int>(probe.size()); ++i) {
                const int e = probe[i];
                Real sink = 0.0;
                const std::unordered_map<int, Real> got = lines(itf, e, 8, 25, sink);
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
        std::printf("the rim's unbounded samples (two_boxes, n 4 K 4, %zu "
                    "out-entries), mean of "
                    "sum |G - lines| with the sink:\n",
                    probe.size());
        const EmptyTable with = empty_table(itf, 4, 8);
        const EmptyTable without = empty_table(itf, 4, 8, 0.0);
        const Real x_with = compare(with), x_without = compare(without);
        std::printf("  q 4: with the strata %.3e (samples divided %ld, at the cap "
                    "%ld), without "
                    "%.3e\n",
                    x_with, with.counts.strata_samples, with.counts.at_cap, x_without);
        std::printf("  q 4 reciprocity: with %.3e without %.3e; rows mean |R - 1|: "
                    "with %.3e without "
                    "%.3e\n",
                    reciprocity(itf, with), reciprocity(itf, without),
                    rows(itf, with).mean_abs, rows(itf, without).mean_abs);
        for (const Real floor : {1e-2, 1e-3, 1e-4}) {
            std::printf("  face pairs above %.0e of the flux: worst asymmetry with "
                        "%.3e without %.3e\n",
                        floor, face_asymmetry(itf, with, floor),
                        face_asymmetry(itf, without, floor));
            failures +=
                face_asymmetry(itf, with, floor) < face_asymmetry(itf, without, floor)
                    ? 0
                    : 1;
        }
        failures += with.counts.at_cap > 0 ? 0 : 1;
        failures += x_with < x_without ? 0 : 1;
        Real prev = x_with;
        for (const int q : {8, 16}) {
            const Real x = compare(empty_table(itf, q, 8));
            std::printf("  q %d: %.3e\n", q, x);
            failures += x < prev ? 0 : 1;
            prev = x;
        }
    }
    section_done("6");
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
