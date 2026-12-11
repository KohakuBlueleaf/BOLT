// Check (docs/implementation.md 9, empty table), the default run: sum G + sink = 1 for
// every out-entry; reciprocity falling with q; agreement with dense deterministic lines;
// the same table for the configuration scaled, turned and moved; the interface written to
// files and read back giving the same table to the bit; the rim's unbounded samples against
// dense lines; each cell its own counts, regions given by planes, the rows for uniform
// radiance and the strata across the rim. Each section's time is printed.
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
        for (const int q : {2, 4}) {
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
        for (const int L : {4, 8, 16, 32}) {
            const Real x = compare(t4, L, 4);
            std::printf("  L %d %.3e", L, x);
            if (!(x < prev)) {
                failures += 1;
            }
            prev = x;
        }
        std::printf("\n  (B) lines 8 x 8 positions by 31 x 31 directions:");
        prev = INFINITY;
        for (const int q : {2, 4, 8}) {
            const Real x = compare(empty_table(itf, q), 8, 31);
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
    // are divided to the cap. Against dense lines (6 x 6 positions by 13 x 13
    // directions) on the outer squares of the boxes' exposed out-entries: the mean of
    // sum |G - lines| with the sink falls with q (q 2 against q 4) and is smaller with the strata than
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
                e % 27 == 0) {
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
                const std::unordered_map<int, Real> got = lines(itf, e, 6, 13, sink);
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
        // Falling with q: the table at q 2 is further from the lines than at q 4.
        const Real x_two = compare(empty_table(itf, 2, 8));
        std::printf("  q 2: %.3e\n", x_two);
        failures += x_with < x_two ? 0 : 1;
    }
    section_done("6");
    // 7. Each cell its own counts (gap: block K 4, the rest K 2, n 3): sum G + sink, reciprocity
    // falling with q, and the table of the scene scaled, turned and moved and of every cell in
    // its own frame and placed, value by value.
    std::printf("mixed counts:\n");
    {
        const Scene g = gap();
        std::vector<CellCounts> cg;
        for (const Region& r : g.regions) {
            cg.push_back(r.name == "block" ? CellCounts{0, 4} : CellCounts{0, 2});
        }
        const Interface itf = build_interface(g, 3, 2, cg);
        sums(itf, empty_table(itf, 3), "gap, block K 4, the rest K 2,");
        Real prev = INFINITY;
        for (const int q : {2, 4}) {
            const Real r = reciprocity(itf, empty_table(itf, q));
            std::printf("  gap, block K 4, the rest K 2, n 3, reciprocity q %d: %.3e\n", q, r);
            failures += r < prev ? 0 : 1;
            prev = r;
        }
        const Interface moved = build_interface(
            configs::moved(g, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}), 3, 2,
            cg);
        const TableDiff mg =
            compare_tables(empty_table(itf, 2), itf.entry_count(), empty_table(moved, 2),
                           moved.entry_count());
        std::printf("  gap mixed, scaled by 10, turned by 37 degrees, moved, q 2: %s\n",
                    mg.text().c_str());
        failures += mg.worst() <= numerics().check_same_values ? 0 : 1;
        const TableDiff pg = placed_same(g, 3, 2, cg, 2);
        std::printf("  gap mixed, every cell in its own frame and placed, q 2: %s\n",
                    pg.text().c_str());
        failures += pg.worst() <= numerics().check_same_values ? 0 : 1;
    }
    section_done("7");
    // 8. Regions that are not boxes (sphere_tight, prism, ramp, n 4 K 2): sum G + sink; the
    // table of the scene scaled, turned and moved and of every cell placed, value by value.
    std::printf("regions given by planes:\n");
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Interface a = build_interface(s, 4, 2);
        const EmptyTable ta = empty_table(a, 2);
        sums(a, ta, name);
        const Interface b = build_interface(
            configs::moved(s, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}), 4, 2);
        const EmptyTable tb = empty_table(b, 2);
        const TableDiff diff = compare_tables(ta, a.entry_count(), tb, b.entry_count());
        std::printf("  %s n 4 K 2 q 2, scaled by 10, turned by 37 degrees, moved: values %zu / %zu, %s\n",
                    name, ta.G.vals.size(), tb.G.vals.size(), diff.text().c_str());
        failures += diff.worst() <= numerics().check_same_values ? 0 : 1;
        const TableDiff pw = placed_same(s, 4, 2, {}, 2);
        std::printf("  %s n 4 K 2 q 2, every cell in its own frame and placed: %s\n", name,
                    pw.text().c_str());
        failures += pw.worst() <= numerics().check_same_values ? 0 : 1;
    }
    section_done("8");
    // 9. The rows for uniform radiance (the room, n 3, K 4, q 8): the class means of R - 1 by
    // receiving square at s 8 held under the bar; the flux between opposite faces the same at
    // s 1 and s 8 (their map takes sub-squares onto squares); at K 2 the tables at s 1 and s 8
    // the same (quadrants are bounded by the axis planes); at K 4, s 8 the mean |R - 1| falling
    // with q.
    std::printf("rows, uniform radiance (R - 1 by receiving square):\n");
    {
        const Interface itf = build_interface(scene_by_name("room", 4, 4), 3, 4);
        const Rows r1 = rows(itf, empty_table(itf, 8, 1)), r8 = rows(itf, empty_table(itf, 8, 8));
        Real worst = 0.0;
        for (int c = 0; c < 3; ++c) {
            worst = std::max<Real>(worst, std::fabs(r8.by_class[c]));
        }
        const Real opp = std::fabs(r8.opposite_flux - r1.opposite_flux) / r1.opposite_flux;
        std::printf("  room n 3 K 4 q 8: s 8 corner %+.3e edge %+.3e middle %+.3e, mean |R - 1| %.3e; "
                    "opposite faces' flux s 8 against s 1 %.2e\n",
                    r8.by_class[0], r8.by_class[1], r8.by_class[2], r8.mean_abs, opp);
        failures += worst <= numerics().check_rows_class_mean ? 0 : 1;
        failures += opp <= numerics().check_rows_same_rule ? 0 : 1;
        const Interface i2 = build_interface(scene_by_name("room", 4, 4), 3, 2);
        const TableDiff k2 = compare_tables(empty_table(i2, 8, 1), i2.entry_count(),
                                            empty_table(i2, 8, 8), i2.entry_count());
        std::printf("  room n 3 K 2 q 8: s 1 against s 8: %s\n", k2.text().c_str());
        failures += k2.worst() <= numerics().check_rows_same_rule ? 0 : 1;
        Real prev = INFINITY;
        bool falls = true;
        std::printf("  room n 3 K 4 s 8 mean |R - 1| by q:");
        for (const int q : {2, 4, 8}) {
            const Real m = rows(itf, empty_table(itf, q, 8)).mean_abs;
            std::printf(" q %d %.3e", q, m);
            falls = falls && m < prev;
            prev = m;
        }
        std::printf(" %s\n", falls ? "falling" : "NOT FALLING");
        failures += falls ? 0 : 1;
    }
    section_done("9");
    // 10. The strata across the rim, rows by position (R - 1 of the pieces in rows 0 / 1 / 2
    // from a face's edge), the room at n 6, K 4, q 8: held under the bar, smaller than
    // without the strata, and every out-entry's column plus its sink 1.
    std::printf("rows by position, strata across the rim:\n");
    {
        const Interface itf = build_interface(scene_by_name("room", 4, 4), 6, 4);
        const EmptyTable on = empty_table(itf, 8, 8), off = empty_table(itf, 8, 8, 0.0);
        const std::array<Real, 3> r1 = rows_by_position(itf, on), r0 = rows_by_position(itf, off);
        std::vector<Real> col(itf.entry_count(), 0.0);
        for (std::size_t k = 0; k < on.G.vals.size(); ++k) {
            col[on.G.cols[k]] += on.G.vals[k];
        }
        Real cworst = 0.0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) == SIDE_OUT && !itf.parts[p.part].shared) {
                cworst = std::max<Real>(cworst, std::fabs(col[e] + on.sink[e] - 1.0));
            }
        }
        Real worst = 0.0, worst_off = 0.0;
        for (int i = 0; i < 3; ++i) {
            worst = std::max<Real>(worst, std::fabs(r1[i]));
            worst_off = std::max<Real>(worst_off, std::fabs(r0[i]));
        }
        std::printf("  room n 6 K 4 q 8: with %+.3e %+.3e %+.3e, without %+.3e %+.3e %+.3e; columns "
                    "%.2e; samples divided %ld, at the cap %ld\n",
                    r1[0], r1[1], r1[2], r0[0], r0[1], r0[2], cworst, on.counts.strata_samples,
                    on.counts.at_cap);
        failures += cworst <= numerics().check_table_sum ? 0 : 1;
        failures += worst <= numerics().check_rows_position ? 0 : 1;
        failures += worst < worst_off ? 0 : 1;
    }
    section_done("10");
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
