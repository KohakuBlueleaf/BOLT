// Check (docs/implementation.md 9, empty table), the long run (ctest label `long`): the
// sections that take minutes: mixed counts of cells, regions that are not boxes, refined
// grids, the rows for uniform radiance by receiving square and by position (the strata
// across the rim at n 8 and n 16). Each section's time is printed.
#include "empty_table_common.hpp"

using namespace empty_check;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    // 2b. Each cell its own counts: sum G + sink, reciprocity falling with q, and the table
    // of the scene scaled, turned and moved, value by value.
    std::printf("mixed counts:\n");
    {
        auto counts_for = [](const Scene& s, const std::string& special, CellCounts own,
                             CellCounts rest) {
            std::vector<CellCounts> c;
            for (const Region& r : s.regions) {
                c.push_back(r.name == special ? own : rest);
            }
            return c;
        };
        auto moved_same = [](const Scene& s, int n, int K, const std::vector<CellCounts>& c,
                             int q) -> Real {
            const Interface a = build_interface(s, n, K, c);
            const Interface b = build_interface(
                configs::moved(s, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}),
                n, K, c);
            const EmptyTable ta = empty_table(a, q), tb = empty_table(b, q);
            const long ne = a.entry_count();
            if (ne != b.entry_count() || ta.G.vals.size() != tb.G.vals.size()) {
                return INFINITY;
            }
            const auto ma = as_map(ta, ne), mb = as_map(tb, ne);
            Real worst = 0.0;
            for (const auto& [k, v] : ma) {
                const auto it = mb.find(k);
                worst = std::max<Real>(worst, std::fabs(v - (it == mb.end() ? 0.0 : it->second)));
            }
            for (int e = 0; e < ne; ++e) {
                worst = std::max<Real>(worst, std::fabs(ta.sink[e] - tb.sink[e]));
            }
            return worst;
        };
        const Scene g = gap();
        const std::vector<CellCounts> cg = counts_for(g, "block", {0, 4}, {0, 2});
        const Interface itf = build_interface(g, 3, 2, cg);
        sums(itf, empty_table(itf, 3), "gap, block K 4, the rest K 2,");
        Real prev = INFINITY;
        for (const int q : {2, 4, 8}) {
            const Real r = reciprocity(itf, empty_table(itf, q));
            std::printf("  gap, block K 4, the rest K 2, n 3, reciprocity q %d: %.3e\n", q, r);
            if (!(r < prev)) {
                failures += 1;
            }
            prev = r;
        }
        const Real mg = moved_same(g, 3, 2, cg, 4);
        std::printf("  gap mixed, scaled by 10, turned by 37 degrees, moved, q 4: worst |G - G'|, "
                    "|sink - sink'| %.2e\n", mg);
        failures += mg <= numerics().check_same_values ? 0 : 1;
        const Real pg = placed_same(g, 3, 2, cg, 4);
        std::printf("  gap mixed, every cell in its own frame and placed, q 4: worst |G - G'|, "
                    "|sink - sink'| %.2e\n", pg);
        failures += pg <= numerics().check_same_values ? 0 : 1;
        struct Mixed {
            const char* scene;
            const char* special;
            CellCounts own, rest;
        };
        const Mixed runs[] = {{"box", "box", {0, 8}, {0, 2}},
                              {"box", "box", {0, 2}, {0, 8}},
                              {"sphere", "sphere", {8, 8}, {16, 4}}};
        for (const Mixed& run : runs) {
            const Scene s = scene_by_name(run.scene, 4, 4);
            const std::vector<CellCounts> c = counts_for(s, run.special, run.own, run.rest);
            const Interface it = build_interface(s, 8, 4, c);
            char name[96];
            std::snprintf(name, sizeof(name), "%s, %s n %d K %d, the rest n %d K %d,", run.scene,
                          run.special, run.own.n, run.own.K, run.rest.n, run.rest.K);
            sums(it, empty_table(it, 2), name);
            const Real m = moved_same(s, 8, 4, c, 2);
            std::printf("  %s scaled by 10, turned by 37 degrees, moved, q 2: worst |G - G'|, "
                        "|sink - sink'| %.2e\n", name, m);
            failures += m <= numerics().check_same_values ? 0 : 1;
            const Real pm = placed_same(s, 8, 4, c, 2);
            std::printf("  %s every cell in its own frame and placed, q 2: worst |G - G'|, "
                        "|sink - sink'| %.2e\n", name, pm);
            failures += pm <= numerics().check_same_values ? 0 : 1;
        }
    }
    section_done("2b");
    // 2c. Regions that are not boxes: scenes sphere_tight, prism and ramp at n 8 and 16, sum
    // G + sink; the table of the scene scaled, turned and moved, value by value.
    std::printf("regions given by planes:\n");
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        for (const int n : {8, 16}) {
            const Interface it = build_interface(s, n, 4);
            char label[64];
            std::snprintf(label, sizeof(label), "%s n %d", name, n);
            sums(it, empty_table(it, 4), label);
        }
        const Interface a = build_interface(s, 8, 4);
        const Interface b = build_interface(
            configs::moved(s, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}), 8,
            4);
        const EmptyTable ta = empty_table(a, 4), tb = empty_table(b, 4);
        const long ne = a.entry_count();
        Real worst = INFINITY;
        if (ne == b.entry_count() && ta.G.vals.size() == tb.G.vals.size()) {
            worst = 0.0;
            const auto ma = as_map(ta, ne), mb = as_map(tb, ne);
            for (const auto& [k, v] : ma) {
                const auto it = mb.find(k);
                worst = std::max<Real>(worst, std::fabs(v - (it == mb.end() ? 0.0 : it->second)));
            }
            for (int e = 0; e < ne; ++e) {
                worst = std::max<Real>(worst, std::fabs(ta.sink[e] - tb.sink[e]));
            }
        }
        std::printf("  %s n 8 q 4, scaled by 10, turned by 37 degrees, moved: values %zu / %zu, "
                    "worst |G - G'|, |sink - sink'| %.2e\n", name, ta.G.vals.size(),
                    tb.G.vals.size(), worst);
        failures += worst <= numerics().check_same_values ? 0 : 1;
        const Real pw = placed_same(s, 8, 4, {}, 4);
        std::printf("  %s n 8 q 4, every cell in its own frame and placed: worst |G - G'|, "
                    "|sink - sink'| %.2e\n", name, pw);
        failures += pw <= numerics().check_same_values ? 0 : 1;
    }
    section_done("2c");
    // 2d. Refined grids: the interface check's hand-made refinement (the floor's top face
    // under and around a region on it split twice, the last region's face 1 split once, a
    // ceiling leaf three times) on room, box and prism: sum G + sink in the leaf's units, the
    // moved scene value by value.
    std::printf("refined grids (leaves):\n");
    for (const char* name : {"room", "box", "prism"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Interface base = build_interface(s, 8, 4);
        std::vector<LeafSplit> splits;
        int floor = -1, ceiling = -1;
        for (std::size_t r = 0; r < base.regions.size(); ++r) {
            floor = base.regions[r].name == "floor" ? static_cast<int>(r) : floor;
            ceiling = base.regions[r].name == "ceiling" ? static_cast<int>(r) : ceiling;
        }
        {
            const int fi = base.face_index(floor, 3);
            const int nu = base.face_nu[fi], nv = base.face_nv[fi];
            for (int iv = nv / 2 - 1; iv <= nv / 2 + 1; ++iv) {
                for (int iu = nu / 2 - 1; iu <= nu / 2 + 1; ++iu) {
                    splits.push_back({floor, 3, iu, iv, {0, 0, 0}});
                    for (int c = 0; c < 4; ++c) {
                        splits.push_back({floor, 3, iu, iv, {1, c % 2, c / 2}});
                    }
                }
            }
        }
        const int last = static_cast<int>(base.regions.size()) - 1;
        const int fl = base.face_index(last, 1);
        for (int iv = 0; iv < base.face_nv[fl]; ++iv) {
            for (int iu = 0; iu < base.face_nu[fl]; ++iu) {
                splits.push_back({last, 1, iu, iv, {0, 0, 0}});
            }
        }
        splits.push_back({ceiling, 2, 0, 0, {0, 0, 0}});
        splits.push_back({ceiling, 2, 0, 0, {1, 0, 0}});
        splits.push_back({ceiling, 2, 0, 0, {2, 0, 0}});
        const Interface it = build_interface(s, 8, 4, {}, splits);
        char label[64];
        std::snprintf(label, sizeof(label), "%s refined", name);
        sums(it, empty_table(it, 4), label);
        const Interface b = build_interface(
            configs::moved(s, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}), 8,
            4, {}, splits);
        const EmptyTable ta = empty_table(it, 4), tb = empty_table(b, 4);
        const long ne = it.entry_count();
        Real worst = INFINITY;
        if (ne == b.entry_count() && ta.G.vals.size() == tb.G.vals.size()) {
            worst = 0.0;
            const auto ma = as_map(ta, ne), mb = as_map(tb, ne);
            for (const auto& [k, v] : ma) {
                const auto f = mb.find(k);
                worst = std::max<Real>(worst, std::fabs(v - (f == mb.end() ? 0.0 : f->second)));
            }
            for (int e = 0; e < ne; ++e) {
                worst = std::max<Real>(worst, std::fabs(ta.sink[e] - tb.sink[e]));
            }
        }
        std::printf("  %s refined, scaled by 10, turned by 37 degrees, moved: values %zu / %zu, "
                    "worst |G - G'|, |sink - sink'| %.2e\n", name, ta.G.vals.size(),
                    tb.G.vals.size(), worst);
        failures += worst <= numerics().check_same_values ? 0 : 1;
    }
    section_done("2d");
    // 4b. The rows for uniform radiance (section 4): on room and box, n 8. At K 4, q 16 the
    // class means of R - 1 by receiving square at s 1 (the centre's square: the bias) and
    // s 8, held at s 8; the flux between opposite faces the same at s 1 and s 8 (their map
    // takes sub-squares onto squares); at K 2, q 16 the tables at s 1 and s 8 the same (the
    // same holds for every pair: quadrants are bounded by the axis planes); at K 4, s 8 the
    // mean |R - 1| falling with q.
    std::printf("rows, uniform radiance (R - 1 by receiving square):\n");
    for (const char* name : {"room", "box"}) {
        const Interface itf = build_interface(scene_by_name(name, 4, 4), 8, 4);
        const EmptyTable t1 = empty_table(itf, 16, 1), t8 = empty_table(itf, 16, 8);
        const Rows r1 = rows(itf, t1), r8 = rows(itf, t8);
        Real worst = 0.0;
        for (int c = 0; c < 3; ++c) {
            worst = std::max<Real>(worst, std::fabs(r8.by_class[c]));
        }
        const Real opp = std::fabs(r8.opposite_flux - r1.opposite_flux) / r1.opposite_flux;
        std::printf("  %-4s n 8 K 4 q 16: s 1 corner %+.3e edge %+.3e middle %+.3e, mean |R - 1| "
                    "%.3e, values %zu | s 8 corner %+.3e edge %+.3e middle %+.3e, mean |R - 1| "
                    "%.3e, values %zu; opposite faces' flux s 8 against s 1 %.2e\n",
                    name, r1.by_class[0], r1.by_class[1], r1.by_class[2], r1.mean_abs,
                    t1.G.vals.size(), r8.by_class[0], r8.by_class[1], r8.by_class[2],
                    r8.mean_abs, t8.G.vals.size(), opp);
        failures += worst <= numerics().check_rows_class_mean ? 0 : 1;
        failures += opp <= numerics().check_rows_same_rule ? 0 : 1;
        // K 2: s 1 and s 8 the same table.
        const Interface i2 = build_interface(scene_by_name(name, 4, 4), 8, 2);
        const EmptyTable a = empty_table(i2, 16, 1), b = empty_table(i2, 16, 8);
        const long n2 = i2.entry_count();
        const auto ma = as_map(a, n2), mb = as_map(b, n2);
        Real k2 = ma.size() == mb.size() ? 0.0 : INFINITY;
        for (const auto& [key, v] : ma) {
            const auto f = mb.find(key);
            k2 = std::max<Real>(k2, std::fabs(v - (f == mb.end() ? 0.0 : f->second)));
        }
        // The mean |R - 1| at s 8 falling with q.
        Real prev = INFINITY;
        bool falls = true;
        std::printf("  %-4s n 8 K 2 q 16: s 1 against s 8 values %zu / %zu, worst |G - G'| %.2e; "
                    "K 4 s 8 mean |R - 1| by q:", name, a.G.vals.size(), b.G.vals.size(), k2);
        for (const int q : {4, 8, 16}) {
            const Real m = rows(itf, empty_table(itf, q, 8)).mean_abs;
            std::printf(" q %d %.3e", q, m);
            falls = falls && m < prev;
            prev = m;
        }
        std::printf(" %s\n", falls ? "falling" : "NOT FALLING");
        failures += k2 <= numerics().check_rows_same_rule ? 0 : 1;
        failures += falls ? 0 : 1;
    }
    section_done("4b");
    // 4c. The strata across the rim (section 4), room at n 8 and n 16, K 4, q 16: the
    // rows by position (rows of pieces from a face's edge) with the strata (c 1/4, 3
    // rings), held under the bar at both counts, row 0 not growing from n 8 to n 16
    // (the fault grows with finer bins); without the strata at n 8 only (the fault's
    // size); the columns; the samples at the cap of 16 printed.
    std::printf("rows by position, strata across the rim (R - 1 of the pieces in rows "
                "0 / 1 / 2 from a face's edge):\n");
    Real row0_n8 = 0.0;
    for (const int n : {8, 16}) {
        const Interface itf = build_interface(scene_by_name("room", 4, 4), n, 4);
        const EmptyTable on = empty_table(itf, 16, 8);
        const std::array<Real, 3> r1 = rows_by_position(itf, on);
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
        Real worst = 0.0;
        for (int i = 0; i < 3; ++i) {
            worst = std::max<Real>(worst, std::fabs(r1[i]));
        }
        std::printf("  room n %2d K 4 q 16: with %+.3e %+.3e %+.3e; projections %ld, "
                    "values %zu; columns %.2e; samples divided %ld, at the cap %ld\n",
                    n, r1[0], r1[1], r1[2], on.counts.directions, on.G.vals.size(),
                    cworst, on.counts.strata_samples, on.counts.at_cap);
        if (n == 8) {
            const EmptyTable off = empty_table(itf, 16, 8, 0.0);
            const std::array<Real, 3> r0 = rows_by_position(itf, off);
            std::printf("  room n  8 K 4 q 16: without %+.3e %+.3e %+.3e; projections "
                        "%ld, values %zu\n",
                        r0[0], r0[1], r0[2], off.counts.directions, off.G.vals.size());
            row0_n8 = std::fabs(r1[0]);
        } else {
            std::printf("  row 0 from n 8 to n 16: %.3e -> %.3e\n", row0_n8,
                        std::fabs(r1[0]));
            failures += std::fabs(r1[0]) <= row0_n8 ? 0 : 1;
        }
        failures += cworst <= numerics().check_table_sum ? 0 : 1;
        failures += worst <= numerics().check_rows_position ? 0 : 1;
    }
    section_done("4c");
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}

