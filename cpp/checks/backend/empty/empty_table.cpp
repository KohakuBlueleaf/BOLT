// Check (docs/implementation.md 9, empty table): sum G + sink = 1 to 1e-12 for every
// out-entry; reciprocity G[j <- i] nu_i = G[i' <- j'] nu_j for the reversed entries, to the q
// rule's own error, falling as q grows; agreement with dense deterministic lines (a plain ray
// against the regions' faces), the difference falling with the lines and with q; the same
// table, entry by entry, for the configuration scaled by 10, turned by 37 degrees and moved
// (every square is named in a face's own frame).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <unordered_map>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/backend/interface/files.hpp"
#include <filesystem>
#include "common/configs.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    // Two slabs facing each other and a turned box floating between them (occlusion, planes
    // not parallel), plus a third slab at right angles.
    Scene gap() {
        Scene s;
        s.name = "gap";
        s.regions.push_back(configs::span("floor", {0, 0, 0}, {2, 0.2, 2}));
        s.regions.push_back(configs::span("ceiling", {0, 1.8, 0}, {2, 2, 2}));
        s.regions.push_back(configs::span("side", {-0.2, 0.2, 0}, {0, 1.8, 2}));
        s.regions.push_back(configs::box("block", {1.0, 0.9, 0.9}, {0.35, 0.25, 0.5}, 0.35));
        return s;
    }

    std::unordered_map<long, Real> as_map(const EmptyTable& t, long ne) {
        std::unordered_map<long, Real> m;
        for (size_t k = 0; k < t.G.vals.size(); ++k) {
            m[static_cast<long>(t.G.rows[k]) * ne + t.G.cols[k]] += t.G.vals[k];
        }
        return m;
    }

    // The scene's table with every cell in its own frame and its own rigid placement
    // (configs::placed_cells) against the scene's: the assembly from the placements and the
    // geometry alone gives the same table. Worst |G - G'|, |sink - sink'| (INFINITY: the
    // structure differs).
    Real placed_same(const Scene& s, int n, int K, const std::vector<CellCounts>& c, int q) {
        const std::vector<AssemblyCell> world = assembly_cells(s, n, K, c);
        const Interface a = build_interface(world);
        const Interface b = build_interface(configs::placed_cells(world));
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
    }

    bool exposed_out(const Interface& itf, int e) {
        return itf.entry_side(e) == SIDE_OUT &&
               !itf.parts[itf.pieces[itf.entry_piece(e)].part].shared;
    }

    // sum G + sink for every exposed out-entry.
    void sums(const Interface& itf, const EmptyTable& t, const char* name) {
        std::vector<Real> col(itf.entry_count(), 0.0);
        for (size_t k = 0; k < t.G.vals.size(); ++k) {
            col[t.G.cols[k]] += t.G.vals[k];
        }
        // |sum G + sink - 1| of an out-entry, and the same in units of its leaf's area
        // (rounding scales with the face's coordinates, so a piece far smaller than its
        // grid cell carries a larger share of it): the second is the criterion.
        Real worst = 0.0, worst_cell = 0.0, lost = 0.0, sink = 0.0;
        int count = 0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            if (!exposed_out(itf, e)) {
                continue;
            }
            count += 1;
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            const Real cell = itf.leaf_area(itf.entry_piece(e));
            const Real d = std::fabs(col[e] + t.sink[e] - 1.0);
            worst = std::max<Real>(worst, d);
            worst_cell = std::max<Real>(worst_cell, d * std::min<Real>(1.0, p.area / cell));
            lost = std::max<Real>(lost, t.lost[e]);
            sink += t.sink[e];
        }
        std::printf("  %-8s q %d: %d out-entries, %zu values; worst |sum G + sink - 1| %.2e, "
                    "worst lost %.2e, mean sink %.4f\n",
                    name, t.q, count, t.G.vals.size(), worst, lost, sink / count);
        if (worst > numerics().check_table_sum) {
            std::printf("    in units of the out-entry's leaf: worst %.2e\n", worst_cell);
        }
        if (!(worst_cell <= numerics().check_table_sum)) {
            failures += 1;
        }
    }

    // The reversed entry: the same piece, the other side, the mirrored square.
    int reversed(const Interface& itf, int e) {
        return itf.entry(itf.entry_piece(e), 1 - itf.entry_side(e),
                         reversed_square(itf.entry_square(e),
                                         itf.K_of(itf.pieces[itf.entry_piece(e)].cell)));
    }

    // The rows for uniform radiance (section 4, "The table has two identities"): R[e] =
    // sum_o G[e <- o] measure(o) / measure(e) over the in-entries of exposed parts that
    // receive; by the receiving square's class (0 corner, 1 edge, 2 middle) the
    // measure-weighted mean of R - 1, over all of them the measure-weighted mean |R - 1|, and
    // the flux arriving from faces whose normal is opposite the receiving one.
    struct Rows {
        Real by_class[3] = {0.0, 0.0, 0.0};
        Real mean_abs = 0.0;
        Real opposite_flux = 0.0;
    };
    Rows rows(const Interface& itf, const EmptyTable& t) {
        const int ne = itf.entry_count();
        std::vector<Real> arrive(ne, 0.0);
        Rows r;
        for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
            const int e = t.G.rows[k], o = t.G.cols[k];
            const Real flux = t.G.vals[k] * itf.measure(o);
            arrive[e] += flux;
            const PositionPiece& pe = itf.pieces[itf.entry_piece(e)];
            const PositionPiece& po = itf.pieces[itf.entry_piece(o)];
            if (dot(itf.regions[pe.cell].face(pe.face).normal,
                    itf.regions[po.cell].face(po.face).normal) < -0.5) {
                r.opposite_flux += flux;
            }
        }
        Real w[3] = {0.0, 0.0, 0.0}, total = 0.0;
        for (int e = 0; e < ne; ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) != SIDE_IN || itf.parts[p.part].shared || arrive[e] == 0.0) {
                continue;
            }
            const int K = itf.K_of(p.cell), k = itf.entry_square(e);
            const bool eu = k % K == 0 || k % K == K - 1, ev = k / K == 0 || k / K == K - 1;
            const int c = eu && ev ? 0 : (eu || ev ? 1 : 2);
            const Real nu = itf.measure(e);
            const Real d = arrive[e] / nu - 1.0;
            r.by_class[c] += nu * d;
            w[c] += nu;
            r.mean_abs += nu * std::fabs(d);
            total += nu;
        }
        for (int c = 0; c < 3; ++c) {
            r.by_class[c] = w[c] > 0.0 ? r.by_class[c] / w[c] : 0.0;
        }
        r.mean_abs /= total;
        return r;
    }

    // The rows by position (section 4): a piece's R summed over its squares (the
    // arriving flux over the piece's area x pi), measure-weighted mean of R - 1 by row
    // of pieces from the nearest edge of the piece's face (rows 0, 1, 2), over the
    // exposed pieces that receive.
    std::array<Real, 3> rows_by_position(const Interface& itf, const EmptyTable& t) {
        std::vector<Real> arrive(itf.pieces.size(), 0.0);
        for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
            arrive[itf.entry_piece(t.G.rows[k])] +=
                t.G.vals[k] * itf.measure(t.G.cols[k]);
        }
        std::array<Real, 3> dev{0.0, 0.0, 0.0}, w{0.0, 0.0, 0.0};
        for (std::size_t p = 0; p < itf.pieces.size(); ++p) {
            const PositionPiece& r = itf.pieces[p];
            if (itf.parts[r.part].shared || arrive[p] == 0.0) {
                continue;
            }
            const int fi = itf.face_index(r.cell, r.face);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            const int row = std::min({r.iu, nu - 1 - r.iu, r.iv, nv - 1 - r.iv});
            if (row > 2) {
                continue;
            }
            const Real mu = r.area * PI;
            dev[row] += arrive[p] - mu;
            w[row] += mu;
        }
        for (int i = 0; i < 3; ++i) {
            dev[i] = w[i] > 0.0 ? dev[i] / w[i] : 0.0;
        }
        return dev;
    }

    Real reciprocity(const Interface& itf, const EmptyTable& t) {
        const long ne = itf.entry_count();
        const std::unordered_map<long, Real> m = as_map(t, ne);
        Real diff = 0.0, total = 0.0;
        for (const auto& [key, v] : m) {
            const int row = static_cast<int>(key / ne), col = static_cast<int>(key % ne);
            const int rrow = reversed(itf, col), rcol = reversed(itf, row);
            const auto it = m.find(static_cast<long>(rrow) * ne + rcol);
            const Real back = it == m.end() ? 0.0 : it->second;
            diff += std::fabs(v * itf.measure(col) - back * itf.measure(rcol));
            total += v * itf.measure(col);
        }
        return diff / total;
    }

    // Dense lines from one out-entry: an L x L lattice over the piece (kept where it lies in
    // the piece) by an M x M lattice of square points (M odd, so no line direction is a
    // point of an even q rule); each a plain ray against the faces of the other regions, the
    // nearest hit binned by find_entry.
    std::unordered_map<int, Real> lines(const Interface& itf, int e, int L, int M,
                                          Real& sink) {
        std::unordered_map<int, Real> out;
        sink = 0.0;
        const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
        const PlaneCoords pe = itf.plane(p.cell, p.face);
        const Frame frame = itf.regions[p.cell].face(p.face).frame();
        const int K = itf.K_of(p.cell), k = itf.entry_square(e);
        Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
        for (const Polygon& poly : p.polygons) {
            Vec2 a, b;
            bounds(poly, a, b);
            lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
            hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
        }
        std::vector<Vec3> starts;
        for (int j = 0; j < L; ++j) {
            for (int i = 0; i < L; ++i) {
                const Vec2 st{lo.x + (i + 0.5) / L * (hi.x - lo.x), lo.y + (j + 0.5) / L * (hi.y - lo.y)};
                bool in = false;
                for (const Polygon& poly : p.polygons) {
                    in = in || inside_margin(poly, st) > 0.0;
                }
                if (in) {
                    starts.push_back(pe.point(st));
                }
            }
        }
        const Real w = 1.0 / (static_cast<Real>(starts.size()) * M * M);
        const int R = static_cast<int>(itf.regions.size());
        for (int b = 0; b < M; ++b) {
            for (int a = 0; a < M; ++a) {
                const Vec3 d = face_square_direction(
                    frame, {(k % K + (a + 0.5) / M) / K, (k / K + (b + 0.5) / M) / K}, true);
                for (const Vec3 x : starts) {
                    Real best = INFINITY;
                    int bc = -1, bf = -1;
                    for (int c = 0; c < R; ++c) {
                        if (c == p.cell) {
                            continue;
                        }
                        for (int f = 0; f < itf.face_count(c); ++f) {
                            const RegionFace rf = itf.regions[c].face(f);
                            const Real dn = dot(d, rf.normal);
                            if (!(dn < 0.0)) {
                                continue;
                            }
                            const Real tt = dot(rf.origin - x, rf.normal) / dn;
                            if (!(tt > 0.0) || tt >= best) {
                                continue;
                            }
                            const Vec2 st = itf.plane(c, f).coords(x + tt * d);
                            if (st.x >= 0 && st.x <= 1 && st.y >= 0 && st.y <= 1) {
                                best = tt;
                                bc = c;
                                bf = f;
                            }
                        }
                    }
                    if (bc < 0) {
                        sink += w;
                        continue;
                    }
                    const int hit = find_entry_at(itf, bc, bf, x + best * d, d);
                    if (hit >= 0) {
                        out[hit] += w;
                    }
                }
            }
        }
        return out;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    // 1. Sums, on every configuration.
    std::printf("sum G + sink = 1:\n");
    std::vector<Scene> scenes = {gap(), configs::room(), configs::turned_box()};
    for (const Scene& s : scenes) {
        const Interface itf = build_interface(s, 4, 3);
        sums(itf, empty_table(itf, 3), s.name.c_str());
    }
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
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
