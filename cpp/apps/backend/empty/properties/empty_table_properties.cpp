// Property: the empty space's table (docs/implementation.md 4, the table by nodes). The table G[e <- o] says, for
// each out-entry o of an exposed part, the share of its flux that lands on each in-entry e, and the sink. Each line
// below says the configuration, what was measured, the theoretical value and the error; nothing is judged.
//   - the column of every exposed out-entry plus its sink is 1 (energy: nothing is made or lost);
//   - the weighted reciprocity of the geometry, sum |G nu - G' nu'| / sum G nu, is 0, and the table's own value falls
//     as the nodes are refined (the parameter c of empty_table(itf, s, c): a node is divided until the landing of
//     its centroid moves by at most c of a receiving piece; c = 1, 1/2, 1/4, 1/8);
//   - against dense deterministic lines from the same out-entries: along the table's own landing direction of each
//     square the difference is 0 as the positions are refined; against lines in 16 other mid-point directions it is
//     the difference of two different angular rules, not zero; against lines dense in direction it is the table's
//     angular error at each c;
//   - the table of the configuration scaled by 10, turned by 37 degrees and moved is the same table;
//   - for uniform radiance L = 1 on the exposed parts every receiving square gets R = 1.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../common/configs.hpp"
#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    // Two slabs facing each other and a turned box floating between them (occlusion, planes
    // not parallel), plus a third slab at right angles.
    inline Scene gap() {
        Scene s;
        s.name = "gap";
        s.regions.push_back(configs::span("floor", {0, 0, 0}, {2, 0.2, 2}));
        s.regions.push_back(configs::span("ceiling", {0, 1.8, 0}, {2, 2, 2}));
        s.regions.push_back(configs::span("side", {-0.2, 0.2, 0}, {0, 1.8, 2}));
        s.regions.push_back(configs::box("block", {1.0, 0.9, 0.9}, {0.35, 0.25, 0.5}, 0.35));
        return s;
    }

    inline std::unordered_map<long, Real> as_map(const EmptyTable& t, long ne) {
        std::unordered_map<long, Real> m;
        for (size_t k = 0; k < t.G.vals.size(); ++k) {
            m[static_cast<long>(t.G.rows[k]) * ne + t.G.cols[k]] += t.G.vals[k];
        }
        return m;
    }

    // Two tables of the same configuration compared entry by entry. A value stored in
    // one table and not in the other is compared with 0 (its difference is its own
    // magnitude: a sliver of rounding size may be stored in one and not in the other):
    // `matched` is the worst |G - G'| over the values stored in both and
    // |sink - sink'|, `unmatched` the count of the others and `largest` the largest of
    // them, at (`row`, `col`). A different count of entries is a different structure
    // (INFINITY).
    struct TableDiff {
        Real matched = 0.0, largest = 0.0;
        long unmatched = 0, row = -1, col = -1;
        bool same_entries = true;

        Real worst() const { return same_entries ? std::max<Real>(matched, largest) : Real(INFINITY); }

        // "worst |G - G'|, |sink - sink'|" and its numbers, for a printed row.
        std::string text() const {
            char b[200];
            std::snprintf(b, sizeof(b),
                          "worst |G - G'|, |sink - sink'| %.2e (values in both); "
                          "unmatched %ld, largest %.2e",
                          static_cast<double>(same_entries ? matched : Real(INFINITY)), unmatched,
                          static_cast<double>(largest));
            return b;
        }
    };

    inline TableDiff compare_tables(const EmptyTable& ta, long ne_a, const EmptyTable& tb, long ne_b) {
        TableDiff d;
        if (ne_a != ne_b) {
            d.same_entries = false;
            return d;
        }
        const auto ma = as_map(ta, ne_a), mb = as_map(tb, ne_b);
        auto lone = [&](long key, Real v) {
            d.unmatched += 1;
            if (std::fabs(v) > d.largest) {
                d.largest = std::fabs(v);
                d.row = key / ne_a;
                d.col = key % ne_a;
            }
        };
        for (const auto& [k, v] : ma) {
            const auto it = mb.find(k);
            if (it == mb.end()) {
                lone(k, v);
            } else {
                d.matched = std::max<Real>(d.matched, std::fabs(v - it->second));
            }
        }
        for (const auto& [k, v] : mb) {
            if (!ma.count(k)) {
                lone(k, v);
            }
        }
        for (long e = 0; e < ne_a; ++e) {
            d.matched = std::max<Real>(d.matched, std::fabs(ta.sink[e] - tb.sink[e]));
        }
        return d;
    }

    // The scene's table with every cell in its own frame and its own rigid placement
    // (configs::placed_cells) against the scene's: the assembly from the placements and
    // the geometry alone gives the same table.
    inline TableDiff placed_same(const Scene& s, int n, int K, const std::vector<CellCounts>& c) {
        const std::vector<AssemblyCell> world = assembly_cells(s, n, K, c);
        const Interface a = build_interface(world);
        const Interface b = build_interface(configs::placed_cells(world));
        return compare_tables(empty_table(a), a.entry_count(), empty_table(b), b.entry_count());
    }

    inline bool exposed_out(const Interface& itf, int e) {
        return itf.entry_side(e) == SIDE_OUT && !itf.parts[itf.pieces[itf.entry_piece(e)].part].shared;
    }

    // The reversed entry: the same piece, the other side, the mirrored square.
    inline int reversed(const Interface& itf, int e) {
        return itf.entry(itf.entry_piece(e), 1 - itf.entry_side(e),
                         reversed_square(itf.entry_square(e), itf.K_of(itf.pieces[itf.entry_piece(e)].cell)));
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
    inline Rows rows(const Interface& itf, const EmptyTable& t) {
        const int ne = itf.entry_count();
        std::vector<Real> arrive(ne, 0.0);
        Rows r;
        for (std::size_t k = 0; k < t.G.vals.size(); ++k) {
            const int e = t.G.rows[k], o = t.G.cols[k];
            const Real flux = t.G.vals[k] * itf.measure(o);
            arrive[e] += flux;
            const PositionPiece& pe = itf.pieces[itf.entry_piece(e)];
            const PositionPiece& po = itf.pieces[itf.entry_piece(o)];
            if (dot(itf.regions[pe.cell].face(pe.face).normal, itf.regions[po.cell].face(po.face).normal) < -0.5) {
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

    inline Real reciprocity(const Interface& itf, const EmptyTable& t) {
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

    // The two angular rules of the lines.
    //   mid_points: an M x M lattice of the square's points (M odd, so no line direction is a point of an even q
    //               rule), 1 / M^2 of the flux each; the hit is binned by in-entry.
    //   leaf: the one direction at which the table lands the square: the leaf point of the square's one node at
    //               c = 0 and K = 2 (table.cpp, the nodes of a square), the square's centre carried to the radius
    //               of the mean d_n of the square; the hit is binned by receiving piece, because the table's
    //               sub-directions redistribute the landed share over the squares of the receiving piece.
    enum class Angles { mid_points, leaf };

    // The leaf point of square k at c = 0 for K = 2: each square is a quadrant of the square of directions, and
    // the mean d_n of a quadrant of the square of directions (d_n = sqrt(1 - rho^2), rho = max(|a|, |b|), a and b
    // the square's coordinates on [-1, 1]) is 2 / 3.
    inline Vec2 leaf_point(int k, int K) {
        if (K != 2) {
            throw std::logic_error("leaf_point is written for K = 2");
        }
        const Vec2 centre{Real((k % K + 0.5) / K), Real((k / K + 0.5) / K)};
        const Vec2 dc = square_to_disc(centre);
        const Real lc = std::sqrt(dot(dc, dc));
        const Real rho = std::sqrt(1.0 - (2.0 / 3.0) * (2.0 / 3.0));
        return disc_to_square((rho / lc) * dc);
    }

    // Dense lines from one out-entry: an L x L lattice over the piece (kept where it lies in
    // the piece) by the directions of `angles` (M x M of them for mid_points); each a plain ray against the
    // faces of the other regions, the nearest hit binned by find_entry (by its piece for leaf).
    std::unordered_map<int, Real> lines(const Interface& itf, int e, int L, Angles angles, int M, Real& sink) {
        std::unordered_map<int, Real> out;
        sink = 0.0;
        const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
        const PlaneCoords pe = itf.plane(p.cell, p.face);
        const Frame frame = itf.regions[p.cell].face(p.face).frame();
        const int K = itf.K_of(p.cell), k = itf.entry_square(e);
        if (angles == Angles::leaf) {
            M = 1;
        }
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
                const Vec3 d = angles == Angles::leaf
                                   ? face_square_direction(frame, leaf_point(k, K), true)
                                   : face_square_direction(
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
                        out[angles == Angles::leaf ? itf.entry_piece(hit) : hit] += w;
                    }
                }
            }
        }
        return out;
    }


    const char* const MOTION = "scaled by 10, turned by 37 degrees about (1, 2, -0.7), moved by (3, -7, 11)";

    std::string grid(const std::string& name, int n, int K) {
        return name + ", n " + std::to_string(n) + " K " + std::to_string(K);
    }

    // sum G + sink of every exposed out-entry: the worst deviation from 1 (in units of the out-entry's leaf too),
    // the worst lost share, the mean sink.
    void column_sums(const Interface& itf, const EmptyTable& t, const std::string& condition) {
        std::vector<Real> col(itf.entry_count(), 0.0);
        for (size_t k = 0; k < t.G.vals.size(); ++k) {
            col[t.G.cols[k]] += t.G.vals[k];
        }
        Real worst = 0.0, worst_cell = 0.0, lost = 0.0, sink = 0.0;
        int count = 0;
        for (int e = 0; e < itf.entry_count(); ++e) {
            if (!exposed_out(itf, e)) {
                continue;
            }
            count += 1;
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            const Real cell = itf.cell_area(itf.entry_piece(e));
            const Real d = std::fabs(col[e] + t.sink[e] - 1.0);
            worst = std::max<Real>(worst, d);
            worst_cell = std::max<Real>(worst_cell, d * std::min<Real>(1.0, p.area / cell));
            lost = std::max<Real>(lost, t.lost[e]);
            sink += t.sink[e];
        }
        property_line("the column of every exposed out-entry plus its sink is 1", condition,
                      std::to_string(count) + " out-entries, " + num(static_cast<double>(t.G.vals.size())) +
                          " values; worst |sum G + sink - 1| " + sci(worst) + " (" + sci(worst_cell) +
                          " in units of the out-entry's leaf), worst lost share " + sci(lost) + ", mean sink " +
                          num(sink / count),
                      "1", sci(worst));
    }

    // The mean over the probed out-entries of sum |G - lines| over the column and the sink; for the leaf rule both
    // sides are first merged over the directions by receiving piece.
    Real against_lines(const Interface& itf, const EmptyTable& t, const std::vector<int>& probe, int L, Angles angles,
                       int M) {
        const long ne = itf.entry_count();
        const std::unordered_map<long, Real> m = as_map(t, ne);
        std::vector<Real> d(probe.size(), 0.0);
#pragma omp parallel for schedule(dynamic)
        for (int i = 0; i < static_cast<int>(probe.size()); ++i) {
            const int e = probe[i];
            Real sink = 0.0;
            const std::unordered_map<int, Real> got = lines(itf, e, L, angles, M, sink);
            Real x = std::fabs(sink - t.sink[e]);
            std::unordered_map<int, Real> col;
            for (const auto& [key, v] : m) {
                if (key % ne == e) {
                    const int row = static_cast<int>(key / ne);
                    col[angles == Angles::leaf ? itf.entry_piece(row) : row] += v;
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
            mean += x / static_cast<Real>(probe.size());
        }
        return mean;
    }

    std::string nodes_text(const EmptyTable& t) {
        const auto& w = t.counts;
        return "nodes " + num(static_cast<double>(w.directions)) + ", sub-directions " +
               num(static_cast<double>(w.sub_directions)) + ", " + num(static_cast<double>(w.at_cap)) +
               " nodes at the cap (weight " + num(static_cast<double>(w.cap_weight)) + ")";
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const std::vector<Real> refine = {1.0, 0.5, 0.25, 0.125};

    // 1. The column plus the sink, on every configuration.
    for (const Scene& s : {gap(), configs::room(), configs::turned_box()}) {
        const Interface itf = build_interface(s, 4, 3);
        column_sums(itf, empty_table(itf), grid(s.name, 4, 3) + ", empty_table(s 8, c 0.5)");
    }
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Interface itf = build_interface(scene_by_name(name, 4, 4), 4, 2);
        column_sums(itf, empty_table(itf), grid(name, 4, 2) + ", regions given by planes, empty_table(s 8, c 0.5)");
    }

    // 2. The weighted reciprocity, and the parameter that refines the table: c.
    for (const Scene& s : {gap(), configs::room()}) {
        const Interface itf = build_interface(s, 3, 2);
        for (const Real c : refine) {
            const EmptyTable t = empty_table(itf, 8, c);
            property_line("weighted reciprocity sum |G nu - G' nu'| / sum G nu of the table",
                          grid(s.name, 3, 2) + ", empty_table(s 8, c " + num(c) + ")",
                          "reciprocity " + sci(reciprocity(itf, t)) + "; " + nodes_text(t), "0",
                          sci(reciprocity(itf, t)));
        }
    }

    // 3. Dense deterministic lines, on every 5th exposed out-entry of the gap. Two measurements of two different
    // quantities, kept apart:
    // (A) The table's one landing a square against lines landed in 16 mid-point directions of the square (L x L
    // positions by 4 x 4 directions): the difference of two fixed, different angular rules. The table lands each
    // square once, at its leaf point (c = 0), and its sub-directions only redistribute the receiving directions;
    // the lines land 16 other directions. Refining the positions has no reason to bring them together: shown for
    // the record.
    // (B) The table's one landing a square against lines along that very direction, the leaf point of each square
    // (L x L positions), both sides merged over the directions by receiving piece, the sink included: the
    // position partition's difference alone, which falls as the positions are refined.
    // (C) Lines dense in direction (8 x 8 positions by 31 x 31 directions, an odd lattice): the difference
    // against the table at each c.
    {
        const Interface itf = build_interface(gap(), 3, 2);
        std::vector<int> probe;
        for (int e = 0; e < itf.entry_count(); ++e) {
            if (exposed_out(itf, e) && e % 5 == 0) {
                probe.push_back(e);
            }
        }
        const EmptyTable t_c0 = empty_table(itf, 8, 0.0);
        for (const int L : {4, 8, 16, 32}) {
            const Real x = against_lines(itf, t_c0, probe, L, Angles::mid_points, 4);
            property_line("the table's one landing a square against lines in 16 mid-point directions of the "
                          "square, positions refined: mean of sum |G - lines| with the sink (the difference of two "
                          "different angular rules)",
                          "gap, n 3 K 2, " + std::to_string(probe.size()) +
                              " out-entries, empty_table(s 8, c 0), lines " + std::to_string(L) + " x " +
                              std::to_string(L) + " positions by 4 x 4 directions",
                          sci(x), "not zero: two different angular rules; shown for the record", sci(x));
        }
        for (const int L : {4, 8, 16, 32, 64, 128}) {
            const Real x = against_lines(itf, t_c0, probe, L, Angles::leaf, 1);
            property_line("the table against lines in the table's own landing direction of each square, merged over "
                          "directions by receiving piece, positions refined: mean of sum |G - lines| with the sink",
                          "gap, n 3 K 2, " + std::to_string(probe.size()) +
                              " out-entries, empty_table(s 8, c 0), lines " + std::to_string(L) + " x " +
                              std::to_string(L) + " positions along the leaf point of the square",
                          sci(x), "0 as the positions are refined", sci(x));
        }
        for (const Real c : refine) {
            const EmptyTable t = empty_table(itf, 8, c);
            const Real x = against_lines(itf, t, probe, 8, Angles::mid_points, 31);
            property_line("the table against dense lines in many directions: mean of sum |G - lines| with the sink",
                          "gap, n 3 K 2, " + std::to_string(probe.size()) + " out-entries, empty_table(s 8, c " +
                              num(c) + "), lines 8 x 8 positions by 31 x 31 directions",
                          sci(x) + "; " + nodes_text(t), "0 as the table is refined", sci(x));
        }
    }

    // 4. Invariance: scaled by 10 and moved, then also turned by 37 degrees.
    {
        const Scene s = gap();
        const Interface a = build_interface(s, 3, 2);
        const EmptyTable ta = empty_table(a);
        for (const Real angle : {0.0, 37.0}) {
            const Interface b = build_interface(
                configs::moved(s, 10.0, normalize({1, 2, -0.7}), angle * PI / 180.0, {3, -7, 11}), 3, 2);
            const EmptyTable tb = empty_table(b);
            const TableDiff diff = compare_tables(ta, a.entry_count(), tb, b.entry_count());
            property_line("the table of the configuration scaled, turned and moved is the same table",
                          grid("gap", 3, 2) + ", scaled by 10, turned by " + num(angle) +
                              " degrees, moved, empty_table(s 8, c 0.5)",
                          "entries " + std::to_string(a.entry_count()) + " / " + std::to_string(b.entry_count()) +
                              ", values " + num(static_cast<double>(ta.G.vals.size())) + " / " +
                              num(static_cast<double>(tb.G.vals.size())) + ", " + diff.text(),
                          "0", sci(diff.worst()));
        }
    }

    // 5. Regions given by planes (n 4 K 2): the table of the scene moved, and of every cell in its own frame and
    // placed.
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Interface a = build_interface(s, 4, 2);
        const EmptyTable ta = empty_table(a);
        const Interface b =
            build_interface(configs::moved(s, 10.0, normalize({1, 2, -0.7}), 37.0 * PI / 180.0, {3, -7, 11}), 4, 2);
        const TableDiff diff = compare_tables(ta, a.entry_count(), empty_table(b), b.entry_count());
        property_line("the table of the configuration scaled, turned and moved is the same table",
                      grid(name, 4, 2) + ", regions given by planes, " + MOTION + ", empty_table(s 8, c 0.5)",
                      diff.text(), "0", sci(diff.worst()));
        const TableDiff pw = placed_same(s, 4, 2, {});
        property_line("the table of every cell in its own frame with its own rigid placement is the scene's table",
                      grid(name, 4, 2) + ", regions given by planes, empty_table(s 8, c 0.5)", pw.text(), "0",
                      sci(pw.worst()));
    }

    // 6. The rows for uniform radiance on the room (n 3, K 4): R[e] = sum_o G[e <- o] nu(o) / nu(e) is 1 for every
    // receiving square of an exposed part; by the receiving square's class (corner, edge, middle) the weighted mean of
    // R - 1, and the weighted mean |R - 1| over all of them at each c.
    {
        const Interface itf = build_interface(scene_by_name("room", 4, 4), 3, 4);
        for (const Real c : refine) {
            const EmptyTable t = empty_table(itf, 8, c);
            const Rows r = rows(itf, t);
            property_line("uniform radiance on the exposed parts gives R = 1 on every receiving square",
                          grid("room", 3, 4) + ", empty_table(s 8, c " + num(c) + ")",
                          "mean R - 1: corner " + sci(r.by_class[0]) + ", edge " + sci(r.by_class[1]) + ", middle " +
                              sci(r.by_class[2]) + "; mean |R - 1| " + sci(r.mean_abs) + "; " + nodes_text(t),
                          "R - 1 = 0", sci(r.mean_abs));
        }
        const Rows r1 = rows(itf, empty_table(itf, 1)), r8 = rows(itf, empty_table(itf, 8));
        property_line("the flux between opposite faces does not depend on the rule of sub-directions s",
                      grid("room", 3, 4) + ", empty_table(s 1, c 0.5) against empty_table(s 8, c 0.5)",
                      "opposite faces' flux " + sci(r1.opposite_flux) + " (s 1), " + sci(r8.opposite_flux) + " (s 8)",
                      "equal", sci(std::fabs(r8.opposite_flux - r1.opposite_flux) / r1.opposite_flux));
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
