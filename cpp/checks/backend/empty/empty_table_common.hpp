// What the empty table's checks share (docs/implementation.md 9, empty table): the
// configurations, the tables' identities (sums, reciprocity, rows) and the section timer.
// The default check (empty_table.cpp) and the long one (empty_table_long.cpp) include it.
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unordered_map>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/backend/interface/files.hpp"
#include "common/configs.hpp"

namespace empty_check {

    using namespace bolt;

    // The time since the last section ended, printed with the section's name.
    inline const auto program_start = std::chrono::steady_clock::now();

    inline void section_done(const char* name) {
        static auto last = program_start;
        const auto now = std::chrono::steady_clock::now();
        std::printf("  [section %s: %.1f s]\n", name,
                    std::chrono::duration<double>(now - last).count());
        last = std::chrono::steady_clock::now();
    }


    inline int failures = 0;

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

        Real worst() const {
            return same_entries ? std::max<Real>(matched, largest) : Real(INFINITY);
        }

        // "worst |G - G'|, |sink - sink'|" and its numbers, for a printed row.
        std::string text() const {
            char b[200];
            std::snprintf(b, sizeof(b),
                          "worst |G - G'|, |sink - sink'| %.2e (values in both); "
                          "unmatched %ld, largest %.2e",
                          static_cast<double>(same_entries ? matched : Real(INFINITY)),
                          unmatched, static_cast<double>(largest));
            return b;
        }
    };

    inline TableDiff compare_tables(const EmptyTable& ta, long ne_a,
                                    const EmptyTable& tb, long ne_b) {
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
    inline TableDiff placed_same(const Scene& s, int n, int K,
                                 const std::vector<CellCounts>& c, int q) {
        const std::vector<AssemblyCell> world = assembly_cells(s, n, K, c);
        const Interface a = build_interface(world);
        const Interface b = build_interface(configs::placed_cells(world));
        return compare_tables(empty_table(a, q), a.entry_count(), empty_table(b, q),
                              b.entry_count());
    }

    inline bool exposed_out(const Interface& itf, int e) {
        return itf.entry_side(e) == SIDE_OUT &&
               !itf.parts[itf.pieces[itf.entry_piece(e)].part].shared;
    }

    // sum G + sink for every exposed out-entry.
    inline void sums(const Interface& itf, const EmptyTable& t, const char* name) {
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
            const Real cell = itf.cell_area(itf.entry_piece(e));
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
    inline int reversed(const Interface& itf, int e) {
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
    inline std::array<Real, 3> rows_by_position(const Interface& itf, const EmptyTable& t) {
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


}  // namespace empty_check
