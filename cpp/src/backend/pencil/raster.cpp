// The map BY RASTER (docs/implementation.md 7.2). A line from the origin O (or along
// the direction f from a point of the lattice's rectangle) meets the triangle (p0, p1,
// p2) when the three edge functions
//     E_k = (direction) . ((p_k - O) x (p_(k+1) - O))
// have the sign of the triangle's own orientation V = n . (p0 - O), n = (p1 - p0) x (p2
// - p0) (perspective), or of S = n . f (parallel); E_k / S is then the barycentric
// coordinate of the vertex opposite the edge, so the signs also say that the hit lies
// ahead of the origin. Each E_k is affine in the lattice coordinates (a, b), and E of
// the edge (q, p) is exactly -E of the edge (p, q): of two triangles that share an edge
// a lattice point on it is given to exactly one by the tie rule below. The distance is
// the plane's: the line's own length to the plane of the triangle, exact. Nothing is
// clipped: a triangle that crosses the plane through the origin across the axis is
// tested on the whole lattice (the edge functions alone decide).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "realisations.hpp"

namespace bolt {

    namespace {

        // Rows of the lattice that one thread takes with the triangles that reach them.
        constexpr int BAND_ROWS = 16;

        struct Setup {
            // The edge functions E_k(a, b) = e0 + a ex + b ey (not made positive by the
            // orientation), and which edge owns a lattice point it passes through.
            Real e0[3]{}, ex[3]{}, ey[3]{};
            bool owned[3]{};
            // The sign the edge functions have inside the triangle.
            Real sign = 1.0;
            // The triangle's normal n = (p1 - p0) x (p2 - p0), and the distance's
            // numerator and denominator: PERSPECTIVE dist = |D| n0 / S(a, b) with
            // S = s0 + a sx + b sy = n . D; PARALLEL t = (n0 - a nx - b ny) / s0.
            Vec3 normal{};
            // The triangle's plane: the unit normal and n . x = off, and the scale its
            // rounding is taken against (the largest coordinate of its first corner).
            Vec3 unit{};
            Real off = 0.0, scale = 0.0;
            Real n0 = 0.0, nx = 0.0, ny = 0.0, s0 = 0.0, sx = 0.0, sy = 0.0;
            int cell = -1;
            std::uint64_t key = 0;
            bool two_sided = false;
            // The lattice points whose lines can meet it (inclusive).
            int i0 = 0, i1 = -1, j0 = 0, j1 = -1;
            bool valid = false;
        };

        struct Flat {
            int cell = -1;
            std::uint64_t key = 0;
            bool two_sided = false;
            std::array<Vec3, 3> w;
        };

        // The tie rule: a lattice point on the edge function's zero belongs to the
        // triangle whose edge function increases along the lattice's first axis (the
        // second where it does not move along the first). Of the two triangles that
        // share an edge the gradients are opposite, so exactly one owns it.
        bool owns(Real ex, Real ey) {
            return ex > 0.0 || (ex == 0.0 && ey > 0.0);
        }

        // The index range of lattice coordinates [lo, hi], widened by one point so that
        // no rounding of the bound decides a point, clamped to the lattice.
        void index_range(Real lo, Real hi, int count, int* first, int* last) {
            const Real top = static_cast<Real>(count);
            const Real f = std::clamp<Real>(std::floor(lo) - 1.0, 0.0, top);
            const Real l = std::clamp<Real>(std::ceil(hi) + 1.0, -1.0, top - 1.0);
            *first = static_cast<int>(f);
            *last = static_cast<int>(l);
        }

        Setup make_setup(const PencilView& v, const Flat& t) {
            Setup s;
            s.cell = t.cell;
            s.key = t.key;
            s.two_sided = t.two_sided;
            const std::array<Vec3, 3>& p = t.w;
            s.normal = cross(p[1] - p[0], p[2] - p[0]);
            if (length(s.normal) > 0.0) {
                s.unit = (1.0 / length(s.normal)) * s.normal;
                s.off = dot(s.unit, p[0]);
                s.scale = std::max(length(p[0]), length(p[0] - v.origin));
            }
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            Vec3 rel[3];
            for (int k = 0; k < 3; ++k) {
                rel[k] = p[static_cast<std::size_t>(k)] - v.origin;
            }
            if (perspective) {
                s.n0 = dot(s.normal, rel[0]);
                s.s0 = dot(s.normal, v.forward);
                s.sx = dot(s.normal, v.ax);
                s.sy = dot(s.normal, v.ay);
                if (s.n0 == 0.0) {
                    return s;
                }
                s.sign = s.n0 > 0.0 ? 1.0 : -1.0;
            } else {
                s.s0 = dot(s.normal, v.forward);
                s.n0 = dot(s.normal, rel[0]);
                s.nx = dot(s.normal, v.ax);
                s.ny = dot(s.normal, v.ay);
                if (s.s0 == 0.0) {
                    return s;
                }
                s.sign = s.s0 > 0.0 ? 1.0 : -1.0;
            }
            for (int k = 0; k < 3; ++k) {
                const int m = (k + 1) % 3;
                if (perspective) {
                    const Vec3 c = cross(rel[k], rel[m]);
                    s.e0[k] = dot(c, v.forward);
                    s.ex[k] = dot(c, v.ax);
                    s.ey[k] = dot(c, v.ay);
                } else {
                    const Vec3 edge =
                        p[static_cast<std::size_t>(m)] - p[static_cast<std::size_t>(k)];
                    const Vec3 across = cross(v.forward, edge);
                    s.e0[k] = dot(v.forward, cross(rel[k], rel[m]));
                    s.ex[k] = dot(v.ax, across);
                    s.ey[k] = dot(v.ay, across);
                }
                s.owned[k] = owns(s.ex[k], s.ey[k]);
            }
            // The lattice points the triangle's projection reaches.
            if (perspective) {
                Real lambda[3];
                bool all_behind = true, any_behind = false;
                for (int k = 0; k < 3; ++k) {
                    lambda[k] = dot(rel[k], v.forward);
                    all_behind = all_behind && !(lambda[k] > 0.0);
                    any_behind = any_behind || !(lambda[k] > 0.0);
                }
                if (all_behind) {
                    return s;
                }
                if (any_behind) {
                    s.i0 = 0;
                    s.i1 = v.width - 1;
                    s.j0 = 0;
                    s.j1 = v.height - 1;
                } else {
                    const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
                    Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo,
                         blo = alo, bhi = -alo;
                    for (int k = 0; k < 3; ++k) {
                        const Real a = dot(rel[k], v.ax) / (lambda[k] * xx);
                        const Real b = dot(rel[k], v.ay) / (lambda[k] * yy);
                        alo = std::min(alo, a);
                        ahi = std::max(ahi, a);
                        blo = std::min(blo, b);
                        bhi = std::max(bhi, b);
                    }
                    index_range(v.index_i(alo), v.index_i(ahi), v.width, &s.i0, &s.i1);
                    index_range(v.index_j(blo), v.index_j(bhi), v.height, &s.j0, &s.j1);
                }
            } else {
                const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
                Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo, blo = alo,
                     bhi = -alo;
                for (int k = 0; k < 3; ++k) {
                    const Real a = dot(rel[k], v.ax) / xx, b = dot(rel[k], v.ay) / yy;
                    alo = std::min(alo, a);
                    ahi = std::max(ahi, a);
                    blo = std::min(blo, b);
                    bhi = std::max(bhi, b);
                }
                index_range(v.index_i(alo), v.index_i(ahi), v.width, &s.i0, &s.i1);
                index_range(v.index_j(blo), v.index_j(bhi), v.height, &s.j0, &s.j1);
            }
            s.valid = s.i0 <= s.i1 && s.j0 <= s.j1;
            return s;
        }

        // The nearest kept: nearer wins. Of two at one distance (a line through an
        // edge, or two surfaces in contact in one plane) the back side wins, because
        // the line reaches it from inside the cell it travels in, before the cell
        // behind it; then the lower cell and key, so that the result does not depend on
        // the order the triangles come in.
        bool nearer(Real distance, bool back, const Setup& s, const PencilHit& best) {
            if (distance != best.distance) {
                return distance < best.distance;
            }
            if (best.kind == PencilHit::Kind::NONE) {
                return true;
            }
            const bool best_back = best.side < 0;
            if (back != best_back) {
                return back;
            }
            return s.cell < best.cell || (s.cell == best.cell && s.key < best.key);
        }

        // Whether the triangle lies in the plane (either way up).
        bool coplanar(const PencilCell::Plane& c, const Setup& s, Real round) {
            Vec3 n = s.unit;
            Real off = s.off;
            if (dot(n, c.normal) < 0.0) {
                n = -n;
                off = -off;
            }
            return length(n - c.normal) <= round &&
                   std::abs(off - c.offset) <= round * std::max(s.scale, std::abs(off));
        }

        // Puts the triangle, which overlaps the cell, among the cell's planes.
        void put_in_cell(PencilCell* cell, const Setup& s, bool covers, Real round) {
            for (int k = 0; k < cell->count; ++k) {
                if (coplanar(cell->plane[k], s, round)) {
                    cell->plane[k].covered = cell->plane[k].covered || covers;
                    return;
                }
            }
            if (cell->count >= PENCIL_CELL_PLANES) {
                cell->overflow = true;
                return;
            }
            PencilCell::Plane& p = cell->plane[cell->count++];
            p.normal = s.unit;
            p.offset = s.off;
            p.covered = covers;
        }

        void rasterise_view(const PencilView& v, const std::vector<Flat>& flat,
                            std::vector<PencilHit>* hits,
                            std::vector<PencilCell>* cells, PencilCounts* counts) {
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            std::vector<Setup> setups(flat.size());
#pragma omp parallel for schedule(static)
            for (std::size_t t = 0; t < flat.size(); ++t) {
                setups[t] = make_setup(v, flat[t]);
            }
            const int bands = (v.height + BAND_ROWS - 1) / BAND_ROWS;
            std::vector<std::vector<int>> binned(static_cast<std::size_t>(bands));
            long set_aside = 0;
            for (std::size_t t = 0; t < setups.size(); ++t) {
                const Setup& s = setups[t];
                if (!s.valid) {
                    set_aside += 1;
                    continue;
                }
                for (int b = s.j0 / BAND_ROWS; b <= s.j1 / BAND_ROWS; ++b) {
                    binned[static_cast<std::size_t>(b)].push_back(static_cast<int>(t));
                }
            }
            counts->triangles_submitted += static_cast<long>(flat.size());
            counts->triangles_set_aside += set_aside;

            std::vector<Real> A(static_cast<std::size_t>(v.width)),
                B(static_cast<std::size_t>(v.height));
            for (int i = 0; i < v.width; ++i) {
                A[static_cast<std::size_t>(i)] = v.coord_a(i);
            }
            for (int j = 0; j < v.height; ++j) {
                B[static_cast<std::size_t>(j)] = v.coord_b(j);
            }
            const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
            const Real round = numerics().pencil_distance_round;
            // A cell reaches half a lattice step either way along each coordinate.
            const Real half_a = 1.0 / static_cast<Real>(v.width),
                       half_b = 1.0 / static_cast<Real>(v.height);
            long tested = 0, covered = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : tested, covered)
            for (int band = 0; band < bands; ++band) {
                const int row_lo = band * BAND_ROWS,
                          row_hi = std::min(v.height, row_lo + BAND_ROWS) - 1;
                for (const int index : binned[static_cast<std::size_t>(band)]) {
                    const Setup& s = setups[static_cast<std::size_t>(index)];
                    const int j_lo = std::max(s.j0, row_lo),
                              j_hi = std::min(s.j1, row_hi);
                    for (int j = j_lo; j <= j_hi; ++j) {
                        const Real b = B[static_cast<std::size_t>(j)];
                        for (int i = s.i0; i <= s.i1; ++i) {
                            tested += 1;
                            const Real a = A[static_cast<std::size_t>(i)];
                            Real e[3];
                            // The cell: does the triangle overlap it (some line through
                            // the cell meets the triangle: a bound that never misses),
                            // and does it cover its four corners.
                            bool overlaps = true, covers = true;
                            for (int k = 0; k < 3; ++k) {
                                e[k] = s.e0[k] + a * s.ex[k] + b * s.ey[k];
                                const Real reach = std::abs(s.ex[k]) * half_a +
                                                   std::abs(s.ey[k]) * half_b;
                                const Real slack =
                                    round * (std::abs(s.e0[k]) + std::abs(s.ex[k]) +
                                             std::abs(s.ey[k]));
                                overlaps =
                                    overlaps && s.sign * e[k] + reach + slack >= 0.0;
                                covers = covers && s.sign * e[k] - reach > slack;
                            }
                            if (overlaps) {
                                PencilCell& cell =
                                    (*cells)[static_cast<std::size_t>(j) *
                                                 static_cast<std::size_t>(v.width) +
                                             static_cast<std::size_t>(i)];
                                put_in_cell(&cell, s, covers, round);
                            }
                            bool inside = true;
                            for (int k = 0; k < 3 && inside; ++k) {
                                inside = e[k] == 0.0 ? s.owned[k] : s.sign * e[k] > 0.0;
                            }
                            if (!inside) {
                                continue;
                            }
                            Real distance, denominator;
                            if (perspective) {
                                denominator = s.s0 + a * s.sx + b * s.sy;
                                if (!(s.sign * denominator > 0.0)) {
                                    continue;
                                }
                                distance = std::sqrt(1.0 + a * a * xx + b * b * yy) *
                                           (s.n0 / denominator);
                            } else {
                                denominator = s.s0;
                                const Real t =
                                    (s.n0 - a * s.nx - b * s.ny) / denominator;
                                if (!(t > 0.0)) {
                                    continue;
                                }
                                distance = t;
                            }
                            covered += 1;
                            PencilHit& best =
                                (*hits)[static_cast<std::size_t>(j) *
                                            static_cast<std::size_t>(v.width) +
                                        static_cast<std::size_t>(i)];
                            // The line runs against the normal (denominator below 0):
                            // the front side is met.
                            const bool front = denominator < 0.0;
                            if (!nearer(distance, !front, s, best)) {
                                continue;
                            }
                            const Vec3 n = (1.0 / length(s.normal)) * s.normal;
                            best.kind = front || s.two_sided
                                            ? PencilHit::Kind::SURFACE
                                            : PencilHit::Kind::ABSORBED;
                            best.cell = s.cell;
                            best.key_known = true;
                            best.key = s.key;
                            best.distance = distance;
                            best.side = front ? 1 : -1;
                            best.normal = front ? n : -n;
                        }
                    }
                }
            }
            counts->points_tested += tested;
            counts->points_covered += covered;
        }

    }  // namespace

    PencilMap map_by_raster(const Carrier& carrier, const Pencil& pencil,
                            PencilCounts* counts) {
        PencilMap map;
        map.pencil = pencil;
        map.mode = PencilMode::RASTER;
        PencilCounts total;

        // The lent triangles of every cell that lends, in the world by the cell's pose.
        std::vector<Flat> flat;
        std::vector<int> unlent;
        for (int c = 0; c < carrier.count(); ++c) {
            const UnifiedCell& cell = carrier.cell(c);
            if (holds_unlent_content(cell)) {
                unlent.push_back(c);
            }
            if (!lends_triangles(cell) || !cell.geometry.has_region()) {
                continue;
            }
            for (const LentTriangle& lt : cell.abilities.triangles) {
                Flat f;
                f.cell = c;
                f.key = lt.key;
                f.two_sided = lt.two_sided;
                for (std::size_t k = 0; k < 3; ++k) {
                    f.w[k] = cell.placement.to_world(lt.p[k]);
                }
                flat.push_back(f);
            }
        }

        for (std::size_t w = 0; w < pencil.views.size(); ++w) {
            const PencilView& v = pencil.views[w];
            map.origin_cell.push_back(
                v.kind == PencilKind::PERSPECTIVE ? carrier.inside(v.origin) : -1);
            map.hits.emplace_back(static_cast<std::size_t>(v.width) *
                                  static_cast<std::size_t>(v.height));
            map.cells.emplace_back(static_cast<std::size_t>(v.width) *
                                   static_cast<std::size_t>(v.height));
            rasterise_view(v, flat, &map.hits[w], &map.cells[w], &total);

            // The cells that hold content and do not lend: answered by lines for the
            // lattice lines that cross their regions, merged by distance.
            const int n = v.width * v.height;
            total.lattice_points += n;
            if (unlent.empty()) {
                continue;
            }
#pragma omp parallel
            {
                PencilCounts local;
#pragma omp for schedule(dynamic, 64)
                for (int p = 0; p < n; ++p) {
                    const int i = p % v.width, j = p / v.width;
                    const Vec3 o = v.start(i, j), d = v.direction(i, j);
                    const int holder = v.kind == PencilKind::PERSPECTIVE
                                           ? map.origin_cell[w]
                                           : carrier.inside(o);
                    const long before = local.merged_answers;
                    PencilHit& best = map.hits[w][static_cast<std::size_t>(p)];
                    for (const int c : unlent) {
                        const PencilHit h =
                            meet_in_cell(carrier, c, o, d, c == holder, &local);
                        if (h.kind != PencilHit::Kind::NONE &&
                            h.distance < best.distance) {
                            best = h;
                        }
                    }
                    local.merged_lines += local.merged_answers > before ? 1 : 0;
                }
#pragma omp critical
                total.add(local);
            }
        }
        if (counts != nullptr) {
            counts->add(total);
        }
        return map;
    }

}  // namespace bolt
