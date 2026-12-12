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

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "realisations.hpp"
#include "surfaces.hpp"

namespace bolt {

    namespace {

        // Rows of the lattice that one thread takes with the triangles that reach them.
        constexpr int BAND_ROWS = PENCIL_BAND_ROWS;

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
            Real cover = 1.0;
            bool varies = false;
            // The side of its plane the origin (or the direction) is on, +1 or -1, or 0
            // for a triangle edge-on to it; the surface (connected same-facing
            // component) it belongs to; and which of its edges are a boundary or a
            // silhouette.
            signed char facing = 0;
            int comp = -1;
            std::uint8_t cut = 0;
            // The lattice points whose lines can meet it (inclusive).
            int i0 = 0, i1 = -1, j0 = 0, j1 = -1;
            bool valid = false;
        };

        struct Flat {
            int cell = -1;
            std::uint64_t key = 0;
            bool two_sided = false;
            // The partial coverage of the lent triangle (LentTriangle::cover, cover_varies).
            Real cover = 1.0;
            bool varies = false;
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
            s.cover = t.cover;
            s.varies = t.varies;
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
                s.facing = s.n0 > 0.0 ? 1 : -1;
            } else {
                s.s0 = dot(s.normal, v.forward);
                s.n0 = dot(s.normal, rel[0]);
                s.nx = dot(s.normal, v.ax);
                s.ny = dot(s.normal, v.ay);
                if (s.s0 == 0.0) {
                    return s;
                }
                s.sign = s.s0 > 0.0 ? 1.0 : -1.0;
                s.facing = s.s0 > 0.0 ? 1 : -1;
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
            const bool partial = s.cover < 1.0 || s.varies;
            cell->partial = cell->partial || partial;
            for (int k = 0; k < cell->count; ++k) {
                // Triangles of one plane share an entry only when they are covered alike: an opaque
                // one is not hidden behind a partly covered one, nor the reverse.
                if (coplanar(cell->plane[k], s, round) && cell->plane[k].cover == s.cover &&
                    cell->plane[k].varies == s.varies) {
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
            p.cover = s.cover;
            p.varies = s.varies;
        }

        // Bounds on the distance along the lines through the cell (a +- half_a, b +-
        // half_b) at which they meet the triangle's plane: never narrower than the
        // truth. Where the plane is not met ahead by every corner line, (0, infinity).
        void cell_bounds(const PencilView& v, const Setup& s, Real a, Real b,
                         Real half_a, Real half_b, Real* nearest, Real* farthest) {
            constexpr Real inf = std::numeric_limits<Real>::infinity();
            *nearest = 0.0;
            *farthest = inf;
            const Real as[4] = {a - half_a, a + half_a, a + half_a, a - half_a};
            const Real bs[4] = {b - half_b, b - half_b, b + half_b, b + half_b};
            if (v.kind == PencilKind::PARALLEL) {
                Real lo = inf, hi = -inf;
                for (int c = 0; c < 4; ++c) {
                    const Real t = (s.n0 - as[c] * s.nx - bs[c] * s.ny) / s.s0;
                    if (!(t > 0.0)) {
                        return;
                    }
                    lo = std::min(lo, t);
                    hi = std::max(hi, t);
                }
                *nearest = lo;
                *farthest = hi;
                return;
            }
            // The meeting points as vectors from the origin: (n0 / S) D.
            Vec3 x[4];
            Real hi = 0.0;
            for (int c = 0; c < 4; ++c) {
                const Real denominator = s.s0 + as[c] * s.sx + bs[c] * s.sy;
                if (!(s.sign * denominator > 0.0)) {
                    return;
                }
                x[c] = (s.n0 / denominator) * (v.forward + as[c] * v.ax + bs[c] * v.ay);
                hi = std::max(hi, length(x[c]));
            }
            // The nearest point of the quadrangle to the origin: the foot of the plane
            // if its direction lies in the cell, else the nearest point of its sides.
            const Real h = std::abs(s.n0) / length(s.normal);
            const Vec3 u = (s.n0 > 0.0 ? 1.0 : -1.0) * s.unit;
            const Real along = dot(u, v.forward);
            Real lo = inf;
            if (along > 0.0) {
                const Real fa = dot(u, v.ax) / (along * dot(v.ax, v.ax));
                const Real fb = dot(u, v.ay) / (along * dot(v.ay, v.ay));
                if (std::abs(fa - a) <= half_a && std::abs(fb - b) <= half_b) {
                    lo = h;
                }
            }
            for (int c = 0; c < 4 && !(lo == h); ++c) {
                const Vec3& p = x[c];
                const Vec3 d = x[(c + 1) % 4] - p;
                const Real dd = dot(d, d);
                const Real t =
                    dd > 0.0 ? std::clamp<Real>(-dot(p, d) / dd, 0.0, 1.0) : 0.0;
                lo = std::min(lo, length(p + t * d));
            }
            *nearest = lo;
            *farthest = hi;
        }

        // The cell's group of the component (made if there is room).
        PencilCell::Group* group_for(PencilCell* cell, int comp) {
            for (int k = 0; k < cell->groups; ++k) {
                if (cell->group[k].component == comp) {
                    return &cell->group[k];
                }
            }
            if (cell->groups >= PENCIL_CELL_GROUPS) {
                cell->group_overflow = true;
                return nullptr;
            }
            PencilCell::Group* g = &cell->group[cell->groups++];
            g->component = comp;
            return g;
        }

        // Whether the region of the cell may meet the view's lattice lines: its corners in the
        // lattice coordinates (a bound that never misses: a corner behind the origin keeps the
        // cell, a region wholly behind or wholly outside the lattice leaves it out).
        bool region_meets_view(const UnifiedCell& cell, const PencilView& v) {
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
            Real alo = std::numeric_limits<Real>::infinity(), ahi = -alo, blo = alo, bhi = -alo;
            bool any_ahead = false;
            for (const FaceGeometry& f : cell.geometry.faces) {
                for (const Vec2& st : f.polygon) {
                    const Vec3 rel = cell.placement.to_world(f.point(st)) - v.origin;
                    Real a, b;
                    if (perspective) {
                        const Real lambda = dot(rel, v.forward);
                        if (!(lambda > 0.0)) {
                            continue;
                        }
                        any_ahead = true;
                        a = dot(rel, v.ax) / (lambda * xx);
                        b = dot(rel, v.ay) / (lambda * yy);
                    } else {
                        any_ahead = true;
                        a = dot(rel, v.ax) / xx;
                        b = dot(rel, v.ay) / yy;
                    }
                    alo = std::min(alo, a);
                    ahi = std::max(ahi, a);
                    blo = std::min(blo, b);
                    bhi = std::max(bhi, b);
                }
            }
            if (!any_ahead) {
                return false;
            }
            // A corner behind the origin: the projection is not bounded by the others.
            if (perspective) {
                for (const FaceGeometry& f : cell.geometry.faces) {
                    for (const Vec2& st : f.polygon) {
                        const Vec3 rel = cell.placement.to_world(f.point(st)) - v.origin;
                        if (!(dot(rel, v.forward) > 0.0)) {
                            return true;
                        }
                    }
                }
            }
            int i0, i1, j0, j1;
            index_range(v.index_i(alo), v.index_i(ahi), v.width, &i0, &i1);
            index_range(v.index_j(blo), v.index_j(bhi), v.height, &j0, &j1);
            return i0 <= i1 && j0 <= j1;
        }

        void rasterise_view(const PencilView& v, const std::vector<Flat>& flat,
                            const std::vector<char>& active,
                            const Adjacency& adjacency, std::vector<PencilHit>* hits,
                            PencilCells* cells, std::vector<int>* component,
                            PencilCounts* counts) {
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            std::vector<Setup> setups(flat.size());
#pragma omp parallel for schedule(static)
            for (std::size_t t = 0; t < flat.size(); ++t) {
                setups[t] = make_setup(v, flat[t]);
                // A cell whose region the view does not meet submits no triangle to it.
                if (!active[static_cast<std::size_t>(flat[t].cell)]) {
                    setups[t].valid = false;
                }
            }
            // The surfaces this pencil sees: the triangles joined across the edges they
            // share when they face alike.
            {
                std::vector<signed char> facing(flat.size());
                for (std::size_t t = 0; t < flat.size(); ++t) {
                    facing[t] = setups[t].facing;
                }
                std::vector<std::uint8_t> cut;
                long found = 0;
                *component = components(adjacency, facing, &cut, &found);
                counts->components += found;
                for (std::size_t t = 0; t < flat.size(); ++t) {
                    setups[t].comp = (*component)[t];
                    setups[t].cut = cut[t];
                }
            }
            const int bands = (v.height + BAND_ROWS - 1) / BAND_ROWS;
            std::vector<std::vector<int>> binned(static_cast<std::size_t>(bands));
            long set_aside = 0;
            long submitted = 0;
            for (std::size_t t = 0; t < setups.size(); ++t) {
                const Setup& s = setups[t];
                if (!active[static_cast<std::size_t>(flat[t].cell)]) {
                    continue;
                }
                submitted += 1;
                if (!s.valid) {
                    set_aside += 1;
                    continue;
                }
                for (int b = s.j0 / BAND_ROWS; b <= s.j1 / BAND_ROWS; ++b) {
                    binned[static_cast<std::size_t>(b)].push_back(static_cast<int>(t));
                }
            }
            counts->triangles_submitted += submitted;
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
            const Real half_a = v.half_a(), half_b = v.half_b();
            long tested = 0, covered = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : tested, covered)
            for (int band = 0; band < bands; ++band) {
                const int row_lo = band * BAND_ROWS,
                          row_hi = std::min(v.height, row_lo + BAND_ROWS) - 1;
                // The band's records are made by the thread that fills them, and only when a
                // triangle reaches the band.
                if (!binned[static_cast<std::size_t>(band)].empty()) {
                    cells->allocate(band);
                }
                for (const int index : binned[static_cast<std::size_t>(band)]) {
                    const Setup& s = setups[static_cast<std::size_t>(index)];
                    const int j_lo = std::max(s.j0, row_lo),
                              j_hi = std::min(s.j1, row_hi);
                    for (int j = j_lo; j <= j_hi; ++j) {
                        const Real b = B[static_cast<std::size_t>(j)];
                        for (int i = s.i0; i <= s.i1; ++i) {
                            tested += 1;
                            const Real a = A[static_cast<std::size_t>(i)];
                            Real e[3], reach[3], slack[3];
                            // The cell: does the triangle overlap it (some line through
                            // the cell meets the triangle: a bound that never misses),
                            // and does it cover its four corners.
                            bool overlaps = true, covers = true;
                            for (int k = 0; k < 3; ++k) {
                                e[k] = s.e0[k] + a * s.ex[k] + b * s.ey[k];
                                reach[k] = std::abs(s.ex[k]) * half_a +
                                           std::abs(s.ey[k]) * half_b;
                                slack[k] =
                                    round * (std::abs(s.e0[k]) + std::abs(s.ex[k]) +
                                             std::abs(s.ey[k]));
                                overlaps = overlaps &&
                                           s.sign * e[k] + reach[k] + slack[k] >= 0.0;
                                covers = covers && s.sign * e[k] - reach[k] > slack[k];
                            }
                            PencilCell::Group* group = nullptr;
                            if (overlaps) {
                                PencilCell& cell = cells->make(i, j);
                                put_in_cell(&cell, s, covers, round);
                                group = group_for(&cell, s.comp);
                                if (group != nullptr) {
                                    // An edge of the surface that is a boundary or a
                                    // silhouette crosses the cell: the line of its
                                    // plane through the origin passes within the cell's
                                    // reach.
                                    for (int k = 0; k < 3; ++k) {
                                        if (((s.cut >> k) & 1u) != 0 &&
                                            std::abs(e[k]) <= reach[k] + slack[k]) {
                                            group->open = true;
                                        }
                                    }
                                    Real nearest, farthest;
                                    cell_bounds(v, s, a, b, half_a, half_b, &nearest,
                                                &farthest);
                                    group->nearest = std::min(group->nearest, nearest);
                                    group->farthest =
                                        std::max(group->farthest, farthest);
                                }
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
                            if (group != nullptr && group->sheets < 2) {
                                group->sheets += 1;
                            }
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


    namespace {

        struct TaggedCrossing {
            int point;
            PencilCrossing crossing;
        };

        // The crossings of the faces of the cells that carry light, by lattice point (a
        // list per view in the map, ordered by distance): the faces' polygons are fans of
        // triangles rasterised into the lattice by the same edge functions as the lent triangles
        // (one tie rule, the distance exact), every lattice point a triangle covers a crossing
        // ahead of the origin, whichever way it is crossed.
        void faces_of_view(const Carrier& carrier, const PencilView& v, std::size_t w,
                           PencilMap* map, PencilCounts* counts) {
            // Only the cells a line crosses unasked: those that are no meeting at their face.
            struct FaceTriangle {
                Flat flat;
                bool flip = false;
            };
            std::vector<FaceTriangle> faces;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                if (!cell.geometry.has_region() || !cell.rays.present() ||
                    cell.declaration.gives == Gives::FIELD_ONLY || meets_at_face(cell) ||
                    !region_meets_view(cell, v)) {
                    continue;
                }
                for (std::size_t f = 0; f < cell.geometry.faces.size(); ++f) {
                    const FaceGeometry& fg = cell.geometry.faces[f];
                    if (fg.polygon.size() < 3) {
                        continue;
                    }
                    const Vec3 outward = cell.placement.to_world_direction(fg.normal());
                    for (std::size_t k = 1; k + 1 < fg.polygon.size(); ++k) {
                        FaceTriangle t;
                        t.flat.cell = c;
                        t.flat.key = static_cast<std::uint64_t>(f);
                        t.flat.w = {cell.placement.to_world(fg.point(fg.polygon[0])),
                                    cell.placement.to_world(fg.point(fg.polygon[k])),
                                    cell.placement.to_world(fg.point(fg.polygon[k + 1]))};
                        t.flip = dot(cross(t.flat.w[1] - t.flat.w[0], t.flat.w[2] - t.flat.w[0]),
                                     outward) < 0.0;
                        faces.push_back(t);
                    }
                }
            }
            const bool perspective = v.kind == PencilKind::PERSPECTIVE;
            std::vector<Setup> setups(faces.size());
            for (std::size_t t = 0; t < faces.size(); ++t) {
                setups[t] = make_setup(v, faces[t].flat);
            }
            counts->face_triangles += static_cast<long>(faces.size());
            const Real xx = dot(v.ax, v.ax), yy = dot(v.ay, v.ay);
            std::vector<TaggedCrossing> found;
            long tested = 0, covered = 0;
#pragma omp parallel
            {
                std::vector<TaggedCrossing> mine;
                long my_tested = 0, my_covered = 0;
#pragma omp for schedule(dynamic, 1)
                for (std::size_t t = 0; t < faces.size(); ++t) {
                    const Setup& s = setups[t];
                    if (!s.valid) {
                        continue;
                    }
                    const UnifiedCell& cell = carrier.cell(s.cell);
                    const FaceGeometry& fg = cell.geometry.faces[static_cast<std::size_t>(s.key)];
                    for (int j = s.j0; j <= s.j1; ++j) {
                        const Real b = v.coord_b(j);
                        for (int i = s.i0; i <= s.i1; ++i) {
                            my_tested += 1;
                            const Real a = v.coord_a(i);
                            bool inside = true;
                            for (int k = 0; k < 3 && inside; ++k) {
                                const Real e = s.e0[k] + a * s.ex[k] + b * s.ey[k];
                                inside = e == 0.0 ? s.owned[k] : s.sign * e > 0.0;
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
                                const Real tt = (s.n0 - a * s.nx - b * s.ny) / denominator;
                                if (!(tt > 0.0)) {
                                    continue;
                                }
                                distance = tt;
                            }
                            my_covered += 1;
                            const Vec3 start = v.start(i, j), dir = v.direction(i, j);
                            PencilCrossing x;
                            x.cell = s.cell;
                            x.face = static_cast<int>(s.key);
                            // The outward normal against the line: the line enters.
                            x.entering = (faces[t].flip ? -denominator : denominator) < 0.0;
                            x.distance = distance;
                            x.st = fg.coords(cell.placement.to_local(start + distance * dir));
                            mine.push_back({j * v.width + i, x});
                        }
                    }
                }
#pragma omp critical
                {
                    found.insert(found.end(), mine.begin(), mine.end());
                    tested += my_tested;
                    covered += my_covered;
                }
            }
            counts->face_points_tested += tested;
            counts->face_points_covered += covered;
            std::sort(found.begin(), found.end(),
                      [](const TaggedCrossing& p, const TaggedCrossing& q) {
                          if (p.point != q.point) {
                              return p.point < q.point;
                          }
                          if (p.crossing.distance != q.crossing.distance) {
                              return p.crossing.distance < q.crossing.distance;
                          }
                          return p.crossing.cell < q.crossing.cell ||
                                 (p.crossing.cell == q.crossing.cell &&
                                  p.crossing.face < q.crossing.face);
                      });
            const int n = v.width * v.height;
            std::vector<int> first(static_cast<std::size_t>(n) + 1, 0);
            std::vector<PencilCrossing> list;
            list.reserve(found.size());
            for (const TaggedCrossing& t : found) {
                first[static_cast<std::size_t>(t.point) + 1] += 1;
                list.push_back(t.crossing);
            }
            for (int p = 0; p < n; ++p) {
                first[static_cast<std::size_t>(p) + 1] += first[static_cast<std::size_t>(p)];
            }
            map->crossing_first[w] = std::move(first);
            map->crossing_list[w] = std::move(list);
        }

    }  // namespace

    namespace {

        // What a map by raster makes of the carrier alone (see PencilWork).
        struct Shared {
            std::vector<Flat> flat;
            std::vector<int> unlent;
            Adjacency adjacency;
            std::shared_ptr<const std::unordered_map<PencilTriangleId, int, PencilTriangleIdHash>> index;
        };

    }  // namespace

    struct PencilWork::Impl {
        // By whether the map is the lamp end's (0: not, 1: yes).
        std::shared_ptr<const Shared> shared[2];
    };

    PencilWork::PencilWork() : impl(std::make_unique<Impl>()) {}
    PencilWork::~PencilWork() = default;

    PencilMap map_by_raster(const Carrier& carrier, const Pencil& pencil,
                            PencilCounts* counts, bool lamp_end, const PencilClip* clip, PencilWork* work) {
        PencilMap map;
        map.pencil = pencil;
        map.mode = PencilMode::RASTER;
        PencilCounts total;

        // What the carrier alone makes (the lent triangles of every cell that lends, in the world by
        // the cell's pose; their adjacency, once; the index of the triangles; the cells answered
        // by lines) is made once for a PencilWork, and for the map alone without one or with a clip.
        const bool cacheable = work != nullptr && clip == nullptr;
        const int slot = lamp_end ? 1 : 0;
        std::shared_ptr<const Shared> shared;
        if (cacheable && work->impl->shared[slot]) {
            shared = work->impl->shared[slot];
        } else {
            auto made = std::make_shared<Shared>();
            std::vector<Flat>& flat = made->flat;
            std::vector<int>& unlent = made->unlent;
            for (int c = 0; c < carrier.count(); ++c) {
                const UnifiedCell& cell = carrier.cell(c);
                // For the lamp end a cell that is a meeting at its face is met at its region's entry
                // (below), whatever it lends; else the cells that hold content and do not lend are
                // answered by lines.
                if (lamp_end ? meets_at_face(cell) : holds_unlent_content(cell)) {
                    unlent.push_back(c);
                }
                if (!lends_triangles(cell) || !cell.geometry.has_region() ||
                    (lamp_end && meets_at_face(cell))) {
                    continue;
                }
                for (const LentTriangle& lt : cell.abilities.triangles) {
                    Flat f;
                    f.cell = c;
                    f.key = lt.key;
                    f.two_sided = lt.two_sided;
                    f.cover = lt.cover;
                    f.varies = lt.cover_varies;
                    for (std::size_t k = 0; k < 3; ++k) {
                        f.w[k] = cell.placement.to_world(lt.p[k]);
                    }
                    if (clip != nullptr) {
                        bool beyond = false;
                        for (std::size_t k = 0; k < 3; ++k) {
                            beyond = beyond || dot(f.w[k] - clip->point, clip->normal) >
                                                   1e-9 * (1.0 + length(clip->point));
                        }
                        if (!beyond) {
                            continue;
                        }
                    }
                    flat.push_back(f);
                }
            }
            std::vector<std::array<Vec3, 3>> triangles;
            triangles.reserve(flat.size());
            auto index = std::make_shared<std::unordered_map<PencilTriangleId, int, PencilTriangleIdHash>>();
            for (std::size_t t = 0; t < flat.size(); ++t) {
                triangles.push_back(flat[t].w);
                (*index)[{flat[t].cell, flat[t].key}] = static_cast<int>(t);
            }
            made->adjacency = build_adjacency(triangles);
            made->index = index;
            total.edges_looked_up += made->adjacency.edges;
            total.edges_shared += made->adjacency.shared;
            shared = made;
            if (cacheable) {
                work->impl->shared[slot] = made;
            }
        }
        const std::vector<Flat>& flat = shared->flat;
        const std::vector<int>& unlent = shared->unlent;
        const Adjacency& adjacency = shared->adjacency;
        map.triangle_index = shared->index;

        for (std::size_t w = 0; w < pencil.views.size(); ++w) {
            const PencilView& v = pencil.views[w];
            map.origin_cell.push_back(
                v.kind == PencilKind::PERSPECTIVE ? carrier.inside(v.origin) : -1);
            map.hits.emplace_back(static_cast<std::size_t>(v.width) *
                                  static_cast<std::size_t>(v.height));
            map.cells.emplace_back();
            map.cells.back().init(v.width, v.height);
            map.component.emplace_back();
            std::vector<char> active(static_cast<std::size_t>(carrier.count()), 0);
            for (int c = 0; c < carrier.count(); ++c) {
                active[static_cast<std::size_t>(c)] =
                    carrier.cell(c).geometry.has_region() && region_meets_view(carrier.cell(c), v);
            }
            rasterise_view(v, flat, active, adjacency, &map.hits[w], &map.cells[w],
                           &map.component[w], &total);
            if (lamp_end) {
                map.crossing_first.emplace_back();
                map.crossing_list.emplace_back();
                faces_of_view(carrier, v, w, &map, &total);
            }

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
                            meet_in_cell(carrier, c, o, d, c == holder, &local, lamp_end,
                                         mix64(static_cast<std::uint64_t>(p) ^ mix64(w + 1)));
                        if (h.kind != PencilHit::Kind::NONE &&
                            h.distance < best.distance) {
                            best = h;
                        }
                    }
                    local.merged_lines += local.merged_answers > before ? 1 : 0;
                    if (best.kind == PencilHit::Kind::UNRESOLVED) {
                        local.unresolved_lines += 1;
                    }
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
