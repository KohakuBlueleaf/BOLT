#include "bolt/backend/read/reconstruct.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/core/slope_limit.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The point of the segment a b nearest to p.
        Vec2 nearest_on_segment(Vec2 p, Vec2 a, Vec2 b) {
            const Vec2 ab = b - a;
            const Real len2 = dot(ab, ab);
            const Real t = len2 > 0.0 ? std::clamp<Real>(dot(p - a, ab) / len2, 0.0, 1.0) : Real(0.0);
            return a + t * ab;
        }

        // The face coordinates scaled to lengths: (s |eu|, t |ev|), in which the axes are
        // orthogonal and distances are the cell's own.
        Vec2 metric(Vec2 st, Vec2 scale) {
            return {st.x * scale.x, st.y * scale.y};
        }

        // The nearest point of a piece (a convex set in face coordinates) to st, in face
        // coordinates, and its distance in lengths: st itself and 0 inside.
        Real nearest_in(const ConvexSet& piece, Vec2 st, Vec2 scale, Vec2* where) {
            Real best = std::numeric_limits<Real>::infinity();
            for (const Polygon& poly : piece) {
                if (poly.size() < 3) {
                    continue;
                }
                if (inside_margin(poly, st) >= 0.0) {
                    *where = st;
                    return 0.0;
                }
                for (std::size_t k = 0; k < poly.size(); ++k) {
                    const Vec2 a = metric(poly[k], scale);
                    const Vec2 b = metric(poly[(k + 1) % poly.size()], scale);
                    const Vec2 n = nearest_on_segment(metric(st, scale), a, b);
                    const Vec2 d = n - metric(st, scale);
                    const Real dist = std::sqrt(dot(d, d));
                    if (dist < best) {
                        best = dist;
                        *where = {n.x / scale.x, n.y / scale.y};
                    }
                }
            }
            return best;
        }

        Vec2 scale_of(const FaceGeometry& f) {
            return {length(f.eu), length(f.ev)};
        }

    }  // namespace

    Reconstruction::Reconstruction(const CellGeometry& geometry, const CellEntries& entries)
        : geometry_(geometry), entries_(entries) {
        axes_[0].resize(entries.pieces.size());
        for (std::size_t p = 0; p < entries.pieces.size(); ++p) {
            const EntryPiece& piece = entries.pieces[p];
            const Vec2 scale = scale_of(geometry.faces[static_cast<std::size_t>(piece.face)]);
            Real total = 0.0;
            Vec2 c{};
            for (const Polygon& poly : piece.polygons) {
                if (poly.size() < 3) {
                    continue;
                }
                // The polygon's area centroid in the metric coordinates (not the mean of its
                // vertices: the nodal functions are exact for a linear field about the centroid).
                Vec2 m{};
                Real twice = 0.0;
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    const Vec2 u = metric(poly[i], scale), w = metric(poly[(i + 1) % poly.size()], scale);
                    const Real cr = u.x * w.y - w.x * u.y;
                    twice += cr;
                    m = m + cr * (u + w);
                }
                if (twice != 0.0) {
                    m = (1.0 / (3.0 * twice)) * m;
                } else {
                    m = Vec2{};
                    for (const Vec2& v : poly) {
                        m = m + (1.0 / static_cast<Real>(poly.size())) * metric(v, scale);
                    }
                }
                const Real a = area(poly);
                c = c + a * m;
                total += a;
            }
            axes_[0][p].centre = total > 0.0 ? (1.0 / total) * c : Vec2{};
            Vec2 lo{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max()},
                 hi{-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max()};
            for (const Polygon& poly : piece.polygons) {
                for (const Vec2& v : poly) {
                    const Vec2 m = metric(v, scale);
                    lo = {std::min(lo.x, m.x), std::min(lo.y, m.y)};
                    hi = {std::max(hi.x, m.x), std::max(hi.y, m.y)};
                }
            }
            axes_[0][p].extent = {hi.x - lo.x, hi.y - lo.y};
            axes_[0][p].reach = 0.5 * std::sqrt(piece.area);
        }
        axes_[1] = axes_[0];
        link(0, nullptr);
        link(1, nullptr);
    }

    void Reconstruction::set_dark(const std::vector<char>& dark_in, const std::vector<char>& dark_out) {
        link(0, &dark_out);
        link(1, &dark_in);
    }

    void Reconstruction::link(int side, const std::vector<char>* dark) {
        std::vector<AxisInfo>& axes = axes_[side];
        std::vector<std::vector<EntryNeighbour>>& links = link_[side];
        links = entries_.neighbours;
        if (dark != nullptr) {
            for (std::size_t p = 0; p < entries_.pieces.size() && p < entries_.across.size(); ++p) {
                for (const EntryNeighbour& n : entries_.across[p]) {
                    if (!(*dark)[p] && !(*dark)[static_cast<std::size_t>(n.piece)]) {
                        links[p].push_back(n);
                    }
                }
                std::sort(links[p].begin(), links[p].end(),
                          [](const EntryNeighbour& x, const EntryNeighbour& y) { return x.piece < y.piece; });
            }
        }
        for (std::size_t p = 0; p < entries_.pieces.size(); ++p) {
            AxisInfo& info = axes[p];
            info.lo[0] = info.lo[1] = info.hi[0] = info.hi[1] = -1;
            info.d_lo[0] = info.d_lo[1] = info.d_hi[0] = info.d_hi[1] = 0.0;
            Real lo_edge[2] = {0, 0}, hi_edge[2] = {0, 0};
            for (const EntryNeighbour& n : links[p]) {
                const Vec2 d = axes[static_cast<std::size_t>(n.piece)].centre - info.centre;
                const int axis = std::fabs(d.x) >= std::fabs(d.y) ? 0 : 1;
                const Real along = axis == 0 ? d.x : d.y;
                if (along < 0 && n.length > lo_edge[axis]) {
                    lo_edge[axis] = n.length;
                    info.lo[axis] = n.piece;
                    info.d_lo[axis] = -along;
                } else if (along > 0 && n.length > hi_edge[axis]) {
                    hi_edge[axis] = n.length;
                    info.hi[axis] = n.piece;
                    info.d_hi[axis] = along;
                }
            }
        }
    }

    Vec2 Reconstruction::square_point(int face, Vec3 w) const {
        const Frame f = geometry_.faces[static_cast<std::size_t>(face)].frame();
        return disc_to_square({dot(w, f.t1), dot(w, f.t2)});
    }

    std::vector<std::pair<int, Real>> Reconstruction::position_weights(int side, int piece, Vec2 st) const {
        const EntryPiece& own = entries_.pieces[static_cast<std::size_t>(piece)];
        const FaceGeometry& face = geometry_.faces[static_cast<std::size_t>(own.face)];
        const Vec2 scale = scale_of(face);
        // The pieces near: the piece, its neighbours and theirs.
        std::vector<int> ring{piece};
        for (int pass = 0; pass < 2; ++pass) {
            const std::size_t have = ring.size();
            for (std::size_t k = 0; k < have; ++k) {
                for (const EntryNeighbour& n : link_[side][static_cast<std::size_t>(ring[k])]) {
                    ring.push_back(n.piece);
                }
            }
            std::sort(ring.begin(), ring.end());
            ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
        }
        std::vector<std::pair<int, Real>> position;
        for (const int q : ring) {
            const EntryPiece& pq = entries_.pieces[static_cast<std::size_t>(q)];
            Vec2 where;
            const Real d = nearest_in(pq.polygons, st, scale, &where);
            // Across an edge between unequal pieces both use the mean of the two sizes (the weight one gives
            // the other is the weight the other gives it).
            const Real h = 0.25 * (std::sqrt(own.area) + std::sqrt(pq.area));
            const Real psi = q == piece ? Real(1.0) : std::max<Real>(0.0, 1.0 - d / h);
            if (psi > 0.0) {
                position.push_back({q, psi});
            }
        }
        return position;
    }

    void Reconstruction::weights(bool in, int piece, Vec2 st, Vec2 sq,
                                 std::vector<Term>* out) const {
        out->clear();
        const int K = geometry_.K;
        const std::vector<std::pair<int, Real>> position = position_weights(in ? 1 : 0, piece, st);
        Real total = 0.0;
        for (const auto& pw : position) {
            total += pw.second;
        }
        // The tent of the squares: the neighbouring centres, the edge squares holding the edge.
        const auto tent = [K](Real t, int* i0, Real* f) {
            const Real x = t * K - 0.5;
            const int lo = static_cast<int>(std::floor(x));
            *f = x - lo;
            *i0 = lo;
        };
        int iu0, iv0;
        Real fu, fv;
        tent(sq.x, &iu0, &fu);
        tent(sq.y, &iv0, &fv);
        struct SquareWeight {
            int square;
            Real weight;
        };
        std::vector<SquareWeight> squares;
        for (int b = 0; b < 2; ++b) {
            for (int a = 0; a < 2; ++a) {
                const Real w = (a ? fu : 1.0 - fu) * (b ? fv : 1.0 - fv);
                if (!(w > 0.0)) {
                    continue;
                }
                const int iu = std::clamp(iu0 + a, 0, K - 1), iv = std::clamp(iv0 + b, 0, K - 1);
                const int square = iu + K * iv;
                bool merged = false;
                for (SquareWeight& s : squares) {
                    if (s.square == square) {
                        s.weight += w;
                        merged = true;
                    }
                }
                if (!merged) {
                    squares.push_back({square, w});
                }
            }
        }
        Real sum = 0.0;
        for (const auto& [q, psi] : position) {
            const EntryGroup& g = in ? entries_.in_group[static_cast<std::size_t>(q)]
                                     : entries_.out_group[static_cast<std::size_t>(q)];
            if (g.count != K * K) {
                continue;
            }
            for (const SquareWeight& s : squares) {
                const Real w = psi / total * s.weight;
                out->push_back({g.first + s.square, w});
                sum += w;
            }
        }
        for (Term& t : *out) {
            t.weight /= sum;
        }
    }

    void Reconstruction::reading_line(int in_entry, Vec3 from, Vec2* st, Vec2* sq) const {
        const EntryRef ref = entries_.in_ref[static_cast<std::size_t>(in_entry)];
        const EntryPiece& piece = entries_.pieces[static_cast<std::size_t>(ref.piece)];
        const FaceGeometry& face = geometry_.faces[static_cast<std::size_t>(piece.face)];
        const Frame f = face.frame();
        const int K = geometry_.K;
        const Vec2 centre{static_cast<Real>((ref.square % K + 0.5) / K),
                          static_cast<Real>((ref.square / K + 0.5) / K)};
        // The line from the reader along the reverse of the square's centre direction (which
        // enters the cell) to the face's plane.
        const Vec3 into = face_square_direction(f, centre, false);
        const Vec3 d = -1.0 * into;
        const Real along = dot(d, f.m);
        const Vec2 scale = scale_of(face);
        Vec2 hit = piece.polygons.empty() || piece.polygons.front().empty()
                       ? Vec2{}
                       : piece.polygons.front().front();
        bool met = false;
        if (along > 0.0) {
            const Real t = dot(face.origin - from, f.m) / along;
            if (t >= 0.0) {
                hit = face.coords(from + t * d);
                met = true;
            }
        }
        Vec2 where = hit;
        if (met) {
            nearest_in(piece.polygons, hit, scale, &where);
        } else {
            // The plane is not ahead of the reader along that direction: the piece's own
            // first vertex stands for it and the square's own centre is the direction.
            *st = where;
            *sq = centre;
            return;
        }
        *st = where;
        const Vec3 toward = face.point(where) - from;
        const Real len = length(toward);
        if (len > 0.0 && (where.x != hit.x || where.y != hit.y)) {
            const Vec3 w = (-1.0 / len) * toward;
            *sq = disc_to_square({dot(w, f.t1), dot(w, f.t2)});
        } else {
            *sq = centre;
        }
    }

}  // namespace bolt

namespace bolt {

    namespace {

        // u_0 continued by g x distance from the two values nearest the edge, per channel limited to
        // [0, u_0 + |u_0 - u_1|].
        Colour extrapolated(Colour u0, Colour u1, Real spacing, Real distance) {
            const auto one = [&](Real a, Real b) {
                const Real e = a + (a - b) / spacing * distance;
                return std::clamp<Real>(e, 0.0, a + std::fabs(a - b));
            };
            return {one(u0.x, u1.x), one(u0.y, u1.y), one(u0.z, u1.z)};
        }

    }  // namespace

    Colour Reconstruction::value(bool in, int piece, Vec2 st, Vec2 sq, EdgeMode edge,
                                 const std::function<Colour(int)>& at) const {
        const int K = geometry_.K;
        const std::vector<std::pair<int, Real>> position = position_weights(in ? 1 : 0, piece, st);
        Real total = 0.0;
        for (const auto& pw : position) {
            total += pw.second;
        }
        const auto group = [&](int q) {
            return in ? entries_.in_group[static_cast<std::size_t>(q)]
                      : entries_.out_group[static_cast<std::size_t>(q)];
        };
        const EntryPiece& own = entries_.pieces[static_cast<std::size_t>(piece)];
        const Vec2 scale = scale_of(geometry_.faces[static_cast<std::size_t>(own.face)]);
        // The nodal function of piece q in square k at the point: u_q + g_q . (x - c_q), the slope per axis
        // from the neighbours along it, limited (see EdgeMode).
        const auto nodal = [&](int q, int k) {
            const EntryGroup g = group(q);
            const AxisInfo& a = axes_[in ? 1 : 0][static_cast<std::size_t>(q)];
            const Colour u = at(g.first + k);
            const Vec2 offset = metric(st, scale) - a.centre;
            Colour slope[2];
            Colour bound[2];
            for (int axis = 0; axis < 2; ++axis) {
                const bool have_lo = a.lo[axis] >= 0 && a.d_lo[axis] > 0.0 && group(a.lo[axis]).count == K * K;
                const bool have_hi = a.hi[axis] >= 0 && a.d_hi[axis] > 0.0 && group(a.hi[axis]).count == K * K;
                Colour u_lo = u, u_hi = u;
                if (have_lo) {
                    u_lo = at(group(a.lo[axis]).first + k);
                }
                if (have_hi) {
                    u_hi = at(group(a.hi[axis]).first + k);
                }
                if (have_lo && have_hi) {
                    slope[axis] = (1.0 / (a.d_lo[axis] + a.d_hi[axis])) * (u_hi - u_lo);
                } else if (have_lo) {
                    slope[axis] = (1.0 / a.d_lo[axis]) * (u - u_lo);
                } else if (have_hi) {
                    slope[axis] = (1.0 / a.d_hi[axis]) * (u_hi - u);
                }
                const Real r = 0.5 * (axis == 0 ? a.extent.x : a.extent.y) + a.reach;
                bound[axis] = r * Colour{1.0, 1.0, 1.0};
                // The slope is limited MONOTONE (core/slope_limit.hpp): the linear light about u over the reach
                // (+- slope x r) stays within the range of u and its neighbours along the axis, so a plateau
                // beside a jump (u at an end of the range) gets slope 0 and no overshoot is read.
                // A piece with a neighbour on one side only along the axis has the ONE-SIDED EXTRAPOLATED
                // range: the missing side's value is the neighbour's mirrored about u, so that a linear
                // field is never limited at a part's end (the rule of the other users of the limiter).
                for (int ch = 0; ch < 3; ++ch) {
                    const Real below = have_lo ? u_lo[ch] : (have_hi ? 2.0 * u[ch] - u_hi[ch] : u[ch]);
                    const Real above = have_hi ? u_hi[ch] : (have_lo ? 2.0 * u[ch] - u_lo[ch] : u[ch]);
                    const Real lo = std::min({u[ch], below, above});
                    const Real hi = std::max({u[ch], below, above});
                    const Real keep = monotone_scale(u[ch], lo, hi, std::fabs(slope[axis][ch]) * r);
                    (ch == 0 ? slope[axis].x : ch == 1 ? slope[axis].y : slope[axis].z) *= keep;
                }
            }
            // Non-negative: the two axes' excursions together stay within u_q.
            Colour result = u;
            for (int ch = 0; ch < 3; ++ch) {
                const Real total = std::fabs(slope[0][ch]) * bound[0][ch] + std::fabs(slope[1][ch]) * bound[1][ch];
                Real keep = total > u[ch] ? (total > 0.0 ? std::max<Real>(0.0, u[ch]) / total : Real(0.0)) : Real(1.0);
                const Real delta = keep * (slope[0][ch] * offset.x + slope[1][ch] * offset.y);
                (ch == 0 ? result.x : ch == 1 ? result.y : result.z) += delta;
            }
            return result;
        };
        // The value of square k at the point's position: with linear precision (EXTRAPOLATED) the weighted
        // sum of the pieces' nodal functions; HELD the convex combination of their values.
        const auto at_square = [&](int k) {
            // The weights of the pieces that hold the squares sum to one (a constant stays a
            // constant where a neighbour holds none).
            Colour v{};
            Real used = 0.0;
            for (const auto& [q, psi] : position) {
                const EntryGroup g = group(q);
                if (g.count == K * K) {
                    v = v + psi * (edge == EdgeMode::EXTRAPOLATED ? nodal(q, k) : at(g.first + k));
                    used += psi;
                }
            }
            return used > 0.0 ? (1.0 / used) * v : Colour{};
        };
        // The squares: the tent over the nearest centres; beyond the outermost centre along an axis
        // (the hemisphere's edge) the continuation from the two nearest squares of that row.
        const Real xu = sq.x * K - 0.5, xv = sq.y * K - 0.5;
        const auto along_u = [&](int jv) {
            const int lo = static_cast<int>(std::floor(xu));
            const Real f = xu - lo;
            if (xu < 0.0 || xu > K - 1) {
                const bool low = xu < 0.0;
                const int e = low ? 0 : K - 1, nx = low ? 1 : K - 2;
                const Colour edge_value = at_square(e + K * jv);
                if (edge == EdgeMode::EXTRAPOLATED && K >= 2) {
                    return extrapolated(edge_value, at_square(nx + K * jv), 1.0, low ? -xu : xu - (K - 1));
                }
                return edge_value;
            }
            const int a = std::clamp(lo, 0, K - 1), b = std::clamp(lo + 1, 0, K - 1);
            return (1.0 - f) * at_square(a + K * jv) + f * at_square(b + K * jv);
        };
        const auto along_v = [&]() {
            const int lo = static_cast<int>(std::floor(xv));
            const Real f = xv - lo;
            const auto row = [&](int j) { return along_u(std::clamp(j, 0, K - 1)); };
            if (xv < 0.0 || xv > K - 1) {
                const bool low = xv < 0.0;
                const int e = low ? 0 : K - 1, nx = low ? 1 : K - 2;
                const Colour edge_value = row(e);
                if (edge == EdgeMode::EXTRAPOLATED && K >= 2) {
                    return extrapolated(edge_value, row(nx), 1.0, low ? -xv : xv - (K - 1));
                }
                return edge_value;
            }
            return (1.0 - f) * row(lo) + f * row(lo + 1);
        };
        return along_v();
    }

}  // namespace bolt
