#include "bolt/backend/read/reconstruct.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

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
        : geometry_(geometry), entries_(entries) {}

    Vec2 Reconstruction::square_point(int face, Vec3 w) const {
        const Frame f = geometry_.faces[static_cast<std::size_t>(face)].frame();
        return disc_to_square({dot(w, f.t1), dot(w, f.t2)});
    }

    void Reconstruction::weights(bool in, int piece, Vec2 st, Vec2 sq,
                                 std::vector<Term>* out) const {
        out->clear();
        const EntryPiece& own = entries_.pieces[static_cast<std::size_t>(piece)];
        const FaceGeometry& face = geometry_.faces[static_cast<std::size_t>(own.face)];
        const Vec2 scale = scale_of(face);
        const int K = geometry_.K;
        // The pieces near: the piece, its neighbours and theirs.
        std::vector<int> ring{piece};
        for (int pass = 0; pass < 2; ++pass) {
            const std::size_t have = ring.size();
            for (std::size_t k = 0; k < have; ++k) {
                for (const EntryNeighbour& n :
                     entries_.neighbours[static_cast<std::size_t>(ring[k])]) {
                    ring.push_back(n.piece);
                }
            }
            std::sort(ring.begin(), ring.end());
            ring.erase(std::unique(ring.begin(), ring.end()), ring.end());
        }
        std::vector<std::pair<int, Real>> position;
        Real total = 0.0;
        for (const int q : ring) {
            const EntryPiece& pq = entries_.pieces[static_cast<std::size_t>(q)];
            Vec2 where;
            const Real d = nearest_in(pq.polygons, st, scale, &where);
            const Real h = 0.5 * std::sqrt(pq.area);
            const Real psi = q == piece ? Real(1.0) : std::max<Real>(0.0, 1.0 - d / h);
            if (psi > 0.0) {
                position.push_back({q, psi});
                total += psi;
            }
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
