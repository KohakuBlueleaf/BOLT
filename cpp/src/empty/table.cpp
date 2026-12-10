#include "bolt/empty/table.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // An affine function of the emitting plane's (s, t): value + grad . (st - at).
        struct Affine {
            double value = 0.0;
            Vec2 grad;
            Vec2 at;
            double operator()(Vec2 st) const { return value + dot(grad, st - at); }
        };

        // The half-plane f >= 0; `always` / `never` when f is constant.
        struct Side {
            bool always = false, never = false;
            HalfPlane h;
        };

        Side positive(const Affine& f) {
            const double g2 = dot(f.grad, f.grad);
            if (g2 == 0.0) {
                return {f.value > 0.0, f.value <= 0.0, {}};
            }
            return {false, false, {f.grad, f.at - (f.value / g2) * f.grad}};
        }

        // The polygon cut by half-planes: the part inside all, and the convex pieces of the
        // rest (each outside one half-plane and inside those before it).
        void split(const Polygon& p, const std::vector<HalfPlane>& hs, Polygon& inside,
                   std::vector<Polygon>& outside) {
            Polygon rest = p;
            for (const HalfPlane& h : hs) {
                Polygon out = clip(rest, h.flipped());
                if (signed_area(out) > 0.0) {
                    outside.push_back(std::move(out));
                }
                rest = clip(rest, h);
                if (rest.empty()) {
                    break;
                }
            }
            inside = signed_area(rest) > 0.0 ? std::move(rest) : Polygon{};
        }

        struct Receiver {
            int cell, face;
            Polygon shadow;  // the face projected along d onto the emitting plane
            Vec2 lo, hi;     // the shadow's bounding box
            Affine depth;    // distance along d from the emitting plane to the face's plane
        };

        struct Fragment {
            Polygon poly;
            int owner;  // receiver index, or -1: meets nothing yet
        };

        // The receiving squares of a direction and their shares: its square, or, when it lies
        // within 1e-12 of an interior boundary of the receiving K x K (the q rule of a cell
        // with other counts can put a point exactly there between aligned faces), the two or
        // four squares that meet there, equally: the rule's sub-square about such a point lies
        // half in each, so the share is exact there and rounding decides nothing.
        std::vector<std::pair<int, double>> receiving_squares(const Frame& f, Vec3 d, int K) {
            const Vec2 t = disc_to_square({dot(d, f.t1), dot(d, f.t2)});
            auto cells = [K](double x) {
                const double y = x * K, r = std::round(y);
                if (r > 0.0 && r < K && std::fabs(y - r) <= 1e-12 * K) {
                    return std::vector<int>{static_cast<int>(r) - 1, static_cast<int>(r)};
                }
                return std::vector<int>{interval_of(x, K)};
            };
            const std::vector<int> us = cells(t.x), vs = cells(t.y);
            if (us.size() == 1 && vs.size() == 1) {
                return {{face_square_of(f, d, K), 1.0}};
            }
            const double w = 1.0 / static_cast<double>(us.size() * vs.size());
            std::vector<std::pair<int, double>> out;
            for (const int v : vs) {
                for (const int u : us) {
                    out.push_back({u + K * v, w});
                }
            }
            return out;
        }

        bool overlap(const Polygon& a, Vec2 lo, Vec2 hi) {
            Vec2 alo, ahi;
            bounds(a, alo, ahi);
            return alo.x <= hi.x && lo.x <= ahi.x && alo.y <= hi.y && lo.y <= ahi.y;
        }

    }  // namespace

    Landing land(const Interface& itf, int piece_id, Vec3 d) {
        Landing out;
        const PositionPiece& piece = itf.pieces[piece_id];
        const PlaneCoords pe = itf.plane(piece.cell, piece.face);
        const Vec3 ne = itf.regions[piece.cell].face(piece.face).normal;
        const double dne = dot(d, ne);
        const double piece_area = area(piece.polygons);
        Vec2 plo, phi;
        {
            plo = {INFINITY, INFINITY};
            phi = {-INFINITY, -INFINITY};
            for (const Polygon& p : piece.polygons) {
                Vec2 a, b;
                bounds(p, a, b);
                plo = {std::min(plo.x, a.x), std::min(plo.y, a.y)};
                phi = {std::max(phi.x, b.x), std::max(phi.y, b.y)};
            }
        }
        const Vec2 at = piece.polygons[0][0];
        const Vec3 at3 = pe.point(at);
        // The receivers: every face of every other region that d enters.
        std::vector<Receiver> rec;
        const int R = static_cast<int>(itf.regions.size());
        for (int c = 0; c < R; ++c) {
            if (c == piece.cell) {
                continue;
            }
            for (int f = 0; f < Region::FACES; ++f) {
                const RegionFace rf = itf.regions[c].face(f);
                const double dn = dot(d, rf.normal);
                if (!(dn < 0.0)) {
                    continue;
                }
                Polygon shadow;
                for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                    const Vec3 x = rf.point(st);
                    const double back = dot(x - at3, ne) / dne;
                    shadow.push_back(pe.coords(x - back * d));
                }
                shadow = counter_clockwise(std::move(shadow));
                if (!overlap(shadow, plo, phi)) {
                    continue;
                }
                // depth(st) = (origin_r - Y(st)) . n_r / (d . n_r)
                Affine depth;
                depth.at = at;
                depth.value = dot(rf.origin - at3, rf.normal) / dn;
                depth.grad = {-dot(pe.eu, rf.normal) / dn, -dot(pe.ev, rf.normal) / dn};
                const Side front = positive(depth);
                if (front.never) {
                    continue;
                }
                Vec2 lo, hi;
                bounds(shadow, lo, hi);
                rec.push_back({c, f, std::move(shadow), lo, hi, depth});
            }
        }
        // The partition: each receiver takes the fragments' parts inside its shadow, in front
        // of the emitting plane and nearer than their present owner (cut along the line where
        // the two planes meet), whatever the order of the receivers.
        std::vector<Fragment> frags;
        for (const Polygon& p : piece.polygons) {
            frags.push_back({p, -1});
        }
        for (int r = 0; r < static_cast<int>(rec.size()); ++r) {
            const Receiver& rv = rec[r];
            std::vector<HalfPlane> base;
            for (size_t i = 0; i < rv.shadow.size(); ++i) {
                base.push_back(left_of(rv.shadow[i], rv.shadow[(i + 1) % rv.shadow.size()]));
            }
            const Side front = positive(rv.depth);
            if (!front.always) {
                base.push_back(front.h);
            }
            std::vector<Fragment> next;
            for (Fragment& fr : frags) {
                std::vector<HalfPlane> hs = base;
                bool skip = false;
                if (fr.owner >= 0) {
                    const Affine& o = rec[fr.owner].depth;
                    Affine nearer;  // depth_owner - depth_r > 0
                    nearer.at = at;
                    nearer.value = o.value - rv.depth.value;
                    nearer.grad = o.grad - rv.depth.grad;
                    const Side s = positive(nearer);
                    if (s.never) {
                        skip = true;
                    } else if (!s.always) {
                        hs.push_back(s.h);
                    }
                }
                if (skip || !overlap(fr.poly, rv.lo, rv.hi)) {
                    next.push_back(std::move(fr));
                    continue;
                }
                Polygon inside;
                std::vector<Polygon> outside;
                split(fr.poly, hs, inside, outside);
                for (Polygon& o : outside) {
                    next.push_back({std::move(o), fr.owner});
                }
                if (!inside.empty()) {
                    next.push_back({std::move(inside), r});
                }
            }
            frags = std::move(next);
        }
        // Each owned fragment carried to its receiving face and divided by its pieces.
        std::map<int, double> shares;
        for (const Fragment& fr : frags) {
            const double share = area(fr.poly) / piece_area;
            if (fr.owner < 0) {
                out.sink += share;
                continue;
            }
            // A fragment under 1e-12 of the piece is a rounding sliver of a shadow's edge
            // (as a piece): it stays in `lost`.
            if (share < 1e-12) {
                out.lost += share;
                continue;
            }
            const Receiver& rv = rec[fr.owner];
            const PlaneCoords pr = itf.plane(rv.cell, rv.face);
            Polygon there;
            for (const Vec2 st : fr.poly) {
                there.push_back(pr.coords(pe.point(st) + rv.depth(st) * d));
            }
            there = counter_clockwise(std::move(there));
            const double there_area = area(there);
            if (there_area <= 0.0) {
                out.lost += share;
                continue;
            }
            Vec2 lo, hi;
            bounds(there, lo, hi);
            const int fi = itf.face_index(rv.cell, rv.face);
            const int nu = itf.face_nu[fi], nv = itf.face_nv[fi];
            const int u0 = interval_of(lo.x, nu), u1 = interval_of(hi.x, nu);
            const int v0 = interval_of(lo.y, nv), v1 = interval_of(hi.y, nv);
            double landed = 0.0;
            const auto& grid = itf.grid[fi];
            const std::vector<std::pair<int, double>> squares =
                receiving_squares(itf.regions[rv.cell].face(rv.face).frame(), d,
                                  itf.K_of(rv.cell));
            for (int iv = v0; iv <= v1; ++iv) {
                for (int iu = u0; iu <= u1; ++iu) {
                    for (const int pid : grid[iu + nu * iv]) {
                        const PositionPiece& rp = itf.pieces[pid];
                        const Part& part = itf.parts[rp.part];
                        if (part.shared) {
                            continue;
                        }
                        double a = 0.0, own = 0.0;
                        for (const Polygon& poly : rp.polygons) {
                            a += area(intersect_convex(there, poly));
                            own += area(poly);
                        }
                        // Under 1e-12 of the smaller of the two: they touch along an edge,
                        // a rounding sliver (as a piece); it stays in `lost`.
                        if (a <= 1e-12 * std::min(own, there_area)) {
                            continue;
                        }
                        landed += a;
                        for (const auto& [square, w] : squares) {
                            shares[itf.entry(pid, SIDE_IN, square)] += w * share * (a / there_area);
                        }
                    }
                }
            }
            out.lost += share * (1.0 - landed / there_area);
        }
        for (const auto& [e, s] : shares) {
            out.entries.push_back(e);
            out.shares.push_back(s);
        }
        return out;
    }

    EmptyTable empty_table(const Interface& itf, int q) {
        EmptyTable t;
        t.q = q;
        const int ne = itf.entry_count();
        t.sink.assign(ne, 0.0);
        t.lost.assign(ne, 0.0);
        const int P = static_cast<int>(itf.pieces.size());
        std::vector<Triplets> by_piece(P);
        const double w = 1.0 / static_cast<double>(q * q);
#pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < P; ++p) {
            const PositionPiece& piece = itf.pieces[p];
            if (itf.parts[piece.part].shared) {
                continue;
            }
            const Frame frame = itf.regions[piece.cell].face(piece.face).frame();
            // The q rule in the squares of the sending cell's own K.
            const int K = itf.K_of(piece.cell);
            for (int k = 0; k < K * K; ++k) {
                const int ku = k % K, kv = k / K;
                std::map<int, double> column;
                double sink = 0.0, lost = 0.0;
                for (int b = 0; b < q; ++b) {
                    for (int a = 0; a < q; ++a) {
                        const Vec2 s{(ku + (a + 0.5) / q) / K, (kv + (b + 0.5) / q) / K};
                        const Landing l = land(itf, p, face_square_direction(frame, s, true));
                        for (size_t i = 0; i < l.entries.size(); ++i) {
                            column[l.entries[i]] += w * l.shares[i];
                        }
                        sink += w * l.sink;
                        lost += w * l.lost;
                    }
                }
                const int col = itf.entry(p, SIDE_OUT, k);
                t.sink[col] = sink;
                t.lost[col] = lost;
                for (const auto& [row, v] : column) {
                    by_piece[p].rows.push_back(row);
                    by_piece[p].cols.push_back(col);
                    by_piece[p].vals.push_back(v);
                }
            }
        }
        for (const Triplets& b : by_piece) {
            t.G.rows.insert(t.G.rows.end(), b.rows.begin(), b.rows.end());
            t.G.cols.insert(t.G.cols.end(), b.cols.begin(), b.cols.end());
            t.G.vals.insert(t.G.vals.end(), b.vals.begin(), b.vals.end());
        }
        return t;
    }

}  // namespace bolt
