#include "bolt/empty/table.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // An affine function of the emitting plane's (s, t): value + grad . (st - at).
        struct Affine {
            Real value = 0.0;
            Vec2 grad;
            Vec2 at;
            Real operator()(Vec2 st) const { return value + dot(grad, st - at); }
        };

        // The half-plane f >= 0; `always` / `never` when f is constant.
        struct Side {
            bool always = false, never = false;
            HalfPlane h;
        };

        Side positive(const Affine& f) {
            const Real g2 = dot(f.grad, f.grad);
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

        bool overlap(const Polygon& a, Vec2 lo, Vec2 hi) {
            Vec2 alo, ahi;
            bounds(a, alo, ahi);
            return alo.x <= hi.x && lo.x <= ahi.x && alo.y <= hi.y && lo.y <= ahi.y;
        }

    }  // namespace

    ReceiverIndex::ReceiverIndex(const Interface& itf) {
        for (const PositionPiece& p : itf.pieces) {
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& poly : p.polygons) {
                Vec2 a, b;
                bounds(poly, a, b);
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
            }
            piece_lo_.push_back(lo);
            piece_hi_.push_back(hi);
        }
        for (const Region& reg : itf.regions) {
            Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
            for (int f = 0; f < reg.face_count(); ++f) {
                for (const Vec3 p : reg.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
                }
            }
            const Real w = numerics().receiver_tree_pad * std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z});
            lo_.push_back(lo - Vec3{w, w, w});
            hi_.push_back(hi + Vec3{w, w, w});
        }
        for (int i = 0; i < static_cast<int>(lo_.size()); ++i) {
            members_.push_back(i);
        }
        if (!members_.empty()) {
            build(0, static_cast<int>(members_.size()));
        }
    }

    int ReceiverIndex::build(int begin, int end) {
        const int id = static_cast<int>(nodes_.size());
        nodes_.emplace_back();
        Vec3 lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
        for (int i = begin; i < end; ++i) {
            const int m = members_[i];
            lo = {std::min(lo.x, lo_[m].x), std::min(lo.y, lo_[m].y), std::min(lo.z, lo_[m].z)};
            hi = {std::max(hi.x, hi_[m].x), std::max(hi.y, hi_[m].y), std::max(hi.z, hi_[m].z)};
        }
        nodes_[id].lo = lo;
        nodes_[id].hi = hi;
        if (end - begin <= 2) {
            nodes_[id].first = begin;
            nodes_[id].count = end - begin;
            return id;
        }
        // Split at the median of the boxes' centres along the longest side.
        const Vec3 ext = hi - lo;
        const int axis = ext.x >= ext.y && ext.x >= ext.z ? 0 : (ext.y >= ext.z ? 1 : 2);
        const int mid = (begin + end) / 2;
        std::nth_element(members_.begin() + begin, members_.begin() + mid, members_.begin() + end,
                         [&](int a, int b) {
                             return lo_[a][axis] + hi_[a][axis] < lo_[b][axis] + hi_[b][axis];
                         });
        const int left = build(begin, mid);
        const int right = build(mid, end);
        nodes_[id].first = left;
        nodes_[id].second = right;
        return id;
    }

    void ReceiverIndex::candidates(const PlaneCoords& pe, Vec3 at3, Vec3 ne, Real dne, Vec3 d,
                                   Vec2 plo, Vec2 phi, std::vector<int>* out) const {
        out->clear();
        if (nodes_.empty()) {
            return;
        }
        // The shadow of a box: its eight corners carried along d onto the plane; the
        // box's subtree is left when their bounding box misses the piece's.
        auto meets = [&](Vec3 lo, Vec3 hi) {
            Vec2 a{INFINITY, INFINITY}, b{-INFINITY, -INFINITY};
            for (int c = 0; c < 8; ++c) {
                const Vec3 x{(c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z};
                const Real back = dot(x - at3, ne) / dne;
                const Vec2 st = pe.coords(x - back * d);
                a = {std::min(a.x, st.x), std::min(a.y, st.y)};
                b = {std::max(b.x, st.x), std::max(b.y, st.y)};
            }
            return a.x <= phi.x && plo.x <= b.x && a.y <= phi.y && plo.y <= b.y;
        };
        std::vector<int> stack{0};
        while (!stack.empty()) {
            const Node& node = nodes_[stack.back()];
            stack.pop_back();
            if (!meets(node.lo, node.hi)) {
                continue;
            }
            if (node.count > 0) {
                for (int i = node.first; i < node.first + node.count; ++i) {
                    out->push_back(members_[i]);
                }
            } else {
                stack.push_back(node.first);
                stack.push_back(node.second);
            }
        }
        std::sort(out->begin(), out->end());
    }

    Landing land(const Interface& itf, int piece_id, Vec3 d) {
        return land(itf, ReceiverIndex(itf), piece_id, d);
    }

    Landing land(const Interface& itf, const ReceiverIndex& index, int piece_id, Vec3 d) {
        Landing out;
        const PositionPiece& piece = itf.pieces[piece_id];
        const PlaneCoords pe = itf.plane(piece.cell, piece.face);
        const Vec3 ne = itf.regions[piece.cell].face(piece.face).normal;
        const Real dne = dot(d, ne);
        const Real piece_area = area(piece.polygons);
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
        // The receivers: every face of every other region that d enters, among the regions
        // whose shadow can meet the piece (the index's candidates, in increasing index).
        std::vector<Receiver> rec;
        std::vector<int> near;
        index.candidates(pe, at3, ne, dne, d, plo, phi, &near);
        for (const int c : near) {
            if (c == piece.cell) {
                continue;
            }
            for (int f = 0; f < itf.face_count(c); ++f) {
                out.faces_tested += 1;
                const RegionFace rf = itf.regions[c].face(f);
                const Real dn = dot(d, rf.normal);
                if (!(dn < 0.0)) {
                    continue;
                }
                // The receiving face's polygon (a box's face: its rectangle's corners)
                // carried along d onto the emitting plane.
                std::vector<Vec3> corners;
                if (itf.regions[c].is_box()) {
                    for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                        corners.push_back(rf.point(st));
                    }
                } else {
                    corners = itf.regions[c].polygon(f);
                }
                Polygon shadow;
                for (const Vec3 x : corners) {
                    const Real back = dot(x - at3, ne) / dne;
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
                out.splits += 1;
                split(fr.poly, hs, inside, outside);
                out.splits_idle += inside.empty() ? 1 : 0;
                for (Polygon& o : outside) {
                    next.push_back({std::move(o), fr.owner});
                }
                if (!inside.empty()) {
                    next.push_back({std::move(inside), r});
                }
            }
            frags = std::move(next);
        }
        out.receivers = static_cast<long>(rec.size());
        {
            std::vector<char> took(rec.size(), 0);
            for (const Fragment& fr : frags) {
                if (fr.owner >= 0) {
                    took[fr.owner] = 1;
                }
            }
            for (const char t : took) {
                out.receivers_idle += t ? 0 : 1;
            }
        }
        // Each owned fragment carried to its receiving face and divided by its pieces.
        std::map<int, Real> shares;
        for (const Fragment& fr : frags) {
            const Real share = area(fr.poly) / piece_area;
            if (fr.owner < 0) {
                out.sink += share;
                continue;
            }
            // A fragment under 1e-12 of the piece is a rounding sliver of a shadow's edge
            // (as a piece): it stays in `lost`.
            if (share < numerics().landing_fragment_sliver) {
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
            const Real there_area = area(there);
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
            Real landed = 0.0;
            const auto& grid = itf.grid[fi];
            const std::vector<std::pair<int, Real>> squares =
                squares_holding(itf.regions[rv.cell].frame(rv.face), d,
                                  itf.K_of(rv.cell));
            for (int iv = v0; iv <= v1; ++iv) {
                for (int iu = u0; iu <= u1; ++iu) {
                    for (const int pid : grid[iu + nu * iv]) {
                        // A piece whose bounding box misses the fragment's cannot meet it.
                        const Vec2 qlo = index.piece_lo(pid), qhi = index.piece_hi(pid);
                        if (qlo.x > hi.x || lo.x > qhi.x || qlo.y > hi.y || lo.y > qhi.y) {
                            continue;
                        }
                        out.piece_tests += 1;
                        const PositionPiece& rp = itf.pieces[pid];
                        const Part& part = itf.parts[rp.part];
                        if (part.shared) {
                            continue;
                        }
                        Real a = 0.0, own = 0.0;
                        for (const Polygon& poly : rp.polygons) {
                            a += area(intersect_convex(there, poly));
                            own += area(poly);
                        }
                        // Under 1e-12 of the smaller of the two: they touch along an edge,
                        // a rounding sliver (as a piece); it stays in `lost`.
                        if (a <= numerics().landing_touch_overlap * std::min(own, there_area)) {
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

    EmptyTable empty_table(const Interface& itf, int q, int s) {
        if (s < 1) {
            throw std::invalid_argument("empty_table: s must be at least 1");
        }
        EmptyTable t;
        t.q = q;
        t.s = s;
        const int ne = itf.entry_count();
        t.sink.assign(ne, 0.0);
        t.lost.assign(ne, 0.0);
        const int P = static_cast<int>(itf.pieces.size());
        std::vector<Triplets> by_piece(P);
        std::vector<EmptyTable::Counts> counted(P);
        const Real w = 1.0 / static_cast<Real>(q * q);
        const ReceiverIndex index(itf);
#pragma omp parallel for schedule(dynamic)
        for (int p = 0; p < P; ++p) {
            const PositionPiece& piece = itf.pieces[p];
            if (itf.parts[piece.part].shared) {
                continue;
            }
            const Frame frame = itf.regions[piece.cell].frame(piece.face);
            // The q rule in the squares of the sending cell's own K.
            const int K = itf.K_of(piece.cell);
            for (int k = 0; k < K * K; ++k) {
                const int ku = k % K, kv = k / K;
                std::map<int, Real> column;
                Real sink = 0.0, lost = 0.0;
                std::vector<Vec3> sub(static_cast<std::size_t>(s) * s);
                for (int b = 0; b < q; ++b) {
                    for (int a = 0; a < q; ++a) {
                        const Vec2 c{Real((ku + (a + 0.5) / q) / K), Real((kv + (b + 0.5) / q) / K)};
                        const Landing l =
                            land(itf, index, p, face_square_direction(frame, c, true));
                        EmptyTable::Counts& n = counted[p];
                        n.directions += 1;
                        n.faces_tested += l.faces_tested;
                        n.receivers += l.receivers;
                        n.receivers_idle += l.receivers_idle;
                        n.splits += l.splits;
                        n.splits_idle += l.splits_idle;
                        n.piece_tests += l.piece_tests;
                        if (s == 1) {
                            for (size_t i = 0; i < l.entries.size(); ++i) {
                                column[l.entries[i]] += w * l.shares[i];
                            }
                        } else {
                            // The sub-directions of the sub-square this direction stands
                            // for; each landed share divided among their receiving squares.
                            for (int j = 0; j < s; ++j) {
                                for (int i = 0; i < s; ++i) {
                                    const Vec2 u{Real((ku + (a + (i + 0.5) / s) / q) / K),
                                                 Real((kv + (b + (j + 0.5) / s) / q) / K)};
                                    sub[i + s * j] = face_square_direction(frame, u, true);
                                }
                            }
                            const Real ws = w / static_cast<Real>(s * s);
                            for (size_t i = 0; i < l.entries.size(); ++i) {
                                const int rp = itf.entry_piece(l.entries[i]);
                                const PositionPiece& r = itf.pieces[rp];
                                const Frame fr = itf.regions[r.cell].frame(r.face);
                                const int Kr = itf.K_of(r.cell);
                                for (const Vec3 dsub : sub) {
                                    for (const auto& [sq, sw] : squares_holding(fr, dsub, Kr)) {
                                        column[itf.entry(rp, SIDE_IN, sq)] +=
                                            ws * sw * l.shares[i];
                                    }
                                }
                            }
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
        for (const EmptyTable::Counts& n : counted) {
            t.counts.directions += n.directions;
            t.counts.faces_tested += n.faces_tested;
            t.counts.receivers += n.receivers;
            t.counts.receivers_idle += n.receivers_idle;
            t.counts.splits += n.splits;
            t.counts.splits_idle += n.splits_idle;
            t.counts.piece_tests += n.piece_tests;
        }
        for (const Triplets& b : by_piece) {
            t.G.rows.insert(t.G.rows.end(), b.rows.begin(), b.rows.end());
            t.G.cols.insert(t.G.cols.end(), b.cols.begin(), b.cols.end());
            t.G.vals.insert(t.G.vals.end(), b.vals.begin(), b.vals.end());
        }
        t.counts.values = static_cast<long>(t.G.vals.size());
        return t;
    }

}  // namespace bolt
