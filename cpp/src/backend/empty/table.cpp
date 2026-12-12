#include "bolt/backend/empty/table.hpp"

#include "bolt/unified/ray_share.hpp"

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

        // The polygon cut by the half-planes `hs` and then by `extra` (when not null): the
        // part inside all, and the convex pieces of the rest (each outside one half-plane
        // and inside those before it). A half-plane that holds the whole polygon or none of
        // it cuts nothing and copies nothing.
        void split(const Polygon& p, const std::vector<HalfPlane>& hs, const HalfPlane* extra,
                   Polygon& inside, std::vector<Polygon>& outside) {
            Polygon rest = p;
            bool tidied = false;
            const std::size_t count = hs.size() + (extra != nullptr ? 1 : 0);
            for (std::size_t k = 0; k < count; ++k) {
                const HalfPlane& h = k < hs.size() ? hs[k] : *extra;
                Real lo = INFINITY, hi = -INFINITY;
                for (const Vec2 v : rest) {
                    const Real f = h.value(v);
                    lo = std::min(lo, f);
                    hi = std::max(hi, f);
                }
                if (lo >= 0.0) {
                    if (!tidied) {
                        rest = tidy(std::move(rest));
                        tidied = true;
                        if (rest.empty()) {
                            break;
                        }
                    }
                    continue;
                }
                if (hi < 0.0) {
                    Polygon out = tidy(std::move(rest));
                    if (signed_area(out) > 0.0) {
                        outside.push_back(std::move(out));
                    }
                    rest.clear();
                    break;
                }
                Polygon out = clip(rest, h.flipped());
                if (signed_area(out) > 0.0) {
                    outside.push_back(std::move(out));
                }
                rest = clip(rest, h);
                tidied = true;
                if (rest.empty()) {
                    break;
                }
            }
            inside = signed_area(rest) > 0.0 ? std::move(rest) : Polygon{};
        }

        // Sums by key: the values are appended and summed by key at the end (ascending
        // key; each key's values in the order they were added), with no node a value.
        struct Sums {
            std::vector<std::pair<int, Real>> items;
            void add(int key, Real value) { items.emplace_back(key, value); }
            std::vector<std::pair<int, Real>> done() {
                std::stable_sort(items.begin(), items.end(),
                                 [](const std::pair<int, Real>& x, const std::pair<int, Real>& y) {
                                     return x.first < y.first;
                                 });
                std::vector<std::pair<int, Real>> out;
                for (std::size_t i = 0; i < items.size();) {
                    const int key = items[i].first;
                    Real sum = items[i].second;
                    for (++i; i < items.size() && items[i].first == key; ++i) {
                        sum += items[i].second;
                    }
                    out.emplace_back(key, sum);
                }
                return out;
            }
        };

        // The area of the convex `there` inside the convex counter-clockwise `poly`: with no
        // clipping when every vertex of `there` lies inside all of poly's edges (it is
        // `there`'s own area) or all lie outside one (none); otherwise the intersection.
        Real overlap_area(const Polygon& there, Real there_area, const Polygon& poly) {
            bool cuts = false;
            const std::size_t n = poly.size();
            for (std::size_t i = 0; i < n; ++i) {
                const HalfPlane h = left_of(poly[i], poly[(i + 1) % n]);
                Real lo = INFINITY, hi = -INFINITY;
                for (const Vec2 v : there) {
                    const Real f = h.value(v);
                    lo = std::min(lo, f);
                    hi = std::max(hi, f);
                }
                if (hi < 0.0) {
                    return 0.0;
                }
                cuts = cuts || lo < 0.0;
            }
            if (!cuts) {
                return there_area;
            }
            // `there` clipped by each edge in turn (Sutherland-Hodgman) in two buffers kept
            // by the thread: the same polygon as intersect_convex without its copies.
            static thread_local Polygon from, into;
            from.assign(there.begin(), there.end());
            for (std::size_t i = 0; i < n && from.size() >= 3; ++i) {
                const HalfPlane h = left_of(poly[i], poly[(i + 1) % n]);
                into.clear();
                const std::size_t m = from.size();
                for (std::size_t k = 0; k < m; ++k) {
                    const Vec2 a = from[k], b = from[(k + 1) % m];
                    const Real fa = h.value(a), fb = h.value(b);
                    if (fa >= 0.0) {
                        into.push_back(a);
                    }
                    if ((fa >= 0.0) != (fb >= 0.0)) {
                        into.push_back(a + (fa / (fa - fb)) * (b - a));
                    }
                }
                std::swap(from, into);
            }
            return from.size() >= 3 ? std::max<Real>(0.0, signed_area(from)) : 0.0;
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

        // The face (region, face) a line from `x` along `w` first enters among the
        // regions other than `own` (a convex region: the last of its entering planes
        // before the first of its leaving planes), as region * 64 + face; -1 when it
        // meets none.
        int first_face(const Interface& itf, const ReceiverIndex& index, int own,
                       Vec3 x, Vec3 w) {
            int best = -1;
            Real best_t = INFINITY;
            for (int r = 0; r < static_cast<int>(itf.regions.size()); ++r) {
                if (r == own || !index.ray_meets_box(r, x, w)) {
                    continue;
                }
                Real t_in = 0.0, t_out = INFINITY;
                int in_face = -1;
                bool miss = false;
                for (int f = 0; f < itf.face_count(r) && !miss; ++f) {
                    const Region::Plane pl = itf.regions[r].plane(f);
                    const Real dn = dot(w, pl.normal);
                    const Real h = dot(pl.point - x, pl.normal);
                    // A line within strata_plane_reach of a plane's direction runs along it:
                    // it is inside the plane's half-space unless it lies outside it by more
                    // than that fraction of its distance (a line IN the plane, as the rim's
                    // edge lies in the sending plane, is inside: rounding decides nothing).
                    if (std::fabs(dn) <= numerics().strata_plane_reach) {
                        miss = h < -numerics().strata_plane_reach * length(pl.point - x);
                    } else if (dn < 0.0) {
                        if (h / dn > t_in) {
                            t_in = h / dn;
                            in_face = f;
                        }
                    } else {
                        t_out = std::min(t_out, h / dn);
                    }
                }
                if (!miss && in_face >= 0 && t_in < t_out && t_in < best_t) {
                    best_t = t_in;
                    best = r * 64 + in_face;
                }
            }
            return best;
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
            Real ahead = -INFINITY;
            for (int c = 0; c < 8; ++c) {
                const Vec3 x{(c & 1) ? hi.x : lo.x, (c & 2) ? hi.y : lo.y, (c & 4) ? hi.z : lo.z};
                const Real back = dot(x - at3, ne) / dne;
                ahead = std::max(ahead, back);
                const Vec2 st = pe.coords(x - back * d);
                a = {std::min(a.x, st.x), std::min(a.y, st.y)};
                b = {std::max(b.x, st.x), std::max(b.y, st.y)};
            }
            // A box that lies wholly at or behind the emitting plane along d holds no
            // receiver (its faces' depth is not above 0).
            return ahead > 0.0 && a.x <= phi.x && plo.x <= b.x && a.y <= phi.y && plo.y <= b.y;
        };
        static thread_local std::vector<int> stack;
        stack.assign(1, 0);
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

    bool ReceiverIndex::ray_meets_box(int r, Vec3 x, Vec3 w) const {
        Real t0 = 0.0, t1 = INFINITY;
        for (int axis = 0; axis < 3; ++axis) {
            if (w[axis] == 0.0) {
                if (x[axis] < lo_[r][axis] || x[axis] > hi_[r][axis]) {
                    return false;
                }
                continue;
            }
            Real a = (lo_[r][axis] - x[axis]) / w[axis];
            Real b = (hi_[r][axis] - x[axis]) / w[axis];
            if (a > b) {
                std::swap(a, b);
            }
            t0 = std::max(t0, a);
            t1 = std::min(t1, b);
            if (t0 > t1) {
                return false;
            }
        }
        return true;
    }

    Landing land(const Interface& itf, int piece_id, Vec3 d) {
        return land(itf, ReceiverIndex(itf), piece_id, d, nullptr);
    }

    Landing land(const Interface& itf, const ReceiverIndex& index, int piece_id, Vec3 d,
                 const Vec2* medians) {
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
        static thread_local std::vector<Receiver> rec;
        rec.clear();
        static thread_local std::vector<int> near;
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
                static thread_local Polygon shadow;
                shadow.clear();
                Real ahead = -INFINITY;
                auto carry_corner = [&](Vec3 x) {
                    const Real back = dot(x - at3, ne) / dne;
                    ahead = std::max(ahead, back);
                    shadow.push_back(pe.coords(x - back * d));
                };
                if (itf.regions[c].is_box()) {
                    for (const Vec2 st : {Vec2{0, 0}, Vec2{1, 0}, Vec2{1, 1}, Vec2{0, 1}}) {
                        carry_corner(rf.point(st));
                    }
                } else {
                    for (const Vec3 x : itf.regions[c].polygon(f)) {
                        carry_corner(x);
                    }
                }
                // The face lies wholly at or behind the emitting plane along d: its depth is
                // not above 0 anywhere on its shadow.
                if (!(ahead > 0.0)) {
                    continue;
                }
                if (signed_area(shadow) < 0.0) {
                    std::reverse(shadow.begin(), shadow.end());
                }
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
                rec.push_back({c, f, shadow, lo, hi, depth});
            }
        }
        // The partition: each receiver takes the fragments' parts inside its shadow, in front
        // of the emitting plane and nearer than their present owner (cut along the line where
        // the two planes meet), whatever the order of the receivers.
        static thread_local std::vector<Fragment> frags, next;
        frags.clear();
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
            next.clear();
            for (Fragment& fr : frags) {
                if (!overlap(fr.poly, rv.lo, rv.hi)) {
                    next.push_back(std::move(fr));
                    continue;
                }
                HalfPlane nearer_plane;
                bool nearer_cut = false;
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
                        // The fragment is convex: where this receiver is nearer than the
                        // owner nowhere at its vertices, it is nearer nowhere in it.
                        bool nearer_somewhere = false;
                        for (const Vec2 v : fr.poly) {
                            nearer_somewhere = nearer_somewhere || nearer(v) > 0.0;
                        }
                        if (nearer_somewhere) {
                            nearer_plane = s.h;
                            nearer_cut = true;
                        } else {
                            skip = true;
                        }
                    }
                }
                if (skip) {
                    next.push_back(std::move(fr));
                    continue;
                }
                Polygon inside;
                std::vector<Polygon> outside;
                out.splits += 1;
                split(fr.poly, base, nearer_cut ? &nearer_plane : nullptr, inside, outside);
                out.splits_idle += inside.empty() ? 1 : 0;
                for (Polygon& o : outside) {
                    next.push_back({std::move(o), fr.owner});
                }
                if (!inside.empty()) {
                    next.push_back({std::move(inside), r});
                }
            }
            std::swap(frags, next);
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
        if (medians) {
            // Each fragment's share of each quarter, by the face it lands on.
            std::vector<Landing::Class>& classes = out.classes;
            for (const Fragment& fr : frags) {
                const int face = fr.owner < 0 ? -1
                                              : itf.face_index(rec[fr.owner].cell, rec[fr.owner].face);
                std::size_t at = 0;
                while (at < classes.size() && classes[at].face != face) {
                    ++at;
                }
                if (at == classes.size()) {
                    classes.push_back({face, {}});
                }
                for (int k = 0; k < 4; ++k) {
                    classes[at].share[static_cast<std::size_t>(k)] +=
                        quarter_area(fr.poly, *medians, k) / piece_area;
                }
            }
        }
        Sums shares;
        std::vector<std::vector<std::pair<int, Real>>> squares_of(rec.size());
        std::vector<char> squares_made(rec.size(), 0);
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
            {
                Real mean_depth = 0.0;
                for (const Vec2 st : fr.poly) {
                    mean_depth += rv.depth(st);
                }
                mean_depth /= static_cast<Real>(fr.poly.size());
                out.landed_mass += share;
                out.depth_mass += share * mean_depth;
            }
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
            // The squares of the receiving face that d falls in (once a receiver).
            if (!squares_made[fr.owner]) {
                squares_of[fr.owner] = squares_holding(
                    itf.regions[rv.cell].frame(rv.face), d, itf.K_of(rv.cell));
                squares_made[fr.owner] = 1;
            }
            const std::vector<std::pair<int, Real>>& squares = squares_of[fr.owner];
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
                            a += overlap_area(there, there_area, poly);
                            own += area(poly);
                        }
                        // Under 1e-12 of the smaller of the two: they touch along an edge,
                        // a rounding sliver (as a piece); it stays in `lost`.
                        if (a <= numerics().landing_touch_overlap * std::min(own, there_area)) {
                            continue;
                        }
                        landed += a;
                        for (const auto& [square, w] : squares) {
                            shares.add(itf.entry(pid, SIDE_IN, square), w * share * (a / there_area));
                        }
                    }
                }
            }
            out.lost += share * (1.0 - landed / there_area);
        }
        for (const auto& [e, sum] : shares.done()) {
            out.entries.push_back(e);
            out.shares.push_back(sum);
        }
        return out;
    }

    namespace {

        // A rectangle of the direction square, [x0, x1] x [y0, y1], and its share of a
        // stratum's measure.
        struct Rect {
            Real x0, x1, y0, y1, share;
        };

        // One stratum across the rim: its share of the sub-square's projected solid
        // angle, its node (a point of the square) and its part of the sub-square.
        struct Stratum {
            Real weight;
            Vec2 node;
            std::vector<Rect> rects;
        };

        // The strata, equal in d_n = sqrt(1 - rho^2), of the sub-square
        // [x0, x1] x [y0, y1] of the square (lying in one quadrant of the disc
        // coordinates a = 2x - 1, b = 2y - 1). In |a|, |b| the concentric map is
        // uniform and rho = max(|a|, |b|), so the measure with rho <= r is
        // A(r) = clamp(r - a_lo) clamp(r - b_lo) (each clamped to its side), a
        // stratum's part is an L of two rectangles, and its mean d_n is the integral of
        // sqrt(1 - r^2) against A'(r), linear between the sides' ends.
        std::vector<Stratum> rim_strata(Real x0, Real x1, Real y0, Real y1, int t) {
            const Real a0 = 2 * x0 - 1, a1 = 2 * x1 - 1;
            const Real b0 = 2 * y0 - 1, b1 = 2 * y1 - 1;
            const Real sa = a0 + a1 < 0 ? -1.0 : 1.0, sb = b0 + b1 < 0 ? -1.0 : 1.0;
            const Real alo = std::min(std::fabs(a0), std::fabs(a1));
            const Real ahi = std::max(std::fabs(a0), std::fabs(a1));
            const Real blo = std::min(std::fabs(b0), std::fabs(b1));
            const Real bhi = std::max(std::fabs(b0), std::fabs(b1));
            const Real wa = ahi - alo, wb = bhi - blo;
            auto clampw = [](Real v, Real hi) {
                return std::min<Real>(std::max<Real>(v, 0.0), hi);
            };
            auto A = [&](Real r) { return clampw(r - alo, wa) * clampw(r - blo, wb); };
            auto dA = [&](Real r) {
                const Real fa = r > alo && r < ahi ? 1.0 : 0.0;
                const Real fb = r > blo && r < bhi ? 1.0 : 0.0;
                return fa * clampw(r - blo, wb) + clampw(r - alo, wa) * fb;
            };
            auto F1 = [](Real r) {
                return 0.5 * (r * std::sqrt(std::max<Real>(0.0, 1 - r * r)) +
                              std::asin(std::min<Real>(1.0, r)));
            };
            auto F2 = [](Real r) {
                const Real u = std::max<Real>(0.0, 1 - r * r);
                return -u * std::sqrt(u) / 3.0;
            };
            // The integral of sqrt(1 - r^2) A'(r) over [r1, r2].
            auto moment = [&](Real r1, Real r2) {
                std::vector<Real> cuts{r1, r2};
                for (const Real e : {alo, ahi, blo, bhi}) {
                    if (e > r1 && e < r2) {
                        cuts.push_back(e);
                    }
                }
                std::sort(cuts.begin(), cuts.end());
                Real sum = 0.0;
                for (std::size_t i = 0; i + 1 < cuts.size(); ++i) {
                    const Real u = cuts[i], v = cuts[i + 1];
                    if (!(v > u)) {
                        continue;
                    }
                    // A' is linear on (u, v): alpha + beta r from two inner points.
                    const Real p = u + (v - u) / 3, q2 = u + 2 * (v - u) / 3;
                    const Real beta = (dA(q2) - dA(p)) / (q2 - p);
                    const Real alpha = dA(p) - beta * p;
                    sum += alpha * (F1(v) - F1(u)) + beta * (F2(v) - F2(u));
                }
                return sum;
            };
            const Real rmin = std::max(alo, blo), rmax = std::max(ahi, bhi);
            const Real dlo = std::sqrt(std::max<Real>(0.0, 1 - rmax * rmax));
            const Real dhi = std::sqrt(std::max<Real>(0.0, 1 - rmin * rmin));
            // The centre's azimuth on the disc.
            const Vec2 dc = square_to_disc({Real(0.5 * (x0 + x1)), Real(0.5 * (y0 + y1))});
            const Real lc = std::sqrt(dot(dc, dc));
            auto to_x = [&](Real v) -> Real { return 0.5 * (sa * v + 1); };
            auto to_y = [&](Real v) -> Real { return 0.5 * (sb * v + 1); };
            std::vector<Stratum> out;
            const Real total = wa * wb;
            for (int k = 0; k < t; ++k) {
                // Stratum k: d_n in [d_k, d_k+1], so rho in [r_lo, r_hi].
                const Real dk = dlo + (dhi - dlo) * k / t;
                const Real dk1 = dlo + (dhi - dlo) * (k + 1) / t;
                const Real r_hi =
                    k == 0 ? rmax : std::sqrt(std::max<Real>(0.0, 1 - dk * dk));
                const Real r_lo =
                    k + 1 == t ? rmin : std::sqrt(std::max<Real>(0.0, 1 - dk1 * dk1));
                const Real m = A(r_hi) - A(r_lo);
                if (!(m > 0.0)) {
                    continue;
                }
                const Real dbar = moment(r_lo, r_hi) / m;
                const Real rho = std::sqrt(std::max<Real>(0.0, 1 - dbar * dbar));
                Stratum st;
                st.weight = m / total;
                st.node = disc_to_square((rho / lc) * dc);
                // The L: [A1, A2] x [b_lo, B2] and [a_lo, A1] x [B1, B2].
                const Real A1 = alo + clampw(r_lo - alo, wa);
                const Real A2 = alo + clampw(r_hi - alo, wa);
                const Real B1 = blo + clampw(r_lo - blo, wb);
                const Real B2 = blo + clampw(r_hi - blo, wb);
                const Real s1 = (A2 - A1) * (B2 - blo), s2 = (A1 - alo) * (B2 - B1);
                for (const auto& [ua, va, ub, vb, ar] :
                     {std::array<Real, 5>{A1, A2, blo, B2, s1},
                      std::array<Real, 5>{alo, A1, B1, B2, s2}}) {
                    if (ar > 0.0) {
                        st.rects.push_back(
                            {std::min(to_x(ua), to_x(va)), std::max(to_x(ua), to_x(va)),
                             std::min(to_y(ub), to_y(vb)), std::max(to_y(ub), to_y(vb)),
                             ar / m});
                    }
                }
                out.push_back(std::move(st));
            }
            return out;
        }

    }  // namespace

    namespace {

        // The squares a set of directions falls in on one receiving face, with the sum of
        // the directions' weights in each: sum over d of weight(d) x share(d, square), by
        // square (ascending). It depends on the face (its frame and K) and on the
        // directions only, so one landing computes it once for every piece it lands on
        // the face.
        using SquareWeights = std::vector<std::pair<int, Real>>;

        SquareWeights square_weights(const Frame& fr, int Kr,
                                     const std::vector<std::pair<Vec3, Real>>& dirs) {
            // Dense by square, the directions' values added in their order.
            const std::size_t squares = static_cast<std::size_t>(Kr) * Kr;
            std::vector<Real> sum(squares, 0.0);
            std::vector<char> hit(squares, 0);
            std::pair<int, Real> held[4];
            for (const auto& [d, ds] : dirs) {
                const int n = squares_holding_into(fr, d, Kr, held);
                for (int i = 0; i < n; ++i) {
                    sum[static_cast<std::size_t>(held[i].first)] += ds * held[i].second;
                    hit[static_cast<std::size_t>(held[i].first)] = 1;
                }
            }
            SquareWeights out;
            for (std::size_t q = 0; q < squares; ++q) {
                if (hit[q]) {
                    out.emplace_back(static_cast<int>(q), sum[q]);
                }
            }
            return out;
        }

        // The weights by receiving face (cell, face), made when a landing first needs them.
        struct FaceWeights {
            std::map<std::pair<int, int>, SquareWeights> by_face;
            // The sub-directions looked up in a receiving face's squares (the cost table's).
            long lookups = 0;

            const SquareWeights& of(const Interface& itf, const PositionPiece& r,
                                    const std::vector<std::pair<Vec3, Real>>& dirs) {
                const auto key = std::make_pair(r.cell, r.face);
                auto it = by_face.find(key);
                if (it == by_face.end()) {
                    lookups += static_cast<long>(dirs.size());
                    it = by_face
                             .emplace(key, square_weights(itf.regions[r.cell].frame(r.face),
                                                          itf.K_of(r.cell), dirs))
                             .first;
                }
                return it->second;
            }
        };

    }  // namespace

    EmptyTable empty_table(const Interface& itf, int q, int s, Real c) {
        if (s < 1) {
            throw std::invalid_argument("empty_table: s must be at least 1");
        }
        if (!(c >= 0.0)) {
            throw std::invalid_argument("empty_table: c must not be negative");
        }
        EmptyTable t;
        t.q = q;
        t.s = s;
        t.c = c;
        const int ne = itf.entry_count();
        t.sink.assign(ne, 0.0);
        t.lost.assign(ne, 0.0);
        t.spread.assign(ne, 0.0);
        t.distance.assign(ne, 0.0);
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
            // The piece's centroid (for the strata's move).
            Vec3 centroid{0.0, 0.0, 0.0};
            if (c > 0.0) {
                const PlaneCoords pp = itf.plane(piece.cell, piece.face);
                Real twice = 0.0;
                Vec2 m{0.0, 0.0};
                for (const Polygon& poly : piece.polygons) {
                    for (std::size_t i = 0; i < poly.size(); ++i) {
                        const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                        const Real cr = u.x * v.y - v.x * u.y;
                        twice += cr;
                        m = m + cr * (u + v);
                    }
                }
                centroid = pp.point((1.0 / (3.0 * twice)) * m);
            }
            const int N = K * q;
            const Vec2 medians = piece_medians(piece.polygons);
            for (int k = 0; k < K * K; ++k) {
                // The landings by position quarter of the piece (the first four sub-cells):
                // face (-1 the sink) -> its share in each.
                std::map<int, std::array<Real, SUB_CELLS>> landed;
                Real depth_sum = 0.0, depth_weight = 0.0;
                const int ku = k % K, kv = k / K;
                Sums column;
                Real sink = 0.0, lost = 0.0;
                std::vector<Vec3> sub(static_cast<std::size_t>(s) * s);
                for (int b = 0; b < q; ++b) {
                    for (int a = 0; a < q; ++a) {
                        const Vec2 ctr{Real((ku + (a + 0.5) / q) / K),
                                       Real((kv + (b + 0.5) / q) / K)};
                        const Vec3 d_centre = face_square_direction(frame, ctr, true);
                        const Landing l = land(itf, index, p, d_centre, &medians);
                        // The landings by position quarter (the direction square is not cut:
                        // the dispersion is across the position lattice of the piece).
                        const auto book = [&](const Landing& ld, Real weight) {
                            depth_sum += weight * ld.depth_mass;
                            depth_weight += weight * ld.landed_mass;
                            for (const Landing::Class& cl : ld.classes) {
                                std::array<Real, SUB_CELLS>& row = landed[cl.face];
                                for (int j = 0; j < 4; ++j) {
                                    row[static_cast<std::size_t>(j)] +=
                                        weight * cl.share[static_cast<std::size_t>(j)];
                                }
                            }
                        };
                        EmptyTable::Counts& n = counted[p];
                        n.directions += 1;
                        n.faces_tested += l.faces_tested;
                        n.receivers += l.receivers;
                        n.receivers_idle += l.receivers_idle;
                        n.splits += l.splits;
                        n.splits_idle += l.splits_idle;
                        n.piece_tests += l.piece_tests;
                        // Across d_n: t strata when the landing moves by more than c of a
                        // receiving piece between the sub-square's inner and outer edges
                        // (every sub-square is tested; the rim's are the ones that move).
                        const int gu = ku * q + a, gv = kv * q + b;
                        std::vector<Stratum> strata;
                        if (c > 0.0) {
                            const Real x0 = static_cast<Real>(gu) / N;
                            const Real x1 = static_cast<Real>(gu + 1) / N;
                            const Real y0 = static_cast<Real>(gv) / N;
                            const Real y1 = static_cast<Real>(gv + 1) / N;
                            const bool across_u =
                                std::fabs(2 * ctr.x - 1) >= std::fabs(2 * ctr.y - 1);
                            const Vec2 in_edge = across_u ? Vec2{x0, ctr.y}
                                                          : Vec2{ctr.x, y0};
                            const Vec2 out_edge = across_u ? Vec2{x1, ctr.y}
                                                           : Vec2{ctr.x, y1};
                            const Vec3 e1 =
                                face_square_direction(frame, in_edge, true);
                            const Vec3 e2 =
                                face_square_direction(frame, out_edge, true);
                            Real move = 0.0;
                            // The centroid's lines along the centre and along the two
                            // edges meet a face or none (the sink): where the centre meets
                            // one and an edge the other, the sub-square's lines cross the
                            // silhouette of the receivers (the edge of a wall against the
                            // sky) and the landing has no bound.
                            const bool hits_centre = !l.entries.empty();
                            for (const Vec3 d : {e1, e2}) {
                                if ((first_face(itf, index, piece.cell, centroid, d) >=
                                     0) != hits_centre) {
                                    move = INFINITY;
                                }
                            }
                            for (const int e : l.entries) {
                                const PositionPiece& rp =
                                    itf.pieces[itf.entry_piece(e)];
                                const RegionFace rf =
                                    itf.regions[rp.cell].face(rp.face);
                                // An edge direction within strata_plane_reach of the
                                // receiving plane does not reach it (the rim's outer
                                // edge lies in the sending plane: parallel to a plane
                                // facing it): the landing of the sub-square has no
                                // bound, its move is infinite and it is divided to the
                                // cap (section 4).
                                const Real g1 = dot(e1, rf.normal);
                                const Real g2 = dot(e2, rf.normal);
                                const Real reach = numerics().strata_plane_reach;
                                if (!(g1 < -reach) || !(g2 < -reach)) {
                                    move = INFINITY;
                                    continue;
                                }
                                const Real h = dot(rf.origin - centroid, rf.normal);
                                const Real t1 = h / g1, t2 = h / g2;
                                if (!(t1 > 0.0) || !(t2 > 0.0)) {
                                    continue;
                                }
                                move = std::max<Real>(move, length(t1 * e1 - t2 * e2) /
                                                                std::sqrt(rp.area));
                            }
                            // A ratio within strata_count_tie of an integer above it
                            // counts as that integer, so that rounding decides no
                            // count.
                            const Real ratio =
                                move / c * (1.0 - numerics().strata_count_tie);
                            if (ratio > 1.0) {
                                const int tt = ratio >= 16.0
                                                   ? 16
                                                   : static_cast<int>(std::ceil(ratio));
                                n.at_cap += ratio > 16.0 ? 1 : 0;
                                strata = rim_strata(x0, x1, y0, y1, tt);
                            }
                        }
                        if (!strata.empty()) {
                            n.strata_samples += 1;
                            for (const Stratum& st : strata) {
                                const Landing ls = land(
                                    itf, index, p,
                                    face_square_direction(frame, st.node, true), &medians);
                                // The strata replace the centre's landing (their weights sum to 1).
                                book(ls, w * st.weight);
                                n.directions += 1;
                                n.strata += 1;
                                n.faces_tested += ls.faces_tested;
                                n.receivers += ls.receivers;
                                n.receivers_idle += ls.receivers_idle;
                                n.splits += ls.splits;
                                n.splits_idle += ls.splits_idle;
                                n.piece_tests += ls.piece_tests;
                                // The s x s rule over each rectangle of the stratum's
                                // part (at s 1 the rectangle's centre, not the node).
                                std::vector<std::pair<Vec3, Real>> dirs;
                                for (const Rect& rc : st.rects) {
                                    for (int j = 0; j < s; ++j) {
                                        for (int i = 0; i < s; ++i) {
                                            const Real fx = (rc.x1 - rc.x0) * (i + 0.5);
                                            const Real fy = (rc.y1 - rc.y0) * (j + 0.5);
                                            const Vec2 u{rc.x0 + fx / s,
                                                         rc.y0 + fy / s};
                                            dirs.push_back(
                                                {face_square_direction(frame, u, true),
                                                 rc.share / static_cast<Real>(s * s)});
                                        }
                                    }
                                }
                                FaceWeights weights;
                                for (size_t i = 0; i < ls.entries.size(); ++i) {
                                    const int rp = itf.entry_piece(ls.entries[i]);
                                    const PositionPiece& r = itf.pieces[rp];
                                    for (const auto& [sq, sw] : weights.of(itf, r, dirs)) {
                                        column.add(itf.entry(rp, SIDE_IN, sq),
                                                   w * st.weight * sw * ls.shares[i]);
                                    }
                                }
                                n.sub_directions += weights.lookups;
                                sink += w * st.weight * ls.sink;
                                lost += w * st.weight * ls.lost;
                            }
                            continue;
                        }
                        book(l, w);
                        if (s == 1) {
                            for (size_t i = 0; i < l.entries.size(); ++i) {
                                column.add(l.entries[i], w * l.shares[i]);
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
                            std::vector<std::pair<Vec3, Real>> dirs;
                            for (const Vec3 dsub : sub) {
                                dirs.push_back({dsub, 1.0});
                            }
                            FaceWeights weights;
                            for (size_t i = 0; i < l.entries.size(); ++i) {
                                const int rp = itf.entry_piece(l.entries[i]);
                                const PositionPiece& r = itf.pieces[rp];
                                for (const auto& [sq, sw] : weights.of(itf, r, dirs)) {
                                    column.add(itf.entry(rp, SIDE_IN, sq), ws * sw * l.shares[i]);
                                }
                            }
                            n.sub_directions += weights.lookups;
                        }
                        sink += w * l.sink;
                        lost += w * l.lost;
                    }
                }
                const int col = itf.entry(p, SIDE_OUT, k);
                t.sink[col] = sink;
                t.lost[col] = lost;
                {
                    std::vector<Real> table;
                    table.reserve(landed.size() * 4);
                    for (int s = 0; s < 4; ++s) {
                        for (const auto& [face, row] : landed) {
                            table.push_back(row[static_cast<std::size_t>(s)]);
                        }
                    }
                    t.distance[col] = depth_weight > 0.0 ? depth_sum / depth_weight : 0.0;
                    t.spread[col] = table_effect(table, 4, static_cast<int>(landed.size()), false,
                                                 nullptr);
                }
                for (const auto& [row, v] : column.done()) {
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
            t.counts.strata_samples += n.strata_samples;
            t.counts.strata += n.strata;
            t.counts.at_cap += n.at_cap;
            t.counts.piece_tests += n.piece_tests;
            t.counts.sub_directions += n.sub_directions;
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
