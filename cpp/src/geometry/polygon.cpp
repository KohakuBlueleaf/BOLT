#include "bolt/geometry/polygon.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>

#include "bolt/core/numerics.hpp"

namespace bolt {

    Real signed_area(const Polygon& p) {
        if (p.size() < 3) {
            return 0.0;
        }
        Real s = 0.0;
        const Vec2 o = p[0];
        for (size_t i = 1; i + 1 < p.size(); ++i) {
            s += cross(p[i] - o, p[i + 1] - o);
        }
        return 0.5 * s;
    }

    Real area(const Polygon& p) {
        return std::fabs(signed_area(p));
    }

    Real area(const ConvexSet& s) {
        Real a = 0.0;
        for (const Polygon& p : s) {
            a += area(p);
        }
        return a;
    }

    Polygon counter_clockwise(Polygon p) {
        if (signed_area(p) < 0.0) {
            std::reverse(p.begin(), p.end());
        }
        return p;
    }

    void bounds(const Polygon& p, Vec2& lo, Vec2& hi) {
        lo = hi = p.empty() ? Vec2{} : p[0];
        for (const Vec2 v : p) {
            lo = {std::min(lo.x, v.x), std::min(lo.y, v.y)};
            hi = {std::max(hi.x, v.x), std::max(hi.y, v.y)};
        }
    }

    Real extent(const Polygon& p) {
        Vec2 lo, hi;
        bounds(p, lo, hi);
        return std::max(hi.x - lo.x, hi.y - lo.y);
    }

    HalfPlane left_of(Vec2 a, Vec2 b) {
        // cross(b - a, p - a) >= 0.
        const Vec2 e = b - a;
        return {{-e.y, e.x}, a};
    }

    Polygon clip(const Polygon& p, const HalfPlane& h) {
        Polygon out;
        const size_t n = p.size();
        if (n == 0) {
            return out;
        }
        out.reserve(n + 2);
        for (size_t i = 0; i < n; ++i) {
            const Vec2 a = p[i], b = p[(i + 1) % n];
            const Real fa = h.value(a), fb = h.value(b);
            if (fa >= 0.0) {
                out.push_back(a);
            }
            if ((fa >= 0.0) != (fb >= 0.0)) {
                const Real t = fa / (fa - fb);
                out.push_back(a + t * (b - a));
            }
        }
        return tidy(std::move(out));
    }

    Polygon tidy(Polygon p) {
        if (p.size() < 3) {
            return {};
        }
        const Real tol = numerics().polygon_vertex_merge * extent(p);
        auto close = [tol](Vec2 a, Vec2 b) { return std::fabs(a.x - b.x) <= tol && std::fabs(a.y - b.y) <= tol; };
        Polygon out;
        out.reserve(p.size());
        for (const Vec2 v : p) {
            if (out.empty() || !close(out.back(), v)) {
                out.push_back(v);
            }
        }
        while (out.size() > 1 && close(out.back(), out.front())) {
            out.pop_back();
        }
        if (out.size() < 3) {
            out.clear();
        }
        return out;
    }

    Polygon clip_by_convex(const Polygon& p, const Polygon& convex) {
        Polygon out = p;
        const size_t n = convex.size();
        for (size_t i = 0; i < n && !out.empty(); ++i) {
            out = clip(out, left_of(convex[i], convex[(i + 1) % n]));
        }
        return out;
    }

    Polygon intersect_convex(const Polygon& a, const Polygon& b) {
        Polygon out = clip_by_convex(a, b);
        if (signed_area(out) <= 0.0) {
            out.clear();
        }
        return out;
    }

    namespace {
        bool boxes_overlap(const Polygon& a, const Polygon& b) {
            Vec2 alo, ahi, blo, bhi;
            bounds(a, alo, ahi);
            bounds(b, blo, bhi);
            return alo.x <= bhi.x && blo.x <= ahi.x && alo.y <= bhi.y && blo.y <= ahi.y;
        }
    }  // namespace

    ConvexSet minus_convex(const Polygon& a, const Polygon& b) {
        ConvexSet pieces;
        // A shared edge can leave a rounding sliver. Measure it against the
        // smaller polygon: an entire small contact inside a large face is not
        // a sliver, or the contact and its complement would overlap.
        if (!boxes_overlap(a, b) ||
            area(intersect_convex(a, b)) <= numerics().convex_touch_overlap * std::min(area(a), area(b))) {
            pieces.push_back(a);
            return pieces;
        }
        Polygon rest = a;
        const size_t n = b.size();
        for (size_t i = 0; i < n && !rest.empty(); ++i) {
            const HalfPlane h = left_of(b[i], b[(i + 1) % n]);
            Polygon outside = clip(rest, h.flipped());
            if (signed_area(outside) > 0.0) {
                pieces.push_back(std::move(outside));
            }
            rest = clip(rest, h);
        }
        return pieces;
    }

    ConvexSet intersect(const ConvexSet& a, const ConvexSet& b) {
        ConvexSet out;
        for (const Polygon& p : a) {
            for (const Polygon& q : b) {
                if (!boxes_overlap(p, q)) {
                    continue;
                }
                Polygon r = intersect_convex(p, q);
                if (!r.empty()) {
                    out.push_back(std::move(r));
                }
            }
        }
        return out;
    }

    ConvexSet minus(const ConvexSet& a, const ConvexSet& b) {
        ConvexSet out;
        for (const Polygon& p : a) {
            ConvexSet left{p};
            for (const Polygon& q : b) {
                ConvexSet next;
                for (const Polygon& r : left) {
                    ConvexSet d = minus_convex(r, q);
                    for (Polygon& s : d) {
                        next.push_back(std::move(s));
                    }
                }
                left = std::move(next);
                if (left.empty()) {
                    break;
                }
            }
            for (Polygon& r : left) {
                out.push_back(std::move(r));
            }
        }
        return out;
    }

    ConvexSet trapezoids(const Segment* first, const Segment* last) {
        std::vector<Real> xs;
        for (const Segment* each = first; each != last; ++each) {
            const Segment& s = *each;
            if (s.a.x != s.b.x) {
                xs.push_back(s.a.x);
                xs.push_back(s.b.x);
            }
        }
        std::sort(xs.begin(), xs.end());
        xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
        ConvexSet out;
        struct Cut {
            Real y0, y1, ym;
            int dir;
        };
        // The ordinate of a segment at abscissa x: its end point exactly where it ends there,
        // else interpolated from its left end, whichever way the segment runs.
        auto at = [](const Segment& s, Real x) {
            if (x == s.a.x) {
                return s.a.y;
            }
            if (x == s.b.x) {
                return s.b.y;
            }
            const Vec2 l = s.a.x < s.b.x ? s.a : s.b, r = s.a.x < s.b.x ? s.b : s.a;
            return l.y + (x - l.x) / (r.x - l.x) * (r.y - l.y);
        };
        std::vector<Cut> cuts;
        for (size_t k = 0; k + 1 < xs.size(); ++k) {
            const Real x0 = xs[k], x1 = xs[k + 1];
            cuts.clear();
            for (const Segment* each = first; each != last; ++each) {
                const Segment& s = *each;
                const Real lo = std::min(s.a.x, s.b.x), hi = std::max(s.a.x, s.b.x);
                if (lo == hi || lo > x0 || hi < x1) {
                    continue;
                }
                const Real y0 = at(s, x0), y1 = at(s, x1);
                cuts.push_back({y0, y1, Real(0.5 * (y0 + y1)), s.b.x > s.a.x ? 1 : -1});
            }
            std::sort(cuts.begin(), cuts.end(), [](const Cut& p, const Cut& q) { return p.ym < q.ym; });
            int winding = 0;
            for (size_t i = 0; i + 1 < cuts.size(); ++i) {
                winding += cuts[i].dir;
                if (winding == 0) {
                    continue;
                }
                const Cut& lo = cuts[i];
                const Cut& hi = cuts[i + 1];
                Polygon t;
                t.push_back({x0, lo.y0});
                t.push_back({x1, lo.y1});
                if (hi.y1 != lo.y1) {
                    t.push_back({x1, hi.y1});
                }
                if (hi.y0 != lo.y0) {
                    t.push_back({x0, hi.y0});
                }
                if (signed_area(t) > 0.0) {
                    out.push_back(std::move(t));
                }
            }
        }
        return out;
    }

    ConvexSet convex_pieces(const Polygon& p) {
        const Polygon q = counter_clockwise(p);
        std::vector<Segment> segments;
        for (size_t i = 0; i < q.size(); ++i) {
            segments.push_back({q[i], q[(i + 1) % q.size()]});
        }
        return trapezoids(segments);
    }

    ConvexSet minus_polygons(const Polygon& a, const std::vector<Polygon>& holes) {
        ConvexSet out{a};
        for (const Polygon& h : holes) {
            out = minus(out, convex_pieces(h));
        }
        return out;
    }

    Real canonical_key(Vec2 p) {
        constexpr Real G = 0.6180339887498949;
        return p.x + G * p.y;
    }

    Real centroid_key(const ConvexSet& s) {
        Real total = 0.0, kx = 0.0;
        for (const Polygon& p : s) {
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                const Real a = 0.5 * cross(p[i] - p[0], p[i + 1] - p[0]);
                total += a;
                kx += a * canonical_key(Real(1.0 / 3.0) * (p[0] + p[i] + p[i + 1]));
            }
        }
        return total != 0.0 ? kx / total : (s.empty() || s[0].empty() ? 0.0 : canonical_key(s[0][0]));
    }

    ConvexSet canonical(const ConvexSet& s, Real drop_below) {
        ConvexSet out;
        for (const Polygon& raw : s) {
            const Real original = area(raw);
            if (!(original > 0) || original < drop_below) {
                continue;
            }
            Polygon p = counter_clockwise(tidy(raw));
            // Vertices closer than 1e-12 of the polygon's extent merged: an edge that short
            // has no direction but rounding, which scales with the coordinates (up to 1 in
            // a face's (s, t)) and not with a small polygon's own extent.
            {
                const Real tol = numerics().canonical_vertex_merge * extent(p);
                Polygon q;
                for (const Vec2 v : p) {
                    if (q.empty() || std::fabs(q.back().x - v.x) > tol || std::fabs(q.back().y - v.y) > tol) {
                        q.push_back(v);
                    }
                }
                while (q.size() > 1 && std::fabs(q.back().x - q.front().x) <= tol &&
                       std::fabs(q.back().y - q.front().y) <= tol) {
                    q.pop_back();
                }
                p = std::move(q);
            }
            // Vertices on a line with their neighbours, until none is left.
            bool changed = true;
            while (changed && p.size() >= 3) {
                changed = false;
                for (size_t i = 0; i < p.size() && p.size() >= 3; ++i) {
                    const Vec2 a = p[(i + p.size() - 1) % p.size()], v = p[i];
                    const Vec2 b = p[(i + 1) % p.size()];
                    // The distance of v from the line through its neighbours (zero when the
                    // neighbours are one point: v is then a spur).
                    const Vec2 ab = b - a;
                    const Real base = std::sqrt(dot(ab, ab));
                    const Real distance =
                        base > 0.0 ? std::fabs(cross(ab, v - a)) / base : std::sqrt(dot(v - a, v - a));
                    if (distance <= numerics().canonical_collinear * extent(p)) {
                        p.erase(p.begin() + static_cast<long>(i));
                        changed = true;
                        break;
                    }
                }
            }
            // A thin trapezoid can lose one end yet still have positive
            // area. Never spend more than the component discard budget on
            // simplification. Otherwise keep all distinct original vertices.
            const Real retained = signed_area(p);
            if (!(retained > 0) || retained < drop_below || std::abs(retained - original) > drop_below) {
                p.clear();
                const auto same = [](Vec2 a, Vec2 b) { return a.x == b.x && a.y == b.y; };
                std::unique_copy(raw.begin(), raw.end(), std::back_inserter(p), same);
                if (p.size() > 1 && same(p.front(), p.back())) {
                    p.pop_back();
                }
                p = counter_clockwise(std::move(p));
                if (!(signed_area(p) > 0)) {
                    continue;
                }
            }
            size_t first = 0;
            for (size_t i = 1; i < p.size(); ++i) {
                if (canonical_key(p[i]) < canonical_key(p[first])) {
                    first = i;
                }
            }
            std::rotate(p.begin(), p.begin() + static_cast<long>(first), p.end());
            out.push_back(std::move(p));
        }
        // The polygons ordered by their centroids: two polygons that share their first vertex
        // (a cell cut by a line through a corner) are told apart by what is not rounding.
        std::stable_sort(out.begin(), out.end(),
                         [](const Polygon& a, const Polygon& b) { return centroid_key({a}) < centroid_key({b}); });
        return out;
    }

    std::vector<ConvexSet> components(const ConvexSet& s) {
        const size_t n = s.size();
        Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
        for (const Polygon& p : s) {
            Vec2 a, b;
            bounds(p, a, b);
            lo = {std::min(lo.x, a.x), std::min(lo.y, a.y)};
            hi = {std::max(hi.x, b.x), std::max(hi.y, b.y)};
        }
        const Real tol = numerics().component_edge * std::max(hi.x - lo.x, hi.y - lo.y);
        // Edge e of one polygon and edge g of another share a positive length.
        auto share = [tol](Vec2 p1, Vec2 p2, Vec2 q1, Vec2 q2) {
            const Vec2 e = p2 - p1;
            const Real len = std::sqrt(dot(e, e));
            if (len <= tol) {
                return false;
            }
            const Vec2 u = (1.0 / len) * e;
            if (std::fabs(cross(u, q1 - p1)) > tol || std::fabs(cross(u, q2 - p1)) > tol) {
                return false;
            }
            const Real a0 = dot(u, q1 - p1), a1 = dot(u, q2 - p1);
            const Real lo2 = std::max<Real>(0.0, std::min(a0, a1));
            const Real hi2 = std::min(len, std::max(a0, a1));
            return hi2 - lo2 > tol;
        };
        auto touch = [&](const Polygon& a, const Polygon& b) {
            for (size_t i = 0; i < a.size(); ++i) {
                for (size_t j = 0; j < b.size(); ++j) {
                    if (share(a[i], a[(i + 1) % a.size()], b[j], b[(j + 1) % b.size()])) {
                        return true;
                    }
                }
            }
            return false;
        };
        std::vector<size_t> root(n);
        for (size_t i = 0; i < n; ++i) {
            root[i] = i;
        }
        auto find = [&](size_t i) {
            while (root[i] != i) {
                i = root[i] = root[root[i]];
            }
            return i;
        };
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = i + 1; j < n; ++j) {
                if (find(i) != find(j) && touch(s[i], s[j])) {
                    root[std::max(find(i), find(j))] = std::min(find(i), find(j));
                }
            }
        }
        std::vector<ConvexSet> out;
        std::vector<long> slot(n, -1);
        for (size_t i = 0; i < n; ++i) {
            const size_t r = find(i);
            if (slot[r] < 0) {
                slot[r] = static_cast<long>(out.size());
                out.emplace_back();
            }
            out[slot[r]].push_back(s[i]);
        }
        return out;
    }

    namespace {
        // cross(b - a, p - a), computed in one fixed order of the two end points so that
        // the two polygons on either side of an edge get exactly opposite values.
        Real orient(Vec2 a, Vec2 b, Vec2 p) {
            const bool forward = a.x < b.x || (a.x == b.x && a.y < b.y);
            if (forward) {
                return cross(b - a, p - a);
            }
            return -cross(a - b, p - b);
        }
    }  // namespace

    bool holds_half_open(const Polygon& convex, Vec2 p) {
        const size_t n = convex.size();
        if (n < 3) {
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const Vec2 a = convex[i], b = convex[(i + 1) % n];
            const Vec2 e = b - a;
            if (e.x == 0.0 && e.y == 0.0) {
                continue;
            }
            const Real o = orient(a, b, p);
            if (o > 0.0) {
                continue;
            }
            if (o < 0.0) {
                return false;
            }
            if (!(e.y < 0.0 || (e.y == 0.0 && e.x > 0.0))) {
                return false;
            }
        }
        return true;
    }

    Real inside_margin(const Polygon& convex, Vec2 p) {
        Real m = INFINITY;
        const size_t n = convex.size();
        for (size_t i = 0; i < n; ++i) {
            const Vec2 a = convex[i], b = convex[(i + 1) % n];
            const Vec2 e = b - a;
            const Real len = std::sqrt(dot(e, e));
            if (len == 0.0) {
                continue;
            }
            m = std::min(m, orient(a, b, p) / len);
        }
        return m;
    }

}  // namespace bolt
