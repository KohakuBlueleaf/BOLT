// Opaque support visibility and projected solid angle by clipped polygon edges (7.1.1).
#pragma once
#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <span>
#include <stdexcept>
#include <vector>
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
namespace bolt::sector {
    using namespace std;
    using V = bolt::Vec3;
    struct Plane {
        V a, n;
        Real at(V p) const { return dot(n, p - a); }
    };
    struct Bounds {
        V lo{numeric_limits<Real>::max(), numeric_limits<Real>::max(), numeric_limits<Real>::max()},
            hi{-numeric_limits<Real>::max(), -numeric_limits<Real>::max(), -numeric_limits<Real>::max()};
        void add(V p) {
            lo = {min(lo.x, p.x), min(lo.y, p.y), min(lo.z, p.z)};
            hi = {max(hi.x, p.x), max(hi.y, p.y), max(hi.z, p.z)};
        }
        V low(V n) const { return {n.x < 0 ? hi.x : lo.x, n.y < 0 ? hi.y : lo.y, n.z < 0 ? hi.z : lo.z}; }
        V high(V n) const { return low(-n); }
    };
    struct Poly {
        int count = 0;
        V v[32];
        void add(V p) {
            if (count >= 32) {
                throw runtime_error("fragment too large");
            }
            v[count++] = p;
        }
        span<const V> verts() const { return {v, size_t(count)}; }
    };
    struct Wall {
        int face;
        int count;
        V v[4];
        bool two_sided = true;
    };
    struct Cone {
        int count;
        Plane h[5];
    };
    struct Query {
        V x, n, rho;
    };
    struct Source {
        int face, patch, start, count;
        V n;
    };

    struct Work {
        long tests = 0, visible = 0, cut = 0, hidden = 0, edges = 0, masses = 0, splits = 0, pairs = 0, prepares = 0;
        size_t peak = 0;
    };
    struct Term {
        int start, count, first, last, patch;
    };
    struct Scratch {
        vector<int> ids;
        vector<Term> terms;
        vector<Cone> cones;
        vector<V> verts;
        size_t bytes() const {
            return ids.capacity() * sizeof(int) + terms.capacity() * sizeof(Term) + cones.capacity() * sizeof(Cone) +
                   verts.capacity() * sizeof(V);
        }
    };
    inline void split(span<const V> p, Plane h, Poly& in, Poly& out) {
        V a = p.back();
        Real da = h.at(a);
        for (V b : p) {
            Real db = h.at(b);
            if ((da < 0 && db > 0) || (da > 0 && db < 0)) {
                V z = abs(da) < abs(db) ? a + (da / (da - db)) * (b - a) : b + (db / (db - da)) * (a - b);
                in.add(z);
                out.add(z);
            }
            if (db >= 0) {
                in.add(b);
            }
            if (db <= 0) {
                out.add(b);
            }
            a = b;
            da = db;
        }
    }
    inline Real mass(span<const V> p, Query q, Work& work) {
        work.masses += p.size();
        V a = p.back() - q.x;
        Real sum = 0;
        for (V v : p) {
            V b = v - q.x, c = cross(a, b);
            Real l = length(c);
            if (l > 0) {
                sum += dot(q.n, c) * (std::atan2(l, dot(a, b)) / l);
            }
            a = b;
        }
        return abs(sum) / (2 * PI);
    }
    // Keep clipping off the common (wholly lit / hidden) path.
    Real integrate(span<const V>, Query, const Cone*, span<const int>, Work&);
    [[gnu::noinline]] Real subtract(span<const V> p, Query q, const Cone* cones, span<const int> ids, const Cone& c,
                                    Work& work) {
        Poly buf[2];
        Real m = 0;
        int next = 0;
        for (int i = 0; i < c.count; i++) {
            Plane h = c.h[i];
            bool pos = false, neg = false;
            for (V v : p) {
                Real d = h.at(v);
                pos |= d > 0;
                neg |= d < 0;
            }
            if (!pos) {
                return m + integrate(p, q, cones, ids, work);
            }
            if (!neg) {
                continue;
            }
            ++work.splits;
            Poly piece;
            auto& r = buf[next];
            next ^= 1;
            r.count = 0;
            split(p, h, r, piece);
            if (piece.count >= 3) {
                m += integrate(piece.verts(), q, cones, ids, work);
            }
            if (r.count < 3) {
                break;
            }
            p = r.verts();
        }
        return m;
    }
    Real integrate(span<const V> p, Query q, const Cone* cones, span<const int> ids, Work& work) {
        while (!ids.empty()) {
            const Cone& c = cones[ids.front()];
            ids = ids.subspan(1);
            if (!c.count) {
                continue;
            }
            bool clear = false, hidden = true;
            for (int j = 0; j < c.count; j++) {
                auto h = c.h[j];
                Real hi = -numeric_limits<Real>::max(), lo = numeric_limits<Real>::max();
                for (V v : p) {
                    Real d = h.at(v);
                    hi = max(hi, d);
                    lo = min(lo, d);
                }
                if (hi <= 0) {
                    clear = true;
                    break;
                }
                hidden &= lo >= 0;
            }
            if (clear) {
                continue;
            }
            if (hidden) {
                return 0;
            }
            return subtract(p, q, cones, ids, c, work);
        }
        return mass(p, q, work);
    }
    struct Engine {
        vector<Wall> walls;
        vector<Plane> faces;
        vector<Source> src;
        vector<V> vertices, light;
        Real eps = 0;
        bool axial = false;
        int locate(V x, V n) const {
            for (int j = 0; j < int(faces.size()); j++) {
                if (length(cross(n, faces[j].n)) <= numerics().face_across_normal && abs(faces[j].at(x)) <= eps) {
                    return j;
                }
            }
            return -1;
        }
        int face(V x, V n, bool add = false) {
            int f = -1;
            if (axial) {
                for (int j = 0; j < int(faces.size()); ++j) {
                    if (faces[j].at(x) == 0 && equal(cross(faces[j].n, n), {})) {
                        f = j;
                        break;
                    }
                }
            } else {
                f = locate(x, n);
            }
            if (f >= 0 || !add) {
                return f;
            }
            faces.push_back({x, n});
            return int(faces.size()) - 1;
        }
        static bool equal(V a, V b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
        void triangle(V a, V b, V c, bool both) {
            V n = normalize(cross(b - a, c - a));
            if (axial && (n.x != 0) + (n.y != 0) + (n.z != 0) != 1) {
                throw runtime_error("non-axial support");
            }
            int f = face(a, n, true);
            if (faces[f].at(a) != 0 || faces[f].at(b) != 0 || faces[f].at(c) != 0) {
                throw runtime_error("ambiguous plane");
            }
            // Only fuse triangles that share exactly the reversed diagonal, on the
            // same plane, with a strictly convex perimeter. Radiance still uses fragments.
            V v[] = {a, b, c};
            for (auto& z : walls) {
                if (z.face == f && z.count == 3 && z.two_sided == both) {
                    for (int j = 0; j < 3; j++) {
                        for (int k = 0; k < 3; k++) {
                            if (equal(z.v[j], v[(k + 1) % 3]) && equal(z.v[(j + 1) % 3], v[k])) {
                                Wall w{f, 4, {z.v[j], v[(k + 2) % 3], z.v[(j + 1) % 3], z.v[(j + 2) % 3]}};
                                bool convex = true;
                                for (int i = 0; i < 4; i++) {
                                    convex &= dot(n, cross(w.v[(i + 1) % 4] - w.v[i], w.v[(i + 2) % 4] - w.v[i])) > 0;
                                }
                                if (convex) {
                                    w.two_sided = both;
                                    z = w;
                                    return;
                                }
                            }
                        }
                    }
                }
            }
            walls.push_back({f, 3, {a, b, c}, both});
        }
        void bind(span<const V> p, V n, int patch, V o) {
            if (p.size() < 3 || p.size() > 24) {
                throw runtime_error("source polygon");
            }
            int f = face(p.front() + o, n);
            if (f < 0) {
                throw runtime_error("source plane");
            }
            src.push_back({f, patch, int(vertices.size()), int(p.size()), n});
            for (V v : p) {
                vertices.push_back(v + o);
            }
        }
        size_t shape() const {
            return faces.capacity() * sizeof(Plane) + walls.capacity() * sizeof(Wall) +
                   src.capacity() * sizeof(Source) + vertices.capacity() * sizeof(V);
        }
        void prepare(int f, V normal, Bounds box, Scratch& s, Work& stats) const {
            ++stats.prepares;
            s.ids.clear();
            s.terms.clear();
            s.verts.clear();
            s.cones.resize(walls.size());
            Plane horizon{faces[f].a, normal};
            for (auto& a : src) {
                if (a.face == f) {
                    continue;
                }
                Plane front{vertices[a.start], a.n};
                if (front.at(box.high(a.n)) <= 0) {
                    continue;
                }
                Poly above, below;
                split({vertices.data() + a.start, size_t(a.count)}, horizon, above, below);
                if (above.count < 3) {
                    continue;
                }
                auto points = above.verts();
                int begin = s.ids.size();
                bool hidden = false;
                for (int j = 0; j < int(walls.size()); j++) {
                    ++stats.pairs;
                    auto& t = walls[j];
                    if (t.face == a.face || t.face == f) {
                        continue;
                    }
                    Plane b{t.v[0], normalize(cross(t.v[1] - t.v[0], t.v[2] - t.v[0]))};
                    Real low = b.at(box.low(b.n)), high = b.at(box.high(b.n));
                    if (low < 0 && high > 0) {
                        s.ids.push_back(j);
                        continue;
                    }
                    Real sign = low >= 0 ? 1.f : -1.f;
                    Real mn = numeric_limits<Real>::max(), mx = -numeric_limits<Real>::max();
                    for (V v : points) {
                        Real d = sign * b.at(v);
                        mn = min(mn, d);
                        mx = max(mx, d);
                    }
                    if (mn >= 0) {
                        continue;
                    }
                    bool full = (t.two_sided || low > 0) && mx < -eps && max(low, -high) > eps, clear = false;
                    for (int k = 0; k < t.count; k++) {
                        V v = t.v[k], e = t.v[(k + 1) % t.count] - v;
                        bool outside = true;
                        for (V p : points) {
                            V n = sign * cross(p - v, e);
                            Real tol = eps * (abs(n.x) + abs(n.y) + abs(n.z) + length(e) * length(p - v));
                            outside &= dot(n, v - box.low(n)) < -tol;
                            full &= dot(n, v - box.high(n)) > tol;
                            if (!outside && !full) {
                                break;
                            }
                        }
                        if (outside) {
                            clear = true;
                            break;
                        }
                    }
                    if (clear) {
                        continue;
                    }
                    if (full) {
                        hidden = true;
                        break;
                    }
                    s.ids.push_back(j);
                }
                if (hidden) {
                    s.ids.resize(begin);
                    stats.hidden++;
                    continue;
                }
                // Always check source facing at the real query, including eye-plane crossings.
                s.terms.push_back({int(s.verts.size()), above.count, begin, int(s.ids.size()), int(&a - src.data())});
                s.verts.insert(s.verts.end(), points.begin(), points.end());
            }
            stats.peak = max(stats.peak, s.bytes());
        }
        V evaluate(Query q, Scratch& s, Work& stats, Real& white) const {
            return evaluate_plan(q, s, stats, white, s.cones, {});
        }
        V evaluate_plan(Query q, const Scratch& s, Work& stats, Real& white, vector<Cone>& cones,
                        span<const Cone> mask) const {
            cones.resize(walls.size());
            cones.insert(cones.end(), mask.begin(), mask.end());
            for (int j = 0; j < int(walls.size()); j++) {
                auto& w = walls[j];
                auto& c = cones[j];
                V a = w.v[0], n = cross(w.v[1] - a, w.v[2] - a);
                Real d = dot(q.x - a, n);
                Real sign = d > 0 ? 1.f : -1.f;
                c.count = (d == 0 || (!w.two_sided && d < 0)) ? 0 : 1 + w.count;
                c.h[0] = {a, -sign * n};
                for (int k = 0; k < w.count; k++) {
                    V v = w.v[k];
                    c.h[k + 1] = {v, sign * cross(w.v[(k + 1) % w.count] - v, v - q.x)};
                }
            }
            V result{};
            white = 0;
            for (auto a : s.terms) {
                auto& source = src[a.patch];
                if (dot(q.x - vertices[source.start], source.n) <= 0) {
                    continue;
                }
                span<const V> p(s.verts.data() + a.start, a.count);
                auto ids = span<const int>(s.ids).subspan(a.first, a.last - a.first);
                if (!mask.empty()) {
                    thread_local vector<int> clipped;
                    clipped.assign(ids.begin(), ids.end());
                    for (int j = 0; j < int(mask.size()); ++j) {
                        clipped.push_back(int(walls.size()) + j);
                    }
                    ids = clipped;
                    stats.tests += mask.size();
                }
                Real g = ids.empty() ? mass(p, q, stats) : integrate(p, q, cones.data(), ids, stats);
                stats.edges += p.size();
                stats.tests += a.last - a.first;
                stats.visible++;
                stats.cut += a.last != a.first;
                white += g;
                result = result + g * light[source.patch];
            }
            return q.rho * result;
        }
    };
}  // namespace bolt::sector
