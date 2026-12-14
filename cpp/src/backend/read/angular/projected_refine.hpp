// Contact cuts, then area and contrast refinement of the projected response (7.1.1).
#pragma once
#include "projected_domain.hpp"
#include <queue>
namespace bolt::sector {
    struct Surface {
        std::array<Vec3, 3> p;
        Vec3 n, rho;
        int owner, side;
        std::uint64_t key;
    };
    struct Model {
        Engine rest, lamps;
    };
}  // namespace bolt::sector
namespace bolt::adaptive {
    using namespace sector;
    struct Cell {
        Poly p;
        V n, rho, centroid{}, value{};
        Real area = 0;
        int f, owner, side;
        std::uint64_t key;
        void measure() {
            area = 0;
            centroid = {};
            auto a = p.v[0];
            for (int i = 2; i < p.count; i++) {
                auto u = p.v[i - 1] - a, v = p.v[i] - a;
                Real w = .5f * length(cross(u, v));
                area += w;
                centroid = centroid + w * (u + v);
            }
            if (area > 0) {
                centroid = a + (1.f / (3 * area)) * centroid;
            }
        }
    };
    struct Candidate {
        Cell a, b;
        Real loss = 0;
        V avg{};
    };
    struct Worker {
        Scratch direct, indirect;
        Work w;
        Candidate estimate(const Model& m, Cell h, bool geometry = false) {
            V a{}, axis{};
            Real extent = 0;
            Bounds box;
            for (V x : h.p.verts()) {
                box.add(x);
                for (V y : h.p.verts()) {
                    V delta = y - x;
                    Real e = dot(delta, delta);
                    if (e > extent) {
                        a = x;
                        extent = e;
                        axis = delta;
                    }
                }
            }
            // Cut perpendicular to the longer direction of the source's bounding
            // rectangle in its own plane. No receiver position enters the tree.
            auto other = cross(h.n, axis);
            V u{}, v{};
            Real area = numeric_limits<Real>::max();
            for (int i = 0; i < h.p.count; i++) {
                V d = h.p.v[(i + 1) % h.p.count] - h.p.v[i];
                if (length(d) == 0) {
                    continue;
                }
                d = normalize(d);
                V e = cross(h.n, d);
                Real lo = numeric_limits<Real>::max(), hi = -numeric_limits<Real>::max(), bot = lo, top = hi;
                for (V x : h.p.verts()) {
                    V r = x - a;
                    lo = min(lo, dot(r, d));
                    hi = max(hi, dot(r, d));
                    bot = min(bot, dot(r, e));
                    top = max(top, dot(r, e));
                }
                if ((hi - lo) * (top - bot) < area) {
                    area = (hi - lo) * (top - bot);
                    u = (hi - lo) * d;
                    v = (top - bot) * e;
                    other = length(u) > length(v) ? u : v;
                }
            }
            Candidate t{};
            t.a.f = t.b.f = h.f;
            t.a.n = t.b.n = h.n;
            t.a.rho = t.b.rho = h.rho;
            t.a.side = t.b.side = h.side;
            t.a.owner = t.b.owner = h.owner;
            t.a.key = t.b.key = h.key;
            split(h.p.verts(), {h.centroid, other}, t.a.p, t.b.p);
            t.a.measure();
            t.b.measure();
            if (geometry) {
                return t;
            }
            m.rest.prepare(h.f, h.n, box, indirect, w);
            m.lamps.prepare(h.f, h.n, box, direct, w);
            auto estimate = [&](Cell& q) {
                Real white;
                Query x{q.centroid, q.n, q.rho};
                q.value = m.rest.evaluate(x, indirect, w, white) + m.lamps.evaluate(x, direct, w, white);
            };
            if (t.a.area <= 0 || t.b.area <= 0) {
                estimate(h);
                t.avg = h.value;
                return t;
            }
            estimate(t.a);
            estimate(t.b);
            const Real A = t.a.area, B = t.b.area;
            V diff = t.a.value - t.b.value;
            t.avg = (1.f / (A + B)) * (A * t.a.value + B * t.b.value);
            // Reduction of integrated squared error by splitting this constant RGB.
            t.loss = (A * B / (A + B)) * dot(diff, diff);
            return t;
        }
    };
    vector<Cell> partition(Engine& e, const vector<Surface>& roots, int budget) {
        vector<Cell> cells;
        priority_queue<pair<Real, int>> heap;

        cells.reserve(budget);
        for (const auto& tri : roots) {
            Cell h{};
            for (auto x : tri.p) {
                h.p.add(x);
            }
            h.measure();
            if (!(h.area > 0)) {
                continue;
            }
            h.n = tri.n;
            h.rho = tri.rho;
            h.side = tri.side;
            h.owner = tri.owner;
            h.key = tri.key;
            h.f = e.face(tri.p[0], h.n);
            if (h.f < 0) {
                throw runtime_error("unsupported root");
            }
            // Split before quadrature wherever the closure of an opaque wall
            // reaches the receiver. Otherwise a node inside an adjacent solid can
            // represent the lit side of its contact edge. Both children share cuts.
            size_t start = cells.size();
            cells.push_back(h);
            if (int(cells.size()) > budget) {
                throw runtime_error("support exceeds leaf budget");
            }
            for (const auto& w : e.walls) {
                if (w.face == h.f) {
                    continue;
                }
                const auto surface = e.faces[h.f];
                Real low = numeric_limits<Real>::max(), high = -numeric_limits<Real>::max();
                Bounds footprint;
                for (int j = 0; j < w.count; j++) {
                    Real d = surface.at(w.v[j]);
                    low = min(low, d);
                    high = max(high, d);
                    footprint.add(w.v[j]);
                }
                if (low > e.eps || high < -e.eps) {
                    continue;
                }
                const auto divider = e.faces[w.face];
                auto end = cells.size();
                for (size_t j = start; j < end; j++) {
                    Bounds extent;
                    Real u = numeric_limits<Real>::max(), v = -numeric_limits<Real>::max();
                    for (auto p : cells[j].p.verts()) {
                        extent.add(p);
                        Real d = divider.at(p);
                        u = min(u, d);
                        v = max(v, d);
                    }
                    if (u >= -e.eps || v <= e.eps) {
                        continue;
                    }
                    bool overlaps = true;
                    for (int k = 0; k < 3; k++) {
                        overlaps &= extent.lo[k] <= footprint.hi[k] + e.eps && footprint.lo[k] <= extent.hi[k] + e.eps;
                    }
                    if (!overlaps) {
                        continue;
                    }
                    Cell l = cells[j], r = cells[j];
                    l.p.count = r.p.count = 0;
                    split(cells[j].p.verts(), divider, l.p, r.p);
                    l.measure();
                    r.measure();
                    if (l.area > 0 && r.area > 0) {
                        cells[j] = l;
                        cells.push_back(r);
                        if (int(cells.size()) > budget) {
                            throw runtime_error("contact partition exceeds leaf budget");
                        }
                    }
                }
            }
        }
        for (int i = 0; i < int(cells.size()); i++) {
            heap.emplace(cells[i].area, i);
        }
        Worker worker;
        const Model geometry_only{};
        // Half the leaf budget ensures area coverage, half targets high variation.
        while (!heap.empty() && int(cells.size()) < budget / 2) {
            int i = heap.top().second;
            heap.pop();
            auto halves = worker.estimate(geometry_only, cells[i], true);
            if (!(halves.a.area > 0 && halves.b.area > 0)) {
                continue;
            }
            cells[i] = halves.a;
            cells.push_back(halves.b);
            heap.emplace(halves.a.area, i);
            heap.emplace(halves.b.area, int(cells.size()) - 1);
        }
        return cells;
    }
    Work refine(Model& m, vector<Cell>& cells, int budget) {
        auto& e = m.rest;
        Engine next;
        next.faces = e.faces;
        next.walls = e.walls;
        next.eps = e.eps;
        priority_queue<pair<Real, int>> heap;
        vector<Candidate> t(cells.size());
        Worker worker;
        for (int i = 0; i < int(cells.size()); i++) {
            t[i] = worker.estimate(m, cells[i]);
        }
        for (int i = 0; i < int(cells.size()); i++) {
            heap.emplace(t[i].loss, i);
        }
        while (int(cells.size()) < budget && !heap.empty() && heap.top().first > 0) {
            vector<int> ids;
            while (!heap.empty() && heap.top().first > 0 && ids.size() < 32 && int(cells.size()) < budget) {
                int i = heap.top().second;
                heap.pop();
                ids.push_back(i);
                ids.push_back(int(cells.size()));
                cells[i] = t[i].a;
                cells.push_back(t[i].b);
            }
            t.resize(cells.size());
            {
                for (int i : ids) {
                    t[i] = worker.estimate(m, cells[i]);
                }
            }
            for (int i : ids) {
                heap.emplace(t[i].loss, i);
            }
        }
        for (int i = 0; i < int(cells.size()); i++) {
            auto& h = cells[i];
            next.bind(h.p.verts(), h.n, i, {});
            next.light.push_back(t[i].avg);
        }
        e = move(next);
        return worker.w;
    }
}  // namespace bolt::adaptive
