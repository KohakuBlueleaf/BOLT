#include "surfaces.hpp"

#include <algorithm>
#include <cstdint>
#include <tuple>

namespace bolt {

    namespace {

        struct DirectedEdge {
            // The corners in order (lo before hi), and whether the triangle runs from
            // lo to hi.
            Vec3 lo, hi;
            int triangle = 0, edge = 0;
            bool forward = true;
        };

        bool before(const Vec3& a, const Vec3& b) {
            return std::tie(a.x, a.y, a.z) < std::tie(b.x, b.y, b.z);
        }

        bool same(const Vec3& a, const Vec3& b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }

        bool edge_before(const DirectedEdge& a, const DirectedEdge& b) {
            if (!same(a.lo, b.lo)) {
                return before(a.lo, b.lo);
            }
            return before(a.hi, b.hi);
        }

        int find(std::vector<int>& parent, int x) {
            while (parent[static_cast<std::size_t>(x)] != x) {
                parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(
                    parent[static_cast<std::size_t>(x)])];
                x = parent[static_cast<std::size_t>(x)];
            }
            return x;
        }

    }  // namespace

    Adjacency build_adjacency(const std::vector<std::array<Vec3, 3>>& triangles) {
        Adjacency out;
        out.neighbour.assign(triangles.size(), {-1, -1, -1});
        std::vector<DirectedEdge> edges;
        edges.reserve(3 * triangles.size());
        for (std::size_t t = 0; t < triangles.size(); ++t) {
            for (int k = 0; k < 3; ++k) {
                const Vec3& a = triangles[t][static_cast<std::size_t>(k)];
                const Vec3& b = triangles[t][static_cast<std::size_t>((k + 1) % 3)];
                if (same(a, b)) {
                    continue;
                }
                DirectedEdge e;
                e.forward = before(a, b);
                e.lo = e.forward ? a : b;
                e.hi = e.forward ? b : a;
                e.triangle = static_cast<int>(t);
                e.edge = k;
                edges.push_back(e);
            }
        }
        out.edges = static_cast<long>(edges.size());
        std::sort(edges.begin(), edges.end(), edge_before);
        std::size_t i = 0;
        while (i < edges.size()) {
            std::size_t j = i + 1;
            while (j < edges.size() && same(edges[j].lo, edges[i].lo) &&
                   same(edges[j].hi, edges[i].hi)) {
                ++j;
            }
            if (j - i == 2 && edges[i].forward != edges[i + 1].forward) {
                const DirectedEdge& p = edges[i];
                const DirectedEdge& q = edges[i + 1];
                out.neighbour[static_cast<std::size_t>(p.triangle)]
                             [static_cast<std::size_t>(p.edge)] = q.triangle;
                out.neighbour[static_cast<std::size_t>(q.triangle)]
                             [static_cast<std::size_t>(q.edge)] = p.triangle;
                out.shared += 2;
            }
            i = j;
        }
        return out;
    }

    std::vector<int> components(const Adjacency& adjacency,
                                const std::vector<signed char>& facing,
                                std::vector<std::uint8_t>* cut, long* count) {
        const std::size_t n = adjacency.neighbour.size();
        std::vector<int> parent(n);
        for (std::size_t t = 0; t < n; ++t) {
            parent[t] = static_cast<int>(t);
        }
        cut->assign(n, 0);
        for (std::size_t t = 0; t < n; ++t) {
            for (int k = 0; k < 3; ++k) {
                const int m = adjacency.neighbour[t][static_cast<std::size_t>(k)];
                const bool smooth = facing[t] != 0 && m >= 0 &&
                                    facing[static_cast<std::size_t>(m)] == facing[t];
                if (!smooth) {
                    (*cut)[t] = static_cast<std::uint8_t>((*cut)[t] | (1u << k));
                } else if (static_cast<std::size_t>(m) > t) {
                    // Joined: the lesser root stays the root, so the number of a
                    // component is its least triangle.
                    int a = find(parent, static_cast<int>(t)), b = find(parent, m);
                    if (a != b) {
                        parent[static_cast<std::size_t>(std::max(a, b))] =
                            std::min(a, b);
                    }
                }
            }
        }
        std::vector<int> out(n, -1);
        long roots = 0;
        for (std::size_t t = 0; t < n; ++t) {
            if (facing[t] == 0) {
                continue;
            }
            out[t] = find(parent, static_cast<int>(t));
            roots += out[t] == static_cast<int>(t) ? 1 : 0;
        }
        *count = roots;
        return out;
    }

}  // namespace bolt
