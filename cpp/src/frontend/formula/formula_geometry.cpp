#include "formula_geometry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/frontend/common/triangle_barycentric.hpp"

namespace bolt {

    namespace detail {

        Poly3 clip_poly(const Poly3& p, const Plane3& plane, bool above) {
            Poly3 out;
            const std::size_t n = p.size();
            const Real sign = above ? 1.0 : -1.0;
            for (std::size_t i = 0; i < n; ++i) {
                const Vec3 a = p[i], b = p[(i + 1) % n];
                const Real va = sign * plane.value(a), vb = sign * plane.value(b);
                if (va >= 0.0) {
                    out.push_back(a);
                }
                if ((va > 0.0 && vb < 0.0) || (va < 0.0 && vb > 0.0)) {
                    const Real s = va / (va - vb);
                    out.push_back(a + s * (b - a));
                }
            }
            if (out.size() < 3) {
                out.clear();
            }
            return out;
        }

        Real poly_area(const Poly3& p) {
            Vec3 sum{};
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                sum = sum + cross(p[i] - p[0], p[i + 1] - p[0]);
            }
            return 0.5 * length(sum);
        }

        Vec3 poly_centroid(const Poly3& p) {
            Vec3 c{};
            Real total = 0.0;
            for (std::size_t i = 1; i + 1 < p.size(); ++i) {
                const Real a = 0.5 * length(cross(p[i] - p[0], p[i + 1] - p[0]));
                c = c + (a / 3.0) * (p[0] + p[i] + p[i + 1]);
                total += a;
            }
            return total > 0.0 ? (1.0 / total) * c : p[0];
        }

        Real poly_extent(const Poly3& p) {
            Real e = 0.0;
            for (std::size_t i = 0; i < p.size(); ++i) {
                e = std::max(e, length(p[(i + 1) % p.size()] - p[i]));
            }
            return e;
        }

        bool polys_share_edge(const Poly3& a, const Poly3& b, Real distance, Real length_min) {
            for (std::size_t i = 0; i < a.size(); ++i) {
                const Vec3 a0 = a[i], a1 = a[(i + 1) % a.size()];
                const Real la = length(a1 - a0);
                if (!(la > 0.0)) {
                    continue;
                }
                const Vec3 da = (1.0 / la) * (a1 - a0);
                for (std::size_t j = 0; j < b.size(); ++j) {
                    const Vec3 b0 = b[j], b1 = b[(j + 1) % b.size()];
                    bool on_line = true;
                    Real t[2];
                    int k = 0;
                    for (const Vec3 q : {b0, b1}) {
                        const Vec3 r = q - a0;
                        const Real along = dot(r, da);
                        on_line = on_line && length(r - along * da) <= distance;
                        t[k++] = along;
                    }
                    if (!on_line) {
                        continue;
                    }
                    const Real lo = std::max<Real>(0.0, std::min(t[0], t[1]));
                    const Real hi = std::min(la, std::max(t[0], t[1]));
                    if (hi - lo > length_min) {
                        return true;
                    }
                }
            }
            return false;
        }

        Vec3 triangle_map(Vec3 a, Vec3 b, Vec3 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        Vec2 triangle_map(Vec2 a, Vec2 b, Vec2 c, Real u, Real v) {
            const Real su = std::sqrt(u);
            return (1.0 - su) * a + (su * (1.0 - v)) * b + (su * v) * c;
        }

        Vec3 barycentric(const std::array<Vec3, 3>& p, Vec3 x) {
            const Vec2 b = triangle_barycentric(p, x);
            return {Real(1.0 - b.x - b.y), b.x, b.y};
        }

        namespace {
            // The same edge functions serve a single line and a whole parallel view.
            struct ParallelTriangle {
                Vec3 base, e1, e2, h;
                Real det, inv;
                ParallelTriangle(Vec3 d, const std::array<Vec3, 3>& p)
                    : base(p[0]), e1(p[1] - base), e2(p[2] - base), h(cross(d, e2)), det(dot(e1, h)),
                      inv(det == 0 ? 0 : Real(1.0 / det)) {}

                bool covers(Vec3 o, Vec3 d, Real& t) const {
                    const Vec3 s = o - base;
                    const Real u = dot(s, h) * inv;
                    if (u < 0 || u > 1) {
                        return false;
                    }
                    const Vec3 q = cross(s, e1);
                    const Real v = dot(d, q) * inv;
                    if (v < 0 || u + v > 1) {
                        return false;
                    }
                    t = dot(e2, q) * inv;
                    return t > 0;
                }
            };
        }  // namespace

        bool ray_triangle(Vec3 o, Vec3 d, const std::array<Vec3, 3>& p, Real& t) {
            const ParallelTriangle tri(d, p);
            return tri.det != 0 && tri.covers(o, d, t);
        }

        namespace {

            constexpr int LEAF_SIZE = 4;

            Vec3 lo_of(const std::array<Vec3, 3>& p) {
                return {std::min({p[0].x, p[1].x, p[2].x}), std::min({p[0].y, p[1].y, p[2].y}),
                        std::min({p[0].z, p[1].z, p[2].z})};
            }
            Vec3 hi_of(const std::array<Vec3, 3>& p) {
                return {std::max({p[0].x, p[1].x, p[2].x}), std::max({p[0].y, p[1].y, p[2].y}),
                        std::max({p[0].z, p[1].z, p[2].z})};
            }

            // The slab test of a ray against a box, for 0 < t < tmax.
            bool hits_box(Vec3 o, Vec3 inv, Vec3 lo, Vec3 hi, Real tmax) {
                Real t0 = 0.0, t1 = tmax;
                for (int a = 0; a < 3; ++a) {
                    const Real i = inv[a];
                    Real near = (lo[a] - o[a]) * i, far = (hi[a] - o[a]) * i;
                    if (near != near || far != far) {
                        // 0 * infinity: the ray runs in the slab's plane; it meets the box only
                        // if the origin lies in the slab.
                        if (o[a] < lo[a] || o[a] > hi[a]) {
                            return false;
                        }
                        continue;
                    }
                    if (near > far) {
                        std::swap(near, far);
                    }
                    t0 = std::max(t0, near);
                    t1 = std::min(t1, far);
                    if (t0 > t1) {
                        return false;
                    }
                }
                return true;
            }

        }  // namespace

        TriangleTree::TriangleTree(const std::vector<std::array<Vec3, 3>>& triangles, const std::vector<int>& plane,
                                   std::vector<int> members)
            : triangles_(&triangles), plane_(&plane), members_(std::move(members)) {
            if (!members_.empty()) {
                build(0, static_cast<int>(members_.size()));
            }
        }

        int TriangleTree::build(int begin, int end) {
            const int index = static_cast<int>(nodes_.size());
            nodes_.emplace_back();
            const auto triangle = [&](int k) -> const std::array<Vec3, 3>& {
                return (*triangles_)[static_cast<std::size_t>(members_[static_cast<std::size_t>(k)])];
            };
            Vec3 lo = lo_of(triangle(begin)), hi = hi_of(triangle(begin));
            for (int k = begin; k < end; ++k) {
                const Vec3 a = lo_of(triangle(k)), b = hi_of(triangle(k));
                lo = {std::min(lo.x, a.x), std::min(lo.y, a.y), std::min(lo.z, a.z)};
                hi = {std::max(hi.x, b.x), std::max(hi.y, b.y), std::max(hi.z, b.z)};
            }
            const Vec3 size = hi - lo;
            const Real pad = numerics().piece_tree_pad * std::max({size.x, size.y, size.z});
            nodes_[static_cast<std::size_t>(index)].lo = lo - Vec3{pad, pad, pad};
            nodes_[static_cast<std::size_t>(index)].hi = hi + Vec3{pad, pad, pad};
            if (end - begin <= LEAF_SIZE) {
                nodes_[static_cast<std::size_t>(index)].first = begin;
                nodes_[static_cast<std::size_t>(index)].count = end - begin;
                return index;
            }
            const int axis = size.x >= size.y && size.x >= size.z ? 0 : size.y >= size.z ? 1 : 2;
            const auto centre = [&](int m) {
                const auto& t = (*triangles_)[static_cast<std::size_t>(m)];
                return lo_of(t)[axis] + hi_of(t)[axis];
            };
            const int mid = begin + (end - begin) / 2;
            std::nth_element(members_.begin() + begin, members_.begin() + mid, members_.begin() + end,
                             [&](int a, int b) { return centre(a) < centre(b); });
            const int left = build(begin, mid);
            const int right = build(mid, end);
            nodes_[static_cast<std::size_t>(index)].first = left;
            nodes_[static_cast<std::size_t>(index)].second = right;
            nodes_[static_cast<std::size_t>(index)].count = 0;
            return index;
        }

        int TriangleTree::nearest(Vec3 o, Vec3 d, int skip_plane, Real* t) const {
            auto* q = query_counts();
            if (nodes_.empty()) {
                if (q) {
                    ++q->cell_nearest.empty;
                }
                return -1;
            }
            if (q) {
                ++q->cell_nearest.traces;
            }
            const Real inf = std::numeric_limits<Real>::infinity();
            const Vec3 inv{Real(d.x == 0.0 ? inf : Real(1.0) / d.x), Real(d.y == 0.0 ? inf : Real(1.0) / d.y),
                           Real(d.z == 0.0 ? inf : Real(1.0) / d.z)};
            int best = -1;
            Real best_t = *t;
            int stack[128];
            int top = 0;
            stack[top++] = 0;
            while (top > 0) {
                const Node& node = nodes_[static_cast<std::size_t>(stack[--top])];
                if (q) {
                    ++q->cell_nearest.nodes;
                }
                if (!hits_box(o, inv, node.lo, node.hi, best_t)) {
                    continue;
                }
                if (node.count > 0) {
                    for (int k = node.first; k < node.first + node.count; ++k) {
                        const int m = members_[static_cast<std::size_t>(k)];
                        if (skip_plane >= 0 && (*plane_)[static_cast<std::size_t>(m)] == skip_plane) {
                            continue;
                        }
                        if (q) {
                            ++q->cell_nearest.tests;
                        }
                        Real h = 0.0;
                        if (ray_triangle(o, d, (*triangles_)[static_cast<std::size_t>(m)], h) &&
                            (h < best_t || (h == best_t && best >= 0 && m < best))) {
                            best_t = h;
                            best = m;
                        }
                    }
                } else if (top + 2 <= 128) {
                    stack[top++] = node.first;
                    stack[top++] = node.second;
                }
            }
            if (best >= 0) {
                *t = best_t;
            }
            return best;
        }

        void TriangleTree::all_hits(Vec3 o, Vec3 d, Real tmax, std::vector<std::pair<Real, int>>* out) const {
            out->clear();
            auto* q = query_counts();
            if (nodes_.empty()) {
                if (q) {
                    ++q->cell_all.empty;
                }
                return;
            }
            if (q) {
                ++q->cell_all.traces;
            }
            const Real inf = std::numeric_limits<Real>::infinity();
            const Vec3 inv{Real(d.x == 0.0 ? inf : Real(1.0) / d.x), Real(d.y == 0.0 ? inf : Real(1.0) / d.y),
                           Real(d.z == 0.0 ? inf : Real(1.0) / d.z)};
            int stack[128];
            int top = 0;
            stack[top++] = 0;
            while (top > 0) {
                const Node& node = nodes_[static_cast<std::size_t>(stack[--top])];
                if (q) {
                    ++q->cell_all.nodes;
                }
                if (!hits_box(o, inv, node.lo, node.hi, tmax)) {
                    continue;
                }
                if (node.count > 0) {
                    for (int k = node.first; k < node.first + node.count; ++k) {
                        const int m = members_[static_cast<std::size_t>(k)];
                        if (q) {
                            ++q->cell_all.tests;
                        }
                        Real h = 0.0;
                        if (ray_triangle(o, d, (*triangles_)[static_cast<std::size_t>(m)], h) && h < tmax) {
                            out->push_back({h, m});
                        }
                    }
                } else if (top + 2 <= 128) {
                    stack[top++] = node.first;
                    stack[top++] = node.second;
                }
            }
            std::sort(out->begin(), out->end());
        }

        void TriangleTree::raster_entries(Vec3 d, std::vector<EntrySample>& samples) const {
            auto* counts = query_counts();
            if (counts) {
                ++counts->views;
                counts->points += static_cast<long long>(samples.size());
                counts->triangles += static_cast<long long>(members_.size());
            }
            const Real inf = std::numeric_limits<Real>::infinity();
            const Vec3 inv{d.x == 0 ? inf : Real(1) / d.x, d.y == 0 ? inf : Real(1) / d.y,
                           d.z == 0 ? inf : Real(1) / d.z};
            for (auto& s : samples) {
                s.hits.clear();
            }
            for (const auto& leaf : nodes_) {
                for (int k = 0; k < leaf.count; ++k) {
                    const int m = members_[leaf.first + k];
                    const ParallelTriangle tri(d, (*triangles_)[m]);
                    if (tri.det == 0) {
                        continue;
                    }
                    if (counts) {
                        counts->tested += static_cast<long long>(samples.size());
                    }
                    for (auto& s : samples) {
                        Real t;
                        const Real limit = s.leaves ? s.exit.distance : inf;
                        if (!tri.covers(s.origin, d, t) || !(t < limit)) {
                            continue;
                        }
                        // A rounded edge hit must also pass the original padded slab.
                        // All ancestors enclose the leaf, so no tree walk is needed.
                        if (counts) {
                            ++counts->leaf_tests;
                        }
                        if (hits_box(s.origin, inv, leaf.lo, leaf.hi, limit)) {
                            s.hits.emplace_back(t, m);
                        }
                    }
                }
            }
            for (auto& s : samples) {
                std::sort(s.hits.begin(), s.hits.end());
                if (counts) {
                    const auto layers = static_cast<long long>(s.hits.size());
                    counts->covered += layers;
                    counts->max_layers = std::max(counts->max_layers, layers);
                }
            }
        }

        void TriangleTree::paired_hits(const std::array<Vec3, 2>& origins, Vec3 d, const std::array<Real, 2>& limits,
                                       std::array<Layers, 2>& out) const {
            out[0].clear();
            out[1].clear();
            auto* q = query_counts();
            if (empty()) {
                if (q) {
                    q->cell_all.empty += 2;
                }
                return;
            }
            if (q) {
                ++q->cell_pair.traces;
            }
            const Real inf = std::numeric_limits<Real>::infinity();
            const Vec3 inv{d.x == 0 ? inf : Real(1) / d.x, d.y == 0 ? inf : Real(1) / d.y,
                           d.z == 0 ? inf : Real(1) / d.z};
            struct Visit {
                int node, mask;
            };
            Visit stack[128];
            int top = 0;
            stack[top++] = {0, 3};
            while (top) {
                auto [index, mask] = stack[--top];
                const Node& n = nodes_[index];
                if (q) {
                    ++q->cell_pair.nodes;
                    q->pair_boxes += mask == 3 ? 2 : 1;
                }
                for (int j = 0; j < 2; ++j) {
                    if ((mask & (1 << j)) && !hits_box(origins[j], inv, n.lo, n.hi, limits[j])) {
                        mask &= ~(1 << j);
                    }
                }
                if (!mask) {
                    continue;
                }
                if (!n.count) {
                    stack[top++] = {n.first, mask};
                    stack[top++] = {n.second, mask};
                    continue;
                }
                for (int k = n.first; k < n.first + n.count; ++k) {
                    const int m = members_[k];
                    for (int j = 0; j < 2; ++j) {
                        if (mask & (1 << j)) {
                            if (q) {
                                ++q->cell_pair.tests;
                            }
                            Real h;
                            if (ray_triangle(origins[j], d, (*triangles_)[m], h) && h < limits[j]) {
                                out[j].emplace_back(h, m);
                            }
                        }
                    }
                }
            }
            for (auto& hits : out) {
                std::sort(hits.begin(), hits.end());
                if (q) {
                    q->pair_hits += static_cast<long long>(hits.size());
                }
            }
        }

    }  // namespace detail

}  // namespace bolt
