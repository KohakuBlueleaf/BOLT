// World-space plans for the complement of the conditional cosine disk (§7).
#pragma once
#include <map>
#include <mutex>
#include <tuple>
#include "bolt/backend/read/angular.hpp"
#include "bolt/backend/read/stats.hpp"
#include "projected_domain.hpp"
#include "split_domain.hpp"

namespace bolt {
    class SplitField final : public SplitProjection {
        using Bounds = sector::Bounds;
        using Mask = std::vector<sector::Cone>;
        using Key = std::tuple<int, int, int, Real, Real, Real>;
        template <class T> struct Bucket {
            std::mutex guard;
            std::map<Key, T> entries;
        };
        struct Node {
            Colour value{};
            bool valid = false;
        };
        mutable std::array<Bucket<sector::Scratch>, 128> plans;
        mutable std::array<Bucket<Node>, 256> nodes;
        static constexpr int DIVISIONS = 8;

        // The facing sides have disjoint interiors within one box. Subtract earlier
        // boxes only. The same four planes serve clipping and proposal membership.
        bool footprint(Vec3 x, Vec3 n, Mask& mask, SplitDomain* domain, sector::Work& work) const {
            mask.clear();
            Real total = 0;
            for (const auto& box : boxes) {
                const int first = int(mask.size());
                for (int k = 0; k < 3; ++k) {
                    if (x[k] >= box.lo[k] && x[k] <= box.hi[k]) {
                        continue;
                    }
                    const int i = (k + 1) % 3, j = (k + 2) % 3;
                    Vec3 p[4] = {box.lo, box.lo, box.lo, box.lo};
                    auto set = [](Vec3& point, int axis, Real value) {
                        (axis == 0 ? point.x : axis == 1 ? point.y : point.z) = value;
                    };
                    for (auto& point : p) {
                        set(point, k, x[k] < box.lo[k] ? box.lo[k] : box.hi[k]);
                    }
                    set(p[1], i, box.hi[i]);
                    set(p[2], i, box.hi[i]);
                    set(p[2], j, box.hi[j]);
                    set(p[3], j, box.hi[j]);
                    sector::Cone cone{};
                    cone.count = 4;
                    for (int h = 0; h < 4; ++h) {
                        Vec3 v = cross(p[h] - x, p[(h + 1) % 4] - x);
                        const Real sign = dot(v, p[(h + 2) % 4] - x);
                        if (!(std::abs(sign) > 0)) {
                            return false;
                        }
                        cone.h[h] = {x, sign < 0 ? -v : v};
                    }
                    if (domain) {
                        sector::Poly above, below;
                        sector::split(p, {x, n}, above, below);
                        if (above.count >= 3) {
                            int ids[3 * SplitDomain::MAX_BOXES];
                            for (int h = 0; h < first; ++h) {
                                ids[h] = h;
                            }
                            domain->measure += sector::integrate(above.verts(), {x, n, {}}, mask.data(),
                                                                 {ids, std::size_t(first)}, work);
                            work.tests += first;
                        }
                        domain->planes.push_back({cone.h[0].n, cone.h[1].n, cone.h[2].n, cone.h[3].n});
                    }
                    mask.push_back(cone);
                }
                if (int(mask.size()) == first) {
                    return false;
                }
                if (!domain) {
                    continue;
                }
                // Bound the spherical cap's orthographic image. Near its pole use
                // the full disk rather than rotating the cap onto an arbitrary axis.
                SplitDomain::Patch patch{};
                patch.n = n;
                const Vec3 d = Real(.5) * (box.lo + box.hi) - x;
                const Real dist = length(d), radius = Real(.5) * length(box.hi - box.lo);
                const Real guard = std::sqrt(std::numeric_limits<Real>::epsilon());
                const Vec3 axis = cross(n, d);
                const bool aligned = length(axis) <= guard * dist;
                patch.v =
                    normalize(aligned ? cross(n, std::abs(n.x) < Real(.8) ? Vec3{1, 0, 0} : Vec3{0, 1, 0}) : axis);
                patch.u = cross(patch.v, n);
                if (dist > radius && !aligned) {
                    const Real sn = std::min(Real(1), radius / dist + guard), cs = std::sqrt(1 - sn * sn);
                    const Real cx = dot(d, patch.u) / dist, cz = std::abs(dot(d, n) / dist);
                    patch.left = cx <= -cs ? -1 : cx * cs - cz * sn - guard;
                    patch.right = cx >= cs ? 1 : cx * cs + cz * sn + guard;
                    patch.height = sn;
                }
                const Real area = (patch.right - patch.left) * 2 * patch.height;
                patch.prefix = total + area;
                if (!(area > 0) || std::abs(patch.prefix - total - area) > guard * area) {
                    return false;
                }
                total = patch.prefix;
                patch.end = mask.size();
                domain->patches.push_back(patch);
            }
            return true;
        }
        struct Chart {
            int face;
            Vec3 origin, n, u, v;
            Real width;
            Key key(int i, int j) const { return {face, i, j, n.x, n.y, n.z}; }
            Vec3 point(int i, int j, Real h) const { return origin + (i * h) * u + (j * h) * v; }
            unsigned hash(int i, int j) const {
                return unsigned(i) * 7177u ^ unsigned(j) * 7907u ^ unsigned(face) * 15823u;
            }
        };
        const sector::Scratch& plan(const Chart& chart, int i, int j, sector::Work& work) const {
            auto& b = plans[chart.hash(i, j) % plans.size()];
            std::lock_guard hold(b.guard);
            const auto key = chart.key(i, j);
            auto it = b.entries.find(key);
            if (it != b.entries.end()) {
                return it->second;
            }
            Bounds bounds;
            for (int k = 0; k < 4; ++k) {
                bounds.add(chart.point(i + (k & 1), j + (k >> 1), chart.width));
            }
            const Vec3 margin{engine.eps, engine.eps, engine.eps};
            bounds.lo = bounds.lo - margin;
            bounds.hi = bounds.hi + margin;
            sector::Scratch scratch;
            engine.prepare(chart.face, chart.n, bounds, scratch, work);
            scratch.cones = {};
            scratch.cones.shrink_to_fit();
            scratch.terms.shrink_to_fit();
            scratch.ids.shrink_to_fit();
            scratch.verts.shrink_to_fit();
            return b.entries.emplace(key, std::move(scratch)).first->second;
        }
        // Point integration near contact. The distance is a heuristic, not an error bound.
        Real blend(const Chart& chart, Vec3 x, Real step) const {
            Real distance = 6 * step;
            auto consider = [&](const Bounds& bounds) {
                Real sum = 0;
                for (int i = 0; i < 3; ++i) {
                    const Real d = std::max({Real(0), bounds.lo[i] - x[i], x[i] - bounds.hi[i]});
                    sum += d * d;
                }
                distance = std::min(distance, std::sqrt(sum));
            };
            for (const auto& w : engine.walls) {
                if (w.face != chart.face) {
                    Bounds bounds;
                    for (int i = 0; i < w.count; ++i) {
                        bounds.add(w.v[i]);
                    }
                    consider(bounds);
                }
            }
            for (const auto& box : boxes) {
                consider(box);
            }
            const Real t = std::clamp((distance / step - 3) / 2, Real(0), Real(1));
            return t * t * (3 - 2 * t);
        }
        Node node(const Chart& chart, int i, int j, sector::Work& work, Mask& cones) const {
            auto& b = nodes[chart.hash(i, j) % nodes.size()];
            std::lock_guard hold(b.guard);
            auto [it, fresh] = b.entries.try_emplace(chart.key(i, j));
            auto& result = it->second;
            if (fresh) {
                const Vec3 y = chart.point(i, j, chart.width / DIVISIONS);
                Mask mask;
                try {
                    if (footprint(y, chart.n, mask, nullptr, work)) {
                        // Always use the floor tile, even for a shared corner requested from another tile.
                        const auto& local = plan(chart, int(std::floor(Real(i) / DIVISIONS)),
                                                 int(std::floor(Real(j) / DIVISIONS)), work);
                        Real white{};
                        result.value = engine.evaluate_plan({y, chart.n, {1, 1, 1}}, local, work, white, cones, mask);
                        result.valid = true;
                    }
                } catch (const std::runtime_error&) {
                    result.valid = false;
                }
            }
            return result;
        }
        bool project(Vec3 x, Vec3 n, Colour rho, Colour& out, SplitDomain& domain, sector::Work& work) const {
            int face = -1;
            for (int i = 0; i < int(engine.faces.size()); ++i) {
                const auto& plane = engine.faces[i];
                if (length(cross(plane.n, n)) <= numerics().face_across_normal && std::abs(plane.at(x)) <= engine.eps) {
                    if (face >= 0) {
                        return false;
                    }
                    face = i;
                }
            }
            if (face < 0 || !(width > 0)) {
                return false;
            }
            const Vec3 u = normalize(cross(n, std::abs(n.x) < Real(.8) ? Vec3{1, 0, 0} : Vec3{0, 1, 0}));
            const Chart chart{face, engine.faces[face].a, n, u, cross(n, u), width};
            const Real step = width / DIVISIONS;
            const Real s = dot(x - chart.origin, u) / step, t = dot(x - chart.origin, chart.v) / step;
            const Real limit = Real(std::numeric_limits<int>::max() / 2);
            if (!(std::abs(s) < limit && std::abs(t) < limit)) {
                return false;
            }
            Mask mask;
            if (!footprint(x, n, mask, &domain, work)) {
                return false;
            }
            thread_local Mask cones;
            const int i = int(std::floor(s)), j = int(std::floor(t));
            const Real a = s - i, b = t - j, alpha = blend(chart, x, step);
            Colour sum{};
            Real exact = 1 - alpha;
            for (int k = 0; k < 4 && alpha > 0; ++k) {
                const Real weight = alpha * ((k & 1) ? a : 1 - a) * ((k >> 1) ? b : 1 - b);
                if (weight == 0) {
                    continue;
                }
                const Node value = node(chart, i + (k & 1), j + (k >> 1), work, cones);
                if (value.valid) {
                    sum = sum + weight * value.value;
                } else {
                    exact += weight;
                }
            }
            out = rho * sum;
            if (exact > 0) {
                Real white{};
                const auto& local = plan(chart, int(std::floor(s / DIVISIONS)), int(std::floor(t / DIVISIONS)), work);
                out = out + exact * engine.evaluate_plan({x, n, rho}, local, work, white, cones, mask);
            }
            return true;
        }

    public:
        sector::Engine engine;
        std::vector<Bounds> boxes;
        Real width = 0;
        bool read(Vec3 x, Vec3 n, Colour rho, Colour& out, SplitDomain& domain, ReadStats& stats) const override {
            sector::Work work;
            bool ok = false;
            try {
                ok = project(x, n, rho, out, domain, work);
            } catch (const std::runtime_error&) {
                ok = false;
            }
            stats.angular_projected += ok;
            stats.angular_edges += work.edges;
            stats.angular_cuts += work.tests;
            stats.angular_prepares += work.prepares;
            stats.angular_pairs += work.pairs;
            stats.angular_splits += work.splits;
            stats.angular_masses += work.masses;
            return ok;
        }
    };
}  // namespace bolt
