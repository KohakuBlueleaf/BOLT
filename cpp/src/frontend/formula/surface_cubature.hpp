#pragma once
#include <algorithm>
#include <map>
#include "formula_patches.hpp"
namespace bolt {
    void detail::PatchSet::form_charts() {
        for (auto& p : patches_)
            p.chart = -1;
        std::vector<bool> rim(count(), false);
        for (int i = 0; i < count(); i++)
            if (!dark_.empty() && dark_[i] && patches_[i].face >= 0)
                for (int j : edges(i))
                    rim[j] = true;
        const auto compatible = [&](int i, int j) {
            const auto& a = patches_[i];
            const auto& b = patches_[j];
            return a.surface == b.surface && a.side == b.side && a.material == b.material && a.uniform == b.uniform &&
                   a.diffuse_average == b.diffuse_average && (dark_.empty() || dark_[i] == dark_[j]);
        };
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < count(); ++i) {
                if (!pass && rim[i])
                    continue;
                auto& root = patches_[i];
                if (root.chart >= 0 || root.box || root.surface < 0)
                    continue;
                root.chart = i;
                std::vector<int> work{i};
                while (!work.empty()) {
                    int j = work.back();
                    work.pop_back();
                    for (int k : edges(j)) {
                        auto& q = patches_[k];
                        if ((!pass && rim[k]) || q.chart >= 0 || q.box || !compatible(i, k))
                            continue;
                        q.chart = i;
                        work.push_back(k);
                    }
                }
            }
            if (!pass) {
                std::vector<int> queue;
                for (int i = 0; i < count(); ++i)
                    if (patches_[i].chart >= 0)
                        queue.push_back(i);
                for (size_t k = 0; k < queue.size(); ++k) {
                    int i = queue[k];
                    for (int j : edges(i))
                        if (rim[j] && patches_[j].chart < 0 && compatible(i, j)) {
                            patches_[j].chart = patches_[i].chart;
                            queue.push_back(j);
                        }
                }
            }
        }
    }
    // A strip of structurally dark receiver separates the two sides even if the
    // surface connects through a doorway. Stretch its projection to at least the
    // support diameter of B2. The metric is continuous across openings: extra
    // knots there refine the chart rather than changing the set of eligible rows.
    static void receiver_metric(const detail::PatchSet& set, const std::vector<int>& ids, SurfaceChart& chart,
                                Real pitch, bool walls) {
        const auto& root = set.patch(ids.front());
        int normal = 0;
        for (int k = 1; k < 3; ++k)
            if (std::abs(root.normal[k]) > std::abs(root.normal[normal]))
                normal = k;
        for (int axis = 0; axis < 3; ++axis) {
            if (axis == normal)
                continue;
            Real low = root.centroid[axis], high = low;
            for (int j : ids) {
                low = std::min(low, set.patch(j).centroid[axis]);
                high = std::max(high, set.patch(j).centroid[axis]);
            }
            std::vector<std::pair<Real, Real>> gaps;
            if (walls)
                for (int j = 0; j < set.count(); ++j) {
                    const auto& p = set.patch(j);
                    if (p.surface != root.surface || p.face != root.face || !set.dark_patches()[j])
                        continue;
                    Real a = high, b = low;
                    for (auto f : p.fragments)
                        for (auto v : set.fragments()[f].poly) {
                            a = std::min(a, v[axis]);
                            b = std::max(b, v[axis]);
                        }
                    if (!(low < a && b < high && b > a && b - a < 3 * pitch))
                        continue;
                    // Exterior borders must not add knots along their length.
                    bool left = false, right = false;
                    for (int k : set.edges(j))
                        if (set.patch(k).chart == chart.id) {
                            left |= set.patch(k).centroid[axis] < a;
                            right |= set.patch(k).centroid[axis] > b;
                        }
                    if (left && right)
                        gaps.emplace_back(a, b);
                }
            std::sort(gaps.begin(), gaps.end());
            gaps.erase(std::unique(gaps.begin(), gaps.end()), gaps.end());
            if (std::getenv("AUDIT_CHART"))
                for (auto [a, b] : gaps)
                    printf("GAP %d %d %g %g h=%g\n", chart.id, axis, double(a), double(b), double(pitch));
            // Pointwise maximum: repeated or overlapping projections of the
            // same wall must not multiply the amount of refinement.
            std::map<Real, std::vector<std::pair<double, int>>> events;
            for (auto [a, b] : gaps) {
                const double rate = 3.0 / (double(b) - a);
                events[a].emplace_back(rate, 1);
                events[b].emplace_back(rate, -1);
            }
            auto& knots = chart.metric.coordinates[axis];
            events.try_emplace(low);
            events.try_emplace(high);
            std::map<double, int> active{{1. / pitch, 1}};
            double last = low, y = double(low) / pitch;
            for (const auto& [x, changes] : events) {
                y += (double(x) - last) * active.rbegin()->first;
                knots.emplace_back(x, Real(y));
                last = x;
                for (auto [rate, change] : changes)
                    if ((active[rate] += change) == 0)
                        active.erase(rate);
            }
        }
    }
    static std::vector<SurfaceChart> surface_cubature(const detail::PatchSet& set, const std::vector<Colour>& field,
                                                      const std::vector<Colour>& slopes,
                                                      const std::vector<Colour>& mean, bool directional = false) {
        std::vector<SurfaceChart> result;
        std::map<int, std::vector<int>> groups;
        for (int i = 0; i < set.count(); ++i) {
            const auto& p = set.patch(i);
            if (directional ? p.uniform : (!p.uniform && (!p.diffuse_average || mean.empty())))
                continue;
            if (p.chart >= 0)
                groups[p.chart].push_back(i);
        }
        for (auto& [id, ids] : groups) {
            double a = 0, a2 = 0;
            for (int i : ids) {
                double m = set.patch(i).area;
                a += m;
                a2 += m * m;
            }
            if (!(a > 0))
                continue;
            SurfaceChart chart{id, Real(std::sqrt(a2 / a)), {}, {}};
            const auto& first = set.patch(ids.front());
            const bool planar =
                first.face >= 0 && !set.dark_patches().empty() && !set.dark_patches()[ids.front()] && ids.size() > 1;
            if (directional && planar)
                receiver_metric(set, ids, chart, chart.pitch, true);
            if (!directional && planar) {
                // Preserve the original number of basis functions over the effective
                // area of the squared signal. For uniform light this gives the
                // original spacing. Cap refinement at the matched box variance.
                double power = 0, square = 0;
                for (int i : ids) {
                    const auto& p = set.patch(i);
                    const auto E = p.uniform ? field.at(set.arriving_first(i)) : mean.at(i);
                    const double w = double(E.x) * E.x + double(E.y) * E.y + double(E.z) * E.z;
                    power += p.area * w;
                    square += p.area * w * w;
                }
                const double fraction = square > 0 ? std::min(1., power / std::sqrt(a * square)) : 1.;
                const Real matched = Real(std::sqrt(a / (6 * ids.size())));
                const Real pitch = std::max(matched, Real(chart.pitch * fraction));
                receiver_metric(set, ids, chart, pitch, true);
                if (std::getenv("AUDIT_CHART"))
                    printf("PITCH %d %.8g %.8g %.8g\n", chart.id, double(chart.pitch), double(matched), double(pitch));
            }
            for (int i : ids) {
                const auto& p = set.patch(i);
                int j = set.arriving_first(i);
                if (p.uniform)
                    chart.arrivals.push_back(j);
                else if (!directional)
                    for (int k = 0; k < set.square_count(); k++)
                        chart.arrivals.push_back(-1 - set.leaving_first(i) - k);
                auto emit = [&](Vec3 x, Real area) {
                    if (directional) {
                        chart.points.push_back({x, area, {}, i});
                        return;
                    }
                    Vec3 d = x - p.centroid;
                    Colour e = p.diffuse_average ? mean.at(i)
                                                 : field.at(j) + dot(d, p.frame.t1) * slopes.at(2 * j) +
                                                       dot(d, p.frame.t2) * slopes.at(2 * j + 1);
                    chart.points.push_back({x, area, e});
                };
                auto triangle = [&](auto&& self, Vec3 u, Vec3 v, Vec3 w, int depth) -> void {
                    if (depth > 0) {
                        auto uv = Real(.5) * (u + v), vw = Real(.5) * (v + w), wu = Real(.5) * (w + u);
                        self(self, u, uv, wu, depth - 1);
                        self(self, v, vw, uv, depth - 1);
                        self(self, w, wu, vw, depth - 1);
                        self(self, uv, vw, wu, depth - 1);
                        return;
                    }
                    Real m = length(cross(v - u, w - u)) / 6;
                    if (m > 0) {
                        const auto base = Real(1. / 6) * (u + v + w);
                        for (auto vertex : {u, v, w})
                            emit(base + Real(.5) * vertex, m);
                    }
                };
                for (int f : p.fragments) {
                    const auto& poly = set.fragments().at(f).poly;
                    for (size_t k = 2; k < poly.size(); ++k) {
                        Vec3 u = poly[0], v = poly[k - 1], w = poly[k];
                        int depth = 0;
                        if (first.face >= 0) {
                            const auto x = chart.map(u), y = chart.map(v), z = chart.map(w);
                            auto reach = std::max({length(x - y), length(x - z), length(y - z)});
                            // Safety cap on extra cubature (4^6 subtriangles per input).
                            constexpr int max_depth = 6;
                            while (reach > 1 && depth < max_depth) {
                                ++depth;
                                reach *= Real(.5);
                            }
                        }
                        triangle(triangle, u, v, w, depth);
                    }
                }
            }
            result.push_back(std::move(chart));
        }
        return result;
    }
}  // namespace bolt
