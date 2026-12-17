#pragma once
#include <algorithm>
#include <map>
#include "formula_patches.hpp"
#include "bolt/core/sum.hpp"
namespace bolt {
    void detail::PatchSet::form_charts() {
        for (auto& p : patches_)
            p.chart = -1;
        // Connectivity and support are different. A patch touching a dark patch is
        // not itself dark: removing the one-ring before flooding can sever a lit
        // corridor. Do not introduce a watershed seam when restoring that ring.
        // Keep the barrier in the support metric (receiver_metric), not in a
        // dilation of the dark set.
        const auto compatible = [&](int i, int j) {
            const auto& a = patches_[i];
            const auto& b = patches_[j];
            return a.surface == b.surface && a.side == b.side && a.material == b.material && a.uniform == b.uniform &&
                   a.diffuse_average == b.diffuse_average && (dark_.empty() || dark_[i] == dark_[j]);
        };
        for (int i = 0; i < count(); ++i) {
            auto& root = patches_[i];
            if (root.chart >= 0 || root.box || root.surface < 0)
                continue;
            root.chart = i;
            std::vector<int> work{i};
            while (!work.empty()) {
                const int j = work.back();
                work.pop_back();
                for (int k : edges(j)) {
                    auto& q = patches_[k];
                    if (q.chart >= 0 || q.box || !compatible(i, k))
                        continue;
                    q.chart = i;
                    work.push_back(k);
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
            if (walls) {
                // An isolated unlit sample is not a wall. Only insert a knot if
                // the two-sided strip runs at least one lattice interval along
                // the other tangent. Join adjacent pieces before measuring it:
                // subdivision of a thin wall must not turn it into pinholes.
                const int tangent = 3 - normal - axis;
                struct Strip {
                    Real a, b, lo, hi;
                };
                std::map<int, Strip> strips;
                for (int j = 0; j < set.count(); ++j) {
                    const auto& p = set.patch(j);
                    if (p.surface != root.surface || p.face != root.face || !set.dark_patches()[j])
                        continue;
                    Real a = high, b = low;
                    Real lo = p.centroid[tangent], hi = lo;
                    for (auto f : p.fragments)
                        for (auto v : set.fragments()[f].poly) {
                            a = std::min(a, v[axis]);
                            b = std::max(b, v[axis]);
                            lo = std::min(lo, v[tangent]);
                            hi = std::max(hi, v[tangent]);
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
                        strips.emplace(j, Strip{a, b, lo, hi});
                }
                // Test connected runs in each cross-section. A strip can belong
                // to several overlapping runs; consuming it greedily would make
                // the result depend on the order of patch IDs.
                std::vector<Real> cuts;
                for (const auto& entry : strips) {
                    cuts.push_back(entry.second.a);
                    cuts.push_back(entry.second.b);
                }
                std::sort(cuts.begin(), cuts.end());
                cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
                for (size_t t = 1; t < cuts.size(); ++t) {
                    std::map<int, Strip> active;
                    for (const auto& [j, s] : strips)
                        if (s.a <= cuts[t - 1] && cuts[t] <= s.b)
                            active.emplace(j, s);
                    while (!active.empty()) {
                        const auto [start, first] = *active.begin();
                        active.erase(start);
                        std::vector<int> work{start};
                        Real lo = first.lo, hi = first.hi, a = first.a, b = first.b;
                        for (size_t i = 0; i < work.size(); ++i) {
                            for (int k : set.edges(work[i])) {
                                const auto it = active.find(k);
                                if (it == active.end())
                                    continue;
                                const auto& s = it->second;
                                a = std::max(a, s.a);
                                b = std::min(b, s.b);
                                lo = std::min(lo, s.lo);
                                hi = std::max(hi, s.hi);
                                work.push_back(k);
                                active.erase(it);
                            }
                        }
                        if (hi - lo >= pitch && hi - lo > b - a)
                            gaps.emplace_back(a, b);
                    }
                }
            }
            std::sort(gaps.begin(), gaps.end());
            gaps.erase(std::unique(gaps.begin(), gaps.end()), gaps.end());
            // Pointwise maximum: repeated or overlapping projections of the
            // same wall must not multiply the amount of refinement.
            std::map<Real, std::vector<std::pair<Real, int>>> events;
            for (auto [a, b] : gaps) {
                const Real rate = 3 / (b - a);
                events[a].emplace_back(rate, 1);
                events[b].emplace_back(rate, -1);
            }
            auto& knots = chart.metric.coordinates[axis];
            events.try_emplace(low);
            events.try_emplace(high);
            std::map<Real, int> active{{1 / pitch, 1}};
            // The coordinate of a knot is its start low / pitch plus the lengths of the stretches below it at their
            // rates.
            const Real start = low / pitch;
            Real last = low;
            Real run = 0;
            for (const auto& [x, changes] : events) {
                run += (x - last) * active.rbegin()->first;
                knots.emplace_back(x, start + run);
                last = x;
                for (auto [rate, change] : changes)
                    if ((active[rate] += change) == 0)
                        active.erase(rate);
            }
        }
    }

    // A chart has a support metric when it is a lit sheet on a plane of the cell's faces with more than one patch.
    static bool has_support_metric(const detail::PatchSet& set, const std::vector<int>& ids) {
        return ids.size() > 1 && set.patch(ids.front()).face >= 0 && !set.dark_patches().empty() &&
               !set.dark_patches()[ids.front()];
    }

    // The metric of every chart whose support is stretched by a dark strip, at the physical spacing `pitch`, by the
    // chart's id: the one `receiver_metric` that the chart's cubature uses, so that nodes made on the chart's
    // observations (the broad correction's) have no node in common across the strip.
    static std::vector<std::pair<int, SurfaceMetric>> receiver_barriers(const detail::PatchSet& set, Real pitch) {
        std::vector<std::pair<int, SurfaceMetric>> result;
        if (!(pitch > 0)) {
            return result;
        }
        std::map<int, std::vector<int>> groups;
        for (int i = 0; i < set.count(); ++i) {
            if (set.patch(i).chart >= 0) {
                groups[set.patch(i).chart].push_back(i);
            }
        }
        for (const auto& [id, ids] : groups) {
            if (!has_support_metric(set, ids)) {
                continue;
            }
            SurfaceChart chart{id, pitch, {}, {}};
            receiver_metric(set, ids, chart, pitch, true);
            // A knot beyond the two ends of an axis is a strip's.
            const auto& axes = chart.metric.coordinates;
            if (std::any_of(axes.begin(), axes.end(), [](const auto& axis) { return axis.size() > 2; })) {
                result.emplace_back(id, std::move(chart.metric));
            }
        }
        return result;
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
            CompensatedSum area_sum, area_square;
            for (int i : ids) {
                const Real m = set.patch(i).area;
                area_sum += m;
                area_square += m * m;
            }
            const Real a = area_sum.value();
            if (!(a > 0))
                continue;
            SurfaceChart chart{id, std::sqrt(area_square.value() / a), {}, {}};
            const auto& first = set.patch(ids.front());
            const bool planar = has_support_metric(set, ids);
            if (directional && planar)
                receiver_metric(set, ids, chart, chart.pitch, true);
            if (!directional && planar) {
                // Preserve the original number of basis functions over the effective
                // area of the squared signal. For uniform light this gives the
                // original spacing. Cap refinement at the matched box variance.
                CompensatedSum power_sum, square_sum;
                for (int i : ids) {
                    const auto& p = set.patch(i);
                    const auto E = p.uniform ? field.at(set.arriving_first(i)) : mean.at(i);
                    const Real w = E.x * E.x + E.y * E.y + E.z * E.z;
                    power_sum += p.area * w;
                    square_sum += p.area * w * w;
                }
                const Real power = power_sum.value(), square = square_sum.value();
                const Real fraction = square > 0 ? std::min(Real(1), power / std::sqrt(a * square)) : 1;
                const Real matched = std::sqrt(a / (6 * ids.size()));
                const Real pitch = std::max(matched, chart.pitch * fraction);
                receiver_metric(set, ids, chart, pitch, true);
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
