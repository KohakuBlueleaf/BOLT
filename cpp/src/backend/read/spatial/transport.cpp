#include "transport.hpp"
#include "fit.hpp"
#include "bolt/core/numerics.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace bolt {
    namespace {
        Real largest(Colour a) {
            return std::max({a.x, a.y, a.z});
        }
    }  // namespace

    void SpatialSample::decide(const SpatialSample& other) {
        pilot = key() == other.key() && !other.branched && 8 * largest(other.direct) <= largest(field) ? Pilot::FIELD
                                                                                                       : Pilot::MIXED;
    }

    namespace {
        // A fixed step in world units, independent of the visible extent and sample density.
        Real spacing(const UnifiedCell& cell) {
            Real step = 0;
            for (const auto& f : cell.geometry.faces) {
                if (f.polygon.empty()) {
                    continue;
                }
                Vec2 lo = f.polygon.front(), hi = lo;
                for (Vec2 p : f.polygon) {
                    lo.x = std::min(lo.x, p.x);
                    lo.y = std::min(lo.y, p.y);
                    hi.x = std::max(hi.x, p.x);
                    hi.y = std::max(hi.y, p.y);
                }
                step = std::max({step, (hi.x - lo.x) * length(f.eu) / std::max(1, f.grid.nu),
                                 (hi.y - lo.y) * length(f.ev) / std::max(1, f.grid.nv)});
            }
            return step;
        }

        // The common factor (image plane step squared) cancels on a single pinhole lattice.
        Accum area(const SpatialSample& s, Vec3 eye, Vec3 forward) {
            Accum squared = 0, f = 0, n = 0;
            for (int i = 0; i < 3; ++i) {
                const Accum x = Accum(s.position[i]) - eye[i];
                squared += x * x;
                f += x * forward[i];
                n += x * s.normal[i];
            }
            n = std::abs(n);
            if (!(n > numerics().spatial_min_cosine * std::sqrt(squared)) || !(f > 0)) {
                return 0;
            }
            return f * f * f / n;
        }

        bool compatible(Colour a, Colour b) {
            return a.x == b.x && a.y == b.y && a.z == b.z;
        }
        bool nonnegative(Colour a) {
            return a.x >= 0 && a.y >= 0 && a.z >= 0 && std::isfinite(largest(a));
        }

        // Keep the discrete-path excess at the query. Never use F minus a direct sample.
        Colour broad(const SpatialSample& s) {
            const Real peak = largest(s.continuation), scale = largest(s.field);
            return s.branched && peak > scale ? (scale / peak) * s.continuation : s.continuation;
        }

        bool compose_group(std::span<SpatialSample*> group, const UnifiedCell& cell, const CarryCamera& camera,
                           bool hybrid, ReadStats& stats) {
            const Real step = spacing(cell);
            if (!(step > 0)) {
                return false;
            }
            const Vec3 forward = normalize(camera.forward);
            std::vector<FitSample> fit(group.size());
            Accum pilots = 0, dissent = 0;
            for (std::size_t i = 0; i < group.size(); ++i) {
                const auto& s = *group[i];
                if (!compatible(s.reflectance, group.front()->reflectance) || !nonnegative(s.field) ||
                    (hybrid && (!nonnegative(s.continuation) || !nonnegative(s.direct)))) {
                    return false;
                }
                const Accum m = area(s, camera.position, forward);
                if (!(m > 0) || !std::isfinite(m)) {
                    return false;
                }
                fit[i].mass = m;
                if (s.pilot != SpatialSample::Pilot::NONE) {
                    pilots += m;
                }
                if (s.pilot == SpatialSample::Pilot::MIXED) {
                    dissent += m;
                }
            }
            const bool field = !hybrid || (pilots > 0 && 8 * dissent <= pilots);
            const Real h = field ? step : step * Real(3) / 5;
            for (std::size_t i = 0; i < group.size(); ++i) {
                const auto& s = *group[i];
                const Vec3 offset = s.position - cell.placement.origin;
                fit[i].position = {offset.x / h, offset.y / h, offset.z / h};
                fit[i].value = field ? s.field : broad(s);
            }
            FitWork work;
            const bool done = fit_spatial(fit, work);
            stats.spatial_nodes += work.nodes;
            stats.spatial_links += work.links;
            stats.spatial_rotations += work.rotations;
            stats.spatial_operations += work.operations;
            if (!done) {
                return false;
            }
            (field ? stats.spatial_field : stats.spatial_mixed) += static_cast<OpCount>(group.size());
            for (std::size_t i = 0; i < group.size(); ++i) {
                auto& s = *group[i];
                s.result = fit[i].value;
                if (field) {
                    s.tally.carried = {};
                } else {
                    s.result = s.result + (s.direct + (s.continuation - broad(s)));
                }
            }
            return true;
        }
    }  // namespace

    void compose_spatial(const Carrier& carrier, const CarryCamera& camera, bool hybrid,
                         std::span<SpatialSample> samples, ReadStats& stats) {
        stats.spatial_queries += static_cast<OpCount>(samples.size());
        std::vector<SpatialSample*> ordered;
        for (auto& s : samples) {
            if (s.cell >= 0) {
                ordered.push_back(&s);
            }
        }
        // Stable order also fixes the order of reductions, independent of the worker schedule.
        std::stable_sort(ordered.begin(), ordered.end(), [](auto* a, auto* b) { return a->key() < b->key(); });
        std::span<SpatialSample*> remaining(ordered);
        while (!remaining.empty()) {
            const auto* first = remaining.front();
            std::size_t n = 1;
            while (n < remaining.size() && remaining[n]->key() == first->key()) {
                ++n;
            }
            if (!compose_group(remaining.first(n), carrier.cell(first->cell), camera, hybrid, stats)) {
                stats.spatial_rejected += static_cast<OpCount>(n);
                if (hybrid) {
                    for (auto* sample : remaining.first(n)) {
                        sample->retry = true;
                    }
                }
            }
            remaining = remaining.subspan(n);
        }
    }
}  // namespace bolt
