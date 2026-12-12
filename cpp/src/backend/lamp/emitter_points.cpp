#include "bolt/backend/lamp/emitter_points.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/lamp/lamp_pencil.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    namespace {

        // The distance from the pilot's origin to the nearest blocker: the nearer side of the nearest
        // depth discontinuity among the lattice points above the horizon of the axis; infinity when
        // the map has none.
        Real nearest_blocker(const PencilMap& map, Vec3 axis, Real plane_steps) {
            Real best = std::numeric_limits<Real>::infinity();
            for (std::size_t vw = 0; vw < map.pencil.views.size(); ++vw) {
                const PencilView& v = map.pencil.views[vw];
                const Real step = v.step_a();
                const auto above = [&](int i, int j) { return dot(v.direction(i, j), axis) > 0.0; };
                const auto point = [&](int i, int j, const PencilHit& h) {
                    return v.start(i, j) + h.distance * v.direction(i, j);
                };
                for (int j = 0; j < v.height; ++j) {
                    for (int i = 0; i < v.width; ++i) {
                        if (!above(i, j)) {
                            continue;
                        }
                        const PencilHit& a = map.at(vw, i, j);
                        for (int side = 0; side < 2; ++side) {
                            const int ni = i + (side == 0 ? 1 : 0), nj = j + (side == 1 ? 1 : 0);
                            if (ni >= v.width || nj >= v.height || !above(ni, nj)) {
                                continue;
                            }
                            const PencilHit& b = map.at(vw, ni, nj);
                            const bool ha = std::isfinite(a.distance), hb = std::isfinite(b.distance);
                            if (!ha && !hb) {
                                continue;
                            }
                            Real nearer;
                            if (ha != hb) {
                                nearer = ha ? a.distance : b.distance;
                            } else {
                                const Vec3 pa = point(i, j, a), pb = point(ni, nj, b);
                                const Real d = std::max(a.distance, b.distance);
                                const Real tol = plane_steps * step * d;
                                // Off the plane of either surface (a normal not known: by the
                                // jump in distance against the step).
                                bool jump;
                                const bool na = length(a.normal) > 0.0, nb = length(b.normal) > 0.0;
                                if (na && nb) {
                                    jump = std::abs(dot(a.normal, pb - pa)) > tol &&
                                           std::abs(dot(b.normal, pa - pb)) > tol;
                                } else {
                                    jump = std::abs(a.distance - b.distance) > tol;
                                }
                                if (!jump) {
                                    continue;
                                }
                                nearer = std::min(a.distance, b.distance);
                            }
                            best = std::min(best, nearer);
                        }
                    }
                }
            }
            return best;
        }

    }  // namespace

    EmitterPointReport refine_emitter_points(std::vector<UnifiedCell>& cells,
                                             const EmitterPointCounts& counts) {
        EmitterPointReport report;
        bool any = false;
        for (const UnifiedCell& c : cells) {
            any = any || !c.source.emitter_groups.empty();
        }
        if (!any) {
            return report;
        }
        std::vector<std::vector<SourcePencil>> replaced(cells.size());
        std::vector<std::vector<std::pair<std::size_t, std::size_t>>> ranges(cells.size());
        {
            std::vector<const UnifiedCell*> pointers;
            for (const UnifiedCell& c : cells) {
                pointers.push_back(&c);
            }
            const Carrier carrier(pointers);
            for (std::size_t c = 0; c < cells.size(); ++c) {
                const UnifiedCell& cell = cells[c];
                if (cell.source.emitter_groups.empty()) {
                    continue;
                }
                std::vector<SourcePencil> out;
                std::size_t next = 0;
                for (const EmitterGroup& g : cell.source.emitter_groups) {
                    // The pencils before the group (another source's) stay.
                    for (; next < g.first; ++next) {
                        out.push_back(cell.source.pencils[next]);
                    }
                    next = g.first + g.count;
                    const int least = static_cast<int>(
                        std::lround(std::sqrt(static_cast<Real>(g.count))));
                    // By default a piece is ONE bin of the lamp: one pencil at the piece's centroid (the
                    // read's map for the direct term of an area lamp; the lamp's light itself is the
                    // field form). Only the comparison setting refines the count by the pilot.
                    int p = counts.pilot ? least : 1;
                    if (counts.pilot && counts.join > 0.0) {
                        SourcePencil pilot;
                        pilot.shape = SourcePencil::Shape::HEMISPHERE;
                        pilot.origin = cell.placement.to_world(g.centre);
                        pilot.axis = cell.placement.to_world_direction(g.axis);
                        pilot.law = [](Real cosine) { return cosine; };
                        pilot.strength = Colour{1.0, 1.0, 1.0};
                        const PencilDescription d = describe_pencil(pilot, counts.pilot_size);
                        PencilCounts pc;
                        const PencilMap map = make_map(carrier, make_pencil(d), PencilMode::RASTER, &pc);
                        report.pilot_points += pc.lattice_points;
                        const Real blocker = nearest_blocker(map, pilot.axis, counts.plane_steps);
                        if (std::isfinite(blocker) && blocker > 0.0) {
                            p = std::min(counts.max_points,
                                         std::max(least, static_cast<int>(std::ceil(
                                                             g.longest / (counts.join * blocker)))));
                        }
                    }
                    ++report.pieces;
                    report.points_before += static_cast<long>(g.count);
                    std::vector<SourcePencil> points = p == least ? std::vector<SourcePencil>(
                                                                        cell.source.pencils.begin() +
                                                                            static_cast<std::ptrdiff_t>(g.first),
                                                                        cell.source.pencils.begin() +
                                                                            static_cast<std::ptrdiff_t>(g.first + g.count))
                                                                  : g.points(p);
                    if (p != least) {
                        ++report.refined;
                    }
                    report.points_after += static_cast<long>(points.size());
                    bool found = false;
                    for (auto& e : report.by_count) {
                        if (e.first == p) {
                            ++e.second;
                            found = true;
                        }
                    }
                    if (!found) {
                        report.by_count.push_back({p, 1});
                    }
                    ranges[c].push_back({out.size(), points.size()});
                    for (SourcePencil& sp : points) {
                        out.push_back(std::move(sp));
                    }
                }
                for (; next < cell.source.pencils.size(); ++next) {
                    out.push_back(cell.source.pencils[next]);
                }
                replaced[c] = std::move(out);
            }
        }
        for (std::size_t c = 0; c < cells.size(); ++c) {
            if (cells[c].source.emitter_groups.empty()) {
                continue;
            }
            // The groups' ranges follow the new lists.
            for (std::size_t k = 0; k < cells[c].source.emitter_groups.size(); ++k) {
                cells[c].source.emitter_groups[k].first = ranges[c][k].first;
                cells[c].source.emitter_groups[k].count = ranges[c][k].second;
            }
            cells[c].source.pencils = std::move(replaced[c]);
        }
        return report;
    }

}  // namespace bolt
