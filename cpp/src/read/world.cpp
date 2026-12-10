#include "bolt/read/world.hpp"

#include <algorithm>
#include <limits>
#include <tuple>

#include "bolt/geometry/region.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {
        constexpr int MAX_CROSSINGS = 1000000;
    }  // namespace

    World::World(const Scene& scene, std::vector<std::unique_ptr<Cell>> cells)
        : scene_(scene), cells_(std::move(cells)) {
        across_ = faces_across(scene.regions);
        std::vector<std::tuple<int, int, int, double>> lights;
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (int i = 0; i < cells_[c]->emitter_count(); ++i) {
                lights.emplace_back(cells_[c]->emitter_key(i), static_cast<int>(c), i,
                                    cells_[c]->emitter_area(i));
            }
        }
        double rho = 0.0;
        for (const auto& cell : cells_) {
            rho = std::max(rho, cell->largest_albedo());
        }
        cut_ = walk_cut(rho);
        std::sort(lights.begin(), lights.end());
        for (const auto& [key, c, i, area] : lights) {
            lights_.push_back({c, i});
            cdf_.push_back(cdf_.empty() ? area : cdf_.back() + area);
        }
    }

    PathEvent World::from_empty(Vec3 q, Vec3 d, int* crossings) const {
        double best = std::numeric_limits<double>::infinity();
        int hit = -1;
        RegionExit entry, e;
        for (std::size_t r = 0; r < scene_.regions.size(); ++r) {
            if (region_entry(scene_.regions[r], q, d, e) && e.t < best) {
                best = e.t;
                hit = static_cast<int>(r);
                entry = e;
            }
        }
        if (hit < 0) {
            return {};
        }
        ++*crossings;
        const Region& r = scene_.regions[static_cast<std::size_t>(hit)];
        return carry(hit,
                     cells_[static_cast<std::size_t>(hit)]->enter(
                         entry.face, entry.st, region_world(r, entry.point), d),
                     d);
    }

    PathEvent World::carry(int cell, CellEvent e, Vec3 d) const {
        int crossings = 0;
        while (true) {
            if (e.kind == CellEvent::SURFACE) {
                return {PathEvent::SURFACE, cell, e.surface};
            }
            if (e.kind == CellEvent::ABSORBED) {
                PathEvent out;
                out.kind = PathEvent::ABSORBED;
                return out;
            }
            if (++crossings > MAX_CROSSINGS) {
                ++runaways_;
                PathEvent out;
                out.kind = PathEvent::ABSORBED;
                return out;
            }
            const Vec3 q = e.exit.point;
            int next_face = -1, held = 0;
            Vec2 next_st;
            const int next = region_across(scene_.regions, across_, cell, e.exit.face,
                                           q, &next_face, &next_st, &held);
            if (held > 1) {
                ++ties_;
            }
            if (next < 0) {
                return from_empty(q, d, &crossings);
            }
            cell = next;
            e = cells_[static_cast<std::size_t>(next)]->enter(next_face, next_st, q, d);
        }
    }

    PathEvent World::trace_camera(Vec3 o, Vec3 d) const {
        for (std::size_t r = 0; r < scene_.regions.size(); ++r) {
            const Region& reg = scene_.regions[r];
            if (region_contains_strictly(reg, o, 1e-12 * region_scale(reg))) {
                return carry(static_cast<int>(r), cells_[r]->start(o, d), d);
            }
        }
        int crossings = 0;
        return from_empty(o, d, &crossings);
    }

    PathEvent World::trace_from(const PathEvent& from, Vec3 d) const {
        const std::size_t c = static_cast<std::size_t>(from.cell);
        return carry(from.cell, cells_[c]->leave(from.surface, d), d);
    }

    Vec3 World::sample(const PathEvent& at, Vec2 u) const {
        return cells_[static_cast<std::size_t>(at.cell)]->sample(at.surface, u);
    }

    LightPoint World::light(double u, Vec2 uv, Vec3 x) const {
        const int k = choose_by_area(cdf_, u);
        const auto [c, i] = lights_[static_cast<std::size_t>(k)];
        const EmitterPoint p =
            cells_[static_cast<std::size_t>(c)]->emitter_seen(i, x, uv);
        LightPoint lp{c, p.piece, p.point, p.normal, p.emitted, 0.0, p.direction};
        if (p.solid_angle > 0.0) {
            const double chosen =
                (cdf_[static_cast<std::size_t>(k)] -
                 (k > 0 ? cdf_[static_cast<std::size_t>(k - 1)] : 0.0)) /
                cdf_.back();
            lp.weight = p.solid_angle / chosen;
        }
        return lp;
    }

    bool World::is(const PathEvent& e, const LightPoint& l) const {
        return e.kind == PathEvent::SURFACE && e.cell == l.cell &&
               cells_[static_cast<std::size_t>(l.cell)]->reaches_plane_of(e.surface,
                                                                          l.piece);
    }

}  // namespace bolt
