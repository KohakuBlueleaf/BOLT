#include "bolt/earlier/read/world.hpp"

#include <algorithm>
#include <limits>
#include <tuple>

#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {
        constexpr int MAX_CROSSINGS = 1000000;
    }  // namespace

    World::World(const Scene& scene, std::vector<std::unique_ptr<Cell>> cells)
        : scene_(scene), cells_(std::move(cells)), index_(scene.regions) {
        across_ = faces_across(scene.regions);
        std::vector<std::tuple<int, int, int, Real>> lights;
        for (std::size_t c = 0; c < cells_.size(); ++c) {
            for (int i = 0; i < cells_[c]->emitter_count(); ++i) {
                lights.emplace_back(cells_[c]->emitter_key(i), static_cast<int>(c), i,
                                    cells_[c]->emitter_area(i));
            }
        }
        Real rho = 0.0;
        for (const auto& cell : cells_) {
            rho = std::max(rho, cell->largest_albedo());
        }
        cut_ = walk_cut(rho);
        sharp_cut_ = sharp_chain_cut(rho);
        std::sort(lights.begin(), lights.end());
        for (const auto& [key, c, i, area] : lights) {
            lights_.push_back({c, i});
            cdf_.push_back(cdf_.empty() ? area : cdf_.back() + area);
        }
    }

    PathEvent World::from_empty(Vec3 q, Vec3 d) const {
        RegionExit entry;
        const int hit = index_.first_entry(q, d, &entry);
        if (hit < 0) {
            return {};
        }
        const Region& r = scene_.regions[static_cast<std::size_t>(hit)];
        return carry(hit, cells_[static_cast<std::size_t>(hit)]->enter(
                              entry.face, entry.st, region_world(r, entry.point), d));
    }

    PathEvent World::carry(int cell, CellEvent e) const {
        int crossings = 0;
        Passage acc;
        PathEvent out;
        while (true) {
            acc.then(e.passage);
            out.passage = acc;
            if (acc.sharp > sharp_cut_) {
                // The (N + 1)-th sharp event of the line's passage: cut (absorbed).
                out.kind = PathEvent::ABSORBED;
                return out;
            }
            if (e.kind == CellEvent::SURFACE) {
                out.kind = PathEvent::SURFACE;
                out.cell = cell;
                out.surface = e.surface;
                return out;
            }
            if (e.kind == CellEvent::ABSORBED) {
                out.kind = PathEvent::ABSORBED;
                return out;
            }
            if (++crossings > MAX_CROSSINGS) {
                ++runaways_;
                out.kind = PathEvent::ABSORBED;
                return out;
            }
            const Vec3 q = e.exit.point, d = e.exit.direction;
            int next_face = -1, held = 0;
            Vec2 next_st;
            const int next = region_across(scene_.regions, across_, index_, cell,
                                           e.exit.face, q, &next_face, &next_st, &held);
            if (held > 1) {
                ++ties_;
            }
            if (next >= 0) {
                cell = next;
                e = cells_[static_cast<std::size_t>(next)]->enter(next_face, next_st, q,
                                                                  d);
                continue;
            }
            // Into the empty space: to the first region entered, or the sink.
            RegionExit entry;
            const int hit = index_.first_entry(q, d, &entry);
            if (hit < 0) {
                out.kind = PathEvent::SINK;
                return out;
            }
            cell = hit;
            const Region& r = scene_.regions[static_cast<std::size_t>(hit)];
            e = cells_[static_cast<std::size_t>(hit)]->enter(
                entry.face, entry.st, region_world(r, entry.point), d);
        }
    }

    PathEvent World::trace_camera(Vec3 o, Vec3 d, Real) const {
        thread_local std::vector<int> near;
        index_.near(o, &near);
        for (int ri : near) {
            const std::size_t r = static_cast<std::size_t>(ri);
            const Region& reg = scene_.regions[r];
            if (region_contains_strictly(
                    reg, o, numerics().camera_inside * region_scale(reg))) {
                return carry(ri, cells_[r]->start(o, d));
            }
        }
        return from_empty(o, d);
    }

    PathEvent World::trace_from(const PathEvent& from, Vec3 d, Real) const {
        const std::size_t c = static_cast<std::size_t>(from.cell);
        return carry(from.cell, cells_[c]->leave(from.surface, d));
    }

    Real World::response(const PathEvent& at, Vec3 toward) const {
        return dot(at.surface.normal, toward);
    }

    Vec3 World::sample(const PathEvent& at, Vec2 u) const {
        return cells_[static_cast<std::size_t>(at.cell)]->sample(at.surface, u);
    }

    LightPoint World::light(Real u, Vec2 uv, Vec3 x) const {
        const int k = choose_by_area(cdf_, u);
        const auto [c, i] = lights_[static_cast<std::size_t>(k)];
        const EmitterPoint p =
            cells_[static_cast<std::size_t>(c)]->emitter_seen(i, x, uv);
        LightPoint lp{c, p.piece, p.point, p.normal, p.emitted, 0.0, p.direction};
        if (p.solid_angle > 0.0) {
            const Real chosen =
                (cdf_[static_cast<std::size_t>(k)] -
                 (k > 0 ? cdf_[static_cast<std::size_t>(k - 1)] : 0.0)) /
                cdf_.back();
            lp.weight = p.solid_angle / chosen;
        }
        return lp;
    }

    bool World::is(const PathEvent& e, const LightPoint& l) const {
        // A shadow ray sees its emitter only straight: no sharp surface passed.
        return e.kind == PathEvent::SURFACE && e.passage.sharp == 0 &&
               e.cell == l.cell &&
               cells_[static_cast<std::size_t>(l.cell)]->reaches_plane_of(e.surface,
                                                                          l.piece);
    }

}  // namespace bolt
