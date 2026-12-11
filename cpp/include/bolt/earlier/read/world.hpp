// The global walk (docs/implementation.md 5 and 7, picture 2): a ray is carried from
// cell to cell. In the empty space it goes to the first region face it enters (t > 0
// strictly) or to the sink; at an exit it continues, unchanged, into the region whose
// coplanar face holds the exit point, else into the empty space. It sees regions, faces
// and the cells' answers only: it tests no triangle and reads no material.
#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <utility>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/earlier/read/estimator.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    class World {
    public:
        World(const Scene& scene, std::vector<std::unique_ptr<Cell>> cells);

        // The tracer of the estimator. The optical depth a line may travel before a
        // medium scatters it (docs/implementation.md 13) is not used: the cell side of
        // a medium is not built yet, and a scene with one is refused by make_cells.
        PathEvent trace_camera(Vec3 o, Vec3 d, Real depth = TRANSMITTANCE) const;
        PathEvent trace_from(const PathEvent& from, Vec3 d,
                             Real depth = TRANSMITTANCE) const;
        Vec3 sample(const PathEvent& at, Vec2 u) const;
        // pi times the density of `sample` toward a direction: the cosine.
        Real response(const PathEvent& at, Vec3 toward) const;
        // A point of an emitter chosen by area (u), as its cell gives it seen from x
        // (uniform in its solid angle there, uv): next-event estimation's point.
        LightPoint light(Real u, Vec2 uv, Vec3 x) const;
        // The walk's cut: walk_cut of the cells' largest albedo.
        int cut() const { return cut_; }
        Real total_light_area() const { return cdf_.empty() ? 0.0 : cdf_.back(); }
        // True if the shadow ray's first event is on the light's emitter's plane,
        // front.
        bool is(const PathEvent& e, const LightPoint& l) const;
        // The environment's radiance, brought back by a line that goes to the sink.
        Colour environment() const { return scene_.environment; }

        // Exit points held by more than one coplanar face across (ties, taken by the
        // first), and walks that crossed faces more than a million times.
        long ties() const { return ties_.load(); }
        long runaways() const { return runaways_.load(); }

    private:
        // The line from the cell's answer e on, through the faces and the empty space,
        // to its first smoothing vertex, absorption or the sink; the passages composed.
        PathEvent carry(int cell, CellEvent e) const;
        PathEvent from_empty(Vec3 q, Vec3 d) const;

        const Scene& scene_;
        std::vector<std::unique_ptr<Cell>> cells_;
        FacesAcross across_;
        // The regions' tree: the first region entered, the regions at a point.
        RegionIndex index_;
        // The emitters, ordered by (key, cell, index): (cell, index) and cumulative
        // areas.
        std::vector<std::pair<int, int>> lights_;
        std::vector<Real> cdf_;
        int cut_ = 1, sharp_cut_ = 1;
        mutable std::atomic<long> ties_{0}, runaways_{0};
    };

}  // namespace bolt
