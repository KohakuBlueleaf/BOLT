// The arrangements of the emitter kind's checks and program (not part of the kind): a
// floor of one hand-written diffuse slab with an emitter box above it, and a room of
// three slabs about it.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "bolt/frontend/emitter/emitter_cell.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/scene/regions.hpp"

namespace emitter_check {

    using namespace bolt;

    inline Region box_region(Vec3 lo, Vec3 hi) {
        Region r;
        r.centre = 0.5 * (lo + hi);
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = 0.5 * (hi - lo);
        return r;
    }

    // The faces of a box: 2 a + 1 looks along +e_a, 2 a along -e_a.
    inline constexpr int MINUS_Y = 2, PLUS_Y = 3, PLUS_X = 1, PLUS_Z = 5;
    inline const Colour FLOOR_RHO{0.60, 0.55, 0.50}, WALL_RHO{0.65, 0.50, 0.40};
    inline const Colour RADIANCE{6.0, 5.0, 4.0}, EMISSION{2.0, 1.8, 1.5};
    // The emitter box above the floor: x, z in [-0.6, 0.6], y in [1.4, 1.8].
    inline const Vec3 LO{-0.6, 1.4, -0.6}, HI{0.6, 1.8, 0.6};

    inline HandmadeCell slab(Vec3 lo, Vec3 hi, int face, Colour rho,
                             const ArrangementCounts& counts) {
        HandmadeCell h = diffuse_slab(0.5 * (hi - lo), counts.n, counts.K, face, rho,
                                      SlabParts::BOTH, counts.passage);
        h.cell.placement.origin = 0.5 * (lo + hi);
        return h;
    }

    inline HandmadeCell wrap(const UnifiedCell& c) {
        HandmadeCell h;
        h.cell = c;
        return h;
    }

    // The emitting part of the bottom face (face -y; its coordinates s along z, t along
    // x from the box's lowest corner): the half s in [0, 0.5], all of t.
    inline Polygon half_part() {
        return {{0.0, 0.0}, {0.5, 0.0}, {0.5, 1.0}, {0.0, 1.0}};
    }

    // layout: floor | room. kind: "face" (the whole bottom face), "half" (its half) or
    // "volume". The room has two walls and a back wall about the floor.
    inline Arrangement make_scene(const std::string& layout, const std::string& kind,
                                  int width, int height,
                                  const ArrangementCounts& counts, int form_side) {
        Arrangement a;
        a.name = layout + "_" + kind;
        const bool room = layout == "room";
        if (room) {
            a.cells.push_back(slab({-3.2, -0.2, -3.2}, {3.0, 0.0, 3.0}, PLUS_Y,
                                   FLOOR_RHO, counts));
            a.cells.push_back(slab({-3.0, 0.0, -3.2}, {3.0, 2.5, -3.0}, PLUS_Z,
                                   WALL_RHO, counts));
            a.cells.push_back(slab({-3.2, 0.0, -3.2}, {-3.0, 2.5, 3.0}, PLUS_X,
                                   WALL_RHO, counts));
        } else {
            a.cells.push_back(slab({-3.0, -0.2, -3.0}, {3.0, 0.0, 3.0}, PLUS_Y,
                                   FLOOR_RHO, counts));
        }
        const Region region = box_region(LO, HI);
        if (kind == "volume") {
            a.cells.push_back(wrap(
                EmitterCell::volume(region, counts.n, counts.K, EMISSION,
                                    form_side)
                    .unified()));
        } else {
            a.cells.push_back(wrap(EmitterCell::face(region, counts.n, counts.K,
                                                     MINUS_Y,
                                                     kind == "half" ? half_part()
                                                                    : Polygon{},
                                                     RADIANCE)
                                       .unified()));
        }
        a.camera.position = room ? Vec3{1.5, 1.0, 4.0} : Vec3{0.0, 0.9, 3.8};
        a.camera.forward = room ? Vec3{-1.5, 0.6, -5.0} : Vec3{0.0, 0.1, -3.8};
        a.camera.up = {0.0, 1.0, 0.0};
        a.camera.fov_x_degrees = 65.0;
        a.camera.width = width;
        a.camera.height = height;
        return a;
    }

}  // namespace emitter_check
