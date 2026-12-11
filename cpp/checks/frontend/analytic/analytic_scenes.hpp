// The arrangements of the analytic kind's check and program (not part of the kind): a
// shape standing alone in a region under the empty space's sources, and the handmade
// rooms with one of their cells replaced by the analytic kind.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "bolt/frontend/analytic/analytic_cell.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/scene/regions.hpp"
#include "frontend/empty/empty_scenes.hpp"

namespace analytic_check {

    using namespace bolt;

    inline Region box_region(Vec3 lo, Vec3 hi) {
        Region r;
        r.centre = 0.5 * (lo + hi);
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = 0.5 * (hi - lo);
        return r;
    }

    inline HandmadeCell wrap(const UnifiedCell& c) {
        HandmadeCell h;
        h.cell = c;
        return h;
    }

    inline Material lambert(Colour rho) {
        Material m;
        m.rho = rho;
        return m;
    }
    inline Material mirror(Colour k) {
        Material m;
        m.rho = k;
        m.mirror = true;
        return m;
    }
    inline Material rough(Colour base, Real metallic, Real roughness) {
        Material m;
        m.rho = base;
        m.gltf = true;
        m.metallic = metallic;
        m.roughness = roughness;
        return m;
    }

    // One analytic cell and the empty space `space`, the camera in front looking at the
    // middle of the region.
    inline Arrangement alone(const UnifiedCell& cell, const EmptySpace& space,
                             Vec3 eye, Vec3 target, int width, int height) {
        Arrangement a;
        a.name = "alone";
        a.cells.push_back(wrap(cell));
        HandmadeCell empty;
        empty.cell = space.unified();
        a.cells.push_back(std::move(empty));
        a.camera.position = eye;
        a.camera.forward = target - eye;
        a.camera.up = {0.0, 1.0, 0.0};
        a.camera.fov_x_degrees = 45.0;
        a.camera.width = width;
        a.camera.height = height;
        return a;
    }

    // The faces of a box: 2 a + 1 looks along +e_a.
    inline constexpr int PLUS_Y = 3, PLUS_Z = 5;

    // The handmade rooms (arrangements.hpp) and their analytic twins: the same boxes,
    // bins
    // and surfaces with a cell given by the analytic kind in its place.
    //   room         the floor (Lambert, in the top face of its box)
    //   mirror_wall  the mirror in the back wall
    //   room_glass   the glass ball (index 1.5) in its box on the floor
    // all mirror_wall with the glass ball on its floor; the twin has all three
    // The numbers are the arrangements' own (the walls 0.2 thick, the room 4 x 3 x 5).
    inline Arrangement original_room(const std::string& name, int width, int height,
                                     const ArrangementCounts& counts) {
        if (name != "all") {
            return make_arrangement(name, width, height, counts);
        }
        Arrangement a = make_arrangement("mirror_wall", width, height, counts);
        HandmadeCell ball = glass_ball({0.5, 0.5, 0.5}, counts.n, counts.K, 0.45, 1.5);
        ball.cell.placement.origin = {1.2, 0.5, 2.2};
        a.cells.push_back(std::move(ball));
        return a;
    }

    inline Arrangement twin_room(const std::string& name, int width, int height,
                                 const ArrangementCounts& counts) {
        Arrangement a = make_arrangement(name == "all" ? "mirror_wall" : name, width,
                                         height, counts);
        const bool floor = name == "room" || name == "all";
        const bool wall = name == "mirror_wall" || name == "all";
        const bool ball = name == "room_glass" || name == "all";
        if (floor) {
            PlaneSurface s;
            s.in_face = PLUS_Y;
            s.material = lambert({0.60, 0.55, 0.50});
            a.cells[0] = wrap(AnalyticCell::plane(box_region({-0.2, -0.2, -0.2},
                                                             {4.2, 0.0, 5.2}),
                                                  counts.n, counts.K, s)
                                  .unified());
        }
        if (wall) {
            PlaneSurface s;
            s.in_face = PLUS_Z;
            s.material = mirror({0.82, 0.84, 0.86});
            a.cells.back() = wrap(AnalyticCell::plane(box_region({1.0, 0.6, -0.2},
                                                                 {3.0, 2.25, 0.0}),
                                                      counts.n, counts.K, s)
                                      .unified());
        }
        if (ball) {
            SphereSurface s;
            s.centre = {1.2, 0.5, 2.2};
            s.radius = 0.45;
            s.law = Glass{1.5};
            const UnifiedCell c = AnalyticCell::sphere(box_region({0.7, 0.0, 1.7},
                                                                  {1.7, 1.0, 2.7}),
                                                       counts.n, counts.K, s)
                                      .unified();
            if (name == "all") {
                a.cells.push_back(wrap(c));
            } else {
                a.cells.back() = wrap(c);
            }
        }
        return a;
    }

}  // namespace analytic_check
