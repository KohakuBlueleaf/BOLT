// The arrangements of the empty space's checks and its program (not part of the kind):
// a
// floor, a screen and two walls of hand-written diffuse slabs, the empty space with
// the sources a check asks for, bound through bind(). The slabs are the hand-written
// cells; the empty space is the kind under test.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "bolt/core/squares.hpp"
#include "bolt/frontend/empty/empty_space.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/cells.hpp"

namespace empty_check {

    using namespace bolt;

    // The faces of a box: 2 a + 1 looks along +e_a, 2 a along -e_a.
    inline constexpr int PLUS_X = 1, PLUS_Y = 3, PLUS_Z = 5;

    // The scene's bounding sphere, the floor's albedo and the sizes of the layouts.
    inline const Vec3 CENTRE{0.0, 0.5, 0.0};
    inline constexpr Real RADIUS = 6.0;
    inline const Colour FLOOR_RHO{0.60, 0.55, 0.50}, WALL_RHO{0.65, 0.50, 0.40};

    // The screen: the rectangle x in [-0.8, 0.8], y in [0, 1] of the plane z = 0.45
    // (the
    // surface of a diffuse slab standing on the floor; the slab blocks exactly the
    // lines
    // that cross that rectangle).
    struct Screen {
        Real x0 = -0.8, x1 = 0.8, y0 = 0.0, y1 = 1.0, z = 0.45;
    };

    // Whether the segment from p along d (to infinity when length is infinite) crosses
    // the screen's rectangle.
    inline bool screen_blocks(const Screen& s, Vec3 p, Vec3 d, Real length) {
        if (d.z == 0.0) {
            return false;
        }
        const Real t = (s.z - p.z) / d.z;
        if (!(t > 0.0 && t < length)) {
            return false;
        }
        const Vec3 q = p + t * d;
        return q.x >= s.x0 && q.x <= s.x1 && q.y >= s.y0 && q.y <= s.y1;
    }

    // The sources of the checks, by name.
    //   point, spot, directional, disc, constant, map: one source each (the map holds one
    //   bright pixel and nothing else);
    //   sky: a map of one bright pixel over a dim sky gradient;
    //   all: a point, a spot, a directional light, a constant environment and the sky;
    //   mix: the same with the one-pixel map in place of the sky.
    inline constexpr int MAP_WIDTH = 32, MAP_HEIGHT = 16, SPOT_ROW = 3, SPOT_COLUMN = 5;
    inline const Colour SPOT_RADIANCE{30.0, 28.0, 26.0};
    inline const PointSource POINT{{0.5, 1.5, 0.3}, {4.0, 3.0, 2.0}};
    inline SpotSource make_spot() {
        SpotSource s;
        s.position = {0.5, 2.0, 0.3};
        s.axis = normalize(Vec3{-0.2, -1.0, -0.1});
        s.inner_angle = 0.25;
        s.outer_angle = 0.6;
        s.intensity = {8.0, 7.0, 6.0};
        return s;
    }
    inline DirectionalSource make_directional() {
        return {normalize(Vec3{-0.5, -1.0, -0.3}), {2.0, 1.8, 1.6}};
    }
    // The same light as a disc of half angle 0.15 rad.
    inline constexpr Real DISC_HALF_ANGLE = 0.15;
    inline DirectionalSource make_disc() {
        DirectionalSource d = make_directional();
        d.half_angle = DISC_HALF_ANGLE;
        return d;
    }
    inline const ConstantEnvironment CONSTANT{{0.9, 0.8, 0.7}};
    inline EnvironmentMap make_map(bool sky) {
        std::vector<Real> rgb(static_cast<std::size_t>(3) * MAP_WIDTH * MAP_HEIGHT,
                0.0);
        for (int j = 0; j < MAP_HEIGHT; ++j) {
            for (int i = 0; i < MAP_WIDTH; ++i) {
                const std::size_t p = static_cast<std::size_t>(3) * (j * MAP_WIDTH + i);
                if (sky) {
                    const Real t = (j + 0.5) / MAP_HEIGHT;
                    rgb[p] = 0.10 + 0.10 * t;
                    rgb[p + 1] = 0.14 + 0.12 * t;
                    rgb[p + 2] = 0.25 - 0.10 * t;
                }
                if (j == SPOT_ROW && i == SPOT_COLUMN) {
                    rgb[p] = SPOT_RADIANCE.x;
                    rgb[p + 1] = SPOT_RADIANCE.y;
                    rgb[p + 2] = SPOT_RADIANCE.z;
                }
            }
        }
        return EnvironmentMap(MAP_WIDTH, MAP_HEIGHT, rgb);
    }

    inline EmptySpace make_sources(const std::string& which) {
        EmptySpace space(CENTRE, RADIUS);
        const bool all = which == "all" || which == "mix";
        if (which == "point" || all) {
            space.add(POINT);
        }
        if (which == "spot" || all) {
            space.add(make_spot());
        }
        if (which == "directional" || all) {
            space.add(make_directional());
        }
        if (which == "disc") {
            space.add(make_disc());
        }
        if (which == "constant" || all) {
            space.add(CONSTANT);
        }
        if (which == "map" || which == "mix") {
            space.add(make_map(false));
        }
        if (which == "sky" || which == "all") {
            space.add(make_map(true));
        }
        return space;
    }

    // One slab of the box [lo, hi] whose face `face` carries a Lambert surface.
    inline HandmadeCell slab(Vec3 lo, Vec3 hi, int face, Colour rho,
                             const ArrangementCounts& counts) {
        HandmadeCell h = diffuse_slab(0.5 * (hi - lo), counts.n, counts.K, face, rho,
                                      SlabParts::BOTH, counts.passage);
        h.cell.placement.origin = 0.5 * (lo + hi);
        return h;
    }

    // The layouts:
    //   floor   the floor alone, [-3, 3]^2 at y = 0 (the closed forms);
    // screen the floor and the screen standing on it (of the given albedo; 0 is black);
    //   corner  the floor, two walls meeting at its far left corner, and the screen.
    // The empty space comes last. The camera looks down on the floor from the front.
    inline Arrangement make_layout(const std::string& layout, const EmptySpace& space,
                                   int width, int height,
                                   const ArrangementCounts& counts,
                                           Real screen_albedo) {
        Arrangement a;
        a.name = layout;
        const bool corner = layout == "corner";
        if (corner) {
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
        if (layout == "screen" || corner) {
            a.cells.push_back(slab({-0.8, 0.0, 0.35}, {0.8, 1.0, 0.45}, PLUS_Z,
                    Colour{screen_albedo, screen_albedo, screen_albedo}, counts));
        }
        HandmadeCell empty;
        empty.cell = space.unified();
        a.cells.push_back(std::move(empty));
        a.camera.position = corner ? Vec3{1.5, 2.2, 4.0} : Vec3{0.0, 2.5, 3.5};
        a.camera.forward = corner ? Vec3{-2.0, -1.7, -5.0} : Vec3{0.0, -2.5, -3.5};
        a.camera.up = {0.0, 1.0, 0.0};
        a.camera.fov_x_degrees = corner ? 65.0 : 60.0;
        a.camera.width = width;
        a.camera.height = height;
        return a;
    }

}  // namespace empty_check
