// Check of check_handmade: transmit of a connection: the slabs and the lamp.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_transmit(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& mirror = f.mirror;
        [[maybe_unused]] HandmadeCell& lamp_cell = f.lamp_cell;

        // --- transmit: a connection's visibility ---
        std::printf(
            "transmit (a segment: 1 through the empty box, 0 across a surface or a "
            "body)\n");
        {
            const FaceGeometry& fg = both.cell.geometry.faces[SURFACE];
            const Real top = fg.origin.z;  // the plane of the surface's face
            const auto seg = [](Vec3 from, Vec3 to) {
                LineSegment s;
                s.origin = from;
                s.direction = normalize(to - from);
                s.length = length(to - from);
                return s;
            };
            const auto vis = [&](const HandmadeCell& h, const LineSegment& s) {
                return h.cell.rays.transmit(s).x;
            };
            const Vec3 above{0.1, 0.2, top + 1.0}, inside{0.1, 0.2, 0.0},
                onface{0.1, 0.2, top};
            LineSegment along_x = seg({-2.0, 0.0, 0.0}, {2.0, 0.0, 0.0});
            LineSegment infinite = seg(inside, inside + Vec3{0.0, 0.0, 1.0});
            infinite.length = std::numeric_limits<Real>::infinity();
            for (const HandmadeCell* h : {&both, &mirror}) {
                expect(vis(*h, along_x) == 1.0 &&
                           vis(*h, seg(inside, {0.5, 0.5, -0.1})) == 1.0,
                       "a segment through the box that misses the surface's face: 1");
                expect(
                    vis(*h, seg(above, inside)) == 0.0 &&
                        vis(*h, seg(inside, above)) == 0.0 && vis(*h, infinite) == 0.0,
                    "a segment crossing the surface's face from outside, from inside, "
                    "to infinity: 0");
                expect(vis(*h, seg(above, onface)) == 1.0 &&
                           vis(*h, seg(onface, above)) == 1.0 &&
                           vis(*h, seg(inside, onface)) == 1.0 &&
                           vis(*h, seg(onface, {0.5, 0.2, top})) == 1.0,
                       "a segment that ends on the face, starts on it or lies in it is "
                       "not "
                       "crossing it: 1");
            }
            const FaceGeometry& lf = lamp_cell.cell.geometry.faces[SURFACE];
            const Vec3 on_lamp = lf.point({0.5, 0.5});
            expect(vis(lamp_cell, seg(on_lamp + Vec3{0.0, 0.0, 1.0}, on_lamp)) == 1.0 &&
                       vis(lamp_cell, seg(on_lamp + Vec3{0.0, 0.0, 1.0},
                                          {0.0, 0.0, -1.0})) == 0.0 &&
                       vis(lamp_cell, seg({3.0, 3.0, 3.0}, {3.0, 3.0, -3.0})) == 1.0,
                   "the lamp: a segment ending on the rectangle 1, one through the "
                   "body 0, "
                   "one outside 1");
        }
    }

}  // namespace handmade_check
