// Closed shells and the furniture and objects the kit's complex scenes are made of (private to
// scene/): written from the sizes and profiles of the kit's descriptions. A Shell is one closed
// mesh of outward counter-clockwise triangles with texture coordinates; a Shape a list of them.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {

    namespace kit_detail {

        struct Shell {
            std::vector<std::array<Vec3, 3>> p;
            std::vector<std::array<Vec2, 3>> uv;
            // A curved surface: it gets vertex normals (smooth shading).
            bool curved = false;
        };

        struct Shape {
            std::vector<Shell> shells;
            void add(Shell s) { shells.push_back(std::move(s)); }
            void add(const Shape& o) { shells.insert(shells.end(), o.shells.begin(), o.shells.end()); }
        };

        Shell box_shell(Vec3 lo, Vec3 hi, Real uv_per_metre = 0.0);
        // A closed surface of revolution of the profile (r, y) about the y axis; outward is the
        // right-hand normal (dy, -dr) of its direction of travel. `modulation(phi, y)` scales
        // the radius.
        Shell lathe_shell(const std::vector<Vec2>& profile, int segments,
                          const std::function<Real(Real, Real)>& modulation = {});
        Shell cylinder_shell(Real r, Real y0, Real y1, int segments);
        Shell sphere_shell(Vec3 centre, Real r, int rings, int segments);
        Shell torus_shell(Real big, Real small, int ring_segments, int tube_segments);
        // The simple counter-clockwise polygon `outline` (x, y) extruded from z0 to z1.
        Shell extrude_shell(const std::vector<Vec2>& outline, Real z0, Real z1);

        Shape moved(const Shape& s, Vec3 t);
        // Turns by `angle` radians about an axis through the origin.
        Shape turned_x(const Shape& s, Real angle);
        Shape turned_y(const Shape& s, Real angle);
        Shape turned_z(const Shape& s, Real angle);

        // The props (sizes and profiles of the kit's descriptions; base on y = 0).
        Shape vessel(const std::function<Real(Real)>& radius, Real h, Real wall, int rings, int segments);
        struct TableParts {
            Shape top, legs;
        };
        TableParts table(Real w, Real d, Real h, Real top_thickness, Real leg_radius);
        struct ChairParts {
            Shape frame, seat;
        };
        ChairParts chair();
        struct ArmchairParts {
            Shape body, cushion;
        };
        ArmchairParts armchair(Real w);
        struct LampParts {
            Shape body, shade, bulb;
        };
        LampParts table_lamp();
        struct ColumnParts {
            Shape stone, shaft;
        };
        ColumnParts column(Real h, Real s, int flutes, int segments, int rings);
        Shape arch_block(Real width, Real height, Real side, Real z0, Real z1, int arc);
        Shape urn(int segments);
        Shape bottle(Real h, Real r, int segments);
        Shape pot(Real r, Real h, int segments);
        Shape bowl(Real r, int segments);
        Shape crate(Real w, Real h, Real d);
        Shape stool(Real h, Real r);
        Shape hammer_head();
        Shape hammer_handle();
        Shape spanner(Real length);

    }  // namespace kit_detail

}  // namespace bolt
