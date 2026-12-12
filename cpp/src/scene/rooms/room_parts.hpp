// The parts the room scenes of scenes.hpp are built from (private to the scene module): the axis constants,
// the quad, the box, the room of six slabs, the materials of the first room, the lamps, the balls and the
// cylinders of the second set.
#pragma once

#include "bolt/scene/scenes.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/vertex_normals.hpp"
#include "bolt/core/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/regions.hpp"

namespace bolt {

    namespace room_detail {


        constexpr Vec3 X{1.0, 0.0, 0.0};

        constexpr Vec3 Y{0.0, 1.0, 0.0};

        constexpr Vec3 Z{0.0, 0.0, 1.0};

        // The room's interior is [0, W] x [0, H] x [0, D]; walls are T thick.
        constexpr Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;

        int add_material(Scene& s, Colour rho, Colour emitted = {});

        // The rectangle corner + a * ea + b * eb, (a, b) in [0, 1]^2, as two triangles
        // whose front side looks along `front` (which must be +-(ea x eb) up to
        // length).
        void add_quad(Scene& s, Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int material,
                      int mesh = -1);

        // The axis-aligned box [lo, hi] as a region.
        Region box_region(const std::string& name, Vec3 lo, Vec3 hi);

        // A closed box mesh (outward, one-sided) of the oriented box, and its tight
        // region.
        void add_box(Scene& s, const std::string& name, Vec3 centre,
                     std::array<Vec3, 3> axis, Vec3 half, int material, int mesh);

        // The six slabs around the interior [0, w] x [0, h] x [0, d].
        void add_room_slabs(Scene& s, Real w, Real h, Real d);

        // The materials of the room's surfaces, in the order floor, ceiling, x0, x1,
        // z0, z1.
        struct RoomMaterials {
            int floor, ceiling, x0, x1, z0, z1;
        };

        RoomMaterials room_materials(Scene& s);

        // The ceiling's surface at y = h over [0, w] x [0, d] looking down, leaving out
        // the panel [x0, x1] x [z0, z1] (empty to leave nothing out).
        void add_ceiling(Scene& s, Real w, Real h, Real d, int material, Real x0,
                         Real x1, Real z0, Real z1);

        // The floor and the four walls' inner surfaces of the interior [0, w] x [0, h]
        // x [0, d].
        void add_floor_and_walls(Scene& s, Real w, Real h, Real d,
                                 const RoomMaterials& m);

        // The panel [x0, x1] x [z0, z1] lying in the ceiling's face at y = h, looking
        // down.
        void add_panel(Scene& s, Real h, Real x0, Real x1, Real z0, Real z1);

        // Scene 1 without its camera.
        Scene room_content(const std::string& name);

        Camera room_camera(int width, int height);

        // A colour of the descriptions where none is named.
        constexpr Colour PLAIN{0.8, 0.8, 0.8};

        // A rectangle [x0, x1] x [z0, z1] lying in the ceiling, emitting radiance le.
        struct Lamp {
            Real x0, x1, z0, z1, le;
        };

        // A lamp by its centre, its half-sizes and its radiance (grey).
        Lamp lamp_at(Real cx, Real cz, Real hx, Real hz, Real le);

        struct RoomColours {
            Colour left = PLAIN, right = PLAIN, back = PLAIN, front = PLAIN,
                   floor = PLAIN, ceiling = PLAIN;
        };

        // The room [x0, x1] x [0, y1] x [z0, z1]: its slabs (the ceiling's only when
        // `ceiling`), its inner surfaces, the ceiling's leaving out the lamps, the
        // lamps.
        void add_room(Scene& s, Real x0, Real x1, Real y1, Real z0, Real z1,
                      const RoomColours& c, const std::vector<Lamp>& lamps,
                      bool ceiling = true);

        // An axis box [lo, hi] as a tight region with the faces named in `faces` ("x"
        // the low face of x, "X" the high one, ...); a box with all six is a closed
        // mesh.
        void add_part(Scene& s, const std::string& name, Vec3 lo, Vec3 hi, Colour rho,
                      const std::string& faces);

        // A ball of radius r resting with its lowest point exactly at `bottom`: a
        // closed mesh of 96 x 192 (36,480 triangles) in the tight box of its vertices.
        void add_ball_of(Scene& s, const std::string& name, Vec3 bottom, Real r, int m,
                         int n_lat = 96, int n_lon = 192, bool smooth = false);

        void add_ball(Scene& s, const std::string& name, Vec3 bottom, Real r,
                      Colour rho);

        // The same ball of material m.
        void add_ball_of(Scene& s, const std::string& name, Vec3 bottom, Real r, int m,
                         int n_lat, int n_lon, bool smooth);

        // Vertex normals (13.4) on the balls of the regions whose names begin with prefix.
        void shade_smooth(Scene& s, const std::string& prefix);

        // A camera with a vertical field of view, as the descriptions give it.
        Camera look_at_vertical(Vec3 eye, Vec3 target, Real fov_y_degrees, int width,
                                int height);

        constexpr Colour RED{0.63, 0.065, 0.05}, GREEN{0.14, 0.45, 0.091};

        constexpr Colour CREAM{0.78, 0.7, 0.55}, SLATE{0.32, 0.36, 0.42};

        constexpr Colour OCHRE{0.7, 0.5, 0.15}, ROSE{0.72, 0.3, 0.36};

        // Surfaces lying in faces of a region: each listed face's polygon as a fan of
        // triangles facing out of the region (counter-clockwise about the face's
        // normal).
        void add_faces(Scene& s, const Region& r, const std::vector<int>& faces,
                       int material, int mesh);

        int add_mirror(Scene& s, Colour k);

        int add_rough(Scene& s, Colour c, Real metallic, Real roughness);

        int add_glass(Scene& s, Colour c, Real ior, Colour attenuation);

    }  // namespace room_detail

}  // namespace bolt
