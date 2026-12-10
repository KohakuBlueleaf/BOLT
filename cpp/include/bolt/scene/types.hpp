// The scene as every stage sees it (docs/implementation.md 1): surfaces, materials, regions,
// the camera. A region's faces and their own two axes are defined here, once.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    using Colour = Vec3;

    // A Lambert reflector that may emit: albedo in [0, 1), emitted radiance.
    struct Material {
        Colour rho;
        Colour emitted;
    };

    // A triangle; its front side is the side its counter-clockwise normal looks out of.
    struct Triangle {
        std::array<Vec3, 3> p;
        int material = 0;
        bool two_sided = false;
        // The closed mesh the triangle belongs to, or -1: the inside of a closed mesh is opaque.
        int mesh = -1;
    };

    // One face of a region: a rectangle origin + s * eu + t * ev, (s, t) in [0, 1]^2, with the
    // region's outward unit normal. eu and ev are the face's own axes times its extents.
    struct RegionFace {
        Vec3 origin, eu, ev, normal;
        double area() const;
        Vec3 point(Vec2 st) const { return origin + st.x * eu + st.y * ev; }
        // The face's own frame: the unit vectors of its two axes and the outward normal.
        Frame frame() const { return {normalize(eu), normalize(ev), normal}; }
    };

    // A convex region: an oriented box (a centre, three orthonormal axes, three half-extents).
    struct Region {
        std::string name;
        Vec3 centre;
        std::array<Vec3, 3> axis;
        Vec3 half;
        // The cell's own counts (docs/implementation.md 3): n positions, K x K direction
        // squares; 0 takes the run's default.
        int n = 0, K = 0;
        static constexpr int FACES = 6;
        // Face 2 * a + 1 has the normal +axis[a], face 2 * a the normal -axis[a]; its own axes
        // are axis[(a + 1) % 3] and axis[(a + 2) % 3].
        RegionFace face(int f) const;
    };

    // A pinhole camera: pixel (i, j) of width x height looks along
    // forward + (2 (i + 0.5) / width - 1) * tan_half_x * right - (2 (j + 0.5) / height - 1) * tan_half_y * up.
    struct Camera {
        Vec3 eye, forward, right, up;
        double tan_half_x = 0.0, tan_half_y = 0.0;
        int width = 0, height = 0;
    };

    struct Scene {
        std::string name;
        std::vector<Material> materials;
        std::vector<Triangle> triangles;
        std::vector<Region> regions;
        Camera camera;
        // The environment's radiance, arriving from every direction (docs/implementation.md
        // 4.1): the object beyond the sink; zero unless the scene sets it.
        Colour environment{};
    };

    inline double RegionFace::area() const { return length(cross(eu, ev)); }

    inline RegionFace Region::face(int f) const {
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        const double sign = (f % 2 == 1) ? 1.0 : -1.0;
        const Vec3 n = sign * axis[a];
        const Vec3 origin = centre + (sign * half[a]) * axis[a] - half[b] * axis[b] - half[c] * axis[c];
        return {origin, (2.0 * half[b]) * axis[b], (2.0 * half[c]) * axis[c], n};
    }

}  // namespace bolt
