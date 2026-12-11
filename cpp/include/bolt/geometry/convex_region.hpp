// A convex region (docs/implementation.md 1.1): a box or a convex polyhedron given by its
// faces, each face with its own two axes and outward normal, and what a stage may ask of
// them. Geometry alone: no triangle, no material, no scene.
#pragma once

#include <array>
#include <string>
#include <vector>

#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // One face of a region: a rectangle origin + s * eu + t * ev, (s, t) in [0, 1]^2,
    // with the region's outward unit normal. eu and ev are the face's own axes times
    // its extents.
    struct RegionFace {
        Vec3 origin, eu, ev, normal;
        Real area() const;
        Vec3 point(Vec2 st) const { return origin + st.x * eu + st.y * ev; }
        // The face's own frame: the unit vectors of its two axes and the outward
        // normal.
        Frame frame() const { return {normalize(eu), normalize(ev), normal}; }
    };

    // One face of a general region (docs/implementation.md 1.1): its plane (an outward
    // unit normal and a point of it) and its own first axis u, a unit vector in the
    // plane; the second is v = normal x u, or, where `own_v` is set, the face's own
    // second axis `v` as a cell gave it (a unit vector in the plane; it may be the
    // opposite of normal x u: the face is left-handed).
    struct RegionPlane {
        Vec3 normal, point, u;
        bool own_v = false;
        Vec3 v{};
    };

    // A convex region. The first kind is an oriented box (a centre, three orthonormal
    // axes, three half-extents; `planes` empty). A general region is a convex
    // polyhedron given by its faces (`planes`), its polygons and their bounding
    // rectangles made at load by make_region (scene/scenes.hpp); a box keeps every
    // member and number it always had.
    struct Region {
        std::string name;
        Vec3 centre;
        std::array<Vec3, 3> axis;
        Vec3 half;
        // The cell's own counts (docs/implementation.md 3): n positions, K x K
        // direction squares; 0 takes the run's default.
        int n = 0, K = 0;
        // A general region's faces, and what make_region made of them: each face's
        // polygon (counter-clockwise about its normal, from its lowest then leftmost
        // corner in its own axes) and its bounding rectangle in its own axes. Empty for
        // a box.
        std::vector<RegionPlane> planes{};
        std::vector<std::vector<Vec3>> polygons{};
        std::vector<RegionFace> rectangles{};
        static constexpr int FACES = 6;
        // Face 2 * a + 1 has the normal +axis[a], face 2 * a the normal -axis[a]; its
        // own axes are axis[(a + 1) % 3] and axis[(a + 2) % 3]. For a general region:
        // the bounding rectangle of face f's polygon in its own axes.
        RegionFace face(int f) const;

        // What any region gives (a box as a box): whether it is a box, its faces'
        // number, face f's plane (outward normal and a point), its polygon, its frame
        // (its own two axes and its outward normal) and its bounding rectangle in its
        // own axes.
        bool is_box() const { return planes.empty(); }
        int face_count() const {
            return is_box() ? FACES : static_cast<int>(planes.size());
        }
        struct Plane {
            Vec3 normal, point;
        };
        Plane plane(int f) const;
        std::vector<Vec3> polygon(int f) const;
        Frame frame(int f) const;
        RegionFace rectangle(int f) const { return face(f); }
    };

    inline Real RegionFace::area() const {
        return length(cross(eu, ev));
    }

    inline RegionFace Region::face(int f) const {
        if (!is_box()) {
            return rectangles[static_cast<std::size_t>(f)];
        }
        const int a = f / 2, b = (a + 1) % 3, c = (a + 2) % 3;
        const Real sign = (f % 2 == 1) ? 1.0 : -1.0;
        const Vec3 n = sign * axis[a];
        const Vec3 origin =
            centre + (sign * half[a]) * axis[a] - half[b] * axis[b] - half[c] * axis[c];
        return {origin, (2.0 * half[b]) * axis[b], (2.0 * half[c]) * axis[c], n};
    }

    inline Region::Plane Region::plane(int f) const {
        if (is_box()) {
            const RegionFace rf = face(f);
            return {rf.normal, rf.origin};
        }
        const RegionPlane& p = planes[static_cast<std::size_t>(f)];
        return {p.normal, p.point};
    }

    inline std::vector<Vec3> Region::polygon(int f) const {
        if (is_box()) {
            const RegionFace rf = face(f);
            return {rf.origin, rf.origin + rf.eu, rf.origin + rf.eu + rf.ev,
                    rf.origin + rf.ev};
        }
        return polygons[static_cast<std::size_t>(f)];
    }

    inline Frame Region::frame(int f) const {
        if (is_box()) {
            return face(f).frame();
        }
        const RegionPlane& p = planes[static_cast<std::size_t>(f)];
        return {p.u, p.own_v ? p.v : cross(p.normal, p.u), p.normal};
    }

}  // namespace bolt
