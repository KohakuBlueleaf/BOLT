// Small region configurations for the interface and empty-space checks (regions only, and
// closed meshes where a blocked set is wanted). Not scenes: no camera, no material.
#pragma once

#include <cmath>
#include <string>
#include <vector>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/types.hpp"

namespace bolt::configs {

    inline Region box(const std::string& name, Vec3 centre, Vec3 half, Real turn_y = 0.0) {
        const Real c = std::cos(turn_y), s = std::sin(turn_y);
        Region r;
        r.name = name;
        r.centre = centre;
        r.axis = {Vec3{c, 0.0, -s}, Vec3{0.0, 1.0, 0.0}, Vec3{s, 0.0, c}};
        r.half = half;
        return r;
    }

    inline Region span(const std::string& name, Vec3 lo, Vec3 hi) {
        return box(name, 0.5 * (lo + hi), 0.5 * (hi - lo));
    }

    // A closed box mesh with outward normals.
    inline void box_mesh(std::vector<Triangle>& out, Vec3 lo, Vec3 hi, int mesh) {
        const Vec3 v[8] = {{lo.x, lo.y, lo.z}, {hi.x, lo.y, lo.z}, {hi.x, hi.y, lo.z},
                           {lo.x, hi.y, lo.z}, {lo.x, lo.y, hi.z}, {hi.x, lo.y, hi.z},
                           {hi.x, hi.y, hi.z}, {lo.x, hi.y, hi.z}};
        const int f[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4},
                             {2, 3, 7, 6}, {0, 4, 7, 3}, {1, 2, 6, 5}};
        for (const auto& q : f) {
            Triangle a, b;
            a.p = {v[q[0]], v[q[1]], v[q[2]]};
            b.p = {v[q[0]], v[q[2]], v[q[3]]};
            a.mesh = b.mesh = mesh;
            out.push_back(a);
            out.push_back(b);
        }
    }

    // Two boxes sharing part of a face (x = 1), their grids not aligned.
    inline Scene two_boxes() {
        Scene s;
        s.name = "two_boxes";
        s.regions.push_back(box("a", {0, 0, 0}, {1, 1, 1}));
        s.regions.push_back(box("b", {1.6, 0.5, 0.3}, {0.6, 0.8, 1.3}));
        return s;
    }

    // Two equal boxes sharing a whole face: the hand-over is the identity.
    inline Scene twin_boxes() {
        Scene s;
        s.name = "twin_boxes";
        s.regions.push_back(box("a", {0, 0, 0}, {1, 1, 1}));
        s.regions.push_back(box("b", {2, 0, 0}, {1, 1, 1}));
        return s;
    }

    // A box turned by 30 degrees standing on a slab: the two sides' bins are not aligned.
    inline Scene turned_box() {
        Scene s;
        s.name = "turned_box";
        s.regions.push_back(span("slab", {-2, -0.25, -2}, {2, 0, 2}));
        s.regions.push_back(box("box", {0.3, 0.5, -0.2}, {0.5, 0.5, 0.7}, std::acos(-1.0) / 6));
        return s;
    }

    // A closed room of six slabs and a box on the floor.
    inline Scene room() {
        Scene s;
        s.name = "room";
        s.regions.push_back(span("floor", {-2.2, -0.2, -2.2}, {2.2, 0, 2.2}));
        s.regions.push_back(span("ceiling", {-2.2, 3, -2.2}, {2.2, 3.2, 2.2}));
        s.regions.push_back(span("wall_x0", {-2.2, 0, -2}, {-2, 3, 2}));
        s.regions.push_back(span("wall_x1", {2, 0, -2}, {2.2, 3, 2}));
        s.regions.push_back(span("wall_z0", {-2.2, 0, -2.2}, {2.2, 3, -2}));
        s.regions.push_back(span("wall_z1", {-2.2, 0, 2}, {2.2, 3, 2.2}));
        s.regions.push_back(span("box", {0, 0, -0.5}, {1, 1, 0.5}));
        return s;
    }

    // Two touching regions with a closed cube crossing the face between them (a blocked
    // set) and a cube resting on that face (in the plane: blocks nothing).
    inline Scene blocked_cube() {
        Scene s;
        s.name = "blocked_cube";
        s.regions.push_back(span("low", {0, 0, 0}, {2, 1, 2}));
        s.regions.push_back(span("high", {0, 1, 0}, {2, 2, 2}));
        box_mesh(s.triangles, {0.5, 0.6, 0.7}, {1.2, 1.5, 1.4}, 0);
        box_mesh(s.triangles, {1.4, 1.0, 0.2}, {1.8, 1.3, 0.6}, 1);
        return s;
    }

    inline std::vector<Scene> all() {
        return {two_boxes(), twin_boxes(), turned_box(), room(), blocked_cube()};
    }

    // The cells each in its own frame and placed by a rigid placement of its own (a turn
    // about an axis of its own by an angle of its own, and a shift): the region of each is
    // carried to its own frame by the inverse of its placement, so the world is the one the
    // cells were given in, to rounding.
    inline std::vector<AssemblyCell> placed_cells(std::vector<AssemblyCell> cells) {
        for (std::size_t c = 0; c < cells.size(); ++c) {
            const Real k = static_cast<Real>(c);
            const Vec3 about = normalize({1.0 + k, 2.0 - 0.3 * k, -0.7 + 0.2 * k});
            const Real angle = (23.0 + 17.0 * k) * std::acos(-1.0) / 180.0;
            const Real cs = std::cos(angle), sn = std::sin(angle);
            auto turn = [&](Vec3 v) {
                return cs * v + sn * cross(about, v) + ((1.0 - cs) * dot(about, v)) * about;
            };
            AssemblyPose pose;
            pose.axes = {turn({1.0, 0.0, 0.0}), turn({0.0, 1.0, 0.0}), turn({0.0, 0.0, 1.0})};
            pose.shift = {3.0 - k, -7.0 + 0.5 * k, 11.0};
            // The inverse: the transpose of the turn, and the shift carried back.
            AssemblyPose back;
            for (int j = 0; j < 3; ++j) {
                back.axes[j] = {pose.axes[0][j], pose.axes[1][j], pose.axes[2][j]};
            }
            back.shift = -1.0 * back.direction(pose.shift);
            cells[c].region = place_region(cells[c].region, back);
            cells[c].pose = pose;
        }
        return cells;
    }

    // Every point and axis scaled by `scale`, turned by `angle` about the unit axis `about`,
    // then moved by `shift`.
    inline Scene moved(const Scene& in, Real scale, Vec3 about, Real angle, Vec3 shift) {
        const Real c = std::cos(angle), s = std::sin(angle);
        auto turn = [&](Vec3 v) {
            return c * v + s * cross(about, v) + ((1.0 - c) * dot(about, v)) * about;
        };
        auto place = [&](Vec3 p) { return turn(scale * p) + shift; };
        Scene out = in;
        for (Region& r : out.regions) {
            if (!r.is_box()) {
                // A region of planes moves by its planes, its polygons made again.
                std::vector<RegionPlane> planes = r.planes;
                for (RegionPlane& p : planes) {
                    p.normal = turn(p.normal);
                    p.u = turn(p.u);
                    p.point = place(p.point);
                }
                const int n = r.n, K = r.K;
                r = make_region(r.name, planes);
                r.n = n;
                r.K = K;
                continue;
            }
            r.centre = place(r.centre);
            for (Vec3& a : r.axis) {
                a = turn(a);
            }
            r.half = scale * r.half;
        }
        for (Triangle& t : out.triangles) {
            for (Vec3& p : t.p) {
                p = place(p);
            }
        }
        return out;
    }

}  // namespace bolt::configs
