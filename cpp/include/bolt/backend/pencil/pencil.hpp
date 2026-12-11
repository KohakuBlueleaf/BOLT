// A pencil of regular lines (docs/implementation.md 7.2): the lines that share one
// origin (a point light, a spot, the camera) or one direction (a directional light),
// laid on a regular lattice. A pencil is a list of VIEWS, each a lattice of width x
// height lines: one view for a frustum (the camera, a spot), six for the full sphere
// about an origin (the faces of a cube), one for a rectangle of parallel lines.
//
// A line of a view is given by two reals (a, b) in (-1, 1), the lattice coordinates of
// its point (i, j): a = 2 (i + 1/2) / width - 1 and b = 2 (j + 1/2) / height - 1, rows
// from the top. PERSPECTIVE: the line starts at `origin` along forward + a ax + b ay.
// PARALLEL: the line starts at origin + a ax + b ay along `forward`. In both, forward,
// ax and ay are mutually orthogonal.
#pragma once

#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    enum class PencilKind { PERSPECTIVE, PARALLEL };

    struct PencilView {
        PencilKind kind = PencilKind::PERSPECTIVE;
        // PERSPECTIVE: the common origin. PARALLEL: the centre of the rectangle of the
        // lines' starts.
        Vec3 origin{};
        // The unit direction of the axis (PARALLEL: of every line).
        Vec3 forward{0.0, 0.0, -1.0};
        // The lattice's two axes: PERSPECTIVE the tangent-plane vectors at unit
        // distance (their lengths the tangents of the half angles), PARALLEL the
        // rectangle's half sides.
        Vec3 ax{1.0, 0.0, 0.0}, ay{0.0, -1.0, 0.0};
        int width = 0, height = 0;

        // The lattice coordinates of the (real) lattice index i, j; integers are the
        // lattice's points.
        Real coord_a(Real i) const {
            return 2.0 * (i + 0.5) / static_cast<Real>(width) - 1.0;
        }
        Real coord_b(Real j) const {
            return 2.0 * (j + 0.5) / static_cast<Real>(height) - 1.0;
        }
        // The lattice index of lattice coordinates (the inverse; not rounded).
        Real index_i(Real a) const {
            return 0.5 * (a + 1.0) * static_cast<Real>(width) - 0.5;
        }
        Real index_j(Real b) const {
            return 0.5 * (b + 1.0) * static_cast<Real>(height) - 0.5;
        }

        // The start of the line of lattice coordinates (a, b), and its direction (unit,
        // and not normalised: forward + a ax + b ay for PERSPECTIVE).
        Vec3 start(Real a, Real b) const;
        Vec3 raw_direction(Real a, Real b) const;
        Vec3 direction(Real a, Real b) const;
        // The line of the lattice point (i, j).
        Vec3 start(int i, int j) const { return start(coord_a(i), coord_b(j)); }
        Vec3 direction(int i, int j) const { return direction(coord_a(i), coord_b(j)); }

        // The lattice's spacing as a length at unit forward distance (PERSPECTIVE) or
        // across the lines (PARALLEL): half the diagonal of one lattice cell, which
        // bounds how far any line is from its nearest lattice line.
        Real half_diagonal() const;
        // What one lattice point stands for: its exact solid angle (PERSPECTIVE, the
        // sum over a pencil of a full sphere is 4 pi) or its area across the lines
        // (PARALLEL).
        Real measure(int i, int j) const;
    };

    struct Pencil {
        std::vector<PencilView> views;

        long lattice_points() const;
    };

    // The pencil of a pinhole: exactly the lines of the camera's pixel centres
    // (CarryCamera::direction).
    Pencil camera_pencil(const CarryCamera& camera);

    // A frustum from `origin` looking along `forward` with horizontal field of view
    // fov_x_degrees, `up` any direction not parallel to it, a lattice width x height.
    Pencil perspective_pencil(Vec3 origin, Vec3 forward, Vec3 up, Real fov_x_degrees,
                              int width, int height);

    // The six faces of a cube about `origin` (each a frustum of 90 degrees with a
    // square lattice of `size`): every direction is on one face.
    Pencil cube_pencil(Vec3 origin, int size);

    // A spot's cone of half angle `outer_angle` (radians, below pi / 2) about `axis`:
    // the square lattice of `size` that holds the cone.
    Pencil spot_pencil(Vec3 origin, Vec3 axis, Real outer_angle, int size);

    // Parallel lines along `direction`, from the rectangle of half sides half_x and
    // half_y about `centre` across it (its axes any two orthogonal unit vectors across
    // `direction`: the first is `across`).
    Pencil parallel_pencil(Vec3 direction, Vec3 across, Vec3 centre, Real half_x,
                           Real half_y, int width, int height);

    // A directional light's lines for a scene held by the sphere (centre, radius): the
    // square of half side `radius` across `direction`, centred at the distance `radius`
    // from the sphere's centre on the side the light comes from, `size` x `size` lines.
    Pencil directional_pencil(Vec3 direction, Vec3 centre, Real radius, int size);

}  // namespace bolt
