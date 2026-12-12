#include "bolt/backend/pencil/pencil.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The solid angle of the spherical triangle of three unit vectors (the formula
        // of Van Oosterom and Strakhov).
        Real triangle_solid_angle(Vec3 a, Vec3 b, Vec3 c) {
            const Real num = std::abs(dot(a, cross(b, c)));
            const Real den = 1.0 + dot(a, b) + dot(b, c) + dot(c, a);
            return 2.0 * std::atan2(num, den);
        }

        void require(bool ok, const char* what) {
            if (!ok) {
                throw std::invalid_argument(what);
            }
        }

        PencilView frustum(Vec3 origin, Vec3 forward, Vec3 up, Real tan_x, Real tan_y,
                           int width, int height) {
            require(width >= 1 && height >= 1, "pencil: a lattice is of 1 x 1 or more");
            PencilView v;
            v.kind = PencilKind::PERSPECTIVE;
            v.origin = origin;
            v.forward = normalize(forward);
            const Vec3 right = normalize(cross(v.forward, up));
            const Vec3 above = cross(right, v.forward);
            v.ax = tan_x * right;
            v.ay = -tan_y * above;
            v.width = width;
            v.height = height;
            return v;
        }

    }  // namespace

    Vec3 PencilView::start(Real a, Real b) const {
        return kind == PencilKind::PERSPECTIVE ? origin : origin + a * ax + b * ay;
    }

    Vec3 PencilView::raw_direction(Real a, Real b) const {
        return kind == PencilKind::PERSPECTIVE ? forward + a * ax + b * ay : forward;
    }

    Vec3 PencilView::direction(Real a, Real b) const {
        return normalize(raw_direction(a, b));
    }

    Real PencilView::half_diagonal() const {
        const Real x = length(ax) * half_a();
        const Real y = length(ay) * half_b();
        return std::sqrt(x * x + y * y);
    }

    Real PencilView::measure(int i, int j) const {
        // The cell cut to the face.
        const Real a = coord_a(i), b = coord_b(j);
        const Real a0 = std::max(a - half_a(), Real(-1.0)), a1 = std::min(a + half_a(), Real(1.0));
        const Real b0 = std::max(b - half_b(), b_lo), b1 = std::min(b + half_b(), b_hi);
        if (!(a1 > a0) || !(b1 > b0)) {
            return 0.0;
        }
        if (kind == PencilKind::PARALLEL) {
            return (a1 - a0) * (b1 - b0) * length(ax) * length(ay);
        }
        const Vec3 c00 = direction(a0, b0), c10 = direction(a1, b0);
        const Vec3 c11 = direction(a1, b1), c01 = direction(a0, b1);
        return triangle_solid_angle(c00, c10, c11) +
               triangle_solid_angle(c00, c11, c01);
    }

    long Pencil::lattice_points() const {
        long n = 0;
        for (const PencilView& v : views) {
            n += static_cast<long>(v.width) * v.height;
        }
        return n;
    }

    Pencil camera_pencil(const CarryCamera& camera) {
        const Real tan_x = std::tan(0.5 * camera.fov_x_degrees * PI / 180.0);
        const Real tan_y =
            tan_x * static_cast<Real>(camera.height) / static_cast<Real>(camera.width);
        Pencil p;
        p.views.push_back(frustum(camera.position, camera.forward, camera.up, tan_x,
                                  tan_y, camera.width, camera.height));
        return p;
    }

    Pencil perspective_pencil(Vec3 origin, Vec3 forward, Vec3 up, Real fov_x_degrees,
                              int width, int height) {
        require(fov_x_degrees > 0.0 && fov_x_degrees < 180.0,
                "pencil: a frustum's field of view lies in (0, 180) degrees");
        const Real tan_x = std::tan(0.5 * fov_x_degrees * PI / 180.0);
        const Real tan_y = tan_x * static_cast<Real>(height) / static_cast<Real>(width);
        Pencil p;
        p.views.push_back(frustum(origin, forward, up, tan_x, tan_y, width, height));
        return p;
    }

    Pencil cube_pencil(Vec3 origin, int size) {
        // The six axes; the up of each is another axis across it.
        const Vec3 forwards[6] = {{1, 0, 0},  {-1, 0, 0}, {0, 1, 0},
                                  {0, -1, 0}, {0, 0, 1},  {0, 0, -1}};
        const Vec3 ups[6] = {{0, 1, 0}, {0, 1, 0}, {0, 0, 1},
                             {0, 0, 1}, {0, 1, 0}, {0, 1, 0}};
        Pencil p;
        for (int f = 0; f < 6; ++f) {
            p.views.push_back(
                frustum(origin, forwards[f], ups[f], 1.0, 1.0, size, size));
        }
        return p;
    }

    Pencil hemisphere_pencil(Vec3 origin, Vec3 axis, int size) {
        require(size >= 2, "pencil: a hemisphere's lattice is of 2 x 2 or more");
        const int side = size + size % 2;
        const Vec3 up = normalize(axis);
        const Vec3 helper = std::abs(up.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Vec3 e1 = normalize(cross(up, helper));
        const Vec3 e2 = cross(up, e1);
        Pencil p;
        p.views.push_back(frustum(origin, up, helper, 1.0, 1.0, side, side));
        const Vec3 sides[4] = {e1, -1.0 * e1, e2, -1.0 * e2};
        for (const Vec3& s : sides) {
            // Looking along a side with the axis as up: ay is minus the axis, so b in [-1, 0]
            // runs from the cube's edge (45 degrees to the axis) up to the horizon.
            PencilView v = frustum(origin, s, up, 1.0, 1.0, side, side / 2);
            v.b_lo = -1.0;
            v.b_hi = 0.0;
            p.views.push_back(v);
        }
        return p;
    }

    Pencil spot_pencil(Vec3 origin, Vec3 axis, Real outer_angle, int size) {
        require(outer_angle > 0.0 && outer_angle < 0.5 * PI,
                "pencil: a spot's cone has a half angle in (0, pi / 2)");
        // Any direction across the axis is an up.
        const Vec3 f = normalize(axis);
        const Vec3 helper = std::abs(f.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        const Real t = std::tan(outer_angle);
        Pencil p;
        p.views.push_back(frustum(origin, f, helper, t, t, size, size));
        return p;
    }

    Pencil parallel_pencil(Vec3 direction, Vec3 across, Vec3 centre, Real half_x,
                           Real half_y, int width, int height) {
        require(width >= 1 && height >= 1, "pencil: a lattice is of 1 x 1 or more");
        PencilView v;
        v.kind = PencilKind::PARALLEL;
        v.origin = centre;
        v.forward = normalize(direction);
        const Vec3 first = normalize(across - dot(across, v.forward) * v.forward);
        const Vec3 second = cross(first, v.forward);
        v.ax = half_x * first;
        v.ay = half_y * second;
        v.width = width;
        v.height = height;
        Pencil p;
        p.views.push_back(v);
        return p;
    }

    Pencil directional_pencil(Vec3 direction, Vec3 centre, Real radius, int size) {
        const Vec3 d = normalize(direction);
        const Vec3 helper = std::abs(d.y) < 0.9 ? Vec3{0, 1, 0} : Vec3{1, 0, 0};
        return parallel_pencil(d, helper, centre - radius * d, radius, radius, size,
                               size);
    }

}  // namespace bolt
