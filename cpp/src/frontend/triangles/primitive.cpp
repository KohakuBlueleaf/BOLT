#include "bolt/frontend/triangles/primitive.hpp"

#include <algorithm>
#include <utility>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    bool ray_triangle(Vec3 o, Vec3 d, const std::array<Vec3, 3>& p, Real& t) {
        guard::touch();
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
        const Vec3 h = cross(d, e2);
        const Real det = dot(e1, h);
        if (det == 0.0) {
            return false;
        }
        const Real inv = 1.0 / det;
        const Vec3 s = o - p[0];
        const Real u = dot(s, h) * inv;
        if (u < 0.0 || u > 1.0) {
            return false;
        }
        const Vec3 q = cross(s, e1);
        const Real v = dot(d, q) * inv;
        if (v < 0.0 || u + v > 1.0) {
            return false;
        }
        t = dot(e2, q) * inv;
        return t > 0.0;
    }

    bool point_in_triangle_2d(Vec2 q, const std::array<Vec2, 3>& c) {
        guard::touch();
        const Real area = cross(c[1] - c[0], c[2] - c[0]);
        const Real sign = area > 0.0 ? 1.0 : -1.0;
        for (int k = 0; k < 3; ++k) {
            const Vec2 a = c[k], b = c[(k + 1) % 3];
            if (sign * cross(b - a, q - a) < 0.0) {
                return false;
            }
        }
        return area != 0.0;
    }

    Frame triangle_frame(const std::array<Vec3, 3>& p) {
        const Vec3 m = normalize(cross(p[1] - p[0], p[2] - p[0]));
        const Vec3 t1 = normalize(p[1] - p[0]);
        return {t1, cross(m, t1), m};
    }

    Real triangle_area(const std::array<Vec3, 3>& p) {
        return 0.5 * length(cross(p[1] - p[0], p[2] - p[0]));
    }

    Vec3 lambert_direction(const Frame& f, bool back, Vec2 u) {
        return square_direction(back ? Frame{f.t1, -1.0 * f.t2, -1.0 * f.m} : f, u);
    }

    bool triangle_point_seen(const std::array<Vec3, 3>& p, Vec3 x, Vec2 u, Vec3* point, Real* omega, Vec3* direction) {
        guard::touch();
        *omega = 0.0;
        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
        const Real h = dot(n, x - p[0]);
        if (!(h > 0.0)) {
            return false;
        }
        const Vec3 to[3] = {p[0] - x, p[1] - x, p[2] - x};
        const Real len[3] = {length(to[0]), length(to[1]), length(to[2])};
        const Vec3 v[3] = {(1.0 / len[0]) * to[0], (1.0 / len[1]) * to[1], (1.0 / len[2]) * to[2]};
        // A is the vertex opposite the most nearly opposite pair (B, C): the arcs the
        // map turns about, AB and AC, are then the best defined.
        int k = 0;
        Real least = dot(v[1], v[2]);
        for (int i = 1; i < 3; ++i) {
            const Real d = dot(v[(i + 1) % 3], v[(i + 2) % 3]);
            if (d < least) {
                least = d;
                k = i;
            }
        }
        const Vec3 A = v[k];
        // The triple product of the three unit vectors is h / (|d0| |d1| |d2|) (h = n . (x - p0), the determinant of
        // the three vectors to the corners with its sign: they are in the clockwise order seen from x, so B and C are
        // swapped): taken from h, which the edges give with a relative error of a few eps, not from a cross product of
        // nearly parallel unit vectors, whose absolute error eps swamps a triangle that subtends a small angle.
        Vec3 B = v[(k + 2) % 3], C = v[(k + 1) % 3];
        const Real triple = h / len[0] / len[1] / len[2];
        // 1 + X . Y for unit vectors, as |X + Y|^2 / 2 (no cancellation near -1).
        auto one_plus = [](Vec3 X, Vec3 Y) { return 0.5 * dot(X + Y, X + Y); };
        const Real area = 2.0 * std::atan2(triple, one_plus(A, B) + one_plus(B, C) + one_plus(C, A) - 2.0);
        if (!(area > 0.0)) {
            return false;
        }
        // Step 1: C' = cos(theta) A + sin(theta) T on the arc from A to C, so that A B
        // C' has the area u.x times the whole: the solid angle's formula for A B C'
        // solved for tan(theta / 2): theta = 2 atan2(s (1 + A.B), c a - s e), s and c
        // the sine and cosine of half that area, a = A . (B x T), e = B . T.
        const Vec3 T = normalize(C - dot(C, A) * A);
        const Real half = 0.5 * u.x * area;
        const Real sh = std::sin(half), ch = std::cos(half);
        const Real theta = 2.0 * std::atan2(sh * one_plus(A, B), ch * dot(A, cross(B, T)) - sh * dot(B, T));
        const Vec3 c_hat = std::cos(theta) * A + std::sin(theta) * T;
        // Step 2 (Arvo): along the arc from B to C', the cosine from B uniform.
        const Real z = 1.0 - u.y * (1.0 - dot(c_hat, B));
        const Vec3 bperp = normalize(c_hat - dot(c_hat, B) * B);
        const Vec3 dir = z * B + std::sqrt(std::max<Real>(0.0, 1.0 - z * z)) * bperp;
        // The direction carried to the triangle's plane.
        const Real along = -dot(n, dir);
        if (!(along > 0.0)) {
            return false;
        }
        *point = x + (h / along) * dir;
        *omega = area;
        if (direction != nullptr) {
            *direction = dir;
        }
        return true;
    }

    Vec3 triangle_point(const std::array<Vec3, 3>& p, Real u, Real v) {
        const Real su = std::sqrt(u);
        return (1.0 - su) * p[0] + (su * (1.0 - v)) * p[1] + (su * v) * p[2];
    }

}  // namespace bolt
