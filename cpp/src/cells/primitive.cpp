#include "bolt/cells/primitive.hpp"

#include "bolt/cells/guard.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    bool ray_triangle(Vec3 o, Vec3 d, const std::array<Vec3, 3>& p, double& t) {
        guard::touch();
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
        const Vec3 h = cross(d, e2);
        const double det = dot(e1, h);
        if (det == 0.0) {
            return false;
        }
        const double inv = 1.0 / det;
        const Vec3 s = o - p[0];
        const double u = dot(s, h) * inv;
        if (u < 0.0 || u > 1.0) {
            return false;
        }
        const Vec3 q = cross(s, e1);
        const double v = dot(d, q) * inv;
        if (v < 0.0 || u + v > 1.0) {
            return false;
        }
        t = dot(e2, q) * inv;
        return t > 0.0;
    }

    bool point_in_triangle_2d(Vec2 q, const std::array<Vec2, 3>& c) {
        guard::touch();
        const double area = cross(c[1] - c[0], c[2] - c[0]);
        const double sign = area > 0.0 ? 1.0 : -1.0;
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

    double triangle_area(const std::array<Vec3, 3>& p) {
        return 0.5 * length(cross(p[1] - p[0], p[2] - p[0]));
    }

    Vec3 lambert_direction(const Frame& f, bool back, Vec2 u) {
        return square_direction(back ? Frame{f.t1, -1.0 * f.t2, -1.0 * f.m} : f, u);
    }

    Vec3 triangle_point(const std::array<Vec3, 3>& p, double u, double v) {
        const double su = std::sqrt(u);
        return (1.0 - su) * p[0] + (su * (1.0 - v)) * p[1] + (su * v) * p[2];
    }

}  // namespace bolt
