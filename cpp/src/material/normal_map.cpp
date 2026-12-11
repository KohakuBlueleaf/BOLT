#include "bolt/material/normal_map.hpp"

#include <cmath>

namespace bolt {

    TangentFrame tangent_frame(Vec3 n, Vec3 tangent, Real sign, const std::array<Vec3, 3>& p,
                               const std::array<Vec2, 3>& uv) {
        TangentFrame f;
        f.n = n;
        Vec3 t;
        Real handed = 1.0;
        if (dot(tangent, tangent) > 0.0) {
            t = tangent;
            handed = sign < 0.0 ? -1.0 : 1.0;
        } else {
            const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
            const Vec2 d1 = uv[1] - uv[0], d2 = uv[2] - uv[0];
            const Real det = d1.x * d2.y - d2.x * d1.y;
            if (det == 0.0) {
                return f;
            }
            // e1 = d1.x dP/du + d1.y dP/dv and e2 = d2.x dP/du + d2.y dP/dv, solved.
            t = (1.0 / det) * (d2.y * e1 - d1.y * e2);
            const Vec3 up = (-1.0 / det) * (-d2.x * e1 + d1.x * e2);  // -dP/dv
            const Vec3 across = cross(n, t - dot(n, t) * n);
            handed = dot(across, up) < 0.0 ? -1.0 : 1.0;
        }
        const Vec3 along = t - dot(n, t) * n;
        const Real l2 = dot(along, along);
        if (!(l2 > 0.0)) {
            return f;
        }
        f.t = (1.0 / std::sqrt(l2)) * along;
        f.b = handed * cross(n, f.t);
        f.valid = true;
        return f;
    }

    Vec3 mapped_normal(const TangentFrame& frame, Colour texel, Real scale) {
        if (!frame.valid) {
            return frame.n;
        }
        const Real x = (2.0 * texel.x - 1.0) * scale, y = (2.0 * texel.y - 1.0) * scale,
                   z = 2.0 * texel.z - 1.0;
        if (x == 0.0 && y == 0.0) {
            return z > 0.0 ? frame.n : z < 0.0 ? -frame.n : frame.n;
        }
        const Vec3 v = x * frame.t + y * frame.b + z * frame.n;
        const Real l2 = dot(v, v);
        return l2 > 0.0 ? (1.0 / std::sqrt(l2)) * v : frame.n;
    }

}  // namespace bolt
