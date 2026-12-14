#pragma once

#include <cmath>
#include <limits>
#include <optional>

#include "bolt/core/vec.hpp"

namespace bolt {
    // Coordinates for a containment or coverage test. Unlike texture sampling,
    // a segment has no triangular interior. The error of a cross component
    // is bounded by 3 eps |u||v|; 6 eps bounds the three together. Forming
    // the determinant of the normal equations instead loses the squared sine.
    inline std::optional<Vec2> triangle_coordinates(Vec3 u, Vec3 v, Vec3 r) {
        const Vec3 n = cross(u, v);
        const Real nn = dot(n, n), eps = std::numeric_limits<Real>::epsilon();
        if (!(nn > 36.0 * eps * eps * dot(u, u) * dot(v, v))) {
            return std::nullopt;
        }
        const Vec2 b{dot(cross(r, v), n) / nn, dot(cross(u, r), n) / nn};
        if (!std::isfinite(b.x) || !std::isfinite(b.y)) {
            return std::nullopt;
        }
        return b;
    }
}  // namespace bolt
