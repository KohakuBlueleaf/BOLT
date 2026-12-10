// A plane with its own affine coordinates (s, t): X = origin + s eu + t ev.
#pragma once

#include "bolt/core/vec.hpp"

namespace bolt {

    // eu, ev orthogonal, not necessarily unit.
    struct PlaneCoords {
        Vec3 origin, eu, ev;
        Vec2 coords(Vec3 x) const {
            const Vec3 r = x - origin;
            return {dot(r, eu) / dot(eu, eu), dot(r, ev) / dot(ev, ev)};
        }
        Vec3 point(Vec2 st) const { return origin + st.x * eu + st.y * ev; }
        Vec3 unit_normal() const { return normalize(cross(eu, ev)); }
    };

}  // namespace bolt
