// The frame of a plane (docs/implementation.md 3.1): two tangents that depend on the unit
// vector alone.
#pragma once

#include "bolt/core/vec.hpp"

namespace bolt {

    struct Frame {
        Vec3 t1, t2, m;
    };

    // The frame of the unit vector m: t1 from the world axis least along m, t2 = m x t1.
    inline Frame plane_frame(Vec3 m) {
        const double ax = std::fabs(m.x), ay = std::fabs(m.y), az = std::fabs(m.z);
        Vec3 a{1.0, 0.0, 0.0};
        if (ay < ax && ay <= az) {
            a = {0.0, 1.0, 0.0};
        } else if (az < ax && az < ay) {
            a = {0.0, 0.0, 1.0};
        }
        const Vec3 t1 = normalize(a - dot(a, m) * m);
        return {t1, cross(m, t1), m};
    }

    // The frame in which a direction w crossing a plane of normal n (either sign) is measured:
    // the frame of the one of n, -n that w has a positive component along.
    inline Frame crossing_frame(Vec3 n, Vec3 w) {
        return plane_frame(dot(w, n) > 0.0 ? n : -n);
    }

}  // namespace bolt
