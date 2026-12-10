// Vectors of two and three reals.
#pragma once

#include <cmath>

#include "bolt/core/real.hpp"

namespace bolt {

    struct Vec2 {
        Real x = 0.0, y = 0.0;
    };

    struct Vec3 {
        Real x = 0.0, y = 0.0, z = 0.0;
        Real operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
    };

    inline Vec2 operator+(Vec2 a, Vec2 b) {
        return {a.x + b.x, a.y + b.y};
    }
    inline Vec2 operator-(Vec2 a, Vec2 b) {
        return {a.x - b.x, a.y - b.y};
    }
    inline Vec2 operator*(Real s, Vec2 a) {
        return {s * a.x, s * a.y};
    }
    inline Real dot(Vec2 a, Vec2 b) {
        return a.x * b.x + a.y * b.y;
    }
    // The z component of the cross product: twice the signed area of (0, a, b).
    inline Real cross(Vec2 a, Vec2 b) {
        return a.x * b.y - a.y * b.x;
    }

    inline Vec3 operator+(Vec3 a, Vec3 b) {
        return {a.x + b.x, a.y + b.y, a.z + b.z};
    }
    inline Vec3 operator-(Vec3 a, Vec3 b) {
        return {a.x - b.x, a.y - b.y, a.z - b.z};
    }
    inline Vec3 operator-(Vec3 a) {
        return {-a.x, -a.y, -a.z};
    }
    inline Vec3 operator*(Real s, Vec3 a) {
        return {s * a.x, s * a.y, s * a.z};
    }
    inline Vec3 operator*(Vec3 a, Vec3 b) {
        return {a.x * b.x, a.y * b.y, a.z * b.z};
    }
    inline Real dot(Vec3 a, Vec3 b) {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    inline Vec3 cross(Vec3 a, Vec3 b) {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    }
    inline Real length(Vec3 a) {
        return std::sqrt(dot(a, a));
    }
    inline Vec3 normalize(Vec3 a) {
        return (1.0 / length(a)) * a;
    }

}  // namespace bolt
