// Check: the normal map's function (docs/implementation.md 13.7) as pure functions.
// (1) A flat map (the texel x = y = 0.5, z = 1) gives the normal before the map, bit for bit,
//     at every scale; the texel of a chosen unit vector gives that vector in the frame
//     (scale 1) and the vector with x and y times the scale, renormalised, otherwise; the
//     result is unit for every texel and scale.
// (2) The frame: orthonormal for random triangles, texture coordinates and normals; for a
//     triangle in a plane with u along x and v against y it is (+x, +y, +z) exactly, mirrored
//     in u it keeps b up (the handedness is the coordinates'); vertex tangents are used where
//     the mesh gives them (the sign of w turns b).
// (3) The degenerate cases: texture coordinates that span nothing, a tangent along the
//     normal, the zero texel: the normal before the map; a map that points the normal down
//     (x = y = 0, z < 0) gives its opposite.
// Arguments: none.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "bolt/core/numerics.hpp"
#include "bolt/material/normal_map.hpp"

using namespace bolt;

namespace {

    int failures = 0;
    void expect(bool ok, const std::string& what) {
        std::printf("  %-100s %s\n", what.c_str(), ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

    bool same(Vec3 a, Vec3 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z;
    }
    Real distance(Vec3 a, Vec3 b) {
        return length(a - b);
    }

    std::mt19937_64 rng(12345);
    Real uniform(Real lo, Real hi) {
        return lo + (hi - lo) * std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    }
    Vec3 unit_vector() {
        for (;;) {
            const Vec3 v{uniform(-1, 1), uniform(-1, 1), uniform(-1, 1)};
            const Real l = length(v);
            if (l > 0.1 && l < 1.0) {
                return (1.0 / l) * v;
            }
        }
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    constexpr Real ROUNDING = 1e-13;

    // Random frames.
    constexpr int N = 2000;
    bool flat_ok = true, tilt_ok = true, scaled_ok = true, unit_ok = true, frame_ok = true,
         mirror_ok = true;
    Real worst_tilt = 0.0, worst_scaled = 0.0, worst_unit = 0.0, worst_frame = 0.0;
    int valid = 0;
    for (int k = 0; k < N; ++k) {
        const std::array<Vec3, 3> p{Vec3{uniform(-2, 2), uniform(-2, 2), uniform(-2, 2)},
                                    Vec3{uniform(-2, 2), uniform(-2, 2), uniform(-2, 2)},
                                    Vec3{uniform(-2, 2), uniform(-2, 2), uniform(-2, 2)}};
        const std::array<Vec2, 3> uv{Vec2{uniform(0, 1), uniform(0, 1)},
                                     Vec2{uniform(0, 1), uniform(0, 1)},
                                     Vec2{uniform(0, 1), uniform(0, 1)}};
        const Vec3 n = unit_vector();
        const TangentFrame f = tangent_frame(n, {}, 1.0, p, uv);
        if (!f.valid) {
            continue;
        }
        ++valid;
        worst_frame = std::max({worst_frame, std::abs(length(f.t) - 1.0), std::abs(length(f.b) - 1.0),
                                std::abs(dot(f.t, f.n)), std::abs(dot(f.b, f.n)),
                                std::abs(dot(f.t, f.b))});
        // The handedness is the coordinates': b follows the direction of falling v.
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0];
        const Vec2 d1 = uv[1] - uv[0], d2 = uv[2] - uv[0];
        const Real det = d1.x * d2.y - d2.x * d1.y;
        const Vec3 up = (-1.0 / det) * (-d2.x * e1 + d1.x * e2);
        const Vec3 across = up - dot(up, n) * n;
        if (dot(across, across) > 1e-6 * dot(up, up)) {
            mirror_ok = mirror_ok && dot(f.b, across) > 0.0;
        }
        for (const Real scale : {0.0, 0.3, 1.0, 5.0}) {
            flat_ok = flat_ok && same(mapped_normal(f, {0.5, 0.5, 1.0}, scale), n);
        }
        const Vec3 v = unit_vector();
        const Colour texel{0.5 * (v.x + 1.0), 0.5 * (v.y + 1.0), 0.5 * (v.z + 1.0)};
        const Vec3 got = mapped_normal(f, texel, 1.0);
        const Vec3 want = v.x * f.t + v.y * f.b + v.z * f.n;
        worst_tilt = std::max(worst_tilt, distance(got, want));
        for (const Real scale : {0.25, 2.0}) {
            const Vec3 s = mapped_normal(f, texel, scale);
            const Vec3 w = scale * v.x * f.t + scale * v.y * f.b + v.z * f.n;
            worst_scaled = std::max(worst_scaled, distance(s, (1.0 / length(w)) * w));
            worst_unit = std::max(worst_unit, std::abs(length(s) - 1.0));
        }
        worst_unit = std::max(worst_unit, std::abs(length(got) - 1.0));
    }
    tilt_ok = worst_tilt <= ROUNDING;
    scaled_ok = worst_scaled <= ROUNDING;
    unit_ok = worst_unit <= ROUNDING;
    frame_ok = worst_frame <= ROUNDING;
    std::printf("%d of %d random triangles gave a frame\n", valid, N);
    expect(flat_ok, "a flat map (0.5, 0.5, 1) gives the normal before the map, bit for bit, at four scales");
    std::printf("  worst |mapped - exact| %.2e (scale 1), %.2e (scales 0.25, 2); worst |length - 1| %.2e\n",
                static_cast<double>(worst_tilt), static_cast<double>(worst_scaled),
                static_cast<double>(worst_unit));
    expect(tilt_ok, "the texel of a unit vector gives that vector in the frame (scale 1)");
    expect(scaled_ok, "the scale multiplies x and y before the renormalisation");
    expect(unit_ok, "the mapped normal is unit");
    std::printf("  worst frame defect (unit, orthogonal) %.2e\n", static_cast<double>(worst_frame));
    expect(frame_ok, "the derived frame is orthonormal");
    expect(mirror_ok, "b follows the direction of falling v (the coordinates' handedness)");

    // A plane: u along x, v against y.
    {
        const std::array<Vec3, 3> p{Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}};
        const Vec3 z{0, 0, 1};
        const TangentFrame a = tangent_frame(z, {}, 1.0, p, {Vec2{0, 0}, Vec2{1, 0}, Vec2{0, -1}});
        expect(a.valid && distance(a.t, {1, 0, 0}) < ROUNDING && distance(a.b, {0, 1, 0}) < ROUNDING,
               "u along x and v against y: (t, b, n) = (+x, +y, +z)");
        const TangentFrame m = tangent_frame(z, {}, 1.0, p, {Vec2{0, 0}, Vec2{-1, 0}, Vec2{0, -1}});
        expect(m.valid && distance(m.t, {-1, 0, 0}) < ROUNDING && distance(m.b, {0, 1, 0}) < ROUNDING,
               "mirrored in u: t turns, b stays up (the handedness is the coordinates')");
        const Vec3 tilted = mapped_normal(a, {0.5 * (0.6 + 1.0), 0.5, 0.5 * (0.8 + 1.0)}, 1.0);
        expect(distance(tilted, {0.6, 0.0, 0.8}) < ROUNDING, "the texel of (0.6, 0, 0.8) tilts the normal toward +x by 36.87 degrees");
        // Vertex tangents.
        const TangentFrame vt = tangent_frame(z, {1, 0, 0}, 1.0, p, {Vec2{0, 0}, Vec2{0, 0}, Vec2{0, 0}});
        const TangentFrame vn = tangent_frame(z, {1, 0, 0}, -1.0, p, {Vec2{0, 0}, Vec2{0, 0}, Vec2{0, 0}});
        expect(vt.valid && vn.valid && distance(vt.b, {0, 1, 0}) < ROUNDING &&
                   distance(vn.b, {0, -1, 0}) < ROUNDING,
               "a vertex tangent is used where given (the coordinates may be degenerate); w < 0 turns b");
        const TangentFrame skew = tangent_frame(z, {1, 0, 0.5}, 1.0, p, {});
        expect(skew.valid && distance(skew.t, {1, 0, 0}) < ROUNDING, "a vertex tangent is made orthogonal to the normal");
    }

    // The degenerate cases.
    {
        const std::array<Vec3, 3> p{Vec3{0, 0, 0}, Vec3{1, 0, 0}, Vec3{0, 1, 0}};
        const Vec3 z{0, 0, 1};
        const TangentFrame none = tangent_frame(z, {}, 1.0, p, {Vec2{0.3, 0.3}, Vec2{0.3, 0.3}, Vec2{0.3, 0.3}});
        const TangentFrame line = tangent_frame(z, {}, 1.0, p, {Vec2{0, 0}, Vec2{1, 1}, Vec2{2, 2}});
        const TangentFrame along = tangent_frame(z, {0, 0, 2}, 1.0, p, {});
        expect(!none.valid && !line.valid && !along.valid,
               "texture coordinates that span nothing, and a tangent along the normal, give no frame");
        expect(same(mapped_normal(none, {0.9, 0.1, 0.7}, 1.0), z),
               "no frame: the normal before the map, whatever the texel");
        const TangentFrame ok = tangent_frame(z, {}, 1.0, p, {Vec2{0, 0}, Vec2{1, 0}, Vec2{0, -1}});
        expect(same(mapped_normal(ok, {0.5, 0.5, 0.5}, 1.0), z), "the zero texel: the normal before the map");
        expect(same(mapped_normal(ok, {0.5, 0.5, 0.0}, 1.0), {-0.0, -0.0, -1.0}) ||
                   distance(mapped_normal(ok, {0.5, 0.5, 0.0}, 1.0), {0, 0, -1}) == 0.0,
               "x = y = 0, z < 0: the opposite normal");
        expect(same(mapped_normal(ok, {1.0, 0.5, 1.0}, 0.0), z), "scale 0: the normal before the map");
    }
    std::printf("%s\n", failures == 0 ? "all checks passed" : "CHECKS FAILED");
    return failures == 0 ? 0 : 1;
}
