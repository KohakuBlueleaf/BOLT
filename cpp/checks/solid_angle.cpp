// Check: next-event points uniform in the solid angle (docs/implementation.md 7). For
// triangles and points in front of them, some within 1e-3 of the triangle: the mapped
// points lie in the triangle (barycentric coordinates >= -1e-12), and the mean of
// cos x solid angle over the unit square equals the projected solid angle of the
// triangle by its closed form (Lambert: half the sum over the edges of the angle the
// edge subtends times the normal's component on the edge's plane) within 4 standard
// errors.
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "bolt/cells/primitive.hpp"
#include "bolt/core/keyed.hpp"

using namespace bolt;

namespace {

    // The projected solid angle of triangle p seen from x on the plane of normal m (the
    // triangle wholly above that plane).
    double lambert(const std::array<Vec3, 3>& p, Vec3 x, Vec3 m) {
        double sum = 0.0;
        for (int i = 0; i < 3; ++i) {
            const Vec3 a = p[i] - x, b = p[(i + 1) % 3] - x;
            const Vec3 c = cross(a, b);
            sum += std::atan2(length(c), dot(a, b)) * dot(m, normalize(c));
        }
        return 0.5 * std::abs(sum);
    }

}  // namespace

int main() {
    double worst_z = 0.0, worst_out = 0.0;
    int cases = 0, compared = 0;
    for (int k = 0; k < 120; ++k) {
        auto r = [&](int j) { return 2.0 * keyed_uniform(k, j, 0, 1) - 1.0; };
        const std::array<Vec3, 3> p{Vec3{r(0), r(1), r(2)}, Vec3{r(3), r(4), r(5)},
                                    Vec3{r(6), r(7), r(8)}};
        Vec3 x{3.0 * r(9), 3.0 * r(10), 3.0 * r(11)};
        const Vec3 n = cross(p[1] - p[0], p[2] - p[0]);
        if (k % 4 == 0) {
            // Near the triangle, near an edge.
            x = p[0] + 1e-3 * normalize(n) + 0.3 * (p[1] - p[0]);
        }
        const Vec3 m = normalize(Vec3{r(12), r(13), r(14)});
        Vec3 point;
        double omega;
        if (!triangle_point_seen(p, x, {0.3, 0.6}, &point, &omega)) {
            continue;
        }
        ++cases;
        const int samples = 100000;
        double sum = 0.0, sq = 0.0;
        for (int i = 0; i < samples; ++i) {
            const Vec2 u{keyed_uniform(k, i, 1, 2), keyed_uniform(k, i, 1, 3)};
            triangle_point_seen(p, x, u, &point, &omega);
            const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0], q = point - p[0];
            const double d = dot(n, n);
            const double b1 = dot(cross(q, e2), n) / d, b2 = dot(cross(e1, q), n) / d;
            worst_out = std::max({worst_out, -b1, -b2, b1 + b2 - 1.0});
            const double c = std::max(0.0, dot(m, normalize(point - x)));
            sum += c * omega;
            sq += c * omega * c * omega;
        }
        bool above = true;
        for (const Vec3& v : p) {
            above = above && dot(m, v - x) > 0.0;
        }
        if (above) {
            ++compared;
            const double mean = sum / samples;
            const double se = std::sqrt((sq / samples - mean * mean) / samples);
            worst_z = std::max(worst_z, std::abs(mean - lambert(p, x, m)) / se);
        }
    }
    const bool ok = worst_z < 4.0 && worst_out <= 1e-12 && compared > 10;
    std::printf(
        "triangles %d (compared with the closed form %d): largest |z| %.2f, "
        "largest distance outside the triangle (barycentric) %.2e  %s\n",
        cases, compared, worst_z, worst_out, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
