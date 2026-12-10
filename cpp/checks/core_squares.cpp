// Check: the square map is a bijection with constant Jacobian, and a ray names one square on
// both sides of a plane.
#include <cstdio>

#include "bolt/core/squares.hpp"

using namespace bolt;

int main() {
    int bad = 0;
    double worst_round = 0.0, worst_mu = 0.0;
    const int n = 257;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const Vec2 s{(i + 0.37) / n, (j + 0.61) / n};
            const Vec2 back = disc_to_square(square_to_disc(s));
            worst_round = std::max({worst_round, std::fabs(back.x - s.x), std::fabs(back.y - s.y)});
        }
    }
    // mu of each of K x K squares by a midpoint rule of the disc's area element: the map's
    // Jacobian is pi (area of the disc over the area of the square) everywhere.
    const double h = 1e-5;
    for (int i = 1; i < 16; ++i) {
        for (int j = 1; j < 16; ++j) {
            const Vec2 s{(i + 0.23) / 16.0, (j + 0.71) / 16.0};
            const Vec2 a = square_to_disc({s.x + h, s.y}) - square_to_disc({s.x - h, s.y});
            const Vec2 b = square_to_disc({s.x, s.y + h}) - square_to_disc({s.x, s.y - h});
            const double jac = std::fabs(cross(a, b)) / (4.0 * h * h);
            worst_mu = std::max(worst_mu, std::fabs(jac - PI) / PI);
        }
    }
    const Vec3 normals[4] = {{0, 0, 1}, {0, 1, 0}, normalize({1, 2, 3}), normalize({-3, 1, -2})};
    int same = 0, total = 0;
    for (const Vec3 nrm : normals) {
        const Frame f = plane_frame(nrm);
        for (int i = 0; i < 64; ++i) {
            for (int j = 0; j < 64; ++j) {
                const Vec3 w = square_direction(f, {(i + 0.5) / 64, (j + 0.5) / 64});
                total += 1;
                same += square_of(nrm, w, 8) == square_of(-nrm, w, 8) ? 1 : 0;
                const Vec2 s = direction_square_point(f, w);
                if (std::fabs(s.x - (i + 0.5) / 64) > 1e-12 || std::fabs(s.y - (j + 0.5) / 64) > 1e-12) {
                    bad += 1;
                }
            }
        }
    }
    std::printf("round trip %.3e  jacobian %.3e  one square both sides %d / %d  bad %d\n",
                worst_round, worst_mu, same, total, bad);
    return (worst_round < 1e-12 && worst_mu < 1e-6 && same == total && bad == 0) ? 0 : 1;
}
