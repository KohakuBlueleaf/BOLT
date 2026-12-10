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
    // A face's own squares: a direction and its reverse are in mirrored squares; a direction
    // made from a square point falls back in that square, out of the cell and into it.
    int mirrored = 0, back = 0, faces = 0;
    const Frame own{normalize(Vec3{1, 1, 0}), normalize(Vec3{-1, 1, 0}), Vec3{0, 0, 1}};
    for (int k = 0; k < 36; ++k) {
        for (int a = 0; a < 5; ++a) {
            for (int b = 0; b < 5; ++b) {
                const Vec2 s{(k % 6 + (a + 0.5) / 5) / 6.0, (k / 6 + (b + 0.5) / 5) / 6.0};
                for (const bool out : {true, false}) {
                    const Vec3 w = face_square_direction(own, s, out);
                    faces += 1;
                    back += face_square_of(own, w, 6) == k ? 1 : 0;
                    mirrored += face_square_of(own, -w, 6) == reversed_square(k, 6) ? 1 : 0;
                }
            }
        }
    }
    std::printf("own squares: back %d / %d  mirrored %d / %d\n", back, faces, mirrored, faces);
    if (back != faces || mirrored != faces) {
        bad += 1;
    }
    std::printf("round trip %.3e  jacobian %.3e  one square both sides %d / %d  bad %d\n",
                worst_round, worst_mu, same, total, bad);
    return (worst_round < 1e-12 && worst_mu < 1e-6 && same == total && bad == 0) ? 0 : 1;
}
