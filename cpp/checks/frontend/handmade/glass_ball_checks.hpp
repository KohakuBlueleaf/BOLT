// Check of check_handmade: the glass ball.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_glass_ball(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;

        // --- the glass ball ---
        std::printf("the glass ball\n");
        {
            const Vec3 half3{1.0, 1.0, 1.0};
            const Real r = 0.5, nu = 1.5;
            HandmadeCell glass = glass_ball(half3, 3, 4, r, nu);
            check_legal("glass ball (index 1.5, radius 0.5 in a box of half-side 1)",
                        glass, build);
            const Real tol = numerics().check_legal_round;
            // Normal incidence along the axis: F = ((nu - 1) / (nu + 1))^2, the exit
            // straight through.
            Line l = entering(glass, 4, {0.5, 0.5}, {0.0, 0.0, 1.0});
            Collect row;
            const Answer a = glass.cell.rays.answer(l, row);
            const Real F = std::pow((nu - 1.0) / (nu + 1.0), 2.0);
            const LineDraw refl = glass.cell.rays.line(a.handle, 0, {0.5, 0.5});
            const LineDraw out = glass.cell.rays.line(a.handle, 1, {0.0, 0.5});
            const LineDraw smooth = glass.cell.rays.line(a.handle, 2, {0.5, 0.5});
            const int H = static_cast<int>(
                std::ceil(std::log(numerics().sharp_chain_cut_weight) / std::log(F)));
            const Real total = (1.0 - F) * (1.0 - std::pow(F, Real(H)));
            expect(a.kind == Answer::Kind::EVENT && a.lines == 2 && row.rows.empty() &&
                       near(a.distance, 1.0 - r, tol),
                   "a line at the sphere: an EVENT at the surface, an empty row, n = 2 "
                   "lines");
            expect(near(refl.weight.x, F, tol) && near(refl.direction.z, -1.0, tol) &&
                       near(out.weight.x, total, tol) &&
                       near(out.direction.z, 1.0, tol) && near(out.origin.z, r, tol) &&
                       smooth.weight.x == 0.0,
                   "normal incidence: reflected weight F = 0.04 back, exit (1 - F)(1 - "
                   "F^H) straight through");
            // The balance: reflected + transmitted + the cut tail = 1 (the tail (1 - F)
            // F^H is below the chain's cut); the deviation of the first exit at oblique
            // incidence is 2 (theta_i - theta_t) (Snell twice).
            const Vec3 d = normalize(Vec3{0.3, 0.0, 1.0});
            Line lo = entering(glass, 4, {0.45, 0.5}, d);
            const Answer ao = glass.cell.rays.answer(lo, row);
            const LineDraw o1 = glass.cell.rays.line(ao.handle, 1, {0.0, 0.5});
            const Vec3 n = (1.0 / r) * ao.point;
            const Real ci = -dot(d, n), st = std::sqrt(1.0 - ci * ci) / nu;
            const Real dev = 2.0 * (std::acos(ci) - std::asin(st));
            const Real Fo = glass.cell.rays.line(ao.handle, 0, {0.5, 0.5}).weight.x;
            std::printf("  oblique: F %.5f, first exit deviation %.6f (2 (ti - tt) = "
                        "%.6f), balance 1 - (R + T) = %.3e\n",
                        Fo, std::acos(dot(d, o1.direction)), dev,
                        1.0 - Fo - o1.weight.x);
            expect(
                ao.kind == Answer::Kind::EVENT &&
                    near(std::acos(dot(d, o1.direction)), dev, tol) &&
                    near(length(o1.origin), r, tol) &&
                    1.0 - Fo - o1.weight.x <= numerics().sharp_chain_cut_weight &&
                    1.0 - Fo - o1.weight.x >= 0.0,
                "oblique: the first exit deviates by 2 (theta_i - theta_t); R + T = 1 "
                "up to the chain's cut");
            LineSegment through{{0.0, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
            LineSegment beside{{0.9, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
            const auto vis = [&](Vec3 from, Vec3 to) {
                LineSegment g;
                g.origin = from;
                g.direction = normalize(to - from);
                g.length = length(to - from);
                return glass.cell.rays.transmit(g).x;
            };
            expect(glass.cell.rays.transmit(through).x == 0.0 &&
                       glass.cell.rays.transmit(beside).x == 1.0 &&
                       vis({0.0, 0.0, -1.0}, {0.0, 0.0, -r}) == 1.0 &&
                       vis({0.0, 0.0, -1.0}, {0.0, 0.0, 0.0}) == 0.0 &&
                       vis({0.0, 0.0, -r}, {0.0, 0.0, -1.0}) == 1.0 &&
                       vis({0.0, 0.0, -r}, {0.0, 0.0, 0.0}) == 0.0,
                   "transmit: through the ball or into it 0; beside it, ending on it, "
                   "leaving it 1");
        }

        // The chain inside the ball is closed form (no iterated rounding): every
        // returned line is a unit direction from a point on the sphere with a finite
        // weight, for lines over the whole ball including grazing ones, and for the
        // line that was found to come back with a direction of length 1592.
        {
            const Real tol = numerics().check_legal_round;
            const Real radius = 0.45;
            HandmadeCell ball = glass_ball({1.0, 1.0, 1.0}, 3, 4, radius, 1.5);
            long lines = 0, events = 0, grazing = 0;
            Real worst_length = 0.0, worst_sphere = 0.0, least_cosine = 1.0,
                 heaviest = 0.0;
            bool finite = true;
            Collect row;
            for (int k = 0; k < 100000; ++k) {
                const Real z = 1.0 - 2.0 * keyed_uniform(31, k, 0, 1);
                const Real az = 2.0 * PI * keyed_uniform(31, k, 0, 2);
                const Real rho = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
                const Vec3 n{rho * std::cos(az), rho * std::sin(az), z};
                // The cosine of incidence: half of the lines log-uniform down to 1e-4
                // (grazing), half uniform.
                const Real r = keyed_uniform(31, k, 0, 3);
                const Real c = k % 2 == 0 ? std::pow(Real(10.0), -4.0 * r) : r;
                const Real psi = 2.0 * PI * keyed_uniform(31, k, 0, 4);
                const Vec3 e1 = normalize(
                    cross(std::abs(n.x) < 0.5 ? Vec3{1, 0, 0} : Vec3{0, 1, 0}, n));
                const Vec3 e2 = cross(n, e1);
                const Real sn = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
                const Vec3 d =
                    (-c) * n + (sn * std::cos(psi)) * e1 + (sn * std::sin(psi)) * e2;
                Line l;
                l.start = Line::Start::INSIDE;
                l.origin = radius * n - 0.3 * d;
                l.direction = d;
                ++lines;
                const Answer a = ball.cell.rays.answer(l, row);
                if (a.kind != Answer::Kind::EVENT) {
                    continue;
                }
                ++events;
                grazing += c < 0.01 ? 1 : 0;
                least_cosine = std::min(least_cosine, c);
                for (int i = 0; i <= 2; ++i) {
                    for (const Real u :
                         {Real(0.0), keyed_uniform(31, k, 1, 5), Real(1.0) - tol}) {
                        const LineDraw dr = ball.cell.rays.line(a.handle, i, {u, 0.5});
                        worst_length = std::max(worst_length,
                                                std::abs(length(dr.direction) - 1.0));
                        worst_sphere =
                            std::max(worst_sphere,
                                     std::abs(length(dr.origin) - radius) / radius);
                        heaviest =
                            std::max(heaviest,
                                     std::max({dr.weight.x, dr.weight.y, dr.weight.z}));
                        finite = finite && std::isfinite(dr.weight.x) &&
                                 std::isfinite(dr.direction.x) &&
                                 std::isfinite(dr.direction.y) &&
                                 std::isfinite(dr.direction.z) && dr.weight.x >= 0.0;
                    }
                }
            }
            std::printf("  %ld lines, %ld meet the ball (%ld of them grazing, cosine "
                        "below 0.01, the least "
                        "%.2e); worst | |direction| - 1 | %.2e, worst |origin| off the "
                        "sphere %.2e (relative), "
                        "heaviest weight %.4f\n",
                        lines, events, grazing, least_cosine, worst_length,
                        worst_sphere, heaviest);
            expect(events == lines && finite && worst_length <= tol &&
                       worst_sphere <= tol && heaviest <= 1.0 + tol,
                   "10^5 lines over the ball, grazing included: every line is a unit "
                   "direction from "
                   "the sphere with a finite weight");
            // The line of the report: entering face 2 at a grazing angle of a ball of
            // radius 0.45 in a box of half 0.5; its exit line was a direction of length
            // 1592.57.
            HandmadeCell small = glass_ball({0.5, 0.5, 0.5}, 3, 4, 0.45, 1.5);
            Line rl = entering(
                small, 2, {0.57382140048364305, 0.88268441477598714},
                {-0.42823213049236403, 0.65698272182327222, 0.62047638604515476});
            const Answer ra = small.cell.rays.answer(rl, row);
            Real worst = 0.0;
            for (const Real u :
                 {Real(0.0), Real(0.3), Real(0.9), Real(0.999999), Real(1.0) - tol}) {
                const LineDraw dr = small.cell.rays.line(ra.handle, 1, {u, 0.5});
                worst = std::max(worst, std::abs(length(dr.direction) - 1.0));
            }
            std::printf("  the reported line: %s, worst | |direction| - 1 | over the "
                        "exits %.2e\n",
                        ra.kind == Answer::Kind::EVENT ? "meets the ball"
                                                       : "misses the ball",
                        worst);
            expect(ra.kind == Answer::Kind::EVENT && worst <= tol,
                   "the line that returned a direction of length 1592.57 now returns "
                   "unit directions");
        }
    }

}  // namespace handmade_check
