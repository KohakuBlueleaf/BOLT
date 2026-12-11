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
    }

}  // namespace handmade_check
