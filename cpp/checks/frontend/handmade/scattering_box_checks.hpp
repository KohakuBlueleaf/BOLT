// Check of check_handmade: the scattering box.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_scattering_box(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;

        // --- the scattering box ---
        std::printf("the scattering box\n");
        {
            const Real sigma = 0.8;
            const Colour alb{0.9, 0.8, 0.7};
            HandmadeCell sc = scattering_box({1.0, 1.0, 1.0}, 3, 4, sigma, alb);
            check_legal("scattering box (sigma 0.8, albedo 0.9/0.8/0.7)", sc, build);
            // A line along the axis crosses 2 of the medium: the fraction that passes
            // without an event is exp(-2 sigma) (the sampling is the transmittance);
            // transmit says the same.
            int passed = 0;
            const int lines = 20000;
            Collect row;
            for (int k = 0; k < lines; ++k) {
                Line l = entering(sc, 4, {0.5, 0.5}, {0.0, 0.0, 1.0});
                l.key = mix64(1234 + static_cast<std::uint64_t>(k));
                passed +=
                    sc.cell.rays.answer(l, row).kind == Answer::Kind::PASS ? 1 : 0;
            }
            const Real p = std::exp(-2.0 * sigma);
            const Real se = std::sqrt(p * (1.0 - p) / lines);
            std::printf(
                "  passed without an event %.5f, exp(-2 sigma) %.5f (se %.5f)\n",
                static_cast<Real>(passed) / lines, p, se);
            LineSegment seg{{0.0, 0.0, -1.0}, {0.0, 0.0, 1.0}, 2.0, -1, {}};
            expect(
                std::abs(static_cast<Real>(passed) / lines - p) < 6.0 * se &&
                    near(sc.cell.rays.transmit(seg).x, p, numerics().check_legal_round),
                "the line that passes is the transmittance exp(-sigma length); "
                "transmit "
                "agrees");
            // transmit is given the WHOLE connection, however far outside the box it
            // starts or ends: only the part inside scatters.
            const auto T = [&](Vec3 from, Vec3 to) {
                LineSegment g;
                g.origin = from;
                g.direction = normalize(to - from);
                g.length = length(to - from);
                return sc.cell.rays.transmit(g).x;
            };
            LineSegment infinite{{0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, 0.0, -1, {}};
            infinite.length = std::numeric_limits<Real>::infinity();
            const Real tol = numerics().check_legal_round;
            expect(near(T({0.0, 0.0, -5.0}, {0.0, 0.0, 5.0}), std::exp(-2.0 * sigma),
                        tol) &&
                       near(T({0.0, 0.0, -5.0}, {0.0, 0.0, 0.5}),
                            std::exp(-1.5 * sigma), tol) &&
                       near(T({0.0, 0.0, 0.0}, {0.0, 0.0, 5.0}), std::exp(-1.0 * sigma),
                            tol) &&
                       near(sc.cell.rays.transmit(infinite).x, std::exp(-sigma), tol) &&
                       T({5.0, 0.0, -5.0}, {5.0, 0.0, 5.0}) == 1.0 &&
                       T({0.0, 0.0, 1.0}, {0.0, 0.0, 5.0}) == 1.0,
                   "transmit of a whole connection: through the box exp(-sigma chord), "
                   "ending "
                   "inside the part inside, missing it or only touching it 1");
            // A line starting inside: an event, an empty row, no line of its own, the
            // isotropic draw.
            Line in;
            in.start = Line::Start::INSIDE;
            in.origin = {0.1, 0.2, 0.3};
            in.direction = {0.0, 0.0, 1.0};
            int events = 0;
            Answer ev;
            for (int k = 0; k < 64 && events == 0; ++k) {
                in.key = mix64(99 + static_cast<std::uint64_t>(k));
                ev = sc.cell.rays.answer(in, row);
                events += ev.kind == Answer::Kind::EVENT ? 1 : 0;
            }
            const LineDraw dr = sc.cell.rays.line(ev.handle, 0, {0.3, 0.8});
            expect(
                events == 1 && ev.lines == 0 && row.rows.empty() &&
                    near(dr.weight, alb, numerics().check_legal_round) &&
                    near(dr.density, 1.0 / (4.0 * PI), numerics().check_legal_round) &&
                    dr.origin.x == ev.point.x,
                "a line that starts inside meets an EVENT at a point, empty row, n = "
                "0, "
                "isotropic draw weight a");
        }
    }

}  // namespace handmade_check
