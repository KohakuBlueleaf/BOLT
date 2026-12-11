// Check of check_handmade: the empty space.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_empty_space(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;

        // --- the empty space ---
        std::printf("the empty space\n");
        {
            const Vec3 centre{0.5, 0.0, 1.0};
            const Real radius = 3.0;
            const Colour Le{0.5, 0.4, 0.3};
            const PointLight pl{{1.0, 2.0, 3.0}, {4.0, 8.0, 16.0}};
            HandmadeCell space = empty_space(centre, radius, pl, Le);
            HandmadeCell dark = empty_space(centre, radius, std::nullopt, std::nullopt);
            check_legal("empty space (point light and environment)", space, build);
            check_legal("empty space (nothing)", dark, build);
            expect(!space.cell.geometry.has_region() &&
                       space.cell.abilities.has(Ability::EMPTY) &&
                       space.entries.in_count() == 0,
                   "no region: no face, no entries; the ability EMPTY");
            Line l;
            l.start = Line::Start::INSIDE;
            l.origin = {0.0, 0.0, 0.0};
            l.direction = {0.0, 0.0, 1.0};
            l.weight = {1.0, 2.0, 4.0};
            Collect none;
            const Answer a = space.cell.rays.answer(l, none);
            const Answer b = dark.cell.rays.answer(l, none);
            expect(
                a.kind == Answer::Kind::EMIT && std::isinf(a.distance) &&
                    near(a.radiance, l.weight * Le, numerics().check_legal_round) &&
                    near(a.density, 1.0 / (4.0 * PI), numerics().check_legal_round) &&
                    b.kind == Answer::Kind::ENDED,
                "a line at the sink finds the environment (Le x weight), or ends with "
                "none");
            // The source: the lines' weights sum to the powers; the environment's lines
            // enter the bounding sphere (on it, inward); the point light's start at its
            // place.
            const int of = 64;
            Colour total{}, env{}, pt{};
            bool geometry = true;
            for (int k = 0; k < of; ++k) {
                const Line e = space.cell.source.emit(
                    k, of, {keyed_uniform(5, k, 0, 1), keyed_uniform(5, k, 0, 2)},
                    {keyed_uniform(5, k, 0, 3), keyed_uniform(5, k, 0, 4)});
                total = total + e.weight;
                if (k < of / 2) {
                    pt = pt + e.weight;
                    geometry = geometry && near(e.origin.x, pl.position.x,
                                                numerics().check_legal_round);
                } else {
                    env = env + e.weight;
                    const Vec3 out = e.origin - centre;
                    geometry =
                        geometry &&
                        near(length(out), radius, numerics().check_legal_round) &&
                        dot(e.direction, out) < 0.0;
                }
            }
            const Colour power_point = (4.0 * PI) * pl.intensity;
            const Colour power_env = (PI * 4.0 * PI * radius * radius) * Le;
            expect(geometry && near(pt, power_point, numerics().check_legal_round) &&
                       near(env, power_env, numerics().check_legal_round) &&
                       near(space.cell.source.bounds.power, power_point + power_env,
                            numerics().check_legal_round),
                   "emit: the point light's power 4 pi I and the environment's pi 4 pi "
                   "R^2 "
                   "L in all");
            const Vec3 x{0.0, 0.0, 0.0};
            const SourceToward p = space.cell.source.toward(x, {0.2, 0.5});
            const SourceToward e = space.cell.source.toward(x, {0.8, 0.5});
            const Real r2 = dot(pl.position - x, pl.position - x);
            expect(
                !p.reachable &&
                    near(p.radiance, (1.0 / r2) * pl.intensity,
                         numerics().check_legal_round) &&
                    near(p.density, 0.5, numerics().check_legal_round) && e.reachable &&
                    e.measure == DensityMeasure::SOLID_ANGLE &&
                    near(e.radiance, Le, numerics().check_legal_round) &&
                    near(e.density, 0.5 / (4.0 * PI), numerics().check_legal_round) &&
                    length(e.point - centre) > radius,
                "toward: the point light unreachable by a line, I / r^2; the "
                "environment reachable");
        }
    }

}  // namespace handmade_check
