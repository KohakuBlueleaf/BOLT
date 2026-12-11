// Check of check_handmade: the lamp.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_lamp(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& lamp_cell = f.lamp_cell;

        // --- the lamp ---
        std::printf("the lamp\n");
        {
            const FaceGeometry& fg = lamp_cell.cell.geometry.faces[SURFACE];
            const Vec3 m = fg.normal();
            const Real area = 0.5 * 0.5 * fg.scale();
            const Colour Le{2.0, 1.5, 1.0};
            const Vec3 d = normalize(Vec3{0.1, 0.2, -1.0});
            Line l = entering(lamp_cell, SURFACE, {0.5, 0.5}, d);
            l.weight = {1.0, 2.0, 4.0};
            Collect row;
            const Answer on = lamp_cell.cell.rays.answer(l, row);
            const Answer off = lamp_cell.cell.rays.answer(
                entering(lamp_cell, SURFACE, {0.1, 0.5}, d), row);
            expect(on.kind == Answer::Kind::EMIT && on.distance == 0.0 &&
                       near(on.radiance, l.weight * Le, numerics().check_legal_round) &&
                       near(on.cosine, -dot(d, m), numerics().check_legal_round) &&
                       near(on.density, 1.0 / area, numerics().check_legal_round) &&
                       off.kind == Answer::Kind::ENDED,
                   "EMIT on the rectangle (radiance Le x weight, cosine, density 1 / "
                   "area), the body is black");
            const Real power_scale = area * PI;
            const Colour power = power_scale * Le;
            const int of = 64;
            Colour total{};
            bool lines = true;
            for (int k = 0; k < of; ++k) {
                const Line e = lamp_cell.cell.source.emit(
                    k, of, {keyed_uniform(3, k, 0, 1), keyed_uniform(3, k, 0, 2)},
                    {keyed_uniform(3, k, 0, 3), keyed_uniform(3, k, 0, 4)});
                total = total + e.weight;
                lines = lines && dot(e.direction, m) > 0.0 &&
                        e.carries == Line::Carries::LIGHT && e.st.x >= 0.25 &&
                        e.st.x <= 0.75 && e.st.y >= 0.25 && e.st.y <= 0.75;
            }
            expect(
                lines && near(total, power, numerics().check_legal_round) &&
                    near(lamp_cell.cell.source.bounds.power, power,
                         numerics().check_legal_round),
                "emit: the lines leave the rectangle outward and carry Le x area x pi "
                "in all");
            const SourceToward front = lamp_cell.cell.source.toward(
                fg.point({0.5, 0.5}) + 1.0 * m, {0.5, 0.5});
            const SourceToward behind = lamp_cell.cell.source.toward(
                fg.point({0.5, 0.5}) - 1.0 * m, {0.5, 0.5});
            expect(front.reachable && behind.reachable && behind.radiance.x == 0.0 &&
                       behind.radiance.y == 0.0 && behind.radiance.z == 0.0 &&
                       near(front.density, 1.0 / area, numerics().check_legal_round) &&
                       front.measure == DensityMeasure::AREA &&
                       near(front.radiance, Le, numerics().check_legal_round),
                   "toward: radiance Le with density 1 / area (area measure); a point "
                   "behind the "
                   "face is reachable (the lamp has extent) and gets radiance 0");
            expect(lamp_cell.cell.abilities.has(Ability::SOURCE_ONLY) &&
                       lamp_cell.cell.abilities.has(Ability::ANALYTIC_SOURCE) &&
                       lamp_cell.cell.source.analytic_count == 1 &&
                       near(lamp_cell.cell.source.bounds.cone_cosine, 1.0,
                            numerics().check_legal_round),
                   "abilities and bounds: a source only, one analytic emitter, one "
                   "normal");
        }
    }

}  // namespace handmade_check
