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

        // THE SOURCE'S FIELD FORM on the entries a cell is bound to (express_source):
        // the emitted flux on the out-entries of the face, equal to what the ray form's
        // lines lay there (legal(), row source_forms), on the box's own entries and on
        // entries whose pieces are cut in two.
        {
            const Colour Le{2.0, 1.5, 1.0};
            const Vec2 lo{0.25, 0.25}, hi{0.75, 0.75};
            HandmadeCell lamp2 = lamp(HALF, N, K, SURFACE, lo, hi, Le);
            const CellEntries cut =
                split_pieces(lamp2.cell.geometry, lamp2.entries, SURFACE);
            const FaceGeometry& fg = lamp2.cell.geometry.faces[SURFACE];
            const Real area = (hi.x - lo.x) * (hi.y - lo.y) * fg.scale();
            std::printf("the lamp's source field form\n");
            expect(lamp2.cell.abilities.has(Ability::SOURCE_FIELD) &&
                       static_cast<bool>(lamp2.cell.callbacks.express_source) &&
                       lamp2.cell.source.field.empty(),
                   "the lamp gives its source's field form by express_source, none on "
                   "its own entries");
            for (const CellEntries* e : {static_cast<const CellEntries*>(&lamp2.entries), &cut}) {
                const std::vector<SourceVector> form =
                    lamp2.cell.callbacks.express_source(*e);
                Colour total{};
                for (const Colour& v : form[0].values) {
                    total = total + v;
                }
                expect(form.size() == 1 && form[0].set == SetId{SetKind::OUT, 0} &&
                           form[0].values.size() ==
                               static_cast<std::size_t>(e->out_count()) &&
                           near(total, (area * PI) * Le, numerics().check_legal_round),
                       std::string(e == &cut ? "cut entries" : "the box's entries") +
                           ": the flux on the out-entries sums to Le x area x pi, the "
                           "lamp's power");
                LegalOptions o;
                o.build = f.build;
                o.standard_errors = STANDARD_ERRORS;
                o.source_lines = 200000;
                HandmadeCell h = lamp2;
                h.entries = *e;
                h.cell.field = h.cell.callbacks.express(*e);
                const LegalReport r = legal(h.cell, h.entries, o);
                bool ok = false;
                Real worst = 0.0;
                for (const LegalRow& row : r.rows) {
                    if (row.name == "source_forms") {
                        ok = row.ok;
                        worst = row.worst;
                    }
                }
                std::printf(
                    "    source_forms: worst %.3f of its allowance (200000 lines)\n",
                    worst);
                expect(ok && r.ok(),
                       std::string(e == &cut ? "cut entries" : "the box's entries") +
                           ": the lines lay what the field form says (legal())");
            }
            // A field form 20 % too large is refused.
            lamp2.cell.callbacks.express_source =
                [inner = lamp2.cell.callbacks.express_source](const CellEntries& e) {
                    std::vector<SourceVector> v = inner(e);
                    for (Colour& c : v[0].values) {
                        c = 1.2 * c;
                    }
                    return v;
                };
            LegalOptions o;
            o.build = f.build;
            o.standard_errors = STANDARD_ERRORS;
            o.source_lines = 200000;
            lamp2.cell.field = lamp2.cell.callbacks.express(lamp2.entries);
            const LegalReport bad_form = legal(lamp2.cell, lamp2.entries, o);
            bool refused = false;
            for (const LegalRow& row : bad_form.rows) {
                refused = refused || (row.name == "source_forms" && !row.ok);
            }
            expect(
                refused,
                "a field form 20 % over what the lines lay is refused by source_forms");
        }
    }

}  // namespace handmade_check
