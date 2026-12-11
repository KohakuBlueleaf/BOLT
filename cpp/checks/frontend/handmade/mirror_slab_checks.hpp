// Check of check_handmade: the mirror slab.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_mirror(Fixture& f) {
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] HandmadeCell& mirror = f.mirror;

        // --- the mirror ---
        std::printf("the mirror\n");
        {
            const FaceGeometry& fg = mirror.cell.geometry.faces[SURFACE];
            const Vec3 m = fg.normal();
            const Vec3 d = normalize(Vec3{0.3, -0.2, -1.0});
            Line l = entering(mirror, SURFACE, {0.4, 0.6}, d);
            l.weight = {2.0, 1.0, 0.5};
            Collect row;
            const Answer a = mirror.cell.rays.answer(l, row);
            const Vec3 want = d - (2.0 * dot(d, m)) * m;
            expect(a.kind == Answer::Kind::PASS && a.face == SURFACE &&
                       a.distance == 0.0 &&
                       near(a.st.x, 0.4, numerics().check_legal_round) &&
                       near(a.st.y, 0.6, numerics().check_legal_round) &&
                       near(a.direction.x, want.x, numerics().check_legal_round) &&
                       near(a.direction.y, want.y, numerics().check_legal_round) &&
                       near(a.direction.z, want.z, numerics().check_legal_round) &&
                       near(a.weight, Colour{1.8, 0.8, 0.35},
                            numerics().check_legal_round) &&
                       row.rows.empty(),
                   "a line entering the mirror's face leaves by it, reflected, weight "
                   "k, no "
                   "row");
            expect(mirror.cell.field.blocks.empty() &&
                       mirror.cell.declaration.gives == Gives::RAYS_ONLY,
                   "rays only: the field part is the framework's");
        }
    }

}  // namespace handmade_check
