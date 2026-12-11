// Check of check_handmade: legality of each of the first hand-written cells.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_legality(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] HandmadeCell& mirror = f.mirror;
        [[maybe_unused]] HandmadeCell& lamp_cell = f.lamp_cell;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;

        // --- legality of each ---
        check_legal("diffuse slab, both parts", both, build);
        check_legal("diffuse slab, rays only", rays, build);
        check_legal("diffuse slab, field only", field, build);
        check_legal("mirror slab", mirror, build);
        check_legal("lamp", lamp_cell, build);
    }

}  // namespace handmade_check
