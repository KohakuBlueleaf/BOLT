#pragma once

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    // A region met ahead: zero distance and no face when starting in it; cell < 0 for a miss.
    struct RegionEntry {
        int cell = -1, face = -1;
        Real distance = std::numeric_limits<Real>::infinity();
    };

    // Clip one line to one convex region by all its planes.
    RegionEntry region_entry(const Carrier& carrier, int cell, Vec3 o, Vec3 d);

    // The camera map and its reader's first region entries, including cells read on their faces.
    // The entries are empty when there are no such cells.
    PencilMap raster_camera(const Carrier& carrier, const CarryCamera& camera, PencilCounts* counts,
                            std::vector<RegionEntry>* entries);

}  // namespace bolt
