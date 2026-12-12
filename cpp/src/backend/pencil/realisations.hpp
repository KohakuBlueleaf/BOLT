// The two realisations of the map, each in its own file (visibility_map.hpp has the
// one that is called, make_map).
#pragma once

#include "bolt/backend/pencil/visibility_map.hpp"

namespace bolt {

    // The map by the carrier's walk of every lattice line (lines.cpp).
    PencilMap map_by_lines(const Carrier& carrier, const Pencil& pencil,
                           PencilCounts* counts, bool lamp_end);

    // The map by the rasterisation of the lent triangles, the cells that do not lend
    // answered by lines and merged (raster.cpp).
    PencilMap map_by_raster(const Carrier& carrier, const Pencil& pencil,
                            PencilCounts* counts, bool lamp_end, const PencilClip* clip = nullptr,
                            PencilWork* work = nullptr);

}  // namespace bolt
