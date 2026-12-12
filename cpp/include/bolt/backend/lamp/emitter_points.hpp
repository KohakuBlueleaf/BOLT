// The count of the points of an emitting piece (docs/implementation.md 7.2). A piece of an
// emitter is carried by HEMISPHERE pencils at the centres of a subdivision of its edges, and the
// penumbra of its points is joined by a ramp that is first order in a / d_b: the points' spacing a
// against the distance d_b to the nearest BLOCKER the emitter has. The blocker is read where it
// is seen, from the piece's own centre: a pilot raster of the pencil there (a cube of small
// views, by the map of the carrier), and the nearest blocker is the nearer side of the nearest
// DEPTH DISCONTINUITY of that map, a neighbouring pair of lattice points whose hits are not on
// one surface (a silhouette edge) or one of which meets nothing. A surface that merely runs on
// (a floor, a wall meeting a floor, a contact) is no blocker. None: the least count.
#pragma once

#include <vector>

#include "bolt/core/vec.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    struct EmitterPointCounts {
        // false (the default): every piece is ONE bin of its lamp, p = 1, one pencil at its centroid
        // (the lamp's light is its field form; the pencil is the read's, 6.6). true (the COMPARISON
        // setting, every source moved to pencils): the count follows the geometry as below.
        bool pilot = false;
        // The count follows the geometry: p = ceil(longest edge / (join d_b)) from the least count
        // the cell declared up to `max_points`; join 0 keeps the declared count.
        Real join = 0.08;
        int max_points = 16;
        // The side of the pilot's views (lattice points).
        int pilot_size = 48;
        // A pair of neighbouring hits is a discontinuity when the second is off the first's plane
        // by more than this many lattice steps at its distance.
        Real plane_steps = 2.0;
    };

    struct EmitterPointReport {
        long pieces = 0, refined = 0, points_before = 0, points_after = 0;
        // The lattice points of the pilots (the raster's work).
        long pilot_points = 0;
        // The count of points a piece has, how many pieces have it.
        std::vector<std::pair<int, long>> by_count;
    };

    // Sets the count of the emitting pieces of `cells` (their `source.emitter_groups`) from the
    // pilots and replaces the points of the groups; the cells' other pencils stay. Local frames:
    // the pilots are in the world, the points in the cell's frame.
    EmitterPointReport refine_emitter_points(std::vector<UnifiedCell>& cells,
                                             const EmitterPointCounts& counts);

}  // namespace bolt
