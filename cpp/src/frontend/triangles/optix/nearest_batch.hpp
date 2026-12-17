// A batch of nearest-hit queries over the cells of a run (PieceTree::nearest, walk_kernel.cu's `nearest`): for each
// query, the piece of its cell whose triangle the line origin + t direction meets first with t_lo < t < t_hi, the
// pieces of the planes skip_a and skip_b left out (-1: none). Ties at the same t go to the lowest piece in this
// realisation over the cells' own trees; a realisation over other hardware may break them otherwise.
#pragma once
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    struct NearestQuery {
        V3 origin, direction;
        Real t_lo, t_hi;
        int cell, skip_a, skip_b;
    };

    // The piece met (-1: none) and its t (t_hi when none).
    struct NearestHit {
        Real t;
        int piece;
    };

    // The hits of the queries 0 .. *count - 1 (count read on the device, at most `capacity`), over the run's cells,
    // on `stream` (a cudaStream_t).
    void launch_nearest(const Run& run, const NearestQuery* queries, NearestHit* hits, const int* count, int capacity,
                        void* stream);

}  // namespace bolt::device_walk
