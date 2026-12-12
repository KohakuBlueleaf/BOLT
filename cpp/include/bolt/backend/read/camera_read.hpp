// The camera as a pencil (docs/implementation.md 7.1, 7.2): the pixels' lines are the regular
// lines of one origin, a fixed lattice of `lattice` x `lattice` positions in each pixel (no
// random number), and their first meeting is found ONCE by the pencil's map for all the cells
// that lend triangles; the read follows each line from there (Reader::sample_meeting).
// A pixel is the mean of its lines. The parts of a line made by lines with a random number (a
// connection's lattice, the draws of a chain, the reader lines of an event with no row) are
// repeated `reps` times with other keys, and the standard error of the pixel's mean over those
// repetitions is a single run's own width (the statistics of 9.4 use batches of runs).
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/backend/read/reader.hpp"

namespace bolt {

    struct LookupPicture {
        int width = 0, height = 0, lattice = 1, reps = 1;
        // Per pixel (rows from the top) three channels: the mean of its lines, the standard
        // error of that mean over the repetitions (0 where nothing was made by lines with a
        // random number), the signed first-order estimate `delta` of what the reconstruction
        // changes in the look-ups (the reconstructed read less the read of one value an entry),
        // `span` the weights times the largest difference of the neighbouring values the
        // look-ups combine (not negative, a first-order estimate and not a bound); `bias` the
        // predicted bias of the field (9.4, (PRED)) for a read of one value an entry: e-bar read
        // through the same rows, signed; `share` the read's own share W s / nu, beside it (the
        // centre of a reconstructed read is bias - share); both empty when the read was not given
        // them. `noest` the share of the pixel's reads of the field that rest on an entry or unknown with no estimate (0 to 1).
        std::vector<Real> mean, error, delta, span, bias, share, noest, value, carried, row_sum;
        // Per pixel, the paths its lines took (a bit each).
        static constexpr std::uint8_t LOOKUP = 1, LINES = 2, FACES = 4, WALKED = 8, RANDOM = 16;
        std::vector<std::uint8_t> path;
        // Per pixel, the cell its first line meets first (-1: nothing: the empty space's).
        std::vector<int> cell;
        // What the read counted (the first run of each line; the repetitions are counted apart
        // as `repeated_lines`) and what the camera's map cost.
        ReadStats stats;
        long lines = 0, repeated_lines = 0;
        PencilCounts map_counts;
        // The camera's map (by the realisation asked), of the lattice's size.
        PencilMap map;
    };

    // The picture by the read by look-up. `mode`: the realisation of the camera's map.
    LookupPicture lookup_render(const Reader& reader, const Carrier& carrier,
                                const CarryCamera& camera, int lattice, int reps,
                                PencilMode mode);

}  // namespace bolt
