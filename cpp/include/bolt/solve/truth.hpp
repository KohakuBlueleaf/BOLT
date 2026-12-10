// The truth for the field (docs/implementation.md 8): light particles counted where they
// cross faces, flux by entry, apart for "no surface event yet" and "at least one", with
// standard errors from independent batches; and the solution held against them entry by
// entry.
#pragma once

#include <string>
#include <vector>

#include "bolt/interface/interface.hpp"
#include "bolt/solve/solve.hpp"

namespace bolt {

    struct ParticleCounts {
        // By entry: the batches' mean flux and its standard error; y on out-entries, x on
        // in-entries.
        std::vector<Colour> y0, u, x0, xu;
        std::vector<Colour> y0_error, u_error, x0_error, xu_error;
        long particles = 0;
        int batches = 0;
        // Flux of crossings that find_entry places on no entry, over the emitted power.
        double unbinned = 0.0;
    };

    // `batches` independent batches of `per_batch` particles (read/particles.hpp), each
    // crossing binned by find_entry.
    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches);

    // One quantity held against its counts: the flux-weighted mean of |solved - counted| /
    // counted, the entries beyond 3 standard errors against those chance allows (0.27 % of
    // the entries counted), and the totals by face.
    struct Agreement {
        double mean_relative = 0.0, solved_total = 0.0, counted_total = 0.0;
        int entries = 0, beyond = 0;
        double allowed = 0.0;
    };
    Agreement agree(const Interface& itf, const std::vector<Colour>& solved,
                    const std::vector<Colour>& counted, const std::vector<Colour>& error,
                    int side);

    // Prints the four comparisons and the totals by face; returns the four agreements.
    std::vector<Agreement> report_against_particles(const Interface& itf, const Solution& s,
                                                    const ParticleCounts& c, bool by_face);

}  // namespace bolt
