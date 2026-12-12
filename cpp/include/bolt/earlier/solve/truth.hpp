// The lamp end and the solution held against the particles' counts (earlier/read/entry_tally.hpp)
// entry by entry.
#pragma once

#include <string>
#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/read/entry_tally.hpp"
#include "bolt/earlier/solve/solve.hpp"

namespace bolt {

    // One quantity held against its counts: the flux-weighted mean of |solved - counted| /
    // counted, the entries beyond 3 standard errors against those chance allows (Student's
    // t: the errors are estimated from `batches` batches), and the totals by face.
    struct Agreement {
        Real mean_relative = 0.0, solved_total = 0.0, counted_total = 0.0;
        int entries = 0, beyond = 0;
        Real allowed = 0.0;
    };
    Agreement agree(const Interface& itf, const std::vector<Colour>& solved,
                    const std::vector<Colour>& counted, const std::vector<Colour>& error,
                    int side, int batches);

    // Prints the three comparisons (S, u, xu; S alone when s is null) and the totals by
    // face; returns them.
    std::vector<Agreement> report_against_particles(const Interface& itf,
                                                    const std::vector<Colour>& S,
                                                    const Solution* s, const ParticleCounts& c,
                                                    bool by_face);

}  // namespace bolt
