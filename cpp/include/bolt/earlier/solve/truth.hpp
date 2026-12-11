// The truth for the field (docs/implementation.md 8): light particles counted where they
// cross faces, flux by entry, with standard errors from independent batches: the lamp end
// S (a particle's first exit after its first surface event, by out-entry), u (every exit
// after a surface event) and xu (every entry after a surface event); and the lamp end and
// the solution held against them entry by entry.
#pragma once

#include <string>
#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/solve/solve.hpp"

namespace bolt {

    struct ParticleCounts {
        // By entry: the batches' mean flux and its standard error; S and u on out-entries,
        // xu on in-entries.
        std::vector<Colour> S, u, xu;
        std::vector<Colour> S_error, u_error, xu_error;
        // The batches' totals of each quantity (S, u, xu; channels summed): their standard
        // error is that of a total.
        std::vector<std::vector<Real>> batch_totals;
        long particles = 0;
        int batches = 0;
        // Flux of crossings that find_entry places on no entry, over the emitted power.
        Real unbinned = 0.0;
    };

    // `batches` independent batches of `per_batch` particles (read/particles.hpp), the
    // first numbered first_batch (so runs with different first batches are independent),
    // each crossing binned by find_entry. A particle's crossings come one after another in
    // one thread, and in a scene whose emitters all lie in a face and look out a particle's
    // first crossing is before its first surface event, so an unscattered crossing marks
    // the start of a particle; a scene with an emitter elsewhere is refused (throws). The
    // environment's particles (source ENVIRONMENT) start outside every region, so their
    // first crossing is unscattered too.
    enum class Particles { LAMPS, ENVIRONMENT };
    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches, int first_batch = 0,
                                   Particles source = Particles::LAMPS);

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
