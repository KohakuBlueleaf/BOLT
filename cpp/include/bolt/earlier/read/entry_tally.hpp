// Light particles counted where they cross faces (docs/implementation.md 8), flux by entry, with
// standard errors from independent batches: the lamp end S (a particle's first exit after its
// first surface event, by out-entry), u (every exit after a surface event) and xu (every entry
// after a surface event).
#pragma once

#include <string>
#include <vector>

#include "bolt/backend/interface/interface.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/earlier/read/reference_store.hpp"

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
    // one thread, the first of them (ordinal 0) starting it, wherever its emitter lies: S
    // is the flux of its first exit after its first smoothing event or scattering, u of
    // every exit and xu of every entry after one. The environment's particles (source
    // ENVIRONMENT) start outside every region.
    enum class Particles { LAMPS, ENVIRONMENT };
    ParticleCounts count_particles(const Scene& scene, const Interface& itf, long per_batch,
                                   int batches, int first_batch = 0,
                                   Particles source = Particles::LAMPS);

    // The counts built from a reference store (read/reference_store.hpp) by the same tally:
    // the batches of the source, read through once, each crossing binned by find_entry. A
    // store with no batch of the source gives std::invalid_argument with a sentence.
    ParticleCounts count_particles_from_store(const ReferenceReader& store, const Interface& itf,
                                              Particles source = Particles::LAMPS);

    // The tally of S, u and xu by entry that both build on: begin_batch, crossings (add
    // from the tracing threads, or add_chunk of whole particles read from a store), end_batch
    // with the batch's emitted power, finish.
    class EntryTally {
    public:
        explicit EntryTally(const Interface& itf);
        int threads() const { return threads_; }
        void begin_batch();
        // One crossing from thread `thread` in [0, threads()): a particle's crossings come
        // one after another from one thread, its first with ordinal 0.
        void add(int thread, const Crossing& c);
        // Whole particles (the first crossing has ordinal 0), in parallel over the threads.
        void add_chunk(const Crossing* c, std::size_t n);
        void end_batch(Real emitted);
        ParticleCounts finish(long per_batch);

    private:
        const Interface& itf_;
        std::size_t n_;
        int threads_, batches_ = 0;
        std::vector<std::vector<std::vector<Colour>>> sum_, sq_, local_;
        std::vector<char> exited_;
        std::vector<Real> lost_;
        std::vector<std::vector<Real>> totals_;
        Real unbinned_ = 0.0, emitted_ = 0.0;
    };

}  // namespace bolt
