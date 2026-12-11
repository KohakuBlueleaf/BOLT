// The reference of a scene, stored once on disk: every crossing of a region's face by the
// cell-free particles (read/particles.hpp), in 32-bit reals, and any tally of them made
// afterwards by reading the file through (docs/implementation.md 8). The store is
// independent of the bins: nothing of n, K or a cutting is in it.
//
// The file: a header (the magic BOLTREF1, the record's size, the number of regions, the
// number of triangles, the scene's name and a digest of the scene: its regions' planes, its
// triangles, its materials' colours), then blocks, one a batch: a block header (its source,
// lamps or environment; the batch's number, its particles, its crossings; the batch's
// ledger: emitted, entered, absorbed, sink, cut, three channels each, 64-bit) and the
// batch's crossings, 40 bytes each, a particle's crossings one after another in the order
// of the particle (a block is read through once, in order). A crossing: the point on the
// face in the face's own axes (2 reals), the direction (3), the flux by channel (3), the
// ordinal among its particle's crossings (32 bits), the region (16 bits), the face (8) and
// the flags (8: into, scattered, environment, born_here). What it leaves out and a ruler
// reads nothing of: the point in the world (the region's face gives it), the particle's
// number (its crossings are the ones from an ordinal 0 to the next), the visit's record
// (visit_events, in_face, ...) and the sharp events.
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "bolt/core/real.hpp"
#include "bolt/earlier/read/particles.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    constexpr std::uint32_t REFERENCE_LAMPS = 0, REFERENCE_ENVIRONMENT = 1;

    // The record of one crossing, as the file holds it (40 bytes).
    struct StoredCrossing {
        StoredReal st[2], direction[3], flux[3];
        std::uint32_t ordinal;
        std::uint16_t region;
        std::uint8_t face, flags;
    };
    static_assert(sizeof(StoredCrossing) == 40, "the file's record is 40 bytes");

    // The flags of a record.
    constexpr std::uint8_t STORED_INTO = 1, STORED_SCATTERED = 2, STORED_ENVIRONMENT = 4,
                           STORED_BORN_HERE = 8;

    // A crossing as the file holds it, and back (the point in the world, the particle's
    // number and the visit's record left at their defaults), and the crossing a store
    // would give for it: the live particles as the store reads.
    StoredCrossing to_stored(const Crossing& c);
    Crossing from_stored(const StoredCrossing& s);
    Crossing quantised(const Crossing& c);

    // A digest of the scene's regions (their planes), triangles (corners, material) and
    // materials (emission and colours), by the values as 32-bit reals: another scene or
    // another build of the scene has another digest.
    std::uint64_t scene_digest(const Scene& scene);

    // One batch of the file: its source, its number, the particles it was made of, the
    // crossings it holds and its ledger.
    struct StoredBatch {
        std::uint32_t source = REFERENCE_LAMPS;
        std::uint64_t index = 0, particles = 0, crossings = 0;
        Colour emitted, entered, absorbed, sink, cut;
    };

    // Writes a store: begin_batch, then add (from the threads of the particles' walk, a
    // thread number in [0, omp_get_max_threads())), then end_batch with the batch's ledger.
    class ReferenceWriter {
    public:
        // `name` is kept in the header; throws std::runtime_error if the file cannot be
        // made, std::invalid_argument for a scene the record cannot hold (65536 regions or
        // more, 256 faces or more).
        // A thread hands its crossings to the file in groups of whole particles of at least
        // `flush_records` (a check makes it small to meet the group's edges often).
        ReferenceWriter(const std::string& path, const std::string& name, const Scene& scene,
                        std::size_t flush_records = 1 << 16);
        ~ReferenceWriter();
        ReferenceWriter(const ReferenceWriter&) = delete;
        ReferenceWriter& operator=(const ReferenceWriter&) = delete;
        void begin_batch(std::uint32_t source, std::uint64_t index, std::uint64_t particles);
        // A particle's crossings come one after another from one thread, the first with
        // ordinal 0 (trace_particles' callback).
        void add(int thread, const Crossing& c);
        void end_batch(const ParticleLedger& ledger);
        // The bytes written so far.
        std::uint64_t bytes() const;
        std::uint64_t crossings() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Reads a store.
    class ReferenceReader {
    public:
        // Throws std::runtime_error with a sentence if the file is missing or is no store.
        // `read_records`: the records one read of the file takes (the chunk handed on is up
        // to it, cut at a particle).
        explicit ReferenceReader(const std::string& path, std::size_t read_records = 1 << 18);
        ~ReferenceReader();
        ReferenceReader(const ReferenceReader&) = delete;
        ReferenceReader& operator=(const ReferenceReader&) = delete;
        const std::string& scene_name() const;
        // Throws std::invalid_argument with a sentence if the store is of another scene or
        // another build of the scene (its digest, its counts of regions and triangles).
        void require_scene(const Scene& scene) const;
        // The batches of a source, in the file's order (read from the block headers).
        std::vector<StoredBatch> batches(std::uint32_t source) const;
        bool has(std::uint32_t source) const;
        // Reads the batches of `source` through once, in order: begin(batch), then the
        // batch's crossings in chunks (every chunk starts at a particle's ordinal 0 and
        // holds whole particles), then end(batch). Single-threaded: the callbacks may
        // parallelise inside a chunk.
        void read(std::uint32_t source, const std::function<void(const StoredBatch&)>& begin,
                  const std::function<void(const Crossing*, std::size_t)>& chunk,
                  const std::function<void(const StoredBatch&)>& end) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // The file of a scene's store: `ref` is a file (used as it is) or a folder (the
    // scene's name in it, a ':' or '/' made '_', ".bref"); with `ref` empty, the folder
    // in the environment BOLT_REFERENCE. Throws std::runtime_error with the sentence that
    // says how to make a store if none is given.
    std::string reference_path(const std::string& ref, const std::string& scene);

}  // namespace bolt
