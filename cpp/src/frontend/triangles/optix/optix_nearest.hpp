// The batch of nearest-hit queries (nearest_batch.hpp) answered by OptiX's traversal of the device's ray-tracing
// hardware (private to frontend/triangles/optix): one geometry acceleration structure a cell over its pieces' triangles
// in the cell's frame, built once for a run, a query traced against its cell's. Ties at the same t go to the piece
// the hardware reports, not always the lowest.
#pragma once
#include <cstddef>
#include <memory>
#include <vector>

#include "nearest_batch.hpp"

namespace bolt::device_walk {

    class OptixNearest {
    public:
        // The acceleration structures of the run's cells: `cells` the device's array of them, piece_counts[c] the
        // pieces of cell c; built (and compacted) on `stream` (a cudaStream_t), which the call waits for.
        OptixNearest(const Cell* cells, const std::vector<int>& piece_counts, void* stream);
        ~OptixNearest();
        OptixNearest(const OptixNearest&) = delete;
        OptixNearest& operator=(const OptixNearest&) = delete;

        // launch_nearest's hits of the queries 0 .. *count - 1 (count read on the device, at most `capacity`), on
        // `stream`; nothing is read back to the host, so the launch can be captured into a CUDA graph. Launches on
        // one stream at a time (they share the launch's parameters on the device).
        void launch(const NearestQuery* queries, NearestHit* hits, const int* count, int capacity, void* stream) const;

        // The device's memory the structures hold, in bytes, and the time of their build in milliseconds (the
        // host's clock).
        std::size_t bytes() const;
        Real build_ms() const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace bolt::device_walk
