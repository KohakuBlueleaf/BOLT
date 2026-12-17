// What a launch of the OptiX nearest-hit batch reads (private to frontend/triangles/optix): the cells' geometry
// acceleration structures (one a cell, 0 for a cell without pieces), the cells (the pieces' planes), the queries,
// the hits and the device's count of queries; read by optix_nearest.cpp (host) and optix_nearest_programs.cu; what a
// launch of the walks reads (the structures and the run, optix_walk_programs.cu); and the host side's kernels
// (optix_nearest_kernels.cu).
#pragma once
#include <cuda_runtime.h>
#include <optix_types.h>

#include "nearest_batch.hpp"

namespace bolt::device_walk {

    struct OptixNearestParams {
        const OptixTraversableHandle* handles;
        const Cell* cells;
        const NearestQuery* queries;
        NearestHit* hits;
        const int* count;
    };

    struct OptixWalkParams {
        const OptixTraversableHandle* handles;
        Run run;
    };

    // The corners of every piece of every cell, in order (cell c's from first[c]): piece i at 3 (first[c] + i); not
    // numbers for a piece lying in a face.
    void gather_corners(const Cell* cells, const int* first, int n_cells, int n_pieces, V3* corners,
                        cudaStream_t stream);
    // Writes the launch's parameters at `at` on `stream` (a kernel's argument: also inside a captured graph).
    void put_params(OptixNearestParams* at, const OptixNearestParams& value, cudaStream_t stream);
    void put_params(OptixWalkParams* at, const OptixWalkParams& value, cudaStream_t stream);

}  // namespace bolt::device_walk
