// The device programs of the OptiX nearest-hit batch (nearest_batch.hpp, optix_nearest.hpp): a thread a query, traced
// as optix_trace.cuh says.
#include "optix_nearest_params.hpp"
#include "optix_trace.cuh"

using bolt::Real;
using namespace bolt::device_walk;

extern "C" {
__constant__ OptixNearestParams params;
}

extern "C" __global__ void __raygen__nearest() {
    const int k = static_cast<int>(optixGetLaunchIndex().x);
    if (k >= *params.count) {
        return;
    }
    const NearestQuery q = params.queries[k];
    params.hits[k] =
        trace_nearest(params.handles[q.cell], q.origin, q.direction, q.t_lo, q.t_hi, q.skip_a, q.skip_b, q.cell);
}

extern "C" __global__ void __anyhit__skip_planes() {
    skip_planes(params.cells);
}

extern "C" __global__ void __closesthit__nearest() {
    closest_piece();
}

extern "C" __global__ void __miss__none() {
}
