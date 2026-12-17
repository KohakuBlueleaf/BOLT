// The device programs of the walks on OptiX (optix_nearest.hpp, launch_walks): a launch index an in-entry, walked as
// the CUDA kernel walks it (walk_device.cuh, walk_kernel.cu's tiers), the nearest piece found by OptiX's trace against
// the cell's acceleration structure (optix_trace.cuh) in place of the cell's own tree.
#include "optix_nearest_params.hpp"
#include "optix_trace.cuh"
#include "walk_device.cuh"

using bolt::Real;
using namespace bolt::device_walk;

extern "C" {
__constant__ OptixWalkParams params;
}

namespace {

    // The walk's `find` (march): nearest's piece and t over the cell S, traced. A hole's search again starts past
    // the t the trace gave.
    struct TracedNearest {
        __device__ int operator()(const Cell& S, V3 o, V3 d, int skip_a, int skip_b, Real* t, Real t_lo) const {
            const int cell = static_cast<int>(&S - params.run.cells);
            const NearestHit h = trace_nearest(params.handles[cell], o, d, t_lo, *t, skip_a, skip_b, cell);
            if (h.piece >= 0) {
                *t = h.t;
            }
            return h.piece;
        }
    };

}  // namespace

// Tier 0 walks with the thread's own stack of LOCAL_PENDING lines, a later tier with `room` lines of the run's
// stacks; an in-entry whose walk outgrows its stack is listed for the next tier (walk_kernel.cu's two kernels).
extern "C" __global__ void __raygen__walk() {
    const Run& R = params.run;
    const int k = static_cast<int>(optixGetLaunchIndex().x);
    if (k >= R.walked) {
        return;
    }
    // One call of the walk (the module holds one copy of it): the tier's stack chosen.
    Pending local[LOCAL_PENDING];
    const int e = R.list ? R.list[k] : k;
    Pending* stack = R.tier == 0 ? local : R.stacks + static_cast<std::size_t>(k) * static_cast<std::size_t>(R.room);
    const bool walked = walk_entry(R, e, stack, R.tier == 0 ? LOCAL_PENDING : R.room, TracedNearest{});
    if (!walked) {
        R.overflow[atomicAdd(R.overflowed, 1U)] = e;
    }
}

extern "C" __global__ void __anyhit__skip_planes() {
    skip_planes(params.run.cells);
}

extern "C" __global__ void __closesthit__nearest() {
    closest_piece();
}

extern "C" __global__ void __miss__none() {
}
