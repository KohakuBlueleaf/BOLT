// The device programs of the OptiX nearest-hit batch (nearest_batch.hpp, optix_nearest.hpp): a thread a query traces
// its line against its cell's acceleration structure over the open range t_lo < t < t_hi (and t > 0, as
// ray_triangle), both sides of every triangle met; the closest hit gives the piece and its t. The pieces of the
// query's skipped planes are ignored by the any-hit program, which runs only for a query that skips a plane.
#include <optix.h>

#include "optix_nearest_params.hpp"

using bolt::Real;
using namespace bolt::device_walk;

extern "C" {
__constant__ OptixNearestParams params;
}

namespace {

    // The smallest float above x, for x >= 0 finite (the open bound below as OptiX's closed tmin).
    __device__ __forceinline__ Real above(Real x) {
        return __int_as_float(__float_as_int(x) + 1);
    }
    // The largest float below x, for x > 0 (the open bound above as OptiX's closed tmax; +inf gives the largest).
    __device__ __forceinline__ Real below(Real x) {
        return __int_as_float(__float_as_int(x) - 1);
    }

}  // namespace

extern "C" __global__ void __raygen__nearest() {
    const int k = static_cast<int>(optixGetLaunchIndex().x);
    if (k >= *params.count) {
        return;
    }
    const NearestQuery q = params.queries[k];
    NearestHit h{q.t_hi, -1};
    const OptixTraversableHandle gas = params.handles[q.cell];
    // nearest accepts t > t_lo, t < t_hi and (ray_triangle) t > 0: the closed range [above(lo), below(t_hi)] holds
    // exactly the floats of that open one.
    const Real lo = above(q.t_lo > Real(0) ? q.t_lo : Real(0));
    if (gas != 0 && q.t_hi > Real(0) && lo <= below(q.t_hi)) {
        unsigned t_bits = __float_as_uint(q.t_hi), piece = 0xffffffffu;
        unsigned skip_a = static_cast<unsigned>(q.skip_a), skip_b = static_cast<unsigned>(q.skip_b),
                 cell = static_cast<unsigned>(q.cell);
        const bool skips = q.skip_a >= 0 || q.skip_b >= 0;
        optixTrace(gas, make_float3(q.origin.x, q.origin.y, q.origin.z),
                   make_float3(q.direction.x, q.direction.y, q.direction.z), lo, below(q.t_hi), Real(0),
                   OptixVisibilityMask(255), skips ? OPTIX_RAY_FLAG_NONE : OPTIX_RAY_FLAG_DISABLE_ANYHIT, 0, 1, 0,
                   t_bits, piece, skip_a, skip_b, cell);
        if (piece != 0xffffffffu) {
            h.t = __uint_as_float(t_bits);
            h.piece = static_cast<int>(piece);
        }
    }
    params.hits[k] = h;
}

extern "C" __global__ void __anyhit__skip_planes() {
    const int plane = params.cells[optixGetPayload_4()].pieces[optixGetPrimitiveIndex()].plane;
    if (plane == static_cast<int>(optixGetPayload_2()) || plane == static_cast<int>(optixGetPayload_3())) {
        optixIgnoreIntersection();
    }
}

extern "C" __global__ void __closesthit__nearest() {
    optixSetPayload_0(__float_as_uint(optixGetRayTmax()));
    optixSetPayload_1(optixGetPrimitiveIndex());
}

extern "C" __global__ void __miss__none() {
}
