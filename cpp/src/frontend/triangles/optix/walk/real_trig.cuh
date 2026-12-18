// The cosine and sine of a Real on the device (private to frontend/triangles/optix): the device's own functions of
// the Real type, used by the starting lines' and the walks' direction maps and azimuths.
#pragma once
#include <cuda_runtime.h>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        __device__ __forceinline__ Real real_cos(Real x) {
            return cos(x);
        }
        __device__ __forceinline__ Real real_sin(Real x) {
            return sin(x);
        }

    }  // namespace

}  // namespace bolt::device_walk
