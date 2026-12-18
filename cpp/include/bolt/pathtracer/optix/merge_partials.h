// The sums of a render over its launches, in single precision: after each launch the launch's partial sums are added to
// the totals, each total two singles (a compensated sum), and the partials are cleared
// (src/pathtracer/optix/merge_partials.cu).
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace bolt::optix_control {

    // `count` values (3 a pixel). The first launch (`first`) fixes the reference of every value to the mean of its
    // partial sum over `samples` samples and re-expresses its sums as differences to it; later launches add.
    // Asynchronous on the null stream.
    void merge_partials(std::size_t count, bool first, float samples, float* ref, float* part_d, float* part_d2,
                        float* total_d_hi, float* total_d_lo, float* total_d2_hi, float* total_d2_lo);

}  // namespace bolt::optix_control
