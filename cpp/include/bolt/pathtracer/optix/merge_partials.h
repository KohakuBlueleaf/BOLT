// The sums of a render over its launches, in single precision: after each launch the launch's partial sums are added to
// the totals, each total two singles (a compensated sum), and the partials are cleared
// (src/pathtracer/optix/merge_partials.cu).
#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace bolt::optix_control {

    // `count` values (3 a pixel): the launch's partial sums are added to the totals and cleared. With `rebase` the
    // reference of every value moves to the mean of the `samples` samples so far (ref + sum / samples) and the totals
    // are re-expressed as sums of differences to it; the first launch rebases (its reference was 0), and so does the
    // launch that brings the count of samples to the one the host chose, so that the reference is a mean and not one
    // sample. Asynchronous on the null stream.
    void merge_partials(std::size_t count, bool rebase, float samples, float* ref, float* part_d, float* part_d2,
                        float* total_d_hi, float* total_d_lo, float* total_d2_hi, float* total_d2_lo);

}  // namespace bolt::optix_control
