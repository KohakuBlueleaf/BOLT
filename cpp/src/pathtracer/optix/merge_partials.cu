// The launch's partial sums into the totals (merge_partials.h). No product is fused into a sum (--fmad=false in the
// build), the compensated sum relies on every rounding being made.
#include "bolt/pathtracer/optix/merge_partials.h"

namespace bolt::optix_control {

    namespace {

        // One compensated step: the sum `hi` and its error term `lo` take x (Neumaier).
        __device__ __forceinline__ void add_compensated(float& hi, float& lo, float x) {
            const float t = hi + x;
            lo += fabsf(hi) >= fabsf(x) ? (hi - t) + x : (x - t) + hi;
            hi = t;
        }

        __global__ void merge_kernel(std::size_t count, bool rebase, float samples, float* ref, float* part_d,
                                     float* part_d2, float* d_hi, float* d_lo, float* d2_hi, float* d2_lo) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) {
                return;
            }
            float h = d_hi[i], l = d_lo[i], h2 = d2_hi[i], l2 = d2_lo[i];
            add_compensated(h, l, part_d[i]);
            add_compensated(h2, l2, part_d2[i]);
            part_d[i] = 0.0f;
            part_d2[i] = 0.0f;
            if (rebase) {
                // The reference moves to the mean of the samples so far, c = ref + sum / n. The sums against the old
                // reference become sums against c: sum (x - c) = sum - n delta (what the rounding of c leaves) and sum
                // (x - c)^2 = sum2 - delta (2 sum - n delta), with delta = c - ref.
                const float sum = h + l, sum2 = h2 + l2;
                const float c = ref[i] + sum / samples;
                const float delta = c - ref[i];
                ref[i] = c;
                h = fmaf(-samples, delta, sum);
                l = 0.0f;
                h2 = sum2 - delta * (2.0f * sum - samples * delta);
                l2 = 0.0f;
            }
            d_hi[i] = h;
            d_lo[i] = l;
            d2_hi[i] = h2;
            d2_lo[i] = l2;
        }

    }  // namespace

    void merge_partials(std::size_t count, bool rebase, float samples, float* ref, float* part_d, float* part_d2,
                        float* total_d_hi, float* total_d_lo, float* total_d2_hi, float* total_d2_lo) {
        const unsigned block = 256;
        const unsigned blocks = static_cast<unsigned>((count + block - 1) / block);
        merge_kernel<<<blocks, block>>>(count, rebase, samples, ref, part_d, part_d2, total_d_hi, total_d_lo,
                                        total_d2_hi, total_d2_lo);
    }

}  // namespace bolt::optix_control
