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

        __global__ void merge_kernel(std::size_t count, bool first, float samples, float* ref, float* part_d,
                                     float* part_d2, float* d_hi, float* d_lo, float* d2_hi, float* d2_lo) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) {
                return;
            }
            const float sd = part_d[i], sd2 = part_d2[i];
            part_d[i] = 0.0f;
            part_d2[i] = 0.0f;
            if (first) {
                // The partials were taken against a reference of 0: sd = sum x, sd2 = sum x^2. The reference becomes
                // the mean c; the sums against c are sum (x - c) = sd - n c (what the rounding of c leaves) and sum (x
                // - c)^2 = sd2 - c (2 sd - n c).
                const float c = sd / samples;
                ref[i] = c;
                d_hi[i] = fmaf(-samples, c, sd);
                d_lo[i] = 0.0f;
                d2_hi[i] = sd2 - c * (2.0f * sd - samples * c);
                d2_lo[i] = 0.0f;
                return;
            }
            float h = d_hi[i], l = d_lo[i];
            add_compensated(h, l, sd);
            d_hi[i] = h;
            d_lo[i] = l;
            h = d2_hi[i];
            l = d2_lo[i];
            add_compensated(h, l, sd2);
            d2_hi[i] = h;
            d2_lo[i] = l;
        }

    }  // namespace

    void merge_partials(std::size_t count, bool first, float samples, float* ref, float* part_d, float* part_d2,
                        float* total_d_hi, float* total_d_lo, float* total_d2_hi, float* total_d2_lo) {
        const unsigned block = 256;
        const unsigned blocks = static_cast<unsigned>((count + block - 1) / block);
        merge_kernel<<<blocks, block>>>(count, first, samples, ref, part_d, part_d2, total_d_hi, total_d_lo,
                                        total_d2_hi, total_d2_lo);
    }

}  // namespace bolt::optix_control
