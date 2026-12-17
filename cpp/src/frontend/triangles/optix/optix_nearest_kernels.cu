// The small kernels of the OptiX nearest-hit batch's host side (optix_nearest_params.hpp).
#include "device_memory.hpp"
#include "optix_nearest_params.hpp"

namespace bolt::device_walk {

    namespace {

        // The corners of every piece of every cell, in order: piece i of cell c at 3 (first[c] + i).
        __global__ void gather_kernel(const Cell* cells, const int* first, int n_cells, int n_pieces, V3* corners) {
            const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (g >= n_pieces) {
                return;
            }
            int lo = 0, hi = n_cells - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) / 2;
                if (first[mid] <= g) {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            const Piece& pc = cells[lo].pieces[g - first[lo]];
            // A piece lying in a face is met only at the exit (t = t_hi, outside the open range) or at the entry
            // (t = 0): it is left out, its corners not numbers (an inactive triangle).
            const Real none = __int_as_float(0x7fc00000);
            const V3 out{none, none, none};
            corners[3 * g] = pc.face >= 0 ? out : pc.p0;
            corners[3 * g + 1] = pc.face >= 0 ? out : pc.p1;
            corners[3 * g + 2] = pc.face >= 0 ? out : pc.p2;
        }

        template <class Params> __global__ void put_kernel(Params* at, Params value) {
            *at = value;
        }

    }  // namespace

    void gather_corners(const Cell* cells, const int* first, int n_cells, int n_pieces, V3* corners,
                        cudaStream_t stream) {
        gather_kernel<<<(n_pieces + 255) / 256, 256, 0, stream>>>(cells, first, n_cells, n_pieces, corners);
        check(cudaGetLastError(), "gather_corners");
    }

    void put_params(OptixNearestParams* at, const OptixNearestParams& value, cudaStream_t stream) {
        put_kernel<<<1, 1, 0, stream>>>(at, value);
        check(cudaGetLastError(), "put_params");
    }

    void put_params(OptixWalkParams* at, const OptixWalkParams& value, cudaStream_t stream) {
        put_kernel<<<1, 1, 0, stream>>>(at, value);
        check(cudaGetLastError(), "put_params");
    }

}  // namespace bolt::device_walk
