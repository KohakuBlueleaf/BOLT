// The plane grouping's kernels. The test of two triangles is the host's (ownership.cpp, plane_groups), in its order.
#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include "group_arrays.hpp"

namespace bolt::device_group {

    namespace {

        constexpr int WIDTH = 128;

        struct V3 {
            Real x, y, z;
        };
        __device__ __forceinline__ V3 sub(V3 a, V3 b) {
            return {a.x - b.x, a.y - b.y, a.z - b.z};
        }
        __device__ __forceinline__ Real dot(V3 a, V3 b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        }
        __device__ __forceinline__ Real magnitude(Real a) {
            return a < 0 ? -a : a;
        }
        __device__ __forceinline__ V3 at3(const Real* v, int i) {
            return {v[3 * i], v[3 * i + 1], v[3 * i + 2]};
        }
        __device__ __forceinline__ V3 corner(const Arrays& in, int t, int k) {
            return at3(in.corners, 3 * t + k);
        }

        constexpr std::int64_t HALF = std::int64_t(1) << 20;
        __device__ __forceinline__ std::uint64_t pack(std::int64_t x, std::int64_t y, std::int64_t z) {
            return static_cast<std::uint64_t>(x + HALF) << 42 | static_cast<std::uint64_t>(y + HALF) << 21 |
                   static_cast<std::uint64_t>(z + HALF);
        }
        __device__ __forceinline__ std::uint64_t run_of(int cell, std::int64_t bin) {
            return static_cast<std::uint64_t>(cell) << 32 | static_cast<std::uint32_t>(bin + (std::int64_t(1) << 31));
        }
        // The window of offsets along a cell's m within which a triangle of the cell can take another, and the
        // width of the cell's bins (the second tolerance is for the rounding of the offsets).
        __device__ __forceinline__ Real window(const Arrays& in, int cell) {
            return 2 * in.tolerance + in.diagonal * in.spread[cell];
        }
        __device__ __forceinline__ std::int64_t bin_of(Real offset, Real width) {
            return static_cast<std::int64_t>(floor(offset / width));
        }
        // The first place of sorted[0 .. n) not below key.
        __device__ __forceinline__ int lower(const std::uint64_t* sorted, int n, std::uint64_t key) {
            int lo = 0, hi = n;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (sorted[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        __global__ void normal_kernel(Arrays in, int* order) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const V3 p0 = corner(in, i, 0), a = sub(corner(in, i, 1), p0), b = sub(corner(in, i, 2), p0);
            const V3 c = {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
            const Real inverse = Real(1) / sqrt(dot(c, c));
            const V3 m = {inverse * c.x, inverse * c.y, inverse * c.z};
            in.normals[3 * i] = m.x;
            in.normals[3 * i + 1] = m.y;
            in.normals[3 * i + 2] = m.z;
            in.keys[i] =
                pack(static_cast<std::int64_t>(floor(m.x / in.grid)), static_cast<std::int64_t>(floor(m.y / in.grid)),
                     static_cast<std::int64_t>(floor(m.z / in.grid)));
            order[i] = i;
        }

        // flag[k]: 1 where sorted_keys[k] starts a new value.
        __global__ void head_kernel(const std::uint64_t* sorted_keys, int count, int* flag) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k < count) {
                flag[k] = k == 0 || sorted_keys[k] != sorted_keys[k - 1];
            }
        }
        __global__ void cell_kernel(Arrays in, const std::uint64_t* sorted_keys, const int* sorted, const int* number) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= in.triangles) {
                return;
            }
            const int cell = number[k] - 1;
            in.cell_of[sorted[k]] = cell;
            if (k == 0 || sorted_keys[k] != sorted_keys[k - 1]) {
                in.cell_key[cell] = sorted_keys[k];
                in.cell_first[cell] = sorted[k];
                in.spread[cell] = 0;
            }
        }
        __global__ void spread_kernel(Arrays in) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const int cell = in.cell_of[i];
            const V3 d = sub(at3(in.normals, i), at3(in.normals, in.cell_first[cell]));
            const Real value = sqrt(dot(d, d));
            // The largest of non-negative reals: their bits order as they do.
            atomicMax(reinterpret_cast<int*>(in.spread + cell), __float_as_int(value));
        }
        __global__ void bin_kernel(Arrays in, std::uint64_t* keys, int* order) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= in.triangles) {
                return;
            }
            const int cell = in.cell_of[i];
            const Real offset = dot(corner(in, i, 0), at3(in.normals, in.cell_first[cell]));
            keys[i] = run_of(cell, bin_of(offset, window(in, cell)));
            order[i] = i;
        }
        __global__ void run_kernel(Arrays in, const std::uint64_t* sorted_keys, const int* number) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k >= in.triangles) {
                return;
            }
            if (k == 0 || sorted_keys[k] != sorted_keys[k - 1]) {
                in.run_key[number[k] - 1] = sorted_keys[k];
                in.run_start[number[k] - 1] = k;
            }
            if (k == in.triangles - 1) {
                in.run_start[number[k]] = in.triangles;
            }
        }

        __device__ __forceinline__ int cell_at(const Arrays& in, std::uint64_t key) {
            const int at = lower(in.cell_key, in.cells, key);
            return at < in.cells && in.cell_key[at] == key ? at : -1;
        }
        // The cells a triangle of cell c can be taken from: those around its normal's cell and around the cells its
        // opposite normal can lie in.
        __global__ void near_kernel(Arrays in) {
            const int c = blockIdx.x * blockDim.x + threadIdx.x;
            if (c >= in.cells) {
                return;
            }
            const std::uint64_t key = in.cell_key[c], mask = (std::uint64_t(1) << 21) - 1;
            const std::int64_t x = static_cast<std::int64_t>(key >> 42 & mask) - HALF,
                               y = static_cast<std::int64_t>(key >> 21 & mask) - HALF,
                               z = static_cast<std::int64_t>(key & mask) - HALF;
            int* near = in.near + static_cast<std::size_t>(c) * NEIGHBOURS;
            int n = 0;
            for (int a = -1; a <= 1; ++a) {
                for (int b = -1; b <= 1; ++b) {
                    for (int d = -1; d <= 1; ++d) {
                        const int at = cell_at(in, pack(x + a, y + b, z + d));
                        if (at >= 0) {
                            near[n++] = at;
                        }
                    }
                }
            }
            // index(-v) is -index(v) - 1, or -index(v) on a grid line.
            for (std::int64_t a = -x - 2; a <= -x + 1; ++a) {
                for (std::int64_t b = -y - 2; b <= -y + 1; ++b) {
                    for (std::int64_t d = -z - 2; d <= -z + 1; ++d) {
                        if (llabs(a - x) <= 1 && llabs(b - y) <= 1 && llabs(d - z) <= 1) {
                            continue;
                        }
                        const int at = cell_at(in, pack(a, b, d));
                        if (at >= 0) {
                            near[n++] = at;
                        }
                    }
                }
            }
            in.near_count[c] = n;
        }

        __global__ void round_kernel(Arrays in, const int* open, int count, int* next, int* counter) {
            const int at = blockIdx.x * blockDim.x + threadIdx.x;
            if (at >= count) {
                return;
            }
            const int j = open[at], home = in.cell_of[j];
            const V3 mj = at3(in.normals, j), q0 = corner(in, j, 0), q1 = corner(in, j, 1), q2 = corner(in, j, 2);
            int best = j;  // the smallest i < j that takes j and is not taken
            int best_state = 0;
            const int seen = in.from[j];
            const bool known = seen >= 0 && in.state[seen] < 0;
            if (known) {
                best = seen;
                best_state = in.state[seen];
            }
            for (int n = 0; !known && n < in.near_count[home]; ++n) {
                const int c = in.near[static_cast<std::size_t>(home) * NEIGHBOURS + n];
                if (in.cell_first[c] >= best) {
                    continue;
                }
                const V3 mc = at3(in.normals, in.cell_first[c]);
                const Real width = window(in, c), offset = dot(q0, mc);
                const std::int64_t last = bin_of(offset + width, width);
                const std::uint64_t until = run_of(c, last);
                for (int r = lower(in.run_key, in.runs, run_of(c, bin_of(offset - width, width)));
                     r < in.runs && in.run_key[r] <= until; ++r) {
                    // The run's triangles in their order: from the first after the one seen.
                    int k = in.run_start[r], past = in.run_start[r + 1];
                    while (k < past) {
                        const int mid = (k + past) / 2;
                        if (in.entries[mid] <= seen) {
                            k = mid + 1;
                        } else {
                            past = mid;
                        }
                    }
                    for (; k < in.run_start[r + 1]; ++k) {
                        const int i = in.entries[k];
                        if (i >= best) {
                            break;
                        }
                        const int state = in.state[i];
                        if (state >= 0) {
                            continue;  // taken: it leads nothing
                        }
                        const V3 m = at3(in.normals, i), o = corner(in, i, 0);
                        if (magnitude(dot(mj, m)) < in.least_dot || !(magnitude(dot(sub(q0, o), m)) <= in.tolerance) ||
                            !(magnitude(dot(sub(q1, o), m)) <= in.tolerance) ||
                            !(magnitude(dot(sub(q2, o), m)) <= in.tolerance)) {
                            continue;
                        }
                        best = i;
                        best_state = state;
                        break;
                    }
                }
            }
            in.from[j] = best < j ? best : -1;
            if (best == j) {
                in.state[j] = LEADS;
            } else if (best_state == LEADS) {
                in.state[j] = best;
            } else {
                next[atomicAdd(counter, 1)] = j;
            }
        }

        __global__ void open_kernel(int* open, int count) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count) {
                open[i] = i;
            }
        }
        __global__ void leader_kernel(Arrays in, int* flag) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < in.triangles) {
                flag[i] = in.state[i] == LEADS;
            }
        }
        __global__ void group_kernel(Arrays in, const int* number, int* group) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < in.triangles) {
                group[i] = number[in.state[i] == LEADS ? i : in.state[i]] - 1;
            }
        }

        int blocks(int count) {
            return (count + WIDTH - 1) / WIDTH;
        }

        void* scan_space = nullptr;
        std::size_t scan_size = 0;

        // values[k] replaced by the sum of values[0 .. k]; the last one returned.
        int scanned(int* values, int count) {
            std::size_t bytes = scan_size;
            cub::DeviceScan::InclusiveSum(scan_space, bytes, values, values, count);
            int total = 0;
            cudaMemcpy(&total, values + count - 1, sizeof(int), cudaMemcpyDeviceToHost);
            return total;
        }

    }  // namespace

    void set_scan_space(void* temporary, std::size_t bytes) {
        scan_space = temporary;
        scan_size = bytes;
    }
    std::size_t scan_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr), count);
        return bytes;
    }
    std::size_t sort_bytes(int count) {
        std::size_t bytes = 0;
        cub::DeviceRadixSort::SortPairs(nullptr, bytes, static_cast<const std::uint64_t*>(nullptr),
                                        static_cast<std::uint64_t*>(nullptr), static_cast<const int*>(nullptr),
                                        static_cast<int*>(nullptr), count);
        return bytes;
    }
    void sort_pairs(void* temporary, std::size_t bytes, const std::uint64_t* keys, std::uint64_t* sorted_keys,
                    const int* values, int* sorted_values, int count) {
        cub::DeviceRadixSort::SortPairs(temporary, bytes, keys, sorted_keys, values, sorted_values, count);
    }

    void normals_and_keys(const Arrays& in, int* order) {
        normal_kernel<<<blocks(in.triangles), WIDTH>>>(in, order);
    }
    int number_cells(const Arrays& in, const std::uint64_t* sorted_keys, const int* sorted, int* scratch) {
        head_kernel<<<blocks(in.triangles), WIDTH>>>(sorted_keys, in.triangles, scratch);
        const int cells = scanned(scratch, in.triangles);
        cell_kernel<<<blocks(in.triangles), WIDTH>>>(in, sorted_keys, sorted, scratch);
        return cells;
    }
    void spreads(const Arrays& in) {
        spread_kernel<<<blocks(in.triangles), WIDTH>>>(in);
    }
    void bin_keys(const Arrays& in, std::uint64_t* keys, int* order) {
        bin_kernel<<<blocks(in.triangles), WIDTH>>>(in, keys, order);
    }
    int number_runs(const Arrays& in, const std::uint64_t* sorted_keys, int* scratch) {
        head_kernel<<<blocks(in.triangles), WIDTH>>>(sorted_keys, in.triangles, scratch);
        const int runs = scanned(scratch, in.triangles);
        run_kernel<<<blocks(in.triangles), WIDTH>>>(in, sorted_keys, scratch);
        return runs;
    }
    void neighbours(const Arrays& in) {
        near_kernel<<<blocks(in.cells), WIDTH>>>(in);
    }
    void open_all(int* open, int count) {
        open_kernel<<<blocks(count), WIDTH>>>(open, count);
    }
    int round(const Arrays& in, const int* open, int count, int* next, int* counter) {
        cudaMemset(counter, 0, sizeof(int));
        round_kernel<<<blocks(count), WIDTH>>>(in, open, count, next, counter);
        int left = 0;
        cudaMemcpy(&left, counter, sizeof(int), cudaMemcpyDeviceToHost);
        return left;
    }
    void number_groups(const Arrays& in, int* scratch, int* group) {
        leader_kernel<<<blocks(in.triangles), WIDTH>>>(in, scratch);
        scanned(scratch, in.triangles);
        group_kernel<<<blocks(in.triangles), WIDTH>>>(in, scratch, group);
    }

}  // namespace bolt::device_group
