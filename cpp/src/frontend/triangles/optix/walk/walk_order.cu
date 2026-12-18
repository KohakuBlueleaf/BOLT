// The walks' end on the device (order_exits, declared in walked_run.hpp): each in-entry's exits numbered by starting
// line, then key, whatever the order the threads made them in, and the lines' counts made the in-entry's running sums.
#include <cuda_runtime.h>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstdint>

#include "../device_memory.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    namespace {

        constexpr int THREADS = 256;

        // By in-entry: its lines' exits, passes and blocks made running sums, and its exits counted.
        __global__ void sum_lines(Run R, int* exits_of) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e >= R.entries) {
                return;
            }
            int exits = 0, passes = 0, blocks = 0;
            for (int li = R.line_start[e]; li < R.line_start[e + 1]; ++li) {
                exits += R.exits_after[li];
                passes += R.passes_after[li];
                blocks += R.blocks_after[li];
                R.exits_after[li] = exits;
                R.passes_after[li] = passes;
                R.blocks_after[li] = blocks;
            }
            R.ledgers[e].exits = exits;
            exits_of[e] = exits;
        }

        // By in-entry, once its exits are in order: the weight its lines' exits landed so far, exit after exit.
        __global__ void sum_landed(Run R, const int* order, const int* entry_first) {
            const int e = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (e >= R.entries) {
                return;
            }
            V3 landed{0.0, 0.0, 0.0};
            int x = entry_first[e];
            for (int li = R.line_start[e]; li < R.line_start[e + 1]; ++li) {
                for (const int end = entry_first[e] + R.exits_after[li]; x < end; ++x) {
                    const V3 w = R.exits[order[x]].weight;
                    landed = {landed.x + w.x, landed.y + w.y, landed.z + w.z};
                }
                R.landed_after[li] = landed;
            }
        }

        __global__ void exit_keys(Run R, long long made, std::uint64_t* keys, int* order) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k < made) {
                keys[k] = R.exits[k].key;
                order[k] = static_cast<int>(k);
            }
        }

        __global__ void exit_lines(Run R, long long made, const int* order, unsigned int* lines) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k < made) {
                lines[k] = static_cast<unsigned int>(R.exits[order[k]].line);
            }
        }

        __global__ void exit_seqs(Run R, long long made, const int* order, const int* entry_first) {
            const long long k = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (k < made) {
                Exit& x = R.exits[order[k]];
                x.seq = static_cast<int>(k) - entry_first[x.entry];
            }
        }

        int blocks_of(long long n) {
            return static_cast<int>(std::max<long long>(1, (n + THREADS - 1) / THREADS));
        }

    }  // namespace

    std::size_t order_exits(const Run& run, std::size_t lines, unsigned long long made, cudaStream_t s) {
        const std::size_t n = static_cast<std::size_t>(made);
        const std::size_t n_e = static_cast<std::size_t>(run.entries);
        int line_bits = 1;
        while (line_bits < 32 && (std::size_t{1} << line_bits) <= lines) {
            ++line_bits;
        }
        // The scratch: the in-entries' exits and first exits, the exits' keys, orders and lines (twice each), the
        // sorts' and the scan's own.
        std::size_t key_bytes = 0, line_bytes = 0, scan_bytes = 0;
        check(cub::DeviceRadixSort::SortPairs(nullptr, key_bytes, static_cast<const std::uint64_t*>(nullptr),
                                              static_cast<std::uint64_t*>(nullptr), static_cast<const int*>(nullptr),
                                              static_cast<int*>(nullptr), n, 0, 64, s),
              "the exits' sort");
        check(cub::DeviceRadixSort::SortPairs(nullptr, line_bytes, static_cast<const unsigned int*>(nullptr),
                                              static_cast<unsigned int*>(nullptr), static_cast<const int*>(nullptr),
                                              static_cast<int*>(nullptr), n, 0, line_bits, s),
              "the exits' sort");
        check(cub::DeviceScan::ExclusiveSum(nullptr, scan_bytes, static_cast<int*>(nullptr), static_cast<int*>(nullptr),
                                            n_e + 1, s),
              "the exits' scan");
        Layout layout;
        const std::size_t at_exits = layout.place<int>(n_e + 1), at_first = layout.place<int>(n_e + 1),
                          at_keys = layout.place<std::uint64_t>(2 * n), at_order = layout.place<int>(2 * n),
                          at_lines = layout.place<unsigned int>(2 * n),
                          at_temp = layout.place<char>(std::max({key_bytes, line_bytes, scan_bytes}));
        // Ordered on the stream (cudaFree would wait for the whole device), from the device's pool, which keeps what
        // it was given between runs.
        int device = 0;
        cudaMemPool_t pool = nullptr;
        check(cudaGetDevice(&device), "cudaGetDevice");
        check(cudaDeviceGetDefaultMemPool(&pool, device), "cudaDeviceGetDefaultMemPool");
        unsigned long long keep = ~0ULL;
        check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep), "cudaMemPoolSetAttribute");
        char* b = nullptr;
        check(cudaMallocAsync(reinterpret_cast<void**>(&b), layout.size, s), "cudaMallocAsync");
        int* exits_of = reinterpret_cast<int*>(b + at_exits);
        int* entry_first = reinterpret_cast<int*>(b + at_first);
        std::uint64_t* keys = reinterpret_cast<std::uint64_t*>(b + at_keys);
        int* order = reinterpret_cast<int*>(b + at_order);
        unsigned int* line_of = reinterpret_cast<unsigned int*>(b + at_lines);
        void* temp = b + at_temp;
        const std::size_t temp_bytes = layout.size - at_temp;
        const long long m = static_cast<long long>(n);
        check(cudaMemsetAsync(exits_of + n_e, 0, sizeof(int), s), "cudaMemset");
        sum_lines<<<blocks_of(static_cast<long long>(n_e)), THREADS, 0, s>>>(run, exits_of);
        std::size_t bytes = temp_bytes;
        check(cub::DeviceScan::ExclusiveSum(temp, bytes, exits_of, entry_first, n_e + 1, s), "the exits' scan");
        if (n > 0) {
            // By key, then (stably) by starting line: each in-entry's exits together, by starting line, then key.
            exit_keys<<<blocks_of(m), THREADS, 0, s>>>(run, m, keys, order);
            bytes = temp_bytes;
            check(cub::DeviceRadixSort::SortPairs(temp, bytes, keys, keys + n, order, order + n, n, 0, 64, s),
                  "the exits' sort by key");
            exit_lines<<<blocks_of(m), THREADS, 0, s>>>(run, m, order + n, line_of);
            bytes = temp_bytes;
            check(cub::DeviceRadixSort::SortPairs(temp, bytes, line_of, line_of + n, order + n, order, n, 0, line_bits,
                                                  s),
                  "the exits' sort by line");
            exit_seqs<<<blocks_of(m), THREADS, 0, s>>>(run, m, order, entry_first);
        }
        sum_landed<<<blocks_of(static_cast<long long>(n_e)), THREADS, 0, s>>>(run, order, entry_first);
        check(cudaGetLastError(), "the exits' order");
        check(cudaFreeAsync(b, s), "cudaFreeAsync");
        check(cudaStreamSynchronize(s), "the exits' order");
        return layout.size;
    }

}  // namespace bolt::device_walk
