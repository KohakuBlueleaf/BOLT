// The sums of a batch of out-entries on the device: the hash table emptied, its entries listed in the order (column,
// entry), and by column the spread of its landings (table_effect of the piece's quarters by the faces they land on).
#include <cub/device/device_radix_sort.cuh>

#include "../device_memory.hpp"
#include "table_geometry.cuh"

namespace bolt::device_table {

    namespace {

        __global__ void clear_kernel(Batch b) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
            if (i <= static_cast<std::size_t>(b.slot_mask)) {
                b.slots[i] = {~0ULL, {0, 0, 0, 0, 0}, 0};
            }
        }
        // The places held, each block's one after another, with their keys.
        __global__ void list_kernel(Batch b, unsigned long long* keys, int* at, int* taken) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * THREADS + threadIdx.x;
            const bool held = i <= static_cast<std::size_t>(b.slot_mask) && b.slots[i].key != ~0ULL;
            const int lane = threadIdx.x % 32;
            const unsigned int mask = __ballot_sync(0xffffffffU, held);
            int first = 0;
            if (lane == 0 && mask != 0) {
                first = atomicAdd(taken, __popc(mask));
            }
            first = __shfl_sync(0xffffffffU, first, 0);
            if (held) {
                const int k = first + __popc(mask & ((1U << lane) - 1U));
                keys[k] = b.slots[i].key;
                at[k] = static_cast<int>(i);
            }
        }
        __global__ void values_kernel(Batch b, const int* at, int n, Real* values) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i < n) {
                for (int k = 0; k < 5; ++k) {
                    values[static_cast<std::size_t>(k) * n + i] = b.slots[at[i]].v[k];
                }
            }
        }

        __global__ void spread_kernel(TableScene sc, Batch b, Real* spread) {
            const int i = blockIdx.x * THREADS + threadIdx.x;
            if (i >= b.columns) {
                return;
            }
            const int col = b.column + i;
            const int classes = sc.meet_first[col + 1] - sc.meet_first[col] + 1;
            const Real* t =
                b.classes + 4 * (static_cast<std::size_t>(sc.meet_first[col] - sc.meet_first[b.column]) + i);
            Real row[4] = {0, 0, 0, 0}, total = 0, phi = 0;
            for (int k = 0; k < classes; ++k) {
                for (int s = 0; s < 4; ++s) {
                    row[s] += t[4 * k + s];
                    total += t[4 * k + s];
                }
            }
            if (total > 0) {
                for (int k = 0; k < classes; ++k) {
                    const Real c = t[4 * k] + t[4 * k + 1] + t[4 * k + 2] + t[4 * k + 3];
                    for (int s = 0; s < 4; ++s) {
                        const Real rc = row[s] * c;
                        if (rc > 0) {
                            const Real d = t[4 * k + s] - rc / total;
                            phi += d * d / rc;
                        }
                    }
                }
            }
            spread[i] = phi;
        }

    }  // namespace

    void clear_sums(const Batch& batch, cudaStream_t s) {
        clear_kernel<<<batch.slot_mask / THREADS + 1, THREADS, 0, s>>>(batch);
        const std::size_t classes = static_cast<std::size_t>(batch.class_count) * 4 * sizeof(Real);
        device_walk::check(cudaMemsetAsync(batch.classes, 0, classes, s), "the classes emptied");
        device_walk::check(cudaMemsetAsync(batch.sums, 0, sizeof(ColumnSums) * batch.columns, s), "the sums emptied");
    }
    std::size_t sort_bytes(int room) {
        std::size_t bytes = 0;
        cub::DoubleBuffer<unsigned long long> k(nullptr, nullptr);
        cub::DoubleBuffer<int> v(nullptr, nullptr);
        device_walk::check(cub::DeviceRadixSort::SortPairs(nullptr, bytes, k, v, room), "the sort's room");
        return bytes;
    }
    void sort_entries(const Batch& batch, int n, unsigned long long* keys, unsigned long long* keys_alt, int* at,
                      int* at_alt, char* scratch, std::size_t scratch_bytes, Real* values, cudaStream_t s) {
        device_walk::check(cudaMemsetAsync(&batch.count->used, 0, sizeof(int), s), "the count emptied");
        list_kernel<<<batch.slot_mask / THREADS + 1, THREADS, 0, s>>>(batch, keys_alt, at_alt, &batch.count->used);
        cub::DoubleBuffer<unsigned long long> k(keys_alt, keys);
        cub::DoubleBuffer<int> v(at_alt, at);
        device_walk::check(cub::DeviceRadixSort::SortPairs(scratch, scratch_bytes, k, v, n, 0, 64, s), "the sort");
        if (k.Current() != keys) {
            device_walk::check(
                cudaMemcpyAsync(keys, k.Current(), sizeof(unsigned long long) * n, cudaMemcpyDeviceToDevice, s),
                "the keys");
        }
        values_kernel<<<(n + THREADS - 1) / THREADS, THREADS, 0, s>>>(batch, v.Current(), n, values);
    }
    void spreads(const TableScene& scene, const Batch& batch, Real* spread, cudaStream_t s) {
        spread_kernel<<<(batch.columns + THREADS - 1) / THREADS, THREADS, 0, s>>>(scene, batch, spread);
    }

}  // namespace bolt::device_table
