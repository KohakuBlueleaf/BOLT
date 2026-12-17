// The walks of a cell's in-entries on the device by CUDA, one thread an in-entry (walk_device.cuh), the nearest piece
// found in the cell's own tree (TreeNearest).
#include "walk_device.cuh"

namespace bolt::device_walk {

    namespace {

        // The walks' block, and the blocks of the first walk an SM holds at once: its registers are capped to fit
        // them (the later walks, few in-entries with long walks, keep all theirs).
        constexpr int BLOCK = 128;
        constexpr int FIRST_BLOCKS_PER_SM = 5;

        // The first walk: every in-entry (or the listed ones), a thread's own stack.
        __global__ void __launch_bounds__(BLOCK, FIRST_BLOCKS_PER_SM) walk_entries(Run R) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= R.walked) {
                return;
            }
            const int e = R.list ? R.list[k] : k;
            Pending stack[LOCAL_PENDING];
            if (!walk_entry(R, e, stack, LOCAL_PENDING, TreeNearest{})) {
                R.overflow[atomicAdd(R.overflowed, 1U)] = e;
            }
        }

        // A later walk: the listed in-entries again, each with `room` pending lines of the run's stacks.
        __global__ void walk_entries_again(Run R) {
            const int k = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (k >= R.walked) {
                return;
            }
            const int e = R.list[k];
            if (!walk_entry(R, e, R.stacks + static_cast<std::size_t>(k) * static_cast<std::size_t>(R.room), R.room,
                            TreeNearest{})) {
                R.overflow[atomicAdd(R.overflowed, 1U)] = e;
            }
        }

    }  // namespace

    Facts facts() {
        int device = 0;
        cudaGetDevice(&device);
        cudaDeviceProp p{};
        cudaGetDeviceProperties(&p, device);
        cudaFuncAttributes a{};
        cudaFuncGetAttributes(&a, walk_entries);
        int blocks = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, walk_entries, BLOCK, 0);
        return {p.multiProcessorCount,
                p.maxThreadsPerMultiProcessor,
                p.regsPerMultiprocessor,
                p.warpSize,
                BLOCK,
                blocks,
                a.numRegs,
                static_cast<long>(a.localSizeBytes)};
    }

    void load_walks() {
        cudaFuncAttributes attributes;
        cudaFuncGetAttributes(&attributes, walk_entries);
        cudaFuncGetAttributes(&attributes, walk_entries_again);
    }

    void launch_walks(const Run& run, void* stream) {
        constexpr int threads = BLOCK;
        const int n = run.walked;
        const int blocks = (n + threads - 1) / threads;
        if (blocks == 0) {
            return;
        }
        if (run.tier == 0) {
            walk_entries<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(run);
        } else {
            walk_entries_again<<<blocks, threads, 0, static_cast<cudaStream_t>(stream)>>>(run);
        }
    }

}  // namespace bolt::device_walk
