// The device's memory and clock as the host side of the device's work holds them (private to
// frontend/triangles/optix): a block of the device's or the host's memory freed with its owner, a pair of the
// device's events, a status checked.
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>

#include "bolt/core/real.hpp"

namespace bolt::device_walk {

    using Clock = std::chrono::steady_clock;

    inline Real ms_since(Clock::time_point t) {
        return std::chrono::duration<Real, std::milli>(Clock::now() - t).count();
    }

    inline void check(cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw std::runtime_error(std::string("device_walks: ") + what + ": " + cudaGetErrorString(status));
        }
    }

    // A pair of the device's events, read in milliseconds.
    struct Timer {
        cudaEvent_t begin = nullptr, end = nullptr;
        Timer() {
            check(cudaEventCreate(&begin), "cudaEventCreate");
            check(cudaEventCreate(&end), "cudaEventCreate");
        }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;
        ~Timer() {
            cudaEventDestroy(begin);
            cudaEventDestroy(end);
        }
        Real elapsed() const {
            static_assert(sizeof(Real) == sizeof(0.0F), "the device walks are built in single precision");
            Real ms = 0.0;
            check(cudaEventElapsedTime(&ms, begin, end), "cudaEventElapsedTime");
            return ms;
        }
    };

    // Memory of the device, or of the host, freed with its owner. The host's is ordinary (pageable) memory:
    // a block of page-locked memory copies faster (4 ms against 7 ms up, 3 against 14-22 down for the
    // workshop's 160 000 entries) but takes 56-67 ms to allocate, more than it saves in one call; for the
    // reading room's product (287 MB) it takes 142 ms to allocate and 38 to free and copies no faster (32 ms).
    struct DeviceBlock {
        char* data = nullptr;
        std::size_t size = 0;
        DeviceBlock() = default;
        DeviceBlock(const DeviceBlock&) = delete;
        DeviceBlock& operator=(const DeviceBlock&) = delete;
        ~DeviceBlock() {
            if (data) {
                cudaFree(data);
            }
        }
        void allocate(std::size_t bytes) {
            if (data) {
                cudaFree(data);
                data = nullptr;
                size = 0;
            }
            check(cudaMalloc(&data, std::max<std::size_t>(bytes, 1)), "cudaMalloc");
            size = std::max<std::size_t>(bytes, 1);
        }
    };
    struct HostBlock {
        char* data = nullptr;
        HostBlock() = default;
        HostBlock(const HostBlock&) = delete;
        HostBlock& operator=(const HostBlock&) = delete;
        ~HostBlock() { std::free(data); }
        void allocate(std::size_t bytes) {
            std::free(data);
            data = static_cast<char*>(std::malloc(std::max<std::size_t>(bytes, 1)));
        }
    };

    // Places arrays one after another in a block (each at a multiple of 256 bytes).
    struct Layout {
        std::size_t size = 0;
        template <class T> std::size_t place(std::size_t count) {
            const std::size_t at = size;
            size += (count * sizeof(T) + 255) / 256 * 256;
            return at;
        }
    };

}  // namespace bolt::device_walk
