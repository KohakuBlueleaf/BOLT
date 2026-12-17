// The builder's walks of a triangle region's cell on an NVIDIA GPU (CUDA): the walks of
// build_field_part (unified/build_field.hpp) over the region's ray part, one device thread an
// in-entry, by the same rule with the same keyed numbers, given back as the walks build_field_part
// takes (FieldWalks), every cell of a run in one launch. Optional (CMake option BOLT_WITH_GPU_BUILDER), single
// precision; it refuses by name a region whose content it does not walk.
#pragma once
#include <string>
#include <vector>
#include "bolt/frontend/triangles/region_arrays.hpp"
#include "bolt/unified/build_field.hpp"
#include "bolt/unified/entries.hpp"

namespace bolt {

    // The time of each part of the calls of device_walks, in milliseconds (the device's own clock for
    // upload, walk and download; the host's for the others), and the exits made.
    struct DeviceWalkTimes {
        Real upload = 0.0, walk = 0.0, download = 0.0;
        // The host's parts: the flat arrays made (prepare), the device's memory and stream made and freed
        // (device), the walks put back by in-entry (unpack).
        Real prepare = 0.0, device = 0.0, unpack = 0.0;
        // Of `device`: the memory allocated (the device's and the host's blocks).
        Real allocate = 0.0;
        long exits = 0;
        // The tiers of walks run (1: every in-entry walked once, with a thread's own stack) and the in-entries
        // walked again with a deeper stack (counted once a tier).
        int tiers = 0;
        long walked_again = 0;
        // The most memory of the device a call held at once (its input and output, the exits, the tiers' lists and
        // stacks), in bytes.
        long long device_bytes = 0;
        // walker=optix: the cells' acceleration structures and the walks' pipeline made (host's clock, ms), the
        // structures' bytes, the raygen's and the pipeline's continuation stack (bytes a thread).
        Real structures = 0.0;
        long long structure_bytes = 0;
        unsigned raygen_stack = 0, continuation_stack = 0;
    };

    // The realisation of the walks' search for the nearest piece: the CUDA kernel over the cells' own trees, or OptiX
    // programs tracing the cells' triangles on the ray-tracing hardware (built with OptiX_INSTALL_DIR). A temporary
    // choice for the comparison of the two: one of them is kept.
    enum class DeviceWalker { CUDA, OPTIX };

    // Makes the device ready (its context and the walks' kernel loaded: the cost of the first call) and gives the
    // time taken, in
    // milliseconds of the host's clock.
    Real device_start();

    // The device and the walks' kernel on it (for the record of a run): its SMs, an SM's limits of threads
    // and registers, the warp; the kernel's block, its registers and local memory a thread, and the blocks an
    // SM holds at once.
    struct DeviceFacts {
        int sms = 0, threads_per_sm = 0, registers_per_sm = 0, warp = 0, block = 0, blocks_per_sm = 0,
            registers_per_thread = 0;
        long local_bytes_per_thread = 0;
    };
    DeviceFacts device_facts();

    // "" when the device walks the region, else what of its content it does not walk.
    std::string device_walk_refusal(const RegionArrays& region);

    // One cell to walk: its region's arrays, its geometry and entries (its locator's), its starting lines
    // (field_start_lines). All must outlive the call.
    struct DeviceWalkCell {
        const RegionArrays* region = nullptr;
        const CellGeometry* geometry = nullptr;
        const CellEntries* entries = nullptr;
        const std::vector<std::vector<Line>>* lines = nullptr;
    };

    // The walks of every cell's lines, by cell, in one launch over all their in-entries. Throws
    // std::invalid_argument for a region device_walk_refusal refuses and std::runtime_error for a device
    // error.
    std::vector<FieldWalks> device_walks(const std::vector<DeviceWalkCell>& cells, const FieldBuildCounts& counts,
                                         DeviceWalkTimes* times = nullptr, DeviceWalker walker = DeviceWalker::CUDA);

}  // namespace bolt
