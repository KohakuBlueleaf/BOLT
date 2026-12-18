// The builder's field parts of a triangle region's cells made on an NVIDIA GPU (CUDA): the walks of device_walks and
// what build_field_part (unified/build_field.hpp) makes of them, on the device, every cell of a run at once, reading
// the scene's post inputs (post_inputs.hpp); the pooled beams' grids are made on the device between the two passes.
// Single precision; the sums over many lines are added in no fixed order. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once
#include <vector>

#include "bolt/frontend/triangles/optix/walk/device_walks.hpp"

namespace bolt {

    class PostInputs;

    // The time of each part of device_fields after the walks, in milliseconds (the device's clock for the copies and
    // the kernels, the host's for the others).
    struct DeviceFieldTimes {
        // The post's work arrays taken from the device's pool and zeroed; the exits by in-entry; the lines' tables,
        // the in-entries' products, the hand-on lists and pass 1.
        Real upload = 0.0, sort = 0.0, before_grids = 0.0;
        // The pooled grids: their sides down, the grids made on the host, their cuts and measures up.
        Real grids_download = 0.0, grids_host = 0.0, grids_upload = 0.0;
        // The hand-on lists, pass 2, the beams' statistics and the product in the host's types; the in-entries'
        // starts and the cells' totals down; the product down through the host's slots, appended by cell to its part.
        Real after_grids = 0.0, product_download = 0.0, assemble = 0.0;
        // The memory of the device the post holds besides the walks', in bytes.
        long long device_bytes = 0;
        // The most memory of the device the walks held, before the post.
        long long walk_device_bytes = 0;
    };

    // The device's memory a run of device_fields over `cells` takes for its walks (reserve_device_walks) and its post
    // (its work arrays and product, for the walks' first room of exits), taken once from the device's pool and given
    // back to it, which keeps it. Gives the bytes set aside and the time taken.
    WalkRoom reserve_device_fields(const std::vector<DeviceWalkCell>& cells, const WalkStructures& structures,
                                   const PostInputs& post, const FieldBuildCounts& counts);

    // The field parts (no FieldPart: with_part false) of every cell, by cell; `walks`, when given, gets the walks
    // they were made from (device_walks', traced against `structures`, reading `inputs`), the post reading `post`
    // (all made from the same cells, in the same order). Throws as device_walks does.
    std::vector<BuiltFieldPart> device_fields(const std::vector<DeviceWalkCell>& cells,
                                              const WalkStructures& structures, const WalkInputs& inputs,
                                              const PostInputs& post, const FieldBuildCounts& counts,
                                              DeviceWalkTimes* times = nullptr, DeviceFieldTimes* field_times = nullptr,
                                              std::vector<FieldWalks>* walks = nullptr);

}  // namespace bolt
