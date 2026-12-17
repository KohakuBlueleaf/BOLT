// The device walks' nearest-hit query answered two ways over the same cells, for comparison: the CUDA search of the
// cells' own trees (walk_kernel.cu's nearest) and OptiX's traversal (optix_nearest.hpp). Optional with the builder's
// OptiX side (OptiX_INSTALL_DIR given).
#pragma once
#include <vector>

#include "bolt/frontend/triangles/optix/device_walks.hpp"

namespace bolt {

    // Prints, for queries of four kinds made from the cells' start lines (the first segment of every start line; from
    // its first hit on, the line going on through the piece and the line mirrored by it, both skipping its plane; the
    // same line again past its first hit), how the two answers agree: identical, the same piece at another t, another
    // piece (by t ties and by the distance of the line from the triangles' edges), a miss of one; whether a launch
    // captured into a CUDA graph gives the same hits; and the queries a millisecond of each, `repeat` times.
    void print_nearest_comparison(const std::vector<DeviceWalkCell>& cells, const FieldBuildCounts& counts, int repeat);

}  // namespace bolt
