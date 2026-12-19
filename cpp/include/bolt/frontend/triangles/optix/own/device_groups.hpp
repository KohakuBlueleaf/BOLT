// The triangles' plane numbers (ownership.hpp, plane_groups) found on an NVIDIA GPU (CUDA): the same numbers, the
// greedy rule made in rounds. Single precision. Optional (BOLT_WITH_GPU_BUILDER).
#pragma once

#include <vector>

#include "bolt/frontend/triangles/optix/own/device_triangles.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // False (and `group` untouched) where the rounds do not end within their limit: the host groups then.
    bool device_plane_groups(const Scene& scene, std::vector<int>& group, DeviceTriangles& triangles);

}  // namespace bolt
