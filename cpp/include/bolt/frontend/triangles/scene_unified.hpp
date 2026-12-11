// A scene as unified cells (docs/implementation.md 5.1): one cell of the triangle kind
// for each of its regions (the pieces the region owns, their materials, its blocked set)
// and the empty space's cell, which the hand-written kind provides as it is, with the
// scene's environment as its source. The camera as the back end's.
#pragma once

#include <memory>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    struct UnifiedScene {
        // The regions' cells in the scene's order, then the empty space's cell.
        std::vector<UnifiedCell> cells;
        CarryCamera camera;
        // By region: the pieces its cell owns and its emitters.
        std::vector<int> pieces, emitters;
        // The pieces dropped as slivers by the clipping (the area, in the scene's units).
        Real dropped_area = 0.0;
    };

    // The scene's cells. A region's counts are the run's override for it if set, else its
    // own if set, else n and K; a region's medium (scene.media) fills its cell. Throws
    // std::invalid_argument for a medium outside its range and what the ownership refuses (a
    // channel of an albedo outside [0, 1), one surface given twice) and std::runtime_error
    // for a two-sided surface lying in a face's plane.
    UnifiedScene unified_scene(std::shared_ptr<const Scene> scene, int n, int K,
                               const std::vector<CellCounts>& counts = {});

    // The scene's pinhole as the back end's camera.
    CarryCamera carry_camera(const Camera& camera);

}  // namespace bolt
