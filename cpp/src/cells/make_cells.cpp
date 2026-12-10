#include "bolt/cells/make_cells.hpp"

#include "bolt/cells/triangle_cell.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    std::vector<std::unique_ptr<Cell>> make_cells(const Scene& scene,
                                                  const Ownership& own) {
        std::vector<std::unique_ptr<Cell>> cells;
        const int cut = sharp_chain_cut(largest_albedo(scene));
        for (std::size_t r = 0; r < scene.regions.size(); ++r) {
            cells.push_back(std::make_unique<TriangleCell>(
                scene.regions[r], own.cells[r], scene.materials, cut));
        }
        return cells;
    }

}  // namespace bolt
