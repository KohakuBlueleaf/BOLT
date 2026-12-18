// The walks' inputs held on the device across runs (walk_inputs.hpp; private to frontend/triangles/optix): the block
// and, by cell, the walk's view of it (Cell, with the locator's grids left to the run) and its faces' first LineFace.
#pragma once
#include <cstddef>
#include <vector>

#include "bolt/scene/types.hpp"
#include "../device_memory.hpp"
#include "start_lines.hpp"
#include "walk_arrays.hpp"

namespace bolt::device_walk {

    struct ResidentInputs {
        DeviceBlock block;
        // By cell: its arrays on the device (cell_start and cell_pieces null: the run's), its faces' first LineFace.
        std::vector<Cell> cells;
        std::vector<int> line_face_first;
        const LineFace* line_faces = nullptr;
        // The scene's textures, their bytes, the sRGB code's linear values (empty when no material reads a texture)
        // and the GGX lobe's six tables (empty when no material has the metallic-roughness law or a coat).
        const Texture* textures = nullptr;
        const unsigned char* texels = nullptr;
        const Real* srgb = nullptr;
        const Real* tables[6] = {};
        // The most lines of weight above 0 an event of the cells' surfaces makes (walk_host.cpp, the tiers' bound).
        int most_lines = 1;
        Real ms = 0.0;
    };

    // The device's kind of a material (walk_arrays.hpp), -1 for one it does not walk.
    int device_kind(const bolt::Material& m);

}  // namespace bolt::device_walk
