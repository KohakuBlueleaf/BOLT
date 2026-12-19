// The pieces' neighbours (backend/interface, piece_neighbours and piece_neighbours_across) found on an NVIDIA GPU
// (CUDA): the same pairs with the same shared lengths, both kinds in one pass. Single precision. Optional
// (BOLT_WITH_GPU_BUILDER).
#pragma once

#include "bolt/backend/assembly/assemble.hpp"

namespace bolt {

    PieceNeighbours device_piece_neighbours(const Interface& itf);

}  // namespace bolt
