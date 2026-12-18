// The post's inputs held on the device across runs (post_inputs.hpp; private to frontend/triangles/optix): the block
// and its arrays, the host's copy of the cells' numbering and the run's counts, and the host's page-locked room the
// product comes down through (post_host.cpp): the in-entries' starts and the cells' totals, then the slots the product
// passes through in turn.
#pragma once
#include <cstddef>
#include <vector>

#include "../device_memory.hpp"
#include "post_arrays.hpp"

namespace bolt::device_walk {

    // The slots of the product's way down and the bytes of each: a slot is copied into while the host reads the
    // others (four slots of 8 MiB: 13 GB/s through them, 32 MiB of page-locked memory).
    constexpr int DOWN_SLOTS = 4;
    constexpr std::size_t SLOT_BYTES = std::size_t{8} << 20;

    struct ResidentPost {
        DeviceBlock block;
        // The device's arrays (Post's fields of the same names).
        const PostCell* cells = nullptr;
        const PostPiece* pieces = nullptr;
        const int *in_piece = nullptr, *in_square = nullptr, *out_piece = nullptr, *out_square = nullptr;
        const Real* start_cuts = nullptr;
        // The host's: by cell its numbering; the run's in-entries, pieces, start cuts, outcome tables' numbers,
        // pooled beams and own beams.
        std::vector<PostCell> host_cells;
        int entries = 0, pieces_count = 0, start_cut_count = 0;
        long long tables = 0;
        int pooled = 0, own = 0;
        // The host's page-locked room: the in-entries' exit and hand-on starts (entries + 1 each), the cells' totals
        // (CELL_TOTALS each), then DOWN_SLOTS slots of SLOT_BYTES.
        PinnedBlock host;
        std::size_t host_size = 0;
        int* exit_start = nullptr;
        int* hand_start = nullptr;
        unsigned long long* totals = nullptr;
        char* slots = nullptr;
        Real ms = 0.0;
    };

}  // namespace bolt::device_walk
