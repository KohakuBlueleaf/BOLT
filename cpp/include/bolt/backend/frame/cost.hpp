// The cost of a run by stage (docs/implementation.md 6, the frame): counts, each class
// apart (lines and segments; matrix multiply-adds; stored values), the time beside.
#pragma once

#include <cstdio>

#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/stats.hpp"

namespace bolt {

    // What a picture's read counted, given to the table as its own row: the primary lines
    // (the camera's, a pixel's samples) and the read's stats.
    struct ReadCost {
        ReadStats stats;
        long primary_lines = 0;
        Real seconds = 0.0;
    };

    // The row of a read: lines = primary + lattice lines, segments = the answers asked,
    // the rest in the note (connections, reads).
    StageCost read_row(const ReadCost& read);

    // Prints the table of the frame's stages in the order they ran (assembly, the
    // builder, the stages before the loop, the loop, the stages after it) and, when
    // given, the read.
    void print_cost_table(std::FILE* out, const FrameResult& frame,
                          const ReadCost* read = nullptr);

}  // namespace bolt
