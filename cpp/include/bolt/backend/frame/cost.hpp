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

    // The row of a read: lines = primary + lattice lines + connections, segments = the
    // answers asked, events = the camera's and the lattices' events, draws = the lines drawn
    // at them; the reads of the field as one value each.
    StageCost read_row(const ReadCost& read);

    // Makes a row whole, once, as the frame closes it: the faces the lines' steps tested
    // (the channels) are booked as a geometric operation, and the multiply-adds and the
    // stored values are the sums of their lists (a row with no list keeps what it set).
    void settle_cost(StageCost& cost);

    // Prints the table of the frame's stages in the order they ran (assembly, the
    // builder, the channels, the stages before the loop, the loop, the stages after it),
    // each row's counts by unit, by matrix and by holder under it, the frame's totals by
    // class and, when given, the read and the totals with it.
    void print_cost_table(std::FILE* out, const FrameResult& frame,
                          const ReadCost* read = nullptr);

}  // namespace bolt
