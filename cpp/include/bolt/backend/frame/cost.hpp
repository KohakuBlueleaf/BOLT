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
        // The pixels of the picture (what the PER PIXEL rows of the class table grow with).
        long pixels = 0;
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

    // Prints the cost of a frame by CLASS, each class in a column of its own (docs/implementation.md
    // 6, the cost table): raster cells, vector operations (the geometric units), events, drawn
    // samples, matrix multiply-adds, line segments (SPACE: made once for the scene; PIXEL: a pixel's),
    // look-ups (SPACE, PIXEL) and the values stored; a row a stage, marked FIXED or PER PIXEL and
    // CACHEABLE or not; the combined equivalent in vector operations with its conversion; the four
    // sums (fixed or per pixel x cacheable or not); and the last line, the frame's line segments
    // against path tracing's for the same picture at one sample a pixel (the pixels x the mean events a
    // pixel the reader counted x 2: a chain segment and a connection an event). `read` null: the
    // stages of the frame only.
    void print_cost_classes(std::FILE* out, const FrameResult& frame, const ReadCost* read = nullptr);

}  // namespace bolt
