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
        // What the pixels' own walks counted (PIXEL: grows with the pixels).
        ReadStats stats;
        // What the gather's build counted (SPACE: made once for the frame, the rasters' cells and
        // fragments and the lines taken from them), the reader's gather_stats().
        ReadStats built;
        ObservationBuild observation;
        long primary_lines = 0;
        // Point tests of submitted triangles and cell faces. A line-based camera makes none.
        OpCount camera_tests = 0;
        // The pixels of the picture (what the PER PIXEL rows of the class table grow with).
        long pixels = 0;
        Real seconds = 0.0;
    };

    // The row of a read (the pixels' walks and the gather's build together): lines = primary +
    // lattice lines + connections, segments = read_segments (SPACE and PIXEL), events = the
    // camera's and the lattices' events, draws = the lines drawn at them, the matrix multiply-adds
    // the rows' entries; the field's look-ups are the class table's column and are in the note.
    StageCost read_row(const ReadCost& read);

    // Every line segment the read makes, each once, by class: SPACE (the gather's build: once a frame)
    // and PIXEL (the pixels' walks: grows with the pixels). A segment is a cell's answer to a line
    // (steps, and the answers of the reader's own light's lines), a stretch through the empty space
    // between regions, a connection, and a look-up of a lamp's map that was not sure and resolved by a
    // line, plus each separate bin visibility connection (subdivision or residual).
    // The same sum is what the cost file, the SUMMARY line and the class table print.
    struct ReadSegments {
        long long space = 0, pixel = 0;
        long long total() const { return space + pixel; }
    };
    ReadSegments read_segments(const ReadCost& read);

    // Makes a row whole, once, as the frame closes it: the faces the lines' steps tested
    // (the channels) are booked as a geometric operation, and the multiply-adds and the
    // stored values are the sums of their lists (a row with no list keeps what it set).
    void settle_cost(StageCost& cost);

    // Prints the table of the frame's stages in the order they ran (assembly, the
    // builder, the channels, the stages before the loop, the loop, the stages after it),
    // each row's counts by unit, by matrix and by holder under it, the frame's totals by
    // class and, when given, the read and the totals with it.
    void print_cost_table(std::FILE* out, const FrameResult& frame, const ReadCost* read = nullptr);

    // Whole-picture coverage and projection arithmetic, including all repetitions.
    void print_spatial_work(std::FILE* out, const ReadStats& stats);

    // Prints the cost of a frame by CLASS, each class in a column of its own (docs/implementation.md
    // 6, the cost table): raster cells, vector operations (the geometric units), events, drawn
    // samples, matrix multiply-adds, line segments (SPACE: made once for the scene; PIXEL: a pixel's),
    // look-ups (SPACE, PIXEL) and the values stored; a row a stage, marked FIXED or PER PIXEL and
    // CACHEABLE or not; the combined equivalent in vector operations with its conversion; the four
    // sums (fixed or per pixel x cacheable or not); and the measured segments, not an
    // estimate of another renderer's cost. PT is measured by a separate control. `read` null: the
    // stages of the frame only.
    void print_cost_classes(std::FILE* out, const FrameResult& frame, const ReadCost* read = nullptr);

}  // namespace bolt
