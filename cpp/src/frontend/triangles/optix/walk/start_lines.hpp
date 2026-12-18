// The starting lines drawn on the device (private to frontend/triangles/optix): field_start_lines' lines, drawn by
// one thread an in-entry from the cells' plans (field_starts: by entry piece its stream's base, strata and fan), by
// the same arithmetic in the same order, into the run's array of lines (walk_arrays.hpp, StartLine).
#pragma once
#include <cuda_runtime.h>

#include <cstdint>

#include "walk_arrays.hpp"

namespace bolt::device_walk {

    // A face of a cell as its starting lines read it (unified/geometry.hpp, FaceGeometry): its plane's origin and
    // axes (point) and its frame (frame: the axes' unit vectors and the normal).
    struct LineFace {
        V3 origin, eu, ev;
        V3 t1, t2, m;
    };

    // A stratum and a fan triangle of a piece's positions (unified/build_field.hpp, StartStratum and StartFan).
    struct LineStratum {
        V2 a, b, c;
        int x, y, k;
        Real each;
        int s, of;
    };
    struct LineFan {
        V2 a, b, c;
        Real before, area;
    };

    // An entry piece of the run: its stream's base, its cell's K, its face (the cell's own number, and its LineFace
    // run-wide), its first in-entry (run-wide), its strata and fan triangles (run-wide), and its first thread.
    struct LinePiece {
        std::uint64_t base;
        int K, face, line_face, in_first;
        int strata_first, strata_count, fan_first, fan_count;
        int thread_first;
    };

    // What the drawing reads: the pieces (`pieces` of them; thread t draws for the piece whose thread_first is the
    // last at or before t, square t - thread_first), their strata, fans and faces, l_d; and where it writes:
    // in-entry e's lines from line_start[e].
    struct LineDraw {
        const LinePiece* pieces;
        int piece_count, threads, l_d;
        const LineStratum* strata;
        const LineFan* fan;
        const LineFace* faces;
        const int* line_start;
        StartLine* lines;
    };

    // Draws every in-entry's starting lines on `stream`.
    void draw_start_lines(const LineDraw& d, cudaStream_t stream);

}  // namespace bolt::device_walk
