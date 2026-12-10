// The entries of a unified cell, as the assembly gives them back to it
// (docs/implementation.md 5.1, 3): its final pieces a face, the groups (the direction
// squares of one piece, in or out), and the numbering of its in-entries and out-entries
// in the cell's own order. The cell's numbers are its own; the assembly maps them to
// the scene's.
#pragma once

#include <vector>

#include "bolt/unified/geometry.hpp"

namespace bolt {

    // One final position piece of a face of the cell.
    struct EntryPiece {
        // The face (index into CellGeometry::faces) and the grid cell (iu + nu * iv) it
        // lies in.
        int face = 0, iu = 0, iv = 0;
        // Its convex polygons in the face's coordinates (a, b), and its area (the
        // polygons' sum up to the area dropped as slivers).
        ConvexSet polygons;
        Real area = 0.0;
        // The face's count K of direction squares (the piece's groups hold K x K
        // entries).
        int K = 1;
        // The leaf of the grid cell (iu, iv) it lies in (the grid cell itself where nothing
        // is split).
        GridLeaf leaf;
    };

    // A group: the entries first, ..., first + count - 1 of one piece's direction
    // squares, in one side (in or out); the square of entry first + k is k = iu + K *
    // iv.
    struct EntryGroup {
        int first = 0, count = 0;
    };

    // An entry's place: its piece and its direction square.
    struct EntryRef {
        int piece = 0, square = 0;
    };

    struct CellEntries {
        // The pieces, in the cell's own order (by face, then grid cell, then the
        // piece's rank).
        std::vector<EntryPiece> pieces;
        // By piece: its group among the in-entries and among the out-entries.
        std::vector<EntryGroup> in_group, out_group;
        // By entry: its piece and square; in-entries and out-entries are numbered
        // apart, each from 0 in the order of the groups.
        std::vector<EntryRef> in_ref, out_ref;
        // By entry: its measure nu = piece area x pi / K^2 (BIN).
        std::vector<Real> in_measure, out_measure;

        int in_count() const { return static_cast<int>(in_ref.size()); }
        int out_count() const { return static_cast<int>(out_ref.size()); }
    };

}  // namespace bolt
