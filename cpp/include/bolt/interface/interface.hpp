// The interface (docs/implementation.md 3): faces, parts, open supports, position pieces,
// direction squares, entries, the entry of a face point and direction, and the hand-over
// across a shared part (HAND).
#pragma once

#include <array>
#include <vector>

#include "bolt/geometry/polygon.hpp"
#include "bolt/geometry/slice.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The empty space as the other cell of an exposed part.
    constexpr int EMPTY_SPACE = -1;
    constexpr int SIDE_IN = 0;
    constexpr int SIDE_OUT = 1;

    // A part of a face: shared with one other region (the intersection of the two faces), or
    // exposed (the rest of a face, shared with the empty space). One object, referred to by
    // both cells; its sets are held in the coordinates of side a's face.
    struct Part {
        bool shared = false;
        int cell_a = 0, face_a = 0;
        int cell_b = EMPTY_SPACE, face_b = -1;
        // The plane whose frame names the squares of every direction through the part: side
        // a's outward normal (both sides use it, so a ray is in one square for both).
        Vec3 normal;
        ConvexSet region;  // the part, in side a's face coordinates (s, t)
        ConvexSet open;    // the part minus its blocked set, in side a's coordinates
        double area = 0.0, open_area = 0.0;
    };

    // One grid cell of a cell's face intersected with one part's open support.
    struct Piece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        ConvexSet polygons;  // in the cell's own face coordinates (s, t)
        double area = 0.0;
    };

    // A grid cell's share of a part's open support too small to exist (under 1e-12 of the
    // grid cell's area): its area belongs to no entry.
    struct DroppedPiece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        double area = 0.0;
    };

    struct Interface {
        int n = 0;  // the count a cell is given (section 3, position bins)
        int K = 0;  // direction squares K x K
        // A face's grid, by face index: n_u x n_v in its own (s, t), the counts of the
        // region's two axes along s and t.
        std::vector<int> face_nu, face_nv;
        std::vector<Region> regions;
        std::vector<Part> parts;
        std::vector<Piece> pieces;
        std::vector<DroppedPiece> dropped;
        // For face index cell * 6 + face: the parts on it, and for each grid cell
        // (iu + n_u * iv) the pieces in it.
        std::vector<std::vector<int>> face_parts;
        std::vector<std::vector<std::vector<int>>> grid;

        int face_index(int cell, int face) const { return cell * Region::FACES + face; }
        int squares() const { return K * K; }
        // Entry (piece, side, square), side SIDE_IN or SIDE_OUT.
        int entry(int piece, int side, int square) const {
            return (2 * piece + side) * K * K + square;
        }
        int entry_count() const { return 2 * static_cast<int>(pieces.size()) * K * K; }
        int entry_piece(int e) const { return e / (2 * K * K); }
        int entry_side(int e) const { return (e / (K * K)) % 2; }
        int entry_square(int e) const { return e % (K * K); }
        // (BIN) nu = area x pi / K^2.
        double measure(int e) const;
        // The coordinates of a cell's face as a plane, (s, t) in [0, 1]^2.
        PlaneCoords plane(int cell, int face) const;
    };

    // A region's counts along its three axes: max(1, round(n * extent / largest extent)).
    std::array<int, 3> axis_counts(const Region& r, int n);

    // Faces, parts, blocked sets, pieces and entries of the scene's regions: each cell given
    // the count n (its faces' grids by axis_counts), K x K squares.
    Interface build_interface(const Scene& scene, int n, int K);

    // The entry of cell `cell` that holds the face point st (face coordinates) and the
    // direction w (out of the cell if w . normal > 0, else in), by rule 0.4: exactly one on
    // the open support, -1 outside it (blocked, dropped, outside the face) or for w in the
    // plane. `settled` (if given) is set when rounding left the point on no tile or on
    // several and the nearest tile was taken.
    int find_entry(const Interface& itf, int cell, int face, Vec2 st, Vec3 w,
                   bool* settled = nullptr);
    // The same for a point in space on the face's plane.
    int find_entry_at(const Interface& itf, int cell, int face, Vec3 x, Vec3 w,
                      bool* settled = nullptr);

    // A sparse matrix as triplets: value at (row, column).
    struct Triplets {
        std::vector<int> rows, cols;
        std::vector<double> vals;
    };

    // (HAND) in entries: out-entry (piece i of c, square k) to in-entry (piece j of the other
    // cell, square k), value area(i and j) / area(i); rows are in-entries, columns
    // out-entries; the shared parts only.
    Triplets hand_over(const Interface& itf);

}  // namespace bolt
