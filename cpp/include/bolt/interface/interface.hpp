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
        ConvexSet region;  // the part, in side a's face coordinates (s, t)
        ConvexSet open;    // the part minus its blocked set, in side a's coordinates
        double area = 0.0, open_area = 0.0;
    };

    // One grid cell of a cell's face intersected with one part's open support.
    // A leaf of a base grid cell (section 3, "A face's grid may be refined"): at `level` the
    // base cell is cut into 2^level x 2^level equal cells in the face's own axes; (x, y) is
    // the leaf's place among them. The base cell unsplit is the leaf (0, 0, 0).
    struct Leaf {
        int level = 0, x = 0, y = 0;
        bool operator==(const Leaf&) const = default;
    };

    // A request to split the current leaf `leaf` of base cell (iu, iv) of face `face` of
    // cell `cell` into its four children ((2x, 2y), (2x + 1, 2y), (2x, 2y + 1),
    // (2x + 1, 2y + 1) at level + 1).
    struct LeafSplit {
        int cell = 0, face = 0, iu = 0, iv = 0;
        Leaf leaf;
    };

    struct PositionPiece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        // In the cell's own face coordinates (s, t), in the canonical form (geometry's
        // canonical): a polygon under 1e-12 of the piece's area is left out, its area kept in
        // `area`, so `area` exceeds the polygons' sum by under 1e-12 of itself.
        ConvexSet polygons;
        double area = 0.0;
        // The leaf of base cell (iu, iv) it lies in.
        Leaf leaf;
    };

    // A grid cell's share of a part's open support too small to exist (under 1e-12 of the
    // grid cell's area): its area belongs to no entry.
    struct DroppedPiece {
        int cell = 0, face = 0, part = 0, iu = 0, iv = 0;
        double area = 0.0;
    };

    // A line that cuts a face (section 3, "Cut by the planes of the cells that touch a
    // face"), in the face's (s, t): the line is the boundary of `line`; `a` to `b` is its
    // stretch, from the first contact to the last.
    struct FaceCut {
        HalfPlane line;
        Vec2 a, b;
    };

    struct Interface {
        // The run's defaults. A cell's own counts are n_of(cell) and K_of(cell); n and K
        // here are the default only (kept for callers not yet moved to K_of).
        int n = 0;
        int K = 0;
        // By cell: its own position count n and direction count K (squares K x K).
        std::vector<int> cell_n, cell_K;
        // By piece: its first entry (its cell's 2 K^2 entries follow, in then out); one more
        // at the end, the entry count. By entry: its piece.
        std::vector<int> piece_entry_start, entry_piece_of;
        // A face's grid, by face index: n_u x n_v in its own (s, t), the counts of the
        // region's two axes along s and t.
        std::vector<int> face_nu, face_nv;
        std::vector<Region> regions;
        std::vector<Part> parts;
        std::vector<PositionPiece> pieces;
        std::vector<DroppedPiece> dropped;
        // For face index cell * 6 + face: the parts on it, and for each grid cell
        // (iu + n_u * iv) the pieces in it.
        std::vector<std::vector<int>> face_parts;
        // By face index: the lines that cut it (build_interface's; the files do not hold them).
        std::vector<std::vector<FaceCut>> face_cuts;
        // Counts of the work build_interface did (not products): face pairs tested for a
        // shared part, shared parts, shared parts scanned for a face's own, those subtracted, grid cells
        // intersected with an open support, cut lines.
        struct Counts {
            long face_pairs = 0, shared = 0, shared_scanned = 0, subtractions = 0, grid_cells = 0,
                 cut_lines = 0;
        } counts;
        std::vector<std::vector<std::vector<int>>> grid;
        // For face index and base cell (iu + n_u * iv): its leaves, in depth-first order
        // (children (0, 0), (1, 0), (0, 1), (1, 1)); one leaf (0, 0, 0) where nothing was split.
        std::vector<std::vector<std::vector<Leaf>>> leaves;

        // By cell: the index of its first face (its faces follow; one more at the end, the
        // number of faces): cell * 6 + face while every region is a box.
        std::vector<int> face_start;
        int face_index(int cell, int face) const { return face_start[cell] + face; }
        int face_count(int cell) const { return face_start[cell + 1] - face_start[cell]; }
        int face_total() const { return face_start.empty() ? 0 : face_start.back(); }
        // A cell's own counts.
        int n_of(int cell) const { return cell_n[cell]; }
        int K_of(int cell) const { return cell_K[cell]; }
        int squares_of(int cell) const { return cell_K[cell] * cell_K[cell]; }
        // The default's K x K (a cell's own is squares_of).
        int squares() const { return K * K; }
        // Entry (piece, side, square), side SIDE_IN or SIDE_OUT, square in the piece's cell's
        // own K x K.
        int entry(int piece, int side, int square) const {
            return piece_entry_start[piece] + side * squares_of(pieces[piece].cell) + square;
        }
        int entry_count() const {
            return piece_entry_start.empty() ? 0 : piece_entry_start.back();
        }
        int entry_piece(int e) const { return entry_piece_of[e]; }
        int entry_side(int e) const {
            const int p = entry_piece_of[e];
            return (e - piece_entry_start[p]) / squares_of(pieces[p].cell);
        }
        int entry_square(int e) const {
            const int p = entry_piece_of[e];
            return (e - piece_entry_start[p]) % squares_of(pieces[p].cell);
        }
        // The entries' offsets from the pieces and the cells' K (build_interface and the
        // reader call it).
        void number_entries();
        // The area of the leaf a piece lies in (its base cell's when unsplit).
        double leaf_area(int piece) const;
        // (BIN) nu = area x pi / K^2, K the entry's cell's own.
        double measure(int e) const;
        // The coordinates of a cell's face as a plane, (s, t) in [0, 1]^2.
        PlaneCoords plane(int cell, int face) const;
    };

    // A region's counts along its three axes: max(1, round(n * extent / largest extent)).
    std::array<int, 3> axis_counts(const Region& r, int n);

    // Faces, parts, blocked sets, pieces and entries of the scene's regions: each cell given
    // the count n (its faces' grids by axis_counts), K x K squares.
    // A cell's counts given by the run: {n, K}; 0 takes the next source.
    struct CellCounts {
        int n = 0, K = 0;
    };

    // The cell's counts: the run's override for it if set, else the region's own if set, else
    // the run's defaults n and K.
    // `splits` refine faces' grids: each request splits a current leaf, in order (an unknown
    // cell, face, base cell or a leaf that is not current throws std::invalid_argument); with
    // none, the uniform grid.
    Interface build_interface(const Scene& scene, int n, int K,
                              const std::vector<CellCounts>& counts = {},
                              const std::vector<LeafSplit>& splits = {});

    // A piece's neighbours (for the first difference of 6.2): the pieces of the same part on
    // the same cell's face that share an edge of positive length with it (two edges on one
    // line to 1e-12 of the pair's extent, overlapping by more than that), whatever their
    // leaves, with the length shared (in the scene's units), in increasing piece order.
    struct Neighbour {
        int piece = 0;
        double length = 0.0;
    };
    std::vector<std::vector<Neighbour>> piece_neighbours(const Interface& itf);

    // The entry of cell `cell` that holds the face point st (face coordinates) and the
    // direction w (out of the cell if w . normal > 0, else in; the square in the face's own
    // frame), by rule 0.4: exactly one on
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

    // The squares (iu + K iv) of a face's own K x K that hold the direction w, and their
    // shares: its square, or, when its square point lies within 1e-12 of an interior
    // boundary of the K x K (between faces turned against each other by a symmetry of the
    // square a rule's points can fall exactly there), the two or four squares that meet
    // there, equally, so that rounding decides nothing.
    std::vector<std::pair<int, double>> squares_holding(const Frame& f, Vec3 w, int K);

    // The direction part of the hand-over across a shared part (section 3.2, Q): out of the
    // face of side a (a_to_b) or of side b, element [k' + K_r^2 k] the share of square k of the
    // sending face (its cell's K_s) that the receiving face names k' (its cell's K_r), from an
    // m x m lattice of midpoints in
    // each sending square. `on_boundary` (if given) counts the lattice points whose image
    // lies within 1e-12 of a square's boundary (settled by the half-open interval rule).
    std::vector<double> direction_hand_over(const Interface& itf, const Part& part, bool a_to_b,
                                            int m, long* on_boundary = nullptr);

    // (HAND) in entries: out-entry (piece i of c, square k) to in-entry (piece j of the other
    // cell, square k'), value area(i and j) / area(i) times the direction part's share of k
    // to k' (m x m lattice); rows are in-entries, columns out-entries; shared parts only. An
    // overlap under 1e-12 of the smaller piece's area is none (pieces touching at an edge).
    Triplets hand_over(const Interface& itf, int m, long* on_boundary = nullptr);

}  // namespace bolt
