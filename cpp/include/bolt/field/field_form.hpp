// A cell's field form (FIELD, F_c = P_h M_c P_h) and its source (SRC) from its ray form
// (docs/implementation.md 5): rays covering every in-entry, pushed through the cell's own
// walk by the contract alone. Every table is in flux: a column is the fate of one
// in-entry's flux.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/cells/cell.hpp"
#include "bolt/interface/interface.hpp"

namespace bolt {

    // A sparse matrix of colours as triplets: value at (row, column).
    struct ColourTriplets {
        std::vector<int> rows, cols;
        std::vector<Colour> vals;
    };

    struct FieldForm {
        int l_p = 0, l_d = 0;
        // Rows out-entries, columns in-entries of the same cell; fractions of the column's
        // flux. F0: exits that met no surface event in the cell; F1: the rest.
        ColourTriplets F0, F1;
        // By in-entry: the fractions absorbed, carried at the cut after MAX_EVENTS events,
        // and exiting where the exit has no entry; F0 + F1 + absorbed + cut + lost = 1.
        std::vector<Colour> absorbed, cut, lost;
        // By out-entry: the emitters' flux leaving with no surface event after the
        // emission (s0) and after at least one (s1).
        std::vector<Colour> s0, s1;
        // The sources' power emitted, absorbed in their own cell, cut, and exiting where
        // the exit has no entry.
        Colour emitted, source_absorbed, source_cut, source_lost;
        long rays = 0, source_rays = 0;
        // The smallest and largest number of positions a piece.
        int fewest_points = 0, most_points = 0;
    };

    // A point of a piece's position lattice, in the face's coordinates, and its weight
    // (an area).
    struct WeightedPoint {
        Vec2 st;
        double weight = 0.0;
    };

    // The positions of a piece: each convex polygon cut into a fan of triangles; triangle t
    // gets k_t x k_t sub-cells of the unit square, k_t = max(1, round(l_p sqrt(A_t / A_g)))
    // with A_g the area of the piece's grid cell, each jittered by keyed numbers of
    // (stream, ray) and carried by the area-preserving map onto the triangle, weight
    // A_t / k_t^2. The weights sum to the piece's area (in face coordinates times the
    // face's scale).
    std::vector<WeightedPoint> piece_positions(const Interface& itf, int piece, int l_p,
                                               std::uint64_t stream);

    // The field form and source of every cell: for each in-entry the piece's positions by
    // l_d x l_d sub-cells of its square, every ray jittered by numbers keyed by (face,
    // the piece's grid indices and rank in its grid cell, square, ray), indices inside the
    // cell only.
    FieldForm field_form(const Interface& itf, const std::vector<std::unique_ptr<Cell>>& cells,
                         int l_p, int l_d);

    // The source part of field_form alone (s0, s1 and the sources' totals of ff): for an
    // emitter lying in a face and looking out, s0 = Le x area(piece and emitter) x mu by
    // exact clipping and s1 = 0; for each other emitter an l_p x l_p lattice of points by (K l_d) x (K l_d) directions about its
    // normal (Cell::sample), jittered and keyed by (the emitter's index in its cell, ray),
    // each carrying Le x area x pi / count.
    void build_sources(const Interface& itf, const std::vector<std::unique_ptr<Cell>>& cells,
                       int l_p, int l_d, FieldForm& ff);

    // The identity of a field form over its in-entries, every channel: the worst
    // |F0 + F1 + absorbed + cut + lost - 1|, the smallest value of any table, the largest
    // cut and lost fraction of a column.
    struct ColumnSums {
        double worst = 0.0, smallest = 0.0, cut = 0.0, lost = 0.0;
        int columns = 0;
    };
    ColumnSums column_sums(const Interface& itf, const FieldForm& ff);

}  // namespace bolt
