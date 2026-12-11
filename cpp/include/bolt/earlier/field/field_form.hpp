// A cell's field form (FIELD, F_c = P_h M_c P_h) from its ray form (docs/implementation.md
// 5): rays covering every in-entry, pushed through the cell's own walk by the contract
// alone. Every table is in flux: a column is the fate of one in-entry's flux. A cell keeps
// no table of its emitters' light: that is the lamp end's, by lines (solve/lamp_end.hpp).
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/backend/interface/interface.hpp"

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
        // By in-entry: the fractions absorbed, carried at the walk's cut (walk_cut),
        // and exiting where the exit has no entry; F0 + F1 + absorbed + cut + lost = 1.
        std::vector<Colour> absorbed, cut, lost;
        long rays = 0;
        // The smallest and largest number of positions a piece.
        int fewest_points = 0, most_points = 0;
    };

    // A point of a piece's position lattice, in the face's coordinates, and its weight
    // (an area).
    struct WeightedPoint {
        Vec2 st;
        Real weight = 0.0;
    };

    // The positions of a piece: each convex polygon cut into a fan of triangles; triangle t
    // gets k_t x k_t sub-cells of the unit square, k_t = max(1, round(l_p sqrt(A_t / A_g)))
    // with A_g the area of the piece's leaf (its grid cell where unsplit), each jittered by keyed numbers of
    // (stream, ray) and carried by the area-preserving map onto the triangle, weight
    // A_t / k_t^2. The weights sum to the piece's area (in face coordinates times the
    // face's scale).
    std::vector<WeightedPoint> piece_positions(const Interface& itf, int piece, int l_p,
                                               std::uint64_t stream);

    // The field form of every cell: for each in-entry the piece's positions by
    // l_d x l_d sub-cells of its square, every ray jittered by numbers keyed by (face,
    // the piece's grid indices and rank among the pieces of its grid cell's leaves, square,
    // ray), indices inside the
    // cell only.
    FieldForm field_form(const Interface& itf, const std::vector<std::unique_ptr<Cell>>& cells,
                         int l_p, int l_d);

    // The identity of a field form over its in-entries, every channel: the worst
    // |F0 + F1 + absorbed + cut + lost - 1|, the smallest value of any table, the largest
    // cut and lost fraction of a column.
    struct ColumnSums {
        Real worst = 0.0, smallest = 0.0, cut = 0.0, lost = 0.0;
        int columns = 0;
    };
    ColumnSums column_sums(const Interface& itf, const FieldForm& ff);

}  // namespace bolt
