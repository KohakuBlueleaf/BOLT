// The predicted bias of the field, as a signed value by unknown (docs/formulation.md 9.4: (CURV),
// (PRED); docs/implementation.md 7): once after the loop,
//   s_E = nu(E) / 12 x the sum over E's four axes of h_E^2 x the SECOND difference of the solved
//         radiance: two position axes over the neighbouring pieces of the same part (the
//         assembly's neighbours; the piece's own extent along the axis as h), two direction axes
//         over the neighbouring squares of the same piece; on the in-entries (the light the cells
//         receive), and on the out-entries for the reads of a cell's out-field. An entry with
//         not both neighbours along an axis gives no term for it and is COUNTED. A cell's private
//         unknowns: the same formula if the cell gives the named product `neighbours`, else 0 and
//         named.
//   e-bar = (I - T)^-1 s : the solve's own entry called with s as its source (on the in-entries,
//         through the cells' operators, and on the private unknowns), so that e-bar is the solve's
//         `in_field` and the cells' callbacks make their products from e-bar alone.
// The read reads e-bar through the same rows as the picture (`bias`) and s through them
// (`read_share`).
#pragma once

#include <vector>

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    namespace product {
        constexpr const char* PREDICTED_ERROR = "predicted_error";  // PredictedError
    }

    // The named product by which a cell with private unknowns gives their neighbours: a vector of
    // Colour, for private unknown i (in the cell's own order over its private sets) and axis a (0
    // or 1) the element 2 i + a = {lower neighbour, upper neighbour, spacing}: the two
    // neighbours as the cell's own numbers of private unknowns (a whole number, -1: none) and the
    // spacing along the axis in the unit of the unknowns' own extent.
    constexpr const char* NEIGHBOURS_PRODUCT = "neighbours";

    struct PredictedError {
        // The solve of the same equation with s as its source: u is e-bar by out-entry (flux),
        // in_field the in-field e-bar, the products those the cells' callbacks made from it.
        FieldSolution solution;
        // By unknown (the assembly's numbering): the curvature flux s of the in-entries (the
        // source of the solve), of the out-entries (the read's share of a read of the out-field)
        // and of the private unknowns (the source of the solve on them).
        std::vector<Colour> curvature;
        // By unknown: 1 where NO estimate exists: an entry none of whose four axes has both
        // neighbours (every axis is missing), a private unknown whose cell gives no `neighbours`.
        std::vector<char> no_estimate;
        // Entries and unknowns counted: in-entries and out-entries (all; those with SOME axis
        // missing, which give no term for that axis; those with NO axis, which have no estimate),
        // private unknowns (all, and those with no estimate).
        long in_entries = 0, in_partial = 0, in_missing = 0, out_entries = 0, out_partial = 0,
             out_missing = 0;
        long private_unknowns = 0, private_missing = 0;
        // By cell: its private unknowns with no estimate.
        std::vector<long> private_missing_by_cell;
        // The sums of |s| and of e-bar over the unknowns (a channel sum).
        Real s_sum = 0.0, e_bar_sum = 0.0;
        // Of the in-entries' |s|: the part by the position axes and the part by the direction axes.
        Real s_position_sum = 0.0, s_direction_sum = 0.0;
    };

    // What the read reads through the same rows as the picture: e-bar (the in-field e-bar in
    // `xu`, so that a row on an in-entry reads it) and s.
    FieldSolution predicted_bias_view(const PredictedError& predicted);
    FieldSolution predicted_share_view(const PredictedError& predicted);

    // The stage (after the loop; needs the solution and the operators): makes
    // product::PREDICTED_ERROR. It is not among the standard stages (it costs a second solve): a
    // program that asks for the predicted bias adds it.
    Stage predicted_error_stage(const SolveOptions& options);

}  // namespace bolt
