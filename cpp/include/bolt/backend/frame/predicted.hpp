// The field's term of the predicted error, carried to the unknowns (docs/formulation.md 9.4,
// (PRED); docs/implementation.md 6.2, 7.1): once after the loop, the solve's own equation
// is applied to the first-order estimate of what an entry cannot hold.
//   D-hat_e = measure_e (D_pos(e) + D_dir(e))   by out-entry, as flux (6.2), 0 on every unknown
//                                               with no estimate (a kind's private unknown)
//   the source T D-hat = F (X D-hat): D-hat handed over to the in-entries (X) and laid there,
//   e-bar = (I - T)^-1 T D-hat                  the SAME solve (backend/solve, `solve`), called
//                                               with that right-hand side.
// The read reads e-bar through the same rows as the picture (theta = 1: a response between zero
// and twice its mean inside an entry).
#pragma once

#include <vector>

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solve.hpp"

namespace bolt {

    namespace product {
        constexpr const char* PREDICTED_ERROR = "predicted_error";  // PredictedError
    }

    struct PredictedError {
        // The solve of the same equation with T D-hat as its source: u is e-bar by out-entry
        // (flux), xu the in-field X e-bar, and the products the cells' callbacks made from it
        // (the callbacks are given the in-field X e-bar plus the laid X D-hat: the arrival of
        // e-bar with the unevenness of the first hand-over).
        FieldSolution solution;
        // The out-entries with an estimate (the differences were made for them), those held as
        // not readable by the differences (their D_dir is their mean radiance), and by cell
        // the private unknowns, which have no estimate and are 0 here.
        long estimated = 0, unreadable = 0;
        long private_unknowns = 0;
        std::vector<long> private_by_cell;
        // The sum of D-hat over the out-entries (a channel sum) and of e-bar.
        Real d_hat_sum = 0.0, e_bar_sum = 0.0;
        // The two parts of D-hat's sum: by position (D_pos) and by direction (D_dir).
        Real d_pos_sum = 0.0, d_dir_sum = 0.0;
        // The out-entries whose D_pos is at least half their own radiance (the light jumps to a
        // neighbour: an edge, a shadow, a corner), and their share of the sum of D-hat.
        // D-hat's sum by cell (the cells whose entries it sits on).
        std::vector<Real> d_hat_by_cell;
        long jump_entries = 0;
        Real jump_share = 0.0;
    };

    // The stage (after the loop; needs the solution, the differences, the operators): makes
    // product::PREDICTED_ERROR. It is not among the standard stages (it costs a second solve): a
    // program that asks for the field's term adds it.
    Stage predicted_error_stage(const SolveOptions& options);

}  // namespace bolt
