#pragma once

#include "bolt/backend/frame/stage.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {
    // The primary loop and every correction trial (even a rejected trial) do
    // the same solve. Use the same units as the existing standard loop row.
    // For compressed solves t_applications counts F, not full transports:
    // each reduced round uses PH, and each certificate uses the original H.
    inline void append_solve_work(StageCost& row, const FieldSolution& s, OpCount unknowns) {
        const auto projections = s.projections;
        const OpCount calls = s.t_applications;
        const OpCount full = projections ? calls - s.rounds : calls;
        const OpCount blocks = s.blocks_multiply_adds - s.relation_count;
        const OpCount nc = s.coarse_unknowns;
        const OpCount h = s.transport_multiply_adds;
        row.matrices.insert(row.matrices.end(), {
            {"the cells' blocks", blocks, calls, 2 * blocks},
            {"G", s.relation_count, calls, s.relation_count},
            {"G on the private unknowns (the landed flux, once after the loop)", 0, 0, s.relation_landed_count},
            {"the dark pass (the non-zeros read for the structurally dark unknowns, once before the loop)", 0, 0,
             s.dark_edges},
            {"the transport (hand-over and table)", h, full, h},
            {"the unknowns", unknowns, calls, 0},
            {"the coarse correction", s.coarse_correction_count, s.corrections, 0},
            {"the coarse rows R T", 0, 0, s.coarse_build_count},
            {"the factorisation of A_c (n_c^3 / 3, integer division)", 0, 0, nc * nc * nc / 3}
        });
        // These are actual execution counts, not inferred from the requested
        // order or the existence of a coarse level. Uncorrected deposits are
        // reapplied for callbacks; coarse APPLY corrections each send H d.
        if (s.callback_rhs_calls)
            row.matrices.push_back({"callback RHS (uncorrected deposit)", s.blocks_multiply_adds, s.callback_rhs_calls, 0});
        if (s.coarse_h_calls)
            row.matrices.push_back({"coarse APPLY transport", h, s.coarse_h_calls, 0});
        if (projections) {
            // The initial projection precedes the loop. P itself is a sparse
            // unit-weight matrix: each participating input is accumulated once.
            row.matrices.push_back({"response sums P", s.projection_inputs, projections, 0});
            row.matrices.push_back({"projected transport PH", s.ph_terms, projections, 0});
        }
    }
}  // namespace bolt
