// The operator of a formula cell from its tables (private to frontend/formula): (EXT-SYS) of
// the formulation, the document's own discrete form, with the patches' leaving light as the
// cell's PRIVATE unknowns that stay in the solve:
//
//   z = e + B (S_z z + S_x x),      y = E_z z + E_x x
//
//   in -> private       B S_x       (B the material's matrix, tau.matrix)
//   private -> private  B S_z
//   private -> out      E_z
//   in -> out           E_x         (KEPT: free passage)
//
// Nothing is multiplied out: no inverse, no dense block; the stored values are the factors'
// non-zeros (B is applied to the columns of the tables). The part declares its quadrature: the
// measure nu_hat of every in-entry and of every private unknown, in which the blocks between
// entries are reciprocal and, where B is diagonal (a uniform side), so are the others.
#pragma once

#include <memory>
#include <vector>

#include "formula_patches.hpp"
#include "formula_tau.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    namespace detail {

        // What the callback after the solve needs of the tables: S_x and S_z (without B) over
        // the arriving states, the patches' measures (Patch::measure: the unknown's basis), the albedo B holds (the declared measure's) and the side's own mean albedo (what a deposit is divided by).
        struct ArrivalTables {
            int arriving = 0, leaving = 0, in_count = 0;
            std::vector<int> sx_row, sx_col, sz_row, sz_col;
            std::vector<Real> sx_val, sz_val;
            // By arriving state: the measure of its patch (its area where it is not uniform), the patch's uniform flag, and (uniform)
            // the albedo B holds, the leaving unknown that is its reverse.
            std::vector<Real> area;
            std::vector<char> uniform;
            std::vector<Colour> albedo;
            // By arriving state: the side's own mean albedo (the pointwise albedo of the rows, in the
            // measure of the patch's unknown), which turns the lamp's deposit on a uniform side into the light that arrived.
            std::vector<Colour> rho;
            std::vector<int> leaving_of;

            // The flux the field carries to each arriving state: from the solved in-fluxes by
            // S_x and from the solved leaving fluxes by S_z.
            std::vector<Colour> field_flux(const std::vector<Colour>& in_flux,
                                           const std::vector<Colour>& leaving_flux) const;
        };

        struct Operator {
            FieldPart part;
            // The emitters' light: the flux each uniform emitting side sends (L_e pi A), on the
            // private set.
            std::vector<SourceVector> source;
            std::shared_ptr<ArrivalTables> arrival;
            long stored = 0, sx = 0, sz = 0, ex = 0, ez = 0, matrix = 0;
            // The relative difference of nu_hat from the entry's own measure: largest, mean.
            Real measure_gap = 0.0, measure_gap_mean = 0.0;
        };

        Operator form_operator(const Tau& tau, const PatchSet& patches,
                               const CellEntries& entries);

    }  // namespace detail

}  // namespace bolt
