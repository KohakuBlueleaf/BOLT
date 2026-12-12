// What an entry cannot hold of the solved light (docs/implementation.md 6.2, 6.4): the
// first difference in position and the distance in direction of the lights an entry is
// made of, by global entry, as radiances. A once-after-solve service on the solution, the
// assembly's neighbours and transport, and the KEPT blocks of the cells' operators.
#pragma once

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {

    // The name of the product by which a cell with a KEPT block it cannot show as rows
    // (an APPLY block) gives D_dir of its out-entries itself: a vector of the cell's
    // out-entries, a channel each, as radiances.
    constexpr const char* DIFFERENCES_PRODUCT = "d_dir";

    constexpr Real OVERFILL_STANDARD_ERRORS = 3.0;

    // What make_differences found that is not a number of the solution.
    struct DifferenceReport {
        // Laid light on an in-entry with no rest of measure (counted, in no light).
        long laid_unplaced = 0;
        // Out-entries whose KEPT lights fill more than the entry's measure by more than
        // numerics().kept_overfill of it (a channel), and the largest relative excess.
        long overfilled = 0;
        Real worst_overfill = 0.0;
        // Of those, the entries whose excess is beyond OVERFILL_STANDARD_ERRORS times the
        // root of the sum of the squares of their own KEPT shares (a line that lands in
        // an entry smaller than the lines' spacing carries a share far above the
        // entry's measure: the builder's sampling noise; what is beyond it is a fault).
        long beyond_noise = 0;
        // Out-entries held as not readable (the cell has a KEPT APPLY block and no
        // product DIFFERENCES_PRODUCT): D_dir is their mean radiance.
        long unreadable = 0;
        // The work (the cost table's): the first differences taken (an out-entry against a
        // neighbour's, a direction square each), the KEPT values read, and the values of the
        // hand-over and the table read for the in-entries (two passes).
        long first_differences = 0, kept_values = 0, transport_values = 0;
    };

    // Fills `d_pos` and `d_dir` of `solution` (by global entry, a channel each) from its
    // `u`, `xu` and `in_field`, the assembly and the operators' KEPT blocks.
    //
    // OUT-ENTRIES, D_pos. Lbar_e = u_e / measure. D_pos(e) is the largest |Lbar_n -
    // Lbar_e| over the entries n of the same direction square in the pieces OF THE SAME FACE
    // that share an edge with e's piece (the assembly's neighbours of the cell) except the pieces
    // in one grid cell (a cut line inside a grid cell is not an edge of the light). The squares
    // are numbered in a face's own frame, so those of two faces are never compared by their index;
    // an edge between two faces gives no difference.
    //
    // OUT-ENTRIES, D_dir. An out-entry is made of one light for each KEPT column j that
    // reaches it and of ONE light for everything else. A KEPT block (arrival KEPT) from
    // the in-entries: its column j sends to e the flux F[e,j] in_field_j; the in-entry has
    // the radiance L_j = in_field_j / measure_j, which a line keeps, so the light of j in
    // e has, per channel,
    //     radiance  L_j,   measure  sigma = F[e,j] measure_j
    // (R sigma = F[e,j] in_field_j is the flux the column sends to e; for a lossless
    // passage the reciprocity of the operator gives sum over j of sigma at most the
    // entry's measure). The rest of the entry is one light: the flux u_e less the KEPT
    // fluxes over the measure max(0, measure_e - sum sigma) (the MIXED blocks'
    // contribution, the lamp side's S, the private unknowns' output); then
    //     D_dir(e) = ( sum_k sigma_k |L_k - Lbar_e| + sigma_rest |L_rest - Lbar_e| ) / measure_e
    // as 6.2 writes it, and an entry with no KEPT column is one light: 0 exactly.
    // WHAT THE COLUMN'S VALUES CANNOT SAY: F[e,j] is the weight of the lines that land in
    // e, the product of their number and their weight, and the two cannot be told apart
    // (a mirror of weight k and a passage of which a share of the lines ends at a
    // surface's back have the same column sum). The rule takes the whole value as
    // measure and keeps the radiance: a column's loss is a share of e that no light
    // covers (a dark share, in the rest light), so a lossy KEPT column adds
    // about 2 k (1 - k) of its radiance to D_dir of an entry that holds one uniform light
    // (k the column's sum), and a lossless one adds nothing. The radiance of a lossy
    // column (the weight of its lines apart from their number) would need the KEPT
    // block to carry the geometric share beside the flux. The builder's lines are few
    // against the entries smaller than their spacing: such an entry can be overfilled
    // (a line that lands in it carries a share above its measure); it is counted in the
    // report and bounded by the sampling noise (OVERFILL_STANDARD_ERRORS times the root
    // of the squares of its own shares). A KEPT block from a private set is read as
    // MIXED. A KEPT block in the APPLY format has no columns to read: the cell's product
    // DIFFERENCES_PRODUCT gives D_dir of all its out-entries when it has one, else they
    // are held as NOT readable and D_dir is their mean radiance (counted in the report).
    // A KEPT block of a stored format (SPARSE, DENSE, LOW_RANK) is read by its values
    // (triplets_of): a truncated LOW_RANK block may hold a slightly negative value, which
    // is a negative share of the entry.
    //
    // IN-ENTRIES (through the hand-over and the empty space's table, H). The entry i is
    // made of the lights of the out-entries o handed to it, each of radiance L_o = u_o /
    // measure_o over the share phi_o = H[i,o] measure_o / measure_i of i's measure, and
    // of the rest of its measure (1 less their shares, at least 0), the sink's and the
    // lamp side's laid light, of radiance laid_i / (rest measure_i) (0 where nothing is
    // laid: the sink's light); then
    //     D_pos(i) = sum phi_o D_pos(o)
    //     D_dir(i) = sum phi_o (D_dir(o) + |L_o - Lbar_i|) + rest |L_rest - Lbar_i|
    // with Lbar_i = in_field_i / measure_i. The shares phi_o are those of a convex combination: where
    // they sum above 1 they are divided by their sum (the rest is then 0). An entry of no measure holds
    // no light: its radiance and its differences are 0 and no division is made by it.
    // The scatter of the estimate (D_scatter) is not made here.
    //
    // WITH A RELATION (relation.hpp): a chosen cell's KEPT blocks are not applied (their
    // unmixed light goes by lines and lands as field where it first takes a field-law
    // line), so they are no lights of its out-entries: they are left out of the lights of
    // 5.1 above. What G lands on an out-entry has taken a field-law line in that
    // entry's cell: it is mixed light, one light over the rest of the entry's measure
    // (it is in u_e, which the rest light is the remainder of). So an out-entry of a
    // cell all of whose KEPT blocks are replaced is one light, D_dir 0 exactly, and the
    // in-entries' D_dir (made of the out-entries' lights) follows. A KEPT APPLY block of
    // a chosen cell is not "not readable": it is not applied.
    void make_differences(const AssembledScene& scene, const Operators& ops,
                          FieldSolution& solution, DifferenceReport* report = nullptr,
                          const EntryRelation* relation = nullptr);

}  // namespace bolt
