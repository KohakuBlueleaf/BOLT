// The entry relation G (docs/implementation.md 6, the definition's second term of A): the
// light that is already in the field, enters a cell and leaves it WITHOUT being mixed (a
// pass, a mirror's reflection, refracted light, a narrow lobe: no field-law line taken
// in that cell) is RAYS: it goes on by lines, across cells, through every pass and ray
// line, until it first takes a field-law line in some cell, and enters the field again
// at its first exit from that cell. A_F = M_FF + M_FR (I - M_RR)^-1 M_RF; G is the part of
// the second term that starts at an in-entry of the field.
//
//   G[global out-entry <- global in-entry]: of the flux that enters by that in-entry
//   (uniform in its bin, the builder's measure), the share that leaves the entry's cell
//   unmixed, travels by lines and first leaves a cell as field by that out-entry (anywhere
//   in the scene).
//
// It is made ONCE BEFORE THE LOOP (by the lamp side's lines, or from the cells' own KEPT
// blocks: relation_from_kept_blocks) and applied IN THE LOOP in place of the KEPT blocks of
// the cells chosen: u_out = (MIXED blocks, private blocks) x + G x_in + S. The cells that
// are chosen are a vector by cell: the empty space never (its passage stays its table).
#pragma once

#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/colour.hpp"

namespace bolt {

    // What making the relation counted (for the cost table).
    struct RelationMaking {
        long lines = 0, segments = 0, answers = 0;
    };

    // One value of G.
    struct RelationValue {
        int in = 0, out = 0;
        Colour weight{};
    };

    struct EntryRelation {
        // The number of global entries (in and out together: the assembly's numbering).
        int entries = 0;
        // Sparse rows by global in-entry (CSR: `row_start` has entries + 1 places): the
        // out-entries it lands on and the weights, a channel each.
        std::vector<int> row_start, row_out;
        std::vector<Colour> row_weight;
        // The same by global out-entry (CSR; made with the rows by make_relation): the
        // in-entries it receives from; what apply gathers by, in parallel.
        std::vector<int> col_start, col_in;
        std::vector<Colour> col_weight;
        // By global entry (zero on out-entries): `kept`, the share of the in-entry's flux
        // that leaves its cell unmixed; `lost`, of that what never lands in an
        // out-entry (absorbed on the way, sent to the sink, cut): kept = the row's sum +
        // lost, per channel, to rounding.
        std::vector<Colour> kept, lost;
        // By cell: whether the cell's KEPT blocks are replaced by G in the loop (the
        // cells whose unmixed light goes by lines).
        std::vector<char> by_lines;
        RelationMaking made;
        // The rays' crossings by global in-entry (CSR, `cross_start` has entries + 1 places or
        // is empty): of the flux that enters by the in-entry, what crosses each global entry as
        // a ray (the light the field does not hold where it crosses); empty where not made.
        std::vector<int> cross_start, cross_entry;
        std::vector<Colour> cross_weight;

        // The values stored (rows, and the two vectors by entry) and the multiply-adds of
        // one application (a value, a channel).
        long stored() const {
            return static_cast<long>(row_out.size()) + static_cast<long>(kept.size() * 2);
        }
        long multiply_adds() const { return static_cast<long>(row_out.size()); }
        bool chosen(std::size_t cell) const {
            return cell < by_lines.size() && by_lines[cell] != 0;
        }
    };

    // The relation of `values` (in and out are global entries; several values of one pair
    // are kept as given), with `kept` and `lost` by global entry and the cells chosen.
    // Throws std::invalid_argument for an entry out of range or vectors of another size.
    EntryRelation make_relation(int entries, const std::vector<RelationValue>& values,
                                std::vector<Colour> kept, std::vector<Colour> lost,
                                std::vector<char> by_lines, const RelationMaking& made);

    // y += G x by unknown: for every global out-entry the sum over its in-entries of
    // weight x[in]; x and y have at least `entries` places. Parallel over out-entries (each
    // y place is written by one thread).
    void apply_relation(const EntryRelation& relation, const std::vector<Colour>& x,
                        std::vector<Colour>& y);

    // y += C x: the rays' crossings of the relation (by global entry) of the in-field x.
    void apply_crossings(const EntryRelation& relation, const std::vector<Colour>& x,
                         std::vector<Colour>& y);

    // The relation that holds exactly the chosen cells' own KEPT blocks: each column of a
    // chosen cell's KEPT blocks (IN -> OUT, any stored format) lands on the same cell's
    // out-entries with the same values, lost = 0, kept = the column's sum. Solving with it
    // (those blocks skipped, G applied) is today's solve. `by_lines` is a vector by cell
    // (an entry for every cell of the scene; a cell with no region is never chosen).
    EntryRelation relation_from_kept_blocks(const Operators& ops, const AssembledScene& scene,
                                            const std::vector<char>& by_lines);

}  // namespace bolt
