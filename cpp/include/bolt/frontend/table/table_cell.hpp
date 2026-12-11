// The kind of cell that is only a table (docs/implementation.md 5.1, 5.3): its operator
// is
// given on its own bins (its field part alone: no ray part, no source, no ability), as
// triplets or as a function of two entries, and re-expressed on whatever entries the
// assembly gives it. It declares FIELD_ONLY.
#pragma once

#include <functional>
#include <memory>
#include <vector>

#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // One entry as a function of entries sees it: where it lies and how it looks along.
    struct TableEntry {
        // The face, the piece's centroid in the face's coordinates, the same point in
        // the
        // cell's frame, the unit direction of the square's centre (into the cell for an
        // in-entry, out of it for an out-entry), and the piece's area and the entry's
        // measure (area x pi / K^2).
        int face = 0;
        Vec2 st;
        Vec3 position{}, direction{};
        Real area = 0.0, measure = 0.0;
    };

    class TableCell {
    public:
        // T[out, in] on the cell's own entries (the entries of the region alone: see
        // own_entries()): the fraction of the flux of in-entry `in` that leaves by
        // out-entry `out`, a channel each.
        struct Triplet {
            int out = 0, in = 0;
            Colour value;
        };
        // The kernel of the operator: the fraction of the flux of an in-entry that goes
        // to an out-entry is kernel(in, out) x measure(out); so the kernel is a density
        // per measure that a finer entry does not change, and kernel(in, out) =
        // kernel(reverse of out, reverse of in) is the reciprocity.
        using Kernel = std::function<Colour(const TableEntry& in,
                                            const TableEntry& out)>;

        // The cell of the region with n positions and K x K squares, given by triplets
        // on
        // its own entries. Throws std::invalid_argument for an index out of range or a
        // value below 0. `arrival` says how the light arrives at an out-entry (MIXED:
        // one
        // light over the entry; KEPT: each column keeps its radiance on its share).
        static TableCell from_triplets(const Region& region, int n, int K,
                                       std::vector<Triplet> triplets,
                                       Arrival arrival = Arrival::MIXED);
        // The same given by a kernel evaluated on the entries the cell is bound to.
        static TableCell from_kernel(const Region& region, int n, int K, Kernel kernel,
                                     Arrival arrival = Arrival::MIXED);

        // The entries of the region alone (what a plain assembly gives it): the
        // numbering
        // of the triplets.
        const CellEntries& own_entries() const;
        const CellGeometry& geometry() const;

        // The unified cell: the region, no abilities, no ray part, no source, the
        // declaration FIELD_ONLY, `express` re-expressing the table on the entries
        // given.
        UnifiedCell unified() const;

        // The table on the entries `e` (what express does): by area from the own
        // entries
        // for triplets, evaluated on `e` for a kernel.
        FieldPart express(const CellEntries& e) const;

    private:
        struct State;
        static std::shared_ptr<State> make_state(const Region& region, int n, int K,
                                                 Arrival arrival);
        std::shared_ptr<State> state_;
    };

}  // namespace bolt
