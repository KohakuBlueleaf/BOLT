// The ray share of a line that leaves a cell through an out-entry (docs/implementation.md 5.2,
// 6.6): every beam is carried by the field and by rays at once; at an exit (1 - r) of the
// line's weight is laid on the out-entry (the field part) and r goes on as the line (the ray
// part). ray_share is the ONE function that decides r; every walk (the builder, the lamp end,
// the entry relation, the tally's label) asks it.
#pragma once

#include <array>
#include <vector>

#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    // ALL_FIELD: r = 0 at an exit after a field-law event (the field part is all of it);
    // ALL_RAYS: r = 1 at every exit; BALANCED: r = S / (1 + S) of the beam in the entry.
    enum class ShareSetting { ALL_FIELD, ALL_RAYS, BALANCED };

    // The sub-cells of an entry: its piece halved in each of its two position coordinates
    // by measure and its direction square halved in each of its two coordinates.
    constexpr int SUB_CELLS = 16;

    // The lines of a beam that land in one entry: their weights by sub-cell, the sum and the
    // sum of squares.
    struct BeamCount {
        std::array<Real, SUB_CELLS> sub{};
        Real sum = 0.0, square = 0.0;
        void add(int sub_cell, Real weight) {
            sub[static_cast<std::size_t>(sub_cell)] += weight;
            sum += weight;
            square += weight * weight;
        }
    };

    // S = max(0, n_eff m sum_s (p_s - 1/m)^2 - (m - 1)): the beam's unevenness inside the
    // entry times its lines (the chi-square of the sub-cells' shares less its expectation
    // under evenness), n_eff = (sum w)^2 / sum w^2. 0 for an empty beam.
    Real beam_unevenness(const BeamCount& beam);

    // The ray share of a line leaving through an out-entry. `field_law`: the line took a
    // field-law line in the cell it leaves; `beam`: the beam's lines in that out-entry (read
    // by BALANCED only; null: no beam, r = 0 after a field-law event). An exit with no
    // field-law event has r = 1 in every setting.
    Real ray_share(ShareSetting setting, bool field_law, const BeamCount* beam);

    // The sub-cell of a line in an entry of a cell: the halves of the entry's piece (by the
    // measure of its polygons in the face's coordinates) and of its direction square.
    class SubCells {
    public:
        // The geometry and the entries must outlive this.
        SubCells(const CellGeometry& geometry, const CellEntries& entries);
        // The sub-cell (0 to SUB_CELLS - 1) of the face point st and the direction w (the
        // cell's frame) in the out-entry `entry` (out) or the in-entry (not out).
        int of(bool out, int entry, Vec2 st, Vec3 w) const;

    private:
        const CellGeometry* geometry_;
        const CellEntries* entries_;
        // By piece: the s and the t that halve its measure.
        std::vector<Vec2> median_;
    };

}  // namespace bolt
