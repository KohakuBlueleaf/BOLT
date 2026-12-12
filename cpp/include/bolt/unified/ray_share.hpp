// The ray share of a line that leaves a cell through an out-entry (docs/implementation.md 5.2,
// 6.6): every beam is carried by the field and by rays at once; at an exit (1 - r) of the
// line's weight is laid on the out-entry (the field part) and r goes on as the line (the ray
// part). ray_share is the ONE function that decides r; every walk (the builder, the lamp end,
// the entry relation, the tally's label) asks it.
#pragma once

#include <array>
#include <vector>

#include "bolt/geometry/polygon.hpp"
#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    // ALL_FIELD: r = 0 at an exit after a field-law event (the field part is all of it);
    // ALL_RAYS: r = 1 at every exit; NEEDED: the smallest r at which the field share's bias
    // is down to the noise the beam's lines carry anyway (needed_share).
    enum class ShareSetting { ALL_FIELD, ALL_RAYS, NEEDED };

    // The sub-cells of an entry: its piece halved in each of its two position coordinates
    // by measure and its direction square halved in each of its two coordinates.
    constexpr int SUB_CELLS = 16;

    // The shares of an entry's measure the sub-cells hold (the sub-cell index is
    // pu + 2 pv + 4 du + 8 dv); they sum to 1.
    using SubShares = std::array<Real, SUB_CELLS>;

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

    // What the rule asks of a beam at an out-entry: its effective number of lines
    // n_eff = (sum w)^2 / sum w^2 and its relative unevenness squared inside the entry
    // (`spread`, 0 where the estimate is within twice its own standard deviation).
    struct BeamStat {
        Real n_eff = 0.0, spread = 0.0;
    };

    // The unevenness u2 of a beam inside an entry, for the rule: the chi-square
    // sum_s (p_s - e_s)^2 / e_s of the sub-cells' shares (p_s the share of the beam's weight in
    // sub-cell s, e_s the share of the entry's measure it holds) with its noise floor
    // (m - 1) / n_eff taken off, m the sub-cells of positive measure. The form it takes depends
    // on what the beam's lines can carry:
    // - POSITION, from `piece_positions` (the lines of the beam in all the entries of the entry's
    //   piece, by position quarter, sub-cells 0 to 3 of a BeamCount): the box's outline is a matter
    //   of position and a pool over the piece's direction squares carries it; used where its
    //   estimate is above twice its standard deviation sqrt(2 (m - 1)) / n_eff, else 0;
    // - DIRECTION, from the entry's own lines (`own`): the part of its own estimate that its
    //   position quarters do not hold, used only where the entry's own estimate is above twice
    //   its standard deviation, else 0;
    // the sum, or the entry's own whole estimate where that is larger and above its noise.
    // n_eff is the entry's own. No estimate within its own noise gives a spread.
    BeamStat beam_stat(const BeamCount& own, const SubShares& measure,
                       const BeamCount& piece_positions);

    // The effect size of a table of SUB_CELLS rows (the sub-cells of an entry) and `classes`
    // columns (what the receiver does with a unit of light that lands in the sub-cell), stored
    // by row: phi^2 = chi-square / T = sum_{s,k} (N_sk - R_s C_k / T)^2 / (R_s C_k), R and C
    // the row and column sums, T the total. `lines`: the table counts lines (the permutation
    // expectation (R - 1)(C - 1) / (T - 1) of the chi-square over T, R and C the rows and columns
    // that hold lines, is taken off, and *noise gets the standard deviation sqrt(2 (R - 1)
    // (C - 1)) / T of the estimate under no dependence); otherwise the table is exact (shares of
    // the measure: nothing taken off, *noise 0). Not clipped. 0 for an empty table.
    Real table_effect(const std::vector<Real>& table, int classes, bool lines, Real* noise);

    // The ray share needed at an out-entry (5.2): with A = n_eff u2 s2 (the field share's
    // relative bias squared, u2 s2, over the noise of the beam's lines, 1 / n_eff; 0 where u2
    // or s2 is not positive) and C = s2 (the ray form's own noise in the same unit): r = 0 when
    // A <= 1, else 1 - f with f the larger root of f^2 A + (1 - f)^2 C = 1, f = (C + sqrt(A + C
    // - A C)) / (A + C), or C / (A + C) where the root is not real.
    Real needed_share(const BeamStat& beam, Real receiver_spread);

    // The ray share of a line leaving through an out-entry. `field_law`: the line took a
    // field-law line in the cell it leaves; `beam`: the beam's lines in that out-entry (read
    // by NEEDED only; null: no beam, r = 0 after a field-law event); `receiver_spread`: the
    // receiver's unevenness s2 inside the entry. An exit with no field-law event has r = 1 in
    // every setting.
    Real ray_share(ShareSetting setting, bool field_law, const BeamStat* beam,
                   Real receiver_spread);

    // The median lines of a piece: the s and the t that halve its measure.
    Vec2 piece_medians(const ConvexSet& polygons);
    // The area of a polygon in the quarter (pu + 2 pv, as in SubShares) of a piece cut at
    // `median`.
    Real quarter_area(const Polygon& polygon, Vec2 median, int quarter);

    // The sub-cell of a line in an entry of a cell: the halves of the entry's piece (by the
    // measure of its polygons in the face's coordinates) and of its direction square.
    class SubCells {
    public:
        // The geometry and the entries must outlive this.
        SubCells(const CellGeometry& geometry, const CellEntries& entries);
        // The sub-cell (0 to SUB_CELLS - 1) of the face point st and the direction w (the
        // cell's frame) in the out-entry `entry` (out) or the in-entry (not out).
        int of(bool out, int entry, Vec2 st, Vec3 w) const;
        // The shares of the entry's measure its sub-cells hold.
        SubShares measure(bool out, int entry) const;
        // The entry's piece (its number in the cell's own order).
        int piece_of(bool out, int entry) const;

    private:
        const CellGeometry* geometry_;
        const CellEntries* entries_;
        // By piece: the s and the t that halve its measure, and the four quarters' shares.
        std::vector<Vec2> median_;
        std::vector<std::array<Real, 4>> quarter_;
    };

}  // namespace bolt
