// The entry relation G of the cells chosen, by lines (docs/implementation.md 6, 6.6: the
// definition's second term of A, M_FR (I - M_RR)^-1 M_RF started at an in-entry of the
// field). Light that is already in the field, enters a cell and leaves it without taking a
// field-law line there (a pass, a mirror's reflection, refracted light, a narrow lobe) is
// RAYS: it goes on by lines through every cell (the empty space's passes, the passes and ray
// lines of the others, chosen or not) until its first field-law line, in some cell, and
// re-enters the field at its first exit from that cell, as the lamp end's lines do (6.6).
//
// For every in-entry of a chosen cell the lines of the builder's own measure (a stratum of
// the piece's position by a sub-square of the entry's direction square: counts l_p and l_d,
// each line its own position and direction, weights summing to 1 a channel) are asked of
// their cell. What takes a field-law line there is DROPPED (the cell's MIXED block, which stays
// in the loop); every pass and ray line that leaves it goes on. The row of the in-entry is
// the weight that landed on each out-entry, per unit flux entering by it; `kept` is the
// weight that left the cell unmixed and `lost` what of it landed nowhere (absorbed on the way,
// sent to the sink, cut, laid on the in-entry of a cell with no ray part: such light cannot
// be a row of out-entries). The keys are those of the in-entry and the line (and the cell the
// answer is asked of), so a run is reproducible and the same for any number of threads.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/channels/channels.hpp"
#include "bolt/backend/solve/relation.hpp"

namespace bolt {

    // The counts of the relation: there is no default.
    struct KeptCounts {
        // The builder's own counts: positions l_p x l_p for a piece of average shape, l_d x
        // l_d sub-squares of an entry's direction square; lines an in-entry = strata x l_d^2.
        int l_p = 0, l_d = 0;
        // The cuts of a walk, as the lamp end's.
        int max_events = 0, max_steps = 0;
        std::uint64_t stream = 0;
        // For the identity check only: the line stops at its first exit from the cell it
        // entered and is binned there (the cell's own KEPT block's columns, to noise).
        bool cut_at_exit = false;
    };

    // Where the flux of each in-entry went (by global entry; zero on out-entries), a channel
    // each, per unit flux entering: emitted = dropped + absorbed + cut + sink + lost +
    // landed + laid_in, to rounding; kept = the weight that left the cell unmixed (the part
    // of emitted that is not dropped or absorbed or cut inside it).
    struct KeptLedger {
        std::vector<Colour> emitted, dropped, absorbed, cut, sink, lost, landed, laid_in, kept;
        // Lines drawn, answers asked, of them the events and the passes, the lines drawn at
        // the events, the in-entries whose lines were walked, and the cell-to-cell steps of
        // the lines (the channels).
        long lines = 0, answers = 0, events = 0, passes = 0, line_draws = 0, in_entries = 0;
        ChannelCounts channel;
    };

    // The relation of the cells `by_lines` (a vector by cell; a cell with no region or no
    // ray part is never chosen: std::invalid_argument for a chosen one). `ledger` may be null.
    // The lines find their next cell by the channels (the frame's; given none, made here).
    EntryRelation kept_relation(const Carrier& carrier, const AssembledScene& scene,
                                const std::vector<char>& by_lines, const KeptCounts& counts,
                                KeptLedger* ledger, const Channels* channels = nullptr);

}  // namespace bolt
