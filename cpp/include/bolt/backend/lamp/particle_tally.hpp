// The truth of the lamp side by particles (docs/implementation.md 8, 6.5): light
// particles from the same sources, followed by the WHOLE ray form (of every event one
// line, drawn among all its lines, the field-law line included, and carrying their sum:
// the rays-only walk carrying light), counted where they cross faces. It is independent of the lamp side's rows and of the solve: the
// truth of S here and of the solved u and xu later.
//
// What is counted, by global entry (the assembly's one numbering of in-entries and
// out-entries), in the flux the particles carry across the entry's face (6.6):
//   before      particles that are NEVER MIXED: they have taken no field-law line (the
//               line i = n of an event); every pass and every ray line (i < n) keeps a
//               particle never mixed, across cells;
//   after       particles that are mixed: they have taken a field-law line;
//   first_exit  by out-entry, the field part (ray_share's 1 - r, the label below) of each
//               exit after a field-law event of the part of the particle that is still the
//               lamp's: the quantity the lamp side's S stands for (with ALL_FIELD: the first
//               exit from the cell of the particle's first field-law line);
//   field, ray  the label: at an exit after a field-law event (1 - r) of the particle is FIELD
//               and r RAY; at an exit with none it is RAY where the cell's unmixed light goes by
//               lines (else as it was); a particle laid in a cell with no ray part is FIELD;
//   total       every crossing (before + after): no label.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/lamp/lamp_side.hpp"

namespace bolt {

    // The counts of the tally: there is no default. `batches` independent batches (at
    // least 2), each of `particles` particles over all the sources (in proportion to
    // their power, uniformly random positions and directions, numbers keyed by (run,
    // batch, cell, particle)); every batch carries the whole of the sources' power. A
    // particle is cut as a lamp side's line is.
    struct TallyCounts {
        int batches = 0;
        long particles = 0;
        int max_events = 0;
        int max_steps = 0;
        std::uint64_t stream = 0;
        // The cells whose unmixed light goes by lines (a vector by cell; empty: none): the
        // state of a particle, FIELD or RAY, below.
        std::vector<char> by_lines;
        // The label of a particle at an exit after a field-law event (ray_share, as the stages
        // that carry the light take it): the setting; by global out-entry the ray share of the
        // cell's own lines there (Operators::share; empty: the setting's
        // share with no beam); the lamp end's shares (by source, stage and out-entry) for the
        // part of the particle that is still the lamp's. ALL_FIELD with none is the label by the
        // kind of event.
        ShareSetting share = ShareSetting::ALL_FIELD;
        ShareTable cell_share;
        // The landing rule's fine content by global in-entry (Operators::fine; null or all 0: none):
        // the label of an exit follows its line one step to the in-entry it lands on.
        const std::vector<Real>* fine = nullptr;
        LampShares lamp_share;
        // FIELD emission belongs to RF; absent labels and mixed carriers use RR.
        std::vector<SourceCarrier> source_carriers;
    };

    // The mean over the batches of a flux by global entry and the standard error of that
    // mean (from the batches' own spread), a channel each.
    struct TallyFlux {
        std::vector<Colour> mean, error;
    };

    struct ParticleTally {
        int batches = 0;
        TallyFlux before, after, first_exit;
        // INSIDE and local LEAVE launches: first world IN or home OUT, regardless of label.
        TallyFlux physical, block_physical;
        Colour world{}, miss{}, unmapped{}; // batch sums, like ledger
        // The flux by the STATE of the particles (the cells chosen by TallyCounts::by_lines):
        // a particle starts RAY; when it leaves a cell it is FIELD if it took a field-law
        // line there during this visit; else, if the cell is chosen (its unmixed light is
        // rays) it is RAY, if not (it is in bins: the empty space always) its state is as it
        // was. With no cell chosen FIELD is `after` and RAY is `before`, to the bit.
        TallyFlux field, ray;
        // Every crossing, with no label: before + after.
        TallyFlux total;
        // THE FOUR BLOCKS by out-entry of the particles' own walk (no label drawn: a particle carries
        // two weights, w_F the light that is field and w_R the lamp's rays, and at every visit of a cell
        // books, with beta the visit's throughput and r_F, r_R the model's share of lines for light that
        // entered as field and as rays (the cell's share after a field-law event and the lamp end's share;
        // whole or none where no event splits): ff = beta (1 - r_F) w_F, fr = beta r_F w_F, rf = beta (1 -
        // r_R) w_R, rr = beta r_R w_R, the entering pair kept until the exit; w_F' = ff + rf, w_R' = rr.
        // `unsplit`: the light the model carries by lines that came from field in a cell (its later shares
        // are not read: a total only, never split). ff + fr + rf + rr + unsplit = the out-entries' total
        // flux (before + after) to rounding. Block versions as for the others.
        TallyFlux ff, fr, rf, rr, unsplit;
        TallyFlux block_ff, block_fr, block_rf, block_rr, block_unsplit;
        // By block (the `blocks` given): each flux summed over the block's entries, each
        // batch summed first, so the standard error is that of the sum (entries of one
        // block are not independent).
        TallyFlux block_before, block_after, block_first_exit, block_field, block_ray, block_total;
        // The ledger summed over the batches: the weight of every particle ends in the
        // sink, absorbed, cut, lost, or `laid_in` (held by a cell with no ray part, at
        // the in-entry it is counted in); the S members are zero.
        LampLedger ledger;
    };

    // The tally of `scene` (the cells of the carrier, in the order they were assembled,
    // bound to the entries by prepare_operators). Parallel over batches, each batch
    // followed in one thread: the result is independent of the thread count, to the
    // bit. `blocks` are lists of global entries (a piece's squares, a face's out-entries,
    // one square over a face): their first exit is summed per batch. Throws
    // std::invalid_argument for a count below 1 (batches below 2) and for an entry out
    // of range. The lines find their next cell by the channels (the frame's; given none,
    // made here).
    ParticleTally particle_tally(const Carrier& carrier, const AssembledScene& scene,
                                 const TallyCounts& counts,
                                 const std::vector<std::vector<int>>& blocks = {},
                                 const Channels* channels = nullptr);

}  // namespace bolt
