// The rays-only walk (docs/implementation.md 5.1): the renderer that follows every
// operator by lines alone, which is path tracing under the cell contract and the truth
// every other back-end stage is compared with. From the pinhole a line carrying
// RADIANCE is carried from cell to cell (carry/carrier.hpp) and every cell is asked
// `rays.answer`, with a receiver that discards the row:
// - PASS: the line goes on with the answer's weight.
// - EVENT: its value, if it has one, is emission and counts by the rule of EMIT; the
//   direct light is taken by connection (below); the line goes on along EVERY line of
//   the event: its n ray lines (straight draws inherit the connection, turns lose it)
//   and the field part drawn by line(h, n, u) (connected if a kernel exists). The cell's
//   `costs.max_event_lines` bounds the branching; the weight cut bounds the rest. No
//   roulette on the field law. Sharp branches below branch_target use
//   compensated sampling, with zero requesting a fully enumerated walk.
// - EMIT: counted by the classical rule: the line counts the emission it meets unless
//   its last event was smooth (its connection took the direct light of every source
//   that has `toward`) and nothing since has turned it (a pass that keeps the
//   direction does not); a source with no `toward`, a line that has met no event, and
//   the turned ray lines of an event count it. The line ends (the emitter's body is the
//   cell's own).
// - ENDED: the line ends.
// A line that has left every region is given to the empty space's cell (ability EMPTY;
// start INSIDE, its origin and direction): EMIT counts by the rule above, ENDED is
// nothing; with no such cell the line ends.
// The direct light at an event: for every cell with a source, source.toward(x, u) in
// the cell's frame, the event's kernel toward that point, the transmittance of the
// segment (the product of transmit(segment) of every cell it crosses, found by the
// carrier, and 1 through the empty space; a cell that gives no transmit blocks), over
// the density in the source's measure: AREA gives the cosine at the light over the
// squared distance, but a source that reports itself unreachable is a delta (a point
// light) whose `radiance` is the irradiance at x: no cosine, no 1 / r^2; SOLID_ANGLE
// gives the density alone.
// A path is cut when the largest channel of its weight is at most numerics().
// walk_cut_weight, or after `max_events` events or `max_steps` answers: its weight is
// booked as cut. Every random number is keyed by (pixel, sample, event, purpose).
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/carry/carrier.hpp"

namespace bolt {

    // The counts of a walk: there is no default.
    struct WalkOptions {
        // A path is cut after this many events, and after this many answers (passes
        // included).
        int max_events = 0;
        int max_steps = 0;
        // The run's key of the random numbers.
        std::uint64_t stream = 0;
        Real branch_target = 1e-3;
    };

    // Where the weight of the lines went: the weight in (1 a channel a camera line) is
    // absorbed (by a pass, an event or an end), emitted (met an emitter), cut or left
    // the scene.
    struct Ledger {
        Colour in{}, absorbed{}, emitted{}, cut{}, left{};
        // The weight of lines a cell ended by its work budget (a line trapped in glass:
        // Answer::unresolved): neither absorbed nor cut nor lost; and how many lines.
        Colour unresolved{};
        // Unscaled path mass on unselected subtrees, not absorption.
        Colour sampled_out{};
        long branch_trials = 0, branch_skips = 0;
        long unresolved_lines = 0;
        long paths = 0, events = 0, steps = 0;
        // Connections made, and those blocked (transmittance 0).
        long connections = 0, blocked = 0;
        // Paths cut by weight, and by a count.
        long cut_by_weight = 0, cut_by_count = 0;

        Colour out() const { return absorbed + emitted + cut + left + unresolved + sampled_out; }
        void add(const Ledger& other);
    };

    struct CarryPicture {
        int width = 0, height = 0, samples = 0;
        // Per pixel (rows from the top) three channels: the mean of the samples and the
        // standard error of that mean.
        std::vector<Real> mean, error;
        Ledger ledger;
    };

    // One camera sample: the pixel (i, j)'s estimate of its radiance (sample s); the
    // ledger gets the weight's fate.
    Colour carry_sample(const Carrier& carrier, const CarryCamera& camera, int i, int j, int s,
                        const WalkOptions& options, Ledger* ledger);

    // The picture: `samples` samples a pixel through the centre of each, parallel over
    // pixels.
    CarryPicture carry_render(const Carrier& carrier, const CarryCamera& camera, int samples,
                              const WalkOptions& options);

}  // namespace bolt
