// The lamp side of the back end on unified cells (docs/implementation.md 6.5): the
// right-hand side of the field equation, made by lines from the cells' sources. It
// reads only what a unified cell is: its source (emit, bounds, an optional field
// form), its ray part (answer, line) and the assembly's entries and numbering; no
// triangle, no material, no albedo and no kind.
//
// Every cell with a source draws lines carrying LIGHT (a lattice over the source's
// own number pairs, jittered by keyed numbers, the lines of a source in proportion to
// its power). Each is carried from cell to cell by the carrier as free passage (a PASS
// that keeps the direction) until its FIRST MEETING OF A SURFACE: the first answer
// that is an EVENT or a PASS that turns the line, in a cell c. From there the light
// stays in c's hands and nothing is carried into a second cell:
//   a turning PASS   its weight is added to S at the out-entry of c it leaves by;
//   an EVENT         its row is added to S (out-entries and private unknowns); every
//                    line of the event the row does not stand for is followed inside c
//                    by c's own answers: the n ray lines, and the field-law line (i =
//                    n) when the cell gave no row; each such line that leaves c adds
//                    its weight to S at the out-entry it leaves by, another event is
//                    the same again, EMIT and ENDED absorb;
//   a cell with no ray part   the line lands in the in-entry that holds its point and
//                    direction and is added to laid_in: the solve applies that cell's
//                    field part to it.
// A line that leaves every region goes to the sink.
#pragma once

#include <cstdint>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/carrier.hpp"

namespace bolt {

    // The counts of the lamp side: there is no default. `lines` is the number of lines
    // of all the sources together, shared among them by their `bounds.power` (every
    // source with power gets at least one position cell); a source's lattice is
    // positions x positions by direction_side x direction_side. A line is cut after
    // max_events events (of its sharp chain) and after max_steps answers; `stream` is
    // the run's key of the random numbers.
    struct LampCounts {
        long lines = 0;
        int direction_side = 0;
        int max_events = 0;
        int max_steps = 0;
        std::uint64_t stream = 0;
    };

    // Where the emitted power went, a channel each. emitted = sink + absorbed + cut +
    // lost + s_field + s_rows + s_exits + s_turning + laid_in, to rounding.
    struct LampLedger {
        // The power the sources emitted (the weights of their lines, and the sums of
        // their field forms).
        Colour emitted{};
        // Lines that left every region.
        Colour sink{};
        // Weight a pass or an event removed, and lines that ended or met an emitter.
        Colour absorbed{};
        // Weight of a chain cut by its weight or by a count.
        Colour cut{};
        // Weight that fell on no piece (of a cell with no ray part, or at an exit):
        // blocked by the cell's own content, or held by none by rounding.
        Colour lost{};
        // The power of S, apart by how it got there: the field forms of sources; the
        // rows of events; the exits, after an event, of the lines the row does not stand
        // for; the exits of PASSES THAT TURN the line at its first meeting of a surface.
        Colour s_field{}, s_rows{}, s_exits{}, s_turning{};
        // The power of laid_in.
        Colour laid_in{};
        long lines = 0, events = 0, steps = 0, passes = 0;
        long cut_by_weight = 0, cut_by_count = 0;

        Colour s_power() const { return s_field + s_rows + s_exits + s_turning; }
        Colour out() const { return sink + absorbed + cut + lost + s_power() + laid_in; }
        void add(const LampLedger& other);
    };

    struct LampSide {
        // By unknown (the assembly's numbering): the flux the lamp side puts on the
        // out-entries and the private unknowns; zero on every in-entry.
        std::vector<Colour> S;
        // By unknown: the flux laid on the in-entries of cells that have no ray part
        // (and the IN vectors of a source's field form); zero on every out-entry and
        // every private unknown.
        std::vector<Colour> laid_in;
        LampLedger ledger;
    };

    // The lamp side of `scene` (assembled from the cells the carrier holds, in the same
    // order, and those cells bound to its entries by prepare_operators: the lamp side
    // runs after it).
    //
    // A source that has a field form (ability SOURCE_FIELD, `source.field` not empty)
    // adds it to S (its OUT and PRIVATE vectors) and to laid_in (its IN vectors)
    // directly, and its lines are not drawn: a source's light is its field form where
    // it has one and its lines otherwise, never both.
    //
    // A line a source starts on a face of its cell and sends outward (Line::face >= 0
    // and the direction out of that face) leaves the cell at once; any other start is
    // asked of the cell itself (start INSIDE).
    //
    // The result is independent of the number of threads: the lines are cut into
    // blocks of a fixed number of lines, each block is summed in order, and the blocks
    // are added in their order. Throws std::invalid_argument for a count below 1, for a
    // row of light on in-entries or products, and for a private unknown the scene has
    // not numbered.
    LampSide lamp_side(const Carrier& carrier, const AssembledScene& scene,
                       const LampCounts& counts);

}  // namespace bolt
