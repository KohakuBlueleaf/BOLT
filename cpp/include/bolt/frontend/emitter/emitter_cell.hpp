// The kind of cell that is only a source (docs/implementation.md 5.1, 5.3): a convex
// region whose body is black and which emits, from a part of one face or from its whole
// volume. It has the ability SOURCE_ONLY and no operator (every line that enters is
// ended, or meets the emission); both are given in the ray form of the source (emit,
// toward, the answer's EMIT).
//
// The field form of the source (the right-hand side on the cell's out-entries; the cell
// gives it in `callbacks.express_source` on the entries it is bound to, with the
// ability SOURCE_FIELD; `source.field` stays empty on the cell as made) is, by
// out-entry o: for the surface emitter S[o] = L x area(piece(o) cut by the emitting
// part) x pi / K^2 for every out-entry of the emitting face, 0 elsewhere, exactly; for
// the volume emitter the integral over the piece of o and the square of o of j l(y, w)
// cos(t) dw dA, l the chord of the line from y against w inside the region (by a
// lattice, below), whose sum over all out-entries is 4 pi j V. One arrival class.
#pragma once

#include <memory>

#include "bolt/geometry/polygon.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    class EmitterCell {
    public:
        // A surface emitter: the part `part` (a convex polygon in the face's
        // coordinates (s, t), counter-clockwise; empty: the whole face) of face `face`
        // of the region emits the radiance `radiance` toward the outside (a Lambert
        // emitter: power pi L A, the cosine law); everything else of the cell is black.
        // Throws std::invalid_argument for a face out of range, a part with no area
        // inside the face or a negative radiance.
        static EmitterCell face(const Region& region, int n, int K, int face,
                                const Polygon& part, Colour radiance);

        // A volume emitter: a black body that emits uniformly in its volume, j (power
        // per volume, per steradian; a channel each) at every point, isotropically. The
        // radiance a line finds leaving it is j times the chord it came through; the
        // cell's lines (a source's) start at points uniform in the volume, power 4 pi j
        // V. The light of other sources is absorbed by the body.
        //
        // form_side: the lattice of the field form's integral, form_side^2 points of a
        // piece by form_side^2 directions of a square (a count of 1 or more, no
        // default).
        static EmitterCell volume(const Region& region, int n, int K, Colour j,
                                  int form_side);

        // The unified cell: the region, ability SOURCE_ONLY (and ANALYTIC_SOURCE for
        // the surface emitter), the ray part (EMIT, black transmit), the source, a zero
        // operator, the declaration BOTH.
        UnifiedCell unified() const { return cell_; }

    private:
        UnifiedCell cell_;
    };

}  // namespace bolt
