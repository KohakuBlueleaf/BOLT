// The boundary between field and rays (docs/implementation.md 7): where a line that
// would read an in-entry stops being a ray, by the one number e.
#pragma once

#include "bolt/core/colour.hpp"

namespace bolt {

    // What a piece cannot hold of a point reader in position, seen head-on at t sides of
    // the piece: b_pos(t) = 1 - (t^2 / (t^2 + 1/2))^(3/2) (1 at the face itself).
    Real b_pos(Real t);

    // Whether a line of weight w (relative to the weight its reader's event received)
    // reads an in-entry after a last segment of t sides of the entry's piece, when the
    // entry cannot hold d_pos and d_dir of the light (radiances) and the reader's own
    // light is lref: w (b_pos(t) d_pos + d_dir) <= e lref, channel by channel, every
    // channel allowing it. e = 0 never reads; e = infinity reads at the first face.
    bool reads_entry(Real e, Colour w, Real t, Colour d_pos, Colour d_dir, Colour lref);

    // Whether the direction term alone refuses: w d_dir > e lref in some channel (a
    // statistic of the refusals: a refusal the position term makes is the rest).
    bool dir_alone_refuses(Real e, Colour w, Colour d_dir, Colour lref);

}  // namespace bolt
