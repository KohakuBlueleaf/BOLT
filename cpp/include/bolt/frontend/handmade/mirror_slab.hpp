// The mirror slab: a box whose one face is a mirror (a hand-written unified cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A mirror slab: the face `face` is a mirror of weight k: a line that enters it
    // leaves by the same face in the reflected direction with weight k (a PASS at
    // distance 0); a line that enters another face crosses the empty box and leaves, or ends
    // at the surface's back (as the diffuse slab's). Rays only.
    HandmadeCell mirror_slab(Vec3 half, int n, int K, int face, Colour k);

}  // namespace bolt
