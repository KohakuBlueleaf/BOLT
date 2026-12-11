// A slab that gives the field only with its field part declared zero and a false
// premise (a hand-written unified cell: legal() refuses it).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A slab that gives the field only, its field part declared ZERO and its
    // premise ("the rays left out add nothing") false: the surface reflects. The
    // premise's test builds the operator of the dropped ray part and returns its
    // largest column sum.
    HandmadeCell zero_field_slab(Vec3 half, int n, int K, int face, Colour rho);

}  // namespace bolt
