// The lamp: a rectangle of a box's face that emits (a hand-written unified cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A lamp: the rectangle [lo, hi] (face coordinates) of the face `face` emits
    // the uniform radiance Le toward the room; the body is black (every other line
    // ends). A source only: emit, toward and the answer's EMIT.
    HandmadeCell lamp(Vec3 half, int n, int K, int face, Vec2 lo, Vec2 hi, Colour Le);

}  // namespace bolt
