// The transmittance of a straight segment through the cells it crosses (docs/
// implementation.md 5.1, the connection's visibility): what a connection from an event
// to a point of a source multiplies its value by.
#pragma once

#include <cstdint>

#include "bolt/backend/carry/carrier.hpp"

namespace bolt {

    // The transmittance, a channel each, of the straight segment from the event of cell
    // `e` (its kernel's `leaving`, in e's frame: the origin at the event, the unit
    // direction, the length) to the world point `target` of cell `target_cell` (-1 when
    // the target lies in the empty space, as a point light or a point beyond the
    // scene).
    // The product of transmit(segment) of every cell the segment crosses, found by the
    // carrier, and 1 through the empty space; a cell that gives no transmit blocks.
    // THE WHOLE SEGMENT RULE: every cell crossed after the event's own is given the
    // whole segment (from the event to the target, in its own frame, with the face and
    // the face coordinates where the segment leaves THAT cell), so that a surface in
    // the face it enters by is crossed and not merely started on; the event's own cell
    // is given the segment as far as the face it leaves by (or `leaving` as it is when
    // `leaving.face` is -1). The segment ends on the target cell's boundary: that cell
    // is not asked. `key` picks among the cells that hold a point on an edge
    // (Carrier::across).
    Colour segment_transmittance(const Carrier& carrier, int e,
                                 const LineSegment& leaving, Vec3 target,
                                 int target_cell, std::uint64_t key);

}  // namespace bolt
