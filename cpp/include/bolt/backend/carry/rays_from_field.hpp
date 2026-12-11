// The framework's ray part of a cell that has none (docs/implementation.md 5.1: a cell
// that is only a table has no edges, and a line that reaches it lands in its bins): the
// line that enters through a face falls into the in-entry that holds its point and
// direction; an out-entry is drawn from that column of the field part in proportion to
// its values (the weight: the column's sum, per channel); the line leaves from a point
// uniform in that out-entry's piece, along a direction uniform in projected solid angle
// in its square.
//
// A line that carries radiance does the same. The table is reciprocal (T(o <- i) nu(i)
// = T(i' <- o') nu(o')): the radiance leaving by the out-entry o' is the sum over
// in-entries i of T(i' <- o') times the radiance arriving along i, i' the reverse of i;
// so from the camera's line, which is the reverse of o' (it falls into the in-entry
// o), the column o is drawn and the line leaves by i'. It is the same draw from the
// same column.
//
// What a table cell does not have: an event (no row, no lines, no kernel), a line that
// starts inside it or leaves an event (ended), and a transmittance for a straight
// segment, which is 0: a table lets no connection through.
#pragma once

#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The ray part of `cell`'s field part on `entries` (the cell's geometry and the
    // entries are copied). The field part's blocks must all go from the in-entries to
    // the out-entries (any format but a private set or a product); else
    // std::invalid_argument.
    RayPart rays_from_field(const UnifiedCell& cell, const CellEntries& entries);

}  // namespace bolt
