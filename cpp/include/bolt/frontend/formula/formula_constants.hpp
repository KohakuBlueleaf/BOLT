// The numbers of the formula kind's balance and of its own tests, in ONE place, each with the
// sentence that says what it guards. None is a length or a count of the scene; none is tuned to a
// picture.
#pragma once

#include "bolt/core/real.hpp"

namespace bolt {

    namespace formula_constants {

        // The most sweeps of the balance of the tables (the program's key `bsweeps`) when none is
        // asked: a power of two of the checkpoints below, enough for the cells that converge (they
        // end in a few hundred sweeps) and a bound on the work of those that converge only like 1/k;
        // it fixes the accuracy of the candidate and no legality, since to any count the cell hands
        // out a valid table.
        constexpr int BALANCE_SWEEPS_DEFAULT = 1024;

        // The sweeps stop when every row is within this of its exact measure: the rounding of the
        // rows' sums, below which a sweep changes nothing.
        constexpr Real BALANCE_TOLERANCE = 1e-12;

        // The first checkpoint of the sweeps (then each doubling): where the residual's decrease is
        // read and the candidate of least loss of each component is kept; the residual's first
        // decrease is read no earlier, because the first sweeps are not yet a rate.
        constexpr int BALANCE_FIRST_CHECK = 16;

        // The sweeps stop as flat when doubling them lowers the total loss of the kept candidates
        // (the part of the measure the common sub-measure refuses: what the cell hands out) by less
        // than this share of the measure: below a ten-thousandth of the light a cell handles a
        // sweep's gain is not worth its cost (a support with no total support converges like 1/k,
        // the residual halving per doubling at twice the cost, and its loss no longer moves).
        constexpr Real BALANCE_GAIN = 1e-4;

        // A hit nearer than this along a line that starts on a surface is that surface itself where the
        // surface is another plane's (a contact at the state's point): the surface's OWN plane is excluded
        // by the geometry (a flat piece is not met again by a line that leaves it), at any distance.
        constexpr Real SELF_HIT = 1e-9;

        // A direction of the neighbours' spread whose eigenvalue is below this share of the largest
        // carries no slope (the neighbours lie along one line: the spread's smaller axis is rounding).
        constexpr Real SLOPE_EIGENVALUE_FLOOR = 1e-3;

        // How far past a segment's end the solid intervals look for the crossing of the solid's
        // surface the segment ends on, as a share of the segment's length (a segment that ends on
        // the surface of the solid it is inside has that surface as a crossing from behind: the
        // rounding of the end point, no length of the scene).
        constexpr Real SOLID_END_MARGIN = 1e-6;

        // A point the cell computed to lie on a surface (an event's point, where a segment starts) lies within
        // this many units of the last place, of the size of its coordinates, from the plane of that surface: the
        // plane a segment that starts there never meets again.
        constexpr Real ON_SURFACE_ULPS = 64.0;

        // A probe from a point of a piece along its normal meets the piece itself when the distance
        // it finds agrees with the one it was sent for within this share (rounding of the cell's
        // answer for a piece lying in a face).
        constexpr Real PROBE_DISTANCE_MATCH = 1e-3;

        // The measurement counts an element as receiving nothing when its uniform furnace (the
        // share of its measure the other elements send it) is at most this: rounding of the sums, far
        // below any share a line can make.
        constexpr Real ZERO_FURNACE = 1e-9;

        // The tolerance of the kind's own tests of the tables: this many units of the last place of
        // the type for each term added to a sum (the rounding of the sum, nothing else: never a
        // picture's tolerance).
        constexpr Real TEST_ULPS_PER_TERM = 8.0;

    }  // namespace formula_constants

}  // namespace bolt
