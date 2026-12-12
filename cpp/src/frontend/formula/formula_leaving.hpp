// The leaving lines of a private unknown of the formula kind (private to frontend/formula): the
// field -> rays block of the cell. A state of the cell's private set (a patch side's leaving state,
// a medium box's) sends the light it holds out of the cell as lines of its OWN measure: the places
// of the support of the state (the patch's fragments by area, the box's regular sample) and the
// directions of its law (a uniform side: the cosine-weighted hemisphere about the fragment's side,
// whole; a side of squares: the state's own direction square; a box: the sphere, or the state's
// square of it), as a regular lattice of positions x directions shifted by two numbers. The
// weights of the n lines add to what one unit of the state sends out, 1 a channel (the column of
// the tables: arriving states, out-entries and sink together).
#pragma once

#include <vector>

#include "formula_patches.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    namespace detail {

        // The lattice n lines make: `positions` places, each with side x side directions (the
        // directions' lattice is square in the state's direction domain); n lines are
        // positions x side^2 lines, the remainder of n over that product (fewer than side^2 when
        // n is no product) runs through the positions again, so the lattice is whole when n is
        // positions x side^2 and the weights are 1 / n in any case.
        struct LeavingLattice {
            int positions = 1, side = 1;
        };
        LeavingLattice leaving_lattice(int n);

        // One of the n leaving lines of the leaving unknown l.
        struct LeavingPlace {
            // The place on the support, the unit direction it leaves along, and the side's unit
            // normal there (0 for a box).
            Vec3 origin{}, direction{}, normal{};
            // A patch's line: the piece the place lies on and a length at which a probe from the side
            // meets it (a quarter of the fragment's width).
            int piece = -1;
            Real reach = 0.0;
            bool box = false;
            // The weight per unit of the unknown: 1 / n, or 0 for a line of a side of squares that
            // leaves below the plane of the fragment it starts on.
            Real weight = 0.0;
        };
        LeavingPlace leaving_place(const PatchSet& patches, const std::vector<Piece>& pieces, int l,
                                   int i, int n, Vec2 u);

    }  // namespace detail

}  // namespace bolt
