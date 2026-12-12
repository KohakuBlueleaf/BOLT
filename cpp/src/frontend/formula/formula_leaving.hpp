// The leaving lines of a private unknown of the formula kind (private to frontend/formula): the
// field -> rays block of the cell. A state of the cell's private set (a patch side's leaving state,
// a medium box's) sends the light it holds out of the cell as lines of its OWN measure: the places
// of the support of the state (the patch's fragments by area, the box's regular sample) and the
// directions of its law (a uniform side: the cosine-weighted hemisphere about the fragment's side,
// whole; a side of squares: the state's own direction square; a box: the sphere, or the state's
// square of it), as a regular lattice rule of the line's index shifted by two numbers. The n
// weights of the lines add to what one unit of the state sends out, 1 a channel (the column of
// the tables: arriving states, out-entries and sink together): every line of the n carries 1 / n.
#pragma once

#include <vector>

#include "formula_patches.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    namespace detail {

        // One of the n leaving lines of the leaving unknown l: the i-th place of a rank-one lattice
        // rule over (the support's area, the state's direction square): the stratum i of n of the
        // support's area (shifted by u.x) with a second coordinate and a direction that run through
        // the golden-ratio and plastic-number sequences of i (shifted by u.x and u.y), so that for
        // any n, not only a product, the n lines are all of one weight and none repeats a stratum.
        struct LeavingPlace {
            // The place on the support, the unit direction it leaves along, and the side's unit
            // normal there (0 for a box).
            Vec3 origin{}, direction{}, normal{};
            // A patch's line: the piece the place lies on (-1 for a box), the piece's face when it lies
            // in one (-1 else) and a length at which a probe from the side meets the piece
            // (a quarter of the piece's width).
            int piece = -1, face = -1;
            Real reach = 0.0;
            bool box = false;
            // The weight per unit of the unknown: 1 / n, or 0 for a line of a side of squares that
            // leaves below the plane of the fragment it starts on (its direction square holds
            // directions the surface does not leave along: the tables never send light there).
            Real weight = 0.0;
        };
        LeavingPlace leaving_place(const PatchSet& patches, const std::vector<Piece>& pieces, int l,
                                   int i, int n, Vec2 u);

    }  // namespace detail

}  // namespace bolt
