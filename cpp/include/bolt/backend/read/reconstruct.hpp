// The reconstruction of the field a look-up reads through (docs/implementation.md 7.1, formulation
// 9.3): the value at a line (a point of a face and a direction) is a convex combination of the
// values of the entries around it, the weights not negative, summing to one, continuous across
// the borders of pieces and of direction squares, and never across the boundary of a part (the
// pieces that share an edge on one face are the assembly's neighbours: `CellEntries::neighbours`).
//   in position   the pieces near the point: piece q has the weight psi_q = max(0, 1 - d_q / h_q)
//                 with d_q the distance of the point to q's polygons and h_q half the side of the
//                 square of q's area; the weights psi_q / sum psi (1 inside q away from its
//                 neighbours' reach, 1/2 and 1/2 on the border of two equal pieces);
//   in direction  the bilinear tent of the K x K squares in the square coordinates of the
//                 direction (a square's centre is its own, the edge of the domain holds its edge
//                 squares).
// The weights of an entry are the product of the two. A constant stays a constant and no value
// above the largest of the entries is read.
#pragma once

#include <vector>

#include "bolt/unified/entries.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    class Reconstruction {
    public:
        // An entry of the cell (its local number on the side asked) and its weight.
        struct Term {
            int local = 0;
            Real weight = 0.0;
        };

        // The geometry and the entries must outlive it.
        Reconstruction(const CellGeometry& geometry, const CellEntries& entries);

        // The square point in [0, 1]^2 of the direction w (any side of the face) in the face's
        // own squares.
        Vec2 square_point(int face, Vec3 w) const;

        // The convex combination, over the in-entries (`in`) or the out-entries, at the point
        // `st` (face coordinates) and the square point `sq` of the face of `piece`, around that
        // piece and its neighbours' neighbours.
        void weights(bool in, int piece, Vec2 st, Vec2 sq, std::vector<Term>* out) const;

        // The line of the cell's point `from` (the reader) that stands for an in-entry: from
        // `from` along the centre of the entry's direction square, to the face of its piece; its
        // point is the nearest point of the piece to where that line meets the face's plane, its
        // direction (the entry's own square's centre where the line meets the piece itself) the
        // one from `from` to that point. Sets the face coordinates and the square point of the
        // line where it meets the face.
        void reading_line(int in_entry, Vec3 from, Vec2* st, Vec2* sq) const;

    private:
        const CellGeometry& geometry_;
        const CellEntries& entries_;
    };

}  // namespace bolt
