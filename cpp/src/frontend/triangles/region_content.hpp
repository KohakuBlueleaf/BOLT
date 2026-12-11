// What a triangle region holds and how a line meets it (private to frontend/triangles):
// the pieces the region owns in the cell's own frame, their tree, and the three
// questions the kind's answers are made of: where a line first meets a surface or leaves,
// and whether a straight segment is blocked.
//
// The cell's own frame is the world translated by `origin` (a rigid placement, so a
// region moved as a whole is only solved again). A surface that lies in a face looks out
// of the region (ownership, docs/implementation.md 2): a line that enters by that face at
// a point it holds meets its front at distance 0; a line that reaches the face at a point
// it holds from inside meets its back. Every other surface is met for t > 0 strictly, the
// plane of the surface a line leaves left out; no ray is moved off a surface.
#pragma once

#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/piece_tree.hpp"
#include "bolt/unified/geometry.hpp"
#include "bolt/unified/ray_part.hpp"

namespace bolt {

    namespace detail {

        // What a line met first inside the region.
        struct Meeting {
            // SURFACE: an owned surface (piece, the side met, the point); EXIT: it
            // leaves by a face (face, its coordinates, the point); ABSORBED: it met a
            // one-sided surface from behind or no face to leave by.
            enum class Kind { SURFACE, EXIT, ABSORBED };
            Kind kind = Kind::ABSORBED;
            // From the line's start.
            Real distance = 0.0;
            int piece = -1;
            bool back = false;
            int face = -1;
            Vec2 st;
            Vec3 point{};
        };

        class RegionContent {
        public:
            // `world_pieces`: the region's pieces (ownership) in the world; `origin`:
            // the world point of the cell frame's origin; `geometry`: the region in the
            // cell's frame; `plane_tolerance`: the length within which a point lies on
            // a surface's plane (numerics' plane_group_distance of the scene's size).
            RegionContent(const std::vector<Piece>& world_pieces, Vec3 origin,
                          CellGeometry geometry, Real plane_tolerance);

            const CellGeometry& geometry() const { return geometry_; }
            // The pieces in the cell's frame, in the ownership's order.
            const std::vector<Piece>& pieces() const { return pieces_; }
            Vec3 origin() const { return origin_; }

            // The line entering by `face` at the face coordinates `st` along d (into the
            // region).
            Meeting enter(int face, Vec2 st, Vec3 d) const;
            // The line leaving the surface point `from` of `piece` along d.
            Meeting leave(int piece, Vec3 from, Vec3 d) const;
            // The line starting at the point o inside the region along d.
            Meeting start(Vec3 o, Vec3 d) const;

            // True if the segment (the whole connection, in the cell's frame) is blocked
            // by a surface of this region that it strictly crosses: a surface whose
            // plane holds the segment's start or its end does not block it (the segment
            // starts or ends on it).
            bool blocks(const LineSegment& segment) const;

            // The length of the segment inside the region (what a medium of the region
            // attenuates).
            Real length_inside(const LineSegment& segment) const;

        private:
            Meeting march(Vec3 o, Vec3 d, int skip_plane) const;
            // The point x lies on the plane of the piece (within the tolerance).
            bool on_plane(const Piece& pc, Vec3 x) const;

            std::vector<Piece> pieces_;
            Vec3 origin_;
            CellGeometry geometry_;
            Real tolerance_;
            // The pieces lying in each face.
            std::vector<std::vector<int>> in_face_;
            // The pieces not in a face.
            PieceTree tree_;
        };

    }  // namespace detail

}  // namespace bolt
