// The content of a triangle region as plain arrays in the cell's own frame: what a realisation of
// the region's ray part on another device reads (frontend/triangles/optix). The numbers are the
// region's own, bit for bit: its pieces as it meets them, its tree as it walks it, its faces.
#pragma once
#include <memory>
#include <vector>
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/piece_tree.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/geometry.hpp"

namespace bolt {

    struct RegionArrays {
        // The scene (its materials and triangles, read by piece).
        std::shared_ptr<const Scene> scene;
        // The region's geometry in the cell's frame (the faces a line leaves by).
        CellGeometry geometry;
        // The cell's frame's origin in the scene (a point of the scene is a point of the cell plus it).
        Vec3 origin{};
        // The pieces in the cell's frame, in the region's order (two-sided as the region meets them).
        std::vector<Piece> pieces;
        // By face, the pieces lying in it.
        std::vector<std::vector<int>> in_face;
        // The tree over the pieces not in a face.
        std::vector<PieceTree::Node> nodes;
        std::vector<int> members;
        // By piece: 0 opaque, 1 partly covered, 2 alpha-tested (empty: none partly covered).
        std::vector<char> partial;
        // The region holds a medium; a face meets a glass body's section.
        bool medium = false, bodies = false;
        // The medium's law (frontend/triangles/region_medium.hpp, MediumLaw): its extinction, the phase function's
        // mean cosine, the albedo, and whether its lobe is sharp (a ray line).
        Real medium_sigma = 0.0, medium_g = 0.0;
        Colour medium_albedo{};
        bool medium_sharp = false;
    };

}  // namespace bolt
