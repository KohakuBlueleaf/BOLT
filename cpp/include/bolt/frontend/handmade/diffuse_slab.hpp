// The diffuse slab: a box whose one face carries a Lambert surface (a hand-written
// unified cell; each lies in a face, a surface that lies in a face looks out of the
// cell: a line that enters the face meets its front at distance 0, one inside that
// reaches it meets its back and ends, specification 2).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // Which parts a hand-written cell gives.
    enum class SlabParts { BOTH, RAYS_ONLY, FIELD_ONLY };

    // A diffuse slab: the box of `half`, count n, K squares, whose face
    // `face` carries a Lambert surface of albedo rho lying in it. Ray part: a line that
    // enters the face meets an EVENT at distance 0 whose row is the cosine law over the
    // piece's squares (a line carrying LIGHT writes rho / K^2 on each out-entry of the
    // piece; a line carrying RADIANCE writes rho / (pi area) on each in-entry of the
    // piece), no line of its own, and line(h, 0, u) the cosine draw with weight rho; a
    // line that enters another face crosses the empty box and leaves, or ends at the
    // surface's back. The field part (BOTH, FIELD_ONLY) is expressed on the entries:
    // the surface's own columns by their closed form (every out-entry of the piece gets
    // rho / K^2), the other columns by free passage through the box, built by the
    // framework's builder with `passage` counts (the surface's back absorbs). RAYS_ONLY
    // leaves the field part to the framework.
    HandmadeCell diffuse_slab(Vec3 half, int n, int K, int face, Colour rho,
                              SlabParts parts, const FieldBuildCounts& passage);

}  // namespace bolt
