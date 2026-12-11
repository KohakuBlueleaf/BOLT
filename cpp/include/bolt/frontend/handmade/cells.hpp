// The first hand-written unified cells: operators written by hand on a box, content
// given by formulas, so that the back end can be tested before any front end exists.
// They are not kinds of the front end. Each lies in one face of its box: a surface that
// lies in a face looks out of the cell (a line that enters the face meets its front at
// distance 0; a line inside that reaches it meets its back and ends, specification 2).
#pragma once

#include <vector>

#include "bolt/unified/build_field.hpp"

namespace bolt {

    // A cell and the entries a plain assembly would give it (box_entries), and, for a
    // cell whose field part was expressed, the number of lines of each in-entry's
    // column (0: that column is a closed form), as legal() takes it.
    struct HandmadeCell {
        UnifiedCell cell;
        CellEntries entries;
        std::vector<int> field_rays;
    };

    // Which parts a hand-written cell gives.
    enum class SlabParts { BOTH, RAYS_ONLY, FIELD_ONLY };

    // (1, 2, 3) A diffuse slab: the box of `half`, count n, K squares, whose face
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

    // (4) A mirror slab: the face `face` is a mirror of weight k: a line that enters it
    // leaves by the same face in the reflected direction with weight k (a PASS at
    // distance 0); the rest as above. Rays only.
    HandmadeCell mirror_slab(Vec3 half, int n, int K, int face, Colour k);

    // (5) A lamp: the rectangle [lo, hi] (face coordinates) of the face `face` emits
    // the uniform radiance Le toward the room; the body is black (every other line
    // ends). A source only: emit, toward and the answer's EMIT.
    HandmadeCell lamp(Vec3 half, int n, int K, int face, Vec2 lo, Vec2 hi, Colour Le);

    // (10) The diffuse slab whose RADIANCE row points to a named product: the callback
    // "irradiance" (AFTER_SOLVE, takes the in-field) makes, by piece, E = (the in-flux
    // of the piece's squares) / area; the row of a line carrying radiance is one weight
    // rho / pi on that piece's unknown of the product (SetKind::PRODUCT, index 0 in
    // Callbacks::product_names()). The light row, the field part and the rest are the
    // plain slab's, which gives BOTH.
    HandmadeCell diffuse_slab_with_product(Vec3 half, int n, int K, int face,
                                           Colour rho, const FieldBuildCounts& passage);

    // (11) A slab that gives the field only, its field part declared ZERO and its
    // premise
    // ("the rays left out add nothing") false: the surface reflects. The premise's test
    // builds the operator of the dropped ray part and returns its largest column sum.
    HandmadeCell zero_field_slab(Vec3 half, int n, int K, int face, Colour rho);

}  // namespace bolt
