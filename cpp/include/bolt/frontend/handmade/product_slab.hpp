// The diffuse slab with a private product (a hand-written unified cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // The diffuse slab whose RADIANCE row points to a named product: the callback
    // "irradiance" (AFTER_SOLVE, takes the in-field) makes, by piece, E = (the in-flux
    // of the piece's squares) / area; the row of a line carrying radiance is one weight
    // rho / pi on that piece's unknown of the product (SetKind::PRODUCT, index 0 in
    // Callbacks::product_names()). The light row, the field part and the rest are the
    // plain slab's, which gives BOTH.
    HandmadeCell diffuse_slab_with_product(Vec3 half, int n, int K, int face,
                                           Colour rho, const FieldBuildCounts& passage);

}  // namespace bolt
