// What the path tracer reads of a material at a point of a triangle beside its base colour
// (docs/implementation.md 13.4 to 13.7): the coverage, the clear coat and the shading normal,
// each from the scene's own data (the material, the corners' data, the textures' bytes) by the
// shared laws of material/. No cell.
#pragma once

#include "bolt/material/clearcoat.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The coverage a in [0, 1] (13.5) at the point of triangle `triangle` with barycentric
    // weights w: the law's coverage of the base colour factor's alpha times the alpha channel
    // of the base colour texture (its bytes c / 255, filtered as the colour is; 1 where the
    // picture has none). 1 for an OPAQUE material.
    Real point_coverage(const Scene& scene, int triangle, Vec3 w);

    // The coat at the point (13.6): the factor times the red channel of its texture, the
    // roughness times the green channel of its texture (bytes c / 255, no decoding).
    Coat point_coat(const Scene& scene, int triangle, Vec3 w);

    // The shading normal at the point (13.4, 13.7), in the orientation the triangle's front
    // looks out of: the corner normals' interpolation where the triangle is smooth, else `front`
    // (the geometric normal of the front), carried through the material's normal map where it
    // has one (the frame of the corners' tangents, or derived from the texture coordinates).
    Vec3 point_shading_normal(const Scene& scene, int triangle, Vec3 w, Vec3 front);

}  // namespace bolt
