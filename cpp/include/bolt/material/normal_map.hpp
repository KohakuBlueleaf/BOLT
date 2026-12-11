// The shading normal a normal map gives at a hit (docs/implementation.md 13.7), as pure
// functions of the normal before the map, the triangle's tangent data and the texel. What
// follows from the normal is the law of 13.4, unchanged: no cell, no scene, no tracer.
#pragma once

#include <array>

#include "bolt/core/colour.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // The frame a tangent-space texel is read in: t along the texture's +u, b along its
    // up (glTF's +Y, the direction of falling v), n the normal; orthonormal where `valid`.
    struct TangentFrame {
        Vec3 t, b, n;
        bool valid = false;
    };

    // The tangent frame at a hit. `n` the unit shading normal before the map (the
    // interpolated vertex normal, or the geometric normal of a flat triangle) in the
    // orientation the triangle's front looks out of. `tangent` the vertex tangents'
    // interpolation with their sign `sign` (glTF's w; any value below 0 means -1), or the
    // zero vector where the mesh gives none, in which case the frame is derived from the
    // triangle: t = dP/du (the corners' positions `p` against their texture coordinates
    // `uv`), b = -dP/dv with the handedness of the coordinates. t is made orthogonal to n
    // and unit; b = w cross(n, t). Not valid where there is no frame: the texture
    // coordinates are degenerate (a zero determinant) or t has no part across n.
    TangentFrame tangent_frame(Vec3 n, Vec3 tangent, Real sign, const std::array<Vec3, 3>& p,
                               const std::array<Vec2, 3>& uv);

    // The shading normal of the texel (the linear rgb of the normal texture in [0, 1]) and
    // the material's scale: the glTF convention, (2 rgb - 1) with x and y times the scale,
    // carried through the frame and made unit. The frame's n where the frame is not valid,
    // where the texel is the zero vector (nothing to renormalise), and bit for bit where
    // the texel's x and y are 0 and its z is positive (the flat map).
    Vec3 mapped_normal(const TangentFrame& frame, Colour texel, Real scale);

}  // namespace bolt
