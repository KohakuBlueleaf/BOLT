// The normals a surface point with a shading normal (vertex normals or a normal map) gives its lobes (docs/implementation.md
// 13.4), as pure functions of the geometric normal, the interpolated normal and the
// viewer's direction.
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"

namespace bolt {

    // The shading normal of a lobe family at a hit, both on the geometric normal's side:
    // `diffuse` the interpolated normal bent toward the viewer where the viewer lies
    // below its horizon, `glossy` that raised where the mirror reflection of the viewer
    // would leave below the geometric surface.
    struct ShadingNormals {
        Vec3 diffuse, glossy;
    };

    // A frame whose normal is n (unit): the frame a lobe is taken in about its normal.
    Frame frame_about_normal(Vec3 n);

    // n_g: the geometric normal facing the line (unit); n_s the interpolated normal
    // (unit, any side); wo the direction toward the viewer (unit, above n_g).
    ShadingNormals shading_normals(Vec3 n_g, Vec3 n_s, Vec3 wo);

    // The normal n (unit, above n_g and with wo above it) raised until the reflection of wo
    // about it lies at least t = min(0.9 wo.n_g, 0.01) above the geometric surface
    // (docs/implementation.md 13.4); n itself where it already does.
    Vec3 raised_normal(Vec3 n_g, Vec3 n, Vec3 wo);

    // True if the direction w leaves on the side of the geometric surface the lobe
    // normal puts it on (w.n_lobe and w.n_g of one sign): the rule that keeps a
    // direction from leaking through a surface the geometry does not open.
    inline bool same_side(Vec3 n_g, Vec3 n_lobe, Vec3 w) {
        return (dot(w, n_g) > 0.0) == (dot(w, n_lobe) > 0.0);
    }

}  // namespace bolt
