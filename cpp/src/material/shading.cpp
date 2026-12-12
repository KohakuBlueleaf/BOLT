#include "bolt/material/shading.hpp"

#include <algorithm>
#include <cmath>

#include "bolt/core/numerics.hpp"

namespace bolt {

    Frame frame_about_normal(Vec3 n) {
        const Vec3 helper = std::abs(n.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(cross(helper, n));
        return {t1, cross(n, t1), n};
    }

    Vec3 raised_normal(Vec3 n_g, Vec3 n, Vec3 wo) {
        const Real iz = dot(wo, n_g);
        const Real t = std::min<Real>(numerics().shading_raise_fraction * iz,
                                      numerics().shading_raise_height);
        const Vec3 r = (2.0 * dot(n, wo)) * n - wo;
        if (dot(r, n_g) >= t) {
            return n;
        }
        // The unit part of n across n_g, and the angle that puts the reflection at t.
        const Vec3 across = n - dot(n, n_g) * n_g;
        const Real len = length(across);
        if (!(len > 0.0)) {
            return n;
        }
        const Vec3 x = (1.0 / len) * across;
        const Real ix = dot(wo, x);
        const Real a = ix * ix + iz * iz, b = 2.0 * (a + iz * t),
                   c = (iz + t) * (iz + t);
        const Real root = std::sqrt(std::max<Real>(0.0, b * b - 4.0 * a * c));
        const Real nz2 = ix >= 0.0 ? (b - root) / (4.0 * a) : (b + root) / (4.0 * a);
        const Real nz = std::sqrt(std::max<Real>(0.0, nz2));
        const Real nx = std::sqrt(std::max<Real>(0.0, 1.0 - nz2));
        return normalize(nx * x + nz * n_g);
    }

    ShadingNormals shading_normals(Vec3 n_g, Vec3 n_s, Vec3 wo) {
        // Turned to the geometric normal's side.
        Vec3 n = dot(n_s, n_g) < 0.0 ? -1.0 * n_s : n_s;
        // A viewer below the shading normal's horizon: the normal bent toward it, in the
        // plane of the two, until the viewer lies shading_bend_cosine above.
        const Real bend = numerics().shading_bend_cosine;
        const Real cos_o = dot(wo, n);
        if (cos_o < 0.0) {
            const Vec3 q = normalize(n - cos_o * wo);
            n = normalize(bend * wo + std::sqrt(1.0 - bend * bend) * q);
        }
        ShadingNormals out;
        out.diffuse = n;
        out.glossy = raised_normal(n_g, n, wo);
        return out;
    }

}  // namespace bolt
