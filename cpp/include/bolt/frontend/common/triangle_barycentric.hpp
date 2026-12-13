// The barycentric weights of a point in the plane of a triangle (private to the frontends: the triangle kind reads
// them for a textured base colour, a partial coverage and the handle of an event, the formula kind for the albedo of
// a patch).
#pragma once

#include <array>
#include <limits>

#include "bolt/core/vec.hpp"

namespace bolt {

    // The weights (b1, b2) of the corners 1 and 2 of the triangle `p` at the point `x` (the corner 0 has 1 - b1 - b2),
    // the solution of  b1 e1 + b2 e2 = x - p0  (e1, e2 the edges from corner 0), the least-squares one for a point off
    // the plane. By AREAS: with n = e1 x e2 (twice the triangle's area, normal), the point's offset r gives
    //     b1 = ((r x e2) . n) / (n . n),    b2 = ((e1 x r) . n) / (n . n),
    // which is the solution of the normal equations (b = G^-1 (r . e1, r . e2), G the Gram matrix of the edges) written
    // without the Gram determinant d11 d22 - d12^2 = n . n: that one is the difference of two products that agree to
    // sin^2(theta), theta the angle of the edges, so its rounding is eps d11 d22 and in single precision it is garbage
    // once a sliver's sin^2(theta) is of the order of eps (1.2e-7) and exactly 0 below it (the weights then infinite
    // or NaN); the cross product's components are differences of products as well but the rounding is relative to
    // |e1||e2| (3 eps per component), so the weights keep eps / sin(theta) of relative accuracy.
    // Where n is below that rounding (n . n <= 36 eps^2 d11 d22: the three components' bound, 3 eps |e1||e2| each) the
    // triangle is numerically a SEGMENT and the weights are the limit of the solution as the edges become parallel:
    // with e the longer edge and e' = lambda e the other, b_e + lambda b_e' = t, t = (r . e) / (e . e), is all the
    // point fixes, and the minimum-norm solution (the pseudo-inverse's, the limit of the normal equations' as the
    // matrix loses its rank) is b_e = t / (1 + lambda^2), b_e' = lambda t / (1 + lambda^2). A triangle whose edges
    // are both zero is a point: the corner 0 (b = 0).
    inline Vec2 triangle_barycentric(const std::array<Vec3, 3>& p, Vec3 x) {
        const Vec3 e1 = p[1] - p[0], e2 = p[2] - p[0], r = x - p[0];
        const Vec3 n = cross(e1, e2);
        const Real nn = dot(n, n), d11 = dot(e1, e1), d22 = dot(e2, e2);
        const Real eps = std::numeric_limits<Real>::epsilon();
        if (nn > 36.0 * eps * eps * d11 * d22) {
            return {dot(cross(r, e2), n) / nn, dot(cross(e1, r), n) / nn};
        }
        if (d11 >= d22) {
            if (!(d11 > 0.0)) {
                return {0.0, 0.0};
            }
            const Real t = dot(r, e1) / d11, lambda = dot(e2, e1) / d11, s = 1.0 / (1.0 + lambda * lambda);
            return {t * s, lambda * t * s};
        }
        const Real t = dot(r, e2) / d22, lambda = dot(e1, e2) / d22, s = 1.0 / (1.0 + lambda * lambda);
        return {lambda * t * s, t * s};
    }

}  // namespace bolt
