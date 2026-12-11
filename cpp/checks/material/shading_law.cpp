// Check: the normals a hit with vertex normals gives its lobes (docs/implementation.md 13.4),
// as pure functions, on a million random hits (a geometric normal, an interpolated normal on
// either side of it up to 120 degrees away, a viewer from grazing to head-on):
// - the diffuse normal is a unit vector on the geometric normal's side; it is the
//   interpolated normal turned to that side where the viewer is above its horizon, and where
//   the viewer is below it the viewer is 0.01 above the horizon (the bend), in the plane of the
//   viewer and the normal;
// - the glossy normal is a unit vector, the diffuse normal itself where the reflection of the
//   viewer about it is at least t = min(0.9 wo.n_g, 0.01) above the geometric surface, and
//   where it is not the reflection about the glossy normal is at t (R'.n_g = t), the glossy
//   normal lies in the plane of the diffuse normal and the geometric normal and is no farther
//   from the geometric normal than the diffuse one, and the viewer is above it;
// each to rounding. Arguments: none.
#include <cmath>
#include <cstdio>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/shading.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const Real tol = numerics().check_shading_law;
    const Vec3 ng{0.0, 0.0, 1.0};
    constexpr long N = 1000000;
    Real w_unit = 0.0, w_side = 0.0, w_same = 0.0, w_bend = 0.0, w_plane = 0.0, w_keep = 0.0,
         w_raise = 0.0, w_far = 0.0, w_above = 0.0;
    long bent = 0, raised = 0;
    for (long i = 0; i < N; ++i) {
        auto u = [&](int k) {
            return keyed_uniform(11, static_cast<std::uint64_t>(i), 0,
                                 static_cast<std::uint64_t>(k + 1));
        };
        // The viewer: cosine from 0.01 to 1, any azimuth.
        const Real co = 0.01 + 0.99 * u(0), az = 2.0 * PI * u(1);
        const Vec3 wo{std::sqrt(1.0 - co * co) * std::cos(az),
                      std::sqrt(1.0 - co * co) * std::sin(az), co};
        // The interpolated normal: up to 120 degrees from n_g, any azimuth.
        const Real tilt = (2.0 * PI / 3.0) * u(2), ph = 2.0 * PI * u(3);
        const Vec3 ns{std::sin(tilt) * std::cos(ph), std::sin(tilt) * std::sin(ph),
                      std::cos(tilt)};
        const ShadingNormals n = shading_normals(ng, ns, wo);
        const Vec3 turned = dot(ns, ng) < 0.0 ? -1.0 * ns : ns;
        w_unit = std::max({w_unit, std::abs(length(n.diffuse) - 1.0),
                           std::abs(length(n.glossy) - 1.0)});
        w_side = std::max(w_side, std::max<Real>(0.0, -dot(n.diffuse, ng)));
        if (dot(wo, turned) >= 0.0) {
            w_same = std::max(w_same, length(n.diffuse - turned));
        } else {
            ++bent;
            w_bend = std::max(w_bend, std::abs(dot(wo, n.diffuse) - 0.01));
            w_plane = std::max(w_plane, std::abs(dot(cross(wo, turned), n.diffuse)));
        }
        const Real t = std::min<Real>(0.9 * co, 0.01);
        const Vec3 r = (2.0 * dot(n.diffuse, wo)) * n.diffuse - wo;
        if (dot(r, ng) >= t) {
            w_keep = std::max(w_keep, length(n.glossy - n.diffuse));
        } else {
            ++raised;
            const Vec3 r2 = (2.0 * dot(n.glossy, wo)) * n.glossy - wo;
            w_raise = std::max(w_raise, std::abs(dot(r2, ng) - t));
            w_plane = std::max(w_plane, std::abs(dot(cross(n.diffuse, ng), n.glossy)));
            w_far = std::max(w_far, std::max<Real>(0.0, dot(n.diffuse, ng) - dot(n.glossy, ng)));
        }
        w_above = std::max(w_above, std::max<Real>(0.0, -dot(wo, n.glossy)));
    }
    const bool ok = w_unit <= tol && w_side <= tol && w_same <= tol && w_bend <= tol &&
                    w_plane <= tol && w_keep <= tol && w_raise <= tol && w_far <= tol &&
                    w_above <= tol;
    std::printf(
        "%ld hits (%ld with the viewer below the shading horizon, bent; %ld with the glossy "
        "normal raised): unit %.1e, on the geometric side %.1e, unchanged where above %.1e, "
        "bend to 0.01 %.1e, in the plane %.1e, glossy unchanged where it holds %.1e, "
        "R'.n_g = t %.1e, no farther from n_g %.1e, viewer above the glossy normal %.1e "
        "(each at most %.1e)  %s\n",
        N, bent, raised, w_unit, w_side, w_same, w_bend, w_plane, w_keep, w_raise, w_far,
        w_above, tol, ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}
