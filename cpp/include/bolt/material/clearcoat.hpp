// The clear coat's law (docs/implementation.md 13.6) as pure functions: a dielectric layer of
// index 1.5 over a base (Lambert or the metallic-roughness law of 13.1), by the extension's
// layering; the coat's lobe alone, the coated response and the law's own draw. No cell, no
// scene, no tracer.
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/material/clearcoat_law.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The coat at a point: its factor k and roughness in [0, 1].
    struct Coat {
        Real factor = 0.0, roughness = 0.0;
    };

    // F_c(x) = 0.04 + 0.96 (1 - x)^5, the coat's Fresnel term at x = wo.h.
    Real coat_fresnel(Real x);
    // The albedo of the coat's lobe alone for a factor 1, E_c(mu) = 0.04 A1 + 0.96 A5 at the
    // cosine mu (13.1's tables of the GGX lobe, at the coat's roughness).
    Real coat_lobe_albedo(Real roughness, Real mu);
    // What the coat leaves of the base between two directions: 1 - k max(E_c(mu_o), E_c(mu_i)),
    // the largest attenuation symmetric in the two directions that cannot create light.
    Real coat_attenuation(const Coat& coat, Real cos_o, Real cos_i);

    // The base's response f_b(wo, wi): Lambert's rho / pi (rho the material's colour) or the
    // metallic-roughness law's (13.1); 0 where either direction is below the side.
    Colour base_response(const Material& base, const Frame& side, Vec3 wo, Vec3 wi);
    // The density with which the base's own draw takes wi (cos / pi, or the law's mixture).
    Real base_density(const Material& base, const Frame& side, Vec3 wo, Vec3 wi);

    // The coat's lobe alone, k F_c D V (a channel's one value) and the density of the
    // visible normal's reflection G1(wo) D / (4 n.wo); both 0 below the side.
    LawResponse coat_lobe(const Coat& coat, const Frame& side, Vec3 wo, Vec3 wi);
    // Draws wi from the coat's visible normals at the square point u: weight k F_c G2 / G1
    // (at most k), the density the lobe's; weight 0 where the reflection falls below the side.
    LawSample coat_lobe_sample(const Coat& coat, const Frame& side, Vec3 wo, Vec2 u);

    // The law: f = f_b (1 - k max(E_c(mu_o), E_c(mu_i))) + the coat's lobe, and the mixture's density (k / 2) p_c
    // + (1 - k / 2) p_b.
    LawResponse coated_response(const Material& base, const Coat& coat, const Frame& side,
                                Vec3 wo, Vec3 wi);
    // The law's own draw: the coat's lobe with probability k / 2 (u_technique below it), the
    // base's own draw otherwise (u_lobe and u its numbers); weight f cos / p. Bounded by
    // w_b / (1 - k / 2) + 2, w_b = f_b cos / p_b at the direction drawn (1 for a Lambert
    // base, the base's own weight otherwise).
    LawSample coated_sample(const Material& base, const Coat& coat, const Frame& side,
                            Vec3 wo, Real u_technique, Real u_lobe, Vec2 u);

}  // namespace bolt
