// The smooth dielectric's law (docs/implementation.md 13.2) as pure functions: the exact
// unpolarised Fresnel term, the reflected and the refracted direction, the branch
// weights. No cell, no scene, no tracer.
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/core/vec.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // The interface met by a line arriving along d (unit) at a side of normal n facing
    // it (d.n < 0), from index n_i into n_t: the Fresnel term F (1 beyond the critical
    // angle), the reflected direction and, unless the reflection is total, the refracted
    // one.
    struct DielectricInterface {
        Real fresnel = 1.0;
        bool total = false;
        Vec3 reflected, refracted;
    };
    DielectricInterface dielectric_interface(Vec3 d, Vec3 n, Real n_i, Real n_t);

    // The exact unpolarised Fresnel term at cos_i from index n_i into n_t.
    Real fresnel_dielectric(Real cos_i, Real n_i, Real n_t);

    // True if the material is a smooth dielectric: transmission 1, roughness 0, metallic
    // 0 (13.2).
    bool is_smooth_dielectric(const Material& m);

    // True if the material is a frosted dielectric: transmission 1, metallic 0, roughness
    // above 0 (13.3).
    bool is_rough_dielectric(const Material& m);

    // The frosted dielectric's law (13.3): GGX reflection and transmission, one microfacet
    // normal at a time, by the exact Fresnel term of its two indices. `side` is the frame
    // of the side met (its m faces the line), `inside` whether the line is inside the body
    // (index ior, else 1), wo toward the viewer on that side, wi toward the light on either
    // side (above `side.m` a reflection, below it a transmission). `radiance`: the
    // transmission in the form that carries radiance (the factor (n_o / n_t)^2 of the
    // refraction in its weight), else flux. f and the density; both 0 where wi is of the
    // wrong side for the microfacet normal it asks.
    LawResponse rough_dielectric_response(const Material& m, const Frame& side, bool inside,
                                          Vec3 wo, Vec3 wi, bool radiance);

    // Draws wi from wo: a visible normal, then the reflection with the Fresnel term as its
    // probability (u_branch) or the refraction; weight f |cos| / p, 0 where the draw lies on
    // the wrong side.
    LawSample rough_dielectric_sample(const Material& m, const Frame& side, bool inside,
                                      Vec3 wo, Real u_branch, Vec2 u, bool radiance);

    // The BUDGET of the frosted dielectric's draw (13.3) at cos_o on the side `inside` (the law's integral of
    // f |cos| over both sides, the flux form, base colour 1): the flux `reflected` (the reflection above the
    // side) and `transmitted` (the refraction below it, before the base colour's square root and the
    // radiance form's factor (n_o / n_t)^2), the means over the visible normals of F G2 / G1 and (1 - F) G2 / G1
    // with the draws that fall on the wrong side as 0. A table over cos_o made once for each roughness,
    // index and side (the first call of a material), looked up linearly between its nodes.
    struct FrostedBudget {
        Real reflected = 0.0, transmitted = 0.0;
    };
    FrostedBudget rough_dielectric_budget(const Material& m, bool inside, Real cos_o);

    // The factor of the body's volume over a segment of length l inside it (Beer-Lambert,
    // exp(-sigma l) a channel).
    Colour volume_factor(const Material& m, Real length);

    // What a line carries across a refraction into the index n_t from n_i: the base
    // colour's square root (a body takes the colour once, in and out), times for a line
    // that carries radiance the factor (n_i / n_t)^2.
    Colour refraction_weight(const Material& m, Real n_i, Real n_t, bool radiance);

}  // namespace bolt
