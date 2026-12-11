// The smooth dielectric's law (docs/implementation.md 13.2) as pure functions: the exact
// unpolarised Fresnel term, the reflected and the refracted direction, the branch
// weights. No cell, no scene, no tracer.
#pragma once

#include "bolt/core/vec.hpp"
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

    // The factor of the body's volume over a segment of length l inside it (Beer-Lambert,
    // exp(-sigma l) a channel).
    Colour volume_factor(const Material& m, Real length);

    // What a line carries across a refraction into the index n_t from n_i: the base
    // colour's square root (a body takes the colour once, in and out), times for a line
    // that carries radiance the factor (n_i / n_t)^2.
    Colour refraction_weight(const Material& m, Real n_i, Real n_t, bool radiance);

}  // namespace bolt
