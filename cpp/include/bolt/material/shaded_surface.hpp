// The law of a shaded surface (docs/implementation.md 13.4): a base law evaluated in the frame
// of the shading normal, made symmetric in the two directions by the cosines between the
// shading and the geometric normal, and unable to create light. Pure functions of the base
// material, the two normals and the directions: no cell, no scene, no tracer.
//
// n_g is the geometric normal facing the line (unit); the shading normal n_s is turned to its
// side (n_s . n_g >= 0), unit, the same for every direction at the point; `shading` is a frame
// whose m is n_s. For a direction w the ratio of the two cosines is q(w) = (n_s . w) / (n_g . w).
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/material/gltf.hpp"

namespace bolt {

    // The unit normal n turned to the side of n_g.
    Vec3 turned_to(Vec3 n_g, Vec3 n);

    // A frame whose normal is n (unit).
    Frame frame_about_normal(Vec3 n);

    // q(w) where both cosines are positive, else 0 (a direction a shading normal opens and the
    // geometric surface does not, or the reverse, has none).
    Real shading_ratio(Vec3 n_g, Vec3 n_s, Vec3 w);

    // min(q(wo), q(wi)) where both are positive, else 0: what the law multiplies the base law's
    // f by, symmetric in the two directions.
    Real shading_cosines(Vec3 n_g, Vec3 n_s, Vec3 wo, Vec3 wi);

    // min(1, q(wo) / q(wi)) where both are positive, else 0: what multiplies a weight f cos_s /
    // p or a kernel f cos_s of the base law (F cos_g = f cos_s min(1, q(wo) / q(wi))).
    Real shading_scale(Vec3 n_g, Vec3 n_s, Vec3 wo, Vec3 wi);

    // The law of a Lambert surface (`base.gltf` false, albedo base.rho) or of the metallic-
    // roughness surface (`base.gltf`), shaded: f = f_base(shading frame) min(q(wo), q(wi)); the
    // density is the base draw's (over the sphere of directions). Both are 0 where either
    // direction is below the shading or the geometric surface.
    LawResponse shaded_response(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                                Vec3 wi);

    // The draw: the base law's own draw in the shading frame, its weight times shading_scale
    // (0 where the draw falls below either surface). Its weight is at most the base draw's
    // (a Lambert surface's rho, the metallic-roughness law's rough_weight_bound at cos_s(wo)).
    LawSample shaded_sample(const Material& base, const Frame& shading, Vec3 n_g, Vec3 wo,
                            Real u_lobe, Vec2 u);

}  // namespace bolt
