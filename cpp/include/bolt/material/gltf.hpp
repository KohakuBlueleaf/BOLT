// The law of a surface of the glTF 2.0 model (docs/implementation.md 13), as pure
// functions of the material, the side met and two directions: no cell, no scene, no
// tracer. `side` is the frame of the side met (its `m` the normal facing the line);
// `wo` points toward the viewer and `wi` toward the light, both unit.
#pragma once

#include "bolt/core/frame.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    // A drawn direction: its weight f cos / p (0 where the draw falls below the side
    // met) and the density p of drawing it.
    struct LawSample {
        Vec3 direction;
        Colour weight;
        Real pdf = 0.0;
    };

    // f(wo, wi) and the density with which the law draws wi from wo. f is the sum of its
    // two parts, each non-negative as made (no difference of terms): `reflected`, the
    // single-scattering reflections and their multiple scattering (what the ray lines carry),
    // and `diffuse`, the diffuse base under the layer (what the field-law line carries).
    struct LawResponse {
        Colour f;
        Colour reflected, diffuse;
        Real pdf = 0.0;
    };

    // The frame of the side met of a surface whose front frame is `front`: the frame
    // itself, or for the back side the one with the normal reversed (right-handed).
    inline Frame side_frame(const Frame& front, bool back) {
        return back ? Frame{front.t1, -1.0 * front.t2, -1.0 * front.m} : front;
    }

    // The metallic-roughness surface (13.1): f and the mixture's density; both 0 if
    // either direction is below the side.
    LawResponse rough_response(const Material& m, const Frame& side, Vec3 wo, Vec3 wi);

    // The supremum, over every direction wi, of `rough_response(m, side, wo, wi).pdf` for a viewer at cos_o = side.m . wo:
    // the sum of the three techniques' own suprema, each weighted by its share as the law draws it: the reflections'
    // G1(mu_o) / (4 pi alpha^2 mu_o) (D's maximum at h = n), the scatter technique's exact supremum over its tabulated
    // shape, the cosine technique's 1 / pi. Exact arithmetic: the caller rounds up. 0 where cos_o <= 0.
    Real rough_density_bound(const Material& m, Real cos_o);

    // Draws wi by the mixture of 13.1: u_lobe chooses the technique, u the direction.
    LawSample rough_sample(const Material& m, const Frame& side, Vec3 wo, Real u_lobe, Vec2 u);

    // The bound of the draw's weight at cos_o (13.1, "Drawing a direction"): no weight
    // of rough_sample from a viewer at cos_o exceeds it, in any channel. Each term of the
    // law is drawn by a density proportional to it (the reflections by the visible
    // normals, the multiple scattering by its own, the diffuse base by the cosine), mixed
    // by the terms' albedos; the bound is the largest ratio of a term's own weight to its
    // share.
    Real rough_weight_bound(const Material& m, Real cos_o);

    // The directional albedo (the integral of f cos over wi) at cos_o of the law as the
    // tables of 13.1 give it, closed form.
    Colour rough_albedo(const Material& m, Real cos_o);

    // The BUDGETS of the law's two parts at cos_o, a channel each: `reflected`, the flux of the
    // single-scattering reflections and their multiple scattering (the part the ray line i = 0
    // carries) and `diffuse`, the flux of the diffuse base under the layer (the field-law line).
    // They are the albedos of the law's terms (13.1) and their sum is `rough_albedo`: at most 1 in
    // every channel BY CONSTRUCTION (the tables' A1 and A5 are means of one set of draws with the same
    // non-negative weights, so 0 <= A5 <= A1 <= 1, and the same weights interpolate them; the
    // dielectric layer's reflected share E <= 1 leaves the base colour 1 - E; F_ms <= 1), not by
    // measurement.
    struct RoughBudgets {
        Colour reflected, diffuse;
    };
    RoughBudgets rough_budgets(const Material& m, Real cos_o);

    // The BUDGETS of the same two parts under a clear coat of factor k and roughness rc (13.6): the law's
    // integral of f (1 - k max(E_c(mu_o), E_c(mu_i))) cos over the hemisphere, the coat's attenuation inside
    // the integral (not the bound 1 - k E_c(mu_o) outside it). Each term of the law keeps its own weight: the
    // single-scattering reflections by the tables M1 and M5 (the integrals of the draws' weights 1 and
    // (1 - o.h)^5 times max(E_c(mu_o), E_c(mu_i)), made once over cos_o, roughness and rc like A1 and A5,
    // looked up trilinearly), the multiple scattering and the diffuse base by the mean of the max over
    // their own density in mu_i, exact over the interpolation of the albedos. k = 0 is `rough_budgets`.
    RoughBudgets rough_budgets_coated(const Material& m, Real cos_o, Real factor, Real coat_roughness);
    // The share of its own albedo a Lambert base keeps under the coat: 1 - k 2 integral
    // max(E_c(mu_o), E_c(mu)) mu dmu, exact over the interpolation of E_c.
    Real lambert_coated_retained(Real cos_o, Real factor, Real coat_roughness);
    // Makes the tables of the coated budgets (at the first call otherwise: call it outside a parallel region).
    void make_coat_tables();

    // The largest albedo a material's walk may carry in a channel: rho for a Lambert
    // reflector or a mirror, the largest rough_albedo over a grid of cosines for the
    // glTF surface. It sets the walk's cut.
    Real albedo_bound(const Material& m);

    // The GGX lobe's albedo tables of 13.1 (the dielectric layer's and the metal's
    // shared part): A1 the albedo for F = 1 and A5 the part of it weighted (1 - o.h)^5,
    // at cosine cos_o and roughness r, read bilinearly between the nodes. The tables
    // are made once, at the first call (call it outside a parallel region).
    struct LayerAlbedo {
        Real a1 = 0.0, a5 = 0.0;
    };
    LayerAlbedo layer_albedo(Real cos_o, Real roughness);
    // Their cosine-weighted means over cos_o at the roughness, 2 integral of A mu dmu,
    // exact over the interpolation.
    LayerAlbedo layer_mean(Real roughness);

    // The law's tables as the law reads them (13.1), for a realisation that holds its own copy: 48 x 48 values A1 and
    // A5 (row j the roughness node (j / 47)^2, column i the cosine node (i / 47)^2), their means over the cosine by
    // roughness node, the scatter density's cumulative by node (48 x 48) and its total by roughness node.
    struct RoughTableData {
        int nodes;
        const Real *a1, *a5, *mean1, *mean5, *cumulative, *total;
    };
    RoughTableData rough_table_data();

}  // namespace bolt
