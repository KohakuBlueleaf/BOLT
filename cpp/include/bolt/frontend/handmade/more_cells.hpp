// The second batch of hand-written unified cells (see cells.hpp): a glass ball, a
// glossy slab, a scattering box. Each stands on the box of box.hpp and gives its
// operator by formulas.
#pragma once

#include "bolt/frontend/handmade/cells.hpp"

namespace bolt {

    // (6) A glass ball in a box: a sphere of radius r at the box's centre, index nu,
    // the box otherwise empty. A line that meets the sphere from outside gives an EVENT
    // with an EMPTY row and n = 2 lines: i = 0 the reflected line (weight F, the
    // unpolarised Fresnel reflectance at the incidence), i = 1 the line that leaves the
    // sphere after its refractions: the chain inside is followed in closed form (every
    // chord has the same incidence, so every reflection inside has the weight F and
    // every exit (1 - F)^2 F^(h-1)) to H exits, H the least with F^H at most
    // numerics().sharp_chain_cut_weight; line(h, 1, u) draws the exit h by u with the
    // probability of its weight and carries the whole weight of the H exits, (1 - F)(1
    // - F^H) (the tail beyond H is the stated cut), starting from the exit point; i = 2
    // (the field law) is a line of weight 0: the ball has no smooth part. Weights are
    // those of the basic radiance L / n^2 (docs/formulation.md): entering and leaving
    // cancel, so no index appears in a line's weight. kernel is 0 (a delta cannot be
    // connected to); transmit is 0 for a segment that crosses the sphere, 1 for one
    // that does not. Rays only (the field part is the framework's): its premise has
    // nothing to bound.
    HandmadeCell glass_ball(Vec3 half, int n, int K, Real radius, Real index);

    // (7) A glossy slab: the face `face` carries a surface with a Lambert part of
    // albedo rho_d and a narrow lobe of albedo rho_s about the mirror direction (rho_d
    // + rho_s < 1, per channel). The lobe is the reciprocal BRDF f(wi, wo) = rho_s (e +
    // 1) / (2 pi) (r . wo)^e / sqrt(cos_i cos_o) for r . wo > 0 and wo above the
    // surface (r the mirror direction of wi; f is symmetric in wi, wo), sampled
    // exactly: wo about r with density (e + 1) / (2 pi) cos^e, weight f cos_o / density
    // = rho_s sqrt(cos_o / cos_i) (0 for a wo below the surface). ONE event with both
    // parts: the row is the Lambert part's (as the diffuse slab's), n = 1 line, the
    // lobe's (i = 0), and line(h, 1, u) the Lambert cosine draw with weight rho_d. The
    // cell gives BOTH: its field part is the bin average of everything that leaves, so
    // its surface columns are the Lambert part in closed form (rho_d / K^2 on each
    // out-entry of the piece) plus the lobe's part built by the framework (the twin
    // whose Lambert line has weight 0), the other columns the free passage built by the
    // framework; every column sums to rho_d + rho_s at most.
    HandmadeCell glossy_slab(Vec3 half, int n, int K, int face, Colour rho_d,
                             Colour rho_s, Real exponent,
                             const FieldBuildCounts& passage);

    // (8) A scattering box: the box filled with an isotropic scatterer of extinction
    // sigma and albedo a. A line (entering through a face or starting inside) flies a
    // distance -ln(1 - u) / sigma, u keyed by the line's key; if that is shorter than
    // the way to the box's exit it meets an EVENT at that point (row empty, n = 0),
    // else it passes out with weight 1 (the exponential law is the sampling: its pass
    // probability is the transmittance). line(h, 0, u) is the isotropic draw (density 1
    // / (4 pi)) with weight a, starting at the event's point; kernel is a / (4 pi) with
    // density 1 / (4 pi); transmit(segment) = exp(-sigma length). Rays only.
    HandmadeCell scattering_box(Vec3 half, int n, int K, Real sigma, Colour albedo);

}  // namespace bolt
