// The glossy slab: a Lambert part and a narrow lobe in a box's face (a hand-written
// unified cell).
#pragma once

#include "bolt/frontend/handmade/handmade_cell.hpp"

namespace bolt {

    // A glossy slab: the face `face` carries a surface with a Lambert part of
    // albedo rho_d and a narrow lobe of albedo rho_s about the mirror direction (rho_d
    // + rho_s < 1, per channel). The lobe is the reciprocal BRDF f(wi, wo) = rho_s (e +
    // 1) / (2 pi) (r . wo)^e / max(cos_i, cos_o) for r . wo > 0 and wo above the
    // surface (r the mirror direction of wi; f is symmetric in wi, wo), sampled
    // exactly: wo about r with density (e + 1) / (2 pi) cos^e, weight f cos_o / density
    // = rho_s min(1, cos_o / cos_i) (0 for a wo below the surface): at most rho_s
    // however grazing wi is, so the lobe's albedo never exceeds rho_s. ONE event with both
    // parts: the row is the Lambert part's (as the diffuse slab's), n = 1 line, the
    // lobe's (i = 0), and line(h, 1, u) the Lambert cosine draw with weight rho_d. The
    // cell gives BOTH: its field part is the bin average of everything that leaves, so
    // its surface columns are the Lambert part in closed form (rho_d / K^2 on each
    // out-entry of the piece) plus the lobe's part built by the framework (the twin
    // whose Lambert line has weight 0), the other columns the free passage built by the
    // framework; every column sums to rho_d + rho_s at most. Its kernel holds the
    // Lambert part only (the part with no ray line): the lobe's light is counted by its
    // ray line, which counts the emission it meets.
    HandmadeCell glossy_slab(Vec3 half, int n, int K, int face, Colour rho_d,
                             Colour rho_s, Real exponent,
                             const FieldBuildCounts& passage);

}  // namespace bolt
