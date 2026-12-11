// The law of a homogeneous medium (docs/implementation.md 13): pure functions of the
// medium's numbers, with no dependence on a cell, a scene's geometry or a tracer. The
// free flight by the exponential law, the transmittance, and the Henyey-Greenstein
// phase function with its sampler. The path tracer and any later cell kind ask these.
#pragma once

#include "bolt/scene/types.hpp"

namespace bolt {

    // A line given this depth never scatters: each medium multiplies its weight by its
    // transmittance (a shadow line; the formulation's transmit).
    inline constexpr Real TRANSMITTANCE = -1.0;

    // The optical depth a line travels before it scatters, from u in [0, 1): the
    // exponential law, -ln(1 - u). Its density in the depth tau is exp(-tau).
    Real flight_depth(Real u);

    // The same in length, for extinction sigma > 0: depth / sigma. Its density in the
    // distance t is sigma exp(-sigma t).
    Real flight_distance(Real u, Real sigma);
    Real flight_density(Real t, Real sigma);

    // The share of a line that passes l of a medium of extinction sigma unscattered.
    Real transmittance(Real sigma, Real l);

    // The Henyey-Greenstein phase function of mean cosine g at the cosine between the
    // direction the line arrived along and the one it leaves along (per steradian).
    // It is also the density, in solid angle, with which phase_direction draws.
    Real phase(Real cos, Real g);

    // The solid angle of the phase function's lobe at half its peak: 2 pi (1 - c), c the
    // cosine at which p falls to half of its value at the peak (cos = 1 for g > 0, -1 for
    // g < 0, by the symmetry p(cos, -g) = p(-cos, g)); 4 pi when p never falls to half
    // (|g| below the value at which p(peak) / p(opposite) = 2).
    Real phase_half_power_solid_angle(Real g);

    // The cosine drawn from the phase function at u in [0, 1) by the inversion of its
    // cumulative law, written without the division by g (g = 0 is the uniform sphere,
    // with no branch).
    Real phase_cos(Real u, Real g);

    // The direction drawn from the phase function about `along` at the square point u
    // (u.x the cosine, u.y the turn about `along`).
    Vec3 phase_direction(Vec3 along, Real g, Vec2 u);

    // Throws std::invalid_argument naming the medium if a scene's medium is outside its
    // range: no region, a region already filled, extinction below 0 or not finite,
    // albedo outside [0, 1) in a channel, g outside (-1, 1), emission below 0.
    void validate_media(const Scene& scene);

}  // namespace bolt
