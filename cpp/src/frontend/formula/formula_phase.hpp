// The phase function of a medium on the sphere's squares (private to frontend/formula): the
// Henyey-Greenstein law (material/medium.hpp) averaged over the 2 K x K squares of the sphere
// (the two hemispheres about +z and -z of the cell's frame, the squares of core/squares.hpp),
// by a regular lattice of m x m points in each square weighted by their solid angle, the sub-squares'
// own, in closed form for the concentric map. A box of an
// isotropic medium needs none of it (one state, the whole sphere).
#pragma once

#include <vector>

#include "bolt/core/vec.hpp"

namespace bolt {

    namespace detail {

        class SphereSquares {
        public:
            SphereSquares(int K, int m);

            int count() const { return static_cast<int>(solid_angle_.size()); }

            // The bin of a direction (the order of the box's states).
            int bin_of(Vec3 w) const;

            // F[k' <- k]: the share of the light that arrives in square k (by its AWAY direction
            // a: it travels along -a) that a collision scatters into square k' (by its travel
            // direction), for the phase function of mean cosine g: the mean over k of the integral
            // over k' of p(cos(-a, w')) dw'. Rows k' of column k.
            std::vector<std::vector<Real>> scatter_matrix(Real g) const;

            // The share of light travelling along `d` that a collision scatters into each square
            // k' (the integral over k' of p(d . w') dw').
            std::vector<Real> leaving_shares(Vec3 d, Real g) const;

            // The phase function toward the direction `toward` (a travel direction, the line the
            // read follows backward), averaged over the arrival square k (away directions a; the
            // light travels along -a): p(cos(-a, toward)) mean over k.
            std::vector<Real> arriving_phase(Vec3 toward, Real g) const;

        private:
            int K_, m_;
            std::vector<std::vector<Vec3>> direction_;
            std::vector<std::vector<Real>> weight_;
            std::vector<Real> solid_angle_;
        };

    }  // namespace detail

}  // namespace bolt
