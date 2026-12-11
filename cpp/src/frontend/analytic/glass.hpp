// The smooth dielectric of a sphere (private to frontend/analytic): the formulas of the
// unpolarised Fresnel reflectance, the refraction, and the chain of refractions inside
// a
// sphere (every chord meets the surface at the same incidence).
#pragma once

#include "bolt/core/vec.hpp"

namespace bolt {

    namespace analytic_detail {

        // The reflectance from the side of index 1 at the cosine c to the index nu.
        Real fresnel(Real c, Real nu);
        // The refraction of d at a surface whose unit normal n faces against d, eta the
        // ratio of the index on d's side to the other's.
        Vec3 refract(Vec3 d, Vec3 n, Real eta);
        // The least H with F^H at most numerics().sharp_chain_cut_weight.
        int chain_length(Real F);
        // The point (relative to the centre) and the direction of the h-th exit (h = 1,
        // 2, ...) of the chain of a line that entered the sphere of radius R at the
        // point
        // q (relative to the centre) along d, the outward normal there n.
        void chain_exit(Vec3 q, Vec3 d, Vec3 n, Real radius, Real nu, int h,
                        Vec3* point,
                        Vec3* direction);

    }  // namespace analytic_detail

}  // namespace bolt
