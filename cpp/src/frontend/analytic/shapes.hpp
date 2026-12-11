// The exact ray parts of the shapes (private to frontend/analytic). Everything is in
// the
// cell's frame; every part is const and shared by the cell's closures.
#pragma once

#include <memory>

#include "surface_law.hpp"

namespace bolt {

    namespace analytic_detail {

        using SharedGeometry = std::shared_ptr<const CellGeometry>;

        // A plane through the point p0 of unit normal n (the front side), lying in the
        // face `in_face` of the region or inside it.
        RayPart plane_rays(SharedGeometry geometry, Vec3 p0, Vec3 n, int in_face,
                           bool two_sided, const Material& material);

        // An opaque sphere of the centre and radius, with the law of the material.
        RayPart sphere_rays(SharedGeometry geometry, Vec3 centre, Real radius,
                            const Material& material);

        // A glass sphere of index nu (the smooth dielectric: reflected line, and the
        // chain of refractions drawn as one line).
        RayPart glass_rays(SharedGeometry geometry, Vec3 centre, Real radius, Real nu);

    }  // namespace analytic_detail

}  // namespace bolt
