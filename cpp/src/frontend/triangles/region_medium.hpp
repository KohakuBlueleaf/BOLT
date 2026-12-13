// The medium of a triangle region (private to frontend/triangles): a homogeneous medium that
// fills the region (docs/implementation.md 13), its scattering as an event of the cell. The
// laws are material/medium.hpp's; this holds the cell's use of them, as the medium kind does
// (frontend/medium) for a region of no triangles.
//
// A line in the cell flies the free distance the law draws for its own key; it is cut by the
// medium where the flight ends before the first surface or the exit: the scattering is an
// event. A line that reaches the surface or the exit first goes on unchanged (the law's
// transmittance is the chance of that). The scattered line: a lobe sharper than a direction
// square (phase_half_power_solid_angle below 2 pi / K^2) is given as a ray line (line 0 the
// whole phase function, the field-law line carries nothing) and no connection draws it;
// any other is the field-law line (the phase function, weight albedo) with a kernel. The
// handle of a scattering holds the point and the direction of arrival; its top bit tells it
// from the handle of a surface event.
#pragma once

#include "region_content.hpp"
#include "bolt/scene/types.hpp"

namespace bolt {

    namespace detail {

        struct MediumLaw {
            Real sigma = 0.0, g = 0.0;
            Colour albedo{}, emitted{};
            bool sharp = false;
        };

        // The medium's law for K x K direction squares.
        MediumLaw medium_law(const Medium& medium, int K);

        Handle pack_scatter(Vec3 point, Vec3 along);
        bool is_scatter(const Handle& handle);

        // The distance the line flies before it scatters: the free flight of its own key
        // (infinity for a medium that does not extinguish).
        Real flight_of(const MediumLaw& law, const Line& line, Vec3 origin);

        LineDraw scatter_line(const MediumLaw& law, const Handle& handle, int i, Vec2 u);
        KernelValue scatter_kernel(const MediumLaw& law, const RegionContent& content, const Handle& handle,
                                   const Toward& to);
        Vec3 scatter_point(const Handle& handle);

    }  // namespace detail

}  // namespace bolt
