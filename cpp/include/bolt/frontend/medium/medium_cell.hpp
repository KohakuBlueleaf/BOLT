// The kind of cell made of a homogeneous medium (docs/implementation.md 13): a convex
// region filled with fog, and the one method that makes its unified cell.
#pragma once

#include "bolt/geometry/convex_region.hpp"
#include "bolt/scene/types.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    class MediumCell {
    public:
        // The region and the medium's numbers (`medium.region` is not read). Throws
        // std::invalid_argument for a medium outside its range (material/medium.hpp).
        MediumCell(const Region& region, const Medium& medium);

        // Whether the phase function's lobe is narrower than a direction square of a
        // cell of K x K squares: its half-power solid angle is below 2 pi / K^2 (the
        // formulation's rule for a sharp lobe, 6.4). A medium whose lobe is sharp gives
        // every scattered line as a ray line; any other gives it as the field-law line.
        bool lobe_is_sharp(int K) const;

        // The unified cell: geometry in the region's frame (n position cells along the
        // longest edge, K x K direction squares), the ray part, and the declaration of a
        // cell that gives the rays only (the framework builds its field part).
        UnifiedCell unified(int n, int K) const;

    private:
        Region region_;
        Medium medium_;
    };

}  // namespace bolt
