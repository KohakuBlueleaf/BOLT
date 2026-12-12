// The ray share of a line that leaves a cell through an out-entry (docs/implementation.md 5.2,
// 6.6; docs/formulation.md 9.1): the light that leaves a cell is carried by lines and by the
// field, and the cell's own split says how. The mathematical version has the two ends only:
// ALL_FIELD, where a line the cell's answer writes in a row stays field, and ALL_RAYS, where
// everything goes on by lines. ray_share is the ONE function that gives r, the share that goes
// on as the line; every walk (the builder, the lamp end, the entry relation, the tally's label)
// asks it.
#pragma once

#include "bolt/core/real.hpp"

namespace bolt {

    // ALL_FIELD: r = 0 at an exit after a field-law event (what the kind's own law writes in a
    // row is field); ALL_RAYS: r = 1 at every exit (the baseline, everything by lines).
    enum class ShareSetting { ALL_FIELD, ALL_RAYS };

    // The ray share of a line leaving through an out-entry. `field_law`: the line took a
    // field-law line in the cell it leaves. An exit with no field-law event has r = 1 in
    // every setting.
    Real ray_share(ShareSetting setting, bool field_law);

}  // namespace bolt
