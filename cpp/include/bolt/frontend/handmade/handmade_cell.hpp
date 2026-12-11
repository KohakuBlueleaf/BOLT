// A hand-written unified cell and the entries a plain assembly would give it.
#pragma once

#include <vector>

#include "bolt/unified/build_field.hpp"

namespace bolt {

    // A cell and the entries a plain assembly would give it (box_entries), and, for a
    // cell whose field part was expressed, the number of lines of each in-entry's
    // column (0: that column is a closed form), as legal() takes it.
    struct HandmadeCell {
        UnifiedCell cell;
        CellEntries entries;
        std::vector<int> field_rays;
    };

}  // namespace bolt
