#include "bolt/unified/ray_share.hpp"

namespace bolt {

    Real ray_share(ShareSetting setting, bool field_law) {
        return setting == ShareSetting::ALL_RAYS || !field_law ? 1.0 : 0.0;
    }

}  // namespace bolt
