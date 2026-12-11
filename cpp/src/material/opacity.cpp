#include "bolt/material/opacity.hpp"

#include <algorithm>

namespace bolt {

    Real surface_alpha(const OpacityLaw& law, Real texture_alpha) {
        return law.factor * texture_alpha;
    }

    Real coverage(const OpacityLaw& law, Real alpha) {
        switch (law.mode) {
            case AlphaMode::MASK:
                return alpha >= law.cutoff ? 1.0 : 0.0;
            case AlphaMode::BLEND:
                return std::clamp<Real>(alpha, 0.0, 1.0);
            case AlphaMode::OPAQUE:
                break;
        }
        return 1.0;
    }

}  // namespace bolt
