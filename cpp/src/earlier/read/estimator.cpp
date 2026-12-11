#include "bolt/earlier/read/estimator.hpp"

namespace bolt {

    Vec3 camera_direction(const Camera& c, int i, int j) {
        const Real x = (2.0 * (i + 0.5) / c.width - 1.0) * c.tan_half_x;
        const Real y = (2.0 * (j + 0.5) / c.height - 1.0) * c.tan_half_y;
        return normalize(c.forward + x * c.right - y * c.up);
    }

    int choose_by_area(const std::vector<Real>& cdf, Real u) {
        const Real x = u * cdf.back();
        const auto it = std::upper_bound(cdf.begin(), cdf.end(), x);
        return std::min(static_cast<int>(it - cdf.begin()),
                        static_cast<int>(cdf.size()) - 1);
    }

}  // namespace bolt
