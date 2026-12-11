#include "bolt/backend/carry/camera.hpp"

#include "bolt/core/squares.hpp"

namespace bolt {

    Vec3 CarryCamera::direction(int i, int j) const {
        const Vec3 f = normalize(forward);
        const Vec3 right = normalize(cross(f, up));
        const Vec3 above = cross(right, f);
        const Real tan_x = std::tan(0.5 * fov_x_degrees * PI / 180.0);
        const Real tan_y = tan_x * static_cast<Real>(height) / static_cast<Real>(width);
        const Real x = (2.0 * (i + 0.5) / width - 1.0) * tan_x;
        const Real y = (2.0 * (j + 0.5) / height - 1.0) * tan_y;
        return normalize(f + x * right - y * above);
    }

}  // namespace bolt
