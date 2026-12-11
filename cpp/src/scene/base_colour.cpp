#include "bolt/scene/base_colour.hpp"

namespace bolt {

    Colour base_colour(const Scene& scene, int triangle, Vec3 w) {
        const Triangle& t = scene.triangles[static_cast<std::size_t>(triangle)];
        const Material& m = scene.materials[static_cast<std::size_t>(t.material)];
        if (m.base_texture < 0) {
            return m.rho;
        }
        const Vec2 uv = w.x * t.uv[0] + w.y * t.uv[1] + w.z * t.uv[2];
        return m.rho * texture_colour(scene.textures[static_cast<std::size_t>(m.base_texture)], uv);
    }

}  // namespace bolt
