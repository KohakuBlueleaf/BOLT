// The scenes of many cells: the room and K x K boxes on its floor, by name grid_K.
#include "bolt/scene/scenes.hpp"
#include "bolt/material/dielectric.hpp"
#include "bolt/material/gltf.hpp"
#include "bolt/scene/vertex_normals.hpp"
#include "bolt/core/numerics.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/regions.hpp"
#include "room_parts.hpp"

namespace bolt {

    using namespace room_detail;

    Scene scene_grid(int k, int width, int height) {
        if (k < 1 || k > 16 || (k & (k - 1)) != 0) {
            throw std::invalid_argument(
                "grid: K must be a power of two up to 16, not " + std::to_string(k));
        }
        Scene s = room_content("grid_" + std::to_string(k));
        // Three albedos; a box's height and albedo by numbers keyed by its index.
        const int albedo[3] = {add_material(s, {0.62, 0.58, 0.52}),
                               add_material(s, {0.45, 0.52, 0.66}),
                               add_material(s, {0.66, 0.48, 0.42})};
        // The lattice spans [0.4, 3.6] x [0.6, 3.8] of the floor: K sides and K - 1
        // gaps of half a side.
        const Real span = 3.2, x0 = 0.4, z0 = 0.6;
        const Real side = span / (1.5 * k - 0.5);
        for (int j = 0; j < k; ++j) {
            for (int i = 0; i < k; ++i) {
                const std::uint64_t index = static_cast<std::uint64_t>(j * k + i);
                const Real h = side * (0.5 + 1.5 * keyed_uniform(index, k, 0, 1));
                const int m =
                    albedo[static_cast<int>(3.0 * keyed_uniform(index, k, 0, 2))];
                const Vec3 centre{Real(x0 + side * (1.5 * i + 0.5)), Real(0.5 * h),
                                  Real(z0 + side * (1.5 * j + 0.5))};
                add_box(s, "box_" + std::to_string(i) + "_" + std::to_string(j), centre,
                        {X, Y, Z}, {Real(0.5 * side), Real(0.5 * h), Real(0.5 * side)}, m,
                        static_cast<int>(index));
            }
        }
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
