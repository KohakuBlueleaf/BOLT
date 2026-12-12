// The scene of a medium (docs/implementation.md 13): a block of fog under the lamp.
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

    Scene scene_fog(int width, int height) {
        Scene s = room_content("fog");
        s.regions.push_back(box_region("fog", {1.25, 0.0, 1.75}, {2.75, 1.5, 3.25}));
        s.media.push_back({static_cast<int>(s.regions.size()) - 1, 1.2,
                           {0.8, 0.8, 0.8}, 0.3, {}});
        s.camera = room_camera(width, height);
        return s;
    }

}  // namespace bolt
