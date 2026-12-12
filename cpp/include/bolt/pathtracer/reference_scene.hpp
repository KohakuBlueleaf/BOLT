// The scenes a reference is made for and the rulers read it for: a scene by its name (the
// scenes of scenes.hpp, the kit, a glTF file by its path), and, as "arr:NAME", the scene a
// hand-written arrangement stands for (its truth is the cell-free particles on that scene).
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // The scene of the name, for a picture 16 x 9 (the rulers have no picture). Throws
    // std::invalid_argument for a name none of them knows.
    Scene reference_scene(const std::string& name);

    // Every name a ruler accepts that has a scene of its own: scenes.hpp's scene_by_name,
    // the kit's, and the arrangements' twins ("arr:room", "arr:mirror_wall",
    // "arr:room_env", "arr:room_zero_field", "arr:room_twice", "arr:room_fog",
    // "arr:slab_env").
    std::vector<std::string> reference_scene_names();

}  // namespace bolt
