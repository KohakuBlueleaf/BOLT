// The one function that finds a scene by name for every program: the toy scenes' (toy_scenes.hpp), the kit's
// and a glTF file's (kit_scenes.hpp), the scenes' of scenes.hpp.
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // The scene of that name. A name nobody knows throws std::invalid_argument whose text lists the known names.
    Scene load_scene(const std::string& name, int width, int height);

    // Every name load_scene knows (a .gltf or .glb path besides).
    std::vector<std::string> known_scene_names();

}  // namespace bolt
