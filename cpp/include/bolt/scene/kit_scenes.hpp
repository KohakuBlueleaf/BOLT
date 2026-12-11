// The scenes of the scene kit, made of the repository's own parts (docs/implementation.md
// 10.1), and a glTF file given by its path.
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // The names of the kit's scenes: mat_diffuse, contact_stage, cell_contact, cell_turned,
    // cell_motion_a and _b, cell_motion_free_a and _b, env_constant, cell_medium, tex_base, blog_mirror,
    // blog_bleed, blog_nextroom, blog_swap_room, blog_readout_room.
    std::vector<std::string> kit_scene_names();

    // The scene by name, for a picture of width x height; a name ending .gltf or .glb is
    // the file at that path (its regions file beside it, scene/gltf.hpp). An unknown name
    // throws std::invalid_argument.
    Scene kit_scene_by_name(const std::string& name, int width, int height);

}  // namespace bolt
