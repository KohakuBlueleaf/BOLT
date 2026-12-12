// The toy scenes (docs/implementation.md 10.2): hand-made scenes of a few surfaces whose right answer is known
// in closed form. Each is a scene like any other (run by read_scene and read_bench, no check program), and each
// carries the closed form: the expected values, written where the scene is made and printed by the bench.
#pragma once

#include <string>
#include <vector>

#include "bolt/scene/types.hpp"

namespace bolt {

    // One value the closed form gives for a scene: what it is (`label`, with the place it is taken at), its value
    // and how it follows (`meaning`: the formula in words).
    struct ToyExpected {
        std::string label;
        Real value = 0.0;
        std::string meaning;
    };

    // The names: toy_uniform, toy_ramp, toy_narrow_beam, toy_identity_10, toy_corner_layers, toy_two_sheets,
    // toy_two_sheets_mirror, toy_occluders_none, toy_occluders_slits, toy_occluders_overlap,
    // toy_occluders_small_lamp, toy_fog_slab, toy_fog_sheet, toy_black_channel.
    std::vector<std::string> toy_scene_names();

    // The scene by name, for a picture of width x height; an unknown name throws std::invalid_argument.
    Scene toy_scene_by_name(const std::string& name, int width, int height);

    // The closed form of the scene: its expected values; an unknown name throws std::invalid_argument.
    std::vector<ToyExpected> toy_expected(const std::string& name);

}  // namespace bolt
