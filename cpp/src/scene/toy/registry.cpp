// The toy scenes by name.
#include "bolt/scene/toy_scenes.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <limits>
#include <stdexcept>
#include <utility>
#include "bolt/core/squares.hpp"
#include "kit.hpp"
#include "parts.hpp"

namespace bolt {

    using namespace kit_detail;
    using namespace toy_detail;

    std::vector<std::string> toy_scene_names() {
        return {"toy_uniform",
                "toy_ramp",
                "toy_narrow_beam",
                "toy_identity_10",
                "toy_corner_layers",
                "toy_two_sheets",
                "toy_two_sheets_mirror",
                "toy_occluders_none",
                "toy_occluders_slits",
                "toy_occluders_overlap",
                "toy_occluders_small_lamp",
                "toy_fog_slab",
                "toy_fog_sheet",
                "toy_black_channel"};
    }

    Scene toy_scene_by_name(const std::string& name, int w, int h) {
        if (name == "toy_uniform")
            return toy_uniform(w, h);
        if (name == "toy_ramp")
            return toy_ramp(w, h);
        if (name == "toy_narrow_beam")
            return toy_narrow_beam(w, h);
        if (name == "toy_identity_10")
            return toy_identity_10(w, h);
        if (name == "toy_corner_layers")
            return toy_corner_layers(w, h);
        if (name == "toy_two_sheets")
            return toy_two_sheets(w, h);
        if (name == "toy_two_sheets_mirror")
            return toy_two_sheets_mirror(w, h);
        if (name == "toy_occluders_none")
            return toy_occluders("none", w, h);
        if (name == "toy_occluders_slits")
            return toy_occluders("slits", w, h);
        if (name == "toy_occluders_overlap")
            return toy_occluders("overlap", w, h);
        if (name == "toy_occluders_small_lamp")
            return toy_occluders("small_lamp", w, h);
        if (name == "toy_fog_slab")
            return fog_scene(true, w, h);
        if (name == "toy_fog_sheet")
            return fog_scene(false, w, h);
        if (name == "toy_black_channel")
            return toy_black_channel(w, h);
        throw std::invalid_argument("unknown toy scene '" + name + "'");
    }

}  // namespace bolt
