// The scenes of scenes.hpp by name.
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

namespace bolt {

    namespace {

        using Builder = Scene (*)(int, int);

        // The scenes of this file by name (the first set and the second set), one table for the lookup and the list.
        const std::vector<std::pair<const char*, Builder>>& named_builders() {
            static const std::vector<std::pair<const char*, Builder>> table = {
                {"room", scene_room},
                {"box", scene_box},
                {"sphere", scene_sphere},
                {"two_rooms", scene_two_rooms},
                {"wall_box", scene_wall_box},
                {"big_lamp", scene_big_lamp},
                {"small_lamp", scene_small_lamp},
                {"two_lamps", scene_two_lamps},
                {"steps", scene_steps},
                {"slit", scene_slit},
                {"three_rooms", scene_three_rooms},
                {"two_boxes", scene_two_boxes},
                {"enclosure", scene_enclosure},
                {"emitting_box", scene_emitting_box},
                {"open_sky", scene_open_sky},
                {"sphere_tight", scene_sphere_tight},
                {"prism", scene_prism},
                {"ramp", scene_ramp},
                {"mirror_wall", scene_mirror_wall},
                {"mirror_box", scene_mirror_box},
                {"mirror_tilt", scene_mirror_tilt},
                {"mirror_tilt_wide", scene_mirror_tilt_wide},
                {"fog", scene_fog},
                {"rough_row", scene_rough_row},
                {"glossy_gold", scene_glossy_gold},
                {"rough_furnace", scene_rough_furnace},
                {"glass_ball", scene_glass_ball},
                {"glass_slab", scene_glass_slab},
                {"glass_caustic", scene_glass_caustic},
                {"glass_furnace", scene_glass_furnace},
                {"glass_slab_furnace", scene_glass_slab_furnace},
                {"frosted_row", scene_frosted_row},
                {"frosted_slab", scene_frosted_slab},
                {"frosted_slab_clear", scene_frosted_slab_clear},
                {"frosted_slab_smooth", scene_frosted_slab_smooth},
                {"frosted_slab_inset", scene_frosted_slab_inset},
                {"frosted_slab_narrow", scene_frosted_slab_narrow},
                {"frosted_furnace", scene_frosted_furnace},
                {"glint_ball", scene_glint_ball},
                {"mirror_patch", scene_mirror_patch},
                {"colour_balls_wall", scene_colour_balls_wall},
                {"shading_normals", [](int w, int h) { return scene_shading_normals(w, h, true); }},
                {"shading_normals_flat", [](int w, int h) { return scene_shading_normals(w, h, false); }}};
            return table;
        }

    }  // namespace

    std::vector<std::string> scene_names() {
        std::vector<std::string> names;
        for (const auto& entry : named_builders()) {
            names.push_back(entry.first);
        }
        names.push_back("grid_K");
        names.push_back("furnace");
        return names;
    }

    Scene scene_by_name(const std::string& name, int width, int height) {
        for (const auto& [n, build] : named_builders()) {
            if (name == n) {
                return build(width, height);
            }
        }
        if (name.rfind("grid_", 0) == 0) {
            return scene_grid(std::stoi(name.substr(5)), width, height);
        }
        if (name == "furnace") {
            return scene_furnace(width, height, {1.0, 1.0, 1.0}, {0.5, 0.5, 0.5});
        }
        return kit_scene_by_name(name, width, height);
    }

}  // namespace bolt
