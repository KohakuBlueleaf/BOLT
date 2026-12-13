#include "bolt/scene/named_scenes.hpp"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "bolt/scene/toy_scenes.hpp"

namespace bolt {

    namespace {

        bool ends_with(const std::string& s, const std::string& tail) {
            return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
        }

        bool has(const std::vector<std::string>& names, const std::string& name) {
            return std::find(names.begin(), names.end(), name) != names.end();
        }

    }  // namespace

    namespace {

        // The furnaces of crossings (toy_scenes.hpp) by name: furnace_crossings_<variant>_<rho in tenths>, for the control
        // path tracer and its realisations (they hold no regions).
        const char* const CROSSING_VARIANTS[] = {"empty", "plate_mask", "plate_blend", "sheet_blend", "glass_blocks", "glass_ball", "glass_floor", "glass_wall", "glass_air", "glass_two_air", "glass_floor_air", "glass_wall_air"};

        bool crossing_scene(const std::string& name, std::string* variant, Real* rho) {
            const std::string prefix = "furnace_crossings_";
            if (name.rfind(prefix, 0) != 0) {
                return false;
            }
            for (const char* v : CROSSING_VARIANTS) {
                for (const char* tenth : {"05", "08"}) {
                    if (name == prefix + v + "_" + tenth) {
                        *variant = v;
                        *rho = std::atoi(tenth) / 10.0;
                        return true;
                    }
                }
            }
            return false;
        }

    }  // namespace

    std::vector<std::string> known_scene_names() {
        std::vector<std::string> names = toy_scene_names();
        for (const char* v : CROSSING_VARIANTS) {
            names.push_back(std::string("furnace_crossings_") + v + "_05");
            names.push_back(std::string("furnace_crossings_") + v + "_08");
        }
        for (const std::string& n : kit_scene_names()) {
            names.push_back(n);
        }
        for (const std::string& n : scene_names()) {
            names.push_back(n);
        }
        return names;
    }

    Scene load_scene(const std::string& name, int width, int height) {
        {
            std::string variant;
            Real rho = 0.0;
            if (crossing_scene(name, &variant, &rho)) {
                return toy_furnace_crossings(variant, rho, 1.0, width, height);
            }
        }
        if (has(toy_scene_names(), name)) {
            return toy_scene_by_name(name, width, height);
        }
        if (has(kit_scene_names(), name) || ends_with(name, ".gltf") || ends_with(name, ".glb")) {
            return kit_scene_by_name(name, width, height);
        }
        const std::vector<std::string> own = scene_names();
        const bool grid = name.rfind("grid_", 0) == 0 && name.size() > 5 &&
                          name.find_first_not_of("0123456789", 5) == std::string::npos;
        if (has(own, name) || grid) {
            return scene_by_name(name, width, height);
        }
        std::string text = "unknown scene: " + name + "; the known names:";
        for (const std::string& n : known_scene_names()) {
            text += " " + n;
        }
        throw std::invalid_argument(text);
    }

}  // namespace bolt
