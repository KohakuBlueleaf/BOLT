#include "bolt/scene/named_scenes.hpp"

#include <algorithm>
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

    std::vector<std::string> known_scene_names() {
        std::vector<std::string> names = toy_scene_names();
        for (const std::string& n : kit_scene_names()) {
            names.push_back(n);
        }
        for (const std::string& n : scene_names()) {
            names.push_back(n);
        }
        return names;
    }

    Scene load_scene(const std::string& name, int width, int height) {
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
