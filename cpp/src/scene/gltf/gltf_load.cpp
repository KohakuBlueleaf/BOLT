// The load of a glTF file: the run of the stages, the load report, load_gltf.
#include "bolt/scene/gltf.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/scene/image.hpp"
#include "bolt/scene/lamp_rules.hpp"
#include "bolt/scene/material_rules.hpp"
#include "bolt/scene/scenes.hpp"
#include "gltf_document.hpp"
#include "gltf_loader.hpp"

namespace bolt {

    using namespace gltf_detail;

    namespace {

        const std::set<std::string>& read_extensions() {
            static const std::set<std::string> names = {
                "KHR_materials_emissive_strength", "KHR_lights_punctual",
                "KHR_materials_ior", "KHR_materials_volume",
                "KHR_materials_transmission", "KHR_mesh_quantization"};
            return names;
        }

    }  // namespace

    namespace gltf_detail {

        std::string Loader::finish_report() const {
            std::ostringstream r;
            r << "glTF " << out_.scene.name << ": " << out_.scene.triangles.size()
              << " triangles in " << instances_ << " primitives (" << closed_
              << " closed meshes), " << out_.materials.size() << " materials, "
              << out_.scene.regions.size() << " regions, " << dropped_
              << " zero-area triangles dropped\n";
            r << "convention: a triangle is two-sided where its material is doubleSided, "
                 "else one-sided (from behind it absorbs); a metal of roughness 0 is a "
                 "mirror, metallic 0 with roughness 1 a Lambert surface of the base colour\n";
            for (const auto& [name, n] : attribute_seen_) {
                r << "attribute " << name << " read, not used (" << n << " primitives)\n";
            }
            for (const auto& [name, n] : mode_seen_) {
                r << name << ": " << n << " primitives\n";
            }
            for (const std::string& s : report_) {
                r << s << '\n';
            }
            return r.str();
        }

        GltfScene Loader::run() {
            const Json& root = doc_.root();
            const std::string version = root.at("asset").string_or("version", "");
            if (version.rfind("2.", 0) != 0) {
                throw std::invalid_argument("glTF: asset version " + version +
                                            " is not 2.x");
            }
            if (const Json* req = root.find("extensionsRequired")) {
                for (const Json& e : req->items) {
                    if (read_extensions().count(e.text) == 0) {
                        refuse("extensionsRequired names " + e.text + ", which is not read");
                    }
                }
            }
            if (const Json* used = root.find("extensionsUsed")) {
                for (const Json& e : used->items) {
                    if (read_extensions().count(e.text) == 0) {
                        note("extension " + e.text + " is used by the file and not read");
                    }
                }
            }
            for (const char* key : {"animations", "skins"}) {
                if (const Json* a = root.find(key)) {
                    if (!a->items.empty()) {
                        note(std::string(key) + ": " + std::to_string(a->items.size()) +
                             " in the file, not applied (the static state is read)");
                    }
                }
            }

            const std::size_t slash = path_.find_last_of('/');
            const std::string file = slash == std::string::npos ? path_ : path_.substr(slash + 1);
            const std::string stem = file.substr(0, file.find_last_of('.'));
            out_.scene.name = stem;
            const std::size_t dot = path_.find_last_of('.');
            const std::string regions_path =
                (dot == std::string::npos || (slash != std::string::npos && dot < slash)
                     ? path_
                     : path_.substr(0, dot)) +
                ".regions";

            read_materials();
            triangles_of_.assign(out_.materials.size(), 0);

            RegionFile rf;
            if (std::filesystem::exists(regions_path)) {
                rf = read_region_file(regions_path);
            } else {
                refuse("no regions file " + regions_path +
                       " (a scene file gives its regions: cutting is not part of the "
                       "algorithm)");
            }
            apply_overrides(rf);
            out_.scene.regions = rf.regions;
            out_.scene.environment = rf.environment;
            for (const PointLamp& l : rf.points) out_.scene.points.push_back(l);
            for (const SpotLamp& l : rf.spots) out_.scene.spots.push_back(l);
            for (const DirectionalLamp& l : rf.directionals) out_.scene.directionals.push_back(l);

            // The scene's roots, depth first.
            std::vector<int> roots;
            const Json* nodes = root.find("nodes");
            const long scene_index = root.integer_or("scene", 0);
            if (const Json* scenes = root.find("scenes")) {
                if (scene_index < 0 ||
                    static_cast<std::size_t>(scene_index) >= scenes->items.size()) {
                    throw std::invalid_argument("glTF: the scene " + std::to_string(scene_index) +
                                                " does not exist");
                }
                for (const Json& n : scenes->items[static_cast<std::size_t>(scene_index)]
                                         .at("nodes")
                                         .items) {
                    roots.push_back(static_cast<int>(n.number));
                }
                if (scenes->items.size() > 1) {
                    note("scene " + std::to_string(scene_index) + " of " +
                         std::to_string(scenes->items.size()) + " read");
                }
            } else if (nodes != nullptr) {
                std::set<int> child;
                for (const Json& n : nodes->items) {
                    if (const Json* ch = n.find("children")) {
                        for (const Json& c : ch->items) {
                            child.insert(static_cast<int>(c.number));
                        }
                    }
                }
                for (int k = 0; k < static_cast<int>(nodes->items.size()); ++k) {
                    if (child.count(k) == 0) {
                        roots.push_back(k);
                    }
                }
            }
            if (nodes != nullptr) {
                for (const int r : roots) {
                    walk(r, identity(), 0);
                }
            }
            if (out_.scene.triangles.empty()) {
                refuse("the scene has no triangles");
            }
            map_materials();

            if (have_camera_) {
                out_.scene.camera = camera_;
            } else if (rf.has_camera) {
                Camera c = look_at(rf.eye, rf.target, 90.0, width_, height_);
                c.tan_half_y = std::tan(0.5 * rf.fov_y_degrees * PI / 180.0);
                c.tan_half_x = c.tan_half_y * static_cast<Real>(width_) / static_cast<Real>(height_);
                out_.scene.camera = c;
                note("camera: the regions file's");
            } else {
                refuse("no camera in the file or in the regions file");
            }

            try {
                validate_materials(out_.scene);
            } catch (const std::invalid_argument& e) {
                refuse(e.what());
            }
            try {
                validate_lamps(out_.scene);
            } catch (const std::invalid_argument& e) {
                refuse(e.what());
            }
            if (!refusals_.empty()) {
                std::string all = "glTF " + path_ + " refused:";
                for (const std::string& r : refusals_) {
                    all += "\n  - " + r;
                }
                throw std::invalid_argument(all);
            }
            out_.report = finish_report();
            return std::move(out_);
        }

    }  // namespace gltf_detail

    GltfScene load_gltf(const std::string& path, int width, int height) {
        return Loader(path, width, height).run();
    }

}  // namespace bolt
