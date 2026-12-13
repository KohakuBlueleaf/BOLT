#include "bolt/pathtracer/reference_scene.hpp"

#include <algorithm>
#include <stdexcept>

#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    namespace {

        // The scene a hand-written arrangement stands for.
        Scene twin_scene(const std::string& name) {
            if (name == "room" || name == "mirror_wall") {
                return scene_by_name(name, 16, 9);
            }
            if (name == "room_zero_field") {
                Scene s = scene_by_name("room", 16, 9);
                s.materials[3].rho = Colour{};
                return s;
            }
            if (name == "room_twice") {
                Scene s = scene_by_name("room", 16, 9);
                s.materials[3].rho = s.materials[2].rho;
                return s;
            }
            if (name == "room_fog") {
                Scene s = scene_by_name("fog", 16, 9);
                s.media[0].g = 0.0;
                return s;
            }
            if (name == "room_env") {
                // The room under a constant environment: the scene open_sky without its box
                // and with the surfaces over the WHOLE of each face (a hand-written slab's
                // surface covers its face, also where another region touches it; under an
                // open sky light enters the walls' bodies and meets them there).
                Scene s = scene_by_name("open_sky", 16, 9);
                s.regions.pop_back();
                s.triangles.clear();
                const Real W = 4.0, H = 3.0, D = 5.0, T = 0.2;
                // The rectangle corner + a ea + b eb facing `front`, as two triangles.
                const auto quad = [&](Vec3 corner, Vec3 ea, Vec3 eb, Vec3 front, int m) {
                    if (dot(cross(ea, eb), front) < 0.0) {
                        std::swap(ea, eb);
                    }
                    const Vec3 p0 = corner, p1 = corner + ea, p2 = corner + ea + eb, p3 = corner + eb;
                    s.triangles.push_back({{p0, p1, p2}, m});
                    s.triangles.push_back({{p0, p2, p3}, m});
                };
                const Vec3 X{1, 0, 0}, Y{0, 1, 0}, Z{0, 0, 1};
                quad({-T, 0.0, -T}, (W + 2 * T) * X, (D + 2 * T) * Z, Y, 0);
                quad({0.0, 0.0, -T}, H * Y, (D + 2 * T) * Z, X, 2);
                quad({W, 0.0, -T}, H * Y, (D + 2 * T) * Z, -1.0 * X, 3);
                quad({0.0, 0.0, 0.0}, W * X, H * Y, Z, 4);
                quad({0.0, 0.0, D}, W * X, H * Y, -1.0 * Z, 5);
                return s;
            }
            if (name == "slab_env") {
                // One diffuse slab under a constant environment (its top face the surface).
                Scene s;
                s.name = "slab_env";
                s.materials.push_back({{0.60, 0.55, 0.50}, {}});
                s.regions.push_back({"slab",
                                     {0.0, -0.1, 0.0},
                                     {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}},
                                     {3.0, 0.1, 3.0}});
                const Vec3 a{-3, 0, -3}, b{-3, 0, 3}, c{3, 0, 3}, d{3, 0, -3};
                s.triangles.push_back({{a, b, c}, 0});
                s.triangles.push_back({{a, c, d}, 0});
                s.environment = {0.8, 0.8, 0.8};
                return s;
            }
            throw std::invalid_argument("no scene twin for the arrangement " + name);
        }

    }  // namespace

    Scene reference_scene(const std::string& name) {
        if (name.rfind("arr:", 0) == 0) {
            return twin_scene(name.substr(4));
        }
        return load_scene(name, 16, 9);
    }

    std::vector<std::string> reference_scene_names() {
        std::vector<std::string> names = {"room",
                                          "box",
                                          "sphere",
                                          "two_rooms",
                                          "wall_box",
                                          "big_lamp",
                                          "small_lamp",
                                          "two_lamps",
                                          "steps",
                                          "slit",
                                          "three_rooms",
                                          "two_boxes",
                                          "enclosure",
                                          "emitting_box",
                                          "open_sky",
                                          "sphere_tight",
                                          "prism",
                                          "ramp",
                                          "mirror_wall",
                                          "mirror_box",
                                          "mirror_tilt",
                                          "mirror_tilt_wide",
                                          "fog",
                                          "rough_row",
                                          "glossy_gold",
                                          "rough_furnace",
                                          "glint_ball",
                                          "mirror_patch",
                                          "colour_balls_wall",
                                          "glass_ball",
                                          "glass_caustic",
                                          "glass_slab",
                                          "glass_furnace",
                                          "glass_slab_furnace",
                                          "frosted_row",
                                          "frosted_slab",
                                          "frosted_furnace",
                                          "shading_normals",
                                          "shading_normals_flat",
                                          "grid_2",
                                          "grid_4",
                                          "grid_8",
                                          "grid_16",
                                          "furnace"};
        for (const std::string& k : kit_scene_names()) {
            names.push_back(k);
        }
        for (const char* a :
             {"room", "mirror_wall", "room_env", "room_zero_field", "room_twice", "room_fog", "slab_env"}) {
            names.push_back(std::string("arr:") + a);
        }
        return names;
    }

}  // namespace bolt
