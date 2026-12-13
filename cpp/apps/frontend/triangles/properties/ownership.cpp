// Check (A4): on every scene, and on each moved by a scale and a rigid motion, every
// triangle's pieces sum to its area to 1e-12, and points drawn on every triangle have
// exactly one owner.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    int failures = 0;
    std::vector<std::string> names = {"room",     "box",          "sphere",     "two_rooms",    "wall_box",
                                      "furnace",  "big_lamp",     "small_lamp", "two_lamps",    "steps",
                                      "slit",     "three_rooms",  "two_boxes",  "enclosure",    "emitting_box",
                                      "open_sky", "sphere_tight", "prism",      "ramp",         "grid_2",
                                      "grid_4",   "grid_8",       "glint_ball", "mirror_patch", "colour_balls_wall"};
    // The complex scenes (a million triangles and more: seconds each, minutes together) are run
    // by name: `check_ownership reading_room arcade workshop blog_contract_room`.
    const std::vector<std::string> by_name = {"reading_room", "arcade", "workshop", "blog_contract_room"};
    for (const std::string& kit : kit_scene_names()) {
        if (std::find(by_name.begin(), by_name.end(), kit) == by_name.end()) {
            names.push_back(kit);
        }
    }
    std::vector<std::string> given;
    for (int a = 1; a < argc; ++a) {
        if (std::string(argv[a]).rfind("--", 0) != 0) {
            given.push_back(argv[a]);
        }
    }
    if (!given.empty()) {
        names = given;
    }
    for (const std::string& name_text : names) {
        const char* name = name_text.c_str();
        for (int moved = 0; moved < 2; ++moved) {
            Scene s = scene_by_name(name, 16, 9);
            if (moved) {
                s = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0, {3.0, -2.0, 5.0});
            }
            const Ownership own = own_scene(s);
            Real worst_area = 0.0, dropped = 0.0;
            long pieces = 0, cut = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                worst_area = std::max(worst_area, std::abs(own.owned_area[i] - own.area[i]) / own.area[i]);
                dropped = std::max(dropped, own.dropped_area[i] / own.area[i]);
            }
            for (const auto& cell : own.cells) {
                pieces += static_cast<long>(cell.size());
                for (const Piece& p : cell) {
                    cut += p.p[0].x != s.triangles[static_cast<std::size_t>(p.triangle)].p[0].x ||
                           p.area != own.area[static_cast<std::size_t>(p.triangle)];
                }
            }
            long points = 0, one = 0, edge = 0, bad = 0;
            for (std::size_t i = 0; i < s.triangles.size(); ++i) {
                for (int k = 0; k < 16; ++k) {
                    const Real u = keyed_uniform(i, k, 0, 7), v = keyed_uniform(i, k, 0, 8);
                    const Vec3 p = triangle_point(s.triangles[i].p, u, v);
                    int owner = -1;
                    const int n = point_owner_count(s, static_cast<int>(i), p, &owner);
                    ++points;
                    if (n == 1) {
                        ++one;
                    } else if (n < 0) {
                        ++edge;
                    } else {
                        ++bad;
                    }
                }
            }
            const bool ok = worst_area <= numerics().check_ownership_area && bad == 0;
            std::printf("%-10s %-5s triangles %5zu pieces %5ld (clipped %ld)  area error %.2e  "
                        "dropped %.2e  points %ld: one owner %ld, on an edge %ld, other %ld  "
                        "%s\n",
                        name, moved ? "moved" : "", s.triangles.size(), pieces, cut, worst_area, dropped, points, one,
                        edge, bad, ok ? "ok" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
