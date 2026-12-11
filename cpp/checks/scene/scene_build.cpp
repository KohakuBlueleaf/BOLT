// Check: every scene builds; every triangle has an area; every closed mesh encloses a
// positive volume (its normals look out); every region has positive extents.
#include <cstdio>
#include <string>
#include <vector>
#include <limits>
#include <map>

#include "bolt/core/numerics.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    int failures = 0;
    std::vector<std::string> names =          {"room", "box", "sphere", "two_rooms", "wall_box", "furnace", "big_lamp",
          "small_lamp", "two_lamps", "steps", "slit", "three_rooms", "two_boxes",
          "enclosure", "emitting_box", "open_sky", "sphere_tight", "prism", "ramp",
          "rough_row", "glossy_gold", "rough_furnace", "glint_ball", "mirror_patch",
          "colour_balls_wall"};
    for (const std::string& kit : kit_scene_names()) {
        names.push_back(kit);
    }
    for (const std::string& name_text : names) {
        const char* name = name_text.c_str();
        const Scene s = scene_by_name(name, 32, 18);
        Real smallest = std::numeric_limits<Real>::max();
        std::map<int, Real> volume;
        for (const Triangle& t : s.triangles) {
            const Vec3 n = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            smallest = std::min<Real>(smallest, 0.5 * length(n));
            if (t.mesh >= 0) {
                volume[t.mesh] += dot(t.p[0], cross(t.p[1], t.p[2])) / 6.0;
            }
        }
        bool ok = smallest > 0.0;
        for (const Region& r : s.regions) {
            ok = ok && (r.is_box() ? r.half.x > 0.0 && r.half.y > 0.0 && r.half.z > 0.0
                                   : r.face_count() >= 4);
        }
        std::printf(
            "%-10s triangles %5zu regions %2zu materials %2zu smallest area %.3e", name,
            s.triangles.size(), s.regions.size(), s.materials.size(), smallest);
        for (const auto& [mesh, v] : volume) {
            std::printf("  mesh %d volume %.6f", mesh, v);
            ok = ok && v > 0.0;
        }
        std::printf("  %s\n", ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
