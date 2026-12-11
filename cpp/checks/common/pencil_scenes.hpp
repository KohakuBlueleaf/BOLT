// The scenes the pencil's check and programs run on: a scene by name (the scene kit's,
// a glTF file, or one of scenes.hpp) as unified cells of the triangle kind with the
// carrier over them, optionally with a hand-written glass ball standing on the floor of
// the room scenes (a cell that holds content and does not lend its triangles).
#pragma once

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/frontend/handmade/glass_ball.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"
#include "bolt/scene/kit_scenes.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt {

    struct PencilScene {
        std::shared_ptr<const Scene> scene;
        UnifiedScene unified;
        // The cell of the glass ball, if one was added (it is not in unified.cells).
        std::vector<HandmadeCell> extra;
        std::vector<const UnifiedCell*> pointers;
        std::unique_ptr<Carrier> carrier;
        // The bounding sphere of the regions of the scene.
        Vec3 centre{};
        Real radius = 0.0;
    };

    inline bool ends_with_text(const std::string& s, const std::string& tail) {
        return s.size() >= tail.size() &&
               s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
    }

    inline Scene load_pencil_scene(const std::string& name, int width, int height) {
        const std::vector<std::string> kit = kit_scene_names();
        const bool is_kit = std::find(kit.begin(), kit.end(), name) != kit.end() ||
                            ends_with_text(name, ".gltf") ||
                            ends_with_text(name, ".glb");
        return is_kit ? kit_scene_by_name(name, width, height)
                      : scene_by_name(name, width, height);
    }

    // The scene's cells (n and K are the cells' bins, which a pencil does not use) and
    // its carrier; with `glass` the glass ball of the room's floor (a box standing on
    // the floor of the room scenes, 1 x 1 x 1 about (1.2, 0.5, 2.2)).
    inline std::unique_ptr<PencilScene> make_pencil_scene(const std::string& name,
                                                          int width, int height,
                                                          bool glass, int n = 4,
                                                          int K = 2) {
        auto out = std::make_unique<PencilScene>();
        out->scene =
            std::make_shared<const Scene>(load_pencil_scene(name, width, height));
        out->unified = unified_scene(out->scene, n, K);
        Vec3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30};
        for (const Region& r : out->scene->regions) {
            for (int f = 0; f < r.face_count(); ++f) {
                for (const Vec3& p : r.polygon(f)) {
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y),
                          std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y),
                          std::max(hi.z, p.z)};
                }
            }
        }
        out->centre = 0.5 * (lo + hi);
        out->radius = 0.5 * length(hi - lo);
        for (UnifiedCell& c : out->unified.cells) {
            out->pointers.push_back(&c);
        }
        if (glass) {
            out->extra.push_back(glass_ball({0.5, 0.5, 0.5}, 2, 1, 0.45, 1.5));
            out->extra.back().cell.placement.origin = {1.2, 0.5, 2.2};
            out->pointers.push_back(&out->extra.back().cell);
        }
        out->carrier = std::make_unique<Carrier>(out->pointers);
        return out;
    }

    // A place for a point light in the scene: just in front of its brightest emitting
    // triangle (the centroid moved along the normal by the square root of the area), or
    // the centre of the scene's regions when nothing emits.
    inline Vec3 default_light_position(const PencilScene& s) {
        Real best = 0.0;
        Vec3 place = s.centre;
        for (const Triangle& t : s.scene->triangles) {
            const Colour e =
                s.scene->materials[static_cast<std::size_t>(t.material)].emitted;
            const Vec3 n = cross(t.p[1] - t.p[0], t.p[2] - t.p[0]);
            const Real area = 0.5 * length(n);
            const Real power = (e.x + e.y + e.z) * area;
            if (power > best && area > 0.0) {
                best = power;
                place = (1.0 / 3.0) * (t.p[0] + t.p[1] + t.p[2]) +
                        std::sqrt(area) * normalize(n);
            }
        }
        return place;
    }

}  // namespace bolt
