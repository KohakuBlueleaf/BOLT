// The scenes whose regions are not boxes (docs/implementation.md 1.1).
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
#include "room_parts.hpp"

namespace bolt {

    using namespace room_detail;

    Scene scene_sphere_tight(int width, int height) {
        Scene s = scene_sphere(width, height);
        s.name = "sphere_tight";
        Region& box = s.regions.back();
        // Each corner cut by the plane across its diagonal through the ball's farthest
        // vertex that way: as close as leaves the ball inside.
        std::vector<std::pair<Vec3, Vec3>> cuts;
        for (int k = 0; k < 8; ++k) {
            const Vec3 n = normalize(((k & 1) ? 1.0 : -1.0) * box.axis[0] +
                                     ((k & 2) ? 1.0 : -1.0) * box.axis[1] +
                                     ((k & 4) ? 1.0 : -1.0) * box.axis[2]);
            Vec3 far = s.triangles.back().p[0];
            for (const Triangle& t : s.triangles) {
                if (t.mesh != 0) {
                    continue;
                }
                for (const Vec3& p : t.p) {
                    if (dot(n, p) > dot(n, far)) {
                        far = p;
                    }
                }
            }
            cuts.push_back({n, far});
        }
        box = cut_box_region(box, cuts);
        return s;
    }

    Scene scene_prism(int width, int height) {
        Scene s = room_content("prism");
        const int m = add_material(s, {0.62, 0.48, 0.66});
        const Real cx = 1.4, cz = 1.8, r = 0.38, h = 1.1;
        std::vector<Vec3> base;
        for (int k = 0; k < 8; ++k) {
            const Real a = 2.0 * PI * k / 8.0 + PI / 8.0;
            base.push_back({cx + r * std::cos(a), 0.0, cz - r * std::sin(a)});
        }
        const Region pillar = prism_region("pillar", base, Y, h);
        // The pillar: a closed mesh of its region's ten faces.
        std::vector<int> all;
        for (int f = 0; f < pillar.face_count(); ++f) {
            all.push_back(f);
        }
        add_faces(s, pillar, all, m, 0);
        s.regions.push_back(pillar);
        s.camera = room_camera(width, height);
        return s;
    }

    Scene scene_ramp(int width, int height) {
        Scene s = room_content("ramp");
        const int slope = add_material(s, {0.66, 0.58, 0.40});
        const int sides = add_material(s, {0.50, 0.56, 0.62});
        const Real x0 = 0.6, x1 = 2.2, h = 0.9, z0 = 1.2, z1 = 2.6;
        // A wedge: the right triangle (x0, 0), (x1, 0), (x0, h) across z, from z0 to
        // z1.
        const Region wedge = prism_region(
            "wedge", {{x0, 0.0, z0}, {x1, 0.0, z0}, {x0, h, z0}}, Z, z1 - z0);
        // Faces: 0 the end at z0, 1 the end at z1, 2 the bottom (sealed on the floor),
        // 3 the slanted face, 4 the back.
        add_faces(s, wedge, {3}, slope, -1);
        add_faces(s, wedge, {0, 1, 4}, sides, -1);
        s.regions.push_back(wedge);
        s.camera = look_at({3.6, 1.7, 4.6}, {1.2, 0.4, 1.8}, 70.0, width, height);
        return s;
    }

}  // namespace bolt
