#include "bolt/scene/vertex_normals.hpp"

#include <cmath>
#include <map>
#include <tuple>
#include <vector>

#include "bolt/core/squares.hpp"

namespace bolt {

    void smooth_shade(Scene& scene, int mesh, Real crease_degrees) {
        const Real crease_cos = std::cos(crease_degrees * PI / 180.0);
        std::vector<std::size_t> members;
        for (std::size_t i = 0; i < scene.triangles.size(); ++i) {
            if (scene.triangles[i].mesh == mesh) {
                members.push_back(i);
            }
        }
        // The area-weighted face normal of each member, the corners by position.
        using Key = std::tuple<Real, Real, Real>;
        std::map<Key, std::vector<std::size_t>> at;
        std::vector<Vec3> face(members.size());
        for (std::size_t m = 0; m < members.size(); ++m) {
            const auto& p = scene.triangles[members[m]].p;
            face[m] = cross(p[1] - p[0], p[2] - p[0]);
            for (const Vec3& v : p) {
                at[Key{v.x, v.y, v.z}].push_back(m);
            }
        }
        for (std::size_t m = 0; m < members.size(); ++m) {
            Triangle& t = scene.triangles[members[m]];
            const Vec3 mine = normalize(face[m]);
            for (int k = 0; k < 3; ++k) {
                Vec3 sum{};
                for (std::size_t o : at[Key{t.p[k].x, t.p[k].y, t.p[k].z}]) {
                    if (dot(normalize(face[o]), mine) >= crease_cos) {
                        sum = sum + face[o];
                    }
                }
                t.normal[static_cast<std::size_t>(k)] = normalize(sum);
            }
        }
    }

}  // namespace bolt
