// A scene moved, turned and scaled as a whole (docs/implementation.md 10).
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

        Vec3 rotate(Vec3 p, Vec3 k, Real c, Real sn) {
            return c * p + sn * cross(k, p) + ((1.0 - c) * dot(k, p)) * k;
        }

    }  // namespace

    Scene transform_scene(const Scene& scene, Real scale, Vec3 axis, Real angle_degrees,
                          Vec3 shift) {
        const Vec3 k = normalize(axis);
        const Real a = angle_degrees * PI / 180.0, c = std::cos(a), sn = std::sin(a);
        auto point = [&](Vec3 p) { return rotate(scale * p, k, c, sn) + shift; };
        auto dir = [&](Vec3 v) { return rotate(v, k, c, sn); };
        Scene out = scene;
        for (Triangle& t : out.triangles) {
            for (Vec3& p : t.p) {
                p = point(p);
            }
        }
        for (Region& r : out.regions) {
            if (!r.is_box()) {
                // A region of planes moves by its planes, its polygons made again.
                std::vector<RegionPlane> planes = r.planes;
                for (RegionPlane& p : planes) {
                    p = {dir(p.normal), point(p.point), dir(p.u)};
                }
                const int n = r.n, K = r.K;
                r = make_region(r.name, planes);
                r.n = n;
                r.K = K;
                continue;
            }
            r.centre = point(r.centre);
            for (Vec3& ax : r.axis) {
                ax = dir(ax);
            }
            r.half = scale * r.half;
        }
        // An extinction is per unit length: it scales inversely.
        for (Medium& m : out.media) {
            m.extinction = m.extinction / scale;
        }
        out.camera.eye = point(out.camera.eye);
        out.camera.forward = dir(out.camera.forward);
        out.camera.right = dir(out.camera.right);
        out.camera.up = dir(out.camera.up);
        return out;
    }

}  // namespace bolt
