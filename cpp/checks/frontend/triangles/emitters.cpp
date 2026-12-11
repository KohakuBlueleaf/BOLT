// Check: every cell's description of its emitters (docs/implementation.md 5, the
// source). Per scene, plain and moved: the polygons' areas sum to the emitters' areas
// and to the scene's emitting triangles' area; a polygon's own area is its area; an
// in-face polygon's face coordinates map back to its vertices, and so do an emitter
// point's (to 1e-12 of the region's scale).
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    int failures = 0;
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "furnace", "big_lamp",
          "small_lamp", "two_lamps", "steps", "slit", "three_rooms", "two_boxes",
          "enclosure", "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
        for (int moved = 0; moved < 2; ++moved) {
            Scene s = scene_by_name(name, 16, 9);
            if (moved) {
                s = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0, {3.0, -2.0, 5.0});
            }
            const auto cells = make_cells(s, own_scene(s));
            Real scene_area = 0.0;
            for (const Triangle& t : s.triangles) {
                const Colour e =
                    s.materials[static_cast<std::size_t>(t.material)].emitted;
                if (e.x > 0.0 || e.y > 0.0 || e.z > 0.0) {
                    scene_area += triangle_area(t.p);
                }
            }
            Real polygons = 0.0, areas = 0.0, own_area = 0.0, back = 0.0;
            long count = 0, in_face = 0;
            for (std::size_t c = 0; c < cells.size(); ++c) {
                const Region& r = s.regions[c];
                const Real scale = region_scale(r);
                for (int i = 0; i < cells[c]->emitter_count(); ++i) {
                    const EmitterPolygon p = cells[c]->emitter_polygon(i);
                    ++count;
                    polygons += p.area;
                    areas += cells[c]->emitter_area(i);
                    Vec3 twice{};
                    for (std::size_t k = 0; k < p.vertices.size(); ++k) {
                        twice = twice + cross(p.vertices[k],
                                              p.vertices[(k + 1) % p.vertices.size()]);
                    }
                    own_area = std::max<Real>(
                        own_area,
                        std::abs(0.5 * dot(twice, p.normal) - p.area) / p.area);
                    if (p.face < 0) {
                        continue;
                    }
                    ++in_face;
                    const RegionFace f = r.face(p.face);
                    for (std::size_t k = 0; k < p.vertices.size(); ++k) {
                        back = std::max(
                            back, length(f.point(p.st[k]) - p.vertices[k]) / scale);
                    }
                    for (int j = 0; j < 16; ++j) {
                        const EmitterPoint e = cells[c]->emitter_point(
                            i, {keyed_uniform(c, i, j, 1), keyed_uniform(c, i, j, 2)});
                        back = std::max(back, length(f.point(e.st) - e.point) / scale);
                    }
                }
            }
            // A scene with no emitter has every sum 0 exactly.
            const Real gap =
                std::max(std::abs(polygons - areas), std::abs(polygons - scene_area));
            const Real sums = scene_area > 0.0 ? gap / scene_area : gap;
            const Real tol = numerics().check_emitters;
            const bool ok = sums <= tol && own_area <= tol && back <= tol;
            std::printf(
                "%-10s %-5s emitters %ld (in a face %ld)  areas %.2e  own area %.2e  "
                "face coordinates back %.2e  %s\n",
                name, moved ? "moved" : "", count, in_face, sums, own_area, back,
                ok ? "ok" : "FAIL");
            failures += ok ? 0 : 1;
        }
    }
    return failures == 0 ? 0 : 1;
}
