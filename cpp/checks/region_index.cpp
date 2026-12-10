// Check: the tree over the regions (geometry/region_index.hpp) gives the answers of the
// linear search, exactly, on every scene (the polyhedral ones and the grids too), plain
// and moved: for rays from points of the room in all directions, the region entered
// first, its face, distance and face coordinates; for points on every face's polygon,
// the region and face across, the face coordinates there and the count of faces that
// hold the point.
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // The linear search for the first region entered.
    int linear_entry(const std::vector<Region>& regions, Vec3 o, Vec3 d,
                     RegionExit* entry) {
        Real best = std::numeric_limits<Real>::infinity();
        int hit = -1;
        RegionExit e;
        for (std::size_t r = 0; r < regions.size(); ++r) {
            if (region_entry(regions[r], o, d, e) && e.t < best) {
                best = e.t;
                hit = static_cast<int>(r);
                *entry = e;
            }
        }
        return hit;
    }

    bool same(const RegionExit& a, const RegionExit& b) {
        return a.t == b.t && a.face == b.face && a.st.x == b.st.x && a.st.y == b.st.y;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    bool ok = true;
    for (const char* name :
         {"room",         "box",        "sphere",    "two_rooms",    "wall_box",
          "big_lamp",     "small_lamp", "two_lamps", "steps",        "slit",
          "three_rooms",  "two_boxes",  "enclosure", "emitting_box", "open_sky",
          "sphere_tight", "prism",      "ramp",      "grid_2",       "grid_4",
          "grid_8",       "grid_16"}) {
        for (int moved = 0; moved < 2; ++moved) {
            Scene s = scene_by_name(name, 16, 9);
            if (moved) {
                s = transform_scene(s, 10.0, {1.0, 2.0, 3.0}, 37.0, {3.0, -2.0, 5.0});
            }
            const RegionIndex index(s.regions);
            const FacesAcross across = faces_across(s.regions);
            // Rays from points about the camera's eye and from region corners.
            long rays = 0, entry_differ = 0;
            for (int k = 0; k < 20000; ++k) {
                const std::uint64_t key = static_cast<std::uint64_t>(k);
                const Region& from =
                    s.regions[static_cast<std::size_t>(k) % s.regions.size()];
                const std::vector<Vec3> corners = from.polygon(k % from.face_count());
                const Vec3 o =
                    (k % 2 == 0)
                        ? s.camera.eye
                        : corners[static_cast<std::size_t>(k / 2) % corners.size()];
                const Real z = 2.0 * keyed_uniform(key, 1, 0, 1) - 1.0;
                const Real phi = 2.0 * 3.141592653589793 * keyed_uniform(key, 1, 0, 2);
                const Real rr = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
                const Vec3 d{rr * std::cos(phi), z, rr * std::sin(phi)};
                RegionExit a, b;
                const int la = linear_entry(s.regions, o, d, &a);
                const int lb = index.first_entry(o, d, &b);
                ++rays;
                entry_differ += la != lb || (la >= 0 && !same(a, b));
            }
            // Points on every face's polygon: the region across.
            long points = 0, across_differ = 0;
            for (std::size_t r = 0; r < s.regions.size(); ++r) {
                const Region& reg = s.regions[r];
                for (int f = 0; f < reg.face_count(); ++f) {
                    const std::vector<Vec3> poly = reg.polygon(f);
                    for (int k = 0; k < 16; ++k) {
                        // A point of the polygon: a corner pulled toward the polygon's
                        // centre.
                        Vec3 c{};
                        for (const Vec3& v : poly) {
                            c = c + v;
                        }
                        c = (1.0 / static_cast<Real>(poly.size())) * c;
                        const Real w = keyed_uniform(r, f, k, 3);
                        const Vec3 q =
                            (1.0 - w) * c +
                            w * poly[static_cast<std::size_t>(k) % poly.size()];
                        int fa = -1, fb = -1, ha = 0, hb = 0;
                        Vec2 sa, sb;
                        const int na =
                            region_across(s.regions, across, static_cast<int>(r), f, q,
                                          &fa, &sa, &ha);
                        const int nb =
                            region_across(s.regions, across, index, static_cast<int>(r),
                                          f, q, &fb, &sb, &hb);
                        ++points;
                        across_differ +=
                            na != nb || ha != hb ||
                            (na >= 0 && (fa != fb || sa.x != sb.x || sa.y != sb.y));
                    }
                }
            }
            const bool good = entry_differ == 0 && across_differ == 0;
            std::printf(
                "%-12s %-5s regions %3zu: rays %ld, first entered differ %ld; face "
                "points %ld, region across differ %ld  %s\n",
                name, moved ? "moved" : "", s.regions.size(), rays, entry_differ,
                points, across_differ, good ? "ok" : "FAIL");
            ok = ok && good;
        }
    }
    return ok ? 0 : 1;
}
