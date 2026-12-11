// Check (docs/implementation.md 3, "Cut by the planes of the cells that touch a face"): no
// piece lies on both sides of a cut line inside its stretch, on every configuration and
// every scene; every piece is one connected component; the scenes that would have caught the
// missing cut (partitions); a slab with a thin wall across its top face; the pieces before
// and after the cut, by grid-cell share.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <unordered_map>

#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/scenes.hpp"
#include "common/configs.hpp"
#include "interface_checks.hpp"

using namespace bolt;
using namespace bolt::interface_checks;

namespace {

    // Pieces against grid-cell shares (one share = cell, face, part, grid cell): how many
    // shares, pieces, and shares split into several pieces.
    void split_counts(const Interface& itf, long& shares, long& pieces, long& split) {
        std::vector<std::array<int, 5>> keys;
        for (const PositionPiece& q : itf.pieces) {
            keys.push_back({q.cell, q.face, q.part, q.iu, q.iv});
        }
        std::sort(keys.begin(), keys.end());
        pieces = static_cast<long>(keys.size());
        shares = 0;
        split = 0;
        for (size_t i = 0; i < keys.size();) {
            size_t j = i;
            while (j < keys.size() && keys[j] == keys[i]) {
                ++j;
            }
            shares += 1;
            split += (j - i > 1) ? 1 : 0;
            i = j;
        }
    }

    // A slab with a thin wall standing across its top face: grid cells the wall crosses are
    // split into a piece on each side; no value of G links the floor on one side with the
    // wall's face on the other (only the wall's top sees both), and no piece lies on both.
    int partition(int n) {
        Scene s;
        s.name = "partition";
        s.regions.push_back(configs::span("floor", {0, -0.2, 0}, {4, 0, 4}));
        s.regions.push_back(configs::span("wall", {1.95, 0, 0}, {2.05, 1, 4}));
        const Interface itf = build_interface(s, n, 2);
        const PlaneCoords top = itf.plane(0, 3);  // the floor's +y face
        // The side of a floor piece: -1 left of the wall, +1 right, 0 both or neither.
        auto side = [&](int pid) {
            const PositionPiece& q = itf.pieces[pid];
            bool left = false, right = false;
            for (const Polygon& poly : q.polygons) {
                for (const Vec2 v : poly) {
                    const Real x = top.point(v).x;
                    left = left || x < 1.95 - numerics().check_partition_side;
                    right = right || x > 2.05 + numerics().check_partition_side;
                }
            }
            return left && right ? 0 : left ? -1 : right ? 1 : 2;
        };
        long shares, pieces, split;
        split_counts(itf, shares, pieces, split);
        int both = 0;
        int shown = -1;
        for (int pid = 0; pid < static_cast<int>(itf.pieces.size()); ++pid) {
            const PositionPiece& q = itf.pieces[pid];
            if (q.cell == 0 && q.face == 3) {
                both += side(pid) == 0 ? 1 : 0;
                const auto& here = itf.grid[itf.face_index(0, 3)][q.iu + itf.face_nu[3] * q.iv];
                if (shown < 0 && here.size() > 1 && !itf.parts[q.part].shared) {
                    shown = pid;
                }
            }
        }
        if (shown >= 0) {
            const PositionPiece& q = itf.pieces[shown];
            std::printf("    a split grid cell (%d, %d) of the floor's top face holds:\n", q.iu,
                        q.iv);
            for (const int pid : itf.grid[itf.face_index(0, 3)][q.iu + itf.face_nu[3] * q.iv]) {
                const PositionPiece& r = itf.pieces[pid];
                std::printf("      piece %d (part %d, %s, area %.4f):", pid, r.part,
                            itf.parts[r.part].shared ? "shared" : "exposed", r.area);
                for (const Polygon& poly : r.polygons) {
                    std::printf(" [");
                    for (const Vec2 v : poly) {
                        const Vec3 x = top.point(v);
                        std::printf(" (%.3f, %.3f)", x.x, x.z);
                    }
                    std::printf(" ]");
                }
                std::printf("\n");
            }
        }
        // G between the floor's top face and the wall's two long faces.
        const EmptyTable g = empty_table(itf, 3);
        int crossing = 0, links = 0;
        for (size_t k = 0; k < g.G.vals.size(); ++k) {
            const int a = itf.entry_piece(g.G.cols[k]), b = itf.entry_piece(g.G.rows[k]);
            const PositionPiece& pa = itf.pieces[a];
            const PositionPiece& pb = itf.pieces[b];
            int floor_piece = -1, wall_face = -1;
            if (pa.cell == 0 && pa.face == 3 && pb.cell == 1) {
                floor_piece = a;
                wall_face = pb.face;
            } else if (pb.cell == 0 && pb.face == 3 && pa.cell == 1) {
                floor_piece = b;
                wall_face = pa.face;
            }
            if (floor_piece < 0 || (wall_face != 0 && wall_face != 1)) {
                continue;  // the wall's top or ends see both sides
            }
            links += 1;
            const int want = wall_face == 0 ? -1 : 1;  // face 0 looks to -x, face 1 to +x
            crossing += side(floor_piece) == want ? 0 : 1;
        }
        std::printf("  partition n %d: grid-cell shares %ld, pieces %ld, split %ld; floor "
                    "pieces on both sides %d; G values floor <-> wall faces %d, linking the "
                    "other side %d\n", n, shares, pieces, split, both, links, crossing);
        return (split > 0 ? 0 : 1) + both + crossing;
    }

    // The scene that would have caught the missing cut: on every face a partition touches,
    // no piece has points on both sides of a partition face's plane within the stretch of
    // the partitions' contacts on that plane's line (computed here from the partitions'
    // own regions, not from the interface's cut lines).
    long across_partitions(const Interface& itf) {
        auto partition = [](const std::string& n) {
            return n.rfind("wall_left", 0) == 0 || n.rfind("wall_right", 0) == 0 ||
                   n.rfind("mid_", 0) == 0 || n.rfind("door_wall_", 0) == 0;
        };
        struct Line {
            Vec2 n;
            Real c, lo, hi;
            Vec2 dir, base;
        };
        long bad = 0;
        const int R = static_cast<int>(itf.regions.size());
        for (int c = 0; c < R; ++c) {
            for (int f = 0; f < itf.face_count(c); ++f) {
                const int fi = itf.face_index(c, f);
                const PlaneCoords pc = itf.plane(c, f);
                std::vector<Line> lines;
                for (const int pid : itf.face_parts[fi]) {
                    const Part& pt = itf.parts[pid];
                    if (!pt.shared) {
                        continue;
                    }
                    const int other = pt.cell_a == c ? pt.cell_b : pt.cell_a;
                    if (!partition(itf.regions[other].name)) {
                        continue;
                    }
                    const PlaneCoords pa = itf.plane(pt.cell_a, pt.face_a);
                    for (int g = 0; g < itf.face_count(other); ++g) {
                        const RegionFace rg = itf.regions[other].face(g);
                        Vec2 n{dot(pc.eu, rg.normal), dot(pc.ev, rg.normal)};
                        Real cc = dot(pc.origin - rg.origin, rg.normal);
                        const Real len = std::sqrt(dot(n, n));
                        if (len <= numerics().cut_plane_parallel) {
                            continue;
                        }
                        n = (1.0 / len) * n;
                        cc /= len;
                        const Vec2 dir{-n.y, n.x}, base = (-cc) * n;
                        Real lo = INFINITY, hi = -INFINITY;
                        for (const Polygon& poly : pt.region) {
                            for (const Vec2 v0 : poly) {
                                const Vec2 v = pc.coords(pa.point(v0));
                                if (std::fabs(dot(n, v) + cc) <= numerics().cut_on_contact) {
                                    lo = std::min(lo, dot(dir, v - base));
                                    hi = std::max(hi, dot(dir, v - base));
                                }
                            }
                        }
                        if (!(hi - lo > numerics().cut_stretch_length)) {
                            continue;
                        }
                        bool merged = false;
                        for (Line& l : lines) {
                            if (std::fabs(l.n.x - n.x) + std::fabs(l.n.y - n.y) < numerics().cut_same_line &&
                                std::fabs(l.c - cc) < numerics().cut_same_line) {
                                l.lo = std::min(l.lo, lo);
                                l.hi = std::max(l.hi, hi);
                                merged = true;
                            } else if (std::fabs(l.n.x + n.x) + std::fabs(l.n.y + n.y) < numerics().cut_same_line &&
                                       std::fabs(l.c + cc) < numerics().cut_same_line) {
                                l.lo = std::min(l.lo, -hi);
                                l.hi = std::max(l.hi, -lo);
                                merged = true;
                            }
                        }
                        if (!merged) {
                            lines.push_back({n, cc, lo, hi, dir, base});
                        }
                    }
                }
                for (const PositionPiece& p : itf.pieces) {
                    if (p.cell != c || p.face != f) {
                        continue;
                    }
                    bool both = false;
                    for (const Line& l : lines) {
                        for (const Polygon& poly : p.polygons) {
                            const Polygon q =
                                clip(clip(poly, HalfPlane{l.dir, l.base + l.lo * l.dir}),
                                     HalfPlane{-1.0 * l.dir, l.base + l.hi * l.dir});
                            if (q.empty()) {
                                continue;
                            }
                            const Real a = area(poly);
                            const Real side = numerics().check_cut_side_area * a;
                            both = both || (area(clip(q, HalfPlane{l.n, l.base})) > side &&
                                            area(clip(q, HalfPlane{-1.0 * l.n, l.base})) > side);
                        }
                    }
                    bad += both ? 1 : 0;
                }
            }
        }
        return bad;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    int failures = 0;
    std::vector<Scene> all = configs::all();
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "big_lamp", "small_lamp",
          "two_lamps", "steps", "slit", "three_rooms", "two_boxes", "enclosure",
          "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
        all.push_back(scene_by_name(name, 4, 4));
    }
    long across = 0;
    for (const Scene& s : all) {
        for (const int n : {8, 16}) {
            const Interface itf = build_interface(s, n, 4);
            long lines = 0;
            const long bad = across_cuts(itf, lines);
            int disconnected = 0;
            for (const PositionPiece& q : itf.pieces) {
                disconnected += components(q.polygons).size() == 1 ? 0 : 1;
            }
            std::printf("  cut: %-13s n %2d: pieces %5zu, cut lines %3ld, pieces across a "
                        "cut line in its stretch %ld, disconnected %d\n",
                        s.name.c_str(), n, itf.pieces.size(), lines, bad, disconnected);
            across += bad + disconnected;
        }
    }
    failures += static_cast<int>(across);
    // The scenes that would have caught it.
    for (const char* name : {"two_rooms", "slit", "three_rooms"}) {
        for (const int n : {8, 16}) {
            const Interface itf = build_interface(scene_by_name(name, 4, 4), n, 4);
            const long bad = across_partitions(itf);
            std::printf("  partitions: %-11s n %2d: pieces of the faces they touch with "
                        "points on both sides of a partition's face plane in its stretch: "
                        "%ld\n", name, n, bad);
            failures += static_cast<int>(bad);
        }
    }
    // A piece is one connected component: the configuration that isolates it, and the
    // scenes with walls across other regions' faces.
    for (const int n : {5, 7}) {
        failures += partition(n);
    }
    for (const char* name :
         {"room", "box", "sphere", "two_rooms", "wall_box", "slit", "three_rooms"}) {
        const Scene s = scene_by_name(name, 4, 4);
        for (const int n : {8, 16}) {
            const Interface itf = build_interface(s, n, 2);
            long shares, pieces, split;
            split_counts(itf, shares, pieces, split);
            std::printf("  %-12s n %2d: pieces before (one a grid-cell share) %ld, after %ld; "
                        "grid cells split %ld\n", name, n, shares, pieces, split);
        }
    }
    std::printf("identity failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
