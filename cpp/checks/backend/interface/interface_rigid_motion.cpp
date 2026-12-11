// Check (docs/implementation.md 9, interface): a rigid motion moves nothing. A configuration
// scaled by 10, turned by 37 degrees and moved gives the same pieces (areas scaled), entries
// and hand-over to rounding, vertex by vertex in the canonical form; and the same scene given
// as cells each in its own frame with its own rigid placement gives the scene's pieces and
// hand-over. On the configurations, the scenes, cells with their own counts, regions given by
// planes, the cut scenes and refined grids.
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

    // The same configuration scaled, turned and moved: the same pieces (areas scaled by
    // scale^2), the same entries and the same hand-over, to rounding.
    Real compare_interfaces(const Interface& a, const Interface& b, Real scale) {
        if (a.entry_count() != b.entry_count() || a.pieces.size() != b.pieces.size()) {
            return INFINITY;
        }
        Real worst = 0.0, vertex = 0.0, polys = 0.0;
        long near_ties = 0, vertices = 0;
        for (size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const PositionPiece& q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.iu != q.iu || p.iv != q.iv ||
                !(p.leaf == q.leaf)) {
                return INFINITY;
            }
            // Rounding scales with the grid cell's coordinates, not with a piece that is a small
            // share of its leaf (a thin piece where two cells' grids meet): so the area's
            // difference is held against the leaf's area.
            worst = std::max<Real>(worst, std::fabs(q.area / (scale * scale) - p.area) /
                                              a.leaf_area(static_cast<int>(i)));
            // The canonical form: the same polygons, vertex by vertex (face coordinates).
            if (p.polygons.size() != q.polygons.size()) {
                std::printf("    piece %zu: %zu polygons against %zu\n", i, p.polygons.size(),
                            q.polygons.size());
                return INFINITY;
            }
            const Real scale_st = 1.0 / std::max(a.face_nu[a.face_index(p.cell, p.face)],
                                                   a.face_nv[a.face_index(p.cell, p.face)]);
            for (size_t k = 0; k < p.polygons.size(); ++k) {
                const Polygon& u = p.polygons[k];
                const Polygon& w = q.polygons[k];
                if (u.size() != w.size()) {
                    std::printf("    piece %zu polygon %zu: %zu vertices against %zu\n", i, k,
                                u.size(), w.size());
                    return INFINITY;
                }
                std::vector<Real> keys;
                for (size_t v = 0; v < u.size(); ++v) {
                    vertex = std::max({vertex, std::fabs(u[v].x - w[v].x) / scale_st,
                                       std::fabs(u[v].y - w[v].y) / scale_st});
                    keys.push_back(canonical_key(u[v]));
                    vertices += 1;
                }
                std::sort(keys.begin(), keys.end());
                near_ties += (keys.size() > 1 && keys[1] - keys[0] < numerics().check_start_key_tie * scale_st) ? 1 : 0;
            }
            const PlaneCoords pc = a.plane(p.cell, p.face);
            const Real held = area(p.polygons) * length(pc.eu) * length(pc.ev);
            polys = std::max<Real>(polys, std::fabs(held - p.area) / p.area);
        }
        std::printf("    canonical polygons: %zu pieces, %ld vertices equal one by one, largest "
                    "difference %.2e of the grid cell's side; start-key near ties %ld; "
                    "polygons' area against the piece's %.2e\n",
                    a.pieces.size(), vertices, vertex, near_ties, polys);
        if (!(vertex <= numerics().check_same_values) || near_ties > 0 ||
            !(polys <= numerics().check_piece_area)) {
            return INFINITY;
        }
        const Triplets ha = hand_over(a, 32), hb = hand_over(b, 32);
        if (ha.vals.size() != hb.vals.size()) {
            return INFINITY;
        }
        for (size_t k = 0; k < ha.vals.size(); ++k) {
            if (ha.rows[k] != hb.rows[k] || ha.cols[k] != hb.cols[k]) {
                return INFINITY;
            }
            worst = std::max<Real>(worst, std::fabs(ha.vals[k] - hb.vals[k]));
        }
        return worst;
    }

    Real compare_moved(const Scene& scene, int n, int K,
                         const std::vector<CellCounts>& counts = {},
                         const std::vector<LeafSplit>& splits = {}) {
        const Real scale = 10.0;
        return compare_interfaces(
            build_interface(scene, n, K, counts, splits),
            build_interface(configs::moved(scene, scale, normalize({1.0, 2.0, -0.7}),
                                           37.0 * PI / 180.0, {3.0, -7.0, 11.0}),
                            n, K, counts, splits),
            scale);
    }

    // The same scene given as cells whose regions are each in its own frame and placed by
    // its own rigid placement (configs::placed_cells): the assembly from the placements and
    // the geometry alone gives the same pieces and the same hand-over, to rounding. Returns
    // the worst difference (INFINITY: the structure differs).
    Real compare_placed(const Scene& scene, int n, int K) {
        const std::vector<AssemblyCell> world = assembly_cells(scene, n, K);
        return compare_interfaces(build_interface(world),
                                  build_interface(configs::placed_cells(world)), 1.0);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    Real moved = 0.0;
    for (const Scene& s : configs::all()) {
        const Real m = compare_moved(s, 4, 3);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst piece area (against its leaf's) "
                    "and |hand-over value| difference %.2e\n", s.name.c_str(), m);
        moved = std::max<Real>(moved, m);
    }
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Real m = compare_moved(s, 8, 4);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst piece area (against its leaf's) "
                    "and |hand-over value| difference %.2e\n", name, m);
        moved = std::max<Real>(moved, m);
    }
    // The assembly takes cells, not a scene: every cell its own frame and its own rigid
    // placement gives the scene's pieces and hand-over (boxes, regions of planes and the
    // turned region of wall_box).
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box", "prism", "ramp",
                             "sphere_tight"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Real m = compare_placed(s, 8, 4);
        std::printf("  %-14s each cell in its own frame and placed: worst difference %.2e\n",
                    name, m);
        moved = std::max<Real>(moved, m);
    }
    for (const Scene& s : configs::all()) {
        const Real m = compare_placed(s, 4, 3);
        std::printf("  %-14s each cell in its own frame and placed: worst difference %.2e\n",
                    s.name.c_str(), m);
        moved = std::max<Real>(moved, m);
    }
    // Each cell its own counts.
    {
        struct Mixed {
            const char* scene;
            const char* special;
            CellCounts own, rest;
        };
        const Mixed runs[] = {{"box", "box", {0, 8}, {0, 2}},
                              {"box", "box", {0, 2}, {0, 8}},
                              {"sphere", "sphere", {8, 8}, {16, 4}}};
        for (const Mixed& run : runs) {
            const Scene s = scene_by_name(run.scene, 4, 4);
            std::vector<CellCounts> counts;
            for (const Region& r : s.regions) {
                counts.push_back(r.name == run.special ? run.own : run.rest);
            }
            std::printf("  mixed: scene %s, region %s n %d K %d, the others n %d K %d\n",
                        run.scene, run.special, run.own.n, run.own.K, run.rest.n, run.rest.K);
            const Real m = compare_moved(s, 8, 4, counts);
            std::printf("  %-14s mixed, scaled by 10, turned by 37 degrees, moved: worst "
                        "relative piece area and |hand-over value| difference %.2e\n",
                        run.scene, m);
            moved = std::max<Real>(moved, m);
        }
    }
    // The cut scenes (every configuration and the scenes), moved.
    {
        std::vector<Scene> all = configs::all();
        for (const char* name :
             {"room", "box", "sphere", "two_rooms", "wall_box", "big_lamp", "small_lamp",
              "two_lamps", "steps", "slit", "three_rooms", "two_boxes", "enclosure",
              "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
            all.push_back(scene_by_name(name, 4, 4));
        }
        for (const Scene& s : all) {
            moved = std::max<Real>(moved, compare_moved(s, 8, 4));
        }
    }
    // Regions that are not boxes, moved vertex by vertex.
    for (const char* name : {"sphere_tight", "prism", "ramp"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const Real m = compare_moved(s, 8, 4);
        std::printf("  %-14s scaled by 10, turned by 37 degrees, moved: worst piece area (against its leaf's) "
                    "and |hand-over value| difference %.2e\n", name, m);
        moved = std::max<Real>(moved, m);
    }
    // Refined grids, moved vertex by vertex.
    for (const char* name : {"room", "box", "sphere", "two_rooms", "grid_4", "prism"}) {
        const Scene s = scene_by_name(name, 4, 4);
        const std::vector<LeafSplit> splits = hand_refinement(s, 8, 4);
        const Real m = compare_moved(s, 8, 4, {}, splits);
        std::printf("  leaves: %-10s moved %.2e\n", name, m);
        moved = std::max<Real>(moved, m);
    }
    const bool ok = moved <= numerics().check_same_values;
    std::printf("worst: moved %.3e -> %s\n", moved, ok ? "holds" : "FAILS");
    return ok ? 0 : 1;
}
