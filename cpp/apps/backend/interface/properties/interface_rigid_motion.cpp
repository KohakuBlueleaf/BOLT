// Property: a rigid motion moves nothing (docs/implementation.md 9, interface). A configuration scaled by 10, turned
// by 37 degrees and moved has the same pieces (areas scaled), entries and hand-over, vertex by vertex in the
// canonical form; and the same scene given as cells each in its own frame with its own rigid placement has the
// scene's pieces and hand-over. Each line says the configuration, what was measured (the worst differences),
// the theoretical value (0: nothing moves) and the error; nothing is judged.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "../../../common/configs.hpp"
#include "../../../common/entry.hpp"
#include "../../../common/property_line.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/backend/interface/interface.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/scene/regions.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;
using bolt::setup::num;
using bolt::setup::property_line;
using bolt::setup::sci;

namespace {

    // What the comparison of two interfaces of one configuration measured.
    struct Difference {
        bool same_structure = true;
        long pieces = 0, vertices = 0, near_ties = 0;
        std::size_t entries_a = 0, entries_b = 0;
        // Of the pieces' areas (against the grid cell's area), of the vertices (against the grid cell's side),
        // of the polygons' area against the piece's, of the hand-over's values.
        Real area = 0.0, vertex = 0.0, polygons = 0.0, hand_over = 0.0;

        Real worst() const { return std::max({area, vertex, polygons, hand_over}); }
        std::string text() const {
            if (!same_structure) {
                return "the structure differs (entries " + num(static_cast<double>(entries_a)) + " / " +
                       num(static_cast<double>(entries_b)) + ")";
            }
            return "entries " + num(static_cast<double>(entries_a)) + " / " + num(static_cast<double>(entries_b)) +
                   ", pieces " + num(pieces) + ", vertices " + num(vertices) + "; worst piece area difference " +
                   sci(area) + " of its grid cell's area, worst vertex difference " + sci(vertex) +
                   " of the grid cell's side, polygons' area against the piece's " + sci(polygons) +
                   ", hand-over value difference " + sci(hand_over) + ", start-key near ties " + num(near_ties);
        }
        std::string error() const { return same_structure ? sci(worst()) : "the structure differs"; }
    };

    // The same configuration scaled, turned and moved: the same pieces (areas scaled by scale^2), entries and
    // hand-over.
    Difference compare_interfaces(const Interface& a, const Interface& b, Real scale) {
        Difference d;
        d.entries_a = static_cast<std::size_t>(a.entry_count());
        d.entries_b = static_cast<std::size_t>(b.entry_count());
        d.pieces = static_cast<long>(a.pieces.size());
        if (a.entry_count() != b.entry_count() || a.pieces.size() != b.pieces.size()) {
            d.same_structure = false;
            return d;
        }
        for (size_t i = 0; i < a.pieces.size(); ++i) {
            const PositionPiece& p = a.pieces[i];
            const PositionPiece& q = b.pieces[i];
            if (p.cell != q.cell || p.face != q.face || p.iu != q.iu || p.iv != q.iv ||
                p.polygons.size() != q.polygons.size()) {
                d.same_structure = false;
                return d;
            }
            // Rounding scales with the grid cell's coordinates, not with a piece that is a small share of its
            // grid cell: the area's difference is held against the grid cell's area.
            d.area =
                std::max<Real>(d.area, std::fabs(q.area / (scale * scale) - p.area) / a.cell_area(static_cast<int>(i)));
            const Real scale_st =
                1.0 / std::max(a.face_nu[a.face_index(p.cell, p.face)], a.face_nv[a.face_index(p.cell, p.face)]);
            for (size_t k = 0; k < p.polygons.size(); ++k) {
                const Polygon& u = p.polygons[k];
                const Polygon& w = q.polygons[k];
                if (u.size() != w.size()) {
                    d.same_structure = false;
                    return d;
                }
                std::vector<Real> keys;
                for (size_t v = 0; v < u.size(); ++v) {
                    d.vertex = std::max(
                        {d.vertex, std::fabs(u[v].x - w[v].x) / scale_st, std::fabs(u[v].y - w[v].y) / scale_st});
                    keys.push_back(canonical_key(u[v]));
                    d.vertices += 1;
                }
                std::sort(keys.begin(), keys.end());
                d.near_ties +=
                    (keys.size() > 1 && keys[1] - keys[0] < numerics().check_start_key_tie * scale_st) ? 1 : 0;
            }
            const PlaneCoords pc = a.plane(p.cell, p.face);
            const Real held = area(p.polygons) * length(pc.eu) * length(pc.ev);
            d.polygons = std::max<Real>(d.polygons, std::fabs(held - p.area) / p.area);
        }
        const Triplets ha = hand_over(a, 32), hb = hand_over(b, 32);
        if (ha.vals.size() != hb.vals.size()) {
            d.same_structure = false;
            return d;
        }
        for (size_t k = 0; k < ha.vals.size(); ++k) {
            if (ha.rows[k] != hb.rows[k] || ha.cols[k] != hb.cols[k]) {
                d.same_structure = false;
                return d;
            }
            d.hand_over = std::max<Real>(d.hand_over, std::fabs(ha.vals[k] - hb.vals[k]));
        }
        return d;
    }

    const char* const MOTION = "scaled by 10, turned by 37 degrees about (1, 2, -0.7), moved by (3, -7, 11)";
    const char* const STATEMENT_MOVED = "a rigid motion moves nothing: pieces, entries and hand-over";
    const char* const STATEMENT_PLACED =
        "each cell in its own frame with its own rigid placement gives the scene's pieces and hand-over";

    Difference moved_difference(const Scene& scene, int n, int K, const std::vector<CellCounts>& counts = {}) {
        const Real scale = 10.0;
        return compare_interfaces(build_interface(scene, n, K, counts),
                                  build_interface(configs::moved(scene, scale, normalize({1.0, 2.0, -0.7}),
                                                                 37.0 * PI / 180.0, {3.0, -7.0, 11.0}),
                                                  n, K, counts),
                                  scale);
    }

    Difference placed_difference(const Scene& scene, int n, int K) {
        const std::vector<AssemblyCell> world = assembly_cells(scene, n, K);
        return compare_interfaces(build_interface(world), build_interface(configs::placed_cells(world)), 1.0);
    }

    std::string grid(const std::string& scene, int n, int K) {
        return scene + ", n " + std::to_string(n) + " K " + std::to_string(K);
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    for (const Scene& s : configs::all()) {
        const Difference d = moved_difference(s, 4, 3);
        property_line(STATEMENT_MOVED, grid(s.name, 4, 3) + ", " + MOTION, d.text(), "0", d.error());
    }
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Difference d = moved_difference(scene_by_name(name, 4, 4), 8, 4);
        property_line(STATEMENT_MOVED, grid(name, 8, 4) + ", " + MOTION, d.text(), "0", d.error());
    }
    // The assembly takes cells, not a scene: every cell its own frame and its own rigid placement (boxes, regions of
    // planes and the turned region of wall_box).
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box", "prism", "ramp", "sphere_tight"}) {
        const Difference d = placed_difference(scene_by_name(name, 4, 4), 8, 4);
        property_line(STATEMENT_PLACED, grid(name, 8, 4), d.text(), "0", d.error());
    }
    for (const Scene& s : configs::all()) {
        const Difference d = placed_difference(s, 4, 3);
        property_line(STATEMENT_PLACED, grid(s.name, 4, 3), d.text(), "0", d.error());
    }
    // Each cell its own counts.
    struct Mixed {
        const char* scene;
        const char* special;
        CellCounts own, rest;
    };
    const Mixed runs[] = {
        {"box", "box", {0, 8}, {0, 2}}, {"box", "box", {0, 2}, {0, 8}}, {"sphere", "sphere", {8, 8}, {16, 4}}};
    for (const Mixed& run : runs) {
        const Scene s = scene_by_name(run.scene, 4, 4);
        std::vector<CellCounts> counts;
        for (const Region& r : s.regions) {
            counts.push_back(r.name == run.special ? run.own : run.rest);
        }
        const Difference d = moved_difference(s, 8, 4, counts);
        property_line(STATEMENT_MOVED,
                      grid(run.scene, 8, 4) + ", region " + run.special + " n " + std::to_string(run.own.n) + " K " +
                          std::to_string(run.own.K) + ", the others n " + std::to_string(run.rest.n) + " K " +
                          std::to_string(run.rest.K) + ", " + MOTION,
                      d.text(), "0", d.error());
    }
    // The scenes the lines above did not name, moved.
    for (const char* name : {"big_lamp", "small_lamp", "two_lamps", "steps", "slit", "three_rooms", "two_boxes",
                             "enclosure", "emitting_box", "open_sky", "sphere_tight", "prism", "ramp"}) {
        const Difference d = moved_difference(scene_by_name(name, 4, 4), 8, 4);
        property_line(STATEMENT_MOVED, grid(name, 8, 4) + ", " + MOTION, d.text(), "0", d.error());
    }
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
