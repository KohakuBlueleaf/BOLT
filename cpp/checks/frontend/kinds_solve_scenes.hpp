// The scenes of solve_truth for the front end's kinds (empty space, table, emitter,
// analytic): a corner room of hand-written diffuse slabs (floor, back wall, left wall)
// with one thing of a kind in it, no camera. Each scene is a function from the run's
// counts to the unified cells in carrier order, the empty space last (with the sources
// the scene names).
//   kinds_empty_point | _spot | _directional | _constant  the room under that source
//   kinds_table             the floor a table (tabulated from the slab on its own bins)
//                           under a point light
//   kinds_emitter           the room with a half-face emitter box above the floor (the
//                           carrier is the run's key field_sources)
//   kinds_analytic_plane    the floor an analytic Lambert plane, under a point light
//   kinds_analytic_sphere   a Lambert sphere in a box on the floor, under a point light
//   kinds_analytic_mirror   a mirror sphere there; kinds_analytic_glass a glass sphere
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "bolt/frontend/analytic/analytic_cell.hpp"
#include "bolt/frontend/emitter/emitter_cell.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/frontend/table/table_cell.hpp"
#include "frontend/empty/empty_scenes.hpp"

namespace kinds_solve {

    using namespace bolt;

    struct Counts {
        int n = 8, K = 4, lp = 3, ld = 6, hm = 8, q = 4, s = 8;
        unsigned long long stream = 11;
    };

    inline ArrangementCounts arrangement_counts(const Counts& c) {
        ArrangementCounts a;
        a.n = c.n;
        a.K = c.K;
        a.passage = {c.lp, c.ld, 4, c.stream};
        a.handover_m = c.hm;
        a.table_q = c.q;
        a.table_s = c.s;
        return a;
    }

    inline Region box_region(Vec3 lo, Vec3 hi) {
        Region r;
        r.centre = 0.5 * (lo + hi);
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = 0.5 * (hi - lo);
        return r;
    }

    inline constexpr int PLUS_X = 1, PLUS_Y = 3, PLUS_Z = 5, MINUS_Y = 2;
    inline const Vec3 FLOOR_LO{-3.2, -0.2, -3.2}, FLOOR_HI{3.0, 0.0, 3.0};

    // The room's cells: the floor (cell 0), the back wall and the left wall. The floor
    // is
    // given by `floor` (a plain slab when empty).
    inline std::vector<UnifiedCell> room(const Counts& c, UnifiedCell floor) {
        const ArrangementCounts a = arrangement_counts(c);
        std::vector<UnifiedCell> cells;
        cells.push_back(floor.geometry.has_region()
                            ? std::move(floor)
                            : empty_check::slab(FLOOR_LO, FLOOR_HI, PLUS_Y,
                                                empty_check::FLOOR_RHO, a).cell);
        cells.push_back(empty_check::slab({-3.0, 0.0, -3.2}, {3.0, 2.5, -3.0}, PLUS_Z,
                                          empty_check::WALL_RHO, a).cell);
        cells.push_back(empty_check::slab({-3.2, 0.0, -3.2}, {-3.0, 2.5, 3.0}, PLUS_X,
                                          empty_check::WALL_RHO, a).cell);
        return cells;
    }

    // The scene with `space` as its empty space (last).
    template <class Maker>
    auto scene_of(const Counts& c, const EmptySpace& space, Maker extra) {
        std::vector<UnifiedCell> cells = extra(c);
        cells.push_back(space.unified());
        return cells;
    }

    inline UnifiedCell tabulated_floor(const Counts& c) {
        const ArrangementCounts a = arrangement_counts(c);
        const HandmadeCell slab =
            empty_check::slab(FLOOR_LO, FLOOR_HI, PLUS_Y, empty_check::FLOOR_RHO, a);
        const SparseBlock s = summed_table(slab.cell.field);
        std::vector<TableCell::Triplet> triplets;
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            triplets.push_back({s.rows[k], s.cols[k], s.vals[k]});
        }
        return TableCell::from_triplets(box_region(FLOOR_LO, FLOOR_HI), c.n, c.K,
                                        triplets)
            .unified();
    }

    inline UnifiedCell analytic_floor(const Counts& c) {
        PlaneSurface s;
        s.in_face = PLUS_Y;
        s.material = Material{};
        s.material.rho = empty_check::FLOOR_RHO;
        return AnalyticCell::plane(box_region(FLOOR_LO, FLOOR_HI), c.n, c.K,
                                   s).unified();
    }

    // A sphere of radius 0.5 in the box [-0.3, 0.7] x [0, 1] x [0.8, 1.8] on the floor.
    inline UnifiedCell analytic_sphere(const Counts& c, int law) {
        SphereSurface s;
        s.centre = {0.2, 0.5, 1.3};
        s.radius = 0.5;
        Material m;
        if (law == 0) {
            m.rho = {0.7, 0.6, 0.5};
        } else if (law == 1) {
            m.rho = {0.9, 0.85, 0.8};
            m.mirror = true;
        }
        if (law == 2) {
            s.law = Glass{1.5};
        } else {
            s.law = m;
        }
        return AnalyticCell::sphere(box_region({-0.3, 0.0, 0.8}, {0.7, 1.0, 1.8}), c.n,
                                    c.K, s)
            .unified();
    }

    // The emitter box above the floor (the half of its bottom face emits).
    inline UnifiedCell emitter_box(const Counts& c) {
        const Polygon half = {{0.0, 0.0}, {0.5, 0.0}, {0.5, 1.0}, {0.0, 1.0}};
        return EmitterCell::face(box_region({-0.6, 1.4, -0.6}, {0.6, 1.8, 0.6}), c.n,
                                 c.K,
                                 MINUS_Y, half, {6.0, 5.0, 4.0})
            .unified();
    }

    // The scene `name` (cells in carrier order, the empty space last), or an empty
    // list.
    inline std::vector<UnifiedCell> scene(const std::string& name, const Counts& c) {
        const auto point = [] { return empty_check::make_sources("point"); };
        const auto plain = [&](const std::string& which) {
            return scene_of(c, empty_check::make_sources(which),
                            [](const Counts& k) { return room(k, UnifiedCell{}); });
        };
        if (name == "kinds_empty_point") {
            return plain("point");
        }
        if (name == "kinds_empty_spot") {
            return plain("spot");
        }
        if (name == "kinds_empty_directional") {
            return plain("directional");
        }
        if (name == "kinds_empty_constant") {
            return plain("constant");
        }
        if (name == "kinds_table") {
            return scene_of(c, point(), [](const Counts& k) {
                return room(k, tabulated_floor(k));
            });
        }
        if (name == "kinds_analytic_plane") {
            return scene_of(c, point(), [](const Counts& k) {
                return room(k, analytic_floor(k));
            });
        }
        if (name == "kinds_emitter") {
            return scene_of(c, EmptySpace(empty_check::CENTRE, empty_check::RADIUS),
                            [](const Counts& k) {
                                std::vector<UnifiedCell> cells = room(k, UnifiedCell{});
                                cells.push_back(emitter_box(k));
                                return cells;
                            });
        }
        const int law = name == "kinds_analytic_sphere"   ? 0
                        : name == "kinds_analytic_mirror" ? 1
                        : name == "kinds_analytic_glass"  ? 2
                                                          : -1;
        if (law >= 0) {
            return scene_of(c, point(), [law](const Counts& k) {
                std::vector<UnifiedCell> cells = room(k, UnifiedCell{});
                cells.push_back(analytic_sphere(k, law));
                return cells;
            });
        }
        return {};
    }

    inline const std::vector<std::string>& names() {
        static const std::vector<std::string> n = {
            "kinds_empty_point",    "kinds_empty_spot",    "kinds_empty_directional",
            "kinds_empty_constant", "kinds_table",         "kinds_emitter",
            "kinds_analytic_plane", "kinds_analytic_sphere", "kinds_analytic_mirror",
            "kinds_analytic_glass"};
        return n;
    }

}  // namespace kinds_solve
