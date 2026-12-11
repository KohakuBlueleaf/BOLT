// The scenes of solve_truth (apps/backend/lamp/solve_truth.cpp): how a scene becomes the
// unified cells the program runs. A kind's worker adds its scenes HERE, one entry in
// extra_scenes(): a name and a function from the run's counts to the cells (the cells in
// the order the carrier takes them, the empty space where the scene has one, bound later by
// the frame). The scene's lamp is whatever the cells' sources are.
#pragma once

#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bolt/unified/unified_cell.hpp"
#include "frontend/kinds_solve_scenes.hpp"
#include "common/fog_room.hpp"
#include "common/triangle_scenes.hpp"
#include "bolt/frontend/triangles/scene_unified.hpp"

namespace solve_truth {

    using bolt::UnifiedCell;

    // The run's counts a scene may use (the cells' bins n and K, the builder's lp and ld,
    // the assembly's, the walks' cuts: 0 = the scene's own, the stream).
    struct SceneCounts {
        int n = 8, K = 4, lp = 3, ld = 6, hm = 8, q = 4, s = 8, events = 0, steps = 0;
        unsigned long long stream = 11;
    };

    struct MadeScene {
        std::vector<UnifiedCell> cells;
        // How many of the cells are the scene's regions (for the printout only).
        std::size_t regions = 0;
        // The walks' cuts of the scene (0: the program's default of 64 events).
        int events = 0;
        std::string note;
    };

    using SceneMaker = std::function<MadeScene(const SceneCounts&)>;

    // The scenes a kind's worker adds, by name. The program tries these first, then the names
    // of scene/scenes.hpp and of the kit (the triangle kind), then, with arrangement=1, the
    // hand-written arrangements. Example (one line):
    //   {"my_room", [](const SceneCounts& c) { MadeScene m; m.cells = my_cells(c.n, c.K); return m; }},
    // The fog room (frontend/medium): the hand-written room with a block of medium under the
    // lamp, by the medium's extinction, albedo 0.8 and mean cosine g.
    inline SceneMaker fog_room_scene(bolt::Real sigma, bolt::Real g) {
        return [sigma, g](const SceneCounts& c) {
            MadeScene m;
            m.cells = fog_room::cells({sigma, {0.8, 0.8, 0.8}, g}, c.n, c.K, c.lp, c.ld, c.stream);
            m.note = "the fog room: sigma " + std::to_string(sigma) + ", g " + std::to_string(g);
            return m;
        };
    }

    // The fog room with the room's bins and the fog's bins different (0: the run's).
    inline SceneMaker fog_room_scene_k(bolt::Real sigma, bolt::Real g, int room_K, int fog_K) {
        return [sigma, g, room_K, fog_K](const SceneCounts& c) {
            MadeScene m;
            m.cells = fog_room::cells({sigma, {0.8, 0.8, 0.8}, g}, c.n, room_K > 0 ? room_K : c.K, c.lp,
                                      c.ld, c.stream, 0, fog_K > 0 ? fog_K : c.K);
            m.note = "the fog room, room K " + std::to_string(room_K) + ", fog K " + std::to_string(fog_K);
            return m;
        };
    }

    inline std::vector<std::pair<std::string, SceneMaker>> extra_scenes() {
        std::vector<std::pair<std::string, SceneMaker>> list;
        // The front end's kinds (checks/frontend/kinds_solve_scenes.hpp): the empty space with
        // each source, the table, the emitter, the analytic plane and spheres.
        for (const std::string& name : kinds_solve::names()) {
            list.push_back({name, [name](const SceneCounts& c) {
                                kinds_solve::Counts k;
                                k.n = c.n, k.K = c.K, k.lp = c.lp, k.ld = c.ld, k.hm = c.hm;
                                k.q = c.q, k.s = c.s, k.stream = c.stream;
                                MadeScene m;
                                m.cells = kinds_solve::scene(name, k);
                                m.regions = m.cells.size() - 1;
                                return m;
                            }});
        }
        // The fog room (checks/common/fog_room.hpp): the medium kind under the lamp.
        for (auto& e : std::vector<std::pair<std::string, SceneMaker>>{{"fog_g0", fog_room_scene(1.2, 0.0)},
                {"fog_g03", fog_room_scene(1.2, 0.3)},
                {"fog_fwd05", fog_room_scene(1.2, 0.5)},
                {"fog_back05", fog_room_scene(1.2, -0.5)},
                {"fog_fwd08", fog_room_scene(1.2, 0.8)},
                {"fog_back08", fog_room_scene(1.2, -0.8)},
                {"fog_thin", fog_room_scene(0.2 / 1.5, 0.3)},
                {"fog_thick", fog_room_scene(5.0 / 1.5, 0.3)},
                {"fogk_back05_f16", fog_room_scene_k(1.2, -0.5, 0, 16)},
                {"fogk_back05_r16", fog_room_scene_k(1.2, -0.5, 16, 0)},
                {"fogk_thin_f16", fog_room_scene_k(0.2 / 1.5, 0.3, 0, 16)},
                {"fogk_thin_r16", fog_room_scene_k(0.2 / 1.5, 0.3, 16, 0)}}) {
            list.push_back(std::move(e));
        }
        // The triangle kind's own scenes (checks/common/triangle_scenes.hpp): partly covered
        // screens, clear-coated balls.
        for (const std::string& name : triangle_scenes::names()) {
            list.push_back({name, [name](const SceneCounts& c) {
                                const auto scene = std::make_shared<const bolt::Scene>(
                                    triangle_scenes::make(name, 64, 36));
                                bolt::UnifiedScene u = bolt::unified_scene(scene, c.n, c.K);
                                MadeScene m;
                                m.cells = std::move(u.cells);
                                m.regions = m.cells.size() - 1;
                                m.events = bolt::walk_cut(bolt::largest_albedo(*scene));
                                return m;
                            }});
        }
        return list;
    }

}  // namespace solve_truth
