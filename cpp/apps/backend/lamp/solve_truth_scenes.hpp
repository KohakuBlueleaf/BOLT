// The scenes of solve_truth (apps/backend/lamp/solve_truth.cpp): how a scene becomes the
// unified cells the program runs. A kind's worker adds its scenes HERE, one entry in
// extra_scenes(): a name and a function from the run's counts to the cells (the cells in
// the order the carrier takes them, the empty space where the scene has one, bound later by
// the frame). The scene's lamp is whatever the cells' sources are.
#pragma once

#include <cmath>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include "bolt/unified/unified_cell.hpp"
#include "frontend/kinds_solve_scenes.hpp"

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
        return list;
    }

}  // namespace solve_truth
