// The lamp end (docs/implementation.md 6): light that has met no surface is carried by
// lines, never by bins. From every emitter a lattice of lines, each walked through the cells
// by the contract to its first surface event, in a cell c, and on by c's own walk until it
// leaves c or is absorbed; its weight is S at the out-entry by which it leaves c.
// S = s^R + M^R H y0 of (CARRY), the source of u = F H u + S.
#pragma once

#include <memory>
#include <vector>

#include "bolt/cells/cell.hpp"
#include "bolt/interface/interface.hpp"

namespace bolt {

    struct LampEnd {
        // The lines' counts: positions an emitter (about lamp_p x lamp_p) by lamp_d x lamp_d
        // directions a position.
        int lamp_p = 0, lamp_d = 0;
        // By out-entry: the flux leaving the cell of the line's first surface event.
        std::vector<Colour> S;
        // The power emitted; carried to the sink before any surface event; absorbed (met
        // from behind, or not reflected) in the first event's cell; cut after MAX_EVENTS
        // events there; leaving that cell where the exit has no entry.
        Colour emitted, sink, absorbed, cut, lost;
        long lines = 0;
    };

    // The lamp end of every emitter of the cells. An emitter's polygon is cut into a fan of
    // triangles; triangle t gets k_t x k_t jittered sub-cells of the unit square by the
    // area-preserving map, k_t = max(1, round(lamp_p sqrt(A_t / A))), A the emitter's area,
    // each point of weight A_t / k_t^2; every point sends lamp_d x lamp_d directions, jittered
    // sub-cells of the square about the emitter's normal (the cell's own sample, uniform in
    // projected solid angle), each carrying Le x weight x pi / lamp_d^2. The numbers are keyed
    // by the emitter's index in its cell, the line and the event. `world_cells` and `cells`
    // are two sets of the same cells (one for the world's walk, one walked here).
    LampEnd lamp_end(const Scene& scene, const Interface& itf,
                     std::vector<std::unique_ptr<Cell>> world_cells,
                     const std::vector<std::unique_ptr<Cell>>& cells, int lamp_p, int lamp_d);

}  // namespace bolt
