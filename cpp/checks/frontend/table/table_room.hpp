// The handmade room with its floor a table (not part of the kind): the floor's diffuse
// slab tabulated on its own bins into a table cell, bound with no ray part for it.
#pragma once

#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/table/table_cell.hpp"

namespace table_check {

    using namespace bolt;

    // The room's floor: the box [-0.2, 4.2] x [-0.2, 0] x [-0.2, 5.2] (the
    // arrangement's own numbers), a diffuse slab whose top face carries the surface.
    inline Region floor_region() {
        Region r;
        r.centre = {2.0, -0.1, 2.5};
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = {2.2, 0.1, 2.7};
        return r;
    }

    // The room with its floor tabulated, bound with no ray part for the table (bind()
    // would give a cell that gives the field only the framework's table ray part).
    inline BoundArrangement bind_tabulated(Arrangement a,
                                           const ArrangementCounts& counts) {
        const SparseBlock s = summed_table(a.cells[0].cell.field);
        std::vector<TableCell::Triplet> triplets;
        for (std::size_t k = 0; k < s.vals.size(); ++k) {
            triplets.push_back({s.rows[k], s.cols[k], s.vals[k]});
        }
        const TableCell table =
            TableCell::from_triplets(floor_region(), counts.n, counts.K, triplets);
        a.cells[0].cell = table.unified();
        BoundArrangement b;
        b.name = "table_room";
        b.camera = a.camera;
        for (HandmadeCell& h : a.cells) {
            b.cells.push_back(std::move(h.cell));
        }
        b.scene = assemble(b.cells, counts.handover_m, counts.table_q, counts.table_s);
        b.operators = prepare_operators(b.cells, b.scene, counts.passage);
        return b;
    }

}  // namespace table_check
