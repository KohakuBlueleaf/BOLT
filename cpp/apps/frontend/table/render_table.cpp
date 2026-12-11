// The table kind in a scene: the handmade room's floor (a diffuse slab) tabulated on
// its own bins into a table cell (no ray part: a camera line that reaches it reads its
// out-field, a lamp line that reaches it lands in its in-entry), the whole chain on
// that room and, beside it, on the handmade room, each read against the rays-only
// truth of the handmade room: the table's deviation is the bins' (it falls with the
// counts n, K).
// Usage: render_table WIDTH HEIGHT [table_only] [key=value ...]
//   n and K are the cells' bins; table_only leaves out the chain on the handmade room.
// Keys: every count of common/chain_run.hpp (the values not given are printed in the
// first line). Writes out/table_room_{table,original}_{truth,e0,edefault,einf}.{npy,
// ppm,numerics} and their _error.npy.
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/table/table_cell.hpp"
#include "common/chain_run.hpp"

using namespace bolt;

namespace {

    // The room's floor: the box [-0.2, 4.2] x [-0.2, 0] x [-0.2, 5.2] (the
    // arrangement's own numbers), a diffuse slab whose top face carries the surface.
    Region floor_region() {
        Region r;
        r.centre = {2.0, -0.1, 2.5};
        r.axis = {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}};
        r.half = {2.2, 0.1, 2.7};
        return r;
    }

    // The room with its floor tabulated, bound with no ray part for the table (bind()
    // would give a cell that gives the field only the framework's table ray part).
    BoundArrangement bind_tabulated(Arrangement a, const ArrangementCounts& counts) {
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

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const chain_run::Options o = chain_run::parse(argc, argv);
    const bool table_only = o.positional.size() == 3 && o.positional[2] == "table_only";
    if (o.positional.size() != 2 && !table_only) {
        std::fprintf(stderr, "usage: %s WIDTH HEIGHT [table_only] [key=value ...]\n",
                     argv[0]);
        return 2;
    }
    const int width = std::atoi(o.positional[0].c_str());
    const int height = std::atoi(o.positional[1].c_str());
    chain_run::print_counts(o);
    const ArrangementCounts counts = chain_run::counts_of(o);
    BoundArrangement original = bind(make_arrangement("room", width, height, counts),
                                     counts);
    const Carrier original_carrier(original.pointers());
    const CarryPicture truth = chain_run::truth_of(original, o);

    std::printf("-- the handmade room\n");
    const chain_run::Solved plain = chain_run::solve_chain(original, original_carrier,
                                                           o);
    chain_run::read_chain(original, original_carrier, plain, truth,
                          "table_room_original", o);

    std::printf("-- the room with its floor a table\n");
    BoundArrangement b = bind_tabulated(make_arrangement("room", width, height, counts),
                                        counts);
    const Carrier carrier(b.pointers());
    const chain_run::Solved solved = chain_run::solve_chain(b, carrier, o);
    {
        // Where the solved light goes to the sink, by cell and face of the out-entry.
        const EntryNumbering& num = b.scene.numbering;
        std::map<std::pair<int, int>, Real> by;
        Real total = 0.0;
        for (int e = 0; e < num.entry_count; ++e) {
            if (num.side_of[static_cast<std::size_t>(e)] != SIDE_OUT) {
                continue;
            }
            const Real x = solved.solution.u[static_cast<std::size_t>(e)].x *
                           b.scene.table.sink[static_cast<std::size_t>(e)];
            const int cell = num.cell_of[static_cast<std::size_t>(e)];
            const int local = num.local_of[static_cast<std::size_t>(e)];
            const CellEntries& ce =
                b.scene.cell_entries[static_cast<std::size_t>(cell)];
            const int piece = ce.out_ref[static_cast<std::size_t>(local)].piece;
            const int face = ce.pieces[static_cast<std::size_t>(piece)].face;
            by[{cell, face}] += x;
            total += x;
        }
        for (const auto& [k, v] : by) {
            if (v > 0.01 * total) {
                std::printf("sink by cell %d face %d: %.1f %% of the sink (red "
                            "channel)\n", k.first,
                            k.second, 100.0 * v / total);
            }
        }
    }
    chain_run::read_chain(b, carrier, solved, truth, "table_room_table", o);
    return 0;
}
