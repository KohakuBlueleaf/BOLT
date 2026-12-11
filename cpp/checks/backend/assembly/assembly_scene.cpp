// Check (docs/implementation.md 3, 3.2, 4, 5.1): the assembled scene of two touching
// hand-written slabs (a floor and a block standing on it, both unified cells with a
// placement): the assembly from the cells' placements and geometry alone fills each
// cell's entries, the global numbering and its maps, the hand-over and the empty space's
// table. Prints the counts of each; holds the bookkeeping that makes the type usable:
// the numbering is a bijection with the cells' own, measures and groups agree, the faces
// no other cell touches are the cell's own plain pieces, the hand-over's columns sum to
// 1 on the shared part, the table's columns plus the sink sum to 1 on the exposed parts.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "bolt/backend/assembly/assemble.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/frontend/handmade/cells.hpp"

using namespace bolt;

namespace {

    int failures = 0;

    bool same_bits(const ConvexSet& a, const ConvexSet& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i].size() != b[i].size()) {
                return false;
            }
            for (std::size_t j = 0; j < a[i].size(); ++j) {
                if (a[i][j].x != b[i][j].x || a[i][j].y != b[i][j].y) {
                    return false;
                }
            }
        }
        return true;
    }

    void expect(bool ok, const char* what) {
        std::printf("  %-70s %s\n", what, ok ? "ok" : "FAILED");
        failures += ok ? 0 : 1;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int n = 4, K = 2, m = 8, q = 4, s = 8;
    // A floor [-2, 2] x [-0.2, 0] x [-2, 2] and a block [-1, 1] x [0, 1] x [-1, 1]
    // standing on it: the block's bottom lies in the floor's top.
    FieldBuildCounts passage;
    std::vector<UnifiedCell> cells;
    HandmadeCell floor_cell = diffuse_slab({2.0, 0.1, 2.0}, n, K, 3, {0.5, 0.5, 0.5},
                                           SlabParts::RAYS_ONLY, passage);
    floor_cell.cell.placement.origin = {0.0, -0.1, 0.0};
    HandmadeCell block_cell = diffuse_slab({1.0, 0.5, 1.0}, n, K, 3, {0.5, 0.5, 0.5},
                                           SlabParts::RAYS_ONLY, passage);
    block_cell.cell.placement.origin = {0.0, 0.5, 0.0};
    cells.push_back(floor_cell.cell);
    cells.push_back(block_cell.cell);
    // The empty space beside them: a cell with no region.
    UnifiedCell empty;
    cells.push_back(empty);

    AssembledScene scene = assemble(cells, m, q, s);
    number_private_unknowns(scene, cells);
    const Interface& itf = scene.faces;
    const EntryNumbering& num = scene.numbering;

    int shared = 0;
    for (const Part& p : itf.parts) {
        shared += p.shared ? 1 : 0;
    }
    std::printf("cells %zu (regions %zu), parts %zu (%d shared), pieces %zu, dropped %zu\n",
                cells.size(), itf.regions.size(), itf.parts.size(), shared, itf.pieces.size(),
                itf.dropped.size());
    for (std::size_t u = 0; u < cells.size(); ++u) {
        const CellEntries& e = scene.cell_entries[u];
        long neighbours = 0;
        for (const std::vector<EntryNeighbour>& nb : e.neighbours) {
            neighbours += static_cast<long>(nb.size());
        }
        std::printf("  cell %zu: pieces %zu, in-entries %d, out-entries %d, neighbour pairs "
                    "%ld, K %d\n",
                    u, e.pieces.size(), e.in_count(), e.out_count(), neighbours,
                    cells[u].geometry.K);
    }
    std::printf("global entries %d (unknowns %d); hand-over %zu values (m %d); table %zu "
                "values (q %d, s %d), sink total %.4f\n",
                num.entry_count, num.unknown_count, scene.handover.vals.size(),
                scene.handover_m, scene.table.G.vals.size(), scene.table.q, scene.table.s,
                [&] {
                    Real total = 0.0;
                    for (const Real v : scene.table.sink) {
                        total += v;
                    }
                    return total;
                }());

    // The numbering: every global entry is one cell's in- or out-entry, once, and the maps
    // agree with the cell's own numbering.
    std::vector<int> seen(num.entry_count, 0);
    bool maps = true, groups = true, measures = true;
    for (std::size_t u = 0; u < cells.size(); ++u) {
        const CellEntries& e = scene.cell_entries[u];
        maps = maps && num.in_global[u].size() == static_cast<std::size_t>(e.in_count()) &&
               num.out_global[u].size() == static_cast<std::size_t>(e.out_count());
        if (!maps) {
            break;
        }
        for (int i = 0; i < e.in_count(); ++i) {
            const int g = num.in_global[u][i];
            seen[g] += 1;
            maps = maps && num.cell_of[g] == static_cast<int>(u) && num.local_of[g] == i &&
                   num.side_of[g] == SIDE_IN;
            measures = measures && e.in_measure[i] == scene.measure(g);
        }
        for (int i = 0; i < e.out_count(); ++i) {
            const int g = num.out_global[u][i];
            seen[g] += 1;
            maps = maps && num.cell_of[g] == static_cast<int>(u) && num.local_of[g] == i &&
                   num.side_of[g] == SIDE_OUT;
            measures = measures && e.out_measure[i] == scene.measure(g);
        }
        const int KK = cells[u].geometry.K * cells[u].geometry.K;
        for (std::size_t p = 0; p < e.pieces.size(); ++p) {
            groups = groups && e.in_group[p].count == KK && e.out_group[p].count == KK &&
                     e.in_group[p].first == static_cast<int>(p) * KK &&
                     e.out_group[p].first == static_cast<int>(p) * KK;
        }
    }
    bool once = true;
    for (const int c : seen) {
        once = once && c == 1;
    }
    expect(maps && once, "the global numbering is a bijection with the cells' own");
    expect(groups, "a group is the K x K squares of one piece, in or out");
    expect(measures, "the cells' measures are the interface's (BIN)");
    expect(num.unknown_count == num.entry_count, "no private unknowns: unknowns are entries");

    // The faces no other cell touches are the cell's own plain pieces: the hand-written
    // entries of the slab, piece by piece.
    {
        const CellEntries& e = scene.cell_entries[0];
        const CellEntries& plain = floor_cell.entries;
        long same = 0, bits = 0, compared = 0;
        Real worst = 0.0;
        for (const EntryPiece& p : e.pieces) {
            if (p.face == 3) {
                continue;  // the touched face
            }
            for (const EntryPiece& r : plain.pieces) {
                if (r.face == p.face && r.iu == p.iu && r.iv == p.iv) {
                    compared += 1;
                    same += p.polygons.size() == 1 && r.polygons.size() == 1 ? 1 : 0;
                    worst = std::max<Real>(worst, std::fabs(p.area - r.area) / r.area);
                    bits += same_bits(p.polygons, r.polygons) && p.area == r.area ? 1 : 0;
                }
            }
        }
        std::printf("  floor's untouched faces: %ld pieces against the hand-written entries, "
                    "worst relative area %.2e, %ld equal bit for bit\n", compared, worst, bits);
        expect(compared > 0 && same == compared && worst <= numerics().check_same_values,
               "untouched faces are the plain slab's pieces");
    }

    // The hand-over: every out-entry of a shared part hands over all its flux.
    {
        std::vector<Real> col(num.entry_count, 0.0);
        for (std::size_t k = 0; k < scene.handover.vals.size(); ++k) {
            col[scene.handover.cols[k]] += scene.handover.vals[k];
        }
        Real worst = 0.0;
        long shared_out = 0;
        for (int e = 0; e < num.entry_count; ++e) {
            if (itf.entry_side(e) == SIDE_OUT && itf.parts[itf.pieces[itf.entry_piece(e)].part].shared) {
                shared_out += 1;
                worst = std::max<Real>(worst, std::fabs(col[e] - 1.0));
            }
        }
        std::printf("  hand-over: %ld shared out-entries, worst |column sum - 1| %.2e\n",
                    shared_out, worst);
        expect(shared_out > 0 && worst <= numerics().check_handover_columns,
               "hand-over columns sum to 1");
    }
    // The table: sum G + sink = 1 on every exposed out-entry (in units of its leaf).
    {
        std::vector<Real> col(num.entry_count, 0.0);
        for (std::size_t k = 0; k < scene.table.G.vals.size(); ++k) {
            col[scene.table.G.cols[k]] += scene.table.G.vals[k];
        }
        Real worst = 0.0;
        long exposed_out = 0;
        for (int e = 0; e < num.entry_count; ++e) {
            const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
            if (itf.entry_side(e) == SIDE_OUT && !itf.parts[p.part].shared) {
                exposed_out += 1;
                worst = std::max<Real>(
                    worst, std::fabs(col[e] + scene.table.sink[e] - 1.0) *
                               std::min<Real>(1.0, p.area / itf.cell_area(itf.entry_piece(e))));
            }
        }
        std::printf("  table: %ld exposed out-entries, worst |sum G + sink - 1| %.2e\n",
                    exposed_out, worst);
        expect(exposed_out > 0 && worst <= numerics().check_table_sum,
               "table columns plus the sink sum to 1");
    }
    // The cell with no region has no entries and no cell in the faces.
    expect(scene.cell_entries[2].pieces.empty() && scene.face_cell_of[2] == -1 &&
               num.in_global[2].empty(),
           "a cell with no region has no entries");
    std::printf("failures %d -> %s\n", failures, failures == 0 ? "holds" : "FAILS");
    return failures == 0 ? 0 : 1;
}
