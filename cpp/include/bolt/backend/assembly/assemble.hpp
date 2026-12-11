// The faces' assembly (docs/implementation.md 3, 5.1): from the unified cells' placements
// and geometry alone, the AssembledScene. The back end's first stage; it reads nothing of
// a cell but its placement, its region and bins, its K and its blocked sets.
#pragma once

#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/unified/unified_cell.hpp"

namespace bolt {

    // The assembled scene of `cells`. Uses of each cell: `placement`, `geometry` (its
    // faces with their own origin, axes, hand, polygon, grid counts or leaves and blocked
    // set, and its K). A cell with no region (geometry.has_region() false: the empty
    // space) takes no part in the faces and gets no entries. `splits` refine faces' grids
    // further, as for build_interface; `common_pieces` gives a shared part the same pieces on both
    // sides (section 3) and the position hand-over across it is the identity. `handover_m` is the lattice of the direction part
    // of the hand-over, `table_q` and `table_s` the empty space's table's rules; counts
    // given by the run, with no default.
    AssembledScene assemble(const std::vector<UnifiedCell>& cells, int handover_m,
                            int table_q, int table_s,
                            const std::vector<LeafSplit>& splits = {},
                            bool common_pieces = false);

    // The same from cells already in the assembly's own input form (the scene's regions
    // through cells/scene_cells.hpp); every cell has a region.
    AssembledScene assemble(const std::vector<AssemblyCell>& cells, int handover_m,
                            int table_q, int table_s,
                            const std::vector<LeafSplit>& splits = {},
                            bool common_pieces = false);

    // The unified cell in the assembly's own input form: its region carried as faces
    // with their own frames, its placement, its grid counts and leaves, its blocked
    // sets, its K.
    AssemblyCell assembly_cell(const UnifiedCell& cell);

    // Numbers each cell's private unknowns (the `sets` of its field part, expressed on the
    // entries) after the entries: fills numbering.private_first and unknown_count. A cell
    // with no private set has an empty list.
    void number_private_unknowns(AssembledScene& scene, const std::vector<UnifiedCell>& cells);

}  // namespace bolt
