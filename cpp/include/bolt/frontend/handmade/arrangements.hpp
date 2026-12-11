// Hand-written ARRANGEMENTS: lists of the hand-written cells (cells.hpp) with their
// placements in the world, and a camera, laid out as the scenes of the same name
// (sizes, albedos, lamp, camera) are, so that the carried walk of carry/ can be held
// against the path tracer's own picture of the scene. A wall or a ceiling that has a
// hole is several boxes about it (a region is convex); a box's surface lies in the face
// that looks into the room.
//   room            six diffuse slabs and a lamp: the ceiling is four boxes about the
//                   lamp's panel, which is a box of its own whose surface reflects
//                   (albedo 0.5) and emits.
//   mirror_wall     the room with a mirror in the back wall, as the scene's.
//   room_rays_only  the room with every slab RAYS_ONLY.
//   room_field_only the room with every slab FIELD_ONLY, given the framework's ray part
//                   of a table (carry/rays_from_field.hpp); the lamp's panel keeps its
//                   rays (it is the one cell that emits).
//   room_point      the room whose lamp's panel is an ordinary ceiling box, with a
//                   point light just under it (an empty space with a point light).
//   room_env        the room with no ceiling under a constant environment (an empty
//                   space with an environment).
//   room_glass      the room with a glass ball (index 1.5) in a box on the floor.
//   room_glossy     the room with a glossy floor (a Lambert part and a narrow lobe).
//   room_fog        the room with a box of isotropic fog (extinction 1.2, albedo 0.8)
//                   on the floor under the lamp.
//   room_product    the room whose left wall is the diffuse slab with a private unknown
//                   and its callbacks (its operator is the plain slab's).
//   room_zero_field the room whose right wall is the slab that gives the field part
//                   only, declared zero: a black wall (the premise is false).
//   room_twice      the room whose two side walls are ONE cell description placed
//                   twice, the second turned half a turn about the vertical axis
//                   (equal cells of the framework's builder are built once).
//   room_moved      room_glass with the ball's cell at a second place (a motion is two
//                   static arrangements).
//   room_mixed_gives walls of the three kinds side by side: BOTH (floor, ceiling, left
//                   wall), RAYS_ONLY (right wall, front wall), FIELD_ONLY (back wall).
//   room_gallery    every hand-written operator at once: the mirror in the back wall,
//                   the glass ball, the glossy floor, the fog box, the product slab as
//                   the left wall, the lamp.
//   slab_point,     one diffuse slab seen from above under a point light, and under a
//   slab_env        constant environment: closed forms exist.
#pragma once

#include <string>
#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/carry/camera.hpp"
#include "bolt/backend/solve/operators.hpp"
#include "bolt/frontend/handmade/cells.hpp"

namespace bolt {

    // The counts of the cells' bins: position grid n, K x K direction squares, and the
    // counts of the framework's builder for the lines through a slab's empty box.
    //
    // For bind() the assembly's counts as well: the lattice of the hand-over's
    // direction part and the q and s of the empty space's table (counts of 1 or more;
    // 0 where bind is not used).
    struct ArrangementCounts {
        int n = 0, K = 0;
        FieldBuildCounts passage;
        int handover_m = 0, table_q = 0, table_s = 0;
    };

    struct Arrangement {
        std::string name;
        std::vector<HandmadeCell> cells;
        CarryCamera camera;

        // The cells, for the carrier (valid while this object lives and is not
        // modified).
        std::vector<const UnifiedCell*> pointers() const;
    };

    // The arrangement of that name (the list above); std::invalid_argument for
    // another.
    Arrangement make_arrangement(const std::string& name, int width, int height,
                                 const ArrangementCounts& counts);

    // An arrangement through the back end's first stages: its cells bound to the
    // assembly's entries (`scene.cell_entries`, cut where cells touch), their field
    // parts expressed or built on them (`operators`), a cell that gives the field part
    // only given the framework's table ray part on those entries.
    struct BoundArrangement {
        std::string name;
        std::vector<UnifiedCell> cells;
        CarryCamera camera;
        AssembledScene scene;
        Operators operators;

        // The cells, for the carrier (valid while this object lives and is not
        // modified).
        std::vector<const UnifiedCell*> pointers() const;
    };

    // Binds an arrangement: assemble, prepare_operators (with counts.passage for the
    // framework's builder), the table's ray parts. The arrangement's cells are moved
    // out: a cell is bound to one set of entries at a time, so bind each arrangement
    // from its own make_arrangement. std::invalid_argument for assembly counts below 1.
    BoundArrangement bind(Arrangement arrangement, const ArrangementCounts& counts);

}  // namespace bolt
