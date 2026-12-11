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
//   slab_point,     one diffuse slab seen from above under a point light, and under a
//   slab_env        constant environment: closed forms exist.
#pragma once

#include <string>
#include <vector>

#include "bolt/backend/carry/camera.hpp"
#include "bolt/frontend/handmade/cells.hpp"

namespace bolt {

    // The counts of the cells' bins: position grid n, K x K direction squares, and the
    // counts of the framework's builder for the lines through a slab's empty box.
    struct ArrangementCounts {
        int n = 0, K = 0;
        FieldBuildCounts passage;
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

}  // namespace bolt
