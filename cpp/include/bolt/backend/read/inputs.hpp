// What the read is given by the stages before it (docs/implementation.md 7.1): the
// assembled scene (the global numbering and each cell's entries) and the solve's
// solution; the read looks at no other result of the solve.
#pragma once

#include <vector>

#include "bolt/backend/assembly/assembled.hpp"
#include "bolt/backend/pencil/visibility_map.hpp"
#include "bolt/backend/solve/solution.hpp"

namespace bolt {

    // A light's visibility map the lamp end made for the pencil of a source cell (the registry's
    // `product::LIGHT_MAPS`): the source cell and the map, which must outlive the read.
    struct ReadLightMap {
        int cell = -1;
        const PencilMap* map = nullptr;
    };

    class Channels;
    struct AngularField;
    struct AngularProjection;
    struct SplitProjection;
    struct EntryRelation;
    struct ReadInputs {
        const EntryRelation* flight_relation = nullptr;
        // The assembly of the cells the carrier holds, in the same order (the global
        // numbering, the entries of each cell), after prepare_operators has bound every
        // cell to it. It must outlive the read.
        const AssembledScene* scene = nullptr;
        // The solve's product: u, xu (a connected line reads xu: flux over the entry's
        // measure is its mean radiance), d_pos and d_dir by global entry (empty means
        // zero), the cells' named products. It must outlive the read.
        const FieldSolution* solution = nullptr;
        // By global in-entry: the power of never-mixed light that took at least one ray
        // line and landed on it (the lamp side's channels, 6.6); empty: not given. Used
        // only by the short cut of the classical lines read (ReadOptions::skip_ray_only).
        std::vector<Real> never_mixed_landed;
        // By cell: 1 where the cell's source light is in the FIELD carrier (the lamp side says it,
        // 6.6). The read no longer looks at it: the solved field holds all the light and an event the
        // weight is pushed through takes every source's emission term itself (7.1). Kept for the
        // checks that still set it.
        std::vector<char> source_in_field;
        // The lamp end's light maps, in the order it made them (the k-th map of a cell is its
        // k-th declared pencil's); empty: none, every source is connected to.
        std::vector<ReadLightMap> light_maps;
        // The penumbra by the edge's position (7.2): a pencil that declares a width has its hard
        // lit/shadow edge read as a linear ramp of that width; false: the hard maps.
        bool edge = true;
        // The per-patch list of the pencils (7.2): the receiver's triangle is cut into split^2
        // patches, and for each patch and pencil, once, whether the pencil is wholly lit, wholly in
        // shadow or has a change across the patch; only the last is looked up for a point of it.
        // 0: every pencil is looked up for every point.
        int patch_split = 16;
        const AngularField* angular = nullptr;
        const AngularProjection* projection = nullptr;
        const SplitProjection* split = nullptr;
        // Optional borrowed channels of this same frame, with the same lifetime as scene.
        const Channels* channels = nullptr;
    };

}  // namespace bolt
