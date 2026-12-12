// The room of the hand-written arrangements with a block of fog of the medium kind in it
// (a medium box [1.25, 2.75] x [0, 1.5] x [1.75, 3.25] under the lamp), and the scene of
// the reference path tracer with the same medium: what the medium kind's pictures are held
// against. Shared by the check and the programs of frontend/medium.
#pragma once

#include "bolt/frontend/handmade/arrangements.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/medium/medium_cell.hpp"
#include "bolt/scene/scenes.hpp"

namespace fog_room {

    using namespace bolt;

    struct Fog {
        Real sigma = 1.2;
        Colour albedo{0.8, 0.8, 0.8};
        Real g = 0.3;
    };

    inline Region region() {
        return {"fog",
                {2.0, 0.75, 2.5},
                {Vec3{1.0, 0.0, 0.0}, Vec3{0.0, 1.0, 0.0}, Vec3{0.0, 0.0, 1.0}},
                {0.75, 0.75, 0.75}};
    }

    inline Medium medium(const Fog& fog) {
        Medium m;
        m.extinction = fog.sigma;
        m.albedo = fog.albedo;
        m.g = fog.g;
        return m;
    }

    // The arrangement `room` (the hand-written room, its lamp, its camera) and the fog
    // cell as the last cell.
    inline Arrangement arrangement(const Fog& fog, int width, int height,
                                   const ArrangementCounts& counts, bool with_fog = true,
                                   int fog_n = 0, int fog_K = 0) {
        Arrangement a = make_arrangement("room", width, height, counts);
        if (!with_fog) {
            return a;
        }
        HandmadeCell h;
        h.cell = MediumCell(region(), medium(fog))
                     .unified(fog_n > 0 ? fog_n : counts.n, fog_K > 0 ? fog_K : counts.K);
        h.entries = box_entries(h.cell.geometry);
        a.cells.push_back(std::move(h));
        return a;
    }

    // The unified cells of the room with the fog (the cells in the arrangement's order,
    // the fog last), for the programs that take cells: the cells' bins n and K and the
    // builder's lp and ld (the counts of the slabs' own field parts).
    inline std::vector<UnifiedCell> cells(const Fog& fog, int n, int K, int lp, int ld,
                                          unsigned long long stream, int fog_n = 0,
                                          int fog_K = 0) {
        ArrangementCounts counts;
        counts.n = n;
        counts.K = K;
        counts.passage = {lp, ld, 4, stream};
        Arrangement a = arrangement(fog, 8, 8, counts, true, fog_n, fog_K);
        std::vector<UnifiedCell> out;
        for (HandmadeCell& h : a.cells) {
            out.push_back(std::move(h.cell));
        }
        return out;
    }

    // The scene fog of the reference path tracer with the same medium.
    inline Scene scene(const Fog& fog, int width, int height, bool with_fog = true) {
        if (!with_fog) {
            return scene_by_name("room", width, height);
        }
        Scene s = scene_by_name("fog", width, height);
        s.media[0].extinction = fog.sigma;
        s.media[0].albedo = fog.albedo;
        s.media[0].g = fog.g;
        return s;
    }

}  // namespace fog_room
