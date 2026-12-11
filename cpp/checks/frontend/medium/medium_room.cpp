// Check: the medium kind of cell in the room under the lamp (docs/implementation.md 13).
// The rays-only walk of the room with the medium cell (the hand-written room with the
// kind in place of the block of fog) against the earlier path tracer's picture of the
// scene fog with the same medium, by blocks of 8 x 8 pixels in standard errors (a
// pixel's three channels are one sample): the mean of the picture within 4 and every
// block within 5 standard errors, on a thin (optical depth 0.2 across the block), the
// default (1.8), a thick (5) and a forward-peaked medium (g = 0.9, a sharp lobe at K =
// 4); with g = 0 also against the hand-written scattering box's picture (the same law).
// Usage: check_medium_room [WIDTH HEIGHT SAMPLES]  (64 36 64).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/earlier/read/control.hpp"
#include "common/fog_room.hpp"

using namespace bolt;

namespace {

    int bad = 0;
    constexpr Real MEAN_BAR = 4.0, BLOCK_BAR = 5.0;

    ArrangementCounts counts() {
        ArrangementCounts c;
        c.n = 6;
        c.K = 4;
        c.passage = {2, 2, 16, 1};
        c.handover_m = 8;
        c.table_q = 4;
        c.table_s = 8;
        return c;
    }

    PictureData carried(Arrangement a, int samples, std::uint64_t stream) {
        const BoundArrangement b = bind(std::move(a), counts());
        const Carrier carrier(b.pointers());
        WalkOptions walk;
        walk.max_events = 128;
        walk.max_steps = 512;
        walk.stream = stream;
        const CarryPicture r = carry_render(carrier, b.camera, samples, walk);
        return {r.width, r.height, r.mean, r.error};
    }

    void judge(const std::string& what, const PictureData& a, const PictureData& b) {
        const PictureComparison c = compare_pictures(a, b, 8);
        const bool ok = std::abs(c.z) <= MEAN_BAR && c.worst <= BLOCK_BAR;
        std::printf("  %-70s mean %+.3e (%+.2f se), blocks beyond 3: %d of %d, worst %.2f  %s\n",
                    what.c_str(), c.deviation, c.z, c.beyond3, c.blocks, c.worst,
                    ok ? "ok" : "FAILED");
        bad += ok ? 0 : 1;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 64, h = argc > 3 ? std::atoi(argv[2]) : 36;
    const int samples = argc > 3 ? std::atoi(argv[3]) : 64;
    struct Case {
        const char* name;
        fog_room::Fog fog;
    };
    const Colour A{0.8, 0.8, 0.8};
    const std::vector<Case> cases = {{"thin (optical depth 0.2 across)", {0.2 / 1.5, A, 0.3}},
                                     {"default (sigma 1.2, g 0.3)", {1.2, A, 0.3}},
                                     {"thick (optical depth 5 across)", {5.0 / 1.5, A, 0.3}},
                                     {"isotropic (g 0)", {1.2, A, 0.0}},
                                     {"forward-peaked (g 0.9, a sharp lobe)", {1.2, A, 0.9}}};
    for (const Case& c : cases) {
        const PictureData kind = carried(fog_room::arrangement(c.fog, w, h, counts()), samples, 7);
        const Scene scene = fog_room::scene(c.fog, w, h);
        const Rendering control = render(ControlTracer(scene), scene.camera, 2 * samples);
        judge(std::string(c.name) + ": medium kind against the path tracer", kind,
              {w, h, control.mean, control.error});
        if (c.fog.g == 0.0) {
            const PictureData hand =
                carried(make_arrangement("room_fog", w, h, counts()), 2 * samples, 9);
            judge(std::string(c.name) + ": medium kind against the hand-written box", kind, hand);
        }
    }
    std::printf("medium_room: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
