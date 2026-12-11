// Check: the medium kind of cell in the room under the lamp (docs/implementation.md 13).
// The rays-only walk of the room with the medium cell (the hand-written room with the
// kind in place of the block of fog) against the earlier path tracer's picture of the
// scene fog with the same medium, by blocks of 8 x 8 pixels in standard errors (a
// pixel's three channels are one sample): the mean of the picture within 4 and every
// block within 5 standard errors, on a thin (optical depth 0.2 across the block), the
// default (1.8), a thick (5) and a forward-peaked medium (g = 0.9, a sharp lobe at K =
// 4); with g = 0 also against the hand-written scattering box's picture (the same law).
// The default, the forward-peaked (g = +0.9) and the backward-peaked (g = -0.9) medium
// also through the whole back end (the frame: assembly, builder, lamp end, solve,
// differences) and the read at e = 0 and 0.02, each against the rays-only walk of the same
// cells, by the same blocks and bars; the bare field (e = inf) holds only the light that
// took a field-law line (the cell's unmixed light is by lines), so its comparison with the
// walk is printed, not judged, and for the smooth medium its deviation falls with the bins.
// Usage: check_medium_room [WIDTH HEIGHT SAMPLES]  (64 36 64).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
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

    // The room with the medium through the frame, read at e = 0, 0.02 and inf, each
    // against the rays-only walk of the same cells (2 x samples).
    // `es` are the e read; the bare field (e = inf) is judged against the noise only where
    // `judge_inf` is set, else its comparison is printed and returned. The cells' bins are n and K.
    PictureComparison through_the_chain(const std::string& name, const fog_room::Fog& fog, int w,
                                        int h, int samples, int n, int K,
                                        const std::vector<Real>& es, bool judge_inf) {
        ArrangementCounts ac = counts();
        ac.n = n;
        ac.K = K;
        PictureComparison bare;
        Arrangement arrangement = fog_room::arrangement(fog, w, h, ac);
        const CarryCamera camera = arrangement.camera;
        std::vector<UnifiedCell> cells;
        for (HandmadeCell& cell : arrangement.cells) {
            cells.push_back(std::move(cell.cell));
        }
        FrameCounts frame_counts;
        frame_counts.handover_m = ac.handover_m;
        frame_counts.table_q = ac.table_q;
        frame_counts.table_s = ac.table_s;
        frame_counts.builder = ac.passage;
        frame_counts.solve.max_rounds = 400;
        LampCounts lamp;
        lamp.lines = 400000;
        lamp.direction_side = 8;
        lamp.max_events = 64;
        lamp.max_steps = 4096;
        lamp.stream = 1;
        FrameResult frame = run_frame(std::move(cells), frame_counts, standard_stages(lamp));
        WalkOptions walk;
        walk.max_events = 128;
        walk.max_steps = 512;
        walk.stream = 7;
        const CarryPicture truth = carry_render(frame.carrier(), camera, 2 * samples, walk);
        const PictureData reference{truth.width, truth.height, truth.mean, truth.error};
        ReadInputs inputs;
        inputs.scene = &frame.scene();
        inputs.solution = &frame.solution();
        for (const Real e : es) {
            ReadOptions options;
            options.e = e;
            options.g = 4;
            options.g_direct = 4;
            options.max_events = 128;
            options.max_steps = 512;
            options.stream = 11;
            const Reader reader(frame.carrier(), inputs, options);
            const ReadPicture p = read_render(reader, camera, samples);
            const PictureData picture{p.width, p.height, p.mean, p.error};
            const std::string what = name + " (n " + std::to_string(n) + ", K " + std::to_string(K) +
                                     "): read at e = " +
                                     (std::isinf(e) ? std::string("inf") : std::to_string(e).substr(0, 4)) +
                                     " against the rays-only walk";
            if (std::isinf(e) && !judge_inf) {
                bare = compare_pictures(picture, reference, 8);
                std::printf("  %-70s mean %+.3e (%+.2f se, %+.3f %%), blocks beyond 3: %d of %d, worst %.2f\n",
                            what.c_str(), bare.deviation, bare.z, 100.0 * bare.relative,
                            bare.beyond3, bare.blocks, bare.worst);
            } else {
                judge(what, picture, reference);
            }
        }
        return bare;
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
                                     {"forward-peaked (g 0.9, a sharp lobe)", {1.2, A, 0.9}},
                                     {"backward-peaked (g -0.9, a sharp lobe)", {1.2, A, -0.9}}};
    for (const Case& c : cases) {
        const PictureData kind = carried(fog_room::arrangement(c.fog, w, h, counts()), samples, 7);
        const Scene scene = fog_room::scene(c.fog, w, h);
        const Rendering control = render(ControlTracer(scene), scene.camera, 2 * samples);
        judge(std::string(c.name) + ": medium kind against the path tracer", kind,
              {w, h, control.mean, control.error});
        const Real INF = std::numeric_limits<Real>::infinity();
        if (c.fog.sigma == 1.2 && std::abs(c.fog.g) == 0.9) {
            through_the_chain(c.name, c.fog, w, h, samples, 6, 4, {0.0, 0.02, INF}, false);
        } else if (c.fog.sigma == 1.2 && c.fog.g == 0.3) {
            // The bare field of a smooth medium has the bins' own deviation, which falls
            // with the bins' counts: the mean deviation and the worst block fall.
            const PictureComparison coarse =
                through_the_chain(c.name, c.fog, w, h, samples, 3, 2, {INF}, false);
            const PictureComparison fine =
                through_the_chain(c.name, c.fog, w, h, samples, 6, 4, {0.0, 0.02, INF}, false);
            const bool falls = std::abs(fine.relative) < std::abs(coarse.relative) &&
                               fine.worst < coarse.worst;
            std::printf("  %-70s deviation %.3f %% -> %.3f %%, worst block %.2f -> %.2f  %s\n",
                        (std::string(c.name) + ": the bare field's deviation falls with the bins").c_str(),
                        100.0 * coarse.relative, 100.0 * fine.relative, coarse.worst, fine.worst,
                        falls ? "ok" : "FAILED");
            bad += falls ? 0 : 1;
        }
        if (c.fog.g == 0.0) {
            const PictureData hand =
                carried(make_arrangement("room_fog", w, h, counts()), 2 * samples, 9);
            judge(std::string(c.name) + ": medium kind against the hand-written box", kind, hand);
        }
    }
    std::printf("medium_room: %s\n", bad == 0 ? "ok" : "FAILED");
    return bad == 0 ? 0 : 1;
}
