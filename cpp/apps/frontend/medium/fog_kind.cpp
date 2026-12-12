// The medium kind of cell in the room under the lamp, against its references
// (docs/implementation.md 13): the rays-only picture of the arrangement (the room of the
// hand-written cells with a medium cell in place of the box of fog) against the reference
// path tracer's picture of the scene fog with the same medium, by blocks with standard
// errors; with g = 0 also against the hand-written scattering box's picture (the same
// law: within noise); and through the back end's frame (assembly, builder, lamp end,
// solve, differences) and the read at e = 0, the default e = 0.02 and e = inf against
// the rays-only picture, as the same table; at the end the cost of the run by stage.
// Usage: fog_kind WIDTH HEIGHT SAMPLES [key=value ...]
// Keys (every count is an argument; the values not given are printed in the first line):
// sigma, albedo, g (the medium), n, K (the cell's bins), truth (samples of the references),
// lines (the lamp side's lines), events (the cut of the read's paths, 128),
// emax (the read stops at e = 0 only), nofog (1: the room without the medium,
// to see what the room's own bins add to a deviation), tag (the name of the files).
// Writes out/fog_TAG_{carry,control,handmade,e0,e0.02,einf}.{npy,ppm,numerics} and
// out/fog_TAG_sidebyside_*.ppm (reference | picture, one exposure), linear, height x width x 3.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "bolt/backend/carry/carrier.hpp"
#include "bolt/backend/carry/walk.hpp"
#include "bolt/backend/frame/cost.hpp"
#include "bolt/backend/frame/frame.hpp"
#include "bolt/backend/read/compare.hpp"
#include "bolt/backend/read/reader.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/io/npy.hpp"
#include "common/fog_room.hpp"
#include "../../common/arguments.hpp"

using namespace bolt;

namespace {

    Real seconds_since(std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    }

    std::string tidy(Real x) {
        char b[32];
        std::snprintf(b, sizeof b, "%g", x);
        return b;
    }

    // A picture and its errors.
    struct Pic {
        std::vector<Real> mean, error;
    };

    // The rays-only walk of the cells the carrier holds.
    Pic carry(const Carrier& carrier, const CarryCamera& camera, int samples,
              std::uint64_t stream) {
        WalkOptions walk;
        walk.max_events = 128;
        walk.max_steps = 512;
        walk.stream = stream;
        const CarryPicture r = carry_render(carrier, camera, samples, walk);
        std::printf("  the walk: %ld paths, %.2f events and %.2f answers a path, connections %ld "
                    "(blocked %ld), cut by weight %ld, by count %ld, unresolved %ld lines (%.3e weight per path)\n",
                    r.ledger.paths, static_cast<Real>(r.ledger.events) / r.ledger.paths,
                    static_cast<Real>(r.ledger.steps) / r.ledger.paths, r.ledger.connections,
                    r.ledger.blocked, r.ledger.cut_by_weight, r.ledger.cut_by_count,
                    r.ledger.unresolved_lines,
                    (r.ledger.unresolved.x + r.ledger.unresolved.y + r.ledger.unresolved.z) /
                        (3.0 * static_cast<Real>(r.ledger.paths)));
        return {r.mean, r.error};
    }

    // Two pictures side by side: the reference and the picture, one exposure.
    void side_by_side(const std::string& base, int w, int h, const Pic& left,
                      const Pic& right) {
        std::vector<Real> both(static_cast<std::size_t>(3 * 2 * w * h));
        for (int j = 0; j < h; ++j) {
            for (int i = 0; i < w; ++i) {
                for (int c = 0; c < 3; ++c) {
                    const std::size_t src = static_cast<std::size_t>(3 * (j * w + i) + c);
                    both[static_cast<std::size_t>(3 * (j * 2 * w + i) + c)] = left.mean[src];
                    both[static_cast<std::size_t>(3 * (j * 2 * w + w + i) + c)] =
                        right.mean[src];
                }
            }
        }
        write_picture(base, 2 * w, h, both);
    }

    // a against b: the mean's deviation in standard errors, the blocks beyond 3, and the
    // root mean square of a block's relative deviation against what noise alone gives.
    void compare(const char* what, int w, int h, const Pic& a, const Pic& b) {
        const PictureComparison c =
            compare_pictures({w, h, a.mean, a.error}, {w, h, b.mean, b.error}, 8);
        const int block = 8;
        Real sum_sq = 0.0, noise_sq = 0.0, mean_b = 0.0;
        long blocks = 0;
        const auto pixel = [&](const Pic& p, int i, int j, Real* m, Real* e) {
            const std::size_t k = static_cast<std::size_t>(3 * (j * w + i));
            *m = (p.mean[k] + p.mean[k + 1] + p.mean[k + 2]) / 3.0;
            *e = (p.error[k] + p.error[k + 1] + p.error[k + 2]) / 3.0;
        };
        for (int j0 = 0; j0 + block <= h; j0 += block) {
            for (int i0 = 0; i0 + block <= w; i0 += block) {
                Real d = 0.0, v = 0.0, mb = 0.0;
                for (int j = j0; j < j0 + block; ++j) {
                    for (int i = i0; i < i0 + block; ++i) {
                        Real ma, ea, mbb, eb;
                        pixel(a, i, j, &ma, &ea);
                        pixel(b, i, j, &mbb, &eb);
                        d += ma - mbb;
                        v += ea * ea + eb * eb;
                        mb += mbb;
                    }
                }
                const Real n = static_cast<Real>(block * block);
                sum_sq += (d / n) * (d / n);
                noise_sq += v / (n * n);
                mean_b += mb / n;
                blocks += 1;
            }
        }
        mean_b /= static_cast<Real>(blocks);
        const Real rms = std::sqrt(sum_sq / blocks) / mean_b;
        const Real noise = std::sqrt(noise_sq / blocks) / mean_b;
        const Real excess = std::sqrt(std::max<Real>(0.0, sum_sq - noise_sq) / blocks) / mean_b;
        std::printf("  %-44s mean %+.3e (%+.2f se, %+.3f %% of %.5f); blocks 8x8 beyond 3 se: "
                    "%d of %d, worst %.2f; rms block deviation %.3f %% (noise alone %.3f %%, "
                    "excess %.3f %%)\n",
                    what, c.deviation, c.z, 100.0 * c.relative, c.truth_mean, c.beyond3,
                    c.blocks, c.worst, 100.0 * rms, 100.0 * noise, 100.0 * excess);
    }

}  // namespace

static int run(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"WIDTH HEIGHT SAMPLES [key=value ...]", 3, {"K", "albedo", "emax", "events", "g", "lines", "n", "nofog", "sigma", "tag", "truth"}}, &taken)) {
        return 2;
    }
    std::vector<std::string> positional = taken.positional;
    std::map<std::string, std::string> keys = taken.keys;
    if (positional.size() != 3) {
        std::fprintf(stderr, "usage: %s WIDTH HEIGHT SAMPLES [key=value ...]\n", argv[0]);
        return 2;
    }
    const int w = std::atoi(positional[0].c_str()), h = std::atoi(positional[1].c_str());
    const int samples = std::atoi(positional[2].c_str());
    const auto real_key = [&](const char* k, Real fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : static_cast<Real>(std::atof(it->second.c_str()));
    };
    const auto int_key = [&](const char* k, int fallback) {
        const auto it = keys.find(k);
        return it == keys.end() ? fallback : std::atoi(it->second.c_str());
    };
    fog_room::Fog fog;
    fog.sigma = real_key("sigma", fog.sigma);
    const Real albedo = real_key("albedo", fog.albedo.x);
    fog.albedo = {albedo, albedo, albedo};
    fog.g = real_key("g", fog.g);
    ArrangementCounts counts;
    counts.n = int_key("n", 6);
    counts.K = int_key("K", 4);
    counts.passage = {3, 3, 64, 1};
    counts.handover_m = 8;
    counts.table_s = 8;
    const int truth_samples = int_key("truth", 2 * samples);
    const bool with_fog = int_key("nofog", 0) == 0;
    const int read_events = int_key("events", 128);
    const bool e0_only = int_key("emax", 0) != 0;
    const long lines = int_key("lines", 400000);
    const auto tag_it = keys.find("tag");
    const std::string tag = tag_it == keys.end() ? "fog" : tag_it->second;
    const std::string base = std::string(BOLT_OUT_DIR) + "/fog_" + tag;
    std::printf("%sfog sigma %s albedo %s g %s (lobe %s at K %d), room bins n %d K %d, %dx%d, "
                "%d spp, truth %d spp (lines %ld)\n",
                with_fog ? "" : "NO ", tidy(fog.sigma).c_str(), tidy(albedo).c_str(), tidy(fog.g).c_str(),
                MediumCell(fog_room::region(), fog_room::medium(fog)).lobe_is_sharp(counts.K)
                    ? "sharp"
                    : "smooth",
                counts.K, counts.n, counts.K, w, h, samples, truth_samples, lines);

    // The back end's frame on the cells of the room with the medium cell: assemble, bind
    // (the framework's builder for the medium), the lamp end, the solve, the differences.
    auto t0 = std::chrono::steady_clock::now();
    Arrangement arrangement = fog_room::arrangement(fog, w, h, counts, with_fog);
    const CarryCamera camera = arrangement.camera;
    std::vector<UnifiedCell> cells;
    for (HandmadeCell& cell : arrangement.cells) {
        cells.push_back(std::move(cell.cell));
    }
    FrameCounts frame_counts;
    frame_counts.handover_m = counts.handover_m;
    frame_counts.table_s = counts.table_s;
    frame_counts.builder = counts.passage;
    frame_counts.solve.max_rounds = 400;
    LampCounts lamp;
    lamp.lines = lines;
    lamp.direction_side = 8;
    lamp.max_events = 64;
    lamp.max_steps = 4096;
    lamp.stream = 1;
    FrameResult frame = run_frame(std::move(cells), frame_counts, standard_stages(lamp));
    std::printf("the frame (assembly, builder, lamp end, solve of %d rounds, differences): %.1f s\n",
                frame.solution().rounds, frame.seconds);

    // The rays-only picture of the same cells.
    t0 = std::chrono::steady_clock::now();
    const Pic rays = carry(frame.carrier(), camera, samples, 7);
    std::printf("rays-only walk of the medium kind: %.1f s\n", seconds_since(t0));
    write_picture(base + "_carry", w, h, rays.mean);

    // The reference path tracer's picture of the same scene.
    t0 = std::chrono::steady_clock::now();
    const Scene scene = fog_room::scene(fog, w, h, with_fog);
    const Rendering control = render(ControlTracer(scene), scene.camera, truth_samples);
    const Pic control_pic{control.mean, control.error};
    std::printf("the path tracer on the scene fog: %.1f s\n", seconds_since(t0));
    write_picture(base + "_control", w, h, control.mean);
    side_by_side(base + "_sidebyside_control_carry", w, h, control_pic, rays);
    compare("rays-only walk against the path tracer", w, h, rays, control_pic);

    if (with_fog && fog.g == 0.0) {
        // The hand-written scattering box is isotropic (extinction 1.2, albedo 0.8 in its
        // arrangement): the same law only at those numbers.
        if (fog.sigma == 1.2 && albedo == 0.8) {
            t0 = std::chrono::steady_clock::now();
            const BoundArrangement hand = bind(make_arrangement("room_fog", w, h, counts), counts);
            const Pic hand_pic = carry(Carrier(hand.pointers()), hand.camera, truth_samples, 9);
            std::printf("rays-only walk of the hand-written box: %.1f s\n", seconds_since(t0));
            write_picture(base + "_handmade", w, h, hand_pic.mean);
            compare("medium kind against the hand-written box", w, h, rays, hand_pic);
        } else {
            std::printf("  (the hand-written box has sigma 1.2 and albedo 0.8: no comparison)\n");
        }
    }

    // The read at e = 0, the default e = 0.02 and e = inf, each against the rays-only walk.
    ReadInputs inputs;
    inputs.scene = &frame.scene();
    inputs.solution = &frame.solution();
    ReadCost default_read;
    for (const Real e : {Real(0.0), Real(0.02), std::numeric_limits<Real>::infinity()}) {
        if (e0_only && e > 0.0) {
            break;
        }
        ReadOptions options;
        options.e = e;
        options.g = 4;
        options.g_direct = 4;
        options.max_events = read_events;
        options.max_steps = 4 * read_events;
        options.stream = 11;
        t0 = std::chrono::steady_clock::now();
        const Reader reader(frame.carrier(), inputs, options);
        const ReadPicture p = read_render(reader, camera, samples);
        const std::string name = "e" + (std::isinf(e) ? std::string("inf") : tidy(e));
        std::printf("read at e = %s: %.1f s; camera events %ld, lines %ld, reads %ld "
                    "(refused %ld), connections %ld\n",
                    std::isinf(e) ? "inf" : tidy(e).c_str(), seconds_since(t0),
                    p.stats.camera_events, p.stats.lattice_lines, p.stats.reads,
                    p.stats.refused, p.stats.connections);
        if (e == 0.02) {
            default_read.stats = p.stats;
            default_read.primary_lines = static_cast<long>(w) * h * samples;
            default_read.seconds = seconds_since(t0);
        }
        write_picture(base + "_" + name, w, h, p.mean);
        const Pic pic{p.mean, p.error};
        side_by_side(base + "_sidebyside_carry_" + name, w, h, rays, pic);
        compare(("read at e = " + (std::isinf(e) ? std::string("inf") : tidy(e)) +
                 " against the rays-only walk")
                    .c_str(),
                w, h, pic, rays);
    }
    std::printf("\nthe cost of the run by stage (the read at the default e = 0.02):\n");
    print_cost_table(stdout, frame, &default_read);
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 2;
    }
}
