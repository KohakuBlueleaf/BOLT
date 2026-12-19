// The control: path tracing over one list of all surfaces.
// Usage: render_control [--numerics=FILE] [--progress=SECONDS] SCENE WIDTH HEIGHT
// SAMPLES [ROW0 ROW1]  (writes
// out/SCENE_control.{npy,ppm,numerics} and SCENE_control_error.npy). With rows, only the
// band of rows [ROW0, ROW1) of that picture, to out/SCENE_control_rows_ROW0_ROW1.*: the
// pixels' directions are the picture's own (a camera over the band), so bands rendered on
// several machines stack into the picture. While it renders it prints a line every
// SECONDS (30 if not given) to its output: the samples done of the total, the rate over
// the last interval and over the whole run, and the expected end (the whole run's rate
// held), so that a long run's end can be told. SCENE is any name (the scenes', the kit's, the toys') or
// a glTF path; `cam=ex,ey,ez,tx,ty,tz,fov[,v]` sets the camera as read_scene's key does.
// --roulette-from=N (default ROULETTE_FROM_DEFAULT, 3: the measured table's choice): the first N events of a path never
// end by the roulette (docs/implementation.md 7); the batch writes N to BASE_roulette.txt. --events=N (default
// EVENTS_DEFAULT, 0: no cap) ends the walk after N surface vertices (1: the emission seen and the direct light at
// the first one; 2: one bounce more; the batch writes N to BASE_events.txt). A BATCH of a reference:
// --batch=BASE (the picture's files BASE.npy (the mean), BASE_sumsq.npy (a channel's sum of squares of the samples) and
// BASE_samples.txt, the batch format read_combine adds up) and --first-sample=N (the number of the first sample:
// batches with other first samples are independent); the progress line also gives the pixel-samples a second.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <vector>
#include <ctime>
#include <string>
#include <thread>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/camera_key.hpp"
#include "../common/arguments.hpp"
#include "../common/entry.hpp"

using namespace bolt;

namespace {

    // Prints a progress line every `every` seconds until `finished` is set: `done`
    // counts the pixels whose samples are all taken, each of `samples` samples.
    void report_progress(const std::atomic<long>& done, const std::atomic<bool>& finished, long pixels, int samples,
                         Real every) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto last = start;
        long last_done = 0;
        auto next = start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<Real>(every));
        const Real total = static_cast<Real>(pixels) * samples;
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const auto now = Clock::now();
            if (finished.load() || now < next) {
                continue;
            }
            next = now + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<Real>(every));
            const long d = done.load();
            const Real elapsed = std::chrono::duration<Real>(now - start).count();
            const Real recent = std::chrono::duration<Real>(now - last).count();
            const Real now_samples = static_cast<Real>(d) * samples;
            const Real rate_recent = static_cast<Real>(d - last_done) * samples / recent;
            const Real rate_all = now_samples / elapsed;
            const Real left = rate_all > 0.0 ? (total - now_samples) / rate_all : 0.0;
            const std::time_t end = std::time(nullptr) + static_cast<std::time_t>(left);
            char when[32] = "unknown";
            if (rate_all > 0.0) {
                std::strftime(when, sizeof when, "%H:%M:%S", std::localtime(&end));
            }
            std::printf("progress: %.0f of %.0f samples (%.1f %%), %.4g samples/s over "
                        "the last %.0f s, %.4g over the run, %.0f s elapsed, expected "
                        "end in %.0f s at %s\n",
                        now_samples, total, 100.0 * now_samples / total, rate_recent, recent, rate_all, elapsed, left,
                        when);
            std::fflush(stdout);
            last = now;
            last_done = d;
        }
    }

}  // namespace

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(
            argc, argv,
            {"[--progress=SECONDS] [--batch=BASE] [--events=N] [--first-sample=N] [--roulette-from=N] SCENE WIDTH "
             "HEIGHT SAMPLES [ROW0 ROW1] [cam=...]",
             6,
             {"cam"},
             {"progress", "batch", "events", "first-sample", "roulette-from"}},
            nullptr)) {
        return 2;
    }
    // --progress=SECONDS is taken out of the arguments (30 s if not given).
    Real every = 30.0;
    int kept = 1;
    std::string batch_base;
    int first_sample = 0, cut_events = EVENTS_DEFAULT, roulette_from = ROULETTE_FROM_DEFAULT;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--progress=", 11) == 0) {
            every = std::atof(argv[i] + 11);
        } else if (std::strncmp(argv[i], "--batch=", 8) == 0) {
            batch_base = argv[i] + 8;
        } else if (std::strncmp(argv[i], "--events=", 9) == 0) {
            cut_events = std::atoi(argv[i] + 9);
        } else if (std::strncmp(argv[i], "--roulette-from=", 16) == 0) {
            roulette_from = std::atoi(argv[i] + 16);
        } else if (std::strncmp(argv[i], "--first-sample=", 15) == 0) {
            first_sample = std::atoi(argv[i] + 15);
        } else {
            argv[kept++] = argv[i];
        }
    }
    argc = kept;
    const std::string camera_key = take_camera_key(argc, argv);
    if ((argc != 5 && argc != 7) || !(every > 0.0)) {
        std::fprintf(stderr,
                     "usage: %s [--numerics=FILE] [--progress=SECONDS] SCENE WIDTH "
                     "HEIGHT SAMPLES [ROW0 ROW1]\n",
                     argv[0]);
        return 2;
    }
    Scene scene = load_scene(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
    if (!camera_key.empty()) {
        apply_camera_key(scene, camera_key, std::atoi(argv[2]), std::atoi(argv[3]));
    }
    std::string rows;
    if (argc == 7) {
        const int r0 = std::atoi(argv[5]), r1 = std::atoi(argv[6]);
        if (!(0 <= r0 && r0 < r1 && r1 <= scene.camera.height)) {
            std::fprintf(stderr, "rows must satisfy 0 <= ROW0 < ROW1 <= HEIGHT\n");
            return 2;
        }
        // The band's camera: the rows' centre as the forward direction (not unit: the
        // pixels' directions are normalised), the half-height of the band.
        Camera& c = scene.camera;
        const Real full = static_cast<Real>(c.height);
        const Real centre = c.tan_half_y * ((r0 + r1) / full - Real(1));
        c.forward = c.forward - centre * c.up;
        c.tan_half_y = c.tan_half_y * static_cast<Real>(r1 - r0) / full;
        c.height = r1 - r0;
        rows = "_rows_" + std::to_string(r0) + "_" + std::to_string(r1);
    }
    const int samples = std::atoi(argv[4]);
    const auto t0 = std::chrono::steady_clock::now();
    ControlTracer tracer(scene);
    tracer.set_roulette_from(roulette_from);
    std::atomic<long> done{0};
    std::atomic<bool> finished{false};
    const long pixels = static_cast<long>(scene.camera.width) * scene.camera.height;
    std::printf("render: %ld pixels x %d samples = %.0f samples, a line every %.0f s\n", pixels, samples,
                static_cast<Real>(pixels) * samples, every);
    std::fflush(stdout);
    std::thread reporter(report_progress, std::cref(done), std::cref(finished), pixels, samples, every);
    const Rendering r =
        render(tracer, scene.camera, samples, Direct::NEXT_EVENT, cut_events, Count::ALL, &done, first_sample);
    finished.store(true);
    reporter.join();
    const Real secs = std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0;
    for (Real v : r.mean) {
        mean += v;
    }
    mean /= static_cast<Real>(r.mean.size());
    const std::vector<std::size_t> shape{static_cast<std::size_t>(r.height), static_cast<std::size_t>(r.width), 3};
    if (!batch_base.empty()) {
        // The batch's files: the mean, the sum of the squares of the samples (from the mean and the
        // standard error of the mean: sq = n m^2 + n (n - 1) e^2) and the count, as read_combine reads them.
        std::vector<Real> sumsq(r.mean.size());
        const Real n = static_cast<Real>(samples);
        for (std::size_t k = 0; k < sumsq.size(); ++k) {
            sumsq[k] = n * r.mean[k] * r.mean[k] + n * (n - 1.0) * r.error[k] * r.error[k];
        }
        write_npy(batch_base + ".npy", r.mean, shape);
        write_npy(batch_base + "_sumsq.npy", sumsq, shape);
        std::ofstream(batch_base + "_samples.txt") << samples << "\n";
        std::ofstream(batch_base + "_roulette.txt") << roulette_from << "\n";
        std::ofstream(batch_base + "_events.txt") << cut_events << "\n";
        // The weight the stop of the sharp chains absorbed (a cut of the walk) and the camera weight it is
        // reckoned against (1 a path): both sums, so batches add.
        std::ofstream(batch_base + "_cut.txt") << std::setprecision(17) << r.stats.cut << " " << r.stats.paths << "\n";
        Real m = 0.0, e = 0.0;
        for (std::size_t k = 0; k < r.mean.size(); ++k) {
            m += r.mean[k];
            e += r.error[k];
        }
        std::printf(
            "batch %s: %d samples from sample %d; %.1f s, %.4g pixel-samples a second; mean %.6g, mean standard error "
            "by pixel %.4g of it (a sample: %.4g)\n",
            batch_base.c_str(), samples, first_sample, secs, static_cast<Real>(pixels) * samples / secs,
            m / static_cast<Real>(r.mean.size()), m > 0.0 ? e / m : 0.0,
            m > 0.0 ? e / m * std::sqrt(static_cast<Real>(samples)) : 0.0);
        std::printf("batch roulette from event %d; batch cut: %.3e of the camera weight absorbed by the stop of the "
                    "sharp chains (%.6g over %ld paths)\n",
                    roulette_from, r.stats.cut / static_cast<Real>(r.stats.paths), r.stats.cut, r.stats.paths);
        return 0;
    }
    const std::string base = std::string(BOLT_OUT_DIR) + "/" + scene.name + "_control" + rows;
    write_picture(base, r.width, r.height, r.mean);
    write_npy(base + "_error.npy", r.error, shape);
    std::printf("control %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
                "%.1f s  -> %s.ppm\n",
                scene.name.c_str(), r.width, r.height, samples, mean, r.stats.cut / static_cast<Real>(r.stats.paths),
                secs, base.c_str());
    return 0;
}

// A scene the path tracer refuses (what it does not read, a rule of the scene's data) ends the
// program with the sentence and the status 2.
int main(int argc, char** argv) {
    return bolt::setup::run_program(run, argc, argv);
}
