// The control: path tracing over one list of all surfaces.
// Usage: render_control [--numerics=FILE] [--progress=SECONDS] SCENE WIDTH HEIGHT
// SAMPLES [ROW0 ROW1]  (writes
// out/SCENE_control.{npy,ppm,numerics} and SCENE_control_error.npy). With rows, only the
// band of rows [ROW0, ROW1) of that picture, to out/SCENE_control_rows_ROW0_ROW1.*: the
// pixels' directions are the picture's own (a camera over the band), so bands rendered on
// several machines stack into the picture. While it renders it prints a line every
// SECONDS (30 if not given) to its output: the samples done of the total, the rate over
// the last interval and over the whole run, and the expected end (the whole run's rate
// held), so that a long run's end can be told.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <thread>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // Prints a progress line every `every` seconds until `finished` is set: `done`
    // counts the pixels whose samples are all taken, each of `samples` samples.
    void report_progress(const std::atomic<long>& done,
                         const std::atomic<bool>& finished, long pixels, int samples,
                         Real every) {
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        auto last = start;
        long last_done = 0;
        auto next = start + std::chrono::duration_cast<Clock::duration>(
                                std::chrono::duration<Real>(every));
        const Real total = static_cast<Real>(pixels) * samples;
        while (!finished.load()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const auto now = Clock::now();
            if (finished.load() || now < next) {
                continue;
            }
            next = now + std::chrono::duration_cast<Clock::duration>(
                             std::chrono::duration<Real>(every));
            const long d = done.load();
            const Real elapsed = std::chrono::duration<Real>(now - start).count();
            const Real recent = std::chrono::duration<Real>(now - last).count();
            const Real now_samples = static_cast<Real>(d) * samples;
            const Real rate_recent =
                static_cast<Real>(d - last_done) * samples / recent;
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
                        now_samples, total, 100.0 * now_samples / total, rate_recent,
                        recent, rate_all, elapsed, left, when);
            std::fflush(stdout);
            last = now;
            last_done = d;
        }
    }

}  // namespace

static int run(int argc, char** argv) {
    numerics_from_args(argc, argv);
    // --progress=SECONDS is taken out of the arguments (30 s if not given).
    Real every = 30.0;
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--progress=", 11) == 0) {
            every = std::atof(argv[i] + 11);
        } else {
            argv[kept++] = argv[i];
        }
    }
    argc = kept;
    if ((argc != 5 && argc != 7) || !(every > 0.0)) {
        std::fprintf(stderr,
                     "usage: %s [--numerics=FILE] [--progress=SECONDS] SCENE WIDTH "
                     "HEIGHT SAMPLES [ROW0 ROW1]\n",
                     argv[0]);
        return 2;
    }
    Scene scene = scene_by_name(argv[1], std::atoi(argv[2]), std::atoi(argv[3]));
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
    const ControlTracer tracer(scene);
    std::atomic<long> done{0};
    std::atomic<bool> finished{false};
    const long pixels = static_cast<long>(scene.camera.width) * scene.camera.height;
    std::printf("render: %ld pixels x %d samples = %.0f samples, a line every %.0f s\n",
                pixels, samples, static_cast<Real>(pixels) * samples, every);
    std::fflush(stdout);
    std::thread reporter(report_progress, std::cref(done), std::cref(finished), pixels,
                         samples, every);
    const Rendering r = render(tracer, scene.camera, samples, Direct::NEXT_EVENT, 0,
                               Count::ALL, &done);
    finished.store(true);
    reporter.join();
    const Real secs =
        std::chrono::duration<Real>(std::chrono::steady_clock::now() - t0).count();
    Real mean = 0.0;
    for (Real v : r.mean) {
        mean += v;
    }
    mean /= static_cast<Real>(r.mean.size());
    const std::string base =
        std::string(BOLT_OUT_DIR) + "/" + scene.name + "_control" + rows;
    write_picture(base, r.width, r.height, r.mean);
    write_npy(base + "_error.npy", r.error,
              {static_cast<std::size_t>(r.height), static_cast<std::size_t>(r.width), 3});
    std::printf(
        "control %s %dx%d %d spp: mean pixel %.6f  cut weight per path %.3e  "
        "%.1f s  -> %s.ppm\n",
        scene.name.c_str(), r.width, r.height, samples, mean,
        r.stats.cut / static_cast<Real>(r.stats.paths), secs, base.c_str());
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
