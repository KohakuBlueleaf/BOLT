// The reference tracer on NVIDIA OptiX (pathtracer/optix): the control's picture of a scene, the same estimator and the
// same keyed numbers, in single precision on the device.
// Usage: render_control_optix [--numerics=FILE] [--progress=SECONDS] [--device=N] --batch=BASE [--first-sample=N]
//        [--roulette-from=N (default ROULETTE_FROM_DEFAULT, 3)] SCENE WIDTH HEIGHT SAMPLES [cam=...]
// Writes the batch files render_control writes (BASE.npy the mean, BASE_sumsq.npy the sum of the squares of the
// samples, BASE_samples.txt, BASE_cut.txt), so that read_combine adds them. A scene the device side does not read is
// refused with the sentence and the status 3.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "bolt/pathtracer/control.hpp"
#include "bolt/pathtracer/optix/optix_control.hpp"
#include "bolt/scene/named_scenes.hpp"
#include "../common/arguments.hpp"
#include "../common/camera_key.hpp"
#include "../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (!bolt::setup::take_arguments(argc, argv,
                                     {"[--progress=SECONDS] [--device=N] --batch=BASE [--first-sample=N] "
                                      "[--roulette-from=N] SCENE WIDTH HEIGHT SAMPLES [cam=...]",
                                      4,
                                      {"cam"},
                                      {"progress", "device", "batch", "first-sample", "roulette-from"}},
                                     nullptr)) {
        return 2;
    }
    std::string batch_base;
    int first_sample = 0, device = 0, roulette_from = ROULETTE_FROM_DEFAULT;
    double progress = 30.0;
    int kept = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--batch=", 8) == 0) {
            batch_base = argv[i] + 8;
        } else if (std::strncmp(argv[i], "--first-sample=", 15) == 0) {
            first_sample = std::atoi(argv[i] + 15);
        } else if (std::strncmp(argv[i], "--roulette-from=", 16) == 0) {
            roulette_from = std::atoi(argv[i] + 16);
        } else if (std::strncmp(argv[i], "--device=", 9) == 0) {
            device = std::atoi(argv[i] + 9);
        } else if (std::strncmp(argv[i], "--progress=", 11) == 0) {
            progress = std::atof(argv[i] + 11);
        } else {
            argv[kept++] = argv[i];
        }
    }
    argc = kept;
    const std::string camera_key = take_camera_key(argc, argv);
    if (argc != 5 || batch_base.empty()) {
        std::fprintf(stderr,
                     "usage: %s [--numerics=FILE] [--progress=SECONDS] [--device=N] --batch=BASE [--first-sample=N] "
                     "SCENE WIDTH HEIGHT SAMPLES\n",
                     argv[0]);
        return 2;
    }
    const int width = std::atoi(argv[2]), height = std::atoi(argv[3]), samples = std::atoi(argv[4]);
    Scene scene = load_scene(argv[1], width, height);
    if (!camera_key.empty()) {
        apply_camera_key(scene, camera_key, width, height);
    }
    const auto t0 = std::chrono::steady_clock::now();
    OptixControl tracer(scene, device);
    tracer.set_roulette_from(roulette_from);
    const double built = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("render: %d x %d pixels x %d samples on device %d, the device scene built in %.1f s\n", width, height,
                samples, device, built);
    std::fflush(stdout);
    // The launches, with a line every `progress` seconds.
    int done = 0;
    auto last = std::chrono::steady_clock::now();
    while (done < samples) {
        const int chunk = std::min(samples - done, std::max(1, done == 0 ? 1 : done));
        tracer.render(first_sample + done, chunk, std::min(2.0, progress));
        done += chunk;
        const auto now = std::chrono::steady_clock::now();
        if (std::chrono::duration<double>(now - last).count() >= progress) {
            const OptixSums s = tracer.sums();
            std::printf("progress: %d of %d samples, %.1f s of launches, %.4g pixel-samples/s\n", done, samples,
                        s.seconds, static_cast<double>(width) * height * done / s.seconds);
            std::fflush(stdout);
            last = now;
        }
    }
    const OptixSums s = tracer.sums();
    const std::size_t count = s.sum.size();
    std::vector<double> mean(count), sumsq = s.sumsq;
    double mean_all = 0.0, error_all = 0.0;
    for (std::size_t k = 0; k < count; ++k) {
        mean[k] = s.sum[k] / static_cast<double>(samples);
        mean_all += mean[k];
        const double n = static_cast<double>(samples);
        const double var = samples > 1 ? std::max(0.0, s.sumsq[k] - n * mean[k] * mean[k]) / (n - 1.0) : 0.0;
        error_all += std::sqrt(var / n);
    }
    mean_all /= static_cast<double>(count);
    error_all /= static_cast<double>(count);
    const std::vector<std::size_t> shape{static_cast<std::size_t>(height), static_cast<std::size_t>(width), 3};
    write_npy(batch_base + ".npy", mean, shape);
    write_npy(batch_base + "_sumsq.npy", sumsq, shape);
    std::ofstream(batch_base + "_samples.txt") << samples << "\n";
    std::ofstream(batch_base + "_roulette.txt") << roulette_from << "\n";
    std::ofstream(batch_base + "_cut.txt") << std::setprecision(17) << s.cut << " " << s.paths << "\n";
    std::printf("batch %s: %d samples from sample %d; %.1f s, %.4g pixel-samples a second; mean %.6g, mean standard "
                "error by pixel %.4g of it "
                "(a sample: %.4g)\n",
                batch_base.c_str(), samples, first_sample, s.seconds,
                static_cast<double>(width) * height * samples / s.seconds, mean_all,
                mean_all > 0.0 ? error_all / mean_all : 0.0,
                mean_all > 0.0 ? error_all / mean_all * std::sqrt(static_cast<double>(samples)) : 0.0);
    std::printf("batch cut: %.3e of the camera weight absorbed by the stop of the sharp chains (%.6g over %llu paths); "
                "dropped branches' weight "
                "%.3e; segments a sample %.2f\n",
                s.paths > 0 ? s.cut / static_cast<double>(s.paths) : 0.0, s.cut, s.paths,
                s.paths > 0 ? s.dropped / static_cast<double>(s.paths) : 0.0,
                s.paths > 0 ? static_cast<double>(s.segments) / static_cast<double>(s.paths) : 0.0);
    std::printf(
        "steady: %.4g segments a second over %.3f s of the launches after the first (all: %.4g a second over %.3f s)\n",
        s.steady_seconds > 0.0 ? static_cast<double>(s.steady_segments) / s.steady_seconds : 0.0, s.steady_seconds,
        s.seconds > 0.0 ? static_cast<double>(s.segments) / s.seconds : 0.0, s.seconds);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
