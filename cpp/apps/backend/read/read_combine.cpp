// The batches of a reference read made apart (read_scene batch=B, read=lines) averaged into one
// reference with its standard error by pixel. Each batch BASE has BASE.npy (the mean of its
// samples), BASE_sumsq.npy (the per-pixel sum of the squares of a sample) and BASE_samples.txt
// (the count of samples); the batches have independent keyed shifts, so their samples are one
// sample of N = the sum of the counts: mean = sum of the batches' sums over N and the variance
// the unbiased one of all the samples.
// Usage: read_combine WIDTH HEIGHT OUT_BASE BATCH_BASE [BATCH_BASE ...]
// Writes OUT_BASE.npy (the mean, linear, height x width x 3), OUT_BASE_error.npy (the standard
// error of the mean) and OUT_BASE_samples.txt.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <string>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/io/npy.hpp"
#include "../../common/arguments.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    bolt::setup::Arguments taken;
    if (!bolt::setup::take_arguments(argc, argv, {"WIDTH HEIGHT OUT_BASE BATCH_BASE [BATCH_BASE ...]", 1000000, {}},
                                     &taken)) {
        return 2;
    }
    const std::vector<std::string>& names = taken.positional;
    if (names.size() < 4) {
        std::fprintf(stderr, "usage: %s WIDTH HEIGHT OUT_BASE BATCH_BASE [BATCH_BASE ...]\n", argv[0]);
        return 2;
    }
    const std::size_t width = static_cast<std::size_t>(std::atoi(names[0].c_str())),
                      height = static_cast<std::size_t>(std::atoi(names[1].c_str()));
    const std::string out = names[2];
    std::vector<Real> sum, sumsq;
    long total = 0;
    // The weight the batches' sharp-chain stops absorbed and the paths it is reckoned against.
    Real cut_sum = 0.0;
    long cut_paths = 0;
    for (std::size_t b = 3; b < names.size(); ++b) {
        const std::vector<Real> mean = read_npy_f8(names[b] + ".npy");
        const std::vector<Real> sq = read_npy_f8(names[b] + "_sumsq.npy");
        long count = 0;
        std::ifstream(names[b] + "_samples.txt") >> count;
        if (count < 1 || sq.size() != mean.size() || (!sum.empty() && sum.size() != mean.size())) {
            std::fprintf(stderr, "batch %s: no sample count, or a picture of another size\n", names[b].c_str());
            return 2;
        }
        if (sum.empty()) {
            sum.assign(mean.size(), 0.0);
            sumsq.assign(mean.size(), 0.0);
        }
        for (std::size_t k = 0; k < mean.size(); ++k) {
            sum[k] += static_cast<Real>(count) * mean[k];
            sumsq[k] += sq[k];
        }
        total += count;
        Real c = 0.0;
        long p = 0;
        if (std::ifstream(names[b] + "_cut.txt") >> c >> p) {
            cut_sum += c;
            cut_paths += p;
        }
    }
    std::vector<Real> mean(sum.size()), error(sum.size());
    const Real n = static_cast<Real>(total);
    for (std::size_t k = 0; k < sum.size(); ++k) {
        mean[k] = sum[k] / n;
        const Real var = total > 1 ? std::max<Real>(0.0, sumsq[k] - n * mean[k] * mean[k]) / (n - 1.0) : Real(0.0);
        error[k] = std::sqrt(var / n);
    }
    if (sum.size() != 3 * width * height) {
        std::fprintf(stderr, "the batches hold %zu values, a %zu x %zu x 3 picture %zu\n", sum.size(), width, height,
                     3 * width * height);
        return 2;
    }
    const std::vector<std::size_t> shape{height, width, 3};
    write_npy(out + ".npy", mean, shape);
    write_npy(out + "_error.npy", error, shape);
    std::ofstream(out + "_samples.txt") << total << "\n";
    if (cut_paths > 0) {
        std::ofstream(out + "_cut.txt") << std::setprecision(17) << cut_sum << " " << cut_paths << "\n";
    }
    Real mean_error = 0.0;
    for (const Real e : error) {
        mean_error += e;
    }
    std::printf("combined %zu batches, %ld samples a pixel: mean standard error %.3e -> %s.npy\n", names.size() - 3,
                total, mean_error / error.size(), out.c_str());
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
