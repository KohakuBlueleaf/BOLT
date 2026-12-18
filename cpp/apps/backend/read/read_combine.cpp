// The batches of a reference read made apart (read_scene batch=B, read=lines; render_control_optix) averaged into one
// reference with its standard error by pixel. Each batch BASE has BASE.npy (the mean of its samples), the spread of its
// samples as BASE_m2.npy (the per-pixel sum of the squared differences of the samples to the mean;
// render_control_optix) or as BASE_sumsq.npy (the per-pixel sum of the squares of a sample, which cancels where the
// mean is large against the spread; the others) and BASE_samples.txt (the count of samples); the batches have
// independent keyed shifts, so their samples are one sample of N = the sum of the counts: mean = the sum of the
// batches' sums over N and the variance the unbiased one of all the samples. The sums are compensated sums of Real (two
// Reals a value), the spreads are joined as m2 = sum of the batches' m2 + sum of n_b (mean_b - mean)^2 (no square of a
// large value is subtracted). Usage: read_combine WIDTH HEIGHT OUT_BASE BATCH_BASE [BATCH_BASE ...] Writes OUT_BASE.npy
// (the mean, linear, height x width x 3), OUT_BASE_error.npy (the standard error of the mean) and OUT_BASE_samples.txt.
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
    std::vector<Real> sum_hi, sum_lo, m2_hi, m2_lo, mean;
    long total = 0;
    // The weight the batches' sharp-chain stops absorbed and the paths it is reckoned against.
    Real cut_sum = 0.0;
    long cut_paths = 0;
    auto add = [](Real& hi, Real& lo, Real x) {
        const Real t = hi + x;
        lo += std::abs(hi) >= std::abs(x) ? (hi - t) + x : (x - t) + hi;
        hi = t;
    };
    auto exists = [](const std::string& path) { return std::ifstream(path).good(); };
    // The batch's mean, count and spread (sum of the squared differences to its own mean).
    struct Batch {
        std::vector<Real> mean, m2;
        long count = 0;
    };
    auto read_batch = [&](const std::string& base) {
        Batch b;
        b.mean = read_npy_f8(base + ".npy");
        std::ifstream(base + "_samples.txt") >> b.count;
        if (b.count < 1) {
            std::fprintf(stderr, "batch %s: no sample count\n", base.c_str());
            std::exit(2);
        }
        if (exists(base + "_m2.npy")) {
            b.m2 = read_npy_f8(base + "_m2.npy");
        } else {
            b.m2 = read_npy_f8(base + "_sumsq.npy");
            const Real n = static_cast<Real>(b.count);
            for (std::size_t k = 0; k < b.m2.size() && k < b.mean.size(); ++k) {
                b.m2[k] -= n * b.mean[k] * b.mean[k];
            }
        }
        if (b.m2.size() != b.mean.size()) {
            std::fprintf(stderr, "batch %s: the spread and the mean are of different sizes\n", base.c_str());
            std::exit(2);
        }
        return b;
    };
    for (std::size_t b = 3; b < names.size(); ++b) {
        const Batch batch = read_batch(names[b]);
        if (sum_hi.empty()) {
            sum_hi.assign(batch.mean.size(), 0.0);
            sum_lo.assign(batch.mean.size(), 0.0);
        } else if (sum_hi.size() != batch.mean.size()) {
            std::fprintf(stderr, "batch %s: a picture of another size\n", names[b].c_str());
            return 2;
        }
        for (std::size_t k = 0; k < batch.mean.size(); ++k) {
            add(sum_hi[k], sum_lo[k], static_cast<Real>(batch.count) * batch.mean[k]);
        }
        total += batch.count;
        Real c = 0.0;
        long p = 0;
        if (std::ifstream(names[b] + "_cut.txt") >> c >> p) {
            cut_sum += c;
            cut_paths += p;
        }
    }
    const Real n = static_cast<Real>(total);
    mean.resize(sum_hi.size());
    for (std::size_t k = 0; k < mean.size(); ++k) {
        mean[k] = (sum_hi[k] + sum_lo[k]) / n;
    }
    m2_hi.assign(mean.size(), 0.0);
    m2_lo.assign(mean.size(), 0.0);
    for (std::size_t b = 3; b < names.size(); ++b) {
        const Batch batch = read_batch(names[b]);
        const Real nb = static_cast<Real>(batch.count);
        for (std::size_t k = 0; k < mean.size(); ++k) {
            const Real d = batch.mean[k] - mean[k];
            add(m2_hi[k], m2_lo[k], batch.m2[k]);
            add(m2_hi[k], m2_lo[k], nb * d * d);
        }
    }
    std::vector<Real> error(mean.size());
    for (std::size_t k = 0; k < mean.size(); ++k) {
        const Real var = total > 1 ? std::max<Real>(0.0, m2_hi[k] + m2_lo[k]) / (n - 1.0) : Real(0.0);
        error[k] = std::sqrt(var / n);
    }
    if (mean.size() != 3 * width * height) {
        std::fprintf(stderr, "the batches hold %zu values, a %zu x %zu x 3 picture %zu\n", mean.size(), width, height,
                     3 * width * height);
        return 2;
    }
    const std::vector<std::size_t> shape{height, width, 3};
    write_npy(out + ".npy", mean, shape);
    write_npy(out + "_error.npy", error, shape);
    std::ofstream(out + "_samples.txt") << total << "\n";
    if (cut_paths > 0) {
        std::ofstream(out + "_cut.txt") << std::setprecision(9) << cut_sum << " " << cut_paths << "\n";
    }
    Real mean_error = 0.0, mean_error_lo = 0.0;
    for (const Real e : error) {
        add(mean_error, mean_error_lo, e);
    }
    mean_error += mean_error_lo;
    std::printf("combined %zu batches, %ld samples a pixel: mean standard error %.3e -> %s.npy\n", names.size() - 3,
                total, mean_error / error.size(), out.c_str());
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
