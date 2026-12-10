// Check: next-event estimation and the walk's own form of the direct light are the same
// integral (docs/implementation.md 7): on every scene the traced pictures' means by the
// two forms agree within 4 standard errors of their difference, and each mean is known
// to half a per cent. A mean's error is taken from the spread of 16 batch means (the
// samples split by their index), not from the pixels' own errors: the walk's form is
// skewed (rare large hits on the lamp), so a pixel's sample variance is small exactly
// when its mean is, and pooled pixel errors would lean the difference to one side. The
// samples of each form start at SAMPLES and only that form's are added, by the factor
// its error asks for, until it is below half a per cent. Arguments: [WIDTH HEIGHT
// SAMPLES] (16 9 256).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/cells/make_cells.hpp"
#include "bolt/read/world.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    constexpr int BATCHES = 16;

    struct Mean {
        double value = 0.0, error = 0.0;
    };

    // The picture's sums (all pixels and channels) by batch of samples (index mod
    // BATCHES).
    struct Tally {
        std::vector<double> sum = std::vector<double>(BATCHES, 0.0);
        std::vector<long> paths = std::vector<long>(BATCHES, 0);
        int samples = 0;
    };

    // Adds samples [tally.samples, to) of every pixel.
    void add_samples(const World& world, const Camera& cam, int to, Direct direct,
                     Tally& tally) {
        const int n = cam.width * cam.height, from = tally.samples;
#pragma omp parallel
        {
            std::vector<double> local(BATCHES, 0.0);
            PathStats stats;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                for (int s = from; s < to; ++s) {
                    const Colour c = estimate_path(world, cam, p % cam.width,
                                                   p / cam.width, s, stats, direct);
                    local[static_cast<std::size_t>(s % BATCHES)] += c.x + c.y + c.z;
                }
            }
#pragma omp critical
            for (int b = 0; b < BATCHES; ++b) {
                tally.sum[static_cast<std::size_t>(b)] +=
                    local[static_cast<std::size_t>(b)];
            }
        }
        for (int s = from; s < to; ++s) {
            tally.paths[static_cast<std::size_t>(s % BATCHES)] += 3L * n;
        }
        tally.samples = to;
    }

    // The mean and its error from the spread of the batch means.
    Mean mean_of(const Tally& t) {
        Mean m;
        double total = 0.0;
        long paths = 0;
        for (int b = 0; b < BATCHES; ++b) {
            total += t.sum[static_cast<std::size_t>(b)];
            paths += t.paths[static_cast<std::size_t>(b)];
        }
        m.value = total / static_cast<double>(paths);
        double var = 0.0;
        for (int b = 0; b < BATCHES; ++b) {
            const double v = t.sum[static_cast<std::size_t>(b)] /
                             static_cast<double>(t.paths[static_cast<std::size_t>(b)]);
            var += (v - m.value) * (v - m.value);
        }
        m.error = std::sqrt(var / (BATCHES - 1) / BATCHES);
        return m;
    }

    // Adds samples until the mean's error is below half a per cent (at most four
    // rounds).
    Mean converge(const World& world, const Camera& cam, int start, Direct direct,
                  int* samples) {
        Tally t;
        int to = start;
        Mean m;
        for (int round = 0; round < 4; ++round) {
            add_samples(world, cam, to, direct, t);
            m = mean_of(t);
            const double need = m.error / (0.005 * m.value);
            if (need <= 1.0) {
                break;
            }
            to = static_cast<int>(std::ceil(to * 1.1 * need * need));
        }
        *samples = t.samples;
        return m;
    }

}  // namespace

int main(int argc, char** argv) {
    const int w = argc > 3 ? std::atoi(argv[1]) : 16;
    const int h = argc > 3 ? std::atoi(argv[2]) : 9;
    const int spp = argc > 3 ? std::max(BATCHES, std::atoi(argv[3])) : 256;
    int failures = 0;
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, w, h);
        const World world(s, make_cells(s, own_scene(s)));
        int na = 0, nb = 0;
        const Mean a = converge(world, s.camera, spp, Direct::NEXT_EVENT, &na);
        const Mean b = converge(world, s.camera, spp, Direct::WALK, &nb);
        const double z = (b.value - a.value) / std::hypot(a.error, b.error);
        const bool ok = std::abs(z) < 4.0 && a.error <= 0.005 * a.value &&
                        b.error <= 0.005 * b.value;
        std::printf(
            "%-10s %dx%d  next-event %d spp %.6f +- %.6f (%.2f%%)  walk %d spp %.6f +- "
            "%.6f (%.2f%%)  difference %+.2f standard errors  %s\n",
            name, w, h, na, a.value, a.error, 100.0 * a.error / a.value, nb, b.value,
            b.error, 100.0 * b.error / b.value, z, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
