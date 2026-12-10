// Check: next-event estimation and the walk's own form of the direct light are the same
// integral (docs/implementation.md 7): on every scene the traced pictures' means by the
// two forms agree within 4 standard errors of their difference, and each mean is known
// to half a per cent. A mean's error is taken from the spread of 16 batch means (the
// samples split by their index), not from the pixels' own errors: the walk's form is
// skewed (rare large hits on the lamp), so a pixel's sample variance is small exactly
// when its mean is, and pooled pixel errors would lean the difference to one side. The
// samples start at SAMPLES and are raised, by the factor the errors ask for, until both
// are below half a per cent. Arguments: [WIDTH HEIGHT SAMPLES] (32 18 256).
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

    // The picture's mean (all pixels and channels) and its error from BATCHES batch
    // means.
    Mean picture_mean(const World& world, const Camera& cam, int samples,
                      Direct direct) {
        std::vector<double> batch(BATCHES, 0.0);
        const int n = cam.width * cam.height;
#pragma omp parallel
        {
            std::vector<double> local(BATCHES, 0.0);
            PathStats stats;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(world, cam, p % cam.width,
                                                   p / cam.width, s, stats, direct);
                    local[static_cast<std::size_t>(s % BATCHES)] += c.x + c.y + c.z;
                }
            }
#pragma omp critical
            for (int b = 0; b < BATCHES; ++b) {
                batch[static_cast<std::size_t>(b)] +=
                    local[static_cast<std::size_t>(b)];
            }
        }
        Mean m;
        std::vector<double> means(BATCHES);
        for (int b = 0; b < BATCHES; ++b) {
            const int count = (samples - b + BATCHES - 1) / BATCHES;
            means[static_cast<std::size_t>(b)] =
                batch[static_cast<std::size_t>(b)] / (3.0 * n * count);
        }
        for (double v : batch) {
            m.value += v;
        }
        m.value /= 3.0 * n * samples;
        double var = 0.0;
        for (double v : means) {
            var += (v - m.value) * (v - m.value);
        }
        m.error = std::sqrt(var / (BATCHES - 1) / BATCHES);
        return m;
    }

}  // namespace

int main(int argc, char** argv) {
    const int w = argc > 3 ? std::atoi(argv[1]) : 32;
    const int h = argc > 3 ? std::atoi(argv[2]) : 18;
    const int spp = argc > 3 ? std::max(BATCHES, std::atoi(argv[3])) : 256;
    int failures = 0;
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box"}) {
        const Scene s = scene_by_name(name, w, h);
        const World world(s, make_cells(s, own_scene(s)));
        int n = spp;
        Mean a, b;
        for (int round = 0; round < 3; ++round) {
            a = picture_mean(world, s.camera, n, Direct::NEXT_EVENT);
            b = picture_mean(world, s.camera, n, Direct::WALK);
            const double need = std::max(a.error / a.value, b.error / b.value) / 0.005;
            if (need <= 1.0) {
                break;
            }
            n = static_cast<int>(std::ceil(n * 1.2 * need * need));
        }
        const double z = (b.value - a.value) / std::hypot(a.error, b.error);
        const bool ok = std::abs(z) < 4.0 && a.error <= 0.005 * a.value &&
                        b.error <= 0.005 * b.value;
        std::printf(
            "%-10s %dx%d %d spp  next-event %.6f +- %.6f (%.2f%%)  walk %.6f +- %.6f "
            "(%.2f%%)  difference %+.2f standard errors  %s\n",
            name, w, h, n, a.value, a.error, 100.0 * a.error / a.value, b.value,
            b.error, 100.0 * b.error / b.value, z, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    return failures == 0 ? 0 : 1;
}
