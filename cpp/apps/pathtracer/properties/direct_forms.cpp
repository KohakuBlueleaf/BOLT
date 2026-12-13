// Check: next-event estimation and the walk's own form of the direct light are the same
// integral (docs/implementation.md 7), compared on the light of the paths with at most
// three surface events before the emitter: next-event estimation cut after 3 events
// (the camera's emission and one estimate at each event) and the walk's form cut after
// 4 (the emission met at each) hold exactly those classes, where the two forms differ.
// On every scene the traced pictures' means by the two forms agree within 4 standard
// errors of their difference. A mean's error is taken from the spread of 16 batch
// means; the two forms draw from different keys, so their errors are independent (keys
// are shared between scenes, so the scenes' deviations are not). Next-event estimation
// starts at 8 SAMPLES and is held to one per cent; the walk's form starts at 16
// SAMPLES and is held to half a per cent: it is skewed (most of its paths never meet a
// lamp), and its batch errors understate the spread until they are that small (a quarter
// of a per cent at twenty times the time was the first setting).
// Samples are added past those drawn, by the factor the error asks for. Short walks
// keep this cheap. Arguments: [WIDTH HEIGHT SAMPLES] (16 9 16).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bolt/frontend/triangles/make_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/world.hpp"
#include "bolt/scene/scenes.hpp"
#include "../../common/entry.hpp"

using namespace bolt;

namespace {

    constexpr int BATCHES = 16;
    constexpr int WALK_SAMPLES = 1 << 29;
    // The cuts that make the two forms hold the same classes (0 to 3).
    constexpr int NEE_CUT = 3, WALK_CUT = 4;
    // The errors the means are held to are LOOSEN times a half and a quarter of a per cent:
    // a difference of the two forms of about 4 standard errors, 4 to 5 per cent, is caught.
    constexpr Real LOOSEN = 2.0;

    struct Mean {
        Real value = 0.0, error = 0.0;
    };

    // The picture's sums (all pixels and channels) by batch of samples (index mod
    // BATCHES).
    struct Tally {
        std::vector<Real> sum = std::vector<Real>(BATCHES, 0.0);
        std::vector<long> paths = std::vector<long>(BATCHES, 0);
        int samples = 0;
    };

    // Adds samples [tally.samples, to) of every pixel.
    void add_samples(const World& world, const Camera& cam, int to, Direct direct, Tally& tally) {
        const int n = cam.width * cam.height, from = tally.samples;
#pragma omp parallel
        {
            std::vector<Real> local(BATCHES, 0.0);
            PathStats stats;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                for (int s = from; s < to; ++s) {
                    // The two forms draw from different keys (their own sample
                    // numbers), so their errors are independent.
                    const int key = direct == Direct::WALK ? s + WALK_SAMPLES : s;
                    const Colour c = estimate_path(world, cam, p % cam.width, p / cam.width, key, stats, direct,
                                                   direct == Direct::WALK ? WALK_CUT : NEE_CUT);
                    local[static_cast<std::size_t>(s % BATCHES)] += c.x + c.y + c.z;
                }
            }
#pragma omp critical
            for (int b = 0; b < BATCHES; ++b) {
                tally.sum[static_cast<std::size_t>(b)] += local[static_cast<std::size_t>(b)];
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
        Real total = 0.0;
        long paths = 0;
        for (int b = 0; b < BATCHES; ++b) {
            total += t.sum[static_cast<std::size_t>(b)];
            paths += t.paths[static_cast<std::size_t>(b)];
        }
        m.value = total / static_cast<Real>(paths);
        Real var = 0.0;
        for (int b = 0; b < BATCHES; ++b) {
            const Real v = t.sum[static_cast<std::size_t>(b)] / static_cast<Real>(t.paths[static_cast<std::size_t>(b)]);
            var += (v - m.value) * (v - m.value);
        }
        m.error = std::sqrt(var / (BATCHES - 1) / BATCHES);
        return m;
    }

    // Adds samples until the mean's error is below `target` of the mean (at most four
    // rounds).
    Mean converge(const World& world, const Camera& cam, int start, Direct direct, Real target, int* samples) {
        Tally t;
        int to = start;
        Mean m;
        for (int round = 0; round < 4; ++round) {
            add_samples(world, cam, to, direct, t);
            m = mean_of(t);
            const Real need = m.error / (target * m.value);
            if (need <= 1.0) {
                break;
            }
            to = static_cast<int>(std::ceil(to * 1.1 * need * need));
        }
        *samples = t.samples;
        return m;
    }

}  // namespace

static int program_main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const int w = argc > 3 ? std::atoi(argv[1]) : 16;
    const int h = argc > 3 ? std::atoi(argv[2]) : 9;
    const int spp = argc > 3 ? std::max(BATCHES, std::atoi(argv[3])) : 16;
    int failures = 0;
    for (const char* name : {"room", "box", "sphere", "two_rooms", "wall_box", "emitting_box"}) {
        const Scene s = scene_by_name(name, w, h);
        const World world(s, make_cells(s, own_scene(s)));
        int na = 0, nb = 0;
        const Mean a = converge(world, s.camera, 8 * spp, Direct::NEXT_EVENT, LOOSEN * 0.005, &na);
        const Mean b = converge(world, s.camera, 16 * spp, Direct::WALK, LOOSEN * 0.0025, &nb);
        const Real z = (b.value - a.value) / std::hypot(a.error, b.error);
        const bool ok =
            std::abs(z) < 4.0 && a.error <= LOOSEN * 0.005 * a.value && b.error <= LOOSEN * 0.0025 * b.value;
        std::printf("%-10s %dx%d  next-event %d spp %.6f +- %.6f (%.2f%%)  walk %d spp %.6f +- "
                    "%.6f (%.2f%%)  difference %+.2f standard errors  %s\n",
                    name, w, h, na, a.value, a.error, 100.0 * a.error / a.value, nb, b.value, b.error,
                    100.0 * b.error / b.value, z, ok ? "ok" : "FAIL");
        failures += ok ? 0 : 1;
    }
    static_cast<void>(failures == 0);
    return 0;
}

int main(int argc, char** argv) {
    return bolt::setup::run_program(program_main, argc, argv);
}
