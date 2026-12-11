// The three forms of the direct light on the control (checks rough_control and
// glass_control): next-event estimation alone, the combined form and the walk's own form
// are one integral. The pictures' means, on the light of the paths with at most three
// events before the emitter (the first two cut after 3 events, the walk's form after 4: the
// combined form follows the line leaving its last event for its straight hit, so it holds
// the classes next-event estimation alone holds), agree within 4 standard errors of their
// differences. A mean's error is taken from the spread of 16 batch means; the forms draw
// from different keys. `loosen` scales the three relative errors the means are taken to
// (a scene whose light reaches a point only through a frosted body is noisier).
#pragma once

#include <cmath>
#include <cstdio>
#include <vector>

#include "bolt/earlier/read/control.hpp"
#include "bolt/scene/scenes.hpp"

namespace bolt::forms {

    constexpr int BATCHES = 16;
    constexpr int FORM_KEYS = 1 << 28;
    constexpr int CUT_LIGHT = 3, CUT_WALK = 4;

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

    // Adds samples [tally.samples, to) of every pixel; the form `form` (0, 1, 2) draws
    // from keys of its own.
    inline void add_samples(const ControlTracer& tr, const Camera& cam, int to, Direct direct,
                     int cut, int form, Tally& tally) {
        const int n = cam.width * cam.height, from = tally.samples;
#pragma omp parallel
        {
            std::vector<Real> local(BATCHES, 0.0);
            PathStats stats;
#pragma omp for schedule(dynamic, 4)
            for (int p = 0; p < n; ++p) {
                for (int s = from; s < to; ++s) {
                    const Colour c = estimate_path(tr, cam, p % cam.width, p / cam.width,
                                                   s + form * FORM_KEYS, stats, direct,
                                                   cut);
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
    inline Mean mean_of(const Tally& t) {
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
            const Real v = t.sum[static_cast<std::size_t>(b)] /
                           static_cast<Real>(t.paths[static_cast<std::size_t>(b)]);
            var += (v - m.value) * (v - m.value);
        }
        m.error = std::sqrt(var / (BATCHES - 1) / BATCHES);
        return m;
    }

    // Adds samples until the mean's error is below `target` of the mean (at most
    // `rounds` rounds).
    inline Mean converge(const ControlTracer& tr, const Camera& cam, int start, Direct direct,
                  int cut, int form, Real target, int rounds, int* samples) {
        Tally t;
        int to = start;
        Mean m;
        for (int round = 0; round < rounds; ++round) {
            add_samples(tr, cam, to, direct, cut, form, t);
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

    inline bool three_forms(const char* name, int w, int h, int spp, Real loosen = 1.0) {
        const Scene s = scene_by_name(name, w, h);
        const ControlTracer tr(s);
        int nl = 0, nc = 0, nw = 0;
        const Mean light = converge(tr, s.camera, 8 * spp, Direct::LIGHT, CUT_LIGHT, 0,
                                    0.005 * loosen, 4, &nl);
        const Mean combined = converge(tr, s.camera, 8 * spp, Direct::NEXT_EVENT,
                                       CUT_LIGHT, 1, 0.005 * loosen, 4, &nc);
        const Mean walk = converge(tr, s.camera, 16 * spp, Direct::WALK, CUT_WALK, 2,
                                   0.0025 * loosen, 4, &nw);
        const Real zc = (combined.value - light.value) /
                        std::hypot(light.error, combined.error);
        const Real zw = (walk.value - light.value) / std::hypot(light.error, walk.error);
        const bool ok = std::abs(zc) < 4.0 && std::abs(zw) < 4.0 &&
                        light.error <= 0.005 * loosen * light.value &&
                        combined.error <= 0.005 * loosen * combined.value &&
                        walk.error <= 0.0025 * loosen * walk.value;
        std::printf(
            "%-11s %dx%d  next-event %d spp %.6f +- %.6f (%.2f%%)  combined %d spp %.6f "
            "+- %.6f (%.2f%%)  walk %d spp %.6f +- %.6f (%.2f%%)  combined - next-event "
            "%+.2f, walk - next-event %+.2f standard errors  %s\n",
            name, w, h, nl, light.value, light.error, 100.0 * light.error / light.value,
            nc, combined.value, combined.error, 100.0 * combined.error / combined.value,
            nw, walk.value, walk.error, 100.0 * walk.error / walk.value, zc, zw,
            ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace bolt::forms
