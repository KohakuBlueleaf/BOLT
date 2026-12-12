// The closed forms of a toy scene (scene/toy_scenes.hpp) as lines of a program's output: the expected values, and
// the expected values beside what the picture measures. Header only.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "bolt/scene/toy_scenes.hpp"
#include "bolt/scene/types.hpp"

namespace bolt::setup {

    // The closed forms of a toy scene (toy_scenes.hpp), printed as the expected values; nothing for another scene.
    inline void print_toy_expected(const std::string& name) {
        const std::vector<std::string> toy = toy_scene_names();
        if (std::find(toy.begin(), toy.end(), name) == toy.end()) {
            return;
        }
        std::printf("expected (closed form of %s):\n", name.c_str());
        for (const ToyExpected& e : toy_expected(name)) {
            std::printf("  expected %s = %.6g   [%s]\n", e.label.c_str(), static_cast<double>(e.value), e.meaning.c_str());
        }
        std::fflush(stdout);
    }

    // The toy scene's expected lines beside what the picture MEASURES (toy_measured): for each line
    // `measured NAME = value  expected value  relative difference`, then `toy NAME: worst relative difference X at
    // LINE`. Numbers only. The relative difference is (measured - expected) / |expected|; where the expected value is
    // 0 the absolute difference is printed instead (marked abs). A band (a lower and an upper end) has the measured
    // value between: its difference is 0 inside, else to the nearer end. Nothing for a scene that is not a toy.
    inline void print_toy_measured(const std::string& name, const Camera& camera, const std::vector<Real>& rgb) {
        const std::vector<std::string> toy = toy_scene_names();
        if (std::find(toy.begin(), toy.end(), name) == toy.end()) {
            return;
        }
        const std::vector<ToyExpected> expected = toy_expected(name);
        std::vector<std::string> notes;
        const std::vector<Real> measured = toy_measured(name, camera, rgb, &notes);
        double worst = -1.0;
        std::string worst_at = "(none measured)";
        double lower = 0.0;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            const double e = static_cast<double>(expected[k].value), m = static_cast<double>(measured[k]);
            if (!std::isfinite(m)) {
                std::printf("  measured %s = n/a (%s)  expected %.6g\n", expected[k].label.c_str(),
                            notes[k].empty() ? "the picture does not give it" : notes[k].c_str(), e);
                continue;
            }
            double diff = e != 0.0 ? (m - e) / std::fabs(e) : m - e;
            std::printf("  measured %s = %.6g  expected %.6g  %s difference %+.4g\n", expected[k].label.c_str(), m, e,
                        e != 0.0 ? "relative" : "abs", diff);
            if (expected[k].band == 1) {
                lower = e;
                continue;
            }
            if (expected[k].band == 2) {
                diff = m < lower ? (m - lower) / std::fabs(lower) : m > e ? (m - e) / std::fabs(e) : 0.0;
                std::printf("    (between the ends %.6g and %.6g: difference %+.4g)\n", lower, e, diff);
            }
            if (std::fabs(diff) > worst) {
                worst = std::fabs(diff);
                worst_at = expected[k].label;
            }
        }
        std::printf("toy %s: worst relative difference %.4g at %s\n", name.c_str(), worst, worst_at.c_str());
        std::fflush(stdout);
    }

}  // namespace bolt::setup
