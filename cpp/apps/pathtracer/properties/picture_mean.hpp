// The picture's mean pixel and its standard error, and the judge of a mean against an exact value or against another
// mean (the programs environment and medium). The control's walk ends by the unbiased roulette (docs/implementation.md
// 7): a pixel is a random number whose mean is exact, so an identity of a pixel is judged on the picture's mean.
// A pixel's sample is the mean of its three channels (the channels of one path are not independent: their errors are
// not added); the picture's error is the square root of the pixels' variances of the mean over their number, with a
// pixel's variance taken from its own samples.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

#include <omp.h>

#include "bolt/core/numerics.hpp"
#include "bolt/pathtracer/estimator.hpp"

namespace bolt::means {

    struct PictureMean {
        Real mean = 0.0, error = 0.0;
    };

    // The mean pixel (over pixels and channels) of `samples` paths a pixel (samples at least 2), the walk cut after
    // cut_events events (0: the tracer's own).
    template <class Tracer>
    PictureMean picture_mean(const Tracer& tr, const Camera& cam, int samples, Direct direct, int cut_events = 0) {
        const int n = cam.width * cam.height;
        Real mean = 0.0, variance = 0.0;
#pragma omp parallel reduction(+ : mean, variance)
        {
            PathStats stats;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                Real sum = 0.0, square = 0.0;
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(tr, cam, p % cam.width, p / cam.width, s, stats, direct, cut_events);
                    const Real v = (c.x + c.y + c.z) / 3.0;
                    sum += v;
                    square += v * v;
                }
                const Real m = sum / samples;
                mean += m;
                variance += std::max<Real>(0.0, square / samples - m * m) / (samples - 1);
            }
            guard::flush();
        }
        return {mean / n, std::sqrt(variance) / n};
    }

    // The means of two estimators of one picture that draw from the same keys (the same sample numbers: their samples
    // of a pixel are paired) and the mean of their difference with its error, from the pixel's paired differences.
    struct PairedMeans {
        Real mean_a = 0.0, mean_b = 0.0, difference = 0.0, error = 0.0;
    };

    template <class A, class B>
    PairedMeans paired_means(const A& a, const B& b, const Camera& cam, int samples, Direct direct) {
        const int n = cam.width * cam.height;
        Real mean_a = 0.0, mean_b = 0.0, variance = 0.0;
#pragma omp parallel reduction(+ : mean_a, mean_b, variance)
        {
            PathStats stats;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                Real sum_a = 0.0, sum_b = 0.0, sum = 0.0, square = 0.0;
                for (int s = 0; s < samples; ++s) {
                    const Colour ca = estimate_path(a, cam, p % cam.width, p / cam.width, s, stats, direct);
                    const Colour cb = estimate_path(b, cam, p % cam.width, p / cam.width, s, stats, direct);
                    const Real va = (ca.x + ca.y + ca.z) / 3.0, vb = (cb.x + cb.y + cb.z) / 3.0;
                    sum_a += va;
                    sum_b += vb;
                    sum += va - vb;
                    square += (va - vb) * (va - vb);
                }
                const Real m = sum / samples;
                mean_a += sum_a / samples;
                mean_b += sum_b / samples;
                variance += std::max<Real>(0.0, square / samples - m * m) / (samples - 1);
            }
            guard::flush();
        }
        return {mean_a / n, mean_b / n, (mean_a - mean_b) / n, std::sqrt(variance) / n};
    }

    // The difference of paired means within 4 standard errors, and the rounding slack `tolerance` of the larger mean
    // for a difference that has no error (every pair the same number up to rounding).
    inline bool paired_agree(const PairedMeans& m, Real tolerance, Real* z) {
        const Real slack = tolerance * std::max(std::abs(m.mean_a), std::abs(m.mean_b));
        *z = m.error > 0.0 ? m.difference / m.error
                           : (std::abs(m.difference) <= slack
                                  ? 0.0
                                  : std::copysign(std::numeric_limits<Real>::infinity(), m.difference));
        return std::abs(m.difference) <= 4.0 * m.error + slack;
    }

    // |a - b| within 4 standard errors of the difference (the two pictures' errors added in squares), and the rounding
    // slack `tolerance` of the larger value for a mean that has no error (every path the same number): z is the
    // difference in standard errors (0 where both errors are 0 and the difference is within the slack).
    inline bool means_agree(const PictureMean& a, const PictureMean& b, Real tolerance, Real* z) {
        const Real se = std::hypot(a.error, b.error);
        const Real d = a.mean - b.mean;
        const Real slack = tolerance * std::max(std::abs(a.mean), std::abs(b.mean));
        *z = se > 0.0 ? d / se : (std::abs(d) <= slack ? 0.0 : std::copysign(std::numeric_limits<Real>::infinity(), d));
        return std::abs(d) <= 4.0 * se + slack;
    }

}  // namespace bolt::means
