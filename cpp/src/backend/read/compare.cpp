#include "bolt/backend/read/compare.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "bolt/core/numerics.hpp"

namespace bolt {

    namespace {

        void pixel(const PictureData& p, int i, int j, Real* m, Real* e) {
            const std::size_t k = 3 * (static_cast<std::size_t>(j) * p.width + i);
            *m = (p.mean[k] + p.mean[k + 1] + p.mean[k + 2]) / 3.0;
            *e = (p.error[k] + p.error[k + 1] + p.error[k + 2]) / 3.0;
        }

    }  // namespace

    PictureComparison compare_pictures(const PictureData& a, const PictureData& b,
                                       int block) {
        PictureComparison c;
        Real sum = 0.0, var = 0.0, mean_b = 0.0;
        for (int j = 0; j < a.height; ++j) {
            for (int i = 0; i < a.width; ++i) {
                Real ma, ea, mb, eb;
                pixel(a, i, j, &ma, &ea);
                pixel(b, i, j, &mb, &eb);
                sum += ma - mb;
                var += ea * ea + eb * eb;
                mean_b += mb;
            }
        }
        const Real n = static_cast<Real>(a.width) * a.height;
        c.deviation = sum / n;
        c.z = var > 0.0 ? sum / std::sqrt(var) : 0.0;
        c.se = std::sqrt(var) / n;
        c.truth_mean = mean_b / n;
        c.relative = c.truth_mean != 0.0 ? c.deviation / c.truth_mean : 0.0;
        for (int j0 = 0; j0 < a.height; j0 += block) {
            for (int i0 = 0; i0 < a.width; i0 += block) {
                Real d = 0.0, v = 0.0, scale = 0.0;
                for (int j = j0; j < std::min(a.height, j0 + block); ++j) {
                    for (int i = i0; i < std::min(a.width, i0 + block); ++i) {
                        Real ma, ea, mb, eb;
                        pixel(a, i, j, &ma, &ea);
                        pixel(b, i, j, &mb, &eb);
                        d += ma - mb;
                        v += ea * ea + eb * eb;
                        scale += std::fabs(mb);
                    }
                }
                const Real z =
                    v > 0.0 ? d / std::sqrt(v)
                            : (std::fabs(d) <= numerics().check_read_exact * scale
                                   ? 0.0
                                   : std::numeric_limits<Real>::infinity());
                c.blocks += 1;
                c.beyond3 += std::fabs(z) > 3.0 ? 1 : 0;
                c.worst = std::max(c.worst, std::fabs(z));
            }
        }
        return c;
    }

}  // namespace bolt
