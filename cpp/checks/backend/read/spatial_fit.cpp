// Closed forms for the spatial observation: a tilted affine plane and a limited three-point fit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#include "../../../src/backend/read/spatial/fit.hpp"
#include "bolt/core/numerics.hpp"

namespace {
    using namespace bolt;

    bool check(const char* name, std::span<FitSample> samples, std::span<const Colour> exact) {
        FitWork work;
        if (!fit_spatial(samples, work)) {
            std::printf("%s: projection failed\n", name);
            return false;
        }
        Accum error = 0, scale = 0;
        for (std::size_t i = 0; i < samples.size(); ++i) {
            for (int j = 0; j < 3; ++j) {
                const Accum result = samples[i].value[j];
                if (!std::isfinite(result) || result < 0) {
                    std::printf("%s: invalid prediction at %zu channel %d\n", name, i, j);
                    return false;
                }
                error = std::max(error, std::abs(result - exact[i][j]));
                scale = std::max<Accum>(scale, exact[i][j]);
            }
        }
        std::printf("%s: max error %.12g, scale %.12g; links %lld nodes %lld rotations %lld operations %lld\n", name,
                    error, scale, work.links, work.nodes, work.rotations, work.operations);
        return error <= numerics().check_read_exact * scale;
    }
}  // namespace

int main() {
    using namespace bolt;
    // A rank-two covariance must reproduce all affine data on the plane, even at
    // nodes whose individual supports reduce to a line or a single point.
    std::array<FitSample, 25> plane;
    std::array<Colour, 25> affine;
    std::size_t k = 0;
    for (int i = -2; i <= 2; ++i) {
        for (int j = -2; j <= 2; ++j) {
            const Real x = Real(i) / 4, y = Real(j) / 4;
            affine[k] = {2 + x - y, 3 + 2 * y, 1 - x};
            plane[k] = {{x, y, (x + y) / 2}, Accum(1 + (i + 2) * (j + 2)), affine[k]};
            ++k;
        }
    }
    const bool planar = check("affine plane", plane, affine);

    // The outer nodes interpolate two values. At the centre the masses after
    // applying the basis are 1:3:1. The red line has mean 1/5 and slope 1;
    // positivity limits the slope to 2/5 (apart from its roundoff margin).
    // Green is symmetric with mean 3/5. Blend half at the ends, 3/4 at zero.
    std::array<FitSample, 3> line{
        {{{-0.5, 0, 0}, 1, {0, 0, 1}}, {{0, 0, 0}, 2, {0, 1, 1}}, {{0.5, 0, 0}, 1, {1, 0, 1}}}};
    const std::array<Colour, 3> limited{
        {{0, Real(3) / 10, 1}, {Real(3) / 20, Real(7) / 10, 1}, {Real(7) / 10, Real(3) / 10, 1}}};
    const bool linear = check("limited line", line, limited);
    return planar && linear ? 0 : 1;
}
