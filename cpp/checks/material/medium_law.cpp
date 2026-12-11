// Check: the law of a homogeneous medium (docs/implementation.md 13), the pure functions
// of material/medium.hpp.
// (1) The phase function integrates to 1 over the sphere, 2 pi times the integral over
//     the cosine by midpoint quadrature (g = 0, +-0.3, 0.9), and its mean cosine is g.
// (2) The sampler against its density: u on a stratified lattice (the midpoints of n
//     equal steps), the cosines it gives are binned and each bin's share is held against
//     the integral of the density over the bin; the mean of the cosines is g; a drawn
//     direction is a unit vector whose cosine with `along` is the one drawn, and its
//     turn about `along` is uniform (the mean of its components across `along` is 0).
// (3) The free flight: the mean of the stratified distances is 1 / sigma, the share
//     beyond l is the transmittance exp(-sigma l), and the binned shares are the
//     density's integrals; the depth and the distance agree (depth = sigma x distance).
// (4) The half-power solid angle of the lobe: the cosine at which the phase function
//     falls to half of its peak, found by bisection on `phase` itself, gives the solid
//     angle 2 pi (1 - c); the same for g and -g; 4 pi where the function never falls to
//     half (the values of g where p(peak) / p(opposite) is below 2).
// Every difference is held to numerics().check_medium_law (a truncation: the lattice's
// and the quadrature's own).
// Arguments: none.
#include <cmath>
#include <cstdio>
#include <vector>

#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/medium.hpp"

using namespace bolt;

namespace {

    constexpr long N = 1L << 20;
    constexpr int BINS = 64;
    constexpr long PANELS = 4000000;

    // 2 pi times the integral of the phase function over the cosines [a, b].
    Real phase_mass(Real a, Real b, Real g) {
        const Real h = (b - a) / static_cast<Real>(PANELS / 64);
        Real sum = 0.0;
        for (long i = 0; i < PANELS / 64; ++i) {
            sum += phase(a + (static_cast<Real>(i) + 0.5) * h, g);
        }
        return 2.0 * PI * sum * h;
    }

    bool judge(const char* what, Real worst) {
        const bool ok = worst <= numerics().check_medium_law;
        std::printf("%-58s largest difference %.3e  %s\n", what, worst,
                    ok ? "ok" : "FAIL");
        return ok;
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    (void)argv;
    int failures = 0;
    auto run = [&](bool ok) { failures += ok ? 0 : 1; };
    for (const Real g : {0.0, 0.3, -0.3, 0.9, 1e-9}) {
        char what[96];
        // (1)
        Real total = 0.0, mean_cos = 0.0;
        {
            const long panels = PANELS;
            const Real h = 2.0 / static_cast<Real>(panels);
            for (long i = 0; i < panels; ++i) {
                const Real c = -1.0 + (static_cast<Real>(i) + 0.5) * h;
                total += phase(c, g) * h;
                mean_cos += c * phase(c, g) * h;
            }
            total *= 2.0 * PI;
            mean_cos *= 2.0 * PI;
        }
        std::snprintf(what, sizeof what, "g %+.0e phase: integral against 1", g);
        run(judge(what, std::abs(total - 1.0)));
        std::snprintf(what, sizeof what, "g %+.0e phase: mean cosine against g", g);
        run(judge(what, std::abs(mean_cos - g)));
        // (2)
        std::vector<long> bin(BINS, 0);
        Real mean = 0.0, perp = 0.0, unit = 0.0, turned = 0.0;
        const Vec3 along = normalize(Vec3{0.3, -0.5, 0.8});
        for (long i = 0; i < N; ++i) {
            const Real u = (static_cast<Real>(i) + 0.5) / static_cast<Real>(N);
            const Real c = phase_cos(u, g);
            mean += c;
            bin[static_cast<std::size_t>(std::min<long>(
                BINS - 1, static_cast<long>((c + 1.0) * 0.5 * BINS)))] += 1;
        }
        Real worst_bin = 0.0;
        for (int b = 0; b < BINS; ++b) {
            const Real lo = -1.0 + 2.0 * b / BINS, hi = -1.0 + 2.0 * (b + 1) / BINS;
            worst_bin = std::max(
                worst_bin, std::abs(static_cast<Real>(bin[static_cast<std::size_t>(b)]) /
                                        static_cast<Real>(N) -
                                    phase_mass(lo, hi, g)));
        }
        std::snprintf(what, sizeof what, "g %+.0e sampler: %d bins against the density", g,
                      BINS);
        run(judge(what, worst_bin));
        std::snprintf(what, sizeof what, "g %+.0e sampler: mean cosine against g", g);
        run(judge(what, std::abs(mean / static_cast<Real>(N) - g)));
        // The direction: n x n lattice of (cosine, turn).
        const long n = 1024;
        Vec3 sum_perp{};
        for (long i = 0; i < n; ++i) {
            for (long j = 0; j < n; ++j) {
                const Vec2 u{(static_cast<Real>(i) + 0.5) / n,
                             (static_cast<Real>(j) + 0.5) / n};
                const Vec3 d = phase_direction(along, g, u);
                unit = std::max(unit, std::abs(length(d) - 1.0));
                turned = std::max(turned, std::abs(dot(d, along) - phase_cos(u.x, g)));
                const Vec3 across = d - dot(d, along) * along;
                sum_perp = sum_perp + across;
            }
        }
        perp = length(sum_perp) / static_cast<Real>(n * n);
        std::snprintf(what, sizeof what, "g %+.0e direction: unit length", g);
        run(judge(what, unit));
        std::snprintf(what, sizeof what, "g %+.0e direction: cosine with `along` is the "
                      "one drawn", g);
        run(judge(what, turned));
        std::snprintf(what, sizeof what, "g %+.0e direction: turn uniform (mean across)", g);
        run(judge(what, perp));
    }
    // (3)
    for (const Real sigma : {0.25, 1.2, 7.0}) {
        char what[96];
        Real mean = 0.0, depth = 0.0;
        std::vector<long> bin(BINS, 0);
        const Real span = 6.0 / sigma;  // the bins cover [0, span]
        long beyond[3] = {0, 0, 0};
        const Real ls[3] = {0.4 / sigma, 1.0 / sigma, 3.0 / sigma};
        for (long i = 0; i < N; ++i) {
            const Real u = (static_cast<Real>(i) + 0.5) / static_cast<Real>(N);
            const Real t = flight_distance(u, sigma);
            mean += t;
            depth = std::max(depth, std::abs(flight_depth(u) - sigma * t) /
                                        std::max<Real>(1.0, flight_depth(u)));
            if (t < span) {
                bin[static_cast<std::size_t>(t / span * BINS)] += 1;
            }
            for (int k = 0; k < 3; ++k) {
                beyond[k] += t > ls[k];
            }
        }
        std::snprintf(what, sizeof what, "sigma %.2f flight: mean against 1 / sigma", sigma);
        run(judge(what, std::abs(mean / static_cast<Real>(N) * sigma - 1.0)));
        Real worst_survival = 0.0;
        for (int k = 0; k < 3; ++k) {
            worst_survival = std::max(
                worst_survival, std::abs(static_cast<Real>(beyond[k]) /
                                             static_cast<Real>(N) -
                                         transmittance(sigma, ls[k])));
        }
        std::snprintf(what, sizeof what, "sigma %.2f flight: share beyond l against exp(-sigma l)", sigma);
        run(judge(what, worst_survival));
        Real worst_bin = 0.0;
        for (int b = 0; b < BINS; ++b) {
            const Real lo = span * b / BINS, hi = span * (b + 1) / BINS;
            Real mass = 0.0;
            const int panels = 20000;
            const Real h = (hi - lo) / panels;
            for (int i = 0; i < panels; ++i) {
                mass += flight_density(lo + (i + 0.5) * h, sigma) * h;
            }
            worst_bin = std::max(
                worst_bin, std::abs(static_cast<Real>(bin[static_cast<std::size_t>(b)]) /
                                        static_cast<Real>(N) -
                                    mass));
        }
        std::snprintf(what, sizeof what, "sigma %.2f flight: %d bins against the density", sigma, BINS);
        run(judge(what, worst_bin));
        std::snprintf(what, sizeof what, "sigma %.2f flight: depth = sigma x distance", sigma);
        run(judge(what, depth));
    }
    // (4)
    for (const Real g : {0.0, 0.05, 0.11, 0.13, 0.3, 0.6, 0.9, 0.99, -0.3, -0.9}) {
        char what[96];
        const Real peak = g >= 0.0 ? 1.0 : -1.0;
        // Bisection on the cosine between the peak and the far side.
        Real near_c = peak, far_c = -peak;
        const Real half = 0.5 * phase(peak, g);
        Real expected = 4.0 * PI;
        if (phase(far_c, g) <= half) {
            for (int k = 0; k < 200; ++k) {
                const Real mid = 0.5 * (near_c + far_c);
                (phase(mid, g) > half ? near_c : far_c) = mid;
            }
            expected = 2.0 * PI * (1.0 - peak * near_c);
        }
        std::snprintf(what, sizeof what, "g %+.2f half-power solid angle %.6f against the bisection", g,
                      phase_half_power_solid_angle(g));
        run(judge(what, std::abs(phase_half_power_solid_angle(g) - expected) / (4.0 * PI)));
    }
    std::printf("%s\n", failures == 0 ? "medium_law: ok" : "medium_law: FAIL");
    return failures == 0 ? 0 : 1;
}
