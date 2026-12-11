// Check: the smooth dielectric's law (docs/implementation.md 13.2) as pure functions of
// two indices, a cosine and a direction.
// (1) F by the amplitude coefficients of the Fresnel equations (r_s, r_p) against the law's,
//     and F + T = 1 with T the transmitted share by the flux of t_s, t_p (an independent
//     route), to rounding, on a grid of index pairs (air to glass 1.5, 1.33, 2.4, and the
//     other way, past the critical angle) and cosines from grazing to normal; F = 1 where
//     the reflection is total; F at normal incidence ((n_t - n_i) / (n_t + n_i))^2.
// (2) The term of the refracted line seen from the other side is the same,
//     F(cos_t, n_t, n_i) = F(cos_i, n_i, n_t) (for both cosines from 0.05: a cosine
//     near 0 carries the rounding of 1 - sin^2).
// (3) The directions: Snell's law n_i sin_i = n_t sin_t, the refracted direction a unit
//     vector in the plane of the incident one and the normal, the reflected direction at
//     the mirror angle, to rounding.
// (4) The drawn branch: the share of numbers u < F (keyed, a million) equals F within 4
//     standard errors of a count.
// Arguments: none.
#include <cmath>
#include <cstdio>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/dielectric.hpp"

using namespace bolt;

namespace {

    struct Pair {
        Real n_i, n_t;
    };

    // The incident direction of cosine c against the normal n = (0, 0, 1), arriving.
    Vec3 arriving(Real c) {
        return {std::sqrt(std::max<Real>(0.0, 1.0 - c * c)), 0.0, -c};
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    const Pair pairs[] = {{1.0, 1.5}, {1.5, 1.0}, {1.0, 1.33}, {1.33, 1.0}, {1.0, 2.4},
                          {2.4, 1.0}, {1.5, 1.33}};
    const Real tol = numerics().check_glass_law;
    Real worst_f = 0.0, worst_energy = 0.0, worst_recip = 0.0, worst_snell = 0.0,
         worst_plane = 0.0, worst_mirror = 0.0, worst_normal = 0.0;
    bool total_ok = true;
    long cases = 0, total = 0;
    const Vec3 n{0.0, 0.0, 1.0};
    for (const Pair& p : pairs) {
        for (int k = 0; k <= 200; ++k) {
            const Real ci = std::max<Real>(1e-6, static_cast<Real>(k) / 200.0);
            const Vec3 d = arriving(ci);
            const DielectricInterface x = dielectric_interface(d, n, p.n_i, p.n_t);
            const Real si = std::sqrt(1.0 - ci * ci);
            const Real sin_t = p.n_i * si / p.n_t;
            cases += 1;
            // The reflection: at the mirror angle.
            worst_mirror = std::max(worst_mirror,
                                    std::abs(x.reflected.x - d.x) +
                                        std::abs(x.reflected.z + d.z) +
                                        std::abs(x.reflected.y));
            if (sin_t > 1.0) {
                total += 1;
                total_ok = total_ok && x.total && x.fresnel == 1.0;
                continue;
            }
            const Real ct = std::sqrt(1.0 - sin_t * sin_t);
            // (1) By the amplitude coefficients.
            const Real rs = (p.n_i * ci - p.n_t * ct) / (p.n_i * ci + p.n_t * ct);
            const Real rp = (p.n_t * ci - p.n_i * ct) / (p.n_t * ci + p.n_i * ct);
            const Real ts = 2.0 * p.n_i * ci / (p.n_i * ci + p.n_t * ct);
            const Real tp = 2.0 * p.n_i * ci / (p.n_t * ci + p.n_i * ct);
            const Real T = 0.5 * (p.n_t * ct / (p.n_i * ci)) * (ts * ts + tp * tp);
            worst_f = std::max(worst_f, std::abs(x.fresnel - 0.5 * (rs * rs + rp * rp)));
            worst_energy = std::max(worst_energy, std::abs(x.fresnel + T - 1.0));
            // (2) Seen from the other side.
            // (a cosine near 0, the refraction near the critical angle or a grazing line, carries
            // the rounding of 1 - sin^2 / cos^2 times: from cos_t = 0.05 up)
            if (ct >= 0.05 && ci >= 0.05) {
                worst_recip = std::max(
                    worst_recip,
                    std::abs(fresnel_dielectric(ct, p.n_t, p.n_i) - x.fresnel));
            }
            // (3) Snell, a unit vector in the plane.
            const Vec3 r = x.refracted;
            worst_snell = std::max(worst_snell, std::abs(p.n_t * std::abs(r.x) -
                                                         p.n_i * si));
            worst_snell = std::max(worst_snell, std::abs(length(r) - 1.0));
            worst_snell = std::max(worst_snell, std::abs(-r.z - ct));
            worst_plane = std::max(worst_plane, std::abs(r.y));
        }
        const Real f0 = (p.n_t - p.n_i) / (p.n_t + p.n_i);
        worst_normal = std::max(
            worst_normal,
            std::abs(dielectric_interface({0, 0, -1}, n, p.n_i, p.n_t).fresnel - f0 * f0));
    }
    const bool laws = worst_f <= tol && worst_energy <= tol && worst_recip <= tol &&
                      worst_snell <= tol && worst_plane <= tol && worst_mirror <= tol &&
                      worst_normal <= tol && total_ok;
    std::printf(
        "%ld cases (%ld past the critical angle, F = 1 and total: %s): F against the "
        "amplitudes %.2e, F + T - 1 %.2e, F(cos_t, n_t, n_i) - F(cos_i, n_i, n_t) %.2e, "
        "Snell %.2e, out of the plane %.2e, mirror angle %.2e, normal incidence %.2e "
        "(each at most %.1e)  %s\n",
        cases, total, total_ok ? "yes" : "NO", worst_f, worst_energy, worst_recip,
        worst_snell, worst_plane, worst_mirror, worst_normal, tol,
        laws ? "ok" : "FAIL");
    // (4) The branch's frequency.
    bool ok = laws;
    const long draws = 1L << 20;
    for (const Pair& p : {Pair{1.0, 1.5}, Pair{1.5, 1.0}}) {
        for (Real ci : {0.15, 0.5, 0.9, 1.0}) {
            const Real f = dielectric_interface(arriving(ci), n, p.n_i, p.n_t).fresnel;
            long reflected = 0;
            for (long s = 0; s < draws; ++s) {
                reflected += keyed_uniform(7, static_cast<std::uint64_t>(s), 0,
                                           PURPOSE_BRANCH) < f;
            }
            const Real got = static_cast<Real>(reflected) / static_cast<Real>(draws);
            const Real se = std::sqrt(std::max<Real>(f * (1.0 - f), 1e-12) / draws);
            const Real z = (got - f) / se;
            const bool good = std::abs(z) < 4.0;
            std::printf("  n %.2f -> %.2f cos %.2f: F %.5f, reflected %.5f (%+.2f standard "
                        "errors)  %s\n",
                        p.n_i, p.n_t, ci, f, got, z, good ? "ok" : "FAIL");
            ok = ok && good;
        }
    }
    return ok ? 0 : 1;
}
