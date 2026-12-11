// The hemisphere integrated against the law (checks rough_law and rough_control): the
// polar angle by Gauss-Legendre (8 points a panel, PANELS equal panels: the integrand
// does not vanish at the pole or the horizon, where a midpoint rule errs by its step
// squared times the peak), the azimuth by midpoints (periodic).
#pragma once

#include <cmath>

#include "bolt/core/squares.hpp"
#include "bolt/material/gltf.hpp"

namespace bolt::quad {

    constexpr int PANELS = 384, N_PHI = 4096;
    constexpr Real GL_NODE[4] = {0.1834346424956498, 0.5255324099163290,
                                 0.7966664774136267, 0.9602898564975363};
    constexpr Real GL_WEIGHT[4] = {0.3626837833783620, 0.3137066458778873,
                                   0.2223810344533745, 0.1012285362903763};
    // The histogram's cells: polar panels [EDGE[i], EDGE[i + 1]) by eight azimuths.
    constexpr int THETA_BINS = 9, PHI_BINS = 8;
    constexpr int EDGE[THETA_BINS + 1] = {0, 2, 4, 8, 16, 32, 64, 128, 256, 384};

    // True if the quadrature resolves the specular lobe of a material of roughness r seen
    // at cos_o: the lobe's width in the azimuth is about 2 alpha cos_o, to be several
    // steps of the grid (alpha = r^2). On a grid `coarse` times coarser (quadrature's
    // argument) the lobe has to be that many times wider.
    inline bool resolves(Real roughness, Real cos_o, int coarse = 1) {
        return roughness * roughness * cos_o >= 0.006 * coarse;
    }

    // A frame whose normal is m.
    inline Frame frame_about(Vec3 m) {
        const Vec3 a = std::abs(m.x) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
        const Vec3 t1 = normalize(cross(a, m));
        return {t1, cross(m, t1), m};
    }

    // The integrals over the hemisphere above `side` of f cos, of the density, of the
    // density times cos^2 and times (wi . t1)^2, and the density's mass in each cell of
    // the histogram.
    struct Quadrature {
        Colour albedo;
        Real density = 0.0, cos2 = 0.0, tangent2 = 0.0;
        Real mass[THETA_BINS * PHI_BINS] = {};
    };

    // `law(wi)` is the response to wi (the viewer fixed).
    // `panels` polar panels (a divisor of PANELS for the histogram) and `n_phi` azimuths.
    template <class Law>
    Quadrature quadrature_of(const Law& law, const Frame& side, bool histogram = false,
                             int panels_used = PANELS, int n_phi = N_PHI) {
        Quadrature q;
        Real a[3] = {0.0, 0.0, 0.0}, p = 0.0, g1 = 0.0, g2 = 0.0;
        Real mass[THETA_BINS * PHI_BINS] = {};
        const Real panel = 0.5 * PI / panels_used;
        const int step = PANELS / panels_used;
        int theta_bin[PANELS];
        for (int i = 0, b = 0; i < PANELS; ++i) {
            b += i >= EDGE[b + 1] ? 1 : 0;
            theta_bin[i] = b;
        }
#pragma omp parallel for reduction(+ : a[:3], p, g1, g2, mass[:THETA_BINS * PHI_BINS]) \
    schedule(static)
        for (int i = 0; i < panels_used; ++i) {
            for (int k = 0; k < 8; ++k) {
                const Real x = k < 4 ? -GL_NODE[3 - k] : GL_NODE[k - 4];
                const Real wq = k < 4 ? GL_WEIGHT[3 - k] : GL_WEIGHT[k - 4];
                const Real th = panel * (i + 0.5 + 0.5 * x);
                const Real w = wq * 0.5 * panel * std::sin(th) * (2.0 * PI / n_phi);
                for (int j = 0; j < n_phi; ++j) {
                    const Real ph = 2.0 * PI * (j + 0.5) / n_phi;
                    const Vec3 wi = std::sin(th) * std::cos(ph) * side.t1 +
                                    std::sin(th) * std::sin(ph) * side.t2 +
                                    std::cos(th) * side.m;
                    const LawResponse r = law(wi);
                    const Real c = std::cos(th);
                    a[0] += w * r.f.x * c;
                    a[1] += w * r.f.y * c;
                    a[2] += w * r.f.z * c;
                    p += w * r.pdf;
                    g1 += w * r.pdf * c * c;
                    g2 += w * r.pdf * dot(wi, side.t1) * dot(wi, side.t1);
                    if (histogram) {
                        mass[theta_bin[i * step] * PHI_BINS + j / (n_phi / PHI_BINS)] +=
                            w * r.pdf;
                    }
                }
            }
        }
        q.albedo = {a[0], a[1], a[2]};
        q.density = p;
        q.cos2 = g1;
        q.tangent2 = g2;
        for (int b = 0; b < THETA_BINS * PHI_BINS; ++b) {
            q.mass[b] = mass[b];
        }
        return q;
    }

    // `coarse` (a divisor of PANELS and N_PHI): the grid's panels and azimuths each
    // `coarse` times fewer, for a check that needs the albedo and not the finest lobe.
    inline Quadrature quadrature(const Material& m, const Frame& side, Vec3 wo,
                                 bool histogram = false, int coarse = 1) {
        return quadrature_of([&](Vec3 wi) { return rough_response(m, side, wo, wi); },
                             side, histogram, PANELS / coarse, N_PHI / coarse);
    }

    // The histogram cell of a direction above `side`.
    inline int cell_of(const Frame& side, Vec3 wi) {
        const Real th = std::acos(std::min<Real>(1.0, dot(wi, side.m)));
        const int panel = std::min(PANELS - 1, static_cast<int>(th / (0.5 * PI / PANELS)));
        int b = 0;
        while (panel >= EDGE[b + 1]) {
            ++b;
        }
        Real ph = std::atan2(dot(wi, side.t2), dot(wi, side.t1));
        if (ph < 0.0) {
            ph += 2.0 * PI;
        }
        const int j = std::min(PHI_BINS - 1, static_cast<int>(ph / (2.0 * PI) * PHI_BINS));
        return b * PHI_BINS + j;
    }

}  // namespace bolt::quad
