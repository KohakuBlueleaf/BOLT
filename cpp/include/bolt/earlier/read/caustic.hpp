// The caustic's truth by light tracing (docs/implementation.md 11): the family F of
// read/estimator.hpp's Count where the camera sees its vertex D directly (L S+ D E),
// estimated from the light's side. Particles leave the smoothing emitters as the
// lamps' particles do (a point by area, a direction by cos / pi); a particle whose
// first smoothing event D has met a sharp surface on the way is connected from D to the
// camera's pinhole by a line through the cells (the contract); D's diffuse response
// toward the pinhole lands in the pixel that holds it.
#pragma once

#include <vector>

#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/world.hpp"

namespace bolt {

    struct CausticPicture {
        int width = 0, height = 0;
        long particles = 0;
        // Per pixel (rows from the top) three channels: F's estimate and its standard
        // error (from `batches` interleaved batches of particles).
        std::vector<Real> mean, error;
        // Per pixel: the standard error of its three channels' sum (one sample: the
        // channels share their particles).
        std::vector<Real> error_sum;
        int batches = 0;
        // Particles whose first smoothing event met a sharp surface before it, and of
        // them those connected to the pinhole (D seen directly, inside the picture).
        long family = 0, connected = 0;
    };

    // Traces `particles` particles (keyed by their index) through `control`, connects
    // F's vertices to scene.camera through `world`. Deterministic: the sums are taken
    // in the particles' order whatever the thread count.
    //
    // The measure of a pinhole camera: a pixel's value is the radiance along its lines,
    // averaged over the pixel's area A_pix = (2 tan_x / W)(2 tan_y / H) on the image
    // plane at distance 1. A plane point p and the surface point x it sees are related
    // by dp = cos_x dA_x / (d^2 cos_c^3), d = |x - eye|, cos_x between D's normal and
    // the line to the eye, cos_c between that line and the camera's forward axis. D
    // reflects radiance rho / pi times its irradiance, and a particle carrying flux Phi
    // to D estimates the irradiance by Phi at its point. So a particle adds to the
    // pixel that holds it
    //     Phi x rho / pi x cos_x / (d^2 cos_c^3 A_pix)
    // (at a rough D, docs/implementation.md 13.1, rho / pi is the law's f from the eye's
    // direction and the particle's),
    // and the sum over particles is the picture in the picture's own units (Phi = pi x
    // total emitting area x Le / particles, times the sharp surfaces' weights on its
    // way). The pixel's value so estimated is its area average; the estimator's is its
    // central line: the two agree wherever F is smooth across a pixel (at a hard
    // outline this one is the antialiased mean).
    CausticPicture trace_caustic(const Scene& scene, const ControlTracer& control,
                                 const World& world, long particles, int batches = 16);
    // The same with the pinhole's lines followed by the control itself (a scene whose
    // cells are not built: a smooth dielectric, 13.2).
    CausticPicture trace_caustic(const Scene& scene, const ControlTracer& control,
                                 const ControlTracer& seen, long particles,
                                 int batches = 16);

}  // namespace bolt
