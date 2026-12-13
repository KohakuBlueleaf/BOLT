#include "bolt/pathtracer/caustic.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

#include <omp.h>

#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    namespace {

        // The caustic particles' own keys, apart from every other stream.
        constexpr std::uint64_t CAUSTIC_STREAM = 3ULL << 60;
        // Particles a chunk: chunks are traced in parallel and summed in their order.
        constexpr long CHUNK = 4096;

        struct Deposit {
            int pixel = 0, batch = 0;
            Colour value;
        };

        // The pixel holding the camera line along w (unit), false if outside the
        // picture or behind the camera; cos_c the line's cosine with forward.
        bool pixel_of(const Camera& cam, Vec3 w, int* i, int* j, Real* cos_c) {
            const Real c = dot(w, cam.forward);
            if (!(c > 0.0)) {
                return false;
            }
            const Real x = dot(w, cam.right) / c / cam.tan_half_x;
            const Real y = -dot(w, cam.up) / c / cam.tan_half_y;
            const Real fi = std::floor((x + 1.0) * 0.5 * cam.width);
            const Real fj = std::floor((y + 1.0) * 0.5 * cam.height);
            if (!(fi >= 0.0 && fi < cam.width && fj >= 0.0 && fj < cam.height)) {
                return false;
            }
            *i = static_cast<int>(fi);
            *j = static_cast<int>(fj);
            *cos_c = c;
            return true;
        }

    }  // namespace

    namespace {

        template <class Seen>
        CausticPicture trace_caustic_seen(const Scene& scene, const ControlTracer& control, const Seen& world,
                                          long particles, int batches) {
            const Camera& cam = scene.camera;
            CausticPicture out;
            out.width = cam.width;
            out.height = cam.height;
            out.particles = particles;
            out.batches = batches;
            const std::size_t n = static_cast<std::size_t>(cam.width) * static_cast<std::size_t>(cam.height);
            std::vector<std::vector<Colour>> image(static_cast<std::size_t>(batches), std::vector<Colour>(n));
            const Real power = control.total_source_power();
            const Real a_pix = (2.0 * cam.tan_half_x / cam.width) * (2.0 * cam.tan_half_y / cam.height);
            const long chunks = (particles + CHUNK - 1) / CHUNK;
            const long wave = 4L * omp_get_max_threads();
            std::vector<std::vector<Deposit>> found(static_cast<std::size_t>(wave));
            std::vector<long> family(static_cast<std::size_t>(wave)), connected(static_cast<std::size_t>(wave));
            for (long first = 0; power > 0.0 && first < chunks; first += wave) {
                const long last = std::min(chunks, first + wave);
#pragma omp parallel for schedule(dynamic, 1)
                for (long c = first; c < last; ++c) {
                    const std::size_t slot = static_cast<std::size_t>(c - first);
                    std::vector<Deposit>& dep = found[slot];
                    dep.clear();
                    family[slot] = 0;
                    connected[slot] = 0;
                    const long end = std::min(particles, (c + 1) * CHUNK);
                    for (long p = c * CHUNK; p < end; ++p) {
                        const std::uint64_t key = CAUSTIC_STREAM + static_cast<std::uint64_t>(p);
                        auto u = [&](Purpose purpose) { return keyed_uniform(key, 0, 0, purpose); };
                        const LightPoint lp =
                            control.light_by_power(u(PURPOSE_EMITTER), {u(PURPOSE_EMITTER_U), u(PURPOSE_EMITTER_V)});
                        // A point or a spot lamp (1.3) has no surface: its particle leaves its
                        // place by the lamp's own directions.
                        const bool lamp = lp.piece < 0;
                        if (!lamp && control.sharp(lp.piece)) {
                            continue;  // a sharp surface's own emission is not of F
                        }
                        const Vec3 d = lamp ? control.lamps().inner_direction(
                                                  lp.cell, {u(PURPOSE_DIRECTION_U), u(PURPOSE_DIRECTION_V)})
                                            : control.sample(control.event(lp.piece, lp.point, false),
                                                             {u(PURPOSE_DIRECTION_U), u(PURPOSE_DIRECTION_V)});
                        // The branches a smooth dielectric on the way takes (13.2) are drawn
                        // by this particle's own number.
                        const PathEvent e =
                            control.trace_ray(lp.point, d, lamp ? Resume() : control.resume_after(lp.piece, d),
                                              TRANSMITTANCE, u(PURPOSE_BRANCH));
                        if (e.kind != PathEvent::SURFACE || e.passage.sharp == 0) {
                            continue;  // its first smoothing event met no sharp surface
                        }
                        family[slot] += 1;
                        const Vec3 x = e.surface.point, nrm = e.surface.normal;
                        const Vec3 to_x = x - cam.eye;
                        const Real dist = length(to_x);
                        const Vec3 w = (1.0 / dist) * to_x;
                        const Real cos_x = -dot(nrm, w);
                        int i = 0, j = 0;
                        Real cos_c = 0.0;
                        if (!(cos_x > 0.0) || !pixel_of(cam, w, &i, &j, &cos_c)) {
                            continue;
                        }
                        // Seen directly: the camera's line along w meets D first, on its
                        // side, through no sharp surface.
                        const PathEvent seen = world.trace_camera(cam.eye, w);
                        if (seen.kind != PathEvent::SURFACE || seen.passage.sharp != 0 ||
                            dot(seen.surface.normal, nrm) <= 0.0 ||
                            length(seen.surface.point - x) > numerics().caustic_connect * dist) {
                            continue;
                        }
                        connected[slot] += 1;
                        const Colour phi = control.source_flux(lp, particles) * e.passage.weight;
                        const Real g = cos_x / (dist * dist * cos_c * cos_c * cos_c * a_pix);
                        // D's response toward the pinhole: rho / pi at a Lambert event, the
                        // law's f(toward the eye, toward where the particle came from) at a
                        // rough one (13.1).
                        const Colour f =
                            e.lambert ? (1.0 / PI) * e.surface.rho : control.respond(e, -1.0 * w, -1.0 * e.along).f;
                        dep.push_back({j * cam.width + i, static_cast<int>(p % batches),
                                       e.lambert ? (g / PI) * (phi * e.surface.rho) : g * (phi * f)});
                    }
                }
                for (long c = first; c < last; ++c) {
                    const std::size_t slot = static_cast<std::size_t>(c - first);
                    for (const Deposit& d : found[slot]) {
                        Colour& v = image[static_cast<std::size_t>(d.batch)][static_cast<std::size_t>(d.pixel)];
                        v = v + d.value;
                    }
                    out.family += family[slot];
                    out.connected += connected[slot];
                }
            }
            out.mean.assign(3 * n, 0.0);
            out.error.assign(3 * n, 0.0);
            out.error_sum.assign(n, 0.0);
            for (std::size_t q = 0; q < n; ++q) {
                Real sum3 = 0.0, sq3 = 0.0;
                for (int b = 0; b < batches; ++b) {
                    const Colour v = image[static_cast<std::size_t>(b)][q];
                    sum3 += v.x + v.y + v.z;
                }
                for (int b = 0; b < batches; ++b) {
                    const Colour v = image[static_cast<std::size_t>(b)][q];
                    const Real dv = v.x + v.y + v.z - sum3 / batches;
                    sq3 += dv * dv;
                }
                out.error_sum[q] = batches > 1 ? std::sqrt(batches * sq3 / (batches - 1)) : 0.0;
                for (int ch = 0; ch < 3; ++ch) {
                    Real sum = 0.0;
                    for (int b = 0; b < batches; ++b) {
                        sum += image[static_cast<std::size_t>(b)][q][ch];
                    }
                    const Real mean_b = sum / batches;
                    Real sq = 0.0;
                    for (int b = 0; b < batches; ++b) {
                        const Real dv = image[static_cast<std::size_t>(b)][q][ch] - mean_b;
                        sq += dv * dv;
                    }
                    // The total is the sum of the batches: its variance is batches times a
                    // batch's, estimated from their spread.
                    out.mean[3 * q + static_cast<std::size_t>(ch)] = sum;
                    out.error[3 * q + static_cast<std::size_t>(ch)] =
                        batches > 1 ? std::sqrt(batches * sq / (batches - 1)) : 0.0;
                }
            }
            return out;
        }

    }  // namespace

    CausticPicture trace_caustic(const Scene& scene, const ControlTracer& control, const World& world, long particles,
                                 int batches) {
        return trace_caustic_seen(scene, control, world, particles, batches);
    }

    CausticPicture trace_caustic(const Scene& scene, const ControlTracer& control, const ControlTracer& seen,
                                 long particles, int batches) {
        return trace_caustic_seen(scene, control, seen, particles, batches);
    }

}  // namespace bolt
