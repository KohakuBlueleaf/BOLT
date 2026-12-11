// The camera's estimator (docs/implementation.md 5 and 7, the control): next-event
// estimation at every surface event, one point on an emitter chosen by area over all
// emitters; cosine sampling with weight rho; an emitter met by a ray counts only for
// the camera's own ray; no Russian roulette; a path is cut after 64 events and its cut
// weight reported. It is written once over a tracer, so the control and the traced
// estimator differ only in how a ray finds its first event. Every random number is
// keyed by (pixel, sample, event, purpose).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/medium.hpp"

namespace bolt {

    // The first event of a ray: an owned surface point (the tracer's handle in cell and
    // surface.piece), absorbed (a surface met from behind), or the sink.
    struct PathEvent {
        enum Kind { SURFACE, ABSORBED, SINK };
        Kind kind = SINK;
        int cell = -1;
        SurfaceEvent surface;
        // What the line met on its way to this event (docs/implementation.md 11): the
        // sharp surfaces passed, their weight and count, the emission met at them.
        Passage passage;
        // A scattering in a medium (docs/implementation.md 13): the scene's medium index
        // (-1 for a surface event) and the direction the line arrived along; `surface`
        // holds its point, its albedo as rho, and piece -1.
        int medium = -1;
        Vec3 along{};
    };

    // A point on an emitter, with the handle of the surface it lies on.
    // For next-event estimation, `weight` is the point's inverse density in solid angle
    // over the emitter's chance to be chosen: solid angle / P(emitter); 0 for no light.
    struct LightPoint {
        int cell = -1, piece = -1;
        Vec3 point, normal;
        Colour emitted;
        Real weight = 0.0;
        // The unit direction from the point it was drawn for to this point.
        Vec3 direction;
    };

    // How the direct light is taken: by next-event estimation (the estimator), or by
    // the walk's own form, the emitted radiance counted wherever the walk meets it, at
    // every event, with no emitter point drawn (docs/implementation.md 7; for checks
    // only).
    enum class Direct { NEXT_EVENT, WALK };

    // The camera ray through the centre of pixel (i, j).
    Vec3 camera_direction(const Camera& c, int i, int j);

    // The index of the interval of the cumulative areas cdf that holds u * total.
    int choose_by_area(const std::vector<Real>& cdf, Real u);

    struct PathStats {
        Real cut = 0.0;  // the largest channel of the weight carried at the cut, summed
        long paths = 0;
        long shadow_rays = 0;
    };

    // What the estimator counts (the caustic's truth, docs/implementation.md 11). The
    // family F: light from a smoothing emitter that has met NO smoothing event since it
    // left and AT LEAST ONE sharp surface, lighting the first smoothing vertex D the
    // camera's line reaches. In light-to-eye notation, L S+ D S* E (the S* on the
    // camera's side: D seen directly or through sharp surfaces). Its only term in the
    // estimator: the emission met at the vertex after D (k == 1) with a sharp surface
    // passed on the way (L the smoothing emitter met there). Light of the environment
    // or emitted by a sharp surface itself is not of F.
    // - ALL: everything (the estimator as it was).
    // - WITHOUT_FAMILY: F left out (every L S+ D S* E).
    // - WITHOUT_FAMILY_DIRECT: F left out only where D is seen directly (L S+ D E, no
    //   sharp surface on the camera's side): the part light tracing connects to the
    //   pinhole supplies (read/caustic.hpp); F through sharp surfaces (L S+ D S+ E)
    //   stays here.
    enum class Count { ALL, WITHOUT_FAMILY, WITHOUT_FAMILY_DIRECT };

    // The mark of a line (11): k, the smoothing events so far, is the loop's index; the
    // sharp surfaces since the last one are the event's passage (tracers follow them).
    // One path's estimate of pixel (i, j), sample s, its walk cut after cut_events
    // events (0: the tracer's cut, walk_cut of the scene; a check may pass its own
    // number). Tracer: trace_camera(o, d, depth), trace_from(event, d, depth) (a
    // shadow line without the depth), sample(event, u), response(event, toward),
    // light(u, uv, x), total_light_area(), cut(), is(event, light). Each line carries
    // the optical depth -ln(1 - u) keyed by its event and the purpose flight
    // (docs/implementation.md 13); a shadow line carries the transmittance it met.
    template <class Tracer>
    Colour estimate_path(const Tracer& tr, const Camera& cam, int i, int j, int s,
                         PathStats& stats, Direct direct = Direct::NEXT_EVENT,
                         int cut_events = 0, Count count = Count::ALL) {
        const std::uint64_t stream =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(cam.width) +
            static_cast<std::uint64_t>(i);
        const std::uint64_t sample = static_cast<std::uint64_t>(s);
        auto u = [&](int event, Purpose p) {
            return keyed_uniform(stream, sample, static_cast<std::uint64_t>(event), p);
        };
        Colour L{}, weight{1.0, 1.0, 1.0};
        const Real area = tr.total_light_area();
        const int cut = cut_events > 0 ? cut_events : tr.cut();
        auto flight = [&](int event) {
            return flight_depth(u(event, PURPOSE_FLIGHT));
        };
        PathEvent ev = tr.trace_camera(cam.eye, camera_direction(cam, i, j), flight(0));
        stats.paths += 1;
        // Sharp surfaces on the camera's side of D, the first smoothing vertex.
        const int camera_sharp = ev.passage.sharp;
        for (int k = 0; k < cut; ++k) {
            // The sharp surfaces passed on the way (11): their emission (never drawn by
            // next-event estimation) counts; the line's weight takes the passage's.
            const Passage& ps = ev.passage;
            L = L + weight * ps.emitted;
            weight = weight * ps.weight;
            if (ev.kind != PathEvent::SURFACE) {
                // The environment comes back along a line that goes to the sink (4.1).
                if (ev.kind == PathEvent::SINK) {
                    L = L + weight * tr.environment();
                }
                return L;
            }
            const SurfaceEvent& at = ev.surface;
            // Emission at a smoothing vertex: for the camera's line, after a sharp
            // surface since the last smoothing event, or in the walk's own form.
            const bool family =
                k == 1 && ps.sharp > 0 &&
                (count == Count::WITHOUT_FAMILY ||
                 (count == Count::WITHOUT_FAMILY_DIRECT && camera_sharp == 0));
            if ((k == 0 || ps.sharp > 0 || direct == Direct::WALK) && !family) {
                L = L + weight * at.emitted;
            }
            if (direct == Direct::NEXT_EVENT && area > 0.0) {
                // A point uniform in the solid angle its emitter subtends at the event:
                // it carries Le cos solid angle / P(emitter), bounded however near (7).
                const LightPoint lp = tr.light(
                    u(k, PURPOSE_EMITTER),
                    {u(k, PURPOSE_EMITTER_U), u(k, PURPOSE_EMITTER_V)}, at.point);
                if (lp.weight > 0.0) {
                    const Vec3 wn = lp.direction;
                    // pi times the event's density toward wn (a surface's cosine).
                    const Real cos_p = tr.response(ev, wn);
                    if (cos_p > 0.0) {
                        stats.shadow_rays += 1;
                        const PathEvent shadow = tr.trace_from(ev, wn);
                        if (tr.is(shadow, lp)) {
                            L = L + (cos_p * lp.weight / PI * weight) *
                                        (at.rho * lp.emitted) * shadow.passage.weight;
                        }
                    }
                }
            }
            weight = weight * at.rho;
            if (k == cut - 1) {
                stats.cut += std::max({weight.x, weight.y, weight.z});
                return L;
            }
            const Vec3 d =
                tr.sample(ev, {u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)});
            ev = tr.trace_from(ev, d, flight(k + 1));
        }
        return L;
    }

    // A picture: per pixel (rows from the top) the mean of the samples and the standard
    // error of that mean, three channels each.
    struct Rendering {
        int width = 0, height = 0, samples = 0;
        std::vector<Real> mean, error;
        PathStats stats;
    };

    template <class Tracer>
    Rendering render(const Tracer& tr, const Camera& cam, int samples,
                     Direct direct = Direct::NEXT_EVENT, int cut_events = 0,
                     Count count = Count::ALL) {
        Rendering out;
        out.width = cam.width;
        out.height = cam.height;
        out.samples = samples;
        const int n = cam.width * cam.height;
        out.mean.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.error.assign(static_cast<std::size_t>(3 * n), 0.0);
#pragma omp parallel
        {
            PathStats local;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                const int i = p % cam.width, j = p / cam.width;
                Colour sum{}, sq{};
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(tr, cam, i, j, s, local, direct,
                                                   cut_events, count);
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[ch] / samples;
                    const Real var =
                        samples > 1 ? std::max<Real>(0.0, (sq[ch] / samples - m * m)) *
                                          samples / (samples - 1)
                                    : 0.0;
                    out.mean[static_cast<std::size_t>(3 * p + ch)] = m;
                    out.error[static_cast<std::size_t>(3 * p + ch)] =
                        std::sqrt(var / samples);
                }
            }
            guard::flush();
#pragma omp critical
            {
                out.stats.cut += local.cut;
                out.stats.paths += local.paths;
                out.stats.shadow_rays += local.shadow_rays;
            }
        }
        return out;
    }

}  // namespace bolt
