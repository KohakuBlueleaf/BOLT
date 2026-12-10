// The camera's estimator (docs/implementation.md 5 and 7, the control): next-event
// estimation at every surface event, one point on an emitter chosen by area over all
// emitters; cosine sampling with weight rho; an emitter met by a ray counts only for
// the camera's own ray; no Russian roulette; a path is cut after 64 events and its cut
// weight reported. It is written once over a tracer, so the control and the traced
// estimator differ only in how a ray finds its first event. Every random number is
// keyed by (pixel, sample, event, purpose).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#include "bolt/cells/cell.hpp"
#include "bolt/cells/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"

namespace bolt {

    // The first event of a ray: an owned surface point (the tracer's handle in cell and
    // surface.piece), absorbed (a surface met from behind), or the sink.
    struct PathEvent {
        enum Kind { SURFACE, ABSORBED, SINK };
        Kind kind = SINK;
        int cell = -1;
        SurfaceEvent surface;
    };

    // A point on an emitter, with the handle of the surface it lies on.
    struct LightPoint {
        int cell = -1, piece = -1;
        Vec3 point, normal;
        Colour emitted;
    };

    constexpr int MAX_EVENTS = 64;

    // How the direct light is taken: by next-event estimation (the estimator), or by
    // the walk's own form, the emitted radiance counted wherever the walk meets it, at
    // every event, with no emitter point drawn (docs/implementation.md 7; for checks
    // only).
    enum class Direct { NEXT_EVENT, WALK };

    // The camera ray through the centre of pixel (i, j).
    Vec3 camera_direction(const Camera& c, int i, int j);

    // The index of the interval of the cumulative areas cdf that holds u * total.
    int choose_by_area(const std::vector<double>& cdf, double u);

    struct PathStats {
        double cut =
            0.0;  // the largest channel of the weight carried at the cut, summed
        long paths = 0;
        long shadow_rays = 0;
    };

    // One path's estimate of pixel (i, j), sample s. Tracer: trace_camera(o, d),
    // trace_from(event, d), sample(event, u), light(u, uv), total_light_area(),
    // is(event, light).
    template <class Tracer>
    Colour estimate_path(const Tracer& tr, const Camera& cam, int i, int j, int s,
                         PathStats& stats, Direct direct = Direct::NEXT_EVENT) {
        const std::uint64_t stream =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(cam.width) +
            static_cast<std::uint64_t>(i);
        const std::uint64_t sample = static_cast<std::uint64_t>(s);
        auto u = [&](int event, Purpose p) {
            return keyed_uniform(stream, sample, static_cast<std::uint64_t>(event), p);
        };
        Colour L{}, weight{1.0, 1.0, 1.0};
        const double area = tr.total_light_area();
        PathEvent ev = tr.trace_camera(cam.eye, camera_direction(cam, i, j));
        stats.paths += 1;
        for (int k = 0; k < MAX_EVENTS; ++k) {
            if (ev.kind != PathEvent::SURFACE) {
                // The environment comes back along a line that goes to the sink (4.1).
                if (ev.kind == PathEvent::SINK) {
                    L = L + weight * tr.environment();
                }
                return L;
            }
            const SurfaceEvent& at = ev.surface;
            if (k == 0 || direct == Direct::WALK) {
                L = L + weight * at.emitted;
            }
            if (direct == Direct::NEXT_EVENT && area > 0.0) {
                const LightPoint lp =
                    tr.light(u(k, PURPOSE_EMITTER),
                             {u(k, PURPOSE_EMITTER_U), u(k, PURPOSE_EMITTER_V)});
                const Vec3 w = lp.point - at.point;
                const double d2 = dot(w, w);
                const Vec3 wn = (1.0 / std::sqrt(d2)) * w;
                const double cos_p = dot(at.normal, wn), cos_e = -dot(lp.normal, wn);
                if (cos_p > 0.0 && cos_e > 0.0) {
                    stats.shadow_rays += 1;
                    if (tr.is(tr.trace_from(ev, wn), lp)) {
                        const double g = cos_p * cos_e / d2 * area / PI;
                        L = L + (g * weight) * (at.rho * lp.emitted);
                    }
                }
            }
            weight = weight * at.rho;
            if (k == MAX_EVENTS - 1) {
                stats.cut += std::max({weight.x, weight.y, weight.z});
                return L;
            }
            const Vec3 d =
                tr.sample(ev, {u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)});
            ev = tr.trace_from(ev, d);
        }
        return L;
    }

    // A picture: per pixel (rows from the top) the mean of the samples and the standard
    // error of that mean, three channels each.
    struct Rendering {
        int width = 0, height = 0, samples = 0;
        std::vector<double> mean, error;
        PathStats stats;
    };

    template <class Tracer>
    Rendering render(const Tracer& tr, const Camera& cam, int samples,
                     Direct direct = Direct::NEXT_EVENT) {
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
                    const Colour c = estimate_path(tr, cam, i, j, s, local, direct);
                    sum = sum + c;
                    sq = sq + c * c;
                }
                for (int ch = 0; ch < 3; ++ch) {
                    const double m = sum[ch] / samples;
                    const double var = samples > 1
                                           ? std::max(0.0, (sq[ch] / samples - m * m)) *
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
