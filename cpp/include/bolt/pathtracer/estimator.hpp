// The camera's estimator (docs/implementation.md 5 and 7, the control): next-event
// estimation at every surface event, one point on an emitter chosen by area over all
// emitters; cosine sampling with weight rho; an emitter met by a ray counts only for
// the camera's own ray; no Russian roulette; a path is cut after 64 events and its cut
// weight reported. It is written once over a tracer, so the control and the traced
// estimator differ only in how a ray finds its first event. Every random number is
// keyed by (pixel, sample, event, purpose).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "bolt/frontend/triangles/cell.hpp"
#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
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
        // holds its point, its albedo as rho, and piece -1. The control also gives
        // `along` at a surface event.
        int medium = -1;
        Vec3 along{};
        // False if the surface is of the glTF model (13.1): its law, not the albedo,
        // answers the event. Only a tracer that holds such surfaces sets it.
        bool lambert = true;
        // The weight absorbed by the stop of a chain of sharp events (the largest channel of the
        // path's weight there): 0 for any other end.
        Real cut = 0.0;
    };

    // The state of a path's roulette (docs/implementation.md 7): `from` N, the first N events never end by it; `events`
    // the events counted so far (every smoothing event and every sharp event of a passage); `reference` w_N, the
    // largest channel of the weight when the roulette began (1 for N = 0).
    struct Roulette {
        int from = 0;
        int events = 0;
        Real reference = 1.0;
    };

    // Counts one event whose weight has the largest channel w and returns the probability q with which the path
    // survives it: 1 while the event is one of the first N (the weight after event N is kept as the reference), else
    // min(1, w / reference), and 0 for a weight of 0. The caller draws one keyed number u and, if u < q, divides the
    // weight by q.
    inline Real roulette_survival(Roulette& r, Real w) {
        r.events += 1;
        if (!(w > 0.0)) {
            return 0.0;  // a path that carries nothing adds nothing: ending it is exact
        }
        if (r.events < r.from) {
            return 1.0;
        }
        if (r.events == r.from) {
            r.reference = w;
            return 1.0;
        }
        return w >= r.reference ? Real(1.0) : w / r.reference;
    }

    // The random numbers a glTF surface draws a direction with: the technique and the
    // direction (docs/implementation.md 13.1).
    struct ScatterKey {
        Real lobe = 0.0;
        Vec2 u;
    };

    // A drawn direction, its weight f cos / p and the density p.
    struct Scatter {
        Vec3 direction;
        Colour weight;
        Real pdf = 0.0;
    };

    // f(wo, wi) and the density with which the event's scatter draws wi from wo.
    struct Response {
        Colour f;
        Real pdf = 0.0;
        // |wi . n| against the normal the lobe took (the facing normal, or with vertex
        // normals the glossy one, 13.4).
        Real cosine = 0.0;
    };

    // True for a tracer that holds surfaces of the glTF model: it answers scatter,
    // respond and light_pdf (the control; the cells' contract does not yet).
    template <class Tracer>
    constexpr bool has_law = requires(const Tracer& t, const PathEvent& e, Vec3 v, ScatterKey k) {
        t.scatter(e, v, k);
        t.respond(e, v, v);
        t.light_pdf(e, v);
    };

    // True for a tracer whose lines take the branch of a smooth dielectric by a keyed
    // number (13.2): trace_from(event, d, depth, branch). The control does.
    template <class Tracer>
    constexpr bool has_branch =
        requires(const Tracer& t, const PathEvent& e, Vec3 v, Real r) { t.trace_from(e, v, r, r); };

    // True for a tracer that reads the lamps with no geometry and the sky map
    // (docs/implementation.md 1.3): lamps() gives their connections and what a line that
    // leaves the scene finds, unoccluded(event, d, distance) what a connection keeps. The
    // control does.
    template <class Tracer>
    constexpr bool has_lamps = requires(const Tracer& t, const PathEvent& e, Vec3 v, Real r) {
        t.lamps();
        t.unoccluded(e, v, r);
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

    // How the direct light is taken (docs/implementation.md 7 and 13.1):
    // - NEXT_EVENT (the estimator): next-event estimation at a Lambert event; at a glTF
    //   surface next-event estimation and the walk's own next line combined by multiple
    //   importance sampling (the power heuristic);
    // - LIGHT: next-event estimation alone at every event (for checks);
    // - WALK: the walk's own form, the emitted radiance counted wherever the walk meets
    //   it, at every event, with no emitter point drawn (for checks).
    // The lamps with no geometry and the sky (1.3) are taken likewise: the disc of a
    // directional lamp and the sky map by a connection at every event (NEXT_EVENT, LIGHT) and
    // by the line that leaves the scene (WALK; the camera's own line and a line that passed a
    // sharp surface in every form; combined with the connection at a glTF surface under
    // NEXT_EVENT); a point lamp, a spot and a directional lamp of half angle 0 no line meets:
    // they are connected to at every event in every form.
    enum class Direct { NEXT_EVENT, WALK, LIGHT };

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
    Colour estimate_path(const Tracer& tr, const Camera& cam, int i, int j, int s, PathStats& stats,
                         Direct direct = Direct::NEXT_EVENT, int cut_events = 0, Count count = Count::ALL) {
        const std::uint64_t stream =
            static_cast<std::uint64_t>(j) * static_cast<std::uint64_t>(cam.width) + static_cast<std::uint64_t>(i);
        const std::uint64_t sample = static_cast<std::uint64_t>(s);
        auto u = [&](int event, std::uint64_t p) {
            return keyed_uniform(stream, sample, static_cast<std::uint64_t>(event), p);
        };
        Colour L{}, weight{1.0, 1.0, 1.0};
        // The unbiased roulette (docs/implementation.md 7) on the weight the path carries, for the tracer
        // that follows the sharp surfaces by the control's lines: with w the largest channel, the path goes
        // on with probability min(1, w) and the weight divided by it, so the weight never falls below 1.
        // True when the path ends.
        Roulette roulette;
        if constexpr (has_branch<Tracer>) {
            roulette.from = tr.roulette_from();
            roulette.reference = roulette.from == 0 ? Real(1.0) : Real(0.0);
        }
        auto ends_by_roulette = [&](int event) {
            if constexpr (has_branch<Tracer>) {
                const Real w = std::max({weight.x, weight.y, weight.z});
                const Real q = roulette_survival(roulette, w);
                if (q >= 1.0) {
                    return false;
                }
                if (!(u(event, PURPOSE_ROULETTE) < q)) {
                    return true;
                }
                weight = (Real(1.0) / q) * weight;
            }
            return false;
        };
        // The glTF event the line now traced left from, when its hit of an emitter is
        // combined with next-event estimation (13.1): its point and the walk's density.
        bool combined = false;
        Vec3 from;
        Real walk_pdf = 0.0;
        // The weight w_b = p^2 / (p^2 + p_l^2) of the walk's straight hit `hit` of the
        // emitter, p_l its density seen from that event (13.1).
        auto combined_weight = [&](const PathEvent& hit) -> Real {
            if constexpr (has_law<Tracer>) {
                const Real pl = tr.light_pdf(hit, from);
                return walk_pdf * walk_pdf / (walk_pdf * walk_pdf + pl * pl);
            } else {
                return 0.0;
            }
        };
        // In a scene with a surface of the glTF law a path ends once the weight it carries
        // is at most the walk's cut weight (docs/implementation.md 7, "The walk's cut"):
        // the cut by the scene's largest albedo, a metal's 0.996, is far above the albedo
        // of the surfaces a path meets (2000 events against 60). The weight is reported
        // as the cut's. Elsewhere the cut is the events' number alone: a mirror's weight
        // k leaves the pictures' identity A = k B to rounding.
        auto carried_out = [&](Colour w) {
            if constexpr (has_branch<Tracer>) {
                return false;  // the roulette ends the path
            } else if constexpr (has_law<Tracer>) {
                if (!tr.cuts_by_weight()) {
                    return false;
                }
                const Real m = std::max({w.x, w.y, w.z});
                if (m <= numerics().walk_cut_weight) {
                    stats.cut += m;
                    return true;
                }
            }
            return false;
        };
        const Real area = tr.total_light_area();
        // The control's walk ends by the roulette alone; a check's cut_events stays.
        const int cut = cut_events > 0 ? cut_events : has_branch<Tracer> ? std::numeric_limits<int>::max() : tr.cut();
        auto flight = [&](int event) { return flight_depth(u(event, PURPOSE_FLIGHT)); };
        // The line leaving `from` along d for event number `event`: its keyed numbers
        // are the flight's and, for a tracer that has them, the branch's.
        auto follow = [&](const PathEvent& from, Vec3 d, int event) {
            if constexpr (has_branch<Tracer>) {
                return tr.trace_from(from, d, flight(event), u(event, PURPOSE_BRANCH),
                                     std::max({weight.x, weight.y, weight.z}), &roulette);
            } else {
                return tr.trace_from(from, d, flight(event));
            }
        };
        // The piece of the smoothing event the line now traced left from (-1: the camera's).
        int left_piece = -1;
        PathEvent ev = [&] {
            const Vec3 d0 = camera_direction(cam, i, j);
            if constexpr (has_branch<Tracer>) {
                return tr.trace_camera(cam.eye, d0, flight(0), u(0, PURPOSE_BRANCH), &roulette);
            } else {
                return tr.trace_camera(cam.eye, d0, flight(0));
            }
        }();
        stats.paths += 1;
        // Sharp surfaces on the camera's side of D, the first smoothing vertex.
        const int camera_sharp = ev.passage.sharp;
        for (int k = 0; k < cut; ++k) {
            // The weight a chain of sharp events was stopped with is booked (a cut of the walk).
            stats.cut += ev.cut;
            // The sharp surfaces passed on the way (11): their emission (never drawn by
            // next-event estimation) counts; the line's weight takes the passage's.
            const Passage& ps = ev.passage;
            L = L + weight * ps.emitted;
            weight = weight * ps.weight;
            if (ev.kind != PathEvent::SURFACE) {
                // The environment comes back along a line that goes to the sink (4.1).
                if (ev.kind == PathEvent::SINK) {
                    L = L + weight * tr.environment();
                    if constexpr (has_lamps<Tracer>) {
                        // The sky map and the directional lamps' discs (1.3), found by the
                        // line that leaves the scene: whole for the camera's own line, after
                        // a sharp surface and in the walk's own form; not at all where the
                        // event before took them by connection alone; by the power heuristic
                        // where it combined the two.
                        const auto& lamps = tr.lamps();
                        const bool whole = k == 0 || ps.sharp > 0 || direct == Direct::WALK;
                        for (int l = 0; l < lamps.count(); ++l) {
                            if (lamps.delta(l) || (!whole && !combined)) {
                                continue;
                            }
                            Real w = 1.0;
                            if (!whole) {
                                const Real pl = lamps.pdf(l, ev.along);
                                w = walk_pdf * walk_pdf / (walk_pdf * walk_pdf + pl * pl);
                            }
                            L = L + (w * weight) * lamps.radiance(l, ev.along);
                        }
                    }
                }
                return L;
            }
            const SurfaceEvent& at = ev.surface;
            // Emission at a smoothing vertex: for the camera's line, after a sharp
            // surface since the last smoothing event, or in the walk's own form.
            const bool family =
                k == 1 && ps.sharp > 0 &&
                (count == Count::WITHOUT_FAMILY || (count == Count::WITHOUT_FAMILY_DIRECT && camera_sharp == 0));
            // A surface that lies in the plane of the event the line left, facing the other way (two-depths rule,
            // docs 2), has no solid angle for a connection: its emission is the walk's own hit.
            bool gap = false;
            if constexpr (has_branch<Tracer>) {
                gap = k > 0 && ps.sharp == 0 && left_piece >= 0 && tr.coplanar(left_piece, at.piece);
            }
            if ((k == 0 || ps.sharp > 0 || direct == Direct::WALK || gap) && !family) {
                L = L + weight * at.emitted;
            } else if (combined && ps.sharp == 0) {
                // The walk's straight hit from a glTF surface, weighted against
                // next-event estimation's density there (13.1).
                L = L + (combined_weight(ev) * weight) * at.emitted;
            }
            const bool lambert = !has_law<Tracer> || ev.lambert;
            const Vec3 wo = -1.0 * ev.along;
            if (direct != Direct::WALK && area > 0.0) {
                // A point uniform in the solid angle its emitter subtends at the event:
                // it carries Le cos solid angle / P(emitter), bounded however near (7).
                const LightPoint lp =
                    tr.light(u(k, PURPOSE_EMITTER), {u(k, PURPOSE_EMITTER_U), u(k, PURPOSE_EMITTER_V)}, at.point);
                if (lp.weight > 0.0) {
                    const Vec3 wn = lp.direction;
                    // Lambert: pi times the event's density toward wn (a surface's
                    // cosine). A glTF surface: its law answers (13.1, 13.3), the cosine
                    // being the one against the facing normal, of either side (a
                    // transmission); the law's density is 0 where it has no lobe.
                    Real cos_p = 0.0;
                    Response r;
                    if (lambert) {
                        cos_p = tr.response(ev, wn);
                    } else if constexpr (has_law<Tracer>) {
                        r = tr.respond(ev, wo, wn);
                        cos_p = r.pdf > 0.0 ? r.cosine : Real(0.0);
                    }
                    if (cos_p > 0.0) {
                        stats.shadow_rays += 1;
                        const PathEvent shadow = [&] {
                            if constexpr (has_lamps<Tracer>) {
                                return tr.shadow_from(ev, wn, lp);
                            } else {
                                return tr.trace_from(ev, wn);
                            }
                        }();
                        if (tr.is(shadow, lp)) {
                            if (lambert) {
                                L = L +
                                    (cos_p * lp.weight / PI * weight) * (at.rho * lp.emitted) * shadow.passage.weight;
                            } else {
                                // With the walk's line combined by the power heuristic
                                // (13.1).
                                const Real pl = 1.0 / lp.weight;
                                const Real w = direct == Direct::NEXT_EVENT ? pl * pl / (pl * pl + r.pdf * r.pdf) : 1.0;
                                L = L + (cos_p * lp.weight * w * weight) * (r.f * lp.emitted) * shadow.passage.weight;
                            }
                        }
                    }
                }
            }
            if constexpr (has_lamps<Tracer>) {
                // The lamps with no geometry and the sky (1.3): a connection to each. Its
                // keyed numbers are the event's and the lamp's.
                const auto& lamps = tr.lamps();
                for (int l = 0; l < lamps.count(); ++l) {
                    const bool delta = lamps.delta(l);
                    if (!delta && direct == Direct::WALK) {
                        continue;
                    }
                    const std::uint64_t slot =
                        (static_cast<std::uint64_t>(l + 1) << 32) | static_cast<std::uint64_t>(k);
                    const auto ld = lamps.toward(l, at.point,
                                                 Vec2{keyed_uniform(stream, sample, slot, PURPOSE_EMITTER_U),
                                                      keyed_uniform(stream, sample, slot, PURPOSE_EMITTER_V)});
                    if (!(ld.value.x > 0.0 || ld.value.y > 0.0 || ld.value.z > 0.0)) {
                        continue;
                    }
                    Real cos_p = 0.0;
                    Response r;
                    if (lambert) {
                        cos_p = tr.response(ev, ld.direction);
                    } else {
                        r = tr.respond(ev, wo, ld.direction);
                        cos_p = r.pdf > 0.0 ? r.cosine : Real(0.0);
                    }
                    if (!(cos_p > 0.0)) {
                        continue;
                    }
                    stats.shadow_rays += 1;
                    const Colour seen = tr.unoccluded(ev, ld.direction, ld.distance);
                    if (!(seen.x > 0.0)) {
                        continue;
                    }
                    if (lambert) {
                        L = L + (cos_p / PI * weight) * (at.rho * ld.value) * seen;
                    } else {
                        const Real w = !delta && direct == Direct::NEXT_EVENT
                                           ? ld.pdf * ld.pdf / (ld.pdf * ld.pdf + r.pdf * r.pdf)
                                           : Real(1.0);
                        L = L + (cos_p * w * weight) * (r.f * ld.value) * seen;
                    }
                }
            }
            if (lambert) {
                weight = weight * at.rho;
                if (carried_out(weight) || ends_by_roulette(k)) {
                    return L;
                }
                if (k == cut - 1) {
                    stats.cut += std::max({weight.x, weight.y, weight.z});
                    return L;
                }
                const Vec3 d = tr.sample(ev, {u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)});
                combined = false;
                left_piece = at.piece;
                ev = follow(ev, d, k + 1);
                continue;
            }
            if constexpr (has_law<Tracer>) {
                const Scatter sc =
                    tr.scatter(ev, wo, {u(k, PURPOSE_LOBE), {u(k, PURPOSE_DIRECTION_U), u(k, PURPOSE_DIRECTION_V)}});
                if (!(sc.pdf > 0.0)) {
                    return L;
                }
                weight = weight * sc.weight;
                if (carried_out(weight) || ends_by_roulette(k)) {
                    return L;
                }
                combined = direct == Direct::NEXT_EVENT;
                from = at.point;
                walk_pdf = sc.pdf;
                if (k == cut - 1) {
                    // The cut ends the events, not the pair: the line leaving the last
                    // event is still followed for its straight hit, so that the
                    // combined form holds the classes next-event estimation alone
                    // holds.
                    stats.cut += std::max({weight.x, weight.y, weight.z});
                    if (combined) {
                        const PathEvent last = follow(ev, sc.direction, k + 1);
                        if (last.kind == PathEvent::SURFACE && last.passage.sharp == 0) {
                            L = L + (combined_weight(last) * weight) * last.surface.emitted;
                        }
                        if constexpr (has_lamps<Tracer>) {
                            // The same for the sky and the discs the line finds (1.3).
                            if (last.kind == PathEvent::SINK && last.passage.sharp == 0) {
                                const auto& lamps = tr.lamps();
                                for (int l = 0; l < lamps.count(); ++l) {
                                    if (lamps.delta(l)) {
                                        continue;
                                    }
                                    const Real pl = lamps.pdf(l, last.along);
                                    L = L + (walk_pdf * walk_pdf / (walk_pdf * walk_pdf + pl * pl) * weight) *
                                                lamps.radiance(l, last.along);
                                }
                            }
                        }
                    }
                    return L;
                }
                left_piece = at.piece;
                ev = follow(ev, sc.direction, k + 1);
            }
        }
        return L;
    }

    // A picture: per pixel (rows from the top) the mean of the samples and the standard
    // error of that mean, three channels each (`error` is the error of each channel's own mean); and per pixel
    // `pixel_error`, the standard error of the mean of the pixel's three channels, from the samples of that mean
    // (the three channels of one path are one sample, not three: the channels' errors are not added in squares).
    struct Rendering {
        int width = 0, height = 0, samples = 0;
        std::vector<Real> mean, error, pixel_error;
        PathStats stats;
    };

    // `pixels_done` (if given) counts the pixels whose samples are all taken, for a
    // reader on another thread. `first_sample` is the number of the first sample (the
    // samples' keys are first_sample .. first_sample + samples - 1): batches of one picture
    // with other first samples are independent and add up.
    template <class Tracer>
    Rendering render(const Tracer& tr, const Camera& cam, int samples, Direct direct = Direct::NEXT_EVENT,
                     int cut_events = 0, Count count = Count::ALL, std::atomic<long>* pixels_done = nullptr,
                     int first_sample = 0) {
        Rendering out;
        out.width = cam.width;
        out.height = cam.height;
        out.samples = samples;
        const int n = cam.width * cam.height;
        out.mean.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.error.assign(static_cast<std::size_t>(3 * n), 0.0);
        out.pixel_error.assign(static_cast<std::size_t>(n), 0.0);
#pragma omp parallel
        {
            PathStats local;
#pragma omp for schedule(dynamic, 16)
            for (int p = 0; p < n; ++p) {
                const int i = p % cam.width, j = p / cam.width;
                Colour sum{}, sq{};
                Real sum_v = 0.0, sq_v = 0.0;
                for (int s = 0; s < samples; ++s) {
                    const Colour c = estimate_path(tr, cam, i, j, first_sample + s, local, direct, cut_events, count);
                    sum = sum + c;
                    sq = sq + c * c;
                    const Real v = (c.x + c.y + c.z) / 3.0;
                    sum_v += v;
                    sq_v += v * v;
                }
                const Real mv = sum_v / samples;
                const Real var_v =
                    samples > 1 ? std::max<Real>(0.0, (sq_v / samples - mv * mv)) * samples / (samples - 1) : 0.0;
                out.pixel_error[static_cast<std::size_t>(p)] = std::sqrt(var_v / samples);
                for (int ch = 0; ch < 3; ++ch) {
                    const Real m = sum[ch] / samples;
                    const Real var =
                        samples > 1 ? std::max<Real>(0.0, (sq[ch] / samples - m * m)) * samples / (samples - 1) : 0.0;
                    out.mean[static_cast<std::size_t>(3 * p + ch)] = m;
                    out.error[static_cast<std::size_t>(3 * p + ch)] = std::sqrt(var / samples);
                }
                if (pixels_done != nullptr) {
                    pixels_done->fetch_add(1, std::memory_order_relaxed);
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
