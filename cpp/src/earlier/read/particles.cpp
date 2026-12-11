#include "bolt/earlier/read/particles.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

#include <omp.h>

#include "bolt/frontend/triangles/guard.hpp"
#include "bolt/frontend/triangles/ownership.hpp"
#include "bolt/frontend/triangles/primitive.hpp"
#include "bolt/frontend/triangles/surface_law.hpp"
#include "bolt/core/keyed.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/geometry/region.hpp"
#include "bolt/geometry/region_index.hpp"
#include "bolt/material/medium.hpp"
#include "bolt/earlier/read/control.hpp"
#include "bolt/earlier/read/sum.hpp"

namespace bolt {

    namespace {

        constexpr std::uint64_t PARTICLE_STREAM = 1ULL << 48;

        // The owner of point p of triangle i and the face of the owner it lies in (or
        // -1).
        struct Owner {
            int region = -1, face = -1;
        };

        Owner owner_of(const Scene& s, int i, Vec3 p) {
            Owner o;
            if (point_owner_count(s, i, p, &o.region) != 1) {
                o.region = -1;
                return o;
            }
            o.face = face_lying_in(s.regions[static_cast<std::size_t>(o.region)],
                                   s.triangles[static_cast<std::size_t>(i)].p);
            return o;
        }

        // The end of a segment as the control found it: the triangle met (or -1 for the
        // sink), the point, from behind or not, and the point's owner.
        struct SegmentEnd {
            int hit = -1;
            Vec3 point;
            bool back = false;
            Owner owner;
        };

        Crossing crossing(const Scene& s, int r, int f, bool into, Vec3 q) {
            const Region& reg = s.regions[static_cast<std::size_t>(r)];
            Crossing c;
            c.region = r;
            c.face = f;
            c.into = into;
            c.point = q;
            c.st = face_coords(reg, f, region_local(reg, q));
            return c;
        }

        bool is_across(const FacesAcross& across, int r, int f, int b, int g) {
            for (const auto& [rb, fb] :
                 across[static_cast<std::size_t>(r)][static_cast<std::size_t>(f)]) {
                if (rb == b && fb == g) {
                    return true;
                }
            }
            return false;
        }

        // The crossings of the segment from o (owned as `own`) along d to its end,
        // found by the global walk's own rules: out of a region at the face its exit
        // reaches, into the region across that face point, else through the empty space
        // to the first face entered; the segment's ends are taken from the owners, not
        // from a distance.
        void walk_crossings(const Scene& s, const FacesAcross& across,
                            const RegionIndex& index, Vec3 o, Owner own, Vec3 d,
                            Real t_end, const SegmentEnd& end,
                            std::vector<Crossing>& out) {
            const auto& regions = s.regions;
            const int target = end.hit >= 0 && !end.back ? end.owner.face : -1;
            int inside = own.region, face = -1, held = 0;
            Vec2 st;
            Vec3 q = o;
            Real t = 0.0;
            auto step_across = [&](int r, int f, Vec3 at) {
                out.push_back(crossing(s, r, f, false, at));
                inside =
                    region_across(regions, across, index, r, f, at, &face, &st, &held);
                if (inside >= 0) {
                    out.push_back(crossing(s, inside, face, true, at));
                }
            };
            // A line that leaves a surface lying in a face of its owner leaves the region
            // through that face, unless it goes inward (a refraction into a body, 13.2:
            // a smooth dielectric's surface lies in the faces of its tight region).
            if (own.region >= 0 && own.face >= 0 &&
                dot(d, regions[static_cast<std::size_t>(own.region)].face(own.face).normal) >
                    0.0) {
                step_across(own.region, own.face, o);
            }
            for (int guard_steps = 0; guard_steps < 100000; ++guard_steps) {
                if (inside >= 0) {
                    const Region& r = regions[static_cast<std::size_t>(inside)];
                    const RegionExit ex = region_exit(r, region_local(r, q),
                                                      region_local_direction(r, d));
                    if (end.hit >= 0 && inside == end.owner.region &&
                        ex.face == end.owner.face) {
                        return;  // the surface lying in that face, met from behind
                    }
                    const Vec3 at = region_world(r, ex.point);
                    if (target >= 0 &&
                        is_across(across, inside, ex.face, end.owner.region, target)) {
                        out.push_back(crossing(s, inside, ex.face, false, at));
                        out.push_back(
                            crossing(s, end.owner.region, target, true, end.point));
                        return;
                    }
                    if (t + ex.t >= t_end) {
                        return;
                    }
                    t += ex.t;
                    q = at;
                    step_across(inside, ex.face, at);
                    continue;
                }
                RegionExit entry;
                const int hit = index.first_entry(q, d, &entry);
                if (hit < 0) {
                    return;
                }
                if (target >= 0 && hit == end.owner.region && entry.face == target) {
                    out.push_back(crossing(s, hit, target, true, end.point));
                    return;
                }
                if (t + entry.t >= t_end) {
                    return;
                }
                t += entry.t;
                q = region_world(regions[static_cast<std::size_t>(hit)], entry.point);
                out.push_back(crossing(s, hit, entry.face, true, q));
                inside = hit;
            }
        }

        // A ledger in compensated sums (its identity holds to the rounding of its terms
        // at any thread count).
        struct Tally {
            long particles = 0, unowned_events = 0;
            ColourSum emitted, entered, absorbed, sink, cut;
            std::vector<ColourSum> region_emitted, region_absorbed, region_cut, region_in,
                region_out;
            explicit Tally(std::size_t nr)
                : region_emitted(nr),
                  region_absorbed(nr),
                  region_cut(nr),
                  region_in(nr),
                  region_out(nr) {}
            void merge(const Tally& o) {
                particles += o.particles;
                unowned_events += o.unowned_events;
                emitted.add(o.emitted.value());
                entered.add(o.entered.value());
                absorbed.add(o.absorbed.value());
                sink.add(o.sink.value());
                cut.add(o.cut.value());
                for (std::size_t r = 0; r < region_in.size(); ++r) {
                    region_emitted[r].add(o.region_emitted[r].value());
                    region_absorbed[r].add(o.region_absorbed[r].value());
                    region_cut[r].add(o.region_cut[r].value());
                    region_in[r].add(o.region_in[r].value());
                    region_out[r].add(o.region_out[r].value());
                }
            }
        };

        void add(std::vector<ColourSum>& v, int r, Colour c) {
            v[static_cast<std::size_t>(r)].add(c);
        }

    }  // namespace

    namespace {

        // The sphere about the regions' corners: its centre and radius.
        void bounding_sphere(const Scene& s, Vec3* centre, Real* radius) {
            Vec3 lo{std::numeric_limits<Real>::max(), std::numeric_limits<Real>::max(),
                    std::numeric_limits<Real>::max()},
                hi{-std::numeric_limits<Real>::max(), -std::numeric_limits<Real>::max(),
                   -std::numeric_limits<Real>::max()};
            std::vector<Vec3> corners;
            for (const Region& r : s.regions) {
                std::vector<Vec3> mine;
                if (r.is_box()) {
                    for (int k = 0; k < 8; ++k) {
                        Vec3 p = r.centre;
                        for (int a = 0; a < 3; ++a) {
                            p = p +
                                (((k >> a) & 1) ? r.half[a] : -r.half[a]) * r.axis[a];
                        }
                        mine.push_back(p);
                    }
                } else {
                    for (int f = 0; f < r.face_count(); ++f) {
                        for (const Vec3& p : r.polygon(f)) {
                            mine.push_back(p);
                        }
                    }
                }
                for (const Vec3& p : mine) {
                    corners.push_back(p);
                    lo = {std::min(lo.x, p.x), std::min(lo.y, p.y),
                          std::min(lo.z, p.z)};
                    hi = {std::max(hi.x, p.x), std::max(hi.y, p.y),
                          std::max(hi.z, p.z)};
                }
            }
            *centre = 0.5 * (lo + hi);
            *radius = 0.0;
            for (const Vec3& p : corners) {
                *radius = std::max(*radius, length(p - *centre));
            }
        }

        // The region whose inside holds the point p, or -1 (the empty space, or a boundary).
        int region_holding(const Scene& s, Vec3 p) {
            for (std::size_t r = 0; r < s.regions.size(); ++r) {
                const Region& reg = s.regions[r];
                bool inside = true;
                for (int f = 0; f < reg.face_count() && inside; ++f) {
                    const Region::Plane pl = reg.plane(f);
                    inside = dot(pl.normal, p - pl.point) < 0.0;
                }
                if (inside) {
                    return static_cast<int>(r);
                }
            }
            return -1;
        }

        // LAMPS: the sources inside the scene (the emitters, the point and spot lamps).
        // ENVIRONMENT: the sources beyond it (the constant environment or the sky map, the
        // directional lamps), whose particles enter across a disc that covers the scene.
        enum class Source { LAMPS, ENVIRONMENT };

        constexpr std::uint64_t ENVIRONMENT_STREAM = PARTICLE_STREAM + (1ULL << 47);
        constexpr int START_EVENT = 1000;

        ParticleLedger trace(
            const Scene& s, Source source, long count, long first,
            const std::function<void(int, const Crossing&)>& on_crossing) {
            const ControlTracer tr(s);
            for (const Medium& m : s.media) {
                if (m.emitted.x > 0.0 || m.emitted.y > 0.0 || m.emitted.z > 0.0) {
                    throw std::invalid_argument(
                        "particles from an emitting medium are not built yet");
                }
            }
            const FacesAcross across = faces_across(s.regions);
            const RegionIndex index(s.regions);
            const std::size_t nr = s.regions.size();
            Tally total(nr);
            ParticleLedger out;
            out.region_emitted.assign(nr, {});
            out.region_absorbed.assign(nr, {});
            out.region_cut.assign(nr, {});
            out.region_in.assign(nr, {});
            out.region_out.assign(nr, {});
            const Real power = tr.total_source_power();
            const Colour env = s.environment;
            Vec3 centre;
            Real radius = 0.0;
            bounding_sphere(s, &centre, &radius);
            // The sources beyond the scene, by their power through a unit of the disc's area
            // (the channels' sum): the constant environment (-1: 4 pi L), then the lamps'
            // outer ones (a directional lamp's E, the integral of the sky map).
            const LampLight& lamps = tr.lamps();
            std::vector<int> outer;
            std::vector<Real> outer_cdf;
            if (env.x + env.y + env.z > 0.0) {
                outer.push_back(-1);
                outer_cdf.push_back(4.0 * PI * (env.x + env.y + env.z));
            }
            for (int k = 0; k < lamps.outer_count(); ++k) {
                const Real p = lamps.outer_power(k);
                if (p > 0.0) {
                    outer.push_back(k);
                    outer_cdf.push_back((outer_cdf.empty() ? Real(0.0) : outer_cdf.back()) + p);
                }
            }
            const bool none = source == Source::LAMPS ? power <= 0.0 : outer.empty();
            if (none || count <= 0) {
                return out;
            }
#pragma omp parallel
            {
                Tally led(nr);
                const int thread = omp_get_thread_num();
                std::vector<Crossing> cross;
                // Each region's open visit by this particle; the regions it touched.
                struct Visit {
                    bool open = false, born = false;
                    int events = 0, face = -1;
                    Vec2 st;
                    Vec3 direction;
                    int sharp_events = 0;
                };
                std::vector<Visit> visit(nr);
                std::vector<int> touched;
#pragma omp for schedule(dynamic, 256)
                for (long n = 0; n < count; ++n) {
                    const std::uint64_t key =
                        (source == Source::LAMPS ? PARTICLE_STREAM
                                                 : ENVIRONMENT_STREAM) +
                        static_cast<std::uint64_t>(first + n);
                    auto u = [&](int event, Purpose p) {
                        return keyed_uniform(key, 0, static_cast<std::uint64_t>(event),
                                             p);
                    };
                    for (int r : touched) {
                        visit[static_cast<std::size_t>(r)] = Visit{};
                    }
                    touched.clear();
                    PathEvent ev;
                    Owner own;
                    Colour flux;
                    Vec3 o, d;
                    int crossed = 0;  // the crossings reported so far of this particle
                    int skip = -1;
                    if (source == Source::LAMPS) {
                        const LightPoint lp = tr.light_by_power(
                            u(0, PURPOSE_EMITTER),
                            {u(0, PURPOSE_EMITTER_U), u(0, PURPOSE_EMITTER_V)});
                        flux = tr.source_flux(lp, count);
                        const bool lamp = lp.piece < 0;
                        if (lamp) {
                            // A point or a spot lamp (1.3): born at its place, in the region
                            // that holds it or in the empty space.
                            own = Owner{region_holding(s, lp.point), -1};
                        } else {
                            // A partly covered emitter emits its coverage of its light (13.5).
                            flux = tr.coverage(lp.piece, lp.point) * flux;
                            ev = tr.event(lp.piece, lp.point, false);
                            own = owner_of(s, lp.piece, lp.point);
                        }
                        led.particles += 1;
                        led.emitted.add(flux);
                        if (own.region >= 0) {
                            add(led.region_emitted, own.region, flux);
                            Visit& v = visit[static_cast<std::size_t>(own.region)];
                            v.open = true;
                            v.born = true;
                            touched.push_back(own.region);
                        } else if (!lamp) {
                            led.unowned_events += 1;
                        }
                        o = lp.point;
                        if (lamp) {
                            d = lamps.inner_direction(lp.cell, {u(0, PURPOSE_DIRECTION_U), u(0, PURPOSE_DIRECTION_V)});
                        } else {
                            d = tr.sample(
                                ev, {u(0, PURPOSE_DIRECTION_U), u(0, PURPOSE_DIRECTION_V)});
                            skip = tr.planes()[static_cast<std::size_t>(lp.piece)];
                        }
                    } else {
                        // The source by its power; its direction (the constant
                        // environment's uniform on the sphere, a directional lamp's its own
                        // or one of its disc, the sky's by its map), a point uniform on the
                        // disc of radius R across it, behind the scene.
                        const int chosen = outer[static_cast<std::size_t>(
                            outer.size() == 1 ? 0 : choose_by_area(outer_cdf, u(START_EVENT + 1, PURPOSE_EMITTER)))];
                        Colour colour = env;
                        if (chosen < 0) {
                            const Real cz = 1.0 - 2.0 * u(START_EVENT, PURPOSE_EMITTER);
                            const Real phi = 2.0 * PI * u(START_EVENT, PURPOSE_EMITTER_U);
                            const Real sz = std::sqrt(std::max<Real>(0.0, 1.0 - cz * cz));
                            d = {sz * std::cos(phi), sz * std::sin(phi), cz};
                        } else {
                            d = lamps.outer_direction(chosen, {u(START_EVENT, PURPOSE_EMITTER), u(START_EVENT, PURPOSE_EMITTER_U)}, &colour);
                        }
                        // Two axes across d (any pair: the disc is uniform about d).
                        const Vec3 a = std::abs(d.x) < 0.5 ? Vec3{1.0, 0.0, 0.0}
                                                           : Vec3{0.0, 1.0, 0.0};
                        const Vec3 t1 = normalize(a - dot(a, d) * d),
                                   t2 = bolt::cross(d, t1);
                        const Real rr =
                            radius * std::sqrt(u(START_EVENT, PURPOSE_EMITTER_V));
                        const Real psi = 2.0 * PI * u(START_EVENT, PURPOSE_DIRECTION_U);
                        o = centre - radius * d + (rr * std::cos(psi)) * t1 +
                            (rr * std::sin(psi)) * t2;
                        // Every particle carries the sources' power over the count (the
                        // channels' sum), in the colour of its own source.
                        flux = (PI * radius * radius * outer_cdf.back() /
                                (static_cast<Real>(count) * (colour.x + colour.y + colour.z))) *
                               colour;
                        led.particles += 1;
                    }
                    // The largest channel of the flux the particle starts with: the walk's
                    // cut by weight is relative to it.
                    const Real born = std::max({flux.x, flux.y, flux.z});
                    bool scattered = false, entered = source == Source::LAMPS;
                    // Sharp surfaces met since the last smoothing event (or the
                    // emission); a branch to follow from the last event instead of a
                    // drawn direction.
                    int sharp_since = 0;
                    bool branch = false;
                    // A glTF surface's drawn direction (13.1, 13.2), taken at the next
                    // step, and whether the particle is inside a body.
                    bool drawn = false, inside = false, ended = false;
                    Vec3 drawn_d;
                    for (int k = 0;; ++k) {
                        if (k > 0) {
                            o = ev.surface.point;
                            d = drawn    ? drawn_d
                                : branch ? sharp_branch(ev.surface.normal, d)
                                         : tr.sample(ev, {u(k, PURPOSE_DIRECTION_U),
                                                          u(k, PURPOSE_DIRECTION_V)});
                            drawn = false;
                            skip = ev.surface.piece < 0
                                       ? -1
                                       : tr.planes()[static_cast<std::size_t>(
                                             ev.surface.piece)];
                        }
                        Real t;
                        bool back = false;
                        int hit = tr.nearest(o, d, skip, t, back);
                        // Opacity (13.5): the particle meets the covering part of a partly
                        // covered surface with the probability of its coverage and goes on
                        // straight otherwise; a pass is no event and ends no segment (its
                        // keyed number is the event's and the pass's).
                        Vec3 hit_from = o;
                        if (hit >= 0) {
                            Real before = 0.0;
                            for (int passed = 0;; ++passed) {
                                const Real a = tr.coverage(hit, hit_from + t * d);
                                if (!(a < 1.0) || keyed_uniform(key, static_cast<std::uint64_t>(1 + passed), static_cast<std::uint64_t>(k), PURPOSE_BRANCH) < a) {
                                    break;
                                }
                                before += t;
                                hit_from = hit_from + t * d;
                                const int through = tr.planes()[static_cast<std::size_t>(hit)];
                                hit = tr.nearest(hit_from, d, through, t, back);
                                if (hit < 0) {
                                    break;
                                }
                            }
                            if (hit >= 0) {
                                t += before;
                            }
                        }
                        // The media on the way (13): a flight keyed by the event ends
                        // in one of them before the surface met, or does not.
                        int medium = -1;
                        Real ts = 0.0;
                        if (!s.media.empty()) {
                            Real depth = flight_depth(u(k, PURPOSE_FLIGHT));
                            medium = tr.flight(
                                o, d, hit >= 0 ? t : std::numeric_limits<Real>::infinity(),
                                &depth, &ts);
                        }
                        const bool collide = medium >= 0;
                        const Vec3 p = o + (collide ? ts : t) * d;
                        const Owner next =
                            collide ? Owner{s.media[static_cast<std::size_t>(medium)].region, -1}
                                    : hit >= 0 ? owner_of(s, hit, p) : Owner{};
                        cross.clear();
                        walk_crossings(
                            s, across, index, o, own, d,
                            collide ? ts
                                    : hit >= 0 ? t
                                               : std::numeric_limits<Real>::infinity(),
                            {collide ? -1 : hit, p, back, next}, cross);
                        if (!entered) {
                            if (cross.empty()) {
                                break;  // it meets no region: not booked
                            }
                            entered = true;
                            led.entered.add(flux);
                        }
                        if (!collide && hit >= 0 && next.region < 0) {
                            led.unowned_events += 1;
                        }
                        for (Crossing& c : cross) {
                            c.direction = d;
                            c.flux = flux;
                            c.particle = first + n;
                            c.ordinal = crossed++;
                            c.scattered = scattered;
                            c.sharp_events = sharp_since;
                            c.environment = source == Source::ENVIRONMENT;
                            Visit& v = visit[static_cast<std::size_t>(c.region)];
                            if (c.into) {
                                v = Visit{true, false, 0, c.face, c.st, d, 0};
                                touched.push_back(c.region);
                            } else {
                                c.visit_events = v.events;
                                c.visit_sharp_events = v.sharp_events;
                                c.born_here = v.open && v.born;
                                if (v.open && !v.born) {
                                    c.in_face = v.face;
                                    c.in_st = v.st;
                                    c.in_direction = v.direction;
                                }
                                v = Visit{};
                            }
                            add(c.into ? led.region_in : led.region_out, c.region,
                                c.flux);
                            on_crossing(thread, c);
                        }
                        if (!collide && hit < 0) {
                            led.sink.add(flux);
                            break;
                        }
                        if (collide) {
                            // A scattering: a smoothing event inside the medium's
                            // region, its weight the albedo.
                            ev = tr.scattering(medium, p, d);
                        } else if (tr.glass(hit)) {
                            // A smooth dielectric (13.2), met from either side: an
                            // event of its own point and facing normal.
                            ev = PathEvent{};
                            ev.kind = PathEvent::SURFACE;
                            ev.surface.point = p;
                            ev.surface.piece = hit;
                            ev.surface.back = back;
                            const Vec3 m = tr.frames()[static_cast<std::size_t>(hit)].m;
                            ev.surface.normal = back ? -1.0 * m : m;
                        } else {
                            ev = tr.event(hit, p, back);
                            if (ev.kind != PathEvent::SURFACE) {
                                if (next.region >= 0) {
                                    add(led.region_absorbed, next.region, flux);
                                }
                                led.absorbed.add(flux);
                                break;
                            }
                        }
                        // A sharp surface (11): its branch, flux times its weight; a
                        // smoothing one: a direction drawn. Counted in the owner's
                        // visit.
                        branch = !collide && tr.sharp(hit);
                        if (next.region >= 0) {
                            Visit& v = visit[static_cast<std::size_t>(next.region)];
                            (branch ? v.sharp_events : v.events) += 1;
                        }
                        sharp_since = branch ? sharp_since + 1 : 0;
                        // A rough event (13.1): the direction drawn by the law's mixture
                        // from the arriving one (the law is reciprocal), the flux times
                        // its weight; its keys are the next step's.
                        Colour kept = flux * ev.surface.rho;
                        if (!branch && !ev.lambert) {
                            // The segment inside a frosted body takes its volume's
                            // factor (13.3); the particle carries flux.
                            Colour carried = flux;
                            if (back && tr.transmitting(hit)) {
                                carried = carried * tr.glass_volume(hit, t);
                            }
                            const Scatter sc =
                                tr.scatter(ev, -1.0 * d,
                                           {u(k + 1, PURPOSE_LOBE),
                                            {u(k + 1, PURPOSE_DIRECTION_U),
                                             u(k + 1, PURPOSE_DIRECTION_V)}},
                                           false);
                            kept = carried * sc.weight;
                            drawn = true;
                            drawn_d = sc.direction;
                            // No direction, or a path the law does not sum (13.4: weight 0).
                            ended = !(sc.pdf > 0.0) || !(kept.x > 0.0 || kept.y > 0.0 || kept.z > 0.0);
                        } else if (!collide && tr.glass(hit)) {
                            // A smooth dielectric (13.2): the segment inside a body
                            // takes its volume's factor, then one branch is drawn with
                            // the flux form of its weight.
                            Colour carried = flux;
                            if (inside) {
                                carried = carried * tr.glass_volume(hit, t);
                            }
                            const ControlTracer::GlassBranch b = tr.glass_branch(
                                hit, back, d, u(k + 1, PURPOSE_BRANCH), false, p);
                            kept = carried * b.weight;
                            inside = b.inside;
                            drawn = true;
                            drawn_d = b.direction;
                            ended = b.dropped;
                        } else if (!collide && branch && tr.shaded(hit)) {
                            // A mirror at a point with a shading normal (13.4): the reflection about the glossy normal,
                            // its flux lost where it leaves on the other side of the geometric surface.
                            bool dropped = false;
                            const Vec3 dm = tr.mirror_branch(hit, p, ev.surface.normal, d, &dropped);
                            drawn = true;
                            drawn_d = dm;
                            ended = dropped;
                        }
                        if (ended) {
                            kept = Colour{};
                        }
                        const Colour lost = flux - kept;
                        if (next.region >= 0) {
                            add(led.region_absorbed, next.region, lost);
                        }
                        led.absorbed.add(lost);
                        flux = kept;
                        scattered = scattered || !branch;
                        own = next;
                        if (ended) {
                            break;  // dropped (13.4): its flux is booked as absorbed
                        }
                        // The walk's cut (7): after the cut's events, and in a scene with
                        // a surface answered by its law the moment the flux carried is at
                        // most walk_cut_weight of the flux it started with.
                        if (k + 1 == tr.cut() ||
                            (tr.cuts_by_weight() && std::max({flux.x, flux.y, flux.z}) <= numerics().walk_cut_weight * born)) {
                            led.cut.add(flux);
                            if (next.region >= 0) {
                                add(led.region_cut, next.region, flux);
                            }
                            break;
                        }
                    }
                }
                guard::flush();
#pragma omp critical
                total.merge(led);
            }
            out.particles = total.particles;
            out.unowned_events = total.unowned_events;
            out.emitted = total.emitted.value();
            out.entered = total.entered.value();
            out.absorbed = total.absorbed.value();
            out.sink = total.sink.value();
            out.cut = total.cut.value();
            for (std::size_t r = 0; r < nr; ++r) {
                out.region_emitted[r] = total.region_emitted[r].value();
                out.region_absorbed[r] = total.region_absorbed[r].value();
                out.region_cut[r] = total.region_cut[r].value();
                out.region_in[r] = total.region_in[r].value();
                out.region_out[r] = total.region_out[r].value();
            }
            return out;
        }

    }  // namespace

    ParticleLedger trace_particles(
        const Scene& s, long count, long first,
        const std::function<void(int, const Crossing&)>& on_crossing) {
        return trace(s, Source::LAMPS, count, first, on_crossing);
    }

    ParticleLedger trace_environment_particles(
        const Scene& s, long count, long first,
        const std::function<void(int, const Crossing&)>& on_crossing) {
        return trace(s, Source::ENVIRONMENT, count, first, on_crossing);
    }

}  // namespace bolt
