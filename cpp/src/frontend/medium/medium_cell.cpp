#include "bolt/frontend/medium/medium_cell.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/material/medium.hpp"
#include "event_handle.hpp"
#include "inside_length.hpp"
#include "region_geometry.hpp"

namespace bolt {

    using namespace medium_detail;

    namespace {

        // What the closures of the cell hold: the geometry and the medium's numbers.
        struct Content {
            CellGeometry geometry;
            Real sigma;
            Colour albedo, emitted;
            Real g;
            // Every scattered line is a ray line (the lobe is sharper than a square).
            bool sharp;
        };

        std::uint64_t bits(Real r) {
            std::uint64_t w = 0;
            std::memcpy(&w, &r, sizeof(Real));
            return w;
        }

        // Equal for cells whose operators are the same in their own frames.
        std::uint64_t content_id(const Content& c) {
            std::uint64_t h = mix64(0x6d656469756dULL);
            for (const Real r : {c.sigma, c.albedo.x, c.albedo.y, c.albedo.z, c.emitted.x,
                                 c.emitted.y, c.emitted.z, c.g}) {
                h = mix64(h ^ bits(r));
            }
            h = mix64(h ^ static_cast<std::uint64_t>(c.sharp));
            h = mix64(h ^ static_cast<std::uint64_t>(c.geometry.K));
            for (const FaceGeometry& f : c.geometry.faces) {
                for (const Real r : {f.origin.x, f.origin.y, f.origin.z, f.eu.x, f.eu.y,
                                     f.eu.z, f.ev.x, f.ev.y, f.ev.z}) {
                    h = mix64(h ^ bits(r));
                }
                h = mix64(h ^ static_cast<std::uint64_t>(f.grid.nu * 4099 + f.grid.nv));
            }
            return h;
        }

        Answer ended(Real distance) {
            Answer a;
            a.kind = Answer::Kind::ENDED;
            a.distance = distance;
            return a;
        }

        Vec3 line_origin(const Content& c, const Line& line) {
            return line.start == Line::Start::ENTER
                       ? c.geometry.faces[static_cast<std::size_t>(line.face)].point(
                             line.st)
                       : line.origin;
        }

        // The key of the flight: the line's own key and its own start and direction, so
        // that lines given one key (a probe's) still draw their own flights.
        std::uint64_t line_key(const Line& line, Vec3 origin) {
            std::uint64_t h = mix64(line.key);
            for (const Real r : {origin.x, origin.y, origin.z, line.direction.x,
                                 line.direction.y, line.direction.z}) {
                h = mix64(h ^ bits(r));
            }
            return h;
        }

        // The answer to a line: it flies the free distance the law draws for its key;
        // it leaves by the region's face unchanged (a pass: the law's transmittance is
        // the chance of that), or it scatters at the point where the flight ends.
        Answer answer(const Content& c, const Line& line) {
            const Vec3 o = line_origin(c, line);
            RayExit x;
            if (!ray_exit(c.geometry, o, line.direction, x)) {
                return ended(0.0);
            }
            const Real way = std::max<Real>(0.0, x.distance);
            const Real flight =
                c.sigma > 0.0
                    ? flight_distance(keyed_uniform(line_key(line, o), 0, 0, PURPOSE_FLIGHT),
                                      c.sigma)
                    : std::numeric_limits<Real>::infinity();
            Answer a;
            if (!(flight < way)) {
                a.kind = Answer::Kind::PASS;
                a.distance = way;
                a.face = x.face;
                a.st = x.st;
                a.point = x.point;
                a.direction = line.direction;
                a.weight = line.weight;
                return a;
            }
            a.kind = Answer::Kind::EVENT;
            a.distance = flight;
            a.point = o + flight * line.direction;
            a.handle = pack_event({a.point, line.direction});
            a.lines = c.sharp ? 1 : 0;
            // The emission of a collision (the medium emits sigma Le a length): met by
            // the line, since no connection draws a medium.
            if (c.emitted.x > 0.0 || c.emitted.y > 0.0 || c.emitted.z > 0.0) {
                a.value = line.weight * c.emitted;
            }
            a.visibility = {a.point, {}, {}, 1, 0};
            return a;
        }

        // The i-th line of an event. A sharp lobe: line 0 is the whole phase function
        // as a ray line and line 1, the field-law line, carries nothing. Any other: line
        // 0 is the field-law line, the phase function. Weight albedo, density the phase
        // function's.
        LineDraw line_of(const Content& c, const Handle& h, int i, Vec2 u) {
            const EventState e = unpack_event(h);
            LineDraw d;
            d.origin = e.point;
            const bool field_law = i == (c.sharp ? 1 : 0);
            if (c.sharp && field_law) {
                d.direction = e.along;
                d.density = phase(1.0, c.g);
                return d;
            }
            d.direction = phase_direction(e.along, c.g, u);
            d.weight = c.albedo;
            d.density = phase(dot(d.direction, e.along), c.g);
            return d;
        }

        // The response toward a direction or a point: albedo times the phase function,
        // the density the law's own, and the segment that leaves the cell.
        KernelValue kernel_of(const Content& c, const Handle& h, const Toward& to) {
            const EventState e = unpack_event(h);
            const Vec3 w = to.is_point ? normalize(to.where - e.point) : to.where;
            const Real p = phase(dot(e.along, w), c.g);
            KernelValue k;
            k.value = p * c.albedo;
            k.density = p;
            k.leaving.origin = e.point;
            k.leaving.direction = w;
            if (to.is_point) {
                k.leaving.length = length(to.where - e.point);
            }
            RayExit x;
            if (ray_exit(c.geometry, e.point, w, x)) {
                k.leaving.face = x.face;
                k.leaving.st = x.st;
            }
            return k;
        }

    }  // namespace

    MediumCell::MediumCell(const Region& region, const Medium& medium)
        : region_(region), medium_(medium) {
        Scene check;
        check.regions.push_back(region);
        Medium m = medium;
        m.region = 0;
        check.media.push_back(m);
        validate_media(check);
    }

    bool MediumCell::lobe_is_sharp(int K) const {
        return phase_half_power_solid_angle(medium_.g) <
               2.0 * PI / static_cast<Real>(K) / static_cast<Real>(K);
    }

    UnifiedCell MediumCell::unified(int n, int K) const {
        auto c = std::make_shared<const Content>(
            Content{region_geometry(region_, n, K), medium_.extinction, medium_.albedo,
                    medium_.emitted, medium_.g, lobe_is_sharp(K)});
        UnifiedCell cell;
        cell.placement.origin = region_.centre;
        cell.geometry = c->geometry;
        RayPart& r = cell.rays;
        r.answer = [c](const Line& line, Receiver&) { return answer(*c, line); };
        r.line = [c](const Handle& h, int i, Vec2 u) { return line_of(*c, h, i, u); };
        // A sharp lobe is followed by lines and no connection draws it.
        if (!c->sharp) {
            r.kernel = [c](const Handle& h, const Toward& to) {
                return kernel_of(*c, h, to);
            };
        }
        // The segment is the whole connection: only the part inside the region
        // attenuates.
        r.transmit = [c](const LineSegment& s) {
            const Real t = transmittance(c->sigma, inside_length(c->geometry, s));
            return Colour{t, t, t};
        };
        cell.declaration.content = content_id(*c);
        cell.declaration.gives = Gives::RAYS_ONLY;
        cell.declaration.premise = "the framework builds the field part from the lines";
        cell.declaration.costs.max_event_lines = c->sharp ? 1 : 0;
        return cell;
    }

}  // namespace bolt
