#include <algorithm>
#include <cmath>

#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "glass.hpp"
#include "shapes.hpp"

namespace bolt {

    namespace analytic_detail {

        namespace {

            struct Sphere {
                SharedGeometry geometry;
                Vec3 centre;
                Real radius;
                Material material;
                LawKind kind;
                // Glass: the index, else 0.
                Real nu;
                // The length of a chord below which a segment only touches the ball.
                Real touch;
            };

            // The handle: the outward normal as (z, azimuth) and the arriving direction
            // as the cosine against it and its azimuth about it.
            Handle pack_event(Vec3 n, Vec3 d) {
                const Real c = -dot(d, n);
                const Frame f = frame_about(n);
                const Vec3 t = d + c * n;
                Handle h;
                h.word[0] = pack_real(n.z);
                h.word[1] = pack_real(std::atan2(n.y, n.x));
                h.word[2] = pack_real(c);
                h.word[3] = pack_real(std::atan2(dot(t, f.t2), dot(t, f.t1)));
                return h;
            }

            struct Event {
                Vec3 n, d;
                Real c;
            };

            Event unpack_event(const Handle& h) {
                const Real z = unpack_real(h.word[0]), az = unpack_real(h.word[1]);
                const Real c = unpack_real(h.word[2]), psi = unpack_real(h.word[3]);
                const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
                Event e;
                e.n = {r * std::cos(az), r * std::sin(az), z};
                e.c = c;
                const Frame f = frame_about(e.n);
                const Real s = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
                e.d = (-c) * e.n + (s * std::cos(psi)) * f.t1 + (s * std::sin(psi)) * f.t2;
                return e;
            }

            Vec3 start_of(const Sphere& s, const Line& line) {
                return line.start == Line::Start::ENTER
                           ? s.geometry->faces[static_cast<std::size_t>(line.face)].point(line.st)
                           : line.origin;
            }

            Answer ended(Real distance) {
                Answer a;
                a.kind = Answer::Kind::ENDED;
                a.distance = distance;
                return a;
            }

            // The first hit of the line from outside, or false.
            bool hit_from_outside(const Sphere& s, Vec3 o, Vec3 d, Real* t) {
                if (auto* q = query_counts()) {
                    ++q->cell_analytic.traces;
                    ++q->cell_analytic.tests;
                }
                const Vec3 rel = o - s.centre;
                const Real b = dot(rel, d), c = dot(rel, rel) - s.radius * s.radius;
                const Real disc = b * b - c;
                if (!(disc > 0.0) || c <= 0.0) {
                    return false;
                }
                const Real t1 = -b - std::sqrt(disc);
                if (!(t1 > 0.0)) {
                    return false;
                }
                *t = t1;
                return true;
            }

            Answer answer(const Sphere& s, const Line& line) {
                const CellGeometry& G = *s.geometry;
                const Vec3 o = start_of(s, line), d = line.direction;
                if (line.start == Line::Start::LEAVE) {
                    return pass_to_exit(G, o, d, line.weight, 0.0);
                }
                Real t = 0.0;
                if (!hit_from_outside(s, o, d, &t)) {
                    // A line that starts inside the opaque sphere cannot leave it.
                    const Vec3 rel = o - s.centre;
                    if (dot(rel, rel) < s.radius * s.radius) {
                        return ended(0.0);
                    }
                    return pass_to_exit(G, o, d, line.weight, 0.0);
                }
                const Vec3 q = o + t * d;
                const Vec3 n = (1.0 / s.radius) * (q - s.centre);
                if (s.kind == LawKind::MIRROR && s.nu == 0.0) {
                    const Vec3 r = d - (2.0 * dot(d, n)) * n;
                    return pass_to_exit(G, q, r, line.weight * s.material.rho, t);
                }
                Answer a;
                a.kind = Answer::Kind::EVENT;
                a.distance = t;
                a.point = q;
                a.handle = pack_event(n, d);
                a.lines = s.nu > 0.0 ? 2 : 0;
                a.visibility = {q, n, n, 1, 0};
                return a;
            }

            Colour transmit(const Sphere& s, const LineSegment& seg) {
                if (auto* q = query_counts()) {
                    ++q->cell_analytic.traces;
                    ++q->cell_analytic.tests;
                }
                const Vec3 rel = seg.origin - s.centre;
                const Real b = dot(rel, seg.direction), c = dot(rel, rel) - s.radius * s.radius;
                const Real disc = b * b - c;
                if (!(disc > 0.0)) {
                    return {1.0, 1.0, 1.0};
                }
                const Real root = std::sqrt(disc);
                const Real from = std::max<Real>(-b - root, 0.0), to = std::min(-b + root, seg.length);
                return to - from > s.touch ? Colour{} : Colour{1.0, 1.0, 1.0};
            }

            RayPart common(const std::shared_ptr<const Sphere>& s) {
                RayPart r;
                r.answer = [s](const Line& line, Receiver&) { return answer(*s, line); };
                r.transmit = [s](const LineSegment& seg) { return transmit(*s, seg); };
                return r;
            }

        }  // namespace

        RayPart sphere_rays(SharedGeometry geometry, Vec3 centre, Real radius, const Material& material) {
            const auto s = std::make_shared<const Sphere>(Sphere{geometry, centre, radius, material, law_of(material),
                                                                 0.0, numerics().region_corner_distance * radius});
            RayPart r = common(s);
            if (s->kind == LawKind::MIRROR) {
                return r;
            }
            r.line = [s](const Handle& h, int, Vec2 u) {
                const Event e = unpack_event(h);
                return smooth_draw(s->material, s->kind, frame_about(e.n), -1.0 * e.d, s->centre + s->radius * e.n, u);
            };
            r.kernel = [s](const Handle& h, const Toward& to) {
                const Event e = unpack_event(h);
                const Vec3 q = s->centre + s->radius * e.n;
                KernelValue k;
                const Vec3 wi = to.is_point ? normalize(to.where - q) : to.where;
                smooth_response(s->material, s->kind, frame_about(e.n), -1.0 * e.d, wi, &k.value, &k.density);
                k.leaving = leaving_segment(*s->geometry, q, to);
                return k;
            };
            return r;
        }

        RayPart glass_rays(SharedGeometry geometry, Vec3 centre, Real radius, Real nu) {
            const auto s = std::make_shared<const Sphere>(Sphere{geometry, centre, radius, Material{}, LawKind::LAMBERT,
                                                                 nu, numerics().region_corner_distance * radius});
            RayPart r = common(s);
            // An event with two ray lines and no row: i = 0 the reflected line (weight
            // F), i = 1 the line that leaves after the refractions (the exit h drawn by
            // u with the probability of its weight, carrying the weight of all H
            // exits), i = 2 the field law: weight 0, the sphere has no smooth part. The
            // weights are of the basic radiance (L / nu^2): entering and leaving cancel
            // the index.
            r.line = [s](const Handle& h, int i, Vec2 u) {
                const Event e = unpack_event(h);
                const Real F = fresnel(e.c, s->nu);
                LineDraw d;
                d.origin = s->centre + s->radius * e.n;
                d.density = 1.0;
                if (i != 1) {
                    d.direction = e.d + (2.0 * e.c) * e.n;
                    d.weight = i == 0 ? Colour{F, F, F} : Colour{};
                    return d;
                }
                const int H = chain_length(F);
                const Real total = (1.0 - F) * (1.0 - std::pow(F, Real(H)));
                int exit_h = 1;
                if (F > 0.0) {
                    const Real arg = 1.0 - u.x * (1.0 - std::pow(F, Real(H)));
                    exit_h = std::clamp(static_cast<int>(std::ceil(std::log(arg) / std::log(F))), 1, H);
                }
                Vec3 p, w;
                chain_exit(s->radius * e.n, e.d, e.n, s->radius, s->nu, exit_h, &p, &w);
                d.origin = s->centre + p;
                d.direction = w;
                d.weight = {total, total, total};
                return d;
            };
            // A delta cannot be connected to: no response; the segment still leaves.
            r.kernel = [s](const Handle& h, const Toward& to) {
                const Event e = unpack_event(h);
                KernelValue k;
                k.leaving = leaving_segment(*s->geometry, s->centre + s->radius * e.n, to);
                return k;
            };
            return r;
        }

    }  // namespace analytic_detail

}  // namespace bolt
