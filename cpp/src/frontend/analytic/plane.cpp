#include <cmath>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "bolt/core/query_counts.hpp"
#include "bolt/geometry/polygon.hpp"
#include "shapes.hpp"

namespace bolt {

    namespace analytic_detail {

        namespace {

            // The plane and its side's frames.
            struct Plane {
                SharedGeometry geometry;
                Vec3 p0, n;
                Frame front;
                int in_face;
                bool two_sided;
                Material material;
                LawKind kind;
                // The distance below which a point is on the plane.
                Real on_plane;
            };

            // The handle of an event: the point's coordinates in the plane's frame, the
            // cosine of wo with the front normal (its sign is the side met) and the
            // azimuth of wo about it.
            Handle pack_event(const Plane& p, Vec3 q, Vec3 wo) {
                Handle h;
                h.word[0] = pack_real(dot(q - p.p0, p.front.t1));
                h.word[1] = pack_real(dot(q - p.p0, p.front.t2));
                h.word[2] = pack_real(dot(wo, p.n));
                h.word[3] = pack_real(std::atan2(dot(wo, p.front.t2), dot(wo, p.front.t1)));
                return h;
            }

            struct Event {
                Vec3 q, wo;
                bool front;
            };

            Event unpack_event(const Plane& p, const Handle& h) {
                Event e;
                e.q = p.p0 + unpack_real(h.word[0]) * p.front.t1 + unpack_real(h.word[1]) * p.front.t2;
                const Real c = unpack_real(h.word[2]);
                const Real phi = unpack_real(h.word[3]);
                const Real s = std::sqrt(std::max<Real>(0.0, 1.0 - c * c));
                e.wo = (s * std::cos(phi)) * p.front.t1 + (s * std::sin(phi)) * p.front.t2 + c * p.n;
                e.front = c >= 0.0;
                return e;
            }

            Frame side_of(const Plane& p, bool front) {
                return side_frame(p.front, !front);
            }

            Vec3 start_of(const Plane& p, const Line& line) {
                return line.start == Line::Start::ENTER
                           ? p.geometry->faces[static_cast<std::size_t>(line.face)].point(line.st)
                           : line.origin;
            }

            Answer ended(Real distance) {
                Answer a;
                a.kind = Answer::Kind::ENDED;
                a.distance = distance;
                return a;
            }

            Answer answer(const Plane& p, const Line& line) {
                const CellGeometry& G = *p.geometry;
                const Vec3 o = start_of(p, line);
                const Vec3 d = line.direction;
                // A line leaving an event of the plane goes into the side it was drawn
                // to and meets nothing of the plane again.
                if (line.start == Line::Start::LEAVE) {
                    return pass_to_exit(G, o, d, line.weight, 0.0);
                }
                RayExit x;
                if (!ray_exit(G, o, d, x)) {
                    return ended(0.0);
                }
                if (auto* counts = query_counts()) {
                    ++counts->cell_analytic.traces;
                    ++counts->cell_analytic.tests;
                }
                bool hit = false, front = true;
                Real t = 0.0;
                Vec3 q = o;
                if (p.in_face >= 0) {
                    // The plane IS the face: decided by the face, not by a distance. A
                    // line that enters it meets its front at 0; one that reaches it
                    // from inside meets its back.
                    if (line.start == Line::Start::ENTER && line.face == p.in_face) {
                        hit = true;
                    } else if (x.face == p.in_face) {
                        return ended(std::max<Real>(0.0, x.distance));
                    }
                } else {
                    const Real dn = dot(d, p.n);
                    if (dn != 0.0) {
                        const Real tp = dot(p.p0 - o, p.n) / dn;
                        if (tp > 0.0 && tp < x.distance) {
                            hit = true;
                            t = tp;
                            front = dn < 0.0;
                            q = o + t * d;
                        }
                    }
                }
                if (!hit) {
                    return pass_to_exit(G, o, d, line.weight, 0.0);
                }
                if (!front && !p.two_sided) {
                    return ended(t);
                }
                const Vec3 ns = front ? p.n : -1.0 * p.n;
                if (p.kind == LawKind::MIRROR) {
                    const Vec3 r = d - (2.0 * dot(d, ns)) * ns;
                    const Colour w = line.weight * p.material.rho;
                    if (p.in_face >= 0) {
                        // Out of the face it entered by, at the point it entered.
                        Answer a;
                        a.kind = Answer::Kind::PASS;
                        a.distance = 0.0;
                        a.face = p.in_face;
                        a.st = line.st;
                        a.point = q;
                        a.direction = r;
                        a.weight = w;
                        return a;
                    }
                    return pass_to_exit(G, q, r, w, t);
                }
                Answer a;
                a.kind = Answer::Kind::EVENT;
                a.distance = t;
                a.point = q;
                a.handle = pack_event(p, q, -1.0 * d);
                a.lines = 0;
                a.visibility = {q, ns, ns, front ? 1 : -1, 0};
                return a;
            }

            Colour transmit(const Plane& p, const LineSegment& s) {
                if (auto* counts = query_counts()) {
                    ++counts->cell_analytic.traces;
                    ++counts->cell_analytic.tests;
                }
                const Colour clear{1.0, 1.0, 1.0};
                const Real d0 = dot(s.origin - p.p0, p.n), dn = dot(s.direction, p.n);
                const Real inf = std::numeric_limits<Real>::infinity();
                const Real d1 = std::isinf(s.length) ? (dn > 0.0 ? inf : -inf) : d0 + s.length * dn;
                // A segment that starts on the plane (an event's connection) or ends on
                // it does not cross it; "on" is a distance, relative to the region's
                // scale.
                if (std::abs(d0) <= p.on_plane || std::abs(d1) <= p.on_plane || !(d0 * d1 < 0.0)) {
                    return clear;
                }
                const Vec3 x = s.origin + (-d0 / dn) * s.direction;
                bool on = false;
                if (p.in_face >= 0) {
                    const FaceGeometry& f = p.geometry->faces[static_cast<std::size_t>(p.in_face)];
                    on = inside_margin(f.polygon, f.coords(x)) >= 0.0;
                } else {
                    on = inside_closed(*p.geometry, x);
                }
                return on ? Colour{} : clear;
            }

        }  // namespace

        RayPart plane_rays(SharedGeometry geometry, Vec3 p0, Vec3 n, int in_face, bool two_sided,
                           const Material& material) {
            auto p = std::make_shared<const Plane>(Plane{geometry, p0, n, frame_about(n), in_face, two_sided, material,
                                                         law_of(material),
                                                         numerics().region_corner_distance * region_scale(*geometry)});
            RayPart r;
            r.answer = [p](const Line& line, Receiver&) { return answer(*p, line); };
            r.transmit = [p](const LineSegment& s) { return transmit(*p, s); };
            if (p->kind == LawKind::MIRROR) {
                return r;
            }
            r.line = [p](const Handle& h, int, Vec2 u) {
                const Event e = unpack_event(*p, h);
                return smooth_draw(p->material, p->kind, side_of(*p, e.front), e.wo, e.q, u);
            };
            r.kernel = [p](const Handle& h, const Toward& to) {
                const Event e = unpack_event(*p, h);
                KernelValue k;
                const Vec3 wi = to.is_point ? normalize(to.where - e.q) : to.where;
                smooth_response(p->material, p->kind, side_of(*p, e.front), e.wo, wi, &k.value, &k.density);
                k.leaving = leaving_segment(*p->geometry, e.q, to);
                return k;
            };
            return r;
        }

    }  // namespace analytic_detail

}  // namespace bolt
