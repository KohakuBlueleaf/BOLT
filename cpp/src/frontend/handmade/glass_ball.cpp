#include "bolt/frontend/handmade/glass_ball.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "bolt/core/numerics.hpp"
#include "box_cell.hpp"

namespace bolt {

    namespace {

        using namespace detail;

        // The unpolarised Fresnel reflectance of a dielectric interface from the side
        // of index 1 to the side of index nu at the incidence cosine c (and, by
        // reversibility, from the inside at the refraction angle: the same value).
        Real fresnel(Real c, Real nu) {
            const Real s2 = (1.0 - c * c) / (nu * nu);
            const Real ct = std::sqrt(std::max<Real>(0.0, 1.0 - s2));
            const Real rs = (c - nu * ct) / (c + nu * ct);
            const Real rp = (nu * c - ct) / (nu * c + ct);
            return Real(0.5) * (rs * rs + rp * rp);
        }

        // The refracted direction of d at an interface whose unit normal n faces
        // against d, the ratio of indices eta = (index of d's side) / (index of the
        // other side).
        Vec3 refract(Vec3 d, Vec3 n, Real eta) {
            const Real ci = -dot(d, n);
            const Real ct =
                std::sqrt(std::max<Real>(0.0, 1.0 - eta * eta * (1.0 - ci * ci)));
            return eta * d + (eta * ci - ct) * n;
        }

        // The least H with F^H at most the chain's cut.
        int chain_length(Real F) {
            if (!(F > 0.0)) {
                return 1;
            }
            return std::max(
                1, static_cast<int>(std::ceil(
                       std::log(numerics().sharp_chain_cut_weight) / std::log(F))));
        }

        // What an event on the sphere keeps: the entry point's normal and the incoming
        // direction, packed as (z, phi) of the normal and (c, psi) of d about it.
        Handle pack_event(Vec3 n, Vec3 d) {
            const Real c = -dot(d, n);
            const Frame f = frame_about(n);
            const Vec3 t = d + c * n;
            Handle h;
            const Real vals[4] = {n.z, std::atan2(n.y, n.x), c,
                                  std::atan2(dot(t, f.t2), dot(t, f.t1))};
            for (int i = 0; i < 4; ++i) {
                Real v = vals[i];
                std::memcpy(&h.word[static_cast<std::size_t>(i)], &v, sizeof(Real));
            }
            return h;
        }

        struct Incident {
            Vec3 n, d;
            Real c;
        };

        Incident unpack_event(const Handle& h) {
            Real v[4];
            for (int i = 0; i < 4; ++i) {
                std::memcpy(&v[i], &h.word[static_cast<std::size_t>(i)], sizeof(Real));
            }
            const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - v[0] * v[0]));
            Incident e;
            e.n = {r * std::cos(v[1]), r * std::sin(v[1]), v[0]};
            e.c = v[2];
            const Frame f = frame_about(e.n);
            const Real s = std::sqrt(std::max<Real>(0.0, 1.0 - e.c * e.c));
            e.d = (-e.c) * e.n + (s * std::cos(v[3])) * f.t1 +
                  (s * std::sin(v[3])) * f.t2;
            return e;
        }

        // The chain inside the ball after the entry at q: the point and direction of
        // exit h (h = 1, 2, ...).
        void chain_exit(Vec3 q, Vec3 d, Vec3 n, Real radius, Real nu, int h,
                        Vec3* origin, Vec3* direction) {
            Vec3 D = refract(d, n, 1.0 / nu);
            Vec3 p = q;
            for (int k = 1;; ++k) {
                // The chord to the next hit: the sphere is centred at 0, p on it, D
                // inward.
                p = p - (2.0 * dot(p, D)) * D;
                const Vec3 out = (1.0 / radius) * p;
                if (k == h) {
                    *origin = p;
                    *direction = refract(D, -1.0 * out, nu);
                    return;
                }
                D = D - (2.0 * dot(D, out)) * out;
            }
        }

        // The first hit of the line (o, d) on the sphere of radius r at 0, from
        // outside.
        bool hit_sphere(Vec3 o, Vec3 d, Real r, Real* t) {
            const Real b = dot(o, d), c = dot(o, o) - r * r;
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

    }  // namespace

    HandmadeCell glass_ball(Vec3 half, int n, int K, Real radius, Real index) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, -1, &box);
        h.cell.declaration.content = content_id(6, *box, {radius, index, 0.0}, 0.0);
        h.cell.declaration.gives = Gives::RAYS_ONLY;
        h.cell.declaration.premise =
            "the framework builds the field part from the lines";
        RayPart& r = h.cell.rays;
        r.answer = [box, radius](const Line& line, Receiver&) {
            const Box& b = *box;
            const Vec3 o = line_origin(b, line);
            Real t = 0.0;
            if (line.start != Line::Start::LEAVE &&
                hit_sphere(o, line.direction, radius, &t)) {
                const Vec3 q = o + t * line.direction;
                const Vec3 nrm = (1.0 / radius) * q;
                Answer a;
                a.kind = Answer::Kind::EVENT;
                a.distance = t;
                a.point = q;
                a.handle = pack_event(nrm, line.direction);
                a.lines = 2;
                a.visibility = {q, nrm, nrm, 1, 0};
                return a;
            }
            return box_pass(b, o, line.direction, line.weight);
        };
        r.line = [radius, index](const Handle& hd, int i, Vec2 u) {
            const Incident e = unpack_event(hd);
            const Vec3 q = radius * e.n;
            const Real F = fresnel(e.c, index);
            LineDraw d;
            d.origin = q;
            d.density = 1.0;
            if (i != 1) {
                // The reflected line (i = 0, weight F); the field law (i = 2): weight
                // 0.
                d.direction = e.d + (2.0 * e.c) * e.n;
                d.weight = i == 0 ? Colour{F, F, F} : Colour{};
                return d;
            }
            const int H = chain_length(F);
            const Real total = (1.0 - F) * (1.0 - std::pow(F, Real(H)));
            // The exit h with the probability of its weight (1 - F)^2 F^(h-1) / total.
            int exit_h = 1;
            if (F > 0.0) {
                const Real arg = 1.0 - u.x * (1.0 - std::pow(F, Real(H)));
                exit_h = std::clamp(
                    static_cast<int>(std::ceil(std::log(arg) / std::log(F))), 1, H);
            }
            chain_exit(q, e.d, e.n, radius, index, exit_h, &d.origin, &d.direction);
            d.weight = {total, total, total};
            return d;
        };
        r.kernel = [box, radius](const Handle& hd, const Toward& to) {
            const Incident e = unpack_event(hd);
            KernelValue k;
            k.leaving = leaving_segment(*box, radius * e.n, to);
            return k;
        };
        // A connection does not pass the ball: blocked when the segment has a positive
        // length inside the open ball (a segment that only touches the sphere at an end
        // point, as one that ends at an event on it, is not blocked).
        r.transmit = [radius](const LineSegment& s) {
            const Real b = dot(s.origin, s.direction),
                       c = dot(s.origin, s.origin) - radius * radius;
            const Real disc = b * b - c;
            if (!(disc > 0.0)) {
                return Colour{1.0, 1.0, 1.0};
            }
            const Real root = std::sqrt(disc);
            const Real from = std::max<Real>(-b - root, 0.0),
                       to = std::min(-b + root, s.length);
            return from < to ? Colour{} : Colour{1.0, 1.0, 1.0};
        };
        return h;
    }

}  // namespace bolt
