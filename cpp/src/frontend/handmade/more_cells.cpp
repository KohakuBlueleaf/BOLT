#include "bolt/frontend/handmade/more_cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "bolt/core/numerics.hpp"
#include "common.hpp"

namespace bolt {

    namespace {

        using namespace detail;

        // --- the glass ball ---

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

        Vec3 line_origin(const Box& b, const Line& line) {
            return line.start == Line::Start::ENTER
                       ? b.geometry.faces[static_cast<std::size_t>(line.face)].point(
                             line.st)
                       : line.origin;
        }

        // Free flight through the empty box from o along d: the pass at the box's exit.
        Answer box_pass(const Box& b, Vec3 o, Vec3 d, Colour weight) {
            Trace t;
            t.direction = d;
            RayExit x;
            if (!ray_exit(b.geometry, o, d, x)) {
                return ended(0.0);
            }
            t.distance = std::max<Real>(0.0, x.distance);
            t.face = x.face;
            t.st = x.st;
            t.point = x.point;
            return passed(t, weight);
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

    // --- the glossy slab ---

    namespace {

        // The event of the glossy slab: the point's face coordinates and the incoming
        // direction's disc coordinates (the face's own frame).
        Handle pack_glossy(Vec2 st, Vec2 disc) {
            Handle h;
            const Real v[4] = {st.x, st.y, disc.x, disc.y};
            for (int i = 0; i < 4; ++i) {
                Real x = v[i];
                std::memcpy(&h.word[static_cast<std::size_t>(i)], &x, sizeof(Real));
            }
            return h;
        }

        struct GlossyEvent {
            Vec2 st;
            Vec3 d;  // the incoming direction (into the cell)
        };

        GlossyEvent unpack_glossy(const Box& b, const Handle& h) {
            Real v[4];
            for (int i = 0; i < 4; ++i) {
                std::memcpy(&v[i], &h.word[static_cast<std::size_t>(i)], sizeof(Real));
            }
            const Real z =
                std::sqrt(std::max<Real>(0.0, 1.0 - v[2] * v[2] - v[3] * v[3]));
            return {{v[0], v[1]},
                    v[2] * b.frame.t1 + v[3] * b.frame.t2 - z * b.frame.m};
        }

    }  // namespace

    HandmadeCell glossy_slab(Vec3 half, int n, int K, int face, Colour rho_d,
                             Colour rho_s, Real e, const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        h.cell.declaration.content =
            content_id(7, *box, rho_d + rho_s, e + 7.0 * (rho_d.x + 3.0 * rho_d.y));
        h.cell.declaration.gives = Gives::BOTH;
        RayPart r;
        r.answer = [box, rho_d](const Line& line, Receiver& row) {
            const Box& b = *box;
            if (line.start == Line::Start::LEAVE) {
                Trace t;
                t.kind = Trace::Kind::PASS;
                t.face = b.face;
                t.st = unpack_glossy(b, line.handle).st;
                t.point = b.surface().point(t.st);
                t.direction = line.direction;
                return passed(t, line.weight);
            }
            const Trace t = trace(b, line);
            if (t.kind == Trace::Kind::PASS) {
                return passed(t, line.weight);
            }
            if (t.kind == Trace::Kind::BACK) {
                return ended(t.distance);
            }
            const int in = b.locator.find(b.face, t.st, -1.0 * b.normal);
            const int piece = b.entries.in_ref[static_cast<std::size_t>(in)].piece;
            diffuse_row(b, piece, line, rho_d, -1, row);
            Answer a;
            a.kind = Answer::Kind::EVENT;
            a.point = t.point;
            a.handle = pack_glossy(t.st, {dot(line.direction, b.frame.t1),
                                          dot(line.direction, b.frame.t2)});
            a.lines = 1;
            a.visibility = {t.point, b.normal, b.normal, 1,
                            static_cast<std::uint64_t>(piece)};
            return a;
        };
        r.line = [box, rho_d, rho_s, e](const Handle& hd, int i, Vec2 u) {
            const Box& b = *box;
            const GlossyEvent ev = unpack_glossy(b, hd);
            LineDraw d;
            d.origin = b.surface().point(ev.st);
            if (i == 1) {
                d.direction = face_square_direction(b.frame, u, true);
                d.weight = rho_d;
                d.density = dot(d.direction, b.normal) / PI;
                return d;
            }
            // The lobe: wo about the mirror direction r, density (e + 1) / (2 pi)
            // cos^e.
            const Vec3 m = b.normal;
            const Vec3 rr = ev.d - (2.0 * dot(ev.d, m)) * m;
            const Real ca = std::pow(u.x, 1.0 / (e + 1.0));
            const Real sa = std::sqrt(std::max<Real>(0.0, 1.0 - ca * ca));
            const Real phi = 2.0 * PI * u.y;
            const Frame f = frame_about(rr);
            d.direction =
                (sa * std::cos(phi)) * f.t1 + (sa * std::sin(phi)) * f.t2 + ca * rr;
            d.density = (e + 1.0) / (2.0 * PI) * std::pow(ca, e);
            const Real co = dot(d.direction, m), ci = -dot(ev.d, m);
            if (co > 0.0) {
                d.weight = std::sqrt(co / ci) * rho_s;
            }
            return d;
        };
        r.kernel = [box, rho_d, rho_s, e](const Handle& hd, const Toward& to) {
            const Box& b = *box;
            const GlossyEvent ev = unpack_glossy(b, hd);
            const Vec3 p = b.surface().point(ev.st);
            KernelValue k;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            const Real co = dot(w, b.normal);
            if (co > 0.0) {
                const Vec3 rr = ev.d - (2.0 * dot(ev.d, b.normal)) * b.normal;
                const Real ci = -dot(ev.d, b.normal);
                const Real ra = dot(rr, w);
                const Real lobe = ra > 0.0 ? (e + 1.0) / (2.0 * PI) * std::pow(ra, e) *
                                                 std::sqrt(co / ci)
                                           : Real(0.0);
                k.value = (co / PI) * rho_d + lobe * rho_s;
                k.density = co / PI;
            }
            k.leaving.origin = p;
            k.leaving.direction = w;
            if (to.is_point) {
                k.leaving.length = length(to.where - p);
            }
            k.leaving.face = b.face;
            k.leaving.st = ev.st;
            return k;
        };
        // The surface blocks a segment that crosses its face (as the diffuse slab's).
        r.transmit = [box](const LineSegment& s) {
            return visibility_of(crosses_surface(*box, s));
        };
        h.cell.rays = r;
        // The field part: the lobe's part and the free passage by the builder (the
        // twin, whose Lambert line has weight 0), the Lambert part of the surface's
        // columns in closed form.
        const auto express = [box, r, rho_d, passage](const CellEntries& en,
                                                      std::vector<int>* field_rays) {
            box->rebind(en);
            UnifiedCell twin;
            twin.geometry = box->geometry;
            twin.rays = r;
            const auto inner = r.line;
            twin.rays.line = [inner](const Handle& hd, int i, Vec2 u) {
                LineDraw d = inner(hd, i, u);
                if (i == 1) {
                    d.weight = Colour{};
                }
                return d;
            };
            const BuiltFieldPart built = build_field_part(twin, en, passage);
            // KEPT: the lobe and the free passage as the builder made them; MIXED: the
            // Lambert part of the surface's columns in closed form (the twin has none).
            const SparseBlock& kept =
                std::get<SparseBlock>(built.part.blocks[0].payload);
            const SparseBlock& mixed =
                std::get<SparseBlock>(built.part.blocks[1].payload);
            std::vector<int> mrows = mixed.rows, mcols = mixed.cols;
            std::vector<Colour> mvals = mixed.vals;
            const int KK = box->geometry.K * box->geometry.K;
            std::vector<int> counts(static_cast<std::size_t>(en.in_count()), 0);
            for (int c = 0; c < en.in_count(); ++c) {
                const int piece = en.in_ref[static_cast<std::size_t>(c)].piece;
                counts[static_cast<std::size_t>(c)] =
                    built.rays[static_cast<std::size_t>(c)];
                if (en.pieces[static_cast<std::size_t>(piece)].face != box->face) {
                    continue;
                }
                const EntryGroup out = en.out_group[static_cast<std::size_t>(piece)];
                for (int k = 0; k < KK; ++k) {
                    mrows.push_back(out.first + k);
                    mcols.push_back(c);
                    mvals.push_back((1.0 / KK) * rho_d);
                }
            }
            FieldPart part;
            part.blocks.push_back(
                table_block(kept.rows, kept.cols, kept.vals, en, Arrival::KEPT));
            part.blocks.push_back(table_block(mrows, mcols, mvals, en, Arrival::MIXED));
            if (field_rays) {
                *field_rays = counts;
            }
            return part;
        };
        h.cell.callbacks.express = [express](const CellEntries& en) {
            return express(en, nullptr);
        };
        h.cell.field = express(h.entries, &h.field_rays);
        return h;
    }

    // --- the scattering box ---

    HandmadeCell scattering_box(Vec3 half, int n, int K, Real sigma, Colour albedo) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, -1, &box);
        h.cell.declaration.content = content_id(8, *box, albedo, sigma);
        h.cell.declaration.gives = Gives::RAYS_ONLY;
        h.cell.declaration.premise =
            "the framework builds the field part from the lines";
        RayPart& r = h.cell.rays;
        r.answer = [box, sigma](const Line& line, Receiver&) {
            const Box& b = *box;
            const Vec3 o = line_origin(b, line);
            RayExit x;
            if (!ray_exit(b.geometry, o, line.direction, x)) {
                return ended(0.0);
            }
            const Real way = std::max<Real>(0.0, x.distance);
            const Real u = keyed_uniform(line.key, 0, 0, PURPOSE_FLIGHT);
            const Real flight = -std::log(1.0 - u) / sigma;
            if (flight >= way) {
                return box_pass(b, o, line.direction, line.weight);
            }
            Answer a;
            a.kind = Answer::Kind::EVENT;
            a.distance = flight;
            a.point = o + flight * line.direction;
            a.handle = {};
            const Real p[3] = {a.point.x, a.point.y, a.point.z};
            for (int i = 0; i < 3; ++i) {
                Real v = p[i];
                std::memcpy(&a.handle.word[static_cast<std::size_t>(i)], &v,
                            sizeof(Real));
            }
            a.lines = 0;
            a.visibility = {a.point, {}, {}, 1, 0};
            return a;
        };
        const auto point_of = [](const Handle& hd) {
            Real p[3];
            for (int i = 0; i < 3; ++i) {
                std::memcpy(&p[i], &hd.word[static_cast<std::size_t>(i)], sizeof(Real));
            }
            return Vec3{p[0], p[1], p[2]};
        };
        r.line = [albedo, point_of](const Handle& hd, int, Vec2 u) {
            LineDraw d;
            d.origin = point_of(hd);
            d.direction = uniform_sphere(u);
            d.weight = albedo;
            d.density = 1.0 / (4.0 * PI);
            return d;
        };
        r.kernel = [box, albedo, point_of](const Handle& hd, const Toward& to) {
            KernelValue k;
            k.leaving = leaving_segment(*box, point_of(hd), to);
            k.value = (1.0 / (4.0 * PI)) * albedo;
            k.density = 1.0 / (4.0 * PI);
            return k;
        };
        // The segment is the whole connection (from the event to its target, in the
        // box's frame): only the length inside the box scatters (0 inside: 1).
        r.transmit = [box, sigma](const LineSegment& s) {
            const Real t = std::exp(-sigma * inside_length(*box, s));
            return Colour{t, t, t};
        };
        return h;
    }

}  // namespace bolt
