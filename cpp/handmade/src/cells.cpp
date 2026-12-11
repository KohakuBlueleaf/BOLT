#include "bolt/handmade/cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/handmade/box.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace {

        // The box a hand-written cell stands on, shared by its closures.
        struct Box {
            CellGeometry geometry;
            CellEntries entries;
            EntryLocator locator;
            int face;
            Frame frame;
            Vec3 normal;
            Box(CellGeometry g, CellEntries e, int surface_face)
                : geometry(std::move(g)), entries(std::move(e)),
                  locator(geometry, entries), face(surface_face),
                  frame(geometry.faces[static_cast<std::size_t>(surface_face)].frame()),
                  normal(frame.m) {}
            const FaceGeometry& surface() const {
                return geometry.faces[static_cast<std::size_t>(face)];
            }
        };

        // The hand of a handle: the point's face coordinates and the piece, packed.
        Handle pack(Vec2 st, int piece) {
            Handle h;
            std::memcpy(&h.word[0], &st.x, sizeof(Real));
            std::memcpy(&h.word[1], &st.y, sizeof(Real));
            h.word[2] = static_cast<std::uint64_t>(piece);
            return h;
        }
        Vec2 handle_st(const Handle& h) {
            Vec2 st;
            std::memcpy(&st.x, &h.word[0], sizeof(Real));
            std::memcpy(&st.y, &h.word[1], sizeof(Real));
            return st;
        }

        // What a line does in the empty box with one surface in the face `box.face`.
        struct Trace {
            enum class Kind { PASS, FRONT, BACK } kind = Kind::PASS;
            Real distance = 0.0;
            int face = -1;
            Vec2 st;
            Vec3 point{};
            Vec3 direction{};
        };

        Trace trace(const Box& b, const Line& line) {
            Trace t;
            t.direction = line.direction;
            Vec3 o = line.origin;
            if (line.start == Line::Start::ENTER) {
                o = b.geometry.faces[static_cast<std::size_t>(line.face)].point(
                    line.st);
                if (line.face == b.face) {
                    t.kind = Trace::Kind::FRONT;
                    t.face = line.face;
                    t.st = line.st;
                    t.point = o;
                    return t;
                }
            }
            RayExit x;
            if (!ray_exit(b.geometry, o, line.direction, x)) {
                t.kind = Trace::Kind::BACK;
                return t;
            }
            t.distance = std::max<Real>(0.0, x.distance);
            t.face = x.face;
            t.st = x.st;
            t.point = x.point;
            t.kind = x.face == b.face ? Trace::Kind::BACK : Trace::Kind::PASS;
            return t;
        }

        Answer passed(const Trace& t, Colour weight) {
            Answer a;
            a.kind = Answer::Kind::PASS;
            a.distance = t.distance;
            a.face = t.face;
            a.st = t.st;
            a.point = t.point;
            a.direction = t.direction;
            a.weight = weight;
            return a;
        }

        Answer ended(Real distance) {
            Answer a;
            a.kind = Answer::Kind::ENDED;
            a.distance = distance;
            return a;
        }

        std::uint64_t bits(Real r) {
            std::uint64_t w = 0;
            std::memcpy(&w, &r, sizeof(Real));
            return w;
        }

        std::uint64_t content_id(std::uint64_t tag, const Box& b, Colour c,
                                 Real extra) {
            std::uint64_t h = mix64(tag);
            for (const Real r : {c.x, c.y, c.z, extra}) {
                h = mix64(h ^ bits(r));
            }
            h = mix64(h ^ static_cast<std::uint64_t>(b.face));
            h = mix64(h ^ static_cast<std::uint64_t>(b.geometry.K));
            for (const FaceGeometry& f : b.geometry.faces) {
                h = mix64(h ^ bits(length(f.eu)) ^ mix64(bits(length(f.ev))));
                h = mix64(h ^ static_cast<std::uint64_t>(f.grid.nu * 4099 + f.grid.nv));
            }
            return h;
        }

        // Whether the surface in the face `box.face` blocks a straight segment (a
        // connection is a visibility question): it does when the segment crosses the
        // face's plane strictly, its end points on the two sides, at a point of the
        // face. A segment that ends on the plane, starts on it or lies in it is not
        // crossing it: it reaches the surface or leaves it, which is not passing it. A
        // segment of infinite length crosses when it starts on one side and goes toward
        // the other.
        bool crosses_surface(const Box& b, const LineSegment& s) {
            const FaceGeometry& f = b.surface();
            const Real d0 = dot(s.origin - f.origin, b.normal);
            const Real dn = dot(s.direction, b.normal);
            const Real inf = std::numeric_limits<Real>::infinity();
            const Real d1 =
                std::isinf(s.length) ? (dn > 0.0 ? inf : -inf) : d0 + s.length * dn;
            if (!(d0 * d1 < 0.0)) {
                return false;
            }
            const Real t = -d0 / dn;
            const Vec2 st = f.coords(s.origin + t * s.direction);
            Vec2 lo, hi;
            bounds(f.polygon, lo, hi);
            return st.x >= lo.x && st.x <= hi.x && st.y >= lo.y && st.y <= hi.y;
        }

        // Whether a segment passes through the box's open interior (the body of a black
        // cell blocks it): the segment clipped by the faces' planes has a positive
        // length whose midpoint lies strictly inside. A segment that only ends on a
        // face, or runs in its plane, does not.
        bool crosses_body(const Box& b, const LineSegment& s) {
            Real t0 = 0.0, t1 = s.length;
            for (const FaceGeometry& f : b.geometry.faces) {
                const Vec3 m = f.normal();
                const Real d0 = dot(s.origin - f.origin, m), dn = dot(s.direction, m);
                if (dn == 0.0) {
                    if (d0 >= 0.0) {
                        return false;
                    }
                    continue;
                }
                const Real t = -d0 / dn;
                if (dn > 0.0) {
                    t1 = std::min(t1, t);
                } else {
                    t0 = std::max(t0, t);
                }
            }
            if (!(t1 > t0)) {
                return false;
            }
            const Real mid = std::isinf(t1) ? t0 + 1.0 : 0.5 * (t0 + t1);
            for (const FaceGeometry& f : b.geometry.faces) {
                if (!(dot(s.origin + mid * s.direction - f.origin, f.normal()) < 0.0)) {
                    return false;
                }
            }
            return true;
        }

        Colour visibility_of(bool blocked) {
            return blocked ? Colour{} : Colour{1.0, 1.0, 1.0};
        }

        RayPart diffuse_rays(std::shared_ptr<const Box> box, Colour rho) {
            RayPart r;
            r.answer = [box, rho](const Line& line, Receiver& row) {
                const Box& b = *box;
                if (line.start == Line::Start::LEAVE) {
                    // Leaving the event: out of the face at the event's point.
                    Trace t;
                    t.kind = Trace::Kind::PASS;
                    t.face = b.face;
                    t.st = handle_st(line.handle);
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
                const int KK = b.geometry.K * b.geometry.K;
                if (line.carries == Line::Carries::LIGHT) {
                    const EntryGroup g =
                        b.entries.out_group[static_cast<std::size_t>(piece)];
                    for (int k = 0; k < KK; ++k) {
                        row.add({{SetKind::OUT, 0}, g.first + k},
                                (1.0 / KK) * (line.weight * rho));
                    }
                } else {
                    const EntryGroup g =
                        b.entries.in_group[static_cast<std::size_t>(piece)];
                    const Real area =
                        b.entries.pieces[static_cast<std::size_t>(piece)].area;
                    for (int k = 0; k < KK; ++k) {
                        row.add({{SetKind::IN, 0}, g.first + k},
                                (1.0 / (PI * area)) * (line.weight * rho));
                    }
                }
                Answer a;
                a.kind = Answer::Kind::EVENT;
                a.distance = 0.0;
                a.point = t.point;
                a.handle = pack(t.st, piece);
                a.lines = 0;
                a.visibility = {t.point, b.normal, b.normal, 1,
                                static_cast<std::uint64_t>(piece)};
                return a;
            };
            r.line = [box, rho](const Handle&, int, Vec2 u) {
                LineDraw d;
                d.direction = face_square_direction(box->frame, u, true);
                d.weight = rho;
                d.density = dot(d.direction, box->normal) / PI;
                return d;
            };
            r.kernel = [box, rho](const Handle& h, const Toward& to) {
                const Box& b = *box;
                const Vec3 p = b.surface().point(handle_st(h));
                KernelValue k;
                const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
                const Real cosine = dot(w, b.normal);
                if (cosine > 0.0) {
                    k.value = (cosine / PI) * rho;
                    k.density = cosine / PI;
                }
                k.leaving.origin = p;
                k.leaving.direction = w;
                if (to.is_point) {
                    k.leaving.length = length(to.where - p);
                }
                k.leaving.face = b.face;
                k.leaving.st = handle_st(h);
                return k;
            };
            r.transmit = [box](const LineSegment& s) {
                return visibility_of(crosses_surface(*box, s));
            };
            return r;
        }

        // The diffuse slab's field part on the entries e; *field_rays gets, by
        // in-entry, the lines of the column (0 for a closed form).
        FieldPart diffuse_field(const Box& box, const RayPart& rays, Colour rho,
                                const FieldBuildCounts& passage, const CellEntries& e,
                                std::vector<int>* field_rays) {
            UnifiedCell twin;
            twin.geometry = box.geometry;
            twin.rays = rays;
            const BuiltFieldPart built = build_field_part(twin, e, passage);
            const SparseBlock& s = std::get<SparseBlock>(built.part.blocks[0].payload);
            const int KK = box.geometry.K * box.geometry.K;
            std::vector<int> rows, cols, group_of_column;
            std::vector<Colour> vals;
            std::vector<int> counts(static_cast<std::size_t>(e.in_count()), 0);
            for (int c = 0; c < e.in_count(); ++c) {
                const int piece = e.in_ref[static_cast<std::size_t>(c)].piece;
                group_of_column.push_back(piece);
                const bool on_surface =
                    e.pieces[static_cast<std::size_t>(piece)].face == box.face;
                if (!on_surface) {
                    counts[static_cast<std::size_t>(c)] =
                        built.rays[static_cast<std::size_t>(c)];
                    continue;
                }
                const EntryGroup out = e.out_group[static_cast<std::size_t>(piece)];
                for (int k = 0; k < KK; ++k) {
                    rows.push_back(out.first + k);
                    cols.push_back(c);
                    vals.push_back((1.0 / KK) * rho);
                }
            }
            for (std::size_t k = 0; k < s.vals.size(); ++k) {
                const int piece = e.in_ref[static_cast<std::size_t>(s.cols[k])].piece;
                if (e.pieces[static_cast<std::size_t>(piece)].face != box.face) {
                    rows.push_back(s.rows[k]);
                    cols.push_back(s.cols[k]);
                    vals.push_back(s.vals[k]);
                }
            }
            FieldPart part;
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.payload = make_sparse_block(rows, cols, vals, group_of_column,
                                              static_cast<int>(e.pieces.size()));
            part.blocks.push_back(std::move(block));
            if (field_rays) {
                *field_rays = counts;
            }
            return part;
        }

        // The box and its cell shell: geometry, the box's entries, ability flags.
        HandmadeCell shell(Vec3 half, int n, int K, int face,
                           std::shared_ptr<const Box>* box) {
            HandmadeCell h;
            CellGeometry g = box_geometry(half, n, K);
            h.entries = box_entries(g);
            *box = std::make_shared<const Box>(g, h.entries, face);
            h.cell.geometry = std::move(g);
            return h;
        }

    }  // namespace

    HandmadeCell diffuse_slab(Vec3 half, int n, int K, int face, Colour rho,
                              SlabParts parts, const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        const RayPart rays = diffuse_rays(box, rho);
        h.cell.declaration.content = content_id(1, *box, rho, 0.0);
        h.cell.abilities.set(Ability::ANALYTIC_KERNEL);
        h.cell.abilities.albedo = [rho](const Handle&) { return rho; };
        if (parts != SlabParts::FIELD_ONLY) {
            h.cell.rays = rays;
        }
        if (parts == SlabParts::RAYS_ONLY) {
            h.cell.declaration.gives = Gives::RAYS_ONLY;
            h.cell.declaration.premise = "the field part is the framework's builder's";
            h.cell.declaration.premise_test = "the builder's counts converge";
            return h;
        }
        h.cell.declaration.gives =
            parts == SlabParts::BOTH ? Gives::BOTH : Gives::FIELD_ONLY;
        if (parts == SlabParts::FIELD_ONLY) {
            h.cell.declaration.premise = "the rays leave the face the field leaves by";
            h.cell.declaration.premise_test =
                "legal(): the field part against the builder's";
        }
        // The field part: the surface's columns by their closed form, the others by
        // free passage through the box (the twin: the same ray part, built with
        // `passage`).
        h.cell.callbacks.express = [box, rays, rho, passage](const CellEntries& e) {
            return diffuse_field(*box, rays, rho, passage, e, nullptr);
        };
        h.cell.field =
            diffuse_field(*box, rays, rho, passage, h.entries, &h.field_rays);
        return h;
    }

    HandmadeCell mirror_slab(Vec3 half, int n, int K, int face, Colour k) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        h.cell.declaration.content = content_id(2, *box, k, 0.0);
        h.cell.declaration.gives = Gives::RAYS_ONLY;
        h.cell.declaration.premise = "the field part is the framework's builder's";
        h.cell.declaration.premise_test = "the builder's counts converge";
        h.cell.rays.answer = [box, k](const Line& line, Receiver&) {
            const Box& b = *box;
            if (line.start == Line::Start::LEAVE) {
                return ended(0.0);
            }
            const Trace t = trace(b, line);
            if (t.kind == Trace::Kind::PASS) {
                return passed(t, line.weight);
            }
            if (t.kind == Trace::Kind::BACK) {
                return ended(t.distance);
            }
            Trace out = t;
            out.direction =
                line.direction - (2.0 * dot(line.direction, b.normal)) * b.normal;
            return passed(out, line.weight * k);
        };
        h.cell.rays.transmit = [box](const LineSegment& s) {
            return visibility_of(crosses_surface(*box, s));
        };
        return h;
    }

    HandmadeCell lamp(Vec3 half, int n, int K, int face, Vec2 lo, Vec2 hi, Colour Le) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        const FaceGeometry& fg = box->surface();
        const Real area = (hi.x - lo.x) * (hi.y - lo.y) * fg.scale();
        const Colour power = (area * PI) * Le;
        const auto holds = [lo, hi](Vec2 st) {
            return st.x >= lo.x && st.x <= hi.x && st.y >= lo.y && st.y <= hi.y;
        };
        h.cell.declaration.content =
            content_id(3, *box, Le, area + lo.x + 3.0 * lo.y + 5.0 * hi.x + 7.0 * hi.y);
        h.cell.declaration.gives = Gives::BOTH;
        h.cell.abilities.set(Ability::SOURCE_ONLY);
        h.cell.abilities.set(Ability::ANALYTIC_SOURCE);
        // The emitter: the rectangle, counter-clockwise about the outward normal.
        AnalyticEmitter em;
        const Vec2 corners[4] = {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}};
        for (int i = 0; i < 4; ++i) {
            em.vertices.push_back(fg.point(corners[fg.hand > 0 ? i : 3 - i]));
        }
        em.normal = box->normal;
        em.radiance = Le;
        h.cell.abilities.emitters.push_back(em);
        h.cell.source.analytic_count = 1;
        // Rays: the body is black; a line that enters the face at a point of the
        // rectangle meets the emission.
        h.cell.rays.answer = [box, holds, Le, area](const Line& line, Receiver&) {
            const Box& b = *box;
            if (line.start == Line::Start::ENTER && line.face == b.face &&
                holds(line.st)) {
                Answer a;
                a.kind = Answer::Kind::EMIT;
                a.distance = 0.0;
                a.point = b.surface().point(line.st);
                a.radiance = line.weight * Le;
                a.cosine = -dot(line.direction, b.normal);
                a.density = 1.0 / area;
                return a;
            }
            return ended(0.0);
        };
        // The body is black: a segment that passes through it is blocked, one that ends
        // on the rectangle (a connection to the lamp) or does not meet the box is not.
        h.cell.rays.transmit = [box](const LineSegment& s) {
            return visibility_of(crosses_body(*box, s));
        };
        // The source: lines from the rectangle about its normal, carrying the power;
        // the radiance toward a point of space.
        h.cell.source.emit = [box, lo, hi, power](int, int of, Vec2 u, Vec2 v) {
            const Box& b = *box;
            Line l;
            l.start = Line::Start::INSIDE;
            l.carries = Line::Carries::LIGHT;
            const Vec2 st{lo.x + u.x * (hi.x - lo.x), lo.y + u.y * (hi.y - lo.y)};
            l.face = b.face;
            l.st = st;
            l.origin = b.surface().point(st);
            l.direction = face_square_direction(b.frame, v, true);
            l.weight = (1.0 / of) * power;
            return l;
        };
        h.cell.source.toward = [box, lo, hi, area, Le](Vec3 x, Vec2 u) {
            const Box& b = *box;
            SourceToward t;
            const Vec2 st{lo.x + u.x * (hi.x - lo.x), lo.y + u.y * (hi.y - lo.y)};
            t.point = b.surface().point(st);
            t.normal = b.normal;
            t.reachable = dot(x - t.point, b.normal) > 0.0;
            t.radiance = Le;
            t.density = 1.0 / area;
            t.measure = DensityMeasure::AREA;
            return t;
        };
        {
            Vec3 a = em.vertices[0], c = em.vertices[0];
            for (const Vec3& p : em.vertices) {
                a = {std::min(a.x, p.x), std::min(a.y, p.y), std::min(a.z, p.z)};
                c = {std::max(c.x, p.x), std::max(c.y, p.y), std::max(c.z, p.z)};
            }
            h.cell.source.bounds = {a, c, box->normal, 1.0, power};
        }
        // The operator is none: the black body takes every line.
        h.cell.callbacks.express = [](const CellEntries& e) {
            FieldPart part;
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.payload = make_sparse_block(
                {}, {}, {}, std::vector<int>(static_cast<std::size_t>(e.in_count()), 0),
                1);
            part.blocks.push_back(std::move(block));
            return part;
        };
        h.cell.field = h.cell.callbacks.express(h.entries);
        return h;
    }

}  // namespace bolt
