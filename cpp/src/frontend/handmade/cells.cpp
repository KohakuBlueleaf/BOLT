#include "bolt/frontend/handmade/cells.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "common.hpp"

namespace bolt {

    namespace {

        using namespace detail;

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

        RayPart diffuse_rays(std::shared_ptr<const Box> box, Colour rho, int product,
                             bool with_row) {
            RayPart r;
            r.answer = [box, rho, product, with_row](const Line& line, Receiver& row) {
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
                if (with_row) {
                    diffuse_row(b, piece, line, rho, product, row);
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
            r.line = [box, rho](const Handle& h, int, Vec2 u) {
                LineDraw d;
                d.origin = box->surface().point(handle_st(h));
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

    }  // namespace

    HandmadeCell diffuse_slab(Vec3 half, int n, int K, int face, Colour rho,
                              SlabParts parts, const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        // A cell that gives the rays only has no row: its light is all in its lines.
        const RayPart rays = diffuse_rays(box, rho, -1, parts != SlabParts::RAYS_ONLY);
        h.cell.declaration.content = content_id(1, *box, rho, 0.0);
        h.cell.abilities.set(Ability::ANALYTIC_KERNEL);
        h.cell.abilities.albedo = [rho](const Handle&) { return rho; };
        if (parts != SlabParts::FIELD_ONLY) {
            h.cell.rays = rays;
        }
        if (parts == SlabParts::RAYS_ONLY) {
            h.cell.declaration.gives = Gives::RAYS_ONLY;
            h.cell.declaration.premise = "the field part is the framework's builder's";
            return h;
        }
        h.cell.declaration.gives =
            parts == SlabParts::BOTH ? Gives::BOTH : Gives::FIELD_ONLY;
        if (parts == SlabParts::FIELD_ONLY) {
            h.cell.declaration.premise = "the rays leave the face the field leaves by";
            h.cell.declaration.premise_test =
                "the largest weight of a sharp line of an event (the surface has none)";
            h.cell.declaration.premise_bound = 0.0;
            h.cell.declaration.premise_measure = [box, rays] {
                return sharp_size(rays, *box);
            };
        }
        // The field part: the surface's columns by their closed form, the others by
        // free passage through the box (the twin: the same ray part, built with
        // `passage`).
        // express is correct on any legal entries of the geometry: it binds them first.
        h.cell.callbacks.express = [box, rays, rho, passage](const CellEntries& e) {
            box->rebind(e);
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
        h.cell.declaration.premise =
            "the response has no smooth part: the mirror is all sharp";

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
            // A point behind the face is reachable by a line (the source has extent);
            // no radiance arrives there.
            t.reachable = true;
            t.radiance = dot(x - t.point, b.normal) > 0.0 ? Le : Colour{};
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
        h.cell.callbacks.express = [box](const CellEntries& e) {
            box->rebind(e);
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

    HandmadeCell diffuse_slab_with_product(Vec3 half, int n, int K, int face,
                                           Colour rho,
                                           const FieldBuildCounts& passage) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        // The product: the irradiance of each piece, E = (the in-flux of the piece) /
        // area.
        Callback irradiance;
        irradiance.when = CallbackWhen::AFTER_SOLVE;
        irradiance.takes = {CallbackTakes::IN_FIELD};
        irradiance.products = {"irradiance"};
        irradiance.run = [box](CellVectors& v) {
            const CellEntries& e = box->entries;
            std::vector<Colour> E(e.pieces.size());
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const EntryGroup g = e.in_group[p];
                Colour sum{};
                for (int k = 0; k < g.count; ++k) {
                    sum = sum + v.in_field[static_cast<std::size_t>(g.first + k)];
                }
                E[p] = (1.0 / e.pieces[p].area) * sum;
            }
            (*v.products)["irradiance"] = std::move(E);
        };
        h.cell.callbacks.add("irradiance", irradiance);
        const int product = 0;  // the index of "irradiance" in product_names()
        const RayPart rays = diffuse_rays(box, rho, product, true);
        h.cell.rays = rays;
        h.cell.declaration.content = content_id(4, *box, rho, 0.0);
        h.cell.declaration.gives = Gives::BOTH;
        h.cell.callbacks.express = [box, rays, rho, passage](const CellEntries& e) {
            box->rebind(e);
            return diffuse_field(*box, rays, rho, passage, e, nullptr);
        };
        h.cell.field =
            diffuse_field(*box, rays, rho, passage, h.entries, &h.field_rays);
        return h;
    }

    HandmadeCell zero_field_slab(Vec3 half, int n, int K, int face, Colour rho) {
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        const RayPart rays = diffuse_rays(box, rho, -1, true);
        h.cell.declaration.content = content_id(5, *box, rho, 0.0);
        h.cell.declaration.gives = Gives::FIELD_ONLY;
        h.cell.declaration.premise = "the rays left out add nothing: the cell is black";
        h.cell.declaration.premise_test = "the largest column sum of the left-out "
                                          "rays' operator, built by the framework";
        h.cell.declaration.premise_bound = 0.0;
        // The test builds the operator the dropped ray part would have, and measures
        // it.
        h.cell.declaration.premise_measure = [box, rays] {
            UnifiedCell full;
            full.geometry = box->geometry;
            full.rays = rays;
            FieldBuildCounts counts;
            counts.max_events = 64;
            const BuiltFieldPart b = build_field_part(full, box->entries, counts);
            const SparseBlock& s = std::get<SparseBlock>(b.part.blocks[0].payload);
            std::vector<Colour> sum(static_cast<std::size_t>(box->entries.in_count()));
            for (std::size_t k = 0; k < s.vals.size(); ++k) {
                sum[static_cast<std::size_t>(s.cols[k])] =
                    sum[static_cast<std::size_t>(s.cols[k])] + s.vals[k];
            }
            Real size = 0.0;
            for (const Colour& c : sum) {
                size = std::max(size, largest_channel(c));
            }
            return size;
        };
        // The field part declared zero: one empty block, on any entries.
        h.cell.callbacks.express = [box](const CellEntries& e) {
            box->rebind(e);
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
