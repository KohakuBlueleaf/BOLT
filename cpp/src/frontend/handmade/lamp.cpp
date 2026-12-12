#include "bolt/frontend/handmade/lamp.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "box_cell.hpp"

namespace bolt {

    using namespace detail;

    HandmadeCell lamp(Vec3 half, int n, int K, int face, Vec2 lo, Vec2 hi, Colour Le) {
        if (face < 0 || face >= 6) {
            throw std::invalid_argument("lamp: the face is out of range (0 to 5)");
        }
        if (!(Le.x >= 0.0 && Le.y >= 0.0 && Le.z >= 0.0)) {
            throw std::invalid_argument("lamp: a negative radiance");
        }
        if (!(lo.x < hi.x && lo.y < hi.y)) {
            throw std::invalid_argument("lamp: the rectangle has no area (lo below hi)");
        }
        std::shared_ptr<const Box> box;
        HandmadeCell h = shell(half, n, K, face, &box);
        const FaceGeometry& fg = box->surface();
        const Real area = (hi.x - lo.x) * (hi.y - lo.y) * fg.scale();
        const Colour power = (area * PI) * Le;
        const auto holds = [lo, hi](Vec2 st) {
            return st.x >= lo.x && st.x <= hi.x && st.y >= lo.y && st.y <= hi.y;
        };
        h.cell.declaration.content =
            content_id(3, *box, {Le.x, Le.y, Le.z, lo.x, lo.y, hi.x, hi.y});
        h.cell.declaration.gives = Gives::BOTH;
        h.cell.abilities.set(Ability::SOURCE_ONLY);
        h.cell.abilities.set(Ability::ANALYTIC_SOURCE);
        h.cell.abilities.set(Ability::SOURCE_FIELD);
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
        // The source's field form on any entries: the emitted light that leaves through
        // the face is, on each out-entry of a piece of the face, Le x (the part of the
        // piece the rectangle covers) x (the square's projected solid angle pi / K^2)
        // of flux (a Lambert emitter: the same radiance in every direction). The cell
        // keeps `source.field` itself empty (data on entries that do not exist before
        // the assembly): the form is given here, for the entries it is bound to.
        h.cell.callbacks.express_source = [box, lo, hi, Le](const CellEntries& e) {
            SourceVector v;
            v.set = {SetKind::OUT, 0};
            v.arrival_class = 0;
            v.values.assign(static_cast<std::size_t>(e.out_count()), Colour{});
            const Polygon rectangle = {lo, {hi.x, lo.y}, hi, {lo.x, hi.y}};
            const Real mu = PI / static_cast<Real>(box->geometry.K * box->geometry.K);
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                if (e.pieces[p].face != box->face) {
                    continue;
                }
                Real covered = 0.0;
                for (const Polygon& poly : e.pieces[p].polygons) {
                    covered += bolt::area(intersect_convex(poly, rectangle));
                }
                covered *= box->surface().scale();
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    v.values[static_cast<std::size_t>(e.out_group[p].first + k)] =
                        (covered * mu) * Le;
                }
            }
            return std::vector<SourceVector>{v};
        };
        return h;
    }

}  // namespace bolt
