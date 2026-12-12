#include "bolt/frontend/emitter/emitter_cell.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/common/region_cell.hpp"

namespace bolt {

    namespace {

        bool nonnegative(Colour c) {
            return c.x >= 0.0 && c.y >= 0.0 && c.z >= 0.0;
        }

        // The operator of an emitter is none: the black body takes every line.
        void give_zero_operator(UnifiedCell& cell) {
            cell.callbacks.express = [](const CellEntries& e) {
                FieldPart part;
                Block block;
                block.from = {SetKind::IN, 0};
                block.to = {SetKind::OUT, 0};
                block.payload = make_sparse_block(
                    {}, {}, {},
                    std::vector<int>(static_cast<std::size_t>(e.in_count()), 0), 1);
                part.blocks.push_back(std::move(block));
                return part;
            };
        }

        Answer ended(Real distance) {
            Answer a;
            a.kind = Answer::Kind::ENDED;
            a.distance = distance;
            return a;
        }

        // The point of a face at the face coordinates, as 3D vertices of a polygon
        // counter-clockwise about the face's normal.
        std::vector<Vec3> vertices_about_normal(const FaceGeometry& f,
                                                const Polygon& p) {
            std::vector<Vec3> v;
            for (std::size_t i = 0; i < p.size(); ++i) {
                v.push_back(f.point(p[f.hand > 0 ? i : p.size() - 1 - i]));
            }
            return v;
        }

        void box_of(const std::vector<Vec3>& v, Vec3* lo, Vec3* hi) {
            *lo = *hi = v[0];
            for (const Vec3& p : v) {
                *lo = {std::min(lo->x, p.x), std::min(lo->y, p.y),
                       std::min(lo->z, p.z)};
                *hi = {std::max(hi->x, p.x), std::max(hi->y, p.y),
                       std::max(hi->z, p.z)};
            }
        }

    }  // namespace

    EmitterCell EmitterCell::face(const Region& region, int n, int K, int face,
                                  const Polygon& part_in, Colour Le) {
        const RegionCell rc = region_cell(region, n, K);
        if (face < 0 || face >= static_cast<int>(rc.geometry.faces.size())) {
            throw std::invalid_argument("emitter: the face is out of range");
        }
        if (!nonnegative(Le)) {
            throw std::invalid_argument("emitter: a negative radiance");
        }
        const FaceGeometry& fg = rc.geometry.faces[static_cast<std::size_t>(face)];
        Polygon part = part_in.empty() ? fg.polygon
                                       : intersect_convex(counter_clockwise(part_in),
                                                          fg.polygon);
        const Real A = area(part) * fg.scale();
        if (!(A > 0.0)) {
            throw std::invalid_argument("emitter: the emitting part has no area in the "
                                        "face");
        }
        const Frame frame = fg.frame();
        const Vec3 normal = frame.m;
        const Colour power = (A * PI) * Le;
        EmitterCell out;
        UnifiedCell& c = out.cell_;
        c.placement = rc.placement;
        c.geometry = rc.geometry;
        // The geometry is captured whole: the closures below are the cell's.
        const auto geometry = std::make_shared<const CellGeometry>(rc.geometry);
        c.abilities.set(Ability::SOURCE_ONLY);
        c.abilities.set(Ability::ANALYTIC_SOURCE);
        AnalyticEmitter em;
        em.vertices = vertices_about_normal(fg, part);
        em.normal = normal;
        em.radiance = Le;
        c.abilities.emitters.push_back(em);
        c.source.analytic_count = 1;
        c.declaration.gives = Gives::BOTH;
        give_zero_operator(c);

        // Rays: a line that enters the face at a point of the part meets the emission
        // (the body is black: every other line ends).
        c.rays.answer = [geometry, face, part, Le, A, normal](const Line& line,
                                                              Receiver&) {
            const FaceGeometry& f = geometry->faces[static_cast<std::size_t>(face)];
            if (line.start == Line::Start::ENTER && line.face == face &&
                inside_margin(part, line.st) >= 0.0) {
                Answer a;
                a.kind = Answer::Kind::EMIT;
                a.distance = 0.0;
                a.point = f.point(line.st);
                a.radiance = line.weight * Le;
                a.cosine = -dot(line.direction, normal);
                a.density = 1.0 / A;
                return a;
            }
            return ended(0.0);
        };
        // A segment that crosses the body is blocked; one that ends on the face (a
        // connection to the emitter) or misses the cell is not.
        c.rays.transmit = [geometry](const LineSegment& s) {
            return crosses_interior(*geometry, s) ? Colour{} : Colour{1.0, 1.0, 1.0};
        };
        c.source.emit = [geometry, face, part, frame, power](int, int of, Vec2 u,
                                                              Vec2 v) {
            const FaceGeometry& f = geometry->faces[static_cast<std::size_t>(face)];
            Line l;
            l.start = Line::Start::INSIDE;
            l.carries = Line::Carries::LIGHT;
            l.face = face;
            l.st = sample_polygon(part, u);
            l.origin = f.point(l.st);
            l.direction = face_square_direction(frame, v, true);
            l.weight = (1.0 / of) * power;
            return l;
        };
        c.source.toward = [geometry, face, part, A, normal, Le](Vec3 x, Vec2 u) {
            const FaceGeometry& f = geometry->faces[static_cast<std::size_t>(face)];
            SourceToward t;
            t.point = f.point(sample_polygon(part, u));
            t.normal = normal;
            // A point behind the face is reachable by a line (the source has extent);
            // no radiance arrives there.
            t.reachable = true;
            t.radiance = dot(x - t.point, normal) > 0.0 ? Le : Colour{};
            t.density = 1.0 / A;
            t.measure = DensityMeasure::AREA;
            return t;
        };
        // The field form on the entries it is bound to: the light that leaves through
        // the face is, on each out-entry of a piece of the face, L x (the part of the
        // piece the emitting part covers) x (the square's projected solid angle pi /
        // K^2) of flux.
        c.abilities.set(Ability::SOURCE_FIELD);
        c.callbacks.express_source = [geometry, face, part, Le](const CellEntries& e) {
            const FaceGeometry& f = geometry->faces[static_cast<std::size_t>(face)];
            const Real mu = PI / static_cast<Real>(geometry->K * geometry->K);
            SourceVector v;
            v.set = {SetKind::OUT, 0};
            v.arrival_class = 0;
            v.values.assign(static_cast<std::size_t>(e.out_count()), Colour{});
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                if (e.pieces[p].face != face) {
                    continue;
                }
                Real covered = 0.0;
                for (const Polygon& poly : e.pieces[p].polygons) {
                    covered += area(intersect_convex(poly, part));
                }
                covered *= f.scale();
                for (int k = 0; k < e.out_group[p].count; ++k) {
                    v.values[static_cast<std::size_t>(e.out_group[p].first + k)] =
                        (covered * mu) * Le;
                }
            }
            return std::vector<SourceVector>{v};
        };
        c.source.bounds.power = power;
        box_of(em.vertices, &c.source.bounds.box_lo, &c.source.bounds.box_hi);
        c.source.bounds.cone_axis = normal;
        c.source.bounds.cone_cosine = 1.0;
        return out;
    }

    EmitterCell EmitterCell::volume(const Region& region, int n, int K, Colour j,
                                    int form_side) {
        if (form_side < 1) {
            throw std::invalid_argument("emitter: the field form's lattice is a count "
                                        "of 1 or more");
        }
        const RegionCell rc = region_cell(region, n, K);
        if (!nonnegative(j)) {
            throw std::invalid_argument("emitter: a negative emission");
        }
        EmitterCell out;
        UnifiedCell& c = out.cell_;
        c.placement = rc.placement;
        c.geometry = rc.geometry;
        const auto geometry = std::make_shared<const CellGeometry>(rc.geometry);
        c.abilities.set(Ability::SOURCE_ONLY);
        c.declaration.gives = Gives::BOTH;
        give_zero_operator(c);

        // The region as tetrahedra: the centroid of its vertices with each triangle of
        // each face's fan. The volume, the sampling of its points and the faces' areas.
        struct Tetra {
            Vec3 a, b, c, d;
        };
        std::vector<Tetra> tetras;
        std::vector<Real> cumulative{0.0};
        std::vector<Vec3> all;
        std::vector<Real> face_area;
        Vec3 centre{};
        for (const FaceGeometry& f : geometry->faces) {
            for (const Vec2& p : f.polygon) {
                all.push_back(f.point(p));
                centre = centre + all.back();
            }
            face_area.push_back(area(f.polygon) * f.scale());
        }
        centre = (1.0 / static_cast<Real>(all.size())) * centre;
        for (const FaceGeometry& f : geometry->faces) {
            for (std::size_t k = 1; k + 1 < f.polygon.size(); ++k) {
                const Tetra t{centre, f.point(f.polygon[0]), f.point(f.polygon[k]),
                              f.point(f.polygon[k + 1])};
                const Real v = std::abs(dot(t.b - t.a,
                                            cross(t.c - t.a, t.d - t.a))) / 6.0;
                tetras.push_back(t);
                cumulative.push_back(cumulative.back() + v);
            }
        }
        const Real V = cumulative.back();
        const Colour power = (4.0 * PI * V) * j;
        const Real surface = [&] {
            Real s = 0.0;
            for (const Real a : face_area) {
                s += a;
            }
            return s;
        }();

        c.rays.answer = [geometry, j, surface](const Line& line, Receiver&) {
            if (line.start == Line::Start::LEAVE) {
                return ended(0.0);
            }
            Vec3 o = line.origin;
            if (line.start == Line::Start::ENTER) {
                o = geometry->faces[static_cast<std::size_t>(line.face)].point(line.st);
            }
            // Light of other sources that enters is absorbed; the lines of the cell's
            // own emission (they start inside, carrying light) pass out untouched.
            if (line.start == Line::Start::INSIDE
                && line.carries == Line::Carries::LIGHT) {
                return pass_to_exit(*geometry, o, line.direction, line.weight, 0.0);
            }
            RayExit x;
            if (!ray_exit(*geometry, o, line.direction, x)) {
                return ended(0.0);
            }
            Answer a;
            a.kind = Answer::Kind::EMIT;
            a.distance = 0.0;
            a.point = o;
            a.radiance = (std::max<Real>(0.0, x.distance)) * (line.weight * j);
            a.cosine = line.start == Line::Start::ENTER
                           ? -dot(line.direction,
                                  geometry->faces[static_cast<std::size_t>(line.face)]
                                      .normal())
                           : 1.0;
            a.density = 1.0 / surface;
            return a;
        };
        c.rays.transmit = [geometry](const LineSegment& s) {
            return crosses_interior(*geometry, s) ? Colour{} : Colour{1.0, 1.0, 1.0};
        };
        // The lines of the lamp side: a point uniform in the volume (the tetrahedron by
        // u.x against the cumulative volume, rescaled; two coordinates from the
        // rescaled u.x and u.y; the third from a hash of the pair numbers, which the
        // type's two pairs cannot place), the direction uniform on the sphere.
        c.source.emit = [tetras, cumulative, V, power](int, int of, Vec2 u, Vec2 v) {
            const auto above = std::upper_bound(cumulative.begin(), cumulative.end(),
                                                Real(u.x * V));
            const std::size_t k = std::min<std::size_t>(
                tetras.size() - 1,
                static_cast<std::size_t>(
                    std::max<std::ptrdiff_t>(0, above - cumulative.begin() - 1)));
            const Real width = cumulative[k + 1] - cumulative[k];
            Real s = width > 0.0
                    ? std::clamp<Real>((u.x * V - cumulative[k]) / width, 0.0, 1.0)
                                 : Real(0.0);
            Real t = u.y;
            Real w = keyed_uniform(pack_real(u.x), pack_real(u.y), pack_real(v.x), 3);
            // Folding of the unit cube onto the tetrahedron.
            if (s + t > 1.0) {
                s = 1.0 - s;
                t = 1.0 - t;
            }
            if (t + w > 1.0) {
                const Real tmp = w;
                w = 1.0 - s - t;
                t = 1.0 - tmp;
            } else if (s + t + w > 1.0) {
                const Real tmp = w;
                w = s + t + w - 1.0;
                s = 1.0 - t - tmp;
            }
            const Tetra& T = tetras[k];
            Line l;
            l.start = Line::Start::INSIDE;
            l.carries = Line::Carries::LIGHT;
            l.origin = (1.0 - s - t - w) * T.a + s * T.b + t * T.c + w * T.d;
            l.direction = uniform_sphere(v);
            l.weight = (1.0 / of) * power;
            return l;
        };
        // The connection: a point uniform by area on ALL the faces (the face by u.x against
        // their cumulative area, rescaled, then the fan's point), density 1 over the surface:
        // the density the cell's own EMIT answer reports for the point a line meets, so that
        // the two ways of reaching a point (the connection from x, the line that meets the
        // body) have one density. A point on a face that does not face x is behind the body
        // as x sees it: radiance 0 (a point of the set with no light). Where it faces x, the
        // radiance the body sends from there toward x is j times the chord that line crosses
        // inside the body.
        c.source.toward = [geometry, face_area, j, surface](Vec3 x, Vec2 u) {
            SourceToward t;
            t.reachable = true;
            t.measure = DensityMeasure::AREA;
            Real target = u.x * surface, before = 0.0;
            std::size_t pick = face_area.size() - 1;
            for (std::size_t f = 0; f < face_area.size(); ++f) {
                if (target < before + face_area[f]) {
                    pick = f;
                    break;
                }
                before += face_area[f];
            }
            const Real r = std::clamp<Real>((target - before) / face_area[pick], 0.0,
                                            1.0);
            const FaceGeometry& g = geometry->faces[pick];
            const Vec3 y = g.point(sample_polygon(g.polygon, {r, u.y}));
            t.point = y;
            t.normal = g.normal();
            t.density = 1.0 / surface;
            if (!(dot(x - g.origin, g.normal()) > 0.0)) {
                return t;
            }
            RayExit chord;
            if (!ray_exit(*geometry, y, normalize(y - x), chord)) {
                return t;
            }
            t.radiance = std::max<Real>(0.0, chord.distance) * j;
            return t;
        };
        // The field form on the entries it is bound to: the flux that leaves by each
        // out-entry, the integral over its piece and its square of j l(y, w) cos(t) dw
        // dA, l the chord of the line from y against w inside the region, by a lattice
        // of form_side^2 points of the piece (by area) times form_side^2 directions of
        // the square (equal in projected solid angle).
        c.abilities.set(Ability::SOURCE_FIELD);
        c.callbacks.express_source = [geometry, j, form_side](const CellEntries& e) {
            const int K = geometry->K, m = form_side;
            SourceVector v;
            v.set = {SetKind::OUT, 0};
            v.arrival_class = 0;
            v.values.assign(static_cast<std::size_t>(e.out_count()), Colour{});
            for (std::size_t p = 0; p < e.pieces.size(); ++p) {
                const FaceGeometry& f =
                    geometry->faces[static_cast<std::size_t>(e.pieces[p].face)];
                const Frame frame = f.frame();
                for (const Polygon& poly : e.pieces[p].polygons) {
                    const Real weight = area(poly)
                            * f.scale() / static_cast<Real>(m * m);
                    for (int a = 0; a < m; ++a) {
                        for (int b = 0; b < m; ++b) {
                            const Vec2 st = sample_polygon(
                                poly, {Real((a + 0.5) / m), Real((b + 0.5) / m)});
                            const Vec3 y = f.point(st);
                            for (int k = 0; k < e.out_group[p].count; ++k) {
                                Real chords = 0.0;
                                for (int c = 0; c < m; ++c) {
                                    for (int d = 0; d < m; ++d) {
                                        const Vec2 sq{
                                            Real((k % K + (c + 0.5) / m) / K),
                                            Real((k / K + (d + 0.5) / m) / K)};
                                        const Vec3 w = face_square_direction(frame, sq,
                                                true);
                                        RayExit x;
                                        if (ray_exit(*geometry, y, -1.0 * w, x)) {
                                            chords += std::max<Real>(0.0, x.distance);
                                        }
                                    }
                                }
                                const Real mu = PI / static_cast<Real>(K * K);
                                Colour& out = v.values[static_cast<std::size_t>(
                                    e.out_group[p].first + k)];
                                out = out + (weight * mu
                                             * chords / static_cast<Real>(m * m)) * j;
                            }
                        }
                    }
                }
            }
            return std::vector<SourceVector>{v};
        };
        c.source.bounds.power = power;
        box_of(all, &c.source.bounds.box_lo, &c.source.bounds.box_hi);
        c.source.bounds.cone_cosine = -1.0;
        return out;
    }

}  // namespace bolt
