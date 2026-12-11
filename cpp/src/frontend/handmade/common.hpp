// What the hand-written cells share (private to handmade/src): the box a cell stands
// on, the packing of reals into a handle, the free flight of a line through the empty
// box, the answers every cell makes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#include "bolt/core/keyed.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/frontend/handmade/box.hpp"
#include "bolt/frontend/handmade/cells.hpp"
#include "bolt/unified/locate.hpp"

namespace bolt {

    namespace detail {

        // The box a hand-written cell stands on, shared by its closures.
        struct Box {
            CellGeometry geometry;
            // The entries the cell's rows refer to: the box's own until the assembly's
            // are given (express(entries) binds them); mutable because the cell's
            // closures hold the box as a const and are bound once, before any line is
            // asked.
            mutable CellEntries entries;
            mutable EntryLocator locator;
            int face;
            Frame frame;
            Vec3 normal;
            Box(CellGeometry g, CellEntries e, int surface_face)
                : geometry(std::move(g)), entries(std::move(e)),
                  locator(geometry, entries), face(surface_face),
                  frame(surface_face >= 0
                            ? geometry.faces[static_cast<std::size_t>(surface_face)]
                                  .frame()
                            : Frame{}),
                  normal(frame.m) {}
            // Takes the assembly's entries: rows and the locator follow them.
            void rebind(const CellEntries& e) const {
                entries = e;
                locator = EntryLocator(geometry, entries);
            }
            const FaceGeometry& surface() const {
                return geometry.faces[static_cast<std::size_t>(face)];
            }
        };

        // The hand of a handle: the point's face coordinates and the piece, packed.
        inline Handle pack(Vec2 st, int piece) {
            Handle h;
            std::memcpy(&h.word[0], &st.x, sizeof(Real));
            std::memcpy(&h.word[1], &st.y, sizeof(Real));
            h.word[2] = static_cast<std::uint64_t>(piece);
            return h;
        }
        inline Vec2 handle_st(const Handle& h) {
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

        inline Trace trace(const Box& b, const Line& line) {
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

        inline Answer passed(const Trace& t, Colour weight) {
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

        inline Answer ended(Real distance) {
            Answer a;
            a.kind = Answer::Kind::ENDED;
            a.distance = distance;
            return a;
        }

        inline std::uint64_t bits(Real r) {
            std::uint64_t w = 0;
            std::memcpy(&w, &r, sizeof(Real));
            return w;
        }

        inline std::uint64_t content_id(std::uint64_t tag, const Box& b, Colour c,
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

        // The box and its cell shell: geometry, the box's entries, ability flags.
        inline HandmadeCell shell(Vec3 half, int n, int K, int face,
                                  std::shared_ptr<const Box>* box) {
            HandmadeCell h;
            CellGeometry g = box_geometry(half, n, K);
            h.entries = box_entries(g);
            *box = std::make_shared<const Box>(g, h.entries, face);
            h.cell.geometry = std::move(g);
            return h;
        }

        // A direction uniform on the unit sphere from the number pair u.
        inline Vec3 uniform_sphere(Vec2 u) {
            const Real z = 1.0 - 2.0 * u.x;
            const Real r = std::sqrt(std::max<Real>(0.0, 1.0 - z * z));
            const Real phi = 2.0 * PI * u.y;
            return {r * std::cos(phi), r * std::sin(phi), z};
        }

        // Two unit vectors completing m to a frame.
        inline Frame frame_about(Vec3 m) {
            const Vec3 helper =
                std::abs(m.x) < 0.5 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
            const Vec3 t1 = normalize(cross(helper, m));
            return {t1, cross(m, t1), m};
        }

        // One probe line into every in-entry of the box (the centre of the piece's
        // first polygon, the centre of the square), as legal() takes them.
        inline std::vector<Line> probe_lines(const Box& b) {
            std::vector<Line> out;
            for (int e = 0; e < b.entries.in_count(); ++e) {
                const EntryRef ref = b.entries.in_ref[static_cast<std::size_t>(e)];
                const EntryPiece& pc =
                    b.entries.pieces[static_cast<std::size_t>(ref.piece)];
                const FaceGeometry& face =
                    b.geometry.faces[static_cast<std::size_t>(pc.face)];
                Vec2 c{};
                for (const Vec2& v : pc.polygons[0]) {
                    c = c + v;
                }
                c = (1.0 / static_cast<Real>(pc.polygons[0].size())) * c;
                const int K = b.geometry.K;
                Line l;
                l.start = Line::Start::ENTER;
                l.face = pc.face;
                l.st = c;
                l.origin = face.point(c);
                l.direction = face_square_direction(face.frame(),
                                                    {Real((ref.square % K + 0.5) / K),
                                                     Real((ref.square / K + 0.5) / K)},
                                                    false);
                out.push_back(l);
            }
            return out;
        }

        class Discard : public Receiver {
        public:
            void add(const Unknown&, Colour) override {}
        };

        inline Real largest_channel(Colour c) {
            return std::max({c.x, c.y, c.z});
        }

        // The size of what a ray part's events keep as sharp lines (i < n): the largest
        // weight of such a line over the probes. For a cell given as field only.
        inline Real sharp_size(const RayPart& rays, const Box& b) {
            Real size = 0.0;
            Discard row;
            for (const Line& l : probe_lines(b)) {
                const Answer a = rays.answer(l, row);
                if (a.kind == Answer::Kind::EVENT) {
                    for (int i = 0; i < a.lines; ++i) {
                        size = std::max(
                            size,
                            largest_channel(rays.line(a.handle, i, {0.3, 0.7}).weight));
                    }
                }
            }
            return size;
        }

        // The row of a diffuse event on the piece: for a line carrying LIGHT rho / K^2
        // on each out-entry of the piece; for a line carrying RADIANCE rho / (pi area)
        // on each in-entry of the piece, or, with `product` >= 0, rho / pi on the one
        // unknown of the piece in the named product of that index.
        inline void diffuse_row(const Box& b, int piece, const Line& line, Colour rho,
                                int product, Receiver& row) {
            const int KK = b.geometry.K * b.geometry.K;
            if (line.carries == Line::Carries::LIGHT) {
                const EntryGroup g =
                    b.entries.out_group[static_cast<std::size_t>(piece)];
                for (int k = 0; k < KK; ++k) {
                    row.add({{SetKind::OUT, 0}, g.first + k},
                            (1.0 / KK) * (line.weight * rho));
                }
            } else if (product >= 0) {
                row.add({{SetKind::PRODUCT, product}, piece},
                        (1.0 / PI) * (line.weight * rho));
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
        }

        // An IN -> OUT sparse block of the triplets, kept by piece, with its arrival.
        inline Block table_block(const std::vector<int>& rows,
                                 const std::vector<int>& cols,
                                 const std::vector<Colour>& vals, const CellEntries& e,
                                 Arrival arrival) {
            std::vector<int> group_of_column;
            for (int c = 0; c < e.in_count(); ++c) {
                group_of_column.push_back(e.in_ref[static_cast<std::size_t>(c)].piece);
            }
            Block block;
            block.from = {SetKind::IN, 0};
            block.to = {SetKind::OUT, 0};
            block.arrival = arrival;
            block.payload = make_sparse_block(rows, cols, vals, group_of_column,
                                              static_cast<int>(e.pieces.size()));
            return block;
        }

        // The diffuse slab's field part on the entries e: two blocks. KEPT: the free
        // passage through the box (the columns of the other faces, as the framework's
        // builder built them with `passage`); MIXED: the Lambert part, the surface's
        // own columns in closed form (rho / K^2 on each out-entry of the piece).
        // *field_rays gets, by in-entry, the lines of the column (0 for a closed form).
        inline FieldPart diffuse_field(const Box& box, const RayPart& rays, Colour rho,
                                       const FieldBuildCounts& passage,
                                       const CellEntries& e,
                                       std::vector<int>* field_rays) {
            UnifiedCell twin;
            twin.geometry = box.geometry;
            twin.rays = rays;
            const BuiltFieldPart built = build_field_part(twin, e, passage);
            const int KK = box.geometry.K * box.geometry.K;
            const auto on_surface = [&](int c) {
                const int piece = e.in_ref[static_cast<std::size_t>(c)].piece;
                return e.pieces[static_cast<std::size_t>(piece)].face == box.face;
            };
            std::vector<int> counts(static_cast<std::size_t>(e.in_count()), 0);
            std::vector<int> mrows, mcols;
            std::vector<Colour> mvals;
            for (int c = 0; c < e.in_count(); ++c) {
                if (!on_surface(c)) {
                    counts[static_cast<std::size_t>(c)] =
                        built.rays[static_cast<std::size_t>(c)];
                    continue;
                }
                const EntryGroup out = e.out_group[static_cast<std::size_t>(
                    e.in_ref[static_cast<std::size_t>(c)].piece)];
                for (int k = 0; k < KK; ++k) {
                    mrows.push_back(out.first + k);
                    mcols.push_back(c);
                    mvals.push_back((1.0 / KK) * rho);
                }
            }
            // The twin's columns of the other faces, each by what it kept and mixed.
            std::vector<int> krows, kcols;
            std::vector<Colour> kvals;
            for (std::size_t b = 0; b < built.part.blocks.size(); ++b) {
                const SparseBlock& s =
                    std::get<SparseBlock>(built.part.blocks[b].payload);
                const bool kept = built.part.blocks[b].arrival == Arrival::KEPT;
                for (std::size_t k = 0; k < s.vals.size(); ++k) {
                    if (on_surface(s.cols[k])) {
                        continue;
                    }
                    (kept ? krows : mrows).push_back(s.rows[k]);
                    (kept ? kcols : mcols).push_back(s.cols[k]);
                    (kept ? kvals : mvals).push_back(s.vals[k]);
                }
            }
            FieldPart part;
            part.blocks.push_back(table_block(krows, kcols, kvals, e, Arrival::KEPT));
            part.blocks.push_back(table_block(mrows, mcols, mvals, e, Arrival::MIXED));
            if (field_rays) {
                *field_rays = counts;
            }
            return part;
        }

        // Whether the surface in the face `box.face` blocks a straight segment (a
        // connection is a visibility question): it does when the segment crosses the
        // face's plane strictly, its end points on the two sides, at a point of the
        // face. A segment that ends on the plane, starts on it or lies in it is not
        // crossing it: it reaches the surface or leaves it, which is not passing it. A
        // segment of infinite length crosses when it starts on one side and goes toward
        // the other.
        inline bool crosses_surface(const Box& b, const LineSegment& s) {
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

        // The length of a segment inside the box's open interior: the whole segment
        // (from an event to its target, in the cell's frame, however far outside the
        // box it starts or ends) clipped by the faces' planes. 0 for a segment that
        // only ends on a face, runs in its plane or misses the box.
        inline Real inside_length(const Box& b, const LineSegment& s) {
            Real t0 = 0.0, t1 = s.length;
            for (const FaceGeometry& f : b.geometry.faces) {
                const Vec3 m = f.normal();
                const Real d0 = dot(s.origin - f.origin, m), dn = dot(s.direction, m);
                if (dn == 0.0) {
                    if (d0 >= 0.0) {
                        return 0.0;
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
                return 0.0;
            }
            const Real mid = 0.5 * (t0 + t1);
            for (const FaceGeometry& f : b.geometry.faces) {
                if (!(dot(s.origin + mid * s.direction - f.origin, f.normal()) < 0.0)) {
                    return 0.0;
                }
            }
            return t1 - t0;
        }

        // Whether a segment passes through the box's open interior (the body of a black
        // cell blocks it).
        inline bool crosses_body(const Box& b, const LineSegment& s) {
            return inside_length(b, s) > 0.0;
        }

        inline Colour visibility_of(bool blocked) {
            return blocked ? Colour{} : Colour{1.0, 1.0, 1.0};
        }

        // The segment a kernel gives for a connection (specification 5.1): from the
        // event's point along the direction, its whole length (to the target point;
        // infinite for a direction), and where it leaves the cell (face and
        // coordinates; face -1 if it leaves by none).
        inline LineSegment leaving_segment(const Box& b, Vec3 origin,
                                           const Toward& to) {
            LineSegment s;
            s.origin = origin;
            s.direction = to.is_point ? normalize(to.where - origin) : to.where;
            if (to.is_point) {
                s.length = length(to.where - origin);
            }
            RayExit x;
            if (ray_exit(b.geometry, origin, s.direction, x)) {
                s.face = x.face;
                s.st = x.st;
            }
            return s;
        }

    }  // namespace detail

}  // namespace bolt
