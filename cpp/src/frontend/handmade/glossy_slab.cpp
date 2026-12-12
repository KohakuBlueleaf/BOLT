#include "bolt/frontend/handmade/glossy_slab.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>

#include "diffuse_surface.hpp"

namespace bolt {

    namespace {

        using namespace detail;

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
        h.cell.declaration.content = content_id(
            7, *box, {rho_d.x, rho_d.y, rho_d.z, rho_s.x, rho_s.y, rho_s.z, e});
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
            // The weight f cos_o / density of the reciprocal lobe f = rho_s (e + 1) / (2 pi)
            // (r . wo)^e / max(cos_i, cos_o): rho_s min(1, cos_o / cos_i), at most rho_s
            // however grazing the incoming direction (no division by cos_i where it is
            // not the larger), so a column never carries more than rho_s.
            const Real co = dot(d.direction, m), ci = -dot(ev.d, m);
            if (co > 0.0) {
                d.weight = (ci > co ? co / ci : Real(1.0)) * rho_s;
            }
            return d;
        };
        // The kernel holds only the part of the response that has NO ray line: the
        // Lambert part (the field law's). The lobe is carried by the event's ray line,
        // which counts the emission it meets; a connection that took the lobe too would
        // count the lamp's highlight twice (specification 5.1, 7.1).
        r.kernel = [box, rho_d](const Handle& hd, const Toward& to) {
            const Box& b = *box;
            const GlossyEvent ev = unpack_glossy(b, hd);
            const Vec3 p = b.surface().point(ev.st);
            KernelValue k;
            const Vec3 w = to.is_point ? normalize(to.where - p) : to.where;
            const Real co = dot(w, b.normal);
            if (co > 0.0) {
                k.value = (co / PI) * rho_d;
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
            // Lambert part of the surface's columns in closed form (the twin has none: the
            // builder follows the lines with the row discarded, and the twin's Lambert line
            // has weight 0). The blocks are taken by their arrival, not by their place.
            const SparseBlock* kept_block = nullptr;
            const SparseBlock* mixed_block = nullptr;
            for (const Block& blk : built.part.blocks) {
                (blk.arrival == Arrival::KEPT ? kept_block : mixed_block) =
                    &std::get<SparseBlock>(blk.payload);
            }
            if (!kept_block || !mixed_block) {
                throw std::logic_error("glossy slab: the builder gave no kept or no mixed block");
            }
            const SparseBlock& kept = *kept_block;
            const SparseBlock& mixed = *mixed_block;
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

}  // namespace bolt
