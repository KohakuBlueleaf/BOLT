// What the cells that lie on a diffuse surface share (private to frontend/handmade):
// the surface's ray part, the row of its event, the field part of the slab on any
// entries.
#pragma once

#include "box_cell.hpp"

namespace bolt {

    namespace detail {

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

        inline RayPart diffuse_rays(std::shared_ptr<const Box> box, Colour rho,
                                    int product, bool with_row) {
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

    }  // namespace detail

}  // namespace bolt
