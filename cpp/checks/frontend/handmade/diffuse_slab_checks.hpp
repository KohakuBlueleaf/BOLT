// Check of check_handmade: the diffuse slab: its three forms, the closed form of its
// surface, its event.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_diffuse_field(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] const int& n_in = f.n_in;
        [[maybe_unused]] const int& n_out = f.n_out;

        // --- (1), (2), (3) have the same field part ---
        std::printf("the three diffuse slabs\n");
        {
            const std::vector<Colour> t1 = table(both.cell.field, n_out, n_in);
            const std::vector<Colour> t3 = table(field.cell.field, n_out, n_in);
            bool identical = true;
            for (std::size_t k = 0; k < t1.size(); ++k) {
                identical = identical && t1[k].x == t3[k].x && t1[k].y == t3[k].y &&
                            t1[k].z == t3[k].z;
            }
            expect(identical,
                   "(1) and (3), both expressed, have one field part, bit for bit");
            // (2): the framework's builder at the passage's own counts, another stream:
            // the difference over the measure must be within the scatter of two builds.
            const BuiltFieldPart b =
                build_field_part(rays.cell, rays.entries, {8, 8, WALK_EVENTS, 31});
            const std::vector<Colour> t2 = table(b.part, n_out, n_in);
            Real num = 0.0, den = 0.0;
            std::vector<Real> by_block(36, 0.0), by_block_ref(36, 0.0);
            for (std::size_t k = 0; k < t1.size(); ++k) {
                const int i = static_cast<int>(k % static_cast<std::size_t>(n_in));
                const int o = static_cast<int>(k / static_cast<std::size_t>(n_in));
                const Real nu = both.entries.in_measure[static_cast<std::size_t>(i)];
                const int fi =
                    both.entries
                        .pieces[static_cast<std::size_t>(
                            both.entries.in_ref[static_cast<std::size_t>(i)].piece)]
                        .face;
                const int fo =
                    both.entries
                        .pieces[static_cast<std::size_t>(
                            both.entries.out_ref[static_cast<std::size_t>(o)].piece)]
                        .face;
                num += nu * (std::abs(t1[k].x - t2[k].x) + std::abs(t1[k].y - t2[k].y) +
                             std::abs(t1[k].z - t2[k].z));
                den += nu * (t1[k].x + t1[k].y + t1[k].z);
                by_block[static_cast<std::size_t>(fi * 6 + fo)] +=
                    nu * (t2[k].x - t1[k].x + t2[k].y - t1[k].y + t2[k].z - t1[k].z);
                by_block_ref[static_cast<std::size_t>(fi * 6 + fo)] +=
                    nu * (t1[k].x + t1[k].y + t1[k].z);
            }
            Real worst_block = 0.0;
            for (std::size_t k = 0; k < 36; ++k) {
                if (by_block_ref[k] > 0.0) {
                    worst_block =
                        std::max(worst_block, std::abs(by_block[k]) / by_block_ref[k]);
                }
            }
            std::printf(
                "  (1) against the builder's table of (2), 8 x 8 counts: entries "
                "%.4f of the measure, worst face-pair block %.4f\n",
                num / den, worst_block);
        }
    }

    inline void check_closed_form(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& field = f.field;
        [[maybe_unused]] const int& n_in = f.n_in;
        [[maybe_unused]] const int& n_out = f.n_out;

        // --- the closed form of the surface's columns ---
        {
            const std::vector<Colour> t = table(both.cell.field, n_out, n_in);
            bool exact = true;
            for (int i = 0; i < n_in; ++i) {
                const EntryRef r = both.entries.in_ref[static_cast<std::size_t>(i)];
                if (both.entries.pieces[static_cast<std::size_t>(r.piece)].face !=
                    SURFACE) {
                    continue;
                }
                Colour sum{};
                for (int o = 0; o < n_out; ++o) {
                    const Colour v = t[static_cast<std::size_t>(o) * n_in + i];
                    sum = sum + v;
                    const int op =
                        both.entries.out_ref[static_cast<std::size_t>(o)].piece;
                    if (v.x != 0.0) {
                        exact =
                            exact && op == r.piece &&
                            near(v.x, RHO.x / (K * K), numerics().check_legal_round);
                    }
                }
                exact = exact && near(sum, RHO, numerics().check_legal_round);
            }
            expect(exact, "a surface in-entry sends rho / K^2 to each out-entry of its "
                          "piece, rho in all");
        }
    }

    inline void check_diffuse_event(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;

        // --- the diffuse event ---
        std::printf("the diffuse event\n");
        {
            const FaceGeometry& fg = both.cell.geometry.faces[SURFACE];
            const Vec3 m = fg.normal();
            const Vec3 d = normalize(Vec3{0.3, -0.2, -1.0});
            Line l = entering(both, SURFACE, {0.4, 0.6}, d);
            l.weight = {2.0, 1.0, 0.5};
            Collect light;
            const Answer a = both.cell.rays.answer(l, light);
            const int piece = [&] {
                for (std::size_t p = 0; p < both.entries.pieces.size(); ++p) {
                    const EntryPiece& pc = both.entries.pieces[p];
                    if (pc.face == SURFACE &&
                        pc.iu == static_cast<int>(0.4 * fg.grid.nu) &&
                        pc.iv == static_cast<int>(0.6 * fg.grid.nv)) {
                        return static_cast<int>(p);
                    }
                }
                return -1;
            }();
            expect(
                a.kind == Answer::Kind::EVENT && a.distance == 0.0 && a.lines == 0 &&
                    piece >= 0,
                "a line entering the surface's face meets an EVENT at distance 0, no "
                "lines of its own");
            bool on_piece = light.rows.size() == static_cast<std::size_t>(K * K);
            for (const auto& r : light.rows) {
                on_piece = on_piece && r.first.set.kind == SetKind::OUT &&
                           both.entries.out_ref[static_cast<std::size_t>(r.first.index)]
                                   .piece == piece;
            }
            expect(on_piece &&
                       near(light.sum(), RHO * l.weight, numerics().check_legal_round),
                   "LIGHT: the row is on the out-entries of the piece and sums to rho "
                   "times the weight");
            Line r = l;
            r.carries = Line::Carries::RADIANCE;
            r.weight = {1.0, 1.0, 1.0};
            Collect read;
            both.cell.rays.answer(r, read);
            const Real area = both.entries.pieces[static_cast<std::size_t>(piece)].area;
            bool on_in = read.rows.size() == static_cast<std::size_t>(K * K);
            for (const auto& row : read.rows) {
                on_in = on_in && row.first.set.kind == SetKind::IN &&
                        both.entries.in_ref[static_cast<std::size_t>(row.first.index)]
                                .piece == piece;
            }
            expect(
                on_in && near(read.sum(), (K * K / (PI * area)) * RHO,
                              numerics().check_legal_round),
                "RADIANCE: the row is on the in-entries of the piece, rho / (pi area) "
                "each");
            // The cosine draw: weight rho, out of the face, density cos / pi; the mean
            // cosine is 2/3 (statistical: keyed numbers, a number of standard errors).
            Real mean = 0.0, sq = 0.0;
            bool law = true;
            const int draws = 4096;
            for (int k = 0; k < draws; ++k) {
                const Vec2 u{keyed_uniform(7, k, 0, 1), keyed_uniform(7, k, 0, 2)};
                const LineDraw dr = both.cell.rays.line(a.handle, a.lines, u);
                const Real c = dot(dr.direction, m);
                law = law && dr.weight.x == RHO.x && c > 0.0 &&
                      near(dr.density, c / PI, numerics().check_legal_round);
                mean += c;
                sq += c * c;
            }
            mean /= draws;
            const Real sd = std::sqrt((sq / draws - mean * mean) / draws);
            std::printf("  mean cosine of %d draws %.5f (2/3), standard error %.5f\n",
                        draws, mean, sd);
            expect(law && std::abs(mean - 2.0 / 3.0) < STANDARD_ERRORS * sd,
                   "line(h, n, u): weight rho, outward, density cos / pi, mean cosine "
                   "2/3");
            // The kernel: value / density = rho for every direction toward, and it
            // leaves by the face.
            bool kern = true;
            for (int k = 0; k < 16; ++k) {
                const Vec3 w =
                    face_square_direction(fg.frame(), {(k + 0.5) / 16, 0.37}, true);
                const KernelValue kv = both.cell.rays.kernel(a.handle, {false, w});
                kern = kern &&
                       near(kv.value, kv.density * RHO, numerics().check_legal_round) &&
                       kv.leaving.face == SURFACE && std::isinf(kv.leaving.length);
            }
            expect(kern,
                   "kernel: value = density x rho toward any direction; the segment "
                   "leaves by the face");
            // A line leaving the event passes out of the face at the event's point.
            Line leave;
            leave.start = Line::Start::LEAVE;
            leave.handle = a.handle;
            leave.direction = both.cell.rays.line(a.handle, 0, {0.3, 0.3}).direction;
            Collect none;
            const Answer p = both.cell.rays.answer(leave, none);
            expect(
                p.kind == Answer::Kind::PASS && p.face == SURFACE &&
                    near(p.st.x, 0.4, numerics().check_legal_round) &&
                    near(p.st.y, 0.6, numerics().check_legal_round) &&
                    p.distance == 0.0,
                "a line leaving the event passes out of the face at the event's point");
            // From another face a line crosses the empty box; the surface's back ends
            // it.
            Collect c2;
            const Answer through = both.cell.rays.answer(
                entering(both, 0, {0.5, 0.5}, {1.0, 0.0, 0.0}), c2);
            const Answer back = both.cell.rays.answer(
                entering(both, 4, {0.5, 0.5}, {0.0, 0.0, 1.0}), c2);
            expect(through.kind == Answer::Kind::PASS && through.face == 1 &&
                       near(through.distance, 2.0, numerics().check_legal_round) &&
                       back.kind == Answer::Kind::ENDED &&
                       near(back.distance, 0.5, numerics().check_legal_round),
                   "another face: free passage across the box, and the back of the "
                   "surface "
                   "ends a line");
        }
    }

}  // namespace handmade_check
