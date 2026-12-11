// Check of check_handmade: the glossy slab.
#pragma once

#include "frontend/handmade/handmade_support.hpp"

namespace handmade_check {

    using namespace bolt;

    inline void check_glossy_slab(Fixture& f) {
        [[maybe_unused]] HandmadeCell& both = f.both;
        [[maybe_unused]] HandmadeCell& rays = f.rays;
        [[maybe_unused]] const FieldBuildCounts& build = f.build;
        [[maybe_unused]] const FieldBuildCounts& fine = f.fine;

        // --- the glossy slab ---
        std::printf("the glossy slab\n");
        {
            const Colour rd{0.5, 0.4, 0.3}, rs{0.3, 0.3, 0.3};
            const Real e = 100.0;
            HandmadeCell gl = glossy_slab(HALF, N, K, SURFACE, rd, rs, e, fine);
            check_legal("glossy slab (Lambert 0.5/0.4/0.3, lobe 0.3, exponent 100)", gl,
                        build);
            const FaceGeometry& fg = gl.cell.geometry.faces[SURFACE];
            const Vec3 m = fg.normal();
            const Vec3 d = normalize(Vec3{0.5, -0.2, -1.0});
            Line l = entering(gl, SURFACE, {0.4, 0.6}, d);
            Collect row;
            const Answer a = gl.cell.rays.answer(l, row);
            expect(
                a.kind == Answer::Kind::EVENT && a.lines == 1 &&
                    row.rows.size() == static_cast<std::size_t>(K * K) &&
                    near(row.sum(), rd, numerics().check_legal_round),
                "ONE event with both parts: the row is the Lambert part's, n = 1 line");
            // The lobe's integral two ways: the mean weight of the exact sampler, and
            // the quadrature of the kernel over the hemisphere (uniform in projected
            // solid angle).
            Real mean = 0.0, sq = 0.0;
            const int draws = 8192;
            const Vec3 r = d - (2.0 * dot(d, m)) * m;
            bool around = true;
            for (int k = 0; k < draws; ++k) {
                const LineDraw dr = gl.cell.rays.line(
                    a.handle, 0,
                    {keyed_uniform(11, k, 0, 1), keyed_uniform(11, k, 0, 2)});
                mean += dr.weight.x / rs.x;
                sq += (dr.weight.x / rs.x) * (dr.weight.x / rs.x);
                around = around && dot(dr.direction, r) > 0.0;
            }
            mean /= draws;
            const Real se = std::sqrt((sq / draws - mean * mean) / draws);
            // The hemisphere's integral of the kernel by a midpoint lattice of the disc
            // (equal projected solid angle) at two sizes: their difference is the
            // quadrature's own error.
            const auto integral = [&](int side) {
                Real sum = 0.0;
                for (int j = 0; j < side; ++j) {
                    for (int i = 0; i < side; ++i) {
                        const Vec3 w = face_square_direction(
                            fg.frame(),
                            {Real((i + 0.5) / side), Real((j + 0.5) / side)}, true);
                        sum += gl.cell.rays.kernel(a.handle, {false, w}).value.x /
                               dot(w, m) * (PI / (static_cast<Real>(side) * side));
                    }
                }
                return sum;
            };
            const Real quad = integral(1024), coarse = integral(512);
            // kernel value = Lambert (rd cos / pi) + lobe f cos; its integral over the
            // hemisphere:
            const Real lambert = rd.x;
            std::printf(
                "  lobe: mean sampler weight / rho_s %.5f (se %.5f); quadrature of "
                "the kernel %.5f\n",
                mean, se, (quad - lambert) / rs.x);
            expect(
                around &&
                    std::abs(mean - (quad - lambert) / rs.x) <
                        6.0 * se + std::abs(quad - coarse) / rs.x &&
                    mean < 1.0 + 6.0 * se,
                "the lobe: the sampler's mean weight equals the integral of the kernel "
                "(two routes)");
        }

        // The glossy slab's surface blocks a whole segment that crosses its face.
        {
            HandmadeCell gs = glossy_slab(HALF, N, K, SURFACE, {0.5, 0.4, 0.3},
                                          {0.3, 0.3, 0.3}, 100.0, fine);
            const Real top = gs.cell.geometry.faces[SURFACE].origin.z;
            const auto V = [&](Vec3 from, Vec3 to) {
                LineSegment g;
                g.origin = from;
                g.direction = normalize(to - from);
                g.length = length(to - from);
                return gs.cell.rays.transmit(g).x;
            };
            expect(
                V({0.1, 0.2, top + 1.0}, {0.1, 0.2, 0.0}) == 0.0 &&
                    V({-2.0, 0.0, 0.0}, {2.0, 0.0, 0.0}) == 1.0 &&
                    V({0.1, 0.2, top + 1.0}, {0.1, 0.2, top}) == 1.0,
                "the glossy slab's transmit: across the surface 0, through the box 1, "
                "ending on it 1");
        }
    }

}  // namespace handmade_check
