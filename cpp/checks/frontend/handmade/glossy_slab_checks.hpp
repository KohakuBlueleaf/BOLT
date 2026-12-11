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
            // the quadrature of the lobe's formula f cos (restated here from the cell's
            // specification: rho_s (e+1) / (2 pi) (r . w)^e sqrt(cos_o / cos_i)) over
            // the hemisphere (a midpoint lattice of the disc, uniform in projected
            // solid angle, at two sizes whose difference is the quadrature's own
            // error).
            Real mean = 0.0, sq = 0.0;
            const int draws = 8192;
            const Vec3 r = d - (2.0 * dot(d, m)) * m;
            const Real ci = -dot(d, m);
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
            const auto integral = [&](int side, bool formula) {
                Real sum = 0.0;
                for (int j = 0; j < side; ++j) {
                    for (int i = 0; i < side; ++i) {
                        const Vec3 w = face_square_direction(
                            fg.frame(),
                            {Real((i + 0.5) / side), Real((j + 0.5) / side)}, true);
                        const Real co = dot(w, m);
                        const Real ra = dot(r, w);
                        const Real value =
                            formula
                                ? (ra > 0.0 ? (e + 1.0) / (2.0 * PI) * std::pow(ra, e) *
                                                  std::sqrt(co / ci)
                                            : Real(0.0))
                                : gl.cell.rays.kernel(a.handle, {false, w}).value.x;
                        // (the lattice's cell is a projected solid angle: divide by
                        // cos)
                        sum += value / co * (PI / (static_cast<Real>(side) * side));
                    }
                }
                return sum;
            };
            const Real quad = integral(1024, true), coarse = integral(512, true);
            std::printf(
                "  lobe: mean sampler weight / rho_s %.5f (se %.5f); quadrature of "
                "the formula %.5f\n",
                mean, se, quad);
            expect(around &&
                       std::abs(mean - quad) < 6.0 * se + std::abs(quad - coarse) &&
                       mean < 1.0 + 6.0 * se,
                   "the lobe: the sampler's mean weight equals the integral of the "
                   "formula "
                   "(two routes)");
            // The kernel holds the part that has no ray line: Lambert's alone.
            const Real kernel_integral = integral(512, false);
            expect(near(kernel_integral, rd.x, numerics().check_legal_round),
                   "the kernel holds the Lambert part only: its integral over the "
                   "hemisphere "
                   "is rho_d (the lobe's ray line carries the rest)");
            // THE LAMP'S HIGHLIGHT counted once. A lamp (a horizontal rectangle above
            // the event, centred on the mirror direction) is met by three estimators of
            // the light the event reflects toward the camera's line: A the Lambert part
            // by the connection (the kernel), B the lobe by the event's ray line
            // (counts the emission it meets), C the lobe by a connection with the
            // formula. The read counts A + B (a connection counts the lamp through the
            // kernel, a ray line counts an emitter it meets: exclusive); a kernel that
            // held the lobe too would add C = B again.
            {
                const Vec3 p = fg.point({0.4, 0.6});
                const Real height = 2.0;
                const Real L = 1.0;
                // The rectangle: the mirror direction's point at the lamp's height, a
                // half-side of 0.3 about it, in the plane z = p.z + height facing down.
                const Real zl = p.z + height;
                const Vec3 centre = p + (height / r.z) * r;
                const Real half_side = 0.3, area = 4.0 * half_side * half_side;
                const auto hits = [&](Vec3 from, Vec3 w) {
                    if (!(w.z > 0.0)) {
                        return false;
                    }
                    const Vec3 q = from + ((zl - from.z) / w.z) * w;
                    return std::abs(q.x - centre.x) <= half_side &&
                           std::abs(q.y - centre.y) <= half_side;
                };
                const int N = 400000;
                Real sA = 0, sA2 = 0, sB = 0, sB2 = 0, sC = 0, sC2 = 0, sD = 0, sD2 = 0;
                for (int k = 0; k < N; ++k) {
                    const Vec2 u{keyed_uniform(13, k, 0, 1),
                                 keyed_uniform(13, k, 0, 2)};
                    // B: the lobe line.
                    const LineDraw lobe = gl.cell.rays.line(a.handle, 0, u);
                    const Real xb = hits(p, lobe.direction) ? lobe.weight.x * L : 0.0;
                    sB += xb;
                    sB2 += xb * xb;
                    // D: the Lambert part by its own draw (the field-law line).
                    const LineDraw lam = gl.cell.rays.line(a.handle, 1, u);
                    const Real xd = hits(p, lam.direction) ? lam.weight.x * L : 0.0;
                    sD += xd;
                    sD2 += xd * xd;
                    // A and C: connections to a point of the lamp (uniform in area).
                    const Vec3 q{
                        centre.x + (2.0 * keyed_uniform(13, k, 0, 3) - 1.0) * half_side,
                        centre.y + (2.0 * keyed_uniform(13, k, 0, 4) - 1.0) * half_side,
                        zl};
                    const Vec3 dq = q - p;
                    const Real dist2 = dot(dq, dq);
                    const Vec3 w = (1.0 / std::sqrt(dist2)) * dq;
                    const Real cos_l = w.z;
                    const Real geometry = cos_l / dist2 * area * L;
                    const Real xa =
                        gl.cell.rays.kernel(a.handle, {false, w}).value.x * geometry;
                    const Real co = dot(w, m), ra = dot(r, w);
                    const Real xc = ra > 0.0 ? rs.x * (e + 1.0) / (2.0 * PI) *
                                                   std::pow(ra, e) *
                                                   std::sqrt(co / ci) * geometry
                                             : Real(0.0);
                    sA += xa;
                    sA2 += xa * xa;
                    sC += xc;
                    sC2 += xc * xc;
                }
                const auto mean_se = [N](Real s, Real s2) {
                    const Real mu = s / N;
                    return std::make_pair(
                        mu, std::sqrt(std::max<Real>(0.0, s2 / N - mu * mu) / N));
                };
                const auto A = mean_se(sA, sA2), B = mean_se(sB, sB2),
                           C = mean_se(sC, sC2), D = mean_se(sD, sD2);
                std::printf(
                    "  the lamp's highlight, radiance toward the lamp's direction: "
                    "Lambert by connection A %.5f (se %.5f) and by its own line %.5f "
                    "(se "
                    "%.5f); lobe by its ray line B %.5f (se %.5f) and by connection C "
                    "%.5f (se %.5f)\n",
                    A.first, A.second, D.first, D.second, B.first, B.second, C.first,
                    C.second);
                std::printf(
                    "  the read counts A + B = %.5f; a kernel that held the lobe as "
                    "well would count A + B + C = %.5f (the highlight %.2f times)\n",
                    A.first + B.first, A.first + B.first + C.first,
                    (B.first + C.first) / B.first);
                expect(std::abs(A.first - D.first) <
                           6.0 * std::sqrt(A.second * A.second + D.second * D.second),
                       "Lambert: the connection through the kernel and the draw's line "
                       "agree");
                expect(std::abs(B.first - C.first) <
                           6.0 * std::sqrt(B.second * B.second + C.second * C.second),
                       "the lobe: its ray line and the connection of its formula "
                       "agree, so a "
                       "kernel with the lobe would count the highlight twice");
            }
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
