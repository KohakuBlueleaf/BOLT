// diag_rows SCENE n K q s [--sym]: a diagnostic (not a stage): the rows of the empty space's
// table for uniform radiance. R[e] = sum_o G[e, o] measure(o) / measure(e) over the in-entries
// e that receive from the empty space. With s > 1 each direction sample's share is divided
// among the receiving squares of s x s sub-directions inside its sub-square (the landing
// pieces still those of the sample's own direction): the test of the attribution of a
// sample to the receiving square of its centre. Prints R by receiving square class, by
// sending face against receiving face (opposite, perpendicular, other) and by sending square
// class; the columns; the counts.
#include <cmath>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include "bolt/frontend/triangles/scene_cells.hpp"
#include "bolt/core/numerics.hpp"
#include "bolt/core/squares.hpp"
#include "bolt/backend/empty/table.hpp"
#include "bolt/scene/scenes.hpp"

using namespace bolt;

namespace {

    // A square's class in the K x K: 0 corner, 1 edge, 2 middle.
    int square_class(int k, int K) {
        const bool eu = k % K == 0 || k % K == K - 1, ev = k / K == 0 || k / K == K - 1;
        return eu && ev ? 0 : (eu || ev ? 1 : 2);
    }

    // The relation of two faces: 0 opposite (normals anti-parallel), 1 perpendicular,
    // 2 other.
    int pair_class(Vec3 a, Vec3 b) {
        const Real c = dot(a, b);
        return c < -0.999 ? 0 : (std::fabs(c) < 0.001 ? 1 : 2);
    }

}  // namespace

int main(int argc, char** argv) {
    numerics_from_args(argc, argv);
    if (argc < 6) {
        std::fprintf(stderr, "usage: diag_rows SCENE n K q s\n");
        return 2;
    }
    const std::string name = argv[1];
    const int n = std::stoi(argv[2]), K = std::stoi(argv[3]), q = std::stoi(argv[4]);
    const int s = std::stoi(argv[5]);
    const Scene scene = scene_by_name(name, 16, 9);
    const Interface itf = build_interface(scene, n, K);
    const ReceiverIndex index(itf);
    const int ne = itf.entry_count();
    const int P = static_cast<int>(itf.pieces.size());
    // Flux arriving at each in-entry from uniform unit radiance on every exposed out-entry,
    // in total and by (pair class, sending square class).
    std::vector<Real> arrive(ne, 0.0);
    std::vector<std::array<Real, 3>> by_pair(ne, {0.0, 0.0, 0.0});
    std::vector<std::array<Real, 3>> by_send(ne, {0.0, 0.0, 0.0});
    std::vector<Real> colsum(ne, 0.0);
    long lines = 0, values = 0;
    const Real w = 1.0 / static_cast<Real>(q * q);
#pragma omp parallel
    {
        std::vector<Real> a_loc(ne, 0.0), c_loc(ne, 0.0);
        std::vector<std::array<Real, 3>> p_loc(ne, {0.0, 0.0, 0.0}), s_loc(ne, {0.0, 0.0, 0.0});
        long l_loc = 0, v_loc = 0;
#pragma omp for schedule(dynamic)
        for (int p = 0; p < P; ++p) {
            const PositionPiece& piece = itf.pieces[p];
            if (itf.parts[piece.part].shared) {
                continue;
            }
            const Frame frame = itf.regions[piece.cell].frame(piece.face);
            const Vec3 ne_send = itf.regions[piece.cell].face(piece.face).normal;
            for (int k = 0; k < K * K; ++k) {
                const int o = itf.entry(p, SIDE_OUT, k);
                const Real nu_o = itf.measure(o);
                std::map<int, Real> column;
                Real sink = 0.0;
                for (int b = 0; b < q; ++b) {
                    for (int a = 0; a < q; ++a) {
                        const Vec2 st{(k % K + (a + 0.5) / q) / K, (k / K + (b + 0.5) / q) / K};
                        const Landing l = land(itf, index, p, face_square_direction(frame, st, true));
                        l_loc += 1;
                        sink += w * l.sink;
                        for (std::size_t i = 0; i < l.entries.size(); ++i) {
                            const int e = l.entries[i];
                            if (s <= 1) {
                                column[e] += w * l.shares[i];
                                continue;
                            }
                            // The sample's share divided among the receiving squares of its
                            // s x s sub-directions.
                            const int rp = itf.entry_piece(e);
                            const PositionPiece& r = itf.pieces[rp];
                            const Frame fr = itf.regions[r.cell].frame(r.face);
                            const int Kr = itf.K_of(r.cell);
                            for (int j = 0; j < s; ++j) {
                                for (int i2 = 0; i2 < s; ++i2) {
                                    const Vec2 sub{(k % K + (a + (i2 + 0.5) / s) / q) / K,
                                                   (k / K + (b + (j + 0.5) / s) / q) / K};
                                    const Vec3 d = face_square_direction(frame, sub, true);
                                    const int k2 = face_square_of(fr, d, Kr);
                                    column[itf.entry(rp, SIDE_IN, k2)] +=
                                        w * l.shares[i] / static_cast<Real>(s * s);
                                }
                            }
                        }
                    }
                }
                c_loc[o] = sink;
                for (const auto& [e, g] : column) {
                    v_loc += 1;
                    c_loc[o] += g;
                    const PositionPiece& r = itf.pieces[itf.entry_piece(e)];
                    const Real flux = g * nu_o;
                    a_loc[e] += flux;
                    p_loc[e][pair_class(ne_send, itf.regions[r.cell].face(r.face).normal)] += flux;
                    s_loc[e][square_class(k, K)] += flux;
                }
            }
        }
#pragma omp critical
        {
            for (int e = 0; e < ne; ++e) {
                arrive[e] += a_loc[e];
                colsum[e] += c_loc[e];
                for (int c = 0; c < 3; ++c) {
                    by_pair[e][c] += p_loc[e][c];
                    by_send[e][c] += s_loc[e][c];
                }
            }
            lines += l_loc;
            values += v_loc;
        }
    }
    // Columns.
    Real col_worst = 0.0;
    for (int e = 0; e < ne; ++e) {
        const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
        if (itf.entry_side(e) == SIDE_OUT && !itf.parts[p.part].shared) {
            col_worst = std::max<Real>(col_worst, std::fabs(colsum[e] - 1.0));
        }
    }
    // Rows, by receiving square class; the contributions by pair and by sending square.
    Real mean_abs = 0.0, weight = 0.0, worst = 0.0;
    std::array<Real, 3> cls_dev{}, cls_w{}, cls_abs{}, cls_max{};
    std::array<Real, 3> pair_flux{}, send_flux{};
    std::array<std::array<Real, 3>, 3> pair_by_cls{}, send_by_cls{};
    for (int e = 0; e < ne; ++e) {
        if (itf.entry_side(e) != SIDE_IN || arrive[e] == 0.0) {
            continue;
        }
        const PositionPiece& p = itf.pieces[itf.entry_piece(e)];
        if (itf.parts[p.part].shared) {
            continue;
        }
        const Real nu = itf.measure(e);
        const Real R = arrive[e] / nu;
        const int c = square_class(itf.entry_square(e), itf.K_of(p.cell));
        mean_abs += nu * std::fabs(R - 1.0);
        weight += nu;
        worst = std::max<Real>(worst, std::fabs(R - 1.0));
        cls_dev[c] += nu * (R - 1.0);
        cls_abs[c] += nu * std::fabs(R - 1.0);
        cls_w[c] += nu;
        cls_max[c] = std::max<Real>(cls_max[c], std::fabs(R - 1.0));
        for (int k = 0; k < 3; ++k) {
            pair_by_cls[c][k] += by_pair[e][k];
            send_by_cls[c][k] += by_send[e][k];
            pair_flux[k] += by_pair[e][k];
            send_flux[k] += by_send[e][k];
        }
    }
    std::printf("%s n %d K %d q %d s %d: lines cast %ld, values %ld; columns worst |sum - 1| %.2e\n",
                name.c_str(), n, K, q, s, lines, values, col_worst);
    std::printf("  rows: measure-weighted mean |R - 1| %.3e, largest %.3e\n", mean_abs / weight,
                worst);
    const char* cn[3] = {"corner", "edge", "middle"};
    for (int c = 0; c < 3; ++c) {
        std::printf("  receiving %-6s squares: mean R - 1 %+.4e, mean |R - 1| %.3e, largest %.3e; "
                    "flux by sender: opposite %.6e perpendicular %.6e other %.6e; by sending "
                    "square: corner %.6e edge %.6e middle %.6e (of measure %.6e)\n",
                    cn[c], cls_dev[c] / cls_w[c], cls_abs[c] / cls_w[c], cls_max[c],
                    pair_by_cls[c][0], pair_by_cls[c][1], pair_by_cls[c][2], send_by_cls[c][0],
                    send_by_cls[c][1], send_by_cls[c][2], cls_w[c]);
    }
    return 0;
}
