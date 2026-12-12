#include <algorithm>
#include <array>
#include <cmath>

#include "bolt/backend/empty/table.hpp"

namespace bolt {

    namespace {

        // A piece's area centroid and the extents of its box in its face's (s, t).
        struct PieceShape {
            Vec2 centre{0.0, 0.0};
            Vec2 extent{0.0, 0.0};
        };

        PieceShape shape_of(const PositionPiece& piece) {
            PieceShape out;
            Real weight = 0.0;
            Vec2 lo{INFINITY, INFINITY}, hi{-INFINITY, -INFINITY};
            for (const Polygon& poly : piece.polygons) {
                Real twice = 0.0;
                Vec2 m{0.0, 0.0};
                for (std::size_t i = 0; i < poly.size(); ++i) {
                    const Vec2 u = poly[i], v = poly[(i + 1) % poly.size()];
                    const Real cr = u.x * v.y - v.x * u.y;
                    twice += cr;
                    m = m + cr * (u + v);
                    lo = {std::min(lo.x, u.x), std::min(lo.y, u.y)};
                    hi = {std::max(hi.x, u.x), std::max(hi.y, u.y)};
                }
                if (twice != 0.0) {
                    const Real a = std::abs(0.5 * twice);
                    out.centre = out.centre + a * ((1.0 / (3.0 * twice)) * m);
                    weight += a;
                }
            }
            if (weight > 0.0) {
                out.centre = (1.0 / weight) * out.centre;
                out.extent = hi - lo;
            }
            return out;
        }

    }  // namespace

    std::vector<Real> second_order_correction(const Interface& itf, const EmptyTable& table,
                                              const std::vector<Real>& out_flux) {
        const int ne = itf.entry_count();
        const int P = static_cast<int>(itf.pieces.size());
        std::vector<Real> correction(static_cast<std::size_t>(ne), 0.0);
        std::vector<PieceShape> shape(static_cast<std::size_t>(P));
        for (int p = 0; p < P; ++p) {
            shape[static_cast<std::size_t>(p)] = shape_of(itf.pieces[static_cast<std::size_t>(p)]);
        }
        const std::vector<std::vector<Neighbour>> neighbours = piece_neighbours(itf);
        // By out-entry: the limited slope (s, t, x, y) of its radiance.
        std::vector<std::array<Real, 4>> slope(static_cast<std::size_t>(ne), std::array<Real, 4>{});
        const auto radiance = [&](int p, int k) {
            const int o = itf.entry(p, SIDE_OUT, k);
            return out_flux[static_cast<std::size_t>(o)] / itf.measure(o);
        };
        for (int p = 0; p < P; ++p) {
            const PositionPiece& piece = itf.pieces[static_cast<std::size_t>(p)];
            if (itf.parts[static_cast<std::size_t>(piece.part)].shared) {
                continue;
            }
            const int K = itf.K_of(piece.cell);
            const PieceShape& me = shape[static_cast<std::size_t>(p)];
            for (int k = 0; k < K * K; ++k) {
                const Real here = radiance(p, k);
                std::array<Real, 4> g{0.0, 0.0, 0.0, 0.0};
                // In position: the least-squares slope over the neighbouring pieces of the part
                // (the normal equations of the offsets; one direction only when they are collinear).
                Real axx = 0.0, axy = 0.0, ayy = 0.0, bx = 0.0, by = 0.0;
                for (const Neighbour& nb : neighbours[static_cast<std::size_t>(p)]) {
                    const PositionPiece& q = itf.pieces[static_cast<std::size_t>(nb.piece)];
                    if (itf.parts[static_cast<std::size_t>(q.part)].shared || q.part != piece.part) {
                        continue;
                    }
                    const Vec2 d = shape[static_cast<std::size_t>(nb.piece)].centre - me.centre;
                    const Real dl = radiance(nb.piece, k) - here;
                    axx += d.x * d.x;
                    axy += d.x * d.y;
                    ayy += d.y * d.y;
                    bx += d.x * dl;
                    by += d.y * dl;
                }
                const Real det = axx * ayy - axy * axy, trace = axx + ayy;
                if (trace > 0.0) {
                    if (det > 1e-9 * trace * trace) {
                        g[0] = (ayy * bx - axy * by) / det;
                        g[1] = (axx * by - axy * bx) / det;
                    } else {
                        // The offsets lie on one line: the slope along it. The dominant
                        // eigenvector of [axx axy; axy ayy] with its eigenvalue.
                        const Real half = 0.5 * trace;
                        const Real disc = std::sqrt(std::max<Real>(0.0, half * half - det));
                        const Real lambda = half + disc;
                        Vec2 v = std::abs(axy) > 0.0 ? Vec2{lambda - ayy, axy}
                                                      : (axx >= ayy ? Vec2{1.0, 0.0} : Vec2{0.0, 1.0});
                        const Real norm = std::sqrt(v.x * v.x + v.y * v.y);
                        if (norm > 0.0 && lambda > 0.0) {
                            v = (1.0 / norm) * v;
                            const Real along = (v.x * bx + v.y * by) / lambda;
                            g[0] = along * v.x;
                            g[1] = along * v.y;
                        }
                    }
                }
                // In direction: over the neighbouring squares of the same piece, central where both
                // exist, one sided at the disc's edge.
                const int ku = k % K, kv = k / K;
                const Real h = 1.0 / static_cast<Real>(K);
                const auto difference = [&](bool lower, bool upper, int step) -> Real {
                    if (lower && upper) {
                        return (radiance(p, k + step) - radiance(p, k - step)) / (Real(2.0) * h);
                    }
                    if (upper) {
                        return (radiance(p, k + step) - here) / h;
                    }
                    if (lower) {
                        return (here - radiance(p, k - step)) / h;
                    }
                    return Real(0.0);
                };
                g[2] = difference(ku > 0, ku < K - 1, 1);
                g[3] = difference(kv > 0, kv < K - 1, K);
                // The limiter: the linear light is not negative anywhere in the entry.
                const Real spread = 0.5 * (std::abs(g[0]) * me.extent.x + std::abs(g[1]) * me.extent.y +
                                           (std::abs(g[2]) + std::abs(g[3])) * h);
                const Real scale = spread > here ? (here > 0.0 ? here / spread : Real(0.0)) : Real(1.0);
                for (Real& v : g) {
                    v *= scale;
                }
                slope[static_cast<std::size_t>(itf.entry(p, SIDE_OUT, k))] = g;
            }
        }
        for (std::size_t i = 0; i < table.G.vals.size(); ++i) {
            const int o = table.G.cols[i];
            const std::array<Real, 4>& m = table.M[i];
            const std::array<Real, 4>& g = slope[static_cast<std::size_t>(o)];
            correction[static_cast<std::size_t>(table.G.rows[i])] +=
                itf.measure(o) * (m[0] * g[0] + m[1] * g[1] + m[2] * g[2] + m[3] * g[3]);
        }
        return correction;
    }

}  // namespace bolt
